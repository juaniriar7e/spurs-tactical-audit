"""Empirical Bayes shrinkage & 5-match rolling metrics for Spurs De Zerbi era (2026-2027).

Shrinks noisy early-season FPL per-90 rates (BPS/90, xGI/90, defensive_contribution/90)
for Spurs 2026-2027 (GW 1-10) toward positional priors computed from prior FPL seasons
(2022-2023..2025-2026; 2025-2026 for defensive_contribution_per_90) using a Normal-Normal
Empirical Bayes reliability weight blended with a minutes-strength prior.
"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.config_loader import ProjectConfig, load_config

PRIOR_SEASONS = ("2022-2023", "2023-2024", "2024-2025", "2025-2026")
TARGET_TEAM = "Tottenham Hotspur"
TARGET_SEASON = "2026-2027"
SHRINK_METRICS = (
    ("bps_per_90", "eb_bps_per_90"),
    ("xgi_per_90", "eb_xgi_per_90"),
    ("defensive_contribution_per_90", "eb_defensive_contribution_per_90"),
)


def _bootstrap_ci(
    values: np.ndarray,
    weights: np.ndarray,
    n_resamples: int,
    conf_level: float,
    rng: np.random.Generator,
    fallback_half_width: float = 5.0,
) -> tuple[float, float]:
    """Compute weighted nonparametric bootstrap confidence interval."""
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    vals = values[valid]
    wts = weights[valid]
    n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (float(vals[0] - fallback_half_width), float(vals[0] + fallback_half_width))

    idx = rng.integers(0, n, size=(n_resamples, n))
    sampled_v = vals[idx]
    sampled_w = wts[idx]
    w_sums = np.maximum(sampled_w.sum(axis=1), 1e-9)
    boot_means = (sampled_v * sampled_w).sum(axis=1) / w_sums

    alpha = 1.0 - conf_level
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return low, high


def _positional_prior_stats(priors_df: pd.DataFrame, col: str) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Return ({pos_group: (mean, var)}, global_mean, global_var) from prior FPL seasons."""
    valid = priors_df.dropna(subset=[col])
    if valid.empty:
        return {}, 0.0, 1.0

    # Filter out tiny-minute cameos when estimating prior variance so per-90 noise doesn't dominate
    stable = valid[valid["minutes"] >= 180.0]
    if len(stable) < 10:
        stable = valid

    global_mean = float(np.average(stable[col], weights=stable["minutes"]))
    global_var = float(np.maximum(np.var(stable[col].to_numpy(dtype=float), ddof=0), 1e-4))

    pos_map: dict[str, tuple[float, float]] = {}
    for pos, grp in stable.groupby("fpl_pos_group"):
        w = grp["minutes"].to_numpy(dtype=float)
        v = grp[col].to_numpy(dtype=float)
        mu = float(np.average(v, weights=w))
        var = float(np.maximum(np.var(v, ddof=0), 1e-4)) if len(grp) >= 3 else global_var
        pos_map[str(pos)] = (mu, var)

    return pos_map, global_mean, global_var


def _weighted_within_var(matches_df: pd.DataFrame, col: str, default_var: float) -> float:
    """Estimate pooled within-player match-level variance across appearances with meaningful minutes."""
    sub = matches_df[matches_df["minutes"] >= 15.0].dropna(subset=[col])
    if sub.empty:
        return default_var
    vars_per_player = sub.groupby("fpl_element")[col].var().dropna()
    if vars_per_player.empty:
        return default_var
    return float(np.maximum(vars_per_player.median(), 1e-4))


def compute_empirical_bayes_shrinkage(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> pd.DataFrame:
    """Apply Empirical Bayes shrinkage to Spurs 2026-2027 FPL metrics.

    Parameters
    ----------
    cfg:
        Loaded project configuration. Defaults to `load_config()`.
    write_to_db:
        When True, persists `gold_de_zerbi_shrunk_scores` to DuckDB.
        When False, opens DuckDB in `read_only=True` mode and returns the DataFrame only.
    """
    cfg = cfg or load_config()
    shrink_cfg = cfg.leagues["analytics"]["shrinkage"]
    prior_minutes = float(shrink_cfg["prior_minutes_strength"])
    n_resamples = int(shrink_cfg["bootstrap_resamples"])
    conf_level = float(shrink_cfg["confidence_level"])
    rolling_window = int(cfg.leagues["analytics"]["rolling_window_matches"])
    rng = np.random.default_rng(cfg.random_seed)
    z_crit = float(stats.norm.ppf(0.5 + conf_level / 2.0))

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        spurs_2627 = con.execute(
            """
            SELECT
                season,
                team,
                era_manager,
                era_label,
                era_role,
                fpl_element,
                player_name,
                fpl_pos_group,
                team_matches,
                appearances,
                starts,
                minutes,
                minutes_share,
                goals,
                assists,
                bps_per_90,
                xgi_per_90,
                defensive_contribution_per_90
            FROM gold_fpl_player_season
            WHERE team = ?
              AND season = ?
              AND minutes > 0
            ORDER BY minutes DESC, player_name
            """,
            [TARGET_TEAM, TARGET_SEASON],
        ).df()

        if spurs_2627.empty:
            return pd.DataFrame()

        priors_df = con.execute(
            """
            SELECT
                season,
                team,
                fpl_element,
                player_name,
                fpl_pos_group,
                minutes,
                bps_per_90,
                xgi_per_90,
                defensive_contribution_per_90
            FROM gold_fpl_player_season
            WHERE season IN (?, ?, ?, ?)
              AND minutes > 0
            """,
            list(PRIOR_SEASONS),
        ).df()

        match_logs = con.execute(
            """
            SELECT
                fpl_element,
                player_name,
                gw,
                fixture,
                match_date,
                minutes,
                bps_per_90,
                xgi_per_90,
                defensive_contribution_per_90
            FROM silver_fpl_match_logs
            WHERE team = ?
              AND season = ?
              AND minutes > 0
            ORDER BY fpl_element, gw, fixture
            """,
            [TARGET_TEAM, TARGET_SEASON],
        ).df()

        rolling_gold = con.execute(
            """
            SELECT
                fpl_element,
                gw,
                window_matches,
                rolling_5_bps_per_90,
                rolling_5_xgi_per_90,
                rolling_5_defensive_contribution_per_90
            FROM gold_fpl_match_rolling
            WHERE team = ?
              AND season = ?
            QUALIFY ROW_NUMBER() OVER (PARTITION BY fpl_element ORDER BY gw DESC, fixture DESC) = 1
            """,
            [TARGET_TEAM, TARGET_SEASON],
        ).df()

        # Precompute positional priors and pooled within-player variances per metric
        prior_params: dict[str, tuple[dict[str, tuple[float, float]], float, float, float]] = {}
        for raw_col, _ in SHRINK_METRICS:
            pos_map, g_mean, g_var = _positional_prior_stats(priors_df, raw_col)
            within_var = _weighted_within_var(match_logs, raw_col, default_var=g_var * 2.0)
            prior_params[raw_col] = (pos_map, g_mean, g_var, within_var)

        # Build latest 5-match rolling lookup (prefer gold_fpl_match_rolling, fallback to silver_fpl_match_logs)
        rolling_map: dict[int, dict[str, float | int | None]] = {}
        for _, r in rolling_gold.iterrows():
            rolling_map[int(r["fpl_element"])] = {
                "rolling_5_window_matches": int(r["window_matches"]),
                "rolling_5_bps_per_90": float(r["rolling_5_bps_per_90"]) if pd.notna(r["rolling_5_bps_per_90"]) else np.nan,
                "rolling_5_xgi_per_90": float(r["rolling_5_xgi_per_90"]) if pd.notna(r["rolling_5_xgi_per_90"]) else np.nan,
                "rolling_5_defensive_contribution_per_90": (
                    float(r["rolling_5_defensive_contribution_per_90"])
                    if pd.notna(r["rolling_5_defensive_contribution_per_90"])
                    else np.nan
                ),
            }

        matches_by_player = {
            int(elem): grp.sort_values(["gw", "fixture"])
            for elem, grp in match_logs.groupby("fpl_element")
        }

        rows: list[dict[str, Any]] = []
        for _, p in spurs_2627.iterrows():
            elem = int(p["fpl_element"])
            pos_group = str(p["fpl_pos_group"])
            total_mins = float(p["minutes"])
            eff_matches = total_mins / 90.0
            b_min = total_mins / (total_mins + prior_minutes)

            p_matches = matches_by_player.get(elem, pd.DataFrame())
            roll_info = rolling_map.get(elem)
            if roll_info is None and not p_matches.empty:
                tail = p_matches.tail(rolling_window)
                roll_info = {
                    "rolling_5_window_matches": int(len(tail)),
                    "rolling_5_bps_per_90": float(tail["bps_per_90"].mean()),
                    "rolling_5_xgi_per_90": float(tail["xgi_per_90"].mean()),
                    "rolling_5_defensive_contribution_per_90": float(tail["defensive_contribution_per_90"].mean()),
                }
            elif roll_info is None:
                roll_info = {
                    "rolling_5_window_matches": 0,
                    "rolling_5_bps_per_90": np.nan,
                    "rolling_5_xgi_per_90": np.nan,
                    "rolling_5_defensive_contribution_per_90": np.nan,
                }

            row: dict[str, Any] = {
                "season": str(p["season"]),
                "team": str(p["team"]),
                "era_manager": str(p["era_manager"]),
                "era_label": str(p["era_label"]),
                "era_role": str(p["era_role"]),
                "fpl_element": elem,
                "player_name": str(p["player_name"]),
                "fpl_pos_group": pos_group,
                "appearances": int(p["appearances"]),
                "starts": int(p["starts"]),
                "minutes": round(total_mins, 1),
                "minutes_share": round(float(p["minutes_share"]), 4),
                "goals": int(p["goals"]),
                "assists": int(p["assists"]),
                "reliability_minutes_weight": round(b_min, 4),
                "small_sample_flag": bool(total_mins < prior_minutes),
                "rolling_5_window_matches": int(roll_info["rolling_5_window_matches"]),
                "rolling_5_bps_per_90": (
                    round(float(roll_info["rolling_5_bps_per_90"]), 4)
                    if pd.notna(roll_info["rolling_5_bps_per_90"])
                    else None
                ),
                "rolling_5_xgi_per_90": (
                    round(float(roll_info["rolling_5_xgi_per_90"]), 4)
                    if pd.notna(roll_info["rolling_5_xgi_per_90"])
                    else None
                ),
                "rolling_5_defensive_contribution_per_90": (
                    round(float(roll_info["rolling_5_defensive_contribution_per_90"]), 4)
                    if pd.notna(roll_info["rolling_5_defensive_contribution_per_90"])
                    else None
                ),
            }

            for raw_col, eb_col in SHRINK_METRICS:
                pos_map, g_mean, g_var, within_var = prior_params[raw_col]
                mu_0, tau2 = pos_map.get(pos_group, (g_mean, g_var))
                raw_val = float(p[raw_col]) if pd.notna(p[raw_col]) else mu_0

                # Blend minutes-based reliability with variance-ratio Normal-Normal reliability
                b_var = tau2 / (tau2 + within_var / max(eff_matches, 0.25))
                shrink_w = float(0.5 * b_min + 0.5 * b_var)
                eb_val = shrink_w * raw_val + (1.0 - shrink_w) * mu_0

                row[raw_col] = round(raw_val, 4)
                row[f"prior_{raw_col}"] = round(mu_0, 4)
                row[f"reliability_{raw_col}"] = round(shrink_w, 4)
                row[eb_col] = round(eb_val, 4)

                if raw_col == "bps_per_90":
                    post_var = 1.0 / (1.0 / tau2 + max(eff_matches, 0.25) / within_var)
                    post_std = float(np.sqrt(post_var))
                    row["eb_bps_ci_low"] = round(eb_val - z_crit * post_std, 4)
                    row["eb_bps_ci_high"] = round(eb_val + z_crit * post_std, 4)
                    row["eb_bps_post_std"] = round(post_std, 4)

                    if not p_matches.empty:
                        boot_lo, boot_hi = _bootstrap_ci(
                            p_matches["bps_per_90"].to_numpy(dtype=float),
                            p_matches["minutes"].to_numpy(dtype=float),
                            n_resamples=n_resamples,
                            conf_level=conf_level,
                            rng=rng,
                            fallback_half_width=float(np.sqrt(tau2)),
                        )
                    else:
                        boot_lo, boot_hi = (eb_val - z_crit * post_std, eb_val + z_crit * post_std)
                    row["bps_bootstrap_ci_low"] = round(boot_lo, 4)
                    row["bps_bootstrap_ci_high"] = round(boot_hi, 4)

            rows.append(row)

        out_df = (
            pd.DataFrame(rows)
            .sort_values("eb_bps_per_90", ascending=False)
            .reset_index(drop=True)
        )

        if write_to_db:
            con.register("_tmp_eb_de_zerbi", out_df)
            con.execute("CREATE OR REPLACE TABLE gold_de_zerbi_shrunk_scores AS SELECT * FROM _tmp_eb_de_zerbi")
            con.unregister("_tmp_eb_de_zerbi")

        return out_df
    finally:
        con.close()
