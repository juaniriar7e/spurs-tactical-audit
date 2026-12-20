"""2026/27 New Signings Audit: Big-5 2024/25 Pre-Transfer Profile vs. FPL 2026/27 Reality.

Identifies every outfield player in Spurs 2026/27 (`gold_de_zerbi_shrunk_scores`) who was NOT
part of Spurs 2024/25 (`gold_player_fit_scores` / `silver_season_totals`), matches them to
their 2024/25 Big-5 club profile, evaluates their fit under Ange (Spurs 24/25 template),
Thomas Frank (counterfactual), and Roberto De Zerbi (current), and combines that with real
FPL 2026/27 Empirical Bayes metrics.
"""

from __future__ import annotations

import re
import unicodedata

import duckdb
import numpy as np
import pandas as pd

from src.config_loader import ProjectConfig, load_config

TARGET_TEAM = "Tottenham Hotspur"
REF_SEASON = "2024-2025"

# Explicit FPL 2026/27 -> FBref 2024/25 aliases (normalized form handled automatically).
FPL_TO_FBREF_ALIASES: dict[str, list[str]] = {
    "savio moreira de oliveira": ["savinho", "savio"],
    "marcos senesi baron": ["marcos senesi"],
    "dominic solanke mitchell": ["dominic solanke"],
    "pedro porro sauceda": ["pedro porro"],
    "richarlison de andrade": ["richarlison"],
    "joao maria lobo alves palhares costa palhinha goncalves": ["joao palhinha", "palhinha"],
}

DISPLAY_NAME_OVERRIDES: dict[str, str] = {
    "joao maria lobo alves palhares costa palhinha goncalves": "João Palhinha",
    "savio moreira de oliveira": "Sávio (Savinho)",
    "marcos senesi baron": "Marcos Senesi",
}


def _normalize_name(name: str | None) -> str:
    """Lowercase, strip accents, and collapse punctuation/hyphens to single spaces."""
    if not name or not isinstance(name, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9]+", " ", ascii_only.lower()).strip()
    return cleaned


def _candidate_keys(fpl_name: str) -> list[str]:
    """Return ordered list of normalized lookup keys for an FPL player name."""
    base = _normalize_name(fpl_name)
    keys = [base]
    for alias in FPL_TO_FBREF_ALIASES.get(base, []):
        norm_alias = _normalize_name(alias)
        if norm_alias and norm_alias not in keys:
            keys.append(norm_alias)
    return keys


def _get_active_metrics(
    con: duckdb.DuckDBPyConnection,
    ref_season: str,
    min_coverage: float = 0.90,
) -> list[str]:
    """Return sorted list of active metrics with >= min_coverage non-null values and positive stddev."""
    df_active = con.execute(
        """
        SELECT metric_name
        FROM gold_season_metric_long
        WHERE season = ?
        GROUP BY metric_name
        HAVING AVG(CASE WHEN metric_value IS NOT NULL THEN 1.0 ELSE 0.0 END) >= ?
           AND COALESCE(STDDEV(z_score_clipped), 0.0) > 0
        ORDER BY metric_name
        """,
        [ref_season, min_coverage],
    ).df()
    return df_active["metric_name"].astype(str).tolist()


def _verdict_for_row(matched: bool, dz_fit_pct: float | None, dz_vetoed: bool | None) -> str:
    """Assign honest Spanish verdict for a 2026/27 signing."""
    if not matched or dz_fit_pct is None or pd.isna(dz_fit_pct):
        return "Sin Datos Big-5 24/25 (< 600m o fuera Big-5)"
    if bool(dz_vetoed) or float(dz_fit_pct) < 0.45:
        return "Fricción Táctica / Veto De Zerbi"
    if float(dz_fit_pct) >= 0.70 and not bool(dz_vetoed):
        return "Potencia el Núcleo (Fit Élite)"
    return "Encaje Intermedio / Rol Complementario"


def evaluate_new_signings_2627(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> pd.DataFrame:
    """Evaluate all Spurs 2026/27 outfield new signings against 2024/25 Big-5 baselines and FPL 26/27."""
    cfg = cfg or load_config()
    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        active_metrics = _get_active_metrics(con, REF_SEASON, min_coverage=0.90)

        # 1. Build set of Spurs 2024/25 existing players from BOTH gold_player_fit_scores & silver_season_totals
        spurs_2425_df = con.execute(
            """
            SELECT DISTINCT player_name, canonical_name
            FROM silver_season_totals
            WHERE season = ? AND team = ?
            UNION
            SELECT DISTINCT player_name, canonical_name
            FROM gold_player_fit_scores
            WHERE season = ? AND team = ?
            """,
            [REF_SEASON, TARGET_TEAM, REF_SEASON, TARGET_TEAM],
        ).df()

        existing_spurs_keys: set[str] = set()
        for _, r in spurs_2425_df.iterrows():
            for col in ("player_name", "canonical_name"):
                k = _normalize_name(r.get(col))
                if k:
                    existing_spurs_keys.add(k)

        # 2. Load Spurs 2025/26 (minutes >= 300) AND 2026/27 outfield players
        fpl_2526 = con.execute(
            """
            SELECT
                player_name,
                fpl_pos_group,
                appearances AS fpl_2526_apps,
                minutes AS fpl_2526_minutes,
                bps_per_90 AS fpl_2526_bps_per_90,
                xgi_per_90 AS fpl_2526_xgi_per_90
            FROM gold_fpl_player_season
            WHERE team = ?
              AND season = '2025-2026'
              AND fpl_pos_group != 'GK'
              AND minutes >= 300
            ORDER BY minutes DESC, player_name
            """,
            [TARGET_TEAM],
        ).df()

        fpl_2627 = con.execute(
            """
            SELECT
                player_name,
                fpl_pos_group,
                appearances AS fpl_2627_apps,
                minutes AS fpl_2627_minutes,
                bps_per_90 AS raw_bps_per_90,
                eb_bps_per_90,
                eb_xgi_per_90,
                eb_defensive_contribution_per_90,
                small_sample_flag
            FROM gold_de_zerbi_shrunk_scores
            WHERE fpl_pos_group != 'GK'
            ORDER BY minutes DESC, player_name
            """
        ).df()

        # Union both signing waves (2025/26 Frank era + 2026/27 De Zerbi era)
        fpl_2526["_norm_key"] = fpl_2526["player_name"].apply(_normalize_name)
        fpl_2627["_norm_key"] = fpl_2627["player_name"].apply(_normalize_name)

        merged_fpl = pd.merge(
            fpl_2627,
            fpl_2526[["_norm_key", "player_name", "fpl_pos_group", "fpl_2526_apps", "fpl_2526_minutes", "fpl_2526_bps_per_90", "fpl_2526_xgi_per_90"]],
            on="_norm_key",
            how="outer",
            suffixes=("", "_2526"),
        )
        merged_fpl["player_name"] = merged_fpl["player_name"].fillna(merged_fpl["player_name_2526"])
        merged_fpl["fpl_pos_group"] = merged_fpl["fpl_pos_group"].fillna(merged_fpl["fpl_pos_group_2526"])
        merged_fpl["fpl_2627_apps"] = merged_fpl["fpl_2627_apps"].fillna(0)
        merged_fpl["fpl_2627_minutes"] = merged_fpl["fpl_2627_minutes"].fillna(0.0)
        merged_fpl["small_sample_flag"] = merged_fpl["small_sample_flag"].fillna(True)
        merged_fpl["arrival_wave"] = np.where(
            merged_fpl["fpl_2526_minutes"].fillna(0.0) > 0,
            "2025/26 (Era Frank)",
            "2026/27 (Era De Zerbi)",
        )

        # Filter out players who were already in Spurs 2024/25
        new_signings_fpl = merged_fpl[
            ~merged_fpl["player_name"].apply(
                lambda nm: any(k in existing_spurs_keys for k in _candidate_keys(str(nm)))
            )
        ].sort_values(
            ["arrival_wave", "fpl_2627_minutes", "fpl_2526_minutes"],
            ascending=[True, False, False],
        ).copy()

        # 3. Load Big-5 2024/25 player fit scores (both managers) and index by normalized name
        fit_df = con.execute(
            """
            SELECT
                player_id,
                player_name,
                canonical_name,
                team,
                league,
                pos_group,
                minutes,
                target_manager,
                talent_percentile,
                tactical_fit_percentile,
                is_vetoed,
                veto_reasons
            FROM gold_player_fit_scores
            WHERE season = ?
              AND team != ?
            """,
            [REF_SEASON, TARGET_TEAM],
        ).df()

        # Build lookup from normalized name -> list of unique (player_id, team, pos_group, minutes)
        # Keep highest-minutes club row if a player transferred mid-season (e.g. Marmoush: Frankfurt 1448m vs City 1175m)
        player_meta = (
            fit_df[
                [
                    "player_id",
                    "player_name",
                    "canonical_name",
                    "team",
                    "league",
                    "pos_group",
                    "minutes",
                    "talent_percentile",
                ]
            ]
            .drop_duplicates(subset=["player_id", "team", "pos_group"])
            .copy()
        )
        player_meta["norm_p"] = player_meta["player_name"].apply(_normalize_name)
        player_meta["norm_c"] = player_meta["canonical_name"].apply(_normalize_name)

        by_name: dict[str, list[pd.Series]] = {}
        for _, row in player_meta.iterrows():
            for k in (row["norm_p"], row["norm_c"]):
                if k:
                    by_name.setdefault(k, []).append(row)

        fit_lookup: dict[tuple[str, str, str, str], pd.Series] = {}
        for _, r in fit_df.iterrows():
            key = (str(r["player_id"]), str(r["team"]), str(r["pos_group"]), str(r["target_manager"]))
            fit_lookup[key] = r

        # 4. Build league-normalized positional Z-score vectors (same method as manager_recommender)
        #    and Spurs 2024/25 positional templates from gold_season_metric_long.
        p_long = con.execute(
            """
            SELECT player_id, team, league, pos_group, minutes, metric_name, metric_value
            FROM gold_season_metric_long
            WHERE season = ?
              AND metric_value IS NOT NULL
            """,
            [REF_SEASON],
        ).df()
        p_long = p_long[p_long["metric_name"].isin(active_metrics)].copy()
        lp_stats = (
            p_long.groupby(["league", "pos_group", "metric_name"])["metric_value"]
            .agg(["mean", "std"])
            .reset_index()
        )
        p_long = p_long.merge(lp_stats, on=["league", "pos_group", "metric_name"], how="left")
        p_long["z_lp"] = (
            ((p_long["metric_value"] - p_long["mean"]) / p_long["std"].replace(0, np.nan))
            .fillna(0.0)
            .clip(-3.5, 3.5)
        )

        p_wide = (
            p_long.pivot_table(
                index=["player_id", "team", "league", "pos_group", "minutes"],
                columns="metric_name",
                values="z_lp",
            )
            .reindex(columns=active_metrics)
            .fillna(0.0)
            .reset_index()
        )

        # Spurs 2024/25 positional templates (minutes-weighted average of league-normalized Z)
        spurs_templates: dict[str, np.ndarray] = {}
        spurs_wide = p_wide[p_wide["team"] == TARGET_TEAM]
        for pos_k, grp in spurs_wide.groupby("pos_group"):
            w_arr = grp["minutes"].to_numpy(dtype=float)
            spurs_templates[str(pos_k)] = np.average(
                grp[active_metrics].to_numpy(dtype=float), axis=0, weights=w_arr
            )

        player_vecs: dict[tuple[str, str, str], np.ndarray] = {}
        for _, r in p_wide.iterrows():
            pkey = (str(r["player_id"]), str(r["team"]), str(r["pos_group"]))
            player_vecs[pkey] = r[active_metrics].to_numpy(dtype=float)

        # 5. Evaluate each new signing
        out_rows = []
        for _, sr in new_signings_fpl.iterrows():
            fpl_name = str(sr["player_name"])
            cand_keys = _candidate_keys(fpl_name)

            matches: list[pd.Series] = []
            seen_ids: set[tuple[str, str, str]] = set()
            for ck in cand_keys:
                for m in by_name.get(ck, []):
                    ukey = (str(m["player_id"]), str(m["team"]), str(m["pos_group"]))
                    if ukey not in seen_ids:
                        seen_ids.add(ukey)
                        matches.append(m)

            if matches:
                # Pick highest-minutes 2024/25 club spell
                matches.sort(key=lambda r: float(r["minutes"]), reverse=True)
                best = matches[0]
                pid = str(best["player_id"])
                prev_club = str(best["team"])
                prev_league = str(best["league"])
                pos_g = str(best["pos_group"])
                mins_2425 = float(best["minutes"])
                tal_pct = float(best["talent_percentile"]) if pd.notna(best["talent_percentile"]) else None

                # Ange / Spurs 2024/25 positional cosine fit
                ange_cos = None
                pvec = player_vecs.get((pid, prev_club, pos_g))
                tvec = spurs_templates.get(pos_g)
                if pvec is not None and tvec is not None:
                    denom = float(np.linalg.norm(pvec) * np.linalg.norm(tvec))
                    ange_cos = round(float(np.dot(pvec, tvec) / denom), 4) if denom > 1e-9 else 0.0

                # Thomas Frank fit
                tf_row = fit_lookup.get((pid, prev_club, pos_g, "thomas_frank"))
                tf_fit = (
                    round(float(tf_row["tactical_fit_percentile"]), 4)
                    if tf_row is not None and pd.notna(tf_row["tactical_fit_percentile"])
                    else None
                )
                tf_vetoed = bool(tf_row["is_vetoed"]) if tf_row is not None else None
                tf_reasons = (
                    str(tf_row["veto_reasons"])
                    if tf_row is not None and pd.notna(tf_row["veto_reasons"])
                    else ""
                )

                # Roberto De Zerbi fit
                dz_row = fit_lookup.get((pid, prev_club, pos_g, "roberto_de_zerbi"))
                dz_fit = (
                    round(float(dz_row["tactical_fit_percentile"]), 4)
                    if dz_row is not None and pd.notna(dz_row["tactical_fit_percentile"])
                    else None
                )
                dz_vetoed = bool(dz_row["is_vetoed"]) if dz_row is not None else None
                dz_reasons = (
                    str(dz_row["veto_reasons"])
                    if dz_row is not None and pd.notna(dz_row["veto_reasons"])
                    else ""
                )

                matched = True
            else:
                prev_club = None
                prev_league = None
                pos_g = None
                mins_2425 = None
                tal_pct = None
                ange_cos = None
                tf_fit = None
                tf_vetoed = None
                tf_reasons = ""
                dz_fit = None
                dz_vetoed = None
                dz_reasons = ""
                matched = False

            verdict = _verdict_for_row(matched, dz_fit, dz_vetoed)
            norm_fpl = _normalize_name(fpl_name)
            display_name = DISPLAY_NAME_OVERRIDES.get(norm_fpl, fpl_name)
            out_rows.append(
                {
                    "player_name": display_name,
                    "arrival_wave": str(sr["arrival_wave"]),
                    "fpl_pos_group": sr["fpl_pos_group"],
                    "prev_club_2425": prev_club,
                    "prev_league_2425": prev_league,
                    "pos_group_2425": pos_g,
                    "mins_2425": mins_2425,
                    "talent_percentile_2425": round(tal_pct, 4) if tal_pct is not None else None,
                    "ange_spurs2425_fit_cos": ange_cos,
                    "frank_fit_pct_2425": tf_fit,
                    "frank_vetoed": tf_vetoed,
                    "frank_veto_reasons": tf_reasons,
                    "de_zerbi_fit_pct_2425": dz_fit,
                    "de_zerbi_vetoed": dz_vetoed,
                    "de_zerbi_veto_reasons": dz_reasons,
                    "fpl_2526_minutes": float(sr["fpl_2526_minutes"]) if pd.notna(sr.get("fpl_2526_minutes")) else 0.0,
                    "fpl_2526_bps_per_90": round(float(sr["fpl_2526_bps_per_90"]), 2) if pd.notna(sr.get("fpl_2526_bps_per_90")) else None,
                    "fpl_2526_xgi_per_90": round(float(sr["fpl_2526_xgi_per_90"]), 3) if pd.notna(sr.get("fpl_2526_xgi_per_90")) else None,
                    "fpl_2627_apps": int(sr["fpl_2627_apps"]),
                    "fpl_2627_minutes": float(sr["fpl_2627_minutes"]),
                    "raw_bps_per_90": round(float(sr["raw_bps_per_90"]), 3)
                    if pd.notna(sr["raw_bps_per_90"])
                    else None,
                    "eb_bps_per_90": round(float(sr["eb_bps_per_90"]), 3)
                    if pd.notna(sr["eb_bps_per_90"])
                    else None,
                    "eb_xgi_per_90": round(float(sr["eb_xgi_per_90"]), 3)
                    if pd.notna(sr["eb_xgi_per_90"])
                    else None,
                    "eb_defensive_contribution_per_90": round(
                        float(sr["eb_defensive_contribution_per_90"]), 3
                    )
                    if pd.notna(sr["eb_defensive_contribution_per_90"])
                    else None,
                    "small_sample_flag": bool(sr["small_sample_flag"]),
                    "signing_verdict": verdict,
                }
            )

        out_df = pd.DataFrame(out_rows)
        if write_to_db and not out_df.empty:
            con.register("_tmp_new_signings_2627", out_df)
            con.execute(
                "CREATE OR REPLACE TABLE gold_new_signings_2627_eval AS SELECT * FROM _tmp_new_signings_2627"
            )
            con.unregister("_tmp_new_signings_2627")
        return out_df
    finally:
        con.close()
