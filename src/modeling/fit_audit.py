"""2D Squad Audit Matrix (Talent Score [Y] vs. Tactical Fit [X]) and FPL Post-Mortem Validation.

Audits the Tottenham Hotspur 2024-2025 full-contract baseline squad under BOTH Thomas Frank
and Roberto De Zerbi, assigning the four Spanish verdicts:
    - Intocable             (High Talent + High Fit, no Dealbreaker veto)
    - Activo Desperdiciado  (High Talent + Low Fit, or High Talent + Dealbreaker veto)
    - Soldado de Sistema    (Low Talent + High Fit, no Dealbreaker veto)
    - Lastre Estructural    (Low Talent + Low Fit, or Low Talent + Dealbreaker veto)

Validates Frank's pre-season Tactical Fit predictions against real 2025-2026 FPL performance
deltas (2025-2026 minus 2024-2025) for `bps_per_90`, `xgi_per_90`, and `minutes`.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config_loader import ProjectConfig, load_config

KEY_TRANSITION_PLAYERS = [
    "Lucas Bergvall",
    "Mathys Tel",
    "Cristian Romero",
    "Micky van de Ven",
    "Pedro Porro",
    "James Maddison",
    "Son Heung-min",
    "Dejan Kulusevski",
    "Destiny Udogie",
    "Dominic Solanke",
    "Brennan Johnson",
]

# FPL full-name variants for Spurs players not present in config/leagues_seasons.yaml
FPL_NAME_ALIASES = {
    "pedro porro sauceda": "pedro porro",
    "dominic solanke mitchell": "dominic solanke",
    "richarlison de andrade": "richarlison",
    "heung min son": "son heung min",
    "pape sarr": "pape matar sarr",
}


def _normalize_name(name: str, aliases: dict[str, str]) -> str:
    """Strip accents, lowercase, collapse punctuation/spaces, and apply entity aliases."""
    if not isinstance(name, str):
        return ""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return aliases.get(text, text)


def _assign_verdict(
    talent_pct: float,
    fit_pct: float,
    is_vetoed: bool,
    cutoff: float,
    quality_floor: float,
) -> tuple[str, str]:
    """Return (spanish_verdict, action_note) from 2D quadrant + Dealbreaker hard constraint."""
    high_talent = talent_pct >= cutoff
    high_fit = fit_pct >= cutoff
    elite_talent = talent_pct >= quality_floor

    if is_vetoed:
        if high_talent:
            flag = "DEALBREAKER (Élite)" if elite_talent else "DEALBREAKER"
            return (
                "Activo Desperdiciado",
                f"{flag}: Talento alto pero veto táctico activo — desajuste estructural bajo este sistema",
            )
        return (
            "Lastre Estructural",
            "DEALBREAKER: Talento bajo/medio y veto táctico activo — candidato prioritario a salida",
        )

    if high_talent and high_fit:
        return ("Intocable", "Pilar estructural: alto talento intrínseco y alto encaje táctico")
    if high_talent and not high_fit:
        return (
            "Activo Desperdiciado",
            "Talento alto penalizado por bajo encaje táctico (víctima de sistema)",
        )
    if not high_talent and high_fit:
        return (
            "Soldado de Sistema",
            "Especialista táctico de alto encaje para el rol aunque con talento relativo moderado",
        )
    return (
        "Lastre Estructural",
        "Bajo talento relativo y bajo encaje táctico — prioridad de renovación/salida",
    )


def _safe_corr(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    """Compute Spearman & Pearson correlations on aligned non-null numeric pairs."""
    valid = pd.concat([x, y], axis=1).dropna()
    n = int(len(valid))
    if n < 3 or valid.iloc[:, 0].nunique() < 2 or valid.iloc[:, 1].nunique() < 2:
        return {
            "n": n,
            "spearman_r": None,
            "spearman_p": None,
            "pearson_r": None,
            "pearson_p": None,
        }
    sr, sp = spearmanr(valid.iloc[:, 0], valid.iloc[:, 1])
    pr, pp = pearsonr(valid.iloc[:, 0], valid.iloc[:, 1])
    return {
        "n": n,
        "spearman_r": round(float(sr), 4),
        "spearman_p": round(float(sp), 4),
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 4),
    }


def _load_fpl_deltas(
    con: duckdb.DuckDBPyConnection,
    aliases: dict[str, str],
) -> pd.DataFrame:
    """Load Tottenham Hotspur FPL 24/25 vs 25/26 season totals and compute YoY deltas."""
    fpl_df = con.execute(
        """
        SELECT
            season,
            player_name,
            fpl_pos_group,
            appearances,
            starts,
            minutes,
            bps_per_90,
            xgi_per_90,
            xg_per_90,
            xa_per_90
        FROM gold_fpl_player_season
        WHERE team = 'Tottenham Hotspur'
          AND season IN ('2024-2025', '2025-2026')
        """
    ).df()

    if fpl_df.empty:
        return pd.DataFrame(columns=["norm_name"])

    fpl_df["norm_name"] = fpl_df["player_name"].apply(lambda s: _normalize_name(s, aliases))

    # Deduplicate by keeping highest-minutes record if an edge-case name alias collides
    fpl_df = fpl_df.sort_values("minutes", ascending=False).drop_duplicates(
        subset=["season", "norm_name"], keep="first"
    )

    fpl_24 = fpl_df[fpl_df["season"] == "2024-2025"].rename(
        columns={
            "player_name": "fpl_name_24_25",
            "minutes": "fpl_minutes_24_25",
            "bps_per_90": "fpl_bps_per_90_24_25",
            "xgi_per_90": "fpl_xgi_per_90_24_25",
            "appearances": "fpl_apps_24_25",
            "starts": "fpl_starts_24_25",
        }
    )
    fpl_25 = fpl_df[fpl_df["season"] == "2025-2026"].rename(
        columns={
            "player_name": "fpl_name_25_26",
            "minutes": "fpl_minutes_25_26",
            "bps_per_90": "fpl_bps_per_90_25_26",
            "xgi_per_90": "fpl_xgi_per_90_25_26",
            "appearances": "fpl_apps_25_26",
            "starts": "fpl_starts_25_26",
        }
    )

    merged = fpl_24[
        [
            "norm_name",
            "fpl_name_24_25",
            "fpl_apps_24_25",
            "fpl_starts_24_25",
            "fpl_minutes_24_25",
            "fpl_bps_per_90_24_25",
            "fpl_xgi_per_90_24_25",
        ]
    ].merge(
        fpl_25[
            [
                "norm_name",
                "fpl_name_25_26",
                "fpl_apps_25_26",
                "fpl_starts_25_26",
                "fpl_minutes_25_26",
                "fpl_bps_per_90_25_26",
                "fpl_xgi_per_90_25_26",
            ]
        ],
        on="norm_name",
        how="left",
    )

    merged["delta_bps_per_90"] = merged["fpl_bps_per_90_25_26"] - merged["fpl_bps_per_90_24_25"]
    merged["delta_xgi_per_90"] = merged["fpl_xgi_per_90_25_26"] - merged["fpl_xgi_per_90_24_25"]
    merged["delta_minutes"] = merged["fpl_minutes_25_26"] - merged["fpl_minutes_24_25"]
    return merged


def run_squad_audit(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> dict[str, Any]:
    """Generate Spurs 2024-2025 Squad Audit (Frank vs De Zerbi) with 25/26 FPL post-mortem.

    Args:
        cfg: Optional pre-loaded ProjectConfig.
        write_to_db: When True, opens DuckDB in read-write mode and writes
            `gold_squad_audit_verdicts`. When False, opens DuckDB with `read_only=True`.
    """
    cfg = cfg or load_config()
    cutoff = float(cfg.thresholds["fit_quadrant_cutoff"])
    q_floor = float(cfg.thresholds["quality_floor_percentile"])
    base_season = str(cfg.leagues["season_totals_targets"]["baseline_season"])  # 2024-2025
    raw_aliases = cfg.leagues.get("entity_aliases", {})
    aliases = {
        _normalize_name(k, {}): _normalize_name(v, {})
        for k, v in raw_aliases.items()
    }
    for k, v in FPL_NAME_ALIASES.items():
        aliases.setdefault(k, v)

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        # Guard optional cluster join (table may not exist during parallel read-only runs)
        clusters_exists = (
            con.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'gold_player_clusters'"
            ).fetchone()[0]
            > 0
        )

        if clusters_exists:
            spurs_df = con.execute(
                """
                SELECT
                    p.player_id,
                    p.player_name,
                    p.canonical_name,
                    p.team,
                    p.league,
                    p.season,
                    p.pos_group,
                    p.age,
                    p.minutes,
                    p.era_manager,
                    p.era_label,
                    p.era_role,
                    p.target_manager,
                    p.talent_score,
                    p.talent_percentile,
                    p.passes_quality_floor,
                    p.tactical_fit_z,
                    p.tactical_fit_cosine,
                    p.tactical_fit_cosine_01,
                    p.tactical_fit_percentile,
                    p.is_vetoed,
                    p.veto_count,
                    p.veto_reasons,
                    p.audit_quadrant,
                    c.cluster_label
                FROM gold_player_fit_scores p
                LEFT JOIN gold_player_clusters c
                    ON p.player_id = c.player_id AND p.season = c.season
                WHERE p.team = 'Tottenham Hotspur'
                  AND p.season = ?
                ORDER BY p.target_manager, p.pos_group, p.talent_percentile DESC
                """,
                [base_season],
            ).df()
        else:
            spurs_df = con.execute(
                """
                SELECT
                    player_id,
                    player_name,
                    canonical_name,
                    team,
                    league,
                    season,
                    pos_group,
                    age,
                    minutes,
                    era_manager,
                    era_label,
                    era_role,
                    target_manager,
                    talent_score,
                    talent_percentile,
                    passes_quality_floor,
                    tactical_fit_z,
                    tactical_fit_cosine,
                    tactical_fit_cosine_01,
                    tactical_fit_percentile,
                    is_vetoed,
                    veto_count,
                    veto_reasons,
                    audit_quadrant,
                    CAST(NULL AS VARCHAR) AS cluster_label
                FROM gold_player_fit_scores
                WHERE team = 'Tottenham Hotspur'
                  AND season = ?
                ORDER BY target_manager, pos_group, talent_percentile DESC
                """,
                [base_season],
            ).df()

        if spurs_df.empty:
            raise RuntimeError(f"No Spurs rows found in gold_player_fit_scores for season {base_season}.")

        # Assign Spanish verdicts + Dealbreaker flag
        verdicts: list[str] = []
        notes: list[str] = []
        dealbreaker_flags: list[bool] = []
        for _, row in spurs_df.iterrows():
            is_vetoed = bool(row["is_vetoed"])
            v_code, v_note = _assign_verdict(
                talent_pct=float(row["talent_percentile"]),
                fit_pct=float(row["tactical_fit_percentile"]),
                is_vetoed=is_vetoed,
                cutoff=cutoff,
                quality_floor=q_floor,
            )
            verdicts.append(v_code)
            notes.append(v_note)
            dealbreaker_flags.append(is_vetoed)

        spurs_df["squad_verdict"] = verdicts
        spurs_df["verdict_note"] = notes
        spurs_df["has_dealbreaker_flag"] = dealbreaker_flags

        # Join real FPL 24/25 -> 25/26 post-mortem deltas
        spurs_df["norm_name"] = spurs_df["canonical_name"].apply(
            lambda s: _normalize_name(str(s), aliases)
        )
        fpl_deltas = _load_fpl_deltas(con, aliases)
        spurs_df = spurs_df.merge(fpl_deltas, on="norm_name", how="left")
        spurs_df["fpl_matched_24_25"] = spurs_df["fpl_minutes_24_25"].notna()
        spurs_df["fpl_matched_25_26"] = spurs_df["fpl_minutes_25_26"].notna()

        if write_to_db:
            con.register("_tmp_audit", spurs_df)
            con.execute("CREATE OR REPLACE TABLE gold_squad_audit_verdicts AS SELECT * FROM _tmp_audit")
            con.unregister("_tmp_audit")

        frank_df = spurs_df[spurs_df["target_manager"] == "thomas_frank"].copy()
        dz_df = spurs_df[spurs_df["target_manager"] == "roberto_de_zerbi"].copy()

        # Post-mortem FPL correlations (Frank 24/25 Fit -> real 25/26 FPL deltas)
        matched_both = frank_df[frank_df["fpl_matched_24_25"] & frank_df["fpl_matched_25_26"]].copy()
        post_mortem_correlations = {
            "n_spurs_24_25_players": int(len(frank_df)),
            "n_fpl_matched_24_25": int(frank_df["fpl_matched_24_25"].sum()),
            "n_fpl_matched_both_seasons": int(len(matched_both)),
            "frank_fit_pct_vs": {
                "delta_bps_per_90": _safe_corr(matched_both["tactical_fit_percentile"], matched_both["delta_bps_per_90"]),
                "delta_xgi_per_90": _safe_corr(matched_both["tactical_fit_percentile"], matched_both["delta_xgi_per_90"]),
                "delta_minutes": _safe_corr(matched_both["tactical_fit_percentile"], matched_both["delta_minutes"]),
            },
            "frank_fit_z_vs": {
                "delta_bps_per_90": _safe_corr(matched_both["tactical_fit_z"], matched_both["delta_bps_per_90"]),
                "delta_xgi_per_90": _safe_corr(matched_both["tactical_fit_z"], matched_both["delta_xgi_per_90"]),
                "delta_minutes": _safe_corr(matched_both["tactical_fit_z"], matched_both["delta_minutes"]),
            },
        }

        # Top 5 most "descalificados" Spurs 24/25 players under Frank
        top5_df = frank_df.sort_values(
            by=["is_vetoed", "tactical_fit_percentile", "tactical_fit_z"],
            ascending=[False, True, True],
        ).head(5)

        top5_disqualified: list[dict[str, Any]] = []
        for _, r in top5_df.iterrows():
            top5_disqualified.append(
                {
                    "player_name": str(r["player_name"]),
                    "pos_group": str(r["pos_group"]),
                    "minutes_24_25": float(r["minutes"]),
                    "talent_percentile": round(float(r["talent_percentile"]), 4),
                    "frank_fit_percentile": round(float(r["tactical_fit_percentile"]), 4),
                    "frank_fit_z": round(float(r["tactical_fit_z"]), 4),
                    "is_vetoed": bool(r["is_vetoed"]),
                    "has_dealbreaker_flag": bool(r["has_dealbreaker_flag"]),
                    "veto_reasons": str(r["veto_reasons"]) if pd.notna(r["veto_reasons"]) else "",
                    "squad_verdict": str(r["squad_verdict"]),
                    "fpl_matched_25_26": bool(r["fpl_matched_25_26"]),
                    "delta_bps_per_90": round(float(r["delta_bps_per_90"]), 4) if pd.notna(r["delta_bps_per_90"]) else None,
                    "delta_xgi_per_90": round(float(r["delta_xgi_per_90"]), 4) if pd.notna(r["delta_xgi_per_90"]) else None,
                    "delta_minutes": round(float(r["delta_minutes"]), 1) if pd.notna(r["delta_minutes"]) else None,
                }
            )

        # Quadrant transitions (Frank -> De Zerbi) for key players
        transitions = _extract_key_transitions(spurs_df, aliases)

        return {
            "baseline_season": base_season,
            "write_to_db": write_to_db,
            "n_players": int(len(frank_df)),
            "quadrant_cutoff": cutoff,
            "quality_floor_percentile": q_floor,
            "spurs_24_25_frank_summary": {
                "mean_talent_percentile": round(float(frank_df["talent_percentile"].mean()), 4),
                "mean_fit_percentile": round(float(frank_df["tactical_fit_percentile"].mean()), 4),
                "mean_fit_cosine": round(float(frank_df["tactical_fit_cosine"].mean()), 4),
                "vetoed_count": int(frank_df["is_vetoed"].sum()),
                "verdict_counts": frank_df["squad_verdict"].value_counts().to_dict(),
            },
            "spurs_24_25_de_zerbi_summary": {
                "mean_talent_percentile": round(float(dz_df["talent_percentile"].mean()), 4),
                "mean_fit_percentile": round(float(dz_df["tactical_fit_percentile"].mean()), 4),
                "mean_fit_cosine": round(float(dz_df["tactical_fit_cosine"].mean()), 4),
                "vetoed_count": int(dz_df["is_vetoed"].sum()),
                "verdict_counts": dz_df["squad_verdict"].value_counts().to_dict(),
            },
            "fpl_post_mortem_correlations": post_mortem_correlations,
            "top_5_disqualified_under_frank": top5_disqualified,
            "key_player_transitions_frank_to_de_zerbi": transitions,
        }
    finally:
        con.close()


def _extract_key_transitions(
    spurs_df: pd.DataFrame,
    aliases: dict[str, str],
) -> list[dict[str, Any]]:
    """Extract quadrant transitions (Frank -> De Zerbi) for key Spurs players."""
    out: list[dict[str, Any]] = []
    for target in KEY_TRANSITION_PLAYERS:
        norm_t = _normalize_name(target, aliases)
        sub = spurs_df[spurs_df["norm_name"] == norm_t]
        if sub.empty:
            continue
        f_sub = sub[sub["target_manager"] == "thomas_frank"]
        d_sub = sub[sub["target_manager"] == "roberto_de_zerbi"]
        if f_sub.empty or d_sub.empty:
            continue
        fr = f_sub.iloc[0]
        dz = d_sub.iloc[0]
        out.append(
            {
                "player_name": str(fr["player_name"]),
                "pos_group": str(fr["pos_group"]),
                "minutes_24_25": float(fr["minutes"]),
                "talent_percentile": round(float(fr["talent_percentile"]), 4),
                "frank_fit_pct": round(float(fr["tactical_fit_percentile"]), 4),
                "frank_vetoed": bool(fr["is_vetoed"]),
                "frank_veto_reasons": str(fr["veto_reasons"]) if pd.notna(fr["veto_reasons"]) else "",
                "frank_verdict": str(fr["squad_verdict"]),
                "de_zerbi_fit_pct": round(float(dz["tactical_fit_percentile"]), 4),
                "de_zerbi_vetoed": bool(dz["is_vetoed"]),
                "de_zerbi_veto_reasons": str(dz["veto_reasons"]) if pd.notna(dz["veto_reasons"]) else "",
                "de_zerbi_verdict": str(dz["squad_verdict"]),
                "fit_pct_delta_dz_minus_frank": round(
                    float(dz["tactical_fit_percentile"]) - float(fr["tactical_fit_percentile"]), 4
                ),
                "verdict_changed": str(fr["squad_verdict"]) != str(dz["squad_verdict"]),
                "fpl_delta_bps_per_90": round(float(fr["delta_bps_per_90"]), 4)
                if pd.notna(fr["delta_bps_per_90"])
                else None,
                "fpl_delta_xgi_per_90": round(float(fr["delta_xgi_per_90"]), 4)
                if pd.notna(fr["delta_xgi_per_90"])
                else None,
                "fpl_delta_minutes": round(float(fr["delta_minutes"]), 1)
                if pd.notna(fr["delta_minutes"])
                else None,
            }
        )
    return out
