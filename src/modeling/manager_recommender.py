"""Big-5 Club / Manager System Compatibility Engine for Tottenham Hotspur (2024-2025).

Quantitatively compares the minutes-weighted Z-score DNA centroid of Tottenham Hotspur (2024-2025)
against every eligible Big-5 European club centroid (>= 10 qualified players) using active
non-null metrics, Euclidean distance, cosine similarity, and PCA-2D proximity.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.config_loader import ProjectConfig, load_config

TARGET_TEAM = "Tottenham Hotspur"
MIN_CLUB_PLAYERS = 10
SHARED_TRAIT_THRESHOLD_Z = 0.25

# Known 2024/25 managers for notable Big-5 clubs (keys match DuckDB team names).
KNOWN_MANAGERS_24_25: dict[str, str] = {
    "Marseille": "Roberto De Zerbi",
    "Brentford": "Thomas Frank",
    "Brighton": "Fabian Hürzeler",
    "Bournemouth": "Andoni Iraola",
    "Crystal Palace": "Oliver Glasner",
    "Leverkusen": "Xabi Alonso",
    "Barcelona": "Hansi Flick",
    "Liverpool": "Arne Slot",
    "Arsenal": "Mikel Arteta",
    "Manchester City": "Pep Guardiola",
    "Inter": "Simone Inzaghi",
    "Atalanta": "Gian Piero Gasperini",
    "Paris S-G": "Luis Enrique",
    "Fulham": "Marco Silva",
    "Aston Villa": "Unai Emery",
    "Stuttgart": "Sebastian Hoeneß",
    "Girona": "Míchel",
    "Lille": "Bruno Génésio",
    "Chelsea": "Enzo Maresca",
    "Nott'ham Forest": "Nuno Espírito Santo",
    "Bologna": "Vincenzo Italiano",
    "Como": "Cesc Fàbregas",
    "Bayern Munich": "Vincent Kompany",
    "Lazio": "Marco Baroni",
    "Napoli": "Antonio Conte",
    "Getafe": "José Bordalás",
    "Valencia": "Carlos Corberán",
    "Newcastle Utd": "Eddie Howe",
    "Lyon": "Paulo Fonseca",
    "Villarreal": "Marcelino",
    "Juventus": "Thiago Motta",
    "Betis": "Manuel Pellegrini",
    "Milan": "Sérgio Conceição",
    "Monaco": "Adi Hütter",
}


def _resolve_ref_season(con: duckdb.DuckDBPyConnection, cfg: ProjectConfig) -> str:
    """Resolve the latest full_contract season from cfg_analysis_scope."""
    row = con.execute(
        """
        SELECT MAX(season)
        FROM cfg_analysis_scope
        WHERE scope = 'full_contract'
        """
    ).fetchone()
    if row and row[0]:
        return str(row[0])
    return str(cfg.leagues["season_totals_targets"]["baseline_season"])


def _get_active_metrics(
    con: duckdb.DuckDBPyConnection,
    ref_season: str,
    min_coverage: float = 0.90,
) -> list[str]:
    """Return sorted list of active metrics with >= min_coverage non-null values and positive stddev."""
    df_active = con.execute(
        """
        SELECT
            metric_name,
            AVG(CASE WHEN metric_value IS NOT NULL THEN 1.0 ELSE 0.0 END) AS non_null_cov,
            COALESCE(STDDEV(z_score_clipped), 0.0) AS z_std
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


def _extract_top_shared_traits(
    spurs_vec: np.ndarray,
    club_vec: np.ndarray,
    metrics: list[str],
    threshold_z: float = SHARED_TRAIT_THRESHOLD_Z,
    top_n: int = 2,
) -> str:
    """Return comma-separated top metrics where both Spurs and the club exceed threshold_z."""
    shared = []
    for i, m in enumerate(metrics):
        s_z = float(spurs_vec[i])
        c_z = float(club_vec[i])
        if s_z > threshold_z and c_z > threshold_z:
            shared.append((min(s_z, c_z), (s_z + c_z) / 2.0, m))
    if not shared:
        return "None (>0.25 Z)"
    shared.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return ", ".join(item[2] for item in shared[:top_n])


def _extract_top_divergence_trait(
    spurs_vec: np.ndarray,
    club_vec: np.ndarray,
    metrics: list[str],
) -> str:
    """Return the metric with the largest absolute Z-score difference between Spurs and the club."""
    diffs = np.abs(spurs_vec - club_vec)
    idx = int(np.argmax(diffs))
    return metrics[idx]


def run_manager_recommender(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> pd.DataFrame:
    """Rank Big-5 European club tactical systems by compatibility with Spurs 2024-2025 squad DNA."""
    cfg = cfg or load_config()
    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        ref_season = _resolve_ref_season(con, cfg)
        active_metrics = _get_active_metrics(con, ref_season, min_coverage=0.90)
        if not active_metrics:
            return pd.DataFrame()

        # Compute minutes-weighted club Z-score centroids for clubs with >= MIN_CLUB_PLAYERS
        club_meta = con.execute(
            """
            SELECT
                team,
                league,
                COUNT(DISTINCT player_id) AS n_players,
                SUM(DISTINCT minutes) AS approx_minutes_unused
            FROM gold_season_metric_long
            WHERE season = ?
            GROUP BY team, league
            HAVING COUNT(DISTINCT player_id) >= ?
            """,
            [ref_season, MIN_CLUB_PLAYERS],
        ).df()[["team", "league", "n_players"]]

        eligible_teams = set(club_meta["team"].tolist())
        if TARGET_TEAM not in eligible_teams:
            raise ValueError(
                f"Target team '{TARGET_TEAM}' not found among eligible clubs (>= {MIN_CLUB_PLAYERS} players) in {ref_season}"
            )

        centroids_long = con.execute(
            """
            SELECT
                team,
                metric_name,
                SUM(z_score_clipped * minutes) / NULLIF(SUM(minutes), 0) AS weighted_z
            FROM gold_season_metric_long
            WHERE season = ?
              AND metric_value IS NOT NULL
            GROUP BY team, metric_name
            """,
            [ref_season],
        ).df()

        centroids_long = centroids_long[
            centroids_long["team"].isin(eligible_teams)
            & centroids_long["metric_name"].isin(active_metrics)
        ].copy()

        centroid_wide = centroids_long.pivot_table(
            index="team",
            columns="metric_name",
            values="weighted_z",
            aggfunc="mean",
        ).reindex(columns=active_metrics).fillna(0.0)

        # Compute total squad minutes per club from player-level table for reporting
        minutes_df = con.execute(
            """
            SELECT
                team,
                SUM(minutes) AS total_minutes
            FROM gold_player_clusters
            WHERE season = ?
            GROUP BY team
            """,
            [ref_season],
        ).df()

        # Compute minutes-weighted PCA-2D centroids from gold_player_clusters
        pca_df = con.execute(
            """
            SELECT
                team,
                SUM(pca_1 * minutes) / NULLIF(SUM(minutes), 0) AS pca_1_centroid,
                SUM(pca_2 * minutes) / NULLIF(SUM(minutes), 0) AS pca_2_centroid
            FROM gold_player_clusters
            WHERE season = ?
            GROUP BY team
            """,
            [ref_season],
        ).df().set_index("team")

        spurs_vec = centroid_wide.loc[TARGET_TEAM].to_numpy(dtype=float)
        spurs_pca = (
            pca_df.loc[TARGET_TEAM, ["pca_1_centroid", "pca_2_centroid"]].to_numpy(dtype=float)
            if TARGET_TEAM in pca_df.index
            else None
        )

        # Compare all other eligible clubs against Spurs centroid
        other_teams = [t for t in centroid_wide.index.tolist() if t != TARGET_TEAM]
        other_mat = centroid_wide.loc[other_teams].to_numpy(dtype=float)

        cos_arr = cosine_similarity(other_mat, spurs_vec.reshape(1, -1)).reshape(-1)
        euclid_arr = np.linalg.norm(other_mat - spurs_vec.reshape(1, -1), axis=1)
        compat_arr = 0.55 * ((cos_arr + 1.0) / 2.0) + 0.45 * (1.0 / (1.0 + euclid_arr))

        rows = []
        for idx, team in enumerate(other_teams):
            club_vec = other_mat[idx]
            pca_dist = np.nan
            if spurs_pca is not None and team in pca_df.index:
                club_pca = pca_df.loc[team, ["pca_1_centroid", "pca_2_centroid"]].to_numpy(dtype=float)
                pca_dist = float(np.linalg.norm(club_pca - spurs_pca))

            rows.append(
                {
                    "season": ref_season,
                    "reference_team": TARGET_TEAM,
                    "team": team,
                    "manager_24_25": KNOWN_MANAGERS_24_25.get(team, "Big-5 Club System"),
                    "euclidean_dist_z": round(float(euclid_arr[idx]), 4),
                    "cosine_similarity_z": round(float(cos_arr[idx]), 4),
                    "spurs_compat_score": round(float(compat_arr[idx]), 4),
                    "pca_2d_dist": round(pca_dist, 4) if not np.isnan(pca_dist) else None,
                    "n_active_metrics": len(active_metrics),
                    "top_shared_traits": _extract_top_shared_traits(
                        spurs_vec, club_vec, active_metrics
                    ),
                    "top_divergence_trait": _extract_top_divergence_trait(
                        spurs_vec, club_vec, active_metrics
                    ),
                }
            )

        recs_df = pd.DataFrame(rows)
        recs_df = recs_df.merge(club_meta, on="team", how="left")
        recs_df = recs_df.merge(minutes_df, on="team", how="left")

        # Player-level, league-normalized positional fit: match every Spurs player against each
        # Big-5 club's positional template (CB->CB, FB->FB, CM->CM, W_AM->W_AM, ST->ST),
        # weighted by minutes * (0.5 + talent_percentile), removing league tempo bias.
        p_long = con.execute(
            """
            SELECT player_id, team, league, pos_group, minutes, metric_name, metric_value
            FROM gold_season_metric_long
            WHERE season = ?
              AND metric_value IS NOT NULL
            """,
            [ref_season],
        ).df()
        p_long = p_long[p_long["metric_name"].isin(active_metrics)].copy()
        lp_stats = p_long.groupby(["league", "pos_group", "metric_name"])["metric_value"].agg(["mean", "std"]).reset_index()
        p_long = p_long.merge(lp_stats, on=["league", "pos_group", "metric_name"], how="left")
        p_long["z_lp"] = ((p_long["metric_value"] - p_long["mean"]) / p_long["std"].replace(0, np.nan)).fillna(0.0).clip(-3.5, 3.5)

        p_wide = p_long.pivot_table(
            index=["player_id", "team", "league", "pos_group", "minutes"],
            columns="metric_name",
            values="z_lp",
        ).reindex(columns=active_metrics).fillna(0.0).reset_index()

        spurs_p = p_wide[p_wide["team"] == TARGET_TEAM].copy()
        others_p = p_wide[p_wide["team"] != TARGET_TEAM].copy()

        tal_df = con.execute(
            """
            SELECT player_id, AVG(talent_percentile) AS talent_percentile
            FROM gold_player_fit_scores
            WHERE season = ? AND team = ?
            GROUP BY player_id
            """,
            [ref_season, TARGET_TEAM],
        ).df()
        spurs_p = spurs_p.merge(tal_df, on="player_id", how="left")
        spurs_p["talent_percentile"] = spurs_p["talent_percentile"].fillna(0.5)
        spurs_p["p_weight"] = spurs_p["minutes"] * (0.5 + spurs_p["talent_percentile"])
        spurs_p["is_high_talent"] = spurs_p["talent_percentile"] >= 0.50
        spurs_p["is_core_starter"] = (spurs_p["talent_percentile"] >= 0.50) | (spurs_p["minutes"] >= 1200.0)

        club_pos_vecs: dict[tuple[str, str], np.ndarray] = {}
        for (team_k, pos_k), grp in others_p.groupby(["team", "pos_group"]):
            w_arr = grp["minutes"].to_numpy(dtype=float)
            club_pos_vecs[(str(team_k), str(pos_k))] = np.average(
                grp[active_metrics].to_numpy(dtype=float), axis=0, weights=w_arr
            )

        pos_fit_rows = []
        for team_k in other_teams:
            cos_list: list[float] = []
            w_list: list[float] = []
            ht_cos_list: list[float] = []
            ht_w_list: list[float] = []
            core_cos_list: list[float] = []
            by_pos: dict[str, list[float]] = {}
            for _, sp in spurs_p.iterrows():
                pk = str(sp["pos_group"])
                if (team_k, pk) not in club_pos_vecs:
                    continue
                v_sp = sp[active_metrics].to_numpy(dtype=float)
                v_cl = club_pos_vecs[(team_k, pk)]
                denom = float(np.linalg.norm(v_sp) * np.linalg.norm(v_cl))
                c_val = float(np.dot(v_sp, v_cl) / denom) if denom > 1e-9 else 0.0
                cos_list.append(c_val)
                w_list.append(float(sp["p_weight"]))
                if bool(sp["is_high_talent"]):
                    ht_cos_list.append(c_val)
                    ht_w_list.append(float(sp["minutes"]))
                if bool(sp["is_core_starter"]):
                    core_cos_list.append(c_val)
                by_pos.setdefault(pk, []).append(c_val)

            full_cov = len(by_pos) >= 5
            line_means = [float(np.mean(by_pos[p])) for p in ("CB", "FB", "CM", "W_AM", "ST") if p in by_pos]
            min_line_fit = min(line_means) if line_means else 0.0
            n_core = len(core_cos_list)
            starters_boosted = sum(1 for c in core_cos_list if c >= 0.10)
            starters_clashed = sum(1 for c in core_cos_list if c <= -0.10)
            pl_fit = float(np.average(cos_list, weights=w_list)) if full_cov else None
            ht_fit = (
                float(np.average(ht_cos_list, weights=ht_w_list))
                if full_cov and ht_cos_list
                else None
            )
            tci = (
                float(
                    np.clip(
                        0.65 * (starters_clashed / max(n_core, 1))
                        + 0.35 * max(0.0, -min_line_fit),
                        0.0,
                        1.0,
                    )
                )
                if full_cov
                else None
            )
            combined_score = (
                float(0.65 * ((pl_fit + 1.0) / 2.0) + 0.35 * (1.0 - tci))
                if full_cov and pl_fit is not None and tci is not None
                else None
            )

            pos_fit_rows.append(
                {
                    "team": team_k,
                    "positions_covered": len(by_pos),
                    "player_level_pos_fit_cos": round(pl_fit, 4) if pl_fit is not None else None,
                    "high_talent_core_fit_cos": round(ht_fit, 4) if ht_fit is not None else None,
                    "n_core_starters": n_core if full_cov else None,
                    "starters_boosted": starters_boosted if full_cov else None,
                    "starters_clashed": starters_clashed if full_cov else None,
                    "transition_cost_index": round(tci, 4) if tci is not None else None,
                    "combined_manager_score": round(combined_score, 4) if combined_score is not None else None,
                    "cb_fit_cos": round(float(np.mean(by_pos["CB"])), 4) if "CB" in by_pos else None,
                    "fb_fit_cos": round(float(np.mean(by_pos["FB"])), 4) if "FB" in by_pos else None,
                    "cm_fit_cos": round(float(np.mean(by_pos["CM"])), 4) if "CM" in by_pos else None,
                    "wam_fit_cos": round(float(np.mean(by_pos["W_AM"])), 4) if "W_AM" in by_pos else None,
                    "st_fit_cos": round(float(np.mean(by_pos["ST"])), 4) if "ST" in by_pos else None,
                }
            )
        pos_fit_df = pd.DataFrame(pos_fit_rows)
        recs_df = recs_df.merge(pos_fit_df, on="team", how="left")

        recs_df = recs_df.sort_values(
            ["spurs_compat_score", "cosine_similarity_z", "team"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        n_clubs = len(recs_df)
        recs_df["compat_rank"] = np.arange(1, n_clubs + 1)
        recs_df["compat_percentile"] = np.round(
            1.0 - (recs_df["compat_rank"] - 1) / max(n_clubs, 1),
            4,
        )

        # Rank clubs with all 5 positional lines covered by player-level positional fit
        recs_df["player_level_rank"] = (
            recs_df["player_level_pos_fit_cos"]
            .rank(ascending=False, method="min")
            .astype("Int64")
        )
        recs_df["suggested_manager_rank"] = (
            recs_df["combined_manager_score"]
            .rank(ascending=False, method="min")
            .astype("Int64")
        )

        # Realistic candidate filtering & continuous realistic_rank (no gaps)
        rec_cfg = cfg.leagues.get("analytics", {}).get("recommender", {})
        excluded_managers_raw = rec_cfg.get("excluded_managers_realistic", {}) or {}
        excluded_managers: dict[str, str] = {
            str(k): str(v) for k, v in excluded_managers_raw.items()
        }

        recs_df["exclusion_reason"] = recs_df["manager_24_25"].map(
            lambda m: excluded_managers.get(str(m), "")
        )
        recs_df["is_realistic_candidate"] = (
            recs_df["suggested_manager_rank"].notna()
            & ~recs_df["manager_24_25"].isin(excluded_managers.keys())
        )

        # Sort first by full European rank order so realistic_rank preserves order with zero gaps
        recs_df = recs_df.sort_values(
            ["suggested_manager_rank", "player_level_rank", "compat_rank"],
            ascending=[True, True, True],
            na_position="last",
        ).reset_index(drop=True)

        recs_df["realistic_rank"] = pd.Series(pd.NA, index=recs_df.index, dtype="Int64")
        realistic_mask = recs_df["is_realistic_candidate"]
        n_realistic = int(realistic_mask.sum())
        if n_realistic > 0:
            recs_df.loc[realistic_mask, "realistic_rank"] = np.arange(1, n_realistic + 1)

        # Clean column ordering
        ordered_cols = [
            "suggested_manager_rank",
            "realistic_rank",
            "is_realistic_candidate",
            "exclusion_reason",
            "combined_manager_score",
            "player_level_rank",
            "player_level_pos_fit_cos",
            "high_talent_core_fit_cos",
            "transition_cost_index",
            "n_core_starters",
            "starters_boosted",
            "starters_clashed",
            "cb_fit_cos",
            "fb_fit_cos",
            "cm_fit_cos",
            "wam_fit_cos",
            "st_fit_cos",
            "positions_covered",
            "compat_rank",
            "compat_percentile",
            "season",
            "reference_team",
            "team",
            "league",
            "manager_24_25",
            "n_players",
            "total_minutes",
            "spurs_compat_score",
            "cosine_similarity_z",
            "euclidean_dist_z",
            "pca_2d_dist",
            "n_active_metrics",
            "top_shared_traits",
            "top_divergence_trait",
        ]
        recs_df = recs_df[ordered_cols]

        if write_to_db and not recs_df.empty:
            con.register("_tmp_manager_recs", recs_df)
            con.execute(
                "CREATE OR REPLACE TABLE gold_manager_recommendations AS SELECT * FROM _tmp_manager_recs"
            )
            con.unregister("_tmp_manager_recs")

            realistic_df = (
                recs_df[recs_df["is_realistic_candidate"]]
                .sort_values("realistic_rank", ascending=True)
                .reset_index(drop=True)
            )
            con.register("_tmp_manager_recs_realistic", realistic_df)
            con.execute(
                "CREATE OR REPLACE TABLE gold_manager_recommendations_realistic AS SELECT * FROM _tmp_manager_recs_realistic"
            )
            con.unregister("_tmp_manager_recs_realistic")
        return recs_df
    finally:
        con.close()
