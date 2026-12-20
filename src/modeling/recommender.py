"""Big-5 Scouting Engine: Quality Floor (Top 25%) + Dealbreaker Filter + Weighted k-NN & Cosine Similarity.

Produces Top-K 'Perfect Fit' recommendations per position (CB, FB, CM, W_AM, ST) for both:
  - Current scenario: What Roberto De Zerbi needs today
  - Counterfactual scenario: What Thomas Frank actually needed
"""

from __future__ import annotations

import re
import unicodedata

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

from src.config_loader import ProjectConfig, load_config

WINTER_2027_PRIORITY_ORDER: list[tuple[str, str]] = [
    ("CM", "Priority 1: Press-Resistant CM"),
    ("W_AM", "Priority 1: 1v1 Winger / AM"),
    ("FB", "Priority 2: Progressive Full-Back"),
    ("ST", "Priority 2: Link-Up Striker"),
    ("CB", "Depth: Ball-Playing CB"),
]

_EXPLICIT_SPURS_2427_NAMES: list[str] = [
    "Savinho",
    "Sávio",
    "Sávio Moreira de Oliveira",
    "Jan Paul van Hecke",
    "Mohammed Kudus",
    "Omar Marmoush",
    "Mateus Fernandes",
    "Sandro Tonali",
    "Andrew Robertson",
    "Conor Gallagher",
    "Marcos Senesi",
    "Xavi Simons",
    "João Palhinha",
    "Randal Kolo Muani",
    "Tosin Adarabioyo",
]

_CLUB_ALIASES: dict[str, str] = {
    "paris sg": "paris s g",
    "paris saint germain": "paris s g",
    "psg": "paris s g",
    "tottenham": "tottenham hotspur",
    "spurs": "tottenham hotspur",
    "man city": "manchester city",
    "fc bayern munich": "bayern munich",
    "fc bayern munchen": "bayern munich",
    "fc barcelona": "barcelona",
}


def _norm_name(text: str | float | None) -> str:
    """Normalize a player or club name: lowercase, accent-stripped, alphanumeric spaces."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).strip()
    if not s:
        return ""
    s = (
        s.replace("ß", "ss")
        .replace("ø", "o")
        .replace("Ø", "O")
        .replace("đ", "d")
        .replace("Đ", "D")
        .replace("ł", "l")
        .replace("Ł", "L")
    )
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-zA-Z0-9]+", " ", s).strip().lower()
    return s


def _norm_club(club: str | float | None) -> str:
    """Normalize club name and collapse common FBref / Big-5 aliases."""
    n = _norm_name(club)
    return _CLUB_ALIASES.get(n, n)


def _add_player_variants(target_set: set[str], raw_name: str | float | None) -> None:
    """Add normalized name and any parenthetical alias variants (e.g. 'Sávio (Savinho)')."""
    if raw_name is None or (isinstance(raw_name, float) and np.isnan(raw_name)):
        return
    s = str(raw_name).strip()
    if not s:
        return
    # Parenthetical aliases
    for inner in re.findall(r"\(([^)]+)\)", s):
        ni = _norm_name(inner)
        if ni:
            target_set.add(ni)
    outside = re.sub(r"\([^)]*\)", " ", s).strip()
    no = _norm_name(outside)
    if no:
        target_set.add(no)
    nf = _norm_name(s)
    if nf:
        target_set.add(nf)


def _build_spurs_exclusion_set(con: duckdb.DuckDBPyConnection) -> set[str]:
    """Dynamically collect normalized names of ALL Spurs players across 24/25, 25/26, 26/27."""
    excluded: set[str] = set()
    for name in _EXPLICIT_SPURS_2427_NAMES:
        _add_player_variants(excluded, name)

    queries = [
        """
        SELECT DISTINCT player_name, canonical_name
        FROM gold_player_fit_scores
        WHERE team = 'Tottenham Hotspur'
          AND season IN ('2024-2025', '2025-2026', '2026-2027')
        """,
        """
        SELECT DISTINCT player_name
        FROM gold_fpl_player_season
        WHERE team = 'Tottenham Hotspur'
          AND season IN ('2024-2025', '2025-2026', '2026-2027')
        """,
        """
        SELECT DISTINCT player_name
        FROM gold_de_zerbi_shrunk_scores
        WHERE team = 'Tottenham Hotspur'
        """,
        """
        SELECT DISTINCT player_name
        FROM gold_new_signings_2627_eval
        """,
    ]
    for q in queries:
        try:
            df_q = con.execute(q).df()
        except Exception:
            continue
        for col in df_q.columns:
            for val in df_q[col].dropna().tolist():
                _add_player_variants(excluded, val)

    return excluded


def _build_validation_note(row: pd.Series) -> str:
    """Build a concise human-readable note explaining the 25/26-26/27 out-of-sample validation."""
    notes: list[str] = []
    ga90 = float(row.get("ga_per_90_latest", 0.0) or 0.0)
    def_pct = float(row.get("def_intensity_pct", 0.0) or 0.0)
    sot_pct = float(row.get("sot_pct_rank", 0.0) or 0.0)
    gps_pct = float(row.get("gls_per_sot_pct", 0.0) or 0.0)
    fld_pct = float(row.get("fouls_won_pct", 0.0) or 0.0)
    latest_season = str(row.get("latest_radar_season", ""))

    if ga90 >= 0.30:
        notes.append(f"G+A/90={ga90:.2f}")
    if def_pct >= 0.45:
        notes.append(f"DefInt P{int(round(def_pct * 100))}")
    if sot_pct >= 0.45:
        notes.append(f"SoT% P{int(round(sot_pct * 100))}")
    if gps_pct >= 0.45:
        notes.append(f"G/SoT P{int(round(gps_pct * 100))}")
    if fld_pct >= 0.45:
        notes.append(f"FoulsWon P{int(round(fld_pct * 100))}")

    tag = latest_season.replace("20", "") if latest_season else "OOS"
    return f"{tag}: {', '.join(notes)}" if notes else f"{tag}: active"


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
    return str(cfg.leagues["season_totals_targets"]["scouting_reference_season"])


def _get_active_metrics(
    con: duckdb.DuckDBPyConnection,
    ref_season: str,
    min_coverage: float = 0.90,
) -> set[str]:
    """Return metrics with >= min_coverage non-null values and positive z_score_clipped stddev."""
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
        """,
        [ref_season, min_coverage],
    ).df()
    return set(df_active["metric_name"].astype(str).tolist())


def run_scouting_recommender(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> pd.DataFrame:
    """Run Quality Floor + Weighted k-NN recommender across the Big-5 European leagues."""
    cfg = cfg or load_config()
    rec_cfg = cfg.leagues["analytics"]["recommender"]
    top_k = max(6, int(rec_cfg["top_k_per_position"]))
    max_age = float(rec_cfg["max_age"])
    exclude_teams = set(rec_cfg.get("exclude_teams", ["Tottenham Hotspur"]))
    ideal_z = float(rec_cfg["ideal_z_target"])
    w_cos = float(rec_cfg["cosine_blend_weight"])
    w_knn = float(rec_cfg["knn_distance_weight"])

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        ref_season = _resolve_ref_season(con, cfg)
        active_metrics = _get_active_metrics(con, ref_season, min_coverage=0.90)

        # Load eligible Top-25% Quality Floor & non-vetoed players per manager from Gold
        candidates = con.execute(
            """
            SELECT
                player_id,
                player_name,
                team,
                league,
                season,
                pos_group,
                age,
                minutes,
                target_manager,
                talent_score,
                talent_percentile,
                tactical_fit_z,
                tactical_fit_cosine,
                tactical_fit_percentile,
                is_vetoed
            FROM gold_player_fit_scores
            WHERE season = ?
              AND passes_quality_floor = TRUE
              AND is_vetoed = FALSE
              AND age <= ?
            """,
            [ref_season, max_age],
        ).df()

        candidates = candidates[~candidates["team"].isin(exclude_teams)].copy()

        # Load positional Z-score matrix for the reference season (active metrics only)
        z_long = con.execute(
            """
            SELECT player_id, team, pos_group, metric_name, z_score_clipped
            FROM gold_season_metric_long
            WHERE season = ?
              AND metric_value IS NOT NULL
            """,
            [ref_season],
        ).df()

        if active_metrics:
            z_long = z_long[z_long["metric_name"].isin(active_metrics)].copy()

        z_wide = z_long.pivot_table(
            index=["player_id", "team", "pos_group"],
            columns="metric_name",
            values="z_score_clipped",
            aggfunc="mean",
        ).fillna(0.0)

        all_recs: list[pd.DataFrame] = []

        for manager, pos_profiles in cfg.tactical_profiles.items():
            for pos_group, metric_weights in pos_profiles.items():
                pool = candidates[
                    (candidates["target_manager"] == manager)
                    & (candidates["pos_group"] == pos_group)
                ].copy()
                if pool.empty:
                    continue

                # Dynamically intersect configured profile metrics with active non-null metrics
                metrics = [
                    m
                    for m in metric_weights.keys()
                    if m in active_metrics and m in z_wide.columns
                ]
                if not metrics:
                    continue

                raw_w = np.array([float(metric_weights[m]) for m in metrics], dtype=float)
                abs_w = np.abs(raw_w)
                if abs_w.sum() <= 0:
                    continue
                sqrt_w = np.sqrt(abs_w / np.maximum(abs_w.sum(), 1e-9))

                # Build player feature matrix aligned with pool rows
                keys = list(zip(pool["player_id"], pool["team"], pool["pos_group"]))
                mat = z_wide.reindex(keys)[metrics].fillna(0.0).to_numpy(dtype=float)

                # Weighted space for Euclidean k-NN against the ideal tactical archetype vector
                # Ideal vector has +ideal_z on positive traits and -ideal_z on penalized traits
                ideal_vec = np.sign(raw_w) * ideal_z
                mat_weighted = mat * sqrt_w
                ideal_weighted = (ideal_vec * sqrt_w).reshape(1, -1)

                # Fit scikit-learn NearestNeighbors on candidate pool
                n_neighbors = len(pool)
                nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
                nn.fit(mat_weighted)
                dists, indices = nn.kneighbors(ideal_weighted, n_neighbors=n_neighbors)

                # Map distances back to pool order
                dist_arr = np.empty(len(pool), dtype=float)
                dist_arr[indices[0]] = dists[0]

                # Weighted cosine similarity between candidate weighted vector and ideal weighted vector
                cos_arr = cosine_similarity(mat_weighted, ideal_weighted).reshape(-1)
                cos_01 = (cos_arr + 1.0) / 2.0

                # Convert Euclidean distance to [0, 1] proximity score
                knn_sim = 1.0 / (1.0 + dist_arr)

                # Final composite Scouting Perfect-Fit Score combining k-NN proximity, cosine, and talent
                composite = (
                    w_cos * cos_01
                    + w_knn * knn_sim
                    + 0.15 * pool["talent_percentile"].to_numpy(dtype=float)
                )

                pool["knn_distance"] = np.round(dist_arr, 4)
                pool["knn_proximity"] = np.round(knn_sim, 4)
                pool["weighted_cosine"] = np.round(cos_arr, 4)
                pool["perfect_fit_score"] = np.round(composite, 4)
                pool["n_active_metrics"] = len(metrics)
                pool["scenario"] = (
                    "Counterfactual: What Thomas Frank Needed"
                    if manager == "thomas_frank"
                    else "Current: What Roberto De Zerbi Needs Today"
                )

                top_slice = (
                    pool.sort_values("perfect_fit_score", ascending=False)
                    .head(top_k)
                    .copy()
                )
                top_slice["rank"] = np.arange(1, len(top_slice) + 1)
                all_recs.append(top_slice)

        recs_df = pd.concat(all_recs, ignore_index=True) if all_recs else pd.DataFrame()
        if write_to_db and not recs_df.empty:
            con.register("_tmp_recs", recs_df)
            con.execute(
                "CREATE OR REPLACE TABLE gold_scouting_recommendations AS SELECT * FROM _tmp_recs"
            )
            con.unregister("_tmp_recs")
        return recs_df
    finally:
        con.close()


def run_winter_2027_realistic_recommender(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> pd.DataFrame:
    """Realistic January 2027 transfer targets for Roberto De Zerbi at Spurs.

    Applies strict age (<= 27), selling-club realism, current/former Spurs exclusion
    (2024-25 through 2026-27), and out-of-sample Big-5 validation in 2025-26/2026-27
    using ``gold_european_radar_basic``, then runs the exact same Weighted k-NN +
    Weighted Cosine Similarity scorer against the ``roberto_de_zerbi`` 24/25 profiles.
    """
    cfg = cfg or load_config()
    rec_cfg = cfg.leagues["analytics"]["recommender"]
    top_k = max(5, int(rec_cfg.get("top_k_per_position", 5)))
    winter_max_age = float(rec_cfg.get("winter_2027_max_age", 27))
    exclude_teams = list(rec_cfg.get("exclude_teams", ["Tottenham Hotspur"]))
    unrealistic_clubs = list(rec_cfg.get("unrealistic_selling_clubs", []))
    banned_clubs_norm = {_norm_club(c) for c in (exclude_teams + unrealistic_clubs) if c}
    ideal_z = float(rec_cfg["ideal_z_target"])
    w_cos = float(rec_cfg["cosine_blend_weight"])
    w_knn = float(rec_cfg["knn_distance_weight"])

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        ref_season = _resolve_ref_season(con, cfg)
        active_metrics = _get_active_metrics(con, ref_season, min_coverage=0.90)

        spurs_excluded_names = _build_spurs_exclusion_set(con)

        # Load eligible Top-25% Quality Floor & non-vetoed De Zerbi candidates
        candidates = con.execute(
            """
            SELECT
                player_id,
                player_name,
                canonical_name,
                team AS team_2425,
                league AS league_2425,
                season,
                pos_group,
                age AS age_2425,
                minutes AS min_2425,
                target_manager,
                talent_score,
                talent_percentile,
                tactical_fit_z,
                tactical_fit_cosine,
                tactical_fit_percentile,
                is_vetoed
            FROM gold_player_fit_scores
            WHERE season = ?
              AND target_manager = 'roberto_de_zerbi'
              AND passes_quality_floor = TRUE
              AND is_vetoed = FALSE
              AND age <= ?
            """,
            [ref_season, winter_max_age],
        ).df()

        if candidates.empty:
            return pd.DataFrame()

        candidates["norm_name"] = candidates["player_name"].map(_norm_name)
        candidates["norm_canon"] = candidates["canonical_name"].map(_norm_name)
        candidates["norm_team_2425"] = candidates["team_2425"].map(_norm_club)

        # Exclude banned 24/25 clubs (exclude_teams ∪ unrealistic_selling_clubs)
        candidates = candidates[~candidates["norm_team_2425"].isin(banned_clubs_norm)].copy()
        # Exclude players who are/were on Spurs in 24/25-26/27
        candidates = candidates[
            ~candidates["norm_name"].isin(spurs_excluded_names)
            & ~candidates["norm_canon"].isin(spurs_excluded_names)
        ].copy()

        # Load out-of-sample 25/26 and 26/27 Big-5 validation rows
        radar = con.execute(
            """
            SELECT
                season,
                player_name,
                norm_name,
                squad,
                league,
                minutes,
                gls_per_90,
                ast_per_90,
                def_intensity_per_90,
                def_intensity_pct,
                sot_pct_rank,
                gls_per_sot_pct,
                fouls_won_pct
            FROM gold_european_radar_basic
            WHERE season IN ('2025-2026', '2026-2027')
            """
        ).df()

        radar["norm_key"] = radar["norm_name"].map(_norm_name)
        # Keep highest-minutes row per (norm_key, season)
        radar = (
            radar.sort_values(["norm_key", "season", "minutes"], ascending=[True, True, False])
            .drop_duplicates(subset=["norm_key", "season"], keep="first")
            .copy()
        )

        r2526 = radar[radar["season"] == "2025-2026"][
            ["norm_key", "squad", "league", "minutes", "gls_per_90", "ast_per_90",
             "def_intensity_per_90", "def_intensity_pct", "sot_pct_rank",
             "gls_per_sot_pct", "fouls_won_pct"]
        ].rename(
            columns={
                "squad": "squad_2526",
                "league": "league_2526",
                "minutes": "min_2526",
                "gls_per_90": "gls90_2526",
                "ast_per_90": "ast90_2526",
                "def_intensity_per_90": "def_int_2526",
                "def_intensity_pct": "def_pct_2526",
                "sot_pct_rank": "sot_pct_2526",
                "gls_per_sot_pct": "gps_pct_2526",
                "fouls_won_pct": "fld_pct_2526",
            }
        )
        r2627 = radar[radar["season"] == "2026-2027"][
            ["norm_key", "squad", "league", "minutes", "gls_per_90", "ast_per_90",
             "def_intensity_per_90", "def_intensity_pct", "sot_pct_rank",
             "gls_per_sot_pct", "fouls_won_pct"]
        ].rename(
            columns={
                "squad": "squad_2627",
                "league": "league_2627",
                "minutes": "min_2627",
                "gls_per_90": "gls90_2627",
                "ast_per_90": "ast90_2627",
                "def_intensity_per_90": "def_int_2627",
                "def_intensity_pct": "def_pct_2627",
                "sot_pct_rank": "sot_pct_2627",
                "gls_per_sot_pct": "gps_pct_2627",
                "fouls_won_pct": "fld_pct_2627",
            }
        )

        # Merge candidates with 25/26 and 26/27 out-of-sample radar data
        merged = candidates.merge(r2526, left_on="norm_name", right_on="norm_key", how="left")
        merged = merged.drop(columns=["norm_key"])
        merged = merged.merge(r2627, left_on="norm_name", right_on="norm_key", how="left")
        merged = merged.drop(columns=["norm_key"])

        # Require active in Big-5 in 25/26 or 26/27
        has_2627 = merged["squad_2627"].notna()
        has_2526 = merged["squad_2526"].notna()
        merged = merged[has_2627 | has_2526].copy()
        if merged.empty:
            return pd.DataFrame()

        # Resolve latest active season fields
        use_2627 = merged["squad_2627"].notna()
        merged["latest_radar_season"] = np.where(use_2627, "2026-2027", "2025-2026")
        merged["current_club_2627"] = np.where(use_2627, merged["squad_2627"], merged["squad_2526"])
        merged["league_current"] = np.where(use_2627, merged["league_2627"], merged["league_2526"])
        merged["ga_per_90_latest"] = np.where(
            use_2627,
            merged["gls90_2627"].fillna(0.0) + merged["ast90_2627"].fillna(0.0),
            merged["gls90_2526"].fillna(0.0) + merged["ast90_2526"].fillna(0.0),
        )
        merged["def_intensity_latest"] = np.where(
            use_2627,
            merged["def_int_2627"].fillna(0.0),
            merged["def_int_2526"].fillna(0.0),
        )
        merged["def_intensity_pct"] = np.where(
            use_2627,
            merged["def_pct_2627"].fillna(0.0),
            merged["def_pct_2526"].fillna(0.0),
        )
        merged["sot_pct_rank"] = np.where(
            use_2627,
            merged["sot_pct_2627"].fillna(0.0),
            merged["sot_pct_2526"].fillna(0.0),
        )
        merged["gls_per_sot_pct"] = np.where(
            use_2627,
            merged["gps_pct_2627"].fillna(0.0),
            merged["gps_pct_2526"].fillna(0.0),
        )
        merged["fouls_won_pct"] = np.where(
            use_2627,
            merged["fld_pct_2627"].fillna(0.0),
            merged["fld_pct_2526"].fillna(0.0),
        )

        # Exclude players who moved to Spurs or an unrealistic selling club in 25/26 or 26/27
        merged["norm_current_club"] = merged["current_club_2627"].map(_norm_club)
        merged = merged[~merged["norm_current_club"].isin(banned_clubs_norm)].copy()

        # Positive out-of-sample validation filter in latest active season
        oos_pass = (
            (merged["def_intensity_pct"] >= 0.45)
            | (merged["sot_pct_rank"] >= 0.45)
            | (merged["gls_per_sot_pct"] >= 0.45)
            | (merged["fouls_won_pct"] >= 0.45)
            | (merged["ga_per_90_latest"] >= 0.30)
        )
        merged = merged[oos_pass].copy()
        if merged.empty:
            return pd.DataFrame()

        # Load positional Z-score matrix for the reference season (active metrics only)
        z_long = con.execute(
            """
            SELECT player_id, team, pos_group, metric_name, z_score_clipped
            FROM gold_season_metric_long
            WHERE season = ?
              AND metric_value IS NOT NULL
            """,
            [ref_season],
        ).df()

        if active_metrics:
            z_long = z_long[z_long["metric_name"].isin(active_metrics)].copy()

        z_wide = z_long.pivot_table(
            index=["player_id", "team", "pos_group"],
            columns="metric_name",
            values="z_score_clipped",
            aggfunc="mean",
        ).fillna(0.0)

        dz_profiles = cfg.tactical_profiles.get("roberto_de_zerbi", {})
        all_recs: list[pd.DataFrame] = []

        for pos_group, winter_priority in WINTER_2027_PRIORITY_ORDER:
            metric_weights = dz_profiles.get(pos_group)
            if not metric_weights:
                continue
            pool = merged[merged["pos_group"] == pos_group].copy()
            if pool.empty:
                continue

            metrics = [
                m
                for m in metric_weights.keys()
                if m in active_metrics and m in z_wide.columns
            ]
            if not metrics:
                continue

            raw_w = np.array([float(metric_weights[m]) for m in metrics], dtype=float)
            abs_w = np.abs(raw_w)
            if abs_w.sum() <= 0:
                continue
            sqrt_w = np.sqrt(abs_w / np.maximum(abs_w.sum(), 1e-9))

            keys = list(zip(pool["player_id"], pool["team_2425"], pool["pos_group"]))
            mat = z_wide.reindex(keys)[metrics].fillna(0.0).to_numpy(dtype=float)

            ideal_vec = np.sign(raw_w) * ideal_z
            mat_weighted = mat * sqrt_w
            ideal_weighted = (ideal_vec * sqrt_w).reshape(1, -1)

            n_neighbors = len(pool)
            nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
            nn.fit(mat_weighted)
            dists, indices = nn.kneighbors(ideal_weighted, n_neighbors=n_neighbors)

            dist_arr = np.empty(len(pool), dtype=float)
            dist_arr[indices[0]] = dists[0]

            cos_arr = cosine_similarity(mat_weighted, ideal_weighted).reshape(-1)
            cos_01 = (cos_arr + 1.0) / 2.0
            knn_sim = 1.0 / (1.0 + dist_arr)

            composite = (
                w_cos * cos_01
                + w_knn * knn_sim
                + 0.15 * pool["talent_percentile"].to_numpy(dtype=float)
            )

            pool["winter_priority"] = winter_priority
            pool["weighted_cosine"] = np.round(cos_arr, 4)
            pool["perfect_fit_score"] = np.round(composite, 4)
            pool["ga_per_90_latest"] = np.round(pool["ga_per_90_latest"].astype(float), 3)
            pool["def_intensity_latest"] = np.round(pool["def_intensity_latest"].astype(float), 3)
            pool["min_2526"] = pool["min_2526"].fillna(0).astype("Int64")
            pool["min_2627"] = pool["min_2627"].fillna(0).astype("Int64")
            pool["validation_note"] = pool.apply(_build_validation_note, axis=1)

            # Deduplicate by norm_name keeping highest perfect_fit_score
            pool = pool.sort_values("perfect_fit_score", ascending=False).drop_duplicates(
                subset=["norm_name"], keep="first"
            )
            top_slice = pool.head(top_k).copy()
            top_slice["rank"] = np.arange(1, len(top_slice) + 1)
            all_recs.append(top_slice)

        if not all_recs:
            return pd.DataFrame()

        ordered_cols = [
            "winter_priority",
            "pos_group",
            "rank",
            "player_name",
            "team_2425",
            "current_club_2627",
            "league_current",
            "age_2425",
            "talent_percentile",
            "tactical_fit_percentile",
            "weighted_cosine",
            "perfect_fit_score",
            "min_2526",
            "min_2627",
            "ga_per_90_latest",
            "def_intensity_latest",
            "validation_note",
        ]
        out_df = pd.concat(all_recs, ignore_index=True)[ordered_cols]

        if write_to_db and not out_df.empty:
            con.register("_tmp_winter_recs", out_df)
            con.execute(
                "CREATE OR REPLACE TABLE gold_winter_2027_realistic_targets AS SELECT * FROM _tmp_winter_recs"
            )
            con.unregister("_tmp_winter_recs")
        return out_df
    finally:
        con.close()
