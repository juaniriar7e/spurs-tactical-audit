"""Unsupervised tactical archetyping using PCA (+ optional UMAP) and BIC-selected GMM.

Computes player tactical clusters for the 2024-2025 Big-5 baseline season using positional
clipped Z-scores of all metrics with >=90% non-null coverage, and quantifies the geometric
distance between the Tottenham Hotspur and Brentford squad centroids relative to all
Premier League club pairs.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine as cosine_dist
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from src.config_loader import ProjectConfig, load_config

MIN_METRIC_COVERAGE = 0.90
MIN_Z_STD = 1e-6


def _safe_val(centroid: pd.Series, col: str) -> float:
    return float(centroid[col]) if col in centroid.index else 0.0


def _label_archetype(centroid: pd.Series) -> str:
    """Assign a human-readable tactical archetype label from cluster centroid Z-values."""
    dz_score = (
        _safe_val(centroid, "pass_cmp_pct")
        + _safe_val(centroid, "passes_into_final_third_per_90")
        + _safe_val(centroid, "progressive_carries_per_100_touches")
        + _safe_val(centroid, "progressive_passes_per_100_touches")
        - _safe_val(centroid, "clearances_per_90")
    )
    frank_score = (
        _safe_val(centroid, "aerial_duels_won_pct")
        + _safe_val(centroid, "def_3rd_tackles_per_90")
        + _safe_val(centroid, "clearances_per_90")
        + _safe_val(centroid, "crosses_into_pa_per_90")
    )
    attack_score = (
        _safe_val(centroid, "npxg_per_100_touches")
        + _safe_val(centroid, "sca_per_90")
        + _safe_val(centroid, "sca_per_100_touches")
    )
    press_score = (
        _safe_val(centroid, "att_3rd_tackles_per_90")
        + _safe_val(centroid, "defensive_actions_per_90")
        + _safe_val(centroid, "progressive_carries_per_90")
    )

    if dz_score >= max(frank_score, attack_score) and dz_score > 0.6:
        return "Associative Press-Resistant (De Zerbi Archetype)"
    if frank_score >= max(dz_score, attack_score) and frank_score > 0.6:
        return "Direct Aerial & Low-Block Specialist (Frank Archetype)"
    if attack_score > 0.8 and _safe_val(centroid, "take_on_success_pct") > 0.2:
        return "Explosive 1v1 Final-Third Creator"
    if attack_score > 0.6:
        return "Box Finisher / Penalty-Area Threat"
    if press_score > 0.8:
        return "High-Pressing Transition Runner"
    if _safe_val(centroid, "def_3rd_tackles_per_90") > 0.3:
        return "Hybrid Transition / Ball-Winning Utility"
    return "Balanced Possession Contributor"


def _compute_centroid(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if weights is None or np.sum(weights) <= 0:
        return np.mean(values, axis=0)
    return np.average(values, axis=0, weights=weights)


def _safe_cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        return 1.0
    return float(cosine_dist(u, v))


def _compute_pl_pair_distances(
    pl_df: pd.DataFrame,
    z_matrix: np.ndarray,
    pca2d: np.ndarray,
) -> pd.DataFrame:
    """Compute pairwise centroid distances across all Premier League clubs."""
    teams = sorted(pl_df["team"].unique())
    idx_map = {t: np.where(pl_df["team"].to_numpy() == t)[0] for t in teams}
    minutes = pl_df["minutes"].fillna(0.0).to_numpy(dtype=float)

    w_z_centroids: dict[str, np.ndarray] = {}
    u_z_centroids: dict[str, np.ndarray] = {}
    w_p_centroids: dict[str, np.ndarray] = {}
    u_p_centroids: dict[str, np.ndarray] = {}

    for t in teams:
        idx = idx_map[t]
        w = minutes[idx]
        w_z_centroids[t] = _compute_centroid(z_matrix[idx], w)
        u_z_centroids[t] = _compute_centroid(z_matrix[idx], None)
        w_p_centroids[t] = _compute_centroid(pca2d[idx], w)
        u_p_centroids[t] = _compute_centroid(pca2d[idx], None)

    rows: list[dict[str, Any]] = []
    for t1, t2 in combinations(teams, 2):
        rows.append(
            {
                "team_a": t1,
                "team_b": t2,
                "euclidean_z_weighted": float(np.linalg.norm(w_z_centroids[t1] - w_z_centroids[t2])),
                "euclidean_z_unweighted": float(np.linalg.norm(u_z_centroids[t1] - u_z_centroids[t2])),
                "euclidean_pca2d_weighted": float(np.linalg.norm(w_p_centroids[t1] - w_p_centroids[t2])),
                "euclidean_pca2d_unweighted": float(np.linalg.norm(u_p_centroids[t1] - u_p_centroids[t2])),
                "cosine_z_weighted": _safe_cosine_distance(w_z_centroids[t1], w_z_centroids[t2]),
                "cosine_z_unweighted": _safe_cosine_distance(u_z_centroids[t1], u_z_centroids[t2]),
                "is_spurs_vs_brentford": {t1, t2} == {"Tottenham Hotspur", "Brentford"},
            }
        )

    dist_df = pd.DataFrame(rows)
    for col in [
        "euclidean_z_weighted",
        "euclidean_z_unweighted",
        "euclidean_pca2d_weighted",
        "euclidean_pca2d_unweighted",
        "cosine_z_weighted",
        "cosine_z_unweighted",
    ]:
        # rank 1 = closest / most similar, N = farthest / most distant
        dist_df[f"{col}_rank"] = dist_df[col].rank(method="min", ascending=True).astype(int)
        dist_df[f"{col}_pct_more_distant"] = dist_df[col].rank(pct=True, ascending=True).round(4)

    return dist_df.sort_values("euclidean_z_weighted", ascending=False).reset_index(drop=True)


def run_tactical_clustering(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> dict[str, Any]:
    """Fit PCA (+ optional UMAP) and BIC-selected GMM over 2024-2025 Big-5 players.

    Args:
        cfg: Optional pre-loaded ProjectConfig.
        write_to_db: When True, opens DuckDB in read-write mode and writes
            `gold_player_clusters` and `gold_club_centroid_distances`. When False,
            opens DuckDB with `read_only=True` and performs no writes.
    """
    cfg = cfg or load_config()
    cl_cfg = cfg.leagues["analytics"]["clustering"]
    season = str(cfg.leagues["season_totals_targets"]["baseline_season"])  # 2024-2025
    n_pca = int(cl_cfg["n_pca_components"])
    k_min = int(cl_cfg["gmm_k_min"])
    k_max = int(cl_cfg["gmm_k_max"])
    cov_type = str(cl_cfg["covariance_type"])

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        # 1. Identify active metrics with >=90% non-null metric_value coverage & non-zero Z std
        cov_df = con.execute(
            """
            SELECT
                metric_name,
                COUNT(*) AS total_rows,
                COUNT(metric_value) AS non_null_val,
                CAST(COUNT(metric_value) AS DOUBLE) / COUNT(*) AS coverage,
                STDDEV(z_score_clipped) AS z_std
            FROM gold_season_metric_long
            WHERE season = ?
            GROUP BY metric_name
            ORDER BY metric_name
            """,
            [season],
        ).df()

        active_metrics = cov_df[
            (cov_df["coverage"] >= MIN_METRIC_COVERAGE)
            & (cov_df["z_std"].fillna(0.0) > MIN_Z_STD)
        ]["metric_name"].tolist()

        if not active_metrics:
            raise RuntimeError(f"No metrics met coverage >= {MIN_METRIC_COVERAGE} for season {season}.")

        # 2. Pivot positional z_score_clipped for the baseline Big-5 season
        placeholders = ", ".join(["?"] * len(active_metrics))
        long_df = con.execute(
            f"""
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
                metric_name,
                z_score_clipped
            FROM gold_season_metric_long
            WHERE season = ?
              AND metric_name IN ({placeholders})
            """,
            [season, *active_metrics],
        ).df()

        if long_df.empty:
            raise RuntimeError(f"No player metric rows found for season {season}.")

        meta_cols = [
            "player_id",
            "player_name",
            "canonical_name",
            "team",
            "league",
            "season",
            "pos_group",
            "age",
            "minutes",
        ]
        pivot_df = long_df.pivot_table(
            index=meta_cols,
            columns="metric_name",
            values="z_score_clipped",
            aggfunc="first",
        ).reset_index()

        # Ensure deterministic feature column order and impute any rare NaNs with 0.0 (positional mean)
        pivot_df[active_metrics] = pivot_df[active_metrics].fillna(0.0)
        z_matrix = pivot_df[active_metrics].to_numpy(dtype=float)

        # 3. PCA (+ optional UMAP 2D embedding)
        pca = PCA(n_components=min(n_pca, z_matrix.shape[1]), random_state=cfg.random_seed)
        x_pca = pca.fit_transform(z_matrix)
        pca2d = x_pca[:, :2]

        embedding_method = "PCA"
        emb_2d = pca2d
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=20,
                min_dist=0.15,
                random_state=cfg.random_seed,
            )
            emb_2d = reducer.fit_transform(x_pca)
            embedding_method = "UMAP"
        except ImportError:
            pass

        # 4. BIC model selection for Gaussian Mixture Model
        best_bic = np.inf
        best_gmm: GaussianMixture | None = None
        bic_scores: dict[int, float] = {}
        for k in range(k_min, k_max + 1):
            gmm = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                n_init=5,
                random_state=cfg.random_seed,
            )
            gmm.fit(x_pca)
            bic = float(gmm.bic(x_pca))
            bic_scores[k] = round(bic, 2)
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm

        assert best_gmm is not None
        clusters = best_gmm.predict(x_pca)
        max_probs = best_gmm.predict_proba(x_pca).max(axis=1)

        # Label each cluster from positional Z-score centroids
        z_frame = pd.DataFrame(z_matrix, columns=active_metrics)
        z_frame["cluster_id"] = clusters
        centroids = z_frame.groupby("cluster_id")[active_metrics].mean()
        label_map = {int(cid): _label_archetype(centroids.loc[cid]) for cid in centroids.index}

        # 5. Compute Spurs & Brentford centroid distances across Premier League
        spurs_mask = (pivot_df["team"] == "Tottenham Hotspur").to_numpy()
        brent_mask = (pivot_df["team"] == "Brentford").to_numpy()
        minutes_arr = pivot_df["minutes"].fillna(0.0).to_numpy(dtype=float)

        spurs_z_w = _compute_centroid(z_matrix[spurs_mask], minutes_arr[spurs_mask])
        brent_z_w = _compute_centroid(z_matrix[brent_mask], minutes_arr[brent_mask])
        spurs_p_w = _compute_centroid(pca2d[spurs_mask], minutes_arr[spurs_mask])
        brent_p_w = _compute_centroid(pca2d[brent_mask], minutes_arr[brent_mask])

        dist_to_spurs_z = np.linalg.norm(z_matrix - spurs_z_w, axis=1)
        dist_to_brent_z = np.linalg.norm(z_matrix - brent_z_w, axis=1)
        dist_to_spurs_p = np.linalg.norm(pca2d - spurs_p_w, axis=1)
        dist_to_brent_p = np.linalg.norm(pca2d - brent_p_w, axis=1)

        pl_mask = (pivot_df["league"] == "ENG-Premier League").to_numpy()
        pl_dist_df = _compute_pl_pair_distances(
            pivot_df.loc[pl_mask].reset_index(drop=True),
            z_matrix[pl_mask],
            pca2d[pl_mask],
        )
        svb_row = pl_dist_df[pl_dist_df["is_spurs_vs_brentford"]].iloc[0]
        n_pl_pairs = int(len(pl_dist_df))

        # Top differing metrics between Spurs and Brentford weighted centroids
        centroid_diff = pd.Series(spurs_z_w - brent_z_w, index=active_metrics)
        top_spurs_higher = centroid_diff.sort_values(ascending=False).head(5).round(4).to_dict()
        top_brent_higher = centroid_diff.sort_values(ascending=True).head(5).round(4).to_dict()

        out_df = pd.DataFrame(
            {
                "player_id": pivot_df["player_id"],
                "player_name": pivot_df["player_name"],
                "canonical_name": pivot_df["canonical_name"],
                "team": pivot_df["team"],
                "league": pivot_df["league"],
                "season": pivot_df["season"],
                "pos_group": pivot_df["pos_group"],
                "age": pivot_df["age"],
                "minutes": pivot_df["minutes"],
                "cluster_id": clusters.astype(int),
                "cluster_label": [label_map[int(c)] for c in clusters],
                "cluster_confidence": np.round(max_probs, 4),
                "pca_1": np.round(x_pca[:, 0], 4),
                "pca_2": np.round(x_pca[:, 1], 4),
                "emb_x": np.round(emb_2d[:, 0], 4),
                "emb_y": np.round(emb_2d[:, 1], 4),
                "embedding_method": embedding_method,
                "dist_to_spurs_centroid": np.round(dist_to_spurs_z, 4),
                "dist_to_brentford_centroid": np.round(dist_to_brent_z, 4),
                "dist_to_spurs_pca2d": np.round(dist_to_spurs_p, 4),
                "dist_to_brentford_pca2d": np.round(dist_to_brent_p, 4),
            }
        )

        if write_to_db:
            con.register("_tmp_clusters", out_df)
            con.execute("CREATE OR REPLACE TABLE gold_player_clusters AS SELECT * FROM _tmp_clusters")
            con.unregister("_tmp_clusters")

            con.register("_tmp_club_dists", pl_dist_df)
            con.execute("CREATE OR REPLACE TABLE gold_club_centroid_distances AS SELECT * FROM _tmp_club_dists")
            con.unregister("_tmp_club_dists")

        cluster_counts = (
            out_df.groupby(["cluster_id", "cluster_label"]).size().reset_index(name="n_players")
        )

        return {
            "season": season,
            "write_to_db": write_to_db,
            "n_players": int(len(out_df)),
            "n_features": int(len(active_metrics)),
            "features_used": active_metrics,
            "best_k": int(best_gmm.n_components),
            "bic_scores": bic_scores,
            "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "pca_cumulative_variance": round(float(np.sum(pca.explained_variance_ratio_)), 4),
            "embedding_method": embedding_method,
            "cluster_labels": label_map,
            "cluster_sizes": cluster_counts.to_dict(orient="records"),
            "spurs_vs_brentford": {
                "n_spurs_players": int(spurs_mask.sum()),
                "n_brentford_players": int(brent_mask.sum()),
                "n_pl_pairs": n_pl_pairs,
                "euclidean_z_weighted": round(float(svb_row["euclidean_z_weighted"]), 4),
                "euclidean_z_weighted_rank": int(svb_row["euclidean_z_weighted_rank"]),
                "euclidean_z_unweighted": round(float(svb_row["euclidean_z_unweighted"]), 4),
                "euclidean_z_unweighted_rank": int(svb_row["euclidean_z_unweighted_rank"]),
                "euclidean_pca2d_weighted": round(float(svb_row["euclidean_pca2d_weighted"]), 4),
                "euclidean_pca2d_weighted_rank": int(svb_row["euclidean_pca2d_weighted_rank"]),
                "euclidean_pca2d_unweighted": round(float(svb_row["euclidean_pca2d_unweighted"]), 4),
                "euclidean_pca2d_unweighted_rank": int(svb_row["euclidean_pca2d_unweighted_rank"]),
                "cosine_z_weighted": round(float(svb_row["cosine_z_weighted"]), 4),
                "cosine_z_weighted_rank": int(svb_row["cosine_z_weighted_rank"]),
                "cosine_z_unweighted": round(float(svb_row["cosine_z_unweighted"]), 4),
                "cosine_z_unweighted_rank": int(svb_row["cosine_z_unweighted_rank"]),
                "top_metrics_spurs_higher_than_brentford": top_spurs_higher,
                "top_metrics_brentford_higher_than_spurs": top_brent_higher,
            },
            "pl_pair_rankings": {
                "farthest_5_pairs_euclidean_z_weighted": pl_dist_df.head(5)[
                    ["team_a", "team_b", "euclidean_z_weighted", "euclidean_z_weighted_rank", "cosine_z_weighted"]
                ].to_dict(orient="records"),
                "closest_5_pairs_euclidean_z_weighted": pl_dist_df.tail(5).sort_values("euclidean_z_weighted")[
                    ["team_a", "team_b", "euclidean_z_weighted", "euclidean_z_weighted_rank", "cosine_z_weighted"]
                ].to_dict(orient="records"),
                "summary_stats_euclidean_z_weighted": {
                    "min": round(float(pl_dist_df["euclidean_z_weighted"].min()), 4),
                    "median": round(float(pl_dist_df["euclidean_z_weighted"].median()), 4),
                    "mean": round(float(pl_dist_df["euclidean_z_weighted"].mean()), 4),
                    "max": round(float(pl_dist_df["euclidean_z_weighted"].max()), 4),
                },
            },
        }
    finally:
        con.close()
