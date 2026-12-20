"""Predictive Ridge Regression & SHAP attribution for Thomas Frank system success.

Trains regularized linear models (`StandardScaler` + `RidgeCV`/`Ridge`) on Brentford
(2021-2022..2024-2025) using only dynamically selected metrics with 100% non-null,
non-constant coverage across all four Brentford seasons and Spurs 2024-2025.

Strict zero-leakage validation uses 5-fold `GroupKFold` grouped by unified player
identity (`canonical_name`), asserting zero overlap between train and validation
players in every fold. Exact SHAP values (`shap.LinearExplainer`) are computed for
every eligible Spurs 2024-2025 player.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config_loader import ProjectConfig, load_config

BRENTFORD_SEASONS = ("2021-2022", "2022-2023", "2023-2024", "2024-2025")
FPL_BRENTFORD_SEASONS = ("2022-2023", "2023-2024", "2024-2025")
MAX_SEASON_MINUTES = 3420.0
DEFAULT_ALPHA_GRID = np.logspace(-2, 4, 49)

_FPL_NAME_ALIASES = {
    "mads roerslev rasmussen": "mads roerslev",
    "yegor yarmoliuk": "yehor yarmoliuk",
    "yegor yarmolyuk": "yehor yarmoliuk",
}


def _normalize_name(name: str) -> str:
    """Normalize player names across FBref/Kaggle and FPL (including Nordic/Slavic chars)."""
    text = str(name)
    for src, dst in (("ø", "o"), ("Ø", "O"), ("ł", "l"), ("Ł", "L"), ("đ", "d"), ("Đ", "D"), ("ß", "ss")):
        text = text.replace(src, dst)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return _FPL_NAME_ALIASES.get(text, text)


def _select_common_features(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Dynamically select metrics with 100% non-null & non-constant coverage across Brentford 21/22-24/25 and Spurs 24/25."""
    df = con.execute(
        """
        WITH b AS (
            SELECT season, player_id
            FROM gold_season_eligible
            WHERE team = 'Brentford'
              AND season IN ('2021-2022', '2022-2023', '2023-2024', '2024-2025')
        ),
        s AS (
            SELECT season, player_id
            FROM gold_season_eligible
            WHERE team = 'Tottenham Hotspur'
              AND season = '2024-2025'
        ),
        counts AS (
            SELECT
                (SELECT COUNT(*) FROM b) AS n_b,
                (SELECT COUNT(*) FROM s) AS n_s
        )
        SELECT
            m.metric_name,
            SUM(CASE WHEN b.player_id IS NOT NULL AND m.z_score_clipped IS NOT NULL THEN 1 ELSE 0 END) AS b_nn,
            SUM(CASE WHEN s.player_id IS NOT NULL AND m.z_score_clipped IS NOT NULL THEN 1 ELSE 0 END) AS s_nn,
            COUNT(DISTINCT CASE WHEN b.player_id IS NOT NULL AND m.season = '2021-2022' THEN m.metric_value END) AS d21,
            COUNT(DISTINCT CASE WHEN b.player_id IS NOT NULL AND m.season = '2022-2023' THEN m.metric_value END) AS d22,
            COUNT(DISTINCT CASE WHEN b.player_id IS NOT NULL AND m.season = '2023-2024' THEN m.metric_value END) AS d23,
            COUNT(DISTINCT CASE WHEN b.player_id IS NOT NULL AND m.season = '2024-2025' THEN m.metric_value END) AS d24
        FROM gold_season_metric_long m
        LEFT JOIN b ON m.season = b.season AND m.player_id = b.player_id
        LEFT JOIN s ON m.season = s.season AND m.player_id = s.player_id
        WHERE b.player_id IS NOT NULL OR s.player_id IS NOT NULL
        GROUP BY m.metric_name
        HAVING b_nn = (SELECT n_b FROM counts)
           AND s_nn = (SELECT n_s FROM counts)
           AND d21 > 1 AND d22 > 1 AND d23 > 1 AND d24 > 1
        ORDER BY m.metric_name
        """
    ).df()
    features = df["metric_name"].astype(str).tolist()
    if not features:
        raise RuntimeError("No common non-null non-constant features found for Brentford 21/22-24/25 & Spurs 24/25.")
    return features


def _load_wide_matrix(
    con: duckdb.DuckDBPyConnection,
    team: str,
    seasons: tuple[str, ...],
    features: list[str],
) -> pd.DataFrame:
    """Pivot `gold_season_metric_long.z_score_clipped` into a wide player-season matrix."""
    season_placeholders = ", ".join(["?"] * len(seasons))
    feat_placeholders = ", ".join(["?"] * len(features))
    long_df = con.execute(
        f"""
        SELECT
            e.player_id,
            e.player_name,
            e.canonical_name,
            e.team,
            e.season,
            e.pos_group,
            e.minutes,
            m.metric_name,
            m.z_score_clipped
        FROM gold_season_eligible e
        JOIN gold_season_metric_long m
          ON e.player_id = m.player_id AND e.season = m.season
        WHERE e.team = ?
          AND e.season IN ({season_placeholders})
          AND m.metric_name IN ({feat_placeholders})
        """,
        [team, *seasons, *features],
    ).df()

    idx_cols = ["player_id", "player_name", "canonical_name", "team", "season", "pos_group", "minutes"]
    wide = (
        long_df.pivot_table(index=idx_cols, columns="metric_name", values="z_score_clipped", aggfunc="first")
        .reset_index()
    )
    wide.columns.name = None
    # Ensure exact feature ordering and no NaNs
    for f in features:
        if f not in wide.columns:
            raise RuntimeError(f"Missing expected feature '{f}' for {team} {seasons}.")
    wide["minutes_pct"] = np.minimum(1.0, wide["minutes"].astype(float) / MAX_SEASON_MINUTES)
    wide["norm_key"] = wide["canonical_name"].map(_normalize_name)
    return wide.sort_values(["season", "canonical_name"]).reset_index(drop=True)


def _evaluate_ridge_group_kfold(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    features: list[str],
    n_splits: int = 5,
    alpha_grid: np.ndarray = DEFAULT_ALPHA_GRID,
) -> dict[str, Any]:
    """Run strict zero-leakage GroupKFold CV for a StandardScaler + RidgeCV pipeline and fit final model."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.full(len(y), np.nan, dtype=float)
    fold_alphas: list[float] = []
    fold_leakage_counts: list[int] = []

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        train_groups = set(groups[train_idx].tolist())
        val_groups = set(groups[val_idx].tolist())
        overlap = train_groups & val_groups
        fold_leakage_counts.append(len(overlap))
        assert len(overlap) == 0, f"DATA LEAKAGE detected in fold {fold_idx}: overlapping players {sorted(overlap)}"

        # Inner GroupKFold for hyperparameter tuning strictly inside the training fold
        inner_n_splits = min(4, len(train_groups))
        inner_splits = list(GroupKFold(n_splits=inner_n_splits).split(X[train_idx], y[train_idx], groups=groups[train_idx]))

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=alpha_grid, cv=inner_splits)),
            ]
        )
        pipe.fit(X[train_idx], y[train_idx])
        fold_alphas.append(float(pipe.named_steps["ridge"].alpha_))
        oof_preds[val_idx] = pipe.predict(X[val_idx])

    assert not np.isnan(oof_preds).any(), "Missing out-of-fold predictions."

    r2 = float(r2_score(y, oof_preds))
    rmse = float(np.sqrt(mean_squared_error(y, oof_preds)))
    mae = float(mean_absolute_error(y, oof_preds))
    spearman_r = float(stats.spearmanr(y, oof_preds).statistic)

    # Fit final pipeline on full training set using the geometric mean of fold-selected alphas
    final_alpha = float(np.exp(np.mean(np.log(fold_alphas))))
    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=final_alpha)),
        ]
    )
    final_pipe.fit(X, y)

    coefs = {
        feat: round(float(c), 6)
        for feat, c in zip(features, final_pipe.named_steps["ridge"].coef_, strict=True)
    }

    return {
        "pipeline": final_pipe,
        "alpha": round(final_alpha, 4),
        "fold_alphas": [round(a, 4) for a in fold_alphas],
        "n_rows": int(len(y)),
        "n_groups": int(len(set(groups.tolist()))),
        "n_splits": int(n_splits),
        "zero_leakage_verified": all(c == 0 for c in fold_leakage_counts),
        "max_fold_player_overlap": int(max(fold_leakage_counts)),
        "cv_metrics": {
            "r2": round(r2, 4),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "spearman_r": round(spearman_r, 4),
        },
        "coefs": coefs,
        "oof_preds": oof_preds,
    }


def run_predictive_ridge_shap(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> dict[str, Any]:
    """Train Brentford Ridge models with zero-leakage GroupKFold and compute Spurs 24/25 SHAP values.

    Parameters
    ----------
    cfg:
        Loaded project configuration. Defaults to `load_config()`.
    write_to_db:
        When True, writes `gold_predictive_shap` to DuckDB.
        When False, opens DuckDB in `read_only=True` mode and returns the result dict only.
    """
    cfg = cfg or load_config()
    n_splits = int(cfg.leagues["analytics"]["lgbm"]["n_splits_group_kfold"])

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        features = _select_common_features(con)
        brentford_df = _load_wide_matrix(con, "Brentford", BRENTFORD_SEASONS, features)
        spurs_df = _load_wide_matrix(con, "Tottenham Hotspur", ("2024-2025",), features)

        # Join FPL bps_per_90 for Brentford 22/23-24/25 secondary model
        fpl_b = con.execute(
            """
            SELECT season, player_name, bps_per_90
            FROM gold_fpl_player_season
            WHERE team = 'Brentford'
              AND season IN ('2022-2023', '2023-2024', '2024-2025')
              AND minutes > 0
            """
        ).df()
        fpl_b["norm_key"] = fpl_b["player_name"].map(_normalize_name)
        fpl_b = fpl_b.drop_duplicates(subset=["season", "norm_key"], keep="first")

        brentford_df = brentford_df.merge(
            fpl_b[["season", "norm_key", "bps_per_90"]],
            on=["season", "norm_key"],
            how="left",
        )

        # Primary Ridge model: minutes_pct across all Brentford 21/22-24/25 player-seasons
        X_b = brentford_df[features].to_numpy(dtype=float)
        y_min = brentford_df["minutes_pct"].to_numpy(dtype=float)
        g_b = brentford_df["norm_key"].to_numpy(dtype=str)

        primary_res = _evaluate_ridge_group_kfold(X_b, y_min, g_b, features=features, n_splits=n_splits)

        # Secondary Ridge model: bps_per_90 across FPL-matched Brentford 22/23-24/25 player-seasons
        b_fpl_sub = brentford_df.dropna(subset=["bps_per_90"]).reset_index(drop=True)
        X_b_fpl = b_fpl_sub[features].to_numpy(dtype=float)
        y_bps = b_fpl_sub["bps_per_90"].to_numpy(dtype=float)
        g_b_fpl = b_fpl_sub["norm_key"].to_numpy(dtype=str)

        secondary_res = _evaluate_ridge_group_kfold(X_b_fpl, y_bps, g_b_fpl, features=features, n_splits=n_splits)

        # Evaluate both trained models on Spurs 2024-2025
        X_s = spurs_df[features].to_numpy(dtype=float)
        primary_pipe: Pipeline = primary_res["pipeline"]
        secondary_pipe: Pipeline = secondary_res["pipeline"]

        X_b_scaled = primary_pipe.named_steps["scaler"].transform(X_b)
        X_s_scaled = primary_pipe.named_steps["scaler"].transform(X_s)

        pred_frank_success = primary_pipe.predict(X_s)
        pred_frank_bps = secondary_pipe.predict(X_s)

        # Exact SHAP values from the linear Ridge model
        explainer = shap.LinearExplainer(primary_pipe.named_steps["ridge"], X_b_scaled)
        shap_vals = explainer.shap_values(X_s_scaled)
        base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

        # Build output DataFrame for Spurs 24/25
        shap_rows: list[dict[str, Any]] = []
        for i, row in spurs_df.iterrows():
            sv = shap_vals[i]
            pos_idx = int(np.argmax(sv))
            neg_idx = int(np.argmin(sv))

            rec: dict[str, Any] = {
                "player_id": str(row["player_id"]),
                "player_name": str(row["player_name"]),
                "canonical_name": str(row["canonical_name"]),
                "team": str(row["team"]),
                "season": str(row["season"]),
                "pos_group": str(row["pos_group"]),
                "minutes": round(float(row["minutes"]), 1),
                "actual_minutes_pct": round(float(row["minutes_pct"]), 4),
                "pred_frank_success": round(float(pred_frank_success[i]), 4),
                "pred_frank_bps_per_90": round(float(pred_frank_bps[i]), 4),
                "shap_base_value": round(base_value, 4),
                "top_positive_feature": features[pos_idx],
                "top_positive_shap": round(float(sv[pos_idx]), 4),
                "top_negative_feature": features[neg_idx],
                "top_negative_shap": round(float(sv[neg_idx]), 4),
            }
            for j, feat in enumerate(features):
                rec[f"shap_{feat}"] = round(float(sv[j]), 5)
            shap_rows.append(rec)

        spurs_shap_df = (
            pd.DataFrame(shap_rows)
            .sort_values("pred_frank_success", ascending=False)
            .reset_index(drop=True)
        )

        # Sanity check: exact additivity of LinearExplainer SHAP values
        max_add_err = float(
            np.max(np.abs((base_value + shap_vals.sum(axis=1)) - pred_frank_success))
        )
        assert max_add_err < 1e-4, f"SHAP additivity check failed (max_err={max_add_err})"

        if write_to_db:
            con.register("_tmp_predictive_shap", spurs_shap_df)
            con.execute("CREATE OR REPLACE TABLE gold_predictive_shap AS SELECT * FROM _tmp_predictive_shap")
            con.unregister("_tmp_predictive_shap")

        return {
            "features": features,
            "n_features": len(features),
            "n_splits": n_splits,
            "zero_leakage_verified": bool(
                primary_res["zero_leakage_verified"] and secondary_res["zero_leakage_verified"]
            ),
            "shap_max_additivity_error": round(max_add_err, 8),
            "primary_model": {
                "target": "minutes_pct",
                **{k: v for k, v in primary_res.items() if k not in ("pipeline", "oof_preds")},
            },
            "secondary_model": {
                "target": "bps_per_90",
                **{k: v for k, v in secondary_res.items() if k not in ("pipeline", "oof_preds")},
            },
            "spurs_shap": spurs_shap_df,
        }
    finally:
        con.close()
