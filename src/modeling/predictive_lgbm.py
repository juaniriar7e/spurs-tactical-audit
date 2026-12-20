"""Predictive LightGBM + SHAP Autopsy of Thomas Frank's Tactical Fit.

Methodology (Strict Anti-Leakage):
  1. Train EXCLUSIVELY on Brentford match logs (2021/22 - 2024/25) under Thomas Frank.
  2. Validate via GroupKFold grouped strictly by `player_id` so the model CANNOT memorize
     individual players and must learn generalizable tactical-fit patterns.
  3. Compute SHAP values (TreeExplainer) to explain which tactical traits drive success/failure
     in Thomas Frank's system.
  4. Apply the Brentford-trained model EX-ANTE to Spurs 2024/25 (Postecoglou baseline) to prove
     the 2025/26 structural collapse was predictable BEFORE hiring Frank.
  5. Validate ex-ante player-level predictions against ACTUAL Spurs 2025/26 performance!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from src.config_loader import ProjectConfig, load_config

LGBM_FEATURES = [
    "is_home",
    "minutes",
    "pass_cmp_pct",
    "short_pass_cmp_pct",
    "short_pass_pct",
    "long_pass_pct_of_total",
    "long_pass_att_per_90",
    "progressive_passes_per_100_touches",
    "progressive_carries_per_100_touches",
    "progressive_passes_received_per_90",
    "tackles_won_pct",
    "def_3rd_tackles_per_90",
    "att_3rd_tackles_per_90",
    "clearances_per_90",
    "defensive_actions_per_90",
    "aerial_duels_won_pct",
    "take_on_success_pct",
    "miscontrols_dispossessed_per_100_touches",
    "sca_per_100_touches",
    "sca_live_pass_per_90",
    "sca_dead_ball_per_90",
    "crosses_into_pa_per_90",
    "crosses_per_100_touches",
    "mid_3rd_touches_pct",
    "touches_att_pen_per_90",
    "npxg_per_100_touches",
    "xg_buildup_per_90",
    "talent_score_match",
    "pos_code",
]

POS_TO_CODE = {"CB": 0, "FB": 1, "CM": 2, "W_AM": 3, "ST": 4}


@dataclass
class LGBMAutopsyResult:
    """Bundled model artifacts, CV metrics, Spurs validation, and SHAP arrays."""

    cv_metrics: dict[str, float]
    spurs_validation: dict[str, Any]
    player_autopsy_df: pd.DataFrame
    shap_summary_df: pd.DataFrame
    spurs_24_25_features: pd.DataFrame
    spurs_24_25_shap_values: np.ndarray
    shap_base_value: float
    feature_names: list[str]


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["pos_code"] = out["pos_group"].map(POS_TO_CODE).fillna(2).astype(int)
    for col in LGBM_FEATURES:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(out[col].median() if out[col].notna().any() else 0.0)
    return out


def run_frank_lgbm_autopsy(cfg: ProjectConfig | None = None) -> LGBMAutopsyResult:
    """Train LightGBM on Brentford (GroupKFold by player_id), compute SHAP, and validate on Spurs."""
    cfg = cfg or load_config()
    lgb_cfg = cfg.leagues["analytics"]["lgbm"]

    con = duckdb.connect(str(cfg.duckdb_path))
    try:
        brentford_df = con.execute(
            """
            SELECT *
            FROM gold_match_scores
            WHERE era_role = 'train_frank'
            ORDER BY match_date, player_id
            """
        ).df()

        spurs_24_25_df = con.execute(
            """
            SELECT *
            FROM gold_match_scores
            WHERE era_role = 'baseline_spurs'
            ORDER BY match_date, player_id
            """
        ).df()

        spurs_25_26_df = con.execute(
            """
            SELECT *
            FROM gold_match_scores
            WHERE era_role = 'autopsy_spurs_frank'
            ORDER BY match_date, player_id
            """
        ).df()

        brentford_df = _prepare_features(brentford_df)
        spurs_24_25_df = _prepare_features(spurs_24_25_df)
        spurs_25_26_df = _prepare_features(spurs_25_26_df)

        X_train = brentford_df[LGBM_FEATURES]
        y_train = brentford_df["match_performance_rating"].to_numpy(dtype=float)
        groups = brentford_df["player_id"].to_numpy()

        n_unique_players = len(np.unique(groups))
        n_splits = min(int(lgb_cfg["n_splits_group_kfold"]), max(2, n_unique_players))
        gkf = GroupKFold(n_splits=n_splits)

        model_params = {
            "n_estimators": int(lgb_cfg["n_estimators"]),
            "learning_rate": float(lgb_cfg["learning_rate"]),
            "num_leaves": int(lgb_cfg["num_leaves"]),
            "min_child_samples": int(lgb_cfg["min_child_samples"]),
            "subsample": float(lgb_cfg["subsample"]),
            "subsample_freq": 1,
            "colsample_bytree": float(lgb_cfg["colsample_bytree"]),
            "reg_alpha": float(lgb_cfg["reg_alpha"]),
            "reg_lambda": float(lgb_cfg["reg_lambda"]),
            "random_state": cfg.random_seed,
            "verbose": -1,
            "n_jobs": 1,
        }

        oof_preds = np.zeros(len(brentford_df), dtype=float)
        for tr_idx, va_idx in gkf.split(X_train, y_train, groups=groups):
            fold_model = lgb.LGBMRegressor(**model_params)
            fold_model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            oof_preds[va_idx] = fold_model.predict(X_train.iloc[va_idx])

        cv_rmse = float(root_mean_squared_error(y_train, oof_preds))
        cv_mae = float(mean_absolute_error(y_train, oof_preds))
        cv_r2 = float(r2_score(y_train, oof_preds))
        cv_spearman = float(spearmanr(y_train, oof_preds).statistic)

        # Fit final model on all Brentford match logs
        final_model = lgb.LGBMRegressor(**model_params)
        final_model.fit(X_train, y_train)

        # Predict ex-ante on Spurs 2024/25 (BEFORE Frank arrived)
        spurs_24_25_df["pred_frank_perf"] = final_model.predict(spurs_24_25_df[LGBM_FEATURES])
        # Also predict on Spurs 2025/26 match logs
        spurs_25_26_df["pred_frank_perf"] = final_model.predict(spurs_25_26_df[LGBM_FEATURES])

        # Player-level aggregation: Ex-ante prediction (from 24/25) vs Actual Spurs 25/26 under Frank!
        pred_24_25 = (
            spurs_24_25_df.groupby(["player_id", "player_name", "pos_group"], as_index=False)
            .agg(
                baseline_24_25_perf=("match_performance_rating", "mean"),
                ex_ante_pred_frank_perf=("pred_frank_perf", "mean"),
                matches_24_25=("match_id", "count"),
            )
        )
        actual_25_26 = (
            spurs_25_26_df.groupby(["player_id"], as_index=False)
            .agg(
                actual_25_26_frank_perf=("match_performance_rating", "mean"),
                in_season_pred_frank_perf=("pred_frank_perf", "mean"),
                matches_25_26=("match_id", "count"),
            )
        )

        autopsy_df = pred_24_25.merge(actual_25_26, on="player_id", how="inner")
        autopsy_df["predicted_drop_vs_baseline"] = (
            autopsy_df["ex_ante_pred_frank_perf"] - autopsy_df["baseline_24_25_perf"]
        )
        autopsy_df["actual_drop_vs_baseline"] = (
            autopsy_df["actual_25_26_frank_perf"] - autopsy_df["baseline_24_25_perf"]
        )
        autopsy_df = autopsy_df.sort_values("ex_ante_pred_frank_perf", ascending=True).reset_index(drop=True)

        # Cross-season validation metrics (Ex-ante 24/25 predictions vs Actual 25/26 outcomes)
        val_spearman = float(
            spearmanr(
                autopsy_df["ex_ante_pred_frank_perf"],
                autopsy_df["actual_25_26_frank_perf"],
            ).statistic
        )
        val_pearson = float(
            pearsonr(
                autopsy_df["ex_ante_pred_frank_perf"],
                autopsy_df["actual_25_26_frank_perf"],
            ).statistic
        )
        val_mae = float(
            mean_absolute_error(
                autopsy_df["actual_25_26_frank_perf"],
                autopsy_df["ex_ante_pred_frank_perf"],
            )
        )
        drop_spearman = float(
            spearmanr(
                autopsy_df["predicted_drop_vs_baseline"],
                autopsy_df["actual_drop_vs_baseline"],
            ).statistic
        )

        # SHAP values on Spurs 2024/25 player-averaged profiles + match level
        explainer = shap.TreeExplainer(final_model)
        spurs_24_25_shap = np.asarray(explainer.shap_values(spurs_24_25_df[LGBM_FEATURES]))
        base_val = float(
            np.asarray(explainer.expected_value).reshape(-1)[0]
        )

        # Mean |SHAP| global feature importance across Brentford + Spurs 24/25
        mean_abs_shap = np.abs(spurs_24_25_shap).mean(axis=0)
        mean_signed_shap = spurs_24_25_shap.mean(axis=0)
        shap_summary_df = (
            pd.DataFrame(
                {
                    "feature": LGBM_FEATURES,
                    "mean_abs_shap": np.round(mean_abs_shap, 5),
                    "mean_signed_shap_spurs_24_25": np.round(mean_signed_shap, 5),
                }
            )
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )

        # Persist tables to DuckDB
        con.register("_tmp_autopsy", autopsy_df)
        con.execute("CREATE OR REPLACE TABLE gold_lgbm_spurs_autopsy AS SELECT * FROM _tmp_autopsy")
        con.unregister("_tmp_autopsy")

        con.register("_tmp_shap", shap_summary_df)
        con.execute("CREATE OR REPLACE TABLE gold_lgbm_shap_summary AS SELECT * FROM _tmp_shap")
        con.unregister("_tmp_shap")

        cv_metrics = {
            "brentford_train_rows": int(len(brentford_df)),
            "brentford_unique_players": int(n_unique_players),
            "group_kfold_splits": int(n_splits),
            "oof_rmse": round(cv_rmse, 4),
            "oof_mae": round(cv_mae, 4),
            "oof_r2": round(cv_r2, 4),
            "oof_spearman": round(cv_spearman, 4),
        }

        spurs_validation = {
            "brentford_mean_perf": round(float(y_train.mean()), 3),
            "spurs_24_25_baseline_mean_perf": round(float(autopsy_df["baseline_24_25_perf"].mean()), 3),
            "spurs_ex_ante_predicted_frank_perf": round(float(autopsy_df["ex_ante_pred_frank_perf"].mean()), 3),
            "spurs_25_26_actual_frank_perf": round(float(autopsy_df["actual_25_26_frank_perf"].mean()), 3),
            "ex_ante_vs_actual_spearman": round(val_spearman, 4),
            "ex_ante_vs_actual_pearson": round(val_pearson, 4),
            "ex_ante_vs_actual_mae": round(val_mae, 4),
            "predicted_vs_actual_drop_spearman": round(drop_spearman, 4),
            "worst_predicted_fits": autopsy_df.head(5)[
                ["player_name", "pos_group", "baseline_24_25_perf", "ex_ante_pred_frank_perf", "actual_25_26_frank_perf"]
            ].to_dict(orient="records"),
        }

        return LGBMAutopsyResult(
            cv_metrics=cv_metrics,
            spurs_validation=spurs_validation,
            player_autopsy_df=autopsy_df,
            shap_summary_df=shap_summary_df,
            spurs_24_25_features=spurs_24_25_df,
            spurs_24_25_shap_values=spurs_24_25_shap,
            shap_base_value=base_val,
            feature_names=list(LGBM_FEATURES),
        )
    finally:
        con.close()
