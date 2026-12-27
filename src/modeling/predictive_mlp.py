"""PyTorch MLP vs LightGBM comparison on Brentford match logs (GroupKFold by player_id).

Strictly anti-leakage:
  - Uses GroupKFold grouped by `player_id` (matching `predictive_lgbm.py`).
  - Fits `StandardScaler` strictly inside each training fold for the PyTorch MLP.
  - Uses the exact same features, target, and fold splits for both LightGBM and MLP.
  - Computes OOF R^2, RMSE, Spearman rho, and a top-5 worst-error audit per model.
  - Saves `reports/model_comparison_lgbm_vs_mlp.json` and `.md`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.config_loader import ProjectConfig, load_config
from src.modeling.predictive_lgbm import LGBM_FEATURES, POS_TO_CODE

FPL_POS_TO_CODE = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3, "CB": 1, "FB": 1, "CM": 2, "W_AM": 2, "ST": 3}

FPL_FEATURES = [
    "is_home",
    "minutes",
    "xg_per_90",
    "xa_per_90",
    "xgi_per_90",
    "expected_goals_conceded",
    "influence",
    "creativity",
    "threat",
    "ict_index",
    "team_goals",
    "opp_goals",
    "pos_code",
]


class TacticalMLP(nn.Module):
    """Lightweight tabular MLP: Linear -> LayerNorm -> GELU -> Dropout -> Linear -> GELU -> Linear."""

    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class ModelComparisonResult:
    """Bundled OOF metrics and error audit for LightGBM vs PyTorch MLP."""

    source_table: str
    target_column: str
    feature_names: list[str]
    n_rows: int
    n_unique_players: int
    n_splits: int
    lgbm_metrics: dict[str, float]
    mlp_metrics: dict[str, float]
    lgbm_worst_errors: list[dict[str, Any]]
    mlp_worst_errors: list[dict[str, Any]]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = 42,
    epochs: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    patience: int = 15,
    hidden_dim: int = 64,
    dropout: float = 0.15,
) -> np.ndarray:
    """Train a single fold of TacticalMLP with early stopping and gradient clipping."""
    _set_seed(seed)

    # Fit scaler strictly on training fold to prevent data leakage
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_scaled = scaler.transform(X_va).astype(np.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.float32)
    X_tr_t = torch.tensor(X_tr_scaled, dtype=torch.float32)
    X_va_t = torch.tensor(X_va_scaled, dtype=torch.float32)

    model = TacticalMLP(in_features=X_tr.shape[1], hidden_dim=hidden_dim, dropout=dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    n_tr = len(X_tr_t)

    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            preds = model(X_tr_t[idx])
            loss = criterion(preds, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_preds = model(X_va_t)
            val_loss = float(criterion(va_preds, y_va_t).item())

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        return model(X_va_t).numpy().astype(float)


def _load_brentford_dataset(cfg: ProjectConfig) -> tuple[pd.DataFrame, list[str], str, str]:
    """Load Brentford training data from gold_match_scores or silver_fpl_match_logs."""
    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        gold_count = con.execute(
            "SELECT COUNT(*) FROM gold_match_scores WHERE era_role = 'train_frank'"
        ).fetchone()[0]
        if gold_count > 0:
            df = con.execute(
                """
                SELECT *
                FROM gold_match_scores
                WHERE era_role = 'train_frank'
                ORDER BY match_date, player_id
                """
            ).df()
            df["pos_code"] = df["pos_group"].map(POS_TO_CODE).fillna(2).astype(float)
            features = list(LGBM_FEATURES)
            target_col = "match_performance_rating"
            source_table = "gold_match_scores"
        else:
            df = con.execute(
                """
                SELECT
                    CAST(fpl_element AS VARCHAR) AS player_id,
                    player_name,
                    match_date,
                    opponent,
                    CASE WHEN UPPER(COALESCE(venue, '')) IN ('H', 'HOME') THEN 1.0 ELSE 0.0 END AS is_home,
                    fpl_pos_group AS pos_group,
                    minutes,
                    xg_per_90,
                    xa_per_90,
                    xgi_per_90,
                    expected_goals_conceded,
                    influence,
                    creativity,
                    threat,
                    ict_index,
                    team_goals,
                    opp_goals,
                    bps_per_90
                FROM silver_fpl_match_logs
                WHERE era_role = 'train_frank'
                  AND minutes >= 45
                  AND bps_per_90 IS NOT NULL
                ORDER BY match_date, player_id
                """
            ).df()
            df["pos_code"] = df["pos_group"].map(FPL_POS_TO_CODE).fillna(2).astype(float)
            features = list(FPL_FEATURES)
            target_col = "bps_per_90"
            source_table = "silver_fpl_match_logs"
    finally:
        con.close()

    for col in features:
        if col not in df.columns:
            df[col] = 0.0
        med = df[col].median() if df[col].notna().any() else 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)
    return df.reset_index(drop=True), features, target_col, source_table


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rho = spearmanr(y_true, y_pred).statistic
    return {
        "oof_r2": round(float(r2_score(y_true, y_pred)), 4),
        "oof_rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "oof_spearman": round(float(0.0 if np.isnan(rho) else rho), 4),
    }


def _worst_errors(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    audit = pd.DataFrame(
        {
            "player_id": df["player_id"].astype(str),
            "player_name": df["player_name"].astype(str) if "player_name" in df.columns else df["player_id"].astype(str),
            "match_date": df["match_date"].astype(str) if "match_date" in df.columns else "",
            "y_true": np.round(y_true, 3),
            "y_pred": np.round(y_pred, 3),
            "abs_error": np.round(np.abs(y_true - y_pred), 3),
        }
    )
    return audit.sort_values("abs_error", ascending=False).head(top_k).to_dict(orient="records")


def run_lgbm_vs_mlp_comparison(cfg: ProjectConfig | None = None) -> ModelComparisonResult:
    """Run GroupKFold comparison of LightGBM vs PyTorch TacticalMLP on Brentford logs."""
    cfg = cfg or load_config()
    lgb_cfg = cfg.leagues["analytics"]["lgbm"]

    df, features, target_col, source_table = _load_brentford_dataset(cfg)
    X = df[features].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float64)
    groups = df["player_id"].to_numpy()

    n_unique_players = int(len(np.unique(groups)))
    n_splits = min(int(lgb_cfg["n_splits_group_kfold"]), max(2, n_unique_players))
    gkf = GroupKFold(n_splits=n_splits)

    lgbm_params = {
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

    oof_lgbm = np.zeros(len(df), dtype=float)
    oof_mlp = np.zeros(len(df), dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=groups)):
        lgbm_model = lgb.LGBMRegressor(**lgbm_params)
        lgbm_model.fit(X[tr_idx], y[tr_idx])
        oof_lgbm[va_idx] = lgbm_model.predict(X[va_idx])

        oof_mlp[va_idx] = _train_mlp_fold(
            X[tr_idx],
            y[tr_idx],
            X[va_idx],
            y[va_idx],
            seed=cfg.random_seed + fold_idx,
        )

    result = ModelComparisonResult(
        source_table=source_table,
        target_column=target_col,
        feature_names=features,
        n_rows=int(len(df)),
        n_unique_players=n_unique_players,
        n_splits=int(n_splits),
        lgbm_metrics=_compute_metrics(y, oof_lgbm),
        mlp_metrics=_compute_metrics(y, oof_mlp),
        lgbm_worst_errors=_worst_errors(df, y, oof_lgbm, top_k=5),
        mlp_worst_errors=_worst_errors(df, y, oof_mlp, top_k=5),
    )
    _write_reports(result, Path(cfg.reports_dir))
    return result


def _write_reports(result: ModelComparisonResult, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_table": result.source_table,
        "target_column": result.target_column,
        "n_rows": result.n_rows,
        "n_unique_players": result.n_unique_players,
        "n_splits": result.n_splits,
        "features": result.feature_names,
        "models": {
            "lightgbm": result.lgbm_metrics,
            "pytorch_mlp": result.mlp_metrics,
        },
        "error_audit": {
            "lightgbm_top5_worst": result.lgbm_worst_errors,
            "pytorch_mlp_top5_worst": result.mlp_worst_errors,
        },
    }
    json_path = reports_dir / "model_comparison_lgbm_vs_mlp.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _err_table(rows: list[dict[str, Any]]) -> str:
        lines = ["| Player | Date | Actual | Predicted | Abs Error |", "|---|---|---:|---:|---:|"]
        for r in rows:
            lines.append(
                f"| {r['player_name']} | {r['match_date']} | {r['y_true']:.3f} | {r['y_pred']:.3f} | {r['abs_error']:.3f} |"
            )
        return "\n".join(lines)

    md = f"""# Model Comparison: LightGBM vs PyTorch TacticalMLP

- **Source Table**: `{result.source_table}` (Brentford `era_role = 'train_frank'`)
- **Target**: `{result.target_column}`
- **Rows**: {result.n_rows} | **Unique Players**: {result.n_unique_players} | **Validation**: `GroupKFold(n_splits={result.n_splits})` by `player_id`
- **Leakage Guard**: `StandardScaler` fit strictly inside each training fold for PyTorch MLP.

## Out-of-Fold Metrics

| Model | OOF $R^2$ | OOF RMSE | OOF Spearman $\\rho$ |
|---|---:|---:|---:|
| LightGBM | {result.lgbm_metrics['oof_r2']:.4f} | {result.lgbm_metrics['oof_rmse']:.4f} | {result.lgbm_metrics['oof_spearman']:.4f} |
| PyTorch TacticalMLP | {result.mlp_metrics['oof_r2']:.4f} | {result.mlp_metrics['oof_rmse']:.4f} | {result.mlp_metrics['oof_spearman']:.4f} |

## Error Audit (Top 5 Worst Absolute Errors)

### LightGBM
{_err_table(result.lgbm_worst_errors)}

### PyTorch TacticalMLP
{_err_table(result.mlp_worst_errors)}
"""
    md_path = reports_dir / "model_comparison_lgbm_vs_mlp.md"
    md_path.write_text(md, encoding="utf-8")


def run_frank_mlp_autopsy(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> dict[str, Any]:
    """Run ex-ante Thomas Frank autopsy with a 5-fold PyTorch TacticalMLP ensemble.

    Trains strictly on Brentford `train_frank` (22/23–24/25), predicts ex-ante on Spurs
    `baseline_spurs` (24/25), and validates player-level predictions against actual
    Spurs `autopsy_spurs_frank` (25/26) for players with >= 5 matches in both seasons.
    Persists `gold_mlp_frank_autopsy` into DuckDB when `write_to_db=True`.
    """
    cfg = cfg or load_config()
    con = duckdb.connect(str(cfg.duckdb_path))
    try:
        query = """
            SELECT
                CAST(fpl_element AS VARCHAR) AS player_id,
                player_name,
                match_date,
                era_role,
                CASE WHEN UPPER(COALESCE(venue, '')) IN ('H', 'HOME') THEN 1.0 ELSE 0.0 END AS is_home,
                fpl_pos_group AS pos_group,
                minutes,
                xg_per_90,
                xa_per_90,
                xgi_per_90,
                expected_goals_conceded,
                influence,
                creativity,
                threat,
                ict_index,
                team_goals,
                opp_goals,
                bps_per_90
            FROM silver_fpl_match_logs
            WHERE era_role IN ('train_frank', 'baseline_spurs', 'autopsy_spurs_frank')
              AND minutes >= 45
              AND bps_per_90 IS NOT NULL
            ORDER BY match_date, player_id
        """
        df = con.execute(query).df()
        df["pos_code"] = df["pos_group"].map(FPL_POS_TO_CODE).fillna(2).astype(float)
        for col in FPL_FEATURES:
            med = df[col].median() if df[col].notna().any() else 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)

        tr_df = df[df["era_role"] == "train_frank"].reset_index(drop=True)
        base_df = df[df["era_role"] == "baseline_spurs"].reset_index(drop=True)
        act_df = df[df["era_role"] == "autopsy_spurs_frank"].reset_index(drop=True)

        X_tr_all = tr_df[FPL_FEATURES].to_numpy(dtype=np.float32)
        y_tr_all = tr_df["bps_per_90"].to_numpy(dtype=np.float64)
        groups = tr_df["player_id"].to_numpy()
        X_base_all = base_df[FPL_FEATURES].to_numpy(dtype=np.float32)

        gkf = GroupKFold(n_splits=min(5, max(2, len(np.unique(groups)))))
        base_preds = np.zeros(len(base_df), dtype=float)

        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_tr_all, y_tr_all, groups=groups)):
            _set_seed(cfg.random_seed + fold_idx)
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr_all[tr_idx]).astype(np.float32)
            X_va_s = scaler.transform(X_tr_all[va_idx]).astype(np.float32)
            X_b_s = scaler.transform(X_base_all).astype(np.float32)

            X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32)
            y_tr_t = torch.tensor(y_tr_all[tr_idx], dtype=torch.float32)
            X_va_t = torch.tensor(X_va_s, dtype=torch.float32)
            y_va_t = torch.tensor(y_tr_all[va_idx], dtype=torch.float32)
            X_b_t = torch.tensor(X_b_s, dtype=torch.float32)

            model = TacticalMLP(in_features=X_tr_all.shape[1], hidden_dim=64, dropout=0.15)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
            criterion = nn.MSELoss()

            best_loss = float("inf")
            best_state: dict[str, torch.Tensor] | None = None
            no_imp = 0
            for _ in range(120):
                model.train()
                perm = torch.randperm(len(X_tr_t))
                for start in range(0, len(X_tr_t), 64):
                    idx = perm[start : start + 64]
                    optimizer.zero_grad()
                    loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    vloss = float(criterion(model(X_va_t), y_va_t).item())
                if vloss < best_loss - 1e-6:
                    best_loss = vloss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= 15:
                        break
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                base_preds += model(X_b_t).numpy().astype(float) / gkf.n_splits

        base_df["ex_ante_pred_bps_per_90"] = base_preds

        agg_base = (
            base_df.groupby(["player_name", "pos_group"], as_index=False)
            .agg(
                matches_24_25=("match_date", "count"),
                baseline_24_25_bps90=("bps_per_90", "mean"),
                ex_ante_pred_frank_bps90=("ex_ante_pred_bps_per_90", "mean"),
            )
        )
        agg_act = (
            act_df.groupby("player_name", as_index=False)
            .agg(
                matches_25_26=("match_date", "count"),
                actual_25_26_frank_bps90=("bps_per_90", "mean"),
            )
        )
        autopsy_df = agg_base.merge(agg_act, on="player_name", how="inner")
        autopsy_df = autopsy_df[
            (autopsy_df["matches_24_25"] >= 5) & (autopsy_df["matches_25_26"] >= 5)
        ].copy()
        autopsy_df["pred_error_bps90"] = (
            autopsy_df["ex_ante_pred_frank_bps90"] - autopsy_df["actual_25_26_frank_bps90"]
        )
        autopsy_df = autopsy_df.sort_values("ex_ante_pred_frank_bps90", ascending=False).reset_index(drop=True)

        rho = float(spearmanr(autopsy_df["ex_ante_pred_frank_bps90"], autopsy_df["actual_25_26_frank_bps90"]).statistic) if len(autopsy_df) >= 3 else 0.0

        if write_to_db:
            con.register("_tmp_mlp_autopsy", autopsy_df)
            con.execute("CREATE OR REPLACE TABLE gold_mlp_frank_autopsy AS SELECT * FROM _tmp_mlp_autopsy")
            con.unregister("_tmp_mlp_autopsy")

        return {
            "n_players_validated": int(len(autopsy_df)),
            "spearman_rho": round(0.0 if np.isnan(rho) else rho, 4),
            "table_written": "gold_mlp_frank_autopsy" if write_to_db else None,
        }
    finally:
        con.close()


def main() -> None:
    res = run_lgbm_vs_mlp_comparison()
    print(f"Source: {res.source_table} | Target: {res.target_column} | Rows: {res.n_rows}")
    print(f"LightGBM    -> R2={res.lgbm_metrics['oof_r2']:.4f}, RMSE={res.lgbm_metrics['oof_rmse']:.4f}, Spearman={res.lgbm_metrics['oof_spearman']:.4f}")
    print(f"PyTorch MLP -> R2={res.mlp_metrics['oof_r2']:.4f}, RMSE={res.mlp_metrics['oof_rmse']:.4f}, Spearman={res.mlp_metrics['oof_spearman']:.4f}")
    autopsy = run_frank_mlp_autopsy(write_to_db=True)
    print(f"Ex-Ante Frank Autopsy (gold_mlp_frank_autopsy): {autopsy}")


if __name__ == "__main__":
    main()
