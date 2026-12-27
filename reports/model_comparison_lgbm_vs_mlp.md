# Model Comparison: LightGBM vs PyTorch TacticalMLP

- **Source Table**: `silver_fpl_match_logs` (Brentford `era_role = 'train_frank'`)
- **Target**: `bps_per_90`
- **Rows**: 1268 | **Unique Players**: 51 | **Validation**: `GroupKFold(n_splits=5)` by `player_id`
- **Leakage Guard**: `StandardScaler` fit strictly inside each training fold for PyTorch MLP.

## Out-of-Fold Metrics

| Model | OOF $R^2$ | OOF RMSE | OOF Spearman $\rho$ |
|---|---:|---:|---:|
| LightGBM | 0.7049 | 6.2443 | 0.7940 |
| PyTorch TacticalMLP | 0.7391 | 5.8716 | 0.7961 |

## Error Audit (Top 5 Worst Absolute Errors)

### LightGBM
| Player | Date | Actual | Predicted | Abs Error |
|---|---|---:|---:|---:|
| Kevin Schade | 2024-11-30 | 110.870 | 53.370 | 57.500 |
| Bryan Mbeumo | 2025-04-19 | 86.000 | 47.112 | 38.888 |
| Yoane Wissa | 2024-09-14 | 62.000 | 25.724 | 36.276 |
| Ivan Toney | 2022-09-03 | 74.000 | 45.049 | 28.951 |
| Ethan Pinnock | 2023-05-28 | 49.000 | 20.587 | 28.413 |

### PyTorch TacticalMLP
| Player | Date | Actual | Predicted | Abs Error |
|---|---|---:|---:|---:|
| Kevin Schade | 2024-11-30 | 110.870 | 63.122 | 47.748 |
| Ethan Pinnock | 2023-05-28 | 49.000 | 19.165 | 29.835 |
| Bryan Mbeumo | 2025-04-19 | 86.000 | 57.419 | 28.581 |
| Yoane Wissa | 2024-09-14 | 62.000 | 34.282 | 27.718 |
| Kristoffer Ajer | 2024-05-11 | 30.984 | 10.541 | 20.442 |
