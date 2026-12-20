"""Brentford Ridge + SHAP Visual Autopsy: Post-Mortem FPL Minutes vs. Frank Fit, Global SHAP, and Waterfall."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from src.config_loader import ProjectConfig, load_config

plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#f8fafc",
        "text.color": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
    }
)

VERDICT_COLORS = {
    "Intocable": "#22c55e",
    "Activo Desperdiciado": "#f59e0b",
    "Soldado de Sistema": "#38bdf8",
    "Lastre Estructural": "#94a3b8",
}

VERDICT_LABELS = {
    "Intocable": "Untouchable Core",
    "Activo Desperdiciado": "Underused Asset",
    "Soldado de Sistema": "System Specialist",
    "Lastre Estructural": "Structural Drag",
}


def _pretty_feature(col: str) -> str:
    return (
        col.replace("shap_", "")
        .replace("_per_90", "/90")
        .replace("_pct", "%")
        .replace("passes_into_final_third", "final_3rd_pass")
        .replace("progressive_", "prog_")
        .replace("defensive_actions", "def_actions")
        .replace("take_on_success", "take_on_succ")
        .replace("_", " ")
        .title()
    )


def _draw_custom_waterfall(
    ax: plt.Axes,
    base_value: float,
    shap_vec: np.ndarray,
    feature_names: list[str],
    title: str,
    top_n: int = 8,
) -> None:
    """Render clean horizontal SHAP waterfall with generous x-margins so labels never collide."""
    order = np.argsort(np.abs(shap_vec))[::-1]
    top_idx = order[:top_n]
    other_sum = float(shap_vec[order[top_n:]].sum())

    labels = [_pretty_feature(feature_names[i]) for i in top_idx]
    vals = [float(shap_vec[i]) for i in top_idx]
    if abs(other_sum) > 1e-4:
        labels.append(f"Other ({len(order) - top_n} features)")
        vals.append(other_sum)

    labels = labels[::-1]
    vals = vals[::-1]

    running = base_value
    starts: list[float] = []
    for v in vals:
        starts.append(running)
        running += v

    y_pos = np.arange(len(vals))
    colors = ["#22c55e" if v >= 0 else "#ef4444" for v in vals]

    ax.axvline(base_value, color="#94a3b8", linestyle=":", linewidth=1.2, label=f"Base ({base_value:.3f})")
    ax.axvline(running, color="#38bdf8", linestyle="--", linewidth=1.4, label=f"Pred ({running:.3f})")

    all_edges = [base_value, running] + starts + [s + v for s, v in zip(starts, vals)]
    span = max(max(all_edges) - min(all_edges), 0.015)
    offset = span * 0.035

    for i, (st, v, c) in enumerate(zip(starts, vals, colors)):
        ax.barh(i, v, left=st, height=0.62, color=c, edgecolor="#0f172a", linewidth=0.7)
        txt_x = st + v + (offset if v >= 0 else -offset)
        ha = "left" if v >= 0 else "right"
        ax.text(txt_x, i, f"{v:+.3f}", va="center", ha=ha, fontsize=7.8, color="#f8fafc", fontweight="bold")

    x_pad = span * 0.34
    ax.set_xlim(min(all_edges) - x_pad, max(all_edges) + x_pad)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.1)
    ax.set_xlabel("Predicted Thomas Frank Success Probability (Ridge)", fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#0f172a", edgecolor="#475569")


def plot_lgbm_shap_autopsy(cfg: ProjectConfig | None = None, focus_player: str = "Dejan Kulusevski") -> Path:
    """Create 3-panel Frank autopsy visual reading directly from Gold DuckDB tables."""
    cfg = cfg or load_config()
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    ref_season = "2024-2025"

    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        verdicts = con.execute(
            """
            SELECT player_name, pos_group, tactical_fit_percentile, delta_minutes, squad_verdict, has_dealbreaker_flag
            FROM gold_squad_audit_verdicts
            WHERE season = ? AND target_manager = 'thomas_frank'
            """,
            [ref_season],
        ).df()

        shap_df = con.execute(
            """
            SELECT *
            FROM gold_predictive_shap
            ORDER BY pred_frank_success ASC
            """
        ).df()
    finally:
        con.close()

    shap_cols = [c for c in shap_df.columns if c.startswith("shap_") and c != "shap_base_value"]

    fig, axes = plt.subplots(1, 3, figsize=(19.8, 6.9))
    fig.suptitle(
        "Thomas Frank Tactical Autopsy: FPL Post-Mortem, Global SHAP & Player Waterfall (Brentford Ridge)",
        fontsize=14.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Post-Mortem FPL scatter (Frank Fit % 24/25 vs. delta_minutes 25/26)
    ax0 = axes[0]
    v_plot = verdicts.dropna(subset=["tactical_fit_percentile", "delta_minutes"]).copy()
    v_plot["fit_pct"] = v_plot["tactical_fit_percentile"] * 100.0

    for verdict, col in VERDICT_COLORS.items():
        sub = v_plot[v_plot["squad_verdict"] == verdict]
        if sub.empty:
            continue
        ax0.scatter(
            sub["fit_pct"],
            sub["delta_minutes"],
            s=115,
            color=col,
            edgecolors="#0f172a",
            linewidths=0.9,
            label=VERDICT_LABELS.get(verdict, verdict),
            zorder=4,
        )

    # Highlight dealbreakers with subtle ring
    db_sub = v_plot[v_plot["has_dealbreaker_flag"].astype(bool)]
    if not db_sub.empty:
        ax0.scatter(
            db_sub["fit_pct"],
            db_sub["delta_minutes"],
            s=195,
            facecolors="none",
            edgecolors="#ef4444",
            linewidths=1.4,
            zorder=5,
        )

    ax0.axhline(0, color="#cbd5e1", linestyle="--", linewidth=1.0, alpha=0.65)
    ax0.axvline(50, color="#cbd5e1", linestyle=":", linewidth=1.0, alpha=0.65)

    # Spearman correlation
    rho, pval = spearmanr(v_plot["fit_pct"], v_plot["delta_minutes"])
    ax0.text(
        0.50,
        0.96,
        f"Spearman ρ = {rho:+.2f} (p = {pval:.2f}, n = {len(v_plot)})",
        transform=ax0.transAxes,
        ha="center",
        va="top",
        fontsize=8.3,
        color="#f8fafc",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#0f172a", "edgecolor": "#475569", "alpha": 0.88},
    )

    # Annotate key narrative players
    key_players = {
        "Micky van de Ven": (6, 8),
        "Dejan Kulusevski": (-4, -14),
        "Son Heung-min": (-4, 8),
        "James Maddison": (6, -12),
        "Brennan Johnson": (-6, -12),
        "Kevin Danso": (6, 6),
        "Pedro Porro": (-6, 8),
        "Ben Davies": (6, -10),
        "Radu Drăgușin": (6, -6),
        "Cristian Romero": (6, 6),
    }
    for _, r in v_plot.iterrows():
        pname = str(r["player_name"])
        if pname in key_players:
            ox, oy = key_players[pname]
            short = pname.split(" ")[-1]
            if pname == "Micky van de Ven":
                short = "van de Ven"
            elif pname == "Son Heung-min":
                short = "Son"
            ax0.annotate(
                short,
                xy=(float(r["fit_pct"]), float(r["delta_minutes"])),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.6,
                color="#e2e8f0",
                arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.65},
            )

    ax0.set_xlabel("Thomas Frank Tactical Fit Percentile (24/25)", fontsize=9.8)
    ax0.set_ylabel("Actual FPL Minutes Change (25/26 − 24/25)", fontsize=9.8)
    ax0.set_title("Panel 1: Ex-Ante Frank Fit vs. 25/26 Minutes Δ", fontsize=10.5, fontweight="bold", pad=10)
    ax0.grid(True, linestyle=":", alpha=0.35)
    ax0.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#475569")

    # Panel 2: Global Mean Signed SHAP Impact across the 12 common features
    ax1 = axes[1]
    mean_shap = shap_df[shap_cols].mean(axis=0).sort_values()
    feat_labels = [_pretty_feature(c) for c in mean_shap.index]
    vals = mean_shap.to_numpy()
    y_pos = np.arange(len(vals))
    bar_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in vals]

    ax1.barh(y_pos, vals, color=bar_colors, height=0.66, edgecolor="#0f172a", linewidth=0.6)
    ax1.axvline(0.0, color="#cbd5e1", linewidth=1.0, alpha=0.8)

    m_span = max(abs(vals).max(), 0.002)
    ax1.set_xlim(vals.min() - m_span * 0.42, vals.max() + m_span * 0.42)
    for i, v in enumerate(vals):
        ax1.text(
            v + (m_span * 0.04 if v >= 0 else -m_span * 0.04),
            i,
            f"{v:+.4f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=7.5,
            color="#f1f5f9",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feat_labels, fontsize=8.1)
    ax1.set_xlabel("Mean Signed SHAP Impact (Spurs 24/25, n = 20)", fontsize=9.8)
    ax1.set_title("Panel 2: Global Frank Model Drivers (12 Common Features)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.35)

    # Panel 3: Individual SHAP Waterfall (Kulusevski, with fallback)
    ax2 = axes[2]
    match = shap_df[shap_df["player_name"] == focus_player]
    if match.empty:
        match = shap_df.iloc[[0]]
    row = match.iloc[0]
    p_name = str(row["player_name"])
    base_val = float(row["shap_base_value"])
    shap_vec = np.array([float(row[c]) for c in shap_cols], dtype=float)

    _draw_custom_waterfall(
        ax2,
        base_val,
        shap_vec,
        shap_cols,
        f"Panel 3: SHAP Waterfall — {p_name} ({row['pos_group']})",
        top_n=8,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = cfg.figures_dir / "lgbm_shap_frank_autopsy.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_lgbm_shap_autopsy()
    print(f"Saved {p}")
