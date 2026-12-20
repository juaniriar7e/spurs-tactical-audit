"""Rolling 5-match era adaptation curves (FPL) + De Zerbi 26/27 Empirical Bayes shrinkage forest plot."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np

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


def plot_rolling_adaptation_and_shrinkage(cfg: ProjectConfig | None = None) -> Path:
    """Plot real FPL 5-match rolling team trajectory across 3 Spurs eras + EB 26/27 shrinkage."""
    cfg = cfg or load_config()
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        team_matches = con.execute(
            """
            SELECT
                season,
                era_manager,
                era_label,
                fixture,
                match_date,
                SUM(minutes) AS total_mins,
                SUM(bps_per_90 * minutes) / NULLIF(SUM(minutes), 0) AS team_bps_per_90,
                SUM(xgi_per_90 * minutes) / NULLIF(SUM(minutes), 0) AS team_xgi_per_90
            FROM silver_fpl_match_logs
            WHERE team = 'Tottenham Hotspur'
              AND season IN ('2024-2025', '2025-2026', '2026-2027')
              AND minutes > 0
            GROUP BY season, era_manager, era_label, fixture, match_date
            ORDER BY match_date, fixture
            """
        ).df()

        eb_df = con.execute(
            """
            SELECT *
            FROM gold_de_zerbi_shrunk_scores
            WHERE minutes >= 45
            ORDER BY minutes DESC
            LIMIT 18
            """
        ).df()
    finally:
        con.close()

    team_matches = team_matches.reset_index(drop=True)
    team_matches["match_seq"] = np.arange(1, len(team_matches) + 1)
    team_matches["roll5_bps"] = team_matches["team_bps_per_90"].rolling(5, min_periods=1).mean()
    team_matches["roll5_xgi"] = team_matches["team_xgi_per_90"].rolling(5, min_periods=1).mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.2, 7.6), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.suptitle(
        "Tottenham FPL Trajectory (5-Match Rolling) & De Zerbi 26/27 Empirical Bayes Shrinkage",
        fontsize=15.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: 5-match rolling team trajectory across Postecoglou -> Frank -> De Zerbi
    era_meta = [
        ("ange_postecoglou", "#38bdf8", "Postecoglou (24/25)"),
        ("thomas_frank", "#ef4444", "Thomas Frank (25/26)"),
        ("roberto_de_zerbi", "#22c55e", "De Zerbi (26/27 GW1–10)"),
    ]

    bps_min = float(team_matches["team_bps_per_90"].min())
    bps_max = float(team_matches["team_bps_per_90"].max())
    y_top = max(bps_max * 1.12, float(team_matches["roll5_bps"].max()) * 1.18)

    for mgr, col, lbl in era_meta:
        sub = team_matches[team_matches["era_manager"] == mgr]
        if sub.empty:
            continue
        x = sub["match_seq"].to_numpy()
        ax1.axvspan(x.min() - 0.5, x.max() + 0.5, color=col, alpha=0.07)
        ax1.plot(x, sub["roll5_bps"], color=col, linewidth=2.6, label=f"{lbl} — 5-Match BPS/90")
        ax1.scatter(x, sub["team_bps_per_90"], color=col, alpha=0.28, s=22)

        ax1.text(
            float(np.mean(x)),
            y_top - 0.25,
            lbl,
            ha="center",
            va="top",
            fontsize=9.0,
            fontweight="bold",
            color=col,
        )

    # Overlay 5-match rolling team xGI/90 on secondary axis
    ax1_r = ax1.twinx()
    ax1_r.plot(
        team_matches["match_seq"],
        team_matches["roll5_xgi"],
        color="#c084fc",
        linewidth=1.9,
        linestyle="--",
        alpha=0.92,
        label="5-Match Rolling Team xGI/90 (Right Axis)",
    )
    ax1_r.set_ylabel("Minutes-Weighted Team xGI/90", fontsize=10.0, color="#c084fc")
    ax1_r.tick_params(axis="y", colors="#c084fc")
    ax1_r.spines["right"].set_color("#c084fc")

    # Vertical season transition lines
    for prev_s in ["2024-2025", "2025-2026"]:
        s_sub = team_matches[team_matches["season"] == prev_s]
        if not s_sub.empty:
            ax1.axvline(float(s_sub["match_seq"].max()) + 0.5, color="#cbd5e1", linestyle=":", linewidth=1.1, alpha=0.7)

    ax1.set_ylim(max(0.0, bps_min * 0.85), y_top + 0.4)
    ax1.set_xlim(0.5, len(team_matches) + 0.5)
    ax1.set_xlabel("Chronological Spurs PL Match Sequence (24/25 → 26/27 GW10)", fontsize=10.5)
    ax1.set_ylabel("Minutes-Weighted Team BPS/90", fontsize=10.5)
    ax1.set_title("FPL Team Performance Across 3 Managerial Eras (5-Match Rolling)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.35)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.9, frameon=True, facecolor="#0f172a")

    # Panel 2: Empirical Bayes Shrinkage Forest Plot (sorted by eb_bps_per_90 ascending for visual flow)
    eb_plot = eb_df.sort_values("eb_bps_per_90", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(eb_plot))

    labels = [
        f"{r['player_name']} ({int(r['minutes'])}m{'*' if bool(r['small_sample_flag']) else ''})"
        for _, r in eb_plot.iterrows()
    ]

    for i, r in eb_plot.iterrows():
        raw_v = float(r["bps_per_90"])
        eb_v = float(r["eb_bps_per_90"])
        ci_lo = float(r["eb_bps_ci_low"])
        ci_hi = float(r["eb_bps_ci_high"])
        small = bool(r["small_sample_flag"])
        col = "#f59e0b" if small else "#22c55e"

        # 95% credible interval bar
        ax2.plot([ci_lo, ci_hi], [i, i], color=col, linewidth=2.0, alpha=0.65, zorder=2)
        ax2.plot([ci_lo, ci_lo], [i - 0.16, i + 0.16], color=col, linewidth=1.4, alpha=0.75, zorder=2)
        ax2.plot([ci_hi, ci_hi], [i - 0.16, i + 0.16], color=col, linewidth=1.4, alpha=0.75, zorder=2)

        # Shrinkage arrow from raw -> EB
        if abs(raw_v - eb_v) > 0.25:
            ax2.annotate(
                "",
                xy=(eb_v, i),
                xytext=(raw_v, i),
                arrowprops={"arrowstyle": "->", "color": "#94a3b8", "lw": 1.0, "alpha": 0.75},
                zorder=3,
            )

        ax2.scatter(raw_v, i, color="#cbd5e1", marker="o", s=38, alpha=0.75, zorder=4)
        ax2.scatter(eb_v, i, color=col, marker="D", s=58, edgecolors="#0f172a", linewidths=0.8, zorder=5)

    # Prior line
    mean_prior = float(eb_plot["prior_bps_per_90"].mean())
    ax2.axvline(mean_prior, color="#38bdf8", linestyle="--", linewidth=1.2, alpha=0.8, label=f"Mean Positional Prior ({mean_prior:.1f})")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.set_xlabel("BPS / 90 (Raw ○ → Empirical Bayes ◆ with 95% Credible Interval)", fontsize=9.8)
    ax2.set_title("De Zerbi 26/27 GW1–10: Small-Sample Shrinkage (Top 18 by Minutes)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.35)

    leg_eb = [
        plt.Line2D([0], [0], marker="o", color="w", label="Raw BPS/90", markerfacecolor="#cbd5e1", markersize=6.5, linestyle="None"),
        plt.Line2D([0], [0], marker="D", color="w", label="EB Shrunk (Stable Sample)", markerfacecolor="#22c55e", markersize=7.5, linestyle="None"),
        plt.Line2D([0], [0], marker="D", color="w", label="EB Shrunk (*Small Sample)", markerfacecolor="#f59e0b", markersize=7.5, linestyle="None"),
        plt.Line2D([0], [0], color="#38bdf8", linestyle="--", linewidth=1.3, label=f"Mean Prior ({mean_prior:.1f})"),
    ]
    ax2.legend(handles=leg_eb, loc="lower right", fontsize=7.6, frameon=True, facecolor="#0f172a")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = cfg.figures_dir / "rolling_adaptation_and_shrinkage.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_rolling_adaptation_and_shrinkage()
    print(f"Saved {p}")
