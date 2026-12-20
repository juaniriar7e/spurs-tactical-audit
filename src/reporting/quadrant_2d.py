"""2D Squad Audit Quadrants: Intrinsic Quality (Talent Score) vs. Tactical Fit (Frank vs. De Zerbi)."""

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
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    }
)

VERDICT_COLORS = {
    "Intocable": "#22c55e",
    "Activo Desperdiciado": "#f59e0b",
    "Soldado de Sistema": "#38bdf8",
    "Lastre Estructural": "#94a3b8",
}

VERDICT_ORDER = [
    "Intocable",
    "Activo Desperdiciado",
    "Soldado de Sistema",
    "Lastre Estructural",
]

VERDICT_LABELS = {
    "Intocable": "Untouchable Core",
    "Activo Desperdiciado": "Underused Asset",
    "Soldado de Sistema": "System Specialist",
    "Lastre Estructural": "Structural Drag",
}


def _repel_labels(
    points: list[tuple[float, float, str, bool]],
    x_bounds: tuple[float, float] = (1.5, 98.5),
    y_bounds: tuple[float, float] = (5.5, 92.5),
    iterations: int = 120,
) -> list[tuple[float, float, float, float, str, bool]]:
    """Iteratively repel label anchor coordinates so dense clusters remain readable."""
    if not points:
        return []
    n = len(points)
    px = np.array([p[0] for p in points], dtype=float)
    py = np.array([p[1] for p in points], dtype=float)
    lx = px.copy() + 1.2
    ly = py.copy() + 1.8

    min_dx = 16.5
    min_dy = 5.4

    for step in range(iterations):
        alpha = 0.28 * (1.0 - 0.55 * (step / iterations))
        fx = np.zeros(n, dtype=float)
        fy = np.zeros(n, dtype=float)

        for i in range(n):
            for j in range(i + 1, n):
                dx = lx[i] - lx[j]
                dy = ly[i] - ly[j]
                if abs(dx) < min_dx and abs(dy) < min_dy:
                    push_x = (min_dx - abs(dx)) * 0.22 * (1.0 if dx >= 0 else -1.0)
                    push_y = (min_dy - abs(dy)) * 0.55 * (1.0 if dy >= 0 else -1.0)
                    if abs(dy) < 0.25:
                        push_y += 1.2 if (i % 2 == 0) else -1.2
                    fx[i] += push_x
                    fx[j] -= push_x
                    fy[i] += push_y
                    fy[j] -= push_y

            # Gentle pull back toward the actual scatter point
            fx[i] += (px[i] - lx[i]) * 0.06
            fy[i] += (py[i] - ly[i]) * 0.06

            # Keep away from the exact marker center
            cdx = lx[i] - px[i]
            cdy = ly[i] - py[i]
            if abs(cdx) < 4.5 and abs(cdy) < 3.0:
                fy[i] += 1.8 if cdy >= 0 else -1.8

        lx = np.clip(lx + fx * alpha, x_bounds[0], x_bounds[1])
        ly = np.clip(ly + fy * alpha, y_bounds[0], y_bounds[1])

    return [(px[i], py[i], lx[i], ly[i], points[i][2], points[i][3]) for i in range(n)]


def plot_squad_audit_quadrants(cfg: ProjectConfig | None = None) -> Path:
    """Generate side-by-side 2D Squad Audit quadrants for Thomas Frank vs. Roberto De Zerbi."""
    cfg = cfg or load_config()
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cutoff = float(cfg.thresholds["fit_quadrant_cutoff"]) * 100.0
    q_floor = float(cfg.thresholds["quality_floor_percentile"]) * 100.0
    ref_season = "2024-2025"

    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        df = con.execute(
            """
            SELECT *
            FROM gold_squad_audit_verdicts
            WHERE season = ?
            """,
            [ref_season],
        ).df()
    finally:
        con.close()

    fig, axes = plt.subplots(1, 2, figsize=(18.0, 8.2), sharey=True)
    fig.suptitle(
        "Tottenham Hotspur Squad Audit (2024/25 Baseline): Intrinsic Quality vs. Tactical Fit",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    managers = [
        ("thomas_frank", "AUTOPSY: Thomas Frank Profile (Direct / Aerial / Low-Mid Block)"),
        ("roberto_de_zerbi", "CURRENT ERA: Roberto De Zerbi Profile (Bait-the-Press / Associative)"),
    ]

    for ax, (mgr, title) in zip(axes, managers):
        sub = df[df["target_manager"] == mgr].copy()

        # Quadrant backgrounds
        ax.axvspan(cutoff, 102, ymin=cutoff / 102.0, ymax=1.0, color="#22c55e", alpha=0.07)
        ax.axvspan(-2, cutoff, ymin=cutoff / 102.0, ymax=1.0, color="#f59e0b", alpha=0.07)
        ax.axvspan(-2, cutoff, ymin=0.0, ymax=cutoff / 102.0, color="#94a3b8", alpha=0.07)
        ax.axvspan(cutoff, 102, ymin=0.0, ymax=cutoff / 102.0, color="#38bdf8", alpha=0.06)

        ax.axvline(cutoff, color="#cbd5e1", linestyle="--", linewidth=1.1, alpha=0.75)
        ax.axhline(cutoff, color="#cbd5e1", linestyle="--", linewidth=1.1, alpha=0.75)
        ax.axhline(q_floor, color="#a855f7", linestyle=":", linewidth=1.2, alpha=0.85, label="Quality Floor (Top 25%)")

        pts: list[tuple[float, float, str, bool]] = []
        for _, r in sub.iterrows():
            vx = float(r["tactical_fit_percentile"]) * 100.0
            vy = float(r["talent_percentile"]) * 100.0
            verdict = str(r["squad_verdict"])
            color = VERDICT_COLORS.get(verdict, "#e2e8f0")
            has_db = bool(r["has_dealbreaker_flag"])

            if has_db:
                ax.scatter(
                    vx,
                    vy,
                    s=190,
                    color="#ef4444",
                    marker="X",
                    edgecolors="#f8fafc",
                    linewidths=1.1,
                    zorder=5,
                )
            else:
                ax.scatter(
                    vx,
                    vy,
                    s=125,
                    color=color,
                    marker="o",
                    edgecolors="#0f172a",
                    linewidths=1.0,
                    alpha=0.95,
                    zorder=4,
                )

            short_name = str(r["player_name"]).split(" ")[-1]
            if short_name in ("Ven", "Min", "Hecke"):
                short_name = str(r["player_name"])
            if str(r["player_name"]) == "Son Heung-min":
                short_name = "Son"
            if str(r["player_name"]) == "Micky van de Ven":
                short_name = "van de Ven"
            if str(r["player_name"]) == "Pape Matar Sarr":
                short_name = "Sarr"
            label_txt = f"{short_name} [{r['pos_group']}]"
            pts.append((vx, vy, label_txt, has_db))

        # Place repelled labels with thin leader lines
        placed = _repel_labels(pts)
        for px, py, lx, ly, txt, has_db in placed:
            ha = "center"
            if lx < 12:
                ha = "left"
            elif lx > 88:
                ha = "right"
            ax.annotate(
                txt,
                xy=(px, py),
                xytext=(lx, ly),
                ha=ha,
                va="center",
                fontsize=7.6,
                fontweight="bold" if has_db else "normal",
                color="#fecaca" if has_db else "#f1f5f9",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#ef4444" if has_db else "#64748b",
                    "lw": 0.75,
                    "alpha": 0.75,
                },
                bbox={
                    "boxstyle": "round,pad=0.16",
                    "facecolor": "#0f172a",
                    "edgecolor": "#ef4444" if has_db else "none",
                    "alpha": 0.72,
                    "lw": 0.6,
                },
                zorder=6,
            )

        # Quadrant corner tags
        ax.text(98.5, 98.5, "UNTOUCHABLE CORE", ha="right", va="top", fontsize=9, fontweight="bold", color="#22c55e")
        ax.text(1.5, 98.5, "UNDERUSED ASSET", ha="left", va="top", fontsize=9, fontweight="bold", color="#f59e0b")
        ax.text(98.5, 1.8, "SYSTEM SPECIALIST", ha="right", va="bottom", fontsize=9, fontweight="bold", color="#38bdf8")
        ax.text(1.5, 1.8, "STRUCTURAL DRAG", ha="left", va="bottom", fontsize=9, fontweight="bold", color="#94a3b8")

        ax.set_xlim(-2, 102)
        ax.set_ylim(-2, 102)
        ax.set_xlabel("Tactical Fit Percentile (Big-5 Position-Normalized)", fontsize=10.5)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=12)
        ax.grid(True, linestyle=":", alpha=0.35)

    axes[0].set_ylabel("Intrinsic Quality / Talent Percentile (per-100-touches)", fontsize=10.5)

    # Shared legend
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=VERDICT_LABELS[v], markerfacecolor=VERDICT_COLORS[v], markersize=9, linestyle="None")
        for v in VERDICT_ORDER
    ]
    legend_handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="X",
            color="w",
            label="Dealbreaker Flag",
            markerfacecolor="#ef4444",
            markeredgecolor="#f8fafc",
            markersize=10,
            linestyle="None",
        )
    )
    legend_handles.append(
        plt.Line2D([0], [0], color="#a855f7", linestyle=":", linewidth=1.6, label="Quality Floor (75th Pct)")
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#475569",
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.text(
        0.5,
        0.935,
        "Spurs 2024/25 (n = 20 players) evaluated against Big-5 tactical centroids; bold crimson X denotes hard dealbreaker flag.",
        ha="center",
        fontsize=9.6,
        color="#cbd5e1",
    )

    plt.tight_layout(rect=[0, 0.055, 1, 0.92])
    out_path = cfg.figures_dir / "squad_audit_quadrants_2d.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_squad_audit_quadrants()
    print(f"Saved {p}")
