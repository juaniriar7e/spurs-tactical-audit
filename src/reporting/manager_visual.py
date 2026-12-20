"""2-panel visual comparing top European manager fits vs. Frank, De Zerbi, and Bordalás."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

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


def _get_table_columns(con: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    rows = con.execute(f"DESCRIBE {table_name}").fetchall()
    return {str(r[0]) for r in rows}


def _bar_color(team: str, rank: int, top_cutoff: int = 8) -> str:
    if team == "Marseille":
        return "#a855f7"  # Roberto De Zerbi
    if team == "Brentford":
        return "#f59e0b"  # Thomas Frank
    if team == "Getafe":
        return "#ef4444"  # José Bordalás
    if rank <= top_cutoff:
        return "#14b8a6"  # Top Realistic Candidates
    return "#64748b"


def plot_suggested_managers(cfg: ProjectConfig | None = None) -> Path:
    """Generate 2-panel horizontal bar + positional heatmap for suggested managers."""
    cfg = cfg or load_config()
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        cols = _get_table_columns(con, "gold_manager_recommendations")
        if "realistic_rank" in cols:
            rank_col = "realistic_rank"
            top_cutoff = 8
        elif "suggested_manager_rank" in cols:
            rank_col = "suggested_manager_rank"
            top_cutoff = 10
        else:
            rank_col = "player_level_rank"
            top_cutoff = 10
        has_tci = "transition_cost_index" in cols
        tci_select = "transition_cost_index" if has_tci else "NULL::DOUBLE AS transition_cost_index"

        total_ranked = con.execute(
            f"SELECT COUNT(*) FROM gold_manager_recommendations WHERE {rank_col} IS NOT NULL"
        ).fetchone()[0]

        df = con.execute(
            f"""
            SELECT
                {rank_col} AS rank_val,
                team,
                league,
                manager_24_25,
                player_level_pos_fit_cos,
                cb_fit_cos,
                fb_fit_cos,
                cm_fit_cos,
                wam_fit_cos,
                st_fit_cos,
                {tci_select}
            FROM gold_manager_recommendations
            WHERE {rank_col} IS NOT NULL
              AND (
                    {rank_col} <= {top_cutoff}
                    OR team IN ('Brentford', 'Marseille', 'Getafe')
                  )
            ORDER BY {rank_col} ASC
            """
        ).df()
    finally:
        con.close()

    if df.empty:
        raise ValueError("gold_manager_recommendations returned no rows.")

    df = df.drop_duplicates(subset=["team"]).reset_index(drop=True)
    # Keep rank ASC order: imshow(origin='upper') places index 0 (#1) at the top
    # and the shared y-axis aligns horizontal bars identically.

    labels = [
        f"#{int(r['rank_val'])}  {r['manager_24_25']} ({r['team']})"
        for _, r in df.iterrows()
    ]
    y_pos = np.arange(len(df))
    fit_vals = df["player_level_pos_fit_cos"].to_numpy(dtype=float)
    colors = [_bar_color(str(r["team"]), int(r["rank_val"]), top_cutoff) for _, r in df.iterrows()]

    # Build figure with 2 side-by-side panels sharing Y axis
    fig_width = 17.5 if has_tci else 16.5
    width_ratios = [1.05, 1.32] if has_tci else [1.08, 1.18]
    fig, (ax_bar, ax_hm) = plt.subplots(
        1,
        2,
        figsize=(fig_width, 8.8),
        sharey=True,
        gridspec_kw={"width_ratios": width_ratios, "wspace": 0.08},
    )
    fig.subplots_adjust(left=0.23, right=0.96, top=0.81, bottom=0.14)

    # ---- Left panel: Overall Positional Fit bar chart ----
    bars = ax_bar.barh(y_pos, fit_vals, color=colors, edgecolor="#0f172a", height=0.66, zorder=3)
    ax_bar.axvline(0.0, color="#cbd5e1", linewidth=1.1, linestyle="--", alpha=0.85, zorder=2)

    x_min = min(float(fit_vals.min()) - 0.085, -0.32)
    x_max = max(float(fit_vals.max()) + 0.085, 0.28)
    ax_bar.set_xlim(x_min, x_max)

    for bar, val, (_, row) in zip(bars, fit_vals, df.iterrows()):
        is_special = row["team"] in {"Marseille", "Brentford", "Getafe"}
        pad = 0.008 if val >= 0 else -0.008
        ha = "left" if val >= 0 else "right"
        ax_bar.text(
            val + pad,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.8 if is_special else 8.4,
            fontweight="bold" if is_special else "normal",
            color="#f8fafc",
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    # Tint tick labels for highlight managers
    for tick_label, (_, row) in zip(ax_bar.get_yticklabels(), df.iterrows()):
        if row["team"] == "Marseille":
            tick_label.set_color("#e9d5ff")
        elif row["team"] == "Brentford":
            tick_label.set_color("#fde68a")
        elif row["team"] == "Getafe":
            tick_label.set_color("#fecaca")
        else:
            tick_label.set_color("#e2e8f0")

    ax_bar.set_xlabel("Mean Positional Cosine Fit (Spurs 24/25 Squad)", fontsize=10.2, fontweight="bold", labelpad=8)
    ax_bar.set_title("1. Squad Positional Fit (Cosine)", fontsize=12, fontweight="bold", color="#f8fafc", pad=10)
    ax_bar.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.55, zorder=0)

    # ---- Right panel: Positional Heatmap (+ optional Transition Cost Index) ----
    hm_cols = ["cb_fit_cos", "fb_fit_cos", "cm_fit_cos", "wam_fit_cos", "st_fit_cos"]
    hm_headers = ["CB\n(Centre-Backs)", "FB\n(Full-Backs)", "CM\n(Midfielders)", "W_AM\n(Wingers/AM)", "ST\n(Strikers)"]
    hm_data = df[hm_cols].to_numpy(dtype=float)

    vmax = max(0.38, float(np.nanpercentile(np.abs(hm_data), 96)))
    norm = TwoSlopeNorm(vmin=-0.35, vcenter=0.0, vmax=vmax)
    cmap = plt.cm.RdYlGn

    im = ax_hm.imshow(hm_data, aspect="auto", cmap=cmap, norm=norm, zorder=2)

    # Annotate positional cells
    n_rows, n_pos = hm_data.shape
    for i in range(n_rows):
        for j in range(n_pos):
            val = hm_data[i, j]
            text_color = "#0f172a" if -0.18 < val < 0.25 else "#f8fafc"
            fw = "bold" if (df.iloc[i]["team"] in {"Brentford", "Marseille", "Getafe"} and j in (0, 1)) else "normal"
            ax_hm.text(
                j,
                i,
                f"{val:+.3f}" if pd.notna(val) else "—",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight=fw,
                color=text_color,
                zorder=4,
            )

    # Optional Transition Cost Index column painted neutrally beside the positional heatmap
    if has_tci:
        tci_vals = df["transition_cost_index"].to_numpy(dtype=float)
        x_tci = n_pos + 0.15
        ax_hm.axvline(n_pos - 0.5, color="#f8fafc", linewidth=1.6, zorder=5)
        for i, val in enumerate(tci_vals):
            rect = plt.Rectangle(
                (n_pos - 0.45, i - 0.48),
                0.95,
                0.96,
                facecolor="#1e293b",
                edgecolor="#475569",
                linewidth=0.6,
                zorder=3,
            )
            ax_hm.add_patch(rect)
            tci_color = "#4ade80" if pd.notna(val) and val <= np.nanmedian(tci_vals) else "#fbbf24"
            if df.iloc[i]["team"] == "Getafe":
                tci_color = "#f87171"
            elif df.iloc[i]["team"] == "Brentford":
                tci_color = "#fb923c"
            ax_hm.text(
                n_pos + 0.025,
                i,
                f"{val:.2f}" if pd.notna(val) else "—",
                ha="center",
                va="center",
                fontsize=8.7,
                fontweight="bold",
                color=tci_color,
                zorder=4,
            )
        ax_hm.set_xlim(-0.5, n_pos + 0.55)
        ax_hm.set_xticks(list(range(n_pos)) + [n_pos + 0.025])
        ax_hm.set_xticklabels(hm_headers + ["Trans.\nCost"], fontsize=8.9, fontweight="bold")
    else:
        ax_hm.set_xlim(-0.5, n_pos - 0.5)
        ax_hm.set_xticks(list(range(n_pos)))
        ax_hm.set_xticklabels(hm_headers, fontsize=9.0, fontweight="bold")

    # Highlight Brentford row with bold amber box across heatmap
    brent_matches = df.index[df["team"] == "Brentford"].tolist()
    if brent_matches:
        bi = brent_matches[0]
        rect_b = plt.Rectangle(
            (-0.48, bi - 0.48),
            n_pos - 0.04,
            0.96,
            fill=False,
            edgecolor="#f59e0b",
            linewidth=2.2,
            zorder=6,
        )
        ax_hm.add_patch(rect_b)

    # Highlight Marseille (De Zerbi) row with purple box
    om_matches = df.index[df["team"] == "Marseille"].tolist()
    if om_matches:
        oi = om_matches[0]
        rect_o = plt.Rectangle(
            (-0.48, oi - 0.48),
            n_pos - 0.04,
            0.96,
            fill=False,
            edgecolor="#a855f7",
            linewidth=2.0,
            zorder=6,
        )
        ax_hm.add_patch(rect_o)

    ax_hm.set_title("2. Fit by Positional Line & Transition Cost", fontsize=12, fontweight="bold", color="#f8fafc", pad=10)
    ax_hm.tick_params(axis="y", length=0)

    # Colorbar at bottom of heatmap
    cax = fig.add_axes([0.55, 0.055, 0.36, 0.020])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Positional Cosine Fit (Green = Fit · Red = Friction)", fontsize=8.5, color="#cbd5e1")
    cb.ax.tick_params(colors="#cbd5e1", labelsize=8.0)

    # Legend at bottom-left
    legend_handles = [
        Patch(facecolor="#14b8a6", label="Top Realistic Candidates"),
        Patch(facecolor="#a855f7", label="Roberto De Zerbi (Marseille)"),
        Patch(facecolor="#f59e0b", label="Thomas Frank (Brentford)"),
        Patch(facecolor="#ef4444", label="José Bordalás (Getafe — Extreme)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.04, 0.025),
        ncol=2,
        fontsize=8.4,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#475569",
        labelcolor="#f8fafc",
    )

    brent_row = df[df["team"] == "Brentford"]
    if not brent_row.empty:
        cb_f = float(brent_row.iloc[0]["cb_fit_cos"])
        fb_f = float(brent_row.iloc[0]["fb_fit_cos"])
        b_rank = int(brent_row.iloc[0]["rank_val"])
        subtitle_detail = (
            f"Excluding former Spurs managers & untouchable superclubs · "
            f"Thomas Frank (#{b_rank}/{total_ranked}) clashes in defence: CB ({cb_f:+.3f}) & FB ({fb_f:+.3f})."
        )
    else:
        subtitle_detail = f"Evaluation across {total_ranked} European systems with 5/5 positional lines covered."

    fig.suptitle(
        "Realistic Managerial Shortlist for Spurs' 2024/25 Squad vs. Frank, De Zerbi & Bordalás",
        fontsize=15.0,
        fontweight="bold",
        color="#f8fafc",
        y=0.945,
    )
    fig.text(0.5, 0.892, subtitle_detail, ha="center", fontsize=10.4, color="#cbd5e1")

    out_path = cfg.figures_dir / "suggested_managers_table.png"
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_suggested_managers()
    print(f"Saved: {p}")
