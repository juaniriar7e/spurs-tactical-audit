"""Tactical Radar Profiles (2024/25 Big-5 Percentiles): CB Contrast, W_AM Efficiency, and #1 Targets."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config_loader import ProjectConfig, load_config

plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "text.color": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
    }
)


def _draw_radar(
    ax: plt.Axes,
    metrics_labels: list[str],
    series_list: list[tuple[str, list[float], str]],
    title: str,
) -> None:
    n = len(metrics_labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_facecolor("#1e293b")
    ax.spines["polar"].set_color("#475569")
    ax.grid(color="#334155", linestyle=":", linewidth=0.9)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_labels, fontsize=8.1, color="#e2e8f0")
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], fontsize=7.2, color="#94a3b8")
    ax.set_ylim(0, 105)

    for label, vals, color in series_list:
        closed = list(vals) + [vals[0]]
        ax.plot(angles, closed, color=color, linewidth=2.2, label=label)
        ax.fill(angles, closed, color=color, alpha=0.17)

    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=22, color="#f8fafc")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        fontsize=8.2,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#475569",
    )


def _get_player_percentiles(
    df_long: pd.DataFrame,
    player_name: str,
    metrics: list[str],
) -> list[float]:
    sub = (
        df_long[df_long["player_name"] == player_name]
        .groupby("metric_name")["metric_percentile"]
        .mean()
    )
    return [float(sub.get(m, 0.5)) * 100.0 for m in metrics]


def _resolve_top_cb_targets(con: duckdb.DuckDBPyConnection) -> tuple[str, str]:
    """Query #1 De Zerbi CB and #1 Frank CB from gold_scouting_recommendations, with safe fallback."""
    dz_cb = "Jan Paul van Hecke"
    fr_cb = "Ethan Pinnock"
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "gold_scouting_recommendations" not in tables:
        return dz_cb, fr_cb

    rows = con.execute(
        """
        SELECT target_manager, player_name
        FROM gold_scouting_recommendations
        WHERE pos_group = 'CB' AND rank = 1
        """
    ).fetchall()
    for mgr, name in rows:
        if mgr == "roberto_de_zerbi" and name:
            dz_cb = str(name)
        elif mgr == "thomas_frank" and name:
            fr_cb = str(name)
    return dz_cb, fr_cb


def plot_tactical_radars(cfg: ProjectConfig | None = None) -> Path:
    """Create 3-panel real Big-5 2024/25 percentile radar figure."""
    cfg = cfg or load_config()
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    ref_season = "2024-2025"

    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        dz_cb, fr_cb = _resolve_top_cb_targets(con)
        df_long = con.execute(
            """
            SELECT player_name, team, pos_group, metric_name, metric_percentile
            FROM gold_season_metric_long
            WHERE season = ?
            """,
            [ref_season],
        ).df()
    finally:
        con.close()

    fig = plt.figure(figsize=(18.6, 7.6))
    fig.suptitle(
        "Tactical DNA Radars (2024/25 Big-5 Position-Normalized Percentiles — Active Opta Metrics)",
        fontsize=15.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: CB Contrast
    cb_metrics = [
        "pass_cmp_pct",
        "progressive_passes_per_90",
        "progressive_carries_per_90",
        "passes_into_final_third_per_90",
        "tackles_won_pct",
        "aerial_duels_won_pct",
        "clearances_per_90",
        "def_3rd_tackles_per_90",
    ]
    cb_labels = [
        "Pass\nCmp%",
        "Prog\nPass/90",
        "Prog\nCarry/90",
        "Final 3rd\nPass/90",
        "Tackle\nWon%",
        "Aerial\nWon%",
        "Clear-\nances/90",
        "Def 3rd\nTkl/90",
    ]
    ax1 = fig.add_subplot(1, 3, 1, polar=True)
    _draw_radar(
        ax1,
        cb_labels,
        [
            ("Micky van de Ven (Spurs)", _get_player_percentiles(df_long, "Micky van de Ven", cb_metrics), "#22c55e"),
            ("Cristian Romero (Spurs)", _get_player_percentiles(df_long, "Cristian Romero", cb_metrics), "#38bdf8"),
            ("Ethan Pinnock (Brentford)", _get_player_percentiles(df_long, "Ethan Pinnock", cb_metrics), "#ef4444"),
        ],
        "Panel 1: CB Tactical Contrast\n(High-Line Ball-Carrier vs. Box Defender)",
    )

    # Panel 2: W_AM / Efficiency
    wam_metrics = [
        "npxg_per_100_touches",
        "sca_per_100_touches",
        "progressive_carries_per_100_touches",
        "take_on_success_pct",
        "sca_live_pass_per_90",
        "touches_att_pen_per_90",
    ]
    wam_labels = [
        "npxG /\n100 Touch",
        "SCA /\n100 Touch",
        "Prog Carry /\n100 Touch",
        "Take-On\nSucc%",
        "SCA Live\nPass/90",
        "Att Pen\nTouch/90",
    ]
    ax2 = fig.add_subplot(1, 3, 2, polar=True)
    _draw_radar(
        ax2,
        wam_labels,
        [
            ("Son Heung-min (Spurs)", _get_player_percentiles(df_long, "Son Heung-min", wam_metrics), "#38bdf8"),
            ("Dejan Kulusevski (Spurs)", _get_player_percentiles(df_long, "Dejan Kulusevski", wam_metrics), "#22c55e"),
            ("Mathys Tel (24/25 Sample)", _get_player_percentiles(df_long, "Mathys Tel", wam_metrics), "#f59e0b"),
        ],
        "Panel 2: W_AM Efficiency\n(Possession-Neutral Output per 100 Touches)",
    )

    # Panel 3: Scouting #1 CB Targets (De Zerbi vs Frank)
    # Verify both exist in df_long, fallback gracefully if needed
    avail = set(df_long["player_name"].unique())
    if dz_cb not in avail:
        dz_cb = "Jan Paul van Hecke"
    if fr_cb not in avail:
        fr_cb = "Ethan Pinnock"

    ax3 = fig.add_subplot(1, 3, 3, polar=True)
    _draw_radar(
        ax3,
        cb_labels,
        [
            (f"{dz_cb} (#1 De Zerbi CB)", _get_player_percentiles(df_long, dz_cb, cb_metrics), "#22c55e"),
            (f"{fr_cb} (#1 Frank CB)", _get_player_percentiles(df_long, fr_cb, cb_metrics), "#ef4444"),
            ("Micky van de Ven (Spurs Ref)", _get_player_percentiles(df_long, "Micky van de Ven", cb_metrics), "#94a3b8"),
        ],
        "Panel 3: #1 CB Scouting Targets\n(De Zerbi Target vs. Frank Target)",
    )

    plt.subplots_adjust(left=0.05, right=0.96, top=0.80, bottom=0.21, wspace=0.38)
    out_path = cfg.figures_dir / "tactical_radar_profiles.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_tactical_radars()
    print(f"Saved {p}")
