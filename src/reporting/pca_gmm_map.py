"""PCA/GMM Tactical Map of Big-5 players highlighting Tottenham vs. Brentford 2024/25."""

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
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#f8fafc",
        "text.color": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    }
)

CLUSTER_COLORS = {
    0: "#a855f7",  # Box Finisher / Penalty-Area Threat
    1: "#14b8a6",  # Associative Press-Resistant (De Zerbi Archetype)
    2: "#64748b",  # Balanced Possession Contributor
}

SPURS_LABELS = {
    "Cristian Romero": "Romero",
    "Micky van de Ven": "van de Ven",
    "Pedro Porro": "Porro",
    "Destiny Udogie": "Udogie",
    "Son Heung-min": "Son",
    "Dejan Kulusevski": "Kulusevski",
    "Lucas Bergvall": "Bergvall",
    "Mathys Tel": "Tel",
    "James Maddison": "Maddison",
    "Dominic Solanke": "Solanke",
}

BRENTFORD_LABELS = {
    "Ethan Pinnock": "Pinnock",
    "Christian Nørgaard": "Nørgaard",
    "Bryan Mbeumo": "Mbeumo",
    "Yoane Wissa": "Wissa",
    "Nathan Collins": "Collins",
}


def _repel_labels(
    items: list[tuple[float, float, str, str]],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    iterations: int = 160,
) -> list[tuple[float, float, float, float, str, str]]:
    """Iteratively repel (px, py, label, color) annotations to reduce overlap."""
    if not items:
        return []
    n = len(items)
    px = np.array([it[0] for it in items], dtype=float)
    py = np.array([it[1] for it in items], dtype=float)
    lx = px.copy() + 0.18
    ly = py.copy() + 0.28

    x_span = x_bounds[1] - x_bounds[0]
    y_span = y_bounds[1] - y_bounds[0]
    min_dx = x_span * 0.088
    min_dy = y_span * 0.052

    for step in range(iterations):
        alpha = 0.26 * (1.0 - 0.55 * (step / iterations))
        fx = np.zeros(n, dtype=float)
        fy = np.zeros(n, dtype=float)
        for i in range(n):
            for j in range(i + 1, n):
                dx = lx[i] - lx[j]
                dy = ly[i] - ly[j]
                if abs(dx) < min_dx and abs(dy) < min_dy:
                    push_x = (min_dx - abs(dx)) * 0.30 * (1.0 if dx >= 0 else -1.0)
                    push_y = (min_dy - abs(dy)) * 0.55 * (1.0 if dy >= 0 else -1.0)
                    if abs(dy) < min_dy * 0.08:
                        push_y += min_dy * 0.25 * (1.0 if i % 2 == 0 else -1.0)
                    fx[i] += push_x
                    fx[j] -= push_x
                    fy[i] += push_y
                    fy[j] -= push_y

            # Keep anchored near parent point
            fx[i] += (px[i] - lx[i]) * 0.07
            fy[i] += (py[i] - ly[i]) * 0.07

            # Keep off the exact marker
            cdx = lx[i] - px[i]
            cdy = ly[i] - py[i]
            if abs(cdx) < min_dx * 0.25 and abs(cdy) < min_dy * 0.55:
                fy[i] += min_dy * 0.35 * (1.0 if cdy >= 0 else -1.0)

        lx = np.clip(lx + fx * alpha, x_bounds[0], x_bounds[1])
        ly = np.clip(ly + fy * alpha, y_bounds[0], y_bounds[1])

    return [(px[i], py[i], lx[i], ly[i], items[i][2], items[i][3]) for i in range(n)]


def plot_pca_gmm_map(cfg: ProjectConfig | None = None) -> Path:
    """Generate PCA/GMM tactical map of Big-5 players with Spurs & Brentford centroids."""
    cfg = cfg or load_config()
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    ref_season = "2024-2025"

    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        clusters_df = con.execute(
            """
            SELECT
                player_name, team, league, pos_group, minutes,
                cluster_id, cluster_label, pca_1, pca_2
            FROM gold_player_clusters
            WHERE season = ?
            """,
            [ref_season],
        ).df()

        dist_df = con.execute(
            """
            SELECT
                euclidean_z_weighted,
                euclidean_z_weighted_rank,
                euclidean_pca2d_weighted,
                cosine_z_weighted
            FROM gold_club_centroid_distances
            WHERE is_spurs_vs_brentford = TRUE
            LIMIT 1
            """
        ).df()

        total_pairs = con.execute(
            "SELECT COUNT(*) FROM gold_club_centroid_distances"
        ).fetchone()[0]
    finally:
        con.close()

    if clusters_df.empty:
        raise ValueError("gold_player_clusters is empty for season 2024-2025.")

    spurs_df = clusters_df[clusters_df["team"].str.contains("Tottenham", case=False, na=False)].copy()
    brent_df = clusters_df[clusters_df["team"].str.contains("Brentford", case=False, na=False)].copy()

    # Minutes-weighted centroids in PCA-2D
    spurs_w = spurs_df["minutes"].clip(lower=1.0).to_numpy()
    brent_w = brent_df["minutes"].clip(lower=1.0).to_numpy()
    spurs_cx = float(np.average(spurs_df["pca_1"], weights=spurs_w))
    spurs_cy = float(np.average(spurs_df["pca_2"], weights=spurs_w))
    brent_cx = float(np.average(brent_df["pca_1"], weights=brent_w))
    brent_cy = float(np.average(brent_df["pca_2"], weights=brent_w))

    euc_z = float(dist_df.iloc[0]["euclidean_z_weighted"]) if not dist_df.empty else 0.0
    euc_rank = int(dist_df.iloc[0]["euclidean_z_weighted_rank"]) if not dist_df.empty else 0
    pca2d_dist = float(dist_df.iloc[0]["euclidean_pca2d_weighted"]) if not dist_df.empty else 0.0
    cos_z = float(dist_df.iloc[0]["cosine_z_weighted"]) if not dist_df.empty else 0.0

    # Set clean view limits covering 99%+ of Big-5 distribution and all labeled players
    x_lo = min(float(clusters_df["pca_1"].quantile(0.005)), float(spurs_df["pca_1"].min()), float(brent_df["pca_1"].min())) - 0.6
    x_hi = max(float(clusters_df["pca_1"].quantile(0.995)), float(spurs_df["pca_1"].max()), float(brent_df["pca_1"].max())) + 0.6
    y_lo = min(float(clusters_df["pca_2"].quantile(0.005)), float(spurs_df["pca_2"].min()), float(brent_df["pca_2"].min())) - 0.6
    y_hi = max(float(clusters_df["pca_2"].quantile(0.995)), float(spurs_df["pca_2"].max()), float(brent_df["pca_2"].max())) + 0.6

    fig, ax = plt.subplots(figsize=(14.5, 9.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.10)

    # 1. Background: All Big-5 players colored softly by GMM cluster
    for cid in sorted(clusters_df["cluster_id"].dropna().unique()):
        sub = clusters_df[clusters_df["cluster_id"] == cid]
        clabel = str(sub["cluster_label"].iloc[0])
        color = CLUSTER_COLORS.get(int(cid), "#64748b")
        ax.scatter(
            sub["pca_1"],
            sub["pca_2"],
            s=18,
            color=color,
            alpha=0.30,
            edgecolors="none",
            zorder=1,
            label=f"GMM C{int(cid)}: {clabel} (n={len(sub)})",
        )

    # 2. Spurs 24/25 overlay (cyan diamonds with white edges)
    ax.scatter(
        spurs_df["pca_1"],
        spurs_df["pca_2"],
        s=np.clip(spurs_df["minutes"] / 18.0, 55, 165),
        marker="D",
        color="#38bdf8",
        edgecolors="#f8fafc",
        linewidths=1.0,
        alpha=0.95,
        zorder=4,
        label=f"Tottenham Hotspur 24/25 (n={len(spurs_df)})",
    )

    # 3. Brentford 24/25 overlay (orange triangles with dark edges)
    ax.scatter(
        brent_df["pca_1"],
        brent_df["pca_2"],
        s=np.clip(brent_df["minutes"] / 16.0, 60, 175),
        marker="^",
        color="#f97316",
        edgecolors="#fff7ed",
        linewidths=0.9,
        alpha=0.95,
        zorder=4,
        label=f"Brentford 24/25 (n={len(brent_df)})",
    )

    # 4. Minutes-weighted club centroids & distance vector
    ax.annotate(
        "",
        xy=(brent_cx, brent_cy),
        xytext=(spurs_cx, spurs_cy),
        arrowprops=dict(
            arrowstyle="<|-|>",
            color="#facc15",
            lw=2.6,
            mutation_scale=15,
            shrinkA=7,
            shrinkB=7,
        ),
        zorder=6,
    )
    ax.scatter(
        [spurs_cx],
        [spurs_cy],
        s=340,
        marker="*",
        color="#38bdf8",
        edgecolors="#ffffff",
        linewidths=1.6,
        zorder=7,
        label="Spurs Centroid (min-weighted)",
    )
    ax.scatter(
        [brent_cx],
        [brent_cy],
        s=340,
        marker="*",
        color="#f97316",
        edgecolors="#ffffff",
        linewidths=1.6,
        zorder=7,
        label="Brentford Centroid (min-weighted)",
    )

    mid_x = (spurs_cx + brent_cx) / 2.0
    mid_y = (spurs_cy + brent_cy) / 2.0
    ax.annotate(
        (
            f"Spurs ↔ Brentford Vector\n"
            f"Euclidean Z = {euc_z:.3f} (#{euc_rank}/{total_pairs} PL pairs)\n"
            f"PCA-2D = {pca2d_dist:.3f} | Cos Z = {cos_z:.3f}"
        ),
        xy=(mid_x, mid_y),
        xytext=(mid_x - 2.35, mid_y - 2.15),
        fontsize=9.0,
        fontweight="bold",
        color="#fef08a",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor="#facc15", lw=1.4, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.3, connectionstyle="arc3,rad=0.15"),
        zorder=8,
    )

    # 5. Collect key player labels & repel
    label_items: list[tuple[float, float, str, str]] = []
    for full_name, short_label in SPURS_LABELS.items():
        row = spurs_df[spurs_df["player_name"] == full_name]
        if not row.empty:
            r = row.iloc[0]
            label_items.append((float(r["pca_1"]), float(r["pca_2"]), f"{short_label} ({r['pos_group']})", "#bae6fd"))

    for full_name, short_label in BRENTFORD_LABELS.items():
        row = brent_df[brent_df["player_name"] == full_name]
        if not row.empty:
            r = row.iloc[0]
            label_items.append((float(r["pca_1"]), float(r["pca_2"]), f"{short_label} ({r['pos_group']})", "#fed7aa"))

    placed = _repel_labels(
        label_items,
        x_bounds=(x_lo + 0.65, x_hi - 0.65),
        y_bounds=(y_lo + 0.55, y_hi - 0.55),
        iterations=180,
    )
    for px, py, lx, ly, text, color in placed:
        ax.annotate(
            text,
            xy=(px, py),
            xytext=(lx, ly),
            fontsize=8.2,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor=color, lw=0.7, alpha=0.84),
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.7),
            zorder=9,
        )

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.axhline(0, color="#475569", lw=0.8, ls="--", alpha=0.5, zorder=0)
    ax.axvline(0, color="#475569", lw=0.8, ls="--", alpha=0.5, zorder=0)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55, zorder=0)
    ax.set_xlabel("Principal Component 1 (PCA 1 — Progression / Attacking Volume →)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Principal Component 2 (PCA 2 — Associative / Central Creation ↑)", fontsize=11, fontweight="bold", labelpad=8)

    fig.suptitle(
        "Big-5 Tactical Map (PCA / GMM, 2024/25): Tottenham vs. Brentford",
        fontsize=16,
        fontweight="bold",
        color="#f8fafc",
        y=0.955,
    )
    fig.text(
        0.5,
        0.905,
        (
            f"{len(clusters_df):,} Big-5 players colored by GMM cluster · "
            "Global proximity shows Frank's clash was positional (CB/FB), not overall tempo."
        ),
        ha="center",
        fontsize=10.3,
        color="#cbd5e1",
    )

    legend = ax.legend(
        loc="upper left",
        fontsize=8.3,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#475569",
        labelcolor="#f8fafc",
        framealpha=0.92,
        markerscale=1.05,
    )
    legend.set_zorder(10)

    fig.text(
        0.07,
        0.025,
        "Source: FBref 2024/25 (≥ 450 min) via DuckDB Gold. Marker size proportional to minutes played.",
        fontsize=8.4,
        color="#94a3b8",
    )

    out_path = cfg.figures_dir / "pca_gmm_tactical_map.png"
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_pca_gmm_map()
    print(f"Saved: {p}")
