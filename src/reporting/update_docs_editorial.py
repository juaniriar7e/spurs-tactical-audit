"""Update docs/index.html and docs/figures/ with the editorial light-mode Section 7.

Matches the exact visual language of docs/styles.css:
  - Background: #FAF9F6 (warm editorial cream)
  - Accent:     #132257 (Spurs Navy)
  - Positive:   #166534 (editorial forest green)
  - Negative:   #991B1B (editorial crimson)
  - Muted:      #59606D

Also cleans up docs/report_2027.html and the temporary dark-mode banner.
Does NOT include any LightGBM vs PyTorch TacticalMLP content in docs/index.html.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "gold" / "tactical_audit.duckdb"
DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_FIG_DIR = DOCS_DIR / "figures"
REPORTS_FIG_DIR = PROJECT_ROOT / "reports" / "figures"
DOCS_INDEX_PATH = DOCS_DIR / "index.html"
OLD_REPORT_HTML = DOCS_DIR / "report_2027.html"

BG = "#FAF9F6"
PANEL = "#FFFFFF"
NAVY = "#132257"
GREEN = "#166534"
CRIMSON = "#991B1B"
AMBER = "#B45309"
INK = "#121417"
MUTED = "#59606D"
RULE = "#E2E0D8"

SECTION7_START = "<!-- SECTION_7_LIVE_UPDATE_START -->"
SECTION7_END = "<!-- SECTION_7_LIVE_UPDATE_END -->"


def _plot_load_vs_efficiency_editorial(spurs_df: pd.DataFrame, out_paths: list[Path]) -> None:
    df = spurs_df[spurs_df["minutes"] >= 150].copy()
    med_min = float(df["minutes"].median())
    med_bps = float(df["bps_per_90"].median())

    fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    sizes = np.clip(df["xgi_per_90"].fillna(0.0) * 620.0 + 48.0, 48.0, 480.0)
    colors = np.where(
        (df["minutes"] >= med_min) & (df["bps_per_90"] >= med_bps),
        GREEN,
        np.where(
            (df["minutes"] < med_min) & (df["bps_per_90"] >= med_bps),
            NAVY,
            np.where(
                (df["minutes"] >= med_min) & (df["bps_per_90"] < med_bps),
                CRIMSON,
                "#94A3B8",
            ),
        ),
    )

    ax.scatter(
        df["minutes"],
        df["bps_per_90"],
        s=sizes,
        c=colors,
        alpha=0.86,
        edgecolors="#FFFFFF",
        linewidths=0.9,
        zorder=3,
    )

    ax.axvline(med_min, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.65, zorder=2)
    ax.axhline(med_bps, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.65, zorder=2)

    x_min, x_max = float(df["minutes"].min()) - 70, float(df["minutes"].max()) + 110
    y_min, y_max = float(df["bps_per_90"].min()) - 2.0, float(df["bps_per_90"].max()) + 2.6

    ax.text(x_min + 22, y_max - 0.5, "UNDERUSED HIGH-EFFICIENCY", color=NAVY, fontsize=8, fontweight="bold", alpha=0.9)
    ax.text(x_max - 25, y_max - 0.5, "CORE HIGH-LOAD", color=GREEN, fontsize=8, fontweight="bold", ha="right", alpha=0.9)
    ax.text(x_max - 25, y_min + 0.5, "HIGH-LOAD / LOW-OUTPUT", color=CRIMSON, fontsize=8, fontweight="bold", ha="right", alpha=0.9)

    highlights = {"Luca Williams-Barnett", "James Maddison"}
    to_label = highlights | set(df.nlargest(5, "bps_per_90")["player_name"]) | set(df.nlargest(4, "minutes")["player_name"])

    custom_offsets = {
        "Micky van de Ven": (8, 12),
        "Sandro Tonali": (8, -14),
        "Luca Williams-Barnett": (8, 7),
        "James Maddison": (8, -4),
    }

    for _, row in df.iterrows():
        name = str(row["player_name"])
        if name in to_label:
            is_key = name in highlights
            dx, dy = custom_offsets.get(name, (7, 5))
            ax.annotate(
                name,
                (row["minutes"], row["bps_per_90"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.3 if is_key else 7.4,
                fontweight="bold" if is_key else "normal",
                color=NAVY if is_key else INK,
                zorder=4,
            )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Minutes Played (Live FPL 2026/27 · min ≥ 150)", color=INK, fontsize=9.5)
    ax.set_ylabel("BPS per 90", color=INK, fontsize=9.5)
    ax.set_title(
        "Spurs 2026/27: Load vs. Efficiency Matrix",
        color=NAVY,
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=18,
    )
    ax.text(
        0,
        1.02,
        "Bubble size reflects xGI/90 · Dashed lines mark squad medians (as of Dec 26, 2026)",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=8.5,
    )
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(color=RULE, linewidth=0.6, alpha=0.75, zorder=1)

    fig.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, facecolor=BG)
    plt.close(fig)


def _plot_europe_scorers_editorial(targets_df: pd.DataFrame, spurs_df: pd.DataFrame, out_paths: list[Path]) -> None:
    """Plot Winter 2027 Recruitment Matrix: De Zerbi Tactical Fit vs. Live 2025/26-26/27 G+A/90."""
    df = targets_df.copy()
    df["fit_pct"] = pd.to_numeric(df["tactical_fit_percentile"], errors="coerce") * 100.0
    df["ga90"] = pd.to_numeric(df["ga_per_90_latest"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["fit_pct"]).copy()

    def _bucket(pos: str) -> str:
        if pos == "ST":
            return "ST (Clinical #9)"
        if pos in {"FB", "CB"}:
            return "FB/CB (Defensive Depth)"
        return "CM/W_AM (Secondary)"

    df["bucket"] = df["pos_group"].map(_bucket)
    palette = {
        "ST (Clinical #9)": CRIMSON,
        "FB/CB (Defensive Depth)": NAVY,
        "CM/W_AM (Secondary)": "#64748B",
    }

    # Spurs 26/27 current strikers benchmark
    strikers = spurs_df[
        spurs_df["player_name"].str.contains("Solanke|Marmoush", case=False, na=False)
    ].copy()
    strikers["ga90"] = np.where(
        strikers["minutes"] > 0,
        (strikers["goals"] + strikers["assists"]) * 90.0 / strikers["minutes"],
        0.0,
    )
    spurs_st_avg = float(strikers["ga90"].mean()) if not strikers.empty else 0.24

    fig, ax = plt.subplots(figsize=(10.6, 6.6), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    for bucket, color in palette.items():
        sub = df[df["bucket"] == bucket]
        if sub.empty:
            continue
        ax.scatter(
            sub["fit_pct"],
            sub["ga90"],
            s=115 if bucket == "ST (Clinical #9)" else 78,
            c=color,
            alpha=0.88,
            edgecolors="#FFFFFF",
            linewidths=0.9,
            label=bucket,
            zorder=3,
        )

    # Benchmark horizontal line for Spurs' current strikers
    ax.axhline(spurs_st_avg, color=AMBER, linestyle="--", linewidth=1.3, zorder=2, label=f"Spurs ST 26/27 Avg ({spurs_st_avg:.2f} G+A/90)")

    # Plot Solanke & Marmoush reference markers on the left edge
    for _, srow in strikers.iterrows():
        short_name = "Solanke" if "Solanke" in str(srow["player_name"]) else "Marmoush"
        ax.scatter([df["fit_pct"].min() - 1.5], [srow["ga90"]], s=105, c=AMBER, marker="D", edgecolors=INK, linewidths=0.7, zorder=4)
        ax.annotate(
            f"Spurs: {short_name} ({srow['ga90']:.2f})",
            (df["fit_pct"].min() - 1.5, srow["ga90"]),
            xytext=(8, 4),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color=AMBER,
            zorder=5,
        )

    # Annotate key realistic targets
    for _, r in df.iterrows():
        if r["pos_group"] == "ST" or r["ga90"] >= 0.45 or r["fit_pct"] >= 96.5:
            ax.annotate(
                f"{r['player_name']} ({r['pos_group']})",
                (r["fit_pct"], r["ga90"]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=7.3,
                color=INK,
                zorder=4,
            )

    ax.set_xlabel("De Zerbi Tactical Fit Percentile (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("2025/26–2026/27 G+A per 90", color=INK, fontsize=9.5)
    ax.set_title(
        "Winter 2027 Recruitment Matrix: De Zerbi Tactical Fit vs. Live 2026/27 Output",
        color=NAVY,
        fontsize=12.4,
        fontweight="bold",
        loc="left",
        pad=18,
    )
    ax.text(
        0,
        1.02,
        "Realistic targets (gold_winter_2027_realistic_targets) vs. Spurs 26/27 striker baseline",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=8.3,
    )
    ax.legend(frameon=True, facecolor=BG, edgecolor=RULE, fontsize=8, loc="upper left")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(color=RULE, linewidth=0.6, alpha=0.75, zorder=1)

    fig.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, facecolor=BG)
    plt.close(fig)


def _status_role(row: pd.Series, med_min: float, med_bps: float) -> str:
    if row["minutes"] >= med_min and row["bps_per_90"] >= med_bps:
        return '<span class="pos">Core High-Load</span>'
    if row["minutes"] < med_min and row["bps_per_90"] >= med_bps:
        return '<strong>Underused High-Efficiency</strong>'
    if row["minutes"] >= med_min and row["bps_per_90"] < med_bps:
        return '<span class="neg">High-Load / Low-Output</span>'
    return "Depth / Low-Load"


def build_section_7_html(spurs_df: pd.DataFrame, scorers_df: pd.DataFrame) -> str:
    qual = spurs_df[spurs_df["minutes"] >= 150].copy()
    med_min = float(qual["minutes"].median())
    med_bps = float(qual["bps_per_90"].median())

    top15 = spurs_df[spurs_df["minutes"] >= 200].head(15).copy()
    spurs_rows_html = []
    for _, r in top15.iterrows():
        role = _status_role(r, med_min, med_bps)
        name_html = f"<strong>{r['player_name']}</strong>" if r["player_name"] in {"Luca Williams-Barnett", "James Maddison"} else r["player_name"]
        spurs_rows_html.append(
            f"<tr>"
            f"<td>{name_html}</td>"
            f"<td>{r['pos_group']}</td>"
            f"<td class=\"num\">{int(r['starts'])}</td>"
            f"<td class=\"num\">{int(r['minutes'])}</td>"
            f"<td class=\"num\">{int(r['goals'])}</td>"
            f"<td class=\"num\">{int(r['assists'])}</td>"
            f"<td class=\"num\">{float(r['xg']):.2f}</td>"
            f"<td class=\"num\">{float(r['xa']):.2f}</td>"
            f"<td class=\"num\">{float(r['xgi_per_90']):.2f}</td>"
            f"<td class=\"num\"><strong>{float(r['bps_per_90']):.2f}</strong></td>"
            f"<td>{role}</td>"
            f"</tr>"
        )

    lwb = spurs_df[spurs_df["player_name"].str.contains("Williams-Barnett", case=False, na=False)].iloc[0]

    return f"""{SECTION7_START}
      <!-- SECTION 7: GW 10 -> GW 17 LIVE UPDATE -->
      <section id="live-update-2027" class="article-section">
        <p class="section-num">Section 07 · Live Update (GW 10 → GW 17 · Dec 26, 2026)</p>
        <h2>GW 10 → GW 17 Reality Check, Focused Winter 2027 Plan &amp; Verified 2027/28 Pathway</h2>
        <p>Between October (GW 10) and December 26, 2026 (GW 17), Tottenham's season sharpened into three unmistakable storylines: a <strong>3-goal striker drought</strong>, acute <strong>right-sided defensive load</strong> after major departures, and the breakout of academy midfielder <strong>Luca Williams-Barnett</strong> while senior attackers recover from injury.</p>

        <h3>7.1 GW 10 → GW 17 Reality Check: What Changed Since October</h3>
        <div class="kpi-strip" aria-label="Live GW17 squad reality check KPIs">
          <div class="kpi-cell">
            <div class="kpi-label">Striker Drought</div>
            <div class="kpi-value neg">3 Goals</div>
            <div class="kpi-note">Solanke (998m, 2G/1A) + Marmoush (862m, 1G/1A) across 17 PL games.</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">Defensive Load</div>
            <div class="kpi-value">1,395m</div>
            <div class="kpi-note">van Hecke leads after Romero, Spence &amp; Vušković exited (Tosin: 9.75 BPS/90).</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">Academy Breakout</div>
            <div class="kpi-value pos">24.41 BPS/90</div>
            <div class="kpi-note">Luca Williams-Barnett (5 starts, 413m, 1G/1A, 0.41 xGI/90) — #2 in squad.</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">Injured Attackers</div>
            <div class="kpi-value">3 Key</div>
            <div class="kpi-note">Xavi Simons (0m), Kulusevski (83m) &amp; Odobert (0m) — not frozen out.</div>
          </div>
        </div>

        <p><strong>Defensive Concentration:</strong> Following the confirmed exits of <strong>Cristian Romero</strong>, <strong>Djed Spence</strong>, and <strong>Luka Vušković</strong> (sold to Brighton), minutes have compressed tightly onto <strong>Jan Paul van Hecke</strong> (1,395m), <strong>Micky van de Ven</strong> (1,276m), <strong>Andrew Robertson</strong> (1,012m), and <strong>Pedro Porro</strong> (825m), while backup center-back <strong>Tosin</strong> has struggled at <strong>9.75 BPS/90</strong>.</p>
        <p><strong>Attacking Context:</strong> <strong>Xavi Simons</strong> (0m), <strong>Dejan Kulusevski</strong> (83m), and <strong>Wilson Odobert</strong> (0m) are <em>confirmed injured</em>—not out of favor or departed. Their absence created a genuine window for <strong>Luca Williams-Barnett</strong>, who stepped in from a cameo role to become the squad's #2 performer in BPS/90 behind <strong>James Maddison</strong> (32.73 BPS/90).</p>

        <figure class="data-plate wide-bleed">
          <div class="plate-meta">
            <span class="plate-id">FIG. 10 — SPURS 2026/27 LOAD VS. EFFICIENCY MATRIX</span>
            <span class="plate-zoom-hint">Click to expand</span>
          </div>
          <div class="plate-frame">
            <img src="figures/spurs_2627_load_vs_efficiency.png" alt="Spurs 2026/27 minutes played versus BPS per 90 quadrant matrix" loading="lazy" />
          </div>
          <figcaption class="plate-caption"><strong>Minutes played vs. BPS/90 (live FPL 2026/27, min ≥ 150).</strong> Bubble size reflects xGI/90. Luca Williams-Barnett sits clearly in the upper-left <em>Underused High-Efficiency</em> quadrant—second only to James Maddison.</figcaption>
        </figure>

        <h3>7.2 Focused Winter 2027 Action Plan (Post-Departure Gaps)</h3>
        <p>Rather than repeating the full 5-position summer shortlist in <a href="#roadmap-winter">Section 6</a>, January 2027 should concentrate strictly on the <strong>two true post-departure gaps</strong> and resist overspending in attacking midfield:</p>
        <div class="table-card wide-bleed">
          <div class="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Action</th>
                  <th>Position</th>
                  <th>Strategic Rationale</th>
                  <th>Live Target / Link</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><span class="neg"><strong>Priority 1 · Buy</strong></span></td>
                  <td><strong>Clinical #9 (ST)</strong></td>
                  <td>Only 3 goals from Solanke &amp; Marmoush after Richarlison's exit. Must add repeatable penalty-box finishing.</td>
                  <td><strong>Mika Biereth</strong> (Monaco — #1 De Zerbi link-up fit) vs. <strong>Samu Aghehowa</strong> (FC Porto, <code>PPL</code>: 9 PJ, 4G/1A, 0.56 G+A/PJ — physical transition option).</td>
                </tr>
                <tr>
                  <td><strong>Priority 2 · Add Depth</strong></td>
                  <td><strong>Right-Sided CB / RB</strong></td>
                  <td>Directly covers the confirmed departures of <strong>Romero</strong>, <strong>Spence</strong> &amp; <strong>Vušković</strong> and relieves van Hecke / Porro.</td>
                  <td>Prioritize left/right build-up cover from the <a href="#roadmap-winter">Section 6</a> defensive shortlist (Brassier, Theate, Medina, Couto).</td>
                </tr>
                <tr>
                  <td><span class="pos"><strong>Hold · Do Not Overbuy</strong></span></td>
                  <td><strong>W_AM / #10</strong></td>
                  <td><strong>Xavi Simons</strong>, <strong>Kulusevski</strong> &amp; <strong>Odobert</strong> return from injury; overbuying blocks both them and Williams-Barnett.</td>
                  <td>Bridge January with <strong>Maddison</strong>, <strong>Kudus</strong>, <strong>Savinho</strong> &amp; <strong>Luca Williams-Barnett</strong>.</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <figure class="data-plate wide-bleed">
          <div class="plate-meta">
            <span class="plate-id">FIG. 11 — WINTER 2027 RECRUITMENT MATRIX (FIT VS. LIVE OUTPUT)</span>
            <span class="plate-zoom-hint">Click to expand</span>
          </div>
          <div class="plate-frame">
            <img src="figures/europe_2627_scorers_shortlist.png" alt="Winter 2027 Recruitment Matrix comparing De Zerbi tactical fit percentile against 2025/26-26/27 G+A per 90 and Spurs striker baseline" loading="lazy" />
          </div>
          <figcaption class="plate-caption"><strong>De Zerbi tactical fit percentile vs. latest G+A/90 (realistic targets only).</strong> The dashed amber benchmark marks the combined 2026/27 output of Spurs' current strikers (<strong>Solanke</strong> &amp; <strong>Marmoush</strong>)—highlighting which realistic targets deliver <em>both</em> elite system fit and superior end-product.</figcaption>
        </figure>

        <h3>7.3 Verified 2027/28 Pathway: Loan Watch, Academy &amp; Departures Ledger</h3>
        <div class="kpi-strip" aria-label="Verified 2027/28 academy and loan pathway">
          <div class="kpi-cell">
            <div class="kpi-label">Active Loan Watch</div>
            <div class="kpi-value">Mikey Moore</div>
            <div class="kpi-note">1. FC Köln (19yo, 804 Bundesliga min): 3G/1A, 0.45 G+A/90, 3.03 Sh/90, 65.6th pct SoT%, 64.0th pct fouls won — pressing KPI needed to lift from <span class="neg">7.4th pct def. intensity</span>.</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">First-Team Integrated Youth</div>
            <div class="kpi-value pos">4 Active</div>
            <div class="kpi-note"><strong>Luca Williams-Barnett</strong> (413m, 24.41 BPS/90), <strong>Archie Gray</strong> (974m), <strong>Mathys Tel</strong> (581m), <strong>Lucas Bergvall</strong> (250m).</div>
          </div>
          <div class="kpi-cell">
            <div class="kpi-label">Loan-Out Candidates (0 PL m)</div>
            <div class="kpi-value">5 Prospects</div>
            <div class="kpi-note"><strong>Ashley Phillips</strong>, <strong>Dane Scarlett</strong>, <strong>Callum Olusesi</strong>, <strong>Jun'ai Byfield</strong>, <strong>Luca Gunter</strong> — target Championship / Eredivisie loans.</div>
          </div>
        </div>

        <div class="table-card wide-bleed">
          <div class="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Player</th>
                  <th>Status (2025/26–2026/27)</th>
                  <th>Club / Context</th>
                  <th>Audit Note</th>
                </tr>
              </thead>
              <tbody>
                <tr><td><strong>Cristian Romero</strong></td><td><span class="neg">Confirmed Out</span></td><td>Departed</td><td>Major loss in right-sided CB progression &amp; duels.</td></tr>
                <tr><td><strong>Djed Spence</strong></td><td><span class="neg">Confirmed Out</span></td><td>Departed</td><td>Reduced fullback rotation behind Porro &amp; Robertson.</td></tr>
                <tr><td><strong>Richarlison</strong></td><td><span class="neg">Confirmed Out</span></td><td>Departed</td><td>Left ST load solely on Solanke &amp; Marmoush.</td></tr>
                <tr><td><strong>Luka Vušković</strong></td><td><span class="neg">Sold</span></td><td>Brighton (1,290m PL)</td><td>Permanent sale — not a loanee; not in 27/28 pathway.</td></tr>
                <tr><td><strong>Brennan Johnson</strong></td><td><span class="neg">Sold</span></td><td>Everton</td><td>Confirmed outgoing transfer.</td></tr>
                <tr><td><strong>Kevin Danso</strong></td><td><span class="neg">Sold</span></td><td>Sunderland</td><td>Confirmed outgoing transfer.</td></tr>
                <tr><td><strong>Pape Matar Sarr</strong></td><td><span class="neg">Sold</span></td><td>Juventus</td><td>Confirmed outgoing transfer.</td></tr>
                <tr><td><strong>Randal Kolo Muani</strong></td><td><span class="neg">Out</span></td><td>Juventus</td><td>Confirmed outgoing move.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>
{SECTION7_END}"""


def main() -> None:
    if OLD_REPORT_HTML.exists():
        OLD_REPORT_HTML.unlink()
        print(f"Deleted {OLD_REPORT_HTML}")

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        spurs_df = con.execute(
            """
            SELECT player_name, pos_group, starts, minutes, goals, assists, xg, xa, xgi_per_90, bps_per_90
            FROM live_fpl_2627_players
            WHERE team_name = 'Spurs'
            ORDER BY bps_per_90 DESC
            """
        ).df()
        scorers_df = con.execute(
            """
            SELECT pos_group, player_name, current_club_2627, tactical_fit_percentile, ga_per_90_latest
            FROM gold_winter_2027_realistic_targets
            ORDER BY pos_group, rank
            """
        ).df()
    finally:
        con.close()

    _plot_load_vs_efficiency_editorial(
        spurs_df,
        [
            DOCS_FIG_DIR / "spurs_2627_load_vs_efficiency.png",
            REPORTS_FIG_DIR / "spurs_2627_load_vs_efficiency.png",
        ],
    )
    _plot_europe_scorers_editorial(
        scorers_df,
        spurs_df,
        [
            DOCS_FIG_DIR / "europe_2627_scorers_shortlist.png",
            REPORTS_FIG_DIR / "europe_2627_scorers_shortlist.png",
        ],
    )

    html = DOCS_INDEX_PATH.read_text(encoding="utf-8")

    # 1. Remove temporary dark-mode banner if present
    html = re.sub(
        r'\s*<div style="background:#161b22;.*?</div>',
        "",
        html,
        flags=re.DOTALL,
    )

    # 2. Update readtime & TOC links cleanly (idempotent)
    html = html.replace("10 min read · 9 figures", "13 min read · 11 figures")
    html = html.replace("Contents · 8 Sections", "Contents · 9 Sections")

    if 'href="#live-update-2027"' not in html:
        html = html.replace(
            '<li class="toc-item"><a class="toc-link" href="#methodology">Methodology &amp; Limits</a></li>',
            '<li class="toc-item"><a class="toc-link" href="#live-update-2027">7. Live Update &amp; Jan 2027</a></li>\n'
            '          <li class="toc-item"><a class="toc-link" href="#methodology">Methodology &amp; Limits</a></li>',
        )
        html = html.replace(
            '<li><a href="#methodology">Methodology &amp; Limits</a></li>',
            '<li><a href="#live-update-2027">7. Live Update &amp; Jan 2027</a></li>\n'
            '          <li><a href="#methodology">Methodology &amp; Limits</a></li>',
        )

    # 3. Insert/replace Section 7 before <!-- METHODOLOGY -->
    section_7 = build_section_7_html(spurs_df, scorers_df)
    if SECTION7_START in html and SECTION7_END in html:
        html = re.sub(
            rf"{re.escape(SECTION7_START)}.*?{re.escape(SECTION7_END)}",
            section_7,
            html,
            flags=re.DOTALL,
        )
    else:
        html = html.replace("<!-- METHODOLOGY -->", f"{section_7}\n\n      <!-- METHODOLOGY -->", 1)

    DOCS_INDEX_PATH.write_text(html, encoding="utf-8")
    print(f"Updated {DOCS_INDEX_PATH}")
    print(f"Updated {DOCS_FIG_DIR / 'spurs_2627_load_vs_efficiency.png'}")
    print(f"Updated {DOCS_FIG_DIR / 'europe_2627_scorers_shortlist.png'}")


if __name__ == "__main__":
    main()
