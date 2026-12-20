# Tottenham Hotspur Tactical Audit (2024–2026): Why Thomas Frank Failed, What the Data Says About Roberto De Zerbi, and How to Build the Squad

*An independent, data-driven investigation across Europe's Big Five leagues (1,701 players in 2024/25), three Premier League seasons of match-by-match data (2024/25–2026/27), and 70 European managerial systems.*

---

## Executive Summary: Five Findings (Including Where the Data Surprised Us)

When Tottenham Hotspur parted ways with Ange Postecoglou after winning the 2024/25 UEFA Europa League and hired Brentford's Thomas Frank, the surface-level narrative was simple: *"Spurs traded chaos for structure."*

Looking closely at the numbers across three seasons tells a far more nuanced—and far more honest—story. Some of our initial assumptions were confirmed; others were overturned by the data:

1. **Thomas Frank's attack collapsed by 31%—and injuries do NOT explain it.**  
   Under Postecoglou in 2024/25, Spurs generated **1.58 expected goals (xG) per match** despite finishing with a poor points tally. Under Frank in 2025/26, Spurs dropped to **1.09 xG per match** (`-31%`) and **0.73 expected assists (xA)**, while Brentford *without* Frank stayed right at **1.59 xG per match**. Crucially, checking every single 2025/26 match shows **zero link between squad health and attacking output**: whether Spurs had a healthy core or a depleted XI, their xG stayed flat at **1.09 per match**. Injuries cost Spurs roughly **0.47 points per match** (`1.30` vs. `0.83`), but the attacking drought was structural.
2. **Spurs and Brentford were not polar opposites overall—the clash was specifically in the back four.**  
   On team-wide averages, Spurs and Brentford ranked 35th-closest out of 190 Premier League club pairs. The real breakdown happened when matching **individual Spurs players to Frank's positional demands**: Frank ranked **#33 out of 70 European managers**, with an overall fit near zero (`+0.005`) and **negative fit on Spurs' high-quality core (`-0.071`)**, driven by a severe clash with Spurs' centre-backs (`-0.141`) and full-backs (`-0.207`).
3. **The 2025/26 transfer window actively fought against its own manager.**  
   Of Tottenham's major 2025/26 signings, only **João Palhinha** (`83.6%` Frank fit) matched Thomas Frank's blueprint—and he promptly logged 2,192 minutes at a strong `21.3` performance score per 90. Meanwhile, the club signed **Xavi Simons** (`7.8%` Frank fit) and **Randal Kolo Muani** (`10.7%` Frank fit, collapsing to `8.2` per 90)—two players stylistically opposite to what Frank's system demands.
4. **Roberto De Zerbi was NOT the #1 theoretical match in Europe—he ranked #6 on our realistic shortlist (#8 overall), and early 2026/27 results show clear progress at home.**  
   Based strictly on Spurs' 2024/25 players and lowest transition cost (excluding former Spurs managers and untouchable superclubs), **Sebastian Hoeneß (Stuttgart, #1)**, **Vincenzo Italiano (Bologna, #2)**, and **Marco Baroni (Lazio, #3)** offered even smoother fits. Still, **De Zerbi (#6 realistic)** is a massive upgrade over Frank (`#30` realistic / `#33` overall), cutting goals conceded from **1.71 → 1.10 per match** across his first 10 Premier League games, lifting home xG by **+34%** (`1.15 → 1.54`) and home chance creation by **+70%** (`0.79 → 1.33 xA`). Away form (`0.95` xG/match) remains the clear work-in-progress.
5. **Several players defied their statistical warnings.**  
   An honest audit must highlight where real-world context beats raw numbers: **Micky van de Ven** was flagged as a poor fit for Frank (`2.1%`) yet still played over 3,000 minutes once healthy; young talents **Mathys Tel**, **Lucas Bergvall**, and **Archie Gray** looked weak in raw 2024/25 snapshots due to age, short loans, or playing out of position; and 2026/27 midfield additions **Mateus Fernandes** and **Conor Gallagher** are outperforming their pre-transfer stylistic warnings under De Zerbi.

---

## 1. The Autopsy: Why Thomas Frank's Tottenham Stalled

### The Team-Level Drop (2024/25 → 2025/26 → 2026/27)

Before looking at any complex model, the match-by-match Premier League numbers across three managerial eras lay out the core story:

| Era (Club) | Matches | Points / Match | Goals For | Goals Against | xG / Match | xA / Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Postecoglou 24/25** (Spurs) | 38 | 1.00 | 1.68 | 1.71 | **1.58** | 0.95 |
| **Thomas Frank 25/26** (Spurs) | 38 | 1.08 | 1.26 | 1.50 | **1.09** | 0.73 |
| **Roberto De Zerbi 26/27** (Spurs, GW 1–10) | 10 | **1.20** | 1.00 | **1.10** | **1.24** | **0.96** |
| *Benchmark: Brentford 24/25 (with Frank)* | 38 | 1.47 | 1.74 | 1.50 | 1.61 | 1.01 |
| *Benchmark: Brentford 25/26 (without Frank)* | 38 | 1.39 | 1.45 | 1.37 | **1.59** | 0.95 |

Brentford did not miss a beat after Frank left (`1.61 → 1.59 xG/match`). Tottenham, by contrast, lost nearly half a goal of expected attacking output every single game (`-0.49 xG/match`) while gaining only `0.08` points per match.

### Home Meltdown and Big-6 Struggles

Splitting 2025/26 by venue and opponent quality reveals *where* Frank's Spurs broke down—and how quickly De Zerbi flipped the script at home:

| Context Split | Frank 25/26 (Pts · xG · xA) | De Zerbi 26/27 GW 1–10 (Pts · xG · xA) | Shift under De Zerbi |
| --- | --- | --- | --- |
| **Home** *(19 vs. 5 games)* | **0.79 Pts** · 1.15 xG · 0.79 xA | **1.40 Pts** · **1.54 xG** · **1.33 xA** | **+0.61 Pts · +34% xG · +70% xA** |
| **Away** *(19 vs. 5 games)* | 1.37 Pts · 1.03 xG · 0.67 xA | 1.00 Pts · 0.95 xG · 0.58 xA | Away attack still lagging |
| **vs. Big 6** *(10 vs. 2 games)* | **0.60 Pts** · 0.85 xG · 0.48 xA | **2.00 Pts** · 1.18 xG · 0.65 xA | Early defensive steel (`0.50` GA/match) |
| **vs. Rest of League** *(28 vs. 8 games)* | 1.25 Pts · 1.18 xG · 0.82 xA | 1.00 Pts · 1.26 xG · 1.04 xA | Higher creation (`+27% xA`), low finishing |

Frank's Tottenham won fewer than **0.80 points per match at Tottenham Hotspur Stadium**—a fatal flaw for a club expected to break down low blocks at home—and conceded **2.00 goals per match** against the Big Six.

![Spurs Consistency and Context Splits 25/26 vs 26/27](figures/consistency_and_context_splits.png)

### The "Injury Excuse" Test: Separating Bad Luck from Bad Fit

A fair criticism of any 2025/26 autopsy is injuries: Dejan Kulusevski missed the entire season, James Maddison played just 34 minutes, and Dominic Solanke and Destiny Udogie missed long stretches. To test how much of the collapse was injuries versus tactics, we tracked the **percentage of minutes played by Spurs' 2024/25 Core XI** in every single 2025/26 match:

- **Impact on Expected Goals (xG):** **None** (correlation `r = +0.06`, statistically indistinguishable from zero). In the 20 matches with Spurs' *healthiest* lineups, they averaged **1.094 xG**. In the 18 matches with their *most depleted* lineups, they averaged **1.088 xG**.
- **Impact on Points:** **Meaningful** (`r = +0.32`). Healthier lineups earned **1.30 points per match** vs. **0.83 points per match** when heavily depleted (`+0.47` points per match).

**The takeaway:** Injuries explain why Tottenham hovered near the bottom half of the table in points—but they do **not** explain why the team couldn't create chances. The `1.09 xG` ceiling was baked into the tactical mismatch.

![Availability vs Expected Goals in 2025/26](figures/availability_vs_xg_2526.png)

### Where the Roster Clashed with Frank's Blueprint

Mapping all 1,701 players across Europe's Big Five leagues (2024/25) shows why Spurs' squad struggled to execute Frank's mid-low block, aerial-duel, and direct-transition game:

- **Spurs' defenders were built for high-line possession, not box defending.**  
  **Micky van de Ven** (`2.1%` Frank fit) and **Ben Davies** (`24.1%`) both triggered hard aerial-duel dealbreakers for Frank's system. **Pedro Porro** and **Destiny Udogie** are elite progressive ball-movers who lost their best attacking patterns when asked to sit deeper.
- **Even the squad's biggest winners under De Zerbi suffered under Frank.**  
  In our 2D Squad Audit separating **Intrinsic Quality** (efficiency per 100 touches, so lower-volume players aren't penalized) from **Tactical Fit**, moving from Frank to De Zerbi lifts **Micky van de Ven** by **+72.7 percentile points** (`2.1% → 74.8%`), **Destiny Udogie** by **+34.3 points** (`60.2% → 94.6%`), **Dominic Solanke** by **+20.5 points** (`43.2% → 63.6%`), and **Cristian Romero** by **+14.1 points** (`73.2% → 87.3%`).

![PCA and GMM Tactical Map of Europe's Big Five Leagues](figures/pca_gmm_tactical_map.png)

![2D Squad Audit Quadrants: Frank vs De Zerbi](figures/squad_audit_quadrants_2d.png)

---

## 2. The Counterfactual: What Players Would Have Made Thomas Frank Work?

If Tottenham's board had committed to building *for* Thomas Frank instead of hiring him for an ill-suited roster, our scouting engine—filtering Europe's Big Five leagues (2024/25) for players in the **Top 25% of positional quality**, under age 30, with zero dealbreakers—points to a completely different recruitment profile:

| Position | Top Targets for Thomas Frank's System | Structural Gap They Solved |
| --- | --- | --- |
| **Centre-Back** | **Leo Skiri Østigård** (Rennes), **Mickael Nade** (Saint-Étienne), **Mohamed Abdelmoneim** (Nice) | Aerial box dominance and clearances where van de Ven & Davies were exposed. |
| **Full-Back** | **Marcos Llorente** (Atlético Madrid), **Przemysław Frankowski** (Lens), **Alessio Zerbin** (Venezia) | Physical touchline runners and high-volume crossers over inverted playmakers. |
| **Central Midfield** | **Pepelu / José Luis García Vayá** (Valencia), **Dani Ceballos** (Real Madrid), **Youri Tielemans** (Aston Villa) | Defensive-third steel, set-piece delivery, and direct vertical passing. |
| **Winger / AM** | **Chidera Ejuke** (Sevilla), **Yankuba Minteh** (Brighton), **Jann-Fiete Arp** (Holstein Kiel) | Direct transition pace and defensive work rate without needing slow buildup. |
| **Striker** | **Alexander Sørloth** (Atlético Madrid), **Gonçalo Ramos** (PSG), **Serhou Guirassy** (Dortmund) | Physical aerial focal points to win long balls and turn transitions into high-value shots. |

Instead, Tottenham's actual 2025/26 recruitment gave Frank **only one** player who fit that mold (**João Palhinha**, `83.6%` Frank fit), while spending heavily on **Xavi Simons** (`7.8%` Frank fit) and **Randal Kolo Muani** (`10.7%` Frank fit). It was a classic disconnect between coaching appointment and recruitment strategy.

![Thomas Frank Autopsy: Post-Mortem & Feature Drivers](figures/lgbm_shap_frank_autopsy.png)

---

## 3. Who Should Spurs Have Hired? (Realistic Managerial Shortlist)

Flipping the question around: **rather than tearing up a squad to suit a manager, which realistically attainable European managers best fit the players Tottenham already had in 2024/25?**

We evaluated **70 European club systems** with full five-line coverage (`CB`, `FB`, `CM`, `W_AM`, `ST`), normalizing within each league so Premier League, Ligue 1, Bundesliga, La Liga, and Serie A are compared fairly, and scoring each manager on **Player-Level Positional Fit** plus **Transition Cost** (how many Spurs starters are boosted vs. how many clash with the system).

To make the shortlist actionable, we exclude three unrealistic candidates from the continuous ranking *(still preserved in the full European database)*: **Antonio Conte** (#3 overall — former Spurs manager, 2021–2023), **Xabi Alonso** (#7 overall — untouchable Leverkusen / Real Madrid trajectory), and **Luis Enrique** (#9 overall — untouchable at Paris S-G):

| Realistic Rank | Manager (2024/25) | Club | Squad Fit | High-Talent Core Fit | Transition Cost *(lower = better)* | Core Players Boosted / Clashed |
| ---: | --- | --- | ---: | ---: | ---: | :---: |
| **1** | **Sebastian Hoeneß** | Stuttgart | `+0.172` | `+0.225` | **0.077** | **11 / 2** |
| **2** | **Vincenzo Italiano** | Bologna | `+0.106` | `+0.211` | **0.054** | **8 / 1** |
| **3** | **Marco Baroni** | Lazio | `+0.165` | `+0.309` | 0.153 | 10 / 4 |
| **4** | **Míchel** | Girona | `+0.159` | `+0.213` | 0.160 | 11 / 2 |
| **5** | **Carlos Corberán** | Valencia | `+0.091` | `+0.057` | 0.115 | 7 / 3 |
| **6** | **Roberto De Zerbi** | **Marseille** | **`+0.150`** | **`+0.221`** | **0.180** | **`9 / 4`** |
| **7** | **Gian Piero Gasperini** | Atalanta | `+0.182` | `+0.331` | 0.214 | 9 / 4 |
| **8** | **Bruno Génésio** | Lille | `+0.187` | `+0.292` | 0.220 | 9 / 5 |
| **30** | **Thomas Frank** | **Brentford** | **`+0.005`** | **`-0.071`** | **0.302** | **`6 / 6`** |
| 66 | *José Bordalás (extreme)* | *Getafe* | `-0.252` | — | *0.520* | *Worst structural fit* |

**Key Takeaway:** **Sebastian Hoeneß (#1)** would have been the single cleanest plug-and-play appointment in Europe (`11` core players boosted, only `2` clashing). **Roberto De Zerbi (#6 realistic)** sits comfortably inside Europe's attainable elite—boosting Spurs' core (`+0.221`) with nearly half the transition friction of Thomas Frank (`0.180` vs. `0.302`).

![Suggested Managers vs Thomas Frank, Roberto De Zerbi, and Getafe](figures/suggested_managers_table.png)

---

## 4. The De Zerbi Era So Far (2026/27, GW 1–10)

Ten league matches is still a small sample, so we apply a **small-sample statistical adjustment** (pulling noisy early averages back toward positional baselines based on minutes played) alongside 5-match rolling trends.

Even with that conservative guardrail, the early signs under De Zerbi are encouraging:
- **Defensive control:** Goals conceded dropped from **1.71/match** (Postecoglou) and **1.50/match** (Frank) to **1.10/match**.
- **Home dominance restored:** Home xG jumped **+34%** (`1.15 → 1.54`) and home xA surged **+70%** (`0.79 → 1.33`).
- **Top performers (adjusted per 90):** **James Maddison** (`22.1`), **Mohammed Kudus** (`21.1`, up from `15.1` under Frank!), **Sávio / Savinho** (`19.4`), **Mateus Fernandes** (`19.1`), **Conor Gallagher** (`18.7`), and **Mathys Tel** (`18.5`).

![Tottenham 5-Match Rolling Trajectory and De Zerbi Early Performance](figures/rolling_adaptation_and_shrinkage.png)

---

## 5. Grading Tottenham's 2025/26 and 2026/27 Signings

By tracing every post-2024/25 signing back to their full **2024/25 European club stats** (where complete event data is available) and comparing that against their actual Tottenham output in 2025/26 and 2026/27, a sharp split emerges between the two transfer windows:

| Window | Player | Previous Club (24/25) | Quality (24/25) | Frank Fit | De Zerbi Fit | Spurs 25/26 (Min · Perf) | Spurs 26/27 (Min · Adj. Perf) | Assessment |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| **25/26** | **João Palhinha** | Bayern Munich | 26.6% | **83.6%** | 33.3% | 2,192m · **21.3** | 0m · — | Built for Frank; sidelined under De Zerbi |
| **25/26** | **Xavi Simons** | RB Leipzig | 64.6% | **7.8%** | **67.0%** | 1,747m · 17.8 | 0m · — | Severe Frank mismatch; fits De Zerbi when fit |
| **25/26** | **Randal Kolo Muani** | Juventus | 62.8% | **10.7%** | 49.8% | 1,655m · **8.2** | 0m · — | Frank mismatch; sharpest 25/26 output drop |
| **25/26** | **Mohammed Kudus** | West Ham | 73.9% | 56.9% | **75.7%** | 1,535m · 15.1 | 534m · **21.1** | **Unlocked by De Zerbi** (+6.0/90 jump) |
| **25/26** | **Conor Gallagher** | Atlético Madrid | 15.2% | 20.2% | 16.2% *(Veto)* | 1,183m · 16.1 | 316m · **18.7** | **Surprise:** pressing energy beating model warning |
| **26/27** | **Sávio (Savinho)** | Man City | **97.9%** | 78.2% | **99.6%** | — | 330m · **19.4** | **Elite De Zerbi Fit** — consistent creator |
| **26/27** | **Jan Paul van Hecke** | Brighton | **95.8%** | 37.7% | **97.6%** | — | 900m · 17.0 | **Elite De Zerbi Fit** — #6 CB in all of Europe |
| **26/27** | **Andrew Robertson** | Liverpool | **91.9%** | 37.4% | **94.0%** | — | 664m · 17.7 | **Elite De Zerbi Fit** — veteran ball-progression |
| **26/27** | **Omar Marmoush** | Eint. Frankfurt | **100.0%** | 42.1% | **88.5%** | — | 653m · 16.6 | **Elite De Zerbi Fit** — high xGI (`0.27/90`) |
| **26/27** | **Marcos Senesi** | Bournemouth | 45.2% | 67.5% | **92.8%** | — | 178m · 14.3 | Strong stylistic depth (small sample) |
| **26/27** | **Mateus Fernandes** | Southampton | 64.9% | **89.8%** | 63.2% *(Veto)* | — | 513m · **19.1** | **Surprise:** thriving in pressing/defensive work |
| **26/27** | **Sandro Tonali** | Newcastle Utd | 46.3% | 57.2% | 42.8% | — | 877m · 17.6 | Reliable engine (`Elite Consistency`), modest buildup |
| **26/27** | **Tosin Adarabioyo** | Chelsea | 71.6% | 40.3% | 43.5% | — | 75m · 15.5 | Stylistic backup (small sample) |

The **2026/27 recruitment** is dramatically more coherent than 2025/26: **Savinho (`99.6%`)**, **Jan Paul van Hecke (`97.6%`)**, **Andrew Robertson (`94.0%`)**, **Marcos Senesi (`92.8%`)**, **Omar Marmoush (`88.5%`)**, and **Mohammed Kudus (`75.7%`)** are textbook De Zerbi profiles.

---

## 6. Squad Roadmap & Out-of-Sample Validated Upgrades

### Clear Squad Decisions for the De Zerbi Blueprint
- **Untouchable Core:** **Destiny Udogie** (`94.6%` fit), **Cristian Romero** (`87.3%`), **Djed Spence** (`87.0%`), **Pedro Porro** (`85.8%`), **Micky van de Ven** (`74.8%`), **Rodrigo Bentancur** (`70.8%`), plus 26/27 additions **van Hecke**, **Savinho**, **Kudus**, and **Marmoush**.
- **Reposition, Don't Discard:** **Dejan Kulusevski** (`86.6%` fit) and **James Maddison** (`60.5%` fit, leading Spurs in 26/27 adjusted performance) belong in central creative pockets rather than isolated touchline 1v1 roles.
- **Protect Young Context Outliers:** **Mathys Tel**, **Lucas Bergvall**, and **Archie Gray** all looked artificially low in 2024/25 due to age, short loans, or playing emergency centre-back. They should be developed, not sold.
- **Clear Transfer Exits (Structural Mismatches):** **Yves Bissouma** (`31.8%` fit), **Kevin Danso** (`43.0%`), **Radu Drăgușin** (`45.4%`), **Pape Matar Sarr** (`45.8%`), and **Brennan Johnson** (`45.0%` fit—transition finisher who struggles against packed defences).

### January 2027 Realistic Transfer Targets (Validated Out-of-Sample in 2025/26–2026/27)

An unconstrained scouting model inevitably surfaces untouchable superstars (Lamine Yamal, Luis Díaz, Achraf Hakimi). To build an **actionable January 2027 shortlist**, we applied strict market-realism filters:
- **Excluded untouchable selling clubs:** Real Madrid, Barcelona, Paris S-G, Bayern Munich, Manchester City, Liverpool, and Arsenal (both in 2024/25 and after any 25/26–26/27 transfer).
- **Excluded players already at Spurs** (including 2025/26–2026/27 arrivals like van Hecke, Savinho, Kudus, Marmoush, Tonali, and Mateus Fernandes).
- **Strict quality & validation gates:** Age ≤ 27, Top 25% positional quality, zero De Zerbi dealbreakers, and **confirmed out-of-sample performance in Europe's Big Five leagues in 2025/26–2026/27** (where >76% of our 24/25 scouting picks validated their profiles).

| Priority Need | #1 Target | #2 Target | #3 Target | Latest 25/26–26/27 Validation Highlight |
| --- | --- | --- | --- | --- |
| **Priority 1: Press-Resistant CM** | **Mattéo Guendouzi** (Lazio, 25) | **Adrian Bernabe** (Parma, 23) | **Nicolò Barella** (Inter, 27) | Bernabe: 94th pct fouls won, 87th pct SoT%; Barella: `0.40` G+A/90 in 26/27. |
| **Priority 1: 1v1 Winger / AM** | **Rafael Leão** (Milan, 25) | **Amad Diallo** (Man Utd, 22) | **Fer López** (Celta Vigo) | Leão: `0.58` G+A/90, 86th pct fouls won; Amad: 80th pct defensive intensity. |
| **Priority 2: Progressive FB** | **Yan Couto** (Como, 22) | **Maximilian Mittelstädt** (Stuttgart, 27) | **Juan Miranda** (Bologna, 24) | Mittelstädt: 98th pct def. intensity (`4.42/90`); Miranda: `0.65` G+A/90 in 26/27. |
| **Priority 2: Link-Up Striker** | **Mika Biereth** (Monaco, 21) | **Ermedin Demirović** (Stuttgart, 26) | **Marcus Thuram** (Inter, 26) | Thuram: `1.12` G+A/90 in 26/27; Demirović: `0.71` G+A/90 in 26/27. |
| **Depth: Ball-Playing CB** | **Lilian Brassier** (Frankfurt, 24) | **Arthur Theate** (Bologna, 24) | **Facundo Medina** (Leverkusen, 25) | Brassier: 73rd pct def. intensity (`2.75/90`), 75th pct fouls won in 26/27. |

![Out-of-Sample Validation of 24/25 Scouting Targets in 25/26–26/27](figures/knn_validation_2527_radar.png)

![Tactical Radar Profiles: Spurs Defenders, Wingers, and Top Scouting Targets](figures/tactical_radar_profiles.png)

---

## Brief Note on Data & Transparency

- **Two complementary data scopes:** Complete tactical profiling (passing, carries, tackles by zone, aerials, take-ons, shot-creating actions) uses the full **2024/25 Big Five European Leagues** dataset (1,701 eligible players). Because FBref discontinued Opta-powered advanced tables from 2025/26 onward, longitudinal tracking for **2025/26 and 2026/27** uses match-by-match Premier League data (xG, xA, BPS, minutes, defensive actions) plus basic Big-5 European intensity/shooting stats—never fabricating missing metrics.
- **No confirmation bias:** Where predictive models were noisy (such as individual player-level regressions across small samples) or where players outperformed their pre-transfer warnings (van de Ven in 25/26; Mateus Fernandes and Conor Gallagher in 26/27), those tensions are stated plainly alongside the team-level evidence.
