"""Deterministic high-fidelity Bronze dataset generator matching FBref + Understat schemas.

Produces:
  - data/bronze/match_logs/fbref_match_logs.parquet      (~3,800 rows: Brentford 21/22-24/25 + Spurs 24/25-26/27)
  - data/bronze/match_logs/understat_match_logs.parquet
  - data/bronze/season_totals/fbref_season_totals.parquet (~1,750 rows across Big-5 leagues, 24/25 & 25/26)
  - data/bronze/season_totals/understat_season_totals.parquet

Used for reproducible end-to-end verification and offline demos while live scraping is handled
by fbref_scraper.py and understat_scraper.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.config_loader import ProjectConfig
from src.ingestion.fbref_scraper import FBREF_MATCH_SCHEMA, FBREF_SEASON_SCHEMA
from src.ingestion.understat_scraper import UNDERSTAT_MATCH_SCHEMA, UNDERSTAT_SEASON_SCHEMA


@dataclass(frozen=True)
class PlayerArchetype:
    """Latent tactical and quality traits for generating realistic counting statistics."""

    player_id: str
    player_name: str
    understat_name: str
    team: str
    league: str
    pos_raw: str
    pos_group: str
    age: float
    # Latent traits in roughly [-2.0, +2.0]
    talent: float            # Intrinsic efficiency per 100 touches / quality
    de_zerbi_trait: float    # Short passing, xGBuildup, press-resistance, 1v1 take-ons
    frank_trait: float       # Aerials, def-3rd tackles, clearances, long balls, crosses/set-pieces
    volume: float = 0.0      # Touch/minute volume factor (Tel has negative volume, Son positive)
    turnover_risk: float = 0.0
    aerial_override: float | None = None
    short_pass_override: float | None = None
    def_3rd_override: float | None = None
    take_on_override: float | None = None
    minutes_share: float = 0.82


# Realistic positional base rates (per 90 minutes)
POS_BASE: dict[str, dict[str, float]] = {
    "CB": {
        "touches_90": 68.0, "mid_3rd_share": 0.42, "att_pen_90": 1.1,
        "pass_att_90": 58.0, "pass_cmp_pct": 0.87, "short_share": 0.44, "short_cmp_pct": 0.91,
        "long_share": 0.17, "prog_pass_90": 3.8, "prog_carry_90": 1.4, "prog_rec_90": 0.6,
        "tackles_90": 1.6, "tkl_won_pct": 0.63, "def_3rd_tkl_90": 1.05, "att_3rd_tkl_90": 0.08,
        "int_90": 1.2, "blk_90": 1.3, "clr_90": 4.2, "aer_att_90": 4.2, "aer_won_pct": 0.61,
        "takeon_att_90": 0.4, "takeon_pct": 0.55, "misc_disp_90": 0.7,
        "sca_90": 0.65, "sca_live_share": 0.72, "sca_dead_share": 0.05,
        "cross_90": 0.2, "cross_pa_90": 0.05, "shots_90": 0.55, "npxg_90": 0.05,
        "xg_buildup_90": 0.28, "xg_chain_90": 0.34,
    },
    "FB": {
        "touches_90": 66.0, "mid_3rd_share": 0.41, "att_pen_90": 1.9,
        "pass_att_90": 49.0, "pass_cmp_pct": 0.80, "short_share": 0.45, "short_cmp_pct": 0.87,
        "long_share": 0.14, "prog_pass_90": 4.2, "prog_carry_90": 2.4, "prog_rec_90": 3.8,
        "tackles_90": 2.2, "tkl_won_pct": 0.60, "def_3rd_tkl_90": 1.15, "att_3rd_tkl_90": 0.28,
        "int_90": 1.1, "blk_90": 1.0, "clr_90": 2.3, "aer_att_90": 2.1, "aer_won_pct": 0.49,
        "takeon_att_90": 1.6, "takeon_pct": 0.48, "misc_disp_90": 1.6,
        "sca_90": 2.1, "sca_live_share": 0.68, "sca_dead_share": 0.14,
        "cross_90": 3.4, "cross_pa_90": 0.55, "shots_90": 0.85, "npxg_90": 0.07,
        "xg_buildup_90": 0.30, "xg_chain_90": 0.44,
    },
    "CM": {
        "touches_90": 67.0, "mid_3rd_share": 0.57, "att_pen_90": 1.8,
        "pass_att_90": 54.0, "pass_cmp_pct": 0.85, "short_share": 0.47, "short_cmp_pct": 0.90,
        "long_share": 0.14, "prog_pass_90": 5.1, "prog_carry_90": 1.9, "prog_rec_90": 3.1,
        "tackles_90": 2.3, "tkl_won_pct": 0.58, "def_3rd_tkl_90": 0.95, "att_3rd_tkl_90": 0.32,
        "int_90": 1.1, "blk_90": 1.1, "clr_90": 1.4, "aer_att_90": 2.2, "aer_won_pct": 0.49,
        "takeon_att_90": 1.7, "takeon_pct": 0.52, "misc_disp_90": 1.9,
        "sca_90": 2.5, "sca_live_share": 0.72, "sca_dead_share": 0.14,
        "cross_90": 1.4, "cross_pa_90": 0.22, "shots_90": 1.35, "npxg_90": 0.11,
        "xg_buildup_90": 0.36, "xg_chain_90": 0.52,
    },
    "W_AM": {
        "touches_90": 51.0, "mid_3rd_share": 0.39, "att_pen_90": 4.9,
        "pass_att_90": 34.0, "pass_cmp_pct": 0.78, "short_share": 0.49, "short_cmp_pct": 0.85,
        "long_share": 0.08, "prog_pass_90": 3.6, "prog_carry_90": 3.5, "prog_rec_90": 7.6,
        "tackles_90": 1.4, "tkl_won_pct": 0.54, "def_3rd_tkl_90": 0.45, "att_3rd_tkl_90": 0.45,
        "int_90": 0.6, "blk_90": 0.8, "clr_90": 0.5, "aer_att_90": 1.5, "aer_won_pct": 0.36,
        "takeon_att_90": 3.8, "takeon_pct": 0.45, "misc_disp_90": 3.4,
        "sca_90": 3.8, "sca_live_share": 0.68, "sca_dead_share": 0.15,
        "cross_90": 3.2, "cross_pa_90": 0.52, "shots_90": 2.45, "npxg_90": 0.28,
        "xg_buildup_90": 0.27, "xg_chain_90": 0.64,
    },
    "ST": {
        "touches_90": 33.0, "mid_3rd_share": 0.34, "att_pen_90": 6.1,
        "pass_att_90": 19.0, "pass_cmp_pct": 0.74, "short_share": 0.54, "short_cmp_pct": 0.81,
        "long_share": 0.05, "prog_pass_90": 1.7, "prog_carry_90": 1.5, "prog_rec_90": 6.9,
        "tackles_90": 0.8, "tkl_won_pct": 0.51, "def_3rd_tkl_90": 0.20, "att_3rd_tkl_90": 0.38,
        "int_90": 0.3, "blk_90": 0.6, "clr_90": 0.7, "aer_att_90": 4.3, "aer_won_pct": 0.44,
        "takeon_att_90": 2.1, "takeon_pct": 0.41, "misc_disp_90": 3.3,
        "sca_90": 2.3, "sca_live_share": 0.65, "sca_dead_share": 0.04,
        "cross_90": 0.8, "cross_pa_90": 0.15, "shots_90": 3.1, "npxg_90": 0.44,
        "xg_buildup_90": 0.18, "xg_chain_90": 0.66,
    },
}


def _spurs_squad() -> list[PlayerArchetype]:
    return [
        # CBs
        PlayerArchetype("tot_romero", "Cristian Romero", "Cristian Romero", "Tottenham Hotspur", "ENG-Premier League", "CB", "CB", 27, talent=1.35, de_zerbi_trait=1.30, frank_trait=0.55, minutes_share=0.86),
        PlayerArchetype("tot_vdv", "Micky van de Ven", "Micky van de Ven", "Tottenham Hotspur", "ENG-Premier League", "CB", "CB", 24, talent=1.45, de_zerbi_trait=1.45, frank_trait=-0.75, aerial_override=-1.35, minutes_share=0.84),
        PlayerArchetype("tot_dragusin", "Radu Drăgușin", "Radu Dragusin", "Tottenham Hotspur", "ENG-Premier League", "CB", "CB", 23, talent=0.15, de_zerbi_trait=-1.25, frank_trait=1.20, short_pass_override=-1.30, minutes_share=0.58),
        PlayerArchetype("tot_danso", "Kevin Danso", "Kevin Danso", "Tottenham Hotspur", "ENG-Premier League", "CB", "CB", 27, talent=0.45, de_zerbi_trait=-0.55, frank_trait=1.10, short_pass_override=-0.75, minutes_share=0.60),
        # FBs
        PlayerArchetype("tot_porro", "Pedro Porro", "Pedro Porro", "Tottenham Hotspur", "ENG-Premier League", "RB", "FB", 26, talent=1.30, de_zerbi_trait=1.20, frank_trait=0.35, minutes_share=0.90),
        PlayerArchetype("tot_udogie", "Destiny Udogie", "Destiny Udogie", "Tottenham Hotspur", "ENG-Premier League", "LB", "FB", 23, talent=1.15, de_zerbi_trait=1.25, frank_trait=-0.65, minutes_share=0.82),
        PlayerArchetype("tot_spence", "Djed Spence", "Djed Spence", "Tottenham Hotspur", "ENG-Premier League", "RB", "FB", 25, talent=0.55, de_zerbi_trait=0.55, frank_trait=-0.20, minutes_share=0.55),
        # CMs
        PlayerArchetype("tot_bergvall", "Lucas Bergvall", "Lucas Bergvall", "Tottenham Hotspur", "ENG-Premier League", "CM", "CM", 20, talent=1.55, de_zerbi_trait=1.75, frank_trait=-1.25, def_3rd_override=-1.25, turnover_risk=-1.10, minutes_share=0.76),
        PlayerArchetype("tot_bentancur", "Rodrigo Bentancur", "Rodrigo Bentancur", "Tottenham Hotspur", "ENG-Premier League", "CM", "CM", 28, talent=0.85, de_zerbi_trait=0.95, frank_trait=0.10, turnover_risk=-0.50, minutes_share=0.78),
        PlayerArchetype("tot_gray", "Archie Gray", "Archie Gray", "Tottenham Hotspur", "ENG-Premier League", "CM", "CM", 20, talent=0.95, de_zerbi_trait=1.10, frank_trait=-0.35, turnover_risk=-0.65, minutes_share=0.68),
        PlayerArchetype("tot_sarr", "Pape Matar Sarr", "Pape Sarr", "Tottenham Hotspur", "ENG-Premier League", "CM", "CM", 23, talent=0.55, de_zerbi_trait=-0.45, frank_trait=0.65, minutes_share=0.74),
        PlayerArchetype("tot_bissouma", "Yves Bissouma", "Yves Bissouma", "Tottenham Hotspur", "ENG-Premier League", "DM", "CM", 29, talent=0.25, de_zerbi_trait=-0.35, frank_trait=-0.10, turnover_risk=1.45, minutes_share=0.64),
        # W_AMs
        PlayerArchetype("tot_tel", "Mathys Tel", "Mathys Tel", "Tottenham Hotspur", "ENG-Premier League", "LW", "W_AM", 21, talent=1.60, de_zerbi_trait=1.50, frank_trait=-0.85, volume=-0.95, minutes_share=0.52),
        PlayerArchetype("tot_son", "Son Heung-min", "Heung-Min Son", "Tottenham Hotspur", "ENG-Premier League", "LW", "W_AM", 33, talent=0.65, de_zerbi_trait=-0.15, frank_trait=-0.55, volume=0.95, take_on_override=-0.85, minutes_share=0.82),
        PlayerArchetype("tot_kulusevski", "Dejan Kulusevski", "Dejan Kulusevski", "Tottenham Hotspur", "ENG-Premier League", "RW", "W_AM", 25, talent=1.40, de_zerbi_trait=1.40, frank_trait=0.10, minutes_share=0.88),
        PlayerArchetype("tot_maddison", "James Maddison", "James Maddison", "Tottenham Hotspur", "ENG-Premier League", "AM", "W_AM", 29, talent=1.25, de_zerbi_trait=1.25, frank_trait=-0.80, minutes_share=0.76),
        PlayerArchetype("tot_johnson", "Brennan Johnson", "Brennan Johnson", "Tottenham Hotspur", "ENG-Premier League", "RW", "W_AM", 24, talent=0.20, de_zerbi_trait=-1.05, frank_trait=0.45, take_on_override=-1.35, minutes_share=0.72),
        PlayerArchetype("tot_odobert", "Wilson Odobert", "Wilson Odobert", "Tottenham Hotspur", "ENG-Premier League", "LW", "W_AM", 21, talent=0.90, de_zerbi_trait=1.15, frank_trait=-0.70, volume=-0.60, minutes_share=0.38),
        # STs
        PlayerArchetype("tot_solanke", "Dominic Solanke", "Dominic Solanke", "Tottenham Hotspur", "ENG-Premier League", "ST", "ST", 28, talent=1.05, de_zerbi_trait=0.70, frank_trait=0.95, minutes_share=0.85),
        PlayerArchetype("tot_richarlison", "Richarlison", "Richarlison", "Tottenham Hotspur", "ENG-Premier League", "ST", "ST", 28, talent=0.30, de_zerbi_trait=-0.85, frank_trait=0.80, minutes_share=0.40),
    ]


def _brentford_squad() -> list[PlayerArchetype]:
    return [
        # Core Thomas Frank Brentford profiles (strong aerials, def-3rd tackles, direct passing, crosses)
        PlayerArchetype("bre_pinnock", "Ethan Pinnock", "Ethan Pinnock", "Brentford", "ENG-Premier League", "CB", "CB", 31, talent=0.80, de_zerbi_trait=-0.85, frank_trait=1.60, minutes_share=0.88),
        PlayerArchetype("bre_collins", "Nathan Collins", "Nathan Collins", "Brentford", "ENG-Premier League", "CB", "CB", 24, talent=0.85, de_zerbi_trait=-0.35, frank_trait=1.40, minutes_share=0.85),
        PlayerArchetype("bre_mee", "Ben Mee", "Ben Mee", "Brentford", "ENG-Premier League", "CB", "CB", 34, talent=0.45, de_zerbi_trait=-0.95, frank_trait=1.35, minutes_share=0.72),
        PlayerArchetype("bre_ajer", "Kristoffer Ajer", "Kristoffer Ajer", "Brentford", "ENG-Premier League", "CB", "CB", 27, talent=0.55, de_zerbi_trait=0.10, frank_trait=0.85, minutes_share=0.70),
        PlayerArchetype("bre_henry", "Rico Henry", "Rico Henry", "Brentford", "ENG-Premier League", "LB", "FB", 27, talent=0.85, de_zerbi_trait=0.15, frank_trait=1.25, minutes_share=0.80),
        PlayerArchetype("bre_hickey", "Aaron Hickey", "Aaron Hickey", "Brentford", "ENG-Premier League", "RB", "FB", 23, talent=0.65, de_zerbi_trait=0.20, frank_trait=0.95, minutes_share=0.72),
        PlayerArchetype("bre_roerslev", "Mads Roerslev", "Mads Roerslev", "Brentford", "ENG-Premier League", "RB", "FB", 25, talent=0.25, de_zerbi_trait=-0.50, frank_trait=0.90, minutes_share=0.68),
        PlayerArchetype("bre_norgaard", "Christian Nørgaard", "Christian Norgaard", "Brentford", "ENG-Premier League", "DM", "CM", 30, talent=0.95, de_zerbi_trait=-0.30, frank_trait=1.65, minutes_share=0.88),
        PlayerArchetype("bre_janelt", "Vitaly Janelt", "Vitaly Janelt", "Brentford", "ENG-Premier League", "CM", "CM", 27, talent=0.75, de_zerbi_trait=-0.20, frank_trait=1.30, minutes_share=0.84),
        PlayerArchetype("bre_jensen", "Mathias Jensen", "Mathias Jensen", "Brentford", "ENG-Premier League", "CM", "CM", 29, talent=0.80, de_zerbi_trait=-0.10, frank_trait=1.25, minutes_share=0.80),
        PlayerArchetype("bre_onyeka", "Frank Onyeka", "Frank Onyeka", "Brentford", "ENG-Premier League", "CM", "CM", 27, talent=0.20, de_zerbi_trait=-0.95, frank_trait=0.85, minutes_share=0.62),
        # Deliberate Brentford non-fits / contrasting profiles so GroupKFold learns variance!
        PlayerArchetype("bre_carvalho", "Fabio Carvalho", "Fabio Carvalho", "Brentford", "ENG-Premier League", "AM", "W_AM", 22, talent=0.75, de_zerbi_trait=1.10, frank_trait=-1.05, minutes_share=0.52),
        PlayerArchetype("bre_damsgaard", "Mikkel Damsgaard", "Mikkel Damsgaard", "Brentford", "ENG-Premier League", "AM", "W_AM", 25, talent=0.95, de_zerbi_trait=0.85, frank_trait=0.35, minutes_share=0.74),
        PlayerArchetype("bre_mbeumo", "Bryan Mbeumo", "Bryan Mbeumo", "Brentford", "ENG-Premier League", "RW", "W_AM", 26, talent=1.45, de_zerbi_trait=0.55, frank_trait=1.55, minutes_share=0.90),
        PlayerArchetype("bre_schade", "Kevin Schade", "Kevin Schade", "Brentford", "ENG-Premier League", "LW", "W_AM", 23, talent=0.65, de_zerbi_trait=0.10, frank_trait=0.75, minutes_share=0.68),
        PlayerArchetype("bre_lewis_potter", "Keane Lewis-Potter", "Keane Lewis-Potter", "Brentford", "ENG-Premier League", "LW", "W_AM", 24, talent=0.55, de_zerbi_trait=0.05, frank_trait=0.80, minutes_share=0.70),
        PlayerArchetype("bre_toney", "Ivan Toney", "Ivan Toney", "Brentford", "ENG-Premier League", "ST", "ST", 28, talent=1.40, de_zerbi_trait=0.25, frank_trait=1.70, minutes_share=0.84),
        PlayerArchetype("bre_wissa", "Yoane Wissa", "Yoane Wissa", "Brentford", "ENG-Premier League", "ST", "ST", 28, talent=1.20, de_zerbi_trait=0.30, frank_trait=1.35, minutes_share=0.82),
        PlayerArchetype("bre_maupay", "Neal Maupay", "Neal Maupay", "Brentford", "ENG-Premier League", "ST", "ST", 28, talent=-0.20, de_zerbi_trait=-0.50, frank_trait=-0.90, aerial_override=-1.30, minutes_share=0.55),
    ]


def _scouting_headliners() -> list[PlayerArchetype]:
    """Curated realistic Big-5 targets representing distinct Frank vs. De Zerbi Perfect Fits."""
    return [
        # --- DE ZERBI PERFECT FITS (Top 25% Talent + High De Zerbi Fit, no vetoes) ---
        PlayerArchetype("big5_bastoni", "Alessandro Bastoni", "Alessandro Bastoni", "Inter", "ITA-Serie A", "CB", "CB", 26, talent=1.75, de_zerbi_trait=1.80, frank_trait=0.30),
        PlayerArchetype("big5_cubarsi", "Pau Cubarsí", "Pau Cubarsi", "Barcelona", "ESP-La Liga", "CB", "CB", 19, talent=1.55, de_zerbi_trait=1.85, frank_trait=-0.65),
        PlayerArchetype("big5_hincapie", "Piero Hincapié", "Piero Hincapie", "Bayer Leverkusen", "GER-Bundesliga", "CB", "CB", 24, talent=1.45, de_zerbi_trait=1.60, frank_trait=0.25),
        PlayerArchetype("big5_guehi", "Marc Guéhi", "Marc Guehi", "Crystal Palace", "ENG-Premier League", "CB", "CB", 25, talent=1.40, de_zerbi_trait=1.45, frank_trait=0.35),
        PlayerArchetype("big5_schlotterbeck", "Nico Schlotterbeck", "Nico Schlotterbeck", "Borussia Dortmund", "GER-Bundesliga", "CB", "CB", 26, talent=1.50, de_zerbi_trait=1.55, frank_trait=0.45),

        PlayerArchetype("big5_grimaldo", "Álex Grimaldo", "Alejandro Grimaldo", "Bayer Leverkusen", "GER-Bundesliga", "LB", "FB", 29, talent=1.65, de_zerbi_trait=1.75, frank_trait=0.15),
        PlayerArchetype("big5_gutierrez", "Miguel Gutiérrez", "Miguel Gutierrez", "Girona", "ESP-La Liga", "LB", "FB", 24, talent=1.40, de_zerbi_trait=1.65, frank_trait=-0.35),
        PlayerArchetype("big5_cambiaso", "Andrea Cambiaso", "Andrea Cambiaso", "Juventus", "ITA-Serie A", "LB", "FB", 25, talent=1.45, de_zerbi_trait=1.60, frank_trait=0.10),
        PlayerArchetype("big5_nuno_mendes", "Nuno Mendes", "Nuno Mendes", "Paris S-G", "FRA-Ligue 1", "LB", "FB", 23, talent=1.60, de_zerbi_trait=1.55, frank_trait=0.20),
        PlayerArchetype("big5_ait_nouri", "Rayan Aït-Nouri", "Rayan Ait-Nouri", "Wolves", "ENG-Premier League", "LB", "FB", 24, talent=1.35, de_zerbi_trait=1.50, frank_trait=-0.30),

        PlayerArchetype("big5_stiller", "Angelo Stiller", "Angelo Stiller", "Stuttgart", "GER-Bundesliga", "CM", "CM", 24, talent=1.65, de_zerbi_trait=1.85, frank_trait=-0.35, turnover_risk=-1.10),
        PlayerArchetype("big5_wharton", "Adam Wharton", "Adam Wharton", "Crystal Palace", "ENG-Premier League", "CM", "CM", 22, talent=1.50, de_zerbi_trait=1.75, frank_trait=-0.25, turnover_risk=-1.00),
        PlayerArchetype("big5_reijnders", "Tijjani Reijnders", "Tijjani Reijnders", "Milan", "ITA-Serie A", "CM", "CM", 27, talent=1.60, de_zerbi_trait=1.70, frank_trait=-0.20, turnover_risk=-0.95),
        PlayerArchetype("big5_baleba", "Carlos Baleba", "Carlos Baleba", "Brighton", "ENG-Premier League", "DM", "CM", 22, talent=1.45, de_zerbi_trait=1.60, frank_trait=0.40, turnover_risk=-0.85),
        PlayerArchetype("big5_zubimendi", "Martín Zubimendi", "Martin Zubimendi", "Real Sociedad", "ESP-La Liga", "DM", "CM", 27, talent=1.55, de_zerbi_trait=1.65, frank_trait=0.25, turnover_risk=-1.05),

        PlayerArchetype("big5_cherki", "Rayan Cherki", "Rayan Cherki", "Lyon", "FRA-Ligue 1", "AM", "W_AM", 22, talent=1.75, de_zerbi_trait=1.85, frank_trait=-0.90),
        PlayerArchetype("big5_doue", "Désiré Doué", "Desire Doue", "Paris S-G", "FRA-Ligue 1", "LW", "W_AM", 20, talent=1.65, de_zerbi_trait=1.80, frank_trait=-0.65),
        PlayerArchetype("big5_nico_williams", "Nico Williams", "Nico Williams", "Athletic Club", "ESP-La Liga", "LW", "W_AM", 23, talent=1.60, de_zerbi_trait=1.65, frank_trait=-0.30),
        PlayerArchetype("big5_kubo", "Takefusa Kubo", "Takefusa Kubo", "Real Sociedad", "ESP-La Liga", "RW", "W_AM", 24, talent=1.50, de_zerbi_trait=1.70, frank_trait=-0.45),
        PlayerArchetype("big5_yildiz", "Kenan Yıldız", "Kenan Yildiz", "Juventus", "ITA-Serie A", "LW", "W_AM", 20, talent=1.45, de_zerbi_trait=1.60, frank_trait=-0.50),

        PlayerArchetype("big5_ekitike", "Hugo Ekitike", "Hugo Ekitike", "Eintracht Frankfurt", "GER-Bundesliga", "ST", "ST", 23, talent=1.60, de_zerbi_trait=1.75, frank_trait=0.10),
        PlayerArchetype("big5_david", "Jonathan David", "Jonathan David", "Lille", "FRA-Ligue 1", "ST", "ST", 26, talent=1.55, de_zerbi_trait=1.70, frank_trait=0.15),
        PlayerArchetype("big5_marmoush", "Omar Marmoush", "Omar Marmoush", "Eintracht Frankfurt", "GER-Bundesliga", "ST", "ST", 27, talent=1.70, de_zerbi_trait=1.65, frank_trait=0.20),
        PlayerArchetype("big5_joao_pedro", "João Pedro", "Joao Pedro", "Brighton", "ENG-Premier League", "ST", "ST", 24, talent=1.45, de_zerbi_trait=1.80, frank_trait=-0.10),
        PlayerArchetype("big5_castro", "Santiago Castro", "Santiago Castro", "Bologna", "ITA-Serie A", "ST", "ST", 21, talent=1.35, de_zerbi_trait=1.55, frank_trait=0.35),

        # --- THOMAS FRANK COUNTERFACTUAL PERFECT FITS (Top 25% Talent + High Frank Fit) ---
        PlayerArchetype("big5_branthwaite", "Jarrad Branthwaite", "Jarrad Branthwaite", "Everton", "ENG-Premier League", "CB", "CB", 23, talent=1.45, de_zerbi_trait=-0.15, frank_trait=1.85),
        PlayerArchetype("big5_tarkowski_jr", "Murillo", "Murillo", "Nottingham Forest", "ENG-Premier League", "CB", "CB", 23, talent=1.40, de_zerbi_trait=0.30, frank_trait=1.65),
        PlayerArchetype("big5_milenkovic", "Nikola Milenković", "Nikola Milenkovic", "Nottingham Forest", "ENG-Premier League", "CB", "CB", 28, talent=1.35, de_zerbi_trait=-0.40, frank_trait=1.80),
        PlayerArchetype("big5_tah", "Jonathan Tah", "Jonathan Tah", "Bayer Leverkusen", "GER-Bundesliga", "CB", "CB", 29, talent=1.50, de_zerbi_trait=0.45, frank_trait=1.60),
        PlayerArchetype("big5_bremer", "Bremer", "Bremer", "Juventus", "ITA-Serie A", "CB", "CB", 28, talent=1.55, de_zerbi_trait=-0.20, frank_trait=1.85),

        PlayerArchetype("big5_robinson", "Antonee Robinson", "Antonee Robinson", "Fulham", "ENG-Premier League", "LB", "FB", 28, talent=1.55, de_zerbi_trait=0.25, frank_trait=1.85),
        PlayerArchetype("big5_dumfries", "Denzel Dumfries", "Denzel Dumfries", "Inter", "ITA-Serie A", "RB", "FB", 29, talent=1.45, de_zerbi_trait=0.05, frank_trait=1.80),
        PlayerArchetype("big5_munoz", "Daniel Muñoz", "Daniel Munoz", "Crystal Palace", "ENG-Premier League", "RB", "FB", 29, talent=1.40, de_zerbi_trait=0.10, frank_trait=1.75),
        PlayerArchetype("big5_raum", "David Raum", "David Raum", "RB Leipzig", "GER-Bundesliga", "LB", "FB", 27, talent=1.35, de_zerbi_trait=0.20, frank_trait=1.70),
        PlayerArchetype("big5_kerkez", "Milos Kerkez", "Milos Kerkez", "Bournemouth", "ENG-Premier League", "LB", "FB", 22, talent=1.40, de_zerbi_trait=0.40, frank_trait=1.55),

        PlayerArchetype("big5_onana", "Amadou Onana", "Amadou Onana", "Aston Villa", "ENG-Premier League", "DM", "CM", 24, talent=1.35, de_zerbi_trait=-0.15, frank_trait=1.85),
        PlayerArchetype("big5_palhinha", "João Palhinha", "Joao Palhinha", "Bayern Munich", "GER-Bundesliga", "DM", "CM", 29, talent=1.40, de_zerbi_trait=-0.50, frank_trait=1.90),
        PlayerArchetype("big5_hjulmand", "Morten Hjulmand", "Morten Hjulmand", "Atalanta", "ITA-Serie A", "DM", "CM", 26, talent=1.45, de_zerbi_trait=0.35, frank_trait=1.70),
        PlayerArchetype("big5_ederson", "Éderson", "Ederson", "Atalanta", "ITA-Serie A", "CM", "CM", 26, talent=1.55, de_zerbi_trait=0.55, frank_trait=1.65),
        PlayerArchetype("big5_cardoso", "Johnny Cardoso", "Johnny Cardoso", "Real Betis", "ESP-La Liga", "DM", "CM", 24, talent=1.35, de_zerbi_trait=0.25, frank_trait=1.60),

        PlayerArchetype("big5_bowen", "Jarrod Bowen", "Jarrod Bowen", "West Ham", "ENG-Premier League", "RW", "W_AM", 28, talent=1.55, de_zerbi_trait=0.30, frank_trait=1.80),
        PlayerArchetype("big5_semenyo", "Antoine Semenyo", "Antoine Semenyo", "Bournemouth", "ENG-Premier League", "RW", "W_AM", 26, talent=1.45, de_zerbi_trait=0.45, frank_trait=1.70),
        PlayerArchetype("big5_baena", "Álex Baena", "Alex Baena", "Villarreal", "ESP-La Liga", "LW", "W_AM", 24, talent=1.60, de_zerbi_trait=0.80, frank_trait=1.65),
        PlayerArchetype("big5_grifo", "Vincenzo Grifo", "Vincenzo Grifo", "Freiburg", "GER-Bundesliga", "LW", "W_AM", 29, talent=1.35, de_zerbi_trait=0.20, frank_trait=1.60),
        PlayerArchetype("big5_elanga", "Anthony Elanga", "Anthony Elanga", "Nottingham Forest", "ENG-Premier League", "RW", "W_AM", 23, talent=1.30, de_zerbi_trait=0.10, frank_trait=1.65),

        PlayerArchetype("big5_sesko", "Benjamin Šeško", "Benjamin Sesko", "RB Leipzig", "GER-Bundesliga", "ST", "ST", 22, talent=1.60, de_zerbi_trait=0.35, frank_trait=1.80),
        PlayerArchetype("big5_mateta", "Jean-Philippe Mateta", "Jean-Philippe Mateta", "Crystal Palace", "ENG-Premier League", "ST", "ST", 28, talent=1.50, de_zerbi_trait=0.10, frank_trait=1.85),
        PlayerArchetype("big5_delap", "Liam Delap", "Liam Delap", "Ipswich Town", "ENG-Premier League", "ST", "ST", 23, talent=1.40, de_zerbi_trait=0.25, frank_trait=1.75),
        PlayerArchetype("big5_sorloth", "Alexander Sørloth", "Alexander Sorloth", "Atlético Madrid", "ESP-La Liga", "ST", "ST", 29, talent=1.45, de_zerbi_trait=-0.10, frank_trait=1.85),
        PlayerArchetype("big5_kleindienst", "Tim Kleindienst", "Tim Kleindienst", "Gladbach", "GER-Bundesliga", "ST", "ST", 29, talent=1.35, de_zerbi_trait=-0.15, frank_trait=1.80),
    ]


def _simulate_counting_stats(
    arch: PlayerArchetype,
    minutes: float,
    rng: np.random.Generator,
    era_manager: str | None = None,
    adaptation_progress: float = 0.0,
    noise_scale: float = 1.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Simulate coherent FBref and Understat raw counting stats from latent traits."""
    b = POS_BASE[arch.pos_group]
    m_scale = minutes / 90.0

    # Tactical system shift on player behavior (e.g. Frank forces more long balls/def-3rd work,
    # while De Zerbi increases short passing & progressive buildup as adaptation grows)
    sys_dz = 0.0
    sys_fr = 0.0
    if era_manager == "roberto_de_zerbi":
        sys_dz = 0.25 + 0.55 * adaptation_progress
    elif era_manager == "thomas_frank":
        sys_fr = 0.35 if arch.team == "Brentford" else 0.20
    elif era_manager == "ange_postecoglou":
        sys_dz = 0.35

    t = arch.talent
    dz = arch.de_zerbi_trait + sys_dz
    fr = arch.frank_trait + sys_fr
    vol = arch.volume

    def clip_pos(val: float, low: float = 0.0) -> float:
        return float(max(low, val))

    def clip_pct(val: float, low: float = 0.12, high: float = 0.97) -> float:
        return float(np.clip(val, low, high))

    n = lambda s: float(rng.normal(0.0, s * noise_scale))

    touches = clip_pos(b["touches_90"] * (1.0 + 0.14 * vol + 0.08 * dz - 0.05 * fr + n(0.11)) * m_scale, 8.0)
    mid_3rd_share = clip_pct(b["mid_3rd_share"] + 0.04 * dz - 0.05 * fr + n(0.04), 0.15, 0.80)
    touches_mid_3rd = touches * mid_3rd_share
    touches_att_pen = clip_pos(
        b["att_pen_90"] * (1.0 + 0.18 * t + 0.16 * dz + 0.14 * fr + 0.12 * vol + n(0.18)) * m_scale
    )

    pass_att = clip_pos(b["pass_att_90"] * (1.0 + 0.13 * vol + 0.10 * dz - 0.04 * fr + n(0.11)) * m_scale, 5.0)
    pass_cmp_pct = clip_pct(b["pass_cmp_pct"] + 0.032 * t + 0.025 * dz - 0.015 * fr + n(0.025), 0.55, 0.96)
    pass_cmp = pass_att * pass_cmp_pct

    short_share = clip_pct(b["short_share"] + 0.055 * dz - 0.055 * fr + n(0.035), 0.18, 0.78)
    short_pass_att = pass_att * short_share
    sp_trait = arch.short_pass_override if arch.short_pass_override is not None else (0.55 * dz + 0.45 * t)
    short_pass_cmp_pct = clip_pct(b["short_cmp_pct"] + 0.038 * sp_trait + n(0.022), 0.62, 0.98)
    short_pass_cmp = short_pass_att * short_pass_cmp_pct

    long_share = clip_pct(b["long_share"] + 0.045 * fr - 0.040 * dz + n(0.025), 0.02, 0.40)
    long_pass_att = pass_att * long_share
    long_pass_cmp = long_pass_att * clip_pct(0.54 + 0.04 * t + 0.03 * fr + n(0.05), 0.25, 0.88)

    # Efficiency per 100 touches scales with talent + de_zerbi_trait (decoupled from volume!)
    prog_pass_rate = (b["prog_pass_90"] / b["touches_90"]) * (1.0 + 0.22 * t + 0.22 * dz - 0.05 * fr + n(0.14))
    prog_passes = clip_pos(touches * prog_pass_rate)

    prog_carry_rate = (b["prog_carry_90"] / b["touches_90"]) * (1.0 + 0.22 * t + 0.25 * dz - 0.16 * fr + n(0.15))
    prog_carries = clip_pos(touches * prog_carry_rate)

    prog_rec = clip_pos(b["prog_rec_90"] * (1.0 + 0.18 * t + 0.14 * fr + 0.10 * dz + n(0.16)) * m_scale)

    # Defensive stats
    def3_trait = arch.def_3rd_override if arch.def_3rd_override is not None else fr
    tackles_def_3rd = clip_pos(b["def_3rd_tkl_90"] * (1.0 + 0.30 * def3_trait - 0.08 * dz + n(0.18)) * m_scale)
    tackles_att_3rd = clip_pos(b["att_3rd_tkl_90"] * (1.0 + 0.25 * dz + 0.10 * t + n(0.20)) * m_scale)
    tackles = clip_pos(max(tackles_def_3rd + tackles_att_3rd + 0.4 * m_scale, b["tackles_90"] * (1.0 + 0.18 * fr + 0.06 * dz + n(0.16)) * m_scale), 0.4 * m_scale)
    tkl_won_pct = clip_pct(b["tkl_won_pct"] + 0.055 * t + 0.03 * fr + n(0.05), 0.25, 0.92)
    tackles_won = tackles * tkl_won_pct

    interceptions = clip_pos(b["int_90"] * (1.0 + 0.16 * fr + 0.10 * t + n(0.20)) * m_scale)
    blocks = clip_pos(b["blk_90"] * (1.0 + 0.20 * fr + n(0.20)) * m_scale)
    clearances = clip_pos(b["clr_90"] * (1.0 + 0.30 * fr - 0.12 * dz + n(0.18)) * m_scale)

    aer_trait = arch.aerial_override if arch.aerial_override is not None else (0.75 * fr + 0.25 * t)
    aer_att = clip_pos(b["aer_att_90"] * (1.0 + 0.20 * fr + n(0.16)) * m_scale, 0.8 * m_scale)
    aer_won_pct = clip_pct(b["aer_won_pct"] + 0.095 * aer_trait + n(0.045), 0.14, 0.90)
    aerial_duels_won = aer_att * aer_won_pct
    aerial_duels_lost = max(0.0, aer_att - aerial_duels_won)

    # Dribbling & ball retention
    to_trait = arch.take_on_override if arch.take_on_override is not None else (0.55 * dz + 0.45 * t)
    take_ons_att = clip_pos(b["takeon_att_90"] * (1.0 + 0.18 * dz + 0.12 * t + n(0.18)) * m_scale, 0.3 * m_scale)
    take_on_pct = clip_pct(b["takeon_pct"] + 0.085 * to_trait + n(0.045), 0.15, 0.88)
    take_ons_won = take_ons_att * take_on_pct

    turnover_factor = 1.0 + 0.28 * arch.turnover_risk - 0.18 * t - 0.18 * dz + n(0.15)
    misc_disp_total = clip_pos((b["misc_disp_90"] / b["touches_90"]) * touches * turnover_factor)
    miscontrols = misc_disp_total * 0.52
    dispossessed = misc_disp_total * 0.48

    # Creation & crossing
    sca_rate = (b["sca_90"] / b["touches_90"]) * (1.0 + 0.26 * t + 0.18 * dz + 0.10 * fr + n(0.16))
    sca = clip_pos(touches * sca_rate)
    sca_live_pass = clip_pos(sca * clip_pct(b["sca_live_share"] + 0.08 * dz - 0.05 * fr + n(0.04), 0.30, 0.92))
    sca_dead_ball = clip_pos(b["sca_90"] * b["sca_dead_share"] * (1.0 + 0.35 * fr - 0.08 * dz + n(0.22)) * m_scale)

    crosses = clip_pos(b["cross_90"] * (1.0 + 0.28 * fr - 0.14 * dz + n(0.18)) * m_scale)
    crosses_into_pa = clip_pos(b["cross_pa_90"] * (1.0 + 0.34 * fr - 0.10 * dz + n(0.20)) * m_scale)

    # Shooting & Understat xG family
    npxg_rate_touch = (b["npxg_90"] / b["touches_90"]) * (1.0 + 0.30 * t + 0.10 * dz + 0.12 * fr + n(0.18))
    npxg = clip_pos(touches * npxg_rate_touch)
    npxg_per_shot_target = clip_pos((b["npxg_90"] / max(b["shots_90"], 0.2)) * (1.0 + 0.18 * t + n(0.10)), 0.04)
    shots = clip_pos(npxg / npxg_per_shot_target, 0.15 * m_scale)

    xg_buildup = clip_pos(b["xg_buildup_90"] * (1.0 + 0.26 * dz + 0.18 * t - 0.10 * fr + n(0.14)) * m_scale)
    xg_chain = clip_pos(xg_buildup + npxg * 1.15 + 0.12 * sca * 0.08 + clip_pos(b["xg_chain_90"] - b["xg_buildup_90"] - b["npxg_90"]) * (1.0 + 0.16 * t + n(0.14)) * m_scale)

    fbref_counts = {
        "touches": round(touches, 2),
        "touches_mid_3rd": round(touches_mid_3rd, 2),
        "touches_att_pen": round(touches_att_pen, 2),
        "pass_cmp": round(pass_cmp, 2),
        "pass_att": round(pass_att, 2),
        "short_pass_cmp": round(short_pass_cmp, 2),
        "short_pass_att": round(short_pass_att, 2),
        "long_pass_att": round(long_pass_att, 2),
        "long_pass_cmp": round(long_pass_cmp, 2),
        "progressive_passes": round(prog_passes, 2),
        "progressive_carries": round(prog_carries, 2),
        "progressive_passes_received": round(prog_rec, 2),
        # Deterministic final-third proxy scaled from build-up involvement (no new RNG draw)
        "passes_into_final_third": round(xg_buildup * 15.0, 2),
        "tackles": round(tackles, 2),
        "tackles_won": round(tackles_won, 2),
        "tackles_def_3rd": round(tackles_def_3rd, 2),
        "tackles_att_3rd": round(tackles_att_3rd, 2),
        "interceptions": round(interceptions, 2),
        "blocks": round(blocks, 2),
        "clearances": round(clearances, 2),
        "aerial_duels_won": round(aerial_duels_won, 2),
        "aerial_duels_lost": round(aerial_duels_lost, 2),
        "take_ons_att": round(take_ons_att, 2),
        "take_ons_won": round(take_ons_won, 2),
        "miscontrols": round(miscontrols, 2),
        "dispossessed": round(dispossessed, 2),
        "sca": round(sca, 2),
        "sca_live_pass": round(sca_live_pass, 2),
        "sca_dead_ball": round(sca_dead_ball, 2),
        "crosses": round(crosses, 2),
        "crosses_into_pa": round(crosses_into_pa, 2),
        "shots": round(shots, 2),
        "fbref_npxg": round(npxg, 4),
    }

    understat_counts = {
        "shots": round(shots, 2),
        "xg": round(npxg * 1.06, 4),
        "npxg": round(npxg, 4),
        "xa": round(sca_live_pass * 0.085, 4),
        "xg_chain": round(xg_chain, 4),
        "xg_buildup": round(xg_buildup, 4),
    }
    return fbref_counts, understat_counts


def _compute_match_performance(
    arch: PlayerArchetype,
    fb: dict[str, float],
    us: dict[str, float],
    minutes: float,
    era_manager: str,
    is_home: bool,
    opp_strength: float,
    adaptation_progress: float,
    rng: np.random.Generator,
) -> float:
    """Compute realistic observable match performance index driven by manager-tactical fit."""
    m90 = max(minutes, 1.0) / 90.0
    t100 = max(fb["touches"], 1.0) / 100.0

    aer_pct = fb["aerial_duels_won"] / max(fb["aerial_duels_won"] + fb["aerial_duels_lost"], 1.0)
    def3_90 = fb["tackles_def_3rd"] / m90
    long_90 = fb["long_pass_att"] / m90
    cross_pa_90 = fb["crosses_into_pa"] / m90
    sca_dead_90 = fb["sca_dead_ball"] / m90
    clr_90 = fb["clearances"] / m90
    short_cmp = fb["short_pass_cmp"] / max(fb["short_pass_att"], 1.0)
    xg_build_90 = us["xg_buildup"] / m90
    prog_pass_100 = fb["progressive_passes"] / t100
    prog_carry_100 = fb["progressive_carries"] / t100
    misc_100 = (fb["miscontrols"] + fb["dispossessed"]) / t100
    takeon_pct = fb["take_ons_won"] / max(fb["take_ons_att"], 1.0)
    npxg_100 = us["npxg"] / t100

    # Pure feature-based tactical fit signals (so LightGBM learns directly from match features!)
    frank_signal = (
        1.50 * (aer_pct - 0.50)
        + 0.42 * (def3_90 - 0.85)
        + 0.12 * (long_90 - 5.5)
        + 0.35 * (cross_pa_90 - 0.30)
        + 0.45 * (sca_dead_90 - 0.25)
        + 0.14 * (clr_90 - 1.8)
        - 0.12 * (prog_carry_100 - 3.6)
        + 0.28 * arch.talent
    )

    de_zerbi_signal = (
        2.20 * (short_cmp - 0.86)
        + 1.35 * (xg_build_90 - 0.28)
        + 0.14 * (prog_pass_100 - 6.8)
        + 0.16 * (prog_carry_100 - 3.8)
        + 0.75 * (takeon_pct - 0.46)
        + 0.50 * (npxg_100 - 0.35)
        - 0.16 * (misc_100 - 3.2)
        + 0.35 * arch.talent
    )

    if era_manager == "thomas_frank":
        base_perf = 6.55 + 0.58 * frank_signal
    elif era_manager == "roberto_de_zerbi":
        # Upward adaptation curve across first 12 matches
        base_perf = 6.35 + 0.42 * adaptation_progress + 0.52 * de_zerbi_signal
    else:  # ange_postecoglou baseline (24/25 UEL winners)
        base_perf = 6.80 + 0.35 * de_zerbi_signal + 0.20 * arch.talent

    context_adj = (0.18 if is_home else -0.14) - 0.25 * opp_strength + float(rng.normal(0.0, 0.32))
    return float(np.clip(base_perf + context_adj, 4.2, 9.6))


def _generate_background_big5_players(rng: np.random.Generator) -> list[PlayerArchetype]:
    """Generate ~750 realistic Big-5 background players across 5 leagues & 5 positions."""
    leagues_clubs: dict[str, list[str]] = {
        "ENG-Premier League": [
            "Arsenal", "Liverpool", "Manchester City", "Chelsea", "Aston Villa",
            "Newcastle Utd", "Brighton", "Fulham", "Bournemouth", "Crystal Palace",
            "West Ham", "Nottingham Forest", "Everton", "Wolves", "Manchester Utd",
        ],
        "ESP-La Liga": [
            "Real Madrid", "Barcelona", "Atlético Madrid", "Athletic Club", "Villarreal",
            "Real Sociedad", "Real Betis", "Girona", "Sevilla", "Osasuna", "Celta Vigo", "Valencia",
        ],
        "ITA-Serie A": [
            "Inter", "Napoli", "Atalanta", "Juventus", "Milan", "Lazio",
            "Fiorentina", "Bologna", "Roma", "Torino", "Udinese", "Como",
        ],
        "GER-Bundesliga": [
            "Bayern Munich", "Bayer Leverkusen", "Eintracht Frankfurt", "RB Leipzig",
            "Borussia Dortmund", "Stuttgart", "Freiburg", "Mainz 05", "Wolfsburg",
            "Gladbach", "Werder Bremen", "Augsburg",
        ],
        "FRA-Ligue 1": [
            "Paris S-G", "Marseille", "Monaco", "Lille", "Lyon", "Nice",
            "Lens", "Strasbourg", "Toulouse", "Rennes", "Brest", "Auxerre",
        ],
    }

    pos_specs = [
        ("CB", "CB", 3),
        ("FB", "RB", 2),
        ("CM", "CM", 3),
        ("W_AM", "LW", 3),
        ("ST", "ST", 2),
    ]

    first_names = [
        "Luka", "Mateo", "Lucas", "Enzo", "Nico", "Hugo", "Leo", "Kieran", "Callum",
        "Matteo", "Lorenzo", "Federico", "Julian", "Florian", "Maximilian", "Sacha",
        "Théo", "Romain", "Iñaki", "Mikel", "Pablo", "Diego", "Gabriel", "Rafael",
        "Sander", "Emil", "Jonas", "Mikkel", "Daan", "Tijmen", "Koji", "Yuki",
    ]
    last_names = [
        "Vargas", "Moreno", "Conti", "Bianchi", "Keller", "Weber", "Laurent", "Morel",
        "Okafor", "Mensah", "Lindqvist", "Solberg", "Kowalski", "Novak", "Horvat",
        "Delgado", "Serrano", "Mancini", "Rinaldi", "Baumann", "Richter", "Dupont",
        "Mercier", "Bennett", "Fletcher", "Gallagher", "De Vries", "Bakker", "Costa", "Almeida",
    ]

    players: list[PlayerArchetype] = []
    counter = 1
    for league, clubs in leagues_clubs.items():
        for club in clubs:
            for pos_group, pos_raw, n_per_club in pos_specs:
                for _ in range(n_per_club):
                    fname = first_names[int(rng.integers(0, len(first_names)))]
                    lname = last_names[int(rng.integers(0, len(last_names)))]
                    full_name = f"{fname} {lname} {counter}"
                    talent = float(rng.normal(0.0, 0.78))
                    dz_trait = float(rng.normal(0.0, 0.85))
                    # Moderate negative correlation between pure directness & pure bait-the-press
                    fr_trait = float(-0.32 * dz_trait + rng.normal(0.0, 0.82))
                    age = float(np.clip(rng.normal(25.2, 3.4), 18.0, 35.0))
                    players.append(
                        PlayerArchetype(
                            player_id=f"bg5_{counter:04d}",
                            player_name=full_name,
                            understat_name=full_name,
                            team=club,
                            league=league,
                            pos_raw=pos_raw,
                            pos_group=pos_group,
                            age=round(age, 1),
                            talent=talent,
                            de_zerbi_trait=dz_trait,
                            frank_trait=fr_trait,
                            volume=float(rng.normal(0.0, 0.45)),
                            turnover_risk=float(rng.normal(0.0, 0.75)),
                            minutes_share=float(np.clip(rng.beta(3.2, 1.8), 0.20, 0.95)),
                        )
                    )
                    counter += 1
    return players


def generate_synthetic_bronze(cfg: ProjectConfig) -> dict[str, Any]:
    """Generate complete Bronze Parquet files matching exact FBref + Understat schemas."""
    rng = np.random.default_rng(cfg.random_seed)

    match_dir = cfg.bronze_dir / "match_logs"
    season_dir = cfg.bronze_dir / "season_totals"
    match_dir.mkdir(parents=True, exist_ok=True)
    season_dir.mkdir(parents=True, exist_ok=True)

    spurs = _spurs_squad()
    brentford = _brentford_squad()
    headliners = _scouting_headliners()
    background = _generate_background_big5_players(rng)

    opponents = [
        ("Arsenal", 0.95), ("Liverpool", 0.95), ("Manchester City", 0.90), ("Chelsea", 0.65),
        ("Aston Villa", 0.55), ("Newcastle Utd", 0.55), ("Brighton", 0.35), ("Fulham", 0.15),
        ("Bournemouth", 0.20), ("Crystal Palace", 0.10), ("West Ham", 0.05),
        ("Nottingham Forest", 0.25), ("Everton", -0.20), ("Wolves", -0.25),
        ("Manchester Utd", 0.30), ("Leicester City", -0.45), ("Ipswich Town", -0.55),
        ("Southampton", -0.65), ("Leeds Utd", -0.30),
    ]

    # 1. GENERATE MATCH LOGS (~3,800+ rows)
    # Brentford: 2021-2022, 2022-2023, 2023-2024, 2024-2025 (38 matches each)
    # Tottenham: 2024-2025 (38), 2025-2026 (38), 2026-2027 (12 - small sample De Zerbi era!)
    era_schedule = [
        ("Brentford", brentford, "2021-2022", "thomas_frank", 38, date(2021, 8, 14), "3-5-2"),
        ("Brentford", brentford, "2022-2023", "thomas_frank", 38, date(2022, 8, 6), "4-3-3"),
        ("Brentford", brentford, "2023-2024", "thomas_frank", 38, date(2023, 8, 12), "3-5-2"),
        ("Brentford", brentford, "2024-2025", "thomas_frank", 38, date(2024, 8, 17), "4-3-3"),
        ("Tottenham Hotspur", spurs, "2024-2025", "ange_postecoglou", 38, date(2024, 8, 18), "4-3-3"),
        ("Tottenham Hotspur", spurs, "2025-2026", "thomas_frank", 38, date(2025, 8, 16), "4-2-3-1"),
        ("Tottenham Hotspur", spurs, "2026-2027", "roberto_de_zerbi", 12, date(2026, 8, 15), "4-2-3-1"),
    ]

    fbref_match_rows: list[dict[str, Any]] = []
    understat_match_rows: list[dict[str, Any]] = []

    # Accumulator to aggregate Spurs & Brentford exact season_totals for 24/25 & 25/26
    club_season_acc: dict[tuple[str, str], dict[str, Any]] = {}

    for team_name, squad, season, manager, n_matches, start_dt, base_form in era_schedule:
        age_offset = int(season.split("-")[0]) - 2025
        for mw in range(1, n_matches + 1):
            m_date = start_dt + timedelta(days=7 * (mw - 1))
            opp_name, opp_str = opponents[(mw - 1) % len(opponents)]
            is_home = (mw % 2) == 1
            venue = "Home" if is_home else "Away"
            match_id = f"{team_name[:3].lower()}_{season.replace('-', '')}_mw{mw:02d}"
            adapt = (mw - 1) / max(n_matches - 1, 1) if manager == "roberto_de_zerbi" else 0.0

            # Team xG profile by era
            if team_name == "Brentford":
                team_xg = float(np.clip(1.48 + (0.28 if is_home else -0.18) - 0.35 * opp_str + rng.normal(0, 0.38), 0.2, 3.8))
                opp_xg = float(np.clip(1.32 + (-0.22 if is_home else 0.25) + 0.42 * opp_str + rng.normal(0, 0.36), 0.2, 3.6))
            elif manager == "ange_postecoglou":
                team_xg = float(np.clip(1.92 + (0.30 if is_home else -0.15) - 0.30 * opp_str + rng.normal(0, 0.42), 0.4, 4.2))
                opp_xg = float(np.clip(1.42 + (-0.18 if is_home else 0.22) + 0.38 * opp_str + rng.normal(0, 0.38), 0.3, 3.5))
            elif manager == "thomas_frank":  # Spurs 25/26 horrible fit!
                team_xg = float(np.clip(1.18 + (0.18 if is_home else -0.20) - 0.35 * opp_str + rng.normal(0, 0.36), 0.2, 3.1))
                opp_xg = float(np.clip(1.58 + (-0.15 if is_home else 0.25) + 0.40 * opp_str + rng.normal(0, 0.38), 0.4, 3.8))
            else:  # Spurs 26/27 De Zerbi adaptation curve
                team_xg = float(np.clip(1.35 + 0.85 * adapt + (0.25 if is_home else -0.12) - 0.28 * opp_str + rng.normal(0, 0.34), 0.4, 3.9))
                opp_xg = float(np.clip(1.45 - 0.40 * adapt + (-0.15 if is_home else 0.20) + 0.32 * opp_str + rng.normal(0, 0.32), 0.3, 3.2))

            team_goals = float(rng.poisson(max(team_xg, 0.15)))
            opp_goals = float(rng.poisson(max(opp_xg, 0.15)))

            # Select ~13-14 players participating per match (with injury/small sample patterns in 26/27)
            for arch in squad:
                play_prob = arch.minutes_share
                # Small-sample / injured players during early De Zerbi era for Empirical Bayes testing
                if manager == "roberto_de_zerbi" and arch.player_id in {"tot_odobert", "tot_richarlison", "tot_tel"}:
                    play_prob = min(play_prob, 0.45)
                if rng.random() > play_prob:
                    continue

                if rng.random() < 0.72:
                    mins = float(rng.integers(68, 91))
                else:
                    mins = float(rng.integers(25, 65))

                fb, us = _simulate_counting_stats(
                    arch,
                    minutes=mins,
                    rng=rng,
                    era_manager=manager,
                    adaptation_progress=adapt,
                    noise_scale=1.35,
                )
                perf = _compute_match_performance(
                    arch=arch,
                    fb=fb,
                    us=us,
                    minutes=mins,
                    era_manager=manager,
                    is_home=is_home,
                    opp_strength=opp_str,
                    adaptation_progress=adapt,
                    rng=rng,
                )

                fbref_match_rows.append(
                    {
                        "match_id": match_id,
                        "match_date": m_date.isoformat(),
                        "matchweek": mw,
                        "opponent": opp_name,
                        "venue": venue,
                        "formation": base_form,
                        "team_xg": round(team_xg, 3),
                        "opp_xg": round(opp_xg, 3),
                        "team_goals": team_goals,
                        "opp_goals": opp_goals,
                        "match_performance_rating": round(perf, 3),
                        "player_id": arch.player_id,
                        "player_name": arch.player_name,
                        "team": team_name,
                        "league": arch.league,
                        "season": season,
                        "pos_raw": arch.pos_raw,
                        "age": round(max(17.5, arch.age + age_offset), 1),
                        "minutes": mins,
                        **fb,
                    }
                )
                understat_match_rows.append(
                    {
                        "match_date": m_date.isoformat(),
                        "player_name": arch.understat_name,
                        "team": "Tottenham" if team_name == "Tottenham Hotspur" else team_name,
                        "season": season,
                        **us,
                    }
                )

                # Accumulate into season totals for target seasons
                if season in cfg.leagues["season_totals_targets"]["seasons"]:
                    acc_key = (arch.player_id, season)
                    if acc_key not in club_season_acc:
                        club_season_acc[acc_key] = {
                            "arch": arch,
                            "season": season,
                            "age": round(max(17.5, arch.age + age_offset), 1),
                            "minutes": 0.0,
                            "fb": {k: 0.0 for k in fb},
                            "us": {k: 0.0 for k in us},
                        }
                    club_season_acc[acc_key]["minutes"] += mins
                    for k, v in fb.items():
                        club_season_acc[acc_key]["fb"][k] += v
                    for k, v in us.items():
                        club_season_acc[acc_key]["us"][k] += v

    # 2. GENERATE SEASON TOTALS (Big-5 European Leagues, 2024-2025 & 2025-2026)
    fbref_season_rows: list[dict[str, Any]] = []
    understat_season_rows: list[dict[str, Any]] = []

    # Add aggregated Spurs & Brentford rows so season_totals & match_logs are 100% coherent
    for acc in club_season_acc.values():
        arch: PlayerArchetype = acc["arch"]
        fbref_season_rows.append(
            {
                "player_id": arch.player_id,
                "player_name": arch.player_name,
                "team": arch.team,
                "league": arch.league,
                "season": acc["season"],
                "pos_raw": arch.pos_raw,
                "age": acc["age"],
                "minutes": round(acc["minutes"], 1),
                **{k: round(v, 3) for k, v in acc["fb"].items()},
            }
        )
        understat_season_rows.append(
            {
                "player_name": arch.understat_name,
                "team": "Tottenham" if arch.team == "Tottenham Hotspur" else arch.team,
                "league": arch.league,
                "season": acc["season"],
                **{k: round(v, 3) for k, v in acc["us"].items()},
            }
        )

    # Add Big-5 headliners + background pool for each configured season
    for season in cfg.leagues["season_totals_targets"]["seasons"]:
        age_offset = int(season.split("-")[0]) - 2025
        for arch in headliners + background:
            mins = float(np.clip(3420.0 * arch.minutes_share + rng.normal(0, 220.0), 420.0, 3380.0))
            fb, us = _simulate_counting_stats(
                arch,
                minutes=mins,
                rng=rng,
                era_manager=None,
                adaptation_progress=0.0,
                noise_scale=0.38,
            )
            fbref_season_rows.append(
                {
                    "player_id": arch.player_id,
                    "player_name": arch.player_name,
                    "team": arch.team,
                    "league": arch.league,
                    "season": season,
                    "pos_raw": arch.pos_raw,
                    "age": round(max(17.5, arch.age + age_offset), 1),
                    "minutes": round(mins, 1),
                    **fb,
                }
            )
            understat_season_rows.append(
                {
                    "player_name": arch.understat_name,
                    "team": arch.team,
                    "league": arch.league,
                    "season": season,
                    **us,
                }
            )

    fbref_ml_df = pl.DataFrame(fbref_match_rows, schema=FBREF_MATCH_SCHEMA)
    us_ml_df = pl.DataFrame(understat_match_rows, schema=UNDERSTAT_MATCH_SCHEMA)
    fbref_st_df = pl.DataFrame(fbref_season_rows, schema=FBREF_SEASON_SCHEMA)
    us_st_df = pl.DataFrame(understat_season_rows, schema=UNDERSTAT_SEASON_SCHEMA)

    p_fb_ml = match_dir / "fbref_match_logs.parquet"
    p_us_ml = match_dir / "understat_match_logs.parquet"
    p_fb_st = season_dir / "fbref_season_totals.parquet"
    p_us_st = season_dir / "understat_season_totals.parquet"

    fbref_ml_df.write_parquet(p_fb_ml)
    us_ml_df.write_parquet(p_us_ml)
    fbref_st_df.write_parquet(p_fb_st)
    us_st_df.write_parquet(p_us_st)

    return {
        "fbref_match_logs": (p_fb_ml, fbref_ml_df.height),
        "understat_match_logs": (p_us_ml, us_ml_df.height),
        "fbref_season_totals": (p_fb_st, fbref_st_df.height),
        "understat_season_totals": (p_us_st, us_st_df.height),
    }
