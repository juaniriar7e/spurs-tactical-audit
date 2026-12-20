"""Unit tests for Kaggle flat CSV + FBref MultiIndex CSV + Match Logs local importer."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.config_loader import ProjectConfig
from src.ingestion.local_importer import ingest_local_exports




def test_kaggle_and_fbref_multiindex_merge(isolated_cfg: ProjectConfig) -> None:
    cfg = isolated_cfg
    kaggle_dir = cfg.bronze_dir / "kaggle"
    raw_dir = cfg.bronze_dir / "raw_exports"
    kaggle_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)

    # 1. Compiled Kaggle Big-5 CSV (2024-2025)
    (kaggle_dir / "fbref_big5_2024-2025.csv").write_text(
        "\n".join(
            [
                "Player,Squad,Comp,Pos,Age,Min,Touches,Mid 3rd,Att Pen,Cmp,Att,Cmp.1,Att.1,Cmp.3,Att.3,PrgP,PrgC,PrgR,Tkl,TklW,Def 3rd,Att 3rd,Int,Blocks,Clr,Won,Lost,Succ,Mis,Dis,SCA,PassLive,PassDead,Crs,CrsPA,Sh,npxG",
                "Lucas Bergvall,Tottenham,eng Premier League,MF,19,1800,1400,820,40,1050,1180,550,590,70,95,120,65,75,38,24,14,9,22,18,15,20,22,30,18,16,58,45,4,15,2,25,2.4",
            ]
        ),
        encoding="utf-8",
    )

    # 2. Manual FBref MultiIndex CSV exports for 2026-2027 (Passing + Possession + Defense + repeated header rows!)
    (raw_dir / "fbref_big5_2026-2027_passing.csv").write_text(
        "\n".join(
            [
                ",,,,,,,,Total,,,,Short,,,Medium,,,Long,,,,,-additional",
                "Rk,Player,Nation,Pos,Squad,Comp,Age,90s,Cmp,Att,Cmp%,TotDist,Cmp,Att,Cmp%,Cmp,Att,Cmp%,Cmp,Att,Cmp%,PrgP,CrsPA,-9999",
                "1,Lucas Bergvall,se SWE,MF,Tottenham,eng Premier League,20-210,10.0,510,560,91.1,7500,280,295,94.9,180,200,90.0,40,55,72.7,72,4,a1b2c3d4",
                "Rk,Player,Nation,Pos,Squad,Comp,Age,90s,Cmp,Att,Cmp%,TotDist,Cmp,Att,Cmp%,Cmp,Att,Cmp%,Cmp,Att,Cmp%,PrgP,CrsPA,-9999",
                "2,Mathys Tel,fr FRA,FW,Tottenham,eng Premier League,21-100,6.0,150,185,81.1,2100,95,105,90.5,40,55,72.7,8,15,53.3,22,2,e5f6g7h8",
            ]
        ),
        encoding="utf-8",
    )

    (raw_dir / "fbref_big5_2026-2027_possession.csv").write_text(
        "\n".join(
            [
                ",,,,,,,,Touches,,,,,,Take-Ons,,,,Carries,,,Receiving,,-additional",
                "Rk,Player,Nation,Pos,Squad,Comp,Age,90s,Touches,Def Pen,Def 3rd,Mid 3rd,Att 3rd,Att Pen,Att,Succ,Succ%,Tkld,PrgC,Mis,Dis,Rec,PrgR,-9999",
                "1,Lucas Bergvall,se SWE,MF,Tottenham,eng Premier League,20-210,10.0,680,15,90,410,180,25,28,20,71.4,6,36,8,6,500,40,a1b2c3d4",
                "2,Mathys Tel,fr FRA,FW,Tottenham,eng Premier League,21-100,6.0,260,2,18,90,152,42,32,21,65.6,8,29,7,5,190,54,e5f6g7h8",
            ]
        ),
        encoding="utf-8",
    )

    # 3. Manual FBref Match Logs export for Tottenham 2026-2027
    (raw_dir / "fbref_matchlogs_tottenham_2026-2027.csv").write_text(
        "\n".join(
            [
                ",,,,,Expected,,,,Total,,",
                "Date,Round,Venue,Opponent,Formation,xG,xGA,GF,GA,Cmp,Att,PrgP",
                "2026-08-15,Matchweek 1,Home,Everton,4-2-3-1,2.1,0.8,2,0,540,610,58",
                "2026-08-22,Matchweek 2,Away,Brighton,4-2-3-1,1.7,1.2,2,1,495,565,51",
            ]
        ),
        encoding="utf-8",
    )

    summary = ingest_local_exports(cfg, kaggle_dir=kaggle_dir, export_dir=raw_dir)
    st_df = pl.read_parquet(summary["fbref_season_totals"][0])
    ml_df = pl.read_parquet(summary["fbref_match_logs"][0])

    # 1 row from 2024-2025 Kaggle + 2 merged rows from 2026-2027 MultiIndex FBref
    assert st_df.height == 3
    berg_26 = st_df.filter((pl.col("player_name") == "Lucas Bergvall") & (pl.col("season") == "2026-2027"))
    assert berg_26.height == 1
    row = berg_26.to_dicts()[0]
    assert row["player_id"] == "a1b2c3d4"
    assert row["league"] == "ENG-Premier League"
    assert row["minutes"] == 900.0
    assert row["pass_cmp"] == 510.0
    assert row["short_pass_cmp"] == 280.0
    assert row["long_pass_att"] == 55.0
    assert row["touches"] == 680.0
    assert row["take_ons_att"] == 28.0
    assert row["take_ons_won"] == 20.0
    assert row["progressive_carries"] == 36.0

    # Verify Kaggle 2024-2025 row mapped short/long passes properly
    berg_24 = st_df.filter((pl.col("player_name") == "Lucas Bergvall") & (pl.col("season") == "2024-2025")).to_dicts()[0]
    assert berg_24["minutes"] == 1800.0
    assert berg_24["short_pass_cmp"] == 550.0
    assert berg_24["long_pass_att"] == 95.0
    assert berg_24["aerial_duels_won"] == 20.0

    # Verify Match Logs parsed cleanly
    assert ml_df.height == 2
    assert ml_df["matchweek"].to_list() == [1, 2]
    assert ml_df["team"].to_list() == ["Tottenham Hotspur", "Tottenham Hotspur"]


# Exact file names expected in data/bronze/raw_exports/ for the 25/26 and 26/27 advanced tables
RAW_EXPORT_FILENAMES = [
    f"fbref_big5_{season}_{cat}.csv"
    for season in ("2025-2026", "2026-2027")
    for cat in ("passing", "gca", "defense", "possession")
]

_META_H0 = ",,,,,,,,,"
_META_H1 = "Rk,Player,Nation,Pos,Squad,Comp,Age,Born,90s,"
_BERG = "1,Lucas Bergvall,se SWE,MF,Tottenham,eng Premier League,20-210,2006,10.0,"
_TEL = "2,Mathys Tel,fr FRA,FW,Tottenham,eng Premier League,21-100,2005,6.0,"

# Real FBref Big-5 "Get table as CSV" layouts (group row + header row, trailing Matches column)
_FBREF_TABLES = {
    "passing": (
        _META_H0 + "Total,,,,,Short,,,Medium,,,Long,,,,,,,,,,,,",
        _META_H1 + "Cmp,Att,Cmp%,TotDist,PrgDist,Cmp,Att,Cmp%,Cmp,Att,Cmp%,Cmp,Att,Cmp%,Ast,xAG,xA,A-xAG,KP,1/3,PPA,CrsPA,PrgP,Matches",
        ["510,560,91.1,7500,2100,280,295,94.9,180,200,90.0,40,55,72.7,2,1.5,1.2,0.5,18,61,9,4,72,Matches",
         "150,185,81.1,2100,600,95,105,90.5,40,55,72.7,8,15,53.3,1,0.9,0.8,0.1,9,12,6,2,22,Matches"],
    ),
    "gca": (
        _META_H0 + "SCA,,SCA Types,,,,,,GCA,,GCA Types,,,,,,",
        _META_H1 + "SCA,SCA90,PassLive,PassDead,TO,Sh,Fld,Def,GCA,GCA90,PassLive,PassDead,TO,Sh,Fld,Def,Matches",
        ["31,3.10,24,1,3,2,1,0,4,0.40,3,0,1,0,0,0,Matches",
         "22,3.67,14,0,5,2,1,0,3,0.50,2,0,1,0,0,0,Matches"],
    ),
    "defense": (
        _META_H0 + "Tackles,,,,,Challenges,,,,Blocks,,,,,,,",
        _META_H1 + "Tkl,TklW,Def 3rd,Mid 3rd,Att 3rd,Tkl,Att,Tkl%,Lost,Blocks,Sh,Pass,Int,Tkl+Int,Clr,Err,Matches",
        ["26,17,9,12,5,11,20,55.0,9,14,4,10,12,38,8,0,Matches",
         "8,5,1,3,4,3,9,33.3,6,4,1,3,2,10,1,0,Matches"],
    ),
    "possession": (
        _META_H0 + "Touches,,,,,,,Take-Ons,,,,,Carries,,,,,,,,Receiving,,",
        _META_H1 + "Touches,Def Pen,Def 3rd,Mid 3rd,Att 3rd,Att Pen,Live,Att,Succ,Succ%,Tkld,Tkld%,Carries,TotDist,PrgDist,PrgC,1/3,CPA,Mis,Dis,Rec,PrgR,Matches",
        ["680,15,90,410,180,25,660,28,20,71.4,6,21.4,420,2300,1200,36,29,5,8,6,500,40,Matches",
         "260,2,18,90,152,42,250,32,21,65.6,8,25.0,180,900,500,29,14,9,7,5,190,54,Matches"],
    ),
}


def test_raw_exports_merge_with_kaggle_basic_schema(isolated_cfg: ProjectConfig) -> None:
    """25/26 Kaggle (102-col basic schema) + 4 FBref advanced exports -> 1 row per player, no duplicates."""
    cfg = isolated_cfg
    kaggle_dir = cfg.bronze_dir / "kaggle"
    raw_dir = cfg.bronze_dir / "raw_exports"
    kaggle_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)

    # Sidorowicz 25/26 basic columns (subset of the real 102-col header, incl. misc TklW/Int/Crs)
    (kaggle_dir / "players_data-2025_2026.csv").write_text(
        "Rk,Player,Nation,Pos,Squad,Comp,Age,Born,MP,Starts,Min,90s,Gls,Ast,Sh,SoT,Crs,Int,TklW\n"
        "1,Lucas Bergvall,se SWE,MF,Tottenham,eng Premier League,19,2006,14,11,912,10.1,1,2,12,4,6,12,17\n"
        "2,Mathys Tel,fr FRA,FW,Tottenham,eng Premier League,20,2005,10,6,547,6.1,3,1,19,8,3,2,5\n",
        encoding="utf-8",
    )
    for fname in RAW_EXPORT_FILENAMES:
        if not fname.startswith("fbref_big5_2025-2026"):
            continue
        cat = fname.removeprefix("fbref_big5_2025-2026_").removesuffix(".csv")
        h0, h1, rows = _FBREF_TABLES[cat]
        prefixes = (_BERG, _TEL)
        body = [h0, h1] + [p + r for p, r in zip(prefixes, rows)]
        (raw_dir / fname).write_text("\n".join(body) + "\n", encoding="utf-8")

    summary = ingest_local_exports(cfg, kaggle_dir=kaggle_dir, export_dir=raw_dir, preserve_existing_understat=False)
    st = pl.read_parquet(summary["fbref_season_totals"][0])

    assert st.height == 2, "Kaggle + 4 exports must collapse to exactly one row per player"
    b = st.filter(pl.col("player_name") == "Lucas Bergvall").to_dicts()[0]
    assert b["minutes"] == 912.0                      # Kaggle Min wins over 90s*90 = 909
    assert b["shots"] == 12.0 and b["crosses"] == 6.0  # basic Kaggle columns kept
    assert b["pass_cmp"] == 510.0 and b["pass_att"] == 560.0
    assert b["short_pass_cmp"] == 280.0 and b["short_pass_att"] == 295.0
    assert b["long_pass_att"] == 55.0
    assert b["progressive_passes"] == 72.0
    assert b["passes_into_final_third"] == 61.0       # Passing 1/3, NOT possession carries 1/3 (29)
    assert b["sca"] == 31.0 and b["sca_live_pass"] == 24.0 and b["sca_dead_ball"] == 1.0
    assert b["tackles"] == 26.0 and b["tackles_won"] == 17.0
    assert b["tackles_def_3rd"] == 9.0 and b["tackles_att_3rd"] == 5.0
    assert b["interceptions"] == 12.0 and b["blocks"] == 14.0 and b["clearances"] == 8.0
    assert b["touches"] == 680.0 and b["touches_mid_3rd"] == 410.0 and b["touches_att_pen"] == 25.0
    assert b["take_ons_att"] == 28.0 and b["take_ons_won"] == 20.0
    assert b["progressive_carries"] == 36.0 and b["progressive_passes_received"] == 40.0
    assert b["miscontrols"] == 8.0 and b["dispossessed"] == 6.0


def test_historic_short_pass_pct_and_final_third(isolated_cfg: ProjectConfig) -> None:
    cfg = isolated_cfg
    kaggle_dir = cfg.bronze_dir / "kaggle"
    kaggle_dir.mkdir(parents=True)
    (kaggle_dir / "cleaned_2022-23.csv").write_text(
        "rk,player,nation,pos,squad,comp,age,born,Avg Mins per Match,Passes Completed,Passes Attempted,"
        "% Short pass completed,% Long passes completed,1/3,Progressive Passes,season\n"
        "1,Ivan Toney,eng ENG,FW,Brentford,eng Premier League,26,1996,2790,410,620,82.5,41.0,22,35,2022-23\n",
        encoding="utf-8",
    )
    summary = ingest_local_exports(cfg, kaggle_dir=kaggle_dir, export_dir=cfg.bronze_dir / "raw_exports",
                                   preserve_existing_understat=False)
    r = pl.read_parquet(summary["fbref_season_totals"][0]).to_dicts()[0]
    assert r["season"] == "2022-2023"
    assert r["short_pass_cmp_pct_raw"] == 82.5
    assert r["short_pass_cmp"] is None and r["short_pass_att"] is None  # no fake volumes
    assert r["passes_into_final_third"] == 22.0
