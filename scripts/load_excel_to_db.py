"""Pipeline d'ingestion : Excel NBA → validation Pydantic → base SQLite.

Étapes :
  1. lecture des feuilles « Equipe » et « Données NBA » ;
  2. normalisation des en-têtes (dont la colonne 3PM corrompue en « 15:00:00 » par Excel) ;
  3. validation ligne à ligne (TeamRow / PlayerStatsRow) — les lignes invalides sont
     journalisées et écartées, avec un rapport en fin d'exécution ;
  4. (re)création du schéma (database/schema.sql) et insertion transactionnelle ;
  5. chargement optionnel des rapports Reddit produits par scripts/build_index.py ;
  6. contrôles post-chargement.

Usage :
    python scripts/load_excel_to_db.py [--excel chemin.xlsx] [--db chemin.db]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sqlite3
import sys
from pathlib import Path

import logfire
import pandas as pd
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import PROJECT_ROOT, get_settings  # noqa: E402
from rag.observability import setup_observability  # noqa: E402
from rag.schemas import CleanDocument, PlayerStatsRow, TeamRow  # noqa: E402

logger = logging.getLogger("load_excel_to_db")

SCHEMA_FILE = PROJECT_ROOT / "database" / "schema.sql"

# En-tête Excel → champ PlayerStatsRow / colonne SQL.
COLUMN_MAP = {
    "Player": "player", "Team": "team", "Age": "age", "GP": "gp", "W": "w", "L": "l",
    "Min": "min", "PTS": "pts", "FGM": "fgm", "FGA": "fga", "FG%": "fg_pct",
    "3PM": "three_pm", "3PA": "three_pa", "3P%": "three_pct",
    "FTM": "ftm", "FTA": "fta", "FT%": "ft_pct",
    "OREB": "oreb", "DREB": "dreb", "REB": "reb", "AST": "ast", "TOV": "tov",
    "STL": "stl", "BLK": "blk", "PF": "pf", "FP": "fp", "DD2": "dd2", "TD3": "td3",
    "+/-": "plus_minus", "OFFRTG": "off_rtg", "DEFRTG": "def_rtg", "NETRTG": "net_rtg",
    "AST%": "ast_pct", "AST/TO": "ast_to", "AST RATIO": "ast_ratio",
    "OREB%": "oreb_pct", "DREB%": "dreb_pct", "REB%": "reb_pct", "TO RATIO": "to_ratio",
    "EFG%": "efg_pct", "TS%": "ts_pct", "USG%": "usg_pct", "PACE": "pace",
    "PIE": "pie", "POSS": "poss",
}
STAT_FIELDS = [f for f in PlayerStatsRow.model_fields if f not in ("player", "team", "age")]


def read_teams(excel: Path) -> list[TeamRow]:
    df = pd.read_excel(excel, sheet_name="Equipe")
    df.columns = ["code", "name"]
    return [TeamRow(**r) for r in df.dropna().to_dict("records")]


def _normalise_header(col) -> str:
    # Excel a converti l'en-tête « 3PM » en heure 15:00:00 : on le restaure.
    if isinstance(col, dt.time) or str(col).strip() in {"15:00:00", "15:00"}:
        return "3PM"
    return str(col).strip()


def read_player_stats(excel: Path) -> tuple[list[PlayerStatsRow], list[dict]]:
    df = pd.read_excel(excel, sheet_name="Données NBA", header=1)
    df.columns = [_normalise_header(c) for c in df.columns]
    missing = set(COLUMN_MAP) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes attendues absentes de l'Excel : {sorted(missing)}")
    df = df[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).dropna(subset=["player"])
    logger.info("Feuille « Données NBA » lue", extra={"rows": len(df)})

    valid, rejected, n_warnings = [], [], 0
    for record in df.to_dict("records"):
        try:
            row = PlayerStatsRow(**record)
        except ValidationError as exc:
            rejected.append({"player": record.get("player"), "errors": exc.errors(include_url=False)})
            logger.warning("Ligne rejetée : %s", record.get("player"), extra={"errors": str(exc)})
            continue
        if warnings := row.quality_warnings():
            n_warnings += 1
            logger.debug("Avertissement qualité : %s", row.player, extra={"warnings": warnings})
        valid.append(row)
    if n_warnings:
        logger.warning(
            "%d lignes avec incohérence mineure OREB+DREB != REB (conservées, voir rapport qualité)",
            n_warnings,
        )
    return valid, rejected


def read_reports(processed_dir: Path) -> list[CleanDocument]:
    path = processed_dir / "documents.jsonl"
    if not path.exists():
        logger.warning(
            "Aucun rapport chargé : %s introuvable (lancez d'abord scripts/build_index.py).", path
        )
        return []
    with path.open(encoding="utf-8") as fh:
        return [CleanDocument.model_validate_json(line) for line in fh if line.strip()]


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_FILE.read_text(encoding="utf-8"))


def insert_all(
    conn: sqlite3.Connection,
    teams: list[TeamRow],
    players: list[PlayerStatsRow],
    reports: list[CleanDocument],
    season: str,
) -> None:
    conn.executemany("INSERT INTO teams(code, name) VALUES (?, ?)", [(t.code, t.name) for t in teams])

    placeholders = ", ".join("?" for _ in STAT_FIELDS)
    for row in players:
        cur = conn.execute(
            "INSERT INTO players(name, team_code, age) VALUES (?, ?, ?)", (row.player, row.team, row.age)
        )
        conn.execute(
            f"INSERT INTO stats(player_id, season, season_type, {', '.join(STAT_FIELDS)}) "
            f"VALUES (?, ?, 'regular', {placeholders})",
            (cur.lastrowid, season, *(getattr(row, f) for f in STAT_FIELDS)),
        )

    for doc in reports:
        meta = doc.metadata
        conn.execute(
            "INSERT INTO reports(source_file, title, posted_on, topic, teams_mentioned, players_mentioned, content) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                doc.source,
                meta.title if meta else None,
                meta.posted_on if meta else None,
                meta.topic if meta else None,
                json.dumps(meta.teams_mentioned if meta else []),
                json.dumps(meta.players_mentioned if meta else [], ensure_ascii=False),
                doc.text,
            ),
        )


def post_load_checks(conn: sqlite3.Connection) -> dict[str, int]:
    counts = {
        t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in ("teams", "players", "stats", "matches", "reports")
    }
    orphans = conn.execute(
        "SELECT COUNT(*) FROM players WHERE team_code NOT IN (SELECT code FROM teams)"
    ).fetchone()[0]
    if orphans:
        raise RuntimeError(f"{orphans} joueurs référencent une équipe inconnue")
    fk_issues = conn.execute("PRAGMA foreign_key_check").fetchall()
    if fk_issues:
        raise RuntimeError(f"Violations de clés étrangères : {fk_issues[:5]}")
    return counts


def run(excel: Path, db_path: Path, processed_dir: Path, season: str) -> dict[str, int]:
    with logfire.span("ingestion excel → sqlite", excel=str(excel), db=str(db_path)):
        with logfire.span("lecture + validation pydantic"):
            teams = read_teams(excel)
            players, rejected = read_player_stats(excel)
            reports = read_reports(processed_dir)
        logger.info(
            "Validation terminée",
            extra={"teams": len(teams), "players_valid": len(players), "players_rejected": len(rejected)},
        )

        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with logfire.span("création du schéma + insertion"):
                with conn:  # transaction : tout ou rien
                    create_schema(conn)
                    insert_all(conn, teams, players, reports, season)
            counts = post_load_checks(conn)
        finally:
            conn.close()

    if rejected:
        report_path = db_path.parent / "rejected_rows.json"
        report_path.write_text(json.dumps(rejected, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        logger.warning("%d lignes rejetées, détail dans %s", len(rejected), report_path)
    logger.info("Base chargée : %s", counts, extra=counts)
    return counts


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--excel", type=Path, default=settings.excel_file)
    parser.add_argument("--db", type=Path, default=settings.database_path)
    parser.add_argument("--processed-dir", type=Path, default=settings.processed_dir)
    parser.add_argument("--season", default=settings.season)
    args = parser.parse_args()

    setup_observability("load-excel-to-db")
    counts = run(args.excel, args.db, args.processed_dir, args.season)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
