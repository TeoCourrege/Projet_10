import sqlite3

import pytest
from sqlalchemy import text

from rag.sql_tool import UnsafeSQLError, validate_sql


def test_ingestion_counts_and_integrity(nba_db):
    conn = sqlite3.connect(nba_db)
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("teams", "players", "stats", "matches")}
    assert counts == {"teams": 30, "players": 569, "stats": 569, "matches": 0}
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_ingestion_values_match_excel(nba_db):
    conn = sqlite3.connect(nba_db)
    top = conn.execute("SELECT player, team_code, pts, three_pm FROM player_season_stats ORDER BY pts DESC LIMIT 1").fetchone()
    assert top == ("Shai Gilgeous-Alexander", "OKC", 2485, 160)  # three_pm : colonne « 15:00:00 » restaurée
    assert conn.execute("SELECT SUM(pts) FROM player_season_stats WHERE team_code='DET'").fetchone()[0] == 10292
    assert conn.execute("SELECT COUNT(*) FROM players WHERE name LIKE '%Jr,'").fetchone()[0] == 0


@pytest.mark.parametrize("sql", [
    "DROP TABLE teams",
    "SELECT 1; DELETE FROM teams",
    "UPDATE teams SET name = 'x'",
    "PRAGMA table_info(teams)",
    "WITH x AS (SELECT 1) DELETE FROM teams",
    "",
])
def test_validate_sql_blocks_unsafe_queries(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_validate_sql_enforces_limit():
    assert validate_sql("SELECT * FROM teams").endswith("LIMIT 50")
    assert validate_sql("SELECT * FROM teams LIMIT 3;") == "SELECT * FROM teams LIMIT 3"


def test_database_is_read_only_for_the_tool(sql_tool):
    with pytest.raises(Exception, match="readonly"):
        with sql_tool.db._engine.connect() as conn:
            conn.execute(text("DELETE FROM teams"))
            conn.commit()


def test_execute_returns_structured_rows(sql_tool):
    columns, rows, truncated = sql_tool.execute(
        "SELECT player, three_pct FROM player_season_stats WHERE three_pa >= 300 ORDER BY three_pct DESC LIMIT 1"
    )
    assert columns == ["player", "three_pct"] and rows == [["Zach LaVine", 44.6]] and not truncated


def test_few_shot_examples_execute(sql_tool):
    from rag.sql_tool import _EXAMPLES

    for question, generation in _EXAMPLES:
        if generation.answerable:
            _, rows, _ = sql_tool.execute(generation.sql)
            assert rows, question
