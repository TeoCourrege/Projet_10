import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("LOGFIRE_IGNORE_NO_CONFIG", "1")


@pytest.fixture(scope="session")
def nba_db(tmp_path_factory) -> Path:
    """Base SQLite construite depuis le vrai Excel, dans un dossier temporaire."""
    from scripts.load_excel_to_db import run

    tmp = tmp_path_factory.mktemp("db")
    db_path = tmp / "nba.db"
    run(ROOT / "inputs" / "regular NBA.xlsx", db_path, processed_dir=tmp / "absent", season="2024-25")
    return db_path


@pytest.fixture(scope="session")
def sql_tool(nba_db):
    from rag.sql_tool import NBASQLTool

    return NBASQLTool(db_uri=f"sqlite:///file:{nba_db.as_posix()}?mode=ro&uri=true")
