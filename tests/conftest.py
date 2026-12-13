"""Shared pytest fixtures.

Inserts the repo root on sys.path so `pytest` works whether invoked as
`python -m pytest` (adds cwd) or bare `pytest`.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    """Point src.db at a throwaway SQLite file and clear cached sessionmakers.

    Yields the src.db module so tests can also inspect/migrate it directly.
    """
    import src.db as db

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db.cache_clear()
    yield db
    db.init_db.cache_clear()