import json
import sqlite3
from pathlib import Path

import pytest

from retake.models import Session, Step
from retake.parsers import parse_claude
from retake.store import Store, database_path

FIXTURE = Path(__file__).parent / "fixtures" / "claude" / "session.jsonl"


def test_retake_home_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "custom"))
    assert database_path() == tmp_path / "custom" / "retake.db"


def test_store_is_idempotent_and_resolves_prefix(tmp_path: Path) -> None:
    session = parse_claude(FIXTURE)
    assert session is not None
    with Store(tmp_path / "retake.db") as store:
        store.upsert_session(session)
        store.upsert_session(session)
        rows = store.list_sessions()
        assert len(rows) == 1
        assert rows[0]["step_count"] == 7
        assert store.unique_prefix(session.id) == "claude-t"
        assert store.resolve_session("claude-t")["id"] == session.id
        assert store.files_for_session(session.id) == ["result.txt", "src/greeting.py"]
        step = store.get_step(session.id, 2)
        assert step is not None
        assert json.loads(step["files_touched"]) == ["src/greeting.py"]


def test_prefix_lookup_treats_wildcards_literally(tmp_path: Path) -> None:
    def session(identifier: str) -> Session:
        return Session(identifier, "claude", "/", None, identifier, f"/{identifier}.jsonl", [Step(None, "user", "x", 1)])
    with Store(tmp_path / "retake.db") as store:
        store.upsert_session(session("session_abc"))
        store.upsert_session(session("sessionXabc"))
        store.upsert_session(session("percent%id"))
        assert store.resolve_session("session_a")["id"] == "session_abc"
        assert store.resolve_session("percent%")["id"] == "percent%id"


def test_cwd_is_normalised_on_insert_and_lookup(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    link = tmp_path / "link"
    link.symlink_to(project, target_is_directory=True)
    session = Session("cwd", "claude", str(link), None, "cwd", "/cwd.jsonl", [Step(None, "user", "x", 1)])
    with Store(tmp_path / "retake.db") as store:
        store.upsert_session(session)
        assert store.list_sessions(cwd=str(project))[0]["id"] == "cwd"
        assert store.list_sessions(cwd=str(link))[0]["id"] == "cwd"


def test_resolve_missing_session(tmp_path: Path) -> None:
    with Store(tmp_path / "retake.db") as store:
        with pytest.raises(LookupError, match="session not found"):
            store.resolve_session("missing")


def test_m1_database_migrates_run_metadata_without_breaking_steps(
    tmp_path: Path,
) -> None:
    path = tmp_path / "retake.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            agent TEXT NOT NULL CHECK (agent IN ('claude', 'codex')),
            cwd TEXT NOT NULL,
            started_at TEXT,
            title TEXT NOT NULL,
            source_path TEXT NOT NULL UNIQUE
        );
        CREATE TABLE steps (
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            idx INTEGER NOT NULL,
            ts TEXT,
            kind TEXT NOT NULL CHECK (
                kind IN ('user', 'assistant', 'context', 'tool_call', 'tool_result')
            ),
            tool_name TEXT,
            summary TEXT NOT NULL,
            files_touched TEXT NOT NULL DEFAULT '[]',
            raw_line_no INTEGER NOT NULL,
            PRIMARY KEY (session_id, idx)
        );
        CREATE INDEX idx_sessions_started_at ON sessions(started_at DESC);
        CREATE INDEX idx_steps_session ON steps(session_id, idx);
        INSERT INTO sessions VALUES (
            'legacy', 'claude', '/synthetic', NULL, 'Legacy', '/legacy.jsonl'
        );
        INSERT INTO steps VALUES (
            'legacy', 0, NULL, 'user', NULL, 'Synthetic', '[]', 1
        );
        """
    )
    connection.commit()
    connection.close()

    with Store(path) as store:
        assert store.resolve_session("legacy")["argv"] is None
        assert store.get_step("legacy", 0)["summary"] == "Synthetic"
        assert list(store.connection.execute("PRAGMA foreign_key_check")) == []
        store.create_run_session(
            "run-session",
            str(tmp_path),
            ["synthetic-agent", "--flag"],
            "2026-01-01T00:00:00+00:00",
        )
        assert store.resolve_session("run-session")["agent"] == "run"
        # Rebuilt table keeps the CHECK (other agents still rejected) and the
        # steps FK still cascades into the renamed table.
        with pytest.raises(sqlite3.IntegrityError):
            store.connection.execute(
                "INSERT INTO sessions(id, agent, cwd, title, source_path) "
                "VALUES ('bad', 'bogus', '/', 't', '/bad')"
            )
        assert "tool_use_id" in {
            r["name"] for r in store.connection.execute("PRAGMA table_info(steps)")
        }
        store.delete_by_source_path("/legacy.jsonl")
        assert store.get_step("legacy", 0) is None
        assert list(store.connection.execute("SELECT name FROM sqlite_master WHERE name LIKE '%_new'")) == []

    # Reopening a migrated DB is a no-op and keeps the data.
    with Store(path) as store:
        assert store.resolve_session("run-session")["argv"] is not None


def test_m1_database_accepts_retake_run_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real failure: on an M1 db, `retake run` could not create its session."""
    from retake.runner import run_with_snapshots

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("RETAKE_HOME", str(home))
    connection = sqlite3.connect(home / "retake.db")
    connection.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            agent TEXT NOT NULL CHECK (agent IN ('claude', 'codex')),
            cwd TEXT NOT NULL,
            started_at TEXT,
            title TEXT NOT NULL,
            source_path TEXT NOT NULL UNIQUE
        );
        CREATE TABLE steps (
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            idx INTEGER NOT NULL,
            ts TEXT,
            kind TEXT NOT NULL CHECK (
                kind IN ('user', 'assistant', 'context', 'tool_call', 'tool_result')
            ),
            tool_name TEXT,
            summary TEXT NOT NULL,
            files_touched TEXT NOT NULL DEFAULT '[]',
            raw_line_no INTEGER NOT NULL,
            PRIMARY KEY (session_id, idx)
        );
        """
    )
    connection.commit()
    connection.close()

    session_id, code = run_with_snapshots(["true"], cwd=tmp_path)
    assert code == 0
    with Store() as store:
        assert store.resolve_session(session_id)["agent"] == "run"


def test_concurrent_schema_migration(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            agent TEXT NOT NULL,
            cwd TEXT NOT NULL,
            started_at TEXT,
            title TEXT NOT NULL,
            source_path TEXT NOT NULL UNIQUE
        );
        CREATE TABLE steps (
            session_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            ts TEXT,
            kind TEXT NOT NULL,
            tool_name TEXT,
            summary TEXT NOT NULL,
            files_touched TEXT NOT NULL DEFAULT '[]',
            raw_line_no INTEGER NOT NULL,
            PRIMARY KEY (session_id, idx)
        );
        """
    )
    conn.commit()
    conn.close()

    from concurrent.futures import ThreadPoolExecutor

    def open_store():
        with Store(path) as s:
            return s.list_sessions()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(open_store) for _ in range(4)]
        for f in futures:
            assert f.result() == []


def test_new_database_is_owner_only(tmp_path):
    import stat
    path = tmp_path / "state" / "retake.db"
    with Store(path):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
