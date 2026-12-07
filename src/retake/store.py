from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

from retake.models import Session

# Tolerance when matching a `retake run` window against an imported session's
# step interval: the agent's first transcript line lands a little after the
# run starts, and the final snapshot a little after its last step.
LINK_SLACK_SECONDS = 60.0


def parse_iso(val: str | None) -> datetime | None:
    if not val or not isinstance(val, str):
        return None
    try:
        parsed = datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def retake_home() -> Path:
    override = os.environ.get("RETAKE_HOME")
    return Path(override).expanduser() if override else Path.home() / ".retake"


def database_path() -> Path:
    return retake_home() / "retake.db"


class Store:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or database_path()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # SQLite otherwise creates a transcript database using the process umask.
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass  # Preserve permissions of existing user-managed stores.
        else:
            os.close(fd)
        self.connection = sqlite3.connect(self.path, timeout=5.0)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA busy_timeout = 5000")
        self._create_schema()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_: object) -> None:
        self.connection.close()

    def _create_schema(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    agent TEXT NOT NULL CHECK (agent IN ('claude', 'codex', 'run')),
                    cwd TEXT NOT NULL,
                    started_at TEXT,
                    title TEXT NOT NULL,
                    source_path TEXT NOT NULL UNIQUE,
                    argv TEXT
                );

                CREATE TABLE IF NOT EXISTS steps (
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
                    tool_use_id TEXT,
                    PRIMARY KEY (session_id, idx)
                );

                CREATE TABLE IF NOT EXISTS snapshots (
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    tool_use_id TEXT,
                    ref TEXT NOT NULL,
                    commit_id TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, seq)
                );

                -- Derived, recomputable mapping from a `retake run` session to
                -- the imported agent session it most likely recorded. The run
                -- session and its snapshot rows are never modified.
                CREATE TABLE IF NOT EXISTS run_links (
                    run_session_id TEXT PRIMARY KEY
                        REFERENCES sessions(id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL
                        REFERENCES sessions(id) ON DELETE CASCADE,
                    linked_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_started_at
                    ON sessions(started_at DESC);
                CREATE INDEX IF NOT EXISTS idx_steps_session
                    ON steps(session_id, idx);
                CREATE INDEX IF NOT EXISTS idx_snapshots_session_time
                    ON snapshots(session_id, created_at, seq);
                CREATE INDEX IF NOT EXISTS idx_run_links_session
                    ON run_links(session_id);
                """
            )
        self._check_and_migrate_schema()

    def _schema_state(self) -> tuple[set[str], set[str], bool]:
        step_cols = {
            row["name"] for row in self.connection.execute("PRAGMA table_info(steps)")
        }
        session_cols = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(sessions)")
        }
        row = self.connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='sessions'"
        ).fetchone()
        session_sql = row[0] if row else ""
        # M1 created sessions with CHECK (agent IN ('claude', 'codex')), which
        # rejects agent='run'. SQLite cannot alter a CHECK, so the table must
        # be rebuilt.
        needs_rebuild = "argv" not in session_cols or "'run'" not in session_sql
        return step_cols, session_cols, needs_rebuild

    def _check_and_migrate_schema(self) -> None:
        step_cols, _session_cols, needs_rebuild = self._schema_state()
        if "tool_use_id" in step_cols and not needs_rebuild:
            return

        # SQLite's documented 12-step table rebuild: FKs off (only effective
        # outside a transaction), one write transaction, re-check under the
        # lock, rebuild, foreign_key_check, commit, FKs back on.
        self.connection.execute("PRAGMA foreign_keys = OFF")
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            step_cols, session_cols, needs_rebuild = self._schema_state()

            if needs_rebuild:
                self.connection.execute(
                    """
                    CREATE TABLE sessions_new (
                        id TEXT PRIMARY KEY,
                        agent TEXT NOT NULL CHECK (agent IN ('claude', 'codex', 'run')),
                        cwd TEXT NOT NULL,
                        started_at TEXT,
                        title TEXT NOT NULL,
                        source_path TEXT NOT NULL UNIQUE,
                        argv TEXT
                    )
                    """
                )
                if "argv" in session_cols:
                    self.connection.execute(
                        "INSERT INTO sessions_new SELECT id, agent, cwd, started_at, title, source_path, argv FROM sessions"
                    )
                else:
                    self.connection.execute(
                        "INSERT INTO sessions_new SELECT id, agent, cwd, started_at, title, source_path, NULL FROM sessions"
                    )
                self.connection.execute("DROP TABLE sessions")
                self.connection.execute("ALTER TABLE sessions_new RENAME TO sessions")
                self.connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sessions_started_at ON sessions(started_at DESC)"
                )

            if "tool_use_id" not in step_cols:
                self.connection.execute("ALTER TABLE steps ADD COLUMN tool_use_id TEXT")

            violations = self.connection.execute(
                "PRAGMA foreign_key_check(steps)"
            ).fetchall()
            if violations:
                raise sqlite3.IntegrityError(
                    f"schema migration found {len(violations)} foreign key violation(s)"
                )
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        finally:
            self.connection.execute("PRAGMA foreign_keys = ON")

    def delete_by_source_path(self, source_path: str) -> None:
        with self.connection:
            self.connection.execute(
                "DELETE FROM sessions WHERE source_path = ?", (source_path,)
            )

    def upsert_session(self, session: Session) -> None:
        with self.connection:
            old = self.connection.execute(
                "SELECT id FROM sessions WHERE source_path = ?", (session.source_path,)
            ).fetchone()
            if old is not None and old["id"] != session.id:
                self.connection.execute(
                    "DELETE FROM sessions WHERE source_path = ?", (session.source_path,)
                )
            self.connection.execute(
                """
                INSERT INTO sessions(id, agent, cwd, started_at, title, source_path, argv)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    agent = excluded.agent,
                    cwd = excluded.cwd,
                    started_at = excluded.started_at,
                    title = excluded.title,
                    source_path = excluded.source_path,
                    argv = excluded.argv
                """,
                (
                    session.id,
                    session.agent,
                    str(Path(session.cwd).expanduser().resolve()) if session.cwd else "",
                    session.started_at,
                    session.title,
                    session.source_path,
                    json.dumps(session.argv) if session.argv is not None else None,
                ),
            )
            self.connection.execute(
                "DELETE FROM steps WHERE session_id = ?", (session.id,)
            )
            self.connection.executemany(
                """
                INSERT INTO steps(
                    session_id, idx, ts, kind, tool_name, summary,
                    files_touched, raw_line_no, tool_use_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        session.id,
                        idx,
                        step.ts,
                        step.kind,
                        step.tool_name,
                        step.summary,
                        json.dumps(step.files_touched),
                        step.raw_line_no,
                        step.tool_use_id,
                    )
                    for idx, step in enumerate(session.steps)
                ],
            )

    def create_run_session(
        self, session_id: str, cwd: str, argv: Sequence[str], started_at: str
    ) -> None:
        session = Session(
            id=session_id,
            agent="run",
            cwd=cwd,
            started_at=started_at,
            title=" ".join(argv),
            source_path=f"retake-run:{session_id}",
            steps=[],
            argv=list(argv),
        )
        self.upsert_session(session)

    def next_snapshot_seq(self, session_id: str) -> int:
        row = self.connection.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM snapshots WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return int(row[0])

    def add_snapshot(
        self,
        *,
        session_id: str,
        seq: int,
        tool_use_id: str | None,
        ref: str,
        commit_id: str,
        cwd: str,
        created_at: str | None = None,
    ) -> None:
        timestamp = created_at or datetime.now(timezone.utc).isoformat()
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO snapshots(
                    session_id, seq, tool_use_id, ref, commit_id, cwd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, seq, tool_use_id, ref, commit_id, cwd, timestamp),
            )

    def link_run_snapshots(self) -> int:
        """Recompute run_links for every `retake run` session with snapshots.

        Idempotent and non-destructive: only the derived run_links table is
        written; run sessions and snapshot rows are left untouched. Called at
        the end of `retake import` and `retake run`, never from read commands.
        Returns the number of run snapshots that are linked.
        """
        run_sessions = list(
            self.connection.execute(
                """
                SELECT s.id, s.cwd, s.started_at
                FROM sessions s
                WHERE s.agent = 'run'
                AND EXISTS (SELECT 1 FROM snapshots sn WHERE sn.session_id = s.id)
                """
            )
        )
        if not run_sessions:
            return 0

        imported_sessions = list(
            self.connection.execute(
                """
                SELECT s.id, s.agent, s.cwd, s.started_at,
                       MIN(st.ts) as min_ts, MAX(st.ts) as max_ts
                FROM sessions s
                LEFT JOIN steps st ON st.session_id = s.id
                WHERE s.agent IN ('claude', 'codex')
                GROUP BY s.id
                """
            )
        )

        now = datetime.now(timezone.utc).isoformat()
        linked_count = 0
        with self.connection:
            for r in run_sessions:
                r_id = r["id"]
                r_cwd = str(Path(r["cwd"]).expanduser().resolve()) if r["cwd"] else ""
                r_start = parse_iso(r["started_at"])
                snap_times = [
                    t
                    for s in self.connection.execute(
                        "SELECT created_at FROM snapshots WHERE session_id = ?", (r_id,)
                    )
                    if (t := parse_iso(s["created_at"])) is not None
                ]
                # Run window: run start through its last snapshot.
                if r_start is None:
                    r_start = min(snap_times) if snap_times else None
                if r_start is None or not r_cwd:
                    best = None
                else:
                    r_end = max([r_start, *snap_times])
                    best = self._best_link_candidate(
                        r_cwd, r_start, r_end, imported_sessions
                    )

                if best is None:
                    self.connection.execute(
                        "DELETE FROM run_links WHERE run_session_id = ?", (r_id,)
                    )
                    continue
                existing = self.connection.execute(
                    "SELECT session_id FROM run_links WHERE run_session_id = ?", (r_id,)
                ).fetchone()
                if existing is None or existing["session_id"] != best:
                    self.connection.execute(
                        """
                        INSERT INTO run_links(run_session_id, session_id, linked_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(run_session_id) DO UPDATE SET
                            session_id = excluded.session_id,
                            linked_at = excluded.linked_at
                        """,
                        (r_id, best, now),
                    )
                linked_count += len(snap_times)

        return linked_count

    @staticmethod
    def _best_link_candidate(
        r_cwd: str,
        r_start: datetime,
        r_end: datetime,
        candidates: list[sqlite3.Row],
    ) -> str | None:
        """Pick the imported session a run most likely recorded.

        Candidates must share the run's resolved cwd and their [start, last
        step] interval must overlap the run window, widened by LINK_SLACK on
        each side (an agent starts a moment after `retake run` does).
        Ranking is deterministic: closest start time to the run's start, then
        lowest session id.
        """
        slack = timedelta(seconds=LINK_SLACK_SECONDS)
        best_key: tuple[float, str] | None = None
        for s in candidates:
            s_cwd = str(Path(s["cwd"]).expanduser().resolve()) if s["cwd"] else ""
            if s_cwd != r_cwd:
                continue
            s_start = parse_iso(s["started_at"]) or parse_iso(s["min_ts"])
            if s_start is None:
                continue
            s_end = parse_iso(s["max_ts"]) or s_start
            if s_end < s_start:
                s_end = s_start
            if s_start > r_end + slack or s_end < r_start - slack:
                continue
            key = (abs((s_start - r_start).total_seconds()), str(s["id"]))
            if best_key is None or key < best_key:
                best_key = key
        return best_key[1] if best_key else None

    def run_link_for(self, run_session_id: str) -> str | None:
        row = self.connection.execute(
            "SELECT session_id FROM run_links WHERE run_session_id = ?",
            (run_session_id,),
        ).fetchone()
        return str(row["session_id"]) if row else None

    def list_snapshots(self, session_id: str) -> list[sqlite3.Row]:
        """Snapshots owned by the session plus those of runs linked to it."""
        return list(
            self.connection.execute(
                """
                SELECT * FROM snapshots
                WHERE session_id = ?
                   OR session_id IN (
                        SELECT run_session_id FROM run_links WHERE session_id = ?
                   )
                ORDER BY created_at, seq
                """,
                (session_id, session_id),
            )
        )

    def resolve_snapshot_session(self, value: str) -> str:
        try:
            return str(self.resolve_session(value)["id"])
        except LookupError as session_error:
            matches = [
                str(row[0])
                for row in self.connection.execute(
                    """
                    SELECT DISTINCT session_id FROM snapshots
                    WHERE substr(session_id, 1, ?) = ? COLLATE BINARY
                    ORDER BY session_id
                    """,
                    (len(value), value),
                )
            ]
            if not matches:
                raise session_error
            if len(matches) > 1:
                raise LookupError(f"session prefix is ambiguous: {value}")
            return matches[0]

    def list_sessions(
        self, *, agent: str | None = None, cwd: str | None = None, limit: int = 20
    ) -> list[sqlite3.Row]:
        clauses: list[str] = []
        values: list[object] = []
        if agent:
            clauses.append("s.agent = ?")
            values.append(agent)
        if cwd:
            clauses.append("s.cwd = ?")
            values.append(str(Path(cwd).expanduser().resolve()))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        values.append(limit)
        return list(
            self.connection.execute(
                f"""
                SELECT s.*, COUNT(st.idx) AS step_count
                FROM sessions s
                LEFT JOIN steps st ON st.session_id = s.id
                {where}
                GROUP BY s.id
                ORDER BY COALESCE(s.started_at, '') DESC, s.id DESC
                LIMIT ?
                """,
                values,
            )
        )

    def files_for_session(self, session_id: str) -> list[str]:
        files: set[str] = set()
        rows = self.connection.execute(
            "SELECT files_touched FROM steps WHERE session_id = ?", (session_id,)
        )
        for row in rows:
            try:
                files.update(json.loads(row["files_touched"]))
            except (json.JSONDecodeError, TypeError):
                continue
        return sorted(files)

    def unique_prefix(self, session_id: str, minimum: int = 8) -> str:
        for length in range(minimum, len(session_id) + 1):
            prefix = session_id[:length]
            count = self.connection.execute(
                "SELECT COUNT(*) FROM sessions WHERE substr(id, 1, ?) = ? COLLATE BINARY",
                (len(prefix), prefix),
            ).fetchone()[0]
            if count == 1:
                return prefix
        return session_id

    def resolve_session(self, value: str) -> sqlite3.Row:
        exact = self.connection.execute(
            "SELECT * FROM sessions WHERE id = ?", (value,)
        ).fetchone()
        if exact is not None:
            return exact
        matches = list(
            self.connection.execute(
                "SELECT * FROM sessions WHERE substr(id, 1, ?) = ? COLLATE BINARY ORDER BY id",
                (len(value), value),
            )
        )
        if not matches:
            raise LookupError(f"session not found: {value}")
        if len(matches) > 1:
            raise LookupError(f"session prefix is ambiguous: {value}")
        return matches[0]

    def list_steps(self, session_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM steps WHERE session_id = ? ORDER BY idx", (session_id,)
            )
        )

    def get_step(self, session_id: str, idx: int) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM steps WHERE session_id = ? AND idx = ?",
            (session_id, idx),
        ).fetchone()
