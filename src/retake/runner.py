from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from retake.snapshot import (
    RUN_TIMEOUT,
    SnapshotResult,
    git_root,
    log_snap_error,
    record_snapshot,
    workspace_hash,
)
from retake.store import Store


def _exit_code(returncode: int) -> int:
    return 128 + (-returncode) if returncode < 0 else returncode


def run_with_snapshots(
    argv: Sequence[str],
    *,
    cwd: str | Path | None = None,
    poll_interval: float = 1.0,
    debounce: float = 1.5,
    max_debounce: float = 10.0,
    git_timeout: float = RUN_TIMEOUT,
) -> tuple[str, int]:
    if not argv:
        raise ValueError("missing command after --")

    workspace = Path(cwd or os.getcwd()).resolve()
    session_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc).isoformat()
    try:
        with Store() as store:
            store.create_run_session(session_id, str(workspace), argv, started_at)
    except Exception as exc:
        log_snap_error(exc)
        sys.stderr.write(f"retake: warning: could not record run session: {exc}\n")
        sys.stderr.flush()

    root = git_root(workspace, timeout=git_timeout)

    def safe_record(label: str) -> SnapshotResult | None:
        """Snapshot; None means non-git or unchanged tree. Failures warn on stderr."""
        if root is None:
            return None
        try:
            return record_snapshot(session_id=session_id, cwd=root, timeout=git_timeout)
        except Exception as exc:
            log_snap_error(exc)
            sys.stderr.write(f"retake: warning: {label} snapshot failed: {exc}\n")
            sys.stderr.flush()
            return None

    # current_hash: last observed workspace tree (change detection).
    # last_tree: tree of the last snapshot actually committed.
    last_tree: str | None = None
    current_hash: str | None = None
    if root is not None:
        baseline = safe_record("baseline")
        if baseline is not None:
            current_hash = last_tree = baseline.tree
        else:
            current_hash = workspace_hash(root, timeout=git_timeout)

    try:
        # The child stays in our process group on purpose: interactive agents
        # need the terminal's foreground group for input and Ctrl-C. Terminal
        # signals (SIGINT, SIGHUP on tty close) reach the whole group, child and
        # grandchildren included. Signals aimed at this process alone (e.g.
        # `kill <pid>`) are forwarded to the direct child only.
        child = subprocess.Popen(list(argv), cwd=workspace)
    except FileNotFoundError:
        sys.stderr.write(f"retake: command not found: {argv[0]}\n")
        sys.stderr.flush()
        return session_id, 127
    except OSError as exc:
        sys.stderr.write(f"retake: failed to execute {argv[0]}: {exc}\n")
        sys.stderr.flush()
        log_snap_error(exc)
        return session_id, 126

    forwarded_signals = [
        candidate
        for candidate in (signal.SIGTERM, getattr(signal, "SIGHUP", None))
        if candidate is not None
    ]
    previous_handlers: dict[int, object] = {}

    def forward(signum: int, _frame: object) -> None:
        if child.poll() is None:
            try:
                child.send_signal(signum)
            except ProcessLookupError:
                pass

    for candidate in forwarded_signals:
        previous_handlers[candidate] = signal.getsignal(candidate)
        signal.signal(candidate, forward)

    # The child gets Ctrl-C from the terminal directly; ignoring it here keeps
    # us alive to take the final snapshot and avoids a double delivery.
    sigint_prev = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    pending = False
    first_change_time = 0.0
    last_change = 0.0
    next_poll = time.monotonic() + poll_interval
    try:
        while child.poll() is None:
            now = time.monotonic()
            if root is not None and now >= next_poll:
                observed = workspace_hash(root, timeout=git_timeout)
                if observed is not None and observed != current_hash:
                    current_hash = observed
                    if not pending:
                        pending = True
                        first_change_time = now
                    last_change = now
                if pending and (
                    now - last_change >= debounce
                    or now - first_change_time >= max_debounce
                ):
                    snap = safe_record("periodic")
                    if snap is not None:
                        last_tree = snap.tree
                    pending = False
                next_poll = now + poll_interval
            time.sleep(min(0.05, poll_interval))
        returncode = child.wait()
    finally:
        signal.signal(signal.SIGINT, sigint_prev)
        for candidate, previous in previous_handlers.items():
            signal.signal(candidate, previous)  # type: ignore[arg-type]

    if root is not None:
        final_hash = workspace_hash(root, timeout=git_timeout)
        if final_hash is not None and final_hash != last_tree:
            safe_record("final")

    try:
        with Store() as store:
            store.link_run_snapshots()
    except Exception as exc:
        log_snap_error(exc)

    return session_id, _exit_code(returncode)
