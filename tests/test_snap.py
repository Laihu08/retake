from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from typer.testing import CliRunner

from retake.cli import app
from retake.models import Session, Step
from retake.runner import run_with_snapshots
import retake.cli
import retake.runner
from retake.snapshot import (
    HOOK_MARKER,
    HOOK_MATCHER,
    HOOK_TIMEOUT,
    RUN_TIMEOUT,
    create_snapshot,
    get_hook_command,
    install_hook,
    record_snapshot,
    uninstall_hook,
    workspace_hash,
)
from retake.store import Store

runner = CliRunner()


def git(repo: Path, *args: str, input_text: str | None = None) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        text=True,
        input=input_text,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout.strip()


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "Synthetic Tester")
    git(repo, "config", "user.email", "synthetic@example.invalid")
    (repo / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "synthetic base")
    return repo


def test_snapshot_uses_temp_index_and_preserves_all_user_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    (repo / "tracked.txt").write_text("staged\n", encoding="utf-8")
    git(repo, "add", "tracked.txt")
    (repo / "tracked.txt").write_text("worktree\n", encoding="utf-8")
    (repo / "new.txt").write_text("new\n", encoding="utf-8")
    (repo / "ignored.txt").write_text("ignored\n", encoding="utf-8")

    before = {
        "head": git(repo, "rev-parse", "HEAD"),
        "status": git(repo, "status", "--porcelain=v1"),
        "cached": git(repo, "diff", "--cached"),
        "worktree": git(repo, "diff"),
        "stash": git(repo, "stash", "list"),
    }
    snapshot = record_snapshot(
        session_id="synthetic-session",
        tool_use_id="synthetic-tool",
        cwd=repo,
    )
    assert snapshot is not None

    after = {
        "head": git(repo, "rev-parse", "HEAD"),
        "status": git(repo, "status", "--porcelain=v1"),
        "cached": git(repo, "diff", "--cached"),
        "worktree": git(repo, "diff"),
        "stash": git(repo, "stash", "list"),
    }
    assert after == before
    assert git(repo, "show", f"{snapshot.ref}:tracked.txt") == "worktree"
    assert git(repo, "show", f"{snapshot.ref}:new.txt") == "new"
    tree_paths = git(repo, "ls-tree", "-r", "--name-only", snapshot.ref).splitlines()
    assert "ignored.txt" not in tree_paths
    assert git(repo, "rev-parse", f"{snapshot.ref}^") == before["head"]

    with Store() as store:
        rows = store.list_snapshots("synthetic-session")
        assert len(rows) == 1
        assert rows[0]["tool_use_id"] == "synthetic-tool"
        assert rows[0]["ref"] == "refs/retake/synthetic-session/1"


def test_workspace_hash_detects_multiple_content_edits_to_same_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    file_path = repo / "tracked.txt"

    file_path.write_text("aaaa\n", encoding="utf-8")
    hash1 = workspace_hash(repo)
    assert hash1 is not None
    hash1_repeat = workspace_hash(repo)
    assert hash1 == hash1_repeat

    snap1 = record_snapshot(session_id="content-sess", cwd=repo)
    assert snap1 is not None

    file_path.write_text("bbbb\n", encoding="utf-8")
    hash2 = workspace_hash(repo)
    assert hash2 is not None
    assert hash1 != hash2

    snap2 = record_snapshot(session_id="content-sess", cwd=repo)
    assert snap2 is not None

    file_path.write_text("cccc\n", encoding="utf-8")
    hash3 = workspace_hash(repo)
    assert hash3 is not None
    assert hash2 != hash3
    assert hash1 != hash3

    snap3 = record_snapshot(session_id="content-sess", cwd=repo)
    assert snap3 is not None

    assert snap1.commit_id != snap2.commit_id
    assert snap2.commit_id != snap3.commit_id
    assert snap1.commit_id != snap3.commit_id
    # git() strips trailing newlines from command output.
    assert git(repo, "show", f"{snap1.ref}:tracked.txt") == "aaaa"
    assert git(repo, "show", f"{snap2.ref}:tracked.txt") == "bbbb"
    assert git(repo, "show", f"{snap3.ref}:tracked.txt") == "cccc"
    # The snapshot tree equals what change detection observed.
    assert snap3.tree == hash3


def test_runner_takes_one_snapshot_per_settled_edit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    # Same-size rewrites of one tracked file, each followed by a settle period
    # well above the debounce, then an idle tail (no change => no snapshot).
    script = (
        "from pathlib import Path; import time\n"
        "for s in ('aaaa', 'bbbb', 'cccc'):\n"
        "    Path('tracked.txt').write_text(s); time.sleep(0.6)\n"
        "time.sleep(0.4)\n"
    )
    session_id, code = run_with_snapshots(
        [sys.executable, "-c", script], cwd=repo, poll_interval=0.05, debounce=0.15
    )
    assert code == 0
    with Store() as store:
        snaps = store.list_snapshots(session_id)
    contents = [git(repo, "show", f"{s['ref']}:tracked.txt") for s in snaps]
    # baseline + exactly one per settled edit, no duplicates.
    assert contents == ["base", "aaaa", "bbbb", "cccc"]


def test_create_snapshot_unborn_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = tmp_path / "unborn-repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "Synthetic Tester")
    git(repo, "config", "user.email", "synthetic@example.invalid")
    (repo / "fresh.txt").write_text("initial content\n", encoding="utf-8")

    snapshot = record_snapshot(session_id="unborn-session", cwd=repo)
    assert snapshot is not None
    assert git(repo, "show", f"{snapshot.ref}:fresh.txt") == "initial content"

    parents = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", f"{snapshot.ref}^@"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout.strip()
    assert parents == ""


def test_symlinked_settings_file_and_permissions(
    tmp_path: Path,
) -> None:
    real_settings = tmp_path / "real_settings.json"
    symlink_settings = tmp_path / "symlink_settings.json"
    original = {"theme": "dark"}
    real_settings.write_text(json.dumps(original), encoding="utf-8")
    real_settings.chmod(0o600)
    symlink_settings.symlink_to(real_settings)

    changed, backup = install_hook(symlink_settings)
    assert changed
    assert symlink_settings.is_symlink()
    assert (real_settings.stat().st_mode & 0o777) == 0o600
    installed = json.loads(real_settings.read_text(encoding="utf-8"))
    assert "hooks" in installed

    changed, backup = uninstall_hook(symlink_settings)
    assert changed
    assert symlink_settings.is_symlink()
    assert (real_settings.stat().st_mode & 0o777) == 0o600
    uninstalled = json.loads(real_settings.read_text(encoding="utf-8"))
    assert "hooks" not in uninstalled


def test_hook_install_is_merged_backed_up_idempotent_and_selective(
    tmp_path: Path,
) -> None:
    settings_file = tmp_path / "settings.json"
    initial_data = {
        "existing_key": True,
        "hooks": {
            "PostToolUse": [
                {
                    "matcher": "Bash",
                    "hooks": [{"type": "command", "command": "echo existing"}],
                }
            ]
        },
    }
    settings_file.write_text(json.dumps(initial_data), encoding="utf-8")

    original_text = settings_file.read_text(encoding="utf-8")

    changed1, backup1 = install_hook(settings_file)
    assert changed1 is True
    # Backed up first: the backup is byte-identical to the pre-install file.
    assert backup1 is not None and backup1.exists()
    assert backup1.read_text(encoding="utf-8") == original_text

    data1 = json.loads(settings_file.read_text(encoding="utf-8"))
    assert data1["existing_key"] is True
    post_tool = data1["hooks"]["PostToolUse"]
    # Merged, not clobbered: the foreign group is untouched, ours is added.
    assert post_tool[0] == initial_data["hooks"]["PostToolUse"][0]
    assert len(post_tool) == 2
    assert post_tool[1]["matcher"] == HOOK_MATCHER
    assert post_tool[1]["hooks"] == [{"type": "command", "command": get_hook_command()}]
    assert post_tool[1]["hooks"][0]["command"].endswith(HOOK_MARKER)

    after_first = settings_file.read_text(encoding="utf-8")
    changed2, backup2 = install_hook(settings_file)
    assert changed2 is False
    assert backup2 is None
    # Idempotent: second install leaves the file byte-identical.
    assert settings_file.read_text(encoding="utf-8") == after_first

    changed3, backup3 = uninstall_hook(settings_file)
    assert changed3 is True
    assert backup3 is not None and backup3.exists()

    # Selective: uninstall removes only ours and restores the original content.
    data3 = json.loads(settings_file.read_text(encoding="utf-8"))
    assert data3 == initial_data


def test_parallel_snap_record_concurrency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)

    # deduplicate=False: concurrent writers may observe the same tree, and this
    # test is about seq allocation, not dedupe.
    def do_snap(i: int):
        (repo / f"f_{i}.txt").write_text(f"val-{i}\n", encoding="utf-8")
        return record_snapshot(session_id="parallel-sess", cwd=repo, deduplicate=False)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(do_snap, i) for i in range(4)]
        results = [f.result() for f in futures]

    assert all(r is not None for r in results)
    seqs = {r.seq for r in results if r is not None}
    assert len(seqs) == 4


def test_run_links_snapshots_to_imported_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    session = Session(
        id="imported-claude-session",
        agent="claude",
        cwd=str(repo),
        started_at="2026-01-01T12:00:00Z",
        title="Imported session",
        source_path="/synthetic/claude.jsonl",
        steps=[
            Step("2026-01-01T12:00:00Z", "user", "Start", 1),
            Step("2026-01-01T12:00:10Z", "assistant", "Finish", 2),
        ],
    )
    with Store() as store:
        store.upsert_session(session)
        store.create_run_session(
            "run-uuid-123", str(repo), ["claude"], "2026-01-01T12:00:00Z"
        )
        store.add_snapshot(
            session_id="run-uuid-123",
            seq=1,
            tool_use_id=None,
            ref="refs/retake/run-uuid-123/1",
            commit_id="1" * 40,
            cwd=str(repo),
            created_at="2026-01-01T12:00:05Z",
        )
        linked = store.link_run_snapshots()
        assert linked >= 1
        snapshots = store.list_snapshots("imported-claude-session")
        assert len(snapshots) == 1
        assert snapshots[0]["commit_id"] == "1" * 40


def test_run_command_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    session_id, code = run_with_snapshots(["nonexistent_executable_999"], cwd=repo)
    assert code == 127
    stderr = capsys.readouterr().err
    assert "command not found" in stderr


def test_uninstall_hook_prunes_empty_hooks(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    install_hook(settings)
    assert "hooks" in json.loads(settings.read_text(encoding="utf-8"))

    uninstall_hook(settings)
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert "hooks" not in data


def test_snapshot_quietly_skips_non_git_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    assert record_snapshot(session_id="outside", cwd=tmp_path) is None


def test_record_always_succeeds_and_logs_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home = tmp_path / "retake-home"
    monkeypatch.setenv("RETAKE_HOME", str(home))
    result = runner.invoke(app, ["snap", "record"], input="{not json")
    assert result.exit_code == 0
    assert "JSONDecodeError" in (home / "snap.log").read_text(encoding="utf-8")


def test_cli_snap_record_synthetic_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    (repo / "tracked.txt").write_text("synthetic change\n", encoding="utf-8")

    payload = json.dumps(
        {
            "session_id": "synthetic-cli-sess",
            "cwd": str(repo),
            "tool_use_id": "toolu_synth999",
            "tool_name": "Edit",
            "hook_event_name": "PostToolUse",
            "transcript_path": str(repo / "transcript.jsonl"),
        }
    )
    result = runner.invoke(app, ["snap", "record"], input=payload)
    assert result.exit_code == 0

    with Store() as store:
        snaps = store.list_snapshots("synthetic-cli-sess")
        assert len(snaps) == 1
        assert snaps[0]["tool_use_id"] == "toolu_synth999"
    assert git(repo, "rev-parse", "--verify", "refs/retake/synthetic-cli-sess/1") != ""


def test_record_snapshot_deduplicates_unchanged_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)

    (repo / "tracked.txt").write_text("change 1\n", encoding="utf-8")
    snap1 = record_snapshot(session_id="dedupe-sess", cwd=repo)
    assert snap1 is not None
    assert snap1.seq == 1

    snap2 = record_snapshot(session_id="dedupe-sess", cwd=repo)
    assert snap2 is None

    with Store() as store:
        snaps = store.list_snapshots("dedupe-sess")
        assert len(snaps) == 1

    (repo / "tracked.txt").write_text("change 2\n", encoding="utf-8")
    snap3 = record_snapshot(session_id="dedupe-sess", cwd=repo)
    assert snap3 is not None
    assert snap3.seq == 2


def test_run_records_argv_snapshots_changes_and_propagates_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home = tmp_path / "retake-home"
    monkeypatch.setenv("RETAKE_HOME", str(home))
    repo = make_repo(tmp_path)
    script = (
        "from pathlib import Path; import time; "
        "Path('generated.txt').write_text('one'); time.sleep(.15); "
        "Path('generated.txt').write_text('two'); time.sleep(.15); "
        "raise SystemExit(7)"
    )
    argv = [sys.executable, "-c", script]
    session_id, code = run_with_snapshots(
        argv,
        cwd=repo,
        poll_interval=0.03,
        debounce=0.06,
    )
    assert code == 7

    with Store() as store:
        session = store.resolve_session(session_id)
        assert session["agent"] == "run"
        assert json.loads(session["argv"]) == argv
        snapshots = store.list_snapshots(session_id)
        assert len(snapshots) >= 2
    assert git(repo, "show", f"{snapshots[-1]['ref']}:generated.txt") == "two"


def test_log_marks_snapshot_in_the_following_step_interval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    session = Session(
        id="marker-session",
        agent="claude",
        cwd=str(tmp_path),
        started_at="2026-01-01T00:00:00Z",
        title="Synthetic marker",
        source_path="/synthetic/marker.jsonl",
        steps=[
            Step("2026-01-01T00:00:00Z", "user", "first", 1),
            Step("2026-01-01T00:00:10Z", "assistant", "second", 2),
        ],
    )
    with Store() as store:
        store.upsert_session(session)
        store.add_snapshot(
            session_id=session.id,
            seq=1,
            tool_use_id=None,
            ref="refs/retake/marker-session/1",
            commit_id="0" * 40,
            cwd=str(tmp_path),
            created_at="2026-01-01T00:00:05Z",
        )
    result = runner.invoke(app, ["log", "marker"])
    assert result.exit_code == 0, result.output
    assert "0●" in result.output
    assert "1●" not in result.output


def test_foreign_hook_containing_retake_survives_uninstall(tmp_path: Path) -> None:
    settings_file = tmp_path / "settings.json"
    foreign_hook = {"type": "command", "command": "/home/u/retake-proj/lint.sh"}
    initial = {
        "hooks": {
            "PostToolUse": [
                {"matcher": HOOK_MATCHER, "hooks": [foreign_hook]}
            ]
        }
    }
    settings_file.write_text(json.dumps(initial), encoding="utf-8")

    install_hook(settings_file)
    content_after_install = json.loads(settings_file.read_text(encoding="utf-8"))
    assert len(content_after_install["hooks"]["PostToolUse"][0]["hooks"]) == 2

    uninstall_hook(settings_file)
    content_after_uninstall = json.loads(settings_file.read_text(encoding="utf-8"))
    retained_hooks = content_after_uninstall["hooks"]["PostToolUse"][0]["hooks"]
    assert len(retained_hooks) == 1
    assert retained_hooks[0]["command"] == "/home/u/retake-proj/lint.sh"


def test_hook_command_quotes_executable_path_with_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_argv = "/Users/Jane Doe/.venv/bin/retake"
    monkeypatch.setattr("sys.argv", [fake_argv])
    monkeypatch.setattr("pathlib.Path.is_file", lambda self: True)
    cmd = get_hook_command()
    assert "'/Users/Jane Doe/.venv/bin/retake'" in cmd or '"/Users/Jane Doe/.venv/bin/retake"' in cmd


def test_store_linking_edge_cases_non_destructive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    sess1 = Session(
        id="claude-sess-a1",
        agent="claude",
        cwd=str(repo_a),
        started_at="2026-01-01T10:00:00Z",
        title="Session A1",
        source_path="/s1.jsonl",
        steps=[Step("2026-01-01T10:00:00Z", "user", "hi", 1), Step("2026-01-01T10:10:00Z", "assistant", "done", 2)],
    )

    sess2 = Session(
        id="claude-sess-a2",
        agent="claude",
        cwd=str(repo_a),
        started_at="2026-01-01T10:05:00Z",
        title="Session A2",
        source_path="/s2.jsonl",
        steps=[Step("2026-01-01T10:05:00Z", "user", "hi", 1), Step("2026-01-01T10:20:00Z", "assistant", "done", 2)],
    )

    sess3 = Session(
        id="claude-sess-b",
        agent="claude",
        cwd=str(repo_b),
        started_at="2026-01-01T10:00:00Z",
        title="Session B",
        source_path="/s3.jsonl",
        steps=[Step("2026-01-01T10:00:00Z", "user", "hi", 1)],
    )

    with Store() as store:
        store.upsert_session(sess1)
        store.upsert_session(sess2)
        store.upsert_session(sess3)

        store.create_run_session("run-100", str(repo_a), ["claude"], "2026-01-01T10:06:00Z")
        store.add_snapshot(
            session_id="run-100",
            seq=1,
            tool_use_id=None,
            ref="refs/retake/run-100/1",
            commit_id="a" * 40,
            cwd=str(repo_a),
            created_at="2026-01-01T10:08:00Z",
        )

        store.create_run_session("run-non-overlap", str(repo_a), ["claude"], "2026-01-01T15:00:00Z")
        store.add_snapshot(
            session_id="run-non-overlap",
            seq=1,
            tool_use_id=None,
            ref="refs/retake/run-non-overlap/1",
            commit_id="b" * 40,
            cwd=str(repo_a),
            created_at="2026-01-01T15:05:00Z",
        )

        store.link_run_snapshots()

        assert store.resolve_session("run-100")["id"] == "run-100"
        assert store.resolve_session("run-non-overlap")["id"] == "run-non-overlap"

        assert len(store.list_snapshots("claude-sess-b")) == 0
        assert len(store.list_snapshots("claude-sess-a1")) == 0

        snaps2 = store.list_snapshots("claude-sess-a2")
        assert len(snaps2) == 1
        assert snaps2[0]["commit_id"] == "a" * 40
        # Run sessions keep their own snapshots; the link is a separate row.
        assert len(store.list_snapshots("run-100")) == 1
        assert store.run_link_for("run-100") == "claude-sess-a2"
        assert store.run_link_for("run-non-overlap") is None


def _claude(id_: str, cwd: Path, start: str, end: str) -> Session:
    return Session(
        id=id_,
        agent="claude",
        cwd=str(cwd),
        started_at=start,
        title=id_,
        source_path=f"/synthetic/{id_}.jsonl",
        steps=[Step(start, "user", "hi", 1), Step(end, "assistant", "done", 2)],
    )


def _run(store: Store, run_id: str, cwd: Path, start: str, snaps: list[str]) -> None:
    store.create_run_session(run_id, str(cwd), ["claude"], start)
    for seq, created in enumerate(snaps, start=1):
        store.add_snapshot(
            session_id=run_id,
            seq=seq,
            tool_use_id=None,
            ref=f"refs/retake/{run_id}/{seq}",
            commit_id=f"{seq:040d}",
            cwd=str(cwd),
            created_at=created,
        )


@pytest.mark.parametrize(
    "snaps, expected",
    [
        ([], None),  # 0 snapshots: nothing to link
        (["2026-01-01T10:00:30Z"], "claude-x"),  # 1 snapshot, zero-width-ish window
        (["2026-01-01T10:00:30Z", "2026-01-01T10:04:00Z"], "claude-x"),  # 2 snapshots
    ],
)
def test_link_by_snapshot_count(
    tmp_path: Path, snaps: list[str], expected: str | None
) -> None:
    with Store(tmp_path / "db.sqlite") as store:
        store.upsert_session(
            _claude("claude-x", tmp_path, "2026-01-01T10:00:02Z", "2026-01-01T10:05:00Z")
        )
        _run(store, "run-1", tmp_path, "2026-01-01T10:00:00Z", snaps)
        assert store.link_run_snapshots() == len(snaps if expected else [])
        assert store.run_link_for("run-1") == expected
        assert len(store.list_snapshots("claude-x")) == (len(snaps) if expected else 0)


@pytest.mark.parametrize("order", [("claude-b", "claude-a"), ("claude-a", "claude-b")])
def test_link_tie_breaks_on_closest_start_then_id(
    tmp_path: Path, order: tuple[str, str]
) -> None:
    sessions = {
        # Equidistant from the run start (10:06): 60 s before and after.
        "claude-a": _claude("claude-a", tmp_path, "2026-01-01T10:05:00Z", "2026-01-01T10:20:00Z"),
        "claude-b": _claude("claude-b", tmp_path, "2026-01-01T10:07:00Z", "2026-01-01T10:20:00Z"),
        # Overlaps too, but starts much further away.
        "claude-far": _claude("claude-far", tmp_path, "2026-01-01T09:00:00Z", "2026-01-01T11:00:00Z"),
    }
    with Store(tmp_path / "db.sqlite") as store:
        for name in (*order, "claude-far"):
            store.upsert_session(sessions[name])
        # Single snapshot at the run start: overlap is zero for every candidate.
        _run(store, "run-tie", tmp_path, "2026-01-01T10:06:00Z", ["2026-01-01T10:06:00Z"])
        store.link_run_snapshots()
        assert store.run_link_for("run-tie") == "claude-a"


def test_link_rejects_other_cwd_and_far_times(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    with Store(tmp_path / "db.sqlite") as store:
        store.upsert_session(
            _claude("claude-other-cwd", other, "2026-01-01T10:00:00Z", "2026-01-01T10:30:00Z")
        )
        store.upsert_session(
            _claude("claude-earlier", tmp_path, "2026-01-01T08:00:00Z", "2026-01-01T09:00:00Z")
        )
        _run(store, "run-x", tmp_path, "2026-01-01T10:00:00Z", ["2026-01-01T10:01:00Z"])
        assert store.link_run_snapshots() == 0
        assert store.run_link_for("run-x") is None
        assert store.list_snapshots("claude-other-cwd") == []
        assert store.list_snapshots("claude-earlier") == []


def test_link_is_idempotent_and_recomputable(tmp_path: Path) -> None:
    with Store(tmp_path / "db.sqlite") as store:
        store.upsert_session(
            _claude("claude-late", tmp_path, "2026-01-01T10:02:00Z", "2026-01-01T10:30:00Z")
        )
        _run(store, "run-r", tmp_path, "2026-01-01T10:00:00Z", ["2026-01-01T10:05:00Z"])
        store.link_run_snapshots()
        assert store.run_link_for("run-r") == "claude-late"
        first = list(store.connection.execute("SELECT * FROM run_links"))
        store.link_run_snapshots()
        assert [tuple(r) for r in store.connection.execute("SELECT * FROM run_links")] == [
            tuple(r) for r in first
        ]
        # A better candidate imported later takes over on the next pass.
        store.upsert_session(
            _claude("claude-exact", tmp_path, "2026-01-01T10:00:01Z", "2026-01-01T10:30:00Z")
        )
        store.link_run_snapshots()
        assert store.run_link_for("run-r") == "claude-exact"
        assert store.list_snapshots("claude-late") == []
        assert len(store.list_snapshots("run-r")) == 1
        assert store.connection.execute("SELECT COUNT(*) FROM run_links").fetchone()[0] == 1


def test_import_cli_links_run_snapshots_once_after_all_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    with Store() as store:
        _run(store, "run-cli", tmp_path, "2026-01-01T10:06:00Z", ["2026-01-01T10:08:00Z"])
    sessions = {
        Path("/synthetic/far.jsonl"): _claude(
            "claude-far", tmp_path, "2026-01-01T09:00:00Z", "2026-01-01T11:00:00Z"
        ),
        Path("/synthetic/near.jsonl"): _claude(
            "claude-near", tmp_path, "2026-01-01T10:06:05Z", "2026-01-01T10:20:00Z"
        ),
    }
    monkeypatch.setattr(
        retake.cli, "discover_transcripts", lambda _agent: [("claude", p) for p in sessions]
    )
    monkeypatch.setattr(retake.cli, "parse_transcript", lambda _agent, p: sessions[p])
    result = runner.invoke(app, ["import"])
    assert result.exit_code == 0, result.output
    with Store() as store:
        assert store.run_link_for("run-cli") == "claude-near"
    # And `log` on the agent session shows the run's snapshot (read-only).
    with Store() as store:
        before = list(store.connection.execute("SELECT * FROM run_links"))
    result = runner.invoke(app, ["snaps", "claude-near"])
    assert result.exit_code == 0, result.output
    assert "refs/retake/run-cli/1" in result.output
    with Store() as store:
        assert [tuple(r) for r in store.connection.execute("SELECT * FROM run_links")] == [
            tuple(r) for r in before
        ]


def test_tool_use_id_exact_matching_in_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    session = Session(
        id="toolid-session",
        agent="claude",
        cwd=str(tmp_path),
        started_at="2026-01-01T00:00:00Z",
        title="Tool ID match",
        source_path="/synthetic/toolid.jsonl",
        steps=[
            Step("2026-01-01T00:00:00Z", "user", "first", 1),
            Step("2026-01-01T00:00:10Z", "tool_call", "edit file", 2, tool_name="Edit", tool_use_id="toolu_abc123"),
        ],
    )
    with Store() as store:
        store.upsert_session(session)
        store.add_snapshot(
            session_id=session.id,
            seq=1,
            tool_use_id="toolu_abc123",
            ref="refs/retake/toolid-session/1",
            commit_id="c" * 40,
            cwd=str(tmp_path),
            created_at="2026-01-01T00:00:05Z",
        )
    result = runner.invoke(app, ["log", "toolid"])
    assert result.exit_code == 0, result.output
    assert "1●" in result.output


def test_multiprocessing_snap_record_concurrency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)

    processes = []
    for i in range(3):
        (repo / f"file_{i}.txt").write_text(f"proc-{i}\n", encoding="utf-8")
        p = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from retake.snapshot import record_snapshot; "
                f"record_snapshot(session_id='mp-sess', cwd={str(repo)!r}, deduplicate=False)",
            ]
        )
        processes.append(p)

    for p in processes:
        p.wait()

    with Store() as store:
        snapshots = store.list_snapshots("mp-sess")
        assert len(snapshots) == 3
        seqs = {s["seq"] for s in snapshots}
        assert seqs == {1, 2, 3}
        refs = {s["ref"] for s in snapshots}
        assert len(refs) == 3


def test_cli_run_command_invokes_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    monkeypatch.chdir(repo)
    out_file = repo / "out.txt"
    res = runner.invoke(
        app,
        [
            "run",
            "--",
            sys.executable,
            "-c",
            f"import pathlib; pathlib.Path({repr(str(out_file))}).write_text('run ok')",
        ],
    )
    assert res.exit_code == 0
    assert out_file.read_text(encoding="utf-8") == "run ok"


def test_runner_signals_forwarding_and_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    monkeypatch.chdir(repo)
    marker = tmp_path / "term_marker.txt"

    script = (
        f"import signal, sys, time, pathlib; "
        f"marker = pathlib.Path({repr(str(marker))}); "
        f"signal.signal(signal.SIGTERM, lambda s, f: (marker.write_text('got_sigterm'), sys.exit(143))); "
        f"marker.write_text('started'); "
        f"time.sleep(10)"
    )

    import subprocess
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "retake",
            "run",
            "--",
            sys.executable,
            "-c",
            script,
        ],
        cwd=str(repo),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    for _ in range(30):
        if marker.exists() and marker.read_text(encoding="utf-8") == "started":
            break
        time.sleep(0.1)

    assert marker.exists() and marker.read_text(encoding="utf-8") == "started"
    p.terminate()
    stdout, stderr = p.communicate(timeout=5)
    assert marker.read_text(encoding="utf-8") == "got_sigterm"
    assert p.returncode == 143


def test_runner_child_killed_by_signal_returns_128_plus_n(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    session_id, code = run_with_snapshots(
        [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
        cwd=repo,
    )
    assert code == 137


def test_terminal_sigint_reaches_child_exactly_once(tmp_path: Path) -> None:
    """Ctrl-C signals the whole foreground process group; the child must get
    exactly one SIGINT (no extra forwarded copy) and `retake run` must survive
    to report the child's exit status."""
    repo = make_repo(tmp_path)
    marker = tmp_path / "sigint_count.txt"
    script = (
        "import signal, time, pathlib\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        "count = 0\n"
        "def h(s, f):\n"
        "    global count; count += 1\n"
        "signal.signal(signal.SIGINT, h)\n"
        "m.write_text('ready')\n"
        "deadline = time.time() + 1.0\n"
        "while time.time() < deadline: time.sleep(0.02)\n"
        "m.write_text(str(count))\n"
        "raise SystemExit(5)\n"
    )
    # Own session/process group for the wrapper, mimicking a terminal job.
    p = subprocess.Popen(
        [sys.executable, "-m", "retake", "run", "--", sys.executable, "-c", script],
        cwd=str(repo),
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(100):
            if marker.exists() and marker.read_text(encoding="utf-8") == "ready":
                break
            time.sleep(0.05)
        assert marker.read_text(encoding="utf-8") == "ready"
        os.killpg(p.pid, signal.SIGINT)
        p.communicate(timeout=15)
    finally:
        if p.poll() is None:
            p.kill()
    assert marker.read_text(encoding="utf-8") == "1"
    assert p.returncode == 5


def test_hook_command_survives_shell_with_spaces_in_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Claude runs hook commands through a shell: the quoted path must run."""
    bindir = tmp_path / "Jane Doe" / ".venv" / "bin"
    bindir.mkdir(parents=True)
    fake = bindir / "retake"
    out = tmp_path / "argv.txt"
    fake.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {shlex.quote(str(out))}\n')
    fake.chmod(0o755)
    monkeypatch.setattr(sys, "argv", [str(fake)])
    cmd = get_hook_command()
    assert cmd == f"{shlex.quote(str(fake))} snap record {HOOK_MARKER}"
    subprocess.run(["/bin/sh", "-c", cmd], check=True, input="", text=True)
    # Marker comment is inert: the program sees exactly `snap record`.
    assert out.read_text().splitlines() == ["snap", "record"]


def test_hook_command_falls_back_to_python_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "pytest-not-retake")])
    monkeypatch.setattr("shutil.which", lambda _name: None)
    cmd = get_hook_command()
    assert cmd == f"{shlex.quote(sys.executable)} -m retake snap record {HOOK_MARKER}"


@pytest.mark.parametrize(
    "command, ours",
    [
        ("/opt/other/retake snap record", False),  # same name, not installed by us
        ("/home/u/retake-proj/lint.sh", False),
        ("python -m retake snap record --verbose", False),
        ("retake snap record", True),  # legacy bare command we used to install
        ("'/old venv/bin/retake' snap record " + HOOK_MARKER, True),  # moved venv
    ],
)
def test_is_ours_matches_only_installed_forms(
    tmp_path: Path, command: str, ours: bool
) -> None:
    settings_file = tmp_path / "settings.json"
    entry = {"type": "command", "command": command}
    settings_file.write_text(
        json.dumps({"hooks": {"PostToolUse": [{"matcher": "Bash", "hooks": [entry]}]}}),
        encoding="utf-8",
    )
    changed, _ = uninstall_hook(settings_file)
    assert changed is ours
    remaining = json.loads(settings_file.read_text(encoding="utf-8"))
    present = entry in remaining.get("hooks", {}).get("PostToolUse", [{}])[0].get("hooks", [])
    assert present is (not ours)


def _slow_git_path(tmp_path: Path, seconds: int) -> str:
    """PATH with a `git` that hangs on `add -A` and otherwise runs real git."""
    real_git = shutil.which("git")
    assert real_git
    bindir = tmp_path / "slowgit"
    bindir.mkdir()
    (bindir / "git").write_text(
        "#!/bin/sh\n"
        f'case " $* " in *" add -A "*) exec sleep {seconds};; esac\n'
        f'exec {shlex.quote(real_git)} "$@"\n'
    )
    (bindir / "git").chmod(0o755)
    return f"{bindir}{os.pathsep}{os.environ['PATH']}"


def test_hook_path_gives_up_after_hook_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home = tmp_path / "retake-home"
    monkeypatch.setenv("RETAKE_HOME", str(home))
    repo = make_repo(tmp_path)
    monkeypatch.setenv("PATH", _slow_git_path(tmp_path, 20))
    payload = json.dumps({"session_id": "slow", "cwd": str(repo), "tool_use_id": "t1"})
    started = time.monotonic()
    result = runner.invoke(app, ["snap", "record"], input=payload)
    elapsed = time.monotonic() - started
    assert result.exit_code == 0
    assert elapsed < HOOK_TIMEOUT + 3, elapsed
    assert "TimeoutExpired" in (home / "snap.log").read_text(encoding="utf-8")
    assert git(repo, "for-each-ref", "refs/retake") == ""


def test_run_uses_long_git_timeout_and_warns_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "retake-home"
    monkeypatch.setenv("RETAKE_HOME", str(home))
    repo = make_repo(tmp_path)

    seen: list[float] = []
    real_record = retake.runner.record_snapshot

    def spy(**kwargs):
        seen.append(kwargs["timeout"])
        return real_record(**kwargs)

    monkeypatch.setattr(retake.runner, "record_snapshot", spy)
    run_with_snapshots(["true"], cwd=repo)
    assert seen and all(t == RUN_TIMEOUT for t in seen)

    # With git hanging past the run timeout, `run` still finishes, warns on
    # stderr, and logs to snap.log (shrunk timeout to keep the test fast).
    monkeypatch.setenv("PATH", _slow_git_path(tmp_path, 20))
    _sid, code = run_with_snapshots(["true"], cwd=repo, git_timeout=0.5)
    assert code == 0
    assert "baseline snapshot failed" in capsys.readouterr().err
    assert "TimeoutExpired" in (home / "snap.log").read_text(encoding="utf-8")


def test_hook_dedupes_unchanged_tree_through_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    repo = make_repo(tmp_path)
    (repo / "tracked.txt").write_text("edited\n", encoding="utf-8")

    def fire(tool_use_id: str) -> None:
        payload = {
            "session_id": "dedupe-cli",
            "cwd": str(repo),
            "tool_use_id": tool_use_id,
            "tool_name": "Bash",
            "hook_event_name": "PostToolUse",
            "transcript_path": str(tmp_path / "t.jsonl"),
        }
        assert runner.invoke(app, ["snap", "record"], input=json.dumps(payload)).exit_code == 0

    fire("toolu_edit")
    fire("toolu_ls")  # read-only tool call: same tree, no new ref
    refs = git(repo, "for-each-ref", "--format=%(refname)", "refs/retake").splitlines()
    assert refs == ["refs/retake/dedupe-cli/1"]
    with Store() as store:
        assert [r["tool_use_id"] for r in store.list_snapshots("dedupe-cli")] == ["toolu_edit"]


# ---------------------------------------------------------------- stdin guard


def test_read_stdin_reads_pipe_to_eof(monkeypatch: pytest.MonkeyPatch) -> None:
    from retake import cli

    read_fd, write_fd = os.pipe()
    os.write(write_fd, b'{"a": 1}')
    os.close(write_fd)
    with os.fdopen(read_fd, "r") as stream:
        monkeypatch.setattr(cli.sys, "stdin", stream)
        assert cli._read_stdin(1.0) == '{"a": 1}'


def test_read_stdin_times_out_on_open_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    from retake import cli

    read_fd, write_fd = os.pipe()
    os.write(write_fd, b'{"partial":')
    try:
        with os.fdopen(read_fd, "r") as stream:
            monkeypatch.setattr(cli.sys, "stdin", stream)
            started = time.monotonic()
            with pytest.raises(TimeoutError):
                cli._read_stdin(0.3)
            assert time.monotonic() - started < 2.0
    finally:
        os.close(write_fd)


def test_snap_record_never_hangs_on_unclosed_stdin(tmp_path: Path) -> None:
    exe = Path(sys.executable).with_name("retake")
    env = {**os.environ, "RETAKE_HOME": str(tmp_path / "home")}
    proc = subprocess.Popen([str(exe), "snap", "record"], stdin=subprocess.PIPE, env=env)
    try:
        proc.stdin.write(b'{"session_id": "x"')  # never closed
        proc.stdin.flush()
        assert proc.wait(timeout=15) == 0  # hook errors never block the agent
    finally:
        proc.kill()
        proc.stdin.close()


def test_time_column_is_local(monkeypatch: pytest.MonkeyPatch) -> None:
    from retake import cli

    if not hasattr(time, "tzset"):
        pytest.skip("tzset unavailable")
    monkeypatch.setenv("TZ", "Asia/Taipei")
    time.tzset()
    try:
        assert cli._time("2026-01-02T00:00:05Z") == "08:00:05"
        assert cli._time("2026-01-02T00:00:05+00:00") == "08:00:05"
        assert cli._time("") == "-"
    finally:
        monkeypatch.undo()
        time.tzset()


def test_read_stdin_keeps_multibyte_split_across_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    from retake import cli

    payload = ("x" * 65535 + "é—✓").encode("utf-8")  # 'é' straddles the 64 KiB read
    read_fd, write_fd = os.pipe()
    reads = [payload[:65536], payload[65536:], b""]
    real_read = os.read

    def fake_read(fd: int, n: int) -> bytes:
        return reads.pop(0) if fd == read_fd else real_read(fd, n)

    monkeypatch.setattr(cli.select, "select", lambda r, w, x, t: (r, [], []))
    try:
        with os.fdopen(read_fd, "r") as stream:
            monkeypatch.setattr(cli.sys, "stdin", stream)
            monkeypatch.setattr(cli.os, "read", fake_read)
            text = cli._read_stdin(1.0)
            monkeypatch.undo()
        assert text == payload.decode("utf-8")
        assert reads == []
    finally:
        os.close(write_fd)
