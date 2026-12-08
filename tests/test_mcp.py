from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from retake import mcp_server as tools
from test_fork import (
    _rec,
    claude_records,
    git,
    hook_snapshots,
    import_claude,
    make_repo,
    write_jsonl,
)


def _session(tmp_path: Path, *, snapshots: bool = True) -> tuple[Path, str]:
    repo = make_repo(tmp_path)
    sid = import_claude(tmp_path, repo)
    if snapshots:
        hook_snapshots(repo)
    return repo, sid


# ---------------------------------------------------------------- tool functions


def test_import_single_path_and_list(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    source = write_jsonl(tmp_path / "t" / "s.jsonl", claude_records(repo))
    assert tools.import_sessions("claude", str(source)) == {"imported": 1, "skipped": 0, "failed": []}
    listed = tools.list_sessions(cwd=str(repo))["sessions"]
    assert len(listed) == 1
    assert listed[0]["agent"] == "claude" and listed[0]["steps"] == 9
    assert listed[0]["session"].startswith(listed[0]["short"])


def test_import_rejects_path_without_agent_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(tools.RetakeToolError, match="agent="):
        tools.import_sessions("all", str(tmp_path / "x.jsonl"))
    with pytest.raises(tools.RetakeToolError, match="not a file"):
        tools.import_sessions("claude", str(tmp_path / "missing.jsonl"))


def test_import_scan_reports_bad_transcripts_without_stopping(tmp_path: Path) -> None:
    home = Path.home()  # fake HOME from conftest
    repo = make_repo(tmp_path)
    write_jsonl(home / ".claude" / "projects" / "p" / "good.jsonl", claude_records(repo))
    bad = home / ".claude" / "projects" / "p" / "bad.jsonl"
    bad.write_bytes(b"\xff\xfe not json\n")
    result = tools.import_sessions()
    assert result["imported"] == 1
    assert result["skipped"] + len(result["failed"]) == 1


def test_timeline_flags_snapshots_errors_and_pages(tmp_path: Path) -> None:
    _, sid = _session(tmp_path)
    page = tools.timeline(sid, start=0, limit=4)
    assert page["total_steps"] == 9
    assert [s["step"] for s in page["steps"]] == [0, 1, 2, 3]
    assert page["next_start"] == 4
    assert any(s["snapshot"] for s in tools.timeline(sid)["steps"])
    last = tools.timeline(sid, start=8, limit=4)
    assert [s["step"] for s in last["steps"]] == [8] and last["next_start"] is None


def test_timeline_clips_summaries_and_marks_errors(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    records = claude_records(repo)
    records[3] = _rec("user", "r1", "a1", 3, [{
        "type": "tool_result", "tool_use_id": "t1", "is_error": True,
        "content": "Traceback (most recent call last):\n" + "x" * 5000,
    }], repo)
    sid = import_claude(tmp_path, repo, records)
    step = tools.timeline(sid)["steps"][3]
    assert step["error"] is True
    assert len(step["summary"]) <= tools.TIMELINE_SUMMARY_LIMIT
    assert len(tools.show_step(sid, 3)["summary"]) > tools.TIMELINE_SUMMARY_LIMIT


def test_unknown_session_and_step_are_tool_errors(tmp_path: Path) -> None:
    _, sid = _session(tmp_path, snapshots=False)
    with pytest.raises(tools.RetakeToolError):
        tools.timeline("does-not-exist")
    with pytest.raises(tools.RetakeToolError, match="step not found"):
        tools.show_step(sid, 99)


def test_snapshots_and_diff(tmp_path: Path) -> None:
    _, sid = _session(tmp_path)
    snaps = tools.snapshots(sid)["snapshots"]
    assert [s["seq"] for s in snaps] == [1, 2, 3]
    result = tools.diff(sid, 2, 4)
    assert "greeting.txt" in result["diff"] and result["same_state"] is False
    assert result["truncated"] is False


def test_explain_heuristic_is_default_and_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import retake.explain as explain

    def no_network(*_a, **_k):
        raise AssertionError("heuristic explain must not touch the network")

    monkeypatch.setattr(explain, "http_post_json", no_network)
    _, sid = _session(tmp_path, snapshots=False)
    result = tools.explain(sid)
    assert result["source"] == "heuristic"
    assert "next" in result


def test_explain_model_refuses_remote_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETAKE_OLLAMA_URL", "http://198.51.100.7:11434")
    _, sid = _session(tmp_path, snapshots=False)
    with pytest.raises(tools.RetakeToolError):
        tools.explain(sid, use_local_model=True)


def test_fork_creates_worktree_and_leaves_checkout(tmp_path: Path) -> None:
    repo, sid = _session(tmp_path)
    before = (repo / "greeting.txt").read_text()
    result = tools.fork(sid, 3, str(tmp_path / "wt"))
    assert Path(result["worktree"]) == tmp_path / "wt"
    assert (tmp_path / "wt" / "greeting.txt").read_text() == "HELLO\n"
    assert (repo / "greeting.txt").read_text() == before
    assert result["base"]["source"] == "snapshot"
    assert result["transcript"] is None and result["resume_command"] is None
    assert result["cleanup"].startswith("git worktree remove")
    assert str(tmp_path / "wt") in git(repo, "worktree", "list")


def test_fork_without_base_is_tool_error(tmp_path: Path) -> None:
    _, sid = _session(tmp_path, snapshots=False)
    with pytest.raises(tools.RetakeToolError, match="retake snap install"):
        tools.fork(sid, 1, str(tmp_path / "wt"))
    assert not (tmp_path / "wt").exists()


# ---------------------------------------------------------------- MCP protocol


def _call(server, name: str, args: dict):
    import anyio
    from mcp.client.client import Client

    async def go():
        async with Client(server) as client:
            listed = await client.list_tools()
            result = await client.call_tool(name, args)
            return listed, result

    return anyio.run(go)


def _payload(result) -> dict:
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


def test_server_lists_tools_with_annotations(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    _, sid = _session(tmp_path)
    listed, result = _call(tools.build_server(), "retake_timeline", {"session": sid, "limit": 2})
    names = {tool.name for tool in listed.tools}
    assert names == {
        "retake_import", "retake_list_sessions", "retake_timeline", "retake_show_step",
        "retake_snapshots", "retake_diff", "retake_explain", "retake_fork",
    }
    by_name = {tool.name: tool for tool in listed.tools}
    assert by_name["retake_timeline"].annotations.read_only_hint is True
    assert by_name["retake_fork"].annotations.read_only_hint is False
    assert by_name["retake_fork"].annotations.destructive_hint is False
    assert not result.is_error
    assert [s["step"] for s in _payload(result)["steps"]] == [0, 1]


def test_server_reports_tool_errors(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    _, result = _call(tools.build_server(), "retake_show_step", {"session": "nope", "step": 0})
    assert result.is_error
    assert "nope" in result.content[0].text  # Retake's guidance reaches the agent


def test_retake_mcp_stdio_handshake(tmp_path: Path) -> None:
    """End to end: the installed `retake mcp` answers initialize over stdio."""
    pytest.importorskip("mcp")
    import shutil
    import sys

    exe = Path(sys.executable).with_name("retake")
    if not exe.exists():
        exe = Path(shutil.which("retake") or "retake")
    init = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "retake-test", "version": "0"},
        },
    }
    proc = subprocess.run(
        [str(exe), "mcp"], input=json.dumps(init) + "\n", capture_output=True,
        text=True, timeout=30,
    )
    first = json.loads(proc.stdout.splitlines()[0])
    assert first["id"] == 1
    assert first["result"]["serverInfo"]["name"] == "retake"
