import hashlib
import json
from pathlib import Path

from retake.parsers import discover_transcripts, files_touched, parse_claude, parse_codex
from retake.store import Store

FIXTURES = Path(__file__).parent / "fixtures"


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def test_parse_claude_transcript() -> None:
    session = parse_claude(FIXTURES / "claude" / "session.jsonl")
    assert session is not None
    assert session.id == "claude-test-session"
    assert session.agent == "claude"
    assert session.cwd == "/work/demo"
    assert session.started_at == "2026-01-02T03:04:05Z"
    assert session.title == "Please fix the greeting."
    assert [step.kind for step in session.steps] == [
        "user", "assistant", "tool_call", "tool_result", "tool_call",
        "tool_result", "assistant",
    ]
    assert session.steps[2].tool_name == "Edit"
    assert session.steps[2].files_touched == ["src/greeting.py"]
    assert session.steps[4].tool_name == "Bash"
    assert session.steps[4].files_touched == ["result.txt"]
    assert session.steps[5].tool_name == "Bash"
    assert session.steps[2].raw_line_no == 4


def test_parse_codex_transcript_without_duplicate_event_messages() -> None:
    session = parse_codex(FIXTURES / "codex" / "rollout-test.jsonl")
    assert session is not None
    qualifier = hashlib.sha256(
        (FIXTURES / "codex" / "rollout-test.jsonl").resolve().as_posix().encode()
    ).hexdigest()[:8]
    assert session.id == f"codex-test-session@{qualifier}"
    assert session.agent == "codex"
    assert session.cwd == "/work/widget"
    assert session.title == "Add a widget test."
    assert [step.kind for step in session.steps] == [
        "user", "tool_call", "tool_result", "tool_call", "tool_result", "assistant",
    ]
    assert session.steps[1].tool_name == "exec_command"
    assert session.steps[1].files_touched == []
    assert session.steps[3].tool_name == "apply_patch"
    assert session.steps[3].files_touched == ["tests/test_widget.py"]


def test_current_codex_exec_wrapper_extracts_patch_and_command_writes(tmp_path: Path) -> None:
    script = (
        'text(await tools.apply_patch("*** Begin Patch\\n*** Update File: src/a.py'
        '\\n*** Add File: src/b.py\\n*** End Patch")); '
        'text(await tools.exec_command({"cmd":"cat src/a.py > build/out.txt && pytest tests/test_a.py"}))'
    )
    path = _write_jsonl(tmp_path / "rollout-live-shape.jsonl", [
        {"type": "session_meta", "payload": {"id": "shared", "cwd": str(tmp_path)}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix it"}]}},
        {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "1", "input": script}},
    ])
    session = parse_codex(path)
    assert session is not None
    assert session.steps[1].files_touched == ["build/out.txt", "src/a.py", "src/b.py"]


def test_codex_rollouts_with_shared_thread_id_remain_separate(tmp_path: Path) -> None:
    records = [
        {"type": "session_meta", "payload": {"id": "same-thread", "cwd": str(tmp_path)}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Prompt"}]}},
    ]
    first_records = [dict(record, ordinal=index) for index, record in enumerate(records, 1)]
    second_records = [dict(record, ordinal=78_510 + index) for index, record in enumerate(records)]
    first_path = _write_jsonl(tmp_path / "rollout-first.jsonl", first_records)
    second_path = _write_jsonl(tmp_path / "rollout-second.jsonl", second_records)
    first = parse_codex(first_path)
    second = parse_codex(second_path)
    assert first is not None and second is not None
    first_hash = hashlib.sha256(first_path.resolve().as_posix().encode()).hexdigest()[:8]
    second_hash = hashlib.sha256(second_path.resolve().as_posix().encode()).hexdigest()[:8]
    assert first.id == f"same-thread@{first_hash}"
    assert second.id == f"same-thread@{second_hash}"
    with Store(tmp_path / "retake.db") as store:
        store.upsert_session(first)
        store.upsert_session(second)
        assert {row["id"] for row in store.list_sessions()} == {first.id, second.id}


def test_files_touched_reports_writes_not_reads() -> None:
    assert files_touched("exec_command", {"cmd": "cat x.py; ls src; pytest tests/x.py; grep x src/a.py; cd /tmp; git diff origin/main"}) == []
    assert files_touched(
        "exec_command",
        {"cmd": "cat in.txt > out.txt; echo x >> log.txt; cp source.py copy.py; mv old new; rm gone; touch made; sed -i s/a/b/ edited.py; echo nope 2>/dev/null"},
    ) == ["copy.py", "edited.py", "gone", "log.txt", "made", "new", "out.txt"]


def test_explicit_write_tools_and_bounded_structures() -> None:
    assert files_touched("MultiEdit", {"edits": [{"file_path": "a.py"}, {"file_path": "src/b.py"}]}) == ["a.py", "src/b.py"]
    assert files_touched("NotebookEdit", {"notebook_path": "book.ipynb"}) == ["book.ipynb"]
    assert files_touched("mcp__fs__write_file", {"path": "mcp.txt"}) == ["mcp.txt"]
    assert files_touched("write_file", {"path": "mcp.txt"}) == ["mcp.txt"]
    assert files_touched("TodoWrite", {"file_path": "not-a-write.txt"}) == []
    nested: object = {"file_path": "too-deep.py"}
    for _ in range(100):
        nested = {"child": nested}
    assert files_touched("Edit", nested) == []


def test_file_extraction_handles_patch() -> None:
    assert files_touched(
        "apply_patch",
        "*** Update File: old.py\n*** Delete File: gone.txt\n*** Add File: src/new.py",
    ) == ["gone.txt", "old.py", "src/new.py"]


def test_meta_and_harness_messages_are_not_user_steps(tmp_path: Path) -> None:
    claude = _write_jsonl(tmp_path / "claude.jsonl", [
        {"type": "user", "sessionId": "c", "isMeta": True, "message": {"content": "compact summary"}},
        {"type": "user", "sessionId": "c", "message": {"content": "<local-command-caveat>hidden</local-command-caveat>"}},
        {"type": "user", "sessionId": "c", "message": {"content": "<command-name>/clear</command-name>"}},
        {"type": "user", "sessionId": "c", "message": {"content": "Real Claude prompt"}},
    ])
    codex = _write_jsonl(tmp_path / "rollout-meta.jsonl", [
        {"type": "session_meta", "payload": {"id": "x"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>hidden</environment_context>"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Real Codex prompt"}]}},
    ])
    claude_session = parse_claude(claude)
    codex_session = parse_codex(codex)
    assert claude_session is not None and claude_session.title == "Real Claude prompt"
    assert codex_session is not None and codex_session.title == "Real Codex prompt"
    assert [step.kind for step in claude_session.steps] == [
        "context", "context", "context", "user"
    ]
    assert [step.kind for step in codex_session.steps] == ["context", "user"]


def test_summaries_are_capped_images_are_placeholders_and_raw_line_is_kept(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "large.jsonl", [
        {"type": "user", "sessionId": "large", "timestamp": 123, "message": {"content": "Prompt"}},
        {"type": "assistant", "sessionId": "large", "message": {"content": [{"type": "tool_use", "id": "1", "name": "Write", "input": {"file_path": "x", "data": "a" * 5000}}]}},
        {"type": "user", "sessionId": "large", "message": {"content": [{"type": "tool_result", "tool_use_id": "1", "content": [{"type": "image", "source": {"data": "b" * 5000}}]}]}},
    ])
    session = parse_claude(path)
    assert session is not None
    assert session.started_at is None
    assert len(session.steps[1].summary) == 2000
    assert session.steps[1].raw_line_no == 2
    assert session.steps[2].summary == "[image]"


def test_empty_sessions_and_empty_codex_stem_are_handled(tmp_path: Path) -> None:
    assert parse_claude(_write_jsonl(tmp_path / "empty.jsonl", [{"type": "progress"}])) is None
    codex = parse_codex(_write_jsonl(tmp_path / "rollout-.jsonl", [
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Prompt"}]}},
    ]))
    assert codex is not None and codex.id == "rollout-.jsonl"


def test_discover_transcripts_real_layout_excludes_sidecars(tmp_path: Path) -> None:
    claude = _write_jsonl(tmp_path / ".claude/projects/project/session.jsonl", [])
    _write_jsonl(tmp_path / ".claude/projects/project/session/subagents/agent.jsonl", [])
    codex = _write_jsonl(tmp_path / ".codex/sessions/2026/12/07/rollout-main.jsonl", [])
    _write_jsonl(tmp_path / ".codex/sessions/2026/12/07/subagents/rollout-side.jsonl", [])
    assert list(discover_transcripts("all", home=tmp_path)) == [("claude", claude), ("codex", codex)]
