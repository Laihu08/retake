"""Synthetic regressions matching current Claude/Codex transcript shapes."""

import hashlib
import json
from pathlib import Path

import pytest

from retake.parsers import files_touched, parse_claude, parse_codex
from retake.store import Store


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def _codex_records(thread: str, prompt: str = "Synthetic request") -> list[dict]:
    return [
        {"type": "session_meta", "payload": {"id": thread}},
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            },
        },
    ]


def test_exec_wrapper_js_object_shapes_and_string_quotes() -> None:
    script = (
        'tools.exec_command({cmd:"mv old.py new.py > /dev/null", workdir:"/tmp"});'
        "tools.exec_command({'command':'cp a.py b.py 2> build.log'});"
        "tools.exec_command({command:`touch tick.txt`})"
    )
    assert files_touched("exec", script) == [
        "/tmp/new.py", "b.py", "build.log", "tick.txt"
    ]


@pytest.mark.parametrize("declaration", ["const", "let", "var"])
def test_exec_wrapper_resolves_patch_identifier(declaration: str) -> None:
    patch = "*** Begin Patch\\n*** Update File: src/live.py\\n*** End Patch"
    script = f'{declaration} patch = `{patch}`; tools.apply_patch(patch)'
    assert files_touched("exec", script) == ["src/live.py"]


def test_unresolved_patch_identifier_is_safe_and_visible(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "rollout-unresolved.jsonl",
        _codex_records("thread") + [{
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call",
                "name": "exec",
                "call_id": "call",
                "input": "x" * 2_100 + "; tools.apply_patch(missingPatch)",
            },
        }],
    )
    session = parse_codex(path)
    assert session is not None
    step = session.steps[-1]
    assert step.files_touched == []
    assert step.summary.startswith("[unresolved patch variable]")
    assert len(step.summary) == 2_000


def test_claude_compaction_harness_and_bash_input_shapes(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "claude.jsonl", [
        {
            "type": "user",
            "sessionId": "claude",
            "isCompactSummary": True,
            "message": {"content": "Synthetic continuation summary"},
        },
        {
            "type": "user",
            "sessionId": "claude",
            "isMeta": True,
            "message": {"content": "Synthetic metadata"},
        },
        {
            "type": "user",
            "sessionId": "claude",
            "message": {"content": "<task-notification>done</task-notification>"},
        },
        {
            "type": "user",
            "sessionId": "claude",
            "message": {"content": "<bash-stdout>output</bash-stdout>"},
        },
        {
            "type": "user",
            "sessionId": "claude",
            "message": {"content": "<bash-stderr>error</bash-stderr>"},
        },
        {
            "type": "user",
            "sessionId": "claude",
            "message": {"content": "<bash-input>git status</bash-input>"},
        },
        {
            "type": "user",
            "sessionId": "claude",
            "message": {"content": "Synthetic Claude request"},
        },
    ])
    session = parse_claude(path)
    assert session is not None
    assert session.title == "<bash-input>git status</bash-input>"
    assert [step.kind for step in session.steps] == [
        "context", "context", "context", "context", "context", "user", "user"
    ]


def test_codex_injected_blocks_are_context_and_mixed_content_keeps_prompt(
    tmp_path: Path,
) -> None:
    tags = [
        "<recommended_plugins>synthetic</recommended_plugins>",
        "<environment_context>synthetic</environment_context>",
        "<external_codex_apps_open_page>synthetic</external_codex_apps_open_page>",
        "<send_user_message_reply>synthetic</send_user_message_reply>",
        "<user_instructions>synthetic</user_instructions>",
        "# AGENTS.md instructions for /synthetic",
    ]
    records = [{"type": "session_meta", "payload": {"id": "thread"}}]
    records.extend({
        "type": "response_item",
        "payload": {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": tag}],
        },
    } for tag in tags)
    records.append({
        "type": "response_item",
        "payload": {
            "type": "message", "role": "user",
            "content": [
                {"type": "input_text", "text": "<environment_context>x</environment_context>"},
                {"type": "input_text", "text": "Synthetic mixed request"},
            ],
        },
    })
    session = parse_codex(_write_jsonl(tmp_path / "rollout-context.jsonl", records))
    assert session is not None
    assert session.title == "Synthetic mixed request"
    assert [step.kind for step in session.steps] == ["context"] * (len(tags) + 1) + ["user"]


def test_shell_real_shapes_split_strip_and_preserve_writes() -> None:
    command = (
        "cd src\nrm old.py\n"
        "cat > generated.py <<'EOF'\nif a > b:\nEOF\n"
        "python - <<PY\nx >> 2\nPY\n"
        "pytest tests/ 2>&1\n"
        "mv before.py after.py > /dev/null\n"
        "cp a.py b.py 2> copy.log\n"
        "sleep 1 & touch background.txt\n"
        "echo x &>combined.log\n"
        "echo y >|forced.log"
    )
    assert files_touched("exec_command", command) == [
        "src/after.py", "src/b.py", "src/background.txt", "src/combined.log",
        "src/copy.log", "src/forced.log", "src/generated.py", "src/old.py",
    ]


def test_shell_continuations_and_literal_separators() -> None:
    command = (
        "cp \\\n source.py copied.py\n"
        "find . -exec echo {} \\;\n"
        "tr ';' ':' < input.txt > translated.txt"
    )
    assert files_touched("exec_command", command) == ["copied.py", "translated.txt"]


def test_shell_workdir_and_cd_are_applied_to_later_segments() -> None:
    command = "touch root.txt; cd relative; rm old.py; cd /absolute; touch new.py"
    assert files_touched(
        "exec_command", {"cmd": command, "workdir": "/repo"}, cwd="/repo"
    ) == ["../absolute/new.py", "relative/old.py", "root.txt"]

    wrapper = 'tools.exec_command({cmd:"cd nested; touch made.py", workdir:"/repo/src"})'
    assert files_touched("exec", wrapper, cwd="/repo") == ["src/nested/made.py"]


def test_sed_and_legacy_shell_list_shapes() -> None:
    assert files_touched(
        "exec_command", "sed -i '' 's/foo/bar/g' src/app.py"
    ) == ["src/app.py"]
    assert files_touched(
        "exec_command", "sed -i -e s1 -e s2 src/app.py"
    ) == ["src/app.py"]
    assert files_touched(
        "shell", {"command": ["bash", "-lc", "touch from-list.txt"]}
    ) == ["from-list.txt"]


def test_codex_date_directories_same_tail_do_not_overwrite(tmp_path: Path) -> None:
    first_path = tmp_path / ".codex/sessions/2026/01/01/rollout-same.jsonl"
    second_path = tmp_path / ".codex/sessions/2026/01/02/rollout-same.jsonl"
    first = parse_codex(_write_jsonl(first_path, _codex_records("thread_1", "One")))
    second = parse_codex(_write_jsonl(second_path, _codex_records("thread_1", "Two")))
    assert first is not None and second is not None
    first_hash = hashlib.sha256("2026/01/01/rollout-same.jsonl".encode()).hexdigest()[:8]
    second_hash = hashlib.sha256("2026/01/02/rollout-same.jsonl".encode()).hexdigest()[:8]
    assert first.id == f"thread_1@{first_hash}"
    assert second.id == f"thread_1@{second_hash}"
    with Store(tmp_path / "retake.db") as store:
        store.upsert_session(first)
        store.upsert_session(second)
        rows = store.list_sessions()
        assert len(rows) == 2
        assert sum(row["step_count"] for row in rows) == 2


@pytest.mark.parametrize(
    ("quote", "escaped_body", "path"),
    [
        ('"', r'+const value = \\"quoted\\";\\n', "src/double.py"),
        ("'", r"+const value = \\'quoted\\';\\n", "src/single.py"),
        ("`", r"+const value = \\`quoted\\`;\\n", "src/template.py"),
    ],
)
def test_exec_patch_bindings_decode_all_js_quote_shapes(
    quote: str, escaped_body: str, path: str
) -> None:
    patch = (
        f"{quote}*** Begin Patch\\n*** Update File: {path}\\n@@\\n"
        f"{escaped_body}*** End Patch{quote}"
    )
    script = f"const patch = {patch}; tools.apply_patch(patch)"
    assert files_touched("exec", script) == [path]


def test_exec_patch_reader_handles_unicode_tabs_and_line_continuations() -> None:
    script = (
        "const patch = '*** Begin Patch\\n*** Add File: src/\\u0061.py\\n@@\\n"
        "+\\tvalue\\\\\ncontinued\\n*** End Patch'; tools.apply_patch(patch)"
    )
    assert files_touched("exec", script) == ["src/a.py"]


def test_exec_raw_patch_fallback_handles_templates_expressions_moves_and_unresolved() -> None:
    script = (
        "const patch = `*** Begin Patch\\n"
        "*** Update File: src/old.py\\n"
        "*** Move to: src/new.py\\n"
        "@@\\n+${generated}\\n*** End Patch`; "
        "tools.apply_patch(missingPatch)"
    )
    assert files_touched("exec", script) == ["src/new.py", "src/old.py"]


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (
            'tools.write_file({path:"src/full.py", content})',
            ["src/full.py"],
        ),
        (
            "tools.mcp__filesystem__write_file({path:'data/full.json', content: content})",
            ["data/full.json"],
        ),
        (
            "tools.write({file_path:`docs/full.md`, content})",
            ["docs/full.md"],
        ),
    ],
)
def test_exec_attributes_whole_file_write_tools(call: str, expected: list[str]) -> None:
    script = "const content = `whole file\\nwith \\`escaped\\` text`; " + call
    assert files_touched("exec", script) == expected


def test_codex_raw_patch_fallback_is_not_marked_unresolved(tmp_path: Path) -> None:
    script = (
        "const broken = `*** Begin Patch\\n*** Update File: src/recovered.py\\n"
        "@@\\n+const text = \\`quoted\\`;\\n*** End Patch`; "
        "tools.apply_patch(missingPatch)"
    )
    path = _write_jsonl(
        tmp_path / "rollout-fallback.jsonl",
        _codex_records("thread") + [{
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call",
                "name": "exec",
                "call_id": "call",
                "input": script,
            },
        }],
    )
    session = parse_codex(path)
    assert session is not None
    step = session.steps[-1]
    assert step.files_touched == ["src/recovered.py"]
    assert not step.summary.startswith("[unresolved patch variable]")
