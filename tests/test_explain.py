"""M4: retake explain. Synthetic steps only; HTTP is mocked (no real Ollama)."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import retake.explain as explain
from retake.cli import app
from retake.explain import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    ExplainError,
    build_evidence_pack,
    check_url,
    estimate_tokens,
    explain_steps,
    heuristic_verdict,
    is_error_text,
    parse_verdict,
    resolve_config,
)
from retake.parsers import parse_claude
from retake.store import Store

runner = CliRunner()
SESSION = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"


def step(idx: int, kind: str, summary: str, *, tool: str | None = None,
         tool_use_id: str | None = None, files: list[str] | None = None) -> dict[str, Any]:
    return {
        "idx": idx,
        "kind": kind,
        "tool_name": tool,
        "summary": summary,
        "files_touched": json.dumps(files or []),
        "tool_use_id": tool_use_id,
    }


def long_session(n_pairs: int, error_at: set[int] = frozenset(), filler: int = 280) -> list[dict[str, Any]]:
    """user prompt, then n tool_call/tool_result pairs; some results fail."""
    steps = [step(0, "user", "Make the synthetic widget tests pass.")]
    for pair in range(n_pairs):
        call_idx = len(steps)
        tid = f"t{pair}"
        steps.append(step(call_idx, "tool_call", f"run step {pair} " + "x" * filler,
                          tool="Bash", tool_use_id=tid))
        if pair in error_at:
            body = f"Traceback (most recent call last):\n  pair {pair}\nValueError: bad widget " + "e" * 3000
        else:
            body = f"ok {pair} " + "y" * filler
        steps.append(step(call_idx + 1, "tool_result", body, tool="Bash", tool_use_id=tid))
    return steps


# --------------------------------------------------------------------------
# Pure: error detection, evidence pack
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Traceback (most recent call last):\n  File x",
        "FAILED tests/test_a.py::test_one",
        "TypeError: unsupported operand",
        "Error: Exit code 1",
        "Exit code: 2\nWall time: 0.1s",
        '{"output": "", "metadata": {"exit_code": 127}}',
        "<tool_use_error>File has not been read yet</tool_use_error>",
        "bash: foo: command not found",
    ],
)
def test_error_text_detected(text: str) -> None:
    assert is_error_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "3 passed in 0.10s",
        "Exit code: 0\nWall time: 0.1s",
        '{"metadata": {"exit_code": 0}}',
        "no errors found",
        "",
    ],
)
def test_benign_text_not_error(text: str) -> None:
    assert not is_error_text(text)


def test_pack_fits_small_session_whole() -> None:
    steps = long_session(3)
    pack = build_evidence_pack(steps)
    assert pack.elided == 0
    assert pack.included == [s["idx"] for s in steps]
    assert pack.text.startswith("First user prompt:\nMake the synthetic widget tests pass.")
    assert "elided" not in pack.text


def test_pack_budget_elides_middle_and_keeps_error_neighbourhood() -> None:
    steps = long_session(200, error_at={60})
    error_result = 2 + 60 * 2  # idx of pair 60's tool_result
    pack = build_evidence_pack(steps, budget_tokens=4_000)

    assert pack.tokens <= 4_000
    assert pack.elided > 0
    assert "step(s) elided" in pack.text
    assert pack.error_steps == [error_result]
    # Error line and its neighbours (incl. its own tool_call) are kept.
    for idx in range(error_result - 2, error_result + 2):
        assert idx in pack.included
    # Error result is kept at full 1500 chars, normal steps at <= 300.
    error_line = next(line for line in pack.lines if line.idx == error_result)
    assert "!ERROR" in error_line.text
    assert len(error_line.text.split(": ", 1)[1]) == 1500
    for line in pack.lines:
        if not line.error:
            assert len(line.text.split(": ", 1)[1]) <= 300
    # Both ends of the session are represented; middle is gone.
    assert steps[-1]["idx"] in pack.included
    assert 1 in pack.included
    assert 200 not in pack.included


def test_pack_keeps_first_error_even_when_budget_tiny() -> None:
    steps = long_session(50, error_at={10, 40})
    pack = build_evidence_pack(steps, budget_tokens=200)
    first_error = 2 + 10 * 2
    assert first_error in pack.included
    assert first_error - 1 in pack.included  # its tool_call


def test_pack_keeps_later_errors_when_room() -> None:
    steps = long_session(200, error_at={10, 150})
    pack = build_evidence_pack(steps, budget_tokens=6_000)
    assert {22, 302} <= set(pack.included)
    assert pack.tokens <= 6_000


def test_pack_max_steps_caps_lines() -> None:
    steps = long_session(100)
    pack = build_evidence_pack(steps, max_steps=10)
    assert len(pack.included) == 10
    assert steps[-1]["idx"] in pack.included


def test_pack_keeps_only_last_result_per_tool_call_but_all_errors() -> None:
    steps = [
        step(0, "user", "Do the synthetic thing."),
        step(1, "tool_call", "long build", tool="Bash", tool_use_id="b1"),
        step(2, "tool_result", "progress 10%", tool="Bash", tool_use_id="b1"),
        step(3, "tool_result", "ValueError: synthetic failure", tool="Bash", tool_use_id="b1"),
        step(4, "tool_result", "progress 50%", tool="Bash", tool_use_id="b1"),
        step(5, "tool_result", "done", tool="Bash", tool_use_id="b1"),
        step(6, "context", "harness noise"),
        step(7, "assistant", "Finished."),
    ]
    pack = build_evidence_pack(steps)
    assert pack.included == [0, 1, 3, 5, 7]
    assert pack.dropped_results == 2
    assert "harness noise" not in pack.text


def test_pack_line_has_files_and_tool() -> None:
    steps = [
        step(0, "user", "Edit it."),
        step(1, "tool_call", "{...}", tool="Edit", tool_use_id="e1", files=["src/a.py", "b.py"]),
    ]
    pack = build_evidence_pack(steps)
    assert "[1] tool_call Edit files=src/a.py,b.py: {...}" in pack.text


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


# --------------------------------------------------------------------------
# Verdict validation and heuristic
# --------------------------------------------------------------------------

GOOD = {
    "suspect_step": 3,
    "confidence": 0.8,
    "what_went_wrong": "Edited the wrong file.",
    "evidence_steps": [3, 4, 99],
    "suggested_fix": "Edit src/a.py instead.",
    "retake_from_step": 2,
}


def test_parse_verdict_accepts_valid_and_drops_unknown_evidence() -> None:
    verdict = parse_verdict(json.dumps(GOOD), set(range(6)))
    assert verdict.suspect_step == 3
    assert verdict.evidence_steps == [3, 4]
    assert verdict.source == "model"


def test_parse_verdict_strips_think_and_fences() -> None:
    content = "<think>hmm</think>\n```json\n" + json.dumps(GOOD) + "\n```"
    assert parse_verdict(content, set(range(6))).retake_from_step == 2


@pytest.mark.parametrize(
    "patch, reason",
    [
        ({"suspect_step": 42}, "not a step idx"),
        ({"retake_from_step": 5}, "<= suspect_step"),
        ({"confidence": 1.5}, "between 0 and 1"),
        ({"confidence": True}, "number"),
        ({"suspect_step": "3"}, "integer"),
        ({"what_went_wrong": ""}, "non-empty"),
        ({"evidence_steps": "3"}, "list"),
    ],
)
def test_parse_verdict_rejects(patch: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        parse_verdict(json.dumps({**GOOD, **patch}), set(range(6)))


def test_parse_verdict_rejects_non_json_and_missing() -> None:
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_verdict("the answer is step 3", {3})
    with pytest.raises(ValueError, match="missing keys"):
        parse_verdict('{"suspect_step": 3}', {3})


def test_heuristic_points_at_call_of_last_error() -> None:
    # Early errors are usually recovered from; the last one ends the run.
    steps = long_session(5, error_at={2, 4})
    verdict = heuristic_verdict(steps)
    assert verdict.source == "heuristic"
    assert verdict.suspect_step == 9  # tool_call of pair 4
    assert verdict.evidence_steps == [9, 10]
    assert verdict.retake_from_step == 8


def test_heuristic_without_errors_has_no_suspect() -> None:
    verdict = heuristic_verdict(long_session(3))
    assert verdict.suspect_step is None
    assert verdict.retake_from_step is None


# --------------------------------------------------------------------------
# Config and URL policy
# --------------------------------------------------------------------------


def test_config_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETAKE_MODEL", raising=False)
    monkeypatch.delenv("RETAKE_OLLAMA_URL", raising=False)
    assert resolve_config(None, None) == (DEFAULT_MODEL, DEFAULT_OLLAMA_URL)
    assert DEFAULT_MODEL == "qwen3:14b"
    assert DEFAULT_OLLAMA_URL == "http://127.0.0.1:11434"
    monkeypatch.setenv("RETAKE_MODEL", "env-model")
    monkeypatch.setenv("RETAKE_OLLAMA_URL", "http://localhost:9")
    assert resolve_config(None, None) == ("env-model", "http://localhost:9")
    assert resolve_config("flag", "http://[::1]:1") == ("flag", "http://[::1]:1")


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:11434", "http://localhost:11434/", "http://[::1]:11434", "http://127.1.2.3"],
)
def test_local_urls_allowed(url: str) -> None:
    assert check_url(url, allow_remote=False) == url.rstrip("/")


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.5:11434",
        "https://ollama.example.com",
        "http://127.0.0.1.example.com",
        "http://localhost@evil.example.com/",
    ],
)
def test_remote_urls_refused_unless_allowed(url: str) -> None:
    with pytest.raises(ExplainError, match="--allow-remote"):
        check_url(url, allow_remote=False)
    assert check_url(url, allow_remote=True)


def test_invalid_url_refused() -> None:
    with pytest.raises(ExplainError, match="invalid"):
        check_url("file:///etc/passwd", allow_remote=True)


# --------------------------------------------------------------------------
# Model orchestration with a fake transport
# --------------------------------------------------------------------------


class FakeTransport:
    def __init__(self, *replies: tuple[int, Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, payload: dict[str, Any], timeout: float) -> tuple[int, str]:
        self.calls.append({"url": url, "payload": json.loads(json.dumps(payload))})
        status, body = self.replies.pop(0)
        if isinstance(body, BaseException):
            raise body
        if isinstance(body, dict) and "content" in body:
            body = {"message": {"role": "assistant", "content": body["content"]}, "done": True}
        return status, body if isinstance(body, str) else json.dumps(body)


def run(steps: list[dict[str, Any]], transport: FakeTransport, **kw: Any):
    return explain_steps(
        SESSION, "claude", steps, model="m:1", url="http://127.0.0.1:1", transport=transport, **kw
    )


@pytest.mark.parametrize(
    "exc",
    [
        http.client.RemoteDisconnected("closed mid-response"),
        http.client.IncompleteRead(b"partial", 100),
        http.client.BadStatusLine("garbage"),
    ],
)
def test_http_exception_falls_back_to_heuristic(exc: BaseException) -> None:
    # http.client.HTTPException is not an OSError/URLError; it must not crash explain.
    steps = long_session(3, error_at={1})
    result = run(steps, FakeTransport((0, exc)))
    assert result.verdict.source == "heuristic"
    assert result.verdict.suspect_step == 3  # the call whose result (idx 4) failed
    assert any("not reachable" in note for note in result.notes)


def test_error_line_keeps_traceback_tail() -> None:
    body = "Traceback (most recent call last):\n" + "  frame line\n" * 400 + "KeyError: 'decisive_tail'"
    steps = [
        step(0, "user", "fix it"),
        step(1, "tool_call", "pytest", tool="Bash", tool_use_id="t0"),
        step(2, "tool_result", body, tool="Bash", tool_use_id="t0"),
    ]
    pack = build_evidence_pack(steps)
    error_line = next(line for line in pack.text.splitlines() if "!ERROR" in line)
    assert "Traceback" in error_line
    assert "KeyError: 'decisive_tail'" in error_line
    assert "chars elided" in error_line
    summary = error_line.split(": ", 1)[1]
    assert len(summary) <= explain.ERROR_CHARS


def test_model_verdict_used_and_payload_shape() -> None:
    steps = long_session(3, error_at={1})
    good = {**GOOD, "suspect_step": 3, "retake_from_step": 2, "evidence_steps": [3, 4]}
    transport = FakeTransport((200, {"content": json.dumps(good)}))
    result = run(steps, transport)
    assert result.verdict.source == "model"
    assert result.verdict.suspect_step == 3
    assert result.command == f"retake fork {SESSION} 2"
    call = transport.calls[0]
    assert call["url"] == "http://127.0.0.1:1/api/chat"
    payload = call["payload"]
    assert payload["model"] == "m:1"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"]["temperature"] == 0.1
    num_ctx = payload["options"]["num_ctx"]
    prompt_chars = sum(len(m["content"]) for m in payload["messages"])
    # Even at a pessimistic 3 chars/token the prompt plus a 1k answer fits.
    assert num_ctx >= prompt_chars / 3 + 1_024
    assert num_ctx <= explain.MAX_NUM_CTX
    assert payload["format"]["required"] == list(explain.VERDICT_SCHEMA["required"])
    assert payload["messages"][0]["role"] == "system"
    assert "!ERROR" in payload["messages"][1]["content"]


def test_invalid_reply_retried_once_with_parse_error() -> None:
    steps = long_session(3)
    transport = FakeTransport(
        (200, {"content": "not json"}),
        (200, {"content": json.dumps(GOOD)}),
    )
    result = run(steps, transport)
    assert result.verdict.source == "model"
    assert len(transport.calls) == 2
    retry = transport.calls[1]["payload"]["messages"]
    assert retry[-2] == {"role": "assistant", "content": "not json"}
    assert "not valid JSON" in retry[-1]["content"]
    assert any("invalid" in note for note in result.notes)


def test_two_invalid_replies_fall_back_to_heuristic() -> None:
    steps = long_session(3, error_at={2})
    bad = {**GOOD, "suspect_step": 999}
    transport = FakeTransport((200, {"content": json.dumps(bad)}), (200, {"content": "{}"}))
    result = run(steps, transport)
    assert len(transport.calls) == 2
    assert result.verdict.source == "heuristic"
    assert result.verdict.suspect_step == 5
    assert any("heuristic" in note for note in result.notes)


def test_missing_model_falls_back_with_pull_hint() -> None:
    transport = FakeTransport((404, {"error": "model 'm:1' not found, try pulling it first"}))
    result = run(long_session(2, error_at={0}), transport)
    assert result.verdict.source == "heuristic"
    assert any("ollama pull m:1" in note for note in result.notes)


def test_unreachable_falls_back_with_pull_hint() -> None:
    transport = FakeTransport((0, ConnectionRefusedError("refused")))
    result = run(long_session(2, error_at={0}), transport)
    assert result.verdict.source == "heuristic"
    assert any("not reachable" in n and "ollama pull m:1" in n for n in result.notes)


def test_think_flag_dropped_when_server_rejects_it() -> None:
    transport = FakeTransport(
        (400, {"error": "\"m:1\" does not support thinking"}),
        (200, {"content": json.dumps(GOOD)}),
    )
    result = run(long_session(3), transport)
    assert result.verdict.source == "model"
    assert "think" not in transport.calls[1]["payload"]


def test_empty_session_skips_model() -> None:
    transport = FakeTransport()
    result = run([], transport)
    assert transport.calls == []
    assert result.verdict.suspect_step is None


# --------------------------------------------------------------------------
# Real urllib path against a fake local HTTP server
# --------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    reply: dict[str, Any] = {}
    seen: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        type(self).seen.append({"path": self.path, "body": json.loads(self.rfile.read(length))})
        body = json.dumps(type(self).reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def fake_ollama():
    _Handler.seen = []
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def test_http_transport_talks_to_local_server_and_ignores_proxy(
    fake_ollama: HTTPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A proxy in the environment must not be used: data stays local.
    monkeypatch.setenv("http_proxy", "http://10.255.255.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://10.255.255.1:9")
    _Handler.reply = {"message": {"role": "assistant", "content": json.dumps(GOOD)}}
    url = f"http://127.0.0.1:{fake_ollama.server_address[1]}"
    result = explain_steps(SESSION, "claude", long_session(3), model="m:1", url=url)
    assert result.verdict.source == "model"
    assert _Handler.seen[0]["path"] == "/api/chat"


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_http_transport_server_sends_broken_response() -> None:
    # A broken status line raises http.client.BadStatusLine, which is neither an
    # OSError nor a URLError; urllib does not wrap it.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)

    def serve() -> None:
        conn, _ = sock.accept()
        conn.recv(65536)
        conn.sendall(b"garbage\r\n\r\n")
        conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        result = explain_steps(SESSION, "claude", long_session(2, error_at={1}), model="m:1", url=url)
    finally:
        thread.join(timeout=5)
        sock.close()
    assert result.verdict.source == "heuristic"
    assert any("not reachable" in note for note in result.notes)


def test_http_transport_connection_refused() -> None:
    url = f"http://127.0.0.1:{_closed_port()}"
    result = explain_steps(SESSION, "claude", long_session(2, error_at={1}), model="m:1", url=url)
    assert result.verdict.source == "heuristic"
    assert any("ollama pull m:1" in note for note in result.notes)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _claude_line(**record: Any) -> str:
    return json.dumps({"sessionId": SESSION, "cwd": "/work/synthetic", **record})


@pytest.fixture
def imported_session(tmp_path: Path) -> str:
    lines = [
        _claude_line(type="user", timestamp="2026-01-01T00:00:00Z",
                     message={"role": "user", "content": "Fix the synthetic parser."}),
        _claude_line(type="assistant", timestamp="2026-01-01T00:00:01Z", message={
            "role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "Edit",
                 "input": {"file_path": "/work/synthetic/parse.py", "old_string": "a", "new_string": "b"}},
            ]}),
        _claude_line(type="user", timestamp="2026-01-01T00:00:02Z", message={
            "role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "Updated"}]}),
        _claude_line(type="assistant", timestamp="2026-01-01T00:00:03Z", message={
            "role": "assistant", "content": [
                {"type": "tool_use", "id": "c2", "name": "Bash", "input": {"command": "pytest -q"}},
            ]}),
        _claude_line(type="user", timestamp="2026-01-01T00:00:04Z", message={
            "role": "user", "content": [{"type": "tool_result", "tool_use_id": "c2",
                                         "content": "FAILED test_parse.py::test_one - AssertionError"}]}),
        _claude_line(type="assistant", timestamp="2026-01-01T00:00:05Z", message={
            "role": "assistant", "content": [{"type": "text", "text": "All done."}]}),
    ]
    path = tmp_path / f"{SESSION}.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    session = parse_claude(path)
    assert session is not None
    with Store() as store:
        store.upsert_session(session)
    return SESSION


def test_cli_explain_with_model(imported_session: str, monkeypatch: pytest.MonkeyPatch) -> None:
    verdict = {**GOOD, "suspect_step": 1, "retake_from_step": 0, "evidence_steps": [1, 4]}
    transport = FakeTransport((200, {"content": json.dumps(verdict)}))
    monkeypatch.setattr(explain, "http_post_json", transport)
    result = runner.invoke(app, ["explain", "aaaaaaaa"])
    assert result.exit_code == 0, result.output
    assert "Suspect step: 1" in result.output
    assert "Edited the wrong file." in result.output
    assert "Evidence steps" in result.output
    assert f"retake fork {SESSION} 0" in result.output
    assert transport.calls[0]["payload"]["model"] == DEFAULT_MODEL


def test_cli_explain_json_and_flags(imported_session: str, monkeypatch: pytest.MonkeyPatch) -> None:
    transport = FakeTransport((200, {"content": json.dumps(GOOD)}))
    monkeypatch.setattr(explain, "http_post_json", transport)
    result = runner.invoke(
        app,
        ["explain", SESSION, "--json", "--model", "tiny:1b", "--url", "http://localhost:5555", "--steps", "3"],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["source"] == "model"
    assert data["model"] == "tiny:1b"
    assert data["suspect_step"] == 3
    assert data["command"] == f"retake fork {SESSION} 2"
    assert data["evidence"]["steps_included"] <= 3 + 4  # cap plus protected error lines
    assert transport.calls[0]["url"] == "http://localhost:5555/api/chat"


def test_cli_explain_ollama_down_uses_heuristic(imported_session: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(explain, "http_post_json", FakeTransport((0, OSError("Connection refused"))))
    result = runner.invoke(app, ["explain", SESSION, "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["source"] == "heuristic"
    assert data["model"] is None
    # pytest (step 3) only revealed the failure; the Edit at step 1 caused it.
    assert data["suspect_step"] == 1
    assert data["evidence_steps"] == [1, 3, 4]
    assert data["retake_from_step"] == 0
    assert "ollama pull qwen3:14b" in result.stderr


def test_cli_explain_refuses_remote_url(imported_session: str, monkeypatch: pytest.MonkeyPatch) -> None:
    transport = FakeTransport()
    monkeypatch.setattr(explain, "http_post_json", transport)
    result = runner.invoke(app, ["explain", SESSION, "--url", "http://192.168.1.20:11434"])
    assert result.exit_code == 2
    assert "--allow-remote" in result.stderr
    assert transport.calls == []


def test_cli_explain_env_url_also_checked(imported_session: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETAKE_OLLAMA_URL", "https://ollama.example.com")
    monkeypatch.setattr(explain, "http_post_json", FakeTransport())
    result = runner.invoke(app, ["explain", SESSION])
    assert result.exit_code == 2


def test_cli_explain_unknown_session() -> None:
    result = runner.invoke(app, ["explain", "nope"])
    assert result.exit_code == 1
    assert "session not found" in result.output


# --------------------------------------------------------------------------
# Review round 4: decisive tail of long tool results, wider error signals,
# bounded num_ctx
# --------------------------------------------------------------------------

REJECTION = "Error: tool call rejected: You've hit your usage limit. Try again later."


def _codex_rejected_patch_session(tmp_path: Path) -> Path:
    """Codex run: a long apply_patch whose echoed output ends in a rejection."""
    patch_lines = "\n".join(f"+    value_{i} = compute_widget({i})  # synthetic" for i in range(200))
    patch = f"*** Begin Patch\n*** Update File: src/widget.py\n@@\n{patch_lines}\n*** End Patch"
    output = f"Applying patch:\n{patch}\n\n{REJECTION}"
    assert len(output) > 6_000
    records = [
        {"type": "session_meta", "timestamp": "2026-01-01T00:00:00Z",
         "payload": {"id": SESSION, "cwd": "/work/synthetic"}},
        {"type": "response_item", "timestamp": "2026-01-01T00:00:01Z",
         "payload": {"type": "message", "role": "user",
                     "content": [{"type": "input_text", "text": "Refactor the widget module."}]}},
        {"type": "response_item", "timestamp": "2026-01-01T00:00:02Z",
         "payload": {"type": "custom_tool_call", "name": "apply_patch", "call_id": "p1",
                     "input": patch}},
        {"type": "response_item", "timestamp": "2026-01-01T00:00:03Z",
         "payload": {"type": "custom_tool_call_output", "call_id": "p1", "output": output}},
        {"type": "response_item", "timestamp": "2026-01-01T00:00:04Z",
         "payload": {"type": "message", "role": "assistant",
                     "content": [{"type": "output_text", "text": "Patch applied."}]}},
    ]
    path = tmp_path / "rollout-2026-01-01T00-00-00-rejected.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_long_rejected_patch_keeps_rejection_in_storage_pack_and_heuristic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from retake.parsers import SUMMARY_LIMIT, parse_codex

    session = parse_codex(_codex_rejected_patch_session(tmp_path))
    assert session is not None
    result_step = next(s for s in session.steps if s.kind == "tool_result")
    # Storage: head + tail within the cap; the rejection at the end survives.
    assert len(result_step.summary) == SUMMARY_LIMIT
    assert result_step.summary.startswith("Applying patch:")
    assert result_step.summary.endswith("Try again later.")
    assert "usage limit" in result_step.summary
    assert "chars elided]" in result_step.summary
    with Store() as store:
        store.upsert_session(session)
        rows = store.list_steps(session.id)

    pack = build_evidence_pack(rows)
    error_line = next(line for line in pack.lines if line.error)
    assert error_line.kind == "tool_result"
    assert "rejected: You've hit your usage limit" in error_line.text

    verdict = heuristic_verdict(rows)
    assert verdict.suspect_step == 1  # the apply_patch call
    assert "usage limit" in verdict.what_went_wrong

    monkeypatch.setattr(explain, "http_post_json", FakeTransport((0, OSError("refused"))))
    cli = runner.invoke(app, ["explain", SESSION[:8], "--json"])
    assert cli.exit_code == 0, cli.output
    data = json.loads(cli.stdout)
    assert data["suspect_step"] == 1
    assert "usage limit" in data["what_went_wrong"]


def test_reimport_replaces_head_only_summaries(tmp_path: Path) -> None:
    """DBs from before head+tail clipping are fixed by re-running import."""
    from retake.parsers import parse_codex

    session = parse_codex(_codex_rejected_patch_session(tmp_path))
    assert session is not None
    with Store() as store:
        store.upsert_session(session)
        # Simulate an old database row: head-only summary, rejection lost.
        store.connection.execute(
            "UPDATE steps SET summary = substr(summary, 1, 500) WHERE session_id = ? AND kind = 'tool_result'",
            (session.id,),
        )
        store.connection.commit()
        assert not heuristic_verdict(store.list_steps(session.id)).evidence_steps
        store.upsert_session(parse_codex(Path(session.source_path)))
        rows = store.list_steps(session.id)
    assert len(rows) == len(session.steps)
    assert "usage limit" in heuristic_verdict(rows).what_went_wrong


def test_summary_clip_keeps_head_and_larger_tail() -> None:
    from retake.parsers import _one_line, clip_head_tail

    text = "H" * 3_000 + "M" * 3_000 + "T" * 3_000
    clipped = _one_line(text)
    assert len(clipped) == 2_000
    head, rest = clipped.split(" … [", 1)
    count, tail = rest.split(" chars elided] … ", 1)
    assert set(head) == {"H"} and 700 <= len(head) <= 850
    assert set(tail) == {"T"} and 1_100 <= len(tail) <= 1_250
    assert int(count) == len(text) - len(head) - len(tail)
    assert _one_line("short") == "short"
    # Tiny limits degrade to the tail, never crash or exceed the limit.
    assert clip_head_tail("abcdefghij", 4) == "ghij"
    assert clip_head_tail("abcdefghij", 0) == ""
    for limit in (5, 20, 30, 40, 100):
        clipped = clip_head_tail("x" * 500 + "END", limit)
        assert len(clipped) <= limit
        assert clipped.endswith("END")


@pytest.mark.parametrize(
    "text",
    [
        "Error: tool call rejected",
        "request denied by sandbox policy",
        "You've hit your usage limit.",
        "429 rate limit exceeded",
        "Rate-limited, retry later",
        "insufficient quota",
        "Permission denied (publickey)",
        "open: permission to /etc refused",
        "command timed out after 120s",
        "Process exited with non-zero exit status",
        "Traceback: see above",
    ],
)
def test_refusal_and_limit_text_detected(text: str) -> None:
    assert is_error_text(text)


def test_non_error_tool_result_keeps_tail_in_pack() -> None:
    steps = [
        step(0, "user", "go"),
        step(1, "tool_call", "cat log", tool="Bash", tool_use_id="a"),
        step(2, "tool_result", "start " + "z" * 2_000 + " FINAL-STATUS-LINE",
             tool="Bash", tool_use_id="a"),
    ]
    pack = build_evidence_pack(steps)
    assert "FINAL-STATUS-LINE" in pack.lines[-1].text
    assert "start" in pack.lines[-1].text


def test_num_ctx_capped_and_budget_shrunk_to_fit() -> None:
    steps = long_session(400, error_at={3, 200, 399}, filler=2_000)
    transport = FakeTransport((200, {"content": json.dumps(GOOD)}))
    result = run(steps, transport, budget_tokens=200_000)
    num_ctx = transport.calls[0]["payload"]["options"]["num_ctx"]
    assert num_ctx == explain.MAX_NUM_CTX
    prompt_chars = len(explain.SYSTEM_PROMPT) + len(result.pack.text)
    # The capped window still holds the whole prompt plus the headroom.
    needed = prompt_chars / explain.CTX_CHARS_PER_TOKEN + explain.CONTEXT_HEADROOM_TOKENS
    assert needed <= num_ctx
    assert result.pack.elided > 0


def test_num_ctx_small_for_small_session() -> None:
    transport = FakeTransport((200, {"content": json.dumps(GOOD)}))
    run(long_session(2), transport)
    num_ctx = transport.calls[0]["payload"]["options"]["num_ctx"]
    assert num_ctx % 1_024 == 0
    assert explain.CONTEXT_HEADROOM_TOKENS < num_ctx <= 8_192


def test_cli_heuristic_does_not_call_network(imported_session: str, monkeypatch):
    def must_not_run(*args, **kwargs):
        pytest.fail("heuristic mode must never call a model")
    monkeypatch.setattr("retake.cli.explain_steps", must_not_run)
    monkeypatch.setattr("retake.cli.check_url", must_not_run)
    monkeypatch.setattr("socket.socket.connect", must_not_run)
    result = runner.invoke(
        app, ["explain", imported_session, "--url", "not-a-url", "--heuristic", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["source"] == "heuristic"


# ---------------------------------------------------------------- edit behind a failing check


def _flow(*specs):
    """specs: ("edit"|"check"|"ok"|"fail", tool_use_id); builds call/result steps."""
    out, idx = [], 0
    for what, uid in specs:
        if what in {"edit", "check"}:
            files = '["app.py"]' if what == "edit" else "[]"
            tool = "Write" if what == "edit" else "Bash"
            summary = "write app.py" if what == "edit" else '{"command": "pytest -q"}'
            out.append({"idx": idx, "kind": "tool_call", "tool_name": tool, "tool_use_id": uid,
                        "summary": summary, "files_touched": files})
        else:
            out.append({"idx": idx, "kind": "tool_result", "tool_name": None, "tool_use_id": uid,
                        "summary": "ok" if what == "ok" else "FAILED test_app.py - Error",
                        "files_touched": "[]", "is_error": what == "fail"})
        idx += 1
    return out


def test_heuristic_blames_edit_behind_failing_check() -> None:
    steps = _flow(("edit", "e1"), ("ok", "e1"), ("check", "c1"), ("fail", "c1"))
    verdict = explain.heuristic_verdict(steps)
    assert verdict.suspect_step == 0
    assert verdict.retake_from_step == 0
    assert verdict.evidence_steps == [0, 2, 3]
    assert "after the file edit at step 0" in verdict.what_went_wrong


def test_heuristic_keeps_check_when_it_passed_after_the_edit() -> None:
    steps = _flow(("edit", "e1"), ("ok", "e1"), ("check", "c1"), ("ok", "c1"),
                  ("check", "c2"), ("fail", "c2"))
    verdict = explain.heuristic_verdict(steps)
    assert verdict.suspect_step == 4  # the edit was already validated by the same check
    assert verdict.retake_from_step == 3


def test_heuristic_failing_edit_is_its_own_suspect() -> None:
    steps = _flow(("edit", "e1"), ("ok", "e1"), ("edit", "e2"), ("fail", "e2"))
    verdict = explain.heuristic_verdict(steps)
    assert verdict.suspect_step == 2
    assert verdict.retake_from_step == 1


def test_heuristic_check_without_any_edit_blames_check() -> None:
    steps = _flow(("check", "c1"), ("fail", "c1"))
    verdict = explain.heuristic_verdict(steps)
    assert verdict.suspect_step == 0 and verdict.retake_from_step == 0


def _with_outside_write(steps: list[dict[str, Any]], at: int, target: str) -> list[dict[str, Any]]:
    """Insert a Bash call + ok result that only writes `target`, before step `at`."""
    extra = [
        {"idx": 0, "kind": "tool_call", "tool_name": "Bash", "tool_use_id": "o1",
         "summary": f'{{"command": "echo note > {target}"}}', "files_touched": json.dumps([target])},
        {"idx": 0, "kind": "tool_result", "tool_name": None, "tool_use_id": "o1",
         "summary": "ok", "files_touched": "[]"},
    ]
    out = steps[:at] + extra + steps[at:]
    for idx, row in enumerate(out):
        row["idx"] = idx
    return out


@pytest.mark.parametrize("target", ["~/shop-settings.txt", "../../tmp/notes.txt", "..", "$HOME/x.txt"])
def test_heuristic_ignores_writes_outside_the_project(target: str) -> None:
    # Issue #8: a shell write outside the project sat between the bad edit and the
    # failing test run, and the heuristic blamed it instead of the edit.
    steps = _flow(("check", "c0"), ("ok", "c0"), ("edit", "e1"), ("ok", "e1"),
                  ("check", "c1"), ("fail", "c1"))
    steps = _with_outside_write(steps, 4, target)
    verdict = explain.heuristic_verdict(steps)
    assert verdict.suspect_step == 2
    assert verdict.retake_from_step == 1
    assert "after the file edit at step 2" in verdict.what_went_wrong


@pytest.mark.parametrize("target", ["notes.txt", "sub/../notes.txt.bak", "/abs/unknown-cwd.txt"])
def test_heuristic_still_counts_writes_inside_the_project(target: str) -> None:
    steps = _flow(("check", "c0"), ("ok", "c0"), ("edit", "e1"), ("ok", "e1"),
                  ("check", "c1"), ("fail", "c1"))
    steps = _with_outside_write(steps, 4, target)
    verdict = explain.heuristic_verdict(steps)
    assert verdict.suspect_step == 4  # the later shell write is the nearest edit
    assert verdict.retake_from_step == 3


def test_paths_through_a_symlinked_cwd_stay_inside_the_project(tmp_path: Path) -> None:
    # macOS: the session cwd is stored resolved (/private/var/...) while the agent
    # writes through the symlink (/var/...). Those files are inside the project.
    from retake.parsers import files_touched

    real = tmp_path / "real"
    (real / "proj").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real)
    cwd = str((real / "proj").resolve())
    via_link = str(link / "proj" / "app.py")
    assert files_touched("Write", {"file_path": via_link}, cwd=cwd) == ["app.py"]
    assert files_touched("Bash", {"command": f"echo x > {via_link}"}, cwd=cwd) == ["app.py"]
    outside = str(link / "elsewhere.txt")
    [recorded] = files_touched("Write", {"file_path": outside}, cwd=cwd)
    assert recorded.startswith("../")  # still outside, so the heuristic skips it
