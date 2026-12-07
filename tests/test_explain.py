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


def test_heuristic_points_at_call_of_first_error() -> None:
    steps = long_session(5, error_at={2, 4})
    verdict = heuristic_verdict(steps)
    assert verdict.source == "heuristic"
    assert verdict.suspect_step == 5  # tool_call of pair 2
    assert verdict.evidence_steps == [5, 6]
    assert verdict.retake_from_step == 4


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
    assert payload["options"]["num_ctx"] >= 12_000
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
    assert data["suspect_step"] == 3  # the Bash call whose result FAILED
    assert data["retake_from_step"] == 2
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
