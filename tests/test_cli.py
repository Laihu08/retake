from pathlib import Path

import pytest
from typer.testing import CliRunner

import retake.cli
from retake.cli import app
from retake.models import Session, Step
from retake.store import Store


FIXTURES = Path(__file__).parent / "fixtures"
runner = CliRunner()


@pytest.fixture
def isolated_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))

    def synthetic_transcripts(agent: str):
        if agent in {"claude", "all"}:
            yield "claude", FIXTURES / "claude" / "session.jsonl"
        if agent in {"codex", "all"}:
            yield "codex", FIXTURES / "codex" / "rollout-test.jsonl"

    monkeypatch.setattr(retake.cli, "discover_transcripts", synthetic_transcripts)


def test_import_ls_log_and_show(isolated_cli: None) -> None:
    result = runner.invoke(app, ["import", "--agent", "all"])
    assert result.exit_code == 0, result.output
    assert "Imported 2 session(s)" in result.output

    result = runner.invoke(app, ["ls", "-n", "5"])
    assert result.exit_code == 0, result.output
    assert "claude" in result.output
    assert "codex" in result.output
    assert "Please fix the greeting." in result.output
    assert "Add a widget test." in result.output

    result = runner.invoke(app, ["log", "claude-t"])
    assert result.exit_code == 0, result.output
    assert "tool_call" in result.output
    assert "src/greeting.py" in result.output

    result = runner.invoke(app, ["show", "codex-t", "3"])
    assert result.exit_code == 0, result.output
    assert "apply_patch" in result.output
    assert "tests/test_widget.py" in result.output
    assert "Source line:" in result.output


def test_ls_filters_by_agent_and_cwd(isolated_cli: None) -> None:
    assert runner.invoke(app, ["import"]).exit_code == 0
    result = runner.invoke(
        app, ["ls", "--agent", "claude", "--cwd", "/work/demo"]
    )
    assert result.exit_code == 0, result.output
    assert "claude" in result.output
    assert "codex" not in result.output


def test_unknown_session_is_a_clean_error(isolated_cli: None) -> None:
    result = runner.invoke(app, ["log", "missing"])
    assert result.exit_code == 1
    assert "session not found" in result.output


def test_import_twice_is_idempotent(isolated_cli: None) -> None:
    assert runner.invoke(app, ["import"]).exit_code == 0
    assert runner.invoke(app, ["import"]).exit_code == 0
    with Store() as store:
        rows = store.list_sessions(limit=10)
        assert len(rows) == 2
        assert sum(row["step_count"] for row in rows) == 13


def test_import_isolates_any_exception_per_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    paths = [tmp_path / "bad.jsonl", FIXTURES / "claude" / "session.jsonl"]
    monkeypatch.setattr(
        retake.cli, "discover_transcripts",
        lambda agent: iter((("claude", path) for path in paths)),
    )
    real_parse = retake.cli.parse_transcript

    def sometimes_bad(agent: str, path: Path):
        if path.name == "bad.jsonl":
            raise TypeError("synthetic parser failure")
        return real_parse(agent, path)

    monkeypatch.setattr(retake.cli, "parse_transcript", sometimes_bad)
    result = runner.invoke(app, ["import"])
    assert result.exit_code == 1
    assert "failed 1" in result.output
    with Store() as store:
        assert [row["id"] for row in store.list_sessions()] == ["claude-test-session"]


def test_root_project_and_markup_values_render_literally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    session = Session(
        "markup[id]", "claude", "/", None, "Root [project]", "/source.jsonl",
        [Step(None, "tool_call", "write", 1, "Write[x]", ["app/[slug]/page.tsx"])],
    )
    with Store() as store:
        store.upsert_session(session)
    listed = runner.invoke(app, ["ls"])
    shown = runner.invoke(app, ["show", "markup[id]", "0"])
    assert listed.exit_code == 0 and "Root [project]" in listed.output
    assert shown.exit_code == 0
    assert "markup[id]" in shown.output
    assert "Write[x]" in shown.output
    assert "app/[slug]/page.tsx" in shown.output


def test_markup_in_errors_and_skipped_paths_is_literal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    bad_path = tmp_path / "[project]" / "bad.jsonl"
    monkeypatch.setattr(
        retake.cli, "discover_transcripts",
        lambda agent: iter([("claude", bad_path)]),
    )

    def fail_parse(agent: str, path: Path):
        raise TypeError("synthetic [failure]")

    monkeypatch.setattr(retake.cli, "parse_transcript", fail_parse)
    imported = runner.invoke(app, ["import"])
    missing = runner.invoke(app, ["log", "session[1]"])
    assert imported.exit_code == 1
    assert "[project]" in imported.output
    assert "synthetic [failure]" in imported.output
    assert missing.exit_code == 1
    assert "session not found" in missing.output


def test_import_removes_session_when_source_now_parses_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path / "retake-home"))
    source = (tmp_path / "empty.jsonl").resolve()
    stale = Session(
        "stale", "claude", "/", None, "Old", str(source),
        [Step(None, "user", "Old", 1)],
    )
    with Store() as store:
        store.upsert_session(stale)
    monkeypatch.setattr(
        retake.cli, "discover_transcripts",
        lambda agent: iter([("claude", source)]),
    )
    monkeypatch.setattr(retake.cli, "parse_transcript", lambda agent, path: None)
    result = runner.invoke(app, ["import"])
    assert result.exit_code == 0
    with Store() as store:
        assert store.list_sessions() == []


def test_import_selected_path_never_discovers_other_transcripts(monkeypatch):
    def no_discovery(*args):
        pytest.fail("single-file mode must not scan other sessions")
    monkeypatch.setattr(retake.cli, "discover_transcripts", no_discovery)
    path = FIXTURES / "claude" / "session.jsonl"
    ambiguous = runner.invoke(app, ["import", "--path", str(path)])
    assert ambiguous.exit_code == 2
    result = runner.invoke(app, ["import", "--agent", "claude", "--path", str(path)])
    assert result.exit_code == 0, result.output
    with Store() as store:
        assert [row["id"] for row in store.list_sessions()] == ["claude-test-session"]


def test_cli_version_matches_package():
    from retake import __version__
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0, result.output
    assert result.output == f"retake {__version__}\n"
