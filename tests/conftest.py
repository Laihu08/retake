from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _project_retake_refs() -> set[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "for-each-ref", "--format=%(refname)", "refs/retake"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return set(out.split())


@pytest.fixture(autouse=True)
def _isolate_from_developer_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
):
    """Keep every test away from the developer's repo and ~/.retake.

    - RETAKE_HOME and CLAUDE_PROJECTS_DIR default to fresh temp dirs.
    - Fails the test if it created any refs/retake/* in this project's repo,
      and deletes those refs so one bad test cannot pollute later runs.
    """
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("fake-home")))
    monkeypatch.setenv("RETAKE_HOME", str(tmp_path_factory.mktemp("retake-home")))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    # `retake fork` writes Claude transcripts; never into the real ~/.claude.
    monkeypatch.setenv("CLAUDE_PROJECTS_DIR", str(tmp_path_factory.mktemp("claude-projects")))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    before = _project_retake_refs()
    yield
    leaked = sorted(_project_retake_refs() - before)
    for ref in leaked:
        subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "update-ref", "-d", ref],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    if leaked:
        pytest.fail(f"test created snapshot refs in the project repo: {leaked}")
