"""End-to-end installed CLI demo in an isolated temporary Git repository."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/claude/session.jsonl"


def main() -> None:
    cli = shutil.which("retake")
    if cli is None:
        raise SystemExit("Install Retake into the active environment before running the demo.")
    with tempfile.TemporaryDirectory(prefix="retake-demo-") as tmp:
        root = Path(tmp)
        repo = root / "demo"
        repo.mkdir()
        fixture = root / "session.jsonl"
        fixture.write_text(
            FIXTURE.read_text(encoding="utf-8").replace('"/work/demo"', json.dumps(str(repo))),
            encoding="utf-8",
        )
        env = os.environ | {
            "RETAKE_HOME": str(root / "retake-home"),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": str(root / "gitconfig"),
        }

        def run(*argv: str, output: bool = False) -> str:
            proc = subprocess.run(
                argv, cwd=repo, env=env, check=True, text=True,
                stdout=subprocess.PIPE if output else None,
            )
            return proc.stdout or ""

        run("git", "init", "-q")
        (repo / "greeting.txt").write_text("hello\n", encoding="utf-8")
        run("git", "add", "greeting.txt")
        run("git", "-c", "user.name=Retake Demo", "-c", "user.email=demo@example.invalid",
            "commit", "-qm", "Synthetic baseline")
        original_head = run("git", "rev-parse", "HEAD", output=True)
        session = "claude-test-session"
        run(cli, "import", "--agent", "claude", "--path", str(fixture))
        run(cli, "ls")
        run(cli, "log", session)
        run(cli, "show", session, "2")
        for tool, message in (("tool-1", "hello world\n"), ("tool-2", "HELLO!\n")):
            (repo / "greeting.txt").write_text(message, encoding="utf-8")
            packet = {
                "session_id": session, "cwd": str(repo),
                "tool_name": "Edit", "tool_use_id": tool,
                "tool_input": {"file_path": "greeting.txt"},
            }
            subprocess.run(
                [cli, "snap", "record"], cwd=repo, env=env,
                input=json.dumps(packet), text=True, check=True,
            )
        run(cli, "snaps", session)
        diff = run(cli, "diff", session, "2", "4", output=True)
        if "HELLO!" not in diff or "hello world" not in diff:
            raise SystemExit(f"Unexpected demo diff: {diff}")
        diffstat = run(cli, "diff", session, "2", "4", "--stat", output=True)
        if "greeting.txt" not in diffstat:
            raise SystemExit("Diff summary did not identify the changed file.")
        fork = root / "fork"
        run(cli, "fork", session, "2", "--dir", str(fork))
        if (fork / "greeting.txt").read_text(encoding="utf-8") != "hello world\n":
            raise SystemExit("Fork did not restore the selected workspace.")
        if (repo / "greeting.txt").read_text(encoding="utf-8") != "HELLO!\n":
            raise SystemExit("Fork modified the source workspace.")
        if run("git", "rev-parse", "HEAD", output=True) != original_head:
            raise SystemExit("Fork modified HEAD.")
        verdict = json.loads(run(cli, "explain", session, "--heuristic", "--json", output=True))
        if verdict["source"] != "heuristic":
            raise SystemExit("CPU-only explanation failed.")
        print("Demo passed: imported, reviewed, snapshotted, diffed and forked a synthetic session.")


if __name__ == "__main__":
    main()
