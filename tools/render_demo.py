"""Render docs/assets/retake-demo.svg from a real, scripted Retake run.

Every line in the animation is actual output of the installed `retake` CLI,
run against a synthetic Claude Code session in a throwaway Git repository.
Nothing touches real sessions, settings or projects.

    python tools/render_demo.py            # writes docs/assets/retake-demo.svg
    python tools/render_demo.py --print    # only print the captured transcript
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "retake-demo.svg"
SESSION = "5e55a0de-0000-4000-8000-00000000demo"

APP_GOOD = '''def fetch(url, retries=3):
    for attempt in range(retries):
        try:
            return get(url)
        except TimeoutError:
            if attempt == retries - 1:
                raise


def get(url):
    return f"200 {url}"
'''
APP_BROKEN = '''def fetch(url, retries=3, backoff=retry_backoff()):
    ...
'''
TEST = '''from app import fetch

assert fetch("example.invalid") == "200 example.invalid"
print("tests passed")
'''


def _rec(kind, uid, parent, sec, content, cwd):
    return {
        "type": kind, "uuid": uid, "parentUuid": parent, "sessionId": SESSION,
        "cwd": str(cwd), "isSidechain": False,
        "timestamp": f"2026-12-08T09:14:{sec:02d}Z",
        "message": {"role": kind, "content": content},
    }


def transcript(repo: Path) -> list[dict]:
    app = str(repo / "app.py")
    return [
        _rec("user", "u1", None, 1, "Add retries with backoff to fetch()", repo),
        _rec("assistant", "a1", "u1", 3, [
            {"type": "text", "text": "I'll add retries first."},
            {"type": "tool_use", "id": "t1", "name": "Write",
             "input": {"file_path": app, "content": APP_GOOD}},
        ], repo),
        _rec("user", "r1", "a1", 4, [{"type": "tool_result", "tool_use_id": "t1",
                                       "content": "File written"}], repo),
        _rec("assistant", "a2", "r1", 9, [
            {"type": "tool_use", "id": "t2", "name": "Bash",
             "input": {"command": "python test_app.py"}},
        ], repo),
        _rec("user", "r2", "a2", 10, [{"type": "tool_result", "tool_use_id": "t2",
                                        "content": "tests passed"}], repo),
        _rec("assistant", "a3", "r2", 21, [
            {"type": "text", "text": "Now the backoff."},
            {"type": "tool_use", "id": "t3", "name": "Write",
             "input": {"file_path": app, "content": APP_BROKEN}},
        ], repo),
        _rec("user", "r3", "a3", 22, [{"type": "tool_result", "tool_use_id": "t3",
                                        "content": "File written"}], repo),
        _rec("assistant", "a4", "r3", 30, [
            {"type": "tool_use", "id": "t4", "name": "Bash",
             "input": {"command": "python test_app.py"}},
        ], repo),
        _rec("user", "r4", "a4", 31, [{"type": "tool_result", "tool_use_id": "t4", "is_error": True,
                                        "content": "Traceback (most recent call last):\n"
                                                   "  File \"test_app.py\", line 1\n"
                                                   "NameError: name 'retry_backoff' is not defined\n"
                                                   "Exit code 1"}], repo),
        _rec("assistant", "a5", "r4", 40, [{"type": "text", "text": "Done! fetch() now retries with backoff."}], repo),
    ]


def capture() -> list[tuple[str, str]]:
    """Run the scenario; return [(command, output)] with paths prettified."""
    cli = shutil.which("retake")
    if cli is None:
        raise SystemExit("Install Retake into the active environment first.")
    with tempfile.TemporaryDirectory(prefix="retake-demo-") as tmp:
        root = Path(tmp)
        repo = root / "api"
        repo.mkdir()
        env = os.environ | {
            "RETAKE_HOME": str(root / "home"), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": str(root / "gitconfig"), "NO_COLOR": "1",
            "COLUMNS": "84", "TERM": "dumb", "TZ": "UTC",
            "HOME": str(root / "home"),
        }

        def sh(*argv, cwd=repo, input=None) -> str:
            proc = subprocess.run(argv, cwd=cwd, env=env, input=input, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            return proc.stdout

        sh("git", "init", "-q")
        (repo / "app.py").write_text("def fetch(url):\n    return get(url)\n", encoding="utf-8")
        (repo / "test_app.py").write_text(TEST, encoding="utf-8")
        sh("git", "add", ".")
        sh("git", "-c", "user.name=Demo", "-c", "user.email=demo@example.invalid",
           "commit", "-qm", "baseline")

        # Replay the agent's file edits with the PostToolUse hook, as Claude Code would.
        for tool, content in (("t1", APP_GOOD), ("t2", None), ("t3", APP_BROKEN), ("t4", None)):
            if content is not None:
                (repo / "app.py").write_text(content, encoding="utf-8")
            packet = {"session_id": SESSION, "cwd": str(repo), "tool_use_id": tool,
                      "tool_name": "Write" if content else "Bash"}
            sh(cli, "snap", "record", input=json.dumps(packet))
        src = root / "session.jsonl"
        src.write_text("".join(json.dumps(r) + "\n" for r in transcript(repo)), encoding="utf-8")

        steps: list[tuple[str, str]] = []

        def show(display: str, *argv, cwd=repo) -> str:
            out = sh(*argv, cwd=cwd)
            out = out.replace(str(root), "~").rstrip("\n")
            steps.append((display, out))
            return out

        show("python test_app.py      # the agent said \"Done!\"", sys.executable, "test_app.py")
        show("retake import --agent claude --path session.jsonl",
             cli, "import", "--agent", "claude", "--path", str(src))
        explain = json.loads(sh(cli, "explain", SESSION[:8], "--heuristic", "--json"))
        show("retake explain 5e55a0de --heuristic", cli, "explain", SESSION[:8], "--heuristic")
        step = str(explain["retake_from_step"])
        show(f"retake fork 5e55a0de {step} --dir ../api-fixed",
             cli, "fork", SESSION[:8], step, "--dir", str(root / "api-fixed"))
        fixed = show("cd ../api-fixed && python test_app.py", sys.executable, "test_app.py",
                     cwd=root / "api-fixed")
        # The demo must stay true: explain blames the broken edit and the fork fixes it.
        if explain["suspect_step"] != 7 or fixed != "tests passed":
            raise SystemExit(f"demo story broke: suspect={explain['suspect_step']} fixed={fixed!r}")
        if "NameError" not in (repo / "app.py").read_text() + sh(sys.executable, "test_app.py"):
            raise SystemExit("demo story broke: the original checkout changed")
        return steps


# ------------------------------------------------------------------ SVG

W, PAD, LH, FS, TOP = 900, 22, 19, 13.5, 52
BG, FG, DIM, PROMPT, CMD, ERR, OK = "#0b1220", "#d7e0ea", "#7d8a9c", "#6ee7b7", "#e6edf3", "#fca5a5", "#86efac"


def _color(line: str) -> str:
    if re.match(r"\s*(Traceback|\w*Error:|FAILED)", line):
        return ERR
    if re.search(r"tests passed|Worktree:|Snapshot:", line):
        return OK
    if line.lstrip().startswith("retake fork "):
        return PROMPT
    return FG


def _unbox(line: str) -> str:
    """Drop rich panel borders: box glyph widths differ between fonts."""
    stripped = line.strip()
    if stripped[:1] in {"╭", "╰"}:
        return "── " + stripped.strip("╭╮╰╯─ ") + " ──"
    if stripped.startswith("│") and stripped.endswith("│"):
        return "  " + stripped[1:-1].strip()
    return line


def excerpt(output: str) -> str:
    """Shorten for the animation: traceback head + last line, no evidence table."""
    lines = output.splitlines()
    if lines and lines[0].startswith("Traceback"):
        return "\n".join([lines[0], "  …", lines[-1]])
    kept, skipping = [], False
    for line in lines:
        if line.strip() == "Evidence steps":
            skipping = True
            continue
        if skipping:
            skipping = not line.startswith("└")
            continue
        kept.append(_unbox(line))
    return "\n".join(kept)


def render(steps: list[tuple[str, str]]) -> str:
    lines: list[tuple[str, str, float]] = []  # (kind, text, appear_at seconds)
    t = 0.6
    steps = [(command, excerpt(output)) for command, output in steps]
    for command, output in steps:
        lines.append(("cmd", command, t))
        t += 0.9 + len(command) * 0.018
        for out in output.splitlines():
            lines.append(("out", out, t))
            t += 0.06
        t += 1.3
        if (command, output) != steps[-1]:
            lines.append(("gap", "", t))
    total = t + 3.0
    height = TOP + LH * len(lines) + PAD
    css, body = [], []
    for i, (kind, text, at) in enumerate(lines):
        if kind == "gap":
            continue
        start = at / total * 100
        css.append(
            f"@keyframes k{i}{{0%,{start:.2f}%{{opacity:0}}{min(start + 0.4, 99):.2f}%,97%{{opacity:1}}100%{{opacity:0}}}}"
            f".l{i}{{animation:k{i} {total:.1f}s linear infinite;opacity:0}}"
        )
        y = TOP + LH * i
        esc = html.escape(text)
        if kind == "cmd":
            command, _, comment = esc.partition("      #")
            span = f'<tspan fill="{PROMPT}">$ </tspan><tspan fill="{CMD}">{command}</tspan>'
            if comment:
                span += f'<tspan fill="{DIM}">      #{comment}</tspan>'
            body.append(f'<text class="l{i}" x="{PAD}" y="{y}" font-weight="600">{span}</text>')
        else:
            body.append(f'<text class="l{i}" x="{PAD}" y="{y}" fill="{_color(text)}">{esc}</text>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" aria-label="Retake demo: an agent broke the tests and said Done; retake explain finds the failing step, retake fork restores the last good step into a new worktree, and the tests pass again.">
<style>text{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;font-size:{FS}px;white-space:pre}}{"".join(css)}</style>
<rect width="{W}" height="{height}" rx="12" fill="{BG}"/>
<rect width="{W}" height="34" rx="12" fill="#16213a"/><rect y="22" width="{W}" height="12" fill="#16213a"/>
<circle cx="22" cy="17" r="6" fill="#f87171"/><circle cx="42" cy="17" r="6" fill="#fbbf24"/><circle cx="62" cy="17" r="6" fill="#34d399"/>
<text x="84" y="22" fill="{DIM}">retake · real CLI output (excerpted) · synthetic session</text>
{chr(10).join(body)}
</svg>
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--print", action="store_true", help="print the transcript only")
    args = parser.parse_args()
    steps = capture()
    if args.print:
        for command, output in steps:
            print(f"$ {command}\n{output}\n")
        return
    OUT.write_text(render(steps), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
