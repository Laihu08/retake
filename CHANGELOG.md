# Changelog

## 0.2.1 — 2026-12-11

### Added
- `examples/capsulate/`: code undo (Retake fork) vs machine undo (Capsulate rollback) on a long simulated agent task, with a self-test run in CI and the results of a real Capsulate run.

### Fixed
- `retake explain` heuristic: a call that only writes outside the project (`echo ... > ~/notes.txt`, `../`, `$HOME/...`) no longer counts as "the file edit" behind a failing check, so the real code edit is blamed and "retake from" points before it (#8).
- Files written through a symlinked spelling of the project folder (macOS `/var` → `/private/var`) are recorded relative to the project, not as `../../private/...`.

## 0.2.0 — 2026-12-08

### Added
- `retake mcp`: an MCP server (stdio) with eight tools, so Claude Code, Codex, Cursor and other MCP clients can import, inspect, explain, diff and fork sessions. Install with `pipx install 'agent-retake[mcp]'`.
- Animated README demo rendered from real CLI output (`tools/render_demo.py`).

### Fixed
- `retake explain` heuristic: when a check that changes no files (tests, a build) fails, blame the nearest earlier file edit instead of the check, unless the same check already passed after that edit. Previously "retake from" pointed just before the test run, so the fork restored the broken edit.
- `retake fork --handoff` for Codex works when the repository commits its own `.retake/` directory (writes `.retake-handoff/`).

## 0.1.1 — 2026-12-08

PyPI packaging and release workflow (package name `agent-retake`).

### Fixed
- `retake explain` blames the **last** tool error instead of the first; agents usually recover from early errors.
- Long tool results keep their head and tail, so a decisive last line (a usage-limit rejection, the final traceback line) is no longer cut off. Databases imported with 0.1.0 kept only the head: re-run `retake import`.
- New error signals: `rejected`, `denied`, usage/rate limit, `quota`, `permission`, `timed out`.
- Ollama `num_ctx` is sized from the evidence and capped at 32,768 tokens.
- `retake snap record` never hangs on a hook stdin that is not closed (2 s deadline).
- `retake log` and `retake snaps` show local time.
- `retake fork` without snapshots falls back to the last commit before the session start when the git reflog no longer reaches it.

## 0.1.0 — 2026-12-08

Initial release: import Claude Code and Codex sessions, timeline, Git snapshots, `fork`, `diff`, `explain`.
