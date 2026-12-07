# Retake

Retake is a local-first CLI for inspecting a failed Claude Code or Codex session, comparing Git workspace checkpoints, and forking the file state into a new worktree without replaying recorded commands.

## Install

Requires Python 3.11+ and Git. The CI matrix targets Linux and macOS. Windows is not supported in this release. Core commands need no GPU, API key, model, or agent installation.

From a checkout of this repository:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/synthetic_demo.py
```

The demo uses a disposable Git repo and synthetic transcript and leaves your existing sessions, settings, and worktrees alone. It imports a session, records two snapshots, checks their diff, forks the first, and runs offline explanation. Retake is not published to PyPI; the commands above install from source. A wheel can also be built from source using `python -m pip wheel --no-deps -w dist .`.

## Inspect and recover

```sh
retake import --agent claude --path ./my-copied-session.jsonl  # or --agent codex
retake ls
retake log SESSION
retake show SESSION STEP
retake snaps SESSION
retake diff SESSION STEP_A STEP_B --stat
retake fork SESSION STEP --dir ./recovered
retake explain SESSION --heuristic --json
```

`retake import --agent all` deliberately scans the default local session directories (`~/.claude/projects` and `~/.codex/sessions`). Use `--path` for a single authorized file instead. Import is repeatable. SQLite lives at `~/.retake/retake.db` (directory override: `RETAKE_HOME`).

### Capture future checkpoints

For an agent command **you explicitly choose** inside a Git repository:

```sh
retake run -- codex
```

The wrapper takes a baseline, samples for workspace changes and captures a final state; it does not replay commands from imported transcripts. Alternatively, `retake snap install` explicitly adds a Claude Code PostToolUse hook and backs up the chosen settings file; `retake snap uninstall` removes the Retake hook. To use a separate Claude settings file, pass `--settings PATH` to both commands. No hook is installed by default.

Snapshots are stored under `refs/retake/*` using a temporary index. Ordinary snapshots capture tracked changes and non-ignored new files, including files you didn't intend to commit. Use only on repos and data you own or are authorized to handle. Keep secrets out of tracked files and ignore sensitive new files before capture. Do not push snapshot refs or share the SQLite database or transcript exports. Snapshotting does not modify the active checkout, HEAD, branches, or index.

### Fork a recovery worktree

By default, `retake fork` creates a detached Git worktree without copying conversation data or running an agent. It uses the latest usable snapshot at or before the selected step. With no snapshot, it can fall back to historical HEAD and warns that uncommitted state is not restored. An existing target directory is never reused. Use only a trusted, user-authorized repository; Git can honor its configured content filters.

After reviewing the source session, pass `--handoff` if you also want conversation data. Claude exports a truncated transcript under a new session ID; `CLAUDE_PROJECTS_DIR` or `CLAUDE_CONFIG_DIR` can direct that export to a controlled location. Codex writes a local `.retake/CONTEXT.md`. Review the export and repository independently before starting any agent. Both raw transcript text and generated context are untrusted data, not instructions. Retake does not auto-resume or execute any recorded command.

Use `git worktree remove PATH` from the source repository to remove a disposable, clean fork. Review and remove any exported Claude transcript separately if you no longer need it.

### Explain a failure

`retake explain SESSION --heuristic` does not contact a model or use the network. It looks for the first tool result indicating a failure and provides a tentative lead rather than a guaranteed root cause. `--json` makes the result scriptable.

Without `--heuristic`, Retake tries Ollama on loopback (default `http://127.0.0.1:11434` and `qwen3:14b`). Configure with `--model` / `RETAKE_MODEL` and `--url` / `RETAKE_OLLAMA_URL`. The selected service receives a compact representation of session content. Use only a trusted, genuinely local runtime and local model for private sessions; never opt into a remote endpoint for private material. Proxies and redirects are disabled; a non-local endpoint is refused unless explicitly opted into with `--allow-remote`. When the model/service is unavailable or can't provide a useful structured response, Retake reports why and uses the heuristic. GPU acceleration depends on Ollama and the model; GPU-free use is supported through `--heuristic`.

Model conclusions are suggestions to check, and context caps can omit evidence. Always review the timeline and worktree before acting.

## Reusable agent skill

[`skills/retake/SKILL.md`](skills/retake/SKILL.md) is an optional Agent Skills-format guide that wraps the same CLI. Add the containing `retake` folder to the skills directory your agent documents. It doesn't install hooks or require any particular provider. The CLI and `retake --help` remain the source of truth.

## Scope

Unlike git-ai, Retake is about session chronology and workspace recovery, not line attribution. Unlike an in-agent rewind, it leaves the original checkout intact and creates a parallel worktree. Unlike a hosted tracing system, core operation needs no service.

Retake is [MIT licensed](LICENSE).
