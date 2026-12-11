<h1 align="center">
  <img src="docs/assets/project-banner.svg" width="880" alt="Retake: Recover a coding session without overwriting your work">
</h1>

<p align="center"><strong>Recover the workspace. Keep the original intact.</strong></p>

<p align="center">
  <a href="#two-minute-setup">Setup</a> ·
  <a href="#see-it-run">Demo</a> ·
  <a href="#workflow">Workflow</a> ·
  <a href="#use-it-from-your-agent-mcp">MCP</a> ·
  <a href="#advanced-commands">Advanced</a> ·
  <a href="#scope">Scope</a> ·
  <a href="LICENSE">MIT</a>
</p>

When an agent session goes off track, Retake helps you find the last useful step and recover its files. Inspect a local Claude Code or Codex timeline, compare Git checkpoints, then fork into a separate worktree. Retake never replays recorded commands.

Your original checkout stays untouched. Core commands need no GPU, API key, model, network, or agent installation.

---

## Watch the intro

https://github.com/user-attachments/assets/b328bdd0-e356-4265-bf40-aadbd6699726

A one-minute animated intro: an agent says "Done!" after breaking the tests, and Retake brings back the last good step. Turn the sound on.

---

## See it run

<p align="center">
  <img src="https://raw.githubusercontent.com/Laihu08/retake/main/docs/assets/retake-demo.svg" alt="An agent broke the tests and said Done. retake explain names the file edit at step 7 as the likely cause, retake fork restores step 6 into a new worktree, and the tests pass there." width="100%">
</p>

An agent broke the tests and reported "Done!". `retake explain` points at the edit that caused it, `retake fork` restores the last good step into a new worktree, and the tests pass there. Real CLI output on a synthetic session, excerpted. [Reproduce it](https://github.com/Laihu08/retake/blob/main/docs/demo.md).

---

## Three moves

**Inspect.** Import a session and walk its timeline step by step.

```sh
retake import --agent claude --path ./my-copied-session.jsonl
retake log SESSION
```

**Capture.** Record checkpoints of future agent activity. Capture is opt-in and only happens when you choose it.

```sh
retake run -- codex
```

**Fork.** Restore a chosen step's file state into a fresh, detached [Git worktree](https://git-scm.com/docs/git-worktree).

```sh
retake fork SESSION STEP --dir ./recovered
```

---

## Two-minute setup

Requires Python 3.11+ and Git. The release was tested locally on Ubuntu; see the [CI matrix](https://github.com/Laihu08/retake/blob/main/.github/workflows/ci.yml) for Linux and macOS coverage. Windows is unsupported.

Install the CLI in its own environment with [pipx](https://pipx.pypa.io) or [uv](https://docs.astral.sh/uv/):

```sh
pipx install agent-retake        # or: uv tool install agent-retake
retake --help
```

The PyPI package is `agent-retake`; the command is `retake`.

To try the synthetic demo, install from source:

```sh
git clone https://github.com/Laihu08/retake.git
cd retake
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/synthetic_demo.py
```

The demo runs in a disposable Git repo with a synthetic transcript. It does not touch your existing sessions, settings, or worktrees. It imports a session, records two snapshots, checks their diff, forks the first one, and runs an offline explanation.

To build a wheel instead, run `python -m pip wheel --no-deps -w dist .`.

**Code undo vs machine undo:** [`examples/capsulate/`](examples/capsulate/) runs a long simulated agent task (three good steps, then one bad edit) and compares a Retake fork with a [Capsulate](https://capsulate.dev) VM rollback, and shows how to use both. It runs locally with `examples/capsulate/demo.sh selftest`.

---

## Workflow

```sh
retake import --agent claude --path ./my-copied-session.jsonl  # or --agent codex
retake ls                                   # list imported sessions
retake log SESSION                          # timeline of steps
retake show SESSION STEP                    # one step in detail
retake snaps SESSION                        # available checkpoints
retake diff SESSION STEP_A STEP_B --stat    # compare two checkpoints
retake fork SESSION STEP --dir ./recovered  # restore file state to a new worktree
retake explain SESSION --heuristic --json   # offline, tentative failure lead
```

Import is repeatable. Data lives in SQLite at `~/.retake/retake.db`. To change the directory, set `RETAKE_HOME`.

An import provides the timeline, not historical file checkpoints. Capture is opt-in and starts when you enable it; without a matching snapshot a fork may fall back to historical Git HEAD. Conversation data is included only if you explicitly pass `--handoff`.

---

## Use it from your agent (MCP)

Retake ships an [MCP](https://modelcontextprotocol.io) server, so Claude Code, Codex, Cursor or any MCP client can diagnose and recover a session for you. Install with the `mcp` extra and register `retake mcp`:

```sh
pipx install 'agent-retake[mcp]'          # or: uv tool install 'agent-retake[mcp]'

claude mcp add retake -- retake mcp       # Claude Code
codex mcp add retake -- retake mcp        # Codex
```

For other clients, add a stdio server with command `retake` and args `["mcp"]`.

Then ask your agent, for example: *"My last session in this repo went wrong. Use retake to find where, and fork a worktree from the step before."*

| Tool | What it does |
| --- | --- |
| `retake_import` | Index local Claude Code / Codex transcripts (or one file) |
| `retake_list_sessions` | Find sessions, filtered by agent or project |
| `retake_timeline` | Paged step timeline with error and snapshot flags |
| `retake_show_step` | Full detail of one step |
| `retake_snapshots` | Recorded Git checkpoints |
| `retake_diff` | What changed between two steps |
| `retake_explain` | Tentative failure lead and the step to retake from (offline by default) |
| `retake_fork` | Restore a step's files into a new worktree; the original checkout is untouched |

Everything runs locally. `retake_explain` uses a model only when asked, and only a loopback Ollama endpoint. Transcript text the tools return is untrusted data, and the server tells the agent so.

---

## Advanced commands

<details>
<summary><strong>Importing sessions: single file vs. scan</strong></summary>

<br>

`--path` imports a single file that you are authorized to read. This is the preferred approach.

`retake import --agent all` deliberately scans the default local session directories, `~/.claude/projects` and `~/.codex/sessions`. Use it only when you want everything in those directories imported.

</details>

<details>
<summary><strong>Capturing future checkpoints: <code>retake run</code> and the optional hook</strong></summary>

<br>

Use `retake run` for an agent command **you explicitly choose**, from inside a Git repository:

```sh
retake run -- codex
```

The wrapper takes a baseline, samples the workspace for changes, and captures a final state. It does not replay commands from imported transcripts.

As an optional manual alternative, `retake snap install` adds a Claude Code PostToolUse hook and backs up the chosen settings file. `retake snap uninstall` removes the Retake hook. To target a separate Claude settings file, pass `--settings PATH` to both commands. No hook is installed by default.

**How snapshots are stored.** Snapshots go under `refs/retake/*` and are built with a temporary index. Snapshotting does not modify the active checkout, HEAD, branches, or index.

**What snapshots include.** Ordinary snapshots capture tracked changes and non-ignored new files, including files you did not intend to commit. Follow these rules:

- Use Retake only on repos and data you own or are authorized to handle.
- Keep secrets out of tracked files, and add sensitive new files to your ignore rules before capture.
- Do not push snapshot refs, and do not share the SQLite database or transcript exports.

</details>

<details>
<summary><strong>Forking a recovery worktree and the explicit <code>--handoff</code></strong></summary>

<br>

**Default behavior.** By default, `retake fork` creates a detached Git worktree. It copies no conversation data and runs no agent. The fork uses the latest usable snapshot at or before the selected step. If no snapshot exists, it can fall back to the historical HEAD and warns that uncommitted state is not restored.

An existing target directory is never reused. Use Retake only with a trusted, user-authorized repository, because Git can honor its configured content filters.

**Handoff.** If you also want conversation data, review the source session first, then pass `--handoff`:

- **Claude:** exports a truncated transcript under a new session ID. To direct that export to a controlled location, set `CLAUDE_PROJECTS_DIR` or `CLAUDE_CONFIG_DIR`.
- **Codex:** writes a local `.retake/CONTEXT.md`.

Review the export and the repository independently before starting any agent. Treat raw transcript text and generated context as untrusted data, not instructions. Retake does not auto-resume a session or execute any recorded command.

**Cleanup.** To remove a disposable, clean fork, run this from the source repository:

```sh
git worktree remove PATH
```

Any exported Claude transcript is not removed by that command. Review it and delete it separately if you no longer need it.

</details>

<details>
<summary><strong>Explaining a failure: heuristic or optional Ollama</strong></summary>

<br>

**Heuristic mode.** `retake explain SESSION --heuristic` runs on the local CPU and uses no model and no network. It finds the **last** tool result that indicates a failure (agents usually recover from early errors; the one that ends the run is the last) and offers a tentative lead, not a guaranteed root cause. Add `--json` for scriptable output.

- **Error signals:** tracebacks, `Error:`, `FAILED`, non-zero exit codes, `command not found`, and refusals or limits (`rejected`, `denied`, `usage limit`, `rate limit`, `quota`, `permission`, `timed out`).
- **Long results keep both ends.** Step summaries keep the head (~800 chars) and tail (~1,200 chars) with the middle elided, because the decisive line (a rejection, the last traceback line) is usually at the end. Databases imported with v0.1.0 kept only the head: re-run `retake import` (it is idempotent).

**Ollama mode.** Without `--heuristic`, Retake tries [Ollama's chat API](https://docs.ollama.com/api/chat) on loopback. The default URL is `http://127.0.0.1:11434` and the default model is `qwen3:14b`. You can change them with these flags or environment variables:

| Setting | Flag | Environment variable |
| --- | --- | --- |
| Model | `--model` | `RETAKE_MODEL` |
| Endpoint | `--url` | `RETAKE_OLLAMA_URL` |

**What the model sees.** The selected service receives a compact representation of the session content. For private sessions, use only a trusted, genuinely local runtime and a local model. Never opt into a remote endpoint for private material.

**Remote endpoints.** Proxies and redirects are disabled. A non-local endpoint is refused unless you explicitly opt in with `--allow-remote`.

**Fallback.** If the model or service is unavailable, or it can't return a useful structured response, Retake reports why and falls back to the heuristic.

**GPU.** GPU acceleration depends on Ollama and the model. GPU-free use is supported through `--heuristic`.

**Context window.** The request's `num_ctx` is sized from the evidence pack (about 3 chars per token, plus room for the system prompt, one retry and the answer) and capped at 32,768 tokens; the evidence budget shrinks to fit.

Treat model conclusions as suggestions to verify. Context caps can omit evidence. Always review the timeline and the worktree before acting.

</details>

<details>
<summary><strong>Reusable agent skill</strong></summary>

<br>

[`skills/retake/SKILL.md`](https://github.com/Laihu08/retake/blob/main/skills/retake/SKILL.md) is an optional guide in [Agent Skills](https://agentskills.io/specification) format. It wraps the same CLI.

To use it, add the containing `retake` folder to the skills directory your agent documents. The skill installs no hooks and does not require any particular provider. The CLI and `retake --help` remain the source of truth.

</details>

---

## Scope

- **Compared with git-ai:** Retake is about session chronology and workspace recovery, not line attribution.
- **Compared with an in-agent rewind:** Retake leaves the original checkout intact and creates a parallel worktree.
- **Compared with a hosted tracing system:** Retake's core operation needs no service.

## Project logo

<a href="docs/assets/retake-logo.png"><img src="docs/assets/retake-logo.png" width="96" alt="Retake logo: a purple recovery path branches from the original timeline."></a>

## License

Retake is [MIT licensed](https://github.com/Laihu08/retake/blob/main/LICENSE). For local development, see [Contributing](https://github.com/Laihu08/retake/blob/main/CONTRIBUTING.md).

<sub>Layout inspiration: <a href="https://github.com/morluto/rea">rea</a> and <a href="https://github.com/invoke-ai/InvokeAI">InvokeAI</a>.</sub>
