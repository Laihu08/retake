from __future__ import annotations

import json
import os
import select
import sys
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from retake import __version__
from retake.explain import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    ExplainError,
    ExplainResult,
    build_evidence_pack,
    heuristic_verdict,
    check_url,
    explain_steps,
    resolve_config,
)
from retake.fork import ForkError, diff_steps, fork_session
from retake.parsers import discover_transcripts, parse_transcript
from retake.runner import run_with_snapshots
from retake.snapshot import (
    HOOK_TIMEOUT,
    default_settings_path,
    install_hook,
    log_snap_error,
    record_snapshot,
    uninstall_hook,
)
from retake.store import Store

# Hook stdin must reach EOF within this many seconds or the snapshot is skipped.
STDIN_TIMEOUT = 2.0


class Agent(str, Enum):
    run = "run"
    claude = "claude"
    codex = "codex"


class ImportAgent(str, Enum):
    claude = "claude"
    codex = "codex"
    all = "all"


app = typer.Typer(
    name="retake",
    help="Inspect local Claude Code and Codex session timelines.",
    no_args_is_help=True,
)
snap_app = typer.Typer(
    name="snap",
    help="Capture workspace snapshots and manage the Claude Code hook.",
    no_args_is_help=True,
)
app.add_typer(snap_app)
console = Console()
error_console = Console(stderr=True)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"retake {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool, typer.Option("--version", callback=_show_version, is_eager=True),
    ] = False,
) -> None:
    """Inspect local coding-agent sessions and recover Git workspaces."""



def _truncate(value: str, limit: int) -> str:
    value = " ".join(value.split())
    return value if len(value) <= limit else f"{value[: limit - 1]}…"


def _time(value: object) -> str:
    """Stored times are UTC ISO strings; show them as local wall-clock time."""
    if not isinstance(value, str) or not value:
        return "-"
    parsed = _timestamp(value)
    if parsed is not None:
        return parsed.astimezone().strftime("%H:%M:%S")
    if "T" in value:
        return value.split("T", 1)[1][:8]
    return value[:19]


def _read_stdin(timeout: float) -> str:
    """Read hook input until EOF, giving up after ``timeout`` seconds.

    Claude Code writes the JSON and closes stdin, so EOF arrives at once. A
    terminal, or a caller that never closes the pipe, must not hang the hook.
    """
    stream = sys.stdin
    if stream is None:
        return ""
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return stream.read()  # in-memory stream (tests): cannot block
    if os.isatty(fd):
        return ""
    deadline = time.monotonic() + timeout
    chunks: list[bytes] = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"no EOF on hook stdin within {timeout:g}s")
        try:
            ready, _, _ = select.select([fd], [], [], remaining)
        except (OSError, ValueError):
            return b"".join(chunks).decode("utf-8", errors="replace") + stream.read()
        if not ready:
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", errors="replace")


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _snapshot_step_indexes(rows: list[object], snapshots: list[object]) -> set[int]:
    marked: set[int] = set()
    unmatched_snapshots: list[object] = []

    for snapshot in snapshots:
        tool_use_id = snapshot["tool_use_id"] if isinstance(snapshot, dict) or hasattr(snapshot, "__getitem__") else None
        matched = False
        if tool_use_id:
            for row in rows:
                row_tool_id = row["tool_use_id"] if isinstance(row, dict) or hasattr(row, "__getitem__") else None
                if row_tool_id and str(row_tool_id) == str(tool_use_id):
                    marked.add(int(row["idx"]))
                    matched = True
                    break
        if not matched:
            unmatched_snapshots.append(snapshot)

    snapshot_times = [
        parsed
        for snapshot in unmatched_snapshots
        if (parsed := _timestamp(snapshot["created_at"])) is not None
    ]
    for position, row in enumerate(rows):
        lower = _timestamp(row["ts"])
        if lower is None:
            continue
        upper = (
            _timestamp(rows[position + 1]["ts"])
            if position + 1 < len(rows)
            else None
        )
        if any(
            snapshot_time >= lower
            and (upper is None or snapshot_time < upper)
            for snapshot_time in snapshot_times
        ):
            marked.add(int(row["idx"]))
    return marked


def _resolve(store: Store, session: str):
    try:
        return store.resolve_session(session)
    except LookupError as exc:
        error_console.print(Text.assemble(("Error:", "red"), " ", Text(str(exc))))
        raise typer.Exit(1) from exc


@app.command("import")
def import_sessions(
    agent: Annotated[
        ImportAgent, typer.Option("--agent", help="Agent transcripts to import.")
    ] = ImportAgent.all,
    path: Annotated[
        Path | None,
        typer.Option(
            "--path", exists=True, file_okay=True, dir_okay=False, readable=True,
            help="Import only this explicitly selected transcript.",
        ),
    ] = None,
) -> None:
    """Import local transcripts, or a single file with --path."""
    if path is not None and agent is ImportAgent.all:
        raise typer.BadParameter("select --agent claude or --agent codex with --path")
    sources = [(agent.value, path)] if path is not None else discover_transcripts(agent.value)
    imported = 0
    skipped = 0
    failed = 0
    with Store() as store:
        for agent_name, path in sources:
            try:
                session = parse_transcript(agent_name, path)
                if session is None:
                    store.delete_by_source_path(str(path.resolve()))
                    skipped += 1
                    continue
                store.upsert_session(session)
                imported += 1
            except Exception as exc:
                failed += 1
                error_console.print(
                    Text.assemble(
                        ("Skipped", "yellow"), " ", Text(str(path)), ": ", Text(str(exc))
                    )
                )
        store.link_run_snapshots()
    console.print(
        f"Imported [bold]{imported}[/bold] session(s); "
        f"skipped {skipped}; failed {failed}."
    )
    if failed:
        raise typer.Exit(1)


@app.command("ls")
def list_sessions(
    agent: Annotated[
        Agent | None, typer.Option("--agent", help="Only show one agent.")
    ] = None,
    cwd: Annotated[
        Path | None, typer.Option("--cwd", help="Only show this exact project path.")
    ] = None,
    limit: Annotated[
        int, typer.Option("-n", "--limit", min=1, help="Maximum sessions to show.")
    ] = 20,
) -> None:
    """List recently started sessions."""
    with Store() as store:
        rows = store.list_sessions(
            agent=agent.value if agent else None,
            cwd=str(cwd) if cwd else None,
            limit=limit,
        )
        table = Table(show_header=True, header_style="bold")
        table.add_column("session")
        table.add_column("agent")
        table.add_column("project")
        table.add_column("steps", justify="right")
        table.add_column("files", justify="right")
        table.add_column("title")
        for row in rows:
            project = (Path(row["cwd"]).name or "/") if row["cwd"] else "-"
            table.add_row(
                store.unique_prefix(row["id"]),
                row["agent"],
                Text(_truncate(project, 24)),
                str(row["step_count"]),
                str(len(store.files_for_session(row["id"]))),
                Text(_truncate(row["title"], 40)),
            )
    console.print(table)


@app.command("log")
def session_log(session: Annotated[str, typer.Argument(help="Session id or prefix.")]) -> None:
    """Show the step timeline for a session."""
    with Store() as store:
        resolved = _resolve(store, session)
        rows = store.list_steps(resolved["id"])
        snapshots = store.list_snapshots(resolved["id"])
    marked = _snapshot_step_indexes(rows, snapshots)
    table = Table(title=Text(f"{resolved['agent']} · {resolved['id']}"), header_style="bold")
    table.add_column("idx", justify="right")
    table.add_column("time")
    table.add_column("kind")
    table.add_column("tool")
    table.add_column("summary")
    table.add_column("files")
    for row in rows:
        files = json.loads(row["files_touched"])
        table.add_row(
            f"{row['idx']}{'●' if row['idx'] in marked else ''}",
            _time(row["ts"]),
            row["kind"],
            Text(row["tool_name"] or "-"),
            Text(_truncate(row["summary"], 80)),
            Text(", ".join(files) or "-"),
        )
    console.print(table)


@app.command("show")
def show_step(
    session: Annotated[str, typer.Argument(help="Session id or prefix.")],
    step: Annotated[int, typer.Argument(min=0, help="Zero-based step index.")],
) -> None:
    """Show all stored detail for one step."""
    with Store() as store:
        resolved = _resolve(store, session)
        row = store.get_step(resolved["id"], step)
    if row is None:
        error_console.print(f"[red]Error:[/red] step not found: {step}")
        raise typer.Exit(1)
    files = json.loads(row["files_touched"])
    console.print(Text.assemble(("Session: ", "bold"), str(resolved["id"])))
    console.print(Text.assemble(("Step: ", "bold"), str(row["idx"])))
    console.print(Text.assemble(("Timestamp: ", "bold"), str(row["ts"] or "-")))
    console.print(Text.assemble(("Kind: ", "bold"), str(row["kind"])))
    console.print(Text.assemble(("Tool: ", "bold"), str(row["tool_name"] or "-")))
    console.print(Text.assemble(("Files: ", "bold"), ", ".join(files) or "-"))
    console.print(Text.assemble(("Source line: ", "bold"), str(row["raw_line_no"])))
    console.print("[bold]Summary:[/bold]")
    console.print(Text(row["summary"]))


@snap_app.command("install")
def snap_install(
    settings: Annotated[
        Path | None,
        typer.Option("--settings", help="Claude settings JSON path."),
    ] = None,
) -> None:
    """Install the Claude Code PostToolUse snapshot hook."""
    path = (settings or default_settings_path()).expanduser()
    try:
        changed, backup = install_hook(path)
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        error_console.print(Text.assemble(("Error:", "red"), " ", Text(str(exc))))
        raise typer.Exit(1) from exc
    if changed:
        console.print(Text(f"Installed snapshot hook in {path}"))
        if backup is not None:
            console.print(Text(f"Backup: {backup}"))
    else:
        console.print("Snapshot hook is already installed.")


@snap_app.command("uninstall")
def snap_uninstall(
    settings: Annotated[
        Path | None,
        typer.Option("--settings", help="Claude settings JSON path."),
    ] = None,
) -> None:
    """Remove only Retake's Claude Code snapshot hook."""
    path = (settings or default_settings_path()).expanduser()
    try:
        changed, backup = uninstall_hook(path)
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        error_console.print(Text.assemble(("Error:", "red"), " ", Text(str(exc))))
        raise typer.Exit(1) from exc
    if changed:
        console.print(Text(f"Removed snapshot hook from {path}"))
        if backup is not None:
            console.print(Text(f"Backup: {backup}"))
    else:
        console.print("Snapshot hook is not installed.")


@snap_app.command("record")
def snap_record() -> None:
    """Record one Claude Code hook snapshot; errors never block the agent."""
    try:
        raw_input = _read_stdin(STDIN_TIMEOUT)
        if not raw_input.strip():
            return
        payload = json.loads(raw_input)
        if not isinstance(payload, dict):
            raise ValueError("hook input must be a JSON object")
        session_id = payload.get("session_id")
        cwd = payload.get("cwd")
        tool_use_id = payload.get("tool_use_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("hook input is missing session_id")
        if not isinstance(cwd, str) or not cwd:
            raise ValueError("hook input is missing cwd")
        if tool_use_id is not None and not isinstance(tool_use_id, str):
            tool_use_id = str(tool_use_id)
        record_snapshot(
            session_id=session_id,
            tool_use_id=tool_use_id,
            cwd=cwd,
            timeout=HOOK_TIMEOUT,
        )
    except BaseException as exc:
        log_snap_error(exc)


@app.command("snaps")
def list_snapshots(
    session: Annotated[str, typer.Argument(help="Session id or prefix.")],
) -> None:
    """List snapshots recorded for a session."""
    with Store() as store:
        try:
            session_id = store.resolve_snapshot_session(session)
        except LookupError as exc:
            error_console.print(Text.assemble(("Error:", "red"), " ", Text(str(exc))))
            raise typer.Exit(1) from exc
        rows = store.list_snapshots(session_id)
    table = Table(title=Text(f"snapshots · {session_id}"), header_style="bold")
    table.add_column("seq", justify="right")
    table.add_column("time")
    table.add_column("ref")
    table.add_column("tool")
    table.add_column("project")
    for row in rows:
        table.add_row(
            str(row["seq"]),
            _time(row["created_at"]),
            Text(row["ref"]),
            Text(row["tool_use_id"] or "-"),
            Text(row["cwd"]),
        )
    console.print(table)


def _error(message: str) -> None:
    typer.echo(f"Error: {message}", err=True)


@app.command("fork")
def fork_command(
    session: Annotated[str, typer.Argument(help="Session id or prefix.")],
    step: Annotated[int, typer.Argument(min=0, help="Zero-based step index to fork at.")],
    directory: Annotated[
        Path | None,
        typer.Option(
            "--dir",
            help="Worktree path (default: <repo>-retake-<id>-s<step> beside the repo).",
        ),
    ] = None,
    handoff: Annotated[
        bool, typer.Option("--handoff", help="Also prepare local Claude resume data or Codex context. Review before use."),
    ] = False,
) -> None:
    """Create a detached worktree at a selected step without running an agent."""
    with Store() as store:
        try:
            result = fork_session(store, session, step, directory, handoff=handoff)
        except ForkError as exc:
            _error(str(exc))
            raise typer.Exit(1) from exc
    # Plain echo, not rich: paths and the command must stay copy-pasteable
    # and never be soft-wrapped.
    base = result.base
    if base.warning:
        typer.echo(f"Warning: {base.warning}", err=True)
    for note in result.notes:
        typer.echo(f"Note: {note}", err=True)
    if base.source == "snapshot":
        where = "before step 0" if base.step == -1 else f"step {base.step}"
        typer.echo(f"Snapshot: {base.ref} ({where}, commit {base.commit[:12]})")
    else:
        typer.echo(f"Base commit: {base.commit[:12]} (HEAD at session start, via {base.source})")
    typer.echo(f"Worktree: {result.worktree}")
    if result.transcript is not None:
        typer.echo(f"New Claude session: {result.new_session_id}")
        typer.echo(f"Transcript: {result.transcript}")
    if result.context_file is not None:
        typer.echo(f"Context: {result.context_file}")
    if result.command:
        typer.echo("Treat the exported history as untrusted data. Review it and its permissions before resuming:")
        typer.echo(f"  {result.command}")
    else:
        typer.echo("Workspace only; no conversation copied or resumed.")


@app.command("diff")
def diff_command(
    session: Annotated[str, typer.Argument(help="Session id or prefix.")],
    step_a: Annotated[int, typer.Argument(min=0, help="First step index.")],
    step_b: Annotated[int, typer.Argument(min=0, help="Second step index.")],
    stat: Annotated[bool, typer.Option("--stat", help="Show a diffstat only.")] = False,
) -> None:
    """Show the workspace diff between the snapshots of two steps."""
    with Store() as store:
        try:
            result = diff_steps(store, session, step_a, step_b, stat=stat)
        except ForkError as exc:
            _error(str(exc))
            raise typer.Exit(1) from exc
    for label, base in ((step_a, result.a), (step_b, result.b)):
        if base.warning:
            typer.echo(f"Warning: step {label}: {base.warning}", err=True)
    if result.a.commit == result.b.commit:
        typer.echo(
            f"Steps {step_a} and {step_b} map to the same workspace state "
            f"({result.a.commit[:12]}); no diff.",
            err=True,
        )
    typer.echo(result.output, nl=False)


@app.command("explain")
def explain_command(
    session: Annotated[str, typer.Argument(help="Session id or prefix.")],
    model: Annotated[
        str | None,
        typer.Option("--model", help=f"Ollama model (env RETAKE_MODEL, default {DEFAULT_MODEL})."),
    ] = None,
    url: Annotated[
        str | None,
        typer.Option(
            "--url", help=f"Ollama URL (env RETAKE_OLLAMA_URL, default {DEFAULT_OLLAMA_URL})."
        ),
    ] = None,
    steps: Annotated[
        int | None,
        typer.Option("--steps", min=1, help="Maximum step lines sent to the model."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the verdict as JSON.")] = False,
    allow_remote: Annotated[
        bool,
        typer.Option("--allow-remote", help="Allow a non-localhost Ollama URL."),
    ] = False,
    heuristic: Annotated[
        bool, typer.Option("--heuristic", help="Use rules without network; ignore model and URL settings."),
    ] = False,
) -> None:
    """Analyze a run with local Ollama or an offline heuristic."""
    model_name, raw_url = resolve_config(model, url)
    base_url = ""
    if not heuristic:
        try:
            base_url = check_url(raw_url, allow_remote=allow_remote)
        except ExplainError as exc:
            _error(str(exc))
            raise typer.Exit(2) from exc
    with Store() as store:
        resolved = _resolve(store, session)
        rows = store.list_steps(resolved["id"])
    session_id, agent = str(resolved["id"]), str(resolved["agent"])
    if heuristic:
        result = ExplainResult(
            session_id=session_id, agent=agent, verdict=heuristic_verdict(rows),
            pack=build_evidence_pack(rows, max_steps=steps), model="", url="",
        )
    else:
        result = explain_steps(
            session_id, agent, rows, model=model_name, url=base_url, max_steps=steps,
        )
    for note in result.notes:
        typer.echo(f"Note: {note}", err=True)
    if as_json:
        payload = {
            "session": result.session_id,
            "agent": result.agent,
            "model": result.model if result.verdict.source == "model" else None,
            **result.verdict.as_dict(),
            "command": result.command,
            "evidence": {
                "steps_included": len(result.pack.included),
                "steps_elided": result.pack.elided,
                "error_steps": result.pack.error_steps,
                "tokens": result.pack.tokens,
            },
        }
        typer.echo(json.dumps(payload, indent=2))
        return
    _render_explain(result, rows)


def _render_explain(result: ExplainResult, rows: list[object]) -> None:
    verdict = result.verdict
    by_idx = {int(row["idx"]): row for row in rows}
    source = (
        f"model {result.model}" if verdict.source == "model" else "heuristic (no model)"
    )
    body = Text()
    if verdict.suspect_step is None:
        body.append("No suspect step found.\n", style="bold")
    else:
        body.append("Suspect step: ", style="bold")
        body.append(f"{verdict.suspect_step}")
        body.append(f"   confidence {verdict.confidence:.2f}\n")
    body.append("What went wrong: ", style="bold")
    body.append(f"{verdict.what_went_wrong}\n")
    body.append("Suggested fix: ", style="bold")
    body.append(verdict.suggested_fix)
    console.print(
        Panel(
            body,
            title=Text(f"retake explain · {result.session_id}"),
            subtitle=Text(
                f"{source} · {len(result.pack.included)} steps reviewed"
                f"{f', {result.pack.elided} elided' if result.pack.elided else ''}"
            ),
            border_style="red" if verdict.suspect_step is not None else "yellow",
        )
    )
    if verdict.evidence_steps:
        table = Table(title="Evidence steps", header_style="bold")
        table.add_column("idx", justify="right")
        table.add_column("kind")
        table.add_column("tool")
        table.add_column("summary")
        for idx in verdict.evidence_steps:
            row = by_idx.get(idx)
            if row is None:
                continue
            table.add_row(
                str(idx),
                row["kind"],
                Text(row["tool_name"] or "-"),
                Text(_truncate(row["summary"], 100)),
            )
        console.print(table)
    if result.command:
        # Plain echo so the command is never soft-wrapped.
        typer.echo("Retake from the last good step with:")
        typer.echo(f"  {result.command}")


@app.command(
    "run",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run_agent(
    command: Annotated[
        list[str],
        typer.Argument(help="Agent command and arguments, normally after --."),
    ],
) -> None:
    """Run any agent and snapshot its Git workspace as files change."""
    try:
        _session_id, code = run_with_snapshots(command)
    except ValueError as exc:
        error_console.print(Text.assemble(("Error:", "red"), " ", Text(str(exc))))
        raise typer.Exit(2) from exc
    if code:
        raise typer.Exit(code)


@app.command("mcp")
def mcp_command() -> None:
    """Serve Retake's tools to a coding agent over MCP (stdio); needs the mcp extra."""
    from retake.mcp_server import build_server

    try:
        server = build_server()
    except RuntimeError as exc:
        _error(str(exc))
        raise typer.Exit(1) from exc
    server.run("stdio")
