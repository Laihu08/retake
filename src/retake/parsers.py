from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from retake.models import Session, Step

SUMMARY_LIMIT = 2_000
_MAX_STRUCTURE_DEPTH = 32
_PATCH_PATH = re.compile(
    r"^\*\*\* (?:(?:Add|Update|Delete) File:|Move to:) (.+)$", re.MULTILINE
)
_EXEC_TOOL_CALL = re.compile(r"tools\.([A-Za-z_$][\w$]*)\s*\(")
_HARNESS_TAGS = frozenset({
    "task-notification", "bash-stdout", "bash-stderr", "system-reminder",
    "recommended_plugins", "environment_context", "environment-context",
    "user_instructions", "compact-summary", "conversation-summary",
})
_HARNESS_TAG_PREFIXES = (
    "local-command-", "command-", "external_codex_apps_", "send_user_message_",
)
_HARNESS_TEXT_PREFIXES = ("# agents.md instructions for",)
_HARNESS_RECORD_FLAGS = frozenset({"isMeta", "isCompactSummary"})
_STRUCTURED_WRITE_KEYS: dict[str, frozenset[str]] = {
    "edit": frozenset({"file_path"}),
    "multiedit": frozenset({"file_path"}),
    "write": frozenset({"file_path"}),
    "notebookedit": frozenset({"notebook_path"}),
    "write_file": frozenset({"path"}),
}


def _one_line(value: Any, *, limit: int = SUMMARY_LIMIT) -> str:
    if value is None:
        text = ""
    elif isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = str(value)
    return clip_head_tail(" ".join(text.split()), limit)


def clip_head_tail(text: str, limit: int = SUMMARY_LIMIT, *, head_share: float = 0.4) -> str:
    """Clip ``text`` to ``limit`` chars keeping its head and (larger) tail.

    The decisive part of a long tool result (a rejection, the last traceback
    line, the exit status) is usually at the end, so the middle is dropped.
    With the default 2,000-char limit this keeps ~790 head + ~1,190 tail chars.
    """
    if len(text) <= limit:
        return text
    elided = len(text)
    for _ in range(4):  # the marker's own length depends on the count's digits
        marker = f" … [{elided} chars elided] … "
        room = limit - len(marker)
        if len(text) - room == elided:
            break
        elided = len(text) - room
    if room < 2:
        # Too small for head + marker + tail: keep the tail, it matters most.
        return text[-limit:] if limit > 0 else ""
    head = int(room * head_share)
    return f"{text[:head]}{marker}{text[len(text) - (room - head):]}"


def _read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    records: list[tuple[int, dict[str, Any]]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_no, raw in enumerate(handle, 1):
            try:
                value = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(value, dict):
                records.append((line_no, value))
    return records


def _normalise_cwd(value: Any) -> str:
    if not isinstance(value, str) or not value:
        return ""
    return str(Path(value).expanduser().resolve())


def _timestamp(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _is_harness_text(value: str) -> bool:
    stripped = value.lstrip()
    lowered = stripped.lower()
    if lowered.startswith(_HARNESS_TEXT_PREFIXES):
        return True
    match = re.match(r"<\s*([a-zA-Z_][\w:.-]*)\b", stripped)
    if match is None:
        return False
    tag = match.group(1).lower()
    return tag in _HARNESS_TAGS or tag.startswith(_HARNESS_TAG_PREFIXES)


def _text_from_content(content: Any, *, include_harness: bool = True) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") in {"text", "input_text", "output_text"}:
            value = item.get("text")
            if isinstance(value, str) and (include_harness or not _is_harness_text(value)):
                parts.append(value)
    return "\n".join(parts)


def _content_summary(content: Any) -> str:
    if isinstance(content, str):
        return _one_line(content)
    if not isinstance(content, list):
        return _one_line(content)
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            item_type = str(item.get("type") or "content")
            if item_type in {"text", "input_text", "output_text"} and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                parts.append(f"[{item_type}]")
        elif item is not None:
            parts.append(str(item))
    return _one_line(" ".join(parts))


def _structured_paths(value: Any, keys: frozenset[str], *, depth: int = 0) -> set[str]:
    if depth >= _MAX_STRUCTURE_DEPTH:
        return set()
    paths: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in keys and isinstance(child, str):
                paths.add(child)
            else:
                paths.update(_structured_paths(child, keys, depth=depth + 1))
    elif isinstance(value, list):
        for child in value:
            paths.update(_structured_paths(child, keys, depth=depth + 1))
    return paths


def _valid_write_target(value: str) -> str | None:
    target = value.strip("'\"`(),;{}[]")
    if (
        not target or target in {"-", "/dev/null", "&"}
        or target.startswith(("-", "$", "&", "http://", "https://"))
        or re.fullmatch(r"\d+", target)
    ):
        return None
    return target


def _shell_tokens(command: str) -> list[str]:
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>")
        lexer.whitespace_split = True
        lexer.commenters = "#"
        return list(lexer)
    except ValueError:
        return command.split()


def _without_heredoc_bodies(command: str) -> str:
    kept: list[str] = []
    delimiter: str | None = None
    strip_tabs = False
    for line in command.splitlines():
        if delimiter is not None:
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate.strip() == delimiter:
                delimiter = None
            continue
        kept.append(line)
        match = re.search(r"<<(-)?\s*(['\"]?)([A-Za-z_][\w.-]*)\2", line)
        if match:
            strip_tabs = bool(match.group(1))
            delimiter = match.group(3)
    return "\n".join(kept)


def _shell_segments(command: str) -> list[str]:
    """Split commands on unquoted shell separators after joining continuations."""
    source = re.sub(r"\\\r?\n", "", _without_heredoc_bodies(command))
    segments: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    index = 0
    while index < len(source):
        char = source[index]
        if escaped:
            current.append(char)
            escaped = False
            index += 1
            continue
        if char == "\\" and quote != "'":
            current.append(char)
            escaped = True
            index += 1
            continue
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
            index += 1
            continue
        previous = source[index - 1] if index else ""
        is_separator = (
            char in {";", "\n"}
            or (char == "|" and previous != ">")
            or (char == "&" and previous not in {">", "<"} and source[index:index + 2] != "&>")
        )
        if is_separator:
            segment = "".join(current).strip()
            if segment:
                segments.append(segment)
            current = []
            if source[index:index + 2] in {"&&", "||"}:
                index += 1
        else:
            current.append(char)
        index += 1
    segment = "".join(current).strip()
    if segment:
        segments.append(segment)
    return segments


def _operands(tokens: list[str]) -> list[str]:
    return [token for token in tokens if not token.startswith("-")]


_REDIRECTS = {">", ">>", ">|", "&>", "&>>", "<", "<<", "<<-", "<<<", "<>", ">&", "<&"}
_WRITE_REDIRECTS = {">", ">>", ">|", "&>", "&>>"}


def _strip_redirections(tokens: list[str], paths: set[str]) -> list[str]:
    words: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.isdigit() and index + 1 < len(tokens) and tokens[index + 1] in _REDIRECTS:
            index += 1
            token = tokens[index]
        if token in _REDIRECTS:
            target = tokens[index + 1] if index + 1 < len(tokens) else ""
            is_descriptor = token in {">&", "<&"} or target.startswith("&") or target.isdigit()
            if token in _WRITE_REDIRECTS and not is_descriptor:
                valid = _valid_write_target(target)
                if valid:
                    paths.add(valid)
            index += 2 if target else 1
            continue
        words.append(token)
        index += 1
    return words


def _sed_targets(args: list[str]) -> list[str]:
    in_place = False
    has_script_option = False
    operands: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "-i":
            in_place = True
            if index + 1 < len(args) and args[index + 1] == "":
                index += 1
        elif arg.startswith("-i"):
            in_place = True
        elif arg in {"-e", "-f"}:
            has_script_option = True
            index += 1
        elif arg.startswith("-"):
            pass
        else:
            operands.append(arg)
        index += 1
    if not in_place:
        return []
    return operands if has_script_option else operands[1:]


def _normalise_path(path: str, session_cwd: str) -> str:
    normalised = posixpath.normpath(path)
    if session_cwd and posixpath.isabs(normalised):
        relative = posixpath.relpath(normalised, session_cwd)
        if relative == ".." or relative.startswith("../"):
            # The session cwd is stored resolved; the agent may have used a
            # symlinked spelling of it (macOS: /var -> /private/var).
            real = posixpath.relpath(os.path.realpath(normalised), session_cwd)
            if real != ".." and not real.startswith("../"):
                return real
        return relative
    return normalised


def _shell_paths(command: str, *, workdir: str = "", session_cwd: str = "") -> set[str]:
    """Return files mutated by shell syntax, never files merely read."""
    paths: set[str] = set()
    current_dir = workdir or session_cwd
    if current_dir and not posixpath.isabs(current_dir) and session_cwd:
        current_dir = posixpath.join(session_cwd, current_dir)
    cwd_known = True

    def record(candidate: str) -> None:
        target = _valid_write_target(candidate)
        if not target or (not posixpath.isabs(target) and not cwd_known):
            return
        resolved = target if posixpath.isabs(target) else posixpath.join(current_dir, target)
        paths.add(_normalise_path(resolved, session_cwd))

    for segment in _shell_segments(command):
        redirect_paths: set[str] = set()
        words = _strip_redirections(_shell_tokens(segment), redirect_paths)
        for redirect_path in redirect_paths:
            record(redirect_path)
        if not words:
            continue
        command_index = 1 if words[0] in {"sudo", "command"} and len(words) > 1 else 0
        executable = Path(words[command_index]).name
        args = words[command_index + 1:]
        if executable == "cd":
            targets = _operands(args)
            if len(targets) != 1 or targets[0].startswith(("$", "~")):
                cwd_known = False
            else:
                target_dir = targets[0]
                current_dir = (
                    posixpath.normpath(target_dir) if posixpath.isabs(target_dir)
                    else posixpath.normpath(posixpath.join(current_dir, target_dir))
                )
                cwd_known = True
            continue
        candidates: list[str] = []
        if executable in {"rm", "touch"}:
            candidates = _operands(args)
        elif executable in {"cp", "mv"}:
            candidates = _operands(args)[-1:]
        elif executable == "tee":
            candidates = _operands(args)
        elif executable == "sed":
            candidates = _sed_targets(args)
        for candidate in candidates:
            record(candidate)
    return paths


def _js_call_argument(source: str, start: int) -> str | None:
    depth = 1
    quote: str | None = None
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {'"', "'", "`"}:
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                return source[start:index].strip()
    return None


def _decode_js_escapes(source: str) -> str:
    """Decode JavaScript string escapes without evaluating expressions."""
    result: list[str] = []
    index = 0
    escapes = {
        "n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f",
        "v": "\v", "0": "\0", "'": "'", '"': '"', "`": "`", "\\": "\\",
    }
    while index < len(source):
        char = source[index]
        if char != "\\":
            result.append(char)
            index += 1
            continue
        index += 1
        if index >= len(source):
            result.append("\\")
            break
        escaped = source[index]
        if escaped in "\n\r":
            if escaped == "\r" and index + 1 < len(source) and source[index + 1] == "\n":
                index += 1
        elif escaped == "x" and re.fullmatch(r"[0-9a-fA-F]{2}", source[index + 1:index + 3]):
            result.append(chr(int(source[index + 1:index + 3], 16)))
            index += 2
        elif escaped == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", source[index + 1:index + 5]):
            result.append(chr(int(source[index + 1:index + 5], 16)))
            index += 4
        else:
            result.append(escapes.get(escaped, escaped))
        index += 1
    return "".join(result)


def _decode_js_string(value: str) -> str | None:
    if len(value) < 2 or value[0] not in {'"', "'", "`"} or value[-1] != value[0]:
        return None
    if value[0] == '"':
        try:
            decoded = json.loads(value)
            return decoded if isinstance(decoded, str) else None
        except json.JSONDecodeError:
            pass
    return _decode_js_escapes(value[1:-1])


def _js_string_at(source: str, start: int) -> str | None:
    if start >= len(source) or source[start] not in {'"', "'", "`"}:
        return None
    quote = source[start]
    escaped = False
    for index in range(start + 1, len(source)):
        char = source[index]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == quote:
            return source[start:index + 1]
    return None


def _js_binding(source: str, name: str, before: int) -> Any | None:
    binding = re.compile(rf"\b(?:const|let|var)\s+{re.escape(name)}\s*=\s*")
    found: Any | None = None
    for candidate in binding.finditer(source, 0, before):
        literal = _js_string_at(source, candidate.end())
        if literal is not None:
            found = _decode_js_string(literal)
    return found


def _object_string_field(value: str, field: str) -> str | None:
    key = re.search(rf"(?:^|[{{,])\s*(?:['\"])?{field}(?:['\"])?\s*:\s*", value)
    if key is None:
        return None
    start = key.end()
    if start >= len(value) or value[start] not in {'"', "'", "`"}:
        return None
    quote = value[start]
    escaped = False
    for index in range(start + 1, len(value)):
        char = value[index]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == quote:
            return _decode_js_string(value[start:index + 1])
    return None


def _object_command(value: str) -> dict[str, str] | None:
    for field in ("cmd", "command"):
        command = _object_string_field(value, field)
        if command is not None:
            result = {field: command}
            workdir = _object_string_field(value, "workdir")
            if workdir is not None:
                result["workdir"] = workdir
            return result
    return None


def _object_write_input(value: str, tool_name: str) -> dict[str, str] | None:
    name = tool_name.lower()
    keys = _STRUCTURED_WRITE_KEYS.get(name)
    if keys is None and name.rsplit("__", 1)[-1] == "write_file":
        keys = _STRUCTURED_WRITE_KEYS["write_file"]
    if not keys:
        return None
    result: dict[str, str] = {}
    for field in keys:
        target = _object_string_field(value, field)
        if target is not None:
            result[field] = target
    return result or None


def _decode_js_argument(value: str, tool_name: str = "") -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        decoded = _decode_js_string(value)
        if decoded is not None:
            return decoded
        command = _object_command(value)
        if command is not None:
            return command
        write_input = _object_write_input(value, tool_name)
        if write_input is not None:
            return write_input
        return value


def _raw_patch_paths(source: str) -> set[str]:
    """Recover patch headers even if the surrounding JavaScript is malformed."""
    if "*** Begin Patch" not in source:
        return set()
    decoded = _decode_js_escapes(source)
    return {match.strip() for match in _PATCH_PATH.findall(decoded)}


def _exec_wrapper_actions(source: str) -> tuple[list[tuple[str, Any]], bool]:
    actions: list[tuple[str, Any]] = []
    unresolved_patch = False
    for match in _EXEC_TOOL_CALL.finditer(source):
        argument = _js_call_argument(source, match.end())
        if argument is not None:
            tool_name = match.group(1)
            decoded = _decode_js_argument(argument, tool_name)
            if tool_name == "apply_patch" and decoded == argument and re.fullmatch(r"[A-Za-z_$][\w$]*", argument):
                found = _js_binding(source, argument, match.start())
                if found is None:
                    unresolved_patch = True
                    continue
                decoded = found
            actions.append((tool_name, decoded))
    return actions, unresolved_patch


def files_touched(tool_name: str | None, tool_input: Any, *, cwd: str = "") -> list[str]:
    name = (tool_name or "").lower()
    paths: set[str] = set()
    keys = _STRUCTURED_WRITE_KEYS.get(name)
    if keys is None and name.rsplit("__", 1)[-1] == "write_file":
        keys = _STRUCTURED_WRITE_KEYS["write_file"]
    if keys:
        paths.update(_structured_paths(tool_input, keys))

    patch = ""
    if name == "apply_patch":
        if isinstance(tool_input, str):
            patch = tool_input
        elif isinstance(tool_input, Mapping):
            patch = str(tool_input.get("patch") or tool_input.get("input") or "")
    paths.update(match.strip() for match in _PATCH_PATH.findall(patch))

    if name in {"bash", "shell", "exec_command", "run_command"}:
        if isinstance(tool_input, str):
            command = tool_input
        elif isinstance(tool_input, Mapping):
            raw_command = tool_input.get("command") or tool_input.get("cmd") or ""
            if isinstance(raw_command, list):
                command_parts = [str(part) for part in raw_command]
                command = (
                    command_parts[command_parts.index("-lc") + 1]
                    if "-lc" in command_parts and command_parts.index("-lc") + 1 < len(command_parts)
                    else shlex.join(command_parts)
                )
            else:
                command = str(raw_command)
        else:
            command = ""
        workdir = str(tool_input.get("workdir") or "") if isinstance(tool_input, Mapping) else ""
        paths.update(_shell_paths(command, workdir=workdir, session_cwd=cwd))
    elif name == "exec" and isinstance(tool_input, str):
        actions, _ = _exec_wrapper_actions(tool_input)
        for wrapped_name, wrapped_input in actions:
            paths.update(files_touched(wrapped_name, wrapped_input, cwd=cwd))
        paths.update(_raw_patch_paths(tool_input))
    return sorted(
        _normalise_path(target, cwd)
        for path in paths
        if (target := _valid_write_target(path)) is not None
    )


def _arguments(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def parse_claude(path: Path) -> Session | None:
    records = _read_jsonl(path)
    if not records:
        return None
    session_id: str | None = None
    cwd = ""
    started_at: str | None = None
    steps: list[Step] = []
    tool_names: dict[str, str] = {}
    for line_no, record in records:
        session_id = session_id or record.get("sessionId") or record.get("session_id")
        cwd = cwd or _normalise_cwd(record.get("cwd"))
        timestamp = _timestamp(record.get("timestamp"))
        started_at = started_at or timestamp
        line_type = record.get("type")
        if line_type not in {"user", "assistant"}:
            continue
        harness_record = any(record.get(flag) is True for flag in _HARNESS_RECORD_FLAGS)
        message = record.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            summary = _one_line(content)
            if summary:
                kind = "context" if harness_record or (line_type == "user" and _is_harness_text(summary)) else str(line_type)
                steps.append(Step(timestamp, kind, summary, line_no))
            continue
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text":
                summary = _one_line(item.get("text"))
                if summary:
                    kind = "context" if harness_record or (line_type == "user" and _is_harness_text(summary)) else str(line_type)
                    steps.append(Step(timestamp, kind, summary, line_no))
            elif item_type == "tool_use":
                name = str(item.get("name") or "unknown")
                tool_id = item.get("id")
                if isinstance(tool_id, str):
                    tool_names[tool_id] = name
                tool_input = item.get("input")
                steps.append(
                    Step(
                        timestamp,
                        "tool_call",
                        _one_line(tool_input),
                        line_no,
                        name,
                        files_touched(name, tool_input, cwd=cwd),
                        tool_use_id=str(tool_id) if tool_id else None,
                    )
                )
            elif item_type == "tool_result":
                tool_id = item.get("tool_use_id")
                name = tool_names.get(str(tool_id)) if tool_id is not None else None
                steps.append(
                    Step(
                        timestamp,
                        "tool_result",
                        _content_summary(item.get("content")),
                        line_no,
                        name,
                        tool_use_id=str(tool_id) if tool_id else None,
                    )
                )
    if not steps:
        return None
    identifier = str(session_id or path.stem) or path.name
    title = next((step.summary for step in steps if step.kind == "user"), "Untitled session")
    return Session(identifier, "claude", cwd, started_at, title, str(path.resolve()), steps)


def _codex_message_steps(
    payload: Mapping[str, Any], line_no: int, timestamp: str | None
) -> list[Step]:
    role = payload.get("role")
    if role not in {"user", "assistant"}:
        return []
    content = payload.get("content")
    if role == "assistant":
        summary = _one_line(_text_from_content(content))
        return [Step(timestamp, "assistant", summary, line_no)] if summary else []

    if isinstance(content, str):
        summary = _one_line(content)
        if not summary:
            return []
        kind = "context" if _is_harness_text(summary) else "user"
        return [Step(timestamp, kind, summary, line_no)]

    context_steps: list[Step] = []
    real_parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict) or item.get("type") not in {
                "text", "input_text", "output_text",
            }:
                continue
            value = item.get("text")
            if not isinstance(value, str):
                continue
            if _is_harness_text(value):
                summary = _one_line(value)
                if summary:
                    context_steps.append(Step(timestamp, "context", summary, line_no))
            else:
                real_parts.append(value)
    real_summary = _one_line("\n".join(real_parts))
    if real_summary:
        context_steps.append(Step(timestamp, "user", real_summary, line_no))
    return context_steps


def _codex_source_id(session_id: str | None, path: Path) -> str:
    resolved = path.resolve()
    parts = resolved.parts
    try:
        sessions_index = next(
            index for index in range(len(parts) - 1)
            if parts[index] == ".codex" and parts[index + 1] == "sessions"
        )
        relative = Path(*parts[sessions_index + 2:]).as_posix()
    except StopIteration:
        relative = resolved.as_posix()
    qualifier = hashlib.sha256(relative.encode()).hexdigest()[:8]
    return f"{session_id}@{qualifier}" if session_id else (path.stem.removeprefix("rollout-") or path.name)


def parse_codex(path: Path) -> Session | None:
    records = _read_jsonl(path)
    if not records:
        return None
    session_id: str | None = None
    cwd = ""
    started_at: str | None = None
    steps: list[Step] = []
    event_steps: list[Step] = []
    tool_names: dict[str, str] = {}
    for line_no, record in records:
        timestamp = _timestamp(record.get("timestamp"))
        started_at = started_at or timestamp
        payload = record.get("payload")
        if not isinstance(payload, dict):
            continue
        if record.get("type") == "session_meta":
            raw_id = payload.get("id") or payload.get("session_id")
            session_id = str(raw_id) if raw_id else session_id
            cwd = _normalise_cwd(payload.get("cwd")) or cwd
            started_at = _timestamp(payload.get("timestamp")) or started_at
            continue
        if record.get("type") == "response_item":
            payload_type = payload.get("type")
            if payload_type == "message":
                steps.extend(_codex_message_steps(payload, line_no, timestamp))
            elif payload_type in {"function_call", "custom_tool_call"}:
                name = str(payload.get("name") or "custom_tool")
                call_id = payload.get("call_id")
                if isinstance(call_id, str):
                    tool_names[call_id] = name
                tool_input = _arguments(payload.get("arguments") if payload_type == "function_call" else payload.get("input"))
                summary = _one_line(tool_input)
                touched = files_touched(name, tool_input, cwd=cwd)
                if name.lower() == "exec" and isinstance(tool_input, str):
                    _, unresolved_patch = _exec_wrapper_actions(tool_input)
                    if unresolved_patch and not touched:
                        summary = _one_line(f"[unresolved patch variable] {tool_input}")
                steps.append(
                    Step(
                        timestamp,
                        "tool_call",
                        summary,
                        line_no,
                        name,
                        touched,
                        tool_use_id=str(call_id) if call_id else None,
                    )
                )
            elif payload_type in {"function_call_output", "custom_tool_call_output"}:
                call_id = payload.get("call_id")
                name = tool_names.get(str(call_id)) if call_id is not None else None
                steps.append(
                    Step(
                        timestamp,
                        "tool_result",
                        _one_line(payload.get("output")),
                        line_no,
                        name,
                        tool_use_id=str(call_id) if call_id else None,
                    )
                )
        elif record.get("type") == "event_msg":
            payload_type = payload.get("type")
            if payload_type in {"user_message", "agent_message"}:
                summary = _one_line(payload.get("message"))
                role = "user" if payload_type == "user_message" else "assistant"
                if summary:
                    kind = "context" if role == "user" and _is_harness_text(summary) else role
                    event_steps.append(Step(timestamp, kind, summary, line_no))
    if not any(step.kind in {"user", "assistant"} for step in steps):
        steps.extend(event_steps)
        steps.sort(key=lambda step: step.raw_line_no)
    if not steps:
        return None
    title = next((step.summary for step in steps if step.kind == "user"), "Untitled session")
    return Session(_codex_source_id(session_id, path), "codex", cwd, started_at, title, str(path.resolve()), steps)


def discover_transcripts(agent: str, home: Path | None = None) -> Iterable[tuple[str, Path]]:
    root = home or Path.home()
    if agent in {"claude", "all"}:
        for path in sorted((root / ".claude" / "projects").glob("*/*.jsonl")):
            yield "claude", path
    if agent in {"codex", "all"}:
        for path in sorted((root / ".codex" / "sessions").glob("*/*/*/rollout-*.jsonl")):
            yield "codex", path


def parse_transcript(agent: str, path: Path) -> Session | None:
    if agent == "claude":
        return parse_claude(path)
    if agent == "codex":
        return parse_codex(path)
    raise ValueError(f"unsupported agent: {agent}")


def parse_gemini(path: Path) -> Session | None:
    """Gemini CLI importer stub; planned after the v0 Claude/Codex path."""
    # TODO: implement once Gemini transcript stability and schema are scoped.
    raise NotImplementedError(f"Gemini CLI import is not implemented: {path}")
