"""`retake explain`: ask a local model (Ollama) which step a run went wrong at.

Everything stays on the machine: the Ollama URL must be a loopback address
unless the caller explicitly allows a remote one, HTTP proxies from the
environment are ignored and redirects are refused. When the model is
unavailable or keeps answering garbage, a deterministic heuristic (last tool
result that shows an error) is used instead.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from retake.parsers import clip_head_tail

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:14b"
DEFAULT_BUDGET_TOKENS = 12_000
CHARS_PER_TOKEN = 4
STEP_CHARS = 300
ERROR_CHARS = 1_500
PROMPT_CHARS = 2_000
HTTP_TIMEOUT = 600.0
# Extra context window on top of the evidence budget for the system prompt,
# one retry turn and the answer. Ollama's default num_ctx is small and
# silently truncates the prompt.
CONTEXT_HEADROOM_TOKENS = 4_096
# Upper bound for num_ctx: larger windows cost VRAM (KV cache) and exceed the
# trained context of many local models. The evidence budget is shrunk to fit.
MAX_NUM_CTX = 32_768
CTX_CHARS_PER_TOKEN = 3
# Lines kept before / after an error line when middle steps are elided.
ERROR_CONTEXT_BEFORE = 2
ERROR_CONTEXT_AFTER = 1
_MARKER_TOKENS = 16
_PACK_KINDS = frozenset({"user", "assistant", "tool_call", "tool_result"})

_ERROR_RES = (
    re.compile(r"\bTraceback\b"),
    re.compile(r"\bFAILED\b"),
    re.compile(r"(?i)\b\w*error:"),
    re.compile(r"<tool_use_error>"),
    re.compile(r"\bnpm ERR!"),
    re.compile(r"(?i)\bcommand not found\b"),
    # Refusals and limits: the call never ran (e.g. Codex "usage limit").
    re.compile(r"(?i)\b(?:rejected|denied)\b"),
    re.compile(r"(?i)\b(?:usage|rate)[ _-]limit"),
    re.compile(r"(?i)\bquota\b"),
    re.compile(r"(?i)\bpermission\b"),
    re.compile(r"(?i)\btimed out\b"),
    re.compile(r"(?i)\bnon-?zero exit\b"),
)
_EXIT_CODE_RES = (
    re.compile(r"(?i)\bexit(?:ed with)?(?: status| code)\s*:?\s*(-?\d+)"),
    re.compile(r'"exit_code"\s*:\s*(-?\d+)'),
)

SYSTEM_PROMPT = """You are a debugging assistant reviewing the step timeline of an AI coding-agent session that did not go well.
Each step line looks like: [idx] kind tool files=... : summary. Kinds are user, assistant, tool_call and tool_result.
Lines marked !ERROR are tool results that show an error. Lines starting with "..." mark steps that were elided to save space.
Find the single step where the run first went wrong (a bad decision, a wrong edit, an ignored error), not merely where a symptom appeared.
Answer with one JSON object and nothing else:
{"suspect_step": int, "confidence": number 0-1, "what_went_wrong": string, "evidence_steps": [int], "suggested_fix": string, "retake_from_step": int}
- suspect_step: idx of the step where things went wrong.
- evidence_steps: idx values of the steps that support your verdict.
- retake_from_step: idx of the last good step to fork the session from (the fork keeps everything up to and including it); it must be <= suspect_step.
- suggested_fix: what the agent (or the user's next prompt) should do differently.
Only use idx values that appear in the timeline. Be concise and concrete."""

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "suspect_step": {"type": "integer"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "what_went_wrong": {"type": "string"},
        "evidence_steps": {"type": "array", "items": {"type": "integer"}},
        "suggested_fix": {"type": "string"},
        "retake_from_step": {"type": "integer"},
    },
    "required": [
        "suspect_step",
        "confidence",
        "what_went_wrong",
        "evidence_steps",
        "suggested_fix",
        "retake_from_step",
    ],
}


class ExplainError(Exception):
    """A user-facing failure; the message says what to do next."""


class OllamaUnavailable(Exception):
    """Ollama could not produce an answer; the message is user-facing."""


# --------------------------------------------------------------------------
# Evidence pack (pure)
# --------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _error_matches(text: str) -> list[re.Match[str]]:
    matches = [m for pattern in _ERROR_RES for m in pattern.finditer(text)]
    for pattern in _EXIT_CODE_RES:
        for match in pattern.finditer(text):
            try:
                if int(match.group(1)) != 0:
                    matches.append(match)
            except ValueError:
                continue
    return matches


def is_error_text(text: str | None) -> bool:
    """True when a tool result looks like a failure."""
    return bool(text) and bool(_error_matches(str(text)))


def error_excerpt(text: str, limit: int) -> str:
    """About ``limit`` chars around the LAST error signal in ``text``.

    Long tool results (a patch echo) often end with the decisive line (a
    rejection, the final traceback line), so the window favours the end.
    """
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    matches = _error_matches(text)
    if not matches:
        return _clip_middle(text, limit)
    last = max(matches, key=lambda m: m.start())
    start = max(0, min(last.start() - limit // 4, len(text) - limit))
    end = start + limit
    return f"{'…' if start else ''}{text[start:end]}{'…' if end < len(text) else ''}"


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _clip_middle(text: str, limit: int) -> str:
    """Clip long text keeping its head and (larger) tail.

    Error output (tracebacks, rejections, exit status) carries the decisive
    line at the end, so the middle is dropped rather than the tail.
    """
    return clip_head_tail(" ".join(str(text).split()), limit)


def _files(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if isinstance(raw, str) and raw:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(value, list):
            return [str(item) for item in value]
    return []


def _inside_project(path: str) -> bool:
    """False for a recorded path that is clearly outside the session directory.

    Paths are stored relative to the session cwd, so ``..`` escapes it; ``~`` and
    ``$VAR`` targets are never resolved and point elsewhere. Absolute paths stay
    absolute only when the cwd is unknown, so they are given the benefit of the
    doubt.
    """
    if path.startswith(("~", "$")):
        return False
    return path != ".." and not path.startswith("../")


def _get(step: Mapping[str, Any], key: str) -> Any:
    try:
        return step[key]
    except (KeyError, IndexError):
        return None


def step_is_error(step: Mapping[str, Any]) -> bool:
    return _get(step, "kind") == "tool_result" and is_error_text(_get(step, "summary"))


@dataclass(frozen=True, slots=True)
class PackLine:
    idx: int
    kind: str
    tool: str | None
    text: str
    error: bool
    tokens: int
    tool_use_id: str | None = None


@dataclass(slots=True)
class EvidencePack:
    prompt: str
    text: str
    lines: list[PackLine]
    included: list[int]
    error_steps: list[int]
    elided: int
    dropped_results: int
    tokens: int


def _render_line(step: Mapping[str, Any], error: bool) -> str:
    idx = int(_get(step, "idx"))
    kind = str(_get(step, "kind"))
    tool = _get(step, "tool_name")
    files = _files(_get(step, "files_touched"))
    head = f"[{idx}] {kind}"
    if tool:
        head += f" {tool}"
    if files:
        head += f" files={','.join(files)}"
    if error:
        head += " !ERROR"
    raw = _get(step, "summary") or ""
    if error:
        summary = _clip_middle(raw, ERROR_CHARS)
    elif kind == "tool_result":
        summary = _clip_middle(raw, STEP_CHARS)
    else:
        summary = _clip(raw, STEP_CHARS)
    return f"{head}: {summary}"


def _candidate_lines(steps: Sequence[Mapping[str, Any]]) -> tuple[list[PackLine], int]:
    """One line per step; only the last result per tool call (plus errors)."""
    last_result: dict[str, int] = {}
    for step in steps:
        tool_use_id = _get(step, "tool_use_id")
        if _get(step, "kind") == "tool_result" and tool_use_id:
            last_result[str(tool_use_id)] = int(_get(step, "idx"))
    lines: list[PackLine] = []
    dropped = 0
    for step in steps:
        kind = _get(step, "kind")
        if kind not in _PACK_KINDS:
            continue
        idx = int(_get(step, "idx"))
        error = step_is_error(step)
        tool_use_id = _get(step, "tool_use_id")
        if (
            kind == "tool_result"
            and tool_use_id
            and last_result.get(str(tool_use_id)) != idx
            and not error
        ):
            dropped += 1
            continue
        text = _render_line(step, error)
        lines.append(
            PackLine(
                idx,
                str(kind),
                _get(step, "tool_name"),
                text,
                error,
                estimate_tokens(text) + 1,
                str(tool_use_id) if tool_use_id else None,
            )
        )
    return lines, dropped


def _error_groups(lines: list[PackLine]) -> list[list[int]]:
    """Positions around each error: a few lines before/after plus its call."""
    call_position: dict[str, int] = {}
    for position, line in enumerate(lines):
        if line.kind == "tool_call" and line.tool_use_id:
            call_position.setdefault(line.tool_use_id, position)
    groups: list[list[int]] = []
    for position, line in enumerate(lines):
        if not line.error:
            continue
        lo = max(0, position - ERROR_CONTEXT_BEFORE)
        hi = min(len(lines) - 1, position + ERROR_CONTEXT_AFTER)
        group = set(range(lo, hi + 1))
        if line.tool_use_id in call_position:
            group.add(call_position[line.tool_use_id])
        groups.append(sorted(group))
    return groups


def _fill_order(count: int) -> list[int]:
    """Positions from both ends, two from the tail for each one from the head."""
    head, tail = 0, count - 1
    order: list[int] = []
    turn = 0
    while head <= tail:
        if turn % 3 == 2:
            order.append(head)
            head += 1
        else:
            order.append(tail)
            tail -= 1
        turn += 1
    return order


def build_evidence_pack(
    steps: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    max_steps: int | None = None,
) -> EvidencePack:
    """Compact, budgeted text view of a session for the model.

    Middle steps are elided first. Lines around error results are protected:
    the first error's neighbourhood is always kept, later ones (newest first)
    as long as the budget allows. ``max_steps`` caps the number of step lines.
    """
    prompt_step = next((s for s in steps if _get(s, "kind") == "user"), None)
    prompt = _clip(_get(prompt_step, "summary") or "", PROMPT_CHARS) if prompt_step else ""
    header = f"First user prompt:\n{prompt or '(none)'}\n\nSteps:\n"

    lines, dropped = _candidate_lines(steps)
    error_steps = [line.idx for line in lines if line.error]
    cap = max_steps if max_steps is not None else len(lines)
    available = budget_tokens - estimate_tokens(header)

    groups = _error_groups(lines)
    # Room for elision markers: one per protected group plus head/tail gaps.
    available -= _MARKER_TOKENS * (len(groups) + 2)

    chosen: set[int] = set()
    used = 0

    def add(positions: list[int], *, force: bool = False) -> bool:
        nonlocal used
        new = [p for p in positions if p not in chosen]
        cost = sum(lines[p].tokens for p in new)
        if not force and (used + cost > available or len(chosen) + len(new) > cap):
            return False
        chosen.update(new)
        used += cost
        return True

    if groups:
        add(groups[0], force=True)
        for group in reversed(groups[1:]):
            add(group)
    for position in _fill_order(len(lines)):
        if position in chosen:
            continue
        if not add([position]):
            break

    out: list[str] = []
    kept: list[PackLine] = []
    elided = 0
    previous = -1
    for position in sorted(chosen):
        gap = position - previous - 1
        if gap > 0:
            first, last = lines[previous + 1].idx, lines[position - 1].idx
            out.append(f"... {gap} step(s) elided (idx {first}-{last}) ...")
            elided += gap
        out.append(lines[position].text)
        kept.append(lines[position])
        previous = position
    tail_gap = len(lines) - previous - 1
    if tail_gap > 0:
        first, last = lines[previous + 1].idx, lines[-1].idx
        out.append(f"... {tail_gap} step(s) elided (idx {first}-{last}) ...")
        elided += tail_gap

    text = header + "\n".join(out)
    return EvidencePack(
        prompt=prompt,
        text=text,
        lines=kept,
        included=[line.idx for line in kept],
        error_steps=error_steps,
        elided=elided,
        dropped_results=dropped,
        tokens=estimate_tokens(text),
    )


# --------------------------------------------------------------------------
# Verdict validation and heuristic
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Verdict:
    suspect_step: int | None
    confidence: float
    what_went_wrong: str
    evidence_steps: list[int]
    suggested_fix: str
    retake_from_step: int | None
    source: str  # "model" | "heuristic"

    def as_dict(self) -> dict[str, Any]:
        return {
            "suspect_step": self.suspect_step,
            "confidence": self.confidence,
            "what_went_wrong": self.what_went_wrong,
            "evidence_steps": self.evidence_steps,
            "suggested_fix": self.suggested_fix,
            "retake_from_step": self.retake_from_step,
            "source": self.source,
        }


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


def _strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(value)


def parse_verdict(content: str, valid_steps: set[int]) -> Verdict:
    """Parse and validate a model reply; raises ValueError with the reason."""
    cleaned = _FENCE_RE.sub("", _THINK_RE.sub("", content or "").strip()).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"reply is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("reply must be a JSON object")
    missing = [key for key in VERDICT_SCHEMA["required"] if key not in data]
    if missing:
        raise ValueError(f"missing keys: {', '.join(missing)}")
    suspect = _strict_int(data["suspect_step"], "suspect_step")
    retake_from = _strict_int(data["retake_from_step"], "retake_from_step")
    confidence = data["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a number")
    if not 0 <= float(confidence) <= 1:
        raise ValueError("confidence must be between 0 and 1")
    for key in ("what_went_wrong", "suggested_fix"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    evidence_raw = data["evidence_steps"]
    if not isinstance(evidence_raw, list):
        raise ValueError("evidence_steps must be a list of integers")
    evidence = [_strict_int(item, "evidence_steps item") for item in evidence_raw]
    if suspect not in valid_steps:
        raise ValueError(f"suspect_step {suspect} is not a step idx in this session")
    if retake_from not in valid_steps:
        raise ValueError(f"retake_from_step {retake_from} is not a step idx in this session")
    if retake_from > suspect:
        raise ValueError("retake_from_step must be <= suspect_step")
    evidence = list(dict.fromkeys(step for step in evidence if step in valid_steps))
    return Verdict(
        suspect_step=suspect,
        confidence=float(confidence),
        what_went_wrong=data["what_went_wrong"].strip(),
        evidence_steps=evidence,
        suggested_fix=data["suggested_fix"].strip(),
        retake_from_step=retake_from,
        source="model",
    )


def heuristic_verdict(steps: Sequence[Mapping[str, Any]]) -> Verdict:
    """Last tool result showing an error; the suspect is the call behind it.

    Agents usually recover from early errors; the one that ends the run is the
    last error, so that is the better default suspect. When the failing call
    is a check that changed no files (tests, a build), it only *revealed* the
    problem: the nearest earlier file edit is the likelier cause, and retaking
    just before the check would restore the broken edit. Then the edit is the
    suspect, unless the same check already passed after that edit. A call that
    only wrote outside the project (``echo ... > ~/notes.txt``) cannot have
    broken the project, so it does not count as an edit.
    """
    calls: dict[str, int] = {}
    call_text: dict[int, str] = {}
    edits: list[int] = []  # tool_call steps that changed files, in order
    passed_after: dict[str, int] = {}  # check text -> last idx it succeeded
    last: tuple[Mapping[str, Any], int, int | None] | None = None
    for step in steps:
        kind = _get(step, "kind")
        tool_use_id = _get(step, "tool_use_id")
        idx = int(_get(step, "idx"))
        if kind == "tool_call":
            if tool_use_id:
                calls.setdefault(str(tool_use_id), idx)
            call_text[idx] = f"{_get(step, 'tool_name')}:{_get(step, 'summary')}"
            if any(_inside_project(path) for path in _files(_get(step, "files_touched"))):
                edits.append(idx)
        call_idx = calls.get(str(tool_use_id)) if tool_use_id else None
        if kind == "tool_result" and call_idx is not None and not step_is_error(step):
            passed_after[call_text.get(call_idx, "")] = idx
        if not step_is_error(step):
            continue
        suspect = call_idx if call_idx is not None else idx
        cause = None
        if call_idx is not None and call_idx not in edits:
            earlier = [e for e in edits if e < call_idx]
            text = call_text.get(call_idx, "")
            if earlier and passed_after.get(text, -1) < earlier[-1]:
                cause = earlier[-1]
        last = (step, suspect, cause)
    if last is not None:
        step, suspect, cause = last
        idx = int(_get(step, "idx"))
        tool = _get(step, "tool_name") or "a tool"
        excerpt = error_excerpt(_get(step, "summary") or "", 240)
        if cause is not None:
            return Verdict(
                suspect_step=cause,
                confidence=0.35,
                what_went_wrong=(
                    f"Step {idx}: {tool} failed after the file edit at step {cause}, "
                    f"which is the likely cause: {excerpt}"
                ),
                evidence_steps=sorted({cause, suspect, idx}),
                suggested_fix=(
                    f"Inspect the edit at step {cause}; retake from just before it "
                    "with a prompt that addresses the error."
                ),
                retake_from_step=max(0, cause - 1),
                source="heuristic",
            )
        return Verdict(
            suspect_step=suspect,
            confidence=0.3,
            what_went_wrong=f"Step {idx}: {tool} returned an error: {excerpt}",
            evidence_steps=sorted({suspect, idx}),
            suggested_fix=(
                "Inspect the failing tool call and retake from just before it "
                "with a prompt that addresses the error."
            ),
            retake_from_step=max(0, suspect - 1),
            source="heuristic",
        )
    return Verdict(
        suspect_step=None,
        confidence=0.0,
        what_went_wrong="No tool result in this session shows an error.",
        evidence_steps=[],
        suggested_fix="Run with a local model (Ollama) for a semantic review.",
        retake_from_step=None,
        source="heuristic",
    )


# --------------------------------------------------------------------------
# Ollama client
# --------------------------------------------------------------------------


def is_local_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_url(url: str, *, allow_remote: bool) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ExplainError(f"invalid Ollama URL: {url!r} (expected http://host:port)")
    if not allow_remote and not is_local_url(url):
        raise ExplainError(
            f"refusing to send session data to non-local URL {url}; "
            "retake explain keeps everything on this machine. "
            "Pass --allow-remote if you really mean it."
        )
    return url.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def http_post_json(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, str]:
    """POST JSON; returns (status, body). Ignores proxy env vars, no redirects."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


Transport = Callable[[str, dict[str, Any], float], tuple[int, str]]


def _error_message(body: str) -> str:
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return body.strip()[:300]
    if isinstance(data, dict) and isinstance(data.get("error"), str):
        return data["error"]
    return body.strip()[:300]


class OllamaClient:
    def __init__(
        self,
        url: str,
        model: str,
        *,
        num_ctx: int,
        transport: Transport | None = None,
        timeout: float = HTTP_TIMEOUT,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.transport = transport or http_post_json
        self.timeout = timeout
        self.think = True  # send think=false; dropped if the server rejects it

    def chat(self, messages: list[dict[str, str]]) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": VERDICT_SCHEMA,
            "options": {"temperature": 0.1, "num_ctx": self.num_ctx},
        }
        if self.think:
            payload["think"] = False
        endpoint = f"{self.url}/api/chat"
        try:
            status, body = self.transport(endpoint, payload, self.timeout)
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise OllamaUnavailable(
                f"Ollama is not reachable at {self.url} ({reason}). "
                f"Start it with 'ollama serve' and run 'ollama pull {self.model}'."
            ) from exc
        message = _error_message(body) if status != 200 else ""
        if status == 400 and self.think and "think" in message.lower():
            # Older servers / non-thinking models reject the `think` flag.
            self.think = False
            return self.chat(messages)
        if status == 404 or (status != 200 and "not found" in message.lower()):
            raise OllamaUnavailable(
                f"Model '{self.model}' is not available in Ollama at {self.url}. "
                f"Run: ollama pull {self.model}"
            )
        if status != 200:
            raise OllamaUnavailable(f"Ollama returned HTTP {status}: {message}")
        try:
            data = json.loads(body)
            content = data["message"]["content"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise OllamaUnavailable("Ollama returned an unexpected response.") from exc
        if not isinstance(content, str):
            raise OllamaUnavailable("Ollama returned an unexpected response.")
        return content


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


@dataclass(slots=True)
class ExplainResult:
    session_id: str
    agent: str
    verdict: Verdict
    pack: EvidencePack
    model: str
    url: str
    notes: list[str] = field(default_factory=list)

    @property
    def command(self) -> str | None:
        if self.verdict.retake_from_step is None:
            return None
        return f"retake fork {self.session_id} {self.verdict.retake_from_step}"


def resolve_config(model: str | None, url: str | None) -> tuple[str, str]:
    return (
        model or os.environ.get("RETAKE_MODEL") or DEFAULT_MODEL,
        url or os.environ.get("RETAKE_OLLAMA_URL") or DEFAULT_OLLAMA_URL,
    )


def ask_model(
    client: OllamaClient, pack: EvidencePack, valid_steps: set[int]
) -> tuple[Verdict | None, list[str]]:
    """One request plus one retry with the parse error. Returns notes."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": pack.text},
    ]
    notes: list[str] = []
    for attempt in (1, 2):
        content = client.chat(messages)
        try:
            return parse_verdict(content, valid_steps), notes
        except ValueError as exc:
            notes.append(f"model reply {attempt} was invalid: {exc}")
            messages = messages + [
                {"role": "assistant", "content": content[:4000]},
                {
                    "role": "user",
                    "content": (
                        f"Your reply was invalid: {exc}. Reply again with only the "
                        "JSON object, using idx values from the timeline."
                    ),
                },
            ]
    return None, notes


def max_budget_tokens() -> int:
    """Largest evidence budget whose context_window() stays <= MAX_NUM_CTX."""
    room = MAX_NUM_CTX - CONTEXT_HEADROOM_TOKENS - math.ceil(
        len(SYSTEM_PROMPT) / CTX_CHARS_PER_TOKEN
    )
    # Budget is counted at CHARS_PER_TOKEN, the window at CTX_CHARS_PER_TOKEN.
    return room * CTX_CHARS_PER_TOKEN // CHARS_PER_TOKEN - 1


def context_window(pack: EvidencePack) -> int:
    """num_ctx for a pack: prompt + headroom (system, retry, answer), capped.

    Sized with a pessimistic 3 chars/token (code and JSON tokenize denser than
    the 4 chars/token used for budgeting). explain_steps shrinks the budget
    via max_budget_tokens(), so the cap never cuts into the prompt.
    """
    chars = len(pack.text) + len(SYSTEM_PROMPT)
    needed = math.ceil(chars / CTX_CHARS_PER_TOKEN) + CONTEXT_HEADROOM_TOKENS
    # Round up to a 1k multiple so similar sessions reuse the loaded context.
    return min(MAX_NUM_CTX, -(-needed // 1024) * 1024)


def explain_steps(
    session_id: str,
    agent: str,
    steps: Sequence[Mapping[str, Any]],
    *,
    model: str,
    url: str,
    max_steps: int | None = None,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    transport: Transport | None = None,
) -> ExplainResult:
    # num_ctx must hold the pack plus the headroom and never exceed the cap,
    # so an oversized budget is shrunk instead of overflowing the window.
    budget_tokens = max(1, min(budget_tokens, max_budget_tokens()))
    pack = build_evidence_pack(steps, budget_tokens=budget_tokens, max_steps=max_steps)
    result = ExplainResult(session_id, agent, heuristic_verdict(steps), pack, model, url)
    if not pack.lines:
        result.notes.append("session has no steps to review; heuristic only.")
        return result
    client = OllamaClient(
        url, model, num_ctx=context_window(pack), transport=transport
    )
    valid_steps = {int(_get(step, "idx")) for step in steps}
    try:
        verdict, notes = ask_model(client, pack, valid_steps)
    except OllamaUnavailable as exc:
        result.notes.append(f"{exc} Showing the heuristic verdict only.")
        return result
    result.notes.extend(notes)
    if verdict is None:
        result.notes.append("model gave no valid verdict; using the heuristic.")
    else:
        result.verdict = verdict
    return result
