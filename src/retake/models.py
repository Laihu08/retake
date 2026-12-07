from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Step:
    ts: str | None
    kind: str
    summary: str
    raw_line_no: int
    tool_name: str | None = None
    files_touched: list[str] = field(default_factory=list)
    tool_use_id: str | None = None


@dataclass(slots=True)
class Session:
    id: str
    agent: str
    cwd: str
    started_at: str | None
    title: str
    source_path: str
    steps: list[Step]
    argv: list[str] | None = None
