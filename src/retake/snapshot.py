from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from retake.store import Store, retake_home

HOOK_MATCHER = "Edit|Write|MultiEdit|Bash|NotebookEdit"
HOOK_COMMAND = "retake snap record"
# Shell comment appended to every hook command we install. Claude Code runs
# hook commands through a shell, so the comment is inert, and it lets
# uninstall identify our entry without guessing from the executable name.
HOOK_MARKER = "# retake-managed-hook"
HOOK_TIMEOUT = 2.0
RUN_TIMEOUT = 30.0


@dataclass(frozen=True, slots=True)
class SnapshotResult:
    seq: int
    ref: str
    commit_id: str
    cwd: str
    created_at: str
    tree: str = ""


def _hook_executable() -> str:
    argv0 = Path(sys.argv[0]).resolve()
    if argv0.is_file() and argv0.name.startswith("retake"):
        return shlex.quote(str(argv0))
    which_retake = shutil.which("retake")
    if which_retake:
        return shlex.quote(str(Path(which_retake).resolve()))
    return f"{shlex.quote(sys.executable)} -m retake"


def get_hook_command() -> str:
    return f"{_hook_executable()} snap record {HOOK_MARKER}"


def _git(
    root: Path,
    *args: str,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    timeout: float = 2.0,
) -> str:
    git_env = os.environ.copy() if env is None else env.copy()
    result = subprocess.run(
        ["git", "-C", str(root), "-c", "commit.gpgSign=false", *args],
        check=True,
        stdin=subprocess.DEVNULL if input_text is None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        input=input_text,
        env=git_env,
        timeout=timeout,
    )
    return result.stdout.strip()


def git_root(cwd: str | Path, timeout: float = 2.0) -> Path | None:
    try:
        git_env = os.environ.copy()
        result = subprocess.run(
            ["git", "-C", str(cwd), "-c", "commit.gpgSign=false", "rev-parse", "--show-toplevel"],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=git_env,
            timeout=timeout,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return Path(result.stdout.strip()).resolve()


def _real_git_index(root: Path, timeout: float = HOOK_TIMEOUT) -> Path | None:
    try:
        raw = _git(root, "rev-parse", "--git-path", "index", timeout=timeout)
        p = Path(raw)
        if not p.is_absolute():
            p = (root / p).resolve()
        if p.exists():
            return p
    except Exception:
        pass
    default_p = root / ".git" / "index"
    return default_p if default_p.exists() else None


def workspace_hash(root: Path, timeout: float = 2.0) -> str | None:
    try:
        real_index = _real_git_index(root, timeout=timeout)
        with tempfile.TemporaryDirectory(prefix="retake-hash-index-") as temp_dir:
            index_path = Path(temp_dir) / "index"
            if real_index is not None:
                shutil.copy2(real_index, index_path)
            env = os.environ.copy()
            env["GIT_INDEX_FILE"] = str(index_path)
            _git(root, "add", "-A", env=env, timeout=timeout)
            return _git(root, "write-tree", env=env, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        log_snap_error(exc)
        return None
    except (OSError, subprocess.CalledProcessError):
        return None


def _ref_component(session_id: str) -> str:
    component = re.sub(r"[^A-Za-z0-9._-]+", "-", session_id).strip(".-")
    component = component.replace("..", "-")
    if not component:
        component = hashlib.sha256(session_id.encode()).hexdigest()[:16]
    if component.endswith(".lock"):
        component += "-"
    return component


def _next_ref_seq(root: Path, session_id: str, timeout: float = 2.0) -> int:
    prefix = f"refs/retake/{_ref_component(session_id)}/"
    try:
        output = _git(root, "for-each-ref", "--format=%(refname)", prefix, timeout=timeout)
    except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
        return 1
    values: list[int] = []
    for ref in output.splitlines():
        suffix = ref.removeprefix(prefix)
        if suffix.isdigit():
            values.append(int(suffix))
    return max(values, default=0) + 1


def create_snapshot(
    cwd: str | Path,
    session_id: str,
    *,
    minimum_seq: int = 1,
    deduplicate: bool = True,
    timeout: float = RUN_TIMEOUT,
) -> SnapshotResult | None:
    """Commit the current workspace through a temporary index and add one ref.

    Returns None when cwd is not in a Git repo, or when ``deduplicate`` is set
    and the workspace tree equals the tree of this session's latest snapshot.
    Git failures and timeouts propagate so callers can log them.
    """
    root = git_root(cwd, timeout=timeout)
    if root is None:
        return None

    try:
        head: str | None = _git(root, "rev-parse", "--verify", "HEAD", timeout=timeout)
    except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired):
        head = None

    created_at = datetime.now(timezone.utc).isoformat()
    real_index = _real_git_index(root, timeout=timeout)

    with tempfile.TemporaryDirectory(prefix="retake-index-") as temp_dir:
        index_path = Path(temp_dir) / "index"
        if real_index is not None:
            shutil.copy2(real_index, index_path)

        env = os.environ.copy()
        env.update(
            {
                "GIT_INDEX_FILE": str(index_path),
                "GIT_AUTHOR_NAME": "Retake",
                "GIT_AUTHOR_EMAIL": "retake@localhost",
                "GIT_COMMITTER_NAME": "Retake",
                "GIT_COMMITTER_EMAIL": "retake@localhost",
            }
        )
        _git(root, "add", "-A", env=env, timeout=timeout)
        tree = _git(root, "write-tree", env=env, timeout=timeout)

        if deduplicate:
            last_seq = _next_ref_seq(root, session_id, timeout=timeout) - 1
            if last_seq >= 1:
                last_ref = f"refs/retake/{_ref_component(session_id)}/{last_seq}"
                try:
                    last_commit = _git(root, "rev-parse", "--verify", last_ref, timeout=timeout)
                    last_tree = _git(root, "rev-parse", f"{last_commit}^{{tree}}", timeout=timeout)
                    if tree == last_tree:
                        return None
                except Exception:
                    pass

        commit_args = [tree]
        if head is not None:
            commit_args.extend(["-p", head])

        for attempt in range(20):
            seq = max(minimum_seq + attempt, _next_ref_seq(root, session_id, timeout=timeout))
            ref = f"refs/retake/{_ref_component(session_id)}/{seq}"
            commit_id = _git(
                root,
                "commit-tree",
                *commit_args,
                env=env,
                input_text=f"Retake snapshot {session_id} #{seq}\n",
                timeout=timeout,
            )
            try:
                _git(root, "update-ref", ref, commit_id, "", env=env, timeout=timeout)
                return SnapshotResult(seq, ref, commit_id, str(root), created_at, tree)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                continue

    return None


def record_snapshot(
    *,
    session_id: str,
    cwd: str | Path,
    tool_use_id: str | None = None,
    deduplicate: bool = True,
    timeout: float = RUN_TIMEOUT,
) -> SnapshotResult | None:
    """Create a snapshot and its DB row. Hook callers pass ``HOOK_TIMEOUT``."""
    root = git_root(cwd, timeout=timeout)
    if root is None:
        return None
    for attempt in range(10):
        with Store() as store:
            minimum_seq = store.next_snapshot_seq(session_id)
            snapshot = create_snapshot(
                cwd,
                session_id,
                minimum_seq=minimum_seq,
                deduplicate=deduplicate,
                timeout=timeout,
            )
            if snapshot is None:
                return None
            try:
                store.add_snapshot(
                    session_id=session_id,
                    seq=snapshot.seq,
                    tool_use_id=tool_use_id,
                    ref=snapshot.ref,
                    commit_id=snapshot.commit_id,
                    cwd=snapshot.cwd,
                    created_at=snapshot.created_at,
                )
                return snapshot
            except sqlite3.IntegrityError:
                # Another writer took this seq in the DB; drop our orphan ref.
                try:
                    _git(root, "update-ref", "-d", snapshot.ref, timeout=timeout)
                except Exception:
                    pass
                continue
    return None


def default_settings_path() -> Path:
    return Path.home() / ".claude" / "settings.json"


def _read_settings(path: Path) -> dict[str, Any]:
    target = path.resolve()
    if not target.exists():
        return {}
    raw = target.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("settings JSON must contain an object")
    return value


def _post_tool_hooks(settings: dict[str, Any]) -> list[Any]:
    hooks = settings.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        raise ValueError("settings 'hooks' must contain an object")
    post_tool_use = hooks.setdefault("PostToolUse", [])
    if not isinstance(post_tool_use, list):
        raise ValueError("settings 'hooks.PostToolUse' must contain a list")
    return post_tool_use


def _is_ours(value: Any) -> bool:
    """True only for a hook entry this tool installed.

    Matches the exact command ``install_hook`` would write now, any command
    ending in our marker comment ``HOOK_MARKER`` (so entries installed from a
    different venv path are still recognised), or the bare pre-marker
    ``retake snap record`` command. Nothing is guessed from executable names.
    """
    if not isinstance(value, dict) or value.get("type") != "command":
        return False
    cmd = value.get("command")
    if not isinstance(cmd, str):
        return False
    cmd = cmd.strip()
    return (
        cmd == get_hook_command()
        or cmd.endswith(f" snap record {HOOK_MARKER}")
        or cmd == HOOK_COMMAND
    )


def _write_settings(path: Path, settings: dict[str, Any]) -> Path | None:
    target_path = path.resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    mode = 0o644
    if target_path.exists():
        mode = target_path.stat().st_mode & 0o777

    backup: Path | None = None
    if path.exists() or target_path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        backup = path.with_name(f"{path.name}.bak-{stamp}")
        shutil.copy2(target_path if target_path.exists() else path, backup)

    payload = json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{target_path.name}.", dir=target_path.parent)
    try:
        os.chmod(temp_name, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target_path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return backup


def install_hook(path: Path) -> tuple[bool, Path | None]:
    settings = _read_settings(path)
    post_tool_use = _post_tool_hooks(settings)
    for group in post_tool_use:
        if isinstance(group, dict) and isinstance(group.get("hooks"), list):
            if any(_is_ours(hook) for hook in group["hooks"]):
                return False, None

    our_hook = {"type": "command", "command": get_hook_command()}
    target = next(
        (
            group
            for group in post_tool_use
            if isinstance(group, dict)
            and group.get("matcher") == HOOK_MATCHER
            and isinstance(group.get("hooks"), list)
        ),
        None,
    )
    if target is None:
        post_tool_use.append({"matcher": HOOK_MATCHER, "hooks": [our_hook]})
    else:
        target["hooks"].append(our_hook)
    return True, _write_settings(path, settings)


def uninstall_hook(path: Path) -> tuple[bool, Path | None]:
    settings = _read_settings(path)
    post_tool_use = _post_tool_hooks(settings)
    changed = False
    retained: list[Any] = []
    for group in post_tool_use:
        if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
            retained.append(group)
            continue
        hooks = [hook for hook in group["hooks"] if not _is_ours(hook)]
        if len(hooks) != len(group["hooks"]):
            changed = True
        if hooks:
            updated = dict(group)
            updated["hooks"] = hooks
            retained.append(updated)

    if not changed:
        return False, None

    if retained:
        settings["hooks"]["PostToolUse"] = retained
    else:
        hooks_dict = settings.get("hooks")
        if isinstance(hooks_dict, dict):
            hooks_dict.pop("PostToolUse", None)
            if not hooks_dict:
                settings.pop("hooks", None)

    return True, _write_settings(path, settings)


def log_snap_error(exc: BaseException) -> None:
    try:
        home = retake_home()
        home.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).isoformat()
        with (home / "snap.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp} {type(exc).__name__}: {exc}\n")
    except BaseException:
        pass
