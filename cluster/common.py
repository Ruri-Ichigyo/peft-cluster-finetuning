"""Shared stdlib-only helpers for the peft-cluster-finetuning toolkit.

The toolkit deliberately keeps its discovery and Slurm layers dependency-light:
PyYAML is the only third-party requirement for cluster/planner/Slurm tooling.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

SKILL_DIR = Path(__file__).resolve().parent.parent


class ConfigError(ValueError):
    """Raised when a configuration or site profile is malformed."""


class ConfirmationRequired(RuntimeError):
    """Raised when a mutating action needs an explicit confirmation."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings; values in *override* win."""
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"YAML file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a mapping at the top level of {path}")
    return data


def dump_yaml(data: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(data), sort_keys=False, allow_unicode=True)


def atomic_write_text(path: str | os.PathLike[str], text: str, mode: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: str | os.PathLike[str], data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_command(
    args: list[str],
    *,
    timeout: float = 15.0,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    input_text: str | None = None,
) -> dict[str, Any]:
    """Run a command without a shell; never raises for command failures."""
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            input=input_text,
            check=False,
        )
    except FileNotFoundError:
        return {
            "args": list(args),
            "returncode": None,
            "stdout": "",
            "stderr": f"command not found: {args[0]}",
            "error": "not_found",
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "args": list(args),
            "returncode": None,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "error": f"timeout after {timeout}s",
        }
    except OSError as exc:
        return {
            "args": list(args),
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
            "error": "os_error",
        }
    return {
        "args": list(args),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "error": None,
    }


_TIME_RE = re.compile(
    r"^(?:(?P<days>\d+)-)?(?P<hours>\d+):(?P<minutes>\d{1,2})(?::(?P<seconds>\d{1,2}))?$"
)


def parse_slurm_time(value: Any) -> int:
    """Parse a Slurm wall-time value into seconds.

    Accepts bare numbers (minutes) and Slurm's ``HH:MM[:SS]`` /
    ``DD-HH:MM[:SS]`` forms.
    """
    if isinstance(value, bool):
        raise ConfigError(f"Invalid time value: {value!r}")
    if isinstance(value, (int, float)):
        if value < 0:
            raise ConfigError(f"Time must be non-negative: {value!r}")
        return int(math.ceil(float(value) * 60))
    if not isinstance(value, str):
        raise ConfigError(f"Invalid time value: {value!r}")
    text = value.strip()
    if text.lower() in {"infinite", "unlimited", "none", ""}:
        raise ConfigError(f"Not a finite wall-time value: {value!r}")
    if re.fullmatch(r"\d+", text):
        return int(text) * 60
    match = _TIME_RE.match(text)
    if not match:
        raise ConfigError(
            f"Invalid time {value!r}; expected minutes, HH:MM:SS, or D-HH:MM:SS"
        )
    days = int(match.group("days") or 0)
    hours = int(match.group("hours"))
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds") or 0)
    if minutes >= 60 or seconds >= 60:
        raise ConfigError(f"Invalid time {value!r}; minutes/seconds must be below 60")
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def format_slurm_time(seconds: int | float) -> str:
    seconds = max(0, int(math.ceil(float(seconds))))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


_MEM_RE = re.compile(r"^\s*(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>[KMGT]?)(?:B)?\s*$", re.I)
_UNIT_TO_GB = {"": 1.0 / 1024, "K": 1.0 / (1024 * 1024), "M": 1.0 / 1024, "G": 1.0, "T": 1024.0}


def parse_memory_gb(value: Any) -> float:
    """Parse a memory request into GB.

    Bare numbers are interpreted as GB (because configuration files use that
    convention). Slurm-style strings with a unit are honoured explicitly.
    """
    if isinstance(value, bool):
        raise ConfigError(f"Invalid memory value: {value!r}")
    if isinstance(value, (int, float)):
        if value <= 0:
            raise ConfigError(f"Memory must be positive: {value!r}")
        return float(value)
    if not isinstance(value, str):
        raise ConfigError(f"Invalid memory value: {value!r}")
    match = _MEM_RE.match(value)
    if not match:
        raise ConfigError(f"Invalid memory value: {value!r}")
    number = float(match.group("num"))
    if number <= 0:
        raise ConfigError(f"Memory must be positive: {value!r}")
    return number * _UNIT_TO_GB[match.group("unit").upper()]


def format_memory_spec(gb: float) -> str:
    """Return a Slurm ``--mem`` value in gigabytes (rounded up)."""
    whole = max(1, int(math.ceil(float(gb))))
    return f"{whole}G"


def require_confirmation(
    action: str,
    *,
    assume_yes: bool,
    input_fn: Callable[[str], str] = input,
    stream: Any = None,
) -> None:
    """Gate a mutating action behind a human decision.

    Non-interactive callers must pass an explicit ``--yes``; otherwise the
    operation fails closed instead of assuming consent.
    """
    if assume_yes:
        return
    stream = stream or sys.stdout
    if not sys.stdin.isatty():
        raise ConfirmationRequired(
            f"{action} requires confirmation; rerun with --yes after explicit approval"
        )
    print(f"{action}", file=stream)
    answer = input_fn("Proceed? [y/N] ").strip().lower()
    if answer not in {"y", "yes"}:
        raise ConfirmationRequired("Cancelled by user")


def print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
