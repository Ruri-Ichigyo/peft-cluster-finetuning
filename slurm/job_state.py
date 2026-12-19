"""Persistent experiment/job state and discovery helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import ConfigError, atomic_write_json, read_json, utc_now_iso

STATE_FILE = "slurm_job.json"
JOB_STATES = {
    "PREPARED",
    "SUBMITTED",
    "PENDING",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "TIMEOUT",
    "CANCELLED",
    "UNKNOWN",
}
TERMINAL_STATES = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED"}
ACTIVE_STATES = {"SUBMITTED", "PENDING", "RUNNING"}


def new_state(
    *,
    experiment_id: str,
    experiment_dir: str | Path,
    name: str,
    plan: Mapping[str, Any] | Any,
    config_file: str = "config.yaml",
    job_script: str = "job.sbatch",
) -> dict[str, Any]:
    plan_dict = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
    now = utc_now_iso()
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "experiment_dir": str(Path(experiment_dir).expanduser().resolve()),
        "name": name,
        "state": "PREPARED",
        "job_id": None,
        "parent_job_id": None,
        "partition": plan_dict.get("partition"),
        "account": plan_dict.get("account"),
        "qos": plan_dict.get("qos"),
        "job_script": job_script,
        "config_file": config_file,
        "created_at": now,
        "updated_at": now,
        "submitted_at": None,
        "completed_at": None,
        "exit_code": None,
        "resources": plan_dict,
        "attempts": [],
        "events": [],
        "results": {},
    }


def add_event(
    state: dict[str, Any],
    event: str,
    *,
    job_id: str | None = None,
    note: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    entry: dict[str, Any] = {"at": utc_now_iso(), "event": event}
    if job_id:
        entry["job_id"] = str(job_id)
    if note:
        entry["note"] = note
    if extra:
        entry.update(dict(extra))
    state.setdefault("events", []).append(entry)
    state["updated_at"] = entry["at"]


def set_state(
    state: dict[str, Any],
    new_state_name: str,
    *,
    job_id: str | None = None,
    note: str | None = None,
) -> None:
    if new_state_name not in JOB_STATES:
        raise ConfigError(f"Unknown job state: {new_state_name}")
    state["state"] = new_state_name
    now = utc_now_iso()
    state["updated_at"] = now
    if job_id is not None:
        state["job_id"] = str(job_id)
    if new_state_name in TERMINAL_STATES and not state.get("completed_at"):
        state["completed_at"] = now
    attempts = state.get("attempts") or []
    current_job = state.get("job_id")
    for attempt in reversed(attempts):
        if current_job is None or str(attempt.get("job_id")) == str(current_job):
            attempt["state"] = new_state_name
            if job_id is not None and attempt.get("job_id") is None:
                attempt["job_id"] = str(job_id)
            break
    add_event(state, f"state:{new_state_name}", job_id=state.get("job_id"), note=note)


def add_attempt(
    state: dict[str, Any],
    *,
    parent_job_id: str | None = None,
    config_file: str,
    job_script: str,
    checkpoint: str | None = None,
    attempt_number: int | None = None,
) -> dict[str, Any]:
    attempts = state.setdefault("attempts", [])
    if attempt_number is None:
        attempt_number = max((int(a.get("attempt", 0)) for a in attempts), default=0) + 1
    attempt = {
        "attempt": attempt_number,
        "job_id": None,
        "parent_job_id": str(parent_job_id) if parent_job_id is not None else None,
        "state": "PREPARED",
        "config_file": config_file,
        "job_script": job_script,
        "checkpoint": checkpoint,
        "stdout": None,
        "stderr": None,
        "submitted_at": None,
        "exit_code": None,
    }
    attempts.append(attempt)
    state["config_file"] = config_file
    state["job_script"] = job_script
    state["parent_job_id"] = str(parent_job_id) if parent_job_id is not None else None
    return attempt


def load_state(experiment_dir: str | Path) -> dict[str, Any]:
    path = Path(experiment_dir).expanduser() / STATE_FILE
    if not path.is_file():
        raise ConfigError(f"Experiment state not found: {path}")
    try:
        state = read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot read experiment state {path}: {exc}") from exc
    if not isinstance(state, dict):
        raise ConfigError(f"Invalid experiment state in {path}")
    return state


def save_state(experiment_dir: str | Path, state: Mapping[str, Any]) -> None:
    path = Path(experiment_dir).expanduser() / STATE_FILE
    atomic_write_json(path, state)


def find_experiment_by_job(
    job_id: str,
    *,
    work_dir: str | Path | None = None,
    extra_roots: list[str | Path] | None = None,
) -> Path | None:
    job_id = str(job_id)
    roots: list[Path] = []
    if work_dir is not None:
        root = Path(work_dir).expanduser().resolve()
        roots.append(root / "experiments")
        roots.append(root)
    else:
        cwd = Path.cwd()
        roots.extend([cwd / "experiments", cwd])
        default = cwd / "experiments"
        if default not in roots:
            roots.append(default)
    for extra in extra_roots or []:
        roots.append(Path(extra).expanduser().resolve())

    seen: set[Path] = set()
    candidates: list[Path] = []
    for root in roots:
        if root in seen or not root.is_dir():
            continue
        seen.add(root)
        direct = root / STATE_FILE
        if direct.is_file():
            candidates.append(direct)
        for pattern in ("*/slurm_job.json", "*/*/slurm_job.json"):
            candidates.extend(root.glob(pattern))
    for path in sorted(set(candidates)):
        try:
            state = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        job_ids = {str(state.get("job_id")) if state.get("job_id") is not None else None}
        for attempt in state.get("attempts") or []:
            if attempt.get("job_id") is not None:
                job_ids.add(str(attempt.get("job_id")))
        if job_id in job_ids:
            return path.parent
    return None
