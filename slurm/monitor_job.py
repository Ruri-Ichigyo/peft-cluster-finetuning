#!/usr/bin/env python3
"""Refresh and persist Slurm job state for an experiment."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import ConfigError, print_json, run_command, utc_now_iso
from slurm.job_state import (
    ACTIVE_STATES,
    TERMINAL_STATES,
    find_experiment_by_job,
    load_state,
    save_state,
    set_state,
)
from slurm.slurm_query import query_job

Runner = Callable[..., dict[str, Any]]


def _update_attempt(state: dict[str, Any], job_id: str, new_state: str, exit_code: int | None) -> None:
    for attempt in reversed(state.get("attempts") or []):
        if str(attempt.get("job_id")) == str(job_id):
            attempt["state"] = new_state
            if exit_code is not None:
                attempt["exit_code"] = exit_code
            if new_state in TERMINAL_STATES and not attempt.get("completed_at"):
                attempt["completed_at"] = utc_now_iso()
            break


def refresh_state(
    state: dict[str, Any],
    experiment_dir: Path,
    *,
    runner: Runner = run_command,
    query_fn: Callable[[str, Runner], dict[str, Any]] = query_job,
) -> dict[str, Any]:
    job_id = state.get("job_id")
    previous = state.get("state")
    if not job_id:
        return {"state": previous, "changed": False, "job_id": None, "note": "no job id recorded"}
    status = query_fn(str(job_id), runner)
    mapped = status.get("state") or "UNKNOWN"
    exit_code = status.get("exit_code")
    changed = mapped != previous
    if mapped != "UNKNOWN":
        if mapped == "COMPLETED" and exit_code not in (None, 0):
            mapped = "FAILED"
        if mapped != previous:
            set_state(
                state,
                mapped,
                job_id=str(job_id),
                note=(status.get("state_raw") or status.get("node_or_reason") or None),
            )
            _update_attempt(state, str(job_id), mapped, exit_code)
        elif exit_code is not None and state.get("exit_code") != exit_code:
            state["exit_code"] = exit_code
        if exit_code is not None:
            state["exit_code"] = exit_code
            _update_attempt(state, str(job_id), mapped, exit_code)
        state["last_slurm_status"] = {
            "queried_at": utc_now_iso(),
            "state_raw": status.get("state_raw"),
            "state": mapped,
            "exit_code": exit_code,
            "elapsed": status.get("elapsed"),
            "node_or_reason": status.get("node_or_reason"),
            "partition": status.get("partition") or state.get("partition"),
            "source": status.get("source"),
        }
        if status.get("source") == "sacct" and mapped in TERMINAL_STATES:
            state["completed_at"] = state.get("completed_at") or utc_now_iso()
        save_state(experiment_dir, state)
    return {
        "state": state.get("state"),
        "changed": changed,
        "job_id": str(job_id),
        "status": status,
    }


def _tail(path: Path, lines: int = 20) -> list[str]:
    if not path.is_file():
        return []
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return content[-lines:]


def log_paths(state: dict[str, Any], experiment_dir: Path) -> tuple[Path, Path]:
    job_id = str(state.get("job_id") or "")
    attempt = None
    for item in reversed(state.get("attempts") or []):
        if str(item.get("job_id")) == job_id:
            attempt = item
            break
    if attempt and attempt.get("stdout"):
        return Path(attempt["stdout"]), Path(attempt.get("stderr") or "")
    logs = experiment_dir / "logs"
    if job_id:
        matches = sorted(logs.glob(f"*-{job_id}.out"))
        if matches:
            out = matches[-1]
            return out, out.with_suffix(".err")
    return logs / "train.out", logs / "train.err"


def resolve_experiment(
    *,
    experiment_dir: str | None,
    job_id: str | None,
    work_dir: str | None = None,
) -> Path:
    if experiment_dir:
        return Path(experiment_dir).expanduser().resolve()
    if job_id:
        found = find_experiment_by_job(job_id, work_dir=work_dir)
        if found is None:
            raise ConfigError(
                f"No experiment state found for job {job_id}; pass --experiment-dir directly"
            )
        return found
    raise ConfigError("Provide --experiment-dir or --job-id")


def _print_status(state: dict[str, Any], experiment_dir: Path, *, tail_lines: int = 20) -> None:
    stdout, stderr = log_paths(state, experiment_dir)
    print(f"experiment: {experiment_dir}")
    print(f"job_id: {state.get('job_id')}  state: {state.get('state')}  exit_code: {state.get('exit_code')}")
    last = state.get("last_slurm_status") or {}
    if last:
        print(
            f"slurm: raw={last.get('state_raw')} elapsed={last.get('elapsed')} "
            f"reason={last.get('node_or_reason')} source={last.get('source')}"
        )
    if state.get("state") in ACTIVE_STATES:
        print("hint: monitor again later; avoid tight polling loops")
    if tail_lines > 0:
        for label, path in (("stdout", stdout), ("stderr", stderr)):
            lines = _tail(path, tail_lines)
            if lines:
                print(f"--- {label} tail ({path}) ---")
                for line in lines:
                    print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monitor a Slurm PEFT experiment")
    parser.add_argument("--experiment-dir", default=None)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--work-dir", default=None, help="Shared work dir to search for experiment state")
    parser.add_argument("--watch", action="store_true", help="Refresh repeatedly until terminal or max polls")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between polls (minimum 10)")
    parser.add_argument("--max-polls", type=int, default=1)
    parser.add_argument("--tail", type=int, default=20, help="Log tail lines to display (0 disables)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        experiment_dir = resolve_experiment(
            experiment_dir=args.experiment_dir,
            job_id=args.job_id,
            work_dir=args.work_dir,
        )
        state = load_state(experiment_dir)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    interval = max(10, args.interval)
    polls = max(1, args.max_polls) if args.watch else 1
    results = []
    for index in range(polls):
        result = refresh_state(state, experiment_dir)
        results.append(result)
        if not args.json:
            _print_status(state, experiment_dir, tail_lines=args.tail if index == polls - 1 else 0)
        if state.get("state") in TERMINAL_STATES:
            break
        if index < polls - 1:
            time.sleep(interval)
    if args.json:
        print_json({"experiment_dir": str(experiment_dir), "state": state, "polls": results})
    return 0 if state.get("state") != "UNKNOWN" else 1


if __name__ == "__main__":
    raise SystemExit(main())
