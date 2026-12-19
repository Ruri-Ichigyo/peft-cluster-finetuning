#!/usr/bin/env python3
"""Cancel a Slurm job associated with an experiment, with explicit confirmation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import ConfirmationRequired, ConfigError, print_json, require_confirmation, run_command
from slurm.job_state import TERMINAL_STATES, add_event, load_state, save_state
from slurm.monitor_job import refresh_state, resolve_experiment
from slurm.slurm_query import cancel_sbatch, query_job

Runner = Callable[..., dict[str, Any]]


def cancel_experiment(
    experiment_dir: Path,
    *,
    job_id: str | None = None,
    assume_yes: bool = False,
    runner: Runner = run_command,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Any]:
    state = load_state(experiment_dir)
    target_job = str(job_id or state.get("job_id") or "")
    if not target_job:
        raise ConfigError("No job id recorded in state; pass --job-id")
    before = query_job(target_job, runner)
    if before.get("state") in TERMINAL_STATES:
        raise ConfigError(
            f"Job {target_job} is already {before.get('state')} ({before.get('state_raw')}); nothing to cancel"
        )
    require_confirmation(
        f"Cancel Slurm job {target_job} for experiment {experiment_dir} "
        f"(current state: {before.get('state') or before.get('state_raw')})?",
        assume_yes=assume_yes,
        input_fn=input_fn,
    )
    result = cancel_sbatch(target_job, runner)
    if not result["ok"]:
        add_event(state, "cancel_failed", job_id=target_job, note=(result.get("stderr") or result.get("error") or "scancel failed"))
        save_state(experiment_dir, state)
        raise ConfigError(
            "scancel failed: " + (result.get("stderr") or result.get("error") or "unknown error")
        )
    add_event(state, "cancel_requested", job_id=target_job, note="scancel accepted")
    if target_job == str(state.get("job_id")):
        refresh_state(state, experiment_dir, runner=runner)
    else:
        save_state(experiment_dir, state)
    return {
        "job_id": target_job,
        "cancel_requested": True,
        "state": state.get("state"),
        "last_slurm_status": state.get("last_slurm_status"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cancel a Slurm PEFT job")
    parser.add_argument("--experiment-dir", default=None)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--yes", action="store_true", help="Confirm cancellation (explicit approval)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        experiment_dir = resolve_experiment(
            experiment_dir=args.experiment_dir,
            job_id=args.job_id,
            work_dir=args.work_dir,
        )
        outcome = cancel_experiment(
            experiment_dir,
            job_id=args.job_id,
            assume_yes=args.yes,
        )
    except (ConfigError, ConfirmationRequired) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print_json(outcome)
    else:
        print(f"cancel requested for job {outcome['job_id']}; state={outcome['state']}")
        print("verify with monitor_job.py; cancellation can take a few seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
