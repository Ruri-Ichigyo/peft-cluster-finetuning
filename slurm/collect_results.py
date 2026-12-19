#!/usr/bin/env python3
"""Collect logs, adapter, checkpoints, evaluation metrics, and write report.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import (
    ConfigError,
    atomic_write_text,
    load_yaml,
    print_json,
    run_command,
    utc_now_iso,
)
from scripts.validate_checkpoint import inspect_all_checkpoints
from slurm.job_state import ACTIVE_STATES, TERMINAL_STATES, load_state, save_state
from slurm.monitor_job import log_paths, refresh_state, resolve_experiment

Runner = Callable[..., dict[str, Any]]


def _file_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False, "size_bytes": None}
    try:
        size = path.stat().st_size
    except OSError:
        size = None
    return {"path": str(path), "exists": True, "size_bytes": size}


def _tail(path: Path, lines: int = 30) -> list[str]:
    if not path.is_file():
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def _adapter_report(adapter_dir: Path) -> dict[str, Any]:
    config_file = adapter_dir / "adapter_config.json"
    weights = None
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        candidate = adapter_dir / name
        if candidate.is_file() and candidate.stat().st_size > 0:
            weights = candidate
            break
    return {
        "dir": str(adapter_dir),
        "exists": adapter_dir.is_dir(),
        "config": _file_info(config_file),
        "weights": _file_info(weights) if weights else {"path": None, "exists": False, "size_bytes": None},
        "valid": config_file.is_file() and weights is not None,
    }


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"_error": f"could not parse {path}"}
    return data if isinstance(data, dict) else {"_value": data}


def _write_report(
    experiment_dir: Path,
    state: dict[str, Any],
    result: dict[str, Any],
) -> None:
    plan = state.get("resources") or {}
    lines = [
        f"# Experiment Report: {state.get('name') or experiment_dir.name}",
        "",
        f"- Generated: {result['collected_at']}",
        f"- Experiment ID: `{state.get('experiment_id')}`",
        f"- Experiment directory: `{experiment_dir}`",
        f"- State: **{state.get('state')}**",
        f"- Job ID: `{state.get('job_id')}`",
        f"- Exit code: `{state.get('exit_code')}`",
        f"- Verified success: **{result['verified_success']}**",
        "",
        "## Resource Plan",
        "",
        f"- Partition: `{plan.get('partition')}`  Account: `{plan.get('account')}`  QoS: `{plan.get('qos')}`",
        f"- Allocation: {plan.get('nodes')} node(s) x {plan.get('gpus_per_node')} GPU(s), "
        f"{plan.get('cpus_per_task')} CPUs/task, {plan.get('memory_spec')} memory, wall time {plan.get('time_limit')}",
        f"- Launcher: `{plan.get('launcher')}`  GPU: `{plan.get('gpu_type')}`",
        f"- Estimated GPU memory: {plan.get('required_gpu_memory_gb')} GB/GPU; "
        f"estimated walltime: {plan.get('estimated_walltime_minutes')} min",
        "",
        "## Artifacts",
        "",
        f"- Adapter directory: `{result['adapter']['dir']}` (valid={result['adapter']['valid']})",
        f"- Training summary: `{result['training_summary']['path']}` (exists={result['training_summary']['exists']})",
        f"- Evaluation metrics: `{result['evaluation']['path']}` (exists={result['evaluation']['exists']})",
        "",
        "## Checkpoints",
        "",
    ]
    if result["checkpoints"]:
        for ckpt in result["checkpoints"]:
            lines.append(
                f"- `{Path(ckpt['path']).name}`: valid={ckpt['valid']} step={ckpt['step']} "
                f"weights={ckpt['weights']} optimizer={ckpt['has_optimizer']} scheduler={ckpt['has_scheduler']}"
            )
            for warning in ckpt["warnings"]:
                lines.append(f"  - warning: {warning}")
            for error in ckpt["errors"]:
                lines.append(f"  - error: {error}")
    else:
        lines.append("- No checkpoint-N directories found")
    lines += [
        "",
        "## Jobs / Attempts",
        "",
    ]
    for attempt in state.get("attempts") or []:
        lines.append(
            f"- attempt {attempt.get('attempt')}: job `{attempt.get('job_id')}` state={attempt.get('state')} "
            f"parent={attempt.get('parent_job_id')} checkpoint={attempt.get('checkpoint')} "
            f"config=`{attempt.get('config_file')}`"
        )
    lines += ["", "## Evaluation", ""]
    if result["evaluation"]["metrics"]:
        lines.append("```json")
        lines.append(json.dumps(result["evaluation"]["metrics"], indent=2))
        lines.append("```")
    else:
        lines.append("- No evaluation metrics.json found")
    lines += ["", "## Logs", ""]
    lines.append(f"- stdout: `{result['logs']['stdout']['path']}` (exists={result['logs']['stdout']['exists']})")
    lines.append(f"- stderr: `{result['logs']['stderr']['path']}` (exists={result['logs']['stderr']['exists']})")
    if result["logs"]["stdout_tail"]:
        lines += ["", "### stdout tail", "", "```text", *result["logs"]["stdout_tail"], "```"]
    if result["logs"]["stderr_tail"]:
        lines += ["", "### stderr tail", "", "```text", *result["logs"]["stderr_tail"], "```"]
    lines += ["", "## Warnings", ""]
    if result["warnings"]:
        lines.extend(f"- {warning}" for warning in result["warnings"])
    else:
        lines.append("- None")
    lines += ["", "## Next Steps", ""]
    if state.get("state") in ACTIVE_STATES:
        lines.append("- Job is still active; run `monitor_job.py` again later.")
    elif result["verified_success"]:
        lines.append("- Adapter and logs verified. Optional: run `scripts/export_adapter.py` or evaluate further.")
    else:
        lines.append(
            "- Inspect logs and `monitor_job.py`; if a valid checkpoint exists, resume with "
            "`submit_job.py --resume-from <experiment_dir>`."
        )
    lines.append("")
    atomic_write_text(experiment_dir / "report.md", "\n".join(lines))


def collect_results(
    experiment_dir: Path,
    *,
    runner: Runner = run_command,
    update_slurm: bool = True,
    tail_lines: int = 30,
) -> dict[str, Any]:
    state = load_state(experiment_dir)
    if update_slurm and state.get("job_id"):
        refresh_state(state, experiment_dir, runner=runner)
    config_path = experiment_dir / state.get("config_file", "config.yaml")
    config: dict[str, Any] = {}
    if config_path.is_file():
        try:
            config = load_yaml(config_path)
        except ConfigError:
            config = {}
    stdout_path, stderr_path = log_paths(state, experiment_dir)
    adapter = _adapter_report(experiment_dir / "adapter")
    checkpoints = inspect_all_checkpoints(experiment_dir / "checkpoints")
    eval_path = experiment_dir / "evaluation" / "metrics.json"
    eval_metrics = _read_json_if_exists(eval_path)
    training_summary_path = experiment_dir / "training_summary.json"
    training_summary = _read_json_if_exists(training_summary_path)
    warnings: list[str] = []
    errors: list[str] = []

    for warning in state.get("warnings") or []:
        warnings.append(str(warning))
    if not config_path.is_file():
        warnings.append(f"config file not found: {config_path}")
    if state.get("job_id") is None:
        warnings.append("no job id recorded")
    state_name = state.get("state")
    if state_name in ACTIVE_STATES:
        warnings.append(f"job is still active ({state_name})")
    if state_name in TERMINAL_STATES and state_name != "COMPLETED":
        errors.append(f"job ended with state {state_name} (slurm raw: {(state.get('last_slurm_status') or {}).get('state_raw')})")
    if state_name == "COMPLETED" and state.get("exit_code") not in (0, None):
        errors.append(f"job completed with non-zero exit code {state.get('exit_code')}")
    if state_name == "COMPLETED" and not adapter["valid"]:
        errors.append("job completed but adapter artifacts are missing or invalid")
    if state_name == "COMPLETED" and not stdout_path.is_file():
        warnings.append(f"stdout log not found: {stdout_path}")
    evaluation_enabled = bool((config.get("evaluation") or {}).get("run_after_training", False))
    if evaluation_enabled and eval_metrics is None:
        warnings.append("evaluation.run_after_training is true but evaluation/metrics.json is missing")

    verified_success = (
        state_name == "COMPLETED"
        and adapter["valid"]
        and state.get("exit_code") in (0, None)
        and not errors
    )
    result = {
        "collected_at": utc_now_iso(),
        "experiment_dir": str(experiment_dir),
        "state": state_name,
        "job": {
            "job_id": state.get("job_id"),
            "exit_code": state.get("exit_code"),
            "last_slurm_status": state.get("last_slurm_status"),
        },
        "adapter": adapter,
        "checkpoints": checkpoints,
        "training_summary": {
            **_file_info(training_summary_path),
            "data": training_summary,
        },
        "evaluation": {
            **_file_info(eval_path),
            "metrics": eval_metrics,
        },
        "logs": {
            "stdout": _file_info(stdout_path),
            "stderr": _file_info(stderr_path),
            "stdout_tail": _tail(stdout_path, tail_lines),
            "stderr_tail": _tail(stderr_path, tail_lines),
        },
        "verified_success": verified_success,
        "warnings": warnings,
        "errors": errors,
    }
    state["results"] = result
    save_state(experiment_dir, state)
    _write_report(experiment_dir, state, result)
    result["report"] = str(experiment_dir / "report.md")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect results for a Slurm PEFT experiment")
    parser.add_argument("--experiment-dir", default=None)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--no-slurm", action="store_true", help="Do not query Slurm; use persisted state")
    parser.add_argument("--tail", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        experiment_dir = resolve_experiment(
            experiment_dir=args.experiment_dir,
            job_id=args.job_id,
            work_dir=args.work_dir,
        )
        result = collect_results(
            experiment_dir,
            update_slurm=not args.no_slurm,
            tail_lines=args.tail,
        )
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print_json(result)
    else:
        print(f"experiment: {result['experiment_dir']}")
        print(f"state: {result['state']}  exit_code: {result['job']['exit_code']}")
        print(f"adapter valid: {result['adapter']['valid']}  verified_success: {result['verified_success']}")
        print(f"report: {result['report']}")
        for warning in result["warnings"]:
            print(f"warning: {warning}")
        for error in result["errors"]:
            print(f"error: {error}")
    return 0 if result["verified_success"] or result["state"] in ACTIVE_STATES else 1


if __name__ == "__main__":
    raise SystemExit(main())
