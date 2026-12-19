#!/usr/bin/env python3
"""Validate, plan, generate, and (after confirmation) submit a Slurm PEFT job."""

from __future__ import annotations

import argparse
import copy
import json
import shlex
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import (
    ConfigError,
    ConfirmationRequired,
    SKILL_DIR,
    atomic_write_text,
    dump_yaml,
    print_json,
    require_confirmation,
    run_command,
    utc_now_iso,
)
from cluster.detect_cluster import detect_cluster
from cluster.query_partitions import query_cluster
from cluster.resource_planner import format_plan_summary, plan_resources
from slurm.config_loader import (
    apply_cli_overrides,
    load_experiment_config,
    runtime_path_warnings,
    validate_config,
)
from slurm.generate_sbatch import render_sbatch, sanitize_job_name, write_sbatch
from slurm.job_state import (
    ACTIVE_STATES,
    STATE_FILE,
    add_attempt,
    add_event,
    load_state,
    new_state,
    save_state,
    set_state,
)
from slurm.slurm_query import (
    query_job,
    submit_sbatch,
    test_only_sbatch,
    validate_sbatch_syntax,
)

Runner = Callable[..., dict[str, Any]]


def _slug(name: str, limit: int = 32) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(name or "peft"))
    safe = safe.strip("-._") or "peft"
    return safe[:limit]


def new_experiment_dir(work_dir: Path, name: str, subdir: str = "experiments") -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = f"exp_{stamp}_{_slug(name)}"
    parent = work_dir / subdir
    candidate = parent / base
    suffix = 2
    while candidate.exists():
        candidate = parent / f"{base}_{suffix}"
        suffix += 1
    return candidate


def _partition_info_from_query(query: Mapping[str, Any], partition: str | None) -> dict[str, Any] | None:
    if not partition:
        return None
    for item in query.get("partitions") or []:
        if item.get("name") == partition:
            return item
    return None


def _load_offline_partition_query(path: str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"Partition query file must contain a JSON object: {path}")
    return data


def _write_experiment_artifacts(
    *,
    experiment_dir: Path,
    config: dict[str, Any],
    profile: dict[str, Any],
    plan: dict[str, Any],
    config_filename: str = "config.yaml",
    job_script_filename: str = "job.sbatch",
) -> str:
    experiment_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("logs", "checkpoints", "adapter", "evaluation"):
        (experiment_dir / sub).mkdir(parents=True, exist_ok=True)
    experiment = config.setdefault("experiment", {})
    experiment["dir"] = str(experiment_dir)
    if not experiment.get("name"):
        experiment["name"] = plan.get("experiment_name") or experiment_dir.name
    atomic_write_text(experiment_dir / config_filename, dump_yaml(config))
    atomic_write_text(experiment_dir / "cluster_profile.yaml", dump_yaml(profile))
    evaluation = dict(config.get("evaluation") or {})
    eval_script = evaluation.get("script", "scripts/evaluate.py")
    if not Path(str(eval_script)).is_absolute():
        eval_script = str(SKILL_DIR / str(eval_script))
    evaluation["script"] = eval_script
    train_script = str(SKILL_DIR / "scripts" / "train.py")
    text = render_sbatch(
        plan,
        experiment_dir=experiment_dir,
        profile=profile,
        config_file=config_filename,
        train_script=train_script,
        distributed=config.get("distributed") or {},
        evaluation=evaluation,
        job_name=None,
    )
    write_sbatch(experiment_dir / job_script_filename, text)
    return str(experiment_dir / job_script_filename)


def _check_job_files(
    config: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    check_files: bool,
) -> list[str]:
    return runtime_path_warnings(config, profile, check_files=check_files)


def _validate_generated_script(
    script_path: str,
    runner: Runner,
    *,
    test_only: bool,
) -> None:
    syntax = validate_sbatch_syntax(script_path, runner)
    if not syntax["ok"]:
        raise ConfigError(
            f"Generated sbatch failed bash syntax check: {syntax.get('stderr') or syntax.get('error')}"
        )
    if test_only:
        tested = test_only_sbatch(script_path, runner)
        if not tested["ok"]:
            raise ConfigError(
                "sbatch --test-only rejected the generated script: "
                + (tested.get("stderr") or tested.get("stdout") or "unknown error").strip()
            )


def _confirm_submission(
    *,
    plan: Mapping[str, Any],
    experiment_dir: Path,
    job_script: Path,
    assume_yes: bool,
    input_fn: Callable[[str], str],
) -> None:
    summary = format_plan_summary(plan)
    message = (
        f"\nSubmit Slurm job:\n{summary}\n"
        f"experiment: {experiment_dir}\n"
        f"script: {job_script}\n"
        f"command: sbatch --parsable {shlex.quote(str(job_script))}"
    )
    require_confirmation(message, assume_yes=assume_yes, input_fn=input_fn)


def prepare_new_job(
    args: argparse.Namespace,
    *,
    runner: Runner = run_command,
) -> dict[str, Any]:
    """Prepare all artifacts for a new job and return a context dict."""
    config, profile, profile_path, config_path = load_experiment_config(
        args.config,
        resources_path=getattr(args, "resources", None),
        training_path=getattr(args, "training", None),
        site_profile_selector=getattr(args, "site_profile", None),
    )
    apply_cli_overrides(config, args)
    validate_config(config)

    if getattr(args, "experiment_dir", None):
        experiment_dir = Path(args.experiment_dir).expanduser().resolve()
        if (experiment_dir / STATE_FILE).exists():
            raise ConfigError(
                f"{experiment_dir} already contains {STATE_FILE}; use --resume-from for an existing experiment"
            )
    elif (config.get("experiment") or {}).get("dir"):
        experiment_dir = Path(config["experiment"]["dir"]).expanduser().resolve()
        if (experiment_dir / STATE_FILE).exists():
            raise ConfigError(
                f"{experiment_dir} already contains {STATE_FILE}; use --resume-from for an existing experiment"
            )
    else:
        work_dir = (profile.get("storage") or {}).get("work_dir")
        if not work_dir:
            raise ConfigError(
                "No experiment directory: set storage.work_dir in the site profile, "
                "experiment.dir in the config, or pass --experiment-dir"
            )
        subdir = (profile.get("storage") or {}).get("experiments_subdir") or "experiments"
        experiment_dir = new_experiment_dir(
            Path(work_dir),
            (config.get("experiment") or {}).get("name", "peft"),
            subdir=str(subdir),
        )
    config.setdefault("experiment", {})["dir"] = str(experiment_dir)

    check_files = not bool(getattr(args, "dry_run", False))
    warnings = list(_check_job_files(config, profile, check_files=check_files))

    cluster_info = detect_cluster()
    dry_run = bool(getattr(args, "dry_run", False))
    partition_json = getattr(args, "partition_json", None)
    query: dict[str, Any] | None = None
    if partition_json:
        query = _load_offline_partition_query(partition_json)
    elif cluster_info.get("slurm_available"):
        account = (config.get("resources") or {}).get("account") or (profile.get("slurm") or {}).get("account")
        query = query_cluster(account=account, runner=runner)
    elif not dry_run:
        raise ConfigError(
            "Slurm client commands are not available on this host; run on a login node or use --dry-run"
        )
    else:
        warnings.append("Slurm client commands are not available; planning uses site profile values only")

    partition = (config.get("resources") or {}).get("partition") or (profile.get("slurm") or {}).get("partition")
    plan_partition = None
    plan_limits = None
    if query is not None:
        plan_partition = _partition_info_from_query(query, partition)
        if plan_partition is None and partition:
            available = ", ".join(str(p.get("name")) for p in query.get("partitions") or []) or "<none>"
            raise ConfigError(f"Partition {partition!r} was not found in Slurm discovery (available: {available})")
        plan_limits = query.get("limits")

    plan = plan_resources(config, profile, partition_info=plan_partition, limits=plan_limits)
    warnings.extend(plan.warnings)
    if not plan.feasible:
        summary = format_plan_summary(plan)
        raise ConfigError("Resource plan is infeasible:\n" + summary)
    plan_dict = plan.to_dict()
    plan_dict["experiment_name"] = (config.get("experiment") or {}).get("name") or experiment_dir.name

    job_script = _write_experiment_artifacts(
        experiment_dir=experiment_dir,
        config=config,
        profile=profile,
        plan=plan_dict,
    )
    test_only = bool(cluster_info.get("slurm_available")) and not dry_run
    _validate_generated_script(job_script, runner, test_only=test_only)

    state = new_state(
        experiment_id=experiment_dir.name,
        experiment_dir=experiment_dir,
        name=plan_dict.get("experiment_name") or experiment_dir.name,
        plan=plan_dict,
    )
    state["warnings"] = warnings
    state["config_path_original"] = str(config_path)
    state["site_profile_path"] = str(profile_path)
    save_state(experiment_dir, state)
    return {
        "config": config,
        "profile": profile,
        "profile_path": profile_path,
        "config_path": config_path,
        "experiment_dir": experiment_dir,
        "plan": plan_dict,
        "job_script": Path(job_script),
        "state": state,
        "warnings": warnings,
        "cluster_info": cluster_info,
    }


def _load_resume_context(
    args: argparse.Namespace,
    *,
    runner: Runner,
) -> dict[str, Any]:
    source = getattr(args, "resume_from", None) or getattr(args, "experiment_dir", None)
    if not source:
        raise ConfigError("Resume requires --resume-from EXPERIMENT_DIR or --experiment-dir EXPERIMENT_DIR")
    experiment_dir = Path(source).expanduser().resolve()
    state = load_state(experiment_dir)
    previous_state = copy.deepcopy(state)
    if (state.get("state") in ACTIVE_STATES) and state.get("job_id"):
        status = query_job(str(state["job_id"]), runner)
        if status.get("state") in ACTIVE_STATES:
            raise ConfigError(
                f"Job {state['job_id']} is still {status.get('state')} ({status.get('state_raw')}); "
                "monitor it or cancel it before resubmitting"
            )
        if status.get("state") == "UNKNOWN":
            raise ConfigError(
                f"Cannot verify that job {state['job_id']} has ended; run monitor_job.py first "
                "and only resume after the previous job is terminal"
            )
        if status.get("exit_code") is not None and status["exit_code"] == 0:
            set_state(state, "COMPLETED", job_id=str(state["job_id"]), note="confirmed terminal by resume check")
        else:
            mapped = status.get("state") if status.get("state") in {"FAILED", "TIMEOUT", "CANCELLED"} else "FAILED"
            state["exit_code"] = status.get("exit_code")
            set_state(state, mapped, job_id=str(state["job_id"]), note="confirmed terminal by resume check")
        save_state(experiment_dir, state)

    config_file = experiment_dir / "config.yaml"
    if not config_file.is_file():
        raise ConfigError(f"Experiment config not found: {config_file}")
    profile_selector = getattr(args, "site_profile", None) or str(experiment_dir / "cluster_profile.yaml")
    config, profile, profile_path, config_path = load_experiment_config(
        config_file,
        resources_path=getattr(args, "resources", None),
        training_path=getattr(args, "training", None),
        site_profile_selector=profile_selector,
    )
    apply_cli_overrides(config, args)
    validate_config(config)

    checkpoint = getattr(args, "resume_checkpoint", None)
    if checkpoint:
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        if not checkpoint_path.is_dir():
            raise ConfigError(f"Resume checkpoint directory not found: {checkpoint_path}")
    else:
        from scripts.validate_checkpoint import find_latest_valid_checkpoint

        checkpoint_path = find_latest_valid_checkpoint(experiment_dir / "checkpoints")
        if checkpoint_path is None:
            if getattr(args, "restart", False):
                checkpoint_path = None
            else:
                raise ConfigError(
                    "No valid checkpoint found under "
                    f"{experiment_dir / 'checkpoints'}; refusing to restart from scratch "
                    "(pass --restart to submit a fresh attempt in the same experiment directory)"
                )
    if checkpoint_path is not None:
        (config.setdefault("training", {}))["resume_from_checkpoint"] = str(checkpoint_path)
    else:
        (config.get("training") or {}).pop("resume_from_checkpoint", None)

    warnings = list(_check_job_files(config, profile, check_files=True))
    cluster_info = detect_cluster()
    if not cluster_info.get("slurm_available"):
        raise ConfigError("Slurm client commands are not available; cannot submit a resume job")
    query = query_cluster(
        account=(config.get("resources") or {}).get("account") or (profile.get("slurm") or {}).get("account"),
        runner=runner,
    )
    partition = (config.get("resources") or {}).get("partition") or (profile.get("slurm") or {}).get("partition")
    partition_info = _partition_info_from_query(query, partition)
    if partition_info is None:
        raise ConfigError(f"Partition {partition!r} was not found in Slurm discovery")
    plan = plan_resources(config, profile, partition_info=partition_info, limits=query.get("limits"))
    warnings.extend(plan.warnings)
    if not plan.feasible:
        raise ConfigError("Resource plan is infeasible:\n" + format_plan_summary(plan))
    plan_dict = plan.to_dict()
    plan_dict["experiment_name"] = state.get("name") or (config.get("experiment") or {}).get("name")

    attempts = state.get("attempts") or []
    next_attempt = max((int(a.get("attempt", 0)) for a in attempts), default=0) + 1
    previous_attempt = next_attempt - 1
    for artifact_name in ("adapter", "evaluation"):
        source_artifact = experiment_dir / artifact_name
        if source_artifact.is_dir() and any(source_artifact.iterdir()):
            archive_target = experiment_dir / f"{artifact_name}.attempt_{previous_attempt}"
            if not archive_target.exists():
                shutil.copytree(source_artifact, archive_target)
            else:
                warnings.append(
                    f"archive already exists, kept as-is: {archive_target}"
                )
    if previous_state.get("state") == "COMPLETED":
        warnings.append(
            "previous attempt is COMPLETED; ensure max_steps/num_train_epochs extends training "
            "or the resumed job may stop immediately"
        )
    config_filename = f"config.attempt_{next_attempt}.yaml"
    job_script_filename = f"job.attempt_{next_attempt}.sbatch"
    parent_job_id = state.get("job_id")
    job_script = _write_experiment_artifacts(
        experiment_dir=experiment_dir,
        config=config,
        profile=profile,
        plan=plan_dict,
        config_filename=config_filename,
        job_script_filename=job_script_filename,
    )
    _validate_generated_script(job_script, runner, test_only=True)
    state["resources"] = plan_dict
    state["config_file"] = config_filename
    state["job_script"] = job_script_filename
    state["parent_job_id"] = str(parent_job_id) if parent_job_id else state.get("parent_job_id")
    state["warnings"] = warnings
    state["state"] = "PREPARED"
    state["completed_at"] = None
    state["exit_code"] = None
    add_event(
        state,
        "resume_prepared",
        job_id=str(parent_job_id) if parent_job_id else None,
        note=f"checkpoint={checkpoint_path}" if checkpoint_path else "fresh attempt",
    )
    save_state(experiment_dir, state)
    return {
        "config": config,
        "profile": profile,
        "experiment_dir": experiment_dir,
        "plan": plan_dict,
        "job_script": Path(job_script),
        "state": state,
        "warnings": warnings,
        "cluster_info": cluster_info,
        "resume_attempt": next_attempt,
        "resume_config": config_filename,
        "resume_job_script": job_script_filename,
        "parent_job_id": str(parent_job_id) if parent_job_id else None,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "previous_state": previous_state,
    }


def execute_submission(
    args: argparse.Namespace,
    *,
    runner: Runner = run_command,
    input_fn: Callable[[str], str] = input,
) -> int:
    dry_run = bool(getattr(args, "dry_run", False))
    try:
        if getattr(args, "resume_from", None) or (getattr(args, "resume", False) and getattr(args, "experiment_dir", None)):
            ctx = _load_resume_context(args, runner=runner)
        else:
            ctx = prepare_new_job(args, runner=runner)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    state = ctx["state"]
    plan = ctx["plan"]
    experiment_dir: Path = ctx["experiment_dir"]
    job_script: Path = ctx["job_script"]
    job_name = sanitize_job_name(plan.get("experiment_name") or experiment_dir.name)

    if not dry_run:
        state_before_confirmation = copy.deepcopy(state)
        try:
            _confirm_submission(
                plan=plan,
                experiment_dir=experiment_dir,
                job_script=job_script,
                assume_yes=bool(getattr(args, "yes", False)),
                input_fn=input_fn,
            )
        except ConfirmationRequired as exc:
            # Restore the pre-resume state so an aborted confirmation does not
            # erase the terminal status of the previous attempt.
            restore_state = ctx.get("previous_state") or state_before_confirmation
            add_event(
                restore_state,
                "resume_confirmation_declined" if ctx.get("previous_state") else "submit_confirmation_declined",
                job_id=ctx.get("parent_job_id"),
            )
            save_state(experiment_dir, restore_state)
            print(f"not submitted: {exc}", file=sys.stderr)
            return 1
        result = submit_sbatch(str(job_script), runner)
        if not result["ok"]:
            failure_state = copy.deepcopy(ctx.get("previous_state") or state)
            add_event(
                failure_state,
                "submit_failed",
                job_id=ctx.get("parent_job_id"),
                note=(result.get("stderr") or result.get("error") or "sbatch failed").strip(),
            )
            save_state(experiment_dir, failure_state)
            print(
                "error: sbatch failed: "
                + (result.get("stderr") or result.get("error") or result.get("stdout") or "unknown error"),
                file=sys.stderr,
            )
            return 1
        job_id = result["job_id"]
        added = add_attempt(
            state,
            parent_job_id=ctx.get("parent_job_id"),
            config_file=state.get("config_file", "config.yaml"),
            job_script=state.get("job_script", "job.sbatch"),
            checkpoint=ctx.get("checkpoint"),
        )
        added["job_id"] = job_id
        added["state"] = "SUBMITTED"
        now = utc_now_iso()
        added["submitted_at"] = now
        added["stdout"] = str(experiment_dir / "logs" / f"{job_name}-{job_id}.out")
        added["stderr"] = str(experiment_dir / "logs" / f"{job_name}-{job_id}.err")
        set_state(state, "SUBMITTED", job_id=job_id, note="sbatch accepted")
        state["submitted_at"] = now
        state["attempts"][-1]["submitted_at"] = now
        save_state(experiment_dir, state)
        summary = {
            "job_id": job_id,
            "experiment_dir": str(experiment_dir),
            "job_script": str(job_script),
            "stdout": added["stdout"],
            "stderr": added["stderr"],
            "state": "SUBMITTED",
        }
        if args.json:
            print_json(summary)
        else:
            print(f"submitted job {job_id}")
            print(f"experiment: {experiment_dir}")
            print(f"logs: {added['stdout']} / {added['stderr']}")
            print(f"monitor: python slurm/monitor_job.py --experiment-dir {experiment_dir}")
        return 0

    summary = {
        "dry_run": True,
        "submitted": False,
        "experiment_dir": str(experiment_dir),
        "job_script": str(job_script),
        "state": state.get("state"),
        "plan": plan,
        "warnings": ctx.get("warnings", []),
        "resume_attempt": ctx.get("resume_attempt"),
        "checkpoint": ctx.get("checkpoint"),
    }
    if args.json:
        print_json(summary)
    else:
        print(format_plan_summary(plan))
        print(f"experiment: {experiment_dir}")
        print(f"script: {job_script}")
        print("dry run: artifacts written; nothing submitted")
        for warning in ctx.get("warnings", []):
            print(f"warning: {warning}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan and submit a PEFT fine-tuning job on Slurm (confirmation required)"
    )
    parser.add_argument("--config", default=None, help="Experiment YAML config (required for new jobs)")
    parser.add_argument("--resources", default=None, help="Optional resources YAML")
    parser.add_argument("--training", default=None, help="Optional training YAML")
    parser.add_argument("--site-profile", default=None, help="Site profile name or YAML path")
    parser.add_argument("--experiment-dir", default=None, help="Explicit experiment directory")
    parser.add_argument("--partition", default=None)
    parser.add_argument("--account", default=None)
    parser.add_argument("--qos", default=None)
    parser.add_argument("--nodes", type=int, default=None)
    parser.add_argument("--gpus-per-node", type=int, default=None)
    parser.add_argument("--cpus-per-task", type=int, default=None)
    parser.add_argument("--memory", default=None)
    parser.add_argument("--time", default=None)
    parser.add_argument("--gpu-type", default=None)
    parser.add_argument("--gpu-memory-gb", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps")
    parser.add_argument(
        "--launcher",
        choices=("torchrun", "accelerate"),
        default=None,
        help="Override distributed.launcher for multi-GPU/multi-node jobs",
    )
    parser.add_argument("--name", default=None)
    parser.add_argument("--partition-json", default=None, help="Offline query_partitions JSON (testing/planning)")
    parser.add_argument("--dry-run", action="store_true", help="Generate artifacts and validate locally; do not submit")
    parser.add_argument("--yes", action="store_true", help="Confirm job submission (explicit approval)")
    parser.add_argument("--resume-from", default=None, metavar="EXPERIMENT_DIR", help="Resume an existing experiment")
    parser.add_argument("--resume", action="store_true", help="Treat --experiment-dir as an existing experiment to resume")
    parser.add_argument("--resume-checkpoint", default=None, help="Checkpoint directory to resume from")
    parser.add_argument("--restart", action="store_true", help="With --resume, submit a fresh attempt if no valid checkpoint exists")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.resume_from and not (args.resume and args.experiment_dir):
        if not args.config:
            parser.error("--config is required unless resuming an existing experiment")
    return execute_submission(args)


if __name__ == "__main__":
    raise SystemExit(main())
