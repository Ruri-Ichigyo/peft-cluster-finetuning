"""Generate self-contained Slurm batch scripts from a validated resource plan."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import (
    ConfigError,
    SKILL_DIR,
    atomic_write_text,
    format_memory_spec,
    parse_memory_gb,
    parse_slurm_time,
    format_slurm_time,
    print_json,
)

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_PLACEHOLDER_RE = re.compile(r"@@([A-Z0-9_]+)@@")


def sanitize_job_name(name: str) -> str:
    raw = str(name or "peft-job").strip()
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-.")
    safe = safe[:80] or "peft-job"
    return safe


def _safe_directive_value(label: str, value: Any) -> str:
    text = str(value).strip()
    if not text or not _SAFE_NAME.match(text):
        raise ConfigError(
            f"Invalid {label} {value!r}: use only letters, digits, '_', '.', and '-'"
        )
    return text


def _gpu_directive(plan: Mapping[str, Any], profile: Mapping[str, Any]) -> str:
    gpus = int(plan["gpus_per_node"])
    slurm_profile = profile.get("slurm") or {}
    mode = slurm_profile.get("gpu_request", "gres")
    if mode == "gpus_per_node":
        return f"#SBATCH --gpus-per-node={gpus}"
    gpu_type = ""
    if slurm_profile.get("gres_include_gpu_type"):
        raw_type = slurm_profile.get("gres_gpu_type") or plan.get("gpu_type")
        if not raw_type:
            raise ConfigError(
                "slurm.gres_include_gpu_type is true but neither slurm.gres_gpu_type "
                "nor a gpu_type is available"
            )
        gpu_type = _safe_directive_value("GRES GPU type", str(raw_type).replace(" ", ""))
        return f"#SBATCH --gres=gpu:{gpu_type}:{gpus}"
    return f"#SBATCH --gres=gpu:{gpus}"


def _sbatch_header(
    plan: Mapping[str, Any],
    profile: Mapping[str, Any],
    experiment_dir: Path,
    job_name: str,
) -> str:
    partition = _safe_directive_value("partition", plan.get("partition") or "")
    lines = [
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --partition={partition}",
    ]
    if plan.get("account"):
        lines.append(f"#SBATCH --account={_safe_directive_value('account', plan['account'])}")
    if plan.get("qos"):
        lines.append(f"#SBATCH --qos={_safe_directive_value('qos', plan['qos'])}")
    lines.extend(
        [
            f"#SBATCH --nodes={int(plan['nodes'])}",
            "#SBATCH --ntasks-per-node=1",
            _gpu_directive(plan, profile),
            f"#SBATCH --cpus-per-task={int(plan['cpus_per_task'])}",
        ]
    )
    memory_spec = plan.get("memory_spec")
    if not memory_spec:
        memory_spec = format_memory_spec(parse_memory_gb(plan["memory_gb"]))
    lines.append(f"#SBATCH --mem={memory_spec}")
    time_limit = plan.get("time_limit")
    if not time_limit:
        raise ConfigError("Resource plan has no time_limit; configure resources.time or enable estimation")
    lines.append(f"#SBATCH --time={format_slurm_time(parse_slurm_time(time_limit))}")
    # Absolute log paths avoid depending on Slurm's --chdir resolution.
    lines.append(f"#SBATCH --output={experiment_dir}/logs/%x-%j.out")
    lines.append(f"#SBATCH --error={experiment_dir}/logs/%x-%j.err")
    return "\n".join(lines)


def _env_setup(profile: Mapping[str, Any]) -> str:
    env = profile.get("environment") or {}
    method = env.get("setup_method", "none")
    slurm = profile.get("slurm") or {}
    lines: list[str] = []
    if method == "modules" or env.get("modules"):
        if slurm.get("module_purge"):
            lines.append("module purge")
        modules = env.get("modules") or []
        if modules:
            lines.append("module load " + " ".join(shlex.quote(str(m)) for m in modules))
    if method == "venv":
        activate = str(Path(str(env["venv_path"])) / "bin" / "activate")
        lines.append(f"source {shlex.quote(activate)}")
    elif method == "conda":
        if env.get("conda_sh"):
            lines.append(f"source {shlex.quote(str(env['conda_sh']))}")
        elif env.get("modules"):
            # Loaded modules may provide conda; rely on the active shell hook.
            lines.append('eval "$(conda shell.bash hook)"')
        else:
            lines.append('eval "$(conda shell.bash hook)"')
        lines.append(f"conda activate {shlex.quote(str(env['conda_env']))}")
    elif method == "none" and not env.get("modules"):
        return "# no environment setup configured"
    if not lines:
        return "# no environment setup configured"
    return "\n".join(lines)


def _env_exports(plan: Mapping[str, Any], profile: Mapping[str, Any], distributed: Mapping[str, Any]) -> str:
    gpus_per_node = max(1, int(plan["gpus_per_node"]))
    cpus = max(1, int(plan["cpus_per_task"]))
    omp_threads = max(1, cpus // gpus_per_node)
    nccl = dict((profile.get("distributed") or {}).get("nccl") or {})
    nccl.update((distributed.get("nccl") or {}))
    lines = [
        f"export OMP_NUM_THREADS={omp_threads}",
        f"export MKL_NUM_THREADS={omp_threads}",
        "export TOKENIZERS_PARALLELISM=false",
        "export PYTHONUNBUFFERED=1",
    ]
    if nccl.get("debug"):
        lines.append(f"export NCCL_DEBUG={shlex.quote(str(nccl['debug']))}")
    if nccl.get("socket_ifname"):
        lines.append(f"export NCCL_SOCKET_IFNAME={shlex.quote(str(nccl['socket_ifname']))}")
    if nccl.get("ib_disable") is not None:
        lines.append(f"export NCCL_IB_DISABLE={'1' if nccl['ib_disable'] else '0'}")
    return "\n".join(lines)


def _gpu_check() -> str:
    return (
        'if command -v nvidia-smi >/dev/null 2>&1; then\n'
        "  nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader\n"
        "else\n"
        '  echo "[peft-cluster] nvidia-smi not found on this host" >&2\n'
        "fi"
    )


def _python_cmd(profile: Mapping[str, Any]) -> str:
    python = (profile.get("environment") or {}).get("python") or "python"
    python = str(python)
    if "\n" in python or "\r" in python:
        raise ConfigError("environment.python must not contain newlines")
    return shlex.quote(python)


def _master_block(plan: Mapping[str, Any], distributed: Mapping[str, Any]) -> str:
    master_port = distributed.get("master_port", "auto")
    if master_port == "auto" or master_port is None:
        port_expr = "$((20000 + SLURM_JOB_ID % 20000))"
    else:
        port_expr = str(int(master_port))
    return "\n".join(
        [
            'mapfile -t HOSTS < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-${SLURM_NODELIST:?SLURM_NODELIST is not set}}")',
            'if [ "${#HOSTS[@]}" -eq 0 ]; then echo "[peft-cluster] no hosts resolved from SLURM_JOB_NODELIST" >&2; exit 1; fi',
            'export MASTER_ADDR="${MASTER_ADDR:-${HOSTS[0]}}"',
            f'export MASTER_PORT="${{MASTER_PORT:-{port_expr}}}"',
            'export NNODES="${SLURM_NNODES:?SLURM_NNODES is not set}"',
            f"export GPUS_PER_NODE={int(plan['gpus_per_node'])}",
        ]
    )


def _launch_command(
    plan: Mapping[str, Any],
    profile: Mapping[str, Any],
    distributed: Mapping[str, Any],
    *,
    train_script: str,
    config_file: str,
) -> tuple[str, str]:
    """Return (launch_command, master_block)."""
    nodes = int(plan["nodes"])
    gpus = int(plan["gpus_per_node"])
    launcher = str(plan.get("launcher") or ("python" if nodes * gpus == 1 else "torchrun"))
    python = _python_cmd(profile)
    script_arg = shlex.quote(train_script)
    config_arg = shlex.quote(config_file)
    master = ""

    if nodes == 1 and gpus == 1:
        command = f"{python} -u {script_arg} --config {config_arg}"
        return command, master

    if nodes == 1:
        if launcher == "accelerate":
            command = "\n".join(
                [
                    "accelerate launch \\",
                    "  --multi_gpu \\",
                    f"  --num_processes={gpus} \\",
                    f"  {script_arg} --config {config_arg}",
                ]
            )
            return command, master
        torchrun_cmd = f"{python} -m torch.distributed.run"
        command = "\n".join(
            [
                "srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --kill-on-bad-exit=1 \\",
                f"  {torchrun_cmd} --standalone --nproc_per_node={gpus} \\",
                f"  {script_arg} --config {config_arg}",
            ]
        )
        return command, master

    master = _master_block(plan, distributed)
    torchrun_cmd = f"{python} -m torch.distributed.run"
    if launcher == "accelerate":
        inner = (
            'exec accelerate launch --multi_gpu --num_machines="$NNODES" '
            '--machine_rank="${SLURM_NODEID:-${SLURM_PROCID}}" '
            '--main_process_ip="$MASTER_ADDR" --main_process_port="$MASTER_PORT" '
            '--num_processes="$((NNODES * GPUS_PER_NODE))" "$1" --config "$2"'
        )
        command = "\n".join(
            [
                'srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --kill-on-bad-exit=1 \\',
                f"  bash -c {shlex.quote(inner)} _ {script_arg} {config_arg}",
            ]
        )
        return command, master
    inner = (
        f'exec {torchrun_cmd} --nnodes="$NNODES" --nproc_per_node="$GPUS_PER_NODE" '
        + '--node_rank="${SLURM_NODEID:-${SLURM_PROCID}}" '
        '--master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" "$1" --config "$2"'
    )
    command = "\n".join(
        [
            'srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --kill-on-bad-exit=1 \\',
            f"  bash -c {shlex.quote(inner)} _ {script_arg} {config_arg}",
        ]
    )
    return command, master


def _evaluate_command(
    profile: Mapping[str, Any],
    *,
    config_file: str,
    evaluate_script: str,
    adapter_dir: str = "adapter",
    output_dir: str = "evaluation",
) -> str:
    python = _python_cmd(profile)
    return (
        f"{python} -u {shlex.quote(evaluate_script)} --config {shlex.quote(config_file)} "
        f"--adapter {shlex.quote(adapter_dir)} --output {shlex.quote(output_dir)}/metrics.json"
    )


def select_template(nodes: int, gpus_per_node: int) -> Path:
    if nodes == 1 and gpus_per_node == 1:
        name = "single_gpu.sbatch"
    elif nodes == 1:
        name = "single_node_multi_gpu.sbatch"
    else:
        name = "multi_node_multi_gpu.sbatch"
    path = TEMPLATE_DIR / name
    if not path.is_file():
        raise ConfigError(f"Slurm template not found: {path}")
    return path


def render_sbatch(
    plan: Mapping[str, Any] | Any,
    *,
    experiment_dir: str | Path,
    profile: Mapping[str, Any],
    config_file: str = "config.yaml",
    train_script: str = "scripts/train.py",
    distributed: Mapping[str, Any] | None = None,
    evaluation: Mapping[str, Any] | None = None,
    job_name: str | None = None,
    template_path: str | Path | None = None,
) -> str:
    plan_dict = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
    if not plan_dict.get("feasible", True):
        errors = plan_dict.get("errors") or ["resource plan is infeasible"]
        raise ConfigError("Cannot generate sbatch from an infeasible plan: " + "; ".join(map(str, errors)))
    nodes = int(plan_dict["nodes"])
    gpus = int(plan_dict["gpus_per_node"])
    if nodes < 1 or gpus < 1:
        raise ConfigError("nodes and gpus_per_node must be >= 1")
    exp_dir = Path(experiment_dir).expanduser().resolve()
    exp_text = str(exp_dir)
    if any(ch in exp_text for ch in ("\n", "\r", " ")):
        raise ConfigError(
            "experiment_dir must not contain whitespace or newlines (Slurm --output parsing and shell safety)"
        )
    name = sanitize_job_name(job_name or plan_dict.get("experiment_name") or "peft-job")
    distributed = dict(distributed or {})
    profile_norm = dict(profile)
    header = _sbatch_header(plan_dict, profile_norm, exp_dir, name)
    launch, master = _launch_command(
        plan_dict,
        profile_norm,
        distributed,
        train_script=train_script,
        config_file=config_file,
    )
    eval_command = "# evaluation not requested (evaluation.run_after_training is false)"
    if (evaluation or {}).get("run_after_training"):
        eval_command = _evaluate_command(
            profile_norm,
            config_file=config_file,
            evaluate_script=str((evaluation or {}).get("script", "scripts/evaluate.py")),
        )
    template = Path(template_path) if template_path else select_template(nodes, gpus)
    text = template.read_text(encoding="utf-8")
    tokens = {
        "SBATCH_HEADER": header,
        "EXPERIMENT_DIR": shlex.quote(exp_text),
        "ENV_SETUP": _env_setup(profile_norm),
        "MASTER_BLOCK": master or "# single-node job; no cross-node rendezvous needed",
        "GPU_CHECK": _gpu_check(),
        "ENV_EXPORTS": _env_exports(plan_dict, profile_norm, distributed),
        "LAUNCH_COMMAND": launch,
        "EVAL_COMMAND": eval_command,
    }

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in tokens:
            raise ConfigError(f"Unresolved template placeholder: {key}")
        return tokens[key]

    rendered = _PLACEHOLDER_RE.sub(replace, text)
    leftover = _PLACEHOLDER_RE.search(rendered)
    if leftover:
        raise ConfigError(f"Unresolved template placeholder: {leftover.group(1)}")
    if not rendered.endswith("\n"):
        rendered += "\n"
    return rendered


def write_sbatch(path: str | Path, text: str) -> None:
    atomic_write_text(path, text, mode=0o755)


def _main() -> int:
    parser = argparse.ArgumentParser(description="Generate a Slurm batch script from an experiment config")
    parser.add_argument("--config", required=True)
    parser.add_argument("--site-profile", default=None)
    parser.add_argument("--experiment-dir", required=True, help="Absolute shared experiment directory")
    parser.add_argument("--output", default=None, help="Output sbatch path (default: <experiment-dir>/job.sbatch)")
    parser.add_argument("--plan-json", default=None, help="Optional precomputed ResourcePlan JSON")
    parser.add_argument("--partition-json", default=None, help="Optional query_partitions.py JSON for verification")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from cluster.resource_planner import format_plan_summary, plan_resources
    from slurm.config_loader import load_experiment_config

    try:
        config, profile, _pp, _cp = load_experiment_config(args.config, site_profile_selector=args.site_profile)
        if args.plan_json:
            plan_dict = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
        else:
            partition_info = None
            if args.partition_json:
                query = json.loads(Path(args.partition_json).read_text(encoding="utf-8"))
                name = (config.get("resources") or {}).get("partition") or (profile.get("slurm") or {}).get("partition")
                partition_info = next((p for p in query.get("partitions", []) if p.get("name") == name), None)
            plan = plan_resources(config, profile, partition_info=partition_info)
            if not plan.feasible:
                print(format_plan_summary(plan), file=sys.stderr)
                return 1
            plan_dict = plan.to_dict()
        eval_cfg = dict(config.get("evaluation") or {})
        eval_script = Path(str(eval_cfg.get("script", "scripts/evaluate.py")))
        if not eval_script.is_absolute():
            eval_script = SKILL_DIR / eval_script
        eval_cfg["script"] = str(eval_script)
        text = render_sbatch(
            plan_dict,
            experiment_dir=args.experiment_dir,
            profile=profile,
            train_script=str(SKILL_DIR / "scripts" / "train.py"),
            distributed=config.get("distributed") or {},
            evaluation=eval_cfg,
        )
        output = Path(args.output) if args.output else Path(args.experiment_dir).expanduser() / "job.sbatch"
        write_sbatch(output, text)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print_json({"output": str(output), "job_name": sanitize_job_name(plan_dict.get("experiment_name", "peft-job"))})
    else:
        print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
