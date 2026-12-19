# Slurm Best Practices

## Required discovery before submission

Read-only probes on the login node:

```bash
sinfo --version
sinfo -o "%P %a %l %D %G %C %m %T"
sinfo -N -o "%N %P %G %m %C %T %E"
squeue -u "$USER"
scontrol show node <node>
sacctmgr -n -P show assoc user="$USER" format=Account,GrpTRES,QOS,DefaultQOS
```

The skill wraps these in `cluster/query_partitions.py` and also checks:

- `cluster/detect_cluster.py`: Slurm client availability, login vs allocation;
- `cluster/detect_gpu.py`: `nvidia-smi` GPUs visible locally;
- `cluster/detect_environment.py`: Python/conda/modules/containers and storage
  file systems, free space, writability.

## Resource requests

The planner produces a `ResourcePlan` with:

- partition, account, QoS (never assumed; must come from config/profile/live);
- nodes, GPUs per node, total GPUs;
- CPUs per task, total CPUs (nodes x cpus_per_task);
- host memory per node (`--mem`), GPU memory validation;
- wall time;
- launcher (`python`, `torchrun`, or `accelerate`).

Checks performed by `cluster/resource_planner.py`:

- partition exists and is `up` if live discovery was provided;
- partition has enough nodes, GPUs/node, CPUs/node, memory/node, and wall-time
  limit;
- account/user `GrpTRES` limits (GPUs, CPUs, memory, wall time) are not
  exceeded;
- per-GPU memory estimate fits usable GPU memory (90% default);
- GPU memory is known (profile/config or inferred from GPU type).

### GPU directive forms

```bash
# Generic GRES
#SBATCH --gres=gpu:4

# Typed GRES (some Slurm configurations)
#SBATCH --gres=gpu:a100:4

# Newer equivalent
#SBATCH --gpus-per-node=4
```

Configure the site's form in `cluster/site_profiles/<cluster>.yaml`:

```yaml
slurm:
  gpu_request: gres            # or gpus_per_node
  gres_include_gpu_type: false # true -> --gres=gpu:<type>:N
  gres_gpu_type: a100
```

### Accounts, QoS, time limits

- `--account` and `--qos` are optional only if the cluster has a usable default
  association; otherwise the submission fails. The planner displays the
  resolved values.
- `time` is formatted as `HH:MM:SS` (or `D-HH:MM:SS` input accepted).
- When `resources.time` is unset, the planner estimates wall time from
  token counts / throughput / launch overhead and rounds up. Check the
  estimate against the partition limit.

## Generated job script rules

- `#SBATCH --nodes`, `--ntasks-per-node=1`, `--cpus-per-task`, `--mem`,
  `--time`, `--output`, `--error`.
- `set -euo pipefail`, `cd` to the experiment directory.
- Environment setup from the site profile (module purge/load, venv, conda).
- GPU validation with `nvidia-smi` (on compute nodes).
- Deterministic thread limits: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `TOKENIZERS_PARALLELISM=false`.
- Only one distributed launcher: either `srun ... torchrun` or
  `srun ... accelerate launch` (or single-GPU `python`). Never nest torchrun
  inside accelerate.
- Log paths are absolute under the experiment directory, so they remain
  discoverable even when the job starts in another working directory.
- `bash -n` validates syntax; `sbatch --test-only` validates scheduling and
  resource limits before a real submission.

## Job lifecycle

States persisted in `slurm_job.json`:

```text
PREPARED -> SUBMITTED -> PENDING -> RUNNING -> COMPLETED
                                          \-> FAILED / TIMEOUT / CANCELLED
```

Slurm raw states map as follows:

| Slurm state | Toolkit state |
|-------------|---------------|
| PENDING, CONFIGURING, REQUEUED, SUSPENDED | PENDING |
| RUNNING, COMPLETING, SIGNALING, STAGE_OUT | RUNNING |
| COMPLETED | COMPLETED (FAILED if exit code != 0) |
| TIMEOUT, DEADLINE | TIMEOUT |
| CANCELLED | CANCELLED |
| FAILED, NODE_FAIL, BOOT_FAIL, PREEMPTED, OUT_OF_MEMORY, REVOKED | FAILED |

`monitor_job.py` queries `squeue` for active jobs, then `sacct` for completed
jobs (using `-X` allocation rows), and falls back to `scontrol show job`.
Avoid tight polling: default watch interval is 60 seconds (minimum 10).

## Confirmation and safety

- `submit_job.py` requires explicit confirmation (`--yes` for non-interactive
  runs) before `sbatch`; without it, the command fails closed after writing
  artifacts in `PREPARED` state.
- `cancel_job.py` requires confirmation before `scancel`.
- Never bypass scheduler limits; if account limits reject a request, reduce
  resources or ask the administrator for a larger allocation.
- Never modify system-level Slurm configuration, and never put credentials in
  configs or scripts.
- Login nodes are for editing/submission only.

## Job arrays and dependencies (extension guidance)

For hyperparameter sweeps, Slurm job arrays (`sbatch --array=0-N`) and
dependencies (`--dependency=afterok:<jobid>`) are a natural fit: one array task
per LoRA rank/config, followed by an evaluation job with `afterok`. This version
of the skill does not implement an array submitter; generate each experiment
with `submit_job.py` and submit the generated sbatch files via a site-approved
array wrapper if desired. Preserve per-task experiment directories and
state files so each rank/experiment remains independently recoverable.

## Useful commands

```bash
squeue -u "$USER"
scontrol show job <jobid>
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,NodeList -X
scancel <jobid>
```
