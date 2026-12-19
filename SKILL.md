---
name: peft-cluster-finetuning
description: Fine-tune LLMs with Hugging Face PEFT (LoRA, QLoRA, IA3, AdaLoRA, prefix/prompt tuning) on Slurm HPC clusters — cluster discovery, resource planning, sbatch generation, torchrun/Accelerate distributed training, job lifecycle, checkpoint resume, and result collection. Use whenever fine-tuning must run on a GPU cluster or HPC system, when submitting PEFT jobs with sbatch, estimating GPU/CPU/memory/wall time, running multi-GPU or multi-node training, monitoring/cancelling Slurm jobs, resuming from checkpoints, or collecting adapters, logs, and reports. Not for plain single-machine PEFT questions with no cluster component.
license: GPL-3.0-only
metadata:
  version: 1.0.0
  category: ml-training
  tags: Fine-Tuning, PEFT, LoRA, QLoRA, Slurm, HPC, Distributed-Training, Adapters, Checkpointing
  dependencies: Python>=3.10, PyYAML>=6.0 (login tools); torch>=2.0, transformers>=4.45, peft>=0.13, trl, datasets, accelerate, bitsandbytes (training)
---

# PEFT Cluster Fine-Tuning

Use this skill to run parameter-efficient fine-tuning (PEFT) as real Slurm jobs
on an HPC cluster. Do not merely prepend `sbatch` to a local training command:
discover the cluster, plan resources, generate and validate a job script, obtain
explicit confirmation, submit, monitor, resume from checkpoints, and collect
results. Login nodes are for discovery and orchestration only; training runs on
allocated compute nodes through Slurm.

Paths below are relative to this skill directory. Use a Python with PyYAML for
the login-side tools (the training venv works). `$PY` is used in examples.

## Operating rules

- **Never train or evaluate on a login node.** Submit via `sbatch` and wait for
  compute-node execution. The only exception is an intentional `--dry-run`.
- **Never assume partition, account, QoS, GPU type, GPU memory, or module
  versions.** Use live discovery and a configured site profile. If the plan
  reports missing partition/account/GPU memory, ask the user or read the
  cluster documentation; do not silently default.
- **Require explicit confirmation before submitting or cancelling a job.** Do
  not pass `--yes` unless the user has approved the shown resource plan and
  command. Without confirmation the CLI fails closed.
- **Never overwrite an experiment.** Resume attempts get new config/script
  names and archive the previous adapter/evaluation; checkpoints remain under
  distinct `checkpoint-<step>` directories.
- **Do not wait synchronously for a long training job.** Persist Job ID,
  experiment ID, and state in `slurm_job.json`, report them, and let later
  sessions monitor/collect.
- **Do not bypass scheduler limits or edit system Slurm configuration.** Do not
  expose credentials.

## Tool map

| Area | Files / commands |
|------|------------------|
| Discovery | `cluster/detect_cluster.py`, `cluster/detect_gpu.py`, `cluster/detect_environment.py`, `cluster/query_partitions.py` |
| Site profiles | `cluster/site_profiles/{default,furong,cluster_a,cluster_b}.yaml` |
| Resource planning | `cluster/resource_planner.py`, `references/resource-estimation.md` |
| Slurm scripts | `slurm/generate_sbatch.py`, `slurm/templates/*.sbatch` |
| Lifecycle | `slurm/submit_job.py`, `slurm/monitor_job.py`, `slurm/cancel_job.py`, `slurm/collect_results.py`, `slurm/job_state.py` |
| Runtime training | `scripts/train.py`, `scripts/evaluate.py`, `scripts/validate_checkpoint.py`, `scripts/export_adapter.py` |
| Distributed helpers | `distributed/distributed_env.py`, `distributed/torchrun_launcher.py`, `distributed/accelerate_config.yaml` |
| PEFT reference | `references/peft-methods.md` |
| HPC references | `references/cluster-architecture.md`, `slurm-best-practices.md`, `distributed-training.md`, `resource-estimation.md`, `troubleshooting.md` |

## Workflow

### 1. Discover the cluster (read-only)

```bash
$PY cluster/detect_cluster.py --json
$PY cluster/detect_gpu.py --json          # meaningful on GPU hosts / compute nodes
$PY cluster/detect_environment.py --path /path/to/storage --json
$PY cluster/query_partitions.py --json > /tmp/partitions.json
```

This collects Slurm version/client commands, login-vs-allocation role, partition
availability/nodes/GRES/CPU/memory/time limits, per-node states, the user's
queue, `sacctmgr` association `GrpTRES` limits (if permitted), modules, Python
environments, containers, filesystems, and free space. `nvidia-smi` normally
shows nothing on a login node; `scripts/train.py` and the job script validate
GPUs on compute nodes.

`query_partitions.py` exits non-zero only on Slurm query errors. Missing
`sacctmgr` permission is a warning, not a hard failure.

### 2. Configure the run

Copy or adapt:

- `configs/peft.yaml` — model, PEFT method, dataset, distributed launcher,
  evaluation, planning;
- `configs/resources.yaml` — nodes, GPUs, CPU, memory, wall time, partition,
  account, QoS (main config wins; sibling files auto-merge);
- `configs/training.yaml` — batch sizes, LR, steps, checkpoint cadence,
  sequence length, bf16/fp16, gradient checkpointing;
- `cluster/site_profiles/<site>.yaml` — cluster defaults, environment setup,
  shared storage, NCCL/launcher settings.

Select a profile with `cluster.site_profile` in the config or
`--site-profile NAME|PATH`. `furong.yaml` is a real profile discovered from a
Slurm 24.05.6 GPU cluster (GPU1/GPU2/GPU3; GPFS; venv). `default.yaml` leaves
partition/account/environment/storage unset on purpose. Never assume values
from an example profile for another cluster.

Relative dataset/model paths in a config are resolved against that config
file's directory; `~` and environment variables are expanded. Set
`resources.gpu_type`/`gpu_memory_gb` (or profile defaults) so GPU memory can be
validated.

### 3. Plan resources

```bash
$PY cluster/resource_planner.py --config path/to/config.yaml \
  --partition-json /tmp/partitions.json
```

The planner estimates model/adapter/activation/logits/workspace memory, checks
per-GPU memory and partition/account limits, estimates CPUs/host memory and
wall time when unset, chooses the launcher (`python`, `torchrun`, or
`accelerate`), and reports warnings/assumptions. Infeasible plans list every
error and exit 1. See `references/resource-estimation.md` for formulas.

Key constraints:

- PEFT data-parallel training replicates the full base model on every GPU;
  adding GPUs raises throughput but does not lower per-GPU weight memory.
- QLoRA (4-bit) lowers weight memory; gradient checkpointing lowers activation
  memory; lowering sequence length lowers logits/activation memory.
- Requested GPUs/CPUs/memory/wall time must fit partition and `GrpTRES` limits.

### 4. Generate and validate the job (dry run)

```bash
$PY slurm/submit_job.py --config path/to/config.yaml \
  --partition-json /tmp/partitions.json --dry-run
```

This creates an experiment directory (under `storage.work_dir/experiments`);
copies `config.yaml` and `cluster_profile.yaml`; generates `job.sbatch` from
the matching template (`single_gpu`, `single_node_multi_gpu`,
`multi_node_multi_gpu`); validates shell syntax; and runs
`sbatch --test-only` when Slurm is available and not dry-run.

Inspect the printed plan and generated script before asking the user to
confirm. Generated scripts use `#SBATCH --ntasks-per-node=1`, one
`srun` task per node, `python -m torch.distributed.run` (equivalent to
`torchrun`) or `accelerate launch`, absolute log paths under the experiment
directory, environment setup from the profile, and `nvidia-smi` validation.

### 5. Submit (only after explicit confirmation)

Present the resource request, estimated wall time, experiment directory, and
the exact `sbatch` command to the user. After approval:

```bash
# Interactive confirmation prompt:
$PY slurm/submit_job.py --config path/to/config.yaml

# Or non-interactive after explicit user approval:
$PY slurm/submit_job.py --config path/to/config.yaml --yes
```

Record the returned Job ID and experiment directory. The state file
`<experiment_dir>/slurm_job.json` is updated to `SUBMITTED` with the attempt
record, stdout/stderr paths, and submission parameters. If `sbatch` fails, the
state stays `PREPARED` with a `submit_failed` event.

Useful overrides: `--experiment-dir DIR`, `--partition`, `--account`, `--qos`,
`--nodes`, `--gpus-per-node`, `--cpus-per-task`, `--memory`, `--time`,
`--gpu-type`, `--gpu-memory-gb`, `--name`, `--max-steps`.

### 6. Monitor asynchronously

```bash
$PY slurm/monitor_job.py --experiment-dir <exp_dir>
$PY slurm/monitor_job.py --experiment-dir <exp_dir> --watch --interval 60 --max-polls 10
$PY slurm/monitor_job.py --job-id 123456 --work-dir /shared/work
```

`monitor_job.py` prefers `squeue` for active jobs, then `sacct` for completed
jobs, then `scontrol`; it maps Slurm states to the toolkit lifecycle, records
exit codes, updates the matching attempt, and shows log tails. Avoid tight
polling; the watch interval has a 10-second minimum and defaults to 60 seconds.
State is persisted, so a later agent session can resume monitoring with only
the experiment directory or Job ID (with `--work-dir`).

### 7. Collect and verify results

```bash
$PY slurm/collect_results.py --experiment-dir <exp_dir>
```

It refreshes Slurm state, checks exit code, adapter weights/config,
`training_summary.json`, evaluation metrics, and every checkpoint, then writes
`report.md` and updates `slurm_job.json`. `verified_success` is true only for
`COMPLETED` + exit code 0 (or unavailable) + valid adapter with no errors.
Exit status is 0 for verified success or active jobs, non-zero for failed
terminal jobs/missing deliverables.

### 8. Resume from a checkpoint

```bash
$PY slurm/submit_job.py --resume-from <exp_dir>
```

This refuses to resubmit while the previous job may still be active or if its
state cannot be confirmed terminal. It validates `checkpoint-*` directories
(weights, `trainer_state.json`, optimizer, scheduler, completion marker),
selects the latest valid checkpoint, generates `config.attempt_<N>.yaml` and
`job.attempt_<N>.sbatch` with `training.resume_from_checkpoint` set, archives
previous `adapter/` and `evaluation/` to `*.attempt_<prev>/`, then asks for the
same submission confirmation. The new attempt records `parent_job_id` and the
checkpoint path. Slurm requeue alone does not restore training state; use this
flow after a timeout/failure when a valid checkpoint exists.

Other options: `--resume-checkpoint PATH`, `--restart` (fresh attempt when no
valid checkpoint is desired), `--max-steps N` (often needed when resuming a
completed run). Inspect checkpoints manually with:

```bash
$PY scripts/validate_checkpoint.py <exp_dir>/checkpoints
```

### 9. Cancel

```bash
$PY slurm/cancel_job.py --experiment-dir <exp_dir>   # asks for confirmation
$PY slurm/cancel_job.py --experiment-dir <exp_dir> --yes
```

Cancellation refuses if the job is already terminal, calls `scancel`, and
refreshes state. Verify with `monitor_job.py`; cancellation can take a few
seconds.

## PEFT guidance

Method selection, rank/alpha, target modules, QLoRA quantization, DoRA/rsLoRA/
AdaLoRA/IA3/prefix/prompt tuning, adapter loading/merging, and quality/OOM
troubleshooting are documented in `references/peft-methods.md`. Quick defaults:

- Start with LoRA `r=16`, `lora_alpha=32`, `target_modules: all-linear`.
- Use `peft.method: qlora` with 4-bit NF4 and bf16 compute on tight GPU memory.
- Use `gradient_checkpointing: true`, micro-batch 1, and gradient accumulation
  for long sequences.
- Evaluate on a held-out validation set before merging/exporting.

Training runtime notes:

- `scripts/train.py` supports `lora`, `qlora`, `ia3`, `adalora`,
  `prefix_tuning`, `prompt_tuning`, resolves paths relative to the experiment
  directory, handles `text` or `messages` JSONL datasets, and adapts to TRL/
  Transformers API name changes.
- It writes checkpoints to `checkpoints/checkpoint-<step>` with
  `checkpoint_complete.json` markers, and saves the final adapter and tokenizer
  to `adapter/` on rank 0 plus `training_summary.json` in the experiment dir.
- `evaluation.run_after_training: true` runs `scripts/evaluate.py` after the
  training command in the same batch job and writes `evaluation/metrics.json`
  and `.md`.
- `scripts/export_adapter.py` validates/copies an adapter and can merge it into
  the base model (higher memory; QLoRA merge warns).

## Distributed launch summary

| Scenario | Selection | Generated launch |
|----------|-----------|------------------|
| 1 node, 1 GPU | `python` | `python -u train.py --config config.yaml` |
| 1 node, N GPUs | `torchrun` (or `accelerate`) | `srun` one task -> `torchrun --standalone --nproc_per_node=N` (or `accelerate launch --multi_gpu --num_processes=N`) |
| M nodes, N GPUs/node | `torchrun` (or `accelerate`) | `srun` one task per node (`M` tasks) -> per-task node rank from `SLURM_NODEID`/`SLURM_PROCID`, `MASTER_ADDR` from `scontrol show hostnames`, job-ID-derived `MASTER_PORT` |

See `references/distributed-training.md` for NCCL settings and debugging.

## Experiment state machine

`PREPARED -> SUBMITTED -> PENDING -> RUNNING -> COMPLETED`, with terminal
`FAILED`, `TIMEOUT`, `CANCELLED`, and `UNKNOWN` when Slurm cannot be queried.
`slurm_job.json` stores job ID, attempts (with parent job ID, config/script
names, checkpoint, exit code), events, warnings, and collected results. Do not
delete this file; it is the cross-session recovery anchor.

## Examples

`examples/lora_single_gpu`, `examples/qlora_single_node`, and
`examples/lora_multi_node` are furong-targeted examples using the public model
directory and shared small JSONL data in `examples/data/`. They show:

- single-GPU LoRA (Qwen3-1.7B, RTX 3090 24 GB);
- single-node 2-GPU QLoRA (7B-class model, 4-bit, paged AdamW);
- 2-node 1-GPU LoRA (Qwen3-4B, torchrun across nodes).

For another cluster, adapt the model/dataset/storage paths and create/fill a
site profile from live `query_partitions.py` + administrator details. Never
reuse furong's partition/account on a different cluster.

## References

- `references/peft-methods.md` — LoRA/QLoRA/IA3/AdaLoRA/prefix/prompt tuning,
  adapters, memory/quality fixes.
- `references/cluster-architecture.md` — login vs compute nodes, shared
  storage, experiment layout, site profiles.
- `references/slurm-best-practices.md` — discovery, limits, directives,
  lifecycle, arrays/dependencies guidance, safety.
- `references/distributed-training.md` — torchrun/Accelerate under Slurm,
  rendezvous, NCCL, troubleshooting.
- `references/resource-estimation.md` — memory/wall-time formulas and caveats.
- `references/troubleshooting.md` — Slurm, environment, distributed, PEFT, and
  checkpoint failure playbook.

## Scope and limitations

Implemented: cluster discovery, site profiles, resource planning, sbatch
generation for 1 GPU / single-node multi-GPU / multi-node multi-GPU with
torchrun or Accelerate, submission/monitoring/cancellation, checkpoint
validation and resume, result collection with report generation, PEFT training/
evaluation/export scripts, unit tests, and real tests on a Slurm cluster.

Not implemented in this version: job-array submission helper, structured
MLflow logging, Axolotl/LLaMA-Factory/ms-swift wrappers, FSDP/ZeRO/DeepSpeed
sharding, non-NVIDIA accelerators, and container/Apptainer execution. Follow
the extension points in `references/slurm-best-practices.md` and
`references/distributed-training.md`; do not claim these are supported.

## Provenance

PEFT algorithm knowledge is adapted from Kalaris Labs'
`peft-fine-tuning` skill (MIT) and is retained in
`references/peft-methods.md`; see `THIRD_PARTY_NOTICES.md`. The Slurm/HPC
layer, planner, lifecycle manager, runtime scripts, examples, and tests are new.
