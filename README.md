# peft-cluster-finetuning

An agent skill and toolkit for **PEFT fine-tuning on Slurm HPC clusters**:
LoRA, QLoRA, IA3, AdaLoRA, prefix/prompt tuning with cluster discovery,
resource planning, sbatch generation, distributed launch, job lifecycle
management, checkpoint resume, and result collection.

This repository upgrades the PEFT algorithm knowledge of
[`KalarisLabs/research-agent-skills`](https://github.com/KalarisLabs/research-agent-skills)
with a Slurm/HPC adaptation layer. It is not a one-line `sbatch` wrapper: it
discovers the cluster, plans resources against live partitions and account
limits, generates and validates Slurm scripts, requires explicit confirmation,
persists job state across sessions, and recovers/collects results.

## Features

- **Cluster discovery**: `detect_cluster.py`, `detect_gpu.py`,
  `detect_environment.py`, `query_partitions.py` (read-only Slurm/sinfo/squeue/
  sacctmgr queries, storage filesystem checks, module/venv/conda detection).
- **Site profiles**: cluster-specific Slurm/partition/account/QoS/GPU/
  environment/storage/NCCL settings, with live limits overriding stale profile
  values.
- **Resource planning**: per-GPU memory model (weights, adapters, activations,
  logits, workspace, communication), CPU/host-memory estimates, wall-time
  estimation, partition and `GrpTRES` limit validation, transparent assumptions.
- **Slurm script generation**: single-GPU, single-node multi-GPU, and
  multi-node multi-GPU templates; `torchrun` (equivalent `python -m
  torch.distributed.run`) or Accelerate; per-task node rank; master address
  discovery; job-ID-derived port; absolute log paths.
- **Job lifecycle**: persistent `slurm_job.json` state machine, confirmed
  submission/cancellation, `squeue`/`sacct`/`scontrol` monitoring with log
  tails, no tight polling.
- **Checkpoint resume**: structural validation (weights, trainer state,
  optimizer, scheduler, completion marker), latest valid checkpoint selection,
  new attempt config/script with parent Job ID linkage, archive previous
  adapter/evaluation.
- **Result collection**: verifies exit code, adapter files, checkpoints,
  evaluation metrics, logs, and writes `report.md`.
- **Runtime scripts**: `scripts/train.py` (TRL SFTTrainer + PEFT, distributed
  aware), `scripts/evaluate.py`, `scripts/validate_checkpoint.py`,
  `scripts/export_adapter.py`.
- **Reference docs**: PEFT methods, cluster architecture, Slurm practices,
  distributed training, resource estimation, troubleshooting.

## Quick start

Requirements:

- Login/submit host: Python 3.10+ and PyYAML (`pip install pyyaml`).
- Compute nodes: PyTorch, Transformers, PEFT, TRL, Datasets, Accelerate, and
  bitsandbytes for QLoRA. Use a site profile to activate the environment.
- Slurm client commands (`sinfo`, `sbatch`, `squeue`, `sacct`, `scontrol`,
  `scancel`) for real submissions.

```bash
cd peft-cluster-finetuning

# 1. Discover the live cluster (read-only)
python cluster/query_partitions.py --json > /tmp/partitions.json
python cluster/detect_environment.py --path /path/to/work --json

# 2. Inspect or copy a config; choose a site profile
#    cluster/site_profiles/furong.yaml is an example real profile
cp configs/peft.yaml my-config.yaml
cp configs/resources.yaml resources.yaml
cp configs/training.yaml training.yaml

# 3. Plan resources
python cluster/resource_planner.py --config my-config.yaml \
  --partition-json /tmp/partitions.json

# 4. Generate + validate the sbatch (no submission)
python slurm/submit_job.py --config my-config.yaml \
  --partition-json /tmp/partitions.json --dry-run

# 5. After inspecting the plan and script, submit with confirmation
python slurm/submit_job.py --config my-config.yaml --yes   # only after user approval

# 6. Monitor (one-shot; use --watch --interval 60 for repeated queries)
python slurm/monitor_job.py --experiment-dir <exp_dir> --tail 40

# 7. Collect adapter, checkpoints, metrics, logs, and report.md
python slurm/collect_results.py --experiment-dir <exp_dir>

# 8. Resume from the latest valid checkpoint after failure/timeout
python slurm/submit_job.py --resume-from <exp_dir>

# 9. Cancel (confirmation required)
python slurm/cancel_job.py --experiment-dir <exp_dir>
```

`submit_job` writes each experiment under
`<storage.work_dir>/<experiments_subdir>/exp_<UTC timestamp>_<name>/` with
immutable config snapshots, profile snapshot, `job.sbatch`, `slurm_job.json`,
logs, checkpoints, adapter, evaluation, and `report.md`.

## Layout

```text
peft-cluster-finetuning/
├── SKILL.md
├── README.md
├── LICENSE                         # GPL-3.0 (repository)
├── THIRD_PARTY_NOTICES.md          # MIT notice for Kalaris Labs PEFT skill
├── references/
│   ├── peft-methods.md
│   ├── cluster-architecture.md
│   ├── slurm-best-practices.md
│   ├── distributed-training.md
│   ├── resource-estimation.md
│   └── troubleshooting.md
├── cluster/
│   ├── common.py, site_profile.py, resource_planner.py
│   ├── detect_cluster.py, detect_gpu.py, detect_environment.py
│   ├── query_partitions.py
│   └── site_profiles/{default,furong,cluster_a,cluster_b}.yaml
├── slurm/
│   ├── config_loader.py, generate_sbatch.py, job_state.py, slurm_query.py
│   ├── submit_job.py, monitor_job.py, cancel_job.py, collect_results.py
│   └── templates/{single_gpu,single_node_multi_gpu,multi_node_multi_gpu}.sbatch
├── distributed/
│   ├── accelerate_config.yaml
│   ├── distributed_env.py
│   └── torchrun_launcher.py
├── configs/{peft,resources,training}.yaml
├── scripts/
│   ├── train.py, evaluate.py, validate_checkpoint.py, export_adapter.py
│   └── data_utils.py
├── examples/
│   ├── lora_single_gpu/            # furong GPU1, 1x RTX 3090
│   ├── qlora_single_node/          # furong GPU1, 2x RTX 3090, 4-bit QLoRA
│   ├── lora_multi_node/            # furong GPU2, 2 nodes x 1 RTX 3090
│   └── data/{train,val}.jsonl
└── tests/
    ├── test_resource_planner.py
    ├── test_sbatch_generator.py
    └── test_job_lifecycle.py
```

## Examples

`examples/lora_single_gpu`, `examples/qlora_single_node`, and
`examples/lora_multi_node` use furong's public local model directory and the
small synthetic JSONL data in `examples/data/`. They are intended to be run
with `--site-profile furong` (set in each config) on that cluster. On another
cluster, replace the model/dataset/storage paths and create a site profile from
`query_partitions.py` and administrator information; never reuse another
cluster's partition/account.

Example configs include `planning.train_samples`, `avg_tokens_per_sample`, and
`throughput_tokens_per_sec_per_gpu` so wall-time estimates are explicit.

## Testing

Unit tests use `unittest` and require only PyYAML:

```bash
python -m unittest discover -s tests -v
```

They cover resource planning (memory/limits/time), sbatch generation (all
templates, launcher variants, quoting, validation), job state transitions,
`squeue`/`sacct`/`scontrol` parsing, confirmation gates, submission, and
cancellation.

End-to-end verification was performed against a real Slurm 24.05.6 cluster
(`furong`) over SSH, using GPFS shared storage and the cluster's public local
models:

- **Single-GPU LoRA** (Qwen3-1.7B on RTX 3090 24 GB): planned, generated,
  submitted, monitored, trained 8 steps, evaluated, and collected. Slurm state
  `COMPLETED`, exit code 0, adapter and `checkpoint-8` validated, `report.md`
  generated.
- **Single-node 2-GPU 4-bit QLoRA** (7B-class model on 2x RTX 3090):
  `srun` + `python -m torch.distributed.run --standalone --nproc_per_node=2`;
  trained 8 steps and evaluated. `COMPLETED`, exit 0, adapter valid.
- **Single-node 2-GPU Accelerate**: the same launcher selection with
  `--launcher accelerate` generated `accelerate launch --multi_gpu
  --num_processes=2`, completed 4 training steps and evaluation, and collected
  a valid adapter.
- **2-node 1-GPU LoRA** (Qwen3-4B on 2x GPU2 nodes): generated script used
  `scontrol show hostnames` for `MASTER_ADDR`, job-ID-derived `MASTER_PORT`,
  one `srun` task per node, and per-task `SLURM_NODEID` for `--node_rank`.
  Training + evaluation completed, adapter verified.
- **Checkpoint resume**: resumed a completed single-GPU experiment from its
  validated `checkpoint-8` with `--resume-from --max-steps 16`; the new attempt
  trained to step 16 with `COMPLETED`/exit 0, recorded `parent_job_id`, kept
  `checkpoint-8` and `checkpoint-16` valid, and archived the previous
  `adapter/` and `evaluation/` as `*.attempt_1/`.
- **Cancellation**: submitted a long-step experiment, cancelled it with
  confirmation, and observed state `CANCELLED`.
- **Other checks**: `cluster/query_partitions.py` parsed live partitions and
  `GrpTRES` limits; `cluster/detect_gpu.py` ran inside a GPU allocation and
  parsed the RTX 3090; `scripts/export_adapter.py` copied an adapter and merged
  it into a base model in a short GPU job; 43 remote/local unit tests passed.

The toolkit never runs training on a login node.

## Limitations and intentional scope

- NVIDIA GPUs and Slurm are the supported targets; other accelerators,
  Kubernetes, and container execution (Apptainer/Enroot) are not implemented.
- Job-array submission helpers, MLflow tracking, Axolotl/LLaMA-Factory/ms-swift
  wrappers, and FSDP/ZeRO/DeepSpeed sharding are out of scope for this version.
  See `references/slurm-best-practices.md` and `references/distributed-training.md`
  for extension guidance.
- Resource estimates are conservative heuristics; always validate the first
  run of a new model on a short allocation.
- The `furong` site profile was discovered from live Slurm output on
  2026-12-19 and may go stale; re-run discovery before relying on partition or
  limit details.

## License and provenance

Repository code and documentation are distributed under GPL-3.0 (see
`LICENSE`). PEFT algorithm content is adapted from Kalaris Labs'
`peft-fine-tuning` skill (MIT); see `THIRD_PARTY_NOTICES.md`.
