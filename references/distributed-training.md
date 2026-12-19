# Distributed Training Reference

## Choosing a launcher

| Scenario | Recommended launcher |
|----------|----------------------|
| Single GPU | Python directly (`python scripts/train.py`) |
| Single node, multiple GPUs | Slurm + `torchrun` (`srun` one task, torchrun handles GPUs) |
| Multiple nodes, multiple GPUs | Slurm + `torchrun` (one task per node) |
| Existing Accelerate training code | Slurm + `accelerate launch` |
| Axolotl | Slurm + Axolotl's own launcher |

This skill implements torchrun and Accelerate; it deliberately avoids nesting
both.

## torchrun under Slurm

Single node, 4 GPUs:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32

srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --kill-on-bad-exit=1 \
  python -m torch.distributed.run --standalone --nproc_per_node=4 \
  scripts/train.py --config config.yaml
```

Multi-node, 2 nodes x 4 GPUs:

```bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4

mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${MASTER_ADDR:-${HOSTS[0]}}"
export MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
export NNODES="$SLURM_NNODES"
export GPUS_PER_NODE=4

srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --kill-on-bad-exit=1 \
  bash -c 'exec python -m torch.distributed.run \
    --nnodes="$NNODES" --nproc_per_node="$GPUS_PER_NODE" \
    --node_rank="${SLURM_NODEID:-${SLURM_PROCID}}" \
    --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
    "$1" --config "$2"' _ scripts/train.py config.yaml
```

Key details:

- `--ntasks-per-node=1` is required for the one-torchrun-per-node pattern.
  With `--ntasks-per-node=4`, you would start 4 torchruns x 4 process = 16
  processes on one node.
- `SLURM_NODEID` and `SLURM_PROCID` are set per `srun` task. They must be
  evaluated **inside** each task (for example via `bash -c`), not exported once
  in the batch script.
- `--kill-on-bad-exit=1` terminates sibling tasks when one fails, avoiding
  orphaned processes.
- `master_port` is derived from the job ID to reduce collisions between jobs on
  the same node; override with `distributed.master_port` if needed.
- `python -m torch.distributed.run` avoids depending on the `torchrun` console
  script being on `PATH` (common with system-site-packages virtualenvs or
  module layouts). Both are equivalent.

## Accelerate under Slurm

Single node:

```bash
accelerate launch --multi_gpu --num_processes=4 \
  scripts/train.py --config config.yaml
```

Multi-node:

```bash
srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --kill-on-bad-exit=1 \
  accelerate launch \
    --multi_gpu \
    --num_machines="$NNODES" \
    --machine_rank="${SLURM_NODEID:-${SLURM_PROCID}}" \
    --main_process_ip="$MASTER_ADDR" \
    --main_process_port="$MASTER_PORT" \
    --num_processes="$((NNODES * GPUS_PER_NODE))" \
    scripts/train.py --config config.yaml
```

The generated script does not also start torchrun. `distributed/accelerate_config.yaml`
is a reference configuration; prefer CLI overrides for node rank/IP/port.

## Environment variables

torchrun/Accelerate set `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`,
`MASTER_PORT`. The toolkit also passes Slurm variables (`SLURM_NODEID`,
`SLURM_PROCID`, `SLURM_JOB_ID`). Inspect with:

```bash
python distributed/distributed_env.py --json
```

`scripts/train.py`:

- validates distributed env before training;
- calls `torch.cuda.set_device(LOCAL_RANK)`;
- loads one model replica per process (data-parallel PEFT);
- lets Transformers/Trainer manage DDP/Accelerate wrapping;
- saves the adapter only on rank 0.

## NCCL and networking

- Default backend is `nccl` for GPU jobs.
- `distributed.nccl.debug: INFO` enables NCCL logging.
- `distributed.nccl.socket_ifname` selects the network interface (for example
  `eth0`, `ib0`, or `bond0`). On multi-rail InfiniBand clusters, site-specific
  prefix matching may be required.
- `distributed.nccl.ib_disable: true` forces TCP when InfiniBand is unavailable
  or broken.
- Verify compute nodes can resolve and reach the master node on `MASTER_PORT`.
- Avoid containers/network namespaces that hide the rendezvous interface
  unless the site profile documents them.

## Data-parallel memory reality

With DDP-style PEFT, every GPU holds a complete base-model replica. Increasing
GPUs increases throughput/data parallelism but **does not** reduce per-GPU
weight memory. Use QLoRA or fewer/smaller modules if per-GPU memory is binding.
For sharded training (ZeRO/FSDP), you need a different training configuration
(outside this first version).

## Distributed troubleshooting checklist

1. `squeue -j <id>` shows `RUNNING` but no log progress: check `srun` task
   count, `MASTER_ADDR`, and port reachability.
2. `torchrun: No such file or directory`: environment activation did not expose
   torchrun; use `python -m torch.distributed.run` or fix `PATH`.
3. `Address already in use` on master port: use `master_port: auto` or choose a
   free port.
4. `NCCL error`/timeout: set `NCCL_DEBUG=INFO`, choose the correct
   `NCCL_SOCKET_IFNAME`, or `NCCL_IB_DISABLE=1` to test TCP.
5. `CUDA out of memory`: remember each rank loads its own model; see
   `resource-estimation.md`.
6. Hanging at end of training: check `torch.distributed.destroy_process_group`
   and whether evaluation runs as a separate single-process step; generated
   scripts run `evaluate.py` after `srun` finishes.
