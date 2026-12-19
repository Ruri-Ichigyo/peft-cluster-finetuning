# Troubleshooting

## Slurm submission and lifecycle

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| `Invalid partition specified` | Partition name from another cluster or stale profile | Run `cluster/query_partitions.py`; update `resources.partition` / profile |
| `Invalid account` / `Account not permitted` | Account absent or wrong association | Check `sacctmgr show assoc user=$USER`; set `resources.account` |
| `QOS not permitted` | QoS mismatch with account | Query QoS; use `normal` or site-approved QoS |
| `Requested node configuration is not available` | Requested GPUs/node exceed partition nodes or account GPU limit | Compare plan with `sinfo` and `GrpTRES`; reduce `gpus_per_node`/nodes |
| Job stuck `PENDING (Priority)` | Queue busy / fairshare | Wait; check `squeue -j`; reduce request or adjust time |
| Job `PENDING (QOSMaxGRESPerUser)` | Account/user GPU cap reached (including other running jobs) | Wait for other jobs, cancel one, or ask for higher allocation |
| `sbatch: error: Batch job submission failed` | Script invalid, missing partition/account | Run `bash -n job.sbatch`, `sbatch --test-only job.sbatch`, inspect stderr |
| `TIMEOUT` | Wall time too short / training slower than expected | Inspect last checkpoint, increase `resources.time`, resume with `--resume-from` |
| `OUT_OF_MEMORY` / exit code 137 | CPU memory or Slurm cgroup limit exceeded | Increase `resources.memory` within partition limits, reduce dataloader workers, stream data |
| `NODE_FAIL` | Node fault or maintenance | Check `sacct` reason; validate latest checkpoint; resume |

## Environment activation on compute nodes

| Symptom | Action |
|---------|--------|
| `ModuleNotFoundError: yaml` on login node | Activate the training venv or install PyYAML for login tooling (`pip install pyyaml`) |
| `ModuleNotFoundError: peft/trl/transformers` in job | Profile environment points to wrong venv/conda env; check `modules`, `venv_path`, `conda_env`; print `which python` and package versions in a small job |
| `module: command not found` | Cluster uses a different module system/init or no modules; use venv/conda or `setup_method: none` |
| `torchrun: No such file or directory` | Console script missing from activated env; generated scripts now use `python -m torch.distributed.run`; alternatively add env `bin` to `PATH` |
| Wrong Python on compute node | Set `environment.python` to the absolute venv python path or fix activation |
| `bitsandbytes` CUDA setup error | Driver/CUDA/package mismatch; verify `nvcc --version`/driver, install matching bitsandbytes or use a CUDA-enabled container/module |

## Distributed training

| Symptom | Diagnosis | Fix |
|---------|-----------|-----|
| All tasks wait at rendezvous | `MASTER_ADDR` not reachable, wrong port, or `srun` launching more than one torchrun per node | Check `srun --ntasks="$NNODES" --ntasks-per-node=1`, host resolution, firewall |
| `--node_rank` same on all nodes | Rank evaluated in batch shell instead of inside task | Use `bash -c` and `$SLURM_NODEID`/`$SLURM_PROCID` inside; generated scripts do this |
| `Address already in use` | Fixed master port collides with another job | Keep `distributed.master_port: auto` (job-ID-derived) or choose another |
| NCCL timeout / hang | Wrong NIC, IB unavailable, container network isolation | Set `NCCL_DEBUG=INFO`, `NCCL_SOCKET_IFNAME`, or test `NCCL_IB_DISABLE=1` |
| Duplicate training processes | `--ntasks-per-node` > 1 together with torchrun `--nproc_per_node` | Keep one task per node for torchrun wrapper |
| GPU memory doubles when adding GPUs | DDP replicates model per GPU | Expected for data-parallel PEFT; use QLoRA or sharding if needed |

## PEFT and GPU memory

### CUDA out of memory

1. Enable `training.gradient_checkpointing: true`.
2. `per_device_train_batch_size: 1` and increase `gradient_accumulation_steps`.
3. Reduce `training.max_seq_length`.
4. Use `peft.method: qlora` with `quantization` 4-bit NF4 and bf16 compute.
5. Reduce `peft.r` or target fewer modules (attention-only).
6. Use `optim: paged_adamw_8bit` or `adafactor`.
7. Re-run `cluster/resource_planner.py`; verify `required_gpu_memory_gb <=
   usable_gpu_memory_gb`. Do not just add GPUs.

### Adapter not applied / trainable params zero

- Check `adapter/adapter_config.json` exists after training.
- Confirm `target_modules` match the model architecture (for example
  `q_proj`/`v_proj` for Llama/Qwen vs `c_attn` for GPT-2).
- Inspect `model.print_trainable_parameters()` output in the training log.
- Ensure `get_peft_model` is called after quantization preparation.

### Loss flat or NaN

- Use bf16 instead of fp16 when supported; lower learning rate.
- Verify decoded samples and chat templates.
- Check that the dataset column selected by `dataset.text_field` or
  `dataset.messages_field` exists.
- Increase rank only after checking data quality and LR.

### QLoRA merge/export errors

- Merging a 4-bit adapter into the base model needs dequantization/higher
  precision and much more memory; run export on a GPU node with enough VRAM.
- Verify `adapter_config.json` and `adapter_model.safetensors` exist.
- Use `scripts/export_adapter.py --config config.yaml --merge` for a guided
  attempt, or keep the adapter and load it with PEFT/vLLM.

## Checkpoints and resume

`scripts/validate_checkpoint.py` checks:

- directory named `checkpoint-<step>`;
- non-empty adapter/model weight file;
- `trainer_state.json` with matching `global_step`;
- `optimizer.pt`/`optimizer.bin` and `scheduler.pt`/`scheduler.bin`;
- optional `checkpoint_complete.json` marker (warns if missing);
- `rng_state.pth` (warns if missing).

Common cases:

| Symptom | Action |
|---------|--------|
| `No valid checkpoint found` | Check directory completeness; use `--allow-weights-only` only for inspection, not automatic resume; pass `--restart` to start a fresh attempt in the same experiment |
| `Cannot verify that job ... has ended` | Run `monitor_job.py`; only resume after Slurm reports a terminal state |
| Resume job exits immediately | Original `max_steps` already reached; override with `--max-steps` or increase epochs |
| Previous adapter overwritten | Resume archives `adapter/` to `adapter.attempt_<N>/` before continuing; check that copy |
| Job re-queued by Slurm but training restarts from step 0 | Slurm requeue does not restore training state; use `submit_job.py --resume-from` with a valid checkpoint |

## Result collection

- `collect_results.py` marks `verified_success=true` only when Slurm state is
  `COMPLETED`, exit code is 0 (or unavailable but no errors), and adapter files
  are valid.
- If `evaluation.run_after_training` is true but `evaluation/metrics.json` is
  missing, check the evaluate step in the log; the training may have completed
  before evaluation failed.
- Slurm accounting can lag slightly after job completion; `monitor_job.py`
  falls back to `scontrol show job` and then `UNKNOWN`. Re-query later.
