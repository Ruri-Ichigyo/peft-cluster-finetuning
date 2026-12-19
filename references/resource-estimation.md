# Resource Estimation

`cluster/resource_planner.py` produces a transparent plan with every assumption
listed. It is intentionally conservative and **does not silently guess**
partition, account, QoS, or GPU memory.

## Inputs

From experiment config:

- `model.parameters_b` (or a size in `model.name_or_path` such as `Qwen2.5-7B`),
  optional `model.hidden_size`, `model.num_hidden_layers`, `model.vocab_size`;
- `peft.method`, `peft.r`/`init_r`, `peft.target_modules`;
- `quantization.load_in_4bit` / `load_in_8bit` and compute dtype;
- `training.max_seq_length`, `per_device_train_batch_size`,
  `gradient_checkpointing`, `optim`;
- `resources.*` overrides;
- `planning.*` knobs (safety factors, throughput, token counts).

From site profile: defaults for `slurm`, `resources`, `limits`, `distributed`.
From live discovery: partition node/GPU/CPU/memory/time limits and
`sacctmgr` GrpTRES limits.

## GPU memory model

Estimated per-GPU memory (GB):

```text
weights_gb
  = params * bytes_per_param / 1e9
  (bf16/fp16 = 2 bytes, fp32 = 4; QLoRA 4-bit ~0.55 bytes with double quant,
   ~0.60 without; 8-bit ~1.10)

adapter_gb
  = trainable_params * (optimizer_bytes + compute_dtype_bytes) / 1e9
  (adamw_torch ~12 optimizer bytes/param; paged/8bit ~6; adafactor ~3)

activations_gb
  = micro_batch * seq_len * hidden_size * num_layers * factor * compute_dtype / 1e9
  factor = 10 without gradient checkpointing, 10/sqrt(layers) with it

logits_gb
  = micro_batch * seq_len * vocab_size * 4 / 1e9   (fp32 loss logits)

raw_total
  = weights + adapter + activations + logits + workspace_gb + comm_gb
  (workspace default 1.5 GB; comm 0.5 GB for multi-GPU NCCL)

required_gpu_memory
  = raw_total * safety_factor   (default 1.15)
```

Feasibility check uses:

```text
usable = gpu_memory_gb * usable_gpu_memory_fraction   (default 0.90)
```

If `required > usable`, the plan is infeasible. Adding GPUs does not reduce
per-GPU weight memory because PEFT DDP replicates the base model per rank.

Limitations:

- Transformer architectures vary; `hidden_size`/`num_layers` are inferred from
  representative model sizes unless you set them. Set them for tight budgets.
- Activation memory depends on attention implementation (FlashAttention,
  SDPA), kernel choices, and exact loss implementation.
- `workspace_gb` covers CUDA/cuBLAS/NCCL scratch and fragmentation. Increase it
  for very large vocabularies or long sequences.
- Real models can differ by tens of percent. Use the plan to choose a starting
  configuration, then confirm with a short Slurm job and `nvidia-smi`.

## Host memory, CPU, nodes

- `cpus_per_task` default: `gpus_per_node * planning.cpus_per_gpu` (default 8);
  warn if below `min_cpus_per_gpu` per GPU.
- Host memory default: `max(min_host_memory_gb, host_memory_gb_per_gpu *
  gpus_per_node)` (32 GB per GPU, minimum 32 GB). Override with
  `resources.memory`.
- Total CPU and memory must satisfy account limits (`GrpTRES`).
- Partition checks compare per-node requests (`gpus_per_node`,
  `cpus_per_task`, host memory) and node count.

## Wall-time estimation

If `resources.time` is absent, the planner computes:

```text
train_tokens = planning.train_tokens
            or (planning.train_samples * num_train_epochs * avg_tokens_per_sample)
            or (max_steps * per_device_batch * grad_accum * world_size * avg_tokens)

minutes = train_tokens / (throughput_tokens_per_sec_per_gpu * world_size) / 60
          * time_safety_factor + launch_overhead_minutes
```

Then rounds up to `walltime_rounding_minutes` (15 by default) and applies
`min_walltime_minutes` (15). Throughput can come from
`planning.throughput_tokens_per_sec_per_gpu` or a small built-in heuristic
table by GPU type. Treat the estimate as a starting point; scheduler time
limits are usually better from the job's real history.

If `resources.time` is configured but shorter than the estimate, the planner
warns that the job may be cut off.

## CLI

```bash
python cluster/query_partitions.py --json > /tmp/partitions.json
python cluster/resource_planner.py --config examples/lora_single_gpu/config.yaml \
  --partition-json /tmp/partitions.json
python cluster/resource_planner.py --config ... --json
```

Exit status is `0` for a feasible plan and `1` for infeasible/invalid config
(the plan prints all errors).
