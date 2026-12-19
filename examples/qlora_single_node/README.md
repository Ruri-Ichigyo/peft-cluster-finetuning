# QLoRA single node, multi-GPU (furong example)

One furong node with two RTX 3090 GPUs (`GPU1`), 4-bit QLoRA on a 7B-class
model. The generated sbatch launches one `srun` task and uses
`torchrun --standalone --nproc_per_node=2`; each process owns one GPU.

```bash
python slurm/submit_job.py \
  --config examples/qlora_single_node/config.yaml \
  --partition-json /tmp/furong_partitions.json \
  --dry-run
```

Inspect the plan: with data-parallel PEFT each GPU holds a full quantized
replica, so the planner checks per-GPU memory rather than dividing weights by
the number of GPUs. Submit after review with `--yes`, then use
`monitor_job.py` and `collect_results.py` with the printed experiment dir.
