# LoRA single GPU (furong example)

One node, one RTX 3090 (24 GB) on furong `GPU1`, LoRA on Qwen3-1.7B.

Run from the skill root (inside the skill directory on the login node):

```bash
python cluster/query_partitions.py --json > /tmp/furong_partitions.json
python slurm/submit_job.py \
  --config examples/lora_single_gpu/config.yaml \
  --partition-json /tmp/furong_partitions.json \
  --dry-run
```

Review the resource plan and `job.sbatch`; then submit with explicit
confirmation:

```bash
python slurm/submit_job.py \
  --config examples/lora_single_gpu/config.yaml \
  --partition-json /tmp/furong_partitions.json \
  --yes
```

The job runs 8 optimizer steps on 16 short examples and then evaluates on
`examples/data/val.jsonl`. Monitor and collect with the same experiment dir
printed by the submit command:

```bash
python slurm/monitor_job.py --experiment-dir "$HOME/peft-cluster-runs/experiments/<exp>"
python slurm/collect_results.py --experiment-dir "$HOME/peft-cluster-runs/experiments/<exp>"
```

The paths in `config.yaml` are furong-specific; change the model and storage
paths for other clusters, and substitute that cluster's site profile.
