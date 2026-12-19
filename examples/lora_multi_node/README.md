# LoRA multi-node (furong example)

Two furong `GPU2` nodes, one RTX 3090 per node, 2 data-parallel processes total.
The generated script resolves `MASTER_ADDR` from `scontrol show hostnames`,
derives `MASTER_PORT` from the job ID (unless pinned), and runs one Slurm task
per node via `srun`; each task starts a `torchrun` agent that evaluates
`SLURM_NODEID` per task for `--node_rank`.

```bash
python slurm/submit_job.py \
  --config examples/lora_multi_node/config.yaml \
  --partition-json /tmp/furong_partitions.json \
  --dry-run
```

Check that the site profile's `distributed.nccl.socket_ifname` matches the
cluster's interconnect if NCCL selects the wrong interface. Verification of
multi-node NCCL depends on the cluster's network; the template is designed for
Slurm nodes that can reach each other on the master host/port.
