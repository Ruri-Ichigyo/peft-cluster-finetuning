#!/usr/bin/env python3
"""Inspect torchrun/Accelerate/Slurm environment without importing torch at module load."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import print_json


def _int_env(env: Mapping[str, str], *names: str, default: int) -> int:
    for name in names:
        value = env.get(name)
        if value is None or str(value).strip() == "":
            continue
        try:
            return int(str(value).strip())
        except ValueError:
            continue
    return default


def distributed_info(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    env = dict(os.environ if env is None else env)
    world_size = _int_env(env, "WORLD_SIZE", default=1)
    rank = _int_env(env, "RANK", default=0)
    local_rank = _int_env(env, "LOCAL_RANK", default=0)
    local_world_size = _int_env(env, "LOCAL_WORLD_SIZE", "LOCAL_SIZE", default=0)
    if local_world_size < 1:
        local_world_size = 1
    nnodes = _int_env(env, "NNODES", "SLURM_NNODES", "SLURM_JOB_NUM_NODES", default=1)
    node_rank = _int_env(env, "NODE_RANK", "GROUP_RANK", "SLURM_NODEID", default=0)
    gpus_per_node = _int_env(env, "GPUS_PER_NODE", default=0)
    if gpus_per_node < 1:
        gpus_per_node = max(local_world_size, world_size // max(1, nnodes))
    return {
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "local_world_size": local_world_size,
        "is_distributed": world_size > 1,
        "is_main": rank == 0,
        "nnodes": nnodes,
        "node_rank": node_rank,
        "gpus_per_node": gpus_per_node,
        "master_addr": env.get("MASTER_ADDR"),
        "master_port": env.get("MASTER_PORT"),
        "backend": env.get("PEFT_DIST_BACKEND") or env.get("ACCELERATE_DISTRIBUTED_TYPE"),
        "rendezvous_backend": env.get("TORCHELASTIC_RENDEZVOUS_BACKEND"),
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "slurm_nodelist": env.get("SLURM_JOB_NODELIST") or env.get("SLURM_NODELIST"),
    }


def validate_distributed_env(env: Mapping[str, str] | None = None) -> list[str]:
    info = distributed_info(env)
    errors: list[str] = []
    if not info["is_distributed"]:
        return errors
    if info["rank"] < 0 or info["rank"] >= info["world_size"]:
        errors.append(f"RANK={info['rank']} is outside WORLD_SIZE={info['world_size']}")
    if info["local_rank"] < 0:
        errors.append(f"LOCAL_RANK={info['local_rank']} is negative")
    if not info["master_addr"]:
        errors.append("MASTER_ADDR is not set")
    port = info["master_port"]
    if not port:
        errors.append("MASTER_PORT is not set")
    else:
        try:
            port_int = int(port)
            if not (1024 <= port_int <= 65535):
                errors.append(f"MASTER_PORT={port} must be in 1024-65535")
        except ValueError:
            errors.append(f"MASTER_PORT={port!r} is not an integer")
    return errors


def configure_cuda_device(env: Mapping[str, str] | None = None) -> int | None:
    """Select this process's GPU; returns the CUDA device index or None on CPU."""
    import torch

    info = distributed_info(env)
    if not torch.cuda.is_available():
        return None
    index = max(0, int(info["local_rank"]))
    count = torch.cuda.device_count()
    if index >= count:
        raise RuntimeError(
            f"LOCAL_RANK={index} but only {count} CUDA device(s) are visible; "
            "check Slurm GPU allocation and CUDA_VISIBLE_DEVICES"
        )
    torch.cuda.set_device(index)
    return index


def init_process_group(
    backend: str = "nccl",
    *,
    timeout_minutes: int = 60,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Initialise torch.distributed for a multi-process job (idempotent)."""
    import torch
    import torch.distributed as dist

    info = distributed_info(env)
    if not info["is_distributed"]:
        return False
    if dist.is_initialized():
        return True
    from datetime import timedelta

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        timeout=timedelta(minutes=timeout_minutes),
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(int(info["local_rank"]))
    return True


def destroy_process_group() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect/validate distributed environment variables")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    info = distributed_info()
    errors = validate_distributed_env()
    payload = {"info": info, "errors": errors}
    if args.json:
        print_json(payload)
    else:
        print(" ".join(f"{key}={value}" for key, value in info.items()))
        for error in errors:
            print(f"error: {error}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
