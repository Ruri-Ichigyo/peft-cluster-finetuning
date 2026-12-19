#!/usr/bin/env python3
"""Small torchrun launcher helper with login-node safety checks."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.detect_cluster import detect_cluster
from distributed.distributed_env import distributed_info


def build_command(
    *,
    script: str,
    script_args: list[str],
    nnodes: int,
    nproc_per_node: int,
    master_addr: str | None,
    master_port: str | None,
    node_rank: int,
    standalone: bool = False,
) -> list[str]:
    """Build a static rendezvous torchrun command (works on all torchrun versions)."""
    executable = shutil.which("torchrun")
    if executable:
        command_prefix = [executable]
    else:
        command_prefix = [sys.executable, "-m", "torch.distributed.run"]
    if nnodes < 1 or nproc_per_node < 1:
        raise ValueError("nnodes and nproc_per_node must be >= 1")
    if node_rank < 0 or node_rank >= nnodes:
        raise ValueError(f"node_rank={node_rank} must be in [0, {nnodes})")
    if nnodes > 1 and not standalone and (not master_addr or not master_port):
        raise ValueError("multi-node torchrun requires master_addr and master_port")
    cmd = [
        *command_prefix,
        f"--nnodes={nnodes}",
        f"--nproc_per_node={nproc_per_node}",
    ]
    if standalone and nnodes == 1:
        cmd.append("--standalone")
    else:
        cmd.extend(
            [
                f"--node_rank={node_rank}",
                f"--master_addr={master_addr}",
                f"--master_port={master_port}",
            ]
        )
    cmd.append(script)
    cmd.extend(script_args)
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch scripts/train.py with torchrun")
    parser.add_argument("--script", default="scripts/train.py")
    parser.add_argument("--config", required=True)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--master-addr", default=None)
    parser.add_argument("--master-port", default=None)
    parser.add_argument("--node-rank", type=int, default=None)
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument("--allow-login-node", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("train_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    info = distributed_info()
    nnodes = int(args.nnodes)
    node_rank = args.node_rank if args.node_rank is not None else int(info["node_rank"])
    master_addr = args.master_addr or info["master_addr"]
    master_port = args.master_port or info["master_port"]
    cluster = detect_cluster()
    if cluster.get("node_role") == "login" and not args.allow_login_node and not args.dry_run:
        print(
            "error: refusing to launch training on a Slurm login node; submit with sbatch "
            "(or pass --allow-login-node for non-cluster development only)",
            file=sys.stderr,
        )
        return 1
    try:
        cmd = build_command(
            script=args.script,
            script_args=["--config", args.config, *args.train_args],
            nnodes=nnodes,
            nproc_per_node=args.nproc_per_node,
            master_addr=master_addr,
            master_port=master_port,
            node_rank=node_rank,
            standalone=args.standalone or (nnodes == 1 and not master_addr),
        )
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(shlex.join(cmd))
        return 0
    print(f"[peft-cluster] launching: {shlex.join(cmd)}", flush=True)
    env = dict(os.environ)
    env.setdefault("MASTER_ADDR", master_addr or "127.0.0.1")
    env.setdefault("MASTER_PORT", master_port or "29500")
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
