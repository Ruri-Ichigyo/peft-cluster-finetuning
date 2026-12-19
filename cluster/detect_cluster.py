"""Detect whether we are on a Slurm login node or inside an allocation."""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import socket
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import print_json, run_command


def detect_cluster(
    env: Mapping[str, str] | None = None,
    runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    env = dict(os.environ if env is None else env)
    run = runner or run_command
    warnings: list[str] = []
    commands = {
        name: shutil.which(name)
        for name in ("sbatch", "squeue", "sacct", "scontrol", "scancel", "sinfo")
    }
    job_id = env.get("SLURM_JOB_ID") or env.get("SLURM_JOBID")
    nodelist = env.get("SLURM_JOB_NODELIST") or env.get("SLURM_NODELIST")
    within_allocation = bool(job_id)
    slurm_available = False
    version: str | None = None
    error: str | None = None

    if shutil.which("sinfo"):
        result = run(["sinfo", "--version"], timeout=10)
        if result.get("returncode") == 0 and (result.get("stdout") or "").strip():
            slurm_available = True
            version = (result.get("stdout") or "").strip().splitlines()[0].strip()
        else:
            fallback = run(["sinfo", "-V"], timeout=10)
            if fallback.get("returncode") == 0 and (fallback.get("stdout") or "").strip():
                slurm_available = True
                version = (fallback.get("stdout") or "").strip().splitlines()[0].strip()
            else:
                error = (result.get("stderr") or fallback.get("stderr") or "sinfo failed").strip()

    if within_allocation:
        node_role = "compute"
        warnings.append(
            "Detected an active Slurm allocation (batch or interactive step); direct launch is "
            "appropriate only inside an intentional allocation, never on a login node."
        )
    elif slurm_available:
        node_role = "login"
        warnings.append(
            "Running on a Slurm submit/login node. Discover resources and submit with sbatch; "
            "never execute training directly on this host."
        )
    else:
        node_role = "unknown"
        warnings.append("Slurm client commands were not found; cluster submission is unavailable here.")

    return {
        "hostname": socket.gethostname(),
        "user": getpass.getuser(),
        "node_role": node_role,
        "within_allocation": within_allocation,
        "scheduler": "slurm" if slurm_available else "unknown",
        "slurm_available": slurm_available,
        "slurm_version": version,
        "job": {
            "id": job_id,
            "nodelist": nodelist,
            "nnodes": env.get("SLURM_NNODES") or env.get("SLURM_JOB_NUM_NODES"),
            "procid": env.get("SLURM_PROCID"),
            "localid": env.get("SLURM_LOCALID"),
            "cpus_per_task": env.get("SLURM_CPUS_PER_TASK"),
            "job_name": env.get("SLURM_JOB_NAME"),
            "partition": env.get("SLURM_JOB_PARTITION"),
        },
        "commands": commands,
        "errors": [error] if error else [],
        "warnings": warnings,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Detect Slurm and node role")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()
    info = detect_cluster()
    if args.json:
        print_json(info)
    else:
        print(f"host: {info['hostname']}  user: {info['user']}  role: {info['node_role']}")
        print(f"slurm: available={info['slurm_available']} version={info['slurm_version']}")
        if info["job"]["id"]:
            print(
                f"allocation: job={info['job']['id']} partition={info['job']['partition']} "
                f"nodes={info['job']['nodelist']}"
            )
        for warning in info["warnings"]:
            print(f"warning: {warning}")
    return 0 if info["slurm_available"] or not info["within_allocation"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
