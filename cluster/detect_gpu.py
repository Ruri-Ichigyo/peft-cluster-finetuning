"""Discover NVIDIA GPUs visible on the current host using nvidia-smi."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import print_json, run_command


def _parse_gpu_line(line: str) -> dict[str, Any] | None:
    fields = [part.strip() for part in line.split(",")]
    if len(fields) < 5:
        return None
    try:
        index = int(fields[0])
    except ValueError:
        return None
    name = fields[1]
    try:
        total_mb = float(fields[2])
        free_mb = float(fields[3])
    except ValueError:
        total_mb = free_mb = None
    try:
        utilization = float(fields[4])
    except ValueError:
        utilization = None
    compute_cap = fields[5] if len(fields) >= 6 and fields[5] else None
    return {
        "index": index,
        "name": name,
        "memory_total_mb": total_mb,
        "memory_free_mb": free_mb,
        "memory_total_gb": round(total_mb / 1024, 2) if total_mb is not None else None,
        "memory_free_gb": round(free_mb / 1024, 2) if free_mb is not None else None,
        "utilization_gpu_percent": utilization,
        "compute_capability": compute_cap,
    }


def detect_gpu(runner: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    run = runner or run_command
    nvidia_smi = shutil.which("nvidia-smi")
    warnings: list[str] = []
    if not nvidia_smi:
        return {
            "available": False,
            "gpus": [],
            "count": 0,
            "models": {},
            "driver_version": None,
            "nvidia_smi": None,
            "warnings": ["nvidia-smi was not found on this host (expected on a login node)"],
            "errors": [],
        }

    query = [
        nvidia_smi,
        "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    result = run(query, timeout=15)
    if result.get("returncode") != 0:
        query = [
            nvidia_smi,
            "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        result = run(query, timeout=15)
    if result.get("returncode") != 0:
        error = (result.get("stderr") or result.get("error") or "nvidia-smi failed").strip()
        return {
            "available": False,
            "gpus": [],
            "count": 0,
            "models": {},
            "driver_version": None,
            "nvidia_smi": nvidia_smi,
            "warnings": warnings,
            "errors": [error],
        }

    gpus: list[dict[str, Any]] = []
    for line in (result.get("stdout") or "").splitlines():
        parsed = _parse_gpu_line(line)
        if parsed is not None:
            gpus.append(parsed)
    if not gpus and (result.get("stdout") or "").strip():
        warnings.append("nvidia-smi returned output that could not be parsed")

    models: dict[str, int] = {}
    for gpu in gpus:
        models[gpu["name"]] = models.get(gpu["name"], 0) + 1

    driver_version = None
    driver_result = run(
        [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
        timeout=10,
    )
    if driver_result.get("returncode") == 0:
        lines = [line.strip() for line in (driver_result.get("stdout") or "").splitlines() if line.strip()]
        if lines:
            driver_version = lines[0]

    if not gpus:
        warnings.append("No NVIDIA GPU is visible in this context")
    return {
        "available": bool(gpus),
        "gpus": gpus,
        "count": len(gpus),
        "models": models,
        "driver_version": driver_version,
        "nvidia_smi": nvidia_smi,
        "warnings": warnings,
        "errors": [],
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Detect NVIDIA GPUs on this host")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()
    info = detect_gpu()
    if args.json:
        print_json(info)
    else:
        if info["available"]:
            print(f"GPUs: {info['count']} ({info['models']}); driver {info['driver_version']}")
            for gpu in info["gpus"]:
                print(
                    f"  [{gpu['index']}] {gpu['name']} {gpu['memory_total_gb']} GB "
                    f"(free {gpu['memory_free_gb']} GB)"
                )
        else:
            print("No NVIDIA GPU visible")
        for warning in info["warnings"]:
            print(f"warning: {warning}")
        for error in info["errors"]:
            print(f"error: {error}")
    return 0 if info["available"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
