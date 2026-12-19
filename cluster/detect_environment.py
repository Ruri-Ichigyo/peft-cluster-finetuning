"""Inspect Python/conda/module/container tooling and storage visibility."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import print_json


def _mount_fs_type(path: Path) -> str | None:
    """Return the filesystem type from /proc/mounts for the longest mount prefix."""
    try:
        mounts = Path("/proc/mounts").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    resolved = str(path.resolve())
    best_mount = ""
    best_type: str | None = None
    for line in mounts:
        fields = line.split()
        if len(fields) < 3:
            continue
        mountpoint, fstype = fields[1], fields[2]
        if resolved == mountpoint or resolved.startswith(mountpoint.rstrip("/") + "/") or mountpoint == "/":
            if len(mountpoint) > len(best_mount):
                best_mount = mountpoint
                best_type = fstype
    return best_type


def inspect_path(value: str) -> dict[str, Any]:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(expanded)
    info: dict[str, Any] = {
        "input": str(value),
        "resolved": str(path.resolve()) if path.exists() else expanded,
        "exists": path.exists(),
        "is_dir": path.is_dir(),
        "writable": os.access(path, os.W_OK) if path.exists() else False,
        "filesystem_type": None,
        "free_gb": None,
        "total_gb": None,
    }
    if path.exists():
        info["filesystem_type"] = _mount_fs_type(path)
        try:
            usage = shutil.disk_usage(path)
            info["free_gb"] = round(usage.free / 1e9, 2)
            info["total_gb"] = round(usage.total / 1e9, 2)
        except OSError:
            pass
    return info


def detect_environment(
    env: dict[str, str] | None = None,
    storage_paths: Iterable[str] | None = None,
) -> dict[str, Any]:
    env = dict(os.environ if env is None else env)
    commands = {}
    for name in (
        "python",
        "python3",
        "pip",
        "uv",
        "conda",
        "sbatch",
        "sinfo",
        "srun",
        "scontrol",
        "apptainer",
        "singularity",
        "enroot",
        "docker",
        "modulecmd",
    ):
        commands[name] = shutil.which(name)

    module_system = bool(
        env.get("MODULES_CMD")
        or env.get("LMOD_CMD")
        or env.get("LOADEDMODULES")
        or env.get("MODULEPATH")
        or commands.get("modulecmd")
    )
    loaded_modules = [
        item for item in env.get("LOADEDMODULES", "").split(":") if item
    ]
    loaded_modules += [
        item for item in env.get("_LMFILES_", "").split(":") if item and item not in loaded_modules
    ]
    containers = {
        name: commands[name]
        for name in ("apptainer", "singularity", "enroot", "docker")
        if commands.get(name)
    }
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "user": env.get("USER") or env.get("LOGNAME"),
        "cwd": os.getcwd(),
        "home": env.get("HOME"),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "virtual_env": env.get("VIRTUAL_ENV"),
            "conda_env": env.get("CONDA_DEFAULT_ENV"),
            "conda_prefix": env.get("CONDA_PREFIX"),
        },
        "module_system": module_system,
        "loaded_modules": loaded_modules,
        "containers": containers,
        "commands": commands,
        "environment_hints": {
            "hf_home": env.get("HF_HOME"),
            "hf_hub_cache": env.get("HF_HUB_CACHE"),
            "transformers_cache": env.get("TRANSFORMERS_CACHE"),
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
            "slurm_job_id": env.get("SLURM_JOB_ID"),
        },
        "storage": [inspect_path(p) for p in (storage_paths or [])],
        "warnings": [],
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Detect runtime environment and storage visibility")
    parser.add_argument("--path", action="append", default=[], help="Storage/path to inspect (repeatable)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    info = detect_environment(storage_paths=args.path)
    if args.json:
        print_json(info)
    else:
        py = info["python"]
        print(f"host: {info['hostname']}  python: {py['executable']} ({py['version']})")
        print(
            f"conda: {py['conda_env']}  venv: {py['virtual_env']}  "
            f"module_system: {info['module_system']}  modules: {info['loaded_modules']}"
        )
        print(f"containers: {sorted(info['containers'])}")
        for path in info["storage"]:
            print(
                f"storage: {path['input']} exists={path['exists']} writable={path['writable']} "
                f"fs={path['filesystem_type']} free_gb={path['free_gb']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
