"""Load, validate, and normalise cluster site profiles."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from cluster.common import (
    ConfigError,
    SKILL_DIR,
    deep_merge,
    load_yaml,
    parse_memory_gb,
    parse_slurm_time,
)

DEFAULT_PROFILES_DIR = SKILL_DIR / "cluster" / "site_profiles"

_BUILTIN_DEFAULTS: dict[str, Any] = {
    "schema_version": 1,
    "cluster": {"name": None, "scheduler": "slurm", "notes": ""},
    "slurm": {
        "partition": None,
        "account": None,
        "qos": None,
        "gpu_request": "gres",
        "gres_include_gpu_type": False,
        "gres_gpu_type": None,
        "module_purge": False,
    },
    "limits": {
        "max_gpus": None,
        "max_cpus": None,
        "max_walltime_minutes": None,
        "max_memory_gb": None,
        "source": None,
    },
    "resources": {
        "nodes": None,
        "gpus_per_node": None,
        "gpu_type": None,
        "gpu_memory_gb": None,
        "cpus_per_task": None,
        "memory": None,
        "time": None,
    },
    "environment": {
        "setup_method": "none",
        "modules": [],
        "venv_path": None,
        "conda_env": None,
        "conda_sh": None,
        "python": "python",
    },
    "storage": {
        "work_dir": None,
        "experiments_subdir": "experiments",
    },
    "distributed": {
        "launcher": "torchrun",
        "backend": "nccl",
        "master_port": "auto",
        "nccl": {"debug": None, "socket_ifname": None, "ib_disable": None},
    },
}


def _check_str(name: str, value: Any, *, allow_none: bool = True) -> None:
    if value is None and allow_none:
        return
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty string" + (" or null" if allow_none else ""))
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ConfigError(f"{name} must not contain newlines or NUL bytes")


def validate_site_profile(profile: Mapping[str, Any], source: str = "<profile>") -> None:
    slurm = profile.get("slurm", {})
    if slurm.get("gpu_request") not in {"gres", "gpus_per_node"}:
        raise ConfigError(
            f"{source}: slurm.gpu_request must be 'gres' or 'gpus_per_node'"
        )
    for key in ("partition", "account", "qos", "gres_gpu_type"):
        _check_str(f"{source}: slurm.{key}", slurm.get(key))
    if not isinstance(slurm.get("gres_include_gpu_type", False), bool):
        raise ConfigError(f"{source}: slurm.gres_include_gpu_type must be a boolean")
    if not isinstance(slurm.get("module_purge", False), bool):
        raise ConfigError(f"{source}: slurm.module_purge must be a boolean")

    limits = profile.get("limits", {})
    for key in ("max_gpus", "max_cpus", "max_walltime_minutes"):
        value = limits.get(key)
        if value is not None:
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"{source}: limits.{key} must be a positive integer or null")
    _check_str(f"{source}: limits.source", limits.get("source"))

    resources = profile.get("resources", {})
    for key in ("nodes", "gpus_per_node", "cpus_per_task"):
        value = resources.get(key)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 1
        ):
            raise ConfigError(f"{source}: resources.{key} must be a positive integer or null")
    mem = resources.get("gpu_memory_gb")
    if mem is not None and (
        not isinstance(mem, (int, float)) or isinstance(mem, bool) or mem <= 0
    ):
        raise ConfigError(f"{source}: resources.gpu_memory_gb must be positive or null")
    _check_str(f"{source}: resources.gpu_type", resources.get("gpu_type"))
    if resources.get("memory") is not None:
        try:
            parse_memory_gb(resources["memory"])
        except ConfigError as exc:
            raise ConfigError(f"{source}: resources.memory: {exc}") from exc
    if resources.get("time") is not None:
        try:
            parse_slurm_time(resources["time"])
        except ConfigError as exc:
            raise ConfigError(f"{source}: resources.time: {exc}") from exc

    env = profile.get("environment", {})
    if env.get("setup_method") not in {"none", "modules", "venv", "conda"}:
        raise ConfigError(
            f"{source}: environment.setup_method must be none, modules, venv, or conda "
            "(container execution is intentionally not enabled in this version)"
        )
    modules = env.get("modules", [])
    if not isinstance(modules, list) or any(not isinstance(m, str) for m in modules):
        raise ConfigError(f"{source}: environment.modules must be a list of strings")
    for module in modules:
        if "\n" in module or "\r" in module or not module.strip():
            raise ConfigError(f"{source}: invalid module name {module!r}")
    for key in ("venv_path", "conda_env", "conda_sh", "python"):
        _check_str(f"{source}: environment.{key}", env.get(key))
    if env.get("setup_method") == "venv" and not env.get("venv_path"):
        raise ConfigError(f"{source}: environment.venv_path is required for setup_method=venv")
    if env.get("setup_method") == "conda" and not env.get("conda_env"):
        raise ConfigError(f"{source}: environment.conda_env is required for setup_method=conda")

    storage = profile.get("storage", {})
    _check_str(f"{source}: storage.work_dir", storage.get("work_dir"))
    _check_str(
        f"{source}: storage.experiments_subdir",
        storage.get("experiments_subdir"),
        allow_none=False,
    )
    if "/" in str(storage.get("experiments_subdir")):
        raise ConfigError(f"{source}: storage.experiments_subdir must be a single path component")

    dist = profile.get("distributed", {})
    if dist.get("launcher") not in {"torchrun", "accelerate"}:
        raise ConfigError(f"{source}: distributed.launcher must be torchrun or accelerate")
    _check_str(f"{source}: distributed.backend", dist.get("backend"), allow_none=False)
    port = dist.get("master_port")
    if port is not None and port != "auto":
        if not isinstance(port, int) or isinstance(port, bool) or not (1024 <= port <= 65535):
            raise ConfigError(
                f"{source}: distributed.master_port must be 'auto' or an integer in 1024-65535"
            )
    nccl = dist.get("nccl", {})
    if not isinstance(nccl, Mapping):
        raise ConfigError(f"{source}: distributed.nccl must be a mapping")
    _check_str(f"{source}: distributed.nccl.socket_ifname", nccl.get("socket_ifname"))
    _check_str(f"{source}: distributed.nccl.debug", nccl.get("debug"))
    if nccl.get("ib_disable") is not None and not isinstance(nccl.get("ib_disable"), bool):
        raise ConfigError(f"{source}: distributed.nccl.ib_disable must be a boolean or null")


def normalize_site_profile(data: Mapping[str, Any]) -> dict[str, Any]:
    return deep_merge(_BUILTIN_DEFAULTS, data or {})


def load_site_profile(selector: str | Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load a profile by path or by name from ``cluster/site_profiles``."""
    if selector is None or str(selector).strip() == "":
        path = DEFAULT_PROFILES_DIR / "default.yaml"
    else:
        candidate = Path(selector).expanduser()
        if candidate.is_file():
            path = candidate
        else:
            name = str(selector)
            if not name.endswith(".yaml"):
                name += ".yaml"
            path = DEFAULT_PROFILES_DIR / name
    if not path.is_file():
        available = ", ".join(p.stem for p in sorted(DEFAULT_PROFILES_DIR.glob("*.yaml")))
        raise ConfigError(
            f"Site profile not found: {selector!r} (available: {available})"
        )
    raw = load_yaml(path)
    profile = normalize_site_profile(raw)
    storage = profile.get("storage") or {}
    if storage.get("work_dir"):
        storage["work_dir"] = os.path.expandvars(os.path.expanduser(str(storage["work_dir"])))
    environment = profile.get("environment") or {}
    for key in ("venv_path", "conda_sh"):
        if environment.get(key):
            environment[key] = os.path.expandvars(os.path.expanduser(str(environment[key])))
    validate_site_profile(profile, str(path))
    return profile, path
