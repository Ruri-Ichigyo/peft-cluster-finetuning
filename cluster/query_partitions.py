"""Read-only Slurm discovery: partitions, nodes, queue, associations, limits."""

from __future__ import annotations

import argparse
import getpass
import re
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import (
    ConfigError,
    parse_memory_gb,
    parse_slurm_time,
    print_json,
    run_command,
    utc_now_iso,
)

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_GPU_RE = re.compile(r"(?:^|,)gpu(?::([^:,()]+))?:(\d+)")
_TIME_INFINITE = {"infinite", "unlimited", "none", ""}


def _safe_user(value: str) -> str:
    if not _SAFE_NAME.match(value):
        raise ConfigError(f"Unsafe user name for Slurm query: {value!r}")
    return value


def _parse_cpu_field(raw: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    # %C in grouped sinfo output is A/I/O/T (allocated/idle/other/total).
    candidate = text.split("/")[-1] if "/" in text else text
    match = re.search(r"\d+", candidate)
    return int(match.group()) if match else None


def _parse_gres(raw: str) -> tuple[int, list[str]]:
    if not raw or raw.strip().lower() in {"(null)", "none", "n/a"}:
        return 0, []
    counts: list[int] = []
    types: list[str] = []
    for match in _GPU_RE.finditer(raw):
        gpu_type, count = match.group(1), int(match.group(2))
        counts.append(count)
        if gpu_type and gpu_type.lower() not in {"gpu", "nvidia"}:
            types.append(gpu_type)
    return (sum(counts), sorted(set(types)))


def parse_time_limit_minutes(raw: str) -> int | None:
    text = str(raw or "").strip()
    if text.lower() in _TIME_INFINITE:
        return None
    try:
        return max(1, int((parse_slurm_time(text) + 59) // 60))
    except ConfigError:
        return None


def parse_sinfo_partitions(output: str) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) < 8:
            continue
        (
            raw_partition,
            availability,
            time_limit,
            nodes_raw,
            gres_raw,
            cpu_raw,
            memory_raw,
            state_raw,
        ) = fields[:8]
        is_default = raw_partition.strip().endswith("*")
        name = raw_partition.strip().rstrip("*")
        if not name:
            continue
        try:
            nodes = int(re.search(r"\d+", nodes_raw).group())
        except (AttributeError, ValueError):
            continue
        gpu_count, gpu_types = _parse_gres(gres_raw)
        cpus_total = _parse_cpu_field(cpu_raw)
        cpus_per_node = cpus_total // nodes if cpus_total is not None and nodes > 0 else None
        try:
            memory_mb = float(re.search(r"\d+(?:\.\d+)?", memory_raw).group())
        except (AttributeError, ValueError):
            memory_mb = None
        row = grouped.setdefault(
            name,
            {
                "name": name,
                "is_default": is_default,
                "availability": availability.strip(),
                "time_limit_raw": time_limit.strip(),
                "time_limit_minutes": parse_time_limit_minutes(time_limit),
                "nodes": 0,
                "gpus_per_node": 0,
                "gpu_types": set(),
                "cpus_per_node": None,
                "memory_gb": None,
                "states": set(),
            },
        )
        row["is_default"] = row["is_default"] or is_default
        row["nodes"] += nodes
        row["gpus_per_node"] = max(row["gpus_per_node"], gpu_count)
        row["gpu_types"].update(gpu_types)
        if cpus_per_node is not None:
            row["cpus_per_node"] = max(row["cpus_per_node"] or 0, cpus_per_node)
        if memory_mb is not None:
            row["memory_gb"] = max(row["memory_gb"] or 0.0, round(memory_mb / 1024, 1))
        state = state_raw.strip().split("+")[0]
        if state:
            row["states"].add(state)
        if row["availability"] != "up" and availability.strip() == "up":
            row["availability"] = "up"

    result = []
    for row in grouped.values():
        row["gpu_types"] = sorted(row["gpu_types"])
        row["states"] = sorted(row["states"])
        if row["availability"].lower() == "up":
            pass
        result.append(row)
    return sorted(result, key=lambda item: item["name"])


def parse_sinfo_nodes(output: str) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) < 6:
            continue
        name, partitions_raw, gres_raw, memory_raw, cpu_raw, state_raw = fields[:6]
        reason = fields[6].strip() if len(fields) >= 7 else None
        partitions = [p.strip().rstrip("*") for p in partitions_raw.split(",") if p.strip()]
        gpu_count, gpu_types = _parse_gres(gres_raw)
        try:
            memory_mb = float(re.search(r"\d+(?:\.\d+)?", memory_raw).group())
        except (AttributeError, ValueError):
            memory_mb = None
        nodes.append(
            {
                "name": name.strip(),
                "partitions": partitions,
                "gres": gres_raw.strip(),
                "gpu_types": gpu_types,
                "gpus": gpu_count,
                "cpus": _parse_cpu_field(cpu_raw),
                "memory_gb": round(memory_mb / 1024, 1) if memory_mb is not None else None,
                "state": state_raw.strip(),
                "reason": None if reason in {None, "", "none"} else reason,
            }
        )
    return nodes


def parse_squeue(output: str) -> list[dict[str, Any]]:
    jobs = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split("|", 7)
        if len(fields) < 8:
            continue
        jobs.append(
            {
                "job_id": fields[0].strip(),
                "name": fields[1].strip(),
                "state": fields[2].strip(),
                "elapsed": fields[3].strip(),
                "time_limit": fields[4].strip(),
                "nodes": fields[5].strip(),
                "node_or_reason": fields[6].strip(),
                "partition": fields[7].strip(),
            }
        )
    return jobs


def parse_grtres(raw: str) -> dict[str, Any]:
    limits: dict[str, Any] = {}
    for token in str(raw or "").split(","):
        token = token.strip()
        if not token or "=" not in token:
            continue
        key, value = token.split("=", 1)
        value = re.sub(r"\(\d+\)$", "", value.strip())
        if value.upper() == "N" or value == "":
            continue
        if key == "cpu":
            try:
                limits["max_cpus"] = int(value)
            except ValueError:
                pass
        elif key == "gres/gpu":
            try:
                limits["max_gpus"] = int(value)
            except ValueError:
                pass
        elif key == "mem":
            try:
                if re.fullmatch(r"\d+", value):
                    # sacctmgr displays memory TRES in MB when no suffix is shown.
                    limits["max_memory_gb"] = round(int(value) / 1024, 1)
                else:
                    limits["max_memory_gb"] = round(parse_memory_gb(value), 1)
            except ConfigError:
                pass
        elif key == "node":
            try:
                limits["max_nodes"] = int(value)
            except ValueError:
                pass
    return limits


def parse_associations(output: str) -> list[dict[str, Any]]:
    associations: list[dict[str, Any]] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("|")]
        if len(fields) < 3:
            continue
        account = fields[0]
        grtres_field = next(
            (field for field in fields[1:] if "=" in field),
            "",
        )
        qos_fields = [
            field for field in fields[1:] if field and "=" not in field
        ]
        default_qos = qos_fields[-1] if qos_fields else None
        if default_qos in {"", "None", "null"}:
            default_qos = None
        limits = parse_grtres(grtres_field)
        associations.append(
            {
                "account": account or None,
                "grp_tres": grtres_field or None,
                "default_qos": default_qos,
                "limits": limits,
            }
        )
    return associations


def select_limits(
    associations: list[dict[str, Any]],
    account: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    candidates = associations
    if account:
        candidates = [assoc for assoc in associations if assoc.get("account") == account]
        if not candidates:
            return None, f"No sacctmgr association found for account {account!r}"
    elif len(associations) != 1:
        if len(associations) > 1:
            return None, (
                f"Multiple account associations found ({len(associations)}); "
                "pass --account to select limits"
            )
        return None, None
    if not candidates:
        return None, None
    limits: dict[str, Any] = {}
    for assoc in candidates:
        for key, value in (assoc.get("limits") or {}).items():
            if value is None:
                continue
            if key in limits:
                limits[key] = min(limits[key], value)
            else:
                limits[key] = value
    if limits:
        limits["source"] = "sacctmgr association GrpTRES (conservative)"
    return limits or None, None


def query_cluster(
    *,
    user: str | None = None,
    account: str | None = None,
    runner: Callable[..., dict[str, Any]] | None = None,
    include_nodes: bool = True,
) -> dict[str, Any]:
    run = runner or run_command
    user = _safe_user(user or getpass.getuser())
    warnings: list[str] = []
    errors: list[str] = []
    result: dict[str, Any] = {
        "cluster": {"user": user, "queried_at": utc_now_iso(), "slurm_version": None},
        "partitions": [],
        "nodes": [],
        "jobs": [],
        "associations": [],
        "limits": None,
        "warnings": warnings,
        "errors": errors,
    }

    version = run(["sinfo", "--version"], timeout=10)
    if version.get("returncode") == 0:
        text = (version.get("stdout") or "").strip()
        if text:
            result["cluster"]["slurm_version"] = text.splitlines()[0]

    sinfo = run(
        ["sinfo", "-h", "-o", "%P|%a|%l|%D|%G|%C|%m|%T"],
        timeout=20,
    )
    if sinfo.get("returncode") == 0:
        result["partitions"] = parse_sinfo_partitions(sinfo.get("stdout") or "")
    else:
        errors.append((sinfo.get("stderr") or "sinfo failed").strip())

    if include_nodes:
        nodes = run(
            ["sinfo", "-h", "-N", "-o", "%N|%P|%G|%m|%C|%T|%E"],
            timeout=20,
        )
        if nodes.get("returncode") == 0:
            result["nodes"] = parse_sinfo_nodes(nodes.get("stdout") or "")
        else:
            warnings.append((nodes.get("stderr") or "sinfo -N failed").strip())

    queue = run(
        ["squeue", "-h", "-u", user, "-o", "%i|%j|%T|%M|%l|%D|%R|%P"],
        timeout=15,
    )
    if queue.get("returncode") == 0:
        result["jobs"] = parse_squeue(queue.get("stdout") or "")
    else:
        warnings.append((queue.get("stderr") or "squeue failed").strip())

    assoc = run(
        [
            "sacctmgr",
            "-n",
            "-P",
            "show",
            "assoc",
            f"user={user}",
            "format=Account,GrpTRES,QOS,DefaultQOS",
        ],
        timeout=15,
    )
    if assoc.get("returncode") == 0:
        result["associations"] = parse_associations(assoc.get("stdout") or "")
        limits, warning = select_limits(result["associations"], account=account)
        result["limits"] = limits
        if warning:
            warnings.append(warning)
    else:
        warnings.append(
            "sacctmgr association query failed (limits unknown): "
            + (assoc.get("stderr") or "command failed").strip()
        )
    return result


def _main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Slurm partitions/nodes/queue/limits query")
    parser.add_argument("--user", default=None)
    parser.add_argument("--account", default=None, help="Select account association for limits")
    parser.add_argument("--no-nodes", action="store_true", help="Skip per-node sinfo query")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        info = query_cluster(user=args.user, account=args.account, include_nodes=not args.no_nodes)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print_json(info)
    else:
        print(f"user: {info['cluster']['user']}  slurm: {info['cluster']['slurm_version']}")
        for part in info["partitions"]:
            print(
                f"partition {part['name']}{'*' if part['is_default'] else ''}: "
                f"avail={part['availability']} nodes={part['nodes']} "
                f"gpus/node={part['gpus_per_node']} types={part['gpu_types']} "
                f"cpus/node={part['cpus_per_node']} mem={part['memory_gb']}GB "
                f"timelimit={part['time_limit_raw']} states={part['states']}"
            )
        if info["limits"]:
            print(f"limits: {info['limits']}")
        for job in info["jobs"]:
            print(
                f"job {job['job_id']} {job['state']} partition={job['partition']} "
                f"nodes={job['nodes']} reason={job['node_or_reason']}"
            )
        for warning in info["warnings"]:
            print(f"warning: {warning}")
        for error in info["errors"]:
            print(f"error: {error}")
    return 0 if not info["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
