"""Thin, testable wrappers around Slurm CLI commands."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Re-export the runner type for callers that inject fakes in tests.
Runner = Callable[..., dict[str, Any]]


def canonical_state(raw: str | None) -> str:
    """Map a Slurm job state to the toolkit's lifecycle state."""
    if not raw:
        return "UNKNOWN"
    text = str(raw).strip().upper()
    base = re.split(r"[\s+]", text)[0]
    if base in {"PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD", "RESV_DEL_HOLD", "SPECIAL_EXIT", "SUSPENDED", "STOPPED"}:
        return "PENDING"
    if base in {"RUNNING", "COMPLETING", "SIGNALING", "STAGE_OUT", "RESIZING"}:
        return "RUNNING"
    if base in {"COMPLETED"}:
        return "COMPLETED"
    if base in {"TIMEOUT", "DEADLINE"}:
        return "TIMEOUT"
    if base in {"CANCELLED", "CANCELLED+"}:
        return "CANCELLED"
    if base in {
        "FAILED",
        "NODE_FAIL",
        "BOOT_FAIL",
        "PREEMPTED",
        "OUT_OF_MEMORY",
        "OOM",
        "REVOKED",
    }:
        return "FAILED"
    return "UNKNOWN"


def parse_exit_code(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    match = re.match(r"^(\d+)(?::(\d+))?$", text)
    if not match:
        return None
    return int(match.group(1))


def parse_squeue_line(text: str) -> dict[str, Any] | None:
    line = text.strip()
    if not line:
        return None
    fields = line.split("|")
    if len(fields) < 5:
        return None
    return {
        "state_raw": fields[0].strip(),
        "state": canonical_state(fields[0]),
        "elapsed": fields[1].strip(),
        "time_limit": fields[2].strip(),
        "node_or_reason": fields[3].strip(),
        "partition": fields[4].strip(),
        "source": "squeue",
    }


def query_job(job_id: str, runner: Runner) -> dict[str, Any]:
    """Return the best-known status for a job, preferring live queue data."""
    job_id = str(job_id)
    active = runner(
        ["squeue", "-h", "-j", job_id, "-o", "%T|%M|%l|%R|%P"],
        timeout=15,
    )
    if active.get("returncode") == 0:
        parsed = parse_squeue_line(active.get("stdout") or "")
        if parsed is not None:
            parsed["job_id"] = job_id
            parsed["exit_code"] = None
            return parsed

    acct = runner(
        [
            "sacct",
            "-n",
            "-X",
            "-P",
            "-j",
            job_id,
            "-o",
            "JobID,State,ExitCode,Elapsed,Start,End,NodeList,Reason",
        ],
        timeout=20,
    )
    if acct.get("returncode") == 0:
        for line in (acct.get("stdout") or "").splitlines():
            if not line.strip():
                continue
            fields = line.split("|")
            if len(fields) < 8:
                continue
            row_id = fields[0].strip()
            if row_id != job_id and "." in row_id:
                continue
            state_raw = fields[1].strip()
            reason = fields[7].strip()
            result = {
                "job_id": job_id,
                "state_raw": state_raw,
                "state": canonical_state(state_raw),
                "exit_code": parse_exit_code(fields[2]),
                "exit_code_raw": fields[2],
                "elapsed": fields[3].strip(),
                "start": fields[4].strip(),
                "end": fields[5].strip(),
                "nodelist": fields[6].strip(),
                "node_or_reason": reason,
                "partition": None,
                "source": "sacct",
            }
            return result
    # Last resort: scontrol can still show a recently completed job for a short time.
    detail = runner(["scontrol", "show", "job", job_id], timeout=15)
    if detail.get("returncode") == 0:
        text = detail.get("stdout") or ""
        state_match = re.search(r"\bJobState=([A-Z_]+)", text)
        if state_match:
            reason_match = re.search(r"\bReason=([^\n]+)", text)
            partition_match = re.search(r"\bPartition=([^\s]+)", text)
            nodelist_match = re.search(r"\bNodeList=([^\s]+)", text)
            return {
                "job_id": job_id,
                "state_raw": state_match.group(1),
                "state": canonical_state(state_match.group(1)),
                "exit_code": None,
                "elapsed": None,
                "node_or_reason": reason_match.group(1).strip() if reason_match else None,
                "nodelist": nodelist_match.group(1) if nodelist_match else None,
                "partition": partition_match.group(1) if partition_match else None,
                "source": "scontrol",
            }
    warning = (acct.get("stderr") or "").strip() or (active.get("stderr") or "").strip()
    return {
        "job_id": job_id,
        "state_raw": None,
        "state": "UNKNOWN",
        "exit_code": None,
        "node_or_reason": None,
        "source": "none",
        "warning": warning or "job not found in squeue, sacct, or scontrol",
    }


def parse_sbatch_job_id(stdout: str) -> str | None:
    text = (stdout or "").strip()
    if not text:
        return None
    first = text.splitlines()[-1].strip()
    # With --parsable the output is "<jobid>" or "<jobid>;<cluster>".
    candidate = first.split(";")[0].strip()
    match = re.search(r"(\d+)", candidate)
    return match.group(1) if match else None


def validate_sbatch_syntax(path: str, runner: Runner) -> dict[str, Any]:
    result = runner(["bash", "-n", str(path)], timeout=15)
    ok = result.get("returncode") == 0
    return {
        "ok": ok,
        "command": result.get("args"),
        "stderr": (result.get("stderr") or "").strip(),
        "error": result.get("error"),
    }


def test_only_sbatch(path: str, runner: Runner) -> dict[str, Any]:
    result = runner(["sbatch", "--test-only", str(path)], timeout=30)
    ok = result.get("returncode") == 0
    return {
        "ok": ok,
        "command": result.get("args"),
        "stdout": (result.get("stdout") or "").strip(),
        "stderr": (result.get("stderr") or "").strip(),
        "error": result.get("error"),
    }


def submit_sbatch(path: str, runner: Runner) -> dict[str, Any]:
    result = runner(["sbatch", "--parsable", str(path)], timeout=30)
    job_id = parse_sbatch_job_id(result.get("stdout") or "") if result.get("returncode") == 0 else None
    return {
        "ok": result.get("returncode") == 0 and job_id is not None,
        "job_id": job_id,
        "command": result.get("args"),
        "stdout": (result.get("stdout") or "").strip(),
        "stderr": (result.get("stderr") or "").strip(),
        "error": result.get("error"),
    }


def cancel_sbatch(job_id: str, runner: Runner) -> dict[str, Any]:
    result = runner(["scancel", str(job_id)], timeout=20)
    return {
        "ok": result.get("returncode") == 0,
        "command": result.get("args"),
        "stderr": (result.get("stderr") or "").strip(),
        "error": result.get("error"),
    }
