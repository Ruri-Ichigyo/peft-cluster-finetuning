#!/usr/bin/env python3
"""Validate PEFT/Trainer checkpoint completeness before resuming or reporting."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
WEIGHT_CANDIDATES = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)
OPTIMIZER_CANDIDATES = ("optimizer.pt", "optimizer.bin")
SCHEDULER_CANDIDATES = ("scheduler.pt", "scheduler.bin")


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def validate_checkpoint(path: str | Path, *, allow_weights_only: bool = False) -> dict[str, Any]:
    """Check that a checkpoint is structurally complete.

    A checkpoint is valid for automatic resume only if it has weights, a
    parsable trainer_state.json with a matching step, and optimizer/scheduler
    files. Missing rng_state.pth is reported as a warning because some Trainer
    configurations do not write it, but resume can still proceed.
    """
    directory = Path(path).expanduser()
    result: dict[str, Any] = {
        "path": str(directory),
        "exists": directory.is_dir(),
        "valid": False,
        "step": None,
        "trainer_state_step": None,
        "weights": None,
        "weights_kind": None,
        "has_optimizer": False,
        "has_scheduler": False,
        "has_rng_state": False,
        "has_complete_marker": False,
        "errors": [],
        "warnings": [],
    }
    if not directory.is_dir():
        result["errors"].append("checkpoint directory does not exist")
        return result

    name_match = CHECKPOINT_DIR_RE.match(directory.name)
    if name_match:
        result["step"] = int(name_match.group(1))

    for filename in WEIGHT_CANDIDATES:
        candidate = directory / filename
        if candidate.is_file() and _size(candidate) > 0:
            result["weights"] = filename
            result["weights_kind"] = "adapter" if filename.startswith("adapter") else "model"
            break
    if result["weights"] is None:
        result["errors"].append(
            "no non-empty weight file found (expected adapter_model.safetensors or model weights)"
        )

    adapter_config = directory / "adapter_config.json"
    if (directory / "adapter_model.safetensors").is_file() or (directory / "adapter_model.bin").is_file():
        if not adapter_config.is_file():
            result["warnings"].append("adapter weights present but adapter_config.json is missing")
        else:
            try:
                json.loads(adapter_config.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                result["errors"].append(f"adapter_config.json is unreadable: {exc}")

    state_path = directory / "trainer_state.json"
    if state_path.is_file():
        try:
            trainer_state = json.loads(state_path.read_text(encoding="utf-8"))
            step = trainer_state.get("global_step")
            if isinstance(step, int) and step >= 0:
                result["trainer_state_step"] = step
            else:
                result["errors"].append("trainer_state.json has no integer global_step")
        except (OSError, json.JSONDecodeError) as exc:
            result["errors"].append(f"trainer_state.json is unreadable: {exc}")
    else:
        result["errors"].append("trainer_state.json is missing")

    if (
        result["step"] is not None
        and result["trainer_state_step"] is not None
        and result["step"] != result["trainer_state_step"]
    ):
        result["errors"].append(
            f"directory step {result['step']} does not match trainer_state global_step "
            f"{result['trainer_state_step']}"
        )

    result["has_optimizer"] = any(
        (directory / name).is_file() and _size(directory / name) > 0
        for name in OPTIMIZER_CANDIDATES
    )
    result["has_scheduler"] = any(
        (directory / name).is_file() and _size(directory / name) > 0
        for name in SCHEDULER_CANDIDATES
    )
    result["has_rng_state"] = (directory / "rng_state.pth").is_file()
    if not result["has_optimizer"]:
        result["errors"].append("optimizer.pt is missing or empty")
    if not result["has_scheduler"]:
        result["errors"].append("scheduler.pt is missing or empty")
    if not result["has_rng_state"]:
        result["warnings"].append("rng_state.pth is missing (resume is possible but RNG state is not restored)")

    marker = directory / "checkpoint_complete.json"
    if marker.is_file():
        result["has_complete_marker"] = True
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
            marker_step = meta.get("global_step")
            if result["trainer_state_step"] is not None and marker_step != result["trainer_state_step"]:
                result["errors"].append(
                    f"checkpoint_complete.json step {marker_step} does not match trainer_state"
                )
        except (OSError, json.JSONDecodeError) as exc:
            result["errors"].append(f"checkpoint_complete.json is unreadable: {exc}")
    else:
        result["warnings"].append(
            "checkpoint_complete.json marker is missing (legacy checkpoint or interrupted save)"
        )

    if allow_weights_only:
        blocking = [
            error
            for error in result["errors"]
            if "optimizer" not in error and "scheduler" not in error and "trainer_state" not in error
        ]
    else:
        blocking = result["errors"]
    result["valid"] = not blocking
    return result


def list_checkpoints(checkpoints_dir: str | Path) -> list[Path]:
    root = Path(checkpoints_dir).expanduser()
    if not root.is_dir():
        return []
    found = []
    for child in root.iterdir():
        if child.is_dir() and CHECKPOINT_DIR_RE.match(child.name):
            found.append(child)
    return sorted(found, key=lambda p: int(CHECKPOINT_DIR_RE.match(p.name).group(1)), reverse=True)


def inspect_all_checkpoints(checkpoints_dir: str | Path) -> list[dict[str, Any]]:
    return [validate_checkpoint(path) for path in list_checkpoints(checkpoints_dir)]


def find_latest_valid_checkpoint(checkpoints_dir: str | Path) -> Path | None:
    for path in list_checkpoints(checkpoints_dir):
        if validate_checkpoint(path)["valid"]:
            return path
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate PEFT Trainer checkpoints")
    parser.add_argument("path", help="Checkpoint directory or parent containing checkpoint-* dirs")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--allow-weights-only", action="store_true")
    args = parser.parse_args(argv)
    target = Path(args.path).expanduser()
    if target.is_dir() and any(CHECKPOINT_DIR_RE.match(p.name) for p in target.iterdir() if p.is_dir()):
        reports = inspect_all_checkpoints(target)
        latest = find_latest_valid_checkpoint(target)
        exit_code = 0 if latest is not None else 1
    else:
        reports = [validate_checkpoint(target, allow_weights_only=args.allow_weights_only)]
        exit_code = 0 if reports[0]["valid"] else 1
    if args.json:
        print(json.dumps({"reports": reports}, indent=2))
    else:
        for report in reports:
            status = "VALID" if report["valid"] else "INVALID"
            print(
                f"{status} {report['path']} step={report['step']} weights={report['weights']} "
                f"optimizer={report['has_optimizer']} scheduler={report['has_scheduler']}"
            )
            for error in report["errors"]:
                print(f"  error: {error}")
            for warning in report["warnings"]:
                print(f"  warning: {warning}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
