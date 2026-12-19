#!/usr/bin/env python3
"""Validate and export/copy a PEFT adapter; optionally merge it into the base model."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import ConfigError, load_yaml


def _check_adapter_dir(path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"path": str(path), "exists": path.is_dir(), "files": [], "errors": []}
    if not path.is_dir():
        report["errors"].append("adapter directory does not exist")
        return report
    config_path = path / "adapter_config.json"
    weights = None
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        candidate = path / name
        if candidate.is_file() and candidate.stat().st_size > 0:
            weights = name
            break
    if weights is None:
        report["errors"].append("no adapter_model.safetensors or adapter_model.bin found")
    if not config_path.is_file():
        report["errors"].append("adapter_config.json is missing")
    else:
        try:
            report["adapter_config"] = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            report["errors"].append(f"adapter_config.json unreadable: {exc}")
    report["files"] = sorted(p.name for p in path.iterdir() if p.is_file())
    report["weights"] = weights
    return report


def export_adapter(
    source: str | Path,
    destination: str | Path,
    *,
    config_path: str | Path | None = None,
    merge: bool = False,
    merged_dir: str | Path | None = None,
) -> dict[str, Any]:
    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    report = _check_adapter_dir(source)
    if report["errors"]:
        raise ConfigError("Invalid adapter: " + "; ".join(report["errors"]))
    if destination != source:
        if destination.exists():
            raise ConfigError(f"Destination already exists: {destination}; refusing to overwrite")
        shutil.copytree(source, destination)
    result: dict[str, Any] = {
        "source": str(source),
        "destination": str(destination),
        "copied": destination != source,
        "merged": False,
        "merged_dir": None,
        "warnings": [],
    }
    if merge:
        if config_path is None:
            raise ConfigError("--merge requires --config to locate the base model")
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        from scripts.train import _dtype

        config = load_yaml(config_path)
        model_cfg = config.get("model") or {}
        quant = config.get("quantization") or {}
        if quant.get("load_in_4bit") or quant.get("load_in_8bit") or (config.get("peft") or {}).get("method") == "qlora":
            result["warnings"].append(
                "adapter was trained with quantization; merging dequantizes via PEFT and may require substantial memory"
            )
        base = AutoModelForCausalLM.from_pretrained(
            str(model_cfg["name_or_path"]),
            torch_dtype=_dtype(model_cfg.get("torch_dtype", "bfloat16")),
            trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base, str(source))
        merged = model.merge_and_unload()
        target = Path(merged_dir) if merged_dir else destination / "merged"
        if target.exists():
            raise ConfigError(f"Merged output already exists: {target}; refusing to overwrite")
        merged.save_pretrained(str(target), safe_serialization=True)
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(str(model_cfg["name_or_path"]), trust_remote_code=bool(model_cfg.get("trust_remote_code", False))).save_pretrained(str(target))
        result["merged"] = True
        result["merged_dir"] = str(target)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and export a PEFT adapter")
    parser.add_argument("--source", default="adapter")
    parser.add_argument("--destination", default="export/adapter")
    parser.add_argument("--config", default=None, help="Training config for base model path (needed for --merge)")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--merged-dir", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = export_adapter(
            args.source,
            args.destination,
            config_path=args.config,
            merge=args.merge,
            merged_dir=args.merged_dir,
        )
    except (ConfigError, RuntimeError, ValueError, OSError) as exc:
        print(f"export error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2) if args.json else f"exported adapter to {result['destination']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
