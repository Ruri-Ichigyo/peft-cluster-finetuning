#!/usr/bin/env python3
"""Evaluate a PEFT adapter on the validation split and write machine-readable metrics."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import ConfigError, atomic_write_json, atomic_write_text, load_yaml, utc_now_iso
from scripts.data_utils import example_to_text, load_datasets
from scripts.train import load_tokenizer_and_model
from slurm.config_loader import validate_config


def _tokenize_texts(texts: list[str], tokenizer: Any, max_length: int) -> list[dict[str, Any]]:
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )
    return [
        {"input_ids": encoded["input_ids"][i], "attention_mask": encoded["attention_mask"][i]}
        for i in range(len(encoded["input_ids"]))
    ]


def evaluate_adapter(
    config: Mapping[str, Any],
    adapter_dir: str | Path | None,
    output_path: str | Path,
    *,
    max_samples: int | None = None,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from torch.utils.data import DataLoader
    from transformers import DataCollatorForLanguageModeling

    tokenizer, base_model, warnings = load_tokenizer_and_model(
        config,
        local_rank=0,
        for_eval=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    model: Any = base_model
    if adapter_dir is not None:
        adapter_path = Path(adapter_dir).expanduser()
        if not adapter_path.is_dir():
            raise ConfigError(f"Adapter directory not found: {adapter_path}")
        if not (adapter_path / "adapter_config.json").is_file():
            raise ConfigError(f"Adapter config not found in {adapter_path}/adapter_config.json")
        model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()
    device = next(model.parameters()).device

    _train_ds, eval_ds = load_datasets(config)
    if eval_ds is None:
        raise ConfigError(
            "No validation dataset configured: set dataset.validation_file or dataset.val_split_ratio > 0"
        )
    if max_samples is not None and max_samples > 0:
        eval_ds = eval_ds.select(range(min(max_samples, len(eval_ds))))
    max_length = int((config.get("training") or {}).get("max_seq_length", 2048))
    texts = [example_to_text(example, config, tokenizer) for example in eval_ds]
    records = _tokenize_texts(texts, tokenizer, max_length)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    batch_size = max(1, int((config.get("training") or {}).get("per_device_eval_batch_size", 1)))
    loader = DataLoader(records, batch_size=batch_size, collate_fn=collator, shuffle=False)

    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss.detach().cpu())
            batches += 1
    eval_loss = total_loss / batches if batches else float("nan")
    perplexity = math.exp(eval_loss) if eval_loss < 50 else None
    result = {
        "finished_at": utc_now_iso(),
        "eval_loss": eval_loss,
        "perplexity": perplexity,
        "num_samples": len(records),
        "batches": batches,
        "max_seq_length": max_length,
        "adapter": str(adapter_dir) if adapter_dir is not None else None,
        "model": (config.get("model") or {}).get("name_or_path"),
        "warnings": warnings,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_path, result)
    atomic_write_text(
        output_path.with_suffix(".md"),
        "\n".join(
            [
                "# Evaluation Summary",
                "",
                f"- Model: `{result['model']}`",
                f"- Adapter: `{result['adapter']}`",
                f"- Samples: {result['num_samples']}",
                f"- eval_loss: {eval_loss:.4f}",
                f"- perplexity: {perplexity:.2f}" if perplexity is not None else "- perplexity: n/a",
                f"- max_seq_length: {max_length}",
                "",
            ]
        ),
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a PEFT adapter")
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", default="adapter")
    parser.add_argument("--output", default="evaluation/metrics.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--base-only", action="store_true", help="Evaluate the base model without adapter")
    args = parser.parse_args(argv)
    try:
        config = load_yaml(args.config)
        validate_config(config)
        if args.adapter and not Path(args.adapter).expanduser().is_absolute():
            candidate = Path(args.config).resolve().parent / args.adapter
            adapter = None if args.base_only else candidate
        else:
            adapter = None if args.base_only else args.adapter
        result = evaluate_adapter(config, adapter, args.output, max_samples=args.max_samples)
    except (ConfigError, RuntimeError, ValueError, OSError) as exc:
        print(f"evaluation error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
