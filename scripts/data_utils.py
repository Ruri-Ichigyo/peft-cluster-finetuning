"""Dataset loading and text extraction shared by train.py and evaluate.py."""

from __future__ import annotations

from typing import Any, Mapping


def dataset_format(config: Mapping[str, Any]) -> str:
    return str((config.get("dataset") or {}).get("format", "text"))


def text_field(config: Mapping[str, Any]) -> str:
    return str((config.get("dataset") or {}).get("text_field", "text"))


def messages_field(config: Mapping[str, Any]) -> str:
    return str((config.get("dataset") or {}).get("messages_field", "messages"))


def _load_jsonl(path: str, *, cache_dir: str | None = None) -> Any:
    from datasets import load_dataset

    suffix = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    if suffix in {"jsonl", "json"}:
        return load_dataset("json", data_files=path, split="train", cache_dir=cache_dir)
    return load_dataset("text", data_files=path, split="train", cache_dir=cache_dir)


def _normalize_dataset(dataset: Any, config: Mapping[str, Any]) -> Any:
    fmt = dataset_format(config)
    if fmt == "text":
        field = text_field(config)
        if field not in dataset.column_names:
            raise ValueError(
                f"dataset.text_field={field!r} not found in dataset columns {dataset.column_names}"
            )
        if field != "text":
            dataset = dataset.rename_column(field, "text")
        return dataset
    field = messages_field(config)
    if field not in dataset.column_names:
        raise ValueError(
            f"dataset.messages_field={field!r} not found in dataset columns {dataset.column_names}"
        )
    if field != "messages":
        dataset = dataset.rename_column(field, "messages")
    return dataset


def load_datasets(config: Mapping[str, Any]) -> tuple[Any, Any | None]:
    """Return (train_dataset, eval_dataset) after formatting and optional splitting."""
    dataset_cfg = dict(config.get("dataset") or {})
    cache_dir = dataset_cfg.get("cache_dir") or None
    train = _normalize_dataset(_load_jsonl(str(dataset_cfg["train_file"]), cache_dir=cache_dir), config)
    validation = dataset_cfg.get("validation_file")
    eval_ds = None
    if validation:
        eval_ds = _normalize_dataset(_load_jsonl(str(validation), cache_dir=cache_dir), config)
    else:
        ratio = float(dataset_cfg.get("val_split_ratio", 0.0))
        if ratio > 0:
            if len(train) < 2:
                raise ValueError("Cannot create a validation split from fewer than 2 rows")
            split = train.train_test_split(
                test_size=ratio,
                seed=int(dataset_cfg.get("seed", 42)),
            )
            train, eval_ds = split["train"], split["test"]
    max_samples = dataset_cfg.get("max_samples")
    if max_samples is not None and int(max_samples) > 0:
        train = train.select(range(min(int(max_samples), len(train))))
    max_eval_samples = dataset_cfg.get("max_eval_samples")
    if eval_ds is not None and max_eval_samples is not None and int(max_eval_samples) > 0:
        eval_ds = eval_ds.select(range(min(int(max_eval_samples), len(eval_ds))))
    if len(train) == 0:
        raise ValueError("Training dataset is empty")
    return train, eval_ds


def example_to_text(example: Mapping[str, Any], config: Mapping[str, Any], tokenizer: Any) -> str:
    if dataset_format(config) == "messages":
        messages = example.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"messages row is not a list: {type(messages).__name__}")
        if hasattr(tokenizer, "apply_chat_template"):
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            if isinstance(rendered, str):
                return rendered
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages if isinstance(m, Mapping))
    return str(example.get("text", ""))

