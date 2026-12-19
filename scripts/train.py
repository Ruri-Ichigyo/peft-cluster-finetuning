#!/usr/bin/env python3
"""Distributed-aware PEFT fine-tuning entry point (torchrun / Accelerate / single GPU)."""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import ConfigError, atomic_write_json, load_yaml, utc_now_iso
from distributed.distributed_env import (
    configure_cuda_device,
    distributed_info,
    validate_distributed_env,
)
from scripts.data_utils import (
    dataset_format,
    example_to_text,
    load_datasets,
    text_field,
)
from slurm.config_loader import validate_config


def _dtype(name: Any) -> Any:
    import torch

    text = str(name or "bfloat16").lower()
    if text in {"auto"}:
        return "auto"
    if text in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if text in {"fp16", "float16", "half"}:
        return torch.float16
    if text in {"fp32", "float32", "float"}:
        return torch.float32
    return torch.bfloat16


def _filter_kwargs(cls: type, kwargs: Mapping[str, Any], warnings: list[str]) -> dict[str, Any]:
    params = inspect.signature(cls.__init__).parameters
    accepted: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in params:
            accepted[key] = value
        else:
            warnings.append(f"{cls.__name__} does not accept {key}; ignored")
    return accepted


def build_peft_config(config: Mapping[str, Any]) -> Any:
    from peft import (
        AdaLoraConfig,
        IA3Config,
        LoraConfig,
        PrefixTuningConfig,
        PromptTuningConfig,
    )

    peft = dict(config.get("peft") or {})
    method = str(peft.get("method", "lora")).lower()
    task_type = "CAUSAL_LM"
    modules_to_save = peft.get("modules_to_save")
    if method in {"lora", "qlora"}:
        r = int(peft.get("r", 16))
        kwargs = {
            "task_type": task_type,
            "r": r,
            "lora_alpha": peft.get("lora_alpha", r * 2),
            "lora_dropout": float(peft.get("lora_dropout", 0.05)),
            "target_modules": peft.get("target_modules", "all-linear"),
            "bias": peft.get("bias", "none"),
            "use_rslora": bool(peft.get("use_rslora", False)),
            "use_dora": bool(peft.get("use_dora", False)),
            "modules_to_save": list(modules_to_save) if modules_to_save else None,
        }
        if peft.get("init_lora_weights") is not None:
            kwargs["init_lora_weights"] = peft["init_lora_weights"]
        if peft.get("layers_to_transform") is not None:
            kwargs["layers_to_transform"] = peft["layers_to_transform"]
        if peft.get("layers_pattern") is not None:
            kwargs["layers_pattern"] = peft["layers_pattern"]
        return LoraConfig(**_filter_kwargs(LoraConfig, kwargs, []))
    if method == "adalora":
        kwargs = {
            "task_type": task_type,
            "init_r": int(peft.get("init_r", peft.get("r", 64))),
            "target_r": int(peft.get("target_r", 16)),
            "tinit": int(peft.get("tinit", 200)),
            "tfinal": int(peft.get("tfinal", 1000)),
            "deltaT": int(peft.get("deltaT", 10)),
            "beta1": float(peft.get("beta1", 0.85)),
            "beta2": float(peft.get("beta2", 0.85)),
            "orth_reg_weight": float(peft.get("orth_reg_weight", 0.5)),
            "lora_alpha": peft.get("lora_alpha", 32),
            "lora_dropout": float(peft.get("lora_dropout", 0.05)),
            "target_modules": peft.get("target_modules", "all-linear"),
            "bias": peft.get("bias", "none"),
            "modules_to_save": list(modules_to_save) if modules_to_save else None,
        }
        return AdaLoraConfig(**_filter_kwargs(AdaLoraConfig, kwargs, []))
    if method == "ia3":
        kwargs = {
            "task_type": task_type,
            "target_modules": peft.get("target_modules", "all-linear"),
            "feedforward_modules": peft.get("feedforward_modules"),
            "modules_to_save": list(modules_to_save) if modules_to_save else None,
        }
        return IA3Config(**_filter_kwargs(IA3Config, kwargs, []))
    if method == "prefix_tuning":
        kwargs = {
            "task_type": task_type,
            "num_virtual_tokens": int(peft.get("num_virtual_tokens", 20)),
            "prefix_projection": bool(peft.get("prefix_projection", False)),
            "modules_to_save": list(modules_to_save) if modules_to_save else None,
        }
        return PrefixTuningConfig(**_filter_kwargs(PrefixTuningConfig, kwargs, []))
    if method == "prompt_tuning":
        kwargs = {
            "task_type": task_type,
            "num_virtual_tokens": int(peft.get("num_virtual_tokens", 20)),
            "modules_to_save": list(modules_to_save) if modules_to_save else None,
        }
        if peft.get("prompt_tuning_init"):
            kwargs["prompt_tuning_init"] = peft["prompt_tuning_init"]
        if peft.get("prompt_tuning_init_text"):
            kwargs["prompt_tuning_init_text"] = peft["prompt_tuning_init_text"]
        if peft.get("tokenizer_name_or_path"):
            kwargs["tokenizer_name_or_path"] = peft["tokenizer_name_or_path"]
        return PromptTuningConfig(**_filter_kwargs(PromptTuningConfig, kwargs, []))
    raise ConfigError(f"Unsupported peft.method: {method!r}")


def load_tokenizer_and_model(
    config: Mapping[str, Any],
    *,
    local_rank: int,
    for_eval: bool = False,
) -> tuple[Any, Any, list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_cfg = config.get("model") or {}
    quant = config.get("quantization") or {}
    method = str((config.get("peft") or {}).get("method", "lora")).lower()
    model_path = str(model_cfg["name_or_path"])
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
    warnings: list[str] = []

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        use_fast=True,
    )
    added_pad = False
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad_token|>"})
            added_pad = True
    tokenizer.padding_side = "right"

    load_in_4bit = bool(quant.get("load_in_4bit")) or (method == "qlora")
    load_in_8bit = bool(quant.get("load_in_8bit")) and not load_in_4bit
    if method == "qlora" and not load_in_4bit:
        load_in_4bit = True
    if (load_in_4bit or load_in_8bit) and not torch.cuda.is_available():
        raise RuntimeError("4-bit/8-bit quantization requires a CUDA GPU")

    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(quant.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_compute_dtype=_dtype(quant.get("bnb_4bit_compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=bool(quant.get("bnb_4bit_use_double_quant", True)),
        )
    elif load_in_8bit:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "torch_dtype": _dtype(model_cfg.get("torch_dtype", "bfloat16")),
        "low_cpu_mem_usage": True,
    }
    if model_cfg.get("attn_implementation"):
        model_kwargs["attn_implementation"] = model_cfg["attn_implementation"]
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
        if for_eval:
            model_kwargs["device_map"] = "auto"
        else:
            # One process owns one GPU in torchrun/Accelerate; never use device_map="auto" here
            # because that could shard one model across all GPUs in a single process.
            model_kwargs["device_map"] = {"": int(local_rank)}
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    if added_pad and hasattr(model, "resize_token_embeddings"):
        model.resize_token_embeddings(len(tokenizer))

    if not for_eval and quantization_config is not None:
        from peft import prepare_model_for_kbit_training

        gc = bool((config.get("training") or {}).get("gradient_checkpointing", False))
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gc,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        model.config.use_cache = False
    elif not for_eval:
        if (config.get("training") or {}).get("use_cache") is not None:
            model.config.use_cache = bool(config["training"]["use_cache"])
        else:
            model.config.use_cache = False
    return tokenizer, model, warnings


class CheckpointMarkerCallback:
    """Record a completion marker after Trainer saves a checkpoint."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        from transformers import TrainerCallback

        class _Impl(TrainerCallback):
            def on_save(self, args: Any, state: Any, control: Any, **cb_kwargs: Any) -> Any:
                rank = int(os.environ.get("RANK", "0"))
                if rank != 0:
                    return control
                step = getattr(state, "global_step", None)
                if step is None:
                    return control
                ckpt = Path(args.output_dir) / f"checkpoint-{step}"
                if ckpt.is_dir():
                    atomic_write_json(
                        ckpt / "checkpoint_complete.json",
                        {
                            "global_step": int(step),
                            "saved_at": utc_now_iso(),
                            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
                        },
                    )
                return control

        return _Impl(*args, **kwargs)


def build_training_args(
    config: Mapping[str, Any],
    *,
    output_dir: Path,
    has_eval: bool,
    warnings: list[str],
) -> tuple[Any, Any]:
    from trl import SFTConfig, SFTTrainer

    training = dict(config.get("training") or {})
    eval_strategy = training.get("eval_strategy", "steps" if has_eval else "no")
    if not has_eval:
        eval_strategy = "no"
    save_strategy = training.get("save_strategy", "steps")
    desired: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(training.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(training.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(training.get("gradient_accumulation_steps", 1)),
        "num_train_epochs": float(training.get("num_train_epochs", 1.0)),
        "max_steps": int(training.get("max_steps", -1)),
        "learning_rate": float(training.get("learning_rate", 2e-4)),
        "lr_scheduler_type": str(training.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": training.get("warmup_ratio"),
        "weight_decay": float(training.get("weight_decay", 0.0)),
        "max_grad_norm": float(training.get("max_grad_norm", 1.0)),
        "optim": str(training.get("optim", "adamw_torch")),
        "logging_steps": int(training.get("logging_steps", 10)),
        "save_strategy": save_strategy,
        "save_steps": int(training.get("save_steps", 500)),
        "save_total_limit": training.get("save_total_limit"),
        "eval_strategy": eval_strategy,
        "eval_steps": int(training.get("eval_steps", 500)),
        "bf16": bool(training.get("bf16", False)),
        "fp16": bool(training.get("fp16", False)),
        "gradient_checkpointing": bool(training.get("gradient_checkpointing", False)),
        "gradient_checkpointing_kwargs": {"use_reentrant": False}
        if training.get("gradient_checkpointing")
        else None,
        "seed": int(training.get("seed", 42)),
        "data_seed": int(training.get("data_seed", training.get("seed", 42))),
        "dataloader_num_workers": int(training.get("dataloader_num_workers", 0)),
        "dataloader_pin_memory": bool(training.get("dataloader_pin_memory", True)),
        "remove_unused_columns": False,
        "report_to": training.get("report_to", "none"),
        "run_name": training.get("run_name") or (config.get("experiment") or {}).get("name"),
        "disable_tqdm": bool(training.get("disable_tqdm", False)),
        "logging_first_step": bool(training.get("logging_first_step", False)),
        "dataset_text_field": text_field(config) if dataset_format(config) == "text" else "text",
        "max_length": int(training.get("max_seq_length", 2048)),
        "packing": bool(training.get("packing", False)),
        "dataset_num_proc": training.get("dataset_num_proc", 1),
    }
    params = inspect.signature(SFTConfig.__init__).parameters
    adapted: dict[str, Any] = {}
    for key, value in desired.items():
        if value is None:
            continue
        target_key = key
        if key == "max_length" and "max_length" not in params and "max_seq_length" in params:
            target_key = "max_seq_length"
        if key == "eval_strategy" and "eval_strategy" not in params and "evaluation_strategy" in params:
            target_key = "evaluation_strategy"
        if key == "warmup_ratio" and "warmup_ratio" not in params:
            warmup_ann = str(params.get("warmup_steps").annotation).lower() if "warmup_steps" in params else ""
            if "float" in warmup_ann:
                # Transformers 5.x: a fractional warmup_steps is interpreted as a ratio.
                adapted["warmup_steps"] = float(value)
            else:
                warnings.append("warmup_ratio is not supported by this Transformers version; ignored")
            continue
        if target_key in params:
            adapted[target_key] = value
        else:
            warnings.append(f"SFTConfig does not accept {key}; ignored")
    if not has_eval:
        adapted.pop("eval_steps", None)
    if save_strategy == "no":
        adapted.pop("save_steps", None)
    args = SFTConfig(**adapted)
    return args, SFTTrainer


def prepare_trl_datasets(config: Mapping[str, Any], tokenizer: Any) -> tuple[Any, Any | None, str]:
    train_ds, eval_ds = load_datasets(config)
    fmt = dataset_format(config)
    if fmt == "messages" and not getattr(tokenizer, "chat_template", None):
        train_ds = train_ds.map(
            lambda example: {"text": example_to_text(example, config, tokenizer)},
            remove_columns=train_ds.column_names,
        )
        if eval_ds is not None:
            eval_ds = eval_ds.map(
                lambda example: {"text": example_to_text(example, config, tokenizer)},
                remove_columns=eval_ds.column_names,
            )
        fmt = "text"
    return train_ds, eval_ds, fmt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PEFT fine-tuning for Slurm/torchrun/Accelerate")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-from-checkpoint", default=None)
    args = parser.parse_args(argv)

    try:
        config = load_yaml(args.config)
        validate_config(config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1
    errors = validate_distributed_env()
    if errors:
        print("distributed env error: " + "; ".join(errors), file=sys.stderr)
        return 1
    info = distributed_info()

    import torch

    local_rank = 0
    if torch.cuda.is_available():
        local_rank = configure_cuda_device() or 0
    elif str((config.get("training") or {}).get("use_cpu", "")).lower() not in {"1", "true", "yes"}:
        if info["is_distributed"]:
            print("error: distributed job requested but CUDA is unavailable", file=sys.stderr)
            return 1
        print("warning: CUDA is unavailable; running on CPU (test/smoke use only)", file=sys.stderr)

    tokenizer, model, warnings = load_tokenizer_and_model(config, local_rank=local_rank)
    peft_config = build_peft_config(config)
    from peft import get_peft_model

    model = get_peft_model(model, peft_config)
    train_ds, eval_ds, effective_format = prepare_trl_datasets(config, tokenizer)
    output_dir = Path((config.get("training") or {}).get("output_dir", "checkpoints"))
    if not output_dir.is_absolute():
        output_dir = Path(args.config).resolve().parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    args_ns, SFTTrainer = build_training_args(
        config,
        output_dir=output_dir,
        has_eval=eval_ds is not None,
        warnings=warnings,
    )
    if effective_format == "text":
        args_ns.dataset_text_field = text_field(config)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": args_ns,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "callbacks": [CheckpointMarkerCallback()],
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = SFTTrainer(**trainer_kwargs)

    resume = args.resume_from_checkpoint or (config.get("training") or {}).get("resume_from_checkpoint")
    if resume is not None and str(resume).lower() in {"none", "null", ""}:
        resume = None
    started = time.time()
    train_result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    elapsed = time.time() - started

    if int(os.environ.get("RANK", "0")) == 0:
        adapter_dir = Path(args.config).resolve().parent / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(adapter_dir))
        try:
            tokenizer.save_pretrained(str(adapter_dir))
        except Exception as exc:  # tokenizer save is best-effort; adapter is primary artifact
            print(f"warning: could not save tokenizer: {exc}", file=sys.stderr)
        metrics = dict(getattr(train_result, "metrics", {}) or {})
        summary = {
            "finished_at": utc_now_iso(),
            "elapsed_seconds": round(elapsed, 2),
            "train_metrics": metrics,
            "adapter_dir": str(adapter_dir),
            "output_dir": str(output_dir),
            "world_size": info["world_size"],
            "nnodes": info["nnodes"],
            "node_rank": info["node_rank"],
            "hostname": os.uname().nodename,
            "resume_from_checkpoint": str(resume) if resume else None,
            "train_examples": len(train_ds),
            "eval_examples": len(eval_ds) if eval_ds is not None else 0,
            "warnings": warnings,
        }
        atomic_write_json(Path(args.config).resolve().parent / "training_summary.json", summary)
        print(f"[peft-cluster] training finished in {elapsed:.1f}s; adapter saved to {adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
