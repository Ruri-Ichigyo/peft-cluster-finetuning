"""Load, merge, validate, and path-normalise experiment configuration."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import ConfigError, deep_merge, load_yaml, parse_memory_gb, parse_slurm_time
from cluster.site_profile import load_site_profile

PEFT_METHODS = {"lora", "qlora", "ia3", "adalora", "prefix_tuning", "prompt_tuning"}
LAUNCHERS = {"torchrun", "accelerate"}


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a mapping")
    return value


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\n" not in value and "\r" not in value


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _validate_peft(config: dict[str, Any], peft: dict[str, Any]) -> None:
    method = peft.get("method", "lora")
    if method not in PEFT_METHODS:
        raise ConfigError(
            f"peft.method must be one of {sorted(PEFT_METHODS)}, got {method!r}"
        )
    peft["method"] = method
    target = peft.get("target_modules", "all-linear")
    if target != "all-linear":
        if not isinstance(target, list) or not target or not all(_nonempty_str(x) for x in target):
            raise ConfigError(
                "peft.target_modules must be 'all-linear' or a non-empty list of module names"
            )
    if method in {"lora", "qlora", "adalora"}:
        if method == "adalora":
            rank = peft.get("init_r", 64)
            if not _positive_int(rank):
                raise ConfigError("peft.init_r must be a positive integer")
            target_r = peft.get("target_r", 16)
            if not _positive_int(target_r):
                raise ConfigError("peft.target_r must be a positive integer")
            if target_r > rank:
                raise ConfigError("peft.target_r must not exceed peft.init_r")
        else:
            rank = peft.get("r", 16)
            if not _positive_int(rank):
                raise ConfigError("peft.r must be a positive integer")
            peft["r"] = rank
        alpha = peft.get("lora_alpha", 2 * (peft.get("r") or peft.get("init_r") or 16))
        if not _positive_number(alpha):
            raise ConfigError("peft.lora_alpha must be a positive number")
        dropout = peft.get("lora_dropout", 0.05)
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not (0 <= dropout < 1):
            raise ConfigError("peft.lora_dropout must be in [0, 1)")
        for key in ("use_rslora", "use_dora"):
            if key in peft and not isinstance(peft[key], bool):
                raise ConfigError(f"peft.{key} must be a boolean")
    if method in {"ia3", "prefix_tuning", "prompt_tuning"}:
        virtual = peft.get("num_virtual_tokens", 20)
        if not _positive_int(virtual):
            raise ConfigError("peft.num_virtual_tokens must be a positive integer")
    if method == "ia3" and "feedforward_modules" in peft:
        ff = peft["feedforward_modules"]
        if not isinstance(ff, list) or not all(_nonempty_str(x) for x in ff):
            raise ConfigError("peft.feedforward_modules must be a list of module names")
    if peft.get("bias", "none") not in {"none", "all", "lora_only"}:
        raise ConfigError("peft.bias must be none, all, or lora_only")
    modules_to_save = peft.get("modules_to_save", [])
    if not isinstance(modules_to_save, list) or not all(_nonempty_str(x) for x in modules_to_save):
        raise ConfigError("peft.modules_to_save must be a list of module names")

    quant = _section(config, "quantization")
    if method == "qlora":
        if quant.get("load_in_8bit"):
            raise ConfigError("peft.method=qlora cannot be combined with quantization.load_in_8bit")
        quant.setdefault("load_in_4bit", True)
    if quant:
        known = {
            "load_in_4bit",
            "load_in_8bit",
            "bnb_4bit_quant_type",
            "bnb_4bit_compute_dtype",
            "bnb_4bit_use_double_quant",
        }
        unknown = set(quant) - known
        if unknown:
            raise ConfigError(f"quantization has unknown fields: {sorted(unknown)}")
        if quant.get("load_in_4bit") and quant.get("load_in_8bit"):
            raise ConfigError("quantization cannot enable both load_in_4bit and load_in_8bit")
        for key in ("load_in_4bit", "load_in_8bit", "bnb_4bit_use_double_quant"):
            if key in quant and not isinstance(quant[key], bool):
                raise ConfigError(f"quantization.{key} must be a boolean")
        if quant.get("bnb_4bit_quant_type", "nf4") not in {"nf4", "fp4"}:
            raise ConfigError("quantization.bnb_4bit_quant_type must be nf4 or fp4")
        dtype = quant.get("bnb_4bit_compute_dtype", "bfloat16")
        if str(dtype).lower() not in {"bfloat16", "float16", "float32", "bf16", "fp16", "fp32"}:
            raise ConfigError("quantization.bnb_4bit_compute_dtype must be bfloat16, float16, or float32")


def _validate_training(config: dict[str, Any], training: dict[str, Any]) -> None:
    for key in ("per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps"):
        if key in training and not _positive_int(training[key]):
            raise ConfigError(f"training.{key} must be a positive integer")
    if "max_seq_length" in training and not _positive_int(training["max_seq_length"]):
        raise ConfigError("training.max_seq_length must be a positive integer")
    epochs = training.get("num_train_epochs", 1)
    if not isinstance(epochs, (int, float)) or isinstance(epochs, bool) or epochs < 0:
        raise ConfigError("training.num_train_epochs must be a non-negative number")
    max_steps = training.get("max_steps", -1)
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < -1:
        raise ConfigError("training.max_steps must be -1 or a non-negative integer")
    if max_steps <= 0 and epochs <= 0:
        raise ConfigError("Set training.num_train_epochs > 0 or training.max_steps > 0")
    if "learning_rate" in training and not _positive_number(training["learning_rate"]):
        raise ConfigError("training.learning_rate must be positive")
    for key in ("logging_steps", "save_steps", "eval_steps"):
        if key in training and not _positive_int(training[key]):
            raise ConfigError(f"training.{key} must be a positive integer")
    if training.get("bf16") and training.get("fp16"):
        raise ConfigError("training.bf16 and training.fp16 cannot both be true")
    for key in ("bf16", "fp16", "gradient_checkpointing", "packing", "use_cache"):
        if key in training and not isinstance(training[key], bool):
            raise ConfigError(f"training.{key} must be a boolean")
    if "warmup_ratio" in training and training["warmup_ratio"] is not None:
        ratio = training["warmup_ratio"]
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not (0 <= ratio < 1):
            raise ConfigError("training.warmup_ratio must be in [0, 1)")
    if "max_grad_norm" in training and not _positive_number(training["max_grad_norm"]):
        raise ConfigError("training.max_grad_norm must be positive")
    if "seed" in training and (
        not isinstance(training["seed"], int) or isinstance(training["seed"], bool)
    ):
        raise ConfigError("training.seed must be an integer")
    if "save_total_limit" in training and training["save_total_limit"] is not None:
        if not _positive_int(training["save_total_limit"]):
            raise ConfigError("training.save_total_limit must be a positive integer or null")
    if "disable_tqdm" in training and not isinstance(training["disable_tqdm"], bool):
        raise ConfigError("training.disable_tqdm must be a boolean")
    for key in ("save_strategy", "eval_strategy", "lr_scheduler_type"):
        if key in training and not _nonempty_str(training[key]):
            raise ConfigError(f"training.{key} must be a string")
    if training.get("save_strategy") not in {None, "steps", "epoch", "no"}:
        raise ConfigError("training.save_strategy must be steps, epoch, or no")
    if training.get("eval_strategy") not in {None, "steps", "epoch", "no"}:
        raise ConfigError("training.eval_strategy must be steps, epoch, or no")
    if "dataloader_num_workers" in training and (
        not isinstance(training["dataloader_num_workers"], int)
        or isinstance(training["dataloader_num_workers"], bool)
        or training["dataloader_num_workers"] < 0
    ):
        raise ConfigError("training.dataloader_num_workers must be a non-negative integer")
    resume = training.get("resume_from_checkpoint")
    if resume is not None and not _nonempty_str(resume):
        raise ConfigError("training.resume_from_checkpoint must be a path string or null")
    if "optim" in training and not _nonempty_str(training["optim"]):
        raise ConfigError("training.optim must be a non-empty string")
    if not _nonempty_str(training.get("output_dir", "checkpoints")):
        raise ConfigError("training.output_dir must be a non-empty path")


def validate_config(config: dict[str, Any]) -> None:
    if not isinstance(config, dict):
        raise ConfigError("Experiment config must be a mapping")

    experiment = _section(config, "experiment")
    if "name" in experiment and not _nonempty_str(experiment["name"]):
        raise ConfigError("experiment.name must be a non-empty string")

    model = _section(config, "model")
    if not _nonempty_str(model.get("name_or_path")):
        raise ConfigError("model.name_or_path is required")
    dtype = model.get("torch_dtype", "bfloat16")
    if str(dtype).lower() not in {"auto", "bfloat16", "float16", "float32", "bf16", "fp16", "fp32"}:
        raise ConfigError("model.torch_dtype must be auto, bfloat16, float16, or float32")
    if "parameters_b" in model and not _positive_number(model["parameters_b"]):
        raise ConfigError("model.parameters_b must be positive")
    if "trust_remote_code" in model and not isinstance(model["trust_remote_code"], bool):
        raise ConfigError("model.trust_remote_code must be a boolean")
    if "attn_implementation" in model and model["attn_implementation"] is not None:
        if not _nonempty_str(model["attn_implementation"]):
            raise ConfigError("model.attn_implementation must be a non-empty string or null")
    for key in ("hidden_size", "num_hidden_layers", "vocab_size"):
        if key in model and not _positive_int(model[key]):
            raise ConfigError(f"model.{key} must be a positive integer")

    peft = _section(config, "peft")
    _validate_peft(config, peft)

    dataset = _section(config, "dataset")
    if not _nonempty_str(dataset.get("train_file")):
        raise ConfigError("dataset.train_file is required")
    if dataset.get("validation_file") is not None and not _nonempty_str(dataset["validation_file"]):
        raise ConfigError("dataset.validation_file must be a non-empty path or null")
    if dataset.get("format", "text") not in {"text", "messages"}:
        raise ConfigError("dataset.format must be text or messages")
    if not _nonempty_str(dataset.get("text_field", "text")):
        raise ConfigError("dataset.text_field must be a non-empty string")
    if not _nonempty_str(dataset.get("messages_field", "messages")):
        raise ConfigError("dataset.messages_field must be a non-empty string")
    for key in ("max_samples", "max_eval_samples"):
        if key in dataset and dataset[key] is not None:
            if not _positive_int(dataset[key]):
                raise ConfigError(f"dataset.{key} must be a positive integer or null")
    ratio = dataset.get("val_split_ratio", 0.0)
    if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not (0 <= ratio < 1):
        raise ConfigError("dataset.val_split_ratio must be in [0, 1)")
    if "seed" in dataset and (not isinstance(dataset["seed"], int) or isinstance(dataset["seed"], bool)):
        raise ConfigError("dataset.seed must be an integer")

    training = _section(config, "training")
    _validate_training(config, training)

    distributed = _section(config, "distributed")
    if "launcher" in distributed and distributed["launcher"] not in LAUNCHERS:
        raise ConfigError(f"distributed.launcher must be one of {sorted(LAUNCHERS)}")
    if "backend" in distributed and not _nonempty_str(distributed["backend"]):
        raise ConfigError("distributed.backend must be a non-empty string")
    port = distributed.get("master_port", "auto")
    if port != "auto" and (
        not isinstance(port, int) or isinstance(port, bool) or not (1024 <= port <= 65535)
    ):
        raise ConfigError("distributed.master_port must be 'auto' or an integer in 1024-65535")
    nccl = distributed.get("nccl")
    if nccl is not None and not isinstance(nccl, dict):
        raise ConfigError("distributed.nccl must be a mapping")

    resources = _section(config, "resources")
    for key in ("nodes", "gpus_per_node", "cpus_per_task"):
        value = resources.get(key)
        if value is not None and not _positive_int(value):
            raise ConfigError(f"resources.{key} must be a positive integer or null")
    for key in ("partition", "account", "qos", "gpu_type"):
        value = resources.get(key)
        if value is not None and not _nonempty_str(value):
            raise ConfigError(f"resources.{key} must be a non-empty string or null")
    if "gpu_memory_gb" in resources and resources["gpu_memory_gb"] is not None:
        if not _positive_number(resources["gpu_memory_gb"]):
            raise ConfigError("resources.gpu_memory_gb must be positive or null")
    if resources.get("memory") is not None:
        parse_memory_gb(resources["memory"])
    if resources.get("time") is not None:
        parse_slurm_time(resources["time"])

    planning = _section(config, "planning")
    for key in (
        "safety_factor",
        "time_safety_factor",
        "usable_gpu_memory_fraction",
        "host_memory_gb_per_gpu",
        "min_host_memory_gb",
        "workspace_gb",
        "min_cpus_per_gpu",
        "launch_overhead_minutes",
        "min_walltime_minutes",
        "walltime_rounding_minutes",
    ):
        if key in planning and not _positive_number(planning[key]):
            raise ConfigError(f"planning.{key} must be positive")
    if "usable_gpu_memory_fraction" in planning and float(planning["usable_gpu_memory_fraction"]) > 1:
        raise ConfigError("planning.usable_gpu_memory_fraction must be <= 1")
    for key in ("cpus_per_gpu",):
        if key in planning and not _positive_int(planning[key]):
            raise ConfigError(f"planning.{key} must be a positive integer")
    for key in ("train_samples", "train_tokens"):
        if key in planning and planning[key] is not None:
            if not _positive_number(planning[key]):
                raise ConfigError(f"planning.{key} must be positive or null")
    if "avg_tokens_per_sample" in planning and planning["avg_tokens_per_sample"] is not None:
        if not _positive_number(planning["avg_tokens_per_sample"]):
            raise ConfigError("planning.avg_tokens_per_sample must be positive or null")
    if "throughput_tokens_per_sec_per_gpu" in planning and planning["throughput_tokens_per_sec_per_gpu"] is not None:
        if not _positive_number(planning["throughput_tokens_per_sec_per_gpu"]):
            raise ConfigError("planning.throughput_tokens_per_sec_per_gpu must be positive or null")

    if "cluster" in config and not isinstance(config["cluster"], dict):
        raise ConfigError("cluster must be a mapping")
    if (config.get("cluster") or {}).get("site_profile") is not None:
        if not _nonempty_str(config["cluster"]["site_profile"]):
            raise ConfigError("cluster.site_profile must be a non-empty string or null")
    evaluation = _section(config, "evaluation")
    if "run_after_training" in evaluation and not isinstance(evaluation["run_after_training"], bool):
        raise ConfigError("evaluation.run_after_training must be a boolean")
    if "script" in evaluation and not _nonempty_str(evaluation["script"]):
        raise ConfigError("evaluation.script must be a non-empty path string")


def _expand(value: str) -> str:
    return os.path.expandvars(os.path.expanduser(str(value)))


def _resolve_always(value: str, base_dir: Path) -> str:
    expanded = _expand(value)
    path = Path(expanded)
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


def _resolve_model(value: str, base_dir: Path) -> str:
    expanded = _expand(value)
    path = Path(expanded)
    if path.is_absolute():
        return str(path)
    candidate = base_dir / path
    if expanded.startswith(("./", "../", "~")) or candidate.exists():
        return str(candidate.resolve())
    return value


def normalize_paths(config: dict[str, Any], base_dir: Path) -> None:
    dataset = _section(config, "dataset")
    dataset["train_file"] = _resolve_always(dataset["train_file"], base_dir)
    if dataset.get("validation_file"):
        dataset["validation_file"] = _resolve_always(dataset["validation_file"], base_dir)
    model = _section(config, "model")
    model["name_or_path"] = _resolve_model(model["name_or_path"], base_dir)
    experiment = _section(config, "experiment")
    if experiment.get("dir"):
        experiment["dir"] = _resolve_always(experiment["dir"], base_dir)
    elif experiment.get("dir") is not None:
        experiment.pop("dir")


def load_experiment_config(
    config_path: str | os.PathLike[str],
    *,
    resources_path: str | os.PathLike[str] | None = None,
    training_path: str | os.PathLike[str] | None = None,
    site_profile_selector: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    """Load one experiment config plus optional modular sibling files.

    Merge order is ``training.yaml`` -> ``resources.yaml`` -> main config, so
    the main file always wins. Sibling files are auto-detected next to the
    main config when no explicit path is given.
    """
    main_path = Path(config_path).expanduser()
    if not main_path.is_file():
        raise ConfigError(f"Experiment config not found: {main_path}")
    main_path = main_path.resolve()
    main_data = load_yaml(main_path)
    base_dir = main_path.parent

    if training_path is None:
        auto = base_dir / "training.yaml"
        if auto.is_file() and auto.resolve() != main_path:
            training_path = auto
    if resources_path is None:
        auto = base_dir / "resources.yaml"
        if auto.is_file() and auto.resolve() != main_path:
            resources_path = auto

    merged: dict[str, Any] = {}
    if training_path is not None:
        merged = deep_merge(merged, load_yaml(Path(training_path).expanduser().resolve()))
    if resources_path is not None:
        merged = deep_merge(merged, load_yaml(Path(resources_path).expanduser().resolve()))
    merged = deep_merge(merged, main_data)

    # Defaults that keep the training script runnable with minimal configs.
    merged.setdefault("experiment", {})
    merged.setdefault("model", {})
    merged.setdefault("peft", {})
    merged.setdefault("quantization", {})
    merged.setdefault("dataset", {})
    merged.setdefault("training", {})
    merged.setdefault("resources", {})
    merged.setdefault("planning", {})
    merged.setdefault("distributed", {})
    merged.setdefault("evaluation", {})
    merged["training"].setdefault("output_dir", "checkpoints")
    merged["experiment"].setdefault("name", main_path.parent.name if main_path.name in {"peft.yaml", "config.yaml"} else main_path.stem)
    if merged.get("peft", {}).get("method") is None:
        merged["peft"]["method"] = "lora"

    validate_config(merged)
    normalize_paths(merged, base_dir)

    selector = site_profile_selector
    if selector is None:
        selector = (merged.get("cluster") or {}).get("site_profile")
    if selector is None:
        selector = "default"
    profile, profile_path = load_site_profile(selector)

    # Expand variables and normalise the profile work_dir. Relative work dirs
    # are resolved against the invocation cwd (profiles should prefer absolute
    # shared-storage paths).
    storage = profile.setdefault("storage", {})
    if storage.get("work_dir"):
        expanded = _expand(str(storage["work_dir"]))
        path = Path(expanded)
        storage["work_dir"] = str(path if path.is_absolute() else path.resolve())
    for key in ("venv_path", "conda_sh"):
        env = profile.setdefault("environment", {})
        if env.get(key):
            env[key] = _expand(str(env[key]))

    return merged, profile, profile_path, main_path


def runtime_path_warnings(
    config: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    check_files: bool = True,
) -> list[str]:
    """Return non-fatal filesystem warnings, or raise ConfigError for hard misses."""
    warnings: list[str] = []
    dataset = config.get("dataset") or {}
    train_file = Path(str(dataset.get("train_file", ""))).expanduser()
    if check_files and not train_file.is_file():
        raise ConfigError(
            f"Training file not found on this host: {train_file}. "
            "Stage the dataset on shared storage or fix dataset.train_file."
        )
    if not check_files and not train_file.is_file():
        warnings.append(f"training file not currently visible: {train_file}")
    validation = dataset.get("validation_file")
    if validation:
        validation_path = Path(str(validation)).expanduser()
        if check_files and not validation_path.is_file():
            warnings.append(f"validation file not found: {validation_path}; training may fail during evaluation")
        elif not validation_path.is_file():
            warnings.append(f"validation file not currently visible: {validation_path}")
    model_name = str((config.get("model") or {}).get("name_or_path", ""))
    model_path = Path(model_name).expanduser()
    if (model_name.startswith(("/", "./", "../", "~")) or "/" in model_name) and not model_path.exists():
        if model_name.startswith(("/", "./", "../", "~")) or model_name.count("/") > 1:
            warnings.append(
                f"model path is not currently visible: {model_name}; verify shared-storage visibility on compute nodes"
            )
    storage = profile.get("storage") or {}
    if not storage.get("work_dir") and not (config.get("experiment") or {}).get("dir"):
        raise ConfigError(
            "No shared work directory configured: set storage.work_dir in the site profile, "
            "experiment.dir in the config, or pass --experiment-dir"
        )
    return warnings


def apply_cli_overrides(config: dict[str, Any], args: Any) -> None:
    """Apply optional CLI overrides to a loaded config in-place."""
    resources = config.setdefault("resources", {})
    for attr, key in (
        ("partition", "partition"),
        ("account", "account"),
        ("qos", "qos"),
        ("nodes", "nodes"),
        ("gpus_per_node", "gpus_per_node"),
        ("cpus_per_task", "cpus_per_task"),
        ("memory", "memory"),
        ("time", "time"),
        ("gpu_type", "gpu_type"),
        ("gpu_memory_gb", "gpu_memory_gb"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            resources[key] = value
    if getattr(args, "name", None):
        config.setdefault("experiment", {})["name"] = args.name
    if getattr(args, "experiment_dir", None):
        config.setdefault("experiment", {})["dir"] = str(Path(args.experiment_dir).expanduser().resolve())
    if getattr(args, "max_steps", None) is not None:
        max_steps = getattr(args, "max_steps")
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < -1:
            raise ConfigError("--max-steps must be -1 or a non-negative integer")
        config.setdefault("training", {})["max_steps"] = max_steps
    if getattr(args, "launcher", None):
        config.setdefault("distributed", {})["launcher"] = args.launcher


if __name__ == "__main__":
    import argparse
    import json

    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    parser = argparse.ArgumentParser(description="Validate and print a merged experiment config")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resources", default=None)
    parser.add_argument("--training", default=None)
    parser.add_argument("--site-profile", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        cfg, prof, prof_path, main_path = load_experiment_config(
            args.config,
            resources_path=args.resources,
            training_path=args.training,
            site_profile_selector=args.site_profile,
        )
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    if args.json:
        print(json.dumps({"config": cfg, "site_profile": prof, "site_profile_path": str(prof_path), "config_path": str(main_path)}, indent=2, ensure_ascii=False))
    else:
        print(f"OK: {main_path} with site profile {prof_path}")
