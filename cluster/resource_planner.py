"""Estimate HPC resources for a PEFT fine-tuning run.

The planner is intentionally conservative and transparent: every estimate is
reported with the assumptions used, and anything it cannot verify against the
cluster (partition capacity, account limits, GPU memory) becomes a validation
error rather than a silent default.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cluster.common import (
    ConfigError,
    format_memory_spec,
    format_slurm_time,
    parse_memory_gb,
    parse_slurm_time,
)

PARAM_ARCH_DEFAULTS: list[tuple[float, int, int]] = [
    # (parameters_b, hidden_size, num_hidden_layers)
    (0.5, 1024, 24),
    (1.5, 1536, 28),
    (3.0, 2048, 36),
    (7.0, 4096, 32),
    (8.0, 4096, 32),
    (13.0, 5120, 40),
    (14.0, 5120, 48),
    (32.0, 7168, 64),
    (70.0, 8192, 80),
    (72.0, 8192, 80),
]

KNOWN_GPU_MEMORY_GB: list[tuple[str, float]] = [
    ("h200", 141.0),
    ("h100", 80.0),
    ("b200", 192.0),
    ("a800", 80.0),
    ("a100 80", 80.0),
    ("a100-80", 80.0),
    ("a100 40", 40.0),
    ("a100-40", 40.0),
    ("a100", 80.0),
    ("l40s", 48.0),
    ("rtx 4090", 24.0),
    ("rtx 3090", 24.0),
    ("rtx 3080", 10.0),
    ("rtx 4080", 16.0),
    ("a6000", 48.0),
    ("a40", 48.0),
    ("a30", 24.0),
    ("a10", 24.0),
    ("l4", 24.0),
    ("t4", 16.0),
    ("v100 32", 32.0),
    ("v100-32", 32.0),
    ("v100 16", 16.0),
    ("v100-16", 16.0),
]

# Planning heuristics (tokens/sec/GPU for a typical 7B-class adapter run).
GPU_THROUGHPUT: list[tuple[str, dict[str, float]]] = [
    ("h200", {"bf16": 5500.0, "qlora": 3800.0}),
    ("h100", {"bf16": 4500.0, "qlora": 3100.0}),
    ("b200", {"bf16": 6500.0, "qlora": 4500.0}),
    ("a800", {"bf16": 2100.0, "qlora": 1500.0}),
    ("a100", {"bf16": 2100.0, "qlora": 1500.0}),
    ("l40s", {"bf16": 1500.0, "qlora": 1200.0}),
    ("rtx 4090", {"bf16": 1100.0, "qlora": 900.0}),
    ("rtx 3090", {"bf16": 800.0, "qlora": 700.0}),
    ("a6000", {"bf16": 750.0, "qlora": 650.0}),
    ("v100", {"bf16": 500.0, "qlora": 400.0}),
    ("t4", {"bf16": 220.0, "qlora": 200.0}),
]


@dataclass
class ResourcePlan:
    feasible: bool
    experiment_name: str = ""
    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    launcher: str = "python"
    backend: str = "nccl"
    nodes: int = 1
    gpus_per_node: int = 1
    gpus_total: int = 1
    cpus_per_task: int = 8
    cpus_total: int = 8
    memory_gb: float = 0.0
    memory_spec: str = ""
    time_limit: str = ""
    time_limit_minutes: int = 0
    gpu_type: str | None = None
    gpu_memory_gb: float | None = None
    usable_gpu_memory_gb: float | None = None
    estimated_gpu_memory_gb: float | None = None
    required_gpu_memory_gb: float | None = None
    gpu_memory_headroom_gb: float | None = None
    estimated_host_memory_gb: float = 0.0
    estimated_walltime_minutes: int | None = None
    walltime_source: str = "unknown"
    trainable_params: int | None = None
    model_params_b: float | None = None
    memory_breakdown_gb: dict[str, float] = field(default_factory=dict)
    memory_safety_factor: float | None = None
    time_safety_factor: float | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def infer_gpu_memory_gb(gpu_type: str | None) -> float | None:
    if not gpu_type:
        return None
    text = re.sub(r"[_\s]+", " ", gpu_type.strip().lower())
    explicit = re.search(r"(\d+(?:\.\d+)?)\s*gb\b", text)
    if explicit:
        return float(explicit.group(1))
    for pattern, memory in KNOWN_GPU_MEMORY_GB:
        if re.search(rf"(?<![a-z0-9]){re.escape(pattern)}(?![a-z0-9])", text):
            return memory
    return None


def _throughput_lookup(gpu_type: str | None, quantized: bool) -> float | None:
    if not gpu_type:
        return None
    text = re.sub(r"[_\s]+", " ", gpu_type.strip().lower())
    for pattern, values in GPU_THROUGHPUT:
        if pattern in text:
            return values["qlora" if quantized else "bf16"]
    return None


def _parse_params_b(model_cfg: Mapping[str, Any]) -> float | None:
    explicit = model_cfg.get("parameters_b")
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, (int, float)) or explicit <= 0:
            raise ConfigError("model.parameters_b must be a positive number")
        return float(explicit)
    name = str(model_cfg.get("name_or_path", ""))
    matches = re.findall(
        r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])",
        name,
    )
    if not matches:
        return None
    return float(matches[-1])


def _lookup_architecture(params_b: float) -> tuple[int, int, bool]:
    nearest = min(PARAM_ARCH_DEFAULTS, key=lambda row: abs(row[0] - params_b))
    return nearest[1], nearest[2], abs(nearest[0] - params_b) > 0.5


def model_spec(config: Mapping[str, Any], assumptions: list[str]) -> dict[str, Any]:
    model_cfg = config.get("model") or {}
    params_b = _parse_params_b(model_cfg)
    if params_b is None:
        raise ConfigError(
            "Cannot determine model size: set model.parameters_b or include a size such as "
            "'Qwen2.5-7B' in model.name_or_path"
        )
    hidden = model_cfg.get("hidden_size")
    layers = model_cfg.get("num_hidden_layers")
    inferred = False
    if not isinstance(hidden, int) or not isinstance(layers, int):
        arch_hidden, arch_layers, approximate = _lookup_architecture(params_b)
        inferred = True
        if hidden is None:
            hidden = arch_hidden
        if layers is None:
            layers = arch_layers
        if approximate:
            assumptions.append(
                f"model architecture approximated from {params_b:g}B to hidden={hidden}, "
                f"layers={layers}; set model.hidden_size and model.num_hidden_layers for tighter estimates"
            )
        else:
            assumptions.append(
                f"model architecture inferred from {params_b:g}B (hidden={hidden}, layers={layers}); "
                "set model.hidden_size and model.num_hidden_layers to match the real config"
            )
    vocab = model_cfg.get("vocab_size", 128000)
    if not isinstance(vocab, int) or vocab <= 0:
        raise ConfigError("model.vocab_size must be a positive integer")
    return {
        "params_b": params_b,
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "vocab_size": vocab,
        "architecture_inferred": inferred,
    }


def _dtype_bytes(dtype: Any, *, default: int = 2) -> int:
    if dtype is None or str(dtype).lower() == "auto":
        return default
    text = str(dtype).lower()
    if "float32" in text or text in {"fp32", "float"}:
        return 4
    if "float16" in text or "bfloat16" in text or text in {"fp16", "bf16", "half"}:
        return 2
    return default


def _quantization_bits(config: Mapping[str, Any]) -> int | None:
    method = str((config.get("peft") or {}).get("method", "lora")).lower()
    quant = config.get("quantization") or {}
    if method == "qlora":
        if quant.get("load_in_8bit"):
            raise ConfigError("peft.method=qlora requires 4-bit quantization, not load_in_8bit")
        return 4
    if quant.get("load_in_4bit"):
        return 4
    if quant.get("load_in_8bit"):
        return 8
    return None


def estimate_trainable_params(
    config: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> int:
    peft = config.get("peft") or {}
    method = str(peft.get("method", "lora")).lower()
    hidden = int(spec["hidden_size"])
    layers = int(spec["num_hidden_layers"])
    params_total = float(spec["params_b"]) * 1_000_000_000

    if method in {"lora", "qlora", "adalora"}:
        if method == "adalora":
            rank = int(peft.get("init_r", peft.get("r", 64)))
        else:
            rank = int(peft.get("r", 16))
        target = peft.get("target_modules", "all-linear")
        if target == "all-linear":
            modules_per_layer = 7
            avg_io_factor = 2.5
        elif isinstance(target, list):
            modules_per_layer = max(1, len(target))
            lowered = [str(name).lower() for name in target]
            has_mlp = any(name in {"gate_proj", "up_proj", "down_proj"} for name in lowered)
            avg_io_factor = 2.5 if has_mlp else 2.0
        else:
            modules_per_layer = 7
            avg_io_factor = 2.5
        return int(layers * modules_per_layer * rank * avg_io_factor * hidden)
    if method == "ia3":
        return int(params_total * 0.0002)
    if method == "prefix_tuning":
        virtual = int(peft.get("num_virtual_tokens", 20))
        return int(virtual * hidden * layers * 2)
    if method == "prompt_tuning":
        virtual = int(peft.get("num_virtual_tokens", 20))
        return int(virtual * hidden)
    return int(params_total * 0.001)


def _optimizer_bytes_per_param(optimizer: str) -> int:
    name = optimizer.lower()
    if "8bit" in name or "paged" in name:
        return 6
    if "adafactor" in name:
        return 3
    if "sgd" in name:
        return 4
    return 12


def estimate_gpu_memory_gb(
    config: Mapping[str, Any],
    spec: Mapping[str, Any],
    world_size: int,
    assumptions: list[str],
) -> dict[str, Any]:
    training = config.get("training") or {}
    quant = config.get("quantization") or {}
    quant_bits = _quantization_bits(config)
    model_dtype = _dtype_bytes((config.get("model") or {}).get("torch_dtype"), default=2)
    compute_dtype = _dtype_bytes(
        quant.get("bnb_4bit_compute_dtype") if quant_bits == 4 else None,
        default=2,
    )
    if quant_bits is None and training.get("fp32"):
        compute_dtype = 4
    if training.get("bf16") or training.get("fp16"):
        compute_dtype = 2

    params_total = float(spec["params_b"]) * 1_000_000_000
    if quant_bits == 4:
        double_quant = quant.get("bnb_4bit_use_double_quant", True)
        bytes_per_param = 0.55 if double_quant else 0.60
        assumptions.append(
            f"4-bit weight memory uses {bytes_per_param:g} bytes/param including quantization metadata"
        )
    elif quant_bits == 8:
        bytes_per_param = 1.10
        assumptions.append("8-bit weight memory uses 1.1 bytes/param including quantization metadata")
    else:
        bytes_per_param = float(model_dtype)
        assumptions.append(f"base weights use {int(model_dtype)} bytes/param")
    weights_gb = params_total * bytes_per_param / 1e9

    adapter_params = estimate_trainable_params(config, spec)
    optimizer = str(training.get("optim", "adamw_torch"))
    optimizer_bytes = _optimizer_bytes_per_param(optimizer)
    adapter_gb = adapter_params * (optimizer_bytes + compute_dtype) / 1e9

    micro_batch = int(training.get("per_device_train_batch_size", 1))
    seq_len = int(training.get("max_seq_length", 2048))
    hidden = int(spec["hidden_size"])
    layers = int(spec["num_hidden_layers"])
    vocab = int(spec["vocab_size"])
    gradient_checkpointing = bool(training.get("gradient_checkpointing", False))
    activation_factor = 10.0
    if gradient_checkpointing:
        activation_factor = 10.0 / math.sqrt(layers)
        assumptions.append(
            "gradient checkpointing reduces saved activations by 1/sqrt(layers); "
            "estimates still include activation recomputation workspace"
        )
    else:
        assumptions.append("gradient checkpointing is disabled; activation memory is higher")
    activations_gb = (
        micro_batch
        * seq_len
        * hidden
        * layers
        * activation_factor
        * compute_dtype
        / 1e9
    )
    # Training logits are upcast to fp32 by the HF loss path; chunked loss can lower this.
    logits_gb = micro_batch * seq_len * vocab * 4 / 1e9
    workspace_gb = float((config.get("planning") or {}).get("workspace_gb", 1.5))
    comm_gb = 0.5 if world_size > 1 else 0.0
    if world_size > 1:
        assumptions.append(
            "each GPU holds a full model replica (data-parallel PEFT); 0.5 GB NCCL workspace reserved"
        )

    raw_total = weights_gb + adapter_gb + activations_gb + logits_gb + workspace_gb + comm_gb
    return {
        "raw_gb": raw_total,
        "weights_gb": weights_gb,
        "adapter_gb": adapter_gb,
        "activations_gb": activations_gb,
        "logits_gb": logits_gb,
        "workspace_gb": workspace_gb,
        "comm_gb": comm_gb,
        "trainable_params": adapter_params,
        "quantization_bits": quant_bits,
        "compute_dtype_bytes": compute_dtype,
    }


def _limit_intersection(profile_limit: Any, discovered_limit: Any) -> Any:
    if profile_limit is None:
        return discovered_limit
    if discovered_limit is None:
        return profile_limit
    return min(profile_limit, discovered_limit)


def _effective_limits(
    profile: Mapping[str, Any],
    discovered: Mapping[str, Any] | None,
) -> dict[str, Any]:
    limits = dict(profile.get("limits") or {})
    if discovered:
        for key in ("max_gpus", "max_cpus", "max_walltime_minutes", "max_memory_gb"):
            value = discovered.get(key)
            if value is not None:
                limits[key] = _limit_intersection(limits.get(key), value)
    return limits


def _estimate_walltime_minutes(
    config: Mapping[str, Any],
    *,
    gpu_type: str | None,
    quant_bits: int | None,
    world_size: int,
    planning: Mapping[str, Any],
) -> tuple[int | None, str | None]:
    training = config.get("training") or {}
    explicit_tokens = planning.get("train_tokens")
    train_tokens: float
    if explicit_tokens is not None:
        train_tokens = float(explicit_tokens)
    else:
        max_steps = int(training.get("max_steps", -1) or -1)
        seq_len = int(training.get("max_seq_length", 2048))
        avg_tokens = planning.get("avg_tokens_per_sample")
        if avg_tokens is None:
            avg_tokens = seq_len * 0.75
        avg_tokens = float(avg_tokens)
        if max_steps > 0:
            micro_batch = int(training.get("per_device_train_batch_size", 1))
            grad_accum = int(training.get("gradient_accumulation_steps", 1))
            train_tokens = float(max_steps * micro_batch * grad_accum * world_size * avg_tokens)
        else:
            samples = planning.get("train_samples")
            if samples is None:
                return None, "planning.train_samples is not set"
            epochs = float(training.get("num_train_epochs", 1.0))
            train_tokens = float(samples) * epochs * avg_tokens
    if train_tokens <= 0:
        return None, "estimated training token count is zero"

    throughput = planning.get("throughput_tokens_per_sec_per_gpu")
    source = "planning.throughput_tokens_per_sec_per_gpu"
    if throughput is None:
        throughput = _throughput_lookup(gpu_type, quantized=quant_bits is not None)
        source = f"heuristic for gpu_type={gpu_type!r}"
    if throughput is None or float(throughput) <= 0:
        return None, "no throughput estimate for gpu_type; set planning.throughput_tokens_per_sec_per_gpu"
    throughput = float(throughput)
    time_safety = float(planning.get("time_safety_factor", 1.3))
    train_seconds = (train_tokens / (throughput * world_size)) * time_safety
    overhead_minutes = float(planning.get("launch_overhead_minutes", 5.0))
    total_minutes = train_seconds / 60.0 + overhead_minutes
    rounding = max(1, int(planning.get("walltime_rounding_minutes", 15)))
    floor_minutes = max(1, int(planning.get("min_walltime_minutes", 15)))
    rounded = int(math.ceil(total_minutes / rounding) * rounding)
    rounded = max(floor_minutes, rounded)
    return rounded, source


def plan_resources(
    config: Mapping[str, Any],
    profile: Mapping[str, Any] | None = None,
    partition_info: Mapping[str, Any] | None = None,
    limits: Mapping[str, Any] | None = None,
) -> ResourcePlan:
    profile = profile or {}
    planning = dict(config.get("planning") or {})
    req = dict(config.get("resources") or {})
    profile_res = dict(profile.get("resources") or {})
    profile_slurm = dict(profile.get("slurm") or {})
    profile_dist = dict(profile.get("distributed") or {})
    config_dist = dict(config.get("distributed") or {})

    errors: list[str] = []
    warnings: list[str] = []
    assumptions: list[str] = []

    def choose(key: str, profile_value: Any) -> Any:
        value = req.get(key)
        return value if value is not None else profile_value

    partition = req.get("partition")
    if partition is None:
        partition = profile_slurm.get("partition")
    partition = str(partition).strip() if partition is not None else None
    if not partition:
        errors.append(
            "resources.partition is not set; inspect query_partitions.py and choose a partition "
            "(this tool does not assume one)"
        )

    account = req.get("account")
    if account is None:
        account = profile_slurm.get("account")
    account = str(account).strip() if account is not None else None
    if account == "":
        account = None
    qos = req.get("qos")
    if qos is None:
        qos = profile_slurm.get("qos")
    qos = str(qos).strip() if qos is not None else None
    if qos == "":
        qos = None

    nodes_value = choose("nodes", profile_res.get("nodes"))
    gpus_value = choose("gpus_per_node", profile_res.get("gpus_per_node"))
    if nodes_value is None:
        nodes_value = 1
        assumptions.append("resources.nodes was not specified; defaulted to 1 node")
    if gpus_value is None:
        gpus_value = 1
        assumptions.append("resources.gpus_per_node was not specified; defaulted to 1 GPU/node")
    if (
        isinstance(nodes_value, bool)
        or not isinstance(nodes_value, int)
        or nodes_value < 1
    ):
        errors.append("resources.nodes must be a positive integer")
        nodes_value = 1
    if (
        isinstance(gpus_value, bool)
        or not isinstance(gpus_value, int)
        or gpus_value < 1
    ):
        errors.append("resources.gpus_per_node must be a positive integer")
        gpus_value = 1
    nodes = int(nodes_value)
    gpus_per_node = int(gpus_value)
    world_size = nodes * gpus_per_node

    gpu_type = req.get("gpu_type")
    if gpu_type is None:
        gpu_type = profile_res.get("gpu_type")
    gpu_type = str(gpu_type).strip() if gpu_type is not None else None
    if gpu_type == "":
        gpu_type = None
    gpu_memory_gb: float | None = req.get("gpu_memory_gb")
    if gpu_memory_gb is None and gpu_type is not None:
        profile_gpu_type = profile_res.get("gpu_type")
        same_as_profile = (
            profile_gpu_type is not None
            and str(profile_gpu_type).strip().lower() == gpu_type.lower()
        )
        if same_as_profile and profile_res.get("gpu_memory_gb") is not None:
            gpu_memory_gb = profile_res.get("gpu_memory_gb")
    elif gpu_memory_gb is None and profile_res.get("gpu_memory_gb") is not None:
        gpu_memory_gb = profile_res.get("gpu_memory_gb")
    if gpu_memory_gb is None:
        gpu_memory_gb = infer_gpu_memory_gb(gpu_type)
        if gpu_memory_gb is not None:
            assumptions.append(
                f"gpu_memory_gb inferred as {gpu_memory_gb:g} GB from gpu_type={gpu_type!r}"
            )
    if gpu_memory_gb is not None:
        if (
            isinstance(gpu_memory_gb, bool)
            or not isinstance(gpu_memory_gb, (int, float))
            or gpu_memory_gb <= 0
        ):
            errors.append("resources.gpu_memory_gb must be a positive number")
            gpu_memory_gb = None
        else:
            gpu_memory_gb = float(gpu_memory_gb)
    if gpu_memory_gb is None:
        errors.append(
            "GPU memory capacity is unknown; set resources.gpu_memory_gb so the memory plan can be validated"
        )

    cpus_value = choose("cpus_per_task", profile_res.get("cpus_per_task"))
    cpus_per_gpu = int(planning.get("cpus_per_gpu", 8))
    if cpus_value is None:
        cpus_per_task = gpus_per_node * cpus_per_gpu
        assumptions.append(
            f"cpus_per_task auto-set to {cpus_per_task} ({cpus_per_gpu} CPUs per GPU)"
        )
    else:
        if (
            isinstance(cpus_value, bool)
            or not isinstance(cpus_value, int)
            or cpus_value < 1
        ):
            errors.append("resources.cpus_per_task must be a positive integer")
            cpus_value = 1
        cpus_per_task = int(cpus_value)
        min_cpus_per_gpu = float(planning.get("min_cpus_per_gpu", 2))
        if cpus_per_task < gpus_per_node * min_cpus_per_gpu:
            warnings.append(
                f"cpus_per_task={cpus_per_task} gives fewer than {min_cpus_per_gpu:g} CPUs per GPU; "
                "dataloading/tokenization may be bottlenecked"
            )
    cpus_total = nodes * cpus_per_task
    gpus_total = world_size

    memory_configured = choose("memory", profile_res.get("memory"))
    per_gpu_host_mem = float(planning.get("host_memory_gb_per_gpu", 32))
    min_host_mem = float(planning.get("min_host_memory_gb", 32))
    auto_host_mem = max(min_host_mem, per_gpu_host_mem * gpus_per_node)
    if memory_configured is None:
        memory_gb = auto_host_mem
        assumptions.append(
            f"host memory auto-set to {format_memory_spec(memory_gb)} "
            f"({per_gpu_host_mem:g} GB per GPU, minimum {min_host_mem:g} GB)"
        )
    else:
        try:
            memory_gb = parse_memory_gb(memory_configured)
        except ConfigError as exc:
            errors.append(f"resources.memory: {exc}")
            memory_gb = auto_host_mem
    memory_spec = format_memory_spec(memory_gb)

    # Physical partition / live cluster checks.
    partition_max_time_minutes: int | None = None
    if partition_info is None:
        warnings.append(
            f"partition {partition or '<unset>'!r} was not verified against live Slurm data"
        )
    else:
        availability = str(partition_info.get("availability", "up")).lower()
        if availability and availability != "up":
            errors.append(f"partition {partition!r} availability is {availability!r}, not 'up'")
        p_nodes = partition_info.get("nodes")
        if isinstance(p_nodes, int) and nodes > p_nodes:
            errors.append(
                f"requested {nodes} nodes but partition {partition!r} has {p_nodes} nodes"
            )
        p_gpus = partition_info.get("gpus_per_node")
        if isinstance(p_gpus, int) and p_gpus > 0 and gpus_per_node > p_gpus:
            errors.append(
                f"requested {gpus_per_node} GPUs/node but partition {partition!r} exposes {p_gpus}"
            )
        p_cpus = partition_info.get("cpus_per_node")
        if isinstance(p_cpus, int) and cpus_per_task > p_cpus:
            errors.append(
                f"requested cpus_per_task={cpus_per_task} but partition {partition!r} nodes have {p_cpus} CPUs"
            )
        p_mem = partition_info.get("memory_gb")
        if isinstance(p_mem, (int, float)) and memory_gb > float(p_mem):
            errors.append(
                f"requested host memory {memory_spec} exceeds partition node memory "
                f"{format_memory_spec(float(p_mem))}"
            )
        p_time = partition_info.get("time_limit_minutes")
        if isinstance(p_time, (int, float)) and p_time > 0:
            partition_max_time_minutes = int(p_time)

    effective_limits = _effective_limits(profile, limits)
    max_gpus = effective_limits.get("max_gpus")
    max_cpus = effective_limits.get("max_cpus")
    max_mem = effective_limits.get("max_memory_gb")
    max_limit_time = effective_limits.get("max_walltime_minutes")
    if isinstance(max_gpus, int) and gpus_total > max_gpus:
        errors.append(
            f"requested {gpus_total} GPUs but account/user limit is {max_gpus}; "
            "reduce GPUs or request a higher allocation"
        )
    if isinstance(max_cpus, int) and cpus_total > max_cpus:
        errors.append(
            f"requested {cpus_total} total CPUs ({nodes} nodes x {cpus_per_task}) but "
            f"account/user limit is {max_cpus}"
        )
    if isinstance(max_mem, (int, float)) and nodes * memory_gb > float(max_mem):
        errors.append(
            f"requested total host memory {format_memory_spec(nodes * memory_gb)} exceeds "
            f"account limit {format_memory_spec(float(max_mem))}"
        )

    spec: dict[str, Any] | None = None
    memory_info: dict[str, Any] | None = None
    memory_safety = float(planning.get("safety_factor", 1.15))
    usable_fraction = float(planning.get("usable_gpu_memory_fraction", 0.90))
    trainable_params: int | None = None
    model_params_b: float | None = None
    estimated_raw: float | None = None
    required_gpu_mem: float | None = None
    headroom: float | None = None
    try:
        spec = model_spec(config, assumptions)
        model_params_b = float(spec["params_b"])
        memory_info = estimate_gpu_memory_gb(config, spec, world_size, assumptions)
        trainable_params = int(memory_info["trainable_params"])
        estimated_raw = float(memory_info["raw_gb"])
        required_gpu_mem = estimated_raw * memory_safety
        if gpu_memory_gb is not None:
            usable = gpu_memory_gb * usable_fraction
            headroom = usable - required_gpu_mem
            if required_gpu_mem > usable:
                errors.append(
                    f"estimated GPU memory {required_gpu_mem:.1f} GB per GPU exceeds usable "
                    f"{usable:.1f} GB ({usable_fraction:.0%} of {gpu_memory_gb:g} GB). "
                    "Use QLoRA/4-bit, enable gradient checkpointing, reduce max_seq_length or "
                    "micro-batch size, or choose GPUs with more memory. Under data-parallel PEFT, "
                    "adding GPUs does not reduce per-GPU weight memory."
                )
            elif required_gpu_mem > usable * 0.85:
                warnings.append(
                    f"GPU memory plan is tight: estimated {required_gpu_mem:.1f} GB vs usable {usable:.1f} GB"
                )
    except ConfigError as exc:
        errors.append(str(exc))

    time_value = choose("time", profile_res.get("time"))
    estimated_walltime: int | None = None
    time_source = "unknown"
    time_limit_seconds = 0
    quant_bits_for_time = None
    if spec is not None:
        quant_bits_for_time = _quantization_bits(config)
        estimated_walltime, estimate_source = _estimate_walltime_minutes(
            config,
            gpu_type=gpu_type,
            quant_bits=quant_bits_for_time,
            world_size=world_size,
            planning=planning,
        )
    else:
        estimate_source = "not estimated (model size unknown)"
    if time_value is not None:
        try:
            time_limit_seconds = parse_slurm_time(time_value)
            time_limit_minutes = int(math.ceil(time_limit_seconds / 60))
            time_source = "configured"
            if time_limit_minutes <= 0:
                raise ConfigError("time resource must be > 0")
        except ConfigError as exc:
            errors.append(f"resources.time: {exc}")
            time_limit_minutes = 0
    else:
        if estimated_walltime is None:
            errors.append(
                "resources.time is not set and wall time could not be estimated "
                f"({estimate_source}). Set resources.time or the planning fields needed for an estimate."
            )
            time_limit_minutes = 0
        else:
            time_limit_minutes = estimated_walltime
            time_limit_seconds = time_limit_minutes * 60
            time_source = "estimated"

    if time_limit_minutes > 0:
        if partition_max_time_minutes is not None and time_limit_minutes > partition_max_time_minutes:
            errors.append(
                f"requested wall time {format_slurm_time(time_limit_seconds)} exceeds partition limit "
                f"{format_slurm_time(partition_max_time_minutes * 60)}"
            )
        if isinstance(max_limit_time, int) and time_limit_minutes > max_limit_time:
            errors.append(
                f"requested wall time {format_slurm_time(time_limit_seconds)} exceeds account/QoS "
                f"limit {format_slurm_time(max_limit_time * 60)}"
            )
        if (
            time_source == "configured"
            and estimated_walltime is not None
            and estimated_walltime > time_limit_minutes
        ):
            warnings.append(
                f"configured wall time {format_slurm_time(time_limit_seconds)} is shorter than "
                f"the estimate {format_slurm_time(estimated_walltime * 60)}; the job may be cut off"
            )

    launcher_value = config_dist.get("launcher")
    if launcher_value is None:
        launcher_value = profile_dist.get("launcher", "torchrun")
    if world_size == 1:
        effective_launcher = "python"
    else:
        effective_launcher = str(launcher_value).lower()
        if effective_launcher not in {"torchrun", "accelerate"}:
            errors.append(
                f"distributed.launcher={effective_launcher!r} is unsupported; use torchrun or accelerate"
            )
    backend = config_dist.get("backend") or profile_dist.get("backend") or "nccl"

    plan = ResourcePlan(
        feasible=not errors,
        experiment_name=str((config.get("experiment") or {}).get("name", "")),
        partition=partition or None,
        account=account,
        qos=qos,
        launcher=effective_launcher,
        backend=str(backend),
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        gpus_total=gpus_total,
        cpus_per_task=cpus_per_task,
        cpus_total=cpus_total,
        memory_gb=memory_gb,
        memory_spec=memory_spec,
        time_limit=format_slurm_time(time_limit_seconds) if time_limit_minutes > 0 else "",
        time_limit_minutes=time_limit_minutes,
        gpu_type=gpu_type,
        gpu_memory_gb=gpu_memory_gb,
        usable_gpu_memory_gb=(gpu_memory_gb * usable_fraction) if gpu_memory_gb else None,
        estimated_gpu_memory_gb=estimated_raw,
        required_gpu_memory_gb=required_gpu_mem,
        gpu_memory_headroom_gb=headroom,
        estimated_host_memory_gb=memory_gb,
        estimated_walltime_minutes=estimated_walltime,
        walltime_source=time_source,
        trainable_params=trainable_params,
        model_params_b=model_params_b,
        memory_breakdown_gb={
            key: round(float(value), 4)
            for key, value in (memory_info or {}).items()
            if key.endswith("_gb") and isinstance(value, (int, float))
        },
        memory_safety_factor=memory_safety,
        time_safety_factor=float(planning.get("time_safety_factor", 1.3)),
        errors=errors,
        warnings=warnings,
        assumptions=assumptions,
    )
    return plan


def format_plan_summary(plan: ResourcePlan | Mapping[str, Any]) -> str:
    data = plan.to_dict() if isinstance(plan, ResourcePlan) else dict(plan)
    lines = [
        f"experiment: {data.get('experiment_name') or '<unnamed>'}",
        f"partition: {data.get('partition')}  account: {data.get('account') or '<default>'}  qos: {data.get('qos') or '<default>'}",
        f"allocation: {data.get('nodes')} node(s) x {data.get('gpus_per_node')} GPU(s) = {data.get('gpus_total')} GPU(s), "
        f"{data.get('cpus_per_task')} CPUs/node, {data.get('memory_spec')} RAM/node, walltime {data.get('time_limit')}",
        f"launcher: {data.get('launcher')} ({data.get('backend')})",
    ]
    if data.get("gpu_type"):
        lines.append(
            f"GPU: {data.get('gpu_type')} {data.get('gpu_memory_gb')} GB; "
            f"estimated {data.get('required_gpu_memory_gb'):.1f} GB/GPU required"
            if data.get("required_gpu_memory_gb") is not None
            else f"GPU: {data.get('gpu_type')}"
        )
    if data.get("estimated_walltime_minutes") is not None:
        lines.append(
            f"walltime: {data.get('time_limit')} (source={data.get('walltime_source')}); "
            f"estimate={data.get('estimated_walltime_minutes')} min"
        )
    if data.get("trainable_params") is not None:
        lines.append(f"trainable parameters: {data.get('trainable_params'):,}")
    for warning in data.get("warnings") or []:
        lines.append(f"WARNING: {warning}")
    for error in data.get("errors") or []:
        lines.append(f"ERROR: {error}")
    lines.append(f"feasible: {data.get('feasible')}")
    return "\n".join(lines)


def _main() -> int:
    import argparse
    import json
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Plan resources for a PEFT experiment")
    parser.add_argument("--config", required=True, help="Experiment YAML config")
    parser.add_argument("--site-profile", default=None)
    parser.add_argument("--partition-json", default=None, help="Optional query_partitions.py JSON")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from cluster.common import ConfigError, print_json
    from slurm.config_loader import load_experiment_config

    try:
        config, profile, _profile_path, _config_path = load_experiment_config(
            args.config,
            site_profile_selector=args.site_profile,
        )
        partition_info = None
        if args.partition_json:
            query = json.loads(Path(args.partition_json).read_text(encoding="utf-8"))
            name = (config.get("resources") or {}).get("partition") or (
                profile.get("slurm") or {}
            ).get("partition")
            partition_info = next(
                (p for p in query.get("partitions", []) if p.get("name") == name), None
            )
        plan = plan_resources(config, profile, partition_info=partition_info)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print_json(plan.to_dict())
    else:
        print(format_plan_summary(plan))
    return 0 if plan.feasible else 1


if __name__ == "__main__":
    raise SystemExit(_main())
