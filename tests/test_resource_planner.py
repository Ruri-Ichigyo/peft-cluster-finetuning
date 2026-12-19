import copy
import sys
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT))

from cluster.common import ConfigError, parse_memory_gb, parse_slurm_time
from cluster.resource_planner import (
    estimate_trainable_params,
    infer_gpu_memory_gb,
    plan_resources,
)
from cluster.site_profile import normalize_site_profile


def base_config(**overrides):
    config = {
        "experiment": {"name": "unit-test"},
        "model": {
            "name_or_path": "Qwen/Qwen3-1.7B",
            "parameters_b": 1.7,
            "torch_dtype": "bfloat16",
        },
        "peft": {"method": "lora", "r": 16, "lora_alpha": 32, "target_modules": "all-linear"},
        "dataset": {"train_file": "/tmp/train.jsonl"},
        "training": {
            "max_seq_length": 1024,
            "per_device_train_batch_size": 1,
            "gradient_checkpointing": True,
            "optim": "adamw_torch",
        },
        "resources": {
            "partition": "gpu",
            "account": "acct",
            "qos": "normal",
            "nodes": 1,
            "gpus_per_node": 1,
            "gpu_type": "RTX 3090",
            "gpu_memory_gb": 24,
            "cpus_per_task": 8,
            "memory": "32G",
            "time": "00:30:00",
        },
        "planning": {
            "safety_factor": 1.15,
            "usable_gpu_memory_fraction": 0.9,
            "host_memory_gb_per_gpu": 32,
            "workspace_gb": 1.5,
        },
        "distributed": {},
    }
    merged = copy.deepcopy(config)
    for key, value in overrides.items():
        merged[key] = copy.deepcopy(value)
    return merged


def partition_info(**overrides):
    info = {
        "name": "gpu",
        "availability": "up",
        "nodes": 4,
        "gpus_per_node": 4,
        "cpus_per_node": 64,
        "memory_gb": 1007.0,
        "time_limit_minutes": None,
    }
    info.update(overrides)
    return info


class SlurmParsingTests(unittest.TestCase):
    def test_parse_slurm_time_forms(self):
        self.assertEqual(parse_slurm_time("30"), 30 * 60)
        self.assertEqual(parse_slurm_time("01:30:00"), 5400)
        self.assertEqual(parse_slurm_time("1-02:00:00"), 93600)
        with self.assertRaises(ConfigError):
            parse_slurm_time("1:70:00")
        with self.assertRaises(ConfigError):
            parse_slurm_time("infinite")

    def test_parse_memory(self):
        self.assertEqual(parse_memory_gb("32G"), 32)
        self.assertEqual(parse_memory_gb("1024M"), 1)
        self.assertEqual(parse_memory_gb("1T"), 1024)
        self.assertEqual(parse_memory_gb(64), 64)
        with self.assertRaises(ConfigError):
            parse_memory_gb("lots")

    def test_gpu_memory_inference(self):
        self.assertEqual(infer_gpu_memory_gb("NVIDIA A100-SXM4-80GB"), 80)
        self.assertEqual(infer_gpu_memory_gb("RTX 4090"), 24)
        self.assertEqual(infer_gpu_memory_gb("H100"), 80)
        self.assertIsNone(infer_gpu_memory_gb("MysteryGPU"))


class PlannerTests(unittest.TestCase):
    def test_feasible_single_gpu_lora(self):
        plan = plan_resources(base_config(), normalize_site_profile({}), partition_info=partition_info())
        self.assertTrue(plan.feasible, plan.errors)
        self.assertEqual(plan.nodes, 1)
        self.assertEqual(plan.gpus_total, 1)
        self.assertEqual(plan.launcher, "python")
        self.assertEqual(plan.memory_spec, "32G")
        self.assertIsNotNone(plan.required_gpu_memory_gb)
        self.assertGreater(plan.gpu_memory_headroom_gb, 0)
        self.assertIsNotNone(plan.trainable_params)
        self.assertEqual(plan.errors, [])

    def test_qlora_requires_less_gpu_memory_than_bf16_lora(self):
        lora_cfg = base_config(
            model={
                "name_or_path": "Qwen/Qwen3-8B",
                "parameters_b": 8.0,
                "torch_dtype": "bfloat16",
            }
        )
        qlora_cfg = copy.deepcopy(lora_cfg)
        qlora_cfg["peft"]["method"] = "qlora"
        qlora_cfg["quantization"] = {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_use_double_quant": True,
        }
        lora_plan = plan_resources(lora_cfg, normalize_site_profile({}), partition_info=partition_info())
        qlora_plan = plan_resources(qlora_cfg, normalize_site_profile({}), partition_info=partition_info())
        self.assertFalse(lora_plan.feasible)
        self.assertTrue(any("exceeds usable" in error for error in lora_plan.errors))
        self.assertTrue(qlora_plan.feasible, qlora_plan.errors)
        self.assertLess(qlora_plan.estimated_gpu_memory_gb, lora_plan.estimated_gpu_memory_gb)

    def test_missing_partition_is_error_not_assumption(self):
        cfg = base_config()
        cfg["resources"]["partition"] = None
        plan = plan_resources(cfg, normalize_site_profile({}), partition_info=None)
        self.assertFalse(plan.feasible)
        self.assertTrue(any("partition" in error for error in plan.errors))
        self.assertTrue(any("not verified" in warning for warning in plan.warnings))

    def test_account_gpu_limit_enforced(self):
        cfg = base_config()
        cfg["resources"]["gpus_per_node"] = 2
        plan = plan_resources(
            cfg,
            normalize_site_profile({}),
            partition_info=partition_info(),
            limits={"max_gpus": 1},
        )
        self.assertFalse(plan.feasible)
        self.assertTrue(any("account/user limit is 1" in error for error in plan.errors))

    def test_account_cpu_limit_across_nodes(self):
        cfg = base_config()
        cfg["resources"].update({"nodes": 2, "gpus_per_node": 2, "cpus_per_task": 16})
        plan = plan_resources(
            cfg,
            normalize_site_profile({}),
            partition_info=partition_info(nodes=8, gpus_per_node=8),
            limits={"max_cpus": 30},
        )
        self.assertFalse(plan.feasible)
        self.assertTrue(any("total CPUs" in error for error in plan.errors))

    def test_partition_gpu_count_and_time_limit(self):
        cfg = base_config()
        cfg["resources"].update({"gpus_per_node": 8, "time": "48:00:00"})
        plan = plan_resources(
            cfg,
            normalize_site_profile({}),
            partition_info=partition_info(gpus_per_node=4, time_limit_minutes=1440),
        )
        self.assertFalse(plan.feasible)
        joined = " ".join(plan.errors)
        self.assertIn("exposes 4", joined)
        self.assertIn("exceeds partition limit", joined)

    def test_time_estimation_when_time_missing(self):
        cfg = base_config()
        cfg["resources"]["time"] = None
        cfg["planning"].update(
            {
                "train_samples": 1000,
                "avg_tokens_per_sample": 500,
                "throughput_tokens_per_sec_per_gpu": 100,
                "time_safety_factor": 1.2,
                "launch_overhead_minutes": 5,
                "walltime_rounding_minutes": 15,
                "min_walltime_minutes": 15,
            }
        )
        cfg["training"]["num_train_epochs"] = 1
        plan = plan_resources(cfg, normalize_site_profile({}), partition_info=partition_info())
        self.assertTrue(plan.feasible, plan.errors)
        self.assertEqual(plan.walltime_source, "estimated")
        self.assertGreater(plan.time_limit_minutes, 15)
        self.assertTrue(plan.time_limit.endswith(":00"))

    def test_configured_short_walltime_warns(self):
        cfg = base_config()
        cfg["resources"]["time"] = "00:15:00"
        cfg["planning"].update(
            {
                "train_tokens": 10_000_000,
                "throughput_tokens_per_sec_per_gpu": 10,
                "time_safety_factor": 1.0,
                "launch_overhead_minutes": 0,
            }
        )
        plan = plan_resources(cfg, normalize_site_profile({}), partition_info=partition_info())
        self.assertTrue(plan.feasible, plan.errors)
        self.assertTrue(any("shorter than" in warning for warning in plan.warnings))

    def test_multi_node_uses_torchrun_and_cpu_count(self):
        cfg = base_config()
        cfg["resources"].update(
            {
                "nodes": 2,
                "gpus_per_node": 2,
                "cpus_per_task": 16,
                "partition": "gpu",
                "account": "acct",
                "qos": "normal",
                "time": "01:00:00",
            }
        )
        plan = plan_resources(
            cfg,
            normalize_site_profile({"distributed": {"launcher": "torchrun"}}),
            partition_info=partition_info(nodes=4, gpus_per_node=4),
        )
        self.assertTrue(plan.feasible, plan.errors)
        self.assertEqual(plan.gpus_total, 4)
        self.assertEqual(plan.cpus_total, 32)
        self.assertEqual(plan.launcher, "torchrun")

    def test_profile_defaults_and_validation(self):
        profile = normalize_site_profile(
            {
                "slurm": {"partition": "gpu", "account": "acct", "qos": "normal"},
                "resources": {
                    "cpus_per_task": 8,
                    "memory": "64G",
                    "time": "01:00:00",
                    "gpu_type": "RTX 3090",
                    "gpu_memory_gb": 24,
                },
                "limits": {"max_gpus": 4, "max_cpus": 50},
            }
        )
        cfg = base_config()
        cfg["resources"] = {"nodes": 1, "gpus_per_node": 1}
        plan = plan_resources(
            cfg,
            profile,
            partition_info=partition_info(),
            limits=profile["limits"],
        )
        self.assertTrue(plan.feasible, plan.errors)
        self.assertEqual(plan.cpus_per_task, 8)
        self.assertEqual(plan.memory_spec, "64G")
        self.assertEqual(plan.time_limit, "01:00:00")

    def test_ia3_and_adalora_parameter_estimates(self):
        cfg = base_config()
        cfg["peft"] = {"method": "ia3", "target_modules": ["q_proj", "v_proj"], "feedforward_modules": ["down_proj"]}
        plan = plan_resources(cfg, normalize_site_profile({}), partition_info=partition_info())
        self.assertTrue(plan.feasible, plan.errors)
        self.assertGreater(plan.trainable_params, 0)
        cfg["peft"] = {"method": "adalora", "init_r": 32, "target_r": 8, "target_modules": "all-linear"}
        params = estimate_trainable_params(cfg, {"hidden_size": 2048, "num_hidden_layers": 28, "params_b": 1.7})
        self.assertGreater(params, 0)


if __name__ == "__main__":
    unittest.main()
