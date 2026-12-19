import copy
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT))

from cluster.common import ConfigError
from cluster.site_profile import load_site_profile, validate_site_profile
from slurm.config_loader import (
    apply_cli_overrides,
    load_experiment_config,
    runtime_path_warnings,
    validate_config,
)
from tests.test_resource_planner import base_config


class SiteProfileTests(unittest.TestCase):
    def test_all_shipped_profiles_validate(self):
        for name in ("default", "furong", "cluster_a", "cluster_b"):
            profile, path = load_site_profile(name)
            self.assertEqual(path.name, f"{name}.yaml")
            validate_site_profile(profile, str(path))
        default, _ = load_site_profile("default")
        self.assertIsNone(default["slurm"]["partition"])
        furong, _ = load_site_profile("furong")
        self.assertEqual(furong["slurm"]["partition"], "GPU1")
        self.assertTrue(Path(furong["storage"]["work_dir"]).is_absolute())
        self.assertTrue(Path(furong["environment"]["venv_path"]).is_absolute())

    def test_invalid_profile_rejected(self):
        with self.assertRaises(ConfigError):
            validate_site_profile(
                {"slurm": {"gpu_request": "magic"}}, source="bad"
            )
        with self.assertRaises(ConfigError):
            validate_site_profile(
                {"environment": {"setup_method": "venv", "venv_path": None}}, source="bad"
            )
        with self.assertRaises(ConfigError):
            validate_site_profile(
                {"distributed": {"master_port": 70000}}, source="bad"
            )


class ConfigLoadingTests(unittest.TestCase):
    def test_shipped_modular_config_merges_siblings(self):
        cfg, profile, profile_path, main_path = load_experiment_config(
            SKILL_ROOT / "configs" / "peft.yaml"
        )
        self.assertEqual(main_path.name, "peft.yaml")
        self.assertEqual(profile_path.name, "default.yaml")
        self.assertEqual(cfg["peft"]["method"], "lora")
        self.assertIn("training", cfg)
        self.assertEqual(cfg["training"]["save_strategy"], "steps")
        self.assertIn("resources", cfg)
        self.assertIsNone(cfg["resources"]["partition"])
        self.assertTrue(Path(cfg["dataset"]["train_file"]).is_absolute())
        self.assertTrue(Path(cfg["model"]["name_or_path"]).is_absolute())

    def test_example_configs_load_and_resolve_data(self):
        for name in ("lora_single_gpu", "qlora_single_node", "lora_multi_node"):
            cfg, profile, _, _ = load_experiment_config(
                SKILL_ROOT / "examples" / name / "config.yaml"
            )
            self.assertEqual(profile["cluster"]["name"], "furong")
            train_file = Path(cfg["dataset"]["train_file"])
            self.assertTrue(train_file.is_file(), train_file)
            self.assertEqual(train_file.parent.name, "data")
            self.assertTrue(Path(cfg["dataset"]["validation_file"]).is_file())
            if name == "qlora_single_node":
                self.assertEqual(cfg["peft"]["method"], "qlora")
                self.assertTrue(cfg["quantization"]["load_in_4bit"])

    def test_validation_rejects_bad_values(self):
        cfg = base_config()
        validate_config(cfg)
        bad_cases = [
            ("peft", {"method": "unknown"}),
            ("peft", {"method": "lora", "r": 0}),
            ("peft", {"method": "adalora", "init_r": 8, "target_r": 16}),
            ("quantization", {"load_in_4bit": True, "load_in_8bit": True}),
            ("dataset", {"train_file": "/tmp/t.jsonl", "format": "parquet"}),
            ("training", {"bf16": True, "fp16": True}),
            ("training", {"warmup_ratio": 1.0}),
            ("training", {"max_steps": -2}),
            ("model", {"torch_dtype": "int4"}),
        ]
        for section, update in bad_cases:
            broken = copy.deepcopy(cfg)
            broken.setdefault(section, {}).update(update)
            with self.assertRaises(ConfigError, msg=f"{section}={update}"):
                validate_config(broken)

    def test_cli_overrides_apply_and_validate(self):
        import argparse

        cfg = base_config()
        args = argparse.Namespace(
            partition="newpart",
            account="acct2",
            qos="high",
            nodes=2,
            gpus_per_node=2,
            cpus_per_task=16,
            memory="64G",
            time="02:00:00",
            gpu_type="A100-80GB",
            gpu_memory_gb=80.0,
            name="override-name",
            experiment_dir="/tmp/exp-override",
            max_steps=42,
        )
        apply_cli_overrides(cfg, args)
        validate_config(cfg)
        self.assertEqual(cfg["resources"]["partition"], "newpart")
        self.assertEqual(cfg["resources"]["nodes"], 2)
        self.assertEqual(cfg["training"]["max_steps"], 42)
        self.assertEqual(cfg["experiment"]["name"], "override-name")
        self.assertEqual(cfg["experiment"]["dir"], "/tmp/exp-override")

    def test_runtime_file_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train = tmp_path / "train.jsonl"
            train.write_text('{"text": "ok"}\n')
            cfg = base_config()
            cfg["dataset"]["train_file"] = str(train)
            cfg["dataset"]["validation_file"] = str(tmp_path / "missing.jsonl")
            profile = {"storage": {"work_dir": str(tmp_path)}}
            warnings = runtime_path_warnings(cfg, profile, check_files=True)
            self.assertTrue(any("validation file not found" in w for w in warnings))
            cfg["dataset"]["train_file"] = str(tmp_path / "missing-train.jsonl")
            with self.assertRaises(ConfigError):
                runtime_path_warnings(cfg, profile, check_files=True)
            warnings = runtime_path_warnings(cfg, profile, check_files=False)
            self.assertTrue(any("training file not currently visible" in w for w in warnings))


if __name__ == "__main__":
    unittest.main()
