import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT))

from cluster.common import ConfirmationRequired, dump_yaml
from slurm import submit_job as submit_mod
from slurm.cancel_job import cancel_experiment
from slurm.job_state import (
    add_attempt,
    load_state,
    new_state,
    save_state,
    set_state,
)
from slurm.monitor_job import refresh_state
from slurm.slurm_query import (
    canonical_state,
    parse_sbatch_job_id,
    query_job,
)
from tests.test_resource_planner import base_config, partition_info


def fake_runner(responses):
    """Build a runner keyed by the first two command tokens."""
    calls = []

    def runner(args, **kwargs):
        calls.append(list(args))
        key = " ".join(args[:2])
        for prefix, result in responses.items():
            if key == prefix or " ".join(args[:1]) == prefix:
                value = result(args) if callable(result) else result
                return {"args": list(args), "returncode": 0, "stdout": "", "stderr": "", "error": None, **value}
        return {"args": list(args), "returncode": 0, "stdout": "", "stderr": "", "error": None}

    runner.calls = calls
    return runner


class StateTests(unittest.TestCase):
    def test_state_roundtrip_and_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp_1"
            exp.mkdir()
            state = new_state(experiment_id="exp_1", experiment_dir=exp, name="test", plan={"nodes": 1})
            save_state(exp, state)
            loaded = load_state(exp)
            self.assertEqual(loaded["state"], "PREPARED")
            self.assertIsNone(loaded["job_id"])
            attempt = add_attempt(loaded, config_file="config.yaml", job_script="job.sbatch")
            self.assertEqual(attempt["attempt"], 1)
            set_state(loaded, "SUBMITTED", job_id="123")
            loaded["attempts"][-1]["job_id"] = "123"
            save_state(exp, loaded)
            loaded = load_state(exp)
            self.assertEqual(loaded["state"], "SUBMITTED")
            self.assertEqual(loaded["attempts"][0]["job_id"], "123")
            self.assertTrue(any(e["event"] == "state:SUBMITTED" for e in loaded["events"]))

    def test_resume_attempt_links_parent(self):
        state = {"attempts": [], "events": []}
        a1 = add_attempt(state, config_file="config.yaml", job_script="job.sbatch")
        a1["job_id"] = "100"
        a2 = add_attempt(
            state,
            parent_job_id="100",
            config_file="config.attempt_2.yaml",
            job_script="job.attempt_2.sbatch",
            checkpoint="/data/checkpoint-8",
        )
        self.assertEqual(a2["attempt"], 2)
        self.assertEqual(a2["parent_job_id"], "100")
        self.assertEqual(a2["checkpoint"], "/data/checkpoint-8")


class QueryTests(unittest.TestCase):
    def test_canonical_state_mapping(self):
        self.assertEqual(canonical_state("PENDING"), "PENDING")
        self.assertEqual(canonical_state("CONFIGURING"), "PENDING")
        self.assertEqual(canonical_state("RUNNING"), "RUNNING")
        self.assertEqual(canonical_state("COMPLETING"), "RUNNING")
        self.assertEqual(canonical_state("COMPLETED"), "COMPLETED")
        self.assertEqual(canonical_state("CANCELLED by 1"), "CANCELLED")
        self.assertEqual(canonical_state("TIMEOUT"), "TIMEOUT")
        self.assertEqual(canonical_state("OUT_OF_MEMORY"), "FAILED")
        self.assertEqual(canonical_state("NODE_FAIL"), "FAILED")

    def test_parse_sbatch_job_id(self):
        self.assertEqual(parse_sbatch_job_id("12345\n"), "12345")
        self.assertEqual(parse_sbatch_job_id("12345;cluster\n"), "12345")

    def test_query_job_prefers_squeue(self):
        runner = fake_runner(
            {
                "squeue -h": {"stdout": "RUNNING|00:01|00:30|gpu01|GPU1\n"},
                "sacct -n": {"stdout": ""},
            }
        )
        status = query_job("123", runner)
        self.assertEqual(status["state"], "RUNNING")
        self.assertEqual(status["source"], "squeue")

    def test_query_job_uses_sacct_after_completion(self):
        runner = fake_runner(
            {
                "squeue -h": {"stdout": ""},
                "sacct -n": {"stdout": "123|COMPLETED|0:0|00:10:00|2026-12-19T10:00:00|2026-12-19T10:10:00|gpu01|None\n123.batch|COMPLETED|0:0|00:09:59|...|...|gpu01|None\n"},
            }
        )
        status = query_job("123", runner)
        self.assertEqual(status["state"], "COMPLETED")
        self.assertEqual(status["exit_code"], 0)
        self.assertEqual(status["source"], "sacct")

    def test_query_job_scontrol_fallback(self):
        runner = fake_runner(
            {
                "squeue -h": {"stdout": ""},
                "sacct -n": {"stdout": ""},
                "scontrol show": {"stdout": "JobId=123 JobState=RUNNING Partition=gpu NodeList=gpu01 Reason=None\n"},
            }
        )
        status = query_job("123", runner)
        self.assertEqual(status["state"], "RUNNING")
        self.assertEqual(status["source"], "scontrol")

    def test_refresh_state_updates_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp"
            exp.mkdir()
            state = new_state(experiment_id="exp", experiment_dir=exp, name="x", plan={})
            set_state(state, "SUBMITTED", job_id="42")
            from slurm.job_state import add_attempt as add

            add(state, config_file="config.yaml", job_script="job.sbatch")
            state["attempts"][-1]["job_id"] = "42"
            save_state(exp, state)
            running = {"state": "RUNNING", "state_raw": "RUNNING", "exit_code": None, "elapsed": "00:01",
                       "node_or_reason": "gpu01", "partition": "GPU1", "source": "squeue"}
            refresh_state(state, exp, query_fn=lambda job, runner: running)
            self.assertEqual(state["state"], "RUNNING")
            self.assertEqual(load_state(exp)["state"], "RUNNING")
            done = {"state": "COMPLETED", "state_raw": "COMPLETED", "exit_code": 0, "elapsed": "00:10",
                    "node_or_reason": "None", "partition": "GPU1", "source": "sacct"}
            refresh_state(state, exp, query_fn=lambda job, runner: done)
            self.assertEqual(state["state"], "COMPLETED")
            self.assertEqual(state["exit_code"], 0)
            self.assertEqual(load_state(exp)["state"], "COMPLETED")

    def test_monitor_nonzero_exit_becomes_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp"
            exp.mkdir()
            state = new_state(experiment_id="exp", experiment_dir=exp, name="x", plan={})
            set_state(state, "RUNNING", job_id="42")
            save_state(exp, state)
            done = {"state": "COMPLETED", "state_raw": "COMPLETED", "exit_code": 1, "elapsed": "00:10",
                    "node_or_reason": "None", "partition": "GPU1", "source": "sacct"}
            result = refresh_state(state, exp, query_fn=lambda job, runner: done)
            self.assertEqual(result["state"], "FAILED")
            self.assertEqual(state["state"], "FAILED")


class SubmitAndCancelTests(unittest.TestCase):
    def make_args(self, tmp, **overrides):
        cfg = base_config()
        cfg["dataset"]["train_file"] = str(Path(tmp) / "train.jsonl")
        cfg["dataset"]["validation_file"] = str(Path(tmp) / "val.jsonl")
        Path(cfg["dataset"]["train_file"]).write_text('{"text": "hello world"}\n')
        Path(cfg["dataset"]["validation_file"]).write_text('{"text": "val text"}\n')
        cfg["resources"].update({"partition": "gpu", "account": "acct", "qos": "normal", "gpu_type": "RTX 3090", "gpu_memory_gb": 24})
        cfg_path = Path(tmp) / "config.yaml"
        cfg_path.write_text(dump_yaml(cfg))
        partition_json = Path(tmp) / "partitions.json"
        query = {
            "partitions": [partition_info(nodes=8, gpus_per_node=8)],
            "limits": {"max_gpus": 4, "max_cpus": 50},
        }
        partition_json.write_text(json.dumps(query))
        defaults = {
            "config": str(cfg_path),
            "resources": None,
            "training": None,
            "site_profile": None,
            "experiment_dir": str(Path(tmp) / "exp_new"),
            "partition": None,
            "account": None,
            "qos": None,
            "nodes": None,
            "gpus_per_node": None,
            "cpus_per_task": None,
            "memory": None,
            "time": None,
            "gpu_type": None,
            "gpu_memory_gb": None,
            "launcher": None,
            "name": None,
            "partition_json": str(partition_json),
            "dry_run": False,
            "yes": False,
            "resume_from": None,
            "resume": False,
            "resume_checkpoint": None,
            "restart": False,
            "json": True,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_dry_run_prepares_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.make_args(tmp, dry_run=True)
            rc = submit_mod.execute_submission(args, runner=lambda *a, **k: {"returncode": 0, "stdout": "", "stderr": "", "error": None})
            self.assertEqual(rc, 0)
            exp = Path(args.experiment_dir)
            self.assertTrue((exp / "config.yaml").is_file())
            self.assertTrue((exp / "job.sbatch").is_file())
            self.assertTrue((exp / "cluster_profile.yaml").is_file())
            state = load_state(exp)
            self.assertEqual(state["state"], "PREPARED")
            self.assertIsNone(state["job_id"])
            self.assertTrue((exp / "logs").is_dir())
            self.assertTrue((exp / "checkpoints").is_dir())

    def test_submit_requires_confirmation_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.make_args(tmp)
            calls = []

            def runner(cmd, **kwargs):
                calls.append(cmd)
                if cmd[:2] == ["sbatch", "--test-only"]:
                    return {"returncode": 0, "stdout": "", "stderr": "", "error": None}
                if cmd[0] == "bash":
                    return {"returncode": 0, "stdout": "", "stderr": "", "error": None}
                return {"returncode": 0, "stdout": "", "stderr": "", "error": None}

            with mock.patch.object(submit_mod, "detect_cluster", return_value={"slurm_available": True, "node_role": "login"}):
                with mock.patch.object(submit_mod, "query_cluster", return_value={
                    "partitions": [partition_info(nodes=8, gpus_per_node=8)],
                    "limits": {"max_gpus": 4, "max_cpus": 50},
                }):
                    with mock.patch("sys.stdin.isatty", return_value=False):
                        rc = submit_mod.execute_submission(args, runner=runner)
            self.assertEqual(rc, 1)
            self.assertFalse(any(cmd[0] == "sbatch" and "--test-only" not in cmd for cmd in calls))
            state = load_state(Path(args.experiment_dir))
            self.assertEqual(state["state"], "PREPARED")

    def test_confirmed_submit_records_job_and_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.make_args(tmp, yes=True)
            def runner(cmd, **kwargs):
                if cmd[:2] == ["sbatch", "--test-only"]:
                    return {"returncode": 0, "stdout": "", "stderr": "", "error": None}
                if cmd[:2] == ["sbatch", "--parsable"]:
                    return {"returncode": 0, "stdout": "402956\n", "stderr": "", "error": None}
                return {"returncode": 0, "stdout": "", "stderr": "", "error": None}
            with mock.patch.object(submit_mod, "detect_cluster", return_value={"slurm_available": True, "node_role": "login"}):
                with mock.patch.object(submit_mod, "query_cluster", return_value={
                    "partitions": [partition_info(nodes=8, gpus_per_node=8)],
                    "limits": {"max_gpus": 4, "max_cpus": 50},
                }):
                    rc = submit_mod.execute_submission(args, runner=runner)
            self.assertEqual(rc, 0)
            state = load_state(Path(args.experiment_dir))
            self.assertEqual(state["state"], "SUBMITTED")
            self.assertEqual(state["job_id"], "402956")
            self.assertEqual(len(state["attempts"]), 1)
            self.assertEqual(state["attempts"][0]["job_id"], "402956")
            self.assertTrue(state["attempts"][0]["stdout"].endswith("unit-test-402956.out"))

    def test_cancel_requires_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp"
            exp.mkdir()
            state = new_state(experiment_id="exp", experiment_dir=exp, name="x", plan={})
            set_state(state, "RUNNING", job_id="55")
            add_attempt(state, config_file="config.yaml", job_script="job.sbatch")
            state["attempts"][-1]["job_id"] = "55"
            save_state(exp, state)
            calls = []
            def runner(cmd, **kwargs):
                calls.append(cmd)
                if cmd[:2] == ["squeue", "-h"]:
                    return {"returncode": 0, "stdout": "RUNNING|00:01|00:30|gpu01|GPU1\n", "stderr": "", "error": None}
                if cmd[:2] == ["sacct", "-n"]:
                    return {"returncode": 0, "stdout": "", "stderr": "", "error": None}
                return {"returncode": 0, "stdout": "", "stderr": "", "error": None}
            with mock.patch("sys.stdin.isatty", return_value=False):
                with self.assertRaises(ConfirmationRequired):
                    cancel_experiment(exp, assume_yes=False, runner=runner)
            self.assertFalse(any(cmd[0] == "scancel" for cmd in calls))
            outcome = cancel_experiment(exp, assume_yes=True, runner=runner)
            self.assertTrue(outcome["cancel_requested"])
            self.assertTrue(any(cmd[0] == "scancel" for cmd in calls))


if __name__ == "__main__":
    unittest.main()
