import copy
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT))

from cluster.common import ConfigError, run_command
from cluster.resource_planner import plan_resources
from cluster.site_profile import normalize_site_profile
from slurm.generate_sbatch import (
    render_sbatch,
    sanitize_job_name,
    select_template,
    write_sbatch,
)
from tests.test_resource_planner import base_config, partition_info


def make_plan(**resource_overrides):
    cfg = base_config()
    cfg["resources"].update(resource_overrides)
    profile = normalize_site_profile({})
    plan = plan_resources(cfg, profile, partition_info=partition_info(nodes=8, gpus_per_node=8))
    if not plan.feasible:
        raise AssertionError(plan.errors)
    return plan.to_dict()


class SbatchGeneratorTests(unittest.TestCase):
    def test_single_gpu_script(self):
        plan = make_plan(nodes=1, gpus_per_node=1)
        profile = normalize_site_profile(
            {
                "environment": {
                    "setup_method": "venv",
                    "venv_path": "/opt/venvs/peft",
                    "python": "python",
                },
                "slurm": {"gpu_request": "gres"},
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp_test"
            exp.mkdir()
            text = render_sbatch(
                plan,
                experiment_dir=exp,
                profile=profile,
                evaluation={"run_after_training": True},
            )
            self.assertNotIn("@@", text)
            self.assertIn("#SBATCH --job-name=unit-test", text)
            self.assertIn("#SBATCH --partition=gpu", text)
            self.assertIn("#SBATCH --account=acct", text)
            self.assertIn("#SBATCH --qos=normal", text)
            self.assertIn("#SBATCH --nodes=1", text)
            self.assertIn("#SBATCH --ntasks-per-node=1", text)
            self.assertIn("#SBATCH --gres=gpu:1", text)
            self.assertIn("#SBATCH --cpus-per-task=8", text)
            self.assertIn("#SBATCH --mem=32G", text)
            self.assertIn("#SBATCH --time=00:30:00", text)
            self.assertIn(f"#SBATCH --output={exp}/logs/%x-%j.out", text)
            self.assertIn("source /opt/venvs/peft/bin/activate", text)
            self.assertIn("export OMP_NUM_THREADS=8", text)
            self.assertIn("export TOKENIZERS_PARALLELISM=false", text)
            self.assertIn("python -u scripts/train.py --config config.yaml", text)
            self.assertIn("scripts/evaluate.py --config config.yaml --adapter adapter", text)
            path = exp / "job.sbatch"
            write_sbatch(path, text)
            result = run_command(["bash", "-n", str(path)])
            self.assertEqual(result["returncode"], 0, result["stderr"])

    def test_single_node_multi_gpu_script(self):
        plan = make_plan(nodes=1, gpus_per_node=2, cpus_per_task=16, memory="64G")
        profile = normalize_site_profile({"environment": {"setup_method": "none"}})
        text = render_sbatch(plan, experiment_dir="/tmp/exp", profile=profile)
        self.assertIn("#SBATCH --gres=gpu:2", text)
        self.assertIn("srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --kill-on-bad-exit=1", text)
        self.assertIn("python -m torch.distributed.run --standalone --nproc_per_node=2", text)
        self.assertIn("scripts/train.py --config config.yaml", text)
        self.assertNotIn("MASTER_ADDR", text)
        self.assertEqual(plan["launcher"], "torchrun")

    def test_accelerate_single_node_script(self):
        plan = make_plan(nodes=1, gpus_per_node=2)
        plan["launcher"] = "accelerate"
        profile = normalize_site_profile({})
        text = render_sbatch(plan, experiment_dir="/tmp/exp", profile=profile)
        self.assertIn("accelerate launch", text)
        self.assertIn("--multi_gpu", text)
        self.assertIn("--num_processes=2", text)
        self.assertNotIn("torchrun", text)

    def test_multi_node_script_has_rendezvous_and_remote_rank_eval(self):
        plan = make_plan(nodes=2, gpus_per_node=2, cpus_per_task=16, memory="64G")
        profile = normalize_site_profile(
            {
                "distributed": {
                    "nccl": {"debug": "INFO", "socket_ifname": "eth0", "ib_disable": True}
                },
                "slurm": {"gpu_request": "gpus_per_node"},
            }
        )
        with self.assertRaises(ConfigError):
            render_sbatch(plan, experiment_dir="/tmp/exp multi", profile=profile)
        text = render_sbatch(plan, experiment_dir="/tmp/exp", profile=profile)
        self.assertIn("#SBATCH --gpus-per-node=2", text)
        self.assertNotIn("#SBATCH --gres", text)
        self.assertIn("mapfile -t HOSTS < <(scontrol show hostnames", text)
        self.assertIn('export MASTER_ADDR="${MASTER_ADDR:-${HOSTS[0]}}"', text)
        self.assertIn('export MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"', text)
        self.assertIn('export NNODES="${SLURM_NNODES', text)
        self.assertIn('srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1', text)
        self.assertIn("bash -c", text)
        self.assertIn("python -m torch.distributed.run --nnodes=\"$NNODES\"", text)
        self.assertIn("--node_rank=\"${SLURM_NODEID:-${SLURM_PROCID}}\"", text)
        self.assertIn("--master_addr=\"$MASTER_ADDR\"", text)
        self.assertIn("--master_port=\"$MASTER_PORT\"", text)
        self.assertNotIn("export NODE_RANK", text)
        self.assertIn("export NCCL_DEBUG=INFO", text)
        self.assertIn("export NCCL_SOCKET_IFNAME=eth0", text)
        self.assertIn("export NCCL_IB_DISABLE=1", text)
        self.assertIn("export OMP_NUM_THREADS=8", text)

    def test_multi_node_accelerate_script(self):
        plan = make_plan(nodes=2, gpus_per_node=2)
        plan["launcher"] = "accelerate"
        profile = normalize_site_profile({})
        text = render_sbatch(plan, experiment_dir="/tmp/exp", profile=profile)
        self.assertIn("accelerate launch --multi_gpu --num_machines=\"$NNODES\"", text)
        self.assertIn("--machine_rank=\"${SLURM_NODEID:-${SLURM_PROCID}}\"", text)
        self.assertIn("--main_process_ip=\"$MASTER_ADDR\"", text)
        self.assertIn("--main_process_port=\"$MASTER_PORT\"", text)
        self.assertIn("--num_processes=\"$((NNODES * GPUS_PER_NODE))\"", text)
        self.assertNotIn("torchrun", text)

    def test_conda_and_modules_setup(self):
        plan = make_plan()
        profile = normalize_site_profile(
            {
                "environment": {
                    "setup_method": "conda",
                    "conda_sh": "/opt/conda/etc/profile.d/conda.sh",
                    "conda_env": "peft",
                    "modules": ["cuda/12.4", "python/3.11"],
                },
                "slurm": {"module_purge": True},
            }
        )
        text = render_sbatch(plan, experiment_dir="/tmp/exp", profile=profile)
        self.assertIn("module purge", text)
        self.assertIn("module load cuda/12.4 python/3.11", text)
        self.assertIn("source /opt/conda/etc/profile.d/conda.sh", text)
        self.assertIn("conda activate peft", text)

    def test_gres_type_and_quoted_paths(self):
        plan = make_plan()
        profile = normalize_site_profile(
            {
                "slurm": {
                    "gpu_request": "gres",
                    "gres_include_gpu_type": True,
                    "gres_gpu_type": "a100",
                },
                "environment": {"python": "/opt/my env/python"},
            }
        )
        text = render_sbatch(plan, experiment_dir="/tmp/exp", profile=profile)
        self.assertIn("#SBATCH --gres=gpu:a100:1", text)
        self.assertIn("'/opt/my env/python' -u scripts/train.py", text)

    def test_rejects_invalid_inputs(self):
        plan = make_plan()
        bad = copy.deepcopy(plan)
        bad["partition"] = "gpu; rm -rf /"
        with self.assertRaises(ConfigError):
            render_sbatch(bad, experiment_dir="/tmp/exp", profile=normalize_site_profile({}))
        infeasible = copy.deepcopy(plan)
        infeasible["feasible"] = False
        infeasible["errors"] = ["gpu memory"]
        with self.assertRaises(ConfigError):
            render_sbatch(infeasible, experiment_dir="/tmp/exp", profile=normalize_site_profile({}))
        with self.assertRaises(ConfigError):
            render_sbatch(plan, experiment_dir="/tmp/bad dir", profile=normalize_site_profile({}))

    def test_template_selection_and_job_name_sanitization(self):
        self.assertEqual(select_template(1, 1).name, "single_gpu.sbatch")
        self.assertEqual(select_template(1, 4).name, "single_node_multi_gpu.sbatch")
        self.assertEqual(select_template(2, 4).name, "multi_node_multi_gpu.sbatch")
        self.assertEqual(sanitize_job_name("my exp / ../x"), "my-exp-..-x")
        self.assertEqual(sanitize_job_name(""), "peft-job")


if __name__ == "__main__":
    unittest.main()
