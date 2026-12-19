#!/bin/bash
@@SBATCH_HEADER@@

set -euo pipefail
cd @@EXPERIMENT_DIR@@

echo "[peft-cluster] job=${SLURM_JOB_ID:-none} nodes=${SLURM_JOB_NODELIST:-none} host=$(hostname) started=$(date -Is)"

@@ENV_SETUP@@

@@GPU_CHECK@@

@@ENV_EXPORTS@@

@@LAUNCH_COMMAND@@

@@EVAL_COMMAND@@

echo "[peft-cluster] finished=$(date -Is)"
