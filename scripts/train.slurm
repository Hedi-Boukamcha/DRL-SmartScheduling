#!/bin/bash
# =============================================================================
# SLURM script — PPO training on the Digital Research Alliance of Canada
# (ex-Compute Canada). Submit from the repo root with:
#
#     sbatch scripts/train.slurm
#
# Edit the EDIT-ME sections below before the first submission.
# =============================================================================

# ----- SLURM directives ------------------------------------------------------
#SBATCH --job-name=rms_mnt_train
#SBATCH --account=def-CHANGEME              # EDIT-ME: your sponsor account
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                   # CPU cores for env runners + driver
#SBATCH --mem=32G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1   # smallest H100 MIG slice (10 GB); plenty for this MLP
# Alternatives if you want more horsepower (queue is longer):
#   --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1      # 2/7 of an H100, 20 GB
#   --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1      # 3/7 of an H100, 40 GB
#   --gres=gpu:h100:1                                # full H100, 80 GB (overkill)
#SBATCH --time=24:00:00                     # bump to 72:00:00 for full 5000 epochs
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=CHANGEME@example.com    # EDIT-ME

set -euo pipefail

# ----- Paths -----------------------------------------------------------------
REPO_DIR="$SLURM_SUBMIT_DIR"
VENV_DIR="$REPO_DIR/myenv"                  # EDIT-ME if your venv lives elsewhere
mkdir -p "$REPO_DIR/logs"
mkdir -p "$REPO_DIR/checkpoints"

cd "$REPO_DIR"

# ----- Modules ---------------------------------------------------------------
module --force purge
module load StdEnv/2023
module load python/3.10
module load cuda/12.2
module load gcc/12.3

# ----- Virtualenv -----------------------------------------------------------
# Preferred: a pre-built venv at $VENV_DIR (created once, reused across jobs).
# If your filesystem makes that slow, replace this block by a fresh build in
# $SLURM_TMPDIR — see the alternative at the bottom of this file.
if [ ! -d "$VENV_DIR" ]; then
    echo "[ERROR] Virtualenv not found at $VENV_DIR. Create it first:"
    echo "    module load python/3.10"
    echo "    python -m venv $VENV_DIR"
    echo "    source $VENV_DIR/bin/activate"
    echo "    pip install --no-index --upgrade pip"
    echo "    pip install -r requirement.txt"
    exit 1
fi
# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

# ----- Runtime quieting / env -----------------------------------------------
export PYTHONWARNINGS=ignore
export TF_CPP_MIN_LOG_LEVEL=3
export GRPC_VERBOSITY=ERROR
export GLOG_minloglevel=3
# Ray sometimes spawns workers without inheriting RAY_TMPDIR; keep its scratch
# on the node-local $SLURM_TMPDIR so we don't pound the parallel filesystem.
export RAY_TMPDIR="${SLURM_TMPDIR:-/tmp}/ray"
mkdir -p "$RAY_TMPDIR"

# ----- Sanity checks ---------------------------------------------------------
echo "== Job info =="
echo "  job id    : ${SLURM_JOB_ID}"
echo "  node      : $(hostname)"
echo "  repo      : $REPO_DIR"
echo "  venv      : $VENV_DIR"
echo "  time      : $(date)"
echo "== GPU =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c "import torch; print(f'  torch={torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.device_count()}')"
echo "============="

# ----- Training --------------------------------------------------------------
PREFIX="cc_${SLURM_JOB_ID}"

srun python training/PPO_training_rllib.py \
    --num-env-runners 6 \
    --num-envs-per-env-runner 2 \
    --num-cpus-per-env-runner 1 \
    --num-learners 1 \
    --num-gpus-per-learner 1 \
    --num-cpus-per-learner 2 \
    --train-batch-size 4096 \
    --gamma 0.98 \
    --learning-rate-rcf 1e-5 \
    --learning-rate-scd 1e-6 \
    --learning-rate-mnt 1e-5 \
    --rul-init 20 \
    --degradation-prob 0.5 \
    --tau-maint 5 \
    --cm-cost 1.5 \
    --cbm-cost 0.5 \
    --mnt-threshold-pct 0.3 \
    --fcnet-hiddens 100 100 100 \
    --prefix-results "$PREFIX"

echo "== Done at $(date) =="

# =============================================================================
# ALTERNATIVE: build the venv fresh in $SLURM_TMPDIR each run (recommended on
# Cedar / Beluga / Narval when the home filesystem is slow). Replace the
# "Virtualenv" block above with this:
#
#     module load python/3.10
#     virtualenv --no-download "$SLURM_TMPDIR/myenv"
#     source "$SLURM_TMPDIR/myenv/bin/activate"
#     pip install --no-index --upgrade pip
#     pip install --no-index -r requirement.txt
#
# The "--no-index" flag uses pre-built wheels from the CC mirror, which is
# orders of magnitude faster than fetching from PyPI on the compute node.
# =============================================================================
