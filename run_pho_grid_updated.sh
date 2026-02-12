#!/bin/bash
#SBATCH --job-name=pho_kl_grid
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --account=bcrv-delta-gpu
#SBATCH --output=/u/zlyu3/outputs/slurm-%j.out
#SBATCH --error=/u/zlyu3/outputs/slurm-%j.err

set -euo pipefail

# ---- fix slurm mem env conflict for any downstream srun ----
echo "Before unset:"
env | grep -E '^SLURM_MEM_PER_(CPU|GPU|NODE)=' || true

unset SLURM_MEM_PER_CPU
unset SLURM_MEM_PER_GPU
unset SLURM_MEM_PER_NODE

echo "After unset:"
env | grep -E '^SLURM_MEM_PER_(CPU|GPU|NODE)=' || true
echo
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_SILENT=true

PYTHON="/sw/rh9.4/user/python/conda-env/pytorch-2.8-cu128/bin/python"

PHO_SCRIPT="/u/zlyu3/pho_updated.py"
BASE_OUT="/u/zlyu3/outputs"


echo "Host: $(hostname)"
echo "PWD : $(pwd)"
echo "PY  : $($PYTHON -V)"
echo "SCRIPT: $PHO_SCRIPT"
echo

KL="7e-4"
SEED_LIST=(0 1 2 3 4 5 6 7 8 9)

echo "Fixed KL = ${KL}"
echo

for SEED in "${SEED_LIST[@]}"; do
  RUN_ID="$(date +%Y%m%d_%H%M%S)"
  OUTDIR="${BASE_OUT}/kl_${KL}_seed_${SEED}_${RUN_ID}"
  mkdir -p "$OUTDIR"

  echo "======================================================"
  echo "KL      = ${KL}"
  echo "SEED    = ${SEED}"
  echo "OUTDIR  = ${OUTDIR}"
  echo "======================================================"

  export PHO_KL="${KL}"
  export PHO_SEED="${SEED}"

  $PYTHON -u "$PHO_SCRIPT" > "${OUTDIR}/run.log" 2> "${OUTDIR}/run.err"

  echo "done KL=${KL} SEED=${SEED}"
  echo
done
