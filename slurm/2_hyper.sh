#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --job-name=mineral_hyper
#SBATCH --time=12:00:00
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --account=a_imb_css
#SBATCH -o slurm-mineral-2-hyper-%j.output
#SBATCH -e slurm-mineral-2-hyper-%j.error

# =============================================================================
# STEP 2: HYPERPARAMETER TUNING (Optuna)
# =============================================================================
# 25 trials, 3-fold internal CV on train+val set
# Objective: normalized average MAE (MAE/std per property)
#
# Input:  data/processed/mineral_graphs.pt
# Output: results/best_hyperparameters.json
# Next:   Run 3_stat_val.sh
# =============================================================================

echo "=================================================="
echo "MINERAL RGCN - STEP 2: HYPERPARAMETER TUNING"
echo "Time: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "=================================================="

# Check Apptainer
if ! command -v apptainer &> /dev/null; then
    echo "ERROR: Apptainer not found"
    exit 1
fi

# Performance optimization
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR="/scratch/user/uqaonawo/SME/RGCN_MOF"
SCRIPTS_DIR="${BASE_DIR}/mineral_rgcn"
CONTAINER="/scratch/user/uqaonawo/SME/sme-gnn-container.sif"
PYTHON_LIBS="/scratch/user/uqaonawo/python_libs"

N_TRIALS=${1:-25}

# Verify graphs exist (from Step 1)
if [ ! -f "${SCRIPTS_DIR}/data/processed/mineral_graphs.pt" ]; then
    echo "ERROR: Graphs not found. Run 1_build_data.sh first."
    exit 1
fi

echo "Trials: $N_TRIALS"
echo ""

START_TIME=$(date +%s)

apptainer exec --nv \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/hyper.py \
    --n_trials $N_TRIALS

EXIT_CODE=$?
END_TIME=$(date +%s)
RUNTIME=$(((END_TIME - START_TIME) / 60))

echo "=================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: Step 2 completed in ${RUNTIME} min"
    echo ""
    echo "Best hyperparameters:"
    cat ${SCRIPTS_DIR}/results/best_hyperparameters.json 2>/dev/null
    echo ""
    echo "NEXT: sbatch slurm/3_stat_val.sh"
else
    echo "ERROR: Step 2 failed (exit code $EXIT_CODE)"
fi
echo "=================================================="
