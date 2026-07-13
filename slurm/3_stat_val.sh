#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --job-name=mineral_cv
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --account=a_imb_css
#SBATCH -o slurm-mineral-3-cv-%j.output
#SBATCH -e slurm-mineral-3-cv-%j.error

# =============================================================================
# STEP 3: STATISTICAL VALIDATION (3x5 Repeated K-Fold CV)
# =============================================================================
# 3 repeats x 5 folds = 15 models trained
# Uses best hyperparameters from Step 2
# Saves all 15 checkpoints for ensemble selection
#
# Input:  results/best_hyperparameters.json (from Step 2)
#         data/processed/mineral_graphs.pt
# Output: results/cv_results/checkpoints/ (15 checkpoints)
#         results/cv_summary.json
# Next:   Run 4_final_eval.sh
# =============================================================================

echo "=================================================="
echo "MINERAL RGCN - STEP 3: STATISTICAL VALIDATION"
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

N_REPEATS=${1:-3}
N_FOLDS=${2:-5}

# Verify hyperparameters exist (from Step 2)
HYPER_FILE="${SCRIPTS_DIR}/results/best_hyperparameters.json"
if [ ! -f "$HYPER_FILE" ]; then
    echo "ERROR: Hyperparameters not found: ${HYPER_FILE}"
    echo "Run 2_hyper.sh first"
    exit 1
fi

echo "Cross-validation: ${N_REPEATS} repeats x ${N_FOLDS} folds = $((N_REPEATS * N_FOLDS)) total folds"
echo ""

START_TIME=$(date +%s)

apptainer exec --nv \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/stat_val.py \
    --n_repeats $N_REPEATS \
    --n_folds $N_FOLDS

EXIT_CODE=$?
END_TIME=$(date +%s)
RUNTIME=$(((END_TIME - START_TIME) / 60))

echo "=================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: Step 3 completed in ${RUNTIME} min"
    echo ""
    echo "CV Results:"
    cat ${SCRIPTS_DIR}/results/cv_summary.json 2>/dev/null
    echo ""
    echo "NEXT: sbatch slurm/4_final_eval.sh"
else
    echo "ERROR: Step 3 failed (exit code $EXIT_CODE)"
fi
echo "=================================================="
