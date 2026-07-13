#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --job-name=mineral_eval
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --account=a_imb_css
#SBATCH -o slurm-mineral-4-eval-%j.output
#SBATCH -e slurm-mineral-4-eval-%j.error

# =============================================================================
# STEP 4: FINAL EVALUATION (Top-k Ensemble)
# =============================================================================
# Evaluates top-5 models on held-out test set
# Reports per-property MAE, RMSE, R²
#
# Input:  results/cv_results/checkpoints/ (from Step 3)
# Output: results/ensemble_summary.json
#         results/test_predictions.csv
# Next:   Run 5_xai.sh
# =============================================================================

echo "=================================================="
echo "MINERAL RGCN - STEP 4: FINAL EVALUATION"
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
CV_CHECKPOINTS="${SCRIPTS_DIR}/results/cv_results/checkpoints"
CONTAINER="/scratch/user/uqaonawo/SME/sme-gnn-container.sif"
PYTHON_LIBS="/scratch/user/uqaonawo/python_libs"

TOP_K=${1:-5}

# Verify CV checkpoints exist (from Step 3)
if [ ! -d "$CV_CHECKPOINTS" ]; then
    echo "ERROR: CV checkpoints not found: ${CV_CHECKPOINTS}"
    echo "Run 3_stat_val.sh first"
    exit 1
fi

echo "Ensemble size: top $TOP_K models"
echo ""

START_TIME=$(date +%s)

apptainer exec --nv \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/final_eval.py \
    --top_k $TOP_K

EXIT_CODE=$?
END_TIME=$(date +%s)
RUNTIME=$(((END_TIME - START_TIME) / 60))

echo "=================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: Step 4 completed in ${RUNTIME} min"
    echo ""
    echo "Ensemble Results:"
    cat ${SCRIPTS_DIR}/results/ensemble_summary.json 2>/dev/null
    echo ""
    echo "NEXT: sbatch slurm/5_xai.sh"
else
    echo "ERROR: Step 4 failed (exit code $EXIT_CODE)"
fi
echo "=================================================="
