#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --job-name=mineral_xai
#SBATCH --time=24:00:00
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --account=a_imb_css
#SBATCH -o slurm-mineral-5-xai-%j.output
#SBATCH -e slurm-mineral-5-xai-%j.error

# =============================================================================
# STEP 5: EXPLAINABILITY ANALYSIS (XAI)
# =============================================================================
# Substructure masking on test set minerals:
# - Per-atom signed attributions for formation_energy + band_gap
# - Ensemble-based confidence (CV < 10% = high consensus)
# - Scenario A trustworthiness classification
# - Element-level design rules (metal vs non-metal importance)
# - CIF export with B-factors for iRASPA visualization
#
# Input:  Trained models from CV (top-k ensemble)
# Output: results/xai_results/xai_summary.json
#         results/xai_results/xai_{property}.csv
#         results/xai_results/xai_detailed.json
#         results/xai_results/colored_cifs/ (if --export_cifs)
# =============================================================================

echo "=================================================="
echo "MINERAL RGCN - STEP 5: EXPLAINABILITY ANALYSIS"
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

echo "Ensemble size: $TOP_K models"
echo "Export CIFs: yes (Scenario A minerals)"
echo ""

START_TIME=$(date +%s)

apptainer exec --nv \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/xai.py \
    --top_k $TOP_K \
    --export_cifs

EXIT_CODE=$?
END_TIME=$(date +%s)
RUNTIME=$(((END_TIME - START_TIME) / 60))

echo "=================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: Step 5 completed in ${RUNTIME} min"
    echo ""
    echo "XAI Results:"
    ls -lh ${SCRIPTS_DIR}/results/xai_results/ 2>/dev/null
    echo ""
    echo "XAI Summary:"
    cat ${SCRIPTS_DIR}/results/xai_results/xai_summary.json 2>/dev/null | head -50
else
    echo "ERROR: Step 5 failed (exit code $EXIT_CODE)"
fi
echo "=================================================="
