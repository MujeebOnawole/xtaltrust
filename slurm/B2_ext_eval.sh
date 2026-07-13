#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --job-name=ext_eval
#SBATCH --time=24:00:00
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --account=a_imb_css
#SBATCH -o slurm-ext-eval-%j.output
#SBATCH -e slurm-ext-eval-%j.error

# =============================================================================
# REVISION TASK B2: EXTERNAL OUT-OF-DISTRIBUTION TRUST EVALUATION (GPU)
# =============================================================================
# Applies the MP-trained ensemble (no retraining) to the disjoint external set,
# computes ensemble uncertainty + XAI attributions + scenarios, and runs the
# enrichment analysis. Writes data/ext_ood/ood_results/{ext_predictions.csv,
# ext_enrichment.json}.
#
# Prereq: B1 completed (ext_disjoint.csv). Main pipeline ensemble + MP XAI CSVs
#         present (results/cv_results/checkpoints, results/xai_results/xai_*.csv).
# =============================================================================

echo "MINERAL RGCN - REVISION B2: EXTERNAL OOD EVAL | $(date) | $(hostname)"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU query"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

BASE_DIR="/scratch/user/uqaonawo/SME/RGCN_MOF"
SCRIPTS_DIR="${BASE_DIR}/mineral_rgcn"
CONTAINER="/scratch/user/uqaonawo/SME/sme-gnn-container.sif"
PYTHON_LIBS="/scratch/user/uqaonawo/python_libs"

START_TIME=$(date +%s)

apptainer exec --nv \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/revisiontasks/ext_ood/ext_eval.py --top_k 5

EXIT_CODE=$?
RUNTIME=$((($(date +%s) - START_TIME) / 60))
echo "=================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: external OOD eval done in ${RUNTIME} min"
    cat ${SCRIPTS_DIR}/data/ext_ood/ood_results/ext_enrichment.json 2>/dev/null | head -60
else
    echo "ERROR: external OOD eval failed (exit $EXIT_CODE)"
fi
echo "=================================================="
