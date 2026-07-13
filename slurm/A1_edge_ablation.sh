#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --job-name=min_ablation
#SBATCH --time=36:00:00
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --account=a_imb_css
#SBATCH -o slurm-min-ablation-%j.output
#SBATCH -e slurm-min-ablation-%j.error

# =============================================================================
# REVISION TASK A: EDGE-TYPE ABLATION (4 typed relations vs 1 collapsed relation)
# =============================================================================
# Retrains the 3x5 CV with edges collapsed to a single relation, same splits,
# same hyperparameters, then evaluates the collapsed ensemble on the test set and
# writes results_ablation_collapsed/ablation_comparison.json (FULL vs COLLAPSED).
#
# Prereq: the main pipeline must have completed (results/best_hyperparameters.json,
#         results/cv_results/checkpoints, results/ensemble_summary.json,
#         results/test_predictions.csv, data/processed/mineral_graphs.pt).
# =============================================================================

echo "=================================================="
echo "MINERAL RGCN - REVISION A: EDGE-TYPE ABLATION"
echo "Time: $(date) | Node: $(hostname)"
echo "=================================================="

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

BASE_DIR="/scratch/user/uqaonawo/SME/RGCN_MOF"
SCRIPTS_DIR="${BASE_DIR}/mineral_rgcn"
CONTAINER="/scratch/user/uqaonawo/SME/sme-gnn-container.sif"
PYTHON_LIBS="/scratch/user/uqaonawo/python_libs"

N_REPEATS=${1:-3}
N_FOLDS=${2:-5}

START_TIME=$(date +%s)

# 1) Collapsed-edge CV
apptainer exec --nv \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/revisiontasks/edge_ablation/ablate_stat_val.py \
    --mode collapsed --n_repeats $N_REPEATS --n_folds $N_FOLDS

# 2) Evaluate collapsed ensemble on test set + build comparison table
apptainer exec --nv \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/revisiontasks/edge_ablation/ablate_eval.py --top_k 5

EXIT_CODE=$?
RUNTIME=$((($(date +%s) - START_TIME) / 60))
echo "=================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: edge ablation done in ${RUNTIME} min"
    echo "Comparison:"
    cat ${SCRIPTS_DIR}/results_ablation_collapsed/ablation_comparison.json 2>/dev/null
else
    echo "ERROR: edge ablation failed (exit $EXIT_CODE)"
fi
echo "=================================================="
