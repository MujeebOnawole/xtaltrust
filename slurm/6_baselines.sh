#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=mineral_baselines
#SBATCH --time=06:00:00
#SBATCH --partition=general
#SBATCH --account=a_imb_css
#SBATCH -o slurm-mineral-6-baselines-%j.output
#SBATCH -e slurm-mineral-6-baselines-%j.error

# =============================================================================
# STEP 6: BASELINE EVALUATION (Pre-trained MEGNet, M3GNet, ALIGNN)
# =============================================================================
# Evaluates pre-trained models on the SAME 705 test structures used by
# XtalTrust, for fair comparison in the paper.
#
# No GPU needed - these are small property prediction models.
# Models auto-download checkpoints on first run.
#
# Input:  data/cifs/ (CIF files), data/processed/mineral_meta.csv (test split)
# Output: results/baselines/baseline_comparison.json
#         results/baselines/baseline_predictions.csv
# =============================================================================

echo "=================================================="
echo "MINERAL RGCN - STEP 6: BASELINE EVALUATION"
echo "Time: $(date)"
echo "Node: $(hostname)"
echo "=================================================="

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR="/scratch/user/uqaonawo/SME/RGCN_MOF/mineral_rgcn"
CONTAINER="/scratch/user/uqaonawo/SME/sme-gnn-container.sif"
PYTHON_LIBS="/scratch/user/uqaonawo/python_libs"
BASELINE_LIBS="${BASE_DIR}/baseline_libs"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# =============================================================================
# STEP 1: Install baseline packages (first run only)
# =============================================================================
FORCE_INSTALL=${1:-0}  # pass "1" to force reinstall: sbatch 6_baselines.sh 1

if [ ! -d "$BASELINE_LIBS" ] || [ "$FORCE_INSTALL" = "1" ]; then
    echo "Installing baseline packages into ${BASELINE_LIBS}..."
    echo "This only needs to happen once."
    echo ""

    mkdir -p "$BASELINE_LIBS"

    # Install matgl (MEGNet + M3GNet) and alignn
    # matgl v2.0.0+ uses PyG (already in container) instead of DGL
    # Using --no-deps to avoid overriding container packages (torch, numpy, scipy)
    apptainer exec \
      --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
      --bind ${BASE_DIR}:/workspace \
      --bind ${PYTHON_LIBS}:/workspace/python_libs \
      --bind ${BASELINE_LIBS}:/workspace/baseline_libs \
      ${CONTAINER} \
      bash -c "
        echo '--- Installing matgl + DGL (CHGNet import requires DGL even for MEGNet) ---'
        pip install --target=/workspace/baseline_libs --no-deps matgl
        pip install --target=/workspace/baseline_libs --no-deps pytorch_lightning
        pip install --target=/workspace/baseline_libs --no-deps lightning_utilities
        pip install --target=/workspace/baseline_libs --no-deps torchdata
        pip install --target=/workspace/baseline_libs --no-deps ase

        echo '--- Installing DGL (matching torch 2.1) ---'
        pip install --target=/workspace/baseline_libs --no-deps dgl -f https://data.dgl.ai/wheels/torch-2.1/repo.html

        echo ''

        echo ''
        echo '--- Listing available pre-trained models ---'
        PYTHONPATH=/workspace/baseline_libs:/workspace/python_libs:\$PYTHONPATH python -c '
import matgl; print(f\"matgl {matgl.__version__} OK\")
models = matgl.get_available_pretrained_models()
for m in models:
    print(f\"  {m}\")
print()
model = matgl.load_model(\"MEGNet-MP-2018.6.1-Eform\")
print(\"MEGNet Eform model loaded OK\")
' 2>&1 || echo 'WARNING: matgl import test failed - may need additional deps'
      "

    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "WARNING: Some installations may have failed."
        echo "Check error log and install missing deps with:"
        echo "  pip install --target=${BASELINE_LIBS} --no-deps <package>"
    fi
    echo ""
    echo "Installation complete."
    echo ""
else
    echo "Baseline libs found at ${BASELINE_LIBS}, skipping install."
    echo ""
fi

# =============================================================================
# STEP 2: Run baseline evaluation
# =============================================================================
echo "Running baseline evaluation on 705 test structures..."
echo ""

START_TIME=$(date +%s)

apptainer exec \
  --env PYTHONPATH=${BASELINE_LIBS}:${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${BASE_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  --bind ${BASELINE_LIBS}:/workspace/baseline_libs \
  ${CONTAINER} \
  python /workspace/baseline_eval.py \
    --data_dir /workspace/data \
    --cif_dir /workspace/data/cifs \
    --output_dir /workspace/results/baselines \
    --models megnet m3gnet

EXIT_CODE=$?
END_TIME=$(date +%s)
RUNTIME=$(((END_TIME - START_TIME) / 60))

echo "=================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: Baseline evaluation completed in ${RUNTIME} min"
    echo ""
    echo "Results:"
    cat ${BASE_DIR}/results/baselines/baseline_comparison.json 2>/dev/null
    echo ""
else
    echo "ERROR: Baseline evaluation failed (exit code $EXIT_CODE)"
    echo ""
    echo "Common fixes:"
    echo "  1. Missing DGL: pip install --target=${BASELINE_LIBS} --no-deps dgl"
    echo "  2. Missing dep: check error log, install with --no-deps"
    echo "  3. Try running models one at a time:"
    echo "     python baseline_eval.py --models megnet"
    echo "     python baseline_eval.py --models alignn"
fi
echo "=================================================="
