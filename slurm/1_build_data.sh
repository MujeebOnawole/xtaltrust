#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=mineral_build
#SBATCH --time=04:00:00
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --account=a_imb_css
#SBATCH -o slurm-mineral-1-build-%j.output
#SBATCH -e slurm-mineral-1-build-%j.error

# =============================================================================
# STEP 1: BUILD CRYSTAL GRAPHS FROM CIF FILES
# =============================================================================
# Converts 7,041 CIF structures into PyG graphs with:
# - 100-dim node features (element one-hot + continuous + crystal system)
# - 4 typed edges (Covalent, Covalent-polar, Ionic, Metallic)
# - Stratified train/val/test split by crystal system
#
# Input:  data/id_prop.csv + data/cifs/*.cif
# Output: data/processed/mineral_graphs.pt + mineral_meta.csv
# Next:   Run 2_hyper.sh
# =============================================================================

echo "=================================================="
echo "MINERAL RGCN - STEP 1: BUILD CRYSTAL GRAPHS"
echo "Time: $(date)"
echo "Node: $(hostname)"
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
DATA_DIR="${SCRIPTS_DIR}/data"
CONTAINER="/scratch/user/uqaonawo/SME/sme-gnn-container.sif"
PYTHON_LIBS="/scratch/user/uqaonawo/python_libs"

# Verify CIFs exist
N_CIF=$(ls -1 ${DATA_DIR}/cifs/*.cif 2>/dev/null | wc -l)
if [ $N_CIF -eq 0 ]; then
    echo "ERROR: No CIF files found in ${DATA_DIR}/cifs/"
    echo "Run 0_setup_data.sh first"
    exit 1
fi
echo "Found $N_CIF CIF files"

# Verify id_prop.csv exists
if [ ! -f "${DATA_DIR}/id_prop.csv" ]; then
    echo "ERROR: id_prop.csv not found at ${DATA_DIR}/id_prop.csv"
    exit 1
fi
echo ""

START_TIME=$(date +%s)

apptainer exec \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/build_data.py --radius 8.0 --max_neighbors 12

EXIT_CODE=$?
END_TIME=$(date +%s)
RUNTIME=$(((END_TIME - START_TIME) / 60))

echo "=================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: Step 1 completed in ${RUNTIME} min"
    echo ""
    echo "Generated files:"
    ls -lh ${SCRIPTS_DIR}/data/processed/*.pt ${SCRIPTS_DIR}/data/processed/*.csv 2>/dev/null
    echo ""
    echo "NEXT: sbatch slurm/2_hyper.sh"
else
    echo "ERROR: Step 1 failed (exit code $EXIT_CODE)"
fi
echo "=================================================="
