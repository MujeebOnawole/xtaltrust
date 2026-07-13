#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=install_dgl
#SBATCH --time=00:30:00
#SBATCH --partition=general
#SBATCH --account=a_imb_css
#SBATCH -o slurm-mineral-6a-install-%j.output
#SBATCH -e slurm-mineral-6a-install-%j.error

# =============================================================================
# Install DGL into baseline_libs, then submit 6_baselines.sh
# =============================================================================

BASE_DIR="/scratch/user/uqaonawo/SME/RGCN_MOF/mineral_rgcn"
CONTAINER="/scratch/user/uqaonawo/SME/sme-gnn-container.sif"
BASELINE_LIBS="${BASE_DIR}/baseline_libs"

echo "Installing DGL (torch 2.1 compatible) into ${BASELINE_LIBS}..."

apptainer exec \
  --bind ${BASELINE_LIBS}:/workspace/baseline_libs \
  ${CONTAINER} \
  pip install --target=/workspace/baseline_libs --no-deps dgl -f https://data.dgl.ai/wheels/torch-2.1/repo.html

if [ $? -eq 0 ]; then
    echo "DGL installed successfully."
    echo ""
    echo "Verifying matgl import..."
    apptainer exec \
      --env PYTHONPATH=${BASELINE_LIBS}:/scratch/user/uqaonawo/python_libs:$PYTHONPATH \
      --bind ${BASE_DIR}:/workspace \
      --bind ${BASELINE_LIBS}:/workspace/baseline_libs \
      ${CONTAINER} \
      python -c "import matgl; print(f'matgl {matgl.__version__} OK'); model = matgl.load_model('MEGNet-MP-2018.6.1-Eform'); print('MEGNet loaded OK')"

    echo ""
    echo "Submitting baseline evaluation..."
    sbatch ${BASE_DIR}/slurm/6_baselines.sh 0
else
    echo "ERROR: DGL installation failed"
    exit 1
fi
