#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=ext_dedup
#SBATCH --time=08:00:00
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --account=a_imb_css
#SBATCH -o slurm-ext-dedup-%j.output
#SBATCH -e slurm-ext-dedup-%j.error

# =============================================================================
# REVISION TASK B1: DEDUPLICATE EXTERNAL SET (JARVIS-DFT) AGAINST MP  (CPU)
# =============================================================================
# Removes external structures that duplicate any MP structure (StructureMatcher),
# producing data/ext_ood/ext_disjoint.csv + dedup_report.json.
#
# Prereq: data/ext_ood/ext_id_prop.csv + data/ext_ood/cifs/ present on HPC
#         (produced locally by jarvis_download.py, transferred + unzipped).
#         data/processed/mineral_meta.csv + data/cifs/ (the MP reference set).
# =============================================================================

echo "MINERAL RGCN - REVISION B1: EXTERNAL DEDUP | $(date) | $(hostname)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

BASE_DIR="/scratch/user/uqaonawo/SME/RGCN_MOF"
SCRIPTS_DIR="${BASE_DIR}/mineral_rgcn"
CONTAINER="/scratch/user/uqaonawo/SME/sme-gnn-container.sif"
PYTHON_LIBS="/scratch/user/uqaonawo/python_libs"

EXT_DIR="${SCRIPTS_DIR}/data/ext_ood"
if [ ! -d "${EXT_DIR}/cifs" ] && [ -f "${EXT_DIR}/cifs.zip" ]; then
    echo "Unzipping external CIFs..."
    mkdir -p "${EXT_DIR}/cifs" && unzip -q "${EXT_DIR}/cifs.zip" -d "${EXT_DIR}/cifs"
fi

# MP reference CIFs must be present for dedup (else everything looks 'novel').
MP_CIF_DIR="${SCRIPTS_DIR}/data/cifs"
N_MP_CIF=$(ls "${MP_CIF_DIR}"/*.cif 2>/dev/null | wc -l)
if [ "${N_MP_CIF}" -eq 0 ] && [ -f "${SCRIPTS_DIR}/data/cifs.zip" ]; then
    echo "Unzipping MP reference CIFs..."
    mkdir -p "${MP_CIF_DIR}" && unzip -q "${SCRIPTS_DIR}/data/cifs.zip" -d "${MP_CIF_DIR}"
    N_MP_CIF=$(ls "${MP_CIF_DIR}"/*.cif 2>/dev/null | wc -l)
fi
echo "MP reference CIFs present: ${N_MP_CIF} (expect 7041)"

apptainer exec \
  --env PYTHONPATH=${PYTHON_LIBS}:$PYTHONPATH \
  --bind ${SCRIPTS_DIR}:/workspace \
  --bind ${PYTHON_LIBS}:/workspace/python_libs \
  ${CONTAINER} \
  python /workspace/revisiontasks/ext_ood/ext_dedup.py

echo "DONE: $(date). NEXT: sbatch B2_ext_eval.sh"
