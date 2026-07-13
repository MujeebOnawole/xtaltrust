#!/bin/bash

# =============================================================================
# MINERAL RGCN - Run All Steps with Dependencies
# =============================================================================
# Submits all jobs with proper SLURM dependencies
#
# Usage:
#   bash run_all.sh       # start from step 1 (build graphs)
#   bash run_all.sh 0     # start from step 0 (setup + unzip CIFs)
#   bash run_all.sh 2     # start from step 2 (hyper, skip build)
# =============================================================================

START=${1:-1}

echo "========================================"
echo "MINERAL RGCN - Submitting Pipeline"
echo "Starting from step $START"
echo "========================================"
echo ""

# Navigate to slurm directory
cd "$(dirname "$0")"
echo "Current directory: $(pwd)"
echo ""

# Step 0: Setup data (runs locally, not sbatch)
if [ $START -le 0 ]; then
    echo "Running Step 0: Setup data (unzip CIFs)..."
    bash 0_setup_data.sh
    if [ $? -ne 0 ]; then
        echo "ERROR: Setup failed. Fix issues above before continuing."
        exit 1
    fi
    echo ""
fi

# Step 1: Build graphs
if [ $START -le 1 ]; then
    echo "Submitting Step 1: Build crystal graphs..."
    JOB1=$(sbatch --parsable 1_build_data.sh)
    echo "  Job ID: $JOB1"
fi

# Step 2: Hyperparameter tuning (depends on Step 1)
if [ $START -le 2 ]; then
    DEP=""
    [ -n "$JOB1" ] && DEP="--dependency=afterok:$JOB1"
    echo "Submitting Step 2: Hyperparameter tuning..."
    JOB2=$(sbatch --parsable $DEP 2_hyper.sh)
    echo "  Job ID: $JOB2 ${JOB1:+(depends on $JOB1)}"
fi

# Step 3: Statistical validation (depends on Step 2)
if [ $START -le 3 ]; then
    DEP=""
    [ -n "$JOB2" ] && DEP="--dependency=afterok:$JOB2"
    echo "Submitting Step 3: Statistical validation (3x5 CV)..."
    JOB3=$(sbatch --parsable $DEP 3_stat_val.sh)
    echo "  Job ID: $JOB3 ${JOB2:+(depends on $JOB2)}"
fi

# Step 4: Final evaluation (depends on Step 3)
if [ $START -le 4 ]; then
    DEP=""
    [ -n "$JOB3" ] && DEP="--dependency=afterok:$JOB3"
    echo "Submitting Step 4: Final evaluation..."
    JOB4=$(sbatch --parsable $DEP 4_final_eval.sh)
    echo "  Job ID: $JOB4 ${JOB3:+(depends on $JOB3)}"
fi

# Step 5: XAI (depends on Step 3, not Step 4)
if [ $START -le 5 ]; then
    DEP=""
    [ -n "$JOB3" ] && DEP="--dependency=afterok:$JOB3"
    echo "Submitting Step 5: XAI analysis..."
    JOB5=$(sbatch --parsable $DEP 5_xai.sh)
    echo "  Job ID: $JOB5 ${JOB3:+(depends on $JOB3)}"
fi

echo ""
echo "========================================"
echo "All jobs submitted!"
echo ""
echo "Job dependency chain:"
echo "  1_build ($JOB1)"
echo "       |"
echo "  2_hyper ($JOB2)"
echo "       |"
echo "  3_stat_val ($JOB3)"
echo "       |"
echo "  +----+----+"
echo "  |         |"
echo "  4_eval    5_xai"
echo "  ($JOB4)   ($JOB5)"
echo ""
echo "Monitor with: squeue -u \$USER"
echo "========================================"
