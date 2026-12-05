#!/bin/bash
#SBATCH --job-name=dd-smoke
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=farmshare/logs/smoke_%j.out
#SBATCH --error=farmshare/logs/smoke_%j.err
set -euo pipefail
source "${DD_CONDA_PREFIX:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate "${DD_ENV_NAME:-dd}"
cd "$SLURM_SUBMIT_DIR"
export DD_WORK_DIR="$PWD/work/smoke"
export DD_RESULTS_DIR="$PWD/work/smoke/results"
export DD_TARGETS=egfr
export DD_COST_SHARD=egfr
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1
python -u -m farmshare.smoke
