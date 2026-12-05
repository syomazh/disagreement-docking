#!/bin/bash
#SBATCH --job-name=dd-dock
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --array=0-5
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=farmshare/logs/dock_%A_%a.out
#SBATCH --error=farmshare/logs/dock_%A_%a.err
#
# One Slurm array task per target: prepare the library, dock it, rescore the
# poses with all five functions. Targets are independent, so this is the shape
# the problem actually has - no inter-task communication, and a target that
# fails costs only itself.
#
# Every stage is resumable and skips completed work, so a task killed by the
# time limit can be requeued and will carry on from the last finished chunk.
#
# Usage:  mkdir -p farmshare/logs
#         sbatch farmshare/dock_array.sbatch
#         sbatch --array=0-2 farmshare/dock_array.sbatch     # a subset
#
# Check the partition's real limits before raising --time or --cpus-per-task:
#         scontrol show partition
#
# MM-GBSA is deliberately NOT run here. The question these extra targets answer
# - does disagreement-weighting beat consensus at recovering actives - needs
# only docking and rescoring. That keeps the environment free of
# openff-interchange and PyTorch.

set -euo pipefail

TARGETS=(egfr hivpr fa10 adrb2 pparg ada)
TARGET="${TARGETS[$SLURM_ARRAY_TASK_ID]}"

PREFIX="${DD_CONDA_PREFIX:-$HOME/miniforge3}"
ENV_NAME="${DD_ENV_NAME:-dd}"
# shellcheck disable=SC1091
source "$PREFIX/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1

# src/config.py reads both of these: DD_TARGETS restricts every stage to this
# task's target, and SLURM_CPUS_PER_TASK (set by Slurm) sizes the worker pools
# to the allocation instead of to the node's full core count.
export DD_TARGETS="$TARGET"
# Six tasks share this directory, and each stage's cost ledger is updated by a
# read-modify-write. Without a private shard they would clobber one another and
# five of the six targets' core-seconds would vanish. scripts/merge_costs.py
# folds the shards back together afterwards.
export DD_COST_SHARD="$TARGET"

echo "=== task $SLURM_ARRAY_TASK_ID: $TARGET ==="
echo "host           $(hostname)"
echo "cores          ${SLURM_CPUS_PER_TASK:-unset}"
echo "started        $(date '+%F %T')"
echo

run_stage () {
    echo "--- $1 ---"
    local t0=$SECONDS
    python -u -m "$1"
    echo "--- $1 done in $(( (SECONDS - t0) / 60 )) min ---"
    echo
}

run_stage src.prepare     # receptor cleanup, library sampling, 3D embedding
run_stage src.dock        # the long pole
run_stage src.rescore     # five scoring functions on the fixed poses

echo "=== $TARGET complete at $(date '+%F %T') ==="
echo "cost recorded in results/docking_cost_$TARGET.json"
echo "                 results/rescore_cost_$TARGET.json"
echo
echo "When every array task has finished, fold the shards together:"
echo "    python scripts/merge_costs.py            # report first"
echo "    python scripts/merge_costs.py --write    # then merge"
