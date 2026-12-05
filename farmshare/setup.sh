#!/bin/bash
# Build the conda environment this project needs on FarmShare.
#
# Deliberately smaller than the local Windows environment. The cluster
# extension only has to dock and rescore extra targets, which answers the
# "does disagreement beat consensus at finding actives" question. It does not
# run MM-GBSA, so openff-toolkit and openff-interchange are left out - and with
# them PyTorch, which is what dragged in the broken MKL on Windows. What
# remains installs cleanly on linux-64.
#
# Usage:  bash farmshare/setup.sh
#
# Safe to re-run: an existing environment is reused, not rebuilt.

set -euo pipefail

PREFIX="${DD_CONDA_PREFIX:-$HOME/miniforge3}"
ENV_NAME="${DD_ENV_NAME:-dd}"

echo "=== disk space in \$HOME (the env needs roughly 3 GB) ==="
quota -s 2>/dev/null || df -h "$HOME" | tail -1

if [ ! -x "$PREFIX/bin/conda" ]; then
    echo "=== installing Miniforge to $PREFIX ==="
    URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    # TMPDIR is frequently unset on Linux login nodes, and `set -u` turns that
    # into an abort rather than a fallback, so resolve it explicitly.
    TMP="${TMPDIR:-/tmp}"
    curl -fsSL --retry 4 --retry-delay 3 "$URL" -o "$TMP/miniforge-$$.sh"
    bash "$TMP/miniforge-$$.sh" -b -p "$PREFIX"
    rm -f "$TMP/miniforge-$$.sh"
else
    echo "=== Miniforge already present at $PREFIX ==="
fi

# shellcheck disable=SC1091
source "$PREFIX/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "=== environment '$ENV_NAME' already exists ==="
else
    echo "=== creating environment '$ENV_NAME' ==="
    # smina is the docking engine; openmm and pdbfixer are needed only because
    # src/receptor.py validates each cleaned receptor by actually building an
    # Amber14 system from it, which is the check that caught the DUD-E residue
    # aliasing problem. rdkit does conformer generation and scaffolds.
    conda create -y -n "$ENV_NAME" -c conda-forge \
        python=3.11 \
        smina \
        rdkit \
        openmm \
        pdbfixer \
        numpy \
        pandas \
        scipy \
        matplotlib
fi

conda activate "$ENV_NAME"

echo
echo "=== verification ==="
python -c "import rdkit, numpy, pandas, scipy, openmm, pdbfixer; print('python packages OK')"
python -c "import numpy as np; print('BLAS OK:', round(float(np.corrcoef([1.,2,3],[3.,2,1])[0,1]), 3))"
smina --version | head -2
echo
echo "Environment ready: $PREFIX/envs/$ENV_NAME"
echo "Next: bash farmshare/fetch_dude.sh"
