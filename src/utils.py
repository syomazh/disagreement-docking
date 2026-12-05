"""Small shared helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def mol2_coords(path: Path) -> np.ndarray:
    """Return the (N, 3) heavy+light atom coordinates from a TRIPOS mol2 file.

    Written as a plain text parse rather than via RDKit because DUD-E mol2
    files use Sybyl atom types that RDKit's mol2 reader rejects for some
    ligands, and all we need here is geometry.
    """
    coords: list[list[float]] = []
    in_atoms = False
    for line in path.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            in_atoms = line.strip() == "@<TRIPOS>ATOM"
            continue
        if not in_atoms:
            continue
        parts = line.split()
        if len(parts) >= 5:
            try:
                coords.append([float(parts[2]), float(parts[3]), float(parts[4])])
            except ValueError:
                continue
    return np.asarray(coords, dtype=float)


def site_center(path: Path) -> np.ndarray:
    return mol2_coords(path).mean(axis=0)


def spearman_rho(x, y) -> float:
    """Spearman correlation as Pearson correlation of ranks.

    Implemented with element-wise arithmetic and sums only, so it needs no BLAS
    matrix-product call. Pearson-on-ranks is the definition of Spearman's rho,
    so nothing is approximated; only rho is reported, never a p-value.

    Keeping this BLAS-free is deliberate. During development the conda
    environment shipped an MKL whose runtime DLLs did not match what libblas
    delay-loaded, and every matrix-product path - numpy.corrcoef, numpy.cov,
    the @ operator, and matplotlib's transforms - terminated the interpreter
    outright rather than raising. That is fixed in the documented environment
    (see README), but a correlation helper has no reason to depend on a
    matrix multiply in the first place.
    """
    from scipy.stats import rankdata

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    if denom == 0:
        return float("nan")
    return float((rx * ry).sum() / denom)
