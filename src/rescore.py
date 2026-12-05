"""Stage 3: rescore every docked pose with each scoring function.

The pose is held fixed (``--score_only``) so that the only thing varying across
the five functions is the functional form and its parameters, not the geometry.
That is what makes the spread across functions interpretable as *scoring*
disagreement rather than sampling noise.

Because the five functions are on different scales (vina and vinardo are in
kcal/mol, the dkoes functions are not), raw means and variances across them are
meaningless. Stage 4 converts each function to within-target percentile ranks
before combining; this stage only collects raw numbers.

Run:  python -m src.rescore
"""
from __future__ import annotations

import csv
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    N_WORKERS,
    SCORING_FUNCTIONS,
    SMINA,
    TARGETS,
    WORK,
)
from src.dock import split_sdf  # noqa: E402
from src.checkpoint import (  # noqa: E402
    digest, elapsed_cost, record_attempt, sdf_ids, stable_chunks, stage_cost,
)

RDLogger.DisableLog("rdApp.*")
SCORE_TAGS = ("minimizedAffinity", "affinity", "Affinity")


def score_chunk(args) -> tuple[str, str, Path, float, int]:
    target, sf, chunk, receptor, out = args
    expected = sdf_ids(chunk)
    if complete_scores(out, expected):
        return target, sf, out, elapsed_cost(out), 0
    tmp = out.with_suffix(".tmp.sdf")
    tmp.unlink(missing_ok=True)
    cmd = [
        SMINA,
        "--receptor", str(receptor),
        "--ligand", str(chunk),
        "--scoring", sf,
        "--score_only",
        "--cpu", "1",
        "--quiet",
        "--out", str(tmp),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    rc = proc.returncode
    if rc == 0 and not complete_scores(tmp, expected):
        rc = 1
        sys.stderr.write(f"[rescore INCOMPLETE {target}/{sf}/{chunk.name}] invalid scores\n")
    total = record_attempt(out, elapsed, rc == 0)
    if rc != 0:
        sys.stderr.write(f"[rescore FAILED {target}/{sf}/{chunk.name}] {proc.stderr[-1500:]}\n")
    else:
        tmp.replace(out)
    return target, sf, out, total, rc


def read_scores(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.exists() or not path.stat().st_size:
        return out
    for mol in Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False):
        if mol is None:
            continue
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        if not name:
            continue
        for tag in SCORE_TAGS:
            if mol.HasProp(tag):
                try:
                    out[name] = float(mol.GetProp(tag))
                except ValueError:
                    pass
                break
    return out


def complete_scores(path: Path, expected: set[str]) -> bool:
    try:
        values = read_scores(path)
        return (bool(expected) and sdf_ids(path) == expected and set(values) == expected
                and all(math.isfinite(v) for v in values.values()))
    except (ValueError, OSError):
        return False


def complete_csv(path: Path, expected: set[str]) -> bool:
    try:
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        return (bool(expected) and len(rows) == len(expected)
                and {r["compound_id"] for r in rows} == expected
                and all(math.isfinite(float(r[sf])) for r in rows for sf in SCORING_FUNCTIONS))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def rescore_target(target: str) -> dict:
    wdir = WORK / target
    poses = wdir / "poses_top.sdf"
    receptor = wdir / "receptor_prep.pdb"
    out_csv = wdir / "scores.csv"
    expected = sdf_ids(poses)
    if not expected:
        raise RuntimeError(f"[{target}] no valid poses; complete docking first")
    library = wdir / "ligands.sdf"
    if library.exists() and sdf_ids(library) != expected:
        raise RuntimeError(f"[{target}] poses do not cover the library; resume docking first")
    if complete_csv(out_csv, expected):
        print(f"[{target}] scores already present, skipping")
        return {}

    print(f"[{target}] rescoring with {len(SCORING_FUNCTIONS)} functions", flush=True)
    sdir = wdir / "rescore"
    chunks = stable_chunks(poses, N_WORKERS, sdir, split_sdf, {
        "receptor": digest(receptor), "scoring_functions": SCORING_FUNCTIONS,
    })

    jobs = []
    for sf in SCORING_FUNCTIONS:
        for c in chunks:
            jobs.append((target, sf, c, receptor, sdir / f"{sf}__{c.stem}.sdf"))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        results = list(pool.map(score_chunk, jobs))
    wall = time.perf_counter() - t0
    failures = sum(1 for r in results if r[4] != 0)
    stage_cost("rescore_cost", target, [r[3] for r in results],
               wall_seconds=round(wall, 1), failures=failures, complete=False)
    if failures:
        raise RuntimeError(f"[{target}] {failures} rescoring chunks failed; rerun to retry")

    per_sf: dict[str, dict[str, float]] = {sf: {} for sf in SCORING_FUNCTIONS}
    for _t, sf, out, _e, rc in results:
        if rc == 0:
            per_sf[sf].update(read_scores(out))

    names = set()
    for sf in SCORING_FUNCTIONS:
        names |= set(per_sf[sf])
    names = sorted(names)
    if any(set(per_sf[sf]) != expected or
           not all(math.isfinite(v) for v in per_sf[sf].values()) for sf in SCORING_FUNCTIONS):
        raise RuntimeError(f"[{target}] incomplete score coverage; final CSV was not published")
    tmp_csv = out_csv.with_suffix(".tmp.csv")
    with open(tmp_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["compound_id"] + SCORING_FUNCTIONS)
        for n in names:
            writer.writerow([n] + [per_sf[sf].get(n, "") for sf in SCORING_FUNCTIONS])

    coverage = {sf: len(per_sf[sf]) for sf in SCORING_FUNCTIONS}
    print(f"  wall {wall/60:.1f} min, "
          f"{len(names)} compounds, coverage {coverage}", flush=True)
    stats = stage_cost("rescore_cost", target, [r[3] for r in results],
                       wall_seconds=round(wall, 1), failures=0, complete=True,
                       n_compounds=len(names), coverage=coverage)
    tmp_csv.replace(out_csv)
    return stats


def main() -> None:
    for target in TARGETS:
        rescore_target(target)


if __name__ == "__main__":
    main()
