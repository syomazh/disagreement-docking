"""Stage 2: dock each library once with smina and keep the top-ranked pose.

The library is split into one chunk per logical core and each chunk is handed to
a single-CPU smina process, so wall-clock time is divided by the core count
while the measured *core-seconds* stay comparable to a serial run. Those
core-seconds are the denominator of the "actives per CPU-hour" metric, so they
are recorded per stage rather than estimated afterwards.

Run:  python -m src.dock
"""
from __future__ import annotations

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    AUTOBOX_ADD,
    DATA,
    EXHAUSTIVENESS,
    N_WORKERS,
    NUM_MODES,
    SEED,
    SMINA,
    TARGETS,
    WORK,
)
from src.checkpoint import (  # noqa: E402
    complete_sdf, digest, elapsed_cost, record_attempt, sdf_ids,
    stable_chunks, stage_cost,
)

RDLogger.DisableLog("rdApp.*")
# More chunks than cores: finer-grained resume after an interruption, and the
# slowest chunk no longer gates the whole target's wall clock.
CHUNKS_PER_CORE = 4


def split_sdf(sdf: Path, n_chunks: int, outdir: Path) -> list[Path]:
    """Split a multi-molecule SDF into n_chunks files, round-robin.

    Round-robin rather than contiguous blocks: molecule size correlates with
    position in the file only weakly, but round-robin makes the per-chunk
    runtime distribution tighter either way, which matters because the slowest
    chunk sets the wall clock.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    records = sdf.read_text().split("$$$$\n")
    records = [r for r in records if r.strip()]
    handles = []
    paths = []
    for i in range(n_chunks):
        p = outdir / f"chunk_{i:02d}.sdf"
        paths.append(p)
        handles.append(open(p, "w"))
    for i, rec in enumerate(records):
        h = handles[i % n_chunks]
        h.write(rec)
        h.write("$$$$\n")
    for h in handles:
        h.close()
    return [p for p in paths if p.stat().st_size > 0]


def dock_chunk(args: tuple[Path, Path, Path, Path]) -> tuple[str, float, int]:
    chunk, receptor, autobox, out = args
    # Resume support: a finished chunk is one whose output file exists. smina
    # writes to a temporary path first and the rename below is atomic, so a
    # half-written file from a killed run is never mistaken for a finished one.
    expected = sdf_ids(chunk)
    if complete_sdf(out, expected):
        return chunk.name, elapsed_cost(out), 0
    tmp = out.with_suffix(".tmp.sdf")
    tmp.unlink(missing_ok=True)
    cmd = [
        SMINA,
        "--receptor", str(receptor),
        "--ligand", str(chunk),
        "--autobox_ligand", str(autobox),
        "--autobox_add", str(AUTOBOX_ADD),
        "--exhaustiveness", str(EXHAUSTIVENESS),
        "--num_modes", str(NUM_MODES),
        "--seed", str(SEED),
        "--cpu", "1",
        "--quiet",
        "--out", str(tmp),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    rc = proc.returncode
    if rc == 0 and not complete_sdf(tmp, expected):
        rc = 1
        sys.stderr.write(f"[smina INCOMPLETE {chunk.name}] missing or invalid poses\n")
    total = record_attempt(out, elapsed, rc == 0)
    if rc != 0:
        sys.stderr.write(f"[smina FAILED {chunk.name}] {proc.stderr[-2000:]}\n")
    else:
        tmp.replace(out)
    print(f"    chunk {chunk.name} done in {elapsed/60:.1f} min", flush=True)
    return chunk.name, total, rc


def collect_top_poses(pose_files: list[Path], out: Path) -> int:
    """Keep the first (best-scoring) pose smina emitted for each ligand."""
    seen: set[str] = set()
    writer = Chem.SDWriter(str(out))
    kept = 0
    for pf in pose_files:
        if not pf.exists():
            continue
        supplier = Chem.SDMolSupplier(str(pf), removeHs=False, sanitize=False)
        for mol in supplier:
            if mol is None:
                continue
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
            if not name or name in seen:
                continue
            seen.add(name)
            writer.write(mol)
            kept += 1
    writer.close()
    return kept


def dock_target(target: str) -> dict:
    print(f"[{target}] docking", flush=True)
    wdir = WORK / target
    receptor = wdir / "receptor_prep.pdb"
    autobox = DATA / target / "crystal_ligand.mol2"
    top_path = wdir / "poses_top.sdf"

    source = wdir / "ligands.sdf"
    expected = sdf_ids(source)
    if not expected:
        raise RuntimeError(f"[{target}] no input ligands")
    if complete_sdf(top_path, expected):
        print("  poses already present, skipping")
        return {}

    chunk_dir = wdir / "chunks"
    chunks = stable_chunks(source, N_WORKERS * CHUNKS_PER_CORE, chunk_dir, split_sdf, {
        "receptor": digest(receptor), "autobox": digest(autobox),
        "exhaustiveness": EXHAUSTIVENESS, "num_modes": NUM_MODES,
        "autobox_add": AUTOBOX_ADD, "seed": SEED,
    })
    jobs = [(c, receptor, autobox, chunk_dir / f"poses_{c.stem}.sdf") for c in chunks]
    done = sum(1 for j in jobs if j[3].exists() and j[3].stat().st_size > 0)
    print(f"  {len(chunks)} chunks, {done} already complete", flush=True)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        results = list(pool.map(dock_chunk, jobs))
    wall = time.perf_counter() - t0

    failures = sum(1 for r in results if r[2] != 0)
    stats = stage_cost("docking_cost", target, [r[1] for r in results],
                       n_chunks=len(chunks), wall_seconds=round(wall, 1),
                       chunk_failures=failures, complete=False)
    if failures:
        raise RuntimeError(f"[{target}] {failures} docking chunks failed; rerun to retry")
    tmp = top_path.with_suffix(".tmp.sdf")
    kept = collect_top_poses([j[3] for j in jobs], tmp)
    if not complete_sdf(tmp, expected) or kept != len(expected):
        raise RuntimeError(f"[{target}] incomplete merged poses ({kept}/{len(expected)}); "
                           "final output was not published")
    stats = stage_cost("docking_cost", target, [r[1] for r in results],
                       n_chunks=len(chunks), wall_seconds=round(wall, 1),
                       chunk_failures=0, poses_kept=kept, complete=True)
    tmp.replace(top_path)
    print(f"  wall {wall/60:.1f} min, {kept} poses; cost recorded", flush=True)
    return stats


def main() -> None:
    for target in TARGETS:
        dock_target(target)
    print("docking stage complete")


if __name__ == "__main__":
    main()
