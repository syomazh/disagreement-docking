"""Stage 1: build the screening libraries and prepare the receptors.

For each DUD-E target this script
  * reads the supplied SMILES (.ism) for actives and decoys,
  * draws a reproducible subsample at a fixed actives:decoys ratio,
  * computes physicochemical properties and Bemis-Murcko scaffolds,
  * generates one 3D conformer per compound with ETKDGv3 + MMFF94,
  * writes an SDF for docking and a CSV of per-compound metadata,
  * protonates and cleans the receptor with PDBFixer.

Run:  python -m src.prepare
"""
from __future__ import annotations

import csv
import gzip
import random
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA, N_WORKERS, SEED, TARGETS, WORK  # noqa: E402

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# SMILES input
# ---------------------------------------------------------------------------
def read_ism(path: Path, label: int) -> list[tuple[str, str, int]]:
    """Return (smiles, compound_id, label) triples.

    DUD-E actives lines look like ``SMILES internal_id CHEMBL_id`` and decoy
    lines like ``SMILES ZINC_id``. The last whitespace field is the stable
    public identifier in both cases. Several protomers/tautomers of the same
    compound can appear; we keep the first occurrence of each identifier so
    that "number of actives recovered" counts distinct compounds.
    """
    seen: set[str] = set()
    out: list[tuple[str, str, int]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            smiles, cid = parts[0], parts[-1]
            if cid in seen:
                continue
            seen.add(cid)
            out.append((smiles, cid, label))
    return out


# ---------------------------------------------------------------------------
# Per-compound work (runs in worker processes)
# ---------------------------------------------------------------------------
def build_one(job: tuple[str, str, int, int]):
    smiles, cid, label, seed = job
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    scaffold = ""
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold = Chem.MolToSmiles(core) if core.GetNumAtoms() else ""
    except Exception:
        scaffold = ""

    props = {
        "compound_id": cid,
        "label": label,
        "smiles": Chem.MolToSmiles(mol),
        "scaffold": scaffold,
        "mw": round(Descriptors.MolWt(mol), 3),
        "clogp": round(Descriptors.MolLogP(mol), 3),
        "tpsa": round(Descriptors.TPSA(mol), 3),
        "n_rot": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "formal_charge": Chem.GetFormalCharge(mol),
    }

    molh = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    if AllChem.EmbedMolecule(molh, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(molh, params) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(molh, maxIters=500)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(molh, maxIters=500)
        except Exception:
            pass

    molh.SetProp("_Name", cid)
    for key in ("compound_id", "label", "scaffold", "mw", "n_rot"):
        molh.SetProp(key, str(props[key]))
    return props, Chem.MolToMolBlock(molh)


# ---------------------------------------------------------------------------
# Receptor
# ---------------------------------------------------------------------------
def prepare_receptor(target: str) -> None:
    """Delegate to src.receptor, which handles the DUD-E-specific breakage.

    A naive PDBFixer call does not survive these files (nonstandard residue
    aliases, internal OXT caps, orphan fragments); see src/receptor.py.
    """
    from src.receptor import build

    if not build(target):
        raise RuntimeError(f"receptor preparation failed for {target}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def prepare_target(target: str, spec: dict) -> None:
    print(f"[{target}]")
    outdir = WORK / target
    outdir.mkdir(parents=True, exist_ok=True)

    prepare_receptor(target)

    sdf_path = outdir / "ligands.sdf"
    csv_path = outdir / "library.csv"
    if sdf_path.exists() and csv_path.exists():
        print("  library already built, skipping")
        return

    actives = read_ism(DATA / target / "actives_final.ism", 1)
    decoys = read_ism(DATA / target / "decoys_final.ism", 0)
    print(f"  available: {len(actives)} actives, {len(decoys)} decoys")

    # zlib.crc32 rather than hash(): Python salts string hashes per process.
    rng = random.Random(SEED + zlib.crc32(target.encode()) % 10_000)
    actives = rng.sample(actives, min(spec["n_actives"], len(actives)))
    decoys = rng.sample(decoys, min(spec["n_decoys"], len(decoys)))
    selected = actives + decoys
    rng.shuffle(selected)
    print(f"  sampled:   {len(actives)} actives, {len(decoys)} decoys")

    jobs = [(s, c, l, SEED + i) for i, (s, c, l) in enumerate(selected)]
    rows, blocks, failed = [], [], 0
    with Pool(N_WORKERS) as pool:
        for res in pool.imap_unordered(build_one, jobs, chunksize=16):
            if res is None:
                failed += 1
                continue
            props, block = res
            rows.append(props)
            blocks.append(block)

    with open(sdf_path, "w") as fh:
        for block in blocks:
            fh.write(block)
            fh.write("$$$$\n")

    fields = list(rows[0].keys())
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    n_act = sum(r["label"] for r in rows)
    print(f"  built {len(rows)} 3D structures ({n_act} actives), {failed} failures")
    print(f"  -> {sdf_path.name}, {csv_path.name}")


def main() -> None:
    for target, spec in TARGETS.items():
        prepare_target(target, spec)


if __name__ == "__main__":
    main()
