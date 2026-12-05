"""Stage 5: the expensive tier - OpenMM minimisation plus GB/SA binding energy.

Method
------
Single-trajectory MM-GBSA on the docked pose:

    dG_bind = E(complex) - E(pocket) - E(ligand)

with every term evaluated under the same force field and the same OBC2 implicit
solvent, at the geometry obtained by minimising the ligand inside a rigid
pocket.

Design decisions worth defending in the report:

* **The protein is rigid.** Its atoms are given zero mass, so only the ligand
  relaxes. This removes the single largest source of noise in MM-GBSA ranking -
  receptor internal energy fluctuations of hundreds of kcal/mol that do not
  cancel when poses differ - and it means the protein's bonded terms are never
  needed, only its charges and Lennard-Jones parameters.
* **No AmberTools.** Protein nonbonded parameters come from Amber14 through
  OpenMM's own ForceField; ligand parameters come from OpenFF Sage via
  Interchange, with MMFF94 partial charges from RDKit instead of AM1-BCC. This
  is the main physical approximation: AM1-BCC would be better, but it requires
  sqm from AmberTools, which has no Windows build. MMFF94 charges are a
  documented, reproducible substitute.
* **The pocket is truncated** to whole residues within POCKET_RADIUS of the
  crystal ligand. Whole residues keep formal charges integral; truncation makes
  the O(N^2) implicit-solvent cost tractable.

Because the pocket is rigid and identical for every compound at a given target,
E(pocket) is computed once per target and reused.

Run:  python -m src.mmgbsa [--limit N]
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import openmm
from openmm import LocalEnergyMinimizer, unit
from openmm.app import ForceField, NoCutoff, PDBFile
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (  # noqa: E402
    N_WORKERS,
    DATA,
    LIGAND_CHARGE_METHODS,
    MIN_ITERATIONS,
    OPENFF_FORCEFIELDS,
    POCKET_RADIUS,
    RESULTS,
    WORK,
)
from src.utils import mol2_coords  # noqa: E402

RDLogger.DisableLog("rdApp.*")

KJ = unit.kilojoule_per_mole
KCAL = unit.kilocalorie_per_mole

# OBC radii (nm) and Amber screening factors, keyed by element symbol.
GB_RADII = {
    "H": 0.12, "C": 0.17, "N": 0.155, "O": 0.15, "F": 0.15, "P": 0.185,
    "S": 0.18, "Cl": 0.17, "Br": 0.185, "I": 0.198, "Na": 0.14, "Mg": 0.14,
    "K": 0.18, "Ca": 0.18, "Zn": 0.14,
}
GB_SCALES = {
    "H": 0.85, "C": 0.72, "N": 0.79, "O": 0.85, "F": 0.88, "P": 0.86,
    "S": 0.96, "Cl": 0.80, "Br": 0.80, "I": 0.80,
}
DEFAULT_RADIUS, DEFAULT_SCALE = 0.15, 0.80

# "CPU" is single precision and fast; "Reference" is double precision and slow.
# Running a handful of poses on Reference is how the truncation/precision
# assumptions in this module were checked (see validate_precision in tests).
PLATFORM_NAME = os.environ.get("MMGBSA_PLATFORM", "CPU")

# One OpenMM thread per worker process.
#
# main() already spreads poses over a multiprocessing Pool of cpu_count()
# workers, and the CPU platform by default starts a thread per core *inside*
# each of those workers. Eight workers then ask for eight threads each and the
# 64 threads fight over 8 cores. These pocket systems are only a few thousand
# atoms, which is far too small for intra-simulation threading to pay for its
# synchronisation anyway, so the parallelism belongs entirely at the pose level.
# Pinning each worker to one thread removes the oversubscription.
CPU_THREADS = os.environ.get("MMGBSA_CPU_THREADS", "1")


def make_context(system: openmm.System, integrator: openmm.Integrator) -> openmm.Context:
    """Context on the configured platform, one thread if that platform is CPU."""
    platform = openmm.Platform.getPlatformByName(PLATFORM_NAME)
    if PLATFORM_NAME == "CPU":
        return openmm.Context(system, integrator, platform, {"Threads": CPU_THREADS})
    return openmm.Context(system, integrator, platform)

# Fixed column order, so rows appended by separate runs line up in one CSV.
FIELDS = [
    "target", "compound_id", "ok", "error", "seconds", "dg_gbsa",
    "e_complex_kj", "e_ligand_kj", "e_pocket_kj", "relax_kj",
    "min_rmsd_ang", "n_ligand_atoms",
]


def gb_params(symbol: str) -> tuple[float, float]:
    return GB_RADII.get(symbol, DEFAULT_RADIUS), GB_SCALES.get(symbol, DEFAULT_SCALE)


# ---------------------------------------------------------------------------
# Rigid pocket, built once per target
# ---------------------------------------------------------------------------
class Pocket:
    def __init__(self, target: str):
        pdb = PDBFile(str(WORK / target / "receptor_prep.pdb"))
        forcefield = ForceField("amber14-all.xml")
        system = forcefield.createSystem(
            pdb.topology, nonbondedMethod=NoCutoff, constraints=None, rigidWater=False
        )
        nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))

        all_pos = np.asarray(pdb.positions.value_in_unit(unit.angstrom))
        ligand_xyz = mol2_coords(DATA / target / "crystal_ligand.mol2")

        keep: list[int] = []
        for res in pdb.topology.residues():
            idx = [a.index for a in res.atoms()]
            d = np.linalg.norm(
                all_pos[idx][:, None, :] - ligand_xyz[None, :, :], axis=2
            ).min()
            if d <= POCKET_RADIUS:
                keep.extend(idx)

        self.target = target
        self.indices = np.asarray(sorted(keep), dtype=int)
        self.positions_nm = np.asarray(
            pdb.positions.value_in_unit(unit.nanometer)
        )[self.indices]

        self.charges, self.sigmas, self.epsilons, self.symbols = [], [], [], []
        atoms = list(pdb.topology.atoms())
        for i in self.indices:
            q, sigma, eps = nb.getParticleParameters(int(i))
            self.charges.append(q.value_in_unit(unit.elementary_charge))
            self.sigmas.append(sigma.value_in_unit(unit.nanometer))
            self.epsilons.append(eps.value_in_unit(KJ))
            el = atoms[int(i)].element
            self.symbols.append(el.symbol if el is not None else "C")

        # Carry over the protein's own nonbonded exceptions (1-2, 1-3 exclusions
        # and scaled 1-4 pairs). Without them, bonded neighbours separated by
        # ~1 A interact through the full Coulomb potential and the pocket's
        # self-energy explodes to ~1e8 kJ/mol. Those terms cancel between the
        # complex and the apo pocket in exact arithmetic, but OpenMM's CPU
        # platform accumulates nonbonded energies in single precision, so a
        # 1e8 kJ/mol baseline leaves roughly 10 kJ/mol of numerical noise on a
        # binding energy of order 40 kJ/mol. Restoring the exceptions keeps the
        # baseline near 1e4 kJ/mol and the noise far below the signal.
        old_to_new = {int(old): new for new, old in enumerate(self.indices)}
        self.exceptions = []
        for i in range(nb.getNumExceptions()):
            p1, p2, q, sigma, eps = nb.getExceptionParameters(i)
            if p1 in old_to_new and p2 in old_to_new:
                self.exceptions.append((
                    old_to_new[p1], old_to_new[p2],
                    q.value_in_unit(unit.elementary_charge ** 2),
                    sigma.value_in_unit(unit.nanometer),
                    eps.value_in_unit(KJ),
                ))

        self.n_atoms = len(self.indices)
        self.net_charge = round(sum(self.charges))
        self.energy = self._self_energy()

    def _self_energy(self) -> float:
        system = openmm.System()
        nb = openmm.NonbondedForce()
        nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
        gb = openmm.GBSAOBCForce()
        gb.setNonbondedMethod(openmm.GBSAOBCForce.NoCutoff)
        for q, s, e, sym in zip(self.charges, self.sigmas, self.epsilons, self.symbols):
            system.addParticle(0.0)
            nb.addParticle(q, s, e)
            r, sc = gb_params(sym)
            gb.addParticle(q, r, sc)
        for p1, p2, q, sigma, eps in self.exceptions:
            nb.addException(p1, p2, q, sigma, eps)
        system.addForce(nb)
        system.addForce(gb)
        return single_point(system, self.positions_nm)


def single_point(system: openmm.System, positions_nm: np.ndarray) -> float:
    integrator = openmm.VerletIntegrator(0.001)
    context = make_context(system, integrator)
    context.setPositions(unit.Quantity(positions_nm, unit.nanometer))
    energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    del context, integrator
    return energy


# ---------------------------------------------------------------------------
# Ligand parameterisation
# ---------------------------------------------------------------------------
def parameterise_ligand(mol: Chem.Mol):
    """Return (openmm System for the isolated ligand, per-atom nb params, symbols)."""
    from openff.toolkit import ForceField as OFFForceField
    from openff.toolkit import Molecule

    offmol = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
    last_error: Exception | None = None
    for method in LIGAND_CHARGE_METHODS:
        try:
            offmol.assign_partial_charges(partial_charge_method=method)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    else:
        raise RuntimeError(f"no usable charge method: {last_error}")

    forcefield = None
    for name in OPENFF_FORCEFIELDS:
        try:
            forcefield = OFFForceField(name)
            break
        except Exception:  # noqa: BLE001
            continue
    if forcefield is None:
        raise RuntimeError("no OpenFF force field could be loaded")

    interchange = forcefield.create_interchange(
        offmol.to_topology(), charge_from_molecules=[offmol]
    )
    lig_system = interchange.to_openmm(combine_nonbonded_forces=True)
    nb = next(f for f in lig_system.getForces() if isinstance(f, openmm.NonbondedForce))

    params = []
    for i in range(lig_system.getNumParticles()):
        q, s, e = nb.getParticleParameters(i)
        params.append((
            q.value_in_unit(unit.elementary_charge),
            s.value_in_unit(unit.nanometer),
            e.value_in_unit(KJ),
        ))
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    return lig_system, params, symbols


def clone_bonded_forces(src: openmm.System, dst: openmm.System, offset: int) -> None:
    """Copy ligand bonded terms into dst, shifting particle indices by offset."""
    for force in src.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            new = openmm.HarmonicBondForce()
            for i in range(force.getNumBonds()):
                p1, p2, length, k = force.getBondParameters(i)
                new.addBond(p1 + offset, p2 + offset, length, k)
            dst.addForce(new)
        elif isinstance(force, openmm.HarmonicAngleForce):
            new = openmm.HarmonicAngleForce()
            for i in range(force.getNumAngles()):
                p1, p2, p3, angle, k = force.getAngleParameters(i)
                new.addAngle(p1 + offset, p2 + offset, p3 + offset, angle, k)
            dst.addForce(new)
        elif isinstance(force, openmm.PeriodicTorsionForce):
            new = openmm.PeriodicTorsionForce()
            for i in range(force.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(i)
                new.addTorsion(
                    p1 + offset, p2 + offset, p3 + offset, p4 + offset, per, phase, k
                )
            dst.addForce(new)


def ligand_exceptions(src: openmm.System):
    nb = next(f for f in src.getForces() if isinstance(f, openmm.NonbondedForce))
    out = []
    for i in range(nb.getNumExceptions()):
        p1, p2, q, sigma, eps = nb.getExceptionParameters(i)
        out.append((p1, p2, q, sigma, eps))
    return out


def build_complex(pocket: Pocket, lig_system, lig_params, lig_symbols):
    """Rigid pocket + mobile ligand, with OBC2 solvation over both."""
    system = openmm.System()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    gb = openmm.GBSAOBCForce()
    gb.setNonbondedMethod(openmm.GBSAOBCForce.NoCutoff)

    for q, s, e, sym in zip(
        pocket.charges, pocket.sigmas, pocket.epsilons, pocket.symbols
    ):
        system.addParticle(0.0)            # zero mass freezes the pocket
        nb.addParticle(q, s, e)
        r, sc = gb_params(sym)
        gb.addParticle(q, r, sc)

    offset = pocket.n_atoms
    for i, ((q, s, e), sym) in enumerate(zip(lig_params, lig_symbols)):
        system.addParticle(lig_system.getParticleMass(i))
        nb.addParticle(q, s, e)
        r, sc = gb_params(sym)
        gb.addParticle(q, r, sc)

    for p1, p2, q, sigma, eps in pocket.exceptions:
        nb.addException(p1, p2, q, sigma, eps)
    for p1, p2, q, sigma, eps in ligand_exceptions(lig_system):
        nb.addException(p1 + offset, p2 + offset, q, sigma, eps)

    system.addForce(nb)
    system.addForce(gb)
    clone_bonded_forces(lig_system, system, offset)
    return system


def build_ligand_only(lig_system, lig_params, lig_symbols):
    system = openmm.System()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    gb = openmm.GBSAOBCForce()
    gb.setNonbondedMethod(openmm.GBSAOBCForce.NoCutoff)
    for i, ((q, s, e), sym) in enumerate(zip(lig_params, lig_symbols)):
        system.addParticle(lig_system.getParticleMass(i))
        nb.addParticle(q, s, e)
        r, sc = gb_params(sym)
        gb.addParticle(q, r, sc)
    for p1, p2, q, sigma, eps in ligand_exceptions(lig_system):
        nb.addException(p1, p2, q, sigma, eps)
    system.addForce(nb)
    system.addForce(gb)
    clone_bonded_forces(lig_system, system, 0)
    return system


# ---------------------------------------------------------------------------
# Per-compound driver
# ---------------------------------------------------------------------------
_POCKETS: dict[str, Pocket] = {}


def get_pocket(target: str) -> Pocket:
    if target not in _POCKETS:
        _POCKETS[target] = Pocket(target)
    return _POCKETS[target]


def score_pose(target: str, name: str, molblock: str) -> dict:
    t0 = time.perf_counter()
    result = {"target": target, "compound_id": name, "ok": False, "error": ""}
    try:
        mol = Chem.MolFromMolBlock(molblock, removeHs=False)
        if mol is None:
            raise ValueError("RDKit could not parse the docked pose")
        mol = Chem.AddHs(mol, addCoords=True)
        Chem.SanitizeMol(mol)

        pocket = get_pocket(target)
        lig_system, lig_params, lig_symbols = parameterise_ligand(mol)

        conf = mol.GetConformer()
        lig_pos_nm = np.asarray(conf.GetPositions()) / 10.0
        complex_pos = np.vstack([pocket.positions_nm, lig_pos_nm])

        system = build_complex(pocket, lig_system, lig_params, lig_symbols)
        integrator = openmm.VerletIntegrator(0.001)
        context = make_context(system, integrator)
        context.setPositions(unit.Quantity(complex_pos, unit.nanometer))
        e_before = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
        LocalEnergyMinimizer.minimize(context, maxIterations=MIN_ITERATIONS)
        state = context.getState(getEnergy=True, getPositions=True)
        e_complex = state.getPotentialEnergy().value_in_unit(KJ)
        minimized = np.asarray(state.getPositions().value_in_unit(unit.nanometer))
        lig_min = minimized[pocket.n_atoms:]
        del context, integrator

        lig_only = build_ligand_only(lig_system, lig_params, lig_symbols)
        e_ligand = single_point(lig_only, lig_min)

        dg = (e_complex - pocket.energy - e_ligand) / 4.184  # kJ -> kcal/mol
        rmsd = float(np.sqrt(((lig_min - lig_pos_nm) ** 2).sum(axis=1).mean()) * 10.0)
        if not np.isfinite([dg, rmsd, e_complex, e_ligand, pocket.energy, e_before]).all():
            raise ValueError("Non-finite MM-GBSA energy or minimized coordinates")

        result.update(
            ok=True,
            dg_gbsa=round(dg, 3),
            e_complex_kj=round(e_complex, 2),
            e_ligand_kj=round(e_ligand, 2),
            e_pocket_kj=round(pocket.energy, 2),
            relax_kj=round(e_before - e_complex, 2),
            min_rmsd_ang=round(rmsd, 3),
            n_ligand_atoms=mol.GetNumAtoms(),
        )
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"[:300]
        if os.environ.get("MMGBSA_TRACE"):
            traceback.print_exc()
    result["seconds"] = round(time.perf_counter() - t0, 2)
    return result


def _worker(job):
    return score_pose(*job)


# ---------------------------------------------------------------------------
# Batch orchestration
# ---------------------------------------------------------------------------
def load_jobs(limit: int | None = None) -> list[tuple[str, str, str]]:
    import pandas as pd

    batches = pd.read_csv(RESULTS / "batches.csv")
    jobs: list[tuple[str, str, str]] = []
    for target, grp in batches.groupby("target"):
        wanted = set(grp["compound_id"])
        text = (WORK / target / "poses_top.sdf").read_text()
        for record in text.split("$$$$\n"):
            if not record.strip():
                continue
            name = record.lstrip().splitlines()[0].strip()
            if name in wanted:
                jobs.append((target, name, record))
    # Truncation happens after every target has contributed; applying it inside
    # the loop would silently keep only the first target's compounds.
    if limit:
        jobs = jobs[:limit]
    return jobs


def main() -> None:
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])

    import pandas as pd

    jobs = load_jobs(limit)
    out_path = RESULTS / "mmgbsa.csv"

    # Resume: poses already scored successfully are not redone. This stage runs
    # for hours, and targets finish docking at different times, so it is normal
    # to run it once per target and extend the same table. Failed rows are
    # retried, since a failure may have been an environment problem.
    rows: list[dict] = []
    if out_path.exists():
        prev = pd.read_csv(out_path).to_dict("records")
        rows = prev
        done = {
            (r["target"], r["compound_id"]) for r in prev
            if str(r.get("ok")).strip().lower() in ("true", "1")
        }
        before = len(jobs)
        jobs = [j for j in jobs if (j[0], j[1]) not in done]
        print(f"resuming: {len(done)} poses already scored, "
              f"{before - len(jobs)} of this run's jobs skipped", flush=True)

    print(f"{len(jobs)} poses to rescore with MM-GBSA", flush=True)
    if not jobs:
        print("nothing to do")
        return

    # Each result is appended and flushed as it arrives rather than written in
    # one block at the end. A pose takes ~40 s and a full run is hours long, so
    # losing the table to an interruption (this machine sleeps on battery) would
    # be expensive. Combined with the resume logic above, a killed run costs at
    # most the poses still in flight.
    is_new = not out_path.exists()
    fh = open(out_path, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
    if is_new:
        writer.writeheader()
        fh.flush()

    t0 = time.perf_counter()
    new_rows: list[dict] = []
    try:
        with Pool(N_WORKERS) as pool:
            for i, row in enumerate(pool.imap_unordered(_worker, jobs, chunksize=1), 1):
                writer.writerow(row)
                fh.flush()
                new_rows.append(row)
                if i % 25 == 0:
                    n_ok = sum(1 for r in new_rows if r["ok"])
                    rate = (time.perf_counter() - t0) / i
                    eta = (len(jobs) - i) * rate / 60
                    print(f"  {i}/{len(jobs)} done, {n_ok} ok, "
                          f"{rate:.1f}s/pose, ETA {eta:.0f} min", flush=True)
    finally:
        fh.close()

    wall = time.perf_counter() - t0
    core_seconds = sum(r["seconds"] for r in new_rows)
    n_ok = sum(1 for r in new_rows if r["ok"])
    print(f"\n{n_ok}/{len(new_rows)} succeeded this run; wall {wall/60:.1f} min, "
          f"{core_seconds/3600:.2f} core-h -> {out_path}")

    cost_path = RESULTS / "mmgbsa_cost.json"
    prev_cost = json.loads(cost_path.read_text()) if cost_path.exists() else {}
    cost_path.write_text(json.dumps({
        "n_poses": prev_cost.get("n_poses", 0) + len(new_rows),
        "n_ok": prev_cost.get("n_ok", 0) + n_ok,
        "core_seconds": round(prev_cost.get("core_seconds", 0) + core_seconds, 1),
        "wall_seconds": round(prev_cost.get("wall_seconds", 0) + wall, 1),
    }, indent=2))

    if n_ok < len(new_rows):
        from collections import Counter
        errs = Counter(r["error"].split(":")[0] for r in new_rows if not r["ok"])
        print("failure modes:", dict(errs))


if __name__ == "__main__":
    main()
