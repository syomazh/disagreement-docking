"""Receptor preparation that survives Amber14 template matching.

Why this is not a two-line PDBFixer call
----------------------------------------
The DUD-E receptors are pre-processed files with no SEQRES header, only polar
hydrogens under nonstandard names (``HN``, ``HNZ1``), and an ``OXT`` atom placed
at every crystallographic chain break rather than only at the true C-terminus.
Handed to OpenMM as-is, two things go wrong:

  * residues are numbered consecutively across a break, so OpenMM bonds the
    C of the last modelled residue to the N of the first residue after the gap.
    The capped residue then matches the C-terminal template but carries one
    external bond too many, and Amber14 refuses it (seen for cdk2 GLU12).
  * the residue after a break looks N-terminal but only carries the single
    ``HN`` hydrogen, so it matches NARG/NGLU while missing two hydrogens
    (seen for ampc ARG10).

So the topology is rebuilt from scratch: hydrogens and OXT atoms are dropped,
chains are split wherever the backbone C-N distance exceeds a peptide bond,
standard bonds and disulfides are re-derived from geometry, and only then are
missing heavy atoms and hydrogens added back. Each break becomes an honest pair
of charged termini; the alternative (bonding across a gap) is worse chemistry.
Breaks close to the ligand site are reported, because charged caps near the
pocket would bias the electrostatics of the MM-GBSA stage.

Run:  python -m src.receptor [--force]
"""
from __future__ import annotations

import string
import sys
import tempfile
from pathlib import Path

import numpy as np
from openmm import unit
from openmm.app import ForceField, Modeller, NoCutoff, PDBFile, Topology
from openmm.app.element import hydrogen
from pdbfixer import PDBFixer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA, TARGETS, WORK  # noqa: E402
from src.utils import site_center  # noqa: E402

FORCEFIELD_FILES = ("amber14-all.xml",)

# The DUD-E receptors were prepared with a DOCK/AMBER pipeline that renames some
# residues. PDBFixer treats any unrecognised name as a heterogen and deletes it,
# which silently punches holes in the protein: deleting ampc's ALB318 and GLZ320
# is what stranded THR319 as an unmodellable single-residue fragment 4.4 A from
# the binding site. Every alias below was confirmed by checking that its heavy
# atom set is exactly that of the standard residue it maps to.
RESIDUE_ALIASES = {
    "LEV": "LEU",   # cdk2
    "ALB": "ALA",   # ampc
    "ASM": "ASN",   # ampc
    "GLZ": "GLY",   # ampc
    "SEM": "SER",   # ampc
    "TYM": "TYR",   # ampc
    "WAU": "HOH",   # ampc; a water, correctly removed downstream
}

STANDARD_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "LYN", "HOH", "WAT",
}
PEPTIDE_BOND_MAX = 0.20      # nm; a real C-N bond is ~0.133 nm
NEAR_SITE_WARN = 10.0        # angstrom
MIN_CHAIN_RESIDUES = 3       # shorter segments are unmodellable orphans
CHAIN_IDS = string.ascii_uppercase + string.ascii_lowercase + string.digits


def normalize_residue_names(src: Path, dst: Path) -> tuple[dict[str, int], set[str]]:
    """Rewrite DOCK-style residue aliases to standard names.

    Returns the per-alias substitution counts and any nonstandard names that
    were left untouched, so an unrecognised residue is reported rather than
    quietly deleted later.
    """
    applied: dict[str, int] = {}
    unknown: set[str] = set()
    out_lines = []
    for line in src.read_text().splitlines(keepends=True):
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 20:
            name = line[17:20].strip()
            if name in RESIDUE_ALIASES:
                new = RESIDUE_ALIASES[name]
                line = line[:17] + f"{new:>3}" + line[20:]
                applied[name] = applied.get(name, 0) + 1
            elif name not in STANDARD_RESIDUES:
                unknown.add(name)
        out_lines.append(line)
    dst.write_text("".join(out_lines))
    return applied, unknown


def rebuild_topology(topology: Topology, positions, center_ang: np.ndarray | None = None):
    """Strip H/OXT, split chains at genuine backbone breaks, drop orphan fragments.

    Splitting at every break can leave one- or two-residue islands where only
    scattered residues of a disordered loop were resolved (ampc has residues
    149, 151 and 153 with their neighbours missing). An isolated residue is
    both N- and C-terminal at once, which no standard Amber template covers, so
    such fragments are removed. Their distance to the ligand site is reported:
    if a dropped fragment lined the pocket we would need to model it instead.
    """
    pos_nm = np.asarray(positions.value_in_unit(unit.nanometer))

    # Pass 1: assign each residue to a contiguous backbone segment.
    segments: list[list] = []
    n_splits = 0
    for chain in topology.chains():
        current: list = []
        prev_c_index = None
        for res in chain.residues():
            by_name = {a.name: a for a in res.atoms()}
            n_atom = by_name.get("N")
            if prev_c_index is not None:
                broken = n_atom is None
                if not broken:
                    d = float(np.linalg.norm(pos_nm[n_atom.index] - pos_nm[prev_c_index]))
                    broken = d > PEPTIDE_BOND_MAX
                if broken:
                    n_splits += 1
                    segments.append(current)
                    current = []
            current.append(res)
            prev_c_index = by_name["C"].index if "C" in by_name else None
        if current:
            segments.append(current)

    keep = [s for s in segments if len(s) >= MIN_CHAIN_RESIDUES]
    dropped = [s for s in segments if len(s) < MIN_CHAIN_RESIDUES]
    dropped_info = []
    for seg in dropped:
        ids = [r.id for r in seg]
        dist = None
        if center_ang is not None:
            pos_ang = pos_nm * 10.0
            coords = np.array([pos_ang[a.index] for r in seg for a in r.atoms()])
            dist = float(np.linalg.norm(coords - center_ang, axis=1).min())
        dropped_info.append((ids, dist))

    # Pass 2: build the cleaned topology from the surviving segments.
    new_top = Topology()
    new_pos: list[np.ndarray] = []
    for i, seg in enumerate(keep):
        new_chain = new_top.addChain(CHAIN_IDS[i % len(CHAIN_IDS)])
        for res in seg:
            new_res = new_top.addResidue(res.name, new_chain, res.id)
            for atom in res.atoms():
                if atom.element is hydrogen or atom.name == "OXT":
                    continue
                new_top.addAtom(atom.name, atom.element, new_res)
                new_pos.append(pos_nm[atom.index])

    quantity = unit.Quantity(np.asarray(new_pos), unit.nanometer)
    new_top.createStandardBonds()
    new_top.createDisulfideBonds(quantity)
    return new_top, quantity, n_splits, dropped_info


def report_breaks_near_site(topology, positions, center_ang: np.ndarray) -> int:
    """Count artificial chain termini within NEAR_SITE_WARN of the ligand site."""
    pos_ang = np.asarray(positions.value_in_unit(unit.angstrom))
    near = 0
    for chain in topology.chains():
        residues = list(chain.residues())
        if not residues:
            continue
        for res in (residues[0], residues[-1]):
            ca = next((a for a in res.atoms() if a.name == "CA"), None)
            if ca is None:
                continue
            if float(np.linalg.norm(pos_ang[ca.index] - center_ang)) < NEAR_SITE_WARN:
                near += 1
    return near


def build(target: str, force: bool = False) -> bool:
    src = DATA / target / "receptor.pdb"
    outdir = WORK / target
    outdir.mkdir(parents=True, exist_ok=True)
    dst = outdir / "receptor_prep.pdb"

    if dst.exists() and not force:
        print(f"[{target}] receptor_prep.pdb exists; pass --force to rebuild")
        return True

    print(f"[{target}] preparing receptor")
    center = site_center(DATA / target / "crystal_ligand.mol2")

    normalized = outdir / "receptor_normalized.pdb"
    applied, unknown = normalize_residue_names(src, normalized)
    if applied:
        print(f"  residue aliases renamed: {applied}")
    if unknown:
        print(f"  WARNING: unrecognised residues left as-is (will be deleted): "
              f"{sorted(unknown)}")

    fixer = PDBFixer(filename=str(normalized))
    fixer.removeHeterogens(keepWater=False)

    clean_top, clean_pos, n_splits, dropped = rebuild_topology(
        fixer.topology, fixer.positions, center
    )
    print(f"  chain breaks found: {n_splits}; "
          f"chains after split: {len(list(clean_top.chains()))}")
    for ids, dist in dropped:
        where = f"{dist:.1f} A from site" if dist is not None else "distance unknown"
        marker = "  <-- NEAR SITE" if dist is not None and dist < NEAR_SITE_WARN else ""
        print(f"  dropped orphan fragment, residues {ids} ({where}){marker}")

    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "clean.pdb"
        with open(staged, "w") as fh:
            PDBFile.writeFile(clean_top, clean_pos, fh)

        fixer2 = PDBFixer(filename=str(staged))
        fixer2.findMissingResidues()
        fixer2.missingResidues = {}      # no SEQRES, so loop building is guesswork
        fixer2.findNonstandardResidues()
        fixer2.replaceNonstandardResidues()
        fixer2.findMissingAtoms()
        n_missing = sum(len(v) for v in fixer2.missingAtoms.values())
        fixer2.addMissingAtoms()
        print(f"  heavy atoms rebuilt: {n_missing} (plus terminal OXT)")

    forcefield = ForceField(*FORCEFIELD_FILES)
    modeller = Modeller(fixer2.topology, fixer2.positions)
    modeller.deleteWater()
    try:
        modeller.addHydrogens(forcefield, pH=7.4)
    except Exception as exc:
        print(f"  FAILED adding hydrogens: {str(exc)[:300]}")
        return False

    try:
        system = forcefield.createSystem(
            modeller.topology, nonbondedMethod=NoCutoff,
            constraints=None, rigidWater=False,
        )
    except Exception as exc:
        print(f"  FAILED to parameterise: {str(exc)[:300]}")
        return False

    near = report_breaks_near_site(modeller.topology, modeller.positions, center)
    if near:
        print(f"  NOTE: {near} chain termini within {NEAR_SITE_WARN:.0f} A of the site")

    with open(dst, "w") as fh:
        PDBFile.writeFile(modeller.topology, modeller.positions, fh)
    print(f"  OK: {system.getNumParticles()} atoms, "
          f"{len(list(modeller.topology.residues()))} residues -> {dst.name}")
    return True


def main() -> None:
    force = "--force" in sys.argv
    ok = {t: build(t, force=force) for t in TARGETS}
    print("\nsummary:", {k: ("ok" if v else "FAILED") for k, v in ok.items()})
    if not all(ok.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
