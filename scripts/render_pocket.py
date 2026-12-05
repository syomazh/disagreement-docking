"""Render Figure 1 of this project's report: a docked AmpC ligand in its pocket.

This script was written specifically for the disagreement-docking project and has
no starter-code origin. It uses a fixed-width PDB parser, RDKit ligand geometry,
and a PCA projection; it does not require a molecular-viewer dependency.
"""

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from rdkit import Chem


ELEMENT_COLORS = {
    "C": "#2b2b2b",
    "N": "#2060c0",
    "O": "#c02020",
    "S": "#c8a000",
    "F": "#1f9d55",
    "CL": "#1f9d55",
    "BR": "#1f9d55",
    "I": "#1f9d55",
}


@dataclass(frozen=True)
class ReceptorAtom:
    name: str
    element: str
    xyz: np.ndarray


@dataclass
class Residue:
    name: str
    number: int
    chain: str
    atoms: list

    @property
    def label(self):
        return f"{self.name}{self.number}"


def parse_args():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="ampc")
    parser.add_argument("--compound", default="211", type=str)
    parser.add_argument("--out", default="writeup/figures/fig_pocket_ampc.png")
    parser.add_argument("--cutoff", default=8.0, type=float)
    args = parser.parse_args()
    args.out = Path(args.out)
    if not args.out.is_absolute():
        args.out = repo_root / args.out
    return args


def element_from_pdb(line):
    element = line[76:78].strip()
    if not element:
        element = "".join(char for char in line[12:16] if char.isalpha())[:2]
    return element.upper()


def read_receptor(path):
    """Parse ATOM records with fixed-width slices, omitting hydrogens."""
    residues = OrderedDict()
    with path.open("r", encoding="ascii") as handle:
        for line in handle:
            if not line.startswith("ATOM  "):
                continue
            element = element_from_pdb(line)
            if element in {"H", "D"}:
                continue
            key = (line[21], int(line[22:26]), line[26])
            if key not in residues:
                residues[key] = Residue(
                    name=line[17:20].strip(),
                    number=key[1],
                    chain=key[0],
                    atoms=[],
                )
            residues[key].atoms.append(
                ReceptorAtom(
                    name=line[12:16].strip(),
                    element=element,
                    xyz=np.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                    ),
                )
            )
    if not residues:
        raise ValueError(f"No ATOM records found in {path}")
    return list(residues.values())


def read_ligand(path, compound):
    for mol in Chem.SDMolSupplier(str(path), removeHs=False):
        if mol is None or not mol.HasProp("_Name"):
            continue
        if mol.GetProp("_Name") == compound:
            atoms = {}
            conformer = mol.GetConformer()
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 1:
                    continue
                point = conformer.GetAtomPosition(atom.GetIdx())
                atoms[atom.GetIdx()] = (
                    atom.GetSymbol().upper(),
                    np.array([point.x, point.y, point.z]),
                )
            if not atoms:
                raise ValueError(f"Compound {compound} has no heavy atoms")
            return mol, atoms
    raise ValueError(f"Compound {compound!r} not found in {path}")


def ligand_distances(atoms_xyz, ligand_xyz):
    return np.linalg.norm(atoms_xyz[:, None, :] - ligand_xyz[None, :, :], axis=2)


def project(coords, centre, components):
    return (np.asarray(coords) - centre) @ components.T


def element_color(element):
    return ELEMENT_COLORS.get(element, "#8e44ad")


def render_figure(residues, pocket, distances, ligand_atoms, mol, output):
    ligand_xyz = np.array([xyz for _, xyz in ligand_atoms.values()])
    # Orient on the ligand alone and centre on it, so the molecule lies in the
    # viewing plane at full extent instead of being seen end-on. Including the
    # pocket in the PCA lets 47 residues outvote the 24 atoms the figure is about.
    centre = ligand_xyz.mean(axis=0)
    _, _, components = np.linalg.svd(ligand_xyz - centre, full_matrices=False)

    ca_xyz = np.array(
        [
            next(atom.xyz for atom in residue.atoms if atom.name == "CA")
            for residue in residues
            if any(atom.name == "CA" for atom in residue.atoms)
        ]
    )
    ca_projection = project(ca_xyz, centre, components)
    backbone_order = np.argsort(
        (ca_projection[:-1, 2] + ca_projection[1:, 2]) / 2, kind="stable"
    )
    backbone_segments = np.stack([ca_projection[:-1, :2], ca_projection[1:, :2]], axis=1)
    backbone = LineCollection(
        backbone_segments[backbone_order],
        colors="#cccccc",
        linewidths=0.8,
        alpha=0.5,
        zorder=1,
    )

    receptor_bonds = []
    residue_order = {id(residue): index for index, residue in enumerate(residues)}
    for residue_index, residue in enumerate(pocket):
        has_next_residue = (
            residue_index + 1 < len(pocket)
            and residue_order[id(pocket[residue_index + 1])]
            == residue_order[id(residue)] + 1
        )
        for atom_index, atom_a in enumerate(residue.atoms):
            candidates = list(residue.atoms[atom_index + 1 :])
            if has_next_residue:
                candidates.extend(pocket[residue_index + 1].atoms)
            xyz_a = atom_a.xyz
            projected_a = project(xyz_a, centre, components)
            for atom_b in candidates:
                if np.linalg.norm(xyz_a - atom_b.xyz) >= 1.9:
                    continue
                projected_b = project(atom_b.xyz, centre, components)
                receptor_bonds.append(
                    (float((projected_a[2] + projected_b[2]) / 2),
                     np.array([projected_a[:2], projected_b[:2]]))
                )
    receptor_bonds.sort(key=lambda bond: bond[0])
    pocket_sticks = LineCollection(
        [segment for _, segment in receptor_bonds],
        colors="#8d9aa8",
        linewidths=1.1,
        alpha=0.6,
        zorder=2,
    )

    ligand_sticks = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if begin not in ligand_atoms or end not in ligand_atoms:
            continue
        element_a, xyz_a = ligand_atoms[begin]
        element_b, xyz_b = ligand_atoms[end]
        projected_a = project(xyz_a, centre, components)
        projected_b = project(xyz_b, centre, components)
        midpoint = (xyz_a + xyz_b) / 2
        projected_midpoint = project(midpoint, centre, components)
        ligand_sticks.extend(
            [
                (float((projected_a[2] + projected_midpoint[2]) / 2),
                 np.array([projected_a[:2], projected_midpoint[:2]]),
                 element_color(element_a)),
                (float((projected_midpoint[2] + projected_b[2]) / 2),
                 np.array([projected_midpoint[:2], projected_b[:2]]),
                 element_color(element_b)),
            ]
        )
    ligand_sticks.sort(key=lambda bond: bond[0])

    fig, ax = plt.subplots(figsize=(5.4, 4.6), facecolor="white")
    ax.set_facecolor("white")
    ax.add_collection(backbone)
    ax.add_collection(pocket_sticks)
    ax.add_collection(
        LineCollection(
            [segment for _, segment, _ in ligand_sticks],
            colors=[color for _, _, color in ligand_sticks],
            linewidths=4.2,
            capstyle="round",
            zorder=3,
        )
    )

    # Frame the ligand, not the whole protein: a square window around the
    # molecule plus enough pocket to show it is enclosed.
    ligand_2d = project(ligand_xyz, centre, components)[:, :2]
    half_window = float(np.abs(ligand_2d).max()) + 6.5

    # Labels on a ring, spread by angle, with leader lines. Placing text at the
    # residue itself made the four labels overlap into an unreadable smear.
    nearest = np.argsort(distances, kind="stable")[:4]
    anchors = []
    for pocket_index in nearest:
        residue = pocket[pocket_index]
        centroid = np.mean([atom.xyz for atom in residue.atoms], axis=0)
        anchors.append((residue.label, project(centroid, centre, components)[:2]))

    angles = np.array([np.arctan2(xy[1], xy[0]) for _, xy in anchors])
    order = np.argsort(angles)
    spread = angles[order].copy()
    min_separation = 0.62
    for i in range(1, len(spread)):
        if spread[i] - spread[i - 1] < min_separation:
            spread[i] = spread[i - 1] + min_separation
    placed = dict(zip(order.tolist(), spread.tolist()))

    radius = half_window * 0.88
    for index, (label, anchor_xy) in enumerate(anchors):
        theta = placed[index]
        label_xy = np.array([radius * np.cos(theta), radius * np.sin(theta)])
        ax.plot(
            [anchor_xy[0], label_xy[0]],
            [anchor_xy[1], label_xy[1]],
            color="#b0b0b0",
            linewidth=0.6,
            zorder=4,
        )
        ax.text(
            label_xy[0],
            label_xy[1],
            label,
            fontsize=7.5,
            color="#333333",
            ha="center",
            va="center",
            zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5),
        )

    ax.set_aspect("equal")
    ax.set_xlim(-half_window, half_window)
    ax.set_ylim(-half_window, half_window)
    ax.set_axis_off()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    target_dir = repo_root / "work" / args.target
    residues = read_receptor(target_dir / "receptor_prep.pdb")
    mol, ligand_atoms = read_ligand(target_dir / "poses_top.sdf", args.compound)
    ligand_xyz = np.array([xyz for _, xyz in ligand_atoms.values()])

    all_xyz = np.concatenate(
        [np.array([atom.xyz for atom in residue.atoms]) for residue in residues]
    )
    receptor_minimum = float(ligand_distances(all_xyz, ligand_xyz).min())

    distances = np.array(
        [
            ligand_distances(
                np.array([atom.xyz for atom in residue.atoms]), ligand_xyz
            ).min()
            for residue in residues
        ]
    )
    pocket_indices = np.flatnonzero(distances <= args.cutoff)
    pocket = [residues[index] for index in pocket_indices]
    pocket_distances = distances[pocket_indices]
    order = np.argsort(pocket_distances, kind="stable")
    nearest = [pocket[index].label for index in order[:5]]

    render_figure(residues, pocket, pocket_distances, ligand_atoms, mol, args.out)
    print(f"Pocket residues: {len(pocket)}")
    print(f"Five nearest residues: {', '.join(nearest)}")
    print(f"Minimum ligand-receptor heavy-atom distance: {receptor_minimum:.3f} Angstrom")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
