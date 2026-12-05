"""Shared configuration for the disagreement-weighted compute allocation study.

All paths are resolved relative to the repository root so every stage can be run
from anywhere. Randomness is funnelled through SEED so the whole pipeline is
reproducible from a cold checkout.
"""
from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dude"
WORK = Path(os.environ.get("DD_WORK_DIR", str(ROOT / "work"))).resolve()
RESULTS = Path(os.environ.get("DD_RESULTS_DIR", str(ROOT / "results"))).resolve()
FIGURES = Path(os.environ.get("DD_FIGURES_DIR", str(ROOT / "figures"))).resolve()

for _d in (WORK, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 20261201


def stamp_machine(record: dict) -> dict:
    """Tag a cost record with the host that produced it.

    Core-seconds from different CPUs are not interchangeable, and the cluster
    extension merges records from several machines into one ledger. Without
    this tag a pooled core-hour figure silently mixes architectures and looks
    like a measurement rather than an artifact. scripts/merge_costs.py warns
    when a ledger ends up holding more than one value here.
    """
    record.setdefault("machine", platform.node() or "unknown")
    return record


def cost_path(stem: str) -> Path:
    """Where a stage writes its CPU-cost ledger.

    Under a batch scheduler several targets run as concurrent array tasks out
    of one shared directory. Each stage's cost ledger is updated by a
    read-modify-write, so concurrent tasks would silently drop each other's
    records - and those core-seconds are the denominator of the headline
    metric, so losing them is not recoverable from the result files. Cluster
    jobs therefore set DD_COST_SHARD to their target name and get a private
    file; scripts/merge_costs.py folds the shards back into the shared ledger
    afterwards. Unset, as it is for local runs, behaviour is unchanged.
    """
    shard = os.environ.get("DD_COST_SHARD", "").strip()
    return RESULTS / (f"{stem}_{shard}.json" if shard else f"{stem}.json")


# smina lives in the conda environment's Library/bin on Windows. Locate it from
# the running interpreter rather than CONDA_PREFIX, which is only set when the
# environment has been "activated" and is absent when the env python is invoked
# by its absolute path (as the background job runners do).
def _find_smina() -> str:
    candidates = [
        Path(sys.executable).parent / "Library" / "bin" / "smina.exe",
        Path(sys.executable).parent / "bin" / "smina",
        Path(sys.executable).parent / "smina",
        Path(os.environ.get("CONDA_PREFIX", "")) / "Library" / "bin" / "smina.exe",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    found = shutil.which("smina")
    if found:
        return found
    # Analysis, packaging and tests need no docking executable. A docking
    # subprocess reports a missing executable when that stage is requested.
    return "smina"


SMINA = _find_smina()

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
# Three DUD-E targets spanning protein family and docking difficulty:
#   cdk2  - CDK2 kinase, ATP site, hydrophobic hinge binder, docking-friendly
#   aa2ar - adenosine A2a receptor, class A GPCR, buried orthosteric pocket
#   ampc  - AmpC beta-lactamase, small polar actives, notoriously hard to enrich
# Ordered smallest first: docking is the long pole, and finishing one target
# completely is worth more than three half-finished ones if time runs out.
#
# Library size is set by the compute budget, not by DUD-E. Measured throughput
# on 8 cores is roughly two minutes per compound at exhaustiveness 8, so the
# full DUD-E decoy sets (28k-31k compounds per target) are far out of reach.
# Every active is kept and the decoys are subsampled, which raises the hit rate
# to about 8% against DUD-E's native ~2%. That inflation is reported with the
# results: it makes absolute enrichment factors optimistic, but it applies
# identically to all four selection rules, which are what the study compares.
# The three targets the local study runs. ampc keeps only 48 actives because
# that is all DUD-E provides for it.
DEFAULT_TARGETS = {
    "ampc": dict(n_actives=48, n_decoys=1152),
    "cdk2": dict(n_actives=100, n_decoys=1150),
    "aa2ar": dict(n_actives=100, n_decoys=1150),
}

# Per-target budget for any target added later: every active DUD-E offers, up
# to 100, and decoys to fill a library of about 1250. Keeping the library size
# fixed across targets is what makes their hit rates comparable.
STANDARD_SPEC = dict(n_actives=100, n_decoys=1150)

# Additional DUD-E targets for the cluster extension, chosen to spread across
# protein families so the mechanism can be tested rather than just observed:
# whether disagreement-weighting helps is predicted by how much signal the
# consensus score carries on that target, so the set needs targets where
# consensus should range from excellent to useless.
#
#   egfr  - EGFR kinase, ATP site
#   hivpr - HIV-1 protease, aspartic protease
#   fa10  - factor Xa, serine protease
#   adrb2 - beta-2 adrenergic receptor, class A GPCR
#   pparg - PPAR-gamma, nuclear receptor, large lipophilic pocket
#   ada   - adenosine deaminase, zinc metalloenzyme
EXTENSION_TARGETS = ["egfr", "hivpr", "fa10", "adrb2", "pparg", "ada"]

# The active target set, overridable from the environment so a cluster job can
# run a different set without editing this file:
#
#   DD_TARGETS=egfr,hivpr python -m src.dock
#
# A target not listed above still works; it picks up STANDARD_SPEC, so any DUD-E
# code can be added just by naming it here.
def _resolve_targets() -> dict:
    requested = os.environ.get("DD_TARGETS", "").strip()
    if not requested:
        return dict(DEFAULT_TARGETS)
    names = [t.strip().lower() for t in requested.replace(";", ",").split(",") if t.strip()]
    if not names:
        raise ValueError("DD_TARGETS was set but parsed to no target names")
    return {n: dict(DEFAULT_TARGETS.get(n, STANDARD_SPEC)) for n in names}


TARGETS = _resolve_targets()

# ---------------------------------------------------------------------------
# Docking
# ---------------------------------------------------------------------------
# Worker count for the parallel stages.
#
# os.cpu_count() reports every core on the machine, which is wrong under a
# batch scheduler: a Slurm task allocated 16 cores on a 64-core node would
# start 64 workers and oversubscribe its own allocation 4x, slowing itself down
# and stealing from co-scheduled jobs. Prefer what the scheduler granted.
def _n_workers() -> int:
    for var in ("DD_N_WORKERS", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        value = os.environ.get(var, "")
        if value.isdigit() and int(value) > 0:
            return int(value)
    return os.cpu_count() or 4


N_WORKERS = _n_workers()

EXHAUSTIVENESS = 8
NUM_MODES = 9
AUTOBOX_ADD = 4.0

# The five scoring functions. All are smina built-ins, which keeps the cheap
# tier a single dependency. Note in the report that these are all derived from
# the AutoDock Vina functional family, so their disagreement is a *lower bound*
# on what a more heterogeneous ensemble would show.
SCORING_FUNCTIONS = [
    "vina",
    "vinardo",
    "ad4_scoring",
    "dkoes_scoring",
    "dkoes_fast",
]

# ---------------------------------------------------------------------------
# Batch selection
# ---------------------------------------------------------------------------
BATCH_SIZE = 100          # compounds escalated to the expensive tier, per rule
SCAFFOLD_CAP = 2          # max compounds per Murcko scaffold in the filtered rule

# The "high mean and high variance" rule needs a threshold for what counts as
# high mean, and that threshold is arbitrary. Both settings are run so the
# sensitivity is measured rather than assumed: a lenient filter lets the rule
# drift toward picking merely-contentious mediocre compounds, while a strict
# one collapses it back toward plain consensus. Batch size is identical either
# way, so the equal-compute comparison is unaffected.
DISAGREEMENT_PREFILTERS = {
    "disagreement": 0.50,
    "disagreement_strict": 0.25,
}

SELECTION_RULES = [
    "random",
    "consensus",
    "consensus_scaffold",
    "disagreement",
    "disagreement_strict",
]

# ---------------------------------------------------------------------------
# Expensive tier (OpenMM minimisation + GB/SA rescoring)
# ---------------------------------------------------------------------------
# Residues with any atom within POCKET_RADIUS of any crystal-ligand atom are
# retained as a rigid pocket; whole residues are kept so each fragment carries
# an integer formal charge.
POCKET_RADIUS = 12.0      # angstrom
MIN_ITERATIONS = 500      # LocalEnergyMinimizer iterations for the ligand
OPENFF_FORCEFIELDS = (
    "openff_unconstrained-2.2.0.offxml",
    "openff_unconstrained-2.1.0.offxml",
    "openff-2.2.0.offxml",
    "openff-2.1.0.offxml",
)
LIGAND_CHARGE_METHODS = ("mmff94", "gasteiger")
