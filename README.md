# Disagreement-weighted compute allocation for docking

Structure-based virtual screening spends almost all of its compute on the
cheapest, least accurate step. This project asks whether *disagreement between
scoring functions* is a useful signal for deciding which compounds deserve the
expensive step.

A DUD-E library is docked once with smina, the resulting poses are rescored with
five scoring functions, and each compound gets a consensus score and a
disagreement score. Five selection rules then each choose a batch of the same
size, so every batch has the same nominal evaluation budget at the expensive tier, which is an
OpenMM minimisation plus GB/SA binding energy. The batches are compared on
actives recovered, chemotype diversity, and how often the expensive tier
overturns the cheap tier's ranking.

CS 279 final project, Autumn 2026.

**FarmShare setup:** run `powershell -NoProfile -File scripts/start_farmshare.ps1`
from the project folder. Enter credentials only at the SSH password/Duo prompts.
See [the FarmShare guide](farmshare/README.md). New cluster results are imported
and analyzed separately from the completed local study.

**Validation:** `python -m unittest tests.check_recovery -v`,
`python -m tests.check_select`, `python -m tests.check_analyze`, and
`python -m tests.check_mmgbsa ampc 2`.

Completed local results were backed up under `work/pre_fix_2026-12-03/` before
the recovery fixes. No repeat of the completed docking campaign is required.
MM-GBSA coverage is reported separately from selection hits: unsuccessful poses
must not be described as successful expensive-tier evaluations.

---

## What runs where

Everything runs locally on Windows in one conda environment. There is no
AmberTools and no GPU requirement, which is the main constraint that shaped the
method (see *Known approximations*).

### Setup

```powershell
conda create -y -n dock -c conda-forge python=3.11 rdkit openmm pdbfixer `
    numpy pandas scipy matplotlib tqdm requests smina
conda install -y -n dock -c conda-forge openff-toolkit-base openff-forcefields openff-interchange

# Required: repair the BLAS (see note below)
& "$env:USERPROFILE\miniforge3\envs\dock\python.exe" -m pip install `
    --force-reinstall --no-deps --only-binary=:all: "numpy==1.26.4"
```

**The BLAS repair is not optional.** Installing `openff-interchange` pulls in
PyTorch, which pulls in MKL. The MKL build that lands (2026.2.1) ships
version-3 runtime libraries (`mkl_core.3.dll`), while the `libblas` shim
delay-loads the version-2 names (`mkl_rt.2.dll`). Nothing warns about this at
install time. The mismatch surfaces later as a *hard interpreter crash* - exit
code `0xC06D007F`, no Python traceback - on any matrix product: `numpy.corrcoef`,
`numpy.cov`, the `@` operator, `scipy.stats.spearmanr`, and every matplotlib
figure, since matplotlib multiplies affine transform matrices. Reinstalling
numpy from PyPI replaces the conda build with a wheel that bundles its own
OpenBLAS and sidesteps MKL entirely. The version is pinned to `1.26.4` to match
the ABI the conda-forge RDKit build expects.

Verify the environment before running anything long:

```powershell
& $py -c "import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; print(np.corrcoef([1.,2,3],[3.,2,1])[0,1])"
```

### Data

DUD-E files for the three targets are fetched once into `data/dude/<target>/`:

```powershell
powershell -File scripts/fetch_data.ps1
```

This downloads `receptor.pdb`, `crystal_ligand.mol2`, `actives_final.ism` and
`decoys_final.ism` for `ampc`, `cdk2` and `aa2ar` from <https://dude.docking.org>.

### Pipeline

Run the stages in order. Each is restartable and skips work that is already
done, so an interrupted docking run resumes where it stopped.

```powershell
$py = "$env:USERPROFILE\miniforge3\envs\dock\python.exe"
& $py -m src.receptor      # clean and protonate receptors, validate with Amber14
& $py -m src.prepare       # sample libraries, embed 3D conformers
& $py -m src.dock          # dock once with smina            (the long pole)
& $py -m src.rescore       # rescore fixed poses, 5 functions
& $py -m src.select        # consensus / disagreement, choose 5 batches
& $py -m src.mmgbsa        # expensive tier: OpenMM minimise + GB/SA
& $py -m src.analyze       # metrics, statistics, figures
```

Validation of the expensive tier:

```powershell
& $py -m tests.check_mmgbsa ampc 3
```

### Running long stages on a laptop

Docking takes hours, and two Windows behaviours quietly steal most of that
time. Start this alongside it:

```powershell
powershell -NoProfile -File scripts\unthrottle.ps1 -Hours 14
```

It does two things, both scoped to its own lifetime and reverting when it
exits. It asks Windows to stay awake, because a detached docking run is not
user activity and the machine otherwise sleeps through it. And it clears
background power throttling on each `smina` and `python` worker. Windows
classifies a process tree with no visible window as background work and parks
it on the efficiency cores: measured here, eight workers delivered **1.1 docked
ligands per minute throttled against 5.1 unthrottled**, a factor of 4.7, which
is the difference between this pipeline taking seven hours and taking thirty.
The hint is per process and is not inherited, and `src/dock.py` starts a fresh
`smina` for every chunk, so the script re-applies it in a loop.

To let the remaining stages run unattended once docking finishes:

```powershell
powershell -NoProfile -File scripts\finish_after_docking.ps1
```

**Throttling and sleep DO corrupt the cost metric, and must be excluded.**
Core-hours are the denominator of the headline result, so this matters more
than it looks. What `dock.py` records as `core_seconds` is the sum of per-chunk
*wall* times (`time.perf_counter` around `subprocess.run` in `dock_chunk`).
That equals core-seconds only while every worker holds a core continuously. It
does not when the machine sleeps or the OS throttles the process tree.

The damage is easy to see and easy to separate. Honest chunk-to-chunk variation
within a target is about 3x, driven by ligand size and flexibility: ampc's 32
chunks span 0.34-1.08 h. A chunk that slept through the night is an order of
magnitude out: cdk2's first eight chunks logged **15.6-16.4 h each** against
0.8-1.9 h for the other 24. Summed naively, cdk2's docking bill would read 161
core-h instead of roughly 43.

`scripts/reconstruct_cost.py` recovers the cost from chunk file timestamps
(creation time is when smina began writing, mtime when it finished), drops
chunks whose elapsed time exceeds 4x the target's median, and replaces them
with the mean of the chunks that ran uninterrupted - unbiased here because
`split_sdf` assigns molecules round-robin. The substitution is validated by
leave-k-out against ampc, whose true total is known: hiding 8 of 32 chunks
gives a mean error of -0.03% and a worst case near 10%.

Two practical consequences. Run `scripts/unthrottle.ps1` alongside any long
stage, so the measurement is valid in the first place. And treat
`wall_seconds` in `results/docking_cost.json` as unusable for anything -
`core_seconds` is the figure the analysis uses.

---

## Layout

| Path | What it is |
|---|---|
| `src/config.py` | every tunable: targets, library sizes, batch rules, cost settings |
| `src/receptor.py` | receptor cleanup; the DUD-E-specific fixes live here |
| `src/prepare.py` | library subsampling, properties, scaffolds, 3D embedding |
| `src/dock.py` | parallel smina docking, resumable, with CPU-time accounting |
| `src/rescore.py` | `--score_only` rescoring of fixed poses with 5 functions |
| `src/select.py` | rank transform, consensus, disagreement, the 5 batch rules |
| `src/mmgbsa.py` | rigid-pocket OpenMM minimisation and GB/SA binding energy |
| `src/analyze.py` | metrics, Fisher tests, confounder checks, figures |
| `tests/check_mmgbsa.py` | energy-scale and single-vs-double-precision checks |
| `scripts/unthrottle.ps1` | keeps long runs awake and off the efficiency cores |
| `scripts/reconstruct_cost.py` | recovers docking cost, excluding suspended chunks |
| `scripts/merge_costs.py` | folds per-target cost shards into the shared ledger |
| `farmshare/` | optional cluster extension: six more targets, docking only |
| `work/` | intermediates (not version controlled) |
| `results/`, `figures/` | outputs |

### Result tables worth knowing about

| File | What it answers |
| --- | --- |
| `metrics_pooled.csv` | actives and hit rate per rule, pooled over targets |
| `significance.csv` | Fisher exact tests of each rule against random |
| `confounders.csv` | is disagreement just molecular size in disguise? |
| `gbsa_enrichment.csv` | does the expensive tier rank actives above decoys? |
| `cost_model.csv` | per-tier unit costs and the cascade break-even |
| `overturn.csv` | how often the expensive tier reverses the cheap one |
| `docking_cost_raw.json` | every cost record ever written, before de-duplication |

---

## Reading `actives_per_core_h` correctly

This is the one number in the output that is easy to quote and wrong to quote
bare. The pooled table charges the whole shared cheap tier to every score-based
rule and charges random only its own batch's docking plus MM-GBSA, because a
random batch avoids docking the rest of the library. Read naked, it says random
beats consensus by about sixfold.

A random batch is not free, though, and an earlier version of this code costed
it as if it were. MM-GBSA minimises a pose that docking produced, so a random
batch must still dock its own 100 compounds; it only skips the other 1100.
Charging it GBSA alone overstated its actives-per-core-hour by about 16x.

That is an artifact of a **tier inversion**, not a result. In this setup docking
costs about 110 core-seconds per compound while the "expensive" MM-GBSA tier
costs about 7 core-seconds per pose, so the cheap tier is roughly 15x the more
expensive one. Docking runs a conformational search; this MM-GBSA only minimises
a pose docking already placed, in a rigid pocket, with implicit solvent and no
entropy term. Under those conditions skipping selection always wins on cost, and
would do so no matter how good the selection rule was.

So the cost question is not "which rule wins per core-hour" but "how expensive
must the second tier be before selection skill repays the screen". That is what
`cost_model.csv` reports: consensus overtakes random once the expensive tier
costs more than about 19 core-minutes per compound, which is ordinary for an
MM-GBSA with real MD sampling and far below the cost of FEP. The experiment is
valid as a comparison of selection rules at a **fixed expensive-tier budget**,
since every batch is exactly 100 compounds; it cannot on its own support a claim
about compute allocation efficiency.

## Method notes that matter

**The five scoring functions are rescored on a fixed pose.** Docking happens
once, with the `vina` scoring function; the top pose is then scored by `vina`,
`vinardo`, `ad4_scoring`, `dkoes_scoring` and `dkoes_fast` without re-sampling
geometry. Because all five see the identical geometry, the spread between them
measures *scoring* disagreement and not sampling noise.

**Scores are rank-transformed before being combined.** The five functions are on
different scales - two are in kcal/mol, the others are not - so a raw mean or
variance across them would largely measure unit mismatch. Each function is
converted to a within-target percentile rank, after which

* `consensus` = mean percentile rank across the five
* `disagreement` = standard deviation of those five percentile ranks

**The five batches are the same size**, so they have the same nominal number of
expensive-tier evaluations. Actual runtimes and successful evaluation counts
can differ; see the GBSA coverage columns in `metrics_by_rule.csv`.

**Random selection is costed two ways.** The shared-cost column charges the
whole library's docking and rescoring. The standalone column charges docking
only random's own batch plus its MM-GBSA evaluations; it skips the remaining
library and all five-function rescoring.

**The size confounder is tested, not assumed.** High-variance compounds could
simply be large flexible ones, which would make "disagreement" a molecular
weight filter in disguise. `src/analyze.py` reports the rank correlation of
disagreement with molecular weight, rotatable bonds, heavy atoms and clogP, and
plots the property distribution of each batch.

---

## Known approximations

These are deliberate, and are the first things to fix with more time or a Linux
machine.

1. **Ligand charges are MMFF94, not AM1-BCC.** AM1-BCC needs `sqm` from
   AmberTools, which has no Windows build. Ligand valence parameters are proper
   OpenFF Sage; only the charges are substituted.
2. **The receptor is rigid during minimisation.** This removes a large source of
   MM-GBSA ranking noise but means induced fit is not modelled at all.
3. **No entropy term and a single minimised structure, not an ensemble.** These
   are standard single-trajectory MM-GBSA simplifications; the numbers are
   usable for ranking, not as absolute binding free energies.
4. **The pocket is truncated** to whole residues within 12 A of the crystal
   ligand, so long-range electrostatics from the rest of the protein are
   missing.
5. **The five scoring functions are all from the AutoDock Vina family.** They
   are reparameterisations of related functional forms, so their disagreement is
   a *lower bound* on what a more heterogeneous ensemble (for example adding a
   machine-learned rescorer) would show.
6. **Decoys are subsampled**, raising the hit rate above DUD-E's native ratio.
   This inflates absolute enrichment but applies equally to all five rules.

DUD-E itself has well-documented analogue bias: decoys are property-matched but
topologically distinct from the actives, so any method that keys on gross
physicochemical properties looks better on DUD-E than it would on a real
library. That is exactly why the property-confounder check above is reported
alongside the headline numbers.

---

## Citation of tools and data

* DUD-E: Mysinger, Carchia, Irwin & Shoichet, *J. Med. Chem.* 55:6582 (2012).
* smina: Koes, Baumgartner & Camacho, *J. Chem. Inf. Model.* 53:1893 (2013).
* AutoDock Vina: Trott & Olson, *J. Comput. Chem.* 31:455 (2010).
* Vinardo: Quiroga & Villarreal, *PLoS ONE* 11:e0155183 (2016).
* OpenMM: Eastman et al., *PLoS Comput. Biol.* 13:e1005659 (2017).
* OpenFF Sage: Boothroyd et al., *J. Chem. Theory Comput.* 19:3251 (2023).
* RDKit: <https://www.rdkit.org>.
* PDBFixer: <https://github.com/openmm/pdbfixer>.
* OBC implicit solvent: Onufriev, Bashford & Case, *Proteins* 55:383 (2004).
