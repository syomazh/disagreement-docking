CS 279 final project -- code and data
Can Docking Score Disagreement Guide Further Evaluation?
Syoma Zharkov (SUNet ID: syoma)

Repository: https://github.com/syomazh/disagreement-docking
No starter code was used. Everything here was written for this project; see the
"AI Use" section of writeup.pdf for how AI tools were involved.


WHAT IS IN THIS ZIP
-------------------
src/                 the pipeline (one module per stage)
scripts/             helper scripts (data fetch, cost repair, report figures)
tests/               validation checks
farmshare/           Slurm cluster extension used for the six main targets
results/             outputs of the local study (AmpC, CDK2, A2A)
results_farmshare/   outputs of the six-target cluster study -- the numbers in
                     the report's Tables 1 and 2 come from here
figures/             figures from the local study
writeup/             writeup.tex, writeup.pdf, the report figures, and the
                     saved analysis outputs behind Table 2 and Figures 3-4
data/dude/           DUD-E input files (SMILES, receptors, crystal ligands)

The large .mol2.gz DUD-E files and the work/ intermediates are not included,
to keep the zip small. scripts/fetch_data.ps1 re-downloads them.


ENVIRONMENT
-----------
conda create -y -n dock -c conda-forge python=3.11 rdkit openmm pdbfixer \
    numpy pandas scipy matplotlib tqdm requests smina
conda install -y -n dock -c conda-forge openff-toolkit-base openff-forcefields \
    openff-interchange

Then repair the BLAS (required on Windows -- openff-interchange pulls in an MKL
build that crashes the interpreter on any matrix product, with no traceback):

  python -m pip install --force-reinstall --no-deps --only-binary=:all: \
      "numpy==1.26.4"

Versions used: Python 3.11, smina 2020.12.10 (AutoDock Vina 1.1.2),
RDKit 2023.09.6, OpenMM 8.6.1, NumPy 1.26.4, pandas 3.0.6, SciPy 1.17.1,
Matplotlib 3.11.2.


HOW TO RUN THE PIPELINE
-----------------------
Set $py to the environment's python, then run the stages in order. Each stage
is restartable and skips work that is already finished.

  $py = "$env:USERPROFILE\miniforge3\envs\dock\python.exe"

  powershell -File scripts/fetch_data.ps1   # download DUD-E inputs
  & $py -m src.receptor                     # clean and protonate receptors
  & $py -m src.prepare                      # sample libraries, embed 3D
  & $py -m src.dock                         # dock with smina (the long stage)
  & $py -m src.rescore                      # rescore fixed poses, 5 functions
  & $py -m src.select                       # consensus/disagreement, 5 batches
  & $py -m src.mmgbsa                       # OpenMM minimise + GB/SA
  & $py -m src.analyze                      # metrics, statistics, figures

Docking takes hours. Run this alongside it, or the cost numbers are wrong:

  powershell -NoProfile -File scripts/unthrottle.ps1 -Hours 14

It keeps the machine awake and off the efficiency cores. Without it, Windows
parks the workers and sleeps, which corrupts core-seconds (see the report).

For the six cluster targets, see farmshare/README.md.


HOW TO REPRODUCE THE REPORT
---------------------------
Table 2 and Figures 3-4, plus the diversity numbers:

  python scripts/report_story_checks.py --figures
  -> writeup/story_checks.json, writeup/figures/fig_trust_policy.png,
     writeup/figures/fig_chemistry_followup.png

Budget, per-target and tie checks (the "all 15 threshold/budget combinations"
claim and the leave-one-target-out result):

  python scripts/report_sensitivity.py
  -> writeup/policy_sensitivity.csv, policy_sensitivity_by_target.csv,
     combination_by_target.csv, sensitivity_summary.json

Figure 1, the pocket picture:

  python scripts/render_pocket.py
  -> writeup/figures/fig_pocket_ampc.png
  (needs work/ampc/receptor_prep.pdb and work/ampc/poses_top.sdf, which are
  produced by src.receptor and src.dock)

The report itself:

  cd writeup && pdflatex writeup.tex && pdflatex writeup.tex


TESTS
-----
  python -m unittest tests.check_recovery -v     (needs PYTHONPATH=.)
  python -m tests.check_select
  python -m tests.check_analyze
  python -m tests.check_mmgbsa ampc 2


WHICH NUMBERS CAME FROM WHERE
-----------------------------
Table 1, Figure 2       results_farmshare/metrics_pooled.csv,
                        metrics_by_rule.csv, significance.csv
Table 2, Figure 4       writeup/story_checks.json
Figure 3                writeup/story_checks.json
Figure 5                the matched-AUC check over the six cluster targets
Sensitivity claims      writeup/sensitivity_summary.json
AmpC exception, cost    results/metrics_by_rule.csv, tier_auc.csv,
                        cost_model.csv  (local study)
