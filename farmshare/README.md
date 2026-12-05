# FarmShare: first setup and future runs

The Windows launcher handles packaging, upload, and opening an interactive SSH
session. Enter your password only in OpenSSH's hidden password prompt, then
approve Duo on your phone. No password file is needed or created.

Stanford documents access for full-service SUNet IDs, including students:
[eligibility](https://docs.farmshare.stanford.edu/) and
[SSH/password/Duo instructions](https://docs.farmshare.stanford.edu/docs/connecting/).
The login host is `login.farmshare.stanford.edu`. Public-key authentication is
not supported. On the first connection, compare the host fingerprint with that
official page before accepting it.

## 1. Start from Windows PowerShell in this project

```powershell
powershell -NoProfile -File scripts/start_farmshare.ps1
```

Enter your SUNet username, not your email address. SCP and SSH may each require
password/Duo authentication. The script uploads only source code with Unix line
endings; local results, data, credentials, and intermediate files are excluded.

Once authenticated it installs/reuses the `dd` conda environment, downloads
EGFR, HIV protease and factor Xa inputs, and submits:

1. A two-compound smoke job testing receptor preparation, conformer generation,
   docking, and all five scoring functions. It uses `work/smoke/`.
2. A three-target array (indices 0–2) that starts only after the smoke job
   succeeds. Each target requests 8 CPUs, 16 GB RAM and a 12-hour time limit.

Compute runs on Slurm compute nodes. Setup and job submission happen on the
login node. Queue and installation time are not predictable; keep the completed
local three-target study available for the deadline.

The launcher prints partition limits before submission. If Slurm rejects the
request, inspect `scontrol show partition normal` and adjust the resource
options in `farmshare/dock_array.sbatch`.
[Official Slurm instructions](https://docs.farmshare.stanford.edu/docs/slurm/).

Re-running the Upload action submits another array. Use **Login** for status;
do not run two arrays against the same target directory simultaneously.

## 2. Check progress

```powershell
powershell -NoProfile -File scripts/start_farmshare.ps1 -Action Login
```

In the FarmShare terminal:

```bash
cd ~/disagreement-docking
squeue -u "$USER"
tail -n 40 farmshare/logs/smoke_*.out
tail -n 40 farmshare/logs/dock_*.out
```

Errors are in the corresponding `.err` files. If the smoke job fails, fix the
reported dependency or receptor error before resubmitting. A dependency failure
cancels the waiting main array; it does not run unvalidated jobs.

For a stopped or failed production target, resubmit only its index after the
previous job has exited:

```bash
sbatch --array=0 farmshare/dock_array.sbatch
```

Completed chunks are reused, including when CPU allocation changes. Their
timings are retained. Failed or incomplete chunks are retried. Unknown legacy
timings stay unknown instead of becoming zero cost.

Target mapping: 0=egfr, 1=hivpr, 2=fa10, 3=adrb2, 4=pparg, 5=ada.
The remaining targets are optional; download their inputs before submitting
indices 3–5. ADA receptor preparation removes heterogens, including metals;
review that approximation before interpreting its results.

## 3. Download and analyze completed targets

From Windows:

```powershell
powershell -NoProfile -File scripts/start_farmshare.ps1 -Action Download
```

This exports completed extension targets, downloads the archive, and imports
it into a fresh `work/farmshare_import_<timestamp>/` folder. Selection and
analysis automatically use the imported target list. Tables and figures are
written inside that folder. The current local `results/` and `figures/`
remain unchanged. You can collect already completed targets while others run.

The exporter handles both per-target shards and previously merged ledgers.
It exports costs as per-target files, so a shared local ledger is never
overwritten. `scripts/merge_costs.py --write` now retains shards.

These extension runs stop after docking and five-function rescoring. They
extend the selection-rule comparison; they do **not** run MM-GBSA or establish
expensive-tier performance on the new targets. Missing expensive-tier costs
remain blank. Costs from different hosts are not pooled into an efficiency
claim.

## Manual equivalents

```bash
cd ~/disagreement-docking
bash farmshare/setup.sh
source ~/miniforge3/etc/profile.d/conda.sh
conda activate dd
bash farmshare/fetch_dude.sh egfr hivpr fa10
mkdir -p farmshare/logs
# Or run bootstrap.sh once to submit smoke + dependent array automatically.
sbatch farmshare/smoke.sbatch
# After the smoke check passes:
sbatch --array=0-2 farmshare/dock_array.sbatch
python farmshare/collect.py
```

On Windows, after copying `farmshare_results.tar.gz` back:

```powershell
$py = "$env:USERPROFILE\miniforge3\envs\dock\python.exe"
& $py scripts/import_farmshare.py work/farmshare_results.tar.gz
```

The launcher assumes the default remote environment
`~/miniforge3/envs/dd`. For custom paths, use the manual workflow.
