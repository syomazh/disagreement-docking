#!/bin/bash
# First-time setup and submission; run from an authenticated FarmShare session.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p farmshare/logs
bash farmshare/setup.sh
source "${DD_CONDA_PREFIX:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate "${DD_ENV_NAME:-dd}"
bash farmshare/fetch_dude.sh egfr hivpr fa10
echo '=== normal partition limits ==='
scontrol show partition normal
smoke_job=$(sbatch --parsable farmshare/smoke.sbatch)
smoke_job=${smoke_job%%;*}
main_job=$(sbatch --parsable --dependency="afterok:$smoke_job" --kill-on-invalid-dep=yes --array=0-2 farmshare/dock_array.sbatch)
printf 'Smoke job: %s\nThree-target array: %s\n' "$smoke_job" "$main_job"
printf 'The array runs only if the smoke check passes.\n'
printf 'Monitor: squeue -u "$USER"\nLogs: farmshare/logs/\n'
printf 'After completion, use the Windows launcher with -Action Download.\n'
