#!/bin/bash
# Download the DUD-E files for the extension targets.
#
# Four files per target, the same set the local pipeline uses. The .mol2
# conformer archives are not fetched: 3D structures come from SMILES via RDKit
# so conformer generation stays reproducible and under our control.
#
# Usage:  bash farmshare/fetch_dude.sh                 # the default six
#         bash farmshare/fetch_dude.sh egfr src thrb   # or an explicit list

set -uo pipefail

TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then
    TARGETS=(egfr hivpr fa10 adrb2 pparg ada)
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILES=(receptor.pdb crystal_ligand.mol2 actives_final.ism decoys_final.ism)

failed=0
for t in "${TARGETS[@]}"; do
    dir="$ROOT/data/dude/$t"
    mkdir -p "$dir"
    for f in "${FILES[@]}"; do
        dest="$dir/$f"
        if [ -s "$dest" ]; then
            echo "skip $t/$f"
            continue
        fi
        # DUD-E is an academic host and occasionally slow; retry rather than
        # leaving a half-written file that later looks like a finished download.
        if curl -fsSL --retry 4 --retry-delay 5 --max-time 900 \
                "https://dude.docking.org/targets/$t/$f" -o "$dest.part"; then
            mv "$dest.part" "$dest"
            echo "got  $t/$f ($(du -h "$dest" | cut -f1))"
        else
            rm -f "$dest.part"
            echo "FAILED $t/$f" >&2
            failed=$((failed + 1))
        fi
    done
done

echo
if [ "$failed" -gt 0 ]; then
    echo "$failed file(s) failed. Re-run; completed files are skipped." >&2
    exit 1
fi
echo "All targets present. Next: sbatch farmshare/dock_array.sbatch"
