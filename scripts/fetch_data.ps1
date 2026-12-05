<#
Downloads the DUD-E files this project needs into data/dude/<target>/.

Only four files per target are used:
  receptor.pdb         the prepared receptor structure
  crystal_ligand.mol2  defines the docking box and the pocket truncation
  actives_final.ism    SMILES + identifiers for known actives
  decoys_final.ism     SMILES + identifiers for property-matched decoys

The .mol2 conformer archives are deliberately NOT required: 3D structures are
generated from SMILES with RDKit (see src/prepare.py) so that conformer
generation is reproducible and under our control.

Usage:  powershell -File scripts/fetch_data.ps1
#>

$ErrorActionPreference = "Stop"

$targets = @("ampc", "cdk2", "aa2ar")
$files = @("receptor.pdb", "crystal_ligand.mol2", "actives_final.ism", "decoys_final.ism")
$root = Join-Path $PSScriptRoot "..\data\dude"

foreach ($t in $targets) {
    $dir = Join-Path $root $t
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($f in $files) {
        $dest = Join-Path $dir $f
        if (Test-Path $dest) {
            Write-Host "skip $t/$f (already present)"
            continue
        }
        $url = "https://dude.docking.org/targets/$t/$f"
        try {
            Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing -TimeoutSec 600
            $mb = [math]::Round((Get-Item $dest).Length / 1MB, 2)
            Write-Host "got  $t/$f ($mb MB)"
        }
        catch {
            Write-Warning "FAILED $t/$f : $($_.Exception.Message)"
        }
    }
}

Write-Host "`nDone. Next: python -m src.receptor; python -m src.prepare"
