<#
Runs the whole pipeline end to end.

Every stage is restartable: receptors, libraries, docking chunks and scores are
skipped if their outputs already exist, so re-running after an interruption
resumes rather than starting over. Delete the relevant file under work/ or
results/ to force a stage to redo its work.

Docking is by far the longest stage (several hours on 8 cores); everything
after it takes minutes apart from the MM-GBSA step.

Usage:  powershell -File scripts/run_all.ps1
#>

$ErrorActionPreference = "Stop"

$py = Join-Path $env:USERPROFILE "miniforge3\envs\dock\python.exe"
if (-not (Test-Path $py)) {
    throw "conda env 'dock' not found at $py - see README for setup"
}

$repo = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $repo

function Invoke-Stage($name, $module) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    $started = Get-Date
    & $py -u -m $module
    if ($LASTEXITCODE -ne 0) { throw "$module failed with exit code $LASTEXITCODE" }
    $mins = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
    Write-Host "--- $name finished in $mins min" -ForegroundColor DarkGray
}

if (-not (Test-Path "data/dude/ampc/receptor.pdb")) {
    Write-Host "DUD-E data missing; fetching..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "fetch_data.ps1")
}

Invoke-Stage "Receptor preparation" "src.receptor"
Invoke-Stage "Library preparation"  "src.prepare"
Invoke-Stage "Docking"              "src.dock"
Invoke-Stage "Rescoring"            "src.rescore"
Invoke-Stage "Batch selection"      "src.select"
Invoke-Stage "MM-GBSA"              "src.mmgbsa"
Invoke-Stage "Analysis"             "src.analyze"

Write-Host "`nDone. Tables in results/, figures in figures/." -ForegroundColor Green
