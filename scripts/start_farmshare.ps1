<#
Private sign-in: only OpenSSH handles your password and Duo prompt.
No password is requested by this script, saved to disk, or sent to Python.

From the project folder:
  powershell -NoProfile -File scripts/start_farmshare.ps1
  powershell -NoProfile -File scripts/start_farmshare.ps1 -Action Login
  powershell -NoProfile -File scripts/start_farmshare.ps1 -Action Download
#>
param(
    [ValidateSet('Upload', 'Login', 'Download')]
    [string] $Action = 'Upload',
    [string] $SunetId = ''
)
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..'))
if (-not $SunetId) { $SunetId = Read-Host 'Your SUNet ID (username only)' }
if ($SunetId -notmatch '^[a-zA-Z][a-zA-Z0-9_-]*$') { throw 'Enter only your SUNet username.' }
$remote = "${SunetId}@login.farmshare.stanford.edu"
$py = Join-Path $env:USERPROFILE 'miniforge3\envs\dock\python.exe'
Write-Host 'Enter your password only at the SSH password prompt. Typing is hidden.'
Write-Host 'Approve Duo on your phone. You may need to authenticate more than once.'
Write-Host 'First connection: check the host fingerprint against https://docs.farmshare.stanford.edu/docs/connecting/'
if ($Action -eq 'Login') {
    & ssh $remote
    exit $LASTEXITCODE
}
if (-not (Test-Path -LiteralPath $py)) { throw "Python environment missing: $py" }
if ($Action -eq 'Upload') {
    & $py farmshare/package.py
    if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }
    & scp work/farmshare_code.tar.gz "${remote}:farmshare_code.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw 'Upload failed; no jobs submitted' }
    & ssh -t $remote 'mkdir -p disagreement-docking && tar -xzf farmshare_code.tar.gz -C disagreement-docking && cd disagreement-docking && bash farmshare/bootstrap.sh; exec bash -l'
    exit $LASTEXITCODE
}
& ssh $remote 'cd disagreement-docking && "$HOME/miniforge3/envs/dd/bin/python" farmshare/collect.py'
if ($LASTEXITCODE -ne 0) { throw 'Collection failed; check FarmShare logs' }
& scp "${remote}:disagreement-docking/farmshare_results.tar.gz" work/farmshare_results.tar.gz
if ($LASTEXITCODE -ne 0) { throw 'Download failed' }
& $py scripts/import_farmshare.py work/farmshare_results.tar.gz
if ($LASTEXITCODE -ne 0) { throw 'Import or analysis failed' }
