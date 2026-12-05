<#
Waits for the docking run that is already in flight, then runs every remaining
stage without supervision.

Why this exists: docking is the long pole and finishes in the middle of the
night. Without this the machine would sit idle from then until someone starts
the next stage by hand, and the project has a fixed deadline. Every stage below
is resumable and idempotent - rescoring skips scores it already has, MM-GBSA
appends per pose and skips poses already in results/mmgbsa.csv - so running
them unattended is safe, and re-running this script after a failure costs only
the work that had not finished.

It waits on the EXISTING docking process rather than starting its own, so it
cannot produce a second docking run competing for the same chunk files.

Usage:  powershell -NoProfile -File scripts\finish_after_docking.ps1 -DockPid 32856
        powershell -NoProfile -File scripts\finish_after_docking.ps1           # auto-detect
#>
param(
    [int] $DockPid = 0,
    [int] $PollSeconds = 60
)

$py = Join-Path $env:USERPROFILE "miniforge3\envs\dock\python.exe"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot ".."))

if ($DockPid -eq 0) {
    $cand = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
            Where-Object { $_.CommandLine -like "*src.dock*" } |
            Select-Object -First 1
    if ($cand) { $DockPid = [int]$cand.ProcessId }
}

if ($DockPid -ne 0) {
    Write-Host "$(Get-Date -Format 'HH:mm:ss')  waiting for docking (pid $DockPid) to finish..."
    while ($true) {
        $p = Get-Process -Id $DockPid -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Start-Sleep -Seconds $PollSeconds
    }
    Write-Host "$(Get-Date -Format 'HH:mm:ss')  docking process exited"
} else {
    Write-Host "no running src.dock process found; assuming docking is already done"
}

# Docking is re-entered deliberately: if the in-flight run died part way
# through a target, this picks up the remaining chunks instead of carrying on
# with an incomplete pose set. It is a no-op when every target is complete.
$stages = @(
    @{ Name = "Docking (resume check)"; Module = "src.dock" },
    @{ Name = "Rescoring";              Module = "src.rescore" },
    @{ Name = "Batch selection";        Module = "src.select" },
    @{ Name = "MM-GBSA";                Module = "src.mmgbsa" },
    @{ Name = "Analysis";               Module = "src.analyze" }
)

foreach ($s in $stages) {
    Write-Host "`n=== $($s.Name) ===  $(Get-Date -Format 'HH:mm:ss')"
    $started = Get-Date
    & $py -u -m $s.Module
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
    if ($code -ne 0) {
        Write-Host "!!! $($s.Module) FAILED exit=$code after $mins min - stopping here" -ForegroundColor Red
        exit $code
    }
    Write-Host "--- $($s.Name) finished in $mins min"
}

Write-Host "`nALL STAGES COMPLETE  $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
Write-Host "Tables in results/, figures in figures/."
