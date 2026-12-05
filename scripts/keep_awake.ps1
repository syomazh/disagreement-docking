<#
Keeps the machine awake while a long compute run is in progress.

This does NOT change any power setting. It calls SetThreadExecutionState with
ES_CONTINUOUS | ES_SYSTEM_REQUIRED, which is the same transient "I am busy"
request a video player makes: Windows stops idle-sleeping while this process
lives, and the normal power policy resumes the instant it exits.

Bounded by -Hours so it can never hold the machine awake indefinitely.

Usage:  powershell -File scripts/keep_awake.ps1 -Hours 8
#>
param([double]$Hours = 8)

Add-Type -Name Power -Namespace Win32 -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@

# Windows PowerShell 5.1 parses 0x80000000 as a negative Int32, so the
# decimal literal is used instead; [uint32]0x80000000 throws a cast error.
$ES_CONTINUOUS = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1

$prev = [Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
Write-Output "sleep suppressed (previous state $prev); holding for $Hours h"

$deadline = (Get-Date).AddHours($Hours)
try {
    while ((Get-Date) -lt $deadline) { Start-Sleep -Seconds 60 }
}
finally {
    [Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
    Write-Output "sleep suppression released"
}
