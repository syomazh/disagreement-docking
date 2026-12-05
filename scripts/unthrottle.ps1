<#
Keeps this project's compute processes running at full speed, and keeps the
machine awake while they do.

Two Windows behaviours stall long local compute jobs on a laptop:

1. Idle sleep. A detached docking run does not count as user activity, so the
   machine sleeps and the run makes no progress. SetThreadExecutionState asks
   Windows to stay awake. This is a request tied to THIS process only - it
   changes no power settings and lapses the moment the script exits.

2. Background power throttling (EcoQoS). Windows decides on its own that a
   process tree with no visible window is "background" work and parks it on the
   efficiency cores at reduced clock. Measured on this machine, that cost a
   factor of about five: eight smina workers delivered ~1.1 docked ligands per
   minute throttled, ~5 per minute once the hint below was applied. The
   processes report ControlMask=0, meaning "let the system decide"; calling
   SetProcessInformation with ControlMask=EXECUTION_SPEED and StateMask=0 says
   explicitly "do not throttle this one".

The hint is per process and is NOT inherited, and src/dock.py starts a fresh
smina process for every chunk, so a one-shot fix decays as chunks roll over.
Hence the loop: it re-applies the hint to any new worker every few seconds.

Run:  powershell -NoProfile -File scripts\unthrottle.ps1 -Hours 10
#>
param(
    [double] $Hours = 8,
    [int]    $IntervalSeconds = 10,
    [string[]] $Names = @("smina", "python")
)

$sig = @'
using System;
using System.Runtime.InteropServices;
public class CsHelper {
  [StructLayout(LayoutKind.Sequential)]
  public struct PowerState { public uint Version; public uint ControlMask; public uint StateMask; }
  [DllImport("kernel32.dll", SetLastError=true)]
  public static extern bool SetProcessInformation(IntPtr h, int cls, ref PowerState info, int size);
  [DllImport("kernel32.dll")]
  public static extern uint SetThreadExecutionState(uint flags);
}
'@
Add-Type -TypeDefinition $sig -ErrorAction Stop

$PROCESS_POWER_THROTTLING      = 4
$STATE_SIZE                    = 12
$EXECUTION_SPEED               = 1
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED, as decimal: PowerShell 5.1 will not cast
# 0x80000000 to [uint32] from a hex literal.
$KEEP_AWAKE                    = [uint32]2147483649

$deadline = (Get-Date).AddHours($Hours)
$seen = @{}

Write-Host "keeping awake and unthrottled until $($deadline.ToString('yyyy-MM-dd HH:mm')) (${Hours} h)"
Write-Host "watching: $($Names -join ', ')  every ${IntervalSeconds}s"

try {
    while ((Get-Date) -lt $deadline) {
        [void][CsHelper]::SetThreadExecutionState($KEEP_AWAKE)

        $fixed = 0
        foreach ($p in (Get-Process -Name $Names -ErrorAction SilentlyContinue)) {
            # Re-apply on first sight and whenever a pid is recycled; cheap
            # enough that we simply do it every pass for processes we have not
            # already handled this lifetime.
            if ($seen.ContainsKey($p.Id)) { continue }
            $st = New-Object CsHelper+PowerState
            $st.Version     = 1
            $st.ControlMask = $EXECUTION_SPEED
            $st.StateMask   = 0          # explicitly: do not throttle
            try {
                if ([CsHelper]::SetProcessInformation($p.Handle, $PROCESS_POWER_THROTTLING, [ref]$st, $STATE_SIZE)) {
                    $seen[$p.Id] = $true
                    $fixed++
                }
            } catch {
                # process exited between enumeration and the call, or we lack
                # rights to it; neither is worth stopping for
            }
        }
        if ($fixed -gt 0) {
            Write-Host "$(Get-Date -Format 'HH:mm:ss')  unthrottled $fixed new process(es)"
        }
        Start-Sleep -Seconds $IntervalSeconds
    }
}
finally {
    # Drop the keep-awake request so the machine can sleep normally again.
    [void][CsHelper]::SetThreadExecutionState([uint32]2147483648)  # ES_CONTINUOUS alone
    Write-Host "released keep-awake request"
}
