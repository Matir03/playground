#!/bin/bash
# While overnight.sh / extend.sh (or the scripts named in $WATCH) run, hold Windows awake (system AND display, ES_CONTINUOUS) from ONE long-lived PowerShell
# process; when overnight.sh exits, the flag file goes and that process exits, which releases the request.
# A per-minute SetThreadExecutionState without ES_CONTINUOUS (scripts/wsl-keepawake.sh, and this script's first
# version) lasts only as long as the calling thread: the host kept cycling Modern Standby (506/507 every ~1-2 min)
# during GPU work on 2026-10-24/25 -- the pattern behind the earlier 0x19C crashes. The screen stays on meanwhile.
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
# One flag per instance (2026-10-27): with a shared flag, the first helper to exit (pick2.sh's, 11:39) deleted it and
# released every other instance's hold too -- the host slept ~12:15-18:00 with phase.sh running.
FLAG=/mnt/c/Users/Public/keepdisplay.$$.flag
touch $FLAG
cd /mnt/c || exit 1
"$PS" -NoProfile -NonInteractive -Command "Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState([uint32]2147483651); while (Test-Path 'C:\Users\Public\keepdisplay.$$.flag') { Start-Sleep -Seconds 20 }; [void][W.P]::SetThreadExecutionState([uint32]2147483648)" > /dev/null 2>&1 &
running() { for w in ${WATCH:-overnight.sh extend.sh}; do pgrep -x $w > /dev/null && return 0; done; return 1; }
while running; do sleep 30; done
rm -f $FLAG
wait
