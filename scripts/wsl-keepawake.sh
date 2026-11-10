#!/bin/bash
# Keep the Windows host out of idle sleep while a long job runs in WSL: the
# laptop's Modern Standby froze the VM for good (2026-09-29; see
# scripts/wsl-crashcheck.sh). While a process named $WATCH is alive, resets
# Windows' idle-sleep timer every minute (SetThreadExecutionState with
# ES_SYSTEM_REQUIRED, no ES_CONTINUOUS, so nothing lingers when this stops).
# No admin rights and no power-setting changes; closing the lid or choosing
# Sleep still sleeps.
WATCH=${WATCH:-cycle.sh}
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
CALL="Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState(1)"
cd /mnt/c || exit 1
while true; do
  # 2026-11-10: also while any engine or learner runs, or a cycle launched as `bash .../cycle.sh` (its process name is
  # bash, so pgrep -x cycle.sh never saw it); the laptop slept 45 min mid-calibration with no cycle running.
  # (Not every minions-engine: the tree server runs all the time.)
  if pgrep -x "$WATCH" > /dev/null \
    || ps -eo args | grep -qE '^bash [^ ]*cycle\.sh|python/minions_lattice_learner\.py|minions-engine[^ ]* (lattice-gen|steps-match)'; then
    timeout 60 "$PS" -NoProfile -NonInteractive -Command "$CALL" > /dev/null 2>&1
  fi
  sleep 60
done
