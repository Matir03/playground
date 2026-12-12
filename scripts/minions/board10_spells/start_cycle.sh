#!/bin/bash
# start_cycle.sh: detached launcher for the isolated Full-46 Spell-Era board10_spells cycle.
# Guard against duplicate instances (both process check and flock inside cycle.sh),
# verify no live board10 cycle is sharing the GPU, clear stale STOP only when asked,
# and exec `setsid bash scripts/minions/board10_spells/cycle.sh >> $D/cycle.log 2>&1 < /dev/null`.
set -uo pipefail
cd /home/matir/playground

D=${D:-data/models/minions/board10_spells}
S=${S:-scripts/minions/board10_spells}
_rp=$(realpath -m -- "$D" 2>/dev/null || echo "$D")
case "$_rp" in
  /home/matir/playground/data/models/minions/board10|/home/matir/playground/data/models/minions/board10/*)
    echo "ERROR: D ($D -> $_rp) must not target live data/models/minions/board10" >&2
    exit 1
    ;;
esac
mkdir -p "$D"

if ps -eo args | grep -qE "^bash ($S|$D)/cycle\.sh"; then
  echo "=== start_cycle: board10_spells cycle is already running; not starting another ($(date '+%m-%d %T'))" >> "$D/cycle.log"
  exit 0
fi

if [ "${ALLOW_CONCURRENT_BOARD10:-0}" != 1 ] && ps -eo args | grep -qE "^bash (scripts|data/models)/minions/board10/cycle\.sh"; then
  echo "ERROR: live board10 cycle is still running; pause it before launching board10_spells on the 8 GiB GPU (override with ALLOW_CONCURRENT_BOARD10=1)" >&2
  exit 1
fi

if [ -f "$D/STOP" ]; then
  echo "ERROR: $D/STOP exists; remove it before launching ($D/STOP)" >&2
  exit 1
fi

exec setsid bash "$S/cycle.sh" >> "$D/cycle.log" 2>&1 < /dev/null
