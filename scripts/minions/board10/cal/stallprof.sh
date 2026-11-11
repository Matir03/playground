#!/bin/bash
# stallprof (2026-11-11): the tier-2 phase stalls every ~4000 searches since --rooted-tasks 8 (gens 9-10: ~2 min at ~1 search/s,
# GPU 1-7%, CPU ~75% busy; gen 8 at 16 tasks never stalled). Watches the running generation's log; one gdb all-thread backtrace in
# normal running (rate >= 6/s for 3 lines), then 3 during a stall (rate < 2/s for 2 lines, 20 s apart). Output: cal/stall/.
cd /home/matir/playground
D=data/models/minions/board10; O=$D/cal/stall; mkdir -p $O
snap() {  # snap <tag>
  local pid=$(ps -eo pid,args | grep -E "^ *[0-9]+ data/models/minions/board10/bin/minions-engine lattice-gen" | awk '{print $1}' | head -1)
  [ -z "$pid" ] && return
  timeout 120 gdb -p $pid -batch -ex "set pagination off" -ex "thread apply all bt 14" > $O/$1.txt 2>&1
  echo "$(date +%T) snapshot $1 ($(grep -c '^Thread' $O/$1.txt) threads)" >> $O/log.txt
}
normal=0; slow=0; stalls=0; prev=""
while [ $stalls -lt 3 ]; do
  sleep 10
  L=$(ls -t $D/data/gen*.log 2>/dev/null | head -1); [ -z "$L" ] && continue
  l=$(grep -E "tier-2 phase [0-9]+s:" $L | tail -1); [ -z "$l" ] && { prev=""; continue; }
  n=$(echo "$l" | sed -E 's/.*phase [0-9]+s: ([0-9]+) searched.*/\1/'); key="$L $n"
  [ "$key" = "$prev" ] && continue
  if [ -n "$prev" ] && [ "${prev% *}" = "$L" ]; then
    d=$(( n - ${prev##* } ))
    if [ $d -ge 60 ]; then normal=$((normal + 1)); slow=0; else normal=0; fi
    [ $d -lt 20 ] && slow=$((slow + 1))
    if [ $normal -ge 3 ] && [ ! -f $O/normal.txt ]; then snap normal; fi
    if [ $slow -ge 2 ]; then stalls=$((stalls + 1)); snap stall$stalls; slow=0; sleep 20; fi
  fi
  prev="$key"
done
echo "$(date +%T) done" >> $O/log.txt
