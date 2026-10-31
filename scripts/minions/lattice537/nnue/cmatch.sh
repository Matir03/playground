#!/bin/bash
# Cheap two-tier player (nnue8 walk tier 2 + free widenings + batched GPU tier-1 visits) vs gen1365's production search,
# equal time (2026-10-30, user: full game tests now). Per config: calibration (16 pairs at 800 visits each) -> A's visits
# scaled to B's seconds per turn -> 32 pairs. Pauses the GPU data generation (SIGSTOP) while it runs.
# Usage: cmatch.sh <tag> <n8 file> [configs...]   config = name:spec-prefix (before the net dir)
cd /home/matir/playground
TAG=$1; NN=$2; shift 2
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/nnue8/m_$TAG; R=$D/nnue8/results.txt; G=$D/nets/gen1365
mkdir -p $O; BIN=$D/nnue8/minions-engine.match; PY=python/.venv/bin/python
log() { echo "$(date +%H:%M) $*" >> $R; }
STOPPED=""
for p in $(pgrep -x minions-engine); do tr '\0' ' ' < /proc/$p/cmdline | grep -q "rw-value" && { kill -STOP $p; STOPPED="$STOPPED $p"; }; done
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
m() {  # m <name> <a spec> <n1 a> <pairs> <seed>
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$B" --n1 $3 --n1-b 800 --pairs $4 --threads 32 --seed $5 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$TAG $1 (A $3 visits vs B 800): $(grep '^A score' $O/$1.log || tail -1 $O/$1.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/$1.jsonl | tr '\n' ' ')"
}
for cfg in "$@"; do
  name=${cfg%%:*}; pre=${cfg#*:}
  spec="$pre:cheap=0.05@$NN:$G"
  m cal_$name "$spec" 800 16 7401
  n=$($PY - "$O/cal_$name.jsonl" <<'PY'
import json, sys, subprocess
out = subprocess.run([sys.executable, "scripts/minions/lattice537/nnue/secs_per_visit.py", sys.argv[1]], capture_output=True, text=True).stdout.split("\n")
d = {l.split()[0]: float(l.split()[2]) for l in out if l.strip()}
print(max(100, min(20000, int(round(800 * d["b"] / max(d["a"], 1e-9) / 50.0)) * 50)))
PY
)
  log "$TAG $name equal-time budget: $n visits"
  m et_$name "$spec" $n 32 7501
done
for p in $STOPPED; do kill -CONT $p; done
log "$TAG cmatch done"
