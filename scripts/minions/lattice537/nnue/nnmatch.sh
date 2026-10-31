#!/bin/bash
# CPU-NNUE tier 2 at equal TIME (user 2026-10-30: budgets set from how long each side takes, not time limits).
# B = gen1365, production qprp2 search, 800 visits. Per config: phase 1 calibration (16 pairs at 800 each, also an
# equal-visit score) -> seconds per visit per side from the game log; phase 2 (32 pairs) with A's visits scaled to B's
# time per turn. Configs (user: much larger expansion factor; tier 1 must not suffer from many low-value widenings):
#   N1  trunk NNUE (tdu256e16), production tier 1 (pw 16/0.5, near-uniform tier-1 prior vprior=100)
#   N2  + pw 64/0.5, tier-1 priors from children's values (vprior=0.05)
#   N3  N2 + wopt/skid/ov1 (widenings valued by the NNUE, no GPU call until a child's first proper visit)
#   N3u N3 with the trunk-free NNUE (u256e16)
# Pauses the CPU NNUE training (SIGSTOP) while it runs; resumes it at the end.
cd /home/matir/playground
WATCH=nnmatch.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/nnue/m; R=$D/nnue/results.txt; G=$D/nets/gen1365
mkdir -p $O; BIN=$D/nnue/minions-engine; PY=python/.venv/bin/python
log() { echo "$(date +%H:%M) $*" >> $R; }
for p in $(pgrep -x python); do tr '\0' ' ' < /proc/$p/cmdline | grep -q "t2nnue.py" && { kill -STOP $p; echo $p >> $O/stopped.pids; }; done
T=$D/nnue/tdu256e16/nnue.t2nn; U=$D/nnue/u256e16/nnue.t2nn
B="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
declare -A CFG
CFG[N1]="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:t2nnue=0.03@$T:$G"
CFG[N2]="pw=64/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=0.05:t2nnue=0.03@$T:$G"
CFG[N3]="pw=64/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+wopt=1+skid=1+ov1=1:vprior=0.05:t2nnue=0.03@$T:$G"
CFG[N3u]="pw=64/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+wopt=1+skid=1+ov1=1:vprior=0.05:t2nnue=0.03@$U:$G"
m() {  # m <name> <a spec> <n1 a> <pairs> <seed>
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$B" --n1 $3 --n1-b 800 --pairs $4 --threads 32 --seed $5 \
    --openings $D/openings_even256.bin --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1 (A $3 visits vs B 800): $(grep '^A score' $O/$1.log || tail -1 $O/$1.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/$1.jsonl | tr '\n' ' ')"
}
for c in N1 N2 N3 N3u; do
  m cal_$c "${CFG[$c]}" 800 16 7201
  n=$($PY - "$O/cal_$c.jsonl" <<'PY'
import json, sys, subprocess
out = subprocess.run([sys.executable, "scripts/minions/lattice537/nnue/secs_per_visit.py", sys.argv[1]], capture_output=True, text=True).stdout.split("\n")
d = {l.split()[0]: float(l.split()[2]) for l in out if l.strip()}
print(max(100, int(round(800 * d["b"] / max(d["a"], 1e-9) / 50.0)) * 50))
PY
)
  log "$c equal-time budget: $n visits"
  m et_$c "${CFG[$c]}" $n 32 7301
done
for p in $(cat $O/stopped.pids 2>/dev/null); do kill -CONT $p; done; rm -f $O/stopped.pids
log "nnmatch done"
