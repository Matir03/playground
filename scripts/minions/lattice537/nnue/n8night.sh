#!/bin/bash
# Night evaluation of the new NNUEs (2026-10-31): after n8trunk.sh, per model: guided-walk quality on 20 deep positions
# (best-of-k vs the 32k-visit trees) and the 60-position turn comparison vs production with config CFG; then the best
# model by turn comparison plays 32 pairs vs gen1365 production at equal time per turn (A's visits scaled from a
# calibration run).  Usage: n8night.sh "<cheap opts>" "<pw>" model ...
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
OPTS=$1; PW=$2; shift 2
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; R=$O/results.txt; G=$D/nets/gen1365
BIN=$O/minions-engine.night; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x n8trunk.sh > /dev/null || pgrep -x tgrid2.sh > /dev/null || pgrep -x n8game.sh > /dev/null; do sleep 30; done
for m in "$@"; do
  [ -f $O/$m/n8.bin ] || { echo "$(date +%H:%M) night: $m missing" >> $R; continue; }
  if [ ! -s $O/q_$m.jsonl ]; then
    taskset -c 0-15 $BIN rw-value --positions $D/deep/positions.bin --net $D/nets/gen1356 --count 20 --k 1024 --secs 30 --threads 4 \
      --guide-tau 0.03 --guide-c 1.0 --nnue8 $O/$m/n8.bin > $O/q_$m.jsonl.tmp 2> $O/q_$m.err && mv $O/q_$m.jsonl.tmp $O/q_$m.jsonl
    echo "$(date +%H:%M) night $m guided best-of-k: $($PY $S/rw_quality.py $O/q_$m.jsonl $D/deep/run32k/trees | sed -n 3,8p | awk '{printf "k%s %s  ", $1, $2}')" >> $R
  fi
  out=$O/tc_night_$m.jsonl
  if [ ! -s $out ]; then
    $BIN turn-compare --positions $D/deep/positions.bin --count 60 --a "pw=$PW:cheap=$OPTS@$O/$m/n8.bin:$G" --b "$Q" --reference "$Q" \
      --n1-a 800 --n1-b 800 --n1-ref 3200 --threads 8 --b-from $O/tc_base.jsonl > $out.tmp 2> $out.err && mv $out.tmp $out
    echo "$(date +%H:%M) night $m turn-compare (pw=$PW cheap=$OPTS): $(python3 $S/nnue/tc.py $out)" >> $R
  fi
done
best=$(for m in "$@"; do [ -s $O/tc_night_$m.jsonl ] && echo "$($PY - $O/tc_night_$m.jsonl <<'PY'
import json, sys, statistics as st
r = [json.loads(l) for l in open(sys.argv[1])]
print(st.mean(x["va"] - x["vb"] for x in r if x["va"] is not None and x["vb"] is not None))
PY
) $m"; done | sort -gr | head -1 | awk '{print $2}')
echo "$(date +%H:%M) night best model by turn comparison: $best" >> $R
[ -n "$best" ] || exit 0
spec="pw=$PW:cheap=$OPTS@$O/$best/n8.bin:$G"
mg() {  # mg <name> <n1 a> <pairs> <seed>
  [ -f $O/g_$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$spec" --b "$Q" --n1 $2 --n1-b 800 --pairs $3 --threads 32 --seed $4 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g_$1.jsonl > $O/g_$1.log 2>&1 && touch $O/g_$1.done
  echo "$(date +%H:%M) night games $1 ($best, A $2 visits vs B 800): $(grep '^A score' $O/g_$1.log || tail -1 $O/g_$1.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g_$1.jsonl | tr '\n' ' ')" >> $R
}
mg cal_$best 800 8 7601
n=$($PY - "$O/g_cal_$best.jsonl" <<'PY'
import subprocess, sys
out = subprocess.run([sys.executable, "scripts/minions/lattice537/nnue/secs_per_visit.py", sys.argv[1]], capture_output=True, text=True).stdout.split("\n")
d = {l.split()[0]: float(l.split()[2]) for l in out if l.strip()}
print(max(100, min(20000, int(round(800 * d["b"] / max(d["a"], 1e-9) / 50.0)) * 50)))
PY
)
echo "$(date +%H:%M) night equal-time budget for $best: $n visits" >> $R
mg et_$best $n 32 7701
echo "$(date +%H:%M) n8night done" >> $R
