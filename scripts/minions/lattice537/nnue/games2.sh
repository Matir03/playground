#!/bin/bash
# Full games, with the necromancer-kill check at first tier-1 visits (2026-10-31 05:35): the cheap player (m4e, spawns in the walk, tier-1 feedback; ws=1,fb=2,tau1 1,fpu 0,lite 2)
# vs gen1365 production at 800 visits: equal visits (32 pairs), then equal time (calibrated from the equal-visit games'
# seconds per turn, 32 pairs). Pauses the data generator meanwhile.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.energy
R=$O/results.txt; PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,fb=2@$O/m4e/n8.bin:$G"
trap '$S/nnue/gen_pause.sh cont' EXIT
$S/nnue/gen_pause.sh stop
mg() {  # mg <name> <n1 a> <pairs> <seed>
  [ -f $O/g2_$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 $2 --n1-b 800 --pairs $3 --threads 32 --seed $4 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/g2_$1.jsonl > $O/g2_$1.log 2>&1 && touch $O/g2_$1.done
  echo "$(date +%H:%M) games2 $1 (cheap m4e ws fb2, A $2 visits vs B 800): $(grep '^A score' $O/g2_$1.log || tail -1 $O/g2_$1.log) | s/visit, s/turn: $($PY $S/nnue/secs_per_visit.py $O/g2_$1.jsonl | tr '\n' ' ')" >> $R
}
mg ev 800 32 8101
n=$($PY - "$O/g2_ev.jsonl" <<'PY'
import subprocess, sys
out = subprocess.run([sys.executable, "scripts/minions/lattice537/nnue/secs_per_visit.py", sys.argv[1]], capture_output=True, text=True).stdout.split("\n")
d = {l.split()[0]: float(l.split()[2]) for l in out if l.strip()}
print(max(100, min(20000, int(round(800 * d["b"] / max(d["a"], 1e-9) / 50.0)) * 50)))
PY
)
echo "$(date +%H:%M) games2 equal-time budget: $n visits" >> $R
mg et $n 32 8201
echo "$(date +%H:%M) games2 done" >> $R
