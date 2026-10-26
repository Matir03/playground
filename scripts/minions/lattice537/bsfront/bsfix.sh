#!/bin/bash
# bs after the precedence fix (2026-10-26): the best child's crossing probability was never divided by its visits
# (unbracketed if/else), so it took ~all visits (742 of 801 on a child worth 0.29 while one worth 0.92 had < 4) and
# bs lost 6-122 twice. Terminal children are no longer visited again. Bench + 64 pairs vs qprp2 at equal visits;
# then, if >= 0.45, equal time (1300 vs 800).
cd /home/matir/playground
WATCH=bsfix.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bsfront; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
BASE="quickp:t1x=bp=inf+rp=0.5+rl=2:"
BS="quickp:t1x=bp=inf+rp=0.5+rl=2+bs=0.15:"
if [ ! -f $O/bsx.done ]; then
  $BIN lattice-pick --spec pw=16/0.5:${BS}vprior=100:$G --positions $D/deep/positions.bin --first 0 --count 48 \
    --threads 6 --inflight 16 --checkpoints 800 --out $O/bsx.jsonl --refs $O/bsx.refs.bin > $O/bsx.log 2>&1 && touch $O/bsx.done
  python3 - $O/bsx.jsonl bsx >> $R <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
c = [r["checkpoints"][-1] for r in rows]
m = lambda k: sum(x[k] for x in c) / len(c)
print(f"{sys.argv[2]:6s} {len(c)} positions at 800: secs {m('secs'):.2f}  expand_rows {m('expand_rows'):.0f}  widenings {m('widenings'):.0f}  children {m('children'):.0f}  root_q {m('root_q'):.3f}  picked n {m('n'):.0f} q {m('q'):.3f}")
PY
fi
m() {  # name n1 seed
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:${BS}vprior=100:$G --b pw=16/0.5:${BASE}vprior=100:$G \
    --pairs 64 --n1 $2 --n1-b 800 --threads 32 --seed $3 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  grep -q '^A score' $O/$1.log && touch $O/$1.done
  echo "$(date +%H:%M) $1 vs qprp2 800: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m bsx_vs_qprp2 800 4520
sc=$(grep '^A score' $O/bsx_vs_qprp2.log 2>/dev/null | grep -oE '[0-9]\.[0-9]+' | head -1)
if [ -n "$sc" ] && python3 -c "import sys; sys.exit(0 if float('$sc') >= 0.45 else 1)"; then
  m bsx1300_vs_qprp2 1300 4521
fi
echo "$(date +%H:%M) bsfix done" >> $R
