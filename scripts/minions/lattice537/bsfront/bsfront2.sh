#!/bin/bash
# bsfront follow-ups (2026-10-26 night): rebench fp1/fg with the frontier dedup (skip kids inside known turns; fp1 was
# 18% fresh), with widening/children stats; bs again with the value pick; then, unless that lost clearly (< 0.45), bs at equal time
# (3.10 vs 5.07 s per search at 800: 1300 visits) vs qprp2 at 800.
cd /home/matir/playground
while pgrep -x bsfront.sh > /dev/null; do sleep 30; done
WATCH=bsfront2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bsfront; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
BASE="quickp:t1x=bp=inf+rp=0.5+rl=2:"
for v in fp1d:"quickp:t1x=bp=inf+rp=0.5+rl=2+fp=1:" fgd:"quickp:t1x=bp=inf+fp=1+fg=1:"; do
  n=${v%%:*}; pre=${v#*:}
  [ -f $O/$n.done ] && continue
  $BIN lattice-pick --spec pw=16/0.5:${pre}vprior=100:$G --positions $D/deep/positions.bin --first 0 --count 48 \
    --threads 6 --inflight 16 --checkpoints 800 --out $O/$n.jsonl --refs $O/$n.refs.bin > $O/$n.log 2>&1 && touch $O/$n.done
  python3 - $O/$n.jsonl $n >> $R <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
c = [r["checkpoints"][-1] for r in rows]
m = lambda k: sum(x[k] for x in c) / len(c)
print(f"{sys.argv[2]:6s} {len(c)} positions at 800: secs {m('secs'):.2f}  expand_rows {m('expand_rows'):.0f}  widenings {m('widenings'):.0f}  children {m('children'):.0f}  root_q {m('root_q'):.3f}")
PY
done
# bs lost 6-122 at equal visits playing its most visited child: its visits go to refuting the best child, so that is
# often a refuted one. Rerun with the value pick (best value among root children with >= 4 visits, best_child).
if [ ! -f $O/bsv_vs_qprp2.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+bs=0.15:vprior=100:$G \
    --b pw=16/0.5:${BASE}vprior=100:$G --pairs 64 --n1 800 --threads 32 --seed 4510 --opening-turns 2 --even-bid \
    --game-log $O/bsv_vs_qprp2.jsonl > $O/bsv_vs_qprp2.log 2>&1
  grep -q '^A score' $O/bsv_vs_qprp2.log && touch $O/bsv_vs_qprp2.done
  echo "$(date +%H:%M) bsv_vs_qprp2 (value pick, equal visits): $(grep '^A score' $O/bsv_vs_qprp2.log || tail -2 $O/bsv_vs_qprp2.log)" >> $R
fi
sc=$(grep '^A score' $O/bsv_vs_qprp2.log 2>/dev/null | grep -oE '[0-9]\.[0-9]+' | head -1)
if [ -n "$sc" ] && python3 -c "import sys; sys.exit(0 if float('$sc') >= 0.45 else 1)" && [ ! -f $O/bs1300_vs_qprp2.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+bs=0.15:vprior=100:$G \
    --b pw=16/0.5:${BASE}vprior=100:$G --pairs 64 --n1 1300 --n1-b 800 --threads 32 --seed 4511 --opening-turns 2 --even-bid \
    --game-log $O/bs1300_vs_qprp2.jsonl > $O/bs1300_vs_qprp2.log 2>&1
  grep -q '^A score' $O/bs1300_vs_qprp2.log && touch $O/bs1300_vs_qprp2.done
  echo "$(date +%H:%M) bs1300_vs_qprp2_800 (equal time): $(grep '^A score' $O/bs1300_vs_qprp2.log || tail -2 $O/bs1300_vs_qprp2.log)" >> $R
fi
echo "$(date +%H:%M) bsfront2 done" >> $R
