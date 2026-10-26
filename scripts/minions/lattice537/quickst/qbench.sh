#!/bin/bash
# Quick descents by stage (2026-10-25): 73% of root-lattice expansions are spawn-stage chains whose descents all take
# the top-prior kid (t2phase.py). Speed: lattice-pick at 800 visits on positions 0-47 for plain, quicks=s, quicks=fs,
# quick (all); then play at equal visits: quicks=s vs plain, 64 pairs, gen1365.
cd /home/matir/playground
while pgrep -x shrink_xy.sh > /dev/null; do sleep 30; done
WATCH=qbench.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/quickst; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
for v in plain:"" qs:"quicks=s:" qfs:"quicks=fs:" qall:"quick:"; do
  n=${v%%:*}; pre=${v#*:}
  [ -f $O/$n.done ] && continue
  $BIN lattice-pick --spec pw=16/0.5:t1x=bp=inf:${pre}vprior=100:$G --positions $D/deep/positions.bin --first 0 --count 48 \
    --threads 6 --inflight 16 --checkpoints 800 --out $O/$n.jsonl > $O/$n.log 2>&1 && touch $O/$n.done
  python3 - $O/$n.jsonl $n >> $R <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
c = [r["checkpoints"][-1] for r in rows]
m = lambda k: sum(x[k] for x in c) / len(c)
print(f"{sys.argv[2]:6s} {len(c)} positions at 800: secs {m('secs'):.2f}  expand_rows {m('expand_rows'):.0f}  value_rows {m('value_rows'):.0f}  children {m('children'):.0f}  root_q {m('root_q'):.3f}")
PY
done
if [ ! -f $O/qs_vs_plain.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:t1x=bp=inf:quicks=s:vprior=100:$G --b pw=16/0.5:t1x=bp=inf:vprior=100:$G \
    --pairs 64 --n1 800 --threads 32 --seed 4301 --opening-turns 2 --even-bid --game-log $O/qs_vs_plain.jsonl > $O/qs_vs_plain.log 2>&1
  echo "$(date +%H:%M) qs_vs_plain (equal visits): $(grep '^A score' $O/qs_vs_plain.log)" >> $R; touch $O/qs_vs_plain.done
fi
echo "$(date +%H:%M) done" >> $R
