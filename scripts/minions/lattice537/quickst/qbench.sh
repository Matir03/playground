#!/bin/bash
# Quick descents by stage (2026-10-25): 73% of root-lattice expansions are spawn-stage chains whose descents all take
# the top-prior kid (t2phase.py). Speed: lattice-pick at 800 visits on positions 0-47 for plain, quicks=s, quick (all
# stages), quickp (quick at fresh nodes only, plain PUCT at visited ones: user 2026-10-25), quicks=s + quickp, rp2
# (widenings restart from a child's fates+moves prefix half the time); then play at equal visits vs plain, 64 pairs
# each, gen1365: rp2, quickp, quicks=s. (Spec order: pw=, quick prefixes, then t1x=.)
cd /home/matir/playground
while pgrep -x shrink_xy.sh > /dev/null; do sleep 30; done
WATCH=qbench.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/quickst; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
for v in plain:"t1x=bp=inf:" qs:"quicks=s:t1x=bp=inf:" qall:"quick:t1x=bp=inf:" qp:"quickp:t1x=bp=inf:" qps:"quicks=s:quickp:t1x=bp=inf:" rp2:"t1x=bp=inf,rp=0.5,rl=2:"; do
  n=${v%%:*}; pre=${v#*:}
  [ -f $O/$n.done ] && continue
  $BIN lattice-pick --spec pw=16/0.5:${pre}vprior=100:$G --positions $D/deep/positions.bin --first 0 --count 48 \
    --threads 6 --inflight 16 --checkpoints 800 --out $O/$n.jsonl --refs $O/$n.refs.bin > $O/$n.log 2>&1 && touch $O/$n.done
  python3 - $O/$n.jsonl $n >> $R <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
c = [r["checkpoints"][-1] for r in rows]
m = lambda k: sum(x[k] for x in c) / len(c)
print(f"{sys.argv[2]:6s} {len(c)} positions at 800: secs {m('secs'):.2f}  expand_rows {m('expand_rows'):.0f}  value_rows {m('value_rows'):.0f}  children {m('children'):.0f}  root_q {m('root_q'):.3f}")
PY
done
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:$2vprior=100:$G --b pw=16/0.5:t1x=bp=inf:vprior=100:$G \
    --pairs 64 --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  grep -q '^A score' $O/$1.log && touch $O/$1.done
  echo "$(date +%H:%M) $1 (equal visits): $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m rp2_vs_plain "t1x=bp=inf,rp=0.5,rl=2:" 4302
m qp_vs_plain "quickp:t1x=bp=inf:" 4303
m qs_vs_plain "quicks=s:t1x=bp=inf:" 4301
echo "$(date +%H:%M) done" >> $R
