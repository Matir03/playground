#!/bin/bash
# Frontier-start widening and refutation-balance selection (2026-10-25 night, user's designs), vs the qprp2 baseline
# (quickp + rp2: 0.594 vs plain at equal time, the planned cycle search). gen1365, 800 visits.
#   fp1: rp2 as before; the widenings rp leaves at the root start from the lattice frontier kid most likely to beat
#        v* (logit-normal around its net value, sd 0.5 scaled by sqrt(undecided share)).
#   fg:  the user's phase view: fates / per-prefix moves / per-prefix spawns lattices as groups; the widening goes to
#        the group whose pseudo-node (best frontier kid) most likely beats v*, from its likeliest kid (no rp).
#   bs:  tier-1 refutation-balance selection (bs=0.15: leaf logit-normal sd, best-of-64 pseudo-node in the values
#        passed up; visits go where likeliest to cross v* = median of the max of the children found).
# First lattice-pick speed on 48 positions, then 64-pair matches at equal visits vs qprp2; then c_puct 3 and pw_c 32.
cd /home/matir/playground
while pgrep -x xchain.sh > /dev/null; do sleep 30; done
WATCH=bsfront.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/bsfront; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt
BASE="quickp:t1x=bp=inf,rp=0.5,rl=2:"
for v in qprp2:"$BASE" fp1:"quickp:t1x=bp=inf,rp=0.5,rl=2,fp=1:" fg:"quickp:t1x=bp=inf,fp=1,fg=1:" bs:"quickp:t1x=bp=inf,rp=0.5,rl=2,bs=0.15:"; do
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
m() {  # name specA seed
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:$2vprior=100:$G --b pw=16/0.5:${BASE}vprior=100:$G \
    --pairs 64 --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  grep -q '^A score' $O/$1.log && touch $O/$1.done
  echo "$(date +%H:%M) $1 vs qprp2 (equal visits): $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
m bs_vs_qprp2 "quickp:t1x=bp=inf,rp=0.5,rl=2,bs=0.15:" 4501
m fp1_vs_qprp2 "quickp:t1x=bp=inf,rp=0.5,rl=2,fp=1:" 4502
m fg_vs_qprp2 "quickp:t1x=bp=inf,fp=1,fg=1:" 4503
# The replay simulator (policy_sim.py, 59 trees, 800 visits) prefers breadth: c_puct 3 +0.012 +- 0.004 pick regret
# over 1.5, widening constant 32 +0.009 +- 0.005 over 16.
m c3_vs_qprp2 "quickp:t1x=bp=inf,rp=0.5,rl=2,c=3:" 4504
python3 $S/chunked_match.py $BIN steps-match --a pw=32/0.5:${BASE}vprior=100:$G --b pw=16/0.5:${BASE}vprior=100:$G \
  --pairs 64 --n1 800 --threads 32 --seed 4505 --opening-turns 2 --even-bid --game-log $O/pw32_vs_qprp2.jsonl > $O/pw32_vs_qprp2.log 2>&1 &&
  echo "$(date +%H:%M) pw32_vs_qprp2 (equal visits): $(grep '^A score' $O/pw32_vs_qprp2.log || tail -2 $O/pw32_vs_qprp2.log)" >> $R
echo "$(date +%H:%M) done" >> $R
