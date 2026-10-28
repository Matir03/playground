#!/bin/bash
# Tier 2 (2026-10-27, user: the tier-2 story is what matters for better data):
#  A. Does tier-1 feedback matter to tier 2? Tier 2 never sees searched values (a known turn returns its static value);
#     feedback is only reuse starts (Thompson draws on children's searched q) and widening timing. vs qprp2:
#       rps    reuse draws on children's static values (widening still interleaved, no feedback)
#       pwf    root widening rule at the final count (800): every root candidate produced before any tier-1 selection
#  B. P0 replication: tier-2-only retrain from gen1365 (frozen trunk/BN, 134 steps on c15+c16) scored 0.641 vs gen1365
#     on 64 random-opening games; now 128 balanced-opening games vs gen1365 and vs c16 (the jointly trained chain net).
cd /home/matir/playground
while pgrep -x ktest.sh > /dev/null || pgrep -x vsmoke.sh > /dev/null; do sleep 30; done
WATCH=t2fb.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2fb; BIN=$O/minions-engine; G=$D/nets/gen1365
R=$O/results.txt; OPEN="--openings $D/openings_even256.bin --even-bid"
QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2"
bench() {  # name t1x-extra
  [ -f $O/$1.bench.done ] && return
  $BIN lattice-pick --spec "$QP$2:vprior=100:$G" --positions $D/deep/positions.bin --first 0 --count 48 \
    --threads 6 --inflight 16 --checkpoints 100,800 --out $O/$1.bench.jsonl --refs $O/$1.refs.bin > $O/$1.bench.log 2>&1 && touch $O/$1.bench.done
  python3 - $O/$1.bench.jsonl $1 >> $R <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
for i in range(len(rows[0]["checkpoints"])):
    c = [r["checkpoints"][i] for r in rows]
    m = lambda k: sum(x[k] for x in c) / len(c)
    print(f"{sys.argv[2]:6s} {len(c)} positions at {c[0].get('visits', '?')}: secs {m('secs'):.2f}  widenings {m('widenings'):.0f}  children {m('children'):.0f}  root_q {m('root_q'):.3f}  picked n {m('n'):.0f} q {m('q'):.3f}")
PY
}
match() {  # name a-spec b-spec seed
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  echo "$(date +%H:%M) $1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)" >> $R
}
bench qprp2 ""; bench pwf "+pwf=800"; bench rps "+rps=1"
match pwf_vs_qprp2 "$QP+pwf=800:vprior=100:$G" "$QP:vprior=100:$G" 5101
match rps_vs_qprp2 "$QP+rps=1:vprior=100:$G" "$QP:vprior=100:$G" 5102
P0=$D/xchain2/pscreen/P0; C16=$D/chainexp/nets/c16; PL="pw=16/0.5:t1x=bp=inf:vprior=100"
match P0_vs_1365 "$PL:$P0" "$PL:$G" 5103
match P0_vs_c16 "$PL:$P0" "$PL:$C16" 5104
echo "$(date +%H:%M) t2fb done" >> $R
