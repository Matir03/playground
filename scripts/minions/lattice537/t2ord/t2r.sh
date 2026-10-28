#!/bin/bash
# Re-value without selecting (2026-10-28): every ordered selection (t2v/t2l/t2u, best 512 of 1024 descents) lost 0.20-0.30
# to the control, and each halved the kids per record (26.6 -> 13-14): picking the best descents drops the branches that
# lead only to bad turns, so tier 2 never sees them. t2var's t2r records keep ALL 1024 descents at their searched values
# (written for the rank head, never trained on): R_t2r vs t2var's R_t2 separates selection from values.
cd /home/matir/playground
while pgrep -x vitT.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2var; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$D/t2ord/results.txt
PY=python/.venv/bin/python; DATA="$O/g1 $O/g2"
log() { echo "$(date +%H:%M) $*" >> $R; }
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0"
if [ ! -f $O/R_t2r/meta.json ]; then
  n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2r'); print(len(r))" $DATA); ep=$(python3 -c "print(134*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data $DATA --t2-sub t2r --t1 $G/net.pt --init $G/t2.pt --out $O/R_t2r.tmp --epochs $ep \
    --seed 8101 $LEARN > $O/R_t2r.train.log 2>&1 && mv $O/R_t2r.tmp $O/R_t2r
  log "train R_t2r (t2var, all 1024 descents at searched values): exit $? ($n records)"
fi
OPEN="--openings $D/openings_even256.bin --even-bid"; QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
if [ ! -f $O/R_t2r_vs_R_t2.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "$QP:$O/R_t2r" --b "$QP:$O/R_t2" --pairs 64 --n1 800 --threads 32 --seed 6306 $OPEN \
    --game-log $O/R_t2r_vs_R_t2.jsonl > $O/R_t2r_vs_R_t2.log 2>&1 && touch $O/R_t2r_vs_R_t2.done
  log "R_t2r_vs_R_t2 (t2var): $(grep '^A score' $O/R_t2r_vs_R_t2.log || tail -2 $O/R_t2r_vs_R_t2.log)"
fi
