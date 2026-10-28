#!/bin/bash
# Tier-2 target variants (2026-10-27, user). Two generations of gen1365 data with the control recipe, except each rooted
# node gets 1024 descents (--rooted-keep 512) and a tier-1 pass of 800 visits over its found turns (--rank-visits 800):
#   t2   the first 512 descents (today's records)
#   t2x  the best 512 of 1024 by static value
#   t2y  the best 512 by searched value (tier-1 pass), values searched
#   t2r  all 1024 at searched values + rank targets (for the rank head)
# Priors are the control's per-cell softmax(best / 0.02) throughout (user, 2026-10-27: no count-based priors).
# Then: tier-2-only retrains from gen1365 on each (P0 protocol: frozen trunk/BN, 134 steps), matches (qprp2 search,
# 128 balanced-opening games): R_t2 vs gen1365, every other variant vs R_t2; and the rank + best-below heads fitted on t2r.
cd /home/matir/playground
# 2026-10-28 05:45: g1 (16 rooted tasks per worker) peaked at 24 GB RSS on the 29 GB host; it was adopted from vgen.sh
# (finishes on its own, DONE touched here) and g2 runs with 12 rooted tasks per worker (ROOTED_TASKS).
G1PID=$(pgrep -f -o "t2var/minions-engine lattice-gen --out data/models/minions/lattice537/t2var/g1 ")
while [ -n "$G1PID" ] && kill -0 $G1PID 2>/dev/null; do sleep 30; done
O0=data/models/minions/lattice537/t2var
if [ ! -f $O0/g1/DONE ] && grep "tier-2 phase" $O0/g1.log | grep searched | tail -1 | grep -q " 0 left"; then
  touch $O0/g1/DONE; echo "$(date +%H:%M) gen g1 (adopted) complete: $(grep 'tier-2 phase' $O0/g1.log | grep searched | tail -1)" >> $O0/results.txt
fi
while pgrep -x arch.sh > /dev/null || pgrep -x vsmoke.sh > /dev/null || pgrep -x t2fb2.sh > /dev/null || pgrep -x t2q.sh > /dev/null || pgrep -x t2fb.sh > /dev/null \
  || pgrep -x ktest.sh > /dev/null; do sleep 30; done
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2var; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python
[ -f $O/smoke.ok ] || { echo "$(date +%H:%M) vgen: no smoke.ok, not running" >> $R; exit 1; }
WATCH=vgen.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
log() { echo "$(date +%H:%M) $*" >> $R; }
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
gen() {  # gen <name> <seed>
  [ -f $O/$1/DONE ] && return
  rm -rf "${O:?}/$1"; cp $D/openings.bin $O/$1.pool.bin
  $BIN lattice-gen --out $O/$1 --onnx $G --secs 0 --start-turn-mean 10 --seed $2 --pool $O/$1.pool.bin --n1 800 --n2 20 \
    --target-t1 9000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 1024 --rooted-budget 32000 --rooted-keep 512 --rank-visits 800 \
    --rooted-tasks ${ROOTED_TASKS:-12} --lview --value-prior-tau 100 $GEN_FLAGS > $O/$1.log 2>&1 && touch $O/$1/DONE
  log "gen $1 exit $?: $(grep 'tier-2 phase' $O/$1.log | grep searched | tail -1)"
  $PY $S/xchain/t2stats.py $O/$1 2>/dev/null | grep -v Warn >> $R
}
gen g1 6101; gen g2 6102
DATA="$O/g1 $O/g2"
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0"
# Heads first (cheap): rank + best-below (cdf2) on t2r, nets frozen.
if [ ! -f $O/heads/rank.pt ]; then
  $PY python/minions_lattice_learner.py --data $DATA --t2-sub t2r --t1 $G/net.pt --init $G/t2.pt --out $O/heads.tmp --epochs 8 --seed 8201 \
    --lview --t1-node --energy-weight 0 --cdf2 --rank-head --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --freeze-bn --bn-recal 0 \
    --freeze-trunk --t1-weight 0 --prior-weight 0 --value-weight 0 --cdf-eval-every 20 > $O/heads.log 2>&1 && mv $O/heads.tmp $O/heads
  log "heads exit $?: $(grep -iE 'best|rank targets' $O/heads.log | tail -4 | tr '\n' ' ')"
fi
train() {  # train <sub>
  local name=R_$1
  [ -f $O/$name/meta.json ] && return
  local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[2:], sub=sys.argv[1]); print(len(r))" $1 $DATA); local ep=$(python3 -c "print(134*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data $DATA --t2-sub $1 --t1 $G/net.pt --init $G/t2.pt --out $O/$name.tmp --epochs $ep \
    --seed 8101 $LEARN > $O/$name.train.log 2>&1 && mv $O/$name.tmp $O/$name
  log "train $name: exit $? ($n records)"
}
for sub in t2 t2x t2y; do train $sub; done
OPEN="--openings $D/openings_even256.bin --even-bid"; QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
match() {  # name a b seed
  [ -f $O/$1.done ] && return
  [ -f $2/meta.json ] && [ -f $3/meta.json ] || { log "$1: missing net"; return; }
  python3 $S/chunked_match.py $BIN steps-match --a "$QP:$2" --b "$QP:$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)"
}
match R_t2_vs_1365 $O/R_t2 $G 6201
match R_t2x_vs_R_t2 $O/R_t2x $O/R_t2 6202
match R_t2y_vs_R_t2 $O/R_t2y $O/R_t2 6203
log "vgen done"
