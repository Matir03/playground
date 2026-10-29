#!/bin/bash
# Tier-2 targets WITHOUT selection (2026-10-28, user: higher priority). Every best-512-of-1024 selection (t2v/t2l/t2u)
# lost 0.20-0.30 to the control because it halved the kids per record (drops the branches leading only to bad turns).
# So keep all 1024 descents of each rooted node and change only the turn values:
#   t2s   static values (the control: as many descents)
#   t2r   searched values (800-visit tier-1 pass)
#   t2n0  lower bound value - c sqrt(N)/(1+n), c=0.01, clamped [0,1]
#   t2n1  the same, c=0.03
#   t2    first 512 descents (today's records) -- R_t2s vs R_t2 measures 1024 vs 512 descents
# Two fresh gen1365 generations (seeds 6105/6106); tier-2-only retrains (P0 protocol); 128 balanced games vs R_t2s.
cd /home/matir/playground
while pgrep -x t2r.sh > /dev/null; do sleep 30; done
WATCH=vfull.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/t2full; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
PY=python/.venv/bin/python
log() { echo "$(date +%H:%M) $*" >> $R; }
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
gen() {  # gen <name> <seed> <target-t1>
  [ -f $O/$1/DONE ] && return
  rm -rf "${O:?}/$1"; cp $D/openings.bin $O/$1.pool.bin
  $BIN lattice-gen --out $O/$1 --onnx $G --secs 0 --start-turn-mean 10 --seed $2 --pool $O/$1.pool.bin --n1 800 --n2 20 \
    --target-t1 $3 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 1024 --rooted-budget 32000 --rooted-keep 512 --rank-visits 800 \
    --rank-orders --rank-lcb-c 0.01,0.03 --rooted-tasks 12 --lview --value-prior-tau 100 $GEN_FLAGS > $O/$1.log 2>&1 && touch $O/$1/DONE
  log "gen $1 exit $?: $(grep 'tier-2 phase' $O/$1.log | grep searched | tail -1)"
}
count() { $PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,k=L.load_t2(sys.argv[2:], sub=sys.argv[1]); print(len(r), f'{len(k)/max(len(r),1):.1f}')" "$@" 2>/dev/null || echo "0 0"; }
if [ ! -f $O/smoke.ok ]; then
  gen smoke 6100 150
  for sub in t2 t2s t2r t2n0 t2n1; do log "smoke $sub records, kids/rec: $(count $sub $O/smoke)"; done
  [ "$(count t2s $O/smoke | cut -d' ' -f1)" -gt 0 ] && [ "$(count t2n1 $O/smoke | cut -d' ' -f1)" -gt 0 ] && touch $O/smoke.ok || { log "smoke FAILED"; exit 1; }
fi
gen g1 6105 9000; gen g2 6106 9000
DATA="$O/g1 $O/g2"
for sub in t2 t2s t2r t2n0 t2n1; do log "$sub records, kids/rec: $(count $sub $DATA)"; done
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 --freeze-trunk --t1-weight 0"
train() {  # train <sub>
  local name=R_$1
  [ -f $O/$name/meta.json ] && return
  local n=$(count $1 $DATA | cut -d' ' -f1); local ep=$(python3 -c "print(134*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data $DATA --t2-sub $1 --t1 $G/net.pt --init $G/t2.pt --out $O/$name.tmp --epochs $ep \
    --seed 8101 $LEARN > $O/$name.train.log 2>&1 && mv $O/$name.tmp $O/$name
  log "train $name: exit $? ($n records)"
}
for sub in t2s t2r t2n0 t2n1 t2; do train $sub; done
OPEN="--openings $D/openings_even256.bin --even-bid"; QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100"
match() {  # name a b seed
  [ -f $O/$1.done ] && return
  [ -f $2/meta.json ] && [ -f $3/meta.json ] || { log "$1: missing net"; return; }
  python3 $S/chunked_match.py $BIN steps-match --a "$QP:$2" --b "$QP:$3" --pairs 64 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done
  log "$1: $(grep '^A score' $O/$1.log || tail -2 $O/$1.log)"
}
match R_t2n0_vs_R_t2s $O/R_t2n0 $O/R_t2s 6401
match R_t2n1_vs_R_t2s $O/R_t2n1 $O/R_t2s 6402
match R_t2r_vs_R_t2s $O/R_t2r $O/R_t2s 6403
match R_t2s_vs_R_t2 $O/R_t2s $O/R_t2 6404
log "vfull done"
