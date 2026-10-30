#!/bin/bash
# Self-play variant chain (2026-10-30, user: more self-play / real data generation with the things we experiment with).
# chainexp's control recipe exactly (cyclegen: plain search, --target-t1 9000 rooted records, GEN_FLAGS; 134 steps on
# an 8-generation window seeded with gen1358..1365) plus extra lattice-gen flags GENX, from gen1365, ROUNDS rounds.
# Compares round r with the control's c<r>: holdout on bn8 every round (CPU), 32 pairs vs gen1365 at 1,2,4,8 (stop if
# < 0.35), 64 pairs vs c<r> at 4 and the last; generation wall time logged (vs the control's).
# Usage: NAME=take GENX="--t2-take" ROUNDS=8 vchain.sh
cd /home/matir/playground
: "${NAME:?}"; ROUNDS=${ROUNDS:-8}; GENX=${GENX:-}
WATCH=vchain.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; A=$D/chainexp; O=$D/vchain/$NAME; PY=python/.venv/bin/python
mkdir -p $O/nets $O/data; BIN=$D/vchain/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
log() { echo "$(date +%H:%M) $*" >> $R; }
log "start: NAME $NAME GENX $GENX ROUNDS $ROUNDS"
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
T2_RECORDS="--target-t1 9000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000"
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4"
gen() {  # gen <out> <net> <seed>
  [ -f $1/DONE ] && return
  rm -rf "${1:?}"; cp $D/openings.bin $1.pool.bin
  local t0=$(date +%s)
  $BIN lattice-gen --out $1 --onnx $2 --secs 0 --start-turn-mean 10 --seed $3 --pool $1.pool.bin --n1 800 --n2 20 \
    $T2_RECORDS --lview --value-prior-tau 100 $GEN_FLAGS $GENX > $1.log 2>&1 && touch $1/DONE
  log "gen $(basename $1) by $(basename $2): exit $? in $(( $(date +%s) - t0 )) s; $(grep -E '^ *[0-9]+s: games' $1.log | tail -1 | grep -oE 'games [0-9]+|turns [0-9]+|widening descents [0-9]+ \([0-9.]+% repeats\)' | tr '\n' ' ') $(grep 'tier-2 phase' $1.log | grep searched | tail -1 | cut -c1-90)"
}
count() { $PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" "$@"; }
train() {  # train <out> <prev> <seed> <data...>
  local out=$1 prev=$2 seed=$3; shift 3
  [ -f $out/meta.json ] && return 0
  local n=$(count "$@"); local ep=$(python3 -c "print(134*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data "$@" --t2-sub t2,t2h --t1 $prev/net.pt --init $prev/t2.pt \
    --out $out.tmp --epochs $ep --seed $seed $LEARN >> $out.train.log 2>&1 && rm -rf $out && mv $out.tmp $out
  local st=$?; log "train $(basename $out): $n records, epochs $ep, exit $st"; return $st
}
holdout() {
  local n=$1 o=$1.holdout
  ( CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $A/data/bn8 --t1 $n/net.pt --init $n/t2.pt \
      --out $o --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 \
      --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 > $o.log 2>&1
    log "holdout $(basename $n) on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','t1_root_bce_excess')))" $o/meta.json 2>&1 | tail -1)" ) < /dev/null > /dev/null 2>&1 &
}
OPEN="--openings $D/openings_even256.bin --even-bid"
cm() {  # cm <name> <a> <b> <seed> <pairs>: echoes the score
  [ -f $O/$1.done ] || { python3 $S/chunked_match.py $BIN steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$2 \
    --b pw=16/0.5:t1x=bp=inf:vprior=100:$3 --pairs $5 --n1 800 --threads 32 --seed $4 $OPEN \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done; log "match $1: $(grep '^A score' $O/$1.log || tail -1 $O/$1.log)"; }
  grep -oP '^A score \K[0-9.]+' $O/$1.log
}
[ -d $O/nets/v0 ] || cp -r $G $O/nets/v0
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
for r in $(seq 1 $ROUNDS); do
  gen $O/data/v$r $O/nets/v$((r - 1)) $((5000 + r))
  [ -f $O/data/v$r/DONE ] || { log "gen v$r failed"; exit 1; }
  WIN="$WIN $O/data/v$r"; W=$(echo $WIN | tr ' ' '\n' | tail -8 | tr '\n' ' ')
  train $O/nets/v$r $O/nets/v$((r - 1)) $((5000 + r)) $W || exit 1
  [ -f $O/nets/v$r.holdout/meta.json ] || holdout $O/nets/v$r
  case $r in 1|2|4|8|$ROUNDS)
    sc=$(cm v${r}_vs_1365 $O/nets/v$r $G $((4800 + r)) 32)
    if python3 -c "import sys; sys.exit(0 if float('${sc:-0}') < 0.35 else 1)"; then log "STOP at round $r: v$r $sc vs gen1365"; exit 1; fi;;
  esac
  case $r in 4|$ROUNDS) cm v${r}_vs_c$r $O/nets/v$r $A/nets/c$r $((4900 + r)) 64 > /dev/null;; esac
done
log "vchain $NAME done"
