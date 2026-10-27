#!/bin/bash
# Large-tree chain, fixed (2026-10-26). xchain regressed because harvested tier-2 records carried no kid visits
# (--harvest-kid-turns zeroed them): only 0.35% of tier-2 records had prior targets, ~2 per batch trained the tier-2
# prior, and one round broke the tier-2 net (gen1365 + K1 tier2 0.117; + K1 tier1 0.484). Same recipe as xchain plus
# --harvest-prior (each harvested kid's tier-1 visits below it are its prior target) and the learner's
# --min-prior-share guard. Early checks (user: catch failures early, spaced out):
#   every round   CPU held-out pass of each new net on unseen control-style data (bn8): t2 prior excess, values
#   rounds 1,2,4,8  32 pairs vs gen1365 per arm; stop if both arms score < 0.35
# Final as xchain: K8 vs c16 (equal compute), K8 vs N8, K8/N8 vs gen1365.
cd /home/matir/playground
while pgrep -x bsnw3.sh > /dev/null; do sleep 30; done
WATCH=xchain2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/xchain2; A=$D/chainexp; PY=python/.venv/bin/python
BIN=$O/minions-engine
R=$O/results.txt; mkdir -p $O/nets $O/data
log() { echo "$(date +%H:%M) $*" >> $R; }
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --cdf2 --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --t2-sub t2,t2h --energy-recal-batch 8"
biggen() {  # biggen <out> <net> <seed>
  [ -f $1/DONE ] && return
  rm -rf "${1:?}"; cp $D/openings.bin $1.pool.bin
  /usr/bin/time -v $BIN lattice-gen --out $1 --onnx $2 --secs 2400 --start-turn-mean 10 --seed $3 --pool $1.pool.bin \
    --n1 4000 --n2 20 --stepwise --step-search --step-n1 4000 --rooted-frac 0 --value-prior-tau 100 --lview --workers 8 --games 2 \
    --inflight 16 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --backup-p inf --harvest-min 400 --random-handicap \
    --keep-tree --harvest-t1 --energy-min-visits 800 --harvest-kid-turns 1 --harvest-prior --harvest-implicit --step-uniform-frac 0.25 \
    > $1.log 2>&1 && touch $1/DONE
  log "gen $(basename $1) by $(basename $2): $(grep -E '^ *[0-9]+s: games' $1.log | tail -1 | cut -c1-260) RSS $(grep Maximum $1.log | awk '{print $NF}')"
}
train() {  # train <out> <prev> <seed> <extra> <data dirs...>
  local out=$1 prev=$2 seed=$3 extra=$4; shift 4
  [ -f $out/meta.json ] && return 0
  local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" "$@"); local ep=$(python3 -c "print(268*512/($n*0.95))")
  LEARNER_MEM=1 $PY python/minions_lattice_learner.py --data "$@" --t1 $prev/net.pt --init $prev/t2.pt --out $out.tmp --epochs $ep --seed $seed \
    $LEARN $extra > $out.train.log 2>&1 && rm -rf $out && mv $out.tmp $out
  local st=$?
  log "train $(basename $out) on $#: $n records, exit $st $(grep -h 'head: best' $out.train.log 2>/dev/null | tr '\n' ' ')"
  return $st
}
holdout() {  # holdout <net>: CPU held-out pass on unseen bn8 (background, logged)
  local n=$1 o=$1.holdout
  ( CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $A/data/bn8 --t1 $n/net.pt --init $n/t2.pt \
      --out $o --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 \
      --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 > $o.log 2>&1
    log "holdout $(basename $n) on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','energy_excess','t1_root_bce_excess')))" $o/meta.json 2>&1 | tail -1) (gen1365: prior_excess 0.2402 value 0.5404 node 0.5746 energy_excess 0.8830 t1_root_bce_excess 0.0274)" ) < /dev/null > /dev/null 2>&1 &
}
cm() {  # cm <name> <net>: 32 pairs vs gen1365; echoes the score
  [ -f $O/$1.done ] || { python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$2 \
    --b pw=16/0.5:t1x=bp=inf:vprior=100:$D/nets/gen1365 --pairs 32 --n1 800 --threads 32 --seed $3 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done; log "check $1: $(grep '^A score' $O/$1.log || tail -1 $O/$1.log)"; }
  grep -oP '^A score \K[0-9.]+' $O/$1.log
}
for x in K N; do [ -d $O/nets/${x}0 ] || cp -r $D/nets/gen1365 $O/nets/${x}0; done
for r in $(seq 1 8); do
  biggen $O/data/x$r $O/nets/K$((r - 1)) $((8000 + r))
  [ -f $O/data/x$r/DONE ] || { log "gen x$r failed"; exit 1; }
  for x in K N; do
    extra=""; [ $x = N ] && extra="--t2h-drop-kids"
    W=$(for g in $(seq $((r > 3 ? r - 2 : 1)) $r); do echo -n "$O/data/x$g "; done)
    train $O/nets/$x$r $O/nets/$x$((r - 1)) $((8000 + r)) "$extra" $W && continue
    W=$(for g in $(seq $((r > 2 ? r - 1 : 1)) $r); do echo -n "$O/data/x$g "; done)
    train $O/nets/$x$r $O/nets/$x$((r - 1)) $((8000 + r)) "$extra" $W || { log "train $x$r failed twice"; exit 1; }
  done
  for x in K N; do [ -f $O/nets/$x$r.holdout/meta.json ] || holdout $O/nets/$x$r; done
  case $r in 1|2|4|8)
    sk=$(cm chk_K${r}_vs_1365 $O/nets/K$r $((4300 + r))); sn=$(cm chk_N${r}_vs_1365 $O/nets/N$r $((4400 + r)))
    if python3 -c "import sys; sys.exit(0 if max(float('${sk:-0}'), float('${sn:-0}')) < 0.35 else 1)"; then
      log "STOP at round $r: both arms < 0.35 vs gen1365 (K $sk, N $sn)"; exit 1
    fi;;
  esac
done
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$2 \
    --b pw=16/0.5:t1x=bp=inf:vprior=100:$3 --pairs $5 --n1 800 --threads 32 --seed $4 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1
  log "$1: $(grep '^A score' $O/$1.log)"; touch $O/$1.done
}
m K8_vs_c16 $O/nets/K8 $A/nets/c16 4501 64
m N8_vs_c16 $O/nets/N8 $A/nets/c16 4502 64
m K8_vs_N8 $O/nets/K8 $O/nets/N8 4503 32
log "xchain2 done"
