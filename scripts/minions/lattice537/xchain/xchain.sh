#!/bin/bash
# Exclusive large-tree chain (2026-10-25, user: large trees are the ONLY data source, tier 1 and tier 2, so no visit
# is wasted). From gen1365, 8 rounds; per round one 2400 s stepwise large-tree generation by K's net (4000 visits
# per base move, --keep-tree: the played turn's search goes on; --harvest-t1: every tier-1 node one record with its
# final statistics when it leaves the search; tier-2 harvest >= 400 with kid targets from node targets, explicit +
# implicit; 25% uniform base steps; energy groups at roots and nodes >= 800). Shared data: K_r (node + kid targets)
# and N_r (--t2h-drop-kids) each train from their own previous net on the last 3 rounds' data (2 if training fails),
# 268 steps (2x the control's 134: each round is ~2 control generations of compute), BCE value losses as the control.
# Final: K4 vs c8, K8 vs c16 (equal compute), K8 vs N8, K8 vs b8 (mixed big chain), K8 vs gen1365.
cd /home/matir/playground
while pgrep -x shrink_xy.sh > /dev/null || pgrep -x qbench.sh > /dev/null || pgrep -x round2.sh > /dev/null || pgrep -x eqtime.sh > /dev/null || pgrep -x combo.sh > /dev/null || pgrep -x bsfront.sh > /dev/null || pgrep -x bsfront2.sh > /dev/null || pgrep -x bsfix.sh > /dev/null || pgrep -x bs2.sh > /dev/null || pgrep -x bsval.sh > /dev/null || pgrep -x pick.sh > /dev/null; do sleep 30; done
WATCH=xchain.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/xchain; A=$D/chainexp; PY=python/.venv/bin/python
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
    --keep-tree --harvest-t1 --energy-min-visits 800 --harvest-kid-turns 1 --harvest-implicit --step-uniform-frac 0.25 \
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
done
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$2 \
    --b pw=16/0.5:t1x=bp=inf:vprior=100:$3 --pairs $5 --n1 800 --threads 32 --seed $4 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1
  log "$1: $(grep '^A score' $O/$1.log)"; touch $O/$1.done
}
m K8_vs_c16 $O/nets/K8 $A/nets/c16 4201 64
m K4_vs_c8 $O/nets/K4 $A/nets/c8 4202 32
m K8_vs_N8 $O/nets/K8 $O/nets/N8 4203 32
m K8_vs_b8 $O/nets/K8 $A/nets/b8 4204 32
m K8_vs_1365 $O/nets/K8 $D/nets/gen1365 4205 32
log done
