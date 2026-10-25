#!/bin/bash
# Extension of overnight.sh (2026-10-25 morning): replicate b4 vs c8 (128 more games), then rounds 5-8 of both chains
# (existing gens/nets are skipped), final b8 vs c16 etc.
# Overnight 2026-10-25: does large-tree data help over generations? Equal-compute chains from gen1365.
#  0. Replicate train4: M3 vs C head to head (128 games), after train4 finishes.
#  1. Control chain c1..c8: the cycle's own recipe (production lattice-gen, ~21 min/gen; train from the previous
#     net on the last 8 data gens, epochs 0.5, the cycle's LEARN_FLAGS) -- 2 gens per round.
#     Big chain b1..b4: per round one cycle-style gen (bn) + one 20-min base-mode gen (bb: 4k bases, harvest >= 400
#     visits, node-only), train once on the last 8 cycle-style gens + the last 4 bb gens (all t2h records: train4's
#     unfiltered M3a scored 0.578 vs gen1365, filtered M3 0.516, control C 0.453; neither drifts values), with twice
#     the control's steps (one training per round vs two).
#     Both chains start from the cycle data window gen1358-1365 (read-only) and never touch the production chain.
#  2. Final: b4 vs c8 (128 games), b4 vs gen1365, c8 vs gen1365, plus deep-tree value quality.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; A=$D/chainexp; PY=python/.venv/bin/python
mkdir -p $A/nets $A/data
R=$A/results.txt
log() { echo "$(date +%H:%M) $*" >> $R; }
while pgrep -x overnight.sh > /dev/null; do sleep 30; done
BIN=./target/release/minions-engine
SP=pw=16/0.5:t1x=bp=inf:vprior=100:
match() {  # match <name> <A net dir> <B net dir> <seed> [pairs]
  [ -f $A/m_$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a $SP$2 --b $SP$3 --pairs ${5:-32} --n1 800 --threads 32 --seed $4 \
    --opening-turns 2 --even-bid --game-log $A/m_$1.jsonl > $A/m_$1.log 2>&1
  log "$1: $(grep '^A score' $A/m_$1.log)"; touch $A/m_$1.done
}
# 0. replication
T4=$D/bigtree/train4
match M3a_vs_C $T4/M3a $D/bigtree/train1/C 3801
match M3_vs_C $T4/M3 $D/bigtree/train1/C 3802
match b4_vs_c8_rep $A/nets/b4 $A/nets/c8 3821 64
# 1. chains
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
T2_RECORDS="--target-t1 9000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000"
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4"
cyclegen() {  # cyclegen <out dir> <net dir> <seed>
  [ -f $1/DONE ] && return
  rm -rf "${1:?}"; cp $D/openings.bin $1.pool.bin
  $BIN lattice-gen --out $1 --onnx $2 --secs 0 --start-turn-mean 10 --seed $3 --pool $1.pool.bin --n1 800 --n2 20 \
    $T2_RECORDS --lview --value-prior-tau 100 $GEN_FLAGS > $1.log 2>&1 && touch $1/DONE
  log "gen $(basename $1) by $(basename $2): exit $? $(grep -E '^ *[0-9]+s: games' $1.log | tail -1 | cut -c1-90)"
}
count() { $PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[3:], sub=sys.argv[1], min_turns=int(sys.argv[2])); print(len(r))" "$@"; }
TURNS=0  # t2h filter (records with >= TURNS turns behind their value; 0 = all)
train() {  # train <out net> <prev net> <seed> <steps> <data dirs...>
  local out=$1 prev=$2 seed=$3 steps=$4; shift 4
  [ -f $out/meta.json ] && return
  local n=$(count t2,t2h $TURNS "$@"); local ep=$(python3 -c "print($steps*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data "$@" --t2-sub t2,t2h --t2h-min-turns $TURNS --t1 $prev/net.pt --init $prev/t2.pt \
    --out $out.tmp --epochs $ep --seed $seed $LEARN > $out.train.log 2>&1 && rm -rf $out && mv $out.tmp $out
  log "train $(basename $out) from $(basename $prev): $n records, epochs $ep, $(grep -o '"node": [0-9.]*' $out.train.log | tail -1)"
}
[ -d $A/nets/c0 ] || cp -r $D/nets/gen1365 $A/nets/c0
[ -d $A/nets/b0 ] || cp -r $D/nets/gen1365 $A/nets/b0
CWIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
BWIN=$CWIN
BBIG=""
for r in 1 2 3 4 5 6 7 8; do
  for j in 1 2; do
    k=$((2 * r - 2 + j))
    cyclegen $A/data/c$k $A/nets/c$((k - 1)) $((5000 + k))
    CWIN="$CWIN $A/data/c$k"
    W=$(echo $CWIN | tr ' ' '\n' | tail -8 | tr '\n' ' ')
    train $A/nets/c$k $A/nets/c$((k - 1)) $((5000 + k)) 134 $W
  done
  cyclegen $A/data/bn$r $A/nets/b$((r - 1)) $((6000 + r))
  BWIN="$BWIN $A/data/bn$r"
  if [ ! -f $A/data/bb$r.done ]; then
    NET=$A/nets/b$((r - 1)) $S/bigtree/smoke.sh $A/data/bb$r 1200 && touch $A/data/bb$r.done
    log "big gen bb$r: $(grep -E '^ *[0-9]+s: games' $A/data/bb$r.log | tail -1 | cut -c1-140)"
  fi
  BBIG="$BBIG $A/data/bb$r"
  W=$(echo $BWIN | tr ' ' '\n' | tail -8 | tr '\n' ' ')
  BB=$(echo $BBIG | tr ' ' '\n' | tail -4 | tr '\n' ' ')
  train $A/nets/b$r $A/nets/b$((r - 1)) $((6000 + r)) 268 $W $BB
done
# 2. final
match b8_vs_c16 $A/nets/b8 $A/nets/c16 3831 64
match b8_vs_1365 $A/nets/b8 $D/nets/gen1365 3832
match c16_vs_1365 $A/nets/c16 $D/nets/gen1365 3833
match b8_vs_b4 $A/nets/b8 $A/nets/b4 3834
match c16_vs_c8 $A/nets/c16 $A/nets/c8 3835
log done2
