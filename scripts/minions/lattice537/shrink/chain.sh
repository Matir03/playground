#!/bin/bash
# Shrinkage max backup in the chain (2026-10-25, user: does it help over generations?). From gen1365, s1..s8 with the
# control chain's exact recipe (chainexp/overnight.sh: GEN_FLAGS, T2_RECORDS, LEARN, 134 steps on the last 8 gens,
# BCE value losses as the control used) except the tier-1 TARGETS use the consistent shrinkage (2026-10-25, user: the
# true-max + ln k version; children shrink toward the established max (>= 4 visits) with n0 = 1 + 0.5 ln(1 + k)),
# recomputed from the tree at record time (--target-shrink 1:0.5:4) while the search keeps plain max: inside the
# search shrinkage lost every play test (0.44-0.46) because it hides late-found refutations (xy/refute.sh).
# Compared with the existing control chain c1..c8 (chainexp/nets).
cd /home/matir/playground
while pgrep -fx "/bin/bash scripts/minions/lattice537/shrink/run.sh" > /dev/null || pgrep -x run2.sh > /dev/null || pgrep -x xsmoke.sh > /dev/null || pgrep -x xchain.sh > /dev/null || pgrep -x bsfront.sh > /dev/null || pgrep -x bsfront2.sh > /dev/null || pgrep -x bsfix.sh > /dev/null || pgrep -x bs2.sh > /dev/null || pgrep -x bsval.sh > /dev/null || pgrep -x pick.sh > /dev/null || pgrep -x shrink_xy.sh > /dev/null || ! grep -q " run2 done$" data/models/minions/lattice537/shrink/results.txt 2>/dev/null; do sleep 30; done
WATCH=chain.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/shrink; A=$D/chainexp; PY=python/.venv/bin/python
R=$O/chain.txt; mkdir -p $O/nets $O/data
log() { echo "$(date +%H:%M) $*" >> $R; }
BIN=$O/minions-engine3
SHR="--target-shrink 1:0.5:4"
log "variant: $SHR (targets only; search plain max)"
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48 $SHR"
T2_RECORDS="--target-t1 9000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000"
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce"
cyclegen() {
  [ -f $1/DONE ] && return
  rm -rf "${1:?}"; cp $D/openings.bin $1.pool.bin
  $BIN lattice-gen --out $1 --onnx $2 --secs 0 --start-turn-mean 10 --seed $3 --pool $1.pool.bin --n1 800 --n2 20 \
    $T2_RECORDS --lview --value-prior-tau 100 $GEN_FLAGS > $1.log 2>&1 && touch $1/DONE
  log "gen $(basename $1) by $(basename $2): exit $? $(grep -E '^ *[0-9]+s: games' $1.log | tail -1 | cut -c1-90)"
}
train() {
  local out=$1 prev=$2 seed=$3; shift 3
  [ -f $out/meta.json ] && return
  local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2'); print(len(r))" "$@"); local ep=$(python3 -c "print(134*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data "$@" --t1 $prev/net.pt --init $prev/t2.pt --out $out.tmp --epochs $ep --seed $seed $LEARN \
    > $out.train.log 2>&1 && rm -rf $out && mv $out.tmp $out
  log "train $(basename $out): $n records, epochs $ep"
}
[ -d $O/nets/s0 ] || cp -r $D/nets/gen1365 $O/nets/s0
WIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done)
for k in $(seq 1 8); do
  cyclegen $O/data/s$k $O/nets/s$((k - 1)) $((5000 + k))
  WIN="$WIN $O/data/s$k"
  train $O/nets/s$k $O/nets/s$((k - 1)) $((5000 + k)) $(echo $WIN | tr ' ' '\n' | tail -8)
done
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py $BIN steps-match --a "$2" --b "$3" --pairs $5 --n1 800 --threads 32 --seed $4 \
    --opening-turns 2 --even-bid --game-log $O/$1.jsonl > $O/$1.log 2>&1
  log "$1: $(grep '^A score' $O/$1.log)"; touch $O/$1.done
}
P=pw=16/0.5:t1x=bp=inf:vprior=100:
# Net quality under the same (production) search, then each chain under its own search.
m s8_vs_c8 $P$O/nets/s8 $P$A/nets/c8 4021 64
m s4_vs_c4 $P$O/nets/s4 $P$A/nets/c4 4022 32
m s8_vs_1365 $P$O/nets/s8 $P$D/nets/gen1365 4023 32
log done
