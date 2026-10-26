#!/bin/bash
# Longer test of kid training from node targets (2026-10-25, user): every harvested node target also trains the kid
# output at each parent, explicit and implicit (lattice-gen --harvest-kid-turns 1 --harvest-implicit), bases 25%
# uniform (--step-uniform-frac 0.25). One-step test: K vs N 0.512 (neutral, window diluted).
# Shared-data design: per round one cycle-style gen (bn) + one 20-min base-mode gen (bb), both by K's net; then K_r
# (node + kid targets) and N_r (--t2h-drop-kids: node targets only) each train from their own previous net on the
# same window (last 8 cycle-style gens + last 4 bb gens), --t2h-share 0.25, 268 steps (as the big chain). Only the
# kid targets differ; N's data is K's (off-policy for N). New recipe: MSE, sh4 distribution heads (+ --cdf2).
# Final: K8 vs N8 (128 g), K4 vs N4, K8 vs b8 (the node-only big chain), K8 vs gen1365.
cd /home/matir/playground
while pgrep -x share.sh > /dev/null || pgrep -x chain.sh > /dev/null || pgrep -fx "/bin/bash scripts/minions/lattice537/shrink/run.sh" > /dev/null; do sleep 30; done
WATCH=kchain.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/kidchain; PY=python/.venv/bin/python
BIN=$O/minions-engine  # frozen copy
R=$O/results.txt; mkdir -p $O/nets $O/data
log() { echo "$(date +%H:%M) $*" >> $R; }
GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
T2_RECORDS="--target-t1 9000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000"
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --cdf2 --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss mse --t2-sub t2,t2h --t2h-share 0.25"
cyclegen() {
  [ -f $1/DONE ] && return
  rm -rf "${1:?}"; cp $D/openings.bin $1.pool.bin
  $BIN lattice-gen --out $1 --onnx $2 --secs 0 --start-turn-mean 10 --seed $3 --pool $1.pool.bin --n1 800 --n2 20 \
    $T2_RECORDS --lview --value-prior-tau 100 $GEN_FLAGS > $1.log 2>&1 && touch $1/DONE
  log "gen $(basename $1) by $(basename $2): exit $? $(grep -E '^ *[0-9]+s: games' $1.log | tail -1 | cut -c1-90)"
}
train() {  # train <out> <prev> <seed> <extra flags> <data dirs...>
  local out=$1 prev=$2 seed=$3 extra=$4; shift 4
  [ -f $out/meta.json ] && return
  local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" "$@"); local ep=$(python3 -c "print(268*512/($n*0.95))")
  $PY python/minions_lattice_learner.py --data "$@" --t1 $prev/net.pt --init $prev/t2.pt --out $out.tmp --epochs $ep --seed $seed \
    $LEARN $extra > $out.train.log 2>&1 && rm -rf $out && mv $out.tmp $out
  log "train $(basename $out): $n records, $(grep -h 'head: best' $out.train.log 2>/dev/null | tr '\n' ' ')"
}
for x in K N; do [ -d $O/nets/${x}0 ] || cp -r $D/nets/gen1365 $O/nets/${x}0; done
CWIN=$(for g in $(seq 1358 1365); do echo -n "$D/data/gen$g "; done); BBIG=""
for r in $(seq 1 8); do
  cyclegen $O/data/bn$r $O/nets/K$((r - 1)) $((7000 + r))
  CWIN="$CWIN $O/data/bn$r"
  if [ ! -f $O/data/bb$r.done ]; then
    BIN=$BIN NET=$O/nets/K$((r - 1)) EXTRA="--harvest-kid-turns 1 --harvest-implicit --step-uniform-frac 0.25" \
      $S/bigtree/smoke.sh $O/data/bb$r 1200 && touch $O/data/bb$r.done
    log "big gen bb$r: $(grep -E '^ *[0-9]+s: games' $O/data/bb$r.log | tail -1 | cut -c1-200)"
  fi
  BBIG="$BBIG $O/data/bb$r"
  W="$(echo $CWIN | tr ' ' '\n' | tail -8 | tr '\n' ' ') $(echo $BBIG | tr ' ' '\n' | tail -4 | tr '\n' ' ')"
  train $O/nets/K$r $O/nets/K$((r - 1)) $((7000 + r)) "" $W
  train $O/nets/N$r $O/nets/N$((r - 1)) $((7000 + r)) "--t2h-drop-kids" $W
done
m() {
  [ -f $O/$1.done ] && return
  python3 $S/chunked_match.py ./target/release/minions-engine steps-match --a pw=16/0.5:t1x=bp=inf:vprior=100:$2 \
    --b pw=16/0.5:t1x=bp=inf:vprior=100:$3 --pairs $5 --n1 800 --threads 32 --seed $4 --opening-turns 2 --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1
  log "$1: $(grep '^A score' $O/$1.log)"; touch $O/$1.done
}
m K8_vs_N8 $O/nets/K8 $O/nets/N8 4101 64
m K4_vs_N4 $O/nets/K4 $O/nets/N4 4102 32
m K8_vs_b8 $O/nets/K8 $D/chainexp/nets/b8 4103 32
m K8_vs_1365 $O/nets/K8 $D/nets/gen1365 4104 32
log done
