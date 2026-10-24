#!/bin/bash
# Turn-lattice training loop (docs/minions-lattice.md), from random init:
# lattice-gen with the newest nets -> joint tier-1/tier-2 training on a window
# of recent generations (warm start) -> occasional matches against earlier
# generations (logged, gating nothing).
# LAG: generation G generates with net G-2 while net G-1 trains beside it
# (the GPU is far from busy during generation), so training costs no wall
# time. Generation always uses the newest finished net.
# Env: START (first generation to produce; default: the one after the newest
# data/genN/DONE), GEN_SECS (600), WINDOW (4), EPOCHS (2), LR (1e-3),
# T1_ARCH (res:64x6), T2_ARCH (32x2), the opening: games start MAX_TURNS - G
# turns in (30 - G), G geometric with median FEMED0 (2: turn 28) at gen
# FEMED_FROM (11), + FEMED_SLOPE (0.1) per gen, capped at FEMED_MAX (30) (the
# user's call 2026-10-04: start end-heavy, loosen as the net learns;
# gens 1-10 used a mean of 10 + 0.2 G), EVAL_EVERY (10), EVAL_PAIRS (4),
# EVAL_N1 (100), GEN_FLAGS (extra lattice-gen flags), KEEP_DATA (12 newest
# generations of data kept), the opening pool (from 2026-10-04 gen 73):
# games start from saved openings in $D/openings.bin; when a generation leaves
# fewer than half of POOL_CAP, the pool is refilled to POOL_CAP in one batched
# run with that generation's net and median (openings may be a few gens
# stale); POOL_CAP = POOL_GENS (10) x the last generation's games, at least
# POOL_MIN (4096).
# Stop: touch $D/STOP (checked between generations).
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice
BIN=./target/release/minions-engine
PY=python/.venv/bin/python
GEN_SECS=${GEN_SECS:-600}
WINDOW=${WINDOW:-4}
EPOCHS=${EPOCHS:-2}
LR=${LR:-1e-3}
T1_ARCH=${T1_ARCH:-res:64x6}
T2_ARCH=${T2_ARCH:-32x2}
EVAL_EVERY=${EVAL_EVERY:-10}
KEEP_DATA=${KEEP_DATA:-12}
mkdir -p $D/data $D/nets
if [ ! -f $D/nets/gen0/meta.json ]; then
  echo "=== gen 0: random init ($T1_ARCH, tier 2 $T2_ARCH) ($(date +%T))"
  $PY python/minions_lattice_learner.py --export-only --t1-arch $T1_ARCH --arch $T2_ARCH --out $D/nets/gen0 > $D/nets/gen0.train.log 2>&1 || { tail $D/nets/gen0.train.log; exit 1; }
fi
if [ -z "$START" ]; then
  START=1
  for g in $(ls $D/data | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do [ -f $D/data/gen$g/DONE ] && START=$((g + 1)); done
fi
gen=$START
POOL=$D/openings.bin
pool_size() { [ -f $POOL ] && echo $((($(stat -c %s $POOL) - 8) / 133)) || echo 0; }
refill() {  # refill <net> <median> <cap>
  local t=$(date +%s)
  $BIN lattice-gen --out $D/data/refill --onnx $D/nets/gen$1 --from-end-median $2 --seed $RANDOM \
    --pool $POOL --refill-to $3 > $D/data/refill.log 2>&1 || { echo "  pool refill failed"; tail -3 $D/data/refill.log; }
  rm -rf $D/data/refill
  echo "  pool refilled to $(pool_size) (cap $3) in $(($(date +%s) - t))s with gen$1"
}
femed() { awk -v g=$1 -v f=${FEMED_FROM:-11} -v a=${FEMED0:-2} -v b=${FEMED_SLOPE:-0.1} -v m=${FEMED_MAX:-30} 'BEGIN {x = a + b * (g - f); if (x < a) x = a; if (x > m) x = m; printf "%.1f", x}'; }
train_gen() {
  local g=$1 data="" w try
  for w in $(seq $((g - WINDOW + 1)) $g); do [ -f $D/data/gen$w/DONE ] && data="$data $D/data/gen$w"; done
  echo "=== gen $g: train on$data ($(date +%T))"
  local prev=$D/nets/gen$((g - 1))
  for try in 1 2; do
    $PY python/minions_lattice_learner.py --data $data --t1 $prev/net.pt --t1-arch $T1_ARCH --init $prev/t2.pt --arch $T2_ARCH \
      --out $D/nets/gen$g.tmp --epochs $EPOCHS --lr $LR --seed $g $LEARN_FLAGS > $D/nets/gen$g.train.log 2>&1 && break
    echo "train failed (try $try)"; tail -5 $D/nets/gen$g.train.log
    [ $try = 2 ] && return 1
    sleep 30
  done
  rm -rf $D/nets/gen$g; mv $D/nets/gen$g.tmp $D/nets/gen$g
  grep -E '^(t2:|holdout)' $D/nets/gen$g.train.log | sed 's/^/  /'
}
# Matches against earlier generations: EVAL_PAIRS pairs (random openings,
# seats swapped) at EVAL_N1 tier-1 visits a turn, against gens g-10, g-20,
# g-40 where they exist (~90 s per opponent beside generation: ~4% of the
# cycle at EVAL_EVERY 10).
eval_gen() {
  local g=$1 bs="" k
  for k in 10 20 40; do [ $((g - k)) -ge 0 ] && [ -f $D/nets/gen$((g - k))/meta.json ] && bs="$bs,$D/nets/gen$((g - k))"; done
  [ -z "$bs" ] && return
  echo "=== gen $g: matches ($(date +%T))"
  $BIN steps-match --a $D/nets/gen$g --b ${bs#,} --pairs ${EVAL_PAIRS:-4} --n1 ${EVAL_N1:-100} --threads 16 --seed $((g * 1000)) 2>&1 \
    | grep -E '^B |A score|^Error' | sed 's/^/  /'
  echo "  matches done ($(date +%T))"
}
while [ ! -f $D/STOP ]; do
  lagged=""
  if [ -f $D/nets/gen$((gen - 1))/meta.json ]; then
    spnet=$((gen - 1))
  elif [ -f $D/nets/gen$((gen - 2))/meta.json ]; then
    spnet=$((gen - 2)); lagged=$((gen - 1))
  else
    echo "missing $D/nets/gen$((gen - 1))"; exit 1
  fi
  f=$(femed $gen)
  echo "=== gen $gen: generate with gen$spnet, from-end median $f ($(date +%T))"
  if [ -n "$lagged" ]; then
    (
      train_gen $lagged || exit 1
      if [ $((lagged % EVAL_EVERY)) = 0 ]; then eval_gen $lagged; fi
      exit 0
    ) > $D/nets/gen$lagged.cycle.out 2>&1 &
    lagpid=$!
  fi
  if [ ! -f $POOL ]; then refill $spnet $f ${POOL_MIN:-4096}; fi
  for try in 1 2; do
    rm -rf $D/data/gen$gen
    $BIN lattice-gen --out $D/data/gen$gen --onnx $D/nets/gen$spnet --secs $GEN_SECS --from-end-median $f \
      --seed $((1000 + gen)) --pool $POOL $GEN_FLAGS > $D/data/gen$gen.log 2>&1
    st=$?
    ls $D/data/gen$gen/t2/chunk_*.bin > /dev/null 2>&1 && [ $st = 0 ] && break
    echo "generation failed (status $st, try $try)"; tail -5 $D/data/gen$gen.log
    if [ $try = 2 ]; then [ -n "$lagged" ] && wait $lagpid; exit 1; fi
    sleep 60
  done
  touch $D/data/gen$gen/DONE
  grep -E '^  [0-9]+s:' $D/data/gen$gen.log | tail -1
  grep -E '^    (thread|lattice runner)' $D/data/gen$gen.log | tail -2
  echo "  data: $(du -sh $D/data/gen$gen | cut -f1)"
  games=$(grep -E '^  [0-9]+s: games' $D/data/gen$gen.log | tail -1 | sed 's/.*games \([0-9]*\).*/\1/')
  cap=$((${POOL_GENS:-10} * ${games:-0})); [ $cap -lt ${POOL_MIN:-4096} ] && cap=${POOL_MIN:-4096}
  left=$(pool_size)
  echo "  pool: $left left of cap $cap"
  if [ $left -lt $((cap / 2)) ]; then refill $spnet $f $cap; fi
  # Keep the newest KEEP_DATA generations of data.
  for g in $(ls $D/data | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do
    [ $g -le $((gen - KEEP_DATA)) ] && rm -rf $D/data/gen$g $D/data/gen$g.log
  done
  if [ -n "$lagged" ]; then
    wait $lagpid; st=$?
    cat $D/nets/gen$lagged.cycle.out
    [ $st = 0 ] || { echo "gen $lagged training failed"; exit 1; }
  fi
  gen=$((gen + 1))
done
echo "stopped ($(date +%T))"
