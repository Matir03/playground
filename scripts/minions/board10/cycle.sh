#!/bin/bash
# board10 (2026-11-10, user): Minions on the full game's 10x10 board (cargo feature board10: ten graveyards, eight to
# win, necromancers c2/h7), trained FROM SCRATCH with everything else as lattice537's current recipe (start_cycle.sh
# there): lattice two-tier search, qprp2 (quickp + rp2), take, MAX tier-1 backup, pw 16/0.5, vprior 100, the energy /
# cdf / cdf2 heads, MSE values, trunk pos:96x8 + tier 2 96x6, tier-2 phase 2 nodes per tier-1 record (n 512).
# Hyperparameters (LR, epochs, window, records per gen) are first guesses for a from-scratch start, to be refit.
# Loop: generate with the newest net -> train it on the last WINDOW gens -> next. Self-play and training never share
# the GPU (sequential). Every EVAL_EVERY gens, in line through chunked_match.py: vs gen g-EVAL_EVERY and vs the greedy
# bot (an absolute yardstick from scratch). Openings: the saved pool ($D/openings.bin, net-sampled turns from the start,
# start turn geometric mean START_MEAN), refilled with the current net when it runs low.
# Stop: touch $D/STOP (checked between generations). Launch via start_cycle.sh.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null
export MINIONS_N=10
D=data/models/minions/board10
S7=scripts/minions/lattice537
PY=python/.venv/bin/python
BIN=$D/bin/minions-engine
LR=${LR:-1e-3}
EPOCHS=${EPOCHS:-1}
WINDOW=${WINDOW:-4}
T1_ARCH=${T1_ARCH:-pos:96x8}
T2_ARCH=${T2_ARCH:-96x6}
EVAL_EVERY=${EVAL_EVERY:-6}
KEEP_DATA=${KEEP_DATA:-12}
START_MEAN=${START_MEAN:-10}
VPRIOR=${VPRIOR:-100}
mkdir -p $D/data $D/nets $D/explorer
if [ ! -f $D/nets/gen0/meta.json ]; then
  echo "=== gen 0: random init ($T1_ARCH, tier 2 $T2_ARCH) ($(date +%T))"
  $PY python/minions_lattice_learner.py --export-only --t1-arch $T1_ARCH --arch $T2_ARCH $LEARN_FLAGS --out $D/nets/gen0 > $D/nets/gen0.train.log 2>&1 \
    || { tail $D/nets/gen0.train.log; exit 1; }
fi
if [ -z "$START" ]; then
  START=1
  for g in $(ls $D/data | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do [ -f $D/data/gen$g/DONE ] && START=$((g + 1)); done
fi
gen=$START
POOL=$D/openings.bin
# Curriculum (user 2026-11-13: "if it's fitting so well, slowly move the distribution earlier and increase the turns
# left"): $D/curriculum holds "<opening depth median> <turns-left median> <gen of the last step>". After each trained
# gen, if tier 1's value fit (holdout t1_excess = BCE minus the targets' entropy) is below CURR_MAX_EXCESS and at
# least CURR_EVERY gens passed since the last step, the depth median drops by one (to OPEN_MIN) and the turns-left
# median rises by one (to LEFT_MAX). The opening pool is rebuilt whenever it was made under other medians.
CURR=$D/curriculum
[ -f $CURR ] || echo "${OPEN_MEDIAN:-16} ${LEFT_MEDIAN:-6} 0" > $CURR
# 2026-11-13 09:40 (user): "back to 30-turn games instead of 22" -- FULL_GAMES=1 (start_cycle.sh): no turns-left relabel,
# the opening's end keeps its real turn counter, so a game runs from depth D to the real cap (30 - D turns left); the
# curriculum then moves only the depth median (the second field is unused).
curr_flags() {
  local o l s; read o l s < $CURR
  # OPEN_ZERO (user 2026-11-13 11:25: "keep median 10 as long as there's non-trivial mass at 0"): that share starts at
  # the start position (depth 0).
  # OPEN_MONEY J (user 2026-11-14): each game's start position gets d extra dollars for one side, d uniform on -J..=J.
  if [ "${FULL_GAMES:-0}" = 1 ]; then echo "--open-turns-median $o --open-turns-spread ${OPEN_SPREAD:-3} --open-turns-zero-frac ${OPEN_ZERO:-0} --open-money-jitter ${OPEN_MONEY:-0}"; return; fi
  echo "--open-turns-median $o --open-turns-spread ${OPEN_SPREAD:-3} --turns-left-median $l"
}
curr_step() {  # curr_step <g>: after gen g trained
  local g=$1 o l s ex
  read o l s < $CURR
  ex=$(grep '^holdout after' $D/nets/gen$g.train.log | sed 's/^holdout after: //' | python3 -c "import sys,json; h=json.load(sys.stdin); print(h.get('t1_excess', h.get('t1_bce_excess', 1)))" 2>/dev/null)
  [ -z "$ex" ] && return
  if [ $((g - s)) -ge ${CURR_EVERY:-2} ] && python3 -c "import sys; sys.exit(0 if $ex < ${CURR_MAX_EXCESS:-0.01} else 1)" \
     && { [ $o -gt ${OPEN_MIN:-4} ] || { [ "${FULL_GAMES:-0}" != 1 ] && [ $l -lt ${LEFT_MAX:-18} ]; }; }; then
    [ $o -gt ${OPEN_MIN:-4} ] && o=$((o - 1))
    [ "${FULL_GAMES:-0}" != 1 ] && [ $l -lt ${LEFT_MAX:-18} ] && l=$((l + 1))
    echo "$o $l $g" > $CURR
    echo "  curriculum: t1_excess $ex -> $(curr_desc) (from gen $((g + 1)))"
  else
    echo "  curriculum: t1_excess $ex, holding $(curr_desc) (last step at gen $s)"
  fi
  # The end of the curriculum: the first gen trained under its final medians (gates the self-play evals).
  if [ ! -f $CURR.done ] && [ $o -le ${OPEN_MIN:-4} ] && { [ "${FULL_GAMES:-0}" = 1 ] || [ $l -ge ${LEFT_MAX:-18} ]; }; then
    echo $((g + 1)) > $CURR.done
    echo "  curriculum: final medians from gen $((g + 1)); evals vs gen g-$EVAL_EVERY from gen $((g + 1 + ${EVAL_AFTER:-3}))"
  fi
}
curr_desc() {
  local o l s; read o l s < $CURR
  if [ "${FULL_GAMES:-0}" = 1 ]; then echo "opening depth median $o, real 30-turn games"; else echo "opening depth median $o, turns left median $l"; fi
}
# Evals (user 2026-11-13: "start self evaluation after a few gens of the full curriculum"): from EVAL_AFTER gens after
# the curriculum's final medians, every EVAL_EVERY gens, gen g vs gen g-EVAL_EVERY (EVAL_GREEDY=1 adds the greedy bot).
eval_due() {
  local g=$1 d
  [ -f $CURR.done ] || return 1
  d=$(cat $CURR.done)
  [ $g -ge $((d + ${EVAL_AFTER:-3})) ] && [ $(((g - d - ${EVAL_AFTER:-3}) % EVAL_EVERY)) = 0 ]
}
refill() {  # refill <net> <cap>
  local t=$(date +%s)
  $BIN lattice-gen --out $D/data/refill --onnx $D/nets/gen$1 --start-turn-mean $START_MEAN --seed $RANDOM \
    --pool $POOL --refill-to $2 $OPEN_FLAGS $(curr_flags) > $D/data/refill.log 2>&1 || { echo "  pool refill failed"; tail -3 $D/data/refill.log; }
  rm -rf $D/data/refill
  echo "  pool refilled (cap $2) in $(($(date +%s) - t))s with gen$1"
}
train_gen() {  # train_gen <g>: gen g from gen g-1 on the last WINDOW gens of data
  local g=$1 data="" w try prev=$D/nets/gen$(($1 - 1))
  for w in $(seq $((g - WINDOW + 1)) $g); do [ -f $D/data/gen$w/DONE ] && data="$data $D/data/gen$w"; done
  echo "=== gen $g: train on$data ($(date +%T))"
  for try in 1 2; do
    $PY python/minions_lattice_learner.py --data $data --t1 $prev/net.pt --t1-arch $T1_ARCH --init $prev/t2.pt --arch $T2_ARCH \
      --out $D/nets/gen$g.tmp --epochs $EPOCHS --lr $LR --seed $g --t1-batch ${T1_BATCH:-256} $LEARN_FLAGS > $D/nets/gen$g.train.log 2>&1 && break
    echo "train failed (try $try)"; tail -5 $D/nets/gen$g.train.log
    [ $try = 2 ] && return 1
    sleep 30
  done
  rm -rf $D/nets/gen$g; mv $D/nets/gen$g.tmp $D/nets/gen$g
  grep -E '^(t2:|holdout)' $D/nets/gen$g.train.log | sed 's/^/  /'
}
eval_gen() {  # gen g vs gen g-EVAL_EVERY and vs greedy, 32 games each, one at a time
  local g=$1 b=$(($1 - EVAL_EVERY)) VP="$PW_SPEC"vprior=$VPRIOR:
  # greedy_late (2026-11-11): vs greedy from turn 20 (random turns), where the endgame-heavy curriculum trains first.
  # LATE_EVAL=1 adds greedy_late: off by default -- the first run (gen 0, 2026-11-11) hung in the unbounded SAT fallback on
  # random-20-turn 10x10 positions (2 games stuck in CaDiCaL for 25+ min, 14.6 GB).
  local opps="gen$b"; [ "${EVAL_GREEDY:-0}" = 1 ] && opps="greedy gen$b"; [ "${LATE_EVAL:-0}" = 1 ] && opps="$opps greedy_late"
  for opp in $opps; do
    local spec=greedy ot=2
    [ $opp = greedy_late ] && ot=${LATE_TURNS:-20}
    [ ${opp#greedy} = $opp ] && spec=$VP$D/nets/$opp
    [ ${opp#greedy} = $opp ] && [ ! -f $D/nets/$opp/meta.json ] && continue
    MATCH_LOCKS=gpu_match.lock timeout ${EVAL_TIMEOUT:-7200} python3 $S7/chunked_match.py $BIN steps-match --a $VP$D/nets/gen$g --b $spec \
      --pairs ${EVAL_PAIRS:-16} --n1 ${EVAL_N1:-800} --threads 16 --seed $((g * 1000 + 7)) --opening-turns $ot --even-bid \
      --game-log $D/explorer/eval${g}_$opp.jsonl > $D/explorer/eval${g}_$opp.log 2>&1
    echo "  eval: gen $g vs $opp $(grep '^A score' $D/explorer/eval${g}_$opp.log || tail -1 $D/explorer/eval${g}_$opp.log) ($(date +%T))"
  done
}
while [ ! -f $D/STOP ]; do
  sp=$((gen - 1))
  echo "=== gen $gen: generate with gen$sp ($(date +%T))"
  if [ ! -f $POOL ] || [ $((gen % ${REFILL_EVERY:-10})) = 1 ] || [ "$(cat $POOL.curr 2>/dev/null)" != "$(curr_flags)" ]; then
    rm -f $POOL; refill $sp ${POOL_MIN:-4096}; curr_flags > $POOL.curr
  fi
  for try in 1 2; do
    rm -rf $D/data/gen$gen
    $BIN lattice-gen --out $D/data/gen$gen --onnx $D/nets/gen$sp --secs ${GEN_SECS:-0} --start-turn-mean $START_MEAN \
      --seed $((1000 + gen)) --pool $POOL --n1 ${N1:-800} --n2 ${N2:-20} $T2_RECORDS --lview --value-prior-tau $VPRIOR $GEN_FLAGS $(curr_flags) $SEARCH_FLAGS > $D/data/gen$gen.log 2>&1
    st=$?
    ls $D/data/gen$gen/t2/chunk_*.bin > /dev/null 2>&1 && [ $st = 0 ] && break
    echo "generation failed (status $st, try $try)"; tail -5 $D/data/gen$gen.log
    [ $try = 2 ] && exit 1
    sleep 60
  done
  touch $D/data/gen$gen/DONE
  grep -E '^  [0-9]+s:' $D/data/gen$gen.log | tail -1
  train_gen $gen || exit 1
  curr_step $gen
  # evals in line (one GPU job at a time; ~10 min per 6 gens)
  eval_due $gen && eval_gen $gen
  old=$((gen - KEEP_DATA))
  [ $old -ge 1 ] && rm -rf $D/data/gen$old
  gen=$((gen + 1))
done
echo "=== stopped ($(date '+%m-%d %T'))"
