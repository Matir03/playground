#!/bin/bash
# Steps-mode training loop: self-play with the latest net -> train on a window
# of recent generations (warm start) -> greedy matches (logged, not gating).
# Env: SEARCH, MOVE_SECS, MIN_VISITS, ARCH, START (first gen to produce), RECORDS, WINDOW, EPOCHS, EXPANSIONS, HEADS, WORKERS,
# LR, LEARN_FLAGS (extra learner flags), SP_FLAGS (extra steps-selfplay flags), EVAL_N (20 random past gens), EVAL_PAIRS (2 pairs = 4 games each), EVAL_MIN (31), EVAL_PAR (4),
# SAVE_TREES (1: save each generation's self-play trees under $D/trees/genN, ~4.5 GB, skipped when the Windows drive holding WSL's disk (HOST_DISK, /mnt/c) has under TREES_MIN_GB (10) free; only the newest TREES_KEEP (1) are kept)
# DISK_CAP_GB (50: after each self-play the oldest data/genN are deleted until $D is under this less ~6 GB for the next generation; the training window is never touched)
# LAG (1: train generation G-1 beside generation G's self-play, which then uses net G-2), SP_ENV (environment for steps-selfplay only, e.g. solver knobs; the file $D/sp_env overrides it, re-read every generation), EVAL_DELAY (60: seconds the background eval waits so self-play builds the new net's engine first)
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/steps
BIN=./target/release/minions-engine
PY=python/.venv/bin/python
ARCH=${ARCH:?set ARCH}
gen=${START:?set START}
RECORDS=${RECORDS:-1500000}
WINDOW=${WINDOW:-4}
EPOCHS=${EPOCHS:-3}
EXPANSIONS=${EXPANSIONS:-6000}
HEADS=${HEADS:-32}
WORKERS=${WORKERS:-8}
SP_FLAGS=${SP_FLAGS:-}
LR=${LR:-1e-3}
MATCH_EXP=${MATCH_EXP:-2000}
SEARCH=${SEARCH:-descent}      # self-play search; the matches always use best-first
MOVE_SECS=${MOVE_SECS:-30}
MIN_VISITS=${MIN_VISITS:-2}
SAVE_TREES=${SAVE_TREES:-1}
TREES_MIN_GB=${TREES_MIN_GB:-10}
HOST_DISK=${HOST_DISK:-/mnt/c}
DISK_CAP_GB=${DISK_CAP_GB:-50}
# Delete the oldest self-play data until $D fits DISK_CAP_GB with room for
# one more generation (trees ~4.5 GB + data ~0.6 GB). WSL's virtual disk
# lives on the Windows drive and never shrinks by itself, so this is what
# keeps it from filling that drive (it did, 2026-10-01).
prune_data() {
  local keep_from=$(( $1 - WINDOW - 1 )) g
  for g in $(ls $D/data | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do
    [ "$g" -ge "$keep_from" ] && break
    [ $(du -sm $D | cut -f1) -le $(( (DISK_CAP_GB - 6) * 1024 )) ] && break
    rm -rf $D/data/gen$g && echo "  pruned data/gen$g ($(du -sh $D | cut -f1) in $D)"
  done
}
evalfile() { if [[ $ARCH == mlp:* ]]; then echo $1/mlp.bin; elif [ -f $1/value_sparse.onnx ]; then echo $1/value_sparse.onnx; else echo $1/value.onnx; fi; }
# Greedy only (no search), for rating calibration: EVAL_PAIRS (2 pairs = 4
# games) against each of EVAL_N (20) generations drawn at random (seeded by the
# generation) from EVAL_MIN (31, the first net with today's input planes)
# onward. One steps-match process plays them in turn: the new net is loaded
# once, and loading (TensorRT engines) is most of a 4-game match's cost. It
# gates nothing, so it runs in the background beside the next generation's
# self-play, after EVAL_DELAY. Output goes to nets/genN.eval.out; the Elo fit
# reads the log plus that block.
eval_gen() {
  local g=$1 out=$D/nets/gen$1.eval.out log=$D/nets/gen$1.match.log
  sleep ${EVAL_DELAY:-60}
  local pool="" o bs=""
  for o in $(seq ${EVAL_MIN:-31} $((g - 1))); do [ -f $D/nets/gen$o/meta.json ] && pool="$pool $o"; done
  local opps=$(echo $pool | tr ' ' '\n' | awk -v s=$g 'BEGIN {srand(s)} {print rand(), $1}' | sort -n | head -${EVAL_N:-20} | cut -d' ' -f2 | sort -n)
  for o in $opps; do bs="$bs,$(evalfile $D/nets/gen$o)"; done
  {
    echo "=== gen $g: matches ($(date +%T))"
    $BIN steps-match --a $(evalfile $D/nets/gen$g) --b ${bs#,} --pairs ${EVAL_PAIRS:-2} --seed $((g * 1000)) > $log 2>&1 || tail -3 $log
    awk '/^B / {match($0, /gen[0-9]+/); o = substr($0, RSTART, RLENGTH)}
      /^Error/ {print "  " o ": " $0}
      /A score/ {match($0, /A wins [0-9]+, B wins [0-9]+, draws [0-9]+/); print substr($0, RSTART, RLENGTH) "  [vs " o "]"}' $log > $log.summary
    cat $log.summary
    awk '/^A wins/ {w += $3 + $8 / 2; n += $3 + $6 + $8; m++} END {if (n) printf "  score %.3f over %d games vs %d random past gens\n", w / n, n, m}' FS='[ ,]+' $log.summary
  } > $out.tmp 2>&1
  cat $D/cycle.log $out.tmp > $out.all
  $PY python/minions_steps_elo.py $D/elo.json $out.all | grep "^gen *$g " | sed "s/^/  elo: /" >> $out.tmp
  rm -f $out.all
  mv $out.tmp $out
}
# Train generation $1 on its window, warm-started from the net before it.
train_gen() {
  local g=$1 data="" w
  # DATA_FROM: the first generation of the current data regime (per-sample
  # resample targets from gen 537, 2026-10-03); from it on, older generations
  # stay out of the window.
  for w in $(seq $((g - WINDOW + 1)) $g); do { [ $g -lt ${DATA_FROM:-0} ] || [ $w -ge $DATA_FROM ]; } && [ -d $D/data/gen$w ] && data="$data $D/data/gen$w"; done
  echo "=== gen $g: train $ARCH on$data ($(date +%T))"
  # One retry: a transient "CUDA error: unknown error" killed gen 286's
  # training (2026-10-01) while self-play beside it carried on.
  # nets/genN.init, when present, names the checkpoint to start from instead
  # of the previous generation's (an architecture switch: res:64x6 from a
  # scratch-trained net, 2026-10-01).
  local try init=$D/nets/gen$((g - 1))/net.pt
  [ -f $D/nets/gen$g.init ] && init=$(cat $D/nets/gen$g.init) && echo "  init from $init"
  for try in 1 2; do
    $PY python/minions_steps_learner.py --data $data --arch "$ARCH" --out $D/nets/gen$g --init $init \
      --epochs $EPOCHS --lr $LR $LEARN_FLAGS > $D/nets/gen$g.train.log 2>&1 && break
    echo "train failed (try $try)"; tail -5 $D/nets/gen$g.train.log
    [ $try = 2 ] && return 1
    sleep 30
  done
  grep '^final' $D/nets/gen$g.train.log | $PY -c "import json,sys;m=json.loads(sys.stdin.read()[6:]);h=m['holdout'];print(f\"holdout mse {h['mse']:.5f} mae {h['mae']:.4f} r {h['r']:.4f} (prior mse {m['prior_mse']:.5f})\")"
}
# LAG=1: generation G's self-play uses net G-2 while net G-1 trains (and is
# then evaluated) beside it, so training costs no wall time; the data is one
# generation staler. Self-play always uses the newest finished net, so
# switching LAG on or off needs nothing else.
evalpid=""
while [ ! -f $D/STOP ]; do
  lagged=""
  if [ -f $D/nets/gen$((gen - 1))/meta.json ]; then
    spnet=$((gen - 1))
  elif [ "${LAG:-0}" = 1 ] && [ -f $D/nets/gen$((gen - 2))/meta.json ]; then
    spnet=$((gen - 2)); lagged=$((gen - 1))
  else
    echo "missing $D/nets/gen$((gen - 1))"; exit 1
  fi
  prev=$D/nets/gen$spnet
  echo "=== gen $gen: selfplay with gen$spnet ($(date +%T))"
  rm -rf $D/data/gen$gen; mkdir -p $D/data/gen$gen
  tree_flags=""
  if [ "$SAVE_TREES" = 1 ]; then
    free_gb=$(df --output=avail -BG $HOST_DISK | tail -1 | tr -dc 0-9)
    if [ "$free_gb" -ge "$TREES_MIN_GB" ]; then
      rm -rf "$D/trees/gen$gen"
      tree_flags="--save-trees $D/trees/gen$gen"
    else
      echo "  trees not saved: ${free_gb} GB free on $HOST_DISK < ${TREES_MIN_GB} GB"
    fi
  fi
  # $D/sp_env, when present, overrides SP_ENV from this generation on.
  sp_env=$SP_ENV; [ -f $D/sp_env ] && sp_env=$(cat $D/sp_env)
  echo "  self-play env: ${sp_env:-(none)}"
  if [ -n "$lagged" ]; then
    ( train_gen $lagged && EVAL_DELAY=0 eval_gen $lagged ) > $D/nets/gen$lagged.cycle.out 2>&1 &
    lagpid=$!
  fi
  # One retry: a transient cuBLAS init failure stopped gen 370's self-play
  # before it wrote anything (2026-10-02), and the cycle sat idle 9 hours.
  for try in 1 2; do
    env STEPS_BACKUP_EPS=${SP_BACKUP_EPS:-1e-4} $sp_env $BIN steps-selfplay --out $D/data/gen$gen --onnx $(evalfile $prev) --workers $WORKERS --heads $HEADS \
      --search $SEARCH --expansions $EXPANSIONS --move-secs $MOVE_SECS --min-visits $MIN_VISITS --target-records $RECORDS --chunk-records 20000 \
      --seed $((1000 + gen)) $SP_FLAGS $tree_flags 2>&1 | grep -E '^\[|^  resample|^  exact|^  profile|^  lazy|^  between|^  main thread|^done|^Error' | tail -10
    ls $D/data/gen$gen/chunk_*.bin > /dev/null 2>&1 && break
    echo "self-play wrote no data (try $try)"
    if [ $try = 2 ]; then [ -n "$lagged" ] && wait $lagpid; exit 1; fi
    rm -rf $D/data/gen$gen; mkdir -p $D/data/gen$gen
    [ -n "$tree_flags" ] && rm -rf "$D/trees/gen$gen"
    sleep 60
  done
  if [ -n "$tree_flags" ]; then
    echo "  trees: $(du -sh $D/trees/gen$gen | cut -f1) in $D/trees/gen$gen"
    $PY python/minions_steps_trees.py --index $D/trees --keep ${TREES_KEEP:-1} > /dev/null
  fi
  prune_data $gen
  if [ -n "$lagged" ]; then
    wait $lagpid; st=$?
    cat $D/nets/gen$lagged.cycle.out
    [ -f $D/nets/gen$lagged.eval.out ] && cat $D/nets/gen$lagged.eval.out
    [ $st = 0 ] || exit 1
  fi
  if [ "${LAG:-0}" != 1 ]; then
    train_gen $gen || exit 1
    # The previous generation's eval ran beside this one's self-play; its
    # block goes into the log in one piece.
    if [ -n "$evalpid" ]; then wait $evalpid; cat $D/nets/gen$((gen - 1)).eval.out; fi
    eval_gen $gen &
    evalpid=$!
  fi
  gen=$((gen + 1))
done
if [ -n "$evalpid" ]; then wait $evalpid; cat $D/nets/gen$((gen - 1)).eval.out; fi
echo "STOP file found; exiting"
