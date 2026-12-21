#!/bin/bash
# board10_gen_v1 (Generaling / Techline + Multi-Board gen g1+ production cycle script):
# Isolated 10x10 Generaling training loop generating `g1, g2, ...` from Phase-0 Split-Global
# seed net `nets/g0` (warm-started from `nets/g0_split_global` / `nets/g0_split_global_v2`).
#
# Production invariants:
# - `choom -n 0` OOM guard, `LATTICE_STATIC_TRT=1`, `--cuda-graph`, isolated `TMPDIR`, `flock`
# - Canonical `s*`-era (`board10_spells` `aab0502`) defaults baked into BOTH Rust
#   (`T1Params::s_era_default()`, `GenConfig::s_era_default()`, bare `lattice-match` specs) and
#   Python (`S_ERA_LEARN_DEFAULTS` via `--preset s-era`: `pairwise_ver`, `energy_detach`,
#   `energy_weight=0.2`, `energy_var_l2=5e-3`, `within_fate`, `outcome_weight=0.2`, `swa_start=0.5`,
#   `freeze_bn`, `t2_per_record_norm`, `adam_no_decay_1d`, `opt_warm_schedule=cosine`, etc.)
# - Permanent `game_id: u64`-disjoint `fixed_holdout`
# - Automatic `g1, g2, ...` promotion gates via `lattice-match --generaling` (vs champion &
#   vs `--greedy-techline-b` Phase-1.0 baseline)
# - Clean graceful stop between generations: `touch $D/STOP`
#
# NEVER touches live `scripts/minions/board10_spells` or `data/models/minions/board10_spells`!
set -uo pipefail
cd /home/matir/playground

D=${D:-/home/matir/playground/data/models/minions/board10_gen_v1}
S=${S:-/home/matir/playground/scripts/minions/board10_gen_v1}
PY=${PY:-python/.venv/bin/python}
BIN=${BIN:-$D/bin/minions-engine.gen}

if [ ! -f scripts/ort-env.sh ]; then
  echo "ERROR: missing scripts/ort-env.sh" >&2
  exit 1
fi
# shellcheck disable=SC1091
source scripts/ort-env.sh > /dev/null
if [ -z "${ORT_DYLIB_PATH:-}" ] || [ ! -f "$ORT_DYLIB_PATH" ]; then
  echo "ERROR: ORT_DYLIB_PATH not resolved (${ORT_DYLIB_PATH:-unset})" >&2
  exit 1
fi

mkdir -p "$D/nets" "$D/data" "$D/bin" "$D/tmp"

# Single-instance guard
exec 9> "$D/cycle.lock"
if ! flock -n 9; then
  echo "ERROR: another board10_gen_v1 cycle.sh is already running ($D/cycle.lock)" >&2
  exit 1
fi

export MINIONS_N=10
export LATTICE_STATIC_TRT=${LATTICE_STATIC_TRT:-1}
export LATTICE_CUDA_GRAPH=${LATTICE_CUDA_GRAPH:-1}
export LATTICE_CG1_BOARD="${LATTICE_CG1_BOARD:-16,32,64,128}"
export LATTICE_CG1_WORLD="${LATTICE_CG1_WORLD:-32,64,128,256}"
export LATTICE_EVICT=${LATTICE_EVICT:-3}
export LATTICE_FOLLOW_SPAWN_MRV=${LATTICE_FOLLOW_SPAWN_MRV:-1}
export LATTICE_SPAWN_INHERIT=${LATTICE_SPAWN_INHERIT:-1}
export LATTICE_SINK_TRUNKS=${LATTICE_SINK_TRUNKS:-root}
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export LATTICE_CUDA_SYNC=${LATTICE_CUDA_SYNC:-yield}
export STEPS_FATE_DISPROVE=${STEPS_FATE_DISPROVE:-1}
export STEPS_LEGAL=${STEPS_LEGAL:-1}
export STEPS_EXACT_MEMO=${STEPS_EXACT_MEMO:-1}
export STEPS_INC=${STEPS_INC:-1}
export STEPS_DP_REALIZE=${STEPS_DP_REALIZE:-1}
export STEPS_PLAN_VERIFY_SHALLOW=${STEPS_PLAN_VERIFY_SHALLOW:-0}
export STEPS_PLAN_VERIFY_BUDGET=${STEPS_PLAN_VERIFY_BUDGET:-1000}
export STEPS_PLAN_VERIFY_DEEP=${STEPS_PLAN_VERIFY_DEEP:-1}
export OOM_ADJ=${OOM_ADJ:-0}
export TMPDIR="${TMPDIR:-$D/tmp}"

# Generaling + Multi-Board parameters (Rust `s*`-era defaults handle T1Params/ROOTED/spells search)
export SPELLS_WAVE=${SPELLS_WAVE:-6}
export SPELLS_DET_K=${SPELLS_DET_K:-4}
export SPELLS_SP_DET_K=${SPELLS_SP_DET_K:-4}
export NUM_BOARDS=${NUM_BOARDS:-1}
export EV_MODE=${EV_MODE:-comonotone}
export PLY3_EBM=${PLY3_EBM:-0}
export POINTS_TO_WIN=${POINTS_TO_WIN:-1}
export TURN_CAP=${TURN_CAP:-50}

# Self-play & training hyperparameters (inheriting canonical s*-era defaults from Rust & Python)
export WORKERS=${WORKERS:-8}
export GAMES_PER_WORKER=${GAMES_PER_WORKER:-8}
export N1=${N1:-200}
export INFLIGHT=${INFLIGHT:-16}
export TARGET_T1=${TARGET_T1:-2400}
export GEN_SECS=${GEN_SECS:-0}
export T1_MIN_VISITS=${T1_MIN_VISITS:-16}
export LEARN_PRESET=${LEARN_PRESET:-s-era}
export ENERGY_MIN_GROUP_VISITS=${ENERGY_MIN_GROUP_VISITS:-$((N1 * 3 / 4))}
export LR=${LR:-1.5e-4}
export EPOCHS=${EPOCHS:-1.0}
export T1_BATCH=${T1_BATCH:-512}
export T2_BATCH=${T2_BATCH:-512}
export T1_ARCH=${T1_ARCH:-pos:128x10}
export T2_ARCH=${T2_ARCH:-48x6}
export WINDOW=${WINDOW:-12}
export MIN_WINDOW=${MIN_WINDOW:-1}
export KEEP_DATA=${KEEP_DATA:-16}
export KEEP_TRT_CACHES=${KEEP_TRT_CACHES:-4}
export CHAIN=${CHAIN:-1}
export CHECK_EVERY=${CHECK_EVERY:-2}
export CHECK_PAIRS=${CHECK_PAIRS:-40}
export EVAL_N1=${EVAL_N1:-200}
export PROMOTE_SCORE=${PROMOTE_SCORE:-0.53}
export GREEDY_GATE_EVERY=${GREEDY_GATE_EVERY:-4}
export FIXED_HOLDOUT_DIR=${FIXED_HOLDOUT_DIR:-$D/fixed_holdout}
export HOLDOUT_WORKERS=${HOLDOUT_WORKERS:-4}
export HOLDOUT_GAMES_PER_WORKER=${HOLDOUT_GAMES_PER_WORKER:-4}
export HOLDOUT_SEED=${HOLDOUT_SEED:-999999}
export RANDOM_MAP_FRAC=${RANDOM_MAP_FRAC:-1.0}
export WATER_FRAC=${WATER_FRAC:-1.0}

# Optional override hooks (empty by default: Rust GenConfig/T1Params::s_era_default() &
# Python S_ERA_LEARN_DEFAULTS supply the exact canonical board10_spells aab0502 recipe).
export SEARCH_FLAGS="${SEARCH_FLAGS:-}"
export VP="${VP:-}"
export LEARN_FLAGS="${LEARN_FLAGS:-}"

if ! [[ "$NUM_BOARDS" =~ ^[1-5]$ ]]; then
  echo "ERROR: NUM_BOARDS must be in 1..5 (got '$NUM_BOARDS')" >&2
  exit 1
fi
if [ "$T1_MIN_VISITS" -lt 16 ]; then
  echo "ERROR: T1_MIN_VISITS must be >= 16 (got '$T1_MIN_VISITS')" >&2
  exit 1
fi

run_oom() {
  choom -n "$OOM_ADJ" -- "$@"
}

# Build/install isolated binary snapshot if missing
if [ ! -x "$BIN" ]; then
  if [ -x /home/matir/playground/target-gen/release/minions-engine ]; then
    cp -f /home/matir/playground/target-gen/release/minions-engine "$BIN"
  elif [ -x /home/matir/playground/target/release/minions-engine ]; then
    cp -f /home/matir/playground/target/release/minions-engine "$BIN"
  else
    echo "=== building release minions-engine binary for board10_gen_v1..."
    CARGO_TARGET_DIR=/home/matir/playground/target-gen CARGO_BUILD_JOBS=2 choom -n +500 -- \
      cargo build --release -p minions-engine --features board10 --bin minions-engine || exit 1
    cp -f /home/matir/playground/target-gen/release/minions-engine "$BIN"
  fi
fi
if ! "$BIN" lattice-gen --help 2>&1 | grep -q -- "--legacy-defaults"; then
  echo "ERROR: $BIN lacks s*-era defaults (--legacy-defaults missing); rebuild minions-engine.gen" >&2
  exit 1
fi

# Resolve seed net g0 from Phase-0 distilled checkpoint if g0 does not exist yet
if [ ! -f "$D/nets/g0/meta.json" ]; then
  SEED_SRC=""
  if [ -f "$D/nets/g0_split_global/meta.json" ]; then
    SEED_SRC="$D/nets/g0_split_global"
  elif [ -f "$D/nets/g0_init/meta.json" ]; then
    SEED_SRC="$D/nets/g0_init"
  else
    echo "ERROR: missing Phase-0 seed net under $D/nets/{g0,g0_split_global,g0_init}" >&2
    exit 1
  fi
  echo "=== initializing $D/nets/g0 from $SEED_SRC (preserving pre-built static TRT caches)"
  mkdir -p "$D/nets/g0"
  for item in "$SEED_SRC"/*; do
    [ -e "$item" ] || continue
    cp -r "$item" "$D/nets/g0/"
  done
fi

is_gen_net() {
  local d=$1
  "$PY" - "$d" <<'EOF'
import json, os, sys
d = sys.argv[1]
for req in ("t0.onnx", "tier1_board.onnx", "tier1_world_head.onnx", "tier2.onnx", "tier2_energy.onnx", "gen_core.onnx", "lattice.json"):
    fp = os.path.join(d, req)
    if not os.path.isfile(fp):
        print(f"ERROR: {d} missing required file {req}", file=sys.stderr)
        sys.exit(1)
with open(os.path.join(d, "lattice.json")) as f:
    j = json.load(f)
if not (j.get("t1_split_global") and j.get("generaling_enabled") and j.get("arb_roster") and j.get("spells_enabled")):
    print(f"ERROR: {d}/lattice.json is not a split-global generaling checkpoint: {j}", file=sys.stderr)
    sys.exit(1)
EOF
}

if ! is_gen_net "$D/nets/g0"; then
  exit 1
fi

champ() { cat "$D/champion" 2>/dev/null || echo 0; }
base() {
  if [ "$CHAIN" = 1 ] && [ -f "$D/chain" ]; then
    cat "$D/chain"
  else
    champ
  fi
}

[ -f "$D/champion" ] || echo 0 > "$D/champion"
if [ "$CHAIN" = 1 ] && [ ! -f "$D/chain" ]; then
  champ > "$D/chain"
fi

if [ -z "${START:-}" ]; then
  START=1
  for g in $(ls "$D/data" 2>/dev/null | sed -n 's/^g\([0-9]*\)$/\1/p' | sort -n); do
    [ -f "$D/data/g$g/DONE" ] && START=$((g + 1))
  done
  b_init=$(base)
  if [[ "$b_init" =~ ^[0-9]+$ ]] && [ -f "$D/nets/g$b_init/meta.json" ] && [ $((b_init + 1)) -gt "$START" ]; then
    START=$((b_init + 1))
  fi
fi
gen=$START

PLY3_FLAG=""
if [ "$PLY3_EBM" = 1 ]; then
  PLY3_FLAG="--ply3-ebm"
fi

prune_trt_caches() {
  local cur=$1 keep=${KEEP_TRT_CACHES:-4}
  local c_champ c_chain old
  c_champ=$(champ)
  c_chain=$(cat "$D/chain" 2>/dev/null || true)
  for old in $(ls "$D/nets" 2>/dev/null | sed -n 's/^g\([0-9]*\)$/\1/p' | sort -n); do
    [ "$old" -le $((cur - keep)) ] || continue
    [ "$old" = "$c_champ" ] && continue
    [ -n "$c_chain" ] && [ "$old" = "$c_chain" ] && continue
    rm -rf "$D/nets/g$old/"*.trt_cache
  done
}

train_gen() {
  local g=$1 data="" w try prev="$D/nets/g$(base)"
  for w in $(seq $((g - WINDOW + 1)) "$g"); do
    [ "$w" -lt 1 ] && continue
    [ -f "$D/data/g$w/DONE" ] || continue
    data="$data $D/data/g$w"
  done
  local have
  have=$(echo "$data" | wc -w)
  if [ "$have" -lt "$MIN_WINDOW" ]; then
    echo "=== g$g: $have of $MIN_WINDOW generations available; copying g$(base)"
    rm -rf "$D/nets/g$g"
    mkdir -p "$D/nets/g$g"
    for item in "$prev"/*; do
      [ -e "$item" ] || continue
      case "$(basename "$item")" in
        *.trt_cache) continue ;;
      esac
      cp -r "$item" "$D/nets/g$g/"
    done
    touch "$D/nets/g$g/COPY"
    return 0
  fi

  local ho_args=()
  if [ -d "$FIXED_HOLDOUT_DIR" ]; then
    ho_args=(--fixed-holdout-dir "$FIXED_HOLDOUT_DIR")
  fi
  local opt_args=()
  if [ -f "$prev/opt.pt" ]; then
    opt_args=(--opt-init "$prev/opt.pt")
  fi
  local gen_init_args=()
  if [ -f "$prev/gen.pt" ]; then
    gen_init_args=(--gen-init "$prev/gen.pt")
  fi

  echo "=== g$g: train on$data ($(date +%T))"
  touch "$D/training.busy"
  local ok=0
  for try in 1 2; do
    rm -rf "$D/nets/g$g.tmp"
    # shellcheck disable=SC2086
    if run_oom "$PY" python/minions_lattice_learner.py \
      --preset "$LEARN_PRESET" \
      --data $data \
      --arb-roster --spells-enabled \
      --t1-split-global --generaling \
      --t0 "$prev/t0.pt" --t1 "$prev/net.pt" --t1-arch "$T1_ARCH" \
      --init "$prev/t2.pt" --arch "$T2_ARCH" \
      "${gen_init_args[@]}" "${opt_args[@]}" "${ho_args[@]}" \
      --out "$D/nets/g$g.tmp" \
      --epochs "$EPOCHS" --lr "$LR" --seed "$g" \
      --t1-batch "$T1_BATCH" --batch "$T2_BATCH" \
      --energy-min-group-visits "$ENERGY_MIN_GROUP_VISITS" \
      $LEARN_FLAGS \
      > "$D/nets/g$g.train.log" 2>&1; then
      ok=1
      break
    fi
    echo "  train failed (try $try)"
    tail -10 "$D/nets/g$g.train.log"
    [ "$try" = 2 ] && break
    sleep 30
  done
  rm -f "$D/training.busy"
  [ "$ok" = 1 ] || return 1
  if ! is_gen_net "$D/nets/g$g.tmp"; then
    echo "ERROR: trained output $D/nets/g$g.tmp failed split-global generaling schema check" >&2
    return 1
  fi
  rm -rf "$D/nets/g$g"
  mv "$D/nets/g$g.tmp" "$D/nets/g$g"
  [ "$CHAIN" = 1 ] && echo "$g" > "$D/chain"
  (grep -E '^(learner preset:|split-global RL config:|\[opt-init\]|swa |t2:|holdout|fixed_holdout|gen_|grad_norm:)' "$D/nets/g$g.train.log" || true) | sed 's/^/  /'
  return 0
}

gate_gen() {
  local cand=$1 cur_champ
  cur_champ=$(champ)
  echo "=== g$cand: promotion gate vs champion g$cur_champ ($CHECK_PAIRS pairs, N1=$EVAL_N1, boards=$NUM_BOARDS) ($(date +%T))"
  local log="$D/nets/g$cand.gate.log"
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-match \
    --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/g$cur_champ" \
    --pairs "$CHECK_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$INFLIGHT" \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
    --turn-cap "$TURN_CAP" --points-to-win "$POINTS_TO_WIN" \
    --random-maps --water-maps \
    --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
    --threads 4 --seed $((40000 + cand)) > "$log" 2>&1 || return 1
  cat "$log" | sed 's/^/  /'
  local score
  score=$(grep -E '^A score ' "$log" | tail -1 | awk '{print $3}')
  if [ -n "$score" ] && awk -v s="$score" -v thr="$PROMOTE_SCORE" 'BEGIN { exit !(s + 0 >= thr + 0) }'; then
    echo "$cand" > "$D/champion"
    echo "  PROMOTED g$cand as new champion (score=$score >= $PROMOTE_SCORE)"
  else
    echo "  held champion g$cur_champ (g$cand score=${score:-n/a} < $PROMOTE_SCORE)"
  fi

  if [ "$cand" = 1 ] || { [ "$GREEDY_GATE_EVERY" -gt 0 ] && [ $((cand % GREEDY_GATE_EVERY)) = 0 ]; }; then
    local glog="$D/nets/g$cand.greedy_gate.log"
    echo "=== g$cand: head-to-head vs Greedy-Techline Baseline ($CHECK_PAIRS pairs) ($(date +%T))"
    # shellcheck disable=SC2086
    run_oom "$BIN" lattice-match \
      --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/g$cand" --greedy-techline-b \
      --pairs "$CHECK_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$INFLIGHT" \
      --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
      --turn-cap "$TURN_CAP" --points-to-win "$POINTS_TO_WIN" \
      --random-maps --water-maps \
      --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
      --threads 4 --seed $((50000 + cand)) > "$glog" 2>&1 || true
    cat "$glog" | sed 's/^/  /'
  fi
}

echo "=== board10_gen_v1 cycle start: start=g$gen champ=g$(champ) boards=$NUM_BOARDS wave=$SPELLS_WAVE det_k=$SPELLS_SP_DET_K ev_mode=$EV_MODE ply3_ebm=$PLY3_EBM N1=$N1 T1_MIN_VISITS=$T1_MIN_VISITS oom_adj=$OOM_ADJ ($(date '+%m-%d %T'))"
echo "===   s*-era defaults active: search=Rust(T1Params/GenConfig::s_era_default) train=Python(preset=$LEARN_PRESET, epochs=$EPOCHS, lr=$LR, t1_batch=$T1_BATCH, t2_batch=$T2_BATCH, energy_min_group_visits=$ENERGY_MIN_GROUP_VISITS)"
echo "===   overrides: SEARCH_FLAGS='${SEARCH_FLAGS}' VP='${VP}' LEARN_FLAGS='${LEARN_FLAGS}'"

# Generate permanent game_id-disjoint fixed_holdout once BEFORE the g1+ training loop
# (strictly disjoint seed & directory; NEVER copied from $D/data/g1..gN!).
if [ ! -f "$FIXED_HOLDOUT_DIR/GAME_ID_DISJOINT_LOCKED" ]; then
  echo "=== generating dedicated game_id-disjoint fixed_holdout -> $FIXED_HOLDOUT_DIR (seed=$HOLDOUT_SEED, ${HOLDOUT_WORKERS}x${HOLDOUT_GAMES_PER_WORKER} games)"
  rm -rf "$FIXED_HOLDOUT_DIR.tmp"
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-gen \
    --out "$FIXED_HOLDOUT_DIR.tmp" \
    --onnx "$D/nets/g0" \
    --workers "$HOLDOUT_WORKERS" --games "$HOLDOUT_GAMES_PER_WORKER" \
    --secs 0 \
    --n1 "$N1" --inflight "$INFLIGHT" \
    --t1-min-visits "$T1_MIN_VISITS" \
    --cuda-graph --lview --arb-roster \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_SP_DET_K" \
    --turn-cap "$TURN_CAP" --points-to-win "$POINTS_TO_WIN" \
    --random-map-frac "$RANDOM_MAP_FRAC" --water-frac "$WATER_FRAC" \
    --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
    $SEARCH_FLAGS \
    --seed "$HOLDOUT_SEED" \
    > "$D/fixed_holdout.gen.log" 2>&1 || {
      echo "ERROR: dedicated fixed_holdout generation failed" >&2
      tail -10 "$D/fixed_holdout.gen.log" >&2
      exit 1
    }
  if [ ! -f "$FIXED_HOLDOUT_DIR.tmp/gen_t1/chunk_000000.bin" ]; then
    echo "ERROR: fixed_holdout missing gen_t1/chunk_000000.bin" >&2
    exit 1
  fi
  touch "$FIXED_HOLDOUT_DIR.tmp/SPLIT_GLOBAL" "$FIXED_HOLDOUT_DIR.tmp/GENERALING" "$FIXED_HOLDOUT_DIR.tmp/GAME_ID_DISJOINT_LOCKED"
  rm -rf "$FIXED_HOLDOUT_DIR"
  mv "$FIXED_HOLDOUT_DIR.tmp" "$FIXED_HOLDOUT_DIR"
  tail -5 "$D/fixed_holdout.gen.log" | sed 's/^/  /'
fi

while [ ! -f "$D/STOP" ]; do
  sp=$(base)
  if ! is_gen_net "$D/nets/g$sp"; then
    exit 1
  fi
  echo "=== g$gen: generate with g$sp (champion g$(champ), boards=$NUM_BOARDS) ($(date +%T))"
  for try in 1 2; do
    rm -rf "$D/data/g$gen"
    # shellcheck disable=SC2086
    run_oom "$BIN" lattice-gen \
      --out "$D/data/g$gen" \
      --onnx "$D/nets/g$sp" \
      --workers "$WORKERS" --games "$GAMES_PER_WORKER" \
      --n1 "$N1" --inflight "$INFLIGHT" \
      --target-t1 "$TARGET_T1" --secs "$GEN_SECS" \
      --t1-min-visits "$T1_MIN_VISITS" \
      --cuda-graph --lview --arb-roster \
      --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_SP_DET_K" \
      --turn-cap "$TURN_CAP" --points-to-win "$POINTS_TO_WIN" \
      --random-map-frac "$RANDOM_MAP_FRAC" --water-frac "$WATER_FRAC" \
      --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
      $SEARCH_FLAGS \
      --seed $((30000 + gen)) \
      > "$D/data/g$gen.log" 2>&1
    st=$?
    if [ "$st" = 0 ] && [ -f "$D/data/g$gen/gen_t1/chunk_000000.bin" ]; then
      break
    fi
    echo "  generation failed (status $st, try $try)"
    tail -10 "$D/data/g$gen.log"
    [ "$try" = 2 ] && exit 1
    sleep 30
  done

  touch "$D/data/g$gen/SPLIT_GLOBAL" "$D/data/g$gen/GENERALING" "$D/data/g$gen/DONE"
  cat "$D/data/g$gen.log" | tail -5 | sed 's/^/  /'

  train_gen "$gen" || exit 1

  if [ ! -f "$D/nets/g$gen/COPY" ] && { [ "$gen" = 1 ] || { [ "$CHECK_EVERY" -gt 0 ] && [ $((gen % CHECK_EVERY)) = 0 ]; }; }; then
    gate_gen "$gen" || echo "  warning: gate_gen g$gen exited non-zero"
  fi

  # Prune old data dirs beyond KEEP_DATA and stale TRT caches
  for old in $(ls "$D/data" 2>/dev/null | sed -n 's/^g\([0-9]*\)$/\1/p' | sort -n); do
    if [ "$old" -le $((gen - KEEP_DATA)) ]; then
      rm -rf "$D/data/g$old"
    fi
  done
  prune_trt_caches "$gen"
  gen=$((gen + 1))
done

echo "=== board10_gen_v1 cycle stopped cleanly via $D/STOP ($(date '+%m-%d %T'))"
