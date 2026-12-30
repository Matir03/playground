#!/bin/bash
# board10_gen_v1 (Generaling / Techline + Multi-Board gen g1+ production cycle script):
# Isolated 10x10 Generaling training loop generating `g1, g2, ...` from Phase-0 Split-Global
# seed net `nets/g0` (warm-started from `nets/g0_split_global` / `nets/g0_split_global_v2`).
#
# Production invariants:
# - `choom -n 0` OOM guard, isolated `TMPDIR`, `flock`
# - ALL canonical `s*`-era search, rooted-T2, rules (`mp_probs`, `adv_necro_sel`, `even_bid`,
#   `turn_cap=120*p2w`, `decided_n1=3*N1/10`), static TRT 12-engine buckets, and self-play GPU
#   micro-batching defaults are baked directly into the Rust binary (`minions-engine.gen`), and
#   canonical training defaults live in Python (`--preset s-era`).
# - Zero-drain Generaling cross-gen carryover (`CARRYOVER=1`, atomic `--carryover-in/--carryover-out`)
# - Optional fast lower-N1 Generaling-Only Auxiliary harvest (`GEN_AUX=1`, `--gen-only-data`)
#   with its own dedicated carryover file (`$GEN_AUX_CARRYOVER_FILE`) emitting ONLY
#   `gen_t1/gen_t2/board_ebm` + `GEN_ONLY_DATA` (zero board target dilution)
# - Permanent `game_id: u64`-disjoint `fixed_holdout`
# - Every `CHECK_EVERY=4` gens (`g4, g8, g12, ...`):
#     1. Combined promotion gate (`g$cand` vs champion `g$cur_champ`, `CHECK_PAIRS=20` pairs)
#     2. Isolated Generaling-Only diagnostic gate (same champion T1/T2 board net; `g$cand` vs
#        `g$cur_champ` `gen_core.onnx` + `board_ebm.onnx`, `GEN_ONLY_PAIRS=20` pairs)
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
export OOM_ADJ=${OOM_ADJ:-0}
export TMPDIR="${TMPDIR:-$D/tmp}"
# Allocator startup knobs (read by glibc/mimalloc before Rust main() runs)
export MIMALLOC_PURGE_DELAY=${MIMALLOC_PURGE_DELAY:-10}
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-16}"

# Generaling + Multi-Board rules & scale knobs (Rust s*-era defaults handle search/batching/TRT)
export SPELLS_WAVE=${SPELLS_WAVE:-6}
export SPELLS_DET_K=${SPELLS_DET_K:-4}
export SPELLS_SP_DET_K=${SPELLS_SP_DET_K:-4}
export NUM_BOARDS=${NUM_BOARDS:-1}
export EV_MODE=${EV_MODE:-comonotone}
export PLY3_EBM=${PLY3_EBM:-0}
export MP_PROBS="${MP_PROBS:-1:0.75,2:0.20,3:0.05}"
export ADV_NECRO_SEL=${ADV_NECRO_SEL:-1}
export TURN_CAP=${TURN_CAP:-120}
export RANDOM_MAP_FRAC=${RANDOM_MAP_FRAC:-1.0}
export WATER_FRAC=${WATER_FRAC:-1.0}

# Self-play concurrency (<= 16 physical cores, unlimited games/worker until TARGET_T1/GEN_SECS,
# empirically tuned at N1=600: 2 TRT sessions, 4-game/worker pipelining = 64 concurrent games,
# inflight=24 [same 4.0% ratio as 16/400], 16x16 = 256 rooted T2 lattices, rooted_per_t1=2.5),
# N1=600 ramp, carryover & fast Generaling-Only Aux harvest
export WORKERS=${WORKERS:-16}
export GEN_CONCURRENT=${GEN_CONCURRENT:-4}
export LATTICE_SESSIONS=${LATTICE_SESSIONS:-2}
export ROOTED_TASKS=${ROOTED_TASKS:-16}
export ROOTED_PER_T1=${ROOTED_PER_T1:-2.5}
export N1=${N1:-600}
export T1_EARLY_N1=${T1_EARLY_N1:-0}
export INFLIGHT=${INFLIGHT:-24}
export TARGET_T1=${TARGET_T1:-6000}
export GEN_SECS=${GEN_SECS:-0}
export T1_MIN_VISITS=${T1_MIN_VISITS:-16}
export CARRYOVER=${CARRYOVER:-1}
export CARRYOVER_FILE=${CARRYOVER_FILE:-$D/carryover_gen_v1_b${NUM_BOARDS}_w${SPELLS_WAVE}.bin}

# Optional fast lower-N1 Generaling-Only Auxiliary harvest (emits ONLY MLG1/MLG2/MLBD + GEN_ONLY_DATA)
# Uses its own dedicated carryover file (completely separate from $CARRYOVER_FILE) so aux games
# finish across generations with real full-game win/loss outcomes across early/mid/late game.
export GEN_AUX=${GEN_AUX:-0}
export GEN_AUX_N1=${GEN_AUX_N1:-80}
export GEN_AUX_MENU_VISITS=${GEN_AUX_MENU_VISITS:-32}
export GEN_AUX_TARGET_MLG1=${GEN_AUX_TARGET_MLG1:-12000}
export GEN_AUX_SECS=${GEN_AUX_SECS:-180}
export GEN_AUX_CARRYOVER_FILE=${GEN_AUX_CARRYOVER_FILE:-$D/carryover_genaux.bin}

# Training hyperparameters (`--preset s-era` supplies canonical board10_spells recipe)
# Keep ENERGY_MIN_GROUP_VISITS=300 across the N1=400->600 ramp (> decided_n1=180, < N1=400/600)
# so prior N1=400 shards remain usable while shallow decided turns stay filtered out.
export LEARN_PRESET=${LEARN_PRESET:-s-era}
export ENERGY_MIN_GROUP_VISITS=${ENERGY_MIN_GROUP_VISITS:-300}
export ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-6}
export LR=${LR:-6e-5}
export OPT_WARM_SCHEDULE=${OPT_WARM_SCHEDULE:-cosine}
export TRUNK_LR_SCALE=${TRUNK_LR_SCALE:-0.45}
if [ -z "${MLBD_WEIGHT:-}" ]; then
  if [ "$PLY3_EBM" = 1 ]; then
    MLBD_WEIGHT=1.0
  else
    MLBD_WEIGHT=0.0
  fi
fi
export MLBD_WEIGHT
export EPOCHS=${EPOCHS:-0.5}
export T1_BATCH=${T1_BATCH:-512}
export T2_BATCH=${T2_BATCH:-512}
export T1_ARCH=${T1_ARCH:-pos:128x10}
export T2_ARCH=${T2_ARCH:-48x6}
export WINDOW=${WINDOW:-12}
export MIN_WINDOW=${MIN_WINDOW:-1}
export KEEP_DATA=${KEEP_DATA:-16}
export KEEP_TRT_CACHES=${KEEP_TRT_CACHES:-4}
export CHAIN=${CHAIN:-1}

# Promotion & diagnostic gates (every 4 gens: combined; every 8 gens: symmetrized Gen-Only + anchor)
# EVAL_N1 decoupled at 400 to keep Elo apples-to-apples with g160..g228 and avoid 1.5x gate tax at N1=600.
export CHECK_EVERY=${CHECK_EVERY:-4}
export CHECK_PAIRS=${CHECK_PAIRS:-20}
export GEN_ONLY_EVERY=${GEN_ONLY_EVERY:-8}
export GEN_ONLY_PAIRS=${GEN_ONLY_PAIRS:-16}
export EVAL_N1=${EVAL_N1:-400}
export PROMOTE_SCORE=${PROMOTE_SCORE:-0.53}
export GATE_THREADS=${GATE_THREADS:-16}
export GATE_SESSIONS=${GATE_SESSIONS:-1}
export GATE_INFLIGHT=${GATE_INFLIGHT:-16}

# Fixed-anchor Elo gate (read-only diagnostic vs frozen anchor gen; never modifies champion/chain)
# Updated from g80 -> g160 after g208 vs g160 measured 38-22 (0.633, +95 Elo) while stale g80 drifted non-transitively.
export ANCHOR_GEN=${ANCHOR_GEN:-160}
export ANCHOR_EVERY=${ANCHOR_EVERY:-8}
export ANCHOR_PAIRS=${ANCHOR_PAIRS:-36}

# Permanent game_id-disjoint fixed_holdout
export FIXED_HOLDOUT_DIR=${FIXED_HOLDOUT_DIR:-$D/fixed_holdout}
export HOLDOUT_WORKERS=${HOLDOUT_WORKERS:-4}
export HOLDOUT_GAMES_PER_WORKER=${HOLDOUT_GAMES_PER_WORKER:-4}
export HOLDOUT_SEED=${HOLDOUT_SEED:-999999}

# Optional override hooks (empty by default: Rust & Python own all s*-era defaults)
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
if [ "$CARRYOVER" = 1 ] && ! "$BIN" lattice-gen --help 2>&1 | grep -q -- "--carryover-in"; then
  echo "ERROR: $BIN lacks --carryover-in support required for CARRYOVER=1; rebuild minions-engine.gen" >&2
  exit 1
fi
if [ "$GEN_AUX" = 1 ] && ! "$BIN" lattice-gen --help 2>&1 | grep -q -- "--gen-only-data"; then
  echo "ERROR: $BIN lacks --gen-only-data support required for GEN_AUX=1; rebuild minions-engine.gen" >&2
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
    if [ -f "$D/data/g$g/DONE" ]; then
      if [ -f "$D/nets/g$g/meta.json" ]; then
        START=$((g + 1))
      else
        START=$g
      fi
    fi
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
ADV_NECRO_FLAG="--adv-necro-sel true"
if [ "$ADV_NECRO_SEL" = 0 ]; then
  ADV_NECRO_FLAG="--adv-necro-sel false"
fi
T1_EARLY_ARGS=()
if [ "${T1_EARLY_N1:-0}" != 0 ]; then
  T1_EARLY_ARGS=(--t1-early-n1 "$T1_EARLY_N1")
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
    [ -n "${ANCHOR_GEN:-}" ] && [ "$old" = "$ANCHOR_GEN" ] && continue
    rm -rf "$D/nets/g$old/"*.trt_cache
  done
}

train_gen() {
  local g=$1 data="" have=0 w try prev="$D/nets/g$(base)"
  for w in $(seq $((g - WINDOW + 1)) "$g"); do
    [ "$w" -lt 1 ] && continue
    [ -f "$D/data/g$w/DONE" ] || continue
    data="$data $D/data/g$w"
    have=$((have + 1))
    if [ "${GEN_AUX_TRAIN:-$GEN_AUX}" = 1 ] && [ -f "$D/data/g${w}_genaux/DONE" ] && [ -f "$D/data/g${w}_genaux/GEN_ONLY_DATA" ]; then
      data="$data $D/data/g${w}_genaux"
    fi
  done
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
    ho_args=(--fixed-holdout-dir "$FIXED_HOLDOUT_DIR" --skip-fixed-holdout-before)
  fi
  local opt_args=()
  if [ -f "$prev/opt.pt" ]; then
    opt_args=(--opt-init "$prev/opt.pt")
  fi
  local gen_init_args=()
  if [ -f "$prev/gen.pt" ]; then
    gen_init_args=(--gen-init "$prev/gen.pt")
  fi

  echo "=== g$g: train on$data (epochs=$EPOCHS) ($(date +%T))"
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
      --opt-warm-schedule "$OPT_WARM_SCHEDULE" \
      --trunk-lr-scale "$TRUNK_LR_SCALE" \
      --mlbd-weight "$MLBD_WEIGHT" \
      --t1-batch "$T1_BATCH" --batch "$T2_BATCH" \
      --energy-max-gens "$ENERGY_MAX_GENS" \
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
  (grep -E '^(learner preset:|split-global RL config:|\[opt-init\]|\[fixed_holdout\]|gen_batches|energy_batch:|swa |t2:|holdout|fixed_holdout|gen_|grad_norm:)' "$D/nets/g$g.train.log" || true) | sed 's/^/  /'
  return 0
}

gate_gen() {
  local cand=$1 cur_champ
  cur_champ=$(champ)
  echo "=== g$cand: combined promotion gate vs champion g$cur_champ ($CHECK_PAIRS pairs, N1=$EVAL_N1, threads=$GATE_THREADS, sessions=$GATE_SESSIONS, boards=$NUM_BOARDS) ($(date +%T))"
  local log="$D/nets/g$cand.gate.log"
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-match \
    --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/g$cur_champ" \
    --pairs "$CHECK_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
    --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
    --random-maps --water-maps \
    --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
    --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
    --seed $((40000 + cand)) > "$log" 2>&1 || return 1
  sed 's/^/  /' "$log"
  local score
  score=$(grep -E '^A score ' "$log" | tail -1 | awk '{print $3}')
  if [ -n "$score" ] && awk -v s="$score" -v thr="$PROMOTE_SCORE" 'BEGIN { exit !(s + 0 >= thr + 0) }'; then
    echo "$cand" > "$D/champion"
    echo "  PROMOTED g$cand as new champion (score=$score >= $PROMOTE_SCORE)"
  else
    echo "  held champion g$cur_champ (g$cand score=${score:-n/a} < $PROMOTE_SCORE)"
  fi

  # Isolated Generaling-Only diagnostic gate: symmetrized across BOTH board trunks (half pairs on
  # g$cur_champ's PosNetArb/T2, half on g$cand's PosNetArb/T2) to cancel pool_h128 trunk
  # co-adaptation bias while comparing candidate gen_core (+ board_ebm) vs champion gen_core.
  if [ "$GEN_ONLY_PAIRS" -gt 0 ] && [ "$GEN_ONLY_EVERY" -gt 0 ] && [ $((cand % GEN_ONLY_EVERY)) = 0 ]; then
    local golog="$D/nets/g$cand.gen_only_gate.log"
    local ebm_args=()
    if [ -f "$D/nets/g$cand/board_ebm.onnx" ] && [ -f "$D/nets/g$cur_champ/board_ebm.onnx" ]; then
      ebm_args=(--ebm-net "$D/nets/g$cand/board_ebm.onnx" --ebm-net-b "$D/nets/g$cur_champ/board_ebm.onnx")
    fi
    local half_a=$(( (GEN_ONLY_PAIRS + 1) / 2 ))
    local half_b=$(( GEN_ONLY_PAIRS - half_a ))
    echo "=== g$cand: isolated Generaling-Only gate vs g$cur_champ (symmetrized trunks: $half_a pairs on g$cur_champ + $half_b pairs on g$cand) ($(date +%T))"
    : > "$golog"
    local golog_a="$D/nets/g$cand.gen_only_gate.champ_trunk.log"
    local golog_b="$D/nets/g$cand.gen_only_gate.cand_trunk.log"
    # shellcheck disable=SC2086
    run_oom "$BIN" lattice-match \
      --a "${VP}$D/nets/g$cur_champ" --b "${VP}$D/nets/g$cur_champ" \
      --gen-net "$D/nets/g$cand/gen_core.onnx" --gen-net-b "$D/nets/g$cur_champ/gen_core.onnx" \
      "${ebm_args[@]}" \
      --pairs "$half_a" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
      --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
      --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
      --random-maps --water-maps \
      --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
      --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
      --seed $((45000 + cand)) > "$golog_a" 2>&1 || true
    {
      echo "[trunk=g$cur_champ ($half_a pairs)]"
      cat "$golog_a"
    } >> "$golog"
    if [ "$half_b" -gt 0 ]; then
      # shellcheck disable=SC2086
      run_oom "$BIN" lattice-match \
        --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/g$cand" \
        --gen-net "$D/nets/g$cand/gen_core.onnx" --gen-net-b "$D/nets/g$cur_champ/gen_core.onnx" \
        "${ebm_args[@]}" \
        --pairs "$half_b" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
        --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
        --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
        --random-maps --water-maps \
        --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
        --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
        --seed $((47000 + cand)) > "$golog_b" 2>&1 || true
      {
        echo "[trunk=g$cand ($half_b pairs)]"
        cat "$golog_b"
      } >> "$golog"
    fi
    "$PY" - "$golog_a" "$golog_b" "$half_b" >> "$golog" <<'EOF'
import math, re, sys
pat = re.compile(r"A score [\d.]+ \+- [\d.]+ over (\d+) games \(A wins (\d+), B wins (\d+), draws (\d+), cap_hits (\d+), boards (\d+), turns (\d+)\) in ([\d.]+)s")
files = [sys.argv[1]] + ([sys.argv[2]] if int(sys.argv[3]) > 0 else [])
tot_g = aw = bw = dr = caps = turns = 0
secs = 0.0
boards = 1
ok = 0
for fp in files:
    try:
        txt = open(fp, "rb").read().decode("utf-8", errors="replace")
    except OSError:
        continue
    m = pat.search(txt)
    if m:
        ok += 1
        tot_g += int(m.group(1)); aw += int(m.group(2)); bw += int(m.group(3))
        dr += int(m.group(4)); caps += int(m.group(5)); boards = int(m.group(6))
        turns += int(m.group(7)); secs += float(m.group(8))
if ok == len(files) and tot_g > 0:
    sc = (aw + 0.5 * dr) / tot_g
    se = math.sqrt(sc * (1.0 - sc) / tot_g)
    print(f"SYMMETRIZED A score {sc:.3f} +- {se:.3f} over {tot_g} games (A wins {aw}, B wins {bw}, draws {dr}, cap_hits {caps}, boards {boards}, turns {turns}) in {secs:.1f}s")
EOF
    rm -f "$golog_a" "$golog_b"
    sed 's/^/  /' "$golog"
  fi

}

anchor_gate_gen() {
  local cand=$1
  if [ -z "${ANCHOR_GEN:-}" ] || [ ! -f "$D/nets/g$ANCHOR_GEN/lattice.json" ]; then
    echo "=== g$cand: skipping fixed-anchor gate (anchor g${ANCHOR_GEN:-unset} not found)"
    return 0
  fi
  echo "=== g$cand: read-only fixed-anchor gate vs g$ANCHOR_GEN ($ANCHOR_PAIRS pairs, N1=$EVAL_N1, threads=$GATE_THREADS, sessions=$GATE_SESSIONS, boards=$NUM_BOARDS) ($(date +%T))"
  local alog="$D/nets/g$cand.anchor_g${ANCHOR_GEN}.log"
  # Read-only anchor diagnostic: NEVER modifies $D/champion or $D/chain!
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-match \
    --a "${VP}$D/nets/g$cand" --b "${VP}$D/nets/g$ANCHOR_GEN" \
    --pairs "$ANCHOR_PAIRS" --n1 "$EVAL_N1" --lattice-inflight "$GATE_INFLIGHT" \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_DET_K" \
    --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
    --random-maps --water-maps \
    --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
    --threads "$GATE_THREADS" --lattice-sessions "$GATE_SESSIONS" \
    --seed $((50000 + cand)) > "$alog" 2>&1 || return 1
  sed 's/^/  /' "$alog"
}

echo "=== board10_gen_v1 cycle start: start=g$gen champ=g$(champ) boards=$NUM_BOARDS wave=$SPELLS_WAVE det_k=$SPELLS_SP_DET_K ev_mode=$EV_MODE ply3_ebm=$PLY3_EBM workers=$WORKERS concurrent=$GEN_CONCURRENT rooted_tasks=$ROOTED_TASKS sessions=$LATTICE_SESSIONS N1=$N1 TARGET_T1=$TARGET_T1 turn_cap=$TURN_CAP carryover=$CARRYOVER gen_aux=$GEN_AUX(n1=$GEN_AUX_N1,mv=$GEN_AUX_MENU_VISITS,target=$GEN_AUX_TARGET_MLG1,secs=$GEN_AUX_SECS) mp_probs=$MP_PROBS adv_necro=$ADV_NECRO_SEL check_every=$CHECK_EVERY(pairs=$CHECK_PAIRS) anchor=g${ANCHOR_GEN}/every=${ANCHOR_EVERY}/pairs=${ANCHOR_PAIRS} oom_adj=$OOM_ADJ ($(date '+%m-%d %T'))"
echo "===   s*-era defaults baked in Rust (search/TRT/batching/even-bid/decided_n1) & Python (preset=$LEARN_PRESET, epochs=$EPOCHS, lr=$LR, opt_warm_schedule=$OPT_WARM_SCHEDULE, trunk_lr_scale=$TRUNK_LR_SCALE, mlbd_weight=$MLBD_WEIGHT, window=$WINDOW, keep_data=$KEEP_DATA, t1_batch=$T1_BATCH, t2_batch=$T2_BATCH, energy_min_group_visits=$ENERGY_MIN_GROUP_VISITS)"
echo "===   overrides: SEARCH_FLAGS='${SEARCH_FLAGS}' VP='${VP}' LEARN_FLAGS='${LEARN_FLAGS}' T1_EARLY_N1=$T1_EARLY_N1"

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
    --gen-concurrent "$GEN_CONCURRENT" --rooted-tasks "$ROOTED_TASKS" \
    --lattice-sessions "$LATTICE_SESSIONS" \
    --secs 0 \
    --n1 "$N1" --inflight "$INFLIGHT" \
    --t1-min-visits "$T1_MIN_VISITS" \
    --lview --arb-roster \
    --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_SP_DET_K" \
    --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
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
  CO_FILE="$CARRYOVER_FILE"
  CO_NEXT="$D/data/g$gen/carryover.next"
  CARRYOVER_ARGS=()
  if [ "$CARRYOVER" = 1 ]; then
    # Crash recovery: finalize prior gen carryover if previous gen finished before moving it
    if [ "$gen" -gt 1 ] \
       && [ -f "$D/data/g$((gen - 1))/DONE" ] \
       && [ -f "$D/data/g$((gen - 1))/carryover.next" ]; then
      mv -f "$D/data/g$((gen - 1))/carryover.next" "$CO_FILE"
    fi
    CARRYOVER_ARGS=(--carryover-in "$CO_FILE" --carryover-out "$CO_NEXT")
  fi

  if [ -f "$D/data/g$gen/DONE" ] && [ ! -f "$D/nets/g$gen/meta.json" ]; then
    echo "=== g$gen: reusing completed data/g$gen (nets/g$gen missing; skipping regenerate) ($(date +%T))"
  else
    echo "=== g$gen: generate with g$sp (champion g$(champ), boards=$NUM_BOARDS, workers=$WORKERS, concurrent=$GEN_CONCURRENT, rooted_tasks=$ROOTED_TASKS, N1=$N1, TARGET_T1=$TARGET_T1, carryover=$CARRYOVER) ($(date +%T))"
    for try in 1 2; do
      rm -rf "$D/data/g$gen"
      # shellcheck disable=SC2086
      run_oom "$BIN" lattice-gen \
        --out "$D/data/g$gen" \
        --onnx "$D/nets/g$sp" \
        --workers "$WORKERS" \
        --gen-concurrent "$GEN_CONCURRENT" --rooted-tasks "$ROOTED_TASKS" \
        --rooted-per-t1 "$ROOTED_PER_T1" \
        --lattice-sessions "$LATTICE_SESSIONS" \
        --n1 "$N1" --inflight "$INFLIGHT" \
        --target-t1 "$TARGET_T1" --secs "$GEN_SECS" \
        --t1-min-visits "$T1_MIN_VISITS" \
        --lview --arb-roster \
        --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_SP_DET_K" \
        --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
        --random-map-frac "$RANDOM_MAP_FRAC" --water-frac "$WATER_FRAC" \
        --generaling --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
        "${T1_EARLY_ARGS[@]}" "${CARRYOVER_ARGS[@]}" \
        $SEARCH_FLAGS \
        --seed $((30000 + gen)) \
        > "$D/data/g$gen.log" 2>&1
      st=$?
      if [ "$st" = 0 ] \
         && [ -f "$D/data/g$gen/gen_t1/chunk_000000.bin" ] \
         && [ -d "$D/data/g$gen/t1" ] \
         && [ -d "$D/data/g$gen/t2" ] \
         && [ -d "$D/data/g$gen/t1e" ]; then
        break
      fi
      echo "  generation failed (status $st, try $try)"
      tail -10 "$D/data/g$gen.log"
      [ "$try" = 2 ] && exit 1
      sleep 30
    done

    sync "$D/data/g$gen" 2>/dev/null || sync
    touch "$D/data/g$gen/SPLIT_GLOBAL" "$D/data/g$gen/GENERALING" "$D/data/g$gen/DONE"
    if [ "$CARRYOVER" = 1 ] && [ -f "$CO_NEXT" ]; then
      mv -f "$CO_NEXT" "$CO_FILE"
    fi
    tail -5 "$D/data/g$gen.log" | sed 's/^/  /'
  fi

  # Optional fast lower-N1 Generaling-Only Auxiliary harvest (emits ONLY gen_t1/gen_t2/board_ebm + GEN_ONLY_DATA)
  # Uses its own dedicated carryover file ($GEN_AUX_CARRYOVER_FILE) with crash-recovery handoff.
  if [ "$GEN_AUX" = 1 ]; then
    AUX_CO_FILE="$GEN_AUX_CARRYOVER_FILE"
    AUX_CO_NEXT="$D/data/g${gen}_genaux/carryover.next"
    AUX_CARRYOVER_ARGS=()
    if [ "$CARRYOVER" = 1 ]; then
      if [ "$gen" -gt 1 ] \
         && [ -f "$D/data/g$((gen - 1))_genaux/DONE" ] \
         && [ -f "$D/data/g$((gen - 1))_genaux/carryover.next" ]; then
        mv -f "$D/data/g$((gen - 1))_genaux/carryover.next" "$AUX_CO_FILE"
      fi
      AUX_CARRYOVER_ARGS=(--carryover-in "$AUX_CO_FILE" --carryover-out "$AUX_CO_NEXT")
    fi

    echo "=== g${gen}_genaux: fast Generaling-Only aux harvest with g$sp (N1=$GEN_AUX_N1, menu_visits=$GEN_AUX_MENU_VISITS, target_mlg1=$GEN_AUX_TARGET_MLG1, secs=$GEN_AUX_SECS, carryover=$CARRYOVER) ($(date +%T))"
    aux_ok=0
    for try in 1 2; do
      rm -rf "$D/data/g${gen}_genaux"
      # shellcheck disable=SC2086
      run_oom "$BIN" lattice-gen \
        --out "$D/data/g${gen}_genaux" \
        --onnx "$D/nets/g$sp" \
        --workers "$WORKERS" \
        --gen-concurrent "$GEN_CONCURRENT" \
        --lattice-sessions "$LATTICE_SESSIONS" \
        --n1 "$GEN_AUX_N1" --menu-visits "$GEN_AUX_MENU_VISITS" --inflight "$INFLIGHT" \
        --target-t1 "$GEN_AUX_TARGET_MLG1" --secs "$GEN_AUX_SECS" \
        --t1-min-visits "$T1_MIN_VISITS" \
        --lview --arb-roster \
        --spells-wave "$SPELLS_WAVE" --spells-det-k "$SPELLS_SP_DET_K" \
        --turn-cap "$TURN_CAP" --mp-probs "$MP_PROBS" $ADV_NECRO_FLAG \
        --random-map-frac "$RANDOM_MAP_FRAC" --water-frac "$WATER_FRAC" \
        --generaling --gen-only-data --split-global --num-boards "$NUM_BOARDS" --ev-mode "$EV_MODE" $PLY3_FLAG \
        "${AUX_CARRYOVER_ARGS[@]}" \
        $SEARCH_FLAGS \
        --seed $((130000 + gen)) \
        > "$D/data/g${gen}_genaux.log" 2>&1
      st=$?
      if [ "$st" = 0 ] \
         && [ -f "$D/data/g${gen}_genaux/gen_t1/chunk_000000.bin" ] \
         && [ -f "$D/data/g${gen}_genaux/GEN_ONLY_DATA" ] \
         && [ ! -d "$D/data/g${gen}_genaux/t1" ] \
         && [ ! -d "$D/data/g${gen}_genaux/t2" ] \
         && [ ! -d "$D/data/g${gen}_genaux/t1e" ]; then
        aux_ok=1
        break
      fi
      echo "  genaux harvest failed (status $st, try $try)"
      tail -10 "$D/data/g${gen}_genaux.log"
      [ "$try" = 2 ] && break
      sleep 15
    done
    if [ "$aux_ok" = 1 ]; then
      touch "$D/data/g${gen}_genaux/SPLIT_GLOBAL" "$D/data/g${gen}_genaux/GENERALING" "$D/data/g${gen}_genaux/DONE"
      if [ "$CARRYOVER" = 1 ] && [ -f "$AUX_CO_NEXT" ]; then
        mv -f "$AUX_CO_NEXT" "$AUX_CO_FILE"
      fi
      tail -5 "$D/data/g${gen}_genaux.log" | sed 's/^/  /'
    else
      echo "  warning: skipping g${gen}_genaux after 2 failed attempts (removing partial dir)"
      rm -rf "$D/data/g${gen}_genaux"
    fi
  fi

  train_gen "$gen" || exit 1

  if [ ! -f "$D/nets/g$gen/COPY" ] && [ "$CHECK_EVERY" -gt 0 ] && [ $((gen % CHECK_EVERY)) = 0 ]; then
    gate_gen "$gen" || echo "  warning: gate_gen g$gen exited non-zero"
  fi
  if [ ! -f "$D/nets/g$gen/COPY" ] && [ "$ANCHOR_EVERY" -gt 0 ] && [ "$ANCHOR_PAIRS" -gt 0 ] && [ $((gen % ANCHOR_EVERY)) = 0 ]; then
    anchor_gate_gen "$gen" || echo "  warning: anchor_gate_gen g$gen exited non-zero"
  fi

  # Prune old data dirs (main g* and g*_genaux) beyond KEEP_DATA and stale TRT caches
  for old in $(ls "$D/data" 2>/dev/null | sed -n 's/^g\([0-9]*\)$/\1/p' | sort -n); do
    if [ "$old" -le $((gen - KEEP_DATA)) ]; then
      rm -rf "$D/data/g$old" "$D/data/g${old}_genaux"
    fi
  done
  for old in $(ls "$D/data" 2>/dev/null | sed -n 's/^g\([0-9]*\)_genaux$/\1/p' | sort -n); do
    if [ "$old" -le $((gen - KEEP_DATA)) ]; then
      rm -rf "$D/data/g${old}_genaux"
    fi
  done
  prune_trt_caches "$gen"
  gen=$((gen + 1))
done

echo "=== board10_gen_v1 cycle stopped cleanly via $D/STOP ($(date '+%m-%d %T'))"
