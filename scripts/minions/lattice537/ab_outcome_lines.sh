#!/bin/bash
# Parallel outcome_weight (+ KataGo PCR) A/B mini-chain runner for lattice537.
#
# Branches isolated mini-chains from a fixed base checkpoint (default gen1452)
# under data/models/minions/lattice537/policy/ab_outcome/ without mutating
# live net weights, data/, chain, champion, openings.bin, or cycle.log.
# (k=1 reads BASE_NET with --onnx, so TensorRT may refresh *.trt_cache there,
# identical to normal gate matches; openings.bin is snapshotted to per-arm copies.)
#
# Usage:
#   bash scripts/minions/lattice537/ab_outcome_lines.sh [--dry-run] [--eval-only]
#
# Key env overrides:
#   BASE_GEN=1452          Base checkpoint generation (read-only weights)
#   AB_ROOT=...            Output root (default: data/models/minions/lattice537/policy/ab_outcome)
#   ARMS="A_ctrl A_ctrl_zd B_out05 C_out05_pcr"   Arms to run (also: D_out10_pcr,
#                          V_argmax_zd10, V_argmax_zd05, V_argmax_zd10_pcr, V_argmax_zd05_pcr,
#                          V_argmax_zd10_pcr_fv, V_argmax_zd05_pcr_fv)
#   AB_GENS=4              Generations per arm
#   AB_SECS=1200           Matched GPU self-play wall-clock seconds per gen (ignored if AB_T1 > 0)
#   AB_T1=0                If > 0, stop self-play at AB_T1 deep t1 records instead of AB_SECS
#   WINDOW=8               Rolling training window size (pre-branch gens + arm gens)
#   USE_PRE_WINDOW=1       1: fill up to WINDOW-k slots from read-only live gens <= BASE_GEN; 0: arm gens only
#   HOLD_DATA=...          Strictly disjoint held-out data dir with t1/ (auto-selected & pinned in $AB_ROOT/HOLD_DATA)
#   POOL_MIN_BEFORE_GEN=1024  Refill per-arm openings.bin to POOL_REFILL_TO (4096) when below this count (non-V_* arms)
#   VAR_POOL_COUNT=4096    Opening pool size built by `var-pool` for gen k+1 on V_* arms
#   VAR_FLAGS=""           Optional extra lattice-gen flags for V_* arms (e.g. --var-per-turn, --var-early-mult)
#   VAR_POOL_FLAGS=""      Optional extra var-pool flags for V_* arms (e.g. --start-frac, --even-tau)
#   MATCH_N1=4000          Match visits per turn
#   MATCH_PAIRS=32         Pairs per H2H match (64 games)
#   MATCH_THREADS=16       Threads per H2H match
#   MATCH_VS_BASE=1        1: also play each arm vs gen${BASE_GEN}; 0: inter-arm matches only
#   EVEN_BID_TARGET=0.53   Even-bid calibration target for 4000v matches
#   FORCE_LIVE=0           1: allow running even if live cycle.sh is detected (NOT recommended on 8 GB VRAM)
set -euo pipefail

DRY_RUN=0
EVAL_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --eval-only) EVAL_ONLY=1 ;;
    -h|--help)
      sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (use --dry-run, --eval-only, or --help)" >&2
      exit 2
      ;;
  esac
done

ROOT=${ROOT:-/home/matir/playground}
cd "$ROOT"

D=data/models/minions/lattice537
S=scripts/minions/lattice537
PY=${PY:-python/.venv/bin/python}
BIN=${BIN:-$D/bin/minions-engine.cycle}
POOL=${POOL:-$D/openings.bin}

BASE_GEN=${BASE_GEN:-1452}
BASE_NET="$D/nets/gen${BASE_GEN}"
AB_ROOT=${AB_ROOT:-$D/policy/ab_outcome}
ARMS=${ARMS:-"A_ctrl A_ctrl_zd B_out05 C_out05_pcr"}
AB_GENS=${AB_GENS:-4}
AB_SECS=${AB_SECS:-1200}
AB_T1=${AB_T1:-0}
WINDOW=${WINDOW:-8}
USE_PRE_WINDOW=${USE_PRE_WINDOW:-1}
GEN_SEED_BASE=${GEN_SEED_BASE:-50000}
POOL_MIN_BEFORE_GEN=${POOL_MIN_BEFORE_GEN:-1024}
POOL_REFILL_TO=${POOL_REFILL_TO:-4096}
REFILL_SESSIONS=${REFILL_SESSIONS:-1}
OPEN_FLAGS="${OPEN_FLAGS:---start-turn-max 30 --even-open-tau 0.02 --even-open-tol 0.1 --random-handicap --cuda-graph --lattice-sessions $REFILL_SESSIONS}"
VAR_POOL_COUNT=${VAR_POOL_COUNT:-4096}
VAR_POOL_SEED_BASE=${VAR_POOL_SEED_BASE:-51000}
VAR_FLAGS=${VAR_FLAGS:-""}
VAR_POOL_FLAGS=${VAR_POOL_FLAGS:-""}

# Self-play & learner recipe matching current live N1=4000 start_cycle.sh
N1=${N1:-4000}
N2=${N2:-20}
WORKERS=${WORKERS:-16}
GAMES=${GAMES:-4}
INFLIGHT=${INFLIGHT:-16}
LATTICE_SESSIONS=${LATTICE_SESSIONS:-3}
T2_CACHE_MB=${T2_CACHE_MB:-2048}
T1_MIN_VISITS=${T1_MIN_VISITS:-200}
TEMP1=${TEMP1:-0.5}
TEMP1_MIN_FRAC=${TEMP1_MIN_FRAC:-0.08}
DIR1_FRAC=${DIR1_FRAC:-0.25}
T2_BACKFILL=${T2_BACKFILL:-0}
KEEP_TREE=${KEEP_TREE:-1}
START_MEAN=${START_MEAN:-10}
VPRIOR=${VPRIOR:-100}

BACKUP_P=${BACKUP_P:-16}
PW_C_DEEP=${PW_C_DEEP:-4}
CORE_POOL=${CORE_POOL:-1}
CORE_POOL_C=${CORE_POOL_C:-2.5}
CORE_POOL_EW=${CORE_POOL_EW:-0.035}
CORE_POOL_DEEP_MIN=${CORE_POOL_DEEP_MIN:-600}
ENERGY_1N=${ENERGY_1N:-0.025}
ENERGY_1N_CORE=${ENERGY_1N_CORE:-1}

ROOTED_PER_T1=${ROOTED_PER_T1:-3}
ROOTED_MIN=${ROOTED_MIN:-24}
ROOTED_N=${ROOTED_N:-0}
ROOTED_BUDGET=${ROOTED_BUDGET:-24000}
ROOTED_TASKS=${ROOTED_TASKS:-16}
ROOTED_INFLIGHT=${ROOTED_INFLIGHT:-8}

T1_ARCH=${T1_ARCH:-pos:96x8}
T2_ARCH=${T2_ARCH:-96x6}
EPOCHS=${EPOCHS:-0.5}
LR=${LR:-3e-4}
T1_BATCH=${T1_BATCH:-256}
AMP=${AMP:-auto}
ENERGY_WEIGHT=${ENERGY_WEIGHT:-0.2}
ENERGY_ARCH=${ENERGY_ARCH:-conv3x3_pool}
ENERGY_TARGET=${ENERGY_TARGET:-pairwise_ver}
ENERGY_TAU=${ENERGY_TAU:-0.05}
ENERGY_MIN_GROUP_VISITS=${ENERGY_MIN_GROUP_VISITS:-3000}
ENERGY_DETACH=${ENERGY_DETACH:-1}
ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-4}

MATCH_N1=${MATCH_N1:-4000}
MATCH_PAIRS=${MATCH_PAIRS:-32}
MATCH_THREADS=${MATCH_THREADS:-16}
MATCH_TIMEOUT=${MATCH_TIMEOUT:-14400}
MATCH_VS_BASE=${MATCH_VS_BASE:-1}
MATCH_SEED_BASE=${MATCH_SEED_BASE:-77000}
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.53}

# Load widening params & ORT env
if [ -f "$D/cycle_pw" ]; then
  # shellcheck disable=SC1090
  source "$D/cycle_pw"
fi
PW_C=${PW_C:-16}
PW_ALPHA=${PW_ALPHA:-0.5}
if [ "$DRY_RUN" = 0 ] && [ -f scripts/ort-env.sh ]; then
  # shellcheck disable=SC1091
  source scripts/ort-env.sh >/dev/null
fi

# Allocator & runner tuning matching start_cycle.sh (Arm B)
export MIMALLOC_PURGE_DELAY=${MIMALLOC_PURGE_DELAY:-500}
export LATTICE_PIPE_MIN=${LATTICE_PIPE_MIN:-64}
export LATTICE_T1_TRUNKS=${LATTICE_T1_TRUNKS:-1}
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export STEPS_INC=1
export LATTICE_SPAWN_INHERIT=1
export STEPS_DP_REALIZE=1
export LATTICE_SINK_TRUNKS=0
export LATTICE_EVICT=1
export LATTICE_T1_ALL=1
export LATTICE_T1_MIN=100000
export LATTICE_T1_WAIT_US=150000
export LATTICE_T1_EPOCH_US=50000
export LATTICE_T1_HOLD_IDLE=1

# Arm config resolver: prints "<outcome_weight> <outcome_discount> <pcr_prob> <pcr_n1> <is_var> <pcr_fast_value>"
arm_spec() {
  case "$1" in
    A_ctrl)                echo "0.2 0 1.0 0 0 0" ;;
    A_ctrl_zd)             echo "0.2 1 1.0 0 0 0" ;;
    B_out05)               echo "0.5 1 1.0 0 0 0" ;;
    C_out05_pcr)           echo "0.5 1 0.25 600 0 0" ;;
    D_out10_pcr)           echo "1.0 1 0.25 600 0 0" ;;
    V_argmax_zd10)         echo "1.0 1 1.0 0 1 0" ;;
    V_argmax_zd05)         echo "0.5 1 1.0 0 1 0" ;;
    V_argmax_zd10_pcr)     echo "1.0 1 0.25 600 1 0" ;;
    V_argmax_zd05_pcr)     echo "0.5 1 0.25 600 1 0" ;;
    V_argmax_zd10_pcr_fv)  echo "1.0 1 0.25 600 1 1" ;;
    V_argmax_zd05_pcr_fv)  echo "0.5 1 0.25 600 1 1" ;;
    *)
      echo "Unknown arm '$1' (supported: A_ctrl A_ctrl_zd B_out05 C_out05_pcr D_out10_pcr V_argmax_zd10 V_argmax_zd05 V_argmax_zd10_pcr V_argmax_zd05_pcr V_argmax_zd10_pcr_fv V_argmax_zd05_pcr_fv)" >&2
      return 1
      ;;
  esac
}

# Validate arms up front (even in --dry-run)
NEED_PCR=0
NEED_VAR=0
NEED_PCR_FV=0
for arm in $ARMS; do
  read -r _ow _od _pp _pn _iv _fv < <(arm_spec "$arm")
  if [ "$_pp" != "1.0" ] && [ "$_pp" != "1" ] && [ "$_pn" != "0" ]; then
    NEED_PCR=1
  fi
  if [ "$_iv" = 1 ]; then
    NEED_VAR=1
  fi
  if [ "$_fv" = 1 ]; then
    NEED_PCR_FV=1
  fi
done

# Auto-select (or load pinned) strictly disjoint held-out t1 dir
resolve_hold_data() {
  if [ -n "${HOLD_DATA:-}" ]; then
    echo "$HOLD_DATA"
    return 0
  fi
  if [ -f "$AB_ROOT/HOLD_DATA" ]; then
    head -n 1 "$AB_ROOT/HOLD_DATA"
    return 0
  fi
  local next_dir="$D/data/gen$((BASE_GEN + 1))"
  if [ -f "$next_dir/DONE" ] && compgen -G "$next_dir/t1/chunk_*.bin" >/dev/null 2>&1; then
    echo "$next_dir"
    return 0
  fi
  local w cand
  for ((w = BASE_GEN - WINDOW; w >= BASE_GEN - WINDOW - 32 && w >= 0; w--)); do
    cand="$D/data/gen$w"
    if [ -f "$cand/DONE" ] && [ -f "$cand/LVIEW_V2" ] && compgen -G "$cand/t1/chunk_*.bin" >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  echo "$D/data/gen$((BASE_GEN - WINDOW))"
}
HOLD_DATA=$(resolve_hold_data)

# Collect read-only pre-branch live window dirs <= BASE_GEN (strictly excluding HOLD_DATA)
PRE_DIRS=()
if [ "$USE_PRE_WINDOW" = 1 ]; then
  hold_abs=$(readlink -f "$HOLD_DATA" 2>/dev/null || echo "$HOLD_DATA")
  for ((w = BASE_GEN - WINDOW + 2; w <= BASE_GEN; w++)); do
    cand="$D/data/gen$w"
    cand_abs=$(readlink -f "$cand" 2>/dev/null || echo "$cand")
    if [ "$cand_abs" = "$hold_abs" ]; then
      continue
    fi
    if [ -f "$cand/DONE" ] && [ -f "$cand/LVIEW_V2" ]; then
      PRE_DIRS+=("$cand")
    fi
  done
fi

# Exact search & match specs matching start_cycle.sh
SEARCH_FLAGS="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
SEARCH_FLAGS="$SEARCH_FLAGS --pw-c-deep $PW_C_DEEP"
if [ "$CORE_POOL" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --core-pool --core-pool-c $CORE_POOL_C --core-pool-ew $CORE_POOL_EW"
  if [ "$CORE_POOL_DEEP_MIN" != 0 ]; then SEARCH_FLAGS="$SEARCH_FLAGS --core-pool-deep-min $CORE_POOL_DEEP_MIN"; fi
fi
if [ "$ENERGY_1N" != 0 ] && [ "$ENERGY_1N" != "0.0" ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --energy-1n $ENERGY_1N"
  if [ "$ENERGY_1N_CORE" = 1 ]; then SEARCH_FLAGS="$SEARCH_FLAGS --energy-1n-core"; fi
fi
SEARCH_FLAGS="$SEARCH_FLAGS --ply-dedup --kill-reuse-dead --combat-split --t2-exp-credit 1 --t2-keep-taken-returns --pri-denom-cap 256"
SEARCH_FLAGS="$SEARCH_FLAGS --mutant-p 0.5 --mutant-fast --mutant-guide-temp 1.5"

KEEP_TREE_FLAG=$([ "$KEEP_TREE" = 1 ] && echo "--keep-tree" || true)
TEMP1_MIN_FLAG=""
if [ "$TEMP1_MIN_FRAC" != "0" ] && [ "$TEMP1_MIN_FRAC" != "0.0" ]; then
  TEMP1_MIN_FLAG="--temp1-min-frac $TEMP1_MIN_FRAC"
fi

if [ "$AB_T1" -gt 0 ]; then
  BUDGET_FLAGS="--secs 0 --target-t1 $AB_T1"
else
  BUDGET_FLAGS="--secs $AB_SECS --target-t1 0"
fi

T2_RECORDS="--rooted-frac 1.0 --rooted-per-t1 $ROOTED_PER_T1 --rooted-secs 0 --rooted-min $ROOTED_MIN --rooted-n $ROOTED_N --rooted-budget $ROOTED_BUDGET --rooted-tasks $ROOTED_TASKS --rooted-inflight $ROOTED_INFLIGHT"
GEN_COMMON="--lview --value-prior-tau $VPRIOR --n1 $N1 --n2 $N2 --start-turn-mean $START_MEAN"
GEN_COMMON="$GEN_COMMON --workers $WORKERS --games $GAMES --inflight $INFLIGHT --ramp-secs 60 --random-handicap --lattice-sessions $LATTICE_SESSIONS"
GEN_COMMON="$GEN_COMMON --pw-c $PW_C --pw-alpha $PW_ALPHA --game-log --cuda-graph --energy-min-visits 0 --t1-min-visits $T1_MIN_VISITS"
GEN_COMMON="$GEN_COMMON $KEEP_TREE_FLAG --t2-cache-mb $T2_CACHE_MB --backup-p $BACKUP_P --t2-backfill $T2_BACKFILL"

T1X="bp=${BACKUP_P}+rp=0.25+rl=2+take=1+dc=${PW_C_DEEP}"
if [ "$CORE_POOL" = 1 ]; then
  T1X="${T1X}+cpool=1+cpcs=${CORE_POOL_C}+cpew=${CORE_POOL_EW}"
  if [ "$CORE_POOL_DEEP_MIN" != 0 ]; then T1X="${T1X}+cpdmin=${CORE_POOL_DEEP_MIN}"; fi
fi
if [ "$ENERGY_1N" != 0 ] && [ "$ENERGY_1N" != "0.0" ]; then
  T1X="${T1X}+e1n=${ENERGY_1N}"
  if [ "$ENERGY_1N_CORE" = 1 ]; then T1X="${T1X}+e1nc=1"; fi
fi
T1X="${T1X}+pd=1+kws=1+csplit=1+t2ec=1+t2kr=1+pdc=256+mut=0.5+mf=1+mgt=1.5"
VP="pw=${PW_C}/${PW_ALPHA}:quickp:t1x=${T1X}:vprior=${VPRIOR}:"

LEARN_COMMON="--lview --lview-v2 --gpool --t1-node"
LEARN_COMMON="$LEARN_COMMON --energy-weight $ENERGY_WEIGHT --energy-arch $ENERGY_ARCH --energy-target $ENERGY_TARGET --energy-tau $ENERGY_TAU --energy-min-group-visits $ENERGY_MIN_GROUP_VISITS"
if [ "$ENERGY_DETACH" = 1 ]; then LEARN_COMMON="$LEARN_COMMON --energy-detach"; fi
if [ "$ENERGY_MAX_GENS" != "0" ]; then LEARN_COMMON="$LEARN_COMMON --energy-max-gens $ENERGY_MAX_GENS"; fi
LEARN_COMMON="$LEARN_COMMON --cdf --cdf2 --value-loss mse --freeze-bn --amp $AMP --epochs $EPOCHS --lr $LR --t1-batch $T1_BATCH"

log() { echo "[ab_outcome $(date '+%m-%d %T')] $*"; }

pool_size() {
  if [ -f "$1" ]; then
    local sz
    sz=$(stat -c %s "$1")
    echo $(( sz > 8 ? (sz - 8) / 133 : 0 ))
  else
    echo 0
  fi
}

# Safety checks before executing real GPU work
if [ "$DRY_RUN" = 0 ]; then
  if [ "${FORCE_LIVE:-0}" != 1 ] && ps -eo args | awk '!/awk/ && $0 ~ /(^|[ \/])cycle\.sh([[:space:]]|$)/ {found=1} END{exit !found}'; then
    echo "ERROR: live cycle.sh is running on the GPU; pause it (touch $D/STOP) or set FORCE_LIVE=1." >&2
    exit 1
  fi
  for req in "$BIN" "$PY" "$POOL" "$BASE_NET/net.pt" "$BASE_NET/t2.pt" "$BASE_NET/meta.json"; do
    if [ ! -e "$req" ]; then
      echo "ERROR: missing required path: $req" >&2
      exit 1
    fi
  done
  if [ ! -d "$HOLD_DATA/t1" ] || ! compgen -G "$HOLD_DATA/t1/chunk_*.bin" >/dev/null 2>&1; then
    echo "ERROR: HOLD_DATA ($HOLD_DATA) has no t1/chunk_*.bin" >&2
    exit 1
  fi
  if [ "$EVAL_ONLY" = 0 ] && [ "$NEED_PCR" = 1 ]; then
    if ! "$BIN" lattice-gen --help 2>&1 | grep -q -- "--pcr-prob"; then
      echo "ERROR: $BIN does not support --pcr-prob yet; rebuild/deploy binary with PCR before running PCR arms." >&2
      exit 1
    fi
  fi
  if [ "$EVAL_ONLY" = 0 ] && [ "$NEED_VAR" = 1 ]; then
    gen_help=$("$BIN" lattice-gen --help 2>&1 || true)
    for flag in --drain-games --var-out; do
      if ! grep -q -- "$flag" <<< "$gen_help"; then
        echo "ERROR: $BIN lattice-gen does not support $flag yet; rebuild/deploy binary before running V_* arms." >&2
        exit 1
      fi
    done
    if ! vp_help=$("$BIN" var-pool --help 2>&1); then
      echo "ERROR: $BIN does not support 'var-pool' subcommand yet; rebuild/deploy binary before running V_* arms." >&2
      exit 1
    fi
    for flag in --in --out --count --seed --random-handicap; do
      if ! grep -q -- "$flag" <<< "$vp_help"; then
        echo "ERROR: $BIN var-pool does not support $flag; rebuild/deploy binary before running V_* arms." >&2
        exit 1
      fi
    done
    if [ "$NEED_PCR_FV" = 1 ] && ! grep -q -- "--pcr-fast-value" <<< "$gen_help"; then
      echo "ERROR: $BIN lattice-gen does not support --pcr-fast-value yet; rebuild/deploy binary before running *_fv arms." >&2
      exit 1
    fi
  elif [ "$EVAL_ONLY" = 0 ] && [ "$NEED_PCR_FV" = 1 ]; then
    if ! "$BIN" lattice-gen --help 2>&1 | grep -q -- "--pcr-fast-value"; then
      echo "ERROR: $BIN lattice-gen does not support --pcr-fast-value yet; rebuild/deploy binary before running *_fv arms." >&2
      exit 1
    fi
  fi
  mkdir -p "$AB_ROOT/arms" "$AB_ROOT/eval" "$AB_ROOT/matches"
  # Pin HOLD_DATA on first real run so subsequent resumes / --eval-only score the identical holdout.
  if [ ! -f "$AB_ROOT/HOLD_DATA" ]; then
    printf '%s\n' "$HOLD_DATA" > "$AB_ROOT/HOLD_DATA"
  fi
  # Snapshot live openings.bin once so live $POOL is NEVER mutated and all arms start from identical openings.
  BASE_POOL="$AB_ROOT/base_openings.bin"
  if [ "$EVAL_ONLY" = 0 ] && [ ! -f "$BASE_POOL" ]; then
    cp "$POOL" "$BASE_POOL"
  fi
else
  BASE_POOL="$AB_ROOT/base_openings.bin"
fi

log "BASE_GEN=$BASE_GEN ($BASE_NET) | AB_ROOT=$AB_ROOT | ARMS=($ARMS) | AB_GENS=$AB_GENS"
log "BUDGET=($BUDGET_FLAGS) | WINDOW=$WINDOW (pre_dirs=${#PRE_DIRS[@]}) | HOLD_DATA=$HOLD_DATA"
log "MATCH: n1=$MATCH_N1 pairs=$MATCH_PAIRS threads=$MATCH_THREADS even_bid=$EVEN_BID_TARGET VP=$VP"

# ---------------------------------------------------------------------------
# Phase 1: Sequential mini-chains per arm (1 GPU, resumable via DONE markers)
# ---------------------------------------------------------------------------
if [ "$EVAL_ONLY" = 0 ]; then
  for arm in $ARMS; do
    read -r ow odisc pcr_prob pcr_n1 is_var pcr_fv < <(arm_spec "$arm")
    ARM_DIR="$AB_ROOT/arms/$arm"
    arm_pool="$ARM_DIR/openings.bin"
    log "=== ARM $arm (outcome_weight=$ow, outcome_discount=$odisc, pcr_prob=$pcr_prob, pcr_n1=$pcr_n1, var_pool=$is_var, pcr_fv=$pcr_fv) ==="
    if [ "$DRY_RUN" = 1 ]; then
      if [ "$is_var" = 1 ]; then
        echo "[DRY-RUN] V_* arm $arm: g1 starts from $BASE_POOL; g(k+1) uses immutable $ARM_DIR/pool_next_g{k}.bin built via var-pool"
      else
        echo "[DRY-RUN] init isolated arm pool: [ -f $arm_pool ] || cp $BASE_POOL $arm_pool (snapshot from $POOL)"
      fi
    else
      mkdir -p "$ARM_DIR/data" "$ARM_DIR/nets"
      if [ "$is_var" = 0 ]; then
        # Per-arm copy of base_openings.bin: live openings.bin is untouched, arms share identical starting
        # opening positions (note: load_pool still salts per-run RNG), and resume preserves remaining queue.
        if [ ! -f "$arm_pool" ]; then
          cp "$BASE_POOL" "$arm_pool"
        fi
      fi
    fi

    PCR_FLAGS=""
    if [ "$pcr_prob" != "1.0" ] && [ "$pcr_prob" != "1" ] && [ "$pcr_n1" != "0" ]; then
      PCR_FLAGS="--pcr-prob $pcr_prob --pcr-n1 $pcr_n1"
    fi
    if [ "$pcr_fv" = 1 ]; then
      PCR_FLAGS="$PCR_FLAGS --pcr-fast-value"
    fi
    ODISC_FLAG=""
    if [ "$odisc" = 1 ]; then
      ODISC_FLAG="--outcome-discount"
    fi
    if [ "$is_var" = 1 ]; then
      PLAY_FLAGS="--temp1 0 --dir1-frac 0 --drain-games"
    else
      PLAY_FLAGS="--temp1 $TEMP1 $TEMP1_MIN_FLAG --dir1-frac $DIR1_FRAC"
    fi

    for ((k = 1; k <= AB_GENS; k++)); do
      if [ "$k" -eq 1 ]; then
        prev_net="$BASE_NET"
      else
        prev_net="$ARM_DIR/nets/g$((k - 1))"
      fi
      data_dir="$ARM_DIR/data/g$k"
      net_dir="$ARM_DIR/nets/g$k"
      seed=$((GEN_SEED_BASE + k))

      # Step 1a: Self-play generation
      if [ "$is_var" = 1 ]; then
        gen_pool="$ARM_DIR/pool_g${k}.bin"
        next_pool="$ARM_DIR/pool_next_g${k}.bin"
        if [ "$k" -eq 1 ]; then
          src_pool="$BASE_POOL"
        else
          src_pool="$ARM_DIR/pool_next_g$((k - 1)).bin"
        fi
      else
        gen_pool="$arm_pool"
      fi

      if [ -f "$data_dir/DONE" ]; then
        log "  [$arm g$k] self-play already DONE ($data_dir)"
      else
        if [ "$is_var" = 1 ]; then
          # Fresh working copy from immutable src_pool (base_openings.bin for g1, pool_next_g{k-1}.bin for k>1)
          if [ "$DRY_RUN" = 1 ]; then
            echo "[DRY-RUN] cp $src_pool $gen_pool"
          else
            [ -f "$src_pool" ] || { echo "ERROR: missing source pool $src_pool for $arm g$k" >&2; exit 1; }
            cp "$src_pool" "$gen_pool"
          fi
        elif [ "$DRY_RUN" = 0 ]; then
          cur_pool=$(pool_size "$gen_pool")
          if [ "$cur_pool" -lt "$POOL_MIN_BEFORE_GEN" ]; then
            log "  [$arm g$k] arm pool low ($cur_pool < $POOL_MIN_BEFORE_GEN); refilling $gen_pool -> $POOL_REFILL_TO with $prev_net"
            refill_tmp="$ARM_DIR/data/refill_g$k.tmp"
            rm -rf "$refill_tmp"
            # shellcheck disable=SC2086
            if ! "$BIN" lattice-gen --out "$refill_tmp" --onnx "$prev_net" --start-turn-mean "$START_MEAN" \
              --seed $((GEN_SEED_BASE + 900 + k)) --pool "$gen_pool" --refill-to "$POOL_REFILL_TO" $OPEN_FLAGS \
              > "$ARM_DIR/data/refill_g$k.log" 2>&1; then
              echo "ERROR: arm pool refill failed for $arm g$k" >&2
              tail -10 "$ARM_DIR/data/refill_g$k.log" >&2
              rm -rf "$refill_tmp"
              exit 1
            fi
            rm -rf "$refill_tmp"
            log "  [$arm g$k] arm pool refilled to $(pool_size "$gen_pool")"
          fi
        fi

        VAR_OUT_FLAGS=""
        if [ "$is_var" = 1 ]; then
          VAR_OUT_FLAGS="--var-out $data_dir.tmp/vars.mvar $VAR_FLAGS"
        fi
        log "  [$arm g$k] self-play with $prev_net (seed=$seed, pool=$gen_pool)"
        # shellcheck disable=SC2086
        gen_cmd=("$BIN" lattice-gen --out "$data_dir.tmp" --onnx "$prev_net" --seed "$seed" --pool "$gen_pool"
          $BUDGET_FLAGS $T2_RECORDS $GEN_COMMON $PLAY_FLAGS $SEARCH_FLAGS $PCR_FLAGS $VAR_OUT_FLAGS)
        if [ "$DRY_RUN" = 1 ]; then
          echo "[DRY-RUN] ${gen_cmd[*]} > $ARM_DIR/data/g$k.log 2>&1"
        else
          rm -rf "$data_dir.tmp" "$data_dir"
          mkdir -p "$data_dir.tmp"
          "${gen_cmd[@]}" > "$ARM_DIR/data/g$k.log" 2>&1
          compgen -G "$data_dir.tmp/t2/chunk_*.bin" >/dev/null 2>&1 || { echo "ERROR: no t2 chunks in $data_dir.tmp"; tail -10 "$ARM_DIR/data/g$k.log"; exit 1; }
          if [ "$is_var" = 1 ] && [ ! -s "$data_dir.tmp/vars.mvar" ]; then
            echo "ERROR: missing or empty vars.mvar in $data_dir.tmp" >&2
            tail -10 "$ARM_DIR/data/g$k.log" >&2
            exit 1
          fi
          touch "$data_dir.tmp/LVIEW_V2" "$data_dir.tmp/DONE"
          mv "$data_dir.tmp" "$data_dir"
          grep -E '^  [0-9]+s:' "$ARM_DIR/data/g$k.log" | tail -1 || true
        fi
      fi

      # Step 1a-post (V_* arms): build immutable next-gen opening pool from vars.mvar (100% idempotent on resume)
      if [ "$is_var" = 1 ]; then
        if [ -f "$next_pool" ]; then
          log "  [$arm g$k] variation pool already built ($next_pool, $(pool_size "$next_pool") openings)"
        else
          vp_seed=$((VAR_POOL_SEED_BASE + k))
          # shellcheck disable=SC2086
          vp_cmd=("$BIN" var-pool --in "$data_dir/vars.mvar" --out "$next_pool.tmp"
            --count "$VAR_POOL_COUNT" --seed "$vp_seed" --random-handicap $VAR_POOL_FLAGS)
          if [ "$DRY_RUN" = 1 ]; then
            echo "[DRY-RUN] ${vp_cmd[*]} > $ARM_DIR/data/var_pool_g$k.log 2>&1 && mv $next_pool.tmp $next_pool"
          else
            [ -s "$data_dir/vars.mvar" ] || { echo "ERROR: missing $data_dir/vars.mvar for var-pool" >&2; exit 1; }
            rm -f "$next_pool.tmp"
            "${vp_cmd[@]}" > "$ARM_DIR/data/var_pool_g$k.log" 2>&1
            [ -s "$next_pool.tmp" ] || { echo "ERROR: var-pool produced empty output for $arm g$k" >&2; tail -10 "$ARM_DIR/data/var_pool_g$k.log" >&2; exit 1; }
            mv "$next_pool.tmp" "$next_pool"
            log "  [$arm g$k] built next variation pool $next_pool ($(pool_size "$next_pool") openings)"
          fi
        fi
      fi

      # Step 1b: Rolling training window (read-only pre-branch live gens + arm g1..gk)
      train_dirs=()
      if [ "$USE_PRE_WINDOW" = 1 ] && [ "${#PRE_DIRS[@]}" -gt 0 ]; then
        need_pre=$((WINDOW - k))
        if [ "$need_pre" -gt 0 ]; then
          start_idx=$(( ${#PRE_DIRS[@]} - need_pre ))
          if [ "$start_idx" -lt 0 ]; then start_idx=0; fi
          for ((pi = start_idx; pi < ${#PRE_DIRS[@]}; pi++)); do
            train_dirs+=("${PRE_DIRS[$pi]}")
          done
        fi
      fi
      arm_start=$((k - WINDOW + 1))
      if [ "$arm_start" -lt 1 ]; then arm_start=1; fi
      for ((ai = arm_start; ai <= k; ai++)); do
        train_dirs+=("$ARM_DIR/data/g$ai")
      done

      # Verify HOLD_DATA is strictly disjoint from train_dirs
      hold_abs=$(readlink -f "$HOLD_DATA" 2>/dev/null || echo "$HOLD_DATA")
      for td in "${train_dirs[@]}"; do
        td_abs=$(readlink -f "$td" 2>/dev/null || echo "$td")
        if [ "$td_abs" = "$hold_abs" ]; then
          echo "ERROR: HOLD_DATA ($HOLD_DATA) overlaps training window ($td)!" >&2
          exit 1
        fi
      done

      # Step 1c: Training
      if [ -f "$net_dir/DONE" ]; then
        log "  [$arm g$k] training already DONE ($net_dir)"
      else
        log "  [$arm g$k] train on ${#train_dirs[@]} dirs (outcome_weight=$ow, outcome_discount=$odisc)"
        # shellcheck disable=SC2086
        train_cmd=("$PY" python/minions_lattice_learner.py
          --data "${train_dirs[@]}"
          --t1 "$prev_net/net.pt" --t1-arch "$T1_ARCH"
          --init "$prev_net/t2.pt" --arch "$T2_ARCH"
          --out "$net_dir.tmp" --seed "$seed"
          --outcome-weight "$ow" $ODISC_FLAG $LEARN_COMMON)
        if [ "$DRY_RUN" = 1 ]; then
          echo "[DRY-RUN] ${train_cmd[*]} > $ARM_DIR/nets/g$k.train.log 2>&1"
        else
          rm -rf "$net_dir.tmp" "$net_dir"
          "${train_cmd[@]}" > "$ARM_DIR/nets/g$k.train.log" 2>&1
          touch "$net_dir.tmp/DONE"
          mv "$net_dir.tmp" "$net_dir"
          grep -E '^(energy:|holdout after:)' "$ARM_DIR/nets/g$k.train.log" || true
        fi
      fi
    done
  done
fi

# ---------------------------------------------------------------------------
# Phase 2: Fixed Disjoint Held-Out t1 Evaluation (search Q, raw z, discounted z_d)
# ---------------------------------------------------------------------------
eval_list=("base_gen${BASE_GEN}=$BASE_NET")
for arm in $ARMS; do
  eval_list+=("${arm}_g${AB_GENS}=$AB_ROOT/arms/$arm/nets/g${AB_GENS}")
done

log "=== Phase 2: Fixed Disjoint Held-Out t1 Evaluation on $HOLD_DATA ==="
if [ "$DRY_RUN" = 1 ]; then
  echo "[DRY-RUN] $PY <inline holdout_t1 evaluator> --hold $HOLD_DATA --out $AB_ROOT/eval/holdout_t1.json ${eval_list[*]}"
else
  "$PY" - "$HOLD_DATA" "$AB_ROOT/eval/holdout_t1.json" "${eval_list[@]}" <<'PYEOF'
import json, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("python"))
import minions_steps_learner as sl
import minions_lattice_learner as L

hold_dir, out_json, *specs = sys.argv[1:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
r1, _, nf1 = sl.load_chunks([os.path.join(hold_dir, "t1")])
r1 = r1[L.turn_records(r1)]
xs1 = sl.SparseSet(r1, dev)
ys1 = torch.from_numpy(r1["target"].astype(np.float32)).to(dev)
vis1 = torch.from_numpy(r1["visits"].astype(np.float32)).to(dev)
out_raw_np, has_out_np = sl.outcome_value(r1)
out_zd_np, _ = L.outcome_value_discounted(r1)
out_raw = torch.from_numpy(out_raw_np).to(dev)
out_zd = torch.from_numpy(out_zd_np).to(dev)
has_out1 = torch.from_numpy(has_out_np).to(dev)
is_root = vis1 >= 600
idx_all = torch.arange(len(r1), device=dev)

def fin(x):
    return x if math.isfinite(x) else None

print(f"Holdout t1: {hold_dir} ({len(r1)} turn starts, {int(is_root.sum())} roots>=600v, {int(has_out1.sum())} outcomes)")
print("NOTE: Treat 4000v H2H Elo as primary verdict; out_mse_zd (discounted steps.rs scale) is primary offline diagnostic.")
results = {}
print(f"{'model':22s} {'t1_mse':>9s} {'root_mse':>9s} {'int_mse':>9s} {'rt_bias':>8s} {'out_zd':>9s} {'zd_rt_b':>9s} {'out_raw':>9s}")
for spec in specs:
    label, net_dir = spec.split("=", 1)
    if not os.path.exists(os.path.join(net_dir, "net.pt")):
        print(f"  [skip missing {label}: {net_dir}]")
        continue
    v1_mod, info = L.load_t1_teacher(net_dir, dev)
    logits = []
    with torch.no_grad():
        for i in range(0, len(r1), 2048):
            logits.append(v1_mod(xs1.dense(idx_all[i : i + 2048])).float())
    lg = torch.cat(logits)
    p = torch.sigmoid(lg)
    t1_mse = float(((p - ys1) ** 2).mean().item())
    rt_mse = float(((p[is_root] - ys1[is_root]) ** 2).mean().item()) if bool(is_root.any()) else float("nan")
    in_mse = float(((p[~is_root] - ys1[~is_root]) ** 2).mean().item()) if bool((~is_root).any()) else float("nan")
    rt_bias = float((p[is_root] - ys1[is_root]).mean().item()) if bool(is_root.any()) else float("nan")
    def bce_ex(l, y):
        yc = y.clamp(1e-6, 1 - 1e-6)
        ent = -(yc * yc.log() + (1 - yc) * (1 - yc).log()).mean()
        return float((F.binary_cross_entropy_with_logits(l, y) - ent).item())
    t1_bce_ex = bce_ex(lg, ys1)
    rt_bce_ex = bce_ex(lg[is_root], ys1[is_root]) if bool(is_root.any()) else float("nan")
    ro = is_root & has_out1
    io = (~is_root) & has_out1
    out_mse_raw = float(((p[has_out1] - out_raw[has_out1]) ** 2).mean().item()) if bool(has_out1.any()) else float("nan")
    out_rt_b_raw = float((p[ro] - out_raw[ro]).mean().item()) if bool(ro.any()) else float("nan")
    out_in_b_raw = float((p[io] - out_raw[io]).mean().item()) if bool(io.any()) else float("nan")
    out_mse_zd = float(((p[has_out1] - out_zd[has_out1]) ** 2).mean().item()) if bool(has_out1.any()) else float("nan")
    out_rt_b_zd = float((p[ro] - out_zd[ro]).mean().item()) if bool(ro.any()) else float("nan")
    out_in_b_zd = float((p[io] - out_zd[io]).mean().item()) if bool(io.any()) else float("nan")
    results[label] = {
        "net_dir": net_dir, "n": int(len(r1)), "n_root": int(is_root.sum()), "n_out": int(has_out1.sum()),
        "t1_mse": fin(t1_mse), "t1_root_mse": fin(rt_mse), "t1_int_mse": fin(in_mse), "t1_root_bias": fin(rt_bias),
        "t1_bce_excess": fin(t1_bce_ex), "t1_root_bce_excess": fin(rt_bce_ex),
        "out_mse_zd": fin(out_mse_zd), "out_root_bias_zd": fin(out_rt_b_zd), "out_int_bias_zd": fin(out_in_b_zd),
        "out_mse_raw": fin(out_mse_raw), "out_root_bias_raw": fin(out_rt_b_raw), "out_int_bias_raw": fin(out_in_b_raw),
    }
    print(f"{label:22s} {t1_mse:9.6f} {rt_mse:9.6f} {in_mse:9.6f} {rt_bias:+8.5f} {out_mse_zd:9.6f} {out_rt_b_zd:+9.5f} {out_mse_raw:9.6f}")

with open(out_json, "w") as f:
    json.dump({"hold_dir": hold_dir, "results": results}, f, indent=2)
print(f"Saved holdout evaluation to {out_json}")
PYEOF
fi

# ---------------------------------------------------------------------------
# Phase 3: Calibrated 4000v Full Round-Robin H2H Matches (sequential, resumable)
# ---------------------------------------------------------------------------
run_match() {
  local mid=$1 net_a=$2 net_b=$3 seed=$4 rev_mid=${5:-}
  local logf="$AB_ROOT/matches/${mid}.log"
  local donef="$AB_ROOT/matches/${mid}.done"
  local glog="$AB_ROOT/matches/${mid}.jsonl"
  if [ -f "$donef" ]; then
    log "  [match $mid] already DONE: $(cat "$donef")"
    return 0
  fi
  if [ -n "$rev_mid" ] && [ -f "$AB_ROOT/matches/${rev_mid}.done" ]; then
    log "  [match $mid] already DONE (reversed as $rev_mid): $(cat "$AB_ROOT/matches/${rev_mid}.done")"
    return 0
  fi
  local cmd=(timeout "$MATCH_TIMEOUT" python3 "$S/chunked_match.py" "$BIN" steps-match
    --a "${VP}${net_a}" --b "${VP}${net_b}"
    --pairs "$MATCH_PAIRS" --n1 "$MATCH_N1" --threads "$MATCH_THREADS"
    --seed "$seed" --opening-turns 2 --even-bid --game-log "$glog")
  if [ "$DRY_RUN" = 1 ]; then
    echo "[DRY-RUN] EVEN_BID_TARGET=$EVEN_BID_TARGET ${cmd[*]} > $logf 2>&1"
  else
    log "  [match $mid] ${net_a} vs ${net_b} (${MATCH_PAIRS} pairs @ ${MATCH_N1}v, even_bid=$EVEN_BID_TARGET)"
    "${cmd[@]}" > "$logf" 2>&1
    local score_line
    score_line=$(grep '^A score' "$logf" | tail -1 || true)
    [ -n "$score_line" ] || { echo "ERROR: match $mid produced no A score line"; tail -10 "$logf"; exit 1; }
    echo "$score_line" > "$donef"
    log "  [match $mid] $score_line"
  fi
}

log "=== Phase 3: 4000v Calibrated Full Round-Robin Head-to-Head Matches ==="
# Deduplicate ARMS while preserving order for deterministic all-pairs scheduling
arm_arr=()
for arm in $ARMS; do
  seen=0
  for prev in "${arm_arr[@]}"; do
    [ "$prev" = "$arm" ] && { seen=1; break; }
  done
  [ "$seen" = 0 ] && arm_arr+=("$arm")
done

match_idx=0
n_arms=${#arm_arr[@]}

# 1) All unique unordered pairs (arm_j vs arm_i, 0 <= i < j < n_arms) — later/challenger arm as A vs earlier/control arm as B
for ((i = 0; i < n_arms; i++)); do
  for ((j = i + 1; j < n_arms; j++)); do
    arm_b="${arm_arr[$i]}"
    arm_a="${arm_arr[$j]}"
    match_idx=$((match_idx + 1))
    run_match "${arm_a}_vs_${arm_b}" \
      "$AB_ROOT/arms/$arm_a/nets/g${AB_GENS}" \
      "$AB_ROOT/arms/$arm_b/nets/g${AB_GENS}" \
      $((MATCH_SEED_BASE + match_idx * 100)) \
      "${arm_b}_vs_${arm_a}"
  done
done

# 2) Each arm vs BASE_GEN (measures absolute gain from base checkpoint)
if [ "$MATCH_VS_BASE" = 1 ]; then
  for arm in "${arm_arr[@]}"; do
    match_idx=$((match_idx + 1))
    run_match "${arm}_vs_gen${BASE_GEN}" \
      "$AB_ROOT/arms/$arm/nets/g${AB_GENS}" \
      "$BASE_NET" \
      $((MATCH_SEED_BASE + match_idx * 100)) \
      "gen${BASE_GEN}_vs_${arm}"
  done
fi

if [ "$DRY_RUN" = 0 ]; then
  log "=== Round-Robin Summary (W-L-D, Winrate +- SE, Elo, Yellow/Blue Balance) ==="
  python3 - "$AB_ROOT/matches" "gen${BASE_GEN}" "${arm_arr[@]}" <<'RRSUM'
import glob, json, math, os, re, sys

match_dir, base_label, *arms = sys.argv[1:]
arm_set = set(arms)
pat = re.compile(r"A wins\s+(\d+),\s+B wins\s+(\d+),\s+draws\s+(\d+)")

def fmt_stats(w, l, d):
    n = w + l + d
    if n == 0:
        return "0-0-0", "  n/a         ", "   n/a"
    p = (w + 0.5 * d) / n
    if n > 1:
        var = (w * (1.0 - p) ** 2 + d * (0.5 - p) ** 2 + l * (0.0 - p) ** 2) / (n * (n - 1))
        se = math.sqrt(max(var, 0.0))
    else:
        se = float("nan")
    if p <= 0.0:
        elo_s = "  -inf"
    elif p >= 1.0:
        elo_s = "  +inf"
    else:
        elo = -400.0 * math.log10(1.0 / p - 1.0)
        elo_s = f"{elo:+6.1f}"
    return f"{w:2d}-{l:2d}-{d:2d}", f"{p:5.3f} +- {se:5.3f}", elo_s

def parse_colors(jsonl_path):
    if not os.path.exists(jsonl_path):
        return None
    yw = bw = dr = 0
    with open(jsonl_path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            g = json.loads(ln)
            w = g.get("winner", 0)
            if w == 1:
                yw += 1
            elif w == 2:
                bw += 1
            else:
                dr += 1
    return yw, bw, dr

done_files = sorted(glob.glob(os.path.join(match_dir, "*.done")))
if not done_files:
    print("  (no completed matches found)")
    sys.exit(0)

print(f"{'Match (A vs B)':40s} {'W-L-D':>8s} {'Score +- SE':>15s} {'Elo':>7s} {'Y-B-D (Blue%)':>18s}")
print("-" * 94)

tot_y = tot_b = tot_d = tot_g = 0
# Inter-arm standings (excluding base_label) and vs-base records
rr = {a: [0, 0, 0] for a in arms}
vs_base = {}

for df in done_files:
    mid = os.path.basename(df)[:-5]
    line = open(df).read().strip()
    m = pat.search(line)
    if not m:
        print(f"  {mid:38s} {line}")
        continue
    aw, bw, dr = int(m.group(1)), int(m.group(2)), int(m.group(3))
    wld_s, sc_s, elo_s = fmt_stats(aw, bw, dr)
    col = parse_colors(os.path.join(match_dir, mid + ".jsonl"))
    if col is not None:
        yw, blw, cdr = col
        cn = yw + blw + cdr
        b_pct = 100.0 * (blw + 0.5 * cdr) / max(cn, 1)
        col_s = f"{yw:2d}-{blw:2d}-{cdr:2d} ({b_pct:4.1f}%)"
        tot_y += yw
        tot_b += blw
        tot_d += cdr
        tot_g += cn
    else:
        col_s = "n/a"
    print(f"{mid:40s} {wld_s:>8s} {sc_s:>15s} {elo_s:>7s} {col_s:>18s}")

    if "_vs_" in mid:
        a_name, b_name = mid.split("_vs_", 1)
        if a_name in arm_set and b_name in arm_set:
            rr[a_name][0] += aw; rr[a_name][1] += bw; rr[a_name][2] += dr
            rr[b_name][0] += bw; rr[b_name][1] += aw; rr[b_name][2] += dr
        elif a_name in arm_set and b_name == base_label:
            vs_base[a_name] = (aw, bw, dr)
        elif b_name in arm_set and a_name == base_label:
            vs_base[b_name] = (bw, aw, dr)

if tot_g > 0:
    y_pct = 100.0 * (tot_y + 0.5 * tot_d) / tot_g
    b_pct = 100.0 * (tot_b + 0.5 * tot_d) / tot_g
    print("-" * 94)
    print(f"{'Overall Color Balance':40s} {tot_g:5d}g   Yellow {tot_y} ({y_pct:4.1f}%) | Blue {tot_b} ({b_pct:4.1f}%) | Draws {tot_d}")

if any(sum(v) > 0 for v in rr.values()):
    print()
    print(f"{'Arm (Inter-Arm Round-Robin)':26s} {'Games':>6s} {'W-L-D':>9s} {'Score +- SE':>15s} {'Elo':>7s}   {'vs ' + base_label:>18s}")
    print("-" * 88)
    ranked = sorted(arms, key=lambda a: (rr[a][0] + 0.5 * rr[a][2]) / max(sum(rr[a]), 1), reverse=True)
    for a in ranked:
        w, l, d = rr[a]
        n = w + l + d
        wld_s, sc_s, elo_s = fmt_stats(w, l, d)
        if a in vs_base:
            bw_, bl_, bd_ = vs_base[a]
            _, bsc_s, belo_s = fmt_stats(bw_, bl_, bd_)
            vb_s = f"{bsc_s.split()[0]} ({belo_s.strip()} Elo)"
        else:
            vb_s = "-"
        print(f"{a:26s} {n:6d} {wld_s:>9s} {sc_s:>15s} {elo_s:>7s}   {vb_s:>18s}")
RRSUM
fi
log "Done."
