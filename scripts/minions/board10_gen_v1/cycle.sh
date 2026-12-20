#!/bin/bash
# board10_gen_v1 (Generaling / Techline + Multi-Board gen g1+ production cycle script):
# Isolated 10x10 Generaling training loop generating `g1, g2, ...` from Phase-0 Split-Global
# seed net `nets/g0` (warm-started from `nets/g0_split_global` / `nets/g0_split_global_v2`).
#
# Production invariants:
# - `choom -n 0` OOM guard, `LATTICE_STATIC_TRT=1`, `--cuda-graph`, isolated `TMPDIR`, `flock`
# - `T1_MIN_VISITS=16`, `--energy-var-l2 5e-3`, `--t1-split-global`, `--generaling`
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

# Generaling + Multi-Board parameters
export SPELLS_WAVE=${SPELLS_WAVE:-6}
export SPELLS_DET_K=${SPELLS_DET_K:-4}
export SPELLS_SP_DET_K=${SPELLS_SP_DET_K:-4}
export SPELLS_C_CH1=${SPELLS_C_CH1:-2.0}
export SPELLS_ALPHA_CH1=${SPELLS_ALPHA_CH1:-0.5}
export SPELLS_C_CH=${SPELLS_C_CH:-1.0}
export SPELLS_ALPHA_CH=${SPELLS_ALPHA_CH:-0.5}
export SPELLS_CHANCE_MERGE=${SPELLS_CHANCE_MERGE:-1}
export SPELL_SETTLE_MUTANT=${SPELL_SETTLE_MUTANT:-1}
export SPELL_TAIL_BYPASS_CAP=${SPELL_TAIL_BYPASS_CAP:-2}
export SPELL_ANY_MUTANT=${SPELL_ANY_MUTANT:-1}
export NUM_BOARDS=${NUM_BOARDS:-1}
export EV_MODE=${EV_MODE:-comonotone}
export PLY3_EBM=${PLY3_EBM:-0}
export POINTS_TO_WIN=${POINTS_TO_WIN:-1}
export TURN_CAP=${TURN_CAP:-50}

# Self-play & training hyperparameters (exact board10_spells T1Params parity)
export WORKERS=${WORKERS:-8}
export GAMES_PER_WORKER=${GAMES_PER_WORKER:-8}
export N1=${N1:-200}
export INFLIGHT=${INFLIGHT:-16}
export TARGET_T1=${TARGET_T1:-2400}
export GEN_SECS=${GEN_SECS:-0}
export T1_MIN_VISITS=${T1_MIN_VISITS:-16}
export T2_BACKFILL=${T2_BACKFILL:-0}
export T2_CACHE_MB=${T2_CACHE_MB:-1024}
export ROOTED_PER_T1=${ROOTED_PER_T1:-3}
export ROOTED_MIN=${ROOTED_MIN:-10}
export ROOTED_SKIP_FORCED=${ROOTED_SKIP_FORCED:-1}
export ROOTED_MIN_FATES=${ROOTED_MIN_FATES:-12}
export ROOTED_MIN_MOVES=${ROOTED_MIN_MOVES:-8}
export ROOTED_MIN_SPAWNS=${ROOTED_MIN_SPAWNS:-6}
export ROOTED_CAP_FATES=${ROOTED_CAP_FATES:-384}
export ROOTED_CAP_MOVES=${ROOTED_CAP_MOVES:-512}
export ROOTED_CAP_SPAWNS=${ROOTED_CAP_SPAWNS:-640}
export ROOTED_NODES_MAX=${ROOTED_NODES_MAX:-10240}
export ROOTED_SPAWN_DEBIAS=${ROOTED_SPAWN_DEBIAS:-1}
export ROOTED_STAGE_BALANCE=${ROOTED_STAGE_BALANCE:-1}
export ROOTED_PRIOR_FLOOR=${ROOTED_PRIOR_FLOOR:-0.02}
export ROOTED_CAP_ROTATE=${ROOTED_CAP_ROTATE:-1}
export ROOTED_N=${ROOTED_N:-0}
export ROOTED_BUDGET=${ROOTED_BUDGET:-10240}
export ROOTED_SEARCH_MAX_SECS=${ROOTED_SEARCH_MAX_SECS:-20}
export ROOTED_INFLIGHT=${ROOTED_INFLIGHT:-24}
export ROOTED_DET_K=${ROOTED_DET_K:-0}
export ROOTED_EXCLUDE_ED=${ROOTED_EXCLUDE_ED:-0}
export T1_CS_PLY2_EB=${T1_CS_PLY2_EB:-0}
export T1_CS_EB_N0=${T1_CS_EB_N0:-8.0}
export T1_ED_TO_T2=${T1_ED_TO_T2:-1}
export PW_C=${PW_C:-16}
export PW_ALPHA=${PW_ALPHA:-0.5}
export C1=${C1:-1.0}
export VPRIOR=${VPRIOR:-100}
export BACKUP_P=${BACKUP_P:-16}
export ENERGY_MIN_VISITS=${ENERGY_MIN_VISITS:-0}
export ENERGY_VAR_L2=${ENERGY_VAR_L2:-5e-3}
export LR=${LR:-1.5e-4}
export EPOCHS=${EPOCHS:-1.0}
export T1_BATCH=${T1_BATCH:-256}
export T2_BATCH=${T2_BATCH:-256}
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

# Stage-2 T1Params search recipe (exact 1:1 parity with scripts/minions/board10_spells/cycle.sh)
T2_PRIOR_FLOOR=${T2_PRIOR_FLOOR:-0.02}
REUSE_P=${REUSE_P:-0.40}
PW_C_DEEP=${PW_C_DEEP:-4}
CORE_POOL=${CORE_POOL:-1}
CORE_POOL_C=${CORE_POOL_C:-2.5}
CORE_POOL_EW=${CORE_POOL_EW:-0.035}
CORE_POOL_BURST=${CORE_POOL_BURST:-16}
CORE_POOL_BURST_SCREEN=${CORE_POOL_BURST_SCREEN:-4}
CORE_POOL_BURST_MIN_REVISITS=${CORE_POOL_BURST_MIN_REVISITS:-2}
CORE_POOL_DEEP_MIN=${CORE_POOL_DEEP_MIN:-48}
CORE_POOL_BURST_CAP=${CORE_POOL_BURST_CAP:-0.5}
EARLY_WIDEN_STOP=${EARLY_WIDEN_STOP:-1}
CORE_THOMPSON=${CORE_THOMPSON:-1}
TS_A=${TS_A:-0.0008}
TS_B=${TS_B:-0.0001}
VAR_PRIORS_SKIP_INHERIT=${VAR_PRIORS_SKIP_INHERIT:-1}
ENERGY_1N=${ENERGY_1N:-0.025}
ENERGY_1N_CORE=${ENERGY_1N_CORE:-1}
ENERGY_1N_CORE_STRICT=${ENERGY_1N_CORE_STRICT:-1}
PLY_DEDUP=${PLY_DEDUP:-1}
KILL_REUSE_DEAD=${KILL_REUSE_DEAD:-1}
COMBAT_SPLIT=${COMBAT_SPLIT:-1}
T2_EXP_CREDIT=${T2_EXP_CREDIT:-1}
T2_KEEP_TAKEN_RETURNS=${T2_KEEP_TAKEN_RETURNS:-1}
PRI_DENOM_CAP=${PRI_DENOM_CAP:-256}
MUTANT_P=${MUTANT_P:-0.5}
MUTANT_FAST=${MUTANT_FAST:-1}
MUTANT_GUIDE_TEMP=${MUTANT_GUIDE_TEMP:-1.5}
MUTANT_P_DEEP=${MUTANT_P_DEEP:-0}

ROOTED_FLAGS="--rooted-frac 1.0 --rooted-per-t1 $ROOTED_PER_T1 --rooted-min $ROOTED_MIN --rooted-n $ROOTED_N --rooted-budget $ROOTED_BUDGET --rooted-inflight $ROOTED_INFLIGHT"
if [ "$ROOTED_SKIP_FORCED" = 1 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-skip-forced"; fi
if [ "$ROOTED_MIN_FATES" != 0 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-min-fates $ROOTED_MIN_FATES"; fi
if [ "$ROOTED_MIN_MOVES" != 0 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-min-moves $ROOTED_MIN_MOVES"; fi
if [ "$ROOTED_MIN_SPAWNS" != 0 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-min-spawns $ROOTED_MIN_SPAWNS"; fi
if [ "$ROOTED_CAP_FATES" != 0 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-cap-fates $ROOTED_CAP_FATES"; fi
if [ "$ROOTED_CAP_MOVES" != 0 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-cap-moves $ROOTED_CAP_MOVES"; fi
if [ "$ROOTED_CAP_SPAWNS" != 0 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-cap-spawns $ROOTED_CAP_SPAWNS"; fi
if [ "$ROOTED_NODES_MAX" != 0 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-nodes-max $ROOTED_NODES_MAX"; fi
if [ "$ROOTED_SPAWN_DEBIAS" = 1 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-spawn-debias"; fi
if [ "$ROOTED_STAGE_BALANCE" = 1 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-stage-balance"; fi
if [ -n "${ROOTED_PRIOR_FLOOR:-}" ] && [ "$ROOTED_PRIOR_FLOOR" != "-1" ] && [ "$ROOTED_PRIOR_FLOOR" != "-1.0" ]; then
  ROOTED_FLAGS="$ROOTED_FLAGS --rooted-prior-floor $ROOTED_PRIOR_FLOOR"
fi
if [ "$ROOTED_CAP_ROTATE" = 1 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-cap-rotate"; fi
if [ "$ROOTED_SEARCH_MAX_SECS" != 0 ] && [ "$ROOTED_SEARCH_MAX_SECS" != "0.0" ]; then
  ROOTED_FLAGS="$ROOTED_FLAGS --rooted-search-max-secs $ROOTED_SEARCH_MAX_SECS"
fi
if [ "$ROOTED_DET_K" != 0 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-det-k $ROOTED_DET_K"; fi
if [ "$ROOTED_EXCLUDE_ED" = 1 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --rooted-exclude-ed"; fi
if [ "$T1_CS_PLY2_EB" = 1 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --t1-cs-ply2-eb"; fi
if [ "$T1_ED_TO_T2" = 1 ]; then ROOTED_FLAGS="$ROOTED_FLAGS --t1-ed-to-t2"; fi
if [ "$T1_CS_PLY2_EB" = 1 ] || [ "$T1_ED_TO_T2" = 1 ]; then
  ROOTED_FLAGS="$ROOTED_FLAGS --t1-cs-eb-n0 $T1_CS_EB_N0"
fi
export ROOTED_FLAGS="${ROOTED_FLAGS_OVERRIDE:-$ROOTED_FLAGS}"

SEARCH_FLAGS_DEFAULT="--pw-c $PW_C --pw-alpha $PW_ALPHA --value-prior-tau $VPRIOR --t2-backfill $T2_BACKFILL --t2-cache-mb $T2_CACHE_MB --energy-min-visits $ENERGY_MIN_VISITS $ROOTED_FLAGS --quick --quick-visited-plain --reuse-p $REUSE_P --reuse-level 2 --t2-take --t2-prior-floor $T2_PRIOR_FLOOR"
GATE_T1X="bp=${BACKUP_P}+rp=$REUSE_P+rl=2+take=1+t2pf=$T2_PRIOR_FLOOR"
if [ "$PW_C_DEEP" != 0 ] && [ "$PW_C_DEEP" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --pw-c-deep $PW_C_DEEP"
  GATE_T1X="${GATE_T1X}+dc=$PW_C_DEEP"
fi
if [ "$CORE_THOMPSON" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-thompson --ts-a $TS_A --ts-b $TS_B"
  GATE_T1X="${GATE_T1X}+cth=1+tsa=$TS_A+tsb=$TS_B"
fi
if [ "$CORE_POOL" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool --core-pool-c $CORE_POOL_C --core-pool-ew $CORE_POOL_EW"
  GATE_T1X="${GATE_T1X}+cpool=1+cpcs=$CORE_POOL_C+cpew=$CORE_POOL_EW"
  if [ "$CORE_POOL_BURST" != 0 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-burst $CORE_POOL_BURST"
    GATE_T1X="${GATE_T1X}+cpburst=$CORE_POOL_BURST"
    if [ "$CORE_POOL_BURST_SCREEN" != 0 ]; then
      SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-burst-screen $CORE_POOL_BURST_SCREEN"
      GATE_T1X="${GATE_T1X}+cpbscreen=$CORE_POOL_BURST_SCREEN"
    fi
    if [ "$CORE_POOL_BURST_MIN_REVISITS" != 0 ]; then
      SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-burst-min-revisits $CORE_POOL_BURST_MIN_REVISITS"
      GATE_T1X="${GATE_T1X}+cpbmin=$CORE_POOL_BURST_MIN_REVISITS"
    fi
  fi
  if [ "$CORE_POOL_DEEP_MIN" != 0 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-deep-min $CORE_POOL_DEEP_MIN"
    GATE_T1X="${GATE_T1X}+cpdmin=$CORE_POOL_DEEP_MIN"
  fi
  if [ "$CORE_POOL_BURST_CAP" != 0 ] && [ "$CORE_POOL_BURST_CAP" != "0.0" ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-burst-cap $CORE_POOL_BURST_CAP"
    GATE_T1X="${GATE_T1X}+cpbcap=$CORE_POOL_BURST_CAP"
  fi
fi
if [ "$ENERGY_1N" != 0 ] && [ "$ENERGY_1N" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --energy-1n $ENERGY_1N"
  GATE_T1X="${GATE_T1X}+e1n=$ENERGY_1N"
  if [ "$ENERGY_1N_CORE" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --energy-1n-core"
    GATE_T1X="${GATE_T1X}+e1nc=1"
    if [ "$ENERGY_1N_CORE_STRICT" = 1 ]; then
      SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --energy-1n-core-strict"
      GATE_T1X="${GATE_T1X}+e1nstrict=1"
    fi
  fi
fi
if [ "$PLY_DEDUP" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --ply-dedup"
  GATE_T1X="${GATE_T1X}+pd=1"
fi
if [ "$KILL_REUSE_DEAD" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --kill-reuse-dead"
  GATE_T1X="${GATE_T1X}+kws=1"
fi
if [ "$COMBAT_SPLIT" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --combat-split"
  GATE_T1X="${GATE_T1X}+csplit=1"
fi
if [ "$T2_EXP_CREDIT" != 0 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --t2-exp-credit $T2_EXP_CREDIT"
  GATE_T1X="${GATE_T1X}+t2ec=$T2_EXP_CREDIT"
fi
if [ "$T2_KEEP_TAKEN_RETURNS" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --t2-keep-taken-returns"
  GATE_T1X="${GATE_T1X}+t2kr=1"
fi
if [ "$PRI_DENOM_CAP" != 0 ] && [ "$PRI_DENOM_CAP" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --pri-denom-cap $PRI_DENOM_CAP"
  GATE_T1X="${GATE_T1X}+pdc=$PRI_DENOM_CAP"
fi
if [ "$MUTANT_P" != 0 ] && [ "$MUTANT_P" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --mutant-p $MUTANT_P"
  GATE_T1X="${GATE_T1X}+mut=$MUTANT_P"
  if [ "$MUTANT_FAST" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --mutant-fast"
    GATE_T1X="${GATE_T1X}+mf=1"
  fi
  if [ "$MUTANT_GUIDE_TEMP" != 0 ] && [ "$MUTANT_GUIDE_TEMP" != "0.0" ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --mutant-guide-temp $MUTANT_GUIDE_TEMP"
    GATE_T1X="${GATE_T1X}+mgt=$MUTANT_GUIDE_TEMP"
  fi
  if [ "$VAR_PRIORS_SKIP_INHERIT" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --var-priors-skip-inherit"
    GATE_T1X="${GATE_T1X}+vpnoinh=1"
  fi
  if [ "$MUTANT_P_DEEP" != -1 ] && [ "$MUTANT_P_DEEP" != "-1.0" ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --mutant-p-deep $MUTANT_P_DEEP"
    GATE_T1X="${GATE_T1X}+mutd=$MUTANT_P_DEEP"
  fi
fi
if [ "$C1" != "1.5" ] && [ -n "$C1" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --c1 $C1"
  GATE_T1X="${GATE_T1X}+c=$C1"
fi
if [ "$EARLY_WIDEN_STOP" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --early-widen-stop"
  GATE_T1X="${GATE_T1X}+ews=1"
fi
if [ "$SPELLS_C_CH1" != 0 ] && [ "$SPELLS_C_CH1" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --c-ch1 $SPELLS_C_CH1 --alpha-ch1 $SPELLS_ALPHA_CH1 --c-ch $SPELLS_C_CH --alpha-ch $SPELLS_ALPHA_CH"
  GATE_T1X="${GATE_T1X}+cch1=$SPELLS_C_CH1+ach1=$SPELLS_ALPHA_CH1+cch=$SPELLS_C_CH+ach2=$SPELLS_ALPHA_CH+chm=$SPELLS_CHANCE_MERGE"
  if [ "$SPELLS_CHANCE_MERGE" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --chance-merge"
  fi
fi
if [ "$SPELL_SETTLE_MUTANT" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --spell-settle-mutant"
  GATE_T1X="${GATE_T1X}+smut=1"
fi
if [ "$SPELL_TAIL_BYPASS_CAP" != 0 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --spell-tail-bypass-cap $SPELL_TAIL_BYPASS_CAP"
  GATE_T1X="${GATE_T1X}+stbc=$SPELL_TAIL_BYPASS_CAP"
fi
if [ "$SPELL_ANY_MUTANT" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --amut"
  GATE_T1X="${GATE_T1X}+amut=1"
fi
export SEARCH_FLAGS="${SEARCH_FLAGS:-$SEARCH_FLAGS_DEFAULT}"
VP_TAIL=""
if [ "$VPRIOR" != 0 ]; then VP_TAIL="vprior=$VPRIOR:"; fi
export VP="${VP:-pw=$PW_C/$PW_ALPHA:quickp:t1x=${GATE_T1X}:${VP_TAIL}}"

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
      --data $data \
      --arb-roster --spells-enabled \
      --t1-split-world --t1-split-global --generaling --t1-node \
      --t0 "$prev/t0.pt" --t1 "$prev/net.pt" --t1-arch "$T1_ARCH" \
      --init "$prev/t2.pt" --arch "$T2_ARCH" \
      "${gen_init_args[@]}" "${opt_args[@]}" "${ho_args[@]}" \
      --out "$D/nets/g$g.tmp" \
      --epochs "$EPOCHS" --lr "$LR" --seed "$g" \
      --t1-batch "$T1_BATCH" --batch "$T2_BATCH" \
      --energy-var-l2 "$ENERGY_VAR_L2" \
      --freeze-bn \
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
  (grep -E '^(t2:|holdout|fixed_holdout|gen_|grad_norm:)' "$D/nets/g$g.train.log" || true) | sed 's/^/  /'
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

echo "=== board10_gen_v1 cycle start: start=g$gen champ=g$(champ) boards=$NUM_BOARDS wave=$SPELLS_WAVE det_k=$SPELLS_SP_DET_K ev_mode=$EV_MODE ply3_ebm=$PLY3_EBM N1=$N1 T1_MIN_VISITS=$T1_MIN_VISITS T2_BACKFILL=$T2_BACKFILL PW=${PW_C}/${PW_ALPHA} VPRIOR=$VPRIOR energy_var_l2=$ENERGY_VAR_L2 oom_adj=$OOM_ADJ ($(date '+%m-%d %T'))"
echo "===   SEARCH_FLAGS=$SEARCH_FLAGS"
echo "===   VP=$VP"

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
    --n1 "$N1" --inflight "$INFLIGHT" --backup-p "$BACKUP_P" \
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
      --n1 "$N1" --inflight "$INFLIGHT" --backup-p "$BACKUP_P" \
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
