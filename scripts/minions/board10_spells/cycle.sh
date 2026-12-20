#!/bin/bash
# board10_spells (Full-46 Spell Era gen s1+ production cycle script):
# Isolated 10x10 Spell-Era training loop generating `gens1, gens2, ...` from seed net `nets/gens0`
# (lossless Full-46 warm-start from a frozen board10 s36/k73/d15 champion via
# `python/upgrade_to_spells.py --full46 --verify`).
#
# Full production parity with live `board10` (`data/models/minions/board10/cycle.sh` + `start_cycle.sh`):
# - `--spells-wave 6` (Full-46 spells / 132 cards) + `s50/k104/d20/dur21/flags8` schema validation
# - `--cuda-graph`, `LATTICE_STATIC_TRT=1`, 20x5x16 workers, `--target-t1 2400`, adaptive rooted T2
# - `CARRYOVER=1`, `FROM_START=1`, 100% even-bid openings, random+water maps, `TURN_CAP=50`, `MP_PROBS`
# - Full `qprp2` + CorePool + Core Thompson + Energy-1n + combat-split + decided-n1 search recipe
# - Exact `LEARN_FLAGS` matching `gens0/opt.pt` (`--freeze-bn`, `--opt-warm-schedule cosine`, no `--vhead-res`)
# - Curriculum logging (`curr_step`), 4-gen promoting champion gate (`eval_match.sh` with `--spells-wave` + `--spells-det-k`)
# - `choom` OOM safety, isolated `TMPDIR`, `flock` single-instance guard, TRT cache pruning, graceful `STOP`.
#
# NEVER touches live `scripts/minions/board10` or `data/models/minions/board10`!
# Stop gracefully between generations: `touch $D/STOP`. Launch via `start_cycle.sh` (or run directly).
set -uo pipefail
cd /home/matir/playground

D=${D:-data/models/minions/board10_spells}
S=${S:-scripts/minions/board10_spells}
S7=${S7:-scripts/minions/lattice537}
PY=${PY:-python/.venv/bin/python}
BIN=${BIN:-$D/bin/minions-engine.spells}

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

export MINIONS_N=10
export SPELLS_WAVE=${SPELLS_WAVE:-6}
export SPELLS_RULES_TAG=${SPELLS_RULES_TAG:-w43}
export SPELLS_DET_K=${SPELLS_DET_K:-${SPELL_DETS_EVAL:-4}}
export SPELLS_SP_DET_K=${SPELLS_SP_DET_K:-4}
export SPELLS_C_CH1=${SPELLS_C_CH1:-2.0}
export SPELLS_ALPHA_CH1=${SPELLS_ALPHA_CH1:-0.5}
export SPELLS_C_CH=${SPELLS_C_CH:-1.0}
export SPELLS_ALPHA_CH=${SPELLS_ALPHA_CH:-0.5}
export SPELLS_CHANCE_MERGE=${SPELLS_CHANCE_MERGE:-1}
export SPELL_SETTLE_MUTANT=${SPELL_SETTLE_MUTANT:-1}
export SPELL_TAIL_BYPASS_CAP=${SPELL_TAIL_BYPASS_CAP:-2}
export SPELL_ANY_MUTANT=${SPELL_ANY_MUTANT:-1}
export T1_JOINT_TELEMETRY=${T1_JOINT_TELEMETRY:-1}
export T1_CS_PLY2_EB=${T1_CS_PLY2_EB:-0}
export T1_CS_EB_N0=${T1_CS_EB_N0:-8.0}
export T1_ED_TO_T2=${T1_ED_TO_T2:-1}
export ROOTED_EXCLUDE_ED=${ROOTED_EXCLUDE_ED:-0}
export OOM_ADJ=${OOM_ADJ:-300}
export TMPDIR="${TMPDIR:-$D/tmp}"

if ! [[ "$SPELLS_WAVE" =~ ^[1-6]$ ]]; then
  echo "ERROR: SPELLS_WAVE must be an integer in 1..6 (got '$SPELLS_WAVE')" >&2
  exit 1
fi
if ! [[ "$SPELLS_RULES_TAG" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ERROR: SPELLS_RULES_TAG must be alphanumeric/[._-] (got '$SPELLS_RULES_TAG')" >&2
  exit 1
fi
SPELLS_WAVE_MARKER="SPELLS_W${SPELLS_WAVE}"
SPELLS_RULES_MARKER="SPELLS_W${SPELLS_WAVE}_${SPELLS_RULES_TAG}"
if ! [[ "$SPELLS_DET_K" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: SPELLS_DET_K must be a positive integer (got '$SPELLS_DET_K')" >&2
  exit 1
fi
if ! [[ "$SPELLS_SP_DET_K" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: SPELLS_SP_DET_K must be a positive integer (got '$SPELLS_SP_DET_K')" >&2
  exit 1
fi

# Core training & loop parameters (Wave 46 COMBO2 spell-era sweep winners: ~21.5% faster at >= parity strength)
export PW_C=${PW_C:-16} PW_ALPHA=${PW_ALPHA:-0.5} C1=${C1:-1.0}
export GEN_SECS=${GEN_SECS:-0} N1=${N1:-400} N2=${N2:-20}
export LR=${LR:-1.5e-4} EPOCHS=${EPOCHS:-0.5}
export WINDOW=${WINDOW:-12} MIN_WINDOW=${MIN_WINDOW:-2} DATA_MIN_GEN=${DATA_MIN_GEN:-1}
export T1_ARCH=${T1_ARCH:-pos:128x10} T2_ARCH=${T2_ARCH:-48x6}
export T1_BATCH=${T1_BATCH:-512} T2_BATCH=${T2_BATCH:-512}
export CHAIN=${CHAIN:-1} SP_CHAMP=${SP_CHAMP:-0}
export KEEP_DATA=${KEEP_DATA:-16} KEEP_TRT_CACHES=${KEEP_TRT_CACHES:-4}
export ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-4}
export OPT_PERSIST=${OPT_PERSIST:-1}
export START_MEAN=${START_MEAN:-0}
export VPRIOR=${VPRIOR:-100}
export FIXED_HOLDOUT_DIR=${FIXED_HOLDOUT_DIR:-$D/fixed_holdout}

# Roster, Necromancer, Map, Match-point & Opening distribution (aligned with live board10 + Full-46 spells)
export ROSTER_MIX="${ROSTER_MIX:-techline_var:0.45,random:0.40,classic:0.10,asym4:0.05}"
if [ "$SPELLS_WAVE" -ge 3 ]; then
  NECRO_MIX_DEFAULT="sym_any:1,asym_any:8"
else
  NECRO_MIX_DEFAULT="sym_any:1,asym_any:6"
fi
export NECRO_MIX="${NECRO_MIX:-$NECRO_MIX_DEFAULT}"
export NECRO_PICK_START_PROB=${NECRO_PICK_START_PROB:-0.25}
export EVAL_ROSTERS="${EVAL_ROSTERS:-techline_var:2,random:2,classic:1}"
export EVAL_NECROS="${EVAL_NECROS:-$NECRO_MIX}"
export EVAL_ADV_NECRO_SEL="${EVAL_ADV_NECRO_SEL:-0}"
export EVAL_POINTS_TO_WIN="${EVAL_POINTS_TO_WIN:-1}"

export RANDOM_MAP_FRAC="${RANDOM_MAP_FRAC:-1.0}"
RANDOM_MAP_FLAG=""
IS_RMAP=0
if awk -v f="$RANDOM_MAP_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  IS_RMAP=1
  RANDOM_MAP_FLAG="--random-map-frac $RANDOM_MAP_FRAC"
  RANDOM_MAPS="${RANDOM_MAPS:-1}"
else
  RANDOM_MAPS="${RANDOM_MAPS:-0}"
fi
export WATER_FRAC="${WATER_FRAC:-1.0}"
WATER_FLAG=""
if awk -v f="$WATER_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  if [ "$IS_RMAP" != 1 ]; then
    echo "ERROR: WATER_FRAC=$WATER_FRAC requires RANDOM_MAP_FRAC > 0 (got $RANDOM_MAP_FRAC)" >&2
    exit 1
  fi
  WATER_FLAG="--water-frac $WATER_FRAC"
  WATER_MAPS="${WATER_MAPS:-1}"
else
  WATER_MAPS="${WATER_MAPS:-0}"
fi
if [ "$WATER_MAPS" = 1 ]; then
  EVAL_STD_MAP_FRAC="${EVAL_STD_MAP_FRAC:-0.5}"
else
  EVAL_STD_MAP_FRAC="${EVAL_STD_MAP_FRAC:-0}"
fi
export STD_MAP_FRAC="${STD_MAP_FRAC:-0}"
STD_MAP_FLAG=""
if awk -v f="$STD_MAP_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  STD_MAP_FLAG="--std-map-frac $STD_MAP_FRAC"
fi
export RANDOM_MAPS WATER_MAPS EVAL_STD_MAP_FRAC

export FROM_START=${FROM_START:-1}
export HANDICAP=${HANDICAP:-3}
export HANDICAP_RANGE=${HANDICAP_RANGE:-2,3}
OPEN_EVEN_BID_FRAC=${OPEN_EVEN_BID_FRAC:-1.0}
OPEN_EVEN_BID_TURNS=${OPEN_EVEN_BID_TURNS:-2}
OPEN_EVEN_BID_ZERO_FRAC=${OPEN_EVEN_BID_ZERO_FRAC:-0.20}
OPEN_EVEN_BID_JITTER_FRAC=${OPEN_EVEN_BID_JITTER_FRAC:-0.25}
OPEN_EVEN_BID_MAX=${OPEN_EVEN_BID_MAX:-6}
OPEN_EVEN_BID_TOL=${OPEN_EVEN_BID_TOL:-0.08}
OPEN_EVEN_BID_TRIES=${OPEN_EVEN_BID_TRIES:-8}
export FULL_GAMES=${FULL_GAMES:-1} OPEN_MEDIAN=${OPEN_MEDIAN:-4} LEFT_MEDIAN=${LEFT_MEDIAN:-6}
export OPEN_MIN=${OPEN_MIN:-4} OPEN_ZERO=${OPEN_ZERO:-0.20} OPEN_MONEY=${OPEN_MONEY:-1}
export TURN_CAP=${TURN_CAP:-50}
TURN_CAP_FLAG=""
if [ "$TURN_CAP" != 30 ]; then
  TURN_CAP_FLAG="--turn-cap $TURN_CAP"
fi
export MP_PROBS=${MP_PROBS:-1:0.75,2:0.20,3:0.05}
MP_PROBS_FLAG=""
if [ -n "$MP_PROBS" ] && [ "$MP_PROBS" != "none" ]; then
  MP_PROBS_FLAG="--mp-probs $MP_PROBS"
fi

# Wave+rules-isolated openings & carryover files so Wave-43 games never mix with pre-W43 files
OPENINGS_FILE="${OPENINGS_FILE:-$D/openings_spells_w${SPELLS_WAVE}_${SPELLS_RULES_TAG}.bin}"
export CARRYOVER=${CARRYOVER:-1}
export CARRYOVER_FILE="${CARRYOVER_FILE:-$D/carryover_spells_w${SPELLS_WAVE}_${SPELLS_RULES_TAG}.bin}"
if [ "$CARRYOVER" = 1 ]; then
  DRAIN_GAMES=${DRAIN_GAMES:-0}
else
  DRAIN_GAMES=${DRAIN_GAMES:-1}
fi

# Adaptive rooted tier-2 records (Stage 2 T2 lever on N1=400/6k T1: ROOTED_MIN=10 [12/8/6], ROOTED_PER_T1=3 -> 18k T2 recs/gen)
TARGET_T1=${TARGET_T1:-6000}
ROOTED_PER_T1=${ROOTED_PER_T1:-3}
ROOTED_MIN=${ROOTED_MIN:-10}
ROOTED_SKIP_FORCED=${ROOTED_SKIP_FORCED:-1}
ROOTED_MIN_FATES=${ROOTED_MIN_FATES:-12}
ROOTED_MIN_MOVES=${ROOTED_MIN_MOVES:-8}
ROOTED_MIN_SPAWNS=${ROOTED_MIN_SPAWNS:-6}
ROOTED_CAP_FATES=${ROOTED_CAP_FATES:-384}
ROOTED_CAP_MOVES=${ROOTED_CAP_MOVES:-512}
ROOTED_CAP_SPAWNS=${ROOTED_CAP_SPAWNS:-640}
ROOTED_NODES_MAX=${ROOTED_NODES_MAX:-10240}
ROOTED_SPAWN_DEBIAS=${ROOTED_SPAWN_DEBIAS:-1}
ROOTED_STAGE_BALANCE=${ROOTED_STAGE_BALANCE:-1}
ROOTED_PRIOR_FLOOR=${ROOTED_PRIOR_FLOOR:-0.02}
ROOTED_CAP_ROTATE=${ROOTED_CAP_ROTATE:-1}
ROOTED_N=${ROOTED_N:-0}
ROOTED_BUDGET=${ROOTED_BUDGET:-10240}
ROOTED_SEARCH_MAX_SECS=${ROOTED_SEARCH_MAX_SECS:-20}
ROOTED_TASKS=${ROOTED_TASKS:-${RTASKS:-8}}
ROOTED_INFLIGHT=${ROOTED_INFLIGHT:-${RINFLIGHT:-24}}
ROOTED_DET_K=${ROOTED_DET_K:-0}
if ! [[ "$ROOTED_DET_K" =~ ^[0-9]+$ ]]; then
  echo "ERROR: ROOTED_DET_K must be a non-negative integer (got '$ROOTED_DET_K')" >&2
  exit 1
fi
ROOTED_EXTRA=""
if [ "$ROOTED_SKIP_FORCED" = 1 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-skip-forced"; fi
if [ "$ROOTED_MIN_FATES" != 0 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-min-fates $ROOTED_MIN_FATES"; fi
if [ "$ROOTED_MIN_MOVES" != 0 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-min-moves $ROOTED_MIN_MOVES"; fi
if [ "$ROOTED_MIN_SPAWNS" != 0 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-min-spawns $ROOTED_MIN_SPAWNS"; fi
if [ "$ROOTED_CAP_FATES" != 0 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-cap-fates $ROOTED_CAP_FATES"; fi
if [ "$ROOTED_CAP_MOVES" != 0 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-cap-moves $ROOTED_CAP_MOVES"; fi
if [ "$ROOTED_CAP_SPAWNS" != 0 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-cap-spawns $ROOTED_CAP_SPAWNS"; fi
if [ "$ROOTED_NODES_MAX" != 0 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-nodes-max $ROOTED_NODES_MAX"; fi
if [ "$ROOTED_SPAWN_DEBIAS" = 1 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-spawn-debias"; fi
if [ "$ROOTED_STAGE_BALANCE" = 1 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-stage-balance"; fi
if [ -n "${ROOTED_PRIOR_FLOOR:-}" ] && [ "$ROOTED_PRIOR_FLOOR" != "-1" ] && [ "$ROOTED_PRIOR_FLOOR" != "-1.0" ]; then
  ROOTED_EXTRA="$ROOTED_EXTRA --rooted-prior-floor $ROOTED_PRIOR_FLOOR"
fi
if [ "$ROOTED_CAP_ROTATE" = 1 ]; then ROOTED_EXTRA="$ROOTED_EXTRA --rooted-cap-rotate"; fi
if [ "$ROOTED_SEARCH_MAX_SECS" != 0 ] && [ "$ROOTED_SEARCH_MAX_SECS" != "0.0" ]; then
  ROOTED_EXTRA="$ROOTED_EXTRA --rooted-search-max-secs $ROOTED_SEARCH_MAX_SECS"
fi
if [ "$ROOTED_DET_K" != 0 ]; then
  ROOTED_EXTRA="$ROOTED_EXTRA --rooted-det-k $ROOTED_DET_K"
fi
if [ "$ROOTED_EXCLUDE_ED" = 1 ]; then
  ROOTED_EXTRA="$ROOTED_EXTRA --rooted-exclude-ed"
fi
if [ "$T1_JOINT_TELEMETRY" = 1 ]; then
  ROOTED_EXTRA="$ROOTED_EXTRA --t1-joint-telemetry"
fi
if [ "$T1_CS_PLY2_EB" = 1 ]; then
  ROOTED_EXTRA="$ROOTED_EXTRA --t1-cs-ply2-eb"
fi
if [ "$T1_ED_TO_T2" = 1 ]; then
  ROOTED_EXTRA="$ROOTED_EXTRA --t1-ed-to-t2"
fi
if [ "$T1_JOINT_TELEMETRY" = 1 ] || [ "$T1_CS_PLY2_EB" = 1 ] || [ "$T1_ED_TO_T2" = 1 ]; then
  if [ -n "${T1_CS_EB_N0:-}" ]; then
    ROOTED_EXTRA="$ROOTED_EXTRA --t1-cs-eb-n0 $T1_CS_EB_N0"
  fi
fi
export T2_RECORDS="${T2_RECORDS:---target-t1 $TARGET_T1 --rooted-frac 1.0 --rooted-per-t1 $ROOTED_PER_T1 --rooted-secs 0 --rooted-min $ROOTED_MIN --rooted-n $ROOTED_N --rooted-budget $ROOTED_BUDGET --rooted-tasks $ROOTED_TASKS --rooted-inflight $ROOTED_INFLIGHT$ROOTED_EXTRA}"

# Search recipe (qprp2 + Wave 47 COMBO3 spell-era sweep winners; '+' inside t1x= for steps-match)
T2_PRIOR_FLOOR=${T2_PRIOR_FLOOR:-0.02}
REUSE_P=${REUSE_P:-0.40}
if [ "${SEARCH:-qprp2}" = qprp2 ]; then
  SEARCH_FLAGS_DEFAULT="--quick --quick-visited-plain --reuse-p $REUSE_P --reuse-level 2 --t2-take --t2-prior-floor $T2_PRIOR_FLOOR"
  SEARCH_SPEC="quickp:"
  SEARCH_T1X="+rp=$REUSE_P+rl=2+take=1+t2pf=$T2_PRIOR_FLOOR"
else
  SEARCH_FLAGS_DEFAULT="--t2-take --t2-prior-floor $T2_PRIOR_FLOOR"
  SEARCH_SPEC=""
  SEARCH_T1X="+take=1+t2pf=$T2_PRIOR_FLOOR"
fi
export BACKUP_P=${BACKUP_P:-16}
export EVAL_N1=${EVAL_N1:-400}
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
KEEP_TREE_PROTECT_TOP=${KEEP_TREE_PROTECT_TOP:-4}
LATGEN_CORE_POOL_BURST=${LATGEN_CORE_POOL_BURST:-1}
DECIDED_N1=${DECIDED_N1:-120}
DECIDED_MARGIN=${DECIDED_MARGIN:-0.247}
DECIDED_SPREAD=${DECIDED_SPREAD:-0.012}
DECIDED_MIN_TURN=${DECIDED_MIN_TURN:-14}
DECIDED_SKIP_ROOTED=${DECIDED_SKIP_ROOTED:-0}
DECIDED_ROOTED_PROB=${DECIDED_ROOTED_PROB:-0.10}
DECIDED_SKIP_QUOTA=${DECIDED_SKIP_QUOTA:-0}
DECIDED_MIN_CHILD_VISITS=${DECIDED_MIN_CHILD_VISITS:-2}
T1_EARLY_N1=${T1_EARLY_N1:-600}
T1_EARLY_TURNS=${T1_EARLY_TURNS:-8}
PICK_LCB_C=${PICK_LCB_C:-0}
PICK_LCB_MIN_N=${PICK_LCB_MIN_N:-15}
CORE_THOMPSON=${CORE_THOMPSON:-1}
TS_A=${TS_A:-0.0008}
TS_B=${TS_B:-0.0001}
VAR_PRIORS_SKIP_INHERIT=${VAR_PRIORS_SKIP_INHERIT:-1}
ENERGY_1N=${ENERGY_1N:-0.025}
ENERGY_1N_CORE=${ENERGY_1N_CORE:-1}
ENERGY_1N_CORE_STRICT=${ENERGY_1N_CORE_STRICT:-1}
GATE_DEEP=${GATE_DEEP:-1}
PLY_DEDUP=${PLY_DEDUP:-1}
KILL_REUSE_DEAD=${KILL_REUSE_DEAD:-1}
COMBAT_SPLIT=${COMBAT_SPLIT:-1}
T2_SPAWN_BUY_EVAL=${T2_SPAWN_BUY_EVAL:-0}
T2_EXP_CREDIT=${T2_EXP_CREDIT:-1}
T2_KEEP_TAKEN_RETURNS=${T2_KEEP_TAKEN_RETURNS:-1}
PRI_DENOM_CAP=${PRI_DENOM_CAP:-256}
CANON_SPAWNS=${CANON_SPAWNS:-0}
FRAC_VISITS=${FRAC_VISITS:-0}
FRAC_TEMP=${FRAC_TEMP:-1}
MUTANT_P=${MUTANT_P:-0.5}
MUTANT_FAST=${MUTANT_FAST:-1}
MUTANT_GUIDE_TEMP=${MUTANT_GUIDE_TEMP:-1.5}
MUTANT_P_DEEP=${MUTANT_P_DEEP:-0}
GATE_T1X="$SEARCH_T1X"
if [ "$PW_C_DEEP" != 0 ] && [ "$PW_C_DEEP" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --pw-c-deep $PW_C_DEEP"
  SEARCH_T1X="${SEARCH_T1X}+dc=$PW_C_DEEP"
  if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+dc=$PW_C_DEEP"; fi
fi
if [ "$CORE_THOMPSON" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-thompson --ts-a $TS_A --ts-b $TS_B"
  SEARCH_T1X="${SEARCH_T1X}+cth=1+tsa=$TS_A+tsb=$TS_B"
  GATE_T1X="${GATE_T1X}+cth=1+tsa=$TS_A+tsb=$TS_B"
fi
if [ "$CORE_POOL" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool --core-pool-c $CORE_POOL_C --core-pool-ew $CORE_POOL_EW"
  SEARCH_T1X="${SEARCH_T1X}+cpool=1+cpcs=$CORE_POOL_C+cpew=$CORE_POOL_EW"
  if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpool=1+cpcs=$CORE_POOL_C+cpew=$CORE_POOL_EW"; fi
  if [ "$CORE_POOL_BURST" != 0 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-burst $CORE_POOL_BURST"
    SEARCH_T1X="${SEARCH_T1X}+cpburst=$CORE_POOL_BURST"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpburst=$CORE_POOL_BURST"; fi
    if [ "$CORE_POOL_BURST_SCREEN" != 0 ]; then
      SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-burst-screen $CORE_POOL_BURST_SCREEN"
      SEARCH_T1X="${SEARCH_T1X}+cpbscreen=$CORE_POOL_BURST_SCREEN"
      if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpbscreen=$CORE_POOL_BURST_SCREEN"; fi
    fi
    if [ "$CORE_POOL_BURST_MIN_REVISITS" != 0 ]; then
      SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-burst-min-revisits $CORE_POOL_BURST_MIN_REVISITS"
      SEARCH_T1X="${SEARCH_T1X}+cpbmin=$CORE_POOL_BURST_MIN_REVISITS"
      if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpbmin=$CORE_POOL_BURST_MIN_REVISITS"; fi
    fi
  fi
  if [ "$CORE_POOL_DEEP_MIN" != 0 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-deep-min $CORE_POOL_DEEP_MIN"
    SEARCH_T1X="${SEARCH_T1X}+cpdmin=$CORE_POOL_DEEP_MIN"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpdmin=$CORE_POOL_DEEP_MIN"; fi
  fi
  if [ "$CORE_POOL_BURST_CAP" != 0 ] && [ "$CORE_POOL_BURST_CAP" != "0.0" ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --core-pool-burst-cap $CORE_POOL_BURST_CAP"
    SEARCH_T1X="${SEARCH_T1X}+cpbcap=$CORE_POOL_BURST_CAP"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpbcap=$CORE_POOL_BURST_CAP"; fi
  fi
fi
if [ "$ENERGY_1N" != 0 ] && [ "$ENERGY_1N" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --energy-1n $ENERGY_1N"
  SEARCH_T1X="${SEARCH_T1X}+e1n=$ENERGY_1N"
  if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+e1n=$ENERGY_1N"; fi
  if [ "$ENERGY_1N_CORE" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --energy-1n-core"
    SEARCH_T1X="${SEARCH_T1X}+e1nc=1"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+e1nc=1"; fi
    if [ "$ENERGY_1N_CORE_STRICT" = 1 ]; then
      SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --energy-1n-core-strict"
      SEARCH_T1X="${SEARCH_T1X}+e1nstrict=1"
      if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+e1nstrict=1"; fi
    fi
  fi
fi
if [ "$PLY_DEDUP" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --ply-dedup"
  SEARCH_T1X="${SEARCH_T1X}+pd=1"
  GATE_T1X="${GATE_T1X}+pd=1"
fi
if [ "$KILL_REUSE_DEAD" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --kill-reuse-dead"
  SEARCH_T1X="${SEARCH_T1X}+kws=1"
  GATE_T1X="${GATE_T1X}+kws=1"
fi
if [ "$COMBAT_SPLIT" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --combat-split"
  SEARCH_T1X="${SEARCH_T1X}+csplit=1"
  GATE_T1X="${GATE_T1X}+csplit=1"
fi
if [ "$T2_SPAWN_BUY_EVAL" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --t2-spawn-buy-eval"
  SEARCH_T1X="${SEARCH_T1X}+t2si=1"
  GATE_T1X="${GATE_T1X}+t2si=1"
fi
if [ "$T2_EXP_CREDIT" != 0 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --t2-exp-credit $T2_EXP_CREDIT"
  SEARCH_T1X="${SEARCH_T1X}+t2ec=$T2_EXP_CREDIT"
  GATE_T1X="${GATE_T1X}+t2ec=$T2_EXP_CREDIT"
fi
if [ "$T2_KEEP_TAKEN_RETURNS" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --t2-keep-taken-returns"
  SEARCH_T1X="${SEARCH_T1X}+t2kr=1"
  GATE_T1X="${GATE_T1X}+t2kr=1"
fi
if [ "$PRI_DENOM_CAP" != 0 ] && [ "$PRI_DENOM_CAP" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --pri-denom-cap $PRI_DENOM_CAP"
  SEARCH_T1X="${SEARCH_T1X}+pdc=$PRI_DENOM_CAP"
  GATE_T1X="${GATE_T1X}+pdc=$PRI_DENOM_CAP"
fi
if [ "$CANON_SPAWNS" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --canon-spawns"
  SEARCH_T1X="${SEARCH_T1X}+cspawns=1"
  GATE_T1X="${GATE_T1X}+cspawns=1"
fi
if [ "$FRAC_VISITS" != 0 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --frac-visits $FRAC_VISITS --frac-temp $FRAC_TEMP"
  SEARCH_T1X="${SEARCH_T1X}+fv=$FRAC_VISITS+ftemp=$FRAC_TEMP"
  GATE_T1X="${GATE_T1X}+fv=$FRAC_VISITS+ftemp=$FRAC_TEMP"
fi
if [ "$MUTANT_P" != 0 ] && [ "$MUTANT_P" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --mutant-p $MUTANT_P"
  SEARCH_T1X="${SEARCH_T1X}+mut=$MUTANT_P"
  GATE_T1X="${GATE_T1X}+mut=$MUTANT_P"
  if [ "$MUTANT_FAST" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --mutant-fast"
    SEARCH_T1X="${SEARCH_T1X}+mf=1"
    GATE_T1X="${GATE_T1X}+mf=1"
  fi
  if [ "$MUTANT_GUIDE_TEMP" != 0 ] && [ "$MUTANT_GUIDE_TEMP" != "0.0" ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --mutant-guide-temp $MUTANT_GUIDE_TEMP"
    SEARCH_T1X="${SEARCH_T1X}+mgt=$MUTANT_GUIDE_TEMP"
    GATE_T1X="${GATE_T1X}+mgt=$MUTANT_GUIDE_TEMP"
  fi
  if [ "$VAR_PRIORS_SKIP_INHERIT" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --var-priors-skip-inherit"
    SEARCH_T1X="${SEARCH_T1X}+vpnoinh=1"
    GATE_T1X="${GATE_T1X}+vpnoinh=1"
  fi
  if [ "$MUTANT_P_DEEP" != -1 ] && [ "$MUTANT_P_DEEP" != "-1.0" ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --mutant-p-deep $MUTANT_P_DEEP"
    SEARCH_T1X="${SEARCH_T1X}+mutd=$MUTANT_P_DEEP"
    GATE_T1X="${GATE_T1X}+mutd=$MUTANT_P_DEEP"
  fi
fi
if [ "$C1" != "1.5" ] && [ -n "$C1" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --c1 $C1"
  SEARCH_T1X="${SEARCH_T1X}+c=$C1"
  GATE_T1X="${GATE_T1X}+c=$C1"
fi
if [ "$EARLY_WIDEN_STOP" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --early-widen-stop"
  SEARCH_T1X="${SEARCH_T1X}+ews=1"
  GATE_T1X="${GATE_T1X}+ews=1"
fi
if [ "$KEEP_TREE_PROTECT_TOP" != 0 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --keep-tree-protect-top $KEEP_TREE_PROTECT_TOP"
fi
if [ "$LATGEN_CORE_POOL_BURST" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --latgen-core-pool-burst"
fi
if [ "$DECIDED_N1" != 0 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --decided-n1 $DECIDED_N1 --decided-margin $DECIDED_MARGIN --decided-spread $DECIDED_SPREAD"
  if [ "$DECIDED_MIN_TURN" != 0 ]; then SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --decided-min-turn $DECIDED_MIN_TURN"; fi
  if [ -n "${DECIDED_ROOTED_PROB:-}" ] && [ "$DECIDED_ROOTED_PROB" != "-1" ] && [ "$DECIDED_ROOTED_PROB" != "-1.0" ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --decided-rooted-prob $DECIDED_ROOTED_PROB"
  elif [ "$DECIDED_SKIP_ROOTED" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --decided-skip-rooted"
  fi
  if [ "$DECIDED_SKIP_QUOTA" = 1 ]; then SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --decided-skip-quota"; fi
  if [ "$DECIDED_MIN_CHILD_VISITS" != 0 ]; then SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --decided-min-child-visits $DECIDED_MIN_CHILD_VISITS"; fi
fi
if [ "$T1_EARLY_N1" != 0 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --t1-early-n1 $T1_EARLY_N1 --t1-early-turns $T1_EARLY_TURNS"
fi
if [ "$PICK_LCB_C" != 0 ] && [ "$PICK_LCB_C" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --pick-lcb-c $PICK_LCB_C --pick-lcb-min-n $PICK_LCB_MIN_N"
  SEARCH_T1X="${SEARCH_T1X}+lcb=$PICK_LCB_C+lcbn=$PICK_LCB_MIN_N"
  GATE_T1X="${GATE_T1X}+lcb=$PICK_LCB_C+lcbn=$PICK_LCB_MIN_N"
fi
if [ "$SPELLS_C_CH1" != 0 ] && [ "$SPELLS_C_CH1" != "0.0" ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --c-ch1 $SPELLS_C_CH1 --alpha-ch1 $SPELLS_ALPHA_CH1 --c-ch $SPELLS_C_CH --alpha-ch $SPELLS_ALPHA_CH"
  SEARCH_T1X="${SEARCH_T1X}+cch1=$SPELLS_C_CH1+ach1=$SPELLS_ALPHA_CH1+cch=$SPELLS_C_CH+ach2=$SPELLS_ALPHA_CH+chm=$SPELLS_CHANCE_MERGE"
  GATE_T1X="${GATE_T1X}+cch1=$SPELLS_C_CH1+ach1=$SPELLS_ALPHA_CH1+cch=$SPELLS_C_CH+ach2=$SPELLS_ALPHA_CH+chm=$SPELLS_CHANCE_MERGE"
  if [ "$SPELLS_CHANCE_MERGE" = 1 ]; then
    SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --chance-merge"
  fi
fi
if [ "$SPELL_SETTLE_MUTANT" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --spell-settle-mutant"
  SEARCH_T1X="${SEARCH_T1X}+smut=1"
  GATE_T1X="${GATE_T1X}+smut=1"
fi
if [ "$SPELL_TAIL_BYPASS_CAP" != 0 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --spell-tail-bypass-cap $SPELL_TAIL_BYPASS_CAP"
  SEARCH_T1X="${SEARCH_T1X}+stbc=$SPELL_TAIL_BYPASS_CAP"
  GATE_T1X="${GATE_T1X}+stbc=$SPELL_TAIL_BYPASS_CAP"
fi
if [ "$SPELL_ANY_MUTANT" = 1 ]; then
  SEARCH_FLAGS_DEFAULT="$SEARCH_FLAGS_DEFAULT --amut"
  SEARCH_T1X="${SEARCH_T1X}+amut=1"
  GATE_T1X="${GATE_T1X}+amut=1"
fi
export SEARCH_FLAGS="${SEARCH_FLAGS:-$SEARCH_FLAGS_DEFAULT}"
export PW_SPEC="${PW_SPEC:-pw=$PW_C/$PW_ALPHA:${SEARCH_SPEC}t1x=bp=${BACKUP_P}${GATE_T1X}:}"

# Self-play concurrency, exploration & CUDA-graph flags (20w x 5g = 100 concurrent games
# is the Wave-33 verified Core Ultra 9 185H [12P+8E = 20 fast threads] sweet spot with
# LATTICE_EVICT=3 + T1_DROP_INTERIOR=2: +18% turns, +19.5% nn_exp/s, +31.5% val/s, 0 swap)
WORKERS=${WORKERS:-20}
GAMES=${GAMES:-5}
INFLIGHT=${INFLIGHT:-16}
RAMP_SECS=${RAMP_SECS:-2}
LATTICE_SESSIONS=${LATTICE_SESSIONS:-2}
REFILL_SESSIONS=${REFILL_SESSIONS:-2}
T2_CACHE_MB=${T2_CACHE_MB:-1024}
T1_MIN_VISITS=${T1_MIN_VISITS:-16}
TEMP1=${TEMP1:-0.15}
TEMP1_MIN_FRAC=${TEMP1_MIN_FRAC:-0.0}
TEMP1_EARLY=${TEMP1_EARLY:-0.9}
TEMP1_EARLY_TURNS=${TEMP1_EARLY_TURNS:-0}
TEMP1_DECAY=${TEMP1_DECAY:-6.0}
TEMP1_GREEDY_TURN=${TEMP1_GREEDY_TURN:-0}
TEMP1_SCHED_FLAGS=""
if [ "$TEMP1_DECAY" != 0 ] && [ "$TEMP1_DECAY" != "0.0" ]; then
  TEMP1_SCHED_FLAGS="--temp1-early $TEMP1_EARLY --temp1-decay $TEMP1_DECAY"
elif [ "$TEMP1_EARLY" != 0 ] && [ "$TEMP1_EARLY" != "0.0" ] && [ "$TEMP1_EARLY_TURNS" != 0 ]; then
  TEMP1_SCHED_FLAGS="--temp1-early $TEMP1_EARLY --temp1-early-turns $TEMP1_EARLY_TURNS"
fi
TEMP1_SCHED_FLAGS="$TEMP1_SCHED_FLAGS --temp1-greedy-turn $TEMP1_GREEDY_TURN"
DIR1_FRAC=${DIR1_FRAC:-0.0}
DIR1_EARLY_TURNS=${DIR1_EARLY_TURNS:-0}
DIR1_EARLY_FLAG=""
if [ "$DIR1_EARLY_TURNS" != 0 ]; then DIR1_EARLY_FLAG="--dir1-early-turns $DIR1_EARLY_TURNS"; fi
TRAJ_EPS=${TRAJ_EPS:-0.005}
TRAJ_EPS_TEMP=${TRAJ_EPS_TEMP:-0.08}
MASK_EXPLORE_DQ=${MASK_EXPLORE_DQ:-0.15}
EXPLORE_EXTRA_FLAGS=""
if [ "$TRAJ_EPS" != 0 ] && [ "$TRAJ_EPS" != "0.0" ]; then
  EXPLORE_EXTRA_FLAGS="$EXPLORE_EXTRA_FLAGS --traj-eps $TRAJ_EPS --traj-eps-temp $TRAJ_EPS_TEMP"
fi
if [ -n "${MASK_EXPLORE_DQ:-}" ] && [ "$MASK_EXPLORE_DQ" != "-1" ] && [ "$MASK_EXPLORE_DQ" != "-1.0" ]; then
  EXPLORE_EXTRA_FLAGS="$EXPLORE_EXTRA_FLAGS --mask-explore-dq $MASK_EXPLORE_DQ"
fi
T2_BACKFILL=${T2_BACKFILL:-0}
KEEP_TREE=${KEEP_TREE:-1}
KEEP_TREE_FLAG=""
if [ "$KEEP_TREE" = 1 ]; then KEEP_TREE_FLAG="--keep-tree"; fi
DRAIN_GAMES_FLAG=""
if [ "$DRAIN_GAMES" = 1 ]; then DRAIN_GAMES_FLAG="--drain-games"; fi
FROM_START_FLAG=""
if [ "$FROM_START" = 1 ]; then FROM_START_FLAG="--from-start"; fi
if [ -n "${HANDICAP:-}" ] && [ "$HANDICAP" != "random" ]; then
  HANDICAP_FLAG="--handicap $HANDICAP"
else
  HANDICAP_FLAG="--random-handicap"
fi
HANDICAP_RANGE_FLAG=""
if [ -n "${HANDICAP_RANGE:-}" ] && [ "$HANDICAP_RANGE" != "none" ]; then
  HANDICAP_RANGE_FLAG="--handicap-range $HANDICAP_RANGE"
fi
OPEN_EVEN_BID_FLAGS=""
if [ "$OPEN_EVEN_BID_FRAC" != 0 ] && [ "$OPEN_EVEN_BID_FRAC" != "0.0" ]; then
  OPEN_EVEN_BID_FLAGS="--open-even-bid-frac $OPEN_EVEN_BID_FRAC --open-even-bid-turns $OPEN_EVEN_BID_TURNS --open-even-bid-zero-frac $OPEN_EVEN_BID_ZERO_FRAC --open-even-bid-jitter-frac $OPEN_EVEN_BID_JITTER_FRAC --open-even-bid-max $OPEN_EVEN_BID_MAX --open-even-bid-tol $OPEN_EVEN_BID_TOL --open-even-bid-tries $OPEN_EVEN_BID_TRIES"
fi

export GEN_FLAGS="${GEN_FLAGS:---workers $WORKERS --games $GAMES --inflight $INFLIGHT --ramp-secs $RAMP_SECS $FROM_START_FLAG $HANDICAP_FLAG $HANDICAP_RANGE_FLAG $OPEN_EVEN_BID_FLAGS${TURN_CAP_FLAG:+ $TURN_CAP_FLAG}${MP_PROBS_FLAG:+ $MP_PROBS_FLAG}${RANDOM_MAP_FLAG:+ $RANDOM_MAP_FLAG}${WATER_FLAG:+ $WATER_FLAG}${STD_MAP_FLAG:+ $STD_MAP_FLAG} --lattice-sessions $LATTICE_SESSIONS --pw-c $PW_C --pw-alpha $PW_ALPHA --game-log --cuda-graph --energy-min-visits 0 --t1-min-visits $T1_MIN_VISITS --temp1 $TEMP1 --temp1-min-frac $TEMP1_MIN_FRAC $TEMP1_SCHED_FLAGS --dir1-frac $DIR1_FRAC $DIR1_EARLY_FLAG $EXPLORE_EXTRA_FLAGS $KEEP_TREE_FLAG $DRAIN_GAMES_FLAG --t2-cache-mb $T2_CACHE_MB --backup-p $BACKUP_P --t2-backfill $T2_BACKFILL}"
export OPEN_FLAGS="${OPEN_FLAGS:---even-open-tau 0.02 --even-open-tol 0.1 --random-handicap --cuda-graph --lattice-sessions $REFILL_SESSIONS${TURN_CAP_FLAG:+ $TURN_CAP_FLAG}${RANDOM_MAP_FLAG:+ $RANDOM_MAP_FLAG}${WATER_FLAG:+ $WATER_FLAG}${STD_MAP_FLAG:+ $STD_MAP_FLAG}}"

# Learner recipe (exact match to live board10 & gens0/opt.pt compat: NO --vhead-res, YES --freeze-bn + cosine)
OUTCOME_WEIGHT=${OUTCOME_WEIGHT:-0.2}
OUTCOME_DISCOUNT=${OUTCOME_DISCOUNT:-1}
T1_VISIT_N0=${T1_VISIT_N0:-16}
T1_INT_MIN_VISITS=${T1_INT_MIN_VISITS:-16}
ENERGY_WEIGHT=${ENERGY_WEIGHT:-0.2}
ENERGY_ARCH=${ENERGY_ARCH:-conv3x3_pool}
ENERGY_TARGET=${ENERGY_TARGET:-pairwise_ver}
ENERGY_TAU=${ENERGY_TAU:-0.05}
ENERGY_MIN_GROUP_VISITS=${ENERGY_MIN_GROUP_VISITS:-${EMIN:-$((N1 * 3 / 4))}}
ENERGY_CHUNK_KIDS=${ENERGY_CHUNK_KIDS:-4096}
ENERGY_STRAT_TOP=${ENERGY_STRAT_TOP:-32}
ENERGY_PAIR_REL=${ENERGY_PAIR_REL:-1}
ENERGY_BATCH=${ENERGY_BATCH:-128}
ENERGY_VAR_L2=${ENERGY_VAR_L2:-5e-3}
ENERGY_WITHIN_FATE_WEIGHT=${ENERGY_WITHIN_FATE_WEIGHT:-0.1}
ENERGY_WITHIN_FATE_DQ=${ENERGY_WITHIN_FATE_DQ:-0.015}
ENERGY_WF_MIN_VISITS=${ENERGY_WF_MIN_VISITS:-4}
ENERGY_DETACH=${ENERGY_DETACH:-1}
T2_STAGE_WEIGHTS=${T2_STAGE_WEIGHTS:-1.0,1.0,1.0}
T2_STAGE_TAU=${T2_STAGE_TAU:-0,0,0,0,0,0,0,0}
SWA_START=${SWA_START:-0.5}
OPT_WARM_SCHEDULE=${OPT_WARM_SCHEDULE:-cosine}
AMP=${AMP:-auto}
T1_INT8=${T1_INT8:-0}
export T1_SPLIT_WORLD=${T1_SPLIT_WORLD:-1}
T1_FP8=${T1_FP8:-0}
if [ "$T1_FP8" = 1 ]; then
  echo "ERROR: T1_FP8=1 is unsupported on ORT 1.26.0 TensorRT EP (no trt_fp8_enable/kSTRONGLY_TYPED; TRT falls back to FP16+reformat)" >&2
  exit 1
fi
if [ -z "${LEARN_FLAGS+x}" ]; then
  LEARN_FLAGS="--lview --lview-v2 --norm bn --gpool --gpool-se --kid-move-gather --t1-node"
  if [ "$T1_INT8" = 1 ]; then
    LEARN_FLAGS="$LEARN_FLAGS --t1-int8"
  fi
  if [ "$T1_SPLIT_WORLD" = 1 ]; then
    LEARN_FLAGS="$LEARN_FLAGS --t1-split-world"
  fi
  if [ "$OUTCOME_WEIGHT" != 0 ] && [ "$OUTCOME_WEIGHT" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --outcome-weight $OUTCOME_WEIGHT"
    if [ "$OUTCOME_DISCOUNT" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --outcome-discount"; fi
  fi
  if [ "$T1_VISIT_N0" != 0 ] && [ "$T1_VISIT_N0" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --t1-visit-n0 $T1_VISIT_N0"
  fi
  if [ "$T1_INT_MIN_VISITS" != 0 ]; then
    LEARN_FLAGS="$LEARN_FLAGS --t1-int-min-visits $T1_INT_MIN_VISITS"
  fi
  LEARN_FLAGS="$LEARN_FLAGS --energy-weight $ENERGY_WEIGHT --energy-arch $ENERGY_ARCH --energy-target $ENERGY_TARGET --energy-tau $ENERGY_TAU --energy-min-group-visits $ENERGY_MIN_GROUP_VISITS --energy-chunk-kids $ENERGY_CHUNK_KIDS --energy-batch $ENERGY_BATCH"
  if [ "$ENERGY_STRAT_TOP" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-strat-top $ENERGY_STRAT_TOP"; fi
  if [ "$ENERGY_PAIR_REL" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-pair-rel"; fi
  if [ "$ENERGY_VAR_L2" != 0 ] && [ "$ENERGY_VAR_L2" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --energy-var-l2 $ENERGY_VAR_L2"
  fi
  if [ "$ENERGY_WITHIN_FATE_WEIGHT" != 0 ] && [ "$ENERGY_WITHIN_FATE_WEIGHT" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --energy-within-fate-weight $ENERGY_WITHIN_FATE_WEIGHT --energy-within-fate-dq $ENERGY_WITHIN_FATE_DQ"
    if [ "$ENERGY_WF_MIN_VISITS" != 0 ]; then
      LEARN_FLAGS="$LEARN_FLAGS --energy-wf-min-visits $ENERGY_WF_MIN_VISITS"
    fi
  fi
  if [ "$ENERGY_DETACH" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-detach"; fi
  if [ "$ENERGY_MAX_GENS" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-max-gens $ENERGY_MAX_GENS"; fi
  LEARN_FLAGS="$LEARN_FLAGS --hash-holdout --holdout-energy-max 512 --skip-holdout-before"
  LEARN_FLAGS="$LEARN_FLAGS --t2-per-record-norm --t2-stage-weights $T2_STAGE_WEIGHTS"
  if [ -n "${T2_STAGE_TAU:-}" ] && [ "$T2_STAGE_TAU" != "0,0,0,0,0,0,0,0" ] && [ "$T2_STAGE_TAU" != "0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --t2-stage-tau $T2_STAGE_TAU"
  fi
  if [ "$SWA_START" != 0 ] && [ "$SWA_START" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --swa-start $SWA_START"
  fi
  LEARN_FLAGS="$LEARN_FLAGS --adam-no-decay-1d"
  if [ "$OPT_PERSIST" = 1 ] && [ -n "${OPT_WARM_SCHEDULE:-}" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --opt-warm-schedule $OPT_WARM_SCHEDULE"
  fi
  if [ -n "${FIXED_HOLDOUT_DIR:-}" ] && [ -d "$FIXED_HOLDOUT_DIR" ] \
     && [ -f "$FIXED_HOLDOUT_DIR/$SPELLS_WAVE_MARKER" ] \
     && [ -f "$FIXED_HOLDOUT_DIR/$SPELLS_RULES_MARKER" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --fixed-holdout-dir $FIXED_HOLDOUT_DIR"
  fi
  LEARN_FLAGS="$LEARN_FLAGS --no-steps-export-onnx --batch $T2_BATCH --value-loss mse --freeze-bn --amp $AMP"
fi
export LEARN_FLAGS

# 4-gen promoting champion eval-gate parameters (aligned with live board10)
export CHECK_EVERY=${CHECK_EVERY:-4}
export CHECK_PAIRS=${CHECK_PAIRS:-20}
export CHECK_GATE_MIN=${CHECK_GATE_MIN:-0.50}
export GATE_SYNC=${GATE_SYNC:-1}
export GATE_THREADS=${GATE_THREADS:-32}
export GATE_SESSIONS=${GATE_SESSIONS:-2}
export CHUNK_PAIRS=${CHUNK_PAIRS:-20}
export EVAL_BID_MAX=${EVAL_BID_MAX:-4}
export EVAL_BID_TOL=${EVAL_BID_TOL:-0.08}
export EVAL_SCREEN_N1=${EVAL_SCREEN_N1:-64}
export EVAL_SCREEN_TOL=${EVAL_SCREEN_TOL:-0.15}
export EVAL_SCREEN_TRIES=${EVAL_SCREEN_TRIES:-6}

# Engine/ORT/TRT runtime environment (exact parity with live board10)
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.50}
export STEPS_FATE_DISPROVE=${STEPS_FATE_DISPROVE:-1}
export STEPS_LEGAL=${STEPS_LEGAL:-1}
export STEPS_EXACT_MEMO=${STEPS_EXACT_MEMO:-1}
export STEPS_INC=${STEPS_INC:-1}
export STEPS_DP_REALIZE=${STEPS_DP_REALIZE:-1}
export STEPS_PLAN_VERIFY_SHALLOW=${STEPS_PLAN_VERIFY_SHALLOW:-0}
export STEPS_PLAN_VERIFY_BUDGET=${STEPS_PLAN_VERIFY_BUDGET:-1000}
export STEPS_PLAN_VERIFY_DEEP=${STEPS_PLAN_VERIFY_DEEP:-1}
export LATTICE_STATIC_TRT=${LATTICE_STATIC_TRT:-1}
export LATTICE_TRT_CTX_MEM_SHARE=${LATTICE_TRT_CTX_MEM_SHARE:-0}
export LATTICE_TRT_BUILD_THREADS=${LATTICE_TRT_BUILD_THREADS:-4}
export LATTICE_CG1="${LATTICE_CG1:-64,128,256}"
export LATTICE_CG1_BOARD="${LATTICE_CG1_BOARD:-32,64,128}"
export LATTICE_CG1_WORLD="${LATTICE_CG1_WORLD:-64,128,256}"
export LATTICE_CG2="${LATTICE_CG2:-32:2048,64:4096,128:8192,192:8192,256:16384}"
export LATTICE_CG2E="${LATTICE_CG2E:-64}"
export LATTICE_PIPE_MIN=${LATTICE_PIPE_MIN:-128}
export LATTICE_PIPE_CAP_US=${LATTICE_PIPE_CAP_US:-10000}
export LATTICE_T2_IDLE_US=${LATTICE_T2_IDLE_US:-6000}
export LATTICE_T2_IDLE_MIN=${LATTICE_T2_IDLE_MIN:-96}
export LATTICE_T1_GATHER_US=${LATTICE_T1_GATHER_US:-10000}
export LATTICE_T1_VAL_CACHE=${LATTICE_T1_VAL_CACHE:-1}
export LATTICE_T1_EPOCH_US=${LATTICE_T1_EPOCH_US:-80000}
export LATTICE_T1_TRUNKS=${LATTICE_T1_TRUNKS:-1}
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export LATTICE_FOLLOW_SPAWN_MRV=${LATTICE_FOLLOW_SPAWN_MRV:-1}
export LATTICE_SPAWN_INHERIT=${LATTICE_SPAWN_INHERIT:-1}
export LATTICE_SINK_TRUNKS=${LATTICE_SINK_TRUNKS:-root}
export LATTICE_CUDA_SYNC=${LATTICE_CUDA_SYNC:-yield}
export LATTICE_EVICT=${LATTICE_EVICT:-3}
export T1_DROP_INTERIOR=${T1_DROP_INTERIOR:-2}
export T1_DROP_INTERIOR_SAFE=${T1_DROP_INTERIOR_SAFE:-0}
export T1_K4_PROG_OPEN=${T1_K4_PROG_OPEN:-4}
export T1_K4_PROG_STEP=${T1_K4_PROG_STEP:-2}
export LATTICE_T1_ALL=${LATTICE_T1_ALL:-1}
export LATTICE_T1_MIN=${LATTICE_T1_MIN:-100000}
export LATTICE_T1_WAIT_US=${LATTICE_T1_WAIT_US:-150000}
export LATTICE_T1_HOLD_IDLE=${LATTICE_T1_HOLD_IDLE:-1}
export LATGEN_MEM=${LATGEN_MEM:-0}
export MIMALLOC_PURGE_DELAY=${MIMALLOC_PURGE_DELAY:-10}
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-16}"
export CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-2147483648}

_reject_board10_path() {
  local label=$1 p=$2 rp
  [ -n "$p" ] || return 0
  rp=$(realpath -m -- "$p" 2>/dev/null || echo "$p")
  case "$rp" in
    /home/matir/playground/data/models/minions/board10|/home/matir/playground/data/models/minions/board10/*)
      echo "ERROR: $label ($p -> $rp) must not target live data/models/minions/board10" >&2
      exit 1
      ;;
  esac
}
_reject_board10_path D "$D"
_reject_board10_path TMPDIR "$TMPDIR"
_reject_board10_path OPENINGS_FILE "$OPENINGS_FILE"
_reject_board10_path CARRYOVER_FILE "$CARRYOVER_FILE"

mkdir -p "$D/data" "$D/nets" "$D/explorer" "$TMPDIR"

# Single-instance guard so two board10_spells cycles can never collide on GPU or state files
exec 9>"$D/cycle.lock"
if ! flock -n 9; then
  echo "=== board10_spells/cycle.sh already running (lock $D/cycle.lock held); exiting ($(date '+%m-%d %T'))" >&2
  exit 0
fi
trap 'rm -f "$D/training.busy" "$D/gate.busy" "$D/evals.lock"' EXIT
rm -f "$D/gate.lock" "$D/evals.lock" "$D/training.busy" "$D/gate.busy"

run_oom() {
  if [ "${OOM_ADJ:-300}" != 0 ] && command -v choom > /dev/null 2>&1; then
    choom -n "+${OOM_ADJ#\+}" -- "$@"
  else
    "$@"
  fi
}

if [ ! -x "$BIN" ]; then
  echo "ERROR: missing executable binary: $BIN (stage spell-era minions-engine binary to $BIN)" >&2
  exit 1
fi

is_spells_net() {  # returns 0 iff net dir $1 matches the required Spell-Era schema for SPELLS_WAVE
  local d=$1 wave=${2:-$SPELLS_WAVE}
  python3 - "$d" "$wave" <<'EOF'
import json, os, sys

d, wave = sys.argv[1], int(sys.argv[2])
files = [os.path.join(d, fn) for fn in ("meta.json", "lattice.json") if os.path.isfile(os.path.join(d, fn))]
if not files:
    print(f"ERROR: {d} missing meta.json and lattice.json", file=sys.stderr)
    sys.exit(1)

require_full46 = wave >= 3
for fp in files:
    try:
        with open(fp) as f:
            j = json.load(f)
    except Exception as e:
        print(f"ERROR: failed to parse {fp}: {e}", file=sys.stderr)
        sys.exit(1)
    arb = bool(j.get("arb_roster", False))
    sp = bool(j.get("spells_enabled", False))
    ns = j.get("n_global_scalars")
    ls = j.get("lv_slots")
    du = j.get("d_unit")
    dur = j.get("dur_feat_dim")
    fl = j.get("flags_dim")
    if not (arb and sp and ns == 50):
        print(
            f"ERROR: {d} ({os.path.basename(fp)}) is not a Spell-Era checkpoint "
            f"(got arb_roster={arb}, spells_enabled={sp}, n_global_scalars={ns}, lv_slots={ls}, d_unit={du})",
            file=sys.stderr,
        )
        sys.exit(1)
    if require_full46:
        ok = (ls == 104 and du == 20 and dur == 21 and fl == 8)
        if not ok:
            print(
                f"ERROR: {d} ({os.path.basename(fp)}) does not match Full-46 schema required for SPELLS_WAVE={wave}: "
                f"expected s50/k104/d20/dur21/flags8, got s{ns}/k{ls}/d{du}/dur{dur}/flags{fl}",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        ok = (ls in (98, 104) and du in (16, 20) and dur in (10, 21) and fl in (6, 8))
        if not ok:
            print(
                f"ERROR: {d} ({os.path.basename(fp)}) has incompatible Spell-Era schema for SPELLS_WAVE={wave}: "
                f"got s{ns}/k{ls}/d{du}/dur{dur}/flags{fl}",
                file=sys.stderr,
            )
            sys.exit(1)
sys.exit(0)
EOF
}

if [ ! -f "$D/nets/gens0/meta.json" ]; then
  echo "ERROR: missing seed net: $D/nets/gens0/meta.json" >&2
  echo "Warm-start Full-46 gens0 from a frozen board10 s36/k73 champion first:" >&2
  echo "  CUDA_VISIBLE_DEVICES=\"\" $PY python/upgrade_to_spells.py --src data/models/minions/board10/nets/gen<CHAMP> --dst $D/nets/gens0 --full46 --verify" >&2
  exit 1
fi
if ! is_spells_net "$D/nets/gens0" "$SPELLS_WAVE"; then
  echo "Upgrade gens0 with: CUDA_VISIBLE_DEVICES=\"\" $PY python/upgrade_to_spells.py --src data/models/minions/board10/nets/gen<CHAMP> --dst $D/nets/gens0 --full46 --verify" >&2
  exit 1
fi

champ() { cat "$D/champion" 2>/dev/null || echo 0; }
base() {
  if [ "${CHAIN:-1}" = 1 ] && [ -f "$D/chain" ]; then
    cat "$D/chain"
  else
    champ
  fi
}

[ -f "$D/champion" ] || echo 0 > "$D/champion"
if [ "${CHAIN:-1}" = 1 ] && [ ! -f "$D/chain" ]; then
  champ > "$D/chain"
fi

if [ -z "${START:-}" ]; then
  START=1
  for g in $(ls "$D/data" 2>/dev/null | sed -n 's/^gens\([0-9]*\)$/\1/p' | sort -n); do
    [ -f "$D/data/gens$g/DONE" ] && START=$((g + 1))
  done
  b_init=$(base)
  if [[ "$b_init" =~ ^[0-9]+$ ]] && [ -f "$D/nets/gens$b_init/meta.json" ] && [ $((b_init + 1)) -gt "$START" ]; then
    START=$((b_init + 1))
  fi
fi
gen=$START
POOL="$OPENINGS_FILE"

pool_size() {
  [ -f "$POOL" ] || { echo 0; return; }
  python3 -c '
import os, struct, sys
p = sys.argv[1]
sz = os.path.getsize(p)
if sz < 8:
    print(0)
    sys.exit(0)
with open(p, "rb") as f:
    h = f.read(12)
rec = struct.unpack("<I", h[4:8])[0]
if h[:4] != b"MOPN":
    print(0)
elif rec == 0 and sz >= 12:
    print(struct.unpack("<I", h[8:12])[0])
else:
    print((sz - 8) // rec if rec > 0 else 0)
' "$POOL"
}

# Curriculum ($D/curriculum holds "<opening depth median> <turns-left median> <gen of last step>")
CURR=$D/curriculum
[ -f "$CURR" ] || echo "${OPEN_MEDIAN:-4} ${LEFT_MEDIAN:-6} 0" > "$CURR"
curr_flags() {
  local o l s
  read -r o l s < "$CURR"
  if [ "${FULL_GAMES:-1}" = 1 ]; then
    echo "--open-turns-median $o --open-turns-spread ${OPEN_SPREAD:-3} --open-turns-zero-frac ${OPEN_ZERO:-0.20} --open-money-jitter ${OPEN_MONEY:-1}"
    return
  fi
  echo "--open-turns-median $o --open-turns-spread ${OPEN_SPREAD:-3} --turns-left-median $l"
}
curr_desc() {
  local o l s
  read -r o l s < "$CURR"
  if [ "${FULL_GAMES:-1}" = 1 ]; then
    echo "opening depth median $o, real ${TURN_CAP}-turn games"
  else
    echo "opening depth median $o, turns left median $l"
  fi
}
curr_step() {  # curr_step <g>: after gens<g> trained
  local g=$1 o l s ex
  [ -f "$D/nets/gens$g.train.log" ] || return 0
  read -r o l s < "$CURR"
  ex=$( (grep '^holdout after:' "$D/nets/gens$g.train.log" || true) | tail -1 | sed 's/^holdout after: //' | python3 -c "import sys,json; h=json.load(sys.stdin); print(h.get('t1_excess', h.get('t1_bce_excess', 1)))" 2>/dev/null || true )
  [ -z "$ex" ] && return 0
  if [ $((g - s)) -ge "${CURR_EVERY:-2}" ] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$ex" "${CURR_MAX_EXCESS:-0.01}" \
     && { [ "$o" -gt "${OPEN_MIN:-4}" ] || { [ "${FULL_GAMES:-1}" != 1 ] && [ "$l" -lt "${LEFT_MAX:-18}" ]; }; }; then
    [ "$o" -gt "${OPEN_MIN:-4}" ] && o=$((o - 1))
    [ "${FULL_GAMES:-1}" != 1 ] && [ "$l" -lt "${LEFT_MAX:-18}" ] && l=$((l + 1))
    echo "$o $l $g" > "$CURR"
    echo "  curriculum: t1_excess $ex -> $(curr_desc) (from gens$((g + 1)))"
  else
    echo "  curriculum: t1_excess $ex, holding $(curr_desc) (last step at gens$s)"
  fi
  if [ ! -f "$CURR.done" ] && [ "$o" -le "${OPEN_MIN:-4}" ] && { [ "${FULL_GAMES:-1}" = 1 ] || [ "$l" -ge "${LEFT_MAX:-18}" ]; }; then
    echo $((g + 1)) > "$CURR.done"
    echo "  curriculum: final medians from gens$((g + 1))"
  fi
  return 0
}

VP=""
if [ "$VPRIOR" != 0 ]; then VP="vprior=$VPRIOR:"; fi
VP="${PW_SPEC}${VP}"
check_gen() {
  # Isolate low-concurrency eval_match from latgen GPU micro-batching gather windows so
  # eval_match retains its fast standalone defaults (T1_GATHER_US=0, T2_IDLE_US=1000, IDLE_MIN=32).
  env -u LATTICE_PIPE_MIN -u LATTICE_PIPE_CAP_US -u LATTICE_T2_IDLE_US -u LATTICE_T2_IDLE_MIN \
    -u LATTICE_T1_GATHER_US -u LATTICE_T1_EPOCH_US \
    D="$D" S="$S" S7="$S7" BIN="$BIN" VP="$VP" SPELLS_WAVE="$SPELLS_WAVE" SPELLS_RULES_TAG="$SPELLS_RULES_TAG" SPELLS_DET_K="$SPELLS_DET_K" \
    SPELLS_C_CH1="$SPELLS_C_CH1" SPELLS_ALPHA_CH1="$SPELLS_ALPHA_CH1" SPELLS_C_CH="$SPELLS_C_CH" SPELLS_ALPHA_CH="$SPELLS_ALPHA_CH" SPELLS_CHANCE_MERGE="$SPELLS_CHANCE_MERGE" \
    OOM_ADJ="$OOM_ADJ" TMPDIR="$TMPDIR" bash "$S/eval_match.sh" "$1"
}

refill() {  # refill <net_num> <cap>
  local t
  t=$(date +%s)
  # shellcheck disable=SC2086
  run_oom "$BIN" lattice-gen --out "$D/data/refill" --onnx "$D/nets/gens$1" --start-turn-mean "$START_MEAN" --seed "$RANDOM" \
    --pool "$POOL" --refill-to "$2" \
    --arb-roster --roster-mix "$ROSTER_MIX" --necro-mix "$NECRO_MIX" --adv-necro-sel \
    --spells-wave "$SPELLS_WAVE" $OPEN_FLAGS $(curr_flags) > "$D/data/refill.log" 2>&1 \
    || { echo "  pool refill failed"; tail -3 "$D/data/refill.log"; }
  rm -rf "$D/data/refill"
  echo "  pool refilled to $(pool_size) (cap $2) in $(($(date +%s) - t))s with gens$1"
}

train_gen() {  # train_gen <g>: train gens<g> from gens<base> on last WINDOW compatible spell gens
  local g=$1 data="" w try prev="$D/nets/gens$(base)"
  local wave_marker="$SPELLS_WAVE_MARKER"
  local rules_marker="$SPELLS_RULES_MARKER"
  for w in $(seq $((g - WINDOW + 1)) "$g"); do
    [ "$w" -lt "${DATA_MIN_GEN:-1}" ] && continue
    [ -f "$D/data/gens$w/DONE" ] || continue
    [ -f "$D/data/gens$w/$wave_marker" ] || continue
    [ -f "$D/data/gens$w/$rules_marker" ] || continue
    data="$data $D/data/gens$w"
  done
  local have
  have=$(echo "$data" | wc -w)
  if [ "$have" -lt "${MIN_WINDOW:-2}" ]; then
    echo "=== gens$g: $have of ${MIN_WINDOW} generations of $rules_marker data: no training, copying gens$(base) ($(date +%T))"
    if [ "$prev" != "$D/nets/gens$g" ]; then
      rm -rf "$D/nets/gens$g"
      mkdir -p "$D/nets/gens$g"
      # Copy checkpoint weights/ONNX/metadata without duplicating large rebuildable *.trt_cache dirs
      for item in "$prev"/*; do
        [ -e "$item" ] || continue
        case "$(basename "$item")" in
          *.trt_cache) continue ;;
        esac
        cp -r "$item" "$D/nets/gens$g/"
      done
      touch "$D/nets/gens$g/COPY"
    else
      echo "  note: prev == $D/nets/gens$g; keeping existing seed net intact"
    fi
    return 0
  fi
  echo "=== gens$g: train on$data ($(date +%T))"
  touch "$D/training.busy"
  local ok=0
  local opt_args=()
  if [ "${OPT_PERSIST:-1}" = 1 ] && [ -f "$prev/opt.pt" ]; then
    opt_args=(--opt-init "$prev/opt.pt")
  fi
  for try in 1 2; do
    rm -rf "$D/nets/gens$g.tmp"
    # shellcheck disable=SC2086
    if run_oom "$PY" python/minions_lattice_learner.py --data $data \
      --arb-roster --spells-enabled \
      --t0 "$prev/t0.pt" --t1 "$prev/net.pt" --t1-arch "$T1_ARCH" --init "$prev/t2.pt" --arch "$T2_ARCH" \
      "${opt_args[@]}" --out "$D/nets/gens$g.tmp" --epochs "$EPOCHS" --lr "$LR" --seed "$g" \
      --t1-batch "${T1_BATCH:-256}" $LEARN_FLAGS > "$D/nets/gens$g.train.log" 2>&1; then
      ok=1
      break
    fi
    echo "train failed (try $try)"; tail -5 "$D/nets/gens$g.train.log"
    [ "$try" = 2 ] && break
    cp -f "$D/nets/gens$g.train.log" "$D/nets/gens$g.train.try$try.log" 2>/dev/null || true
    sleep 30
  done
  rm -f "$D/training.busy"
  [ "$ok" = 1 ] || return 1
  if ! is_spells_net "$D/nets/gens$g.tmp" "$SPELLS_WAVE"; then
    echo "ERROR: trained output $D/nets/gens$g.tmp failed Spell-Era schema check" >&2
    return 1
  fi
  rm -rf "$D/nets/gens$g"
  mv "$D/nets/gens$g.tmp" "$D/nets/gens$g"
  [ "${CHAIN:-1}" = 1 ] && echo "$g" > "$D/chain"
  (grep -E '^(t2:|holdout|fixed_holdout|grad_norm:|\[opt-init\])' "$D/nets/gens$g.train.log" || true) | sed 's/^/  /'
  return 0
}

prune_trt_caches() {
  local cur=$1 keep=${KEEP_TRT_CACHES:-4}
  local c_champ c_chain c_eval old
  c_champ=$(champ)
  c_chain=$(cat "$D/chain" 2>/dev/null || true)
  c_eval=$(cat "$D/evals.lock" 2>/dev/null || true)
  for old in $(ls "$D/nets" 2>/dev/null | sed -n 's/^gens\([0-9]*\)$/\1/p' | sort -n); do
    [ "$old" -le $((cur - keep)) ] || continue
    [ "$old" = "$c_champ" ] && continue
    [ -n "$c_chain" ] && [ "$old" = "$c_chain" ] && continue
    [ -n "$c_eval" ] && [ "$old" = "$c_eval" ] && continue
    rm -rf "$D/nets/gens$old/"*.trt_cache
  done
}

echo "=== board10_spells cycle start: start=gens$gen wave=$SPELLS_WAVE rules=$SPELLS_RULES_TAG det_k=$SPELLS_DET_K N1=$N1 eval_n1=$EVAL_N1 target_t1=$TARGET_T1 turn_cap=$TURN_CAP window=$WINDOW min_window=$MIN_WINDOW lr=$LR epochs=$EPOCHS carryover=$CARRYOVER from_start=$FROM_START rmap=$RANDOM_MAP_FRAC water=$WATER_FRAC necro_mix=$NECRO_MIX check_every=$CHECK_EVERY check_pairs=$CHECK_PAIRS oom_adj=$OOM_ADJ ($(date '+%m-%d %T'))"
echo "===   GEN_FLAGS=$GEN_FLAGS"
echo "===   OPEN_FLAGS=$OPEN_FLAGS"
echo "===   SEARCH_FLAGS=$SEARCH_FLAGS"
echo "===   PW_SPEC=$PW_SPEC"
echo "===   LEARN_FLAGS=$LEARN_FLAGS"
echo "===   T2_RECORDS=$T2_RECORDS"

while [ ! -f "$D/STOP" ]; do
  sp=$(base)
  [ "${SP_CHAMP:-0}" = 1 ] && sp=$(champ)
  if [ ! -f "$D/nets/gens$sp/meta.json" ]; then
    echo "ERROR: missing $D/nets/gens$sp/meta.json" >&2
    exit 1
  fi
  if ! is_spells_net "$D/nets/gens$sp" "$SPELLS_WAVE"; then
    exit 1
  fi
  echo "=== gens$gen: generate with gens$sp (champion gens$(champ), spells_wave=$SPELLS_WAVE, rules=$SPELLS_RULES_TAG) ($(date +%T))"
  POOL_ARGS=()
  if [ "${FROM_START:-1}" != 1 ]; then
    if [ ! -f "$POOL" ] || [ "$(cat "$POOL.curr" 2>/dev/null || true)" != "$(curr_flags)" ]; then
      rm -f "$POOL"
      refill "$sp" "${POOL_MIN:-6144}"
      curr_flags > "$POOL.curr"
    fi
    POOL_ARGS=(--pool "$POOL")
  fi
  CO_FILE="$CARRYOVER_FILE"
  CO_NEXT="$D/data/gens$gen/carryover.next"
  CARRYOVER_ARGS=()
  if [ "${CARRYOVER:-1}" = 1 ]; then
    # Crash recovery: finalize prior gen carryover only if same SPELLS_WAVE and SPELLS_RULES_TAG
    if [ "$gen" -gt 1 ] \
       && [ -f "$D/data/gens$((gen - 1))/DONE" ] \
       && [ -f "$D/data/gens$((gen - 1))/$SPELLS_WAVE_MARKER" ] \
       && [ -f "$D/data/gens$((gen - 1))/$SPELLS_RULES_MARKER" ] \
       && [ -f "$D/data/gens$((gen - 1))/carryover.next" ]; then
      mv -f "$D/data/gens$((gen - 1))/carryover.next" "$CO_FILE"
    fi
    CARRYOVER_ARGS=(--carryover-in "$CO_FILE" --carryover-out "$CO_NEXT")
  fi
  for try in 1 2; do
    rm -rf "$D/data/gens$gen"
    # shellcheck disable=SC2086
    run_oom "$BIN" lattice-gen --out "$D/data/gens$gen" --onnx "$D/nets/gens$sp" --secs "${GEN_SECS:-0}" --start-turn-mean "$START_MEAN" \
      --seed $((20000 + gen)) "${POOL_ARGS[@]}" "${CARRYOVER_ARGS[@]}" \
      --n1 "${N1:-800}" --n2 "${N2:-20}" $T2_RECORDS --lview --value-prior-tau "$VPRIOR" \
      --arb-roster --roster-mix "$ROSTER_MIX" --necro-mix "$NECRO_MIX" \
      --adv-necro-sel --necro-pick-start-prob "$NECRO_PICK_START_PROB" \
      --spells-wave "$SPELLS_WAVE" --spells-det-k "${SPELLS_SP_DET_K:-4}" $GEN_FLAGS $(curr_flags) $SEARCH_FLAGS > "$D/data/gens$gen.log" 2>&1
    st=$?
    ls "$D/data/gens$gen/t2/chunk_"*.bin > /dev/null 2>&1 && [ "$st" = 0 ] && break
    echo "generation failed (status $st, try $try)"; tail -5 "$D/data/gens$gen.log"
    [ "$try" = 2 ] && exit 1
    cp -f "$D/data/gens$gen.log" "$D/data/gens$gen.try$try.log" 2>/dev/null || true
    sleep 60
  done
  touch "$D/data/gens$gen/LVIEW_V2" "$D/data/gens$gen/ARB24" "$D/data/gens$gen/$SPELLS_WAVE_MARKER" "$D/data/gens$gen/$SPELLS_RULES_MARKER" "$D/data/gens$gen/DONE"
  if [ "${CARRYOVER:-1}" = 1 ] && [ -f "$CO_NEXT" ]; then
    mv -f "$CO_NEXT" "$CO_FILE"
  fi
  (grep -E '^  [0-9]+s:' "$D/data/gens$gen.log" || true) | tail -1
  grep -E '^  carryover(:| saved:)' "$D/data/gens$gen.log" || true
  (grep -E '^  tier-2 phase [0-9]+s:' "$D/data/gens$gen.log" || true) | tail -1
  echo "  data: $(du -sh "$D/data/gens$gen" | cut -f1)"
  if [ "${FROM_START:-1}" != 1 ]; then
    games=$( (grep -E '^  [0-9]+s: games' "$D/data/gens$gen.log" || true) | tail -1 | sed 's/.*games \([0-9]*\).*/\1/' )
    cap=$((${POOL_GENS:-20} * ${games:-0}))
    [ "$cap" -lt "${POOL_MIN:-6144}" ] && cap=${POOL_MIN:-6144}
    left=$(pool_size)
    echo "  pool: $left left of cap $cap"
    if [ "$left" -lt $((cap / 2)) ]; then
      refill "$sp" "$cap"
      curr_flags > "$POOL.curr"
    fi
  fi
  train_gen "$gen" || exit 1
  if [ ! -f "$D/nets/gens$gen/COPY" ]; then
    curr_step "$gen"
    if [ "${CHECK_EVERY:-4}" -gt 0 ] && [ $((gen % CHECK_EVERY)) = 0 ]; then
      if [ "${GATE_SYNC:-1}" = 1 ]; then
        if [ ! -f "$D/evals.lock" ]; then
          touch "$D/gate.busy"
          echo "$gen" > "$D/evals.lock"
          echo "  evals: gens$gen eval synchronous ($(date +%T))"
          check_gen "$gen" || echo "  evals: gens$gen eval exited non-zero"
          rm -f "$D/evals.lock" "$D/gate.busy"
        else
          echo "  evals: gens$gen eval skipped (gens$(cat "$D/evals.lock") still evaluating)"
        fi
      elif [ ! -f "$D/evals.lock" ]; then
        echo "$gen" > "$D/evals.lock"
        ( check_gen "$gen"; rm -f "$D/evals.lock" ) 9>&- >> "$D/cycle.log" 2>&1 &
        echo "  evals: gens$gen eval in the background ($(date +%T))"
      else
        echo "  evals: gens$gen eval skipped (gens$(cat "$D/evals.lock") still evaluating)"
      fi
    fi
  fi
  for old in $(ls "$D/data" 2>/dev/null | sed -n 's/^gens\([0-9]*\)$/\1/p' | sort -n); do
    if [ "$old" -le $((gen - KEEP_DATA)) ]; then
      rm -rf "$D/data/gens$old"
    elif [ "${ENERGY_MAX_GENS:-4}" -gt 0 ] && [ "$old" -le $((gen - ENERGY_MAX_GENS)) ] && [ -d "$D/data/gens$old/t1e" ]; then
      rm -rf "$D/data/gens$old/t1e"
    fi
  done
  prune_trt_caches "$gen"
  gen=$((gen + 1))
done
echo "=== stopped ($(date '+%m-%d %T'))"
