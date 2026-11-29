#!/bin/bash
# Launch the board10 cycle (upgraded 2026-11-28 to V2 + Section 5 + adaptive rooted T2 + 4-gen evals + 12-gen gates).
# Preserves all 109 gens of pos:128x10 + 32x4 training via lossless gen109 -> gen110 V2 seed (prepare_v2_resume.py --t1-node).
# Key fixes over Nov 14 recipe:
# - N1 200 -> 800+: at N1=200 with PW_C=16, ceil(16*sqrt(200))=227 > 200 -> 0.0% child revisits (pure 1-ply search,
#   flat energy_excess=7e-6, plateau gens 86..104). Stepping up to N1>=800 + dc=4 unlocks real ply-2/3 lookahead &
#   pairwise_ver energy training.
# - Adaptive rooted T2 (--rooted-min 16 --rooted-n 0 --rooted-budget 24000) instead of fixed 512 descents (was 860s = 74% of gen).
# - Fast AMP + memmap ESet + --energy-detach + --freeze-bn + --hash-holdout + CDF=0/CDF2=0 (~5x faster training: ~45s vs 261s).
# - 4-gen promoting gate matches (CHECK_EVERY=4, 32g vs champion, promotes at >= 0.50; separate 12-gen gate disabled: GATE_EVERY=0).
cd /home/matir/playground
D=data/models/minions/board10
if ps -eo args | grep -q "^bash $D/cycle.sh"; then
  echo "=== start_cycle: a cycle is already running; not starting another ($(date '+%m-%d %T'))" >> "$D/cycle.log"
  exit 0
fi
source scripts/ort-env.sh > /dev/null
export MINIONS_N=10 PW_C=${PW_C:-16} PW_ALPHA=${PW_ALPHA:-0.5}
export GEN_SECS=${GEN_SECS:-0} N1=${N1:-800} LR=${LR:-3e-4} EPOCHS=${EPOCHS:-0.5} WINDOW=${WINDOW:-8} MIN_WINDOW=${MIN_WINDOW:-2} SP_CHAMP=${SP_CHAMP:-0} RESET_MIN=${RESET_MIN:-0}
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.50}
if [ -n "${DATA_MIN_GEN:-}" ]; then export DATA_MIN_GEN; fi
export T1_ARCH=${T1_ARCH:-pos:128x10} T2_ARCH=${T2_ARCH:-32x4}
export T1_BATCH=${T1_BATCH:-512} T2_BATCH=${T2_BATCH:-512}

# V2 + Section 5 training upgrades (all env-overridable):
# - lview_v2 + gpool + --t1-node (0.00e+00 lossless step-0 preservation from gen109)
# - --outcome-weight 0.2 --outcome-discount (exact steps.rs DEPTH_LAMBDA=0.5, MAX_TURNS=30)
# - conv3x3_pool + pairwise_ver on fully searched roots (emin = 0.75 * N1) + --energy-detach + --energy-max-gens 4
# - --amp auto, --freeze-bn, --hash-holdout, --holdout-energy-max 512, CDF=0/CDF2=0
LVIEW_V2=${LVIEW_V2:-1}
GPOOL=${GPOOL:-1}
T1_TRUNK=${T1_TRUNK:-0}
OUTCOME_WEIGHT=${OUTCOME_WEIGHT:-0.2}
OUTCOME_DISCOUNT=${OUTCOME_DISCOUNT:-1}
ENERGY_WEIGHT=${ENERGY_WEIGHT:-0.2}
ENERGY_ARCH=${ENERGY_ARCH:-conv3x3_pool}
ENERGY_TARGET=${ENERGY_TARGET:-pairwise_ver}
ENERGY_TAU=${ENERGY_TAU:-0.05}
ENERGY_MIN_GROUP_VISITS=${ENERGY_MIN_GROUP_VISITS:-${EMIN:-$((N1 * 3 / 4))}}
ENERGY_DETACH=${ENERGY_DETACH:-1}
ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-4}
ENERGY_CHUNK_KIDS=${ENERGY_CHUNK_KIDS:-1024}
ENERGY_STRAT_TOP=${ENERGY_STRAT_TOP:-32}
ENERGY_PAIR_REL=${ENERGY_PAIR_REL:-1}
ENERGY_BATCH=${ENERGY_BATCH:-128}
AMP=${AMP:-auto}
CDF=${CDF:-0}
CDF2=${CDF2:-0}
HASH_HOLDOUT=${HASH_HOLDOUT:-1}
HOLDOUT_ENERGY_MAX=${HOLDOUT_ENERGY_MAX:-512}
if [ -z "${LEARN_FLAGS+x}" ]; then
  LEARN_FLAGS="--lview"
  if [ "$LVIEW_V2" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --lview-v2"; fi
  if [ "$GPOOL" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --gpool"; fi
  if [ "$T1_TRUNK" = 1 ]; then
    LEARN_FLAGS="$LEARN_FLAGS --t1-trunk"
  else
    LEARN_FLAGS="$LEARN_FLAGS --t1-node"
  fi
  if [ "$OUTCOME_WEIGHT" != 0 ] && [ "$OUTCOME_WEIGHT" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --outcome-weight $OUTCOME_WEIGHT"
    if [ "$OUTCOME_DISCOUNT" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --outcome-discount"; fi
  fi
  LEARN_FLAGS="$LEARN_FLAGS --energy-weight $ENERGY_WEIGHT --energy-arch $ENERGY_ARCH --energy-target $ENERGY_TARGET --energy-tau $ENERGY_TAU --energy-min-group-visits $ENERGY_MIN_GROUP_VISITS --energy-chunk-kids $ENERGY_CHUNK_KIDS --energy-batch $ENERGY_BATCH"
  if [ "$ENERGY_STRAT_TOP" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-strat-top $ENERGY_STRAT_TOP"; fi
  if [ "$ENERGY_PAIR_REL" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-pair-rel"; fi
  if [ "$ENERGY_DETACH" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-detach"; fi
  if [ "$ENERGY_MAX_GENS" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-max-gens $ENERGY_MAX_GENS"; fi
  if [ "$CDF" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --cdf"; fi
  if [ "$CDF2" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --cdf2"; fi
  if [ "$HASH_HOLDOUT" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --hash-holdout"; fi
  if [ "$HOLDOUT_ENERGY_MAX" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --holdout-energy-max $HOLDOUT_ENERGY_MAX"; fi
  LEARN_FLAGS="$LEARN_FLAGS --batch $T2_BATCH --value-loss mse --freeze-bn --amp $AMP"
fi
export LEARN_FLAGS

# Adaptive rooted tier-2 phase: per-kid descent floor (--rooted-min) eliminates waste on narrow nodes
# and starvation on wide 10x10 nodes (~39.4 kids/node -> min 16 = ~630 descents/node).
# Strictly RTASKS=8 RINFLIGHT=16 on 10x10 (5b99471 bench: 8x16 min16 = 47.8/s & 12.6 GiB RSS vs 16x8 = 15.3/s & 19.1 GiB).
TARGET_T1=${TARGET_T1:-6000}
ROOTED_PER_T1=${ROOTED_PER_T1:-2}
ROOTED_MIN=${ROOTED_MIN:-16}
ROOTED_N=${ROOTED_N:-0}
ROOTED_BUDGET=${ROOTED_BUDGET:-24000}
ROOTED_TASKS=${ROOTED_TASKS:-${RTASKS:-8}}
ROOTED_INFLIGHT=${ROOTED_INFLIGHT:-${RINFLIGHT:-16}}
export T2_RECORDS="${T2_RECORDS:---target-t1 $TARGET_T1 --rooted-frac 1.0 --rooted-per-t1 $ROOTED_PER_T1 --rooted-secs 0 --rooted-min $ROOTED_MIN --rooted-n $ROOTED_N --rooted-budget $ROOTED_BUDGET --rooted-tasks $ROOTED_TASKS --rooted-inflight $ROOTED_INFLIGHT}"

# Calibrated board10 opening distribution (user 2026-11-13/14: real 30-turn games, depth median 6, 10% depth-0, money jitter +-4).
export START_MEAN=0
export FULL_GAMES=${FULL_GAMES:-1} OPEN_MIN=${OPEN_MIN:-6} OPEN_ZERO=${OPEN_ZERO:-0.1} OPEN_MONEY=${OPEN_MONEY:-4}
REFILL_SESSIONS=${REFILL_SESSIONS:-2}
export POOL_GENS=${POOL_GENS:-20} POOL_MIN=${POOL_MIN:-6144}
export OPEN_FLAGS="${OPEN_FLAGS:---even-open-tau 0.02 --even-open-tol 0.1 --random-handicap --cuda-graph --lattice-sessions $REFILL_SESSIONS}"

# Search recipe (qprp2 + validated Section 5 upgrades).
# Note: use '+' (not ',') inside t1x=... because steps-match splits --b on commas.
if [ "${SEARCH:-qprp2}" = qprp2 ]; then
  SEARCH_FLAGS="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
  SEARCH_SPEC="quickp:"
  SEARCH_T1X="+rp=0.25+rl=2+take=1"
else
  SEARCH_FLAGS="--t2-take"
  SEARCH_SPEC=""
  SEARCH_T1X="+take=1"
fi
export BACKUP_P=${BACKUP_P:-16}
export EVAL_N1=${EVAL_N1:-$N1}
PW_C_DEEP=${PW_C_DEEP:-4}
# CorePool + within-Core Energy (enabled 2026-11-28 after fresh conv3x3_pool energy head converged:
# e_p_top10 ~0.060, e_sd ~1.65, e_topfam_agree ~98.4%). Matches 7x7's +60 Elo verified recipe.
CORE_POOL=${CORE_POOL:-1}
CORE_POOL_C=${CORE_POOL_C:-2.5}
CORE_POOL_EW=${CORE_POOL_EW:-0.035}
CORE_POOL_BURST=${CORE_POOL_BURST:-0}
CORE_POOL_DEEP_MIN=${CORE_POOL_DEEP_MIN:-600}
ENERGY_1N=${ENERGY_1N:-0.025}
ENERGY_1N_CORE=${ENERGY_1N_CORE:-1}
GATE_DEEP=${GATE_DEEP:-1}
PLY_DEDUP=${PLY_DEDUP:-1}
KILL_REUSE_DEAD=${KILL_REUSE_DEAD:-1}
# Verified 100% sound on board10 (158,432/158,432 non-combat candidates bit-exact; -38% Moves exact queries).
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
GATE_T1X="$SEARCH_T1X"
if [ "$PW_C_DEEP" != 0 ] && [ "$PW_C_DEEP" != "0.0" ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --pw-c-deep $PW_C_DEEP"
  SEARCH_T1X="${SEARCH_T1X}+dc=$PW_C_DEEP"
  if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+dc=$PW_C_DEEP"; fi
fi
if [ "$CORE_POOL" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --core-pool --core-pool-c $CORE_POOL_C --core-pool-ew $CORE_POOL_EW"
  SEARCH_T1X="${SEARCH_T1X}+cpool=1+cpcs=$CORE_POOL_C+cpew=$CORE_POOL_EW"
  if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpool=1+cpcs=$CORE_POOL_C+cpew=$CORE_POOL_EW"; fi
  if [ "$CORE_POOL_BURST" != 0 ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --core-pool-burst $CORE_POOL_BURST"
    SEARCH_T1X="${SEARCH_T1X}+cpburst=$CORE_POOL_BURST"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpburst=$CORE_POOL_BURST"; fi
  fi
  if [ "$CORE_POOL_DEEP_MIN" != 0 ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --core-pool-deep-min $CORE_POOL_DEEP_MIN"
    SEARCH_T1X="${SEARCH_T1X}+cpdmin=$CORE_POOL_DEEP_MIN"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpdmin=$CORE_POOL_DEEP_MIN"; fi
  fi
fi
if [ "$ENERGY_1N" != 0 ] && [ "$ENERGY_1N" != "0.0" ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --energy-1n $ENERGY_1N"
  SEARCH_T1X="${SEARCH_T1X}+e1n=$ENERGY_1N"
  if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+e1n=$ENERGY_1N"; fi
  if [ "$ENERGY_1N_CORE" = 1 ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --energy-1n-core"
    SEARCH_T1X="${SEARCH_T1X}+e1nc=1"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+e1nc=1"; fi
  fi
fi
if [ "$PLY_DEDUP" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --ply-dedup"
  SEARCH_T1X="${SEARCH_T1X}+pd=1"
  GATE_T1X="${GATE_T1X}+pd=1"
fi
if [ "$KILL_REUSE_DEAD" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --kill-reuse-dead"
  SEARCH_T1X="${SEARCH_T1X}+kws=1"
  GATE_T1X="${GATE_T1X}+kws=1"
fi
if [ "$COMBAT_SPLIT" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --combat-split"
  SEARCH_T1X="${SEARCH_T1X}+csplit=1"
  GATE_T1X="${GATE_T1X}+csplit=1"
fi
if [ "$T2_SPAWN_BUY_EVAL" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --t2-spawn-buy-eval"
  SEARCH_T1X="${SEARCH_T1X}+t2si=1"
  GATE_T1X="${GATE_T1X}+t2si=1"
fi
if [ "$T2_EXP_CREDIT" != 0 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --t2-exp-credit $T2_EXP_CREDIT"
  SEARCH_T1X="${SEARCH_T1X}+t2ec=$T2_EXP_CREDIT"
  GATE_T1X="${GATE_T1X}+t2ec=$T2_EXP_CREDIT"
fi
if [ "$T2_KEEP_TAKEN_RETURNS" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --t2-keep-taken-returns"
  SEARCH_T1X="${SEARCH_T1X}+t2kr=1"
  GATE_T1X="${GATE_T1X}+t2kr=1"
fi
if [ "$PRI_DENOM_CAP" != 0 ] && [ "$PRI_DENOM_CAP" != "0.0" ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --pri-denom-cap $PRI_DENOM_CAP"
  SEARCH_T1X="${SEARCH_T1X}+pdc=$PRI_DENOM_CAP"
  GATE_T1X="${GATE_T1X}+pdc=$PRI_DENOM_CAP"
fi
if [ "$CANON_SPAWNS" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --canon-spawns"
  SEARCH_T1X="${SEARCH_T1X}+cspawns=1"
  GATE_T1X="${GATE_T1X}+cspawns=1"
fi
if [ "$FRAC_VISITS" != 0 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --frac-visits $FRAC_VISITS --frac-temp $FRAC_TEMP"
  SEARCH_T1X="${SEARCH_T1X}+fv=$FRAC_VISITS+ftemp=$FRAC_TEMP"
  GATE_T1X="${GATE_T1X}+fv=$FRAC_VISITS+ftemp=$FRAC_TEMP"
fi
if [ "$MUTANT_P" != 0 ] && [ "$MUTANT_P" != "0.0" ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --mutant-p $MUTANT_P"
  SEARCH_T1X="${SEARCH_T1X}+mut=$MUTANT_P"
  GATE_T1X="${GATE_T1X}+mut=$MUTANT_P"
  if [ "$MUTANT_FAST" = 1 ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --mutant-fast"
    SEARCH_T1X="${SEARCH_T1X}+mf=1"
    GATE_T1X="${GATE_T1X}+mf=1"
  fi
  if [ "$MUTANT_GUIDE_TEMP" != 0 ] && [ "$MUTANT_GUIDE_TEMP" != "0.0" ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --mutant-guide-temp $MUTANT_GUIDE_TEMP"
    SEARCH_T1X="${SEARCH_T1X}+mgt=$MUTANT_GUIDE_TEMP"
    GATE_T1X="${GATE_T1X}+mgt=$MUTANT_GUIDE_TEMP"
  fi
fi
export SEARCH_FLAGS SEARCH_SPEC SEARCH_T1X GATE_T1X

WORKERS=${WORKERS:-16}
GAMES=${GAMES:-4}
INFLIGHT=${INFLIGHT:-16}
LATTICE_SESSIONS=${LATTICE_SESSIONS:-3}
T2_CACHE_MB=${T2_CACHE_MB:-2048}
T1_MIN_VISITS=${T1_MIN_VISITS:-200}
TEMP1=${TEMP1:-0.5}
TEMP1_MIN_FRAC=${TEMP1_MIN_FRAC:-0.08}
TEMP1_MIN_FRAC_FLAG=$([ "$TEMP1_MIN_FRAC" != 0 ] && [ "$TEMP1_MIN_FRAC" != "0.0" ] && echo "--temp1-min-frac $TEMP1_MIN_FRAC")
DIR1_FRAC=${DIR1_FRAC:-0.25}
T2_BACKFILL=${T2_BACKFILL:-0}
KEEP_TREE=${KEEP_TREE:-1}
KEEP_TREE_FLAG=$([ "$KEEP_TREE" = 1 ] && echo "--keep-tree")
RAMP_SECS=${RAMP_SECS:-20}
export GATE_EVERY=${GATE_EVERY:-0}
export GATE_PAIRS=${GATE_PAIRS:-32}
export GATE_MIN=${GATE_MIN:-0.50}
export CHECK_EVERY=${CHECK_EVERY:-4}
export CHECK_PAIRS=${CHECK_PAIRS:-16}
export CHECK_GATE_MIN=${CHECK_GATE_MIN:-0.50}
export GATE_THREADS=${GATE_THREADS:-32}
export GATE_SESSIONS=${GATE_SESSIONS:-2}
export FEATURED_PAIRS=${FEATURED_PAIRS:-2}
export CHUNK_PAIRS=${CHUNK_PAIRS:-32}
export GATE_SYNC=${GATE_SYNC:-1}
export STEPS_HANDOFF_BUDGET=${STEPS_HANDOFF_BUDGET:-64}
export MIMALLOC_PURGE_DELAY=${MIMALLOC_PURGE_DELAY:-500}
export LATTICE_PIPE_MIN=${LATTICE_PIPE_MIN:-64}
export LATTICE_T1_TRUNKS=${LATTICE_T1_TRUNKS:-1}
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export BIN=${BIN:-$D/bin/minions-engine.cycle} STEPS_INC=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 LATTICE_SINK_TRUNKS=0 LATTICE_EVICT=1 LATTICE_T1_ALL=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1
export GEN_FLAGS="${GEN_FLAGS:---workers $WORKERS --games $GAMES --inflight $INFLIGHT --ramp-secs $RAMP_SECS --random-handicap --lattice-sessions $LATTICE_SESSIONS --pw-c $PW_C --pw-alpha $PW_ALPHA --game-log --cuda-graph --energy-min-visits 0 --t1-min-visits $T1_MIN_VISITS --temp1 $TEMP1 $TEMP1_MIN_FRAC_FLAG --dir1-frac $DIR1_FRAC $KEEP_TREE_FLAG --t2-cache-mb $T2_CACHE_MB --backup-p $BACKUP_P --t2-backfill $T2_BACKFILL}"
export PW_SPEC="pw=$PW_C/$PW_ALPHA:${SEARCH_SPEC}t1x=bp=${BACKUP_P}${GATE_T1X}:"
echo "=== cycle start: N1 $N1 eval_n1 $EVAL_N1 temp1 $TEMP1 t1_min $T1_MIN_VISITS keep_tree $KEEP_TREE widening c $PW_C alpha $PW_ALPHA dc $PW_C_DEEP cpool $CORE_POOL cpew $CORE_POOL_EW bp $BACKUP_P even_bid $EVEN_BID_TARGET ($(date '+%m-%d %T'))" >> "$D/cycle.log"
echo "===   SEARCH_FLAGS=$SEARCH_FLAGS" >> "$D/cycle.log"
echo "===   PW_SPEC=$PW_SPEC" >> "$D/cycle.log"
echo "===   LEARN_FLAGS=$LEARN_FLAGS" >> "$D/cycle.log"
echo "===   T2_RECORDS=$T2_RECORDS" >> "$D/cycle.log"
exec setsid bash "$D/cycle.sh" >> "$D/cycle.log" 2>&1 < /dev/null
