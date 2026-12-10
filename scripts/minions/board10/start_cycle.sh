#!/bin/bash
# Launch the board10 cycle (upgraded 2026-11-28 to V2 + Section 5 + adaptive rooted T2 + 4-gen evals + 12-gen gates).
# Preserves all 109 gens of pos:128x10 + 32x4 training via lossless gen109 -> gen110 V2 seed (prepare_v2_resume.py --t1-node).
# Key fixes over Nov 14 recipe:
# - N1 200 -> 800+: at N1=200 with PW_C=16, ceil(16*sqrt(200))=227 > 200 -> 0.0% child revisits (pure 1-ply search,
#   flat energy_excess=7e-6, plateau gens 86..104). Stepping up to N1>=800 + dc=4 unlocks real ply-2/3 lookahead &
#   pairwise_ver energy training.
# - Adaptive rooted T2 (--rooted-min 16 --rooted-n 0 --rooted-budget 24000) instead of fixed 512 descents (was 860s = 74% of gen).
# - Fast AMP + memmap ESet + --energy-detach + --freeze-bn + --hash-holdout + CDF=0/CDF2=0 (~5x faster training: ~45s vs 261s).
# - 4-gen promoting gate matches (CHECK_EVERY=4, 32g vs champion, promotes at > 0.50; separate 12-gen gate disabled: GATE_EVERY=0).
cd /home/matir/playground
D=data/models/minions/board10
if ps -eo args | grep -q "^bash $D/cycle.sh"; then
  echo "=== start_cycle: a cycle is already running; not starting another ($(date '+%m-%d %T'))" >> "$D/cycle.log"
  exit 0
fi
source scripts/ort-env.sh > /dev/null
export MINIONS_N=10 PW_C=${PW_C:-12} PW_ALPHA=${PW_ALPHA:-0.5} C1=${C1:-0.75}
export GEN_SECS=${GEN_SECS:-0} N1=${N1:-800} LR=${LR:-1.5e-4} EPOCHS=${EPOCHS:-0.5} WINDOW=${WINDOW:-12} MIN_WINDOW=${MIN_WINDOW:-2} KEEP_DATA=${KEEP_DATA:-16} SP_CHAMP=${SP_CHAMP:-0} RESET_MIN=${RESET_MIN:-0}
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.50}
export FIXED_HOLDOUT_DIR=${FIXED_HOLDOUT_DIR:-$D/fixed_holdout}
export DATA_MIN_GEN=${DATA_MIN_GEN:-620}
if [ -n "${EVAL_BOOK:-}" ]; then export EVAL_BOOK; fi
# Randomized maps (Step 1) & Water on the Map (Step 2): default 0 (standard map).
# Step 2 transfer recommendation (audits #877 / #880 / #881):
#   - Flip straight to RANDOM_MAP_FRAC=1.0 WATER_FRAC=1.0 (matches upstream maps.py).
#   - Keep WINDOW=12 and do NOT set DATA_MIN_GEN (natural 1/12 -> 12/12 ramp; Step-1 chunks stay 100% binary-compatible).
#   - Keep carryover.bin (Step-1 water==0 games are valid Step-2 games and drain naturally).
#   - Leave EVAL_BOOK unset in live cycles: WATER_MAPS=1 (and RANDOM_MAPS=1) are auto-exported below so 4-gen 16-pair
#     gates evaluate fresh seeded paired Turn-2 + even-bid water maps instead of repeating book indices 0..15.
RANDOM_MAP_FRAC="${RANDOM_MAP_FRAC:-1.0}"
RANDOM_MAP_FLAG=""
IS_RMAP=0
if awk -v f="$RANDOM_MAP_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  IS_RMAP=1
  RANDOM_MAP_FLAG="--random-map-frac $RANDOM_MAP_FRAC"
  RANDOM_MAPS="${RANDOM_MAPS:-1}"
else
  RANDOM_MAPS="${RANDOM_MAPS:-0}"
fi
WATER_FRAC="${WATER_FRAC:-1.0}"
WATER_FLAG=""
if awk -v f="$WATER_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  if [ "$IS_RMAP" != 1 ]; then
    echo "start_cycle: WATER_FRAC=$WATER_FRAC requires RANDOM_MAP_FRAC > 0 (got $RANDOM_MAP_FRAC)" >&2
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
STD_MAP_FRAC="${STD_MAP_FRAC:-0}"
STD_MAP_FLAG=""
if awk -v f="$STD_MAP_FRAC" 'BEGIN { exit !(f + 0 > 0) }'; then
  STD_MAP_FLAG="--std-map-frac $STD_MAP_FRAC"
fi
# Arbitrary 24-slot variable rosters (enabled by default from gen545 warm-start).
export ARB_ROSTER=${ARB_ROSTER:-1}
export ROSTER_MIX="${ROSTER_MIX:-techline_var:0.45,random:0.40,classic:0.10,asym4:0.05}"
# Necromancer Variants (Track 2): empty NECRO_MIX auto-selects independent uniform per-side random necros
# (sym_any:1,asym_any:6 = P0~U(7), P1~U(7)) on s22 nets ("per_side_necro": true) and stays Basic-only on legacy s18 nets.
export NECRO_MIX="${NECRO_MIX:-}"
if [ -n "${EVAL_NECROS:-}" ]; then export EVAL_NECROS; fi
# Board-Reset Advanced Necromancer Selection (s36/k73): empty ADV_NECRO_SEL / NECRO_PICK_START_PROB auto-enables
# --adv-necro-sel --necro-pick-start-prob 0.25 on s36/k73 nets and stays off on legacy s18/s22 nets.
export ADV_NECRO_SEL="${ADV_NECRO_SEL:-}"
export NECRO_PICK_START_PROB="${NECRO_PICK_START_PROB:-}"
if [ -n "${EVAL_ADV_NECRO_SEL:-}" ]; then export EVAL_ADV_NECRO_SEL; fi
if [ -n "${EVAL_POINTS_TO_WIN:-}" ]; then export EVAL_POINTS_TO_WIN; fi
ARB_GEN_FLAG=""
if [ "$ARB_ROSTER" = 1 ]; then
  ARB_GEN_FLAG="--arb-roster --roster-mix $ROSTER_MIX"
  export EVAL_ROSTERS="${EVAL_ROSTERS:-techline_var:2,random:2,classic:1}"
elif [ -n "${EVAL_ROSTERS:-}" ]; then
  export EVAL_ROSTERS
fi
export RANDOM_MAP_FRAC RANDOM_MAPS WATER_FRAC WATER_MAPS EVAL_STD_MAP_FRAC STD_MAP_FRAC
export T1_ARCH=${T1_ARCH:-pos:128x10} T2_ARCH=${T2_ARCH:-48x6}
export T1_BATCH=${T1_BATCH:-256} T2_BATCH=${T2_BATCH:-512}

# V2 + Section 5 + Phase 3 training upgrades (all env-overridable):
# - lview_v2 + gpool + gpool-se + kid-move-gather + --t1-node on 48x6 (full 10x10 r=12 RF)
# - depth-ramped --outcome-weight-min 0.15 --outcome-weight-max 0.45 --outcome-discount
# - conv3x3_pool + pairwise_ver + within-fate (0.3/0.006) on fully searched roots (emin = 0.75 * N1)
# - --amp auto, --freeze-bn, --hash-holdout, --holdout-energy-max 512, CDF=0/CDF2=0
LVIEW_V2=${LVIEW_V2:-1}
GPOOL=${GPOOL:-1}
GPOOL_SE=${GPOOL_SE:-1}
KID_MOVE_GATHER=${KID_MOVE_GATHER:-1}
T1_TRUNK=${T1_TRUNK:-0}
OUTCOME_WEIGHT=${OUTCOME_WEIGHT:-0.2}
OUTCOME_WEIGHT_MIN=${OUTCOME_WEIGHT_MIN:-none}
OUTCOME_WEIGHT_MAX=${OUTCOME_WEIGHT_MAX:-none}
OUTCOME_DISCOUNT=${OUTCOME_DISCOUNT:-1}
ENERGY_WEIGHT=${ENERGY_WEIGHT:-0.2}
ENERGY_ARCH=${ENERGY_ARCH:-conv3x3_pool}
ENERGY_TARGET=${ENERGY_TARGET:-pairwise_ver}
ENERGY_TAU=${ENERGY_TAU:-0.05}
ENERGY_MIN_GROUP_VISITS=${ENERGY_MIN_GROUP_VISITS:-${EMIN:-$((N1 * 3 / 4))}}
ENERGY_DETACH=${ENERGY_DETACH:-1}
export ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-4}
ENERGY_CHUNK_KIDS=${ENERGY_CHUNK_KIDS:-4096}
ENERGY_STRAT_TOP=${ENERGY_STRAT_TOP:-32}
ENERGY_PAIR_REL=${ENERGY_PAIR_REL:-1}
ENERGY_BATCH=${ENERGY_BATCH:-128}
ENERGY_WITHIN_FATE_WEIGHT=${ENERGY_WITHIN_FATE_WEIGHT:-0.3}
ENERGY_WITHIN_FATE_DQ=${ENERGY_WITHIN_FATE_DQ:-0.006}
NO_STEPS_EXPORT_ONNX=${NO_STEPS_EXPORT_ONNX:-1}
SKIP_HOLDOUT_BEFORE=${SKIP_HOLDOUT_BEFORE:-1}
AMP=${AMP:-auto}
CDF=${CDF:-0}
CDF2=${CDF2:-0}
HASH_HOLDOUT=${HASH_HOLDOUT:-1}
HOLDOUT_ENERGY_MAX=${HOLDOUT_ENERGY_MAX:-512}
# Stage-balanced T2 loss norm + optimization stability (use 1.0,1.0,1.0 with --rooted-stage-balance to avoid double-correction).
T2_PER_RECORD_NORM=${T2_PER_RECORD_NORM:-1}
T2_STAGE_WEIGHTS=${T2_STAGE_WEIGHTS:-1.0,1.0,1.0}
SWA_START=${SWA_START:-0.5}
ADAM_NO_DECAY_1D=${ADAM_NO_DECAY_1D:-1}
OPT_WARM_SCHEDULE=${OPT_WARM_SCHEDULE:-cosine}
export OPT_PERSIST=${OPT_PERSIST:-1}
T1_INT8=${T1_INT8:-0}
if [ -z "${LEARN_FLAGS+x}" ]; then
  LEARN_FLAGS="--lview"
  if [ "$ARB_ROSTER" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --arb-roster"; fi
  if [ "$ARB_ROSTER" = 1 ] && [ "$T1_INT8" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --t1-int8"; fi
  if [ "$LVIEW_V2" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --lview-v2"; fi
  if [ "$GPOOL" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --gpool"; fi
  if [ "$GPOOL_SE" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --gpool-se"; fi
  if [ "$KID_MOVE_GATHER" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --kid-move-gather"; fi
  if [ "$T1_TRUNK" = 1 ]; then
    LEARN_FLAGS="$LEARN_FLAGS --t1-trunk"
  else
    LEARN_FLAGS="$LEARN_FLAGS --t1-node"
  fi
  if [ "$OUTCOME_WEIGHT" != 0 ] && [ "$OUTCOME_WEIGHT" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --outcome-weight $OUTCOME_WEIGHT"
    if [ -n "${OUTCOME_WEIGHT_MIN:-}" ] && [ -n "${OUTCOME_WEIGHT_MAX:-}" ] && [ "$OUTCOME_WEIGHT_MIN" != "none" ]; then
      LEARN_FLAGS="$LEARN_FLAGS --outcome-weight-min $OUTCOME_WEIGHT_MIN --outcome-weight-max $OUTCOME_WEIGHT_MAX"
    fi
    if [ "$OUTCOME_DISCOUNT" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --outcome-discount"; fi
  fi
  LEARN_FLAGS="$LEARN_FLAGS --energy-weight $ENERGY_WEIGHT --energy-arch $ENERGY_ARCH --energy-target $ENERGY_TARGET --energy-tau $ENERGY_TAU --energy-min-group-visits $ENERGY_MIN_GROUP_VISITS --energy-chunk-kids $ENERGY_CHUNK_KIDS --energy-batch $ENERGY_BATCH"
  if [ "$ENERGY_STRAT_TOP" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-strat-top $ENERGY_STRAT_TOP"; fi
  if [ "$ENERGY_PAIR_REL" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-pair-rel"; fi
  if [ "$ENERGY_WITHIN_FATE_WEIGHT" != 0 ] && [ "$ENERGY_WITHIN_FATE_WEIGHT" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --energy-within-fate-weight $ENERGY_WITHIN_FATE_WEIGHT --energy-within-fate-dq $ENERGY_WITHIN_FATE_DQ"
  fi
  if [ "$ENERGY_DETACH" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-detach"; fi
  if [ "$ENERGY_MAX_GENS" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-max-gens $ENERGY_MAX_GENS"; fi
  if [ "$CDF" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --cdf"; fi
  if [ "$CDF2" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --cdf2"; fi
  if [ "$HASH_HOLDOUT" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --hash-holdout"; fi
  if [ "$HOLDOUT_ENERGY_MAX" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --holdout-energy-max $HOLDOUT_ENERGY_MAX"; fi
  if [ "$T2_PER_RECORD_NORM" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --t2-per-record-norm"; fi
  if [ -n "${T2_STAGE_WEIGHTS:-}" ] && [ "$T2_STAGE_WEIGHTS" != "none" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --t2-stage-weights $T2_STAGE_WEIGHTS"
  fi
  if [ "$SWA_START" != 0 ] && [ "$SWA_START" != "0.0" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --swa-start $SWA_START"
  fi
  if [ "$ADAM_NO_DECAY_1D" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --adam-no-decay-1d"; fi
  if [ "$OPT_PERSIST" = 1 ] && [ -n "${OPT_WARM_SCHEDULE:-}" ]; then
    LEARN_FLAGS="$LEARN_FLAGS --opt-warm-schedule $OPT_WARM_SCHEDULE"
  fi
  if [ "$NO_STEPS_EXPORT_ONNX" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --no-steps-export-onnx"; fi
  if [ "$SKIP_HOLDOUT_BEFORE" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --skip-holdout-before"; fi
  if [ -n "${FIXED_HOLDOUT_DIR:-}" ] && [ -d "$FIXED_HOLDOUT_DIR" ]; then
    if [ "$ARB_ROSTER" != 1 ] || [ -f "$FIXED_HOLDOUT_DIR/ARB24" ]; then
      LEARN_FLAGS="$LEARN_FLAGS --fixed-holdout-dir $FIXED_HOLDOUT_DIR"
    fi
  fi
  LEARN_FLAGS="$LEARN_FLAGS --batch $T2_BATCH --value-loss mse --freeze-bn --amp $AMP"
fi
export LEARN_FLAGS

# Adaptive rooted tier-2 phase: per-kid descent floor (--rooted-min) eliminates waste on narrow nodes
# and starvation on wide 10x10 nodes (~39.4 kids/node -> min 16 = ~630 descents/node).
# Strictly RTASKS=8 RINFLIGHT=16 on 10x10 (5b99471 bench: 8x16 min16 = 47.8/s & 12.6 GiB RSS vs 16x8 = 15.3/s & 19.1 GiB).
TARGET_T1=${TARGET_T1:-6000}
ROOTED_PER_T1=${ROOTED_PER_T1:-2}
ROOTED_MIN=${ROOTED_MIN:-16}
ROOTED_SKIP_FORCED=${ROOTED_SKIP_FORCED:-1}
ROOTED_MIN_FATES=${ROOTED_MIN_FATES:-20}
ROOTED_MIN_MOVES=${ROOTED_MIN_MOVES:-12}
ROOTED_MIN_SPAWNS=${ROOTED_MIN_SPAWNS:-8}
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
export T2_RECORDS="${T2_RECORDS:---target-t1 $TARGET_T1 --rooted-frac 1.0 --rooted-per-t1 $ROOTED_PER_T1 --rooted-secs 0 --rooted-min $ROOTED_MIN --rooted-n $ROOTED_N --rooted-budget $ROOTED_BUDGET --rooted-tasks $ROOTED_TASKS --rooted-inflight $ROOTED_INFLIGHT$ROOTED_EXTRA}"

# Balanced board10 self-play opening distribution: 100% even-bid coverage (80% 2-turn net-sampled openings + even-bid
# and 20% Turn-0 h=0 even-bid with 25% +/-$1 jitter for money-slope calibration; zero uncalibrated fixed-handicap games).
export START_MEAN=0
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
export FULL_GAMES=${FULL_GAMES:-1} OPEN_MIN=${OPEN_MIN:-4} OPEN_ZERO=${OPEN_ZERO:-0.20} OPEN_MONEY=${OPEN_MONEY:-1}
export TURN_CAP=${TURN_CAP:-50}
TURN_CAP_FLAG=""
if [ "$TURN_CAP" != 30 ]; then
  TURN_CAP_FLAG="--turn-cap $TURN_CAP"
fi
export MP_PROBS=${MP_PROBS:-1:0.75,2:0.20,3:0.05}
export BOOTSTRAP_MP_UNTIL=${BOOTSTRAP_MP_UNTIL:-0}
MP_PROBS_FLAG=""
if [ -n "$MP_PROBS" ] && [ "$MP_PROBS" != "none" ]; then
  MP_PROBS_FLAG="--mp-probs $MP_PROBS"
fi
REFILL_SESSIONS=${REFILL_SESSIONS:-2}
export POOL_GENS=${POOL_GENS:-20} POOL_MIN=${POOL_MIN:-6144}
export OPEN_FLAGS="${OPEN_FLAGS:---even-open-tau 0.02 --even-open-tol 0.1 --random-handicap --cuda-graph --lattice-sessions $REFILL_SESSIONS${ARB_GEN_FLAG:+ $ARB_GEN_FLAG}${TURN_CAP_FLAG:+ $TURN_CAP_FLAG}${RANDOM_MAP_FLAG:+ $RANDOM_MAP_FLAG}${WATER_FLAG:+ $WATER_FLAG}${STD_MAP_FLAG:+ $STD_MAP_FLAG}}"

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
# CorePool + within-Core Energy + Phase 1/2 validated 10x10 search upgrades (~+90 Elo at ~0% net wall-time):
# - Core-level Thompson (cth=1, tsa=0.0008, tsb=0.0001): +31.3 Elo, -1.6% time
# - Two-stage 16->4 Energy-screened bursts (cpburst=16, cpbscreen=4, cpbmin=2): +21.1 Elo, -6.8% solo time
# - Clean VarPriors (vpnoinh=1): +21.7 Elo, -1.6% time; interior mutd=0: +17.7 Elo eq-time; e1nstrict=1: +6.8 Elo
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
DECIDED_N1=${DECIDED_N1:-200}
DECIDED_MARGIN=${DECIDED_MARGIN:-0.247}
DECIDED_SPREAD=${DECIDED_SPREAD:-0.012}
DECIDED_MIN_TURN=${DECIDED_MIN_TURN:-14}
DECIDED_SKIP_ROOTED=${DECIDED_SKIP_ROOTED:-0}
DECIDED_ROOTED_PROB=${DECIDED_ROOTED_PROB:-0.10}
DECIDED_SKIP_QUOTA=${DECIDED_SKIP_QUOTA:-0}
DECIDED_MIN_CHILD_VISITS=${DECIDED_MIN_CHILD_VISITS:-2}
T1_EARLY_N1=${T1_EARLY_N1:-1200}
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
MUTANT_P_DEEP=${MUTANT_P_DEEP:-0}
GATE_T1X="$SEARCH_T1X"
if [ "$PW_C_DEEP" != 0 ] && [ "$PW_C_DEEP" != "0.0" ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --pw-c-deep $PW_C_DEEP"
  SEARCH_T1X="${SEARCH_T1X}+dc=$PW_C_DEEP"
  if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+dc=$PW_C_DEEP"; fi
fi
if [ "$CORE_THOMPSON" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --core-thompson --ts-a $TS_A --ts-b $TS_B"
  SEARCH_T1X="${SEARCH_T1X}+cth=1+tsa=$TS_A+tsb=$TS_B"
  GATE_T1X="${GATE_T1X}+cth=1+tsa=$TS_A+tsb=$TS_B"
fi
if [ "$CORE_POOL" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --core-pool --core-pool-c $CORE_POOL_C --core-pool-ew $CORE_POOL_EW"
  SEARCH_T1X="${SEARCH_T1X}+cpool=1+cpcs=$CORE_POOL_C+cpew=$CORE_POOL_EW"
  if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpool=1+cpcs=$CORE_POOL_C+cpew=$CORE_POOL_EW"; fi
  if [ "$CORE_POOL_BURST" != 0 ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --core-pool-burst $CORE_POOL_BURST"
    SEARCH_T1X="${SEARCH_T1X}+cpburst=$CORE_POOL_BURST"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpburst=$CORE_POOL_BURST"; fi
    if [ "$CORE_POOL_BURST_SCREEN" != 0 ]; then
      SEARCH_FLAGS="$SEARCH_FLAGS --core-pool-burst-screen $CORE_POOL_BURST_SCREEN"
      SEARCH_T1X="${SEARCH_T1X}+cpbscreen=$CORE_POOL_BURST_SCREEN"
      if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpbscreen=$CORE_POOL_BURST_SCREEN"; fi
    fi
    if [ "$CORE_POOL_BURST_MIN_REVISITS" != 0 ]; then
      SEARCH_FLAGS="$SEARCH_FLAGS --core-pool-burst-min-revisits $CORE_POOL_BURST_MIN_REVISITS"
      SEARCH_T1X="${SEARCH_T1X}+cpbmin=$CORE_POOL_BURST_MIN_REVISITS"
      if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpbmin=$CORE_POOL_BURST_MIN_REVISITS"; fi
    fi
  fi
  if [ "$CORE_POOL_DEEP_MIN" != 0 ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --core-pool-deep-min $CORE_POOL_DEEP_MIN"
    SEARCH_T1X="${SEARCH_T1X}+cpdmin=$CORE_POOL_DEEP_MIN"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpdmin=$CORE_POOL_DEEP_MIN"; fi
  fi
  if [ "$CORE_POOL_BURST_CAP" != 0 ] && [ "$CORE_POOL_BURST_CAP" != "0.0" ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --core-pool-burst-cap $CORE_POOL_BURST_CAP"
    SEARCH_T1X="${SEARCH_T1X}+cpbcap=$CORE_POOL_BURST_CAP"
    if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+cpbcap=$CORE_POOL_BURST_CAP"; fi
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
    if [ "$ENERGY_1N_CORE_STRICT" = 1 ]; then
      SEARCH_FLAGS="$SEARCH_FLAGS --energy-1n-core-strict"
      SEARCH_T1X="${SEARCH_T1X}+e1nstrict=1"
      if [ "$GATE_DEEP" = 1 ]; then GATE_T1X="${GATE_T1X}+e1nstrict=1"; fi
    fi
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
  if [ "$VAR_PRIORS_SKIP_INHERIT" = 1 ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --var-priors-skip-inherit"
    SEARCH_T1X="${SEARCH_T1X}+vpnoinh=1"
    GATE_T1X="${GATE_T1X}+vpnoinh=1"
  fi
  if [ "$MUTANT_P_DEEP" != -1 ] && [ "$MUTANT_P_DEEP" != "-1.0" ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --mutant-p-deep $MUTANT_P_DEEP"
    SEARCH_T1X="${SEARCH_T1X}+mutd=$MUTANT_P_DEEP"
    GATE_T1X="${GATE_T1X}+mutd=$MUTANT_P_DEEP"
  fi
fi
if [ "$C1" != "1.5" ] && [ -n "$C1" ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --c1 $C1"
  SEARCH_T1X="${SEARCH_T1X}+c=$C1"
  GATE_T1X="${GATE_T1X}+c=$C1"
fi
if [ "$EARLY_WIDEN_STOP" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --early-widen-stop"
  SEARCH_T1X="${SEARCH_T1X}+ews=1"
  GATE_T1X="${GATE_T1X}+ews=1"
fi
if [ "$KEEP_TREE_PROTECT_TOP" != 0 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --keep-tree-protect-top $KEEP_TREE_PROTECT_TOP"
fi
if [ "$LATGEN_CORE_POOL_BURST" = 1 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --latgen-core-pool-burst"
fi
if [ "$DECIDED_N1" != 0 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --decided-n1 $DECIDED_N1 --decided-margin $DECIDED_MARGIN --decided-spread $DECIDED_SPREAD"
  if [ "$DECIDED_MIN_TURN" != 0 ]; then SEARCH_FLAGS="$SEARCH_FLAGS --decided-min-turn $DECIDED_MIN_TURN"; fi
  if [ -n "${DECIDED_ROOTED_PROB:-}" ] && [ "$DECIDED_ROOTED_PROB" != "-1" ] && [ "$DECIDED_ROOTED_PROB" != "-1.0" ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --decided-rooted-prob $DECIDED_ROOTED_PROB"
  elif [ "$DECIDED_SKIP_ROOTED" = 1 ]; then
    SEARCH_FLAGS="$SEARCH_FLAGS --decided-skip-rooted"
  fi
  if [ "$DECIDED_SKIP_QUOTA" = 1 ]; then SEARCH_FLAGS="$SEARCH_FLAGS --decided-skip-quota"; fi
  if [ "$DECIDED_MIN_CHILD_VISITS" != 0 ]; then SEARCH_FLAGS="$SEARCH_FLAGS --decided-min-child-visits $DECIDED_MIN_CHILD_VISITS"; fi
fi
if [ "$T1_EARLY_N1" != 0 ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --t1-early-n1 $T1_EARLY_N1 --t1-early-turns $T1_EARLY_TURNS"
fi
if [ "$PICK_LCB_C" != 0 ] && [ "$PICK_LCB_C" != "0.0" ]; then
  SEARCH_FLAGS="$SEARCH_FLAGS --pick-lcb-c $PICK_LCB_C --pick-lcb-min-n $PICK_LCB_MIN_N"
  SEARCH_T1X="${SEARCH_T1X}+lcb=$PICK_LCB_C+lcbn=$PICK_LCB_MIN_N"
  GATE_T1X="${GATE_T1X}+lcb=$PICK_LCB_C+lcbn=$PICK_LCB_MIN_N"
fi
export SEARCH_FLAGS SEARCH_SPEC SEARCH_T1X GATE_T1X

WORKERS=${WORKERS:-18}
# With V3b + Static TRT + SESSIONS=2 + f16 T2Cache, 18x5 (90 concurrent games) saturates CPU+GPU cleanly
# while T2_CACHE_MB=1024 holds ~1.33x more entries at -512 MiB RSS vs legacy f32 1536 MB.
GAMES=${GAMES:-5}
INFLIGHT=${INFLIGHT:-16}
if [ "$ARB_ROSTER" = 1 ]; then
  LATTICE_SESSIONS=${LATTICE_SESSIONS:-2}
else
  LATTICE_SESSIONS=${LATTICE_SESSIONS:-3}
fi
T2_CACHE_MB=${T2_CACHE_MB:-1024}
T1_MIN_VISITS=${T1_MIN_VISITS:-0}
# Principled provably-convergent exploration (Lean 4 Convergence.lean §§5-7 + Fix A/B empirical validation):
# - Smooth exponential visit-power decay (temp1_early 0.9 -> temp1 0.15, decay 6.0; no min_frac truncation, no greedy cliff, no dir1 hack)
# - Full-support exploratory tail (traj_eps 0.005, traj_eps_temp 0.08) + off-policy blunder/tail masking (mask_explore_dq 0.15)
# - Rooted T2 prior floor (0.02) + cap rotation + 10% decided rooted supervision (at 0.0 Elo Tier-1 search cost)
TEMP1=${TEMP1:-0.15}
TEMP1_MIN_FRAC=${TEMP1_MIN_FRAC:-0.0}
TEMP1_MIN_FRAC_FLAG="--temp1-min-frac $TEMP1_MIN_FRAC"
TEMP1_EARLY=${TEMP1_EARLY:-0.9}
TEMP1_EARLY_TURNS=${TEMP1_EARLY_TURNS:-0}
TEMP1_DECAY=${TEMP1_DECAY:-6.0}
TEMP1_GREEDY_TURN=${TEMP1_GREEDY_TURN:-0}
TEMP1_SCHED_FLAGS=""
if [ "$TEMP1_DECAY" != 0 ] && [ "$TEMP1_DECAY" != "0.0" ]; then
  TEMP1_SCHED_FLAGS="$TEMP1_SCHED_FLAGS --temp1-early $TEMP1_EARLY --temp1-decay $TEMP1_DECAY"
elif [ "$TEMP1_EARLY" != 0 ] && [ "$TEMP1_EARLY" != "0.0" ] && [ "$TEMP1_EARLY_TURNS" != 0 ]; then
  TEMP1_SCHED_FLAGS="$TEMP1_SCHED_FLAGS --temp1-early $TEMP1_EARLY --temp1-early-turns $TEMP1_EARLY_TURNS"
fi
TEMP1_SCHED_FLAGS="$TEMP1_SCHED_FLAGS --temp1-greedy-turn $TEMP1_GREEDY_TURN"
DIR1_FRAC=${DIR1_FRAC:-0.0}
DIR1_EARLY_TURNS=${DIR1_EARLY_TURNS:-0}
DIR1_EARLY_FLAG=$([ "$DIR1_EARLY_TURNS" != 0 ] && echo "--dir1-early-turns $DIR1_EARLY_TURNS")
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
KEEP_TREE_FLAG=$([ "$KEEP_TREE" = 1 ] && echo "--keep-tree")
CARRYOVER=${CARRYOVER:-1}
if [ "$ARB_ROSTER" = 1 ]; then
  CARRYOVER_FILE=${CARRYOVER_FILE:-$D/carryover_arb24.bin}
else
  CARRYOVER_FILE=${CARRYOVER_FILE:-$D/carryover.bin}
fi
export CARRYOVER CARRYOVER_FILE
if [ "$CARRYOVER" = 1 ]; then
  DRAIN_GAMES=${DRAIN_GAMES:-0}
else
  DRAIN_GAMES=${DRAIN_GAMES:-1}
fi
DRAIN_GAMES_FLAG=$([ "$DRAIN_GAMES" = 1 ] && echo "--drain-games")
RAMP_SECS=${RAMP_SECS:-2}
export GATE_EVERY=${GATE_EVERY:-0}
export GATE_PAIRS=${GATE_PAIRS:-30}
export GATE_MIN=${GATE_MIN:-0.50}
export CHECK_EVERY=${CHECK_EVERY:-4}
if [ "$ARB_ROSTER" = 1 ]; then
  export CHECK_PAIRS=${CHECK_PAIRS:-20}
else
  export CHECK_PAIRS=${CHECK_PAIRS:-16}
fi
export CHECK_GATE_MIN=${CHECK_GATE_MIN:-0.50}
export EVAL_BID_MAX=${EVAL_BID_MAX:-4}
export EVAL_BID_TOL=${EVAL_BID_TOL:-0.08}
export EVAL_SCREEN_N1=${EVAL_SCREEN_N1:-64}
export EVAL_SCREEN_TOL=${EVAL_SCREEN_TOL:-0.15}
export EVAL_SCREEN_TRIES=${EVAL_SCREEN_TRIES:-6}
export GATE_THREADS=${GATE_THREADS:-32}
export GATE_SESSIONS=${GATE_SESSIONS:-2}
export FEATURED_PAIRS=${FEATURED_PAIRS:-2}
export CHUNK_PAIRS=${CHUNK_PAIRS:-32}
export GATE_SYNC=${GATE_SYNC:-1}
export STEPS_FATE_DISPROVE=${STEPS_FATE_DISPROVE:-1}
export STEPS_LEGAL=${STEPS_LEGAL:-1}
export STEPS_EXACT_MEMO=${STEPS_EXACT_MEMO:-1}
export MIMALLOC_PURGE_DELAY=${MIMALLOC_PURGE_DELAY:-10}
if [ "$ARB_ROSTER" = 1 ]; then
  export LATTICE_STATIC_TRT=${LATTICE_STATIC_TRT:-1}
  export LATTICE_PIPE_MIN=${LATTICE_PIPE_MIN:-192}
  export LATTICE_T1_EPOCH_US=${LATTICE_T1_EPOCH_US:-50000}
else
  export LATTICE_STATIC_TRT=${LATTICE_STATIC_TRT:-0}
  export LATTICE_PIPE_MIN=${LATTICE_PIPE_MIN:-128}
  export LATTICE_T1_EPOCH_US=${LATTICE_T1_EPOCH_US:-25000}
fi
export LATTICE_T1_TRUNKS=${LATTICE_T1_TRUNKS:-1}
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export LATTICE_FOLLOW_SPAWN_MRV=${LATTICE_FOLLOW_SPAWN_MRV:-1}
export LATTICE_CUDA_SYNC=${LATTICE_CUDA_SYNC:-yield}
export LATGEN_MEM=${LATGEN_MEM:-0}
export STEPS_PLAN_VERIFY_SHALLOW=${STEPS_PLAN_VERIFY_SHALLOW:-0}
export STEPS_PLAN_VERIFY_BUDGET=${STEPS_PLAN_VERIFY_BUDGET:-1000}
export STEPS_PLAN_VERIFY_DEEP=${STEPS_PLAN_VERIFY_DEEP:-1}
export CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-2147483648}
export LATTICE_SINK_TRUNKS=${LATTICE_SINK_TRUNKS:-root}
export BIN=${BIN:-$D/bin/minions-engine.cycle} STEPS_INC=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 LATTICE_EVICT=${LATTICE_EVICT:-1} LATTICE_T1_ALL=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_HOLD_IDLE=1
FROM_START_FLAG=$([ "$FROM_START" = 1 ] && echo "--from-start")
HANDICAP_FLAG=$([ -n "${HANDICAP:-}" ] && [ "$HANDICAP" != "random" ] && echo "--handicap $HANDICAP" || echo "--random-handicap")
HANDICAP_RANGE_FLAG=""
if [ -n "${HANDICAP_RANGE:-}" ] && [ "$HANDICAP_RANGE" != "none" ]; then
  HANDICAP_RANGE_FLAG="--handicap-range $HANDICAP_RANGE"
fi
OPEN_EVEN_BID_FLAGS=""
if [ "$OPEN_EVEN_BID_FRAC" != 0 ] && [ "$OPEN_EVEN_BID_FRAC" != "0.0" ]; then
  OPEN_EVEN_BID_FLAGS="--open-even-bid-frac $OPEN_EVEN_BID_FRAC --open-even-bid-turns $OPEN_EVEN_BID_TURNS --open-even-bid-zero-frac $OPEN_EVEN_BID_ZERO_FRAC --open-even-bid-jitter-frac $OPEN_EVEN_BID_JITTER_FRAC --open-even-bid-max $OPEN_EVEN_BID_MAX --open-even-bid-tol $OPEN_EVEN_BID_TOL --open-even-bid-tries $OPEN_EVEN_BID_TRIES"
fi
export GEN_FLAGS="${GEN_FLAGS:---workers $WORKERS --games $GAMES --inflight $INFLIGHT --ramp-secs $RAMP_SECS $FROM_START_FLAG $HANDICAP_FLAG $HANDICAP_RANGE_FLAG $OPEN_EVEN_BID_FLAGS${ARB_GEN_FLAG:+ $ARB_GEN_FLAG}${TURN_CAP_FLAG:+ $TURN_CAP_FLAG}${MP_PROBS_FLAG:+ $MP_PROBS_FLAG}${RANDOM_MAP_FLAG:+ $RANDOM_MAP_FLAG}${WATER_FLAG:+ $WATER_FLAG}${STD_MAP_FLAG:+ $STD_MAP_FLAG} --lattice-sessions $LATTICE_SESSIONS --pw-c $PW_C --pw-alpha $PW_ALPHA --game-log --cuda-graph --energy-min-visits 0 --t1-min-visits $T1_MIN_VISITS --temp1 $TEMP1 $TEMP1_MIN_FRAC_FLAG $TEMP1_SCHED_FLAGS --dir1-frac $DIR1_FRAC $DIR1_EARLY_FLAG $EXPLORE_EXTRA_FLAGS $KEEP_TREE_FLAG $DRAIN_GAMES_FLAG --t2-cache-mb $T2_CACHE_MB --backup-p $BACKUP_P --t2-backfill $T2_BACKFILL}"
export PW_SPEC="pw=$PW_C/$PW_ALPHA:${SEARCH_SPEC}t1x=bp=${BACKUP_P}${GATE_T1X}:"
echo "=== cycle start: N1 $N1 eval_n1 $EVAL_N1 turn_cap $TURN_CAP arb_roster $ARB_ROSTER roster_mix $ROSTER_MIX necro_mix ${NECRO_MIX:-auto} adv_necro_sel ${ADV_NECRO_SEL:-auto} necro_pick_start ${NECRO_PICK_START_PROB:-auto} eval_rosters ${EVAL_ROSTERS:-none} eval_necros ${EVAL_NECROS:-auto} eval_adv_necro_sel ${EVAL_ADV_NECRO_SEL:-0} eval_ptw ${EVAL_POINTS_TO_WIN:-1} temp1 $TEMP1 early $TEMP1_EARLY/decay$TEMP1_DECAY greedy $TEMP1_GREEDY_TURN min_frac $TEMP1_MIN_FRAC dir1 $DIR1_FRAC traj_eps $TRAJ_EPS/$TRAJ_EPS_TEMP mask_dq $MASK_EXPLORE_DQ rpf $ROOTED_PRIOR_FLOOR rrot $ROOTED_CAP_ROTATE rmaxs $ROOTED_SEARCH_MAX_SECS dprob $DECIDED_ROOTED_PROB boot_mp_until $BOOTSTRAP_MP_UNTIL t1_min $T1_MIN_VISITS t1_batch $T1_BATCH keep_tree $KEEP_TREE carryover $CARRYOVER drain $DRAIN_GAMES from_start $FROM_START handicap ${HANDICAP:-random} hrange ${HANDICAP_RANGE:-none} even_open $OPEN_EVEN_BID_FRAC/${OPEN_EVEN_BID_TURNS}t/z$OPEN_EVEN_BID_ZERO_FRAC/j$OPEN_EVEN_BID_JITTER_FRAC/max$OPEN_EVEN_BID_MAX open_money $OPEN_MONEY rmap_frac $RANDOM_MAP_FRAC rmaps $RANDOM_MAPS water_frac $WATER_FRAC wmaps $WATER_MAPS std_map_frac $STD_MAP_FRAC eval_std_map_frac $EVAL_STD_MAP_FRAC widening c $PW_C alpha $PW_ALPHA dc $PW_C_DEEP cpool $CORE_POOL cpew $CORE_POOL_EW bp $BACKUP_P even_bid $EVEN_BID_TARGET ($(date '+%m-%d %T'))" >> "$D/cycle.log"
echo "===   GEN_FLAGS=$GEN_FLAGS" >> "$D/cycle.log"
echo "===   OPEN_FLAGS=$OPEN_FLAGS" >> "$D/cycle.log"
echo "===   SEARCH_FLAGS=$SEARCH_FLAGS" >> "$D/cycle.log"
echo "===   PW_SPEC=$PW_SPEC" >> "$D/cycle.log"
echo "===   LEARN_FLAGS=$LEARN_FLAGS" >> "$D/cycle.log"
echo "===   T2_RECORDS=$T2_RECORDS" >> "$D/cycle.log"
exec setsid bash "$D/cycle.sh" >> "$D/cycle.log" 2>&1 < /dev/null
