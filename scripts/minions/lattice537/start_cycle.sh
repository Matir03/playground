#!/bin/bash
# Launch the lattice537 cycle with the standard recipe (2026-10-13). The
# widening (self-play --pw-c/--pw-alpha and the gates' PW_SPEC, both seats)
# comes from cycle_pw (PW_C=.. PW_ALPHA=..), which apply_sweep.sh sets to the
# widening sweep's 800-visit optimum.
cd /home/matir/playground
D=data/models/minions/lattice537
# Never a second cycle beside a running one (2026-10-22: a script's restart
# could otherwise race a cycle that had not yet seen STOP).
if ps -eo args | grep -q "^bash $D/cycle.sh"; then
  echo "=== start_cycle: a cycle is already running; not starting another ($(date '+%m-%d %T'))" >> $D/cycle.log
  exit 0
fi
source scripts/ort-env.sh >/dev/null
source $D/cycle_pw; export PW_C PW_ALPHA
# 2026-10-15 12:40 (user): self-play with the newest chain net every generation (SP_CHAMP=0), not the
# gated champion: the n512 chain's nets are level with 660 (gate 972 0.516) and fresher data is more diverse.
# Gates still run (GATE_EVERY) and still set the champion, which no longer plays self-play.
export GEN_SECS=${GEN_SECS:-0} N1=${N1:-4000} LR=${LR:-3e-4} EPOCHS=${EPOCHS:-0.5} SP_CHAMP=${SP_CHAMP:-0} MIN_WINDOW=${MIN_WINDOW:-2} T2M_ONLY=${T2M_ONLY:-0} RESET_MIN=${RESET_MIN:-0}
# 2026-11-24: calibrated on champ 1452 @ 4000v: 0.615=23.4% Blue, 0.56=35.9% Blue, 0.50=53.1% Blue (30Y-34B).
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.53}
if [ -n "${DATA_MIN_GEN:-}" ]; then export DATA_MIN_GEN; fi
# 2026-10-18 (user): energy trains on searched roots only (--energy-min-group-visits 800; self-play
# writes root groups only, --energy-min-visits 0): interior turns under ~256 visits have one visit per
# child under c16 widening, so 87% of groups had uniform targets and the energy learned flat logits.
# 2026-10-18 23:00 (user): back to MAX targets (t2/: each kid at the best complete turn found below it,
# the node at the best of all) and restart from gen 1044: the energy-weighted mean chain (gens 1081-1096,
# archive_chain_1081_1096) scored 0.188 / 0.250 / 0/4 in featured games vs 660. Energy stays roots-only.
# 2026-10-22 00:55 (user): also learn the tier-1 target's distribution: --cdf trains a 64-output head
# (P(target > (k + 0.5) / 64), BCE each) on the trunk image, detached -- the nets and ONNX are unchanged;
# saved as nets/gen<g>/cdf.pt and continued gen to gen (from gen 1257's training on).
# 2026-10-25 (user): value losses MSE (learner default; MSE vs BCE 0.484 +- 0.044); the distribution heads are
# 4-scalar sinh-arcsinh on the logit scale (learner defaults --cdf-kind/--cdf2-kind sh4: ~99% of the 64-output head's
# gain, cdfparam/fit.py), early-stopped on held-out records within each training (--cdf-eval-every 20), for the
# tier-1 target (cdf_sh4.pt) and per tier-2 child (--cdf2, cdf2_sh4.pt). Both start fresh (new files).
# --freeze-bn (2026-11-15, user): frozen BN beat the --bn-recal 200 re-estimate 0.586 over 128 games (arch.sh J1, 10-28).
# Section 5 training upgrades (all env-overridable): lview_v2, global pooling bias, 8-block --t1-trunk,
# and real game outcome blending (--outcome-weight 0.2).
# NOTE on T1_TRUNK=1: warm-fitting ValueHead (1x1->8 conv) on frozen 8-block trunk shifts Tier-1 outputs by
# ~0.04 MAE vs gen1356's 14-block t2 root value (though MAE_vs_t1 is competitive). A/B test the --t1-trunk
# seed against gen1356 before relying on it, or set T1_TRUNK=0 (--t1-node, with prepare_v2_resume.py --t1-node)
# for exact 0.0000 step-0 Tier-1 function preservation.
LVIEW_V2=${LVIEW_V2:-1}
GPOOL=${GPOOL:-1}
# Empirical 128g check (2026-11-21): frozen-trunk ValueHead (--t1-trunk) scored 0.297 vs gen1365;
# exact --t1-node (v2_seed_node, 0.00e+00 diff) scored 0.484. Keep T1_TRUNK=0 until trunk is jointly trained.
T1_TRUNK=${T1_TRUNK:-0}
OUTCOME_WEIGHT=${OUTCOME_WEIGHT:-0.2}
# 2026-11-23 (rjudge-opus #371 + rjudge-carbon #377): match search's DEPTH_LAMBDA=0.5 terminal discount
# (raw {0,1} pulled winning Q_root to 0.850 > 0.795 terminal wins; z_d cuts target MSE 2.27x: 0.133 -> 0.059).
OUTCOME_DISCOUNT=${OUTCOME_DISCOUNT:-1}
# Energy head training (2026-11-22/23, user + rjudge-opus/carbon + 3-arm GPU ablation):
# - conv3x3_pool + pairwise_ver on fully visited 4000v roots only (--energy-min-visits 0, --energy-min-group-visits 3000).
# - --energy-detach: stop-gradient before ehead (1.63x faster training, zero T2Net/PosNet gradient interference).
# - --energy-max-gens 4: caps ESet to newest 4 gens (~19k 4k-visit groups), preventing 7.5 GiB ESet RAM growth.
ENERGY_WEIGHT=${ENERGY_WEIGHT:-0.2}
ENERGY_ARCH=${ENERGY_ARCH:-conv3x3_pool}
ENERGY_TARGET=${ENERGY_TARGET:-pairwise_ver}
ENERGY_TAU=${ENERGY_TAU:-0.05}
ENERGY_MIN_GROUP_VISITS=${ENERGY_MIN_GROUP_VISITS:-3000}
ENERGY_DETACH=${ENERGY_DETACH:-1}
ENERGY_MAX_GENS=${ENERGY_MAX_GENS:-4}
# Mixed precision on CUDA (auto: bf16 when supported else fp16; losses/holdout/ONNX stay fp32).
AMP=${AMP:-auto}
# Opt-in distribution heads (detached, unused by Rust/ONNX/cycle.sh; default 0 saves ~10-15s/gen).
CDF=${CDF:-0}
CDF2=${CDF2:-0}
# Deterministic CRC32 per-record holdout (eliminates #564 sliding-window holdout rotation contamination).
HASH_HOLDOUT=${HASH_HOLDOUT:-1}
# Cap held-out energy groups evaluated in holdout() (uniform across gens; 0 = all).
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
  LEARN_FLAGS="$LEARN_FLAGS --energy-weight $ENERGY_WEIGHT --energy-arch $ENERGY_ARCH --energy-target $ENERGY_TARGET --energy-tau $ENERGY_TAU --energy-min-group-visits $ENERGY_MIN_GROUP_VISITS"
  if [ "$ENERGY_DETACH" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-detach"; fi
  if [ "$ENERGY_MAX_GENS" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --energy-max-gens $ENERGY_MAX_GENS"; fi
  if [ "$CDF" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --cdf"; fi
  if [ "$CDF2" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --cdf2"; fi
  if [ "$HASH_HOLDOUT" = 1 ]; then LEARN_FLAGS="$LEARN_FLAGS --hash-holdout"; fi
  if [ "$HOLDOUT_ENERGY_MAX" != 0 ]; then LEARN_FLAGS="$LEARN_FLAGS --holdout-energy-max $HOLDOUT_ENERGY_MAX"; fi
  LEARN_FLAGS="$LEARN_FLAGS --value-loss mse --freeze-bn --amp $AMP"
fi
export LEARN_FLAGS
# 2026-11-23 (rebalance 92% T1 / 8% T2 + verified 200-step GPU ablation on gen1428):
# ROOTED_PER_T1=3 + ROOTED_MIN=24 (at EPOCHS=0.5) adds ~3 min/gen, gives 50% cleaner T2 targets,
# and lifts training steps 133 -> 200 (beat ep=0.5 on every metric: prior_exc, val_mse, node_mse, t1_mse, out_mse, e_t10).
TARGET_T1=${TARGET_T1:-9000}
ROOTED_PER_T1=${ROOTED_PER_T1:-3}
ROOTED_MIN=${ROOTED_MIN:-24}
ROOTED_N=${ROOTED_N:-0}
ROOTED_BUDGET=${ROOTED_BUDGET:-24000}
ROOTED_TASKS=${ROOTED_TASKS:-16}
ROOTED_INFLIGHT=${ROOTED_INFLIGHT:-8}
export T2_RECORDS="${T2_RECORDS:---target-t1 $TARGET_T1 --rooted-frac 1.0 --rooted-per-t1 $ROOTED_PER_T1 --rooted-secs 0 --rooted-min $ROOTED_MIN --rooted-n $ROOTED_N --rooted-budget $ROOTED_BUDGET --rooted-tasks $ROOTED_TASKS --rooted-inflight $ROOTED_INFLIGHT}"
# 2026-10-18 (user): t2m targets weight each distinct complete turn a rooted search reached by
# softmax(energy) (--rooted-energy-temp 1) instead of every descent equally: the equal mean over the
# 512 descents overweighted bad turns. Restarted from gen 660 with its energy head retrained alone on
# root groups (the rest of the net unchanged).
# 2026-10-15 20:45 (user): quick tier-2 descents everywhere (--quick, PW_SPEC's quick:) -- REVERTED
# 2026-10-17 20:00 (user): back to plain (full) descents everywhere, restarted from 660 at gen 1038. The
# quick chain slid: gates vs 660 996 0.516, 1008 0.434, 1020 0.367, 1032 0.359 (archive_chain_969_1036).
# The binary (0d586b5) now keeps incremental stats in tier-1 lattices too (default; exact), and
# lattice-gen replays CUDA graphs (--cuda-graph): tier 1 3.7x and tier 2 ~1.4x faster than plain
# descent with full scans (production-like run, gen 660).
REFILL_SESSIONS=${REFILL_SESSIONS:-2}
export POOL_GENS=${POOL_GENS:-20}
export OPEN_FLAGS="${OPEN_FLAGS:---start-turn-max 30 --even-open-tau 0.02 --even-open-tol 0.1 --random-handicap --cuda-graph --lattice-sessions $REFILL_SESSIONS}"
export T1_ARCH=pos:96x8 T2_ARCH=96x6
# Large trees: exclusive only (2026-10-25, user: large trees are the only data source, not an addition). The additive
# mode (cycle.sh BIG_* beside the normal generation) stays available but off.
# 2026-10-25 (user, option 1): at the next restart -- after the exclusive large-tree chain (xchain) decides --
# EXCLUSIVE=1 makes the large-tree generation the cycle's only data (BIG_SECS per gen, window WINDOW, TRAIN_STEPS fixed
# steps), and self-play + gates search with quickp + rp2 (quick tier-2 descents at fresh nodes only, plain PUCT at
# visited ones; widenings restart from a child's fates+moves prefix half the time): 0.594 +- 0.043 vs plain at equal
# time (1840 vs 800 visits, gen1365). Both stay off until the restart; set EXCLUSIVE=1 SEARCH=qprp2 then.
export EXCLUSIVE=${EXCLUSIVE:-0} TRAIN_STEPS=${TRAIN_STEPS:-268}
if [ "$EXCLUSIVE" = 1 ]; then
  export BIG_SECS=${BIG_SECS:-2400} BIG_N1=${BIG_N1:-4000} BIG_HMIN=${BIG_HMIN:-400} WINDOW=${WINDOW:-3}
else
  export BIG_SECS=0
fi
# 2026-11-03 (user): quickp + rp2 is THE base tier-2 framework for the cycle and all research -> default qprp2.
# Note: use '+' (not ',') inside t1x=...: steps-match splits --b on commas (main.rs:1818, 3038).
if [ "${SEARCH:-qprp2}" = qprp2 ]; then
  # 2026-11-03 (user): take (hard exclusion of returned turns) fully enabled in all contexts: --t2-take / t1x take=1
  # 2026-11-04 (user): reuse probability 0.5 -> 0.25 (tput13-15: +8.5% t1 turns; night71/72: 0.535 +- 0.031 vs 0.5 at
  # equal visits over 4 seeds, 7-13% less time per turn)
  SEARCH_FLAGS="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
  SEARCH_SPEC="quickp:"
  SEARCH_T1X="+rp=0.25+rl=2+take=1"
else
  SEARCH_FLAGS="--t2-take"
  SEARCH_SPEC=""
  SEARCH_T1X="+take=1"
fi
# Section 5 search upgrades (all configurable via env overrides before launching):
#   BACKUP_P=16              (--backup-p 16 / t1x bp=16; eliminates bp=inf winner's-curse inflation)
#   PW_C_DEEP=4              (--pw-c-deep 4 / t1x dc=4; opens ply-2/3 depth instead of 256-visit widening wall)
#   PLY_DEDUP=1              (--ply-dedup / t1x pd=1; dedup post-turn states ignoring ply)
#   KILL_REUSE_DEAD=1        (--kill-reuse-dead / t1x kws=1; clear dead vis.wstart links)
#   COMBAT_SPLIT=1           (--combat-split / t1x csplit=1; split Stage::Moves into combat then check-free non-combat)
#   T2_SPAWN_BUY_EVAL=1      (--t2-spawn-buy-eval / t1x t2si=1; fresh GPU eval on actual spawn purchases)
#   T2_EXP_CREDIT=1          (--t2-exp-credit 1 / t1x t2ec=1; 1-count prior-weighted expansion credit)
#   T2_KEEP_TAKEN_RETURNS=1  (--t2-keep-taken-returns / t1x t2kr=1; preserve taken sink returns for t2 PUCT & freshness)
#   PRI_DENOM_CAP=256        (--pri-denom-cap 256 / t1x pdc=256; prevent asymptotic root exploration cancellation)
#   CANON_SPAWNS=1           (--canon-spawns / t1x cspawns=1; canonical strictly-increasing purchase-action Stage::Spawns)
export BACKUP_P=${BACKUP_P:-16}
# 2026-11-22 (user): N1=4000 deep self-play with CorePool + within-Core Energy (dc=4, cpool=1, cpcs=2.5, cpew=0.025),
# verified +22 Elo (0.531, 68-60) vs 4400v base_dc4 and +2.24 SE (p=0.0077) over N=193 16k verdicts.
# 2026-11-23 (user): championship gates run at EVAL_N1=4000 with GATE_DEEP=1 (dc=4, cpool=1, cpcs=2.5, cpew=0.025)
# to match N1=4000 self-play identically (uncontended via GATE_SYNC=1, ~30-35 min once every 12 gens).
export EVAL_N1=${EVAL_N1:-4000}
PW_C_DEEP=${PW_C_DEEP:-4}
# 2026-11-24: calibrated 128g 4000v H2H on champ 1452 (two 64g seeds: 0.578 + 0.594 = 0.586 +- 0.044, 75-53, +60 Elo)
# verified cpew=0.035 + e1n=0.025 + e1nc=1 + cpdmin=600 beats cpew=0.025 at equal visits (harvesting 3.7x sharper e_1452).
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
COMBAT_SPLIT=${COMBAT_SPLIT:-1}
T2_SPAWN_BUY_EVAL=${T2_SPAWN_BUY_EVAL:-0}
T2_EXP_CREDIT=${T2_EXP_CREDIT:-1}
T2_KEEP_TAKEN_RETURNS=${T2_KEEP_TAKEN_RETURNS:-1}
PRI_DENOM_CAP=${PRI_DENOM_CAP:-256}
CANON_SPAWNS=${CANON_SPAWNS:-0}
# Fractional visits off by default (2026-11-22: fv=2 scored 0.477 +- 0.014 over 1,280 games vs fv=0);
# fast guided mutants ON (fmut3_g15_50: +2.40 SE in verdict_sel_deep_p16):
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
# 2026-10-21 (user: "add the cache"): --t2-cache-mb 2048 caches tier-2 expansions across the tier-2
# phase's fresh lattices (exact: a hit returns the net's own outputs). ABBA on gen1226: tier 2 37.8 -> 50.0
# nodes/s, 39% hits, peak RSS unchanged.
# 2026-10-24 (user, after the overnight experiments): MAX tier-1 backup in self-play (--backup-p inf; the tier-1
# targets follow it) and in gates (PW_SPEC t1x=bp=inf:). Max beat mean 156/256 = 0.609 +- 0.031 (gens 1356 and 1320,
# 800 and 1600 visits) and p=16 56/96 = 0.583; it also puts the tier-1 targets on the node value's scale (root
# targets 0.53 -> 0.59), so the node output's two targets agree. --t2-backfill 48 writes back-filled tier-2 records
# (t2b/, ~110k a gen, 47 MB) for later tests; the learner still reads t2/ only.
# 2026-11-03: --lattice-sessions 3 (tput9/10: +8% t1 values vs 2; 4 is +11% but 5.1 GB VRAM vs 3.9 GB, and the gate
# match runs beside self-play on the 8 GB card)
# 2026-11-04 (user): --inflight 16 (tput25/26: +8-13% new t1 turns vs 8; matches already search with 16 in flight,
# ~ serial in strength). Recommended config (rp 0.25 + inflight 16) vs old: +21% t1 turns, +22.5% game turns (tput27).
# 2026-11-04 (user: enable the throughput work for the cycle): the research build (exact DP legality, arena lattices,
# slim nodes, spawn-prior inheritance; everything else it adds is opt-in and off), spawn-prior inheritance on
# (+29% self-play turns/s, strength 0.516 over 192 games), the DP realizer on (exact; +8-16%), 24 games (+2.7%).
# LATTICE_SINK_TRUNKS=0 (2026-11-08, mem152): -17% memory per game at 3200, +5% (3200 x 8) / +8.5% (800 x 24) self-play turns/s,
# same search. Needs a cycle binary built from 2026-11-08 or later (older ones ignore it).
# Tier-1 value batching (2026-11-09, user: yes after a data-quality check): hold all tier-1 values and release them every
# 50 ms (t1all98 / t1b134 / t1b136: +3-8% self-play turns/s). vb154 data check: a net trained on batched data vs one trained on
# plain data (equal records): 0.531 / 0.465 (two seeds) = 0.498 over 256 games, held-out losses on unseen bn9 equal to +-0.001. Same
# binary caveat.
# t1b156: with LATTICE_SINK_TRUNKS=0 already on, batching adds only +1.9% (the two overlap).
# LATTICE_EVICT=1 (2026-11-09): drop the state of dead and never-visited lattice nodes, rebuilt exactly on demand (ev163/ev165:
# bit-identical games); mem164 ABBA at 3200 x 8: -1.06 GB RSS (-6.3%), rebuild cost <0.1%. Needs a binary with commit 03c5f05 (evictable lattice node states).
# STEPS_INC=1 (2026-11-15, user): incremental tier-2 option queries (+34-42% tier 2 on 10x10, ~+5% here); needs a
# cycle binary from 5984c78 or later.
# 2026-11-22 (Track A RAM & allocator safety at N1=1600):
# - MIMALLOC_PURGE_DELAY=5000 (default 10ms drove madvise/mmap_lock storms during heap growth).
# - GAMES=16 at N1=1600 (256 concurrent games vs 384 -> drops VmHWM ~19 GiB -> ~12.5 GiB on 0-swap host
#   while keeping 256 x 16 = 4,096 in-flight leaves feeding the GPU). All knobs env-overridable.
# 2026-11-23 (N1=4000 optimized binary eaa57cd + verified Arm B GPU sweep):
# - GAMES=4, LATTICE_SESSIONS=3, MIMALLOC_PURGE_DELAY=500, LATTICE_PIPE_MIN=64, LATTICE_T1_TRUNKS=1, LATTICE_ONE_STREAM=1:
#   12.72 GiB peak RSS (-3.3 GiB vs gen1427), +8.6% exp/s, +18.7% deep T1 rec/s, 74 rows/call (was 53).
# - TEMP1=0.5: cuts >5% move blunders 3.4x (38.6% -> 11.2%), doubles --keep-tree reuse (137 -> 267v/turn),
#   cleans real game outcomes & rooted T2 paths while keeping med(eff_moves)=28.
# - T2_BACKFILL=0: saves 138 MB/gen + ~30B unused Key::includes()/gen (t2b/ is unread by learner).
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
export GATE_THREADS=${GATE_THREADS:-32}
export GATE_SESSIONS=${GATE_SESSIONS:-2}
export FEATURED_PAIRS=${FEATURED_PAIRS:-2}
export CHUNK_PAIRS=${CHUNK_PAIRS:-32}
export GATE_EVERY=${GATE_EVERY:-0}
export CHECK_EVERY=${CHECK_EVERY:-4}
export CHECK_PAIRS=${CHECK_PAIRS:-16}
export CHECK_GATE_MIN=${CHECK_GATE_MIN:-0.50}
export GATE_SYNC=${GATE_SYNC:-1}
export STEPS_HANDOFF_BUDGET=${STEPS_HANDOFF_BUDGET:-64}
export MIMALLOC_PURGE_DELAY=${MIMALLOC_PURGE_DELAY:-500}
export LATTICE_PIPE_MIN=${LATTICE_PIPE_MIN:-64}
export LATTICE_T1_TRUNKS=${LATTICE_T1_TRUNKS:-1}
export LATTICE_ONE_STREAM=${LATTICE_ONE_STREAM:-1}
export BIN=${BIN:-$D/bin/minions-engine.cycle} STEPS_INC=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 LATTICE_SINK_TRUNKS=0 LATTICE_EVICT=1 LATTICE_T1_ALL=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1
export GEN_FLAGS="${GEN_FLAGS:---workers $WORKERS --games $GAMES --inflight $INFLIGHT --ramp-secs $RAMP_SECS --random-handicap --lattice-sessions $LATTICE_SESSIONS --pw-c $PW_C --pw-alpha $PW_ALPHA --game-log --cuda-graph --energy-min-visits 0 --t1-min-visits $T1_MIN_VISITS --temp1 $TEMP1 $TEMP1_MIN_FRAC_FLAG --dir1-frac $DIR1_FRAC $KEEP_TREE_FLAG --t2-cache-mb $T2_CACHE_MB --backup-p $BACKUP_P --t2-backfill $T2_BACKFILL}"
export PW_SPEC="pw=$PW_C/$PW_ALPHA:${SEARCH_SPEC}t1x=bp=${BACKUP_P}${GATE_T1X}:"
echo "=== cycle start: N1 $N1 temp1 $TEMP1 t1_min $T1_MIN_VISITS keep_tree $KEEP_TREE widening c $PW_C alpha $PW_ALPHA dc $PW_C_DEEP cpool $CORE_POOL cpew $CORE_POOL_EW bp $BACKUP_P even_bid $EVEN_BID_TARGET ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "===   SEARCH_FLAGS=$SEARCH_FLAGS" >> $D/cycle.log
echo "===   PW_SPEC=$PW_SPEC" >> $D/cycle.log
echo "===   LEARN_FLAGS=$LEARN_FLAGS" >> $D/cycle.log
echo "===   T2_RECORDS=$T2_RECORDS" >> $D/cycle.log
# Launched through the data dir's link to scripts/minions/lattice537/cycle.sh, so the process keeps the command
# line that monitoring and pause scripts look for ("bash data/models/minions/lattice537/cycle.sh").
exec setsid bash $D/cycle.sh >> $D/cycle.log 2>&1 < /dev/null
