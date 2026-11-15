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
export GEN_SECS=0 LR=3e-4 EPOCHS=0.5 SP_CHAMP=0 MIN_WINDOW=2 T2M_ONLY=0 RESET_MIN=0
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
export LEARN_FLAGS="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --cdf2 --value-loss mse --freeze-bn"
# 2026-10-14 23:45 (user): tier-2 phase descents per node 128 -> 512 (budget 16000 expansions).
# 2026-10-15 00:30 (user): --rooted-secs 900 -> 2400: at n 512 the phase searches ~6.7 nodes/s, and gen 969
# dropped 7204 of 13777 nodes at 900 s. 2400 s covers ~16k nodes (long generations are fine).
# 2026-10-16 02:00 (user): no time caps. Self-play stops at 9000 tier-1 records (quick gens 995-997 wrote
# 7.9-9.9k in 800 s), and the tier-2 phase searches 3 nodes per tier-1 record (27k), drawn at random from
# every path node (--rooted-frac 1.0; the old frac 0.5 queued ~3.0 per record, and 2400 s dropped ~3.5k of them).
# 2026-10-16 09:30 (user): 3 -> 2 tier-2 nodes per tier-1 record (18k; tier 2 was 69% of a ~67 min gen).
export T2_RECORDS="--target-t1 9000 --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000"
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
export OPEN_FLAGS="--start-turn-max 30 --even-open-tau 0.02 --even-open-tol 0.1 --random-handicap --cuda-graph"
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
if [ "${SEARCH:-qprp2}" = qprp2 ]; then
  # 2026-11-03 (user): take (hard exclusion of returned turns) fully enabled in all contexts: --t2-take / t1x take=1
  # 2026-11-04 (user): reuse probability 0.5 -> 0.25 (tput13-15: +8.5% t1 turns; night71/72: 0.535 +- 0.031 vs 0.5 at
  # equal visits over 4 seeds, 7-13% less time per turn)
  export SEARCH_FLAGS="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take" SEARCH_SPEC="quickp:" SEARCH_T1X=",rp=0.25,rl=2,take=1"
else
  export SEARCH_FLAGS="--t2-take" SEARCH_SPEC="" SEARCH_T1X=",take=1"
fi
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
export BIN=$D/bin/minions-engine.cycle STEPS_INC=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 LATTICE_SINK_TRUNKS=0 LATTICE_EVICT=1 LATTICE_T1_ALL=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1
export GEN_FLAGS="--workers 16 --games 24 --inflight 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c $PW_C --pw-alpha $PW_ALPHA --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 48"
export PW_SPEC="pw=$PW_C/$PW_ALPHA:${SEARCH_SPEC}t1x=bp=inf${SEARCH_T1X}:"
echo "=== cycle start: widening c $PW_C alpha $PW_ALPHA ($(date '+%m-%d %T'))" >> $D/cycle.log
# Launched through the data dir's link to scripts/minions/lattice537/cycle.sh, so the process keeps the command
# line that monitoring and pause scripts look for ("bash data/models/minions/lattice537/cycle.sh").
exec setsid bash $D/cycle.sh >> $D/cycle.log 2>&1 < /dev/null
