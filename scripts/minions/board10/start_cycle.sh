#!/bin/bash
# Launch the board10 cycle (2026-11-10) with lattice537's current recipe (scripts/minions/lattice537/start_cycle.sh,
# qprp2 branch, EXCLUSIVE=0) apart from the from-scratch settings: LR 1e-3, 1 epoch, window 4 (cycle.sh) and 3000 tier-1
# records per gen at first (lattice537: 9000); from 2026-11-10 12:40 (user: bigger gens and batches) 12000 records, tier-2
# batch 1024 (was 512) and tier-1 batch 512 (was 256).
# 12 games per worker (lattice537: 24): gen 2 at 24 reached 23 GB RSS and memguard killed it (gen 1, random net: 15 GB).
cd /home/matir/playground
D=data/models/minions/board10
if ps -eo args | grep -q "^bash $D/cycle.sh"; then
  echo "=== start_cycle: a cycle is already running; not starting another ($(date '+%m-%d %T'))" >> $D/cycle.log
  exit 0
fi
source scripts/ort-env.sh > /dev/null
export MINIONS_N=10 PW_C=16 PW_ALPHA=0.5
export LEARN_FLAGS="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits ${EMIN:-200} --cdf --cdf2 --value-loss mse --energy-chunk-kids 1024 --energy-recal-batch 32 --batch ${T2_BATCH:-512}"
export T1_BATCH=${T1_BATCH:-512}
export T2_RECORDS="--target-t1 ${TARGET_T1:-12000} --rooted-frac 1.0 --rooted-per-t1 2 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000"
# Endgame-heavy openings (user 2026-11-10 12:40): start turn MAX_TURNS - G, G geometric with median FROM_END (5: median start
# turn 25); START_MEAN=0 so the cycle's --start-turn-mean does not override it. (Was uniform on turns 1-28 via --start-turn-max.)
export START_MEAN=0
export OPEN_FLAGS="--even-open-tau 0.02 --even-open-tol 0.1 --random-handicap --cuda-graph"
# Opening depth and turns left: the curriculum in cycle.sh ($D/curriculum, from 2026-11-13).
# Small net until it converges (user 2026-11-10 12:40; the 96x8/96x6 nets of gens 0-7 are in archive_nets_96x8_gen7).
# 2026-11-10 18:35: size sweep pick (cal/size1-3): trunk 128x10 = 64x6 on throughput; 160x12 OOMs the learner at batch 512;
# tier 2 64x4+ costs ~15% on tier 2. Tier-2 batch 512 (1024 OOMs with this trunk).
export T1_ARCH=${T1_ARCH:-pos:128x10} T2_ARCH=${T2_ARCH:-32x4}
# 2026-11-10 18:55 (user, from cal1): 8 games per worker, 8 in flight; 200 visits per move at first (faster convergence; energy groups
# need >= EMIN 200 child visits, was 800 at 800 visits).
export N1=${N1:-200}
# 2026-11-11 (user): no evals until the nets converge. 2026-11-13 (user): self-play evals (gen g vs gen g-6) from 3 gens
# after the curriculum's final medians (cycle.sh eval_due); EVAL_GREEDY=1 adds the greedy bot.
export EVAL_EVERY=${EVAL_EVERY:-6} EVAL_AFTER=${EVAL_AFTER:-3}
# 2026-11-13 11:45 (user): evals also against the greedy bot; 21:30 (user): dropped again -- the nets crush it
# (gens 74 and 80: 32-0), so it no longer measures anything. EVAL_GREEDY=1 brings it back.
export EVAL_GREEDY=${EVAL_GREEDY:-0}
# 2026-11-13 16:00 (user): no cash jitter -- the nets' even bid only (greedy matches: the net's bid, both seat orders
# on each position); net-vs-net evals give every game its own opening (MATCH_NET_UNPAIRED).
# 22:00 (user): back to seat-swapped pairs for net-vs-net too -- unpaired, the nets' bid left the second seat winning
# ~3/4 (gens 80, 86: first mover won 8/32, 7/32), noise a pair cancels.
export MATCH_MONEY_JITTER=${MATCH_MONEY_JITTER:-0} MATCH_NET_UNPAIRED=${MATCH_NET_UNPAIRED:-0}
# 2026-11-13 09:40 (user): back to real 30-turn games (no turns-left relabel; the curriculum moves the depth only).
export FULL_GAMES=${FULL_GAMES:-1}
# 2026-11-13 11:25 (user): the opening depth stays at a fixed median (the curriculum's end) with 10% of games from the
# start position (depth 0); 11:35 (user): median 6, not 10 ($D/curriculum set to 6 directly).
export OPEN_MIN=${OPEN_MIN:-6} OPEN_ZERO=${OPEN_ZERO:-0.1}
# 2026-11-14 (user): randomize the money difference at every game start -- the nets misjudge opening money (evals:
# the even bid left the second seat winning 24-29/32), likely from seeing too few uneven starts. Changing it rebuilds the pool.
export OPEN_MONEY=${OPEN_MONEY:-4}
# 2026-11-11: the 4096-opening pool lasted ~2.6 gens of 10 (gens 10, 13 partly, 14-15 fully played inline openings, which
# do not get OPEN_FLAGS = a different start distribution). Refill every 2 gens, 6144 openings.
export REFILL_EVERY=${REFILL_EVERY:-2} POOL_MIN=${POOL_MIN:-6144}
# 2026-11-10 21:06 (t2cal2): tier-2 phase --rooted-tasks 8 (11.9 vs 10.7 searches/s at 16, 4.5 GB less RSS; concurrency only).
# 2026-11-11 00:20 (twin1, gen 9 net, 2006 nodes searched at 4/8/16 in flight): 16 vs 8 differs no more than 4 vs 8 (node target
# diff -0.0002 both, r 0.998/0.997, kids targeted equal, best-choice agreement 0.883/0.884, prior KL 0.0177 both) -> --rooted-inflight 16.
export SEARCH_FLAGS="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
export STEPS_INC=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 LATTICE_SINK_TRUNKS=0 LATTICE_EVICT=1 LATTICE_T1_ALL=1 LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1
export GEN_FLAGS="--workers 16 --games ${GAMES:-8} --inflight ${INFLIGHT:-8} --rooted-tasks ${RTASKS:-8} --rooted-inflight ${RINFLIGHT:-16} --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c $PW_C --pw-alpha $PW_ALPHA --game-log --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --t2-backfill 0"
# + separators: a match's --b list splits on commas (gen 6's eval vs gen 0 broke on them)
export PW_SPEC="pw=$PW_C/$PW_ALPHA:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:"
echo "=== cycle start ($(date '+%m-%d %T'))" >> $D/cycle.log
exec setsid bash $D/cycle.sh >> $D/cycle.log 2>&1 < /dev/null
