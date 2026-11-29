#!/bin/bash
# Turn-lattice training loop (docs/minions-lattice.md), PRE-TRAINED from the
# Athenan/steps gen 537 (the user's call 2026-10-04, shelving the from-scratch
# lineage in data/models/minions/lattice at gen 76):
# - gen 0: tier 1 = steps gen 537 (res:32x4), tier 2 = the distilled lt1
#   (gen-537 values on lattice nodes, near-uniform priors; seed/lt1_t2.pt);
# - generations made with net 0 use the bridge instead (gen 537's value net
#   on lattice nodes, uniform priors), which beat greedy 13-3 where lt1 lost
#   2-14 to it;
# - openings: the start turn is geometric on 0, 1, ... (below the cap) with
#   mean START_MEAN (10), from a saved pool ($D/openings.bin) refilled to
#   POOL_CAP = max(POOL_MIN 4096, POOL_GENS 10 x the last generation's games)
#   whenever a generation leaves less than half;
# - LAG: generation G generates with net G-2 while net G-1 trains beside it;
# - gens 13-45 generated with the bridge (lattice search on a steps value
#   net, plus mid-turn tier-1 records); RETIRED from gen 46 (2026-10-04, the
#   user's call): generation uses the lattice nets again, and
# - from gen 46 the trunk reads full-turn positions only (T1_ARCH pos:32x4:
#   no decision planes or stage flags; converted from the res trunk), tier-1
#   trains on turn records only, tier 2 on the partial (lattice) records, and
#   every value target averages sink returns (complete turns) only;
# - from gen 46 (2026-10-05 02:20): the walk runs N2 (100) descents per
#   locked ply. At the default 20 its visit shares mostly echoed the net's
#   priors, and training on them made the player worse every generation
#   (gen 50 scored 0.20-0.28 vs gens 40/45; from gen 45, one gen of n2-20
#   data -> 0.234 vs gen 45, n2-100 data -> 0.484). Gens 46-59 (n2 20) are in
#   archive_n2_20/; the lineage resumed from gen 45 with gen 46 = gen 45's
#   n2-100 test data;
# - from gen 55 (2026-10-05 03:40), GATED: generation always uses the
#   champion ($D/champion, from gen 45); each candidate trains from the
#   champion on the last WINDOW gens, and every GATE_EVERY (2) gens plays it
#   (GATE_PAIRS 32 pairs, n1 100), taking over at >= GATE_MIN (0.50).
#   Ungated, every recipe drifted below gen 45 within a few gens. Tier-2
#   records come from the tier-1 search (--t2-from-t1: no walk; ~5x the
#   turns of the n2-100 walk);
# - from gen 101 (2026-10-05 evening), SELF-DISTILLATION with a 64x4 tier 2
#   (the user's calls): gen 100 is D0, a 64x4 tier 2 distilled from
#   Athenan-537 (bridge expansions, --distill-tau) over gen 60's trunk. It
#   beat gen 60 64-0 and Athenan-537 0.594, and fine-tuning it on any
#   --t2-from-t1 data wrecked it (0.02-0.27 vs itself: 87% of those prior
#   cells were one-hot). Generation now writes --sd-frac records (each kid
#   completed to a full turn, valued by tier 1; value = best completion,
#   prior = per-cell softmax at tau 0.02), which kept D0 intact (0.500).
#   Gens 81-92 (t2-from-t1 data) are in archive_t2_from_t1/; data/gen100
#   is the first self-distillation data, from D0;
# - from gen 201 (2026-10-06 ~02:00, the user's design): ONE value function
#   and a 64x6 trunk. Gen 200 is p64 (distilled/p64): trunk pos:64x6 and a
#   64x4 tier 2, trained from scratch on the Athenan distillation data with
#   --t1-from-t2 (tier-1 value = the tier-2 head's node value at the lattice
#   root); 0.531 vs D0, 0.672 vs Athenan-537. Candidates train with
#   LEARN_FLAGS --t1-from-t2. Tier-2 data stays --sd-frac: every visit-count
#   target tried (walk marginals, first steps, t2-from-t1) collapsed D0,
#   since in the order-free lattice a complete turn counts for all its
#   commitments. Gate matches time out after GATE_TIMEOUT (1800 s);
# - from 2026-10-06 ~19:15: tier-2 data is completed-Q walk records
#   (T2_RECORDS default --walk-cq --walk-inflight 1, N2 20): at each locked
#   node a fresh search whose first step selects on edge statistics; prior
#   target softmax(log prior + sigma * q), q the completed values min-max
#   normalized per variable (Gumbel MuZero). One round from gen 226 scored
#   0.500 (self-distillation's rounds: 0.45-0.56); self-distillation had
#   promoted twice in 70 gens (212, 226, then 274 after 23 failed gates).
#   Matches use lazy witnesses (d664997: the eager checks were the hangs);
# - matches every EVAL_EVERY (10) gens against gens g-10, g-20, g-40 and
#   Athenan gen 537 itself (no search), EVAL_PAIRS (4) pairs at EVAL_N1 (100).
# Env: START, GEN_SECS (600), WINDOW (4), EPOCHS (2), LR (1e-3), START_MEAN,
# GEN_FLAGS, LEARN_FLAGS, KEEP_DATA (12).
# Stop: touch $D/STOP (checked between generations).
# 2026-10-13 20:00: money probe retired (user: money is resolved); the
# ladder (eval_gen) runs detached, one opponent at a time through
# chunked_match.py, so the next generation never waits on it.
# 2026-10-08 02:30: SEPARATE TIER-2 PHASE from gen 438 (user's design):
# self-play writes no tier-2 records; it queues nodes on the path to each
# chosen turn (--rooted-frac 0.2) and, after GEN_SECS (now 300) of self-play,
# each queued node gets a from-scratch tier-2 MCTS rooted there (128
# descents, one per kid first, ending at complete turns valued by tier 1)
# for up to 290 s. Targets as self-distillation's (best complete turn per
# kid, per-cell softmax tau 0.02). Trial on gen436: 11.4 turns/s in self-play
# (6.7 with the sd walks), 52.5 rooted records/s. Old mode:
# T2_RECORDS="--sd-frac 0.3 --sd-descents 4" GEN_SECS=600.
# 2026-10-08 08:30 (user): more tier-1 time from gen 474 (baseline: chain gen 472): self-play
# 400 s, tier-2 phase 190 s (frac 0.1, ~10.5k records). Gates 438-466 were
# 0.44-0.55 vs champion 424; gen466 vs pre-switch gen436 0.539. Next if this
# does not help (vs gen466): raise tier-1 visits (N1, lattice-gen --n1, 400).
# 2026-10-08 12:30 (user): it did not help (gen488 vs gen472 0.508, champion
# 478 vs 472 0.539), so self-play tier-1 visits N1 400 -> 800 from gen 491
# (baseline: chain gen 489); the 400/190 split stays. Champion 496 (0.562
# vs 478). Half the turns queued half the nodes (6.8k records, the phase
# idle after ~125 s): rooted frac 0.1 -> 0.15 from gen 499 (~10k records).
# 2026-10-08 20:40 (user): LARGER NETS trial from gen 531: pos:96x8 trunk +
# 96x6 tier 2 (~3x params), grown by function matching gen526 (learner
# --teacher with a lattice-view teacher; 0.492 vs gen526), nets/genbig526 as
# the chain. Run with T1_ARCH=pos:96x8 T2_ARCH=96x6 RESET_MIN=0 (a chain
# reset to the small champion would break training). Gen526 is the baseline.
# 2026-10-08 21:00 (user): gates every 4 gens with 128 games (GATE_EVERY 4,
# GATE_PAIRS 64; were 2 and 32): the same eval cost (it overlaps self-play,
# <=2% of its throughput), SE 0.044 instead of 0.0625 -- the 0.562
# promotions of 478 and 496 were within the noise of that many gates.
# 2026-10-08 22:00 (user): bigger buffer: WINDOW 4 -> 8 gens, EPOCHS 2 -> 1
# (the same steps per gen and passes per record; each batch draws from twice
# the positions). Big-net gen534 vs small gen526 was 0.484 before this.
# 2026-10-08 23:30: RULES: cyclic moves + ghost rebate 0 (00d74e4); gen 547 is
# the first new-rules self-play. Champions since: 556 (0.555), 660 (0.562).
# Gen 648 vs gen 526: 0.555 +- 0.020 over 640 games.
# 2026-10-09 21:10 (user): STEPWISE SELF-PLAY from gen 664 (d4f9b5f): each turn
# is played one lattice commitment at a time with a full search at each
# (n1 800 for the turn's first, --step-n1 200 after, subtrees kept), the
# commitment sampled from its kids' tier-1 marginals at temp 1 + Dirichlet
# 0.3/0.25; each searched node is a tier-2 record (no walks, no rooted
# phase). Run with T2_RECORDS="--stepwise --step-n1 200 --rooted-frac 0"
# GEN_SECS=590 (the old 400 s self-play + 190 s rooted phase).
# 2026-10-13 00:10: TRAINING NEVER BESIDE SELF-PLAY either: the learner
# holds its whole window on the GPU, and since the bigger generations
# (2026-10-11) learner + self-play fill the 8 GB card; under driver 617.42
# that made the GPU reset 3 times in 5 min (gpuwatch.py killed the cycle).
# Self-play now starts after training (training.busy); the money probe takes
# gpu_match.lock. gpuwatch.py guards the GPU (holds/stops/kills; gpuwatch.log).
# 2026-10-12 21:45 (user): EVALS NEVER BESIDE TRAINING. A third GPU process
# (an eval match beside self-play + the learner) slowed training ~100x and,
# at full VRAM, preceded a Windows host crash (14:05; NVIDIA driver fault
# 13:49). Gate and featured matches run through chunked_match.py: chunks of
# 4 pairs, each started only while no learner runs, killed and rerun if one
# starts (SIGSTOP kept the VRAM), one chunk at a time (gpu_match.lock, which
# the inline ladder also takes). Their timeout is 6 h (waits included).
# 2026-10-12 00:30 (user): eval openings are 2 net-sampled turns + the two
# nets' even bid (steps-match --even-bid, now by the lattice value; the old
# bid read a stale, money-blind head) instead of the champion's filtered
# pool (gate_openings, kept but unused). Adjudication = net worth at the
# end of turn 30 (binary, from 2026-10-11 23:20); handicap std back to 1.
# 2026-10-11 21:50: FEATURED GAMES DETACHED too (gen 864's held the loop
# for ~40 min): one background eval job per gen -- featured, then gate.
# 2026-10-11 20:00 (user): GATES DETACHED (the loop no longer waits for
# them: a 128-game gate at 800 visits outlasts a generation), every GATE_EVERY
# 12 gens, GATE_THREADS 24 games at once.
# Self-play openings: --even-open-tau 0.05 -> 0.02 (OPEN_FLAGS): 300 openings
# dropped 656 as uneven instead of 1358, in 77% of the time (0.01: 579, 65%).
# 2026-10-11 19:30 (user): EVEN GATE STARTS (gate_openings, below) for gates
# and featured games; evals at EVAL_N1 800 visits; self-play handicaps
# N(3.5, 3) (lattice-gen default --handicap-std 3; was 1: the money slope had
# fallen to ~0); the self-play pool regenerated (no 0-turn openings: they
# skipped the evenness check and were ~13% of the pool).
# 2026-10-11 16:00 (user): the tier-2 phase keeps its ratio to self-play:
# --rooted-secs 190 -> 380 with GEN_SECS 800 (from gen 854).
# 2026-10-11 15:50 (user): EVALS A SMALL SHARE of compute: gate every
# GATE_EVERY 8 gens, no self-checks (SELF_EVERY 0; user: the gate is
# enough), featured every
# FEATURED_EVERY 4, ladder every EVAL_EVERY 20 (~10% of a gen's visits; a
# 400-visit gate is ~20% of one 800 s generation's).
# 2026-10-11 15:45 (user): TIER-1 PICK PLAYED again (GEN_FLAGS without
# --anchor): the anchored choice drew the played turn by descents, ~all 1,
# so ~uniform among the ~96 complete turns its search reached -- in gens
# 847-849 the played turn was not tier-1's pick in 87% of turns and among
# its top 12 in 11%. The rooted phase now takes its nodes from the path to
# the played (= picked) turn, as for gen 660. GENTLER TRAINING: LR 1e-3 ->
# 3e-4 and EPOCHS 1 -> 0.5 (each record trained on ~4 times over its window
# life, not 8): the holdout loss was often worse after a gen's training.
# Clean restart from 660 at gen 853: the anchored-choice data of gens
# 845-852 moved to data_anchor_845_852/. BIGGER GENERATIONS: GEN_SECS
# 400 -> 800 at EPOCHS 0.5 = the old steps per gen with half the reuse, and
# a gate gen's 400-visit matches (~35 min) mostly fit inside a generation;
# MIN_WINDOW 2 (= the old 4 gens of data) before the first training.
# 2026-10-11 15:30 (user): gates, self-checks and evals at EVAL_N1 400
# visits (was 100; ~4x their time, so a gate gen's lagged matches outlast
# its generation); FEATURED games every trained gen (featured_gen, below).
# 2026-10-11 14:30 (user): EXPLORER LOGS from gen 847: self-play writes
# every game to data/gen<g>/games/ (GEN_FLAGS --game-log; ~25 MB a gen, gone
# with the data after KEEP_DATA gens) and gates / self-checks write theirs to
# explorer/gate<g>.jsonl / self<g>.jsonl; the web UI's "Minions
# training-data explorer" reads both (web/explorer-plugin.ts).
# 2026-10-11 14:00 (user): RESTART FROM 660, no weight averaging (AVG_K
# unset: averaged vs raw was 0.492 / 0.484), tier-1 widening c=4 (k =
# ceil(4 * N^0.5)) in self-play (GEN_FLAGS --pw-c 4) AND in gates /
# self-checks (PW_SPEC, both seats): c=4 beat (1, 0.5) 0.648 at equal time
# and 0.719 at 800 visits. Gate scores from gen 845 are at c=4: not
# comparable with earlier ones. Champion-only self-play (SP_CHAMP=1), the
# champion is the gate (660). The c=1 data of gens 833-844 moved to
# data_c1_833_844/ (MIN_WINDOW 4: copies of 660 until 4 gens of c=4 data).
# Self-checks (vs g-8) need no AVG marker any more. 660's recipe and how
# this one differs: docs/minions-lattice-recipes.md.
# 2026-10-11 03:00: self-play CPU/throughput (training paused for it, the
# user's call): mimalloc + deferred checks (CPU -22%) and two runner
# sessions (--lattice-sessions 2: +16% expansions/s; the GPU was 37% busy
# behind one runner thread; 3 sessions no better). Peak RSS ~13 GB.
# 2026-10-11 01:00 (user): RANDOM STARTS back, kept even: no --from-start;
# the pool is refilled with OPEN_FLAGS="--start-turn-max 30 --even-open-tau
# 0.05 --even-open-tol 0.1 --random-handicap" (start turn uniform 0..28 at
# the 30-turn cap; each opening commitment weighted exp(-|v - 0.5| / 0.05);
# openings ending > 0.1 from even dropped). The old pool was deleted.
# 2026-10-11 00:30 (user): TRUE nets = weight averages. With AVG_K=4 each
# trained net is "raw" (nets/gen<g>raw, continues the chain via $D/chain and
# is appended to $D/raw_hist); the true gen-g net (nets/gen<g>, marked AVG)
# is the mean of the last AVG_K raw nets' weights, BatchNorm re-estimated on
# the window (learner --average). Gates, champions and self-play use true
# nets; at gate gens the true net also plays gen g-8 ("self:" lines).
# 2026-10-10 23:35: MEAN targets for the main chain (the user's rule: mean
# still >= ~max after a couple of gens). h2h mean vs max: 0.516 (770),
# 0.445 (774), 0.516 (778); vs 660: max 0.344 / 0.383, mean 0.406 / 0.375
# (772 / 776). The chain continues from gen 778m with LEARN_FLAGS
# --t2-sub t2m; the shadow chain is off. For scale, in the current gate
# format older nets also lose to 660: gen 556 0.383, gen 648 0.430.
# 2026-10-10 21:30 (user): MAX vs MEAN rooted tier-2 targets, several gens
# each way. Self-play (champion) writes both (--rooted-mean-too; t2/ = best
# completion, t2m/ = mean), with the rooted fraction 0.15 -> 0.5 (the phase
# finished its queue in ~55 of 190 s). Both chains restart from 660 on
# t2m-carrying gens only (T2M_ONLY=1, MIN_WINDOW 4): main = max (gates,
# promotes), shadow = mean (SHADOW=1: gate-m + h2h lines, never promotes).
# Handicaps N(3.5, 1) from gen 764. Run with SP_CHAMP=1 MIN_WINDOW=4
# T2M_ONLY=1 SHADOW=1 T2_RECORDS="--rooted-frac 0.5 --rooted-secs 190
# --rooted-mean-too" plus the GEN_FLAGS / archs below.
# 2026-10-14 23:45 (user): RESTART FROM 660 with 4x the tier-2 visits: the
# rooted tier-2 phase runs 512 descents per node (was 128; start_cycle.sh
# T2_RECORDS). Gates of the c16 chain stayed below 660 (936 0.414, 948
# 0.426). Its data (gens 957-968: c4/c16 self-play, rooted-n 128) is in
# archive_chain_961_968; nets/gen961-967 stay in nets/. nets/gen968 is a
# COPY of 660 and the chain file points to it; the cycle started with
# START=969. MIN_WINDOW 2 as before: gen 969's data alone trains nothing.
# 2026-10-10 20:15 (user): the chain slid (gates 758 0.42, 760 0.40, 764
# 0.37 vs 660, each self-playing the newest chain net). Reset to 660 again;
# chain nets 757-766 and the data they generated are in archive_chain_757_766
# (gen 757 is a COPY of 660 so the loop resumes); SP_CHAMP=1 from gen 759.
# 2026-10-10 18:45: gen 754 (trained from 660 on gen 754's data alone: 19k
# tier-1 records) gated 0.23, 755 0.14, 756 0.16 vs 660. Chain reset to
# 660; nets and data of gens 755-757 dropped; MIN_WINDOW=4: self-play with
# 660, no training, until the window holds 4 generations of fixed-search
# data (gens 754-757), then train from 660.
# 2026-10-10 18:15 (user): from gen 755 every self-play game draws its
# handicap from BID_MIN..BID_MAX (--random-handicap), so the value head
# learns money (gen 660 could not bid). Gates (steps-match defaults) now
# start after 2 net-sampled opening turns at handicap 3.
# 2026-10-10 17:00 (user): RESTART WITH THE SEARCH FIX from champion 660 at
# gen 754. Every earlier generation ran tier 1 with 64 visits in flight,
# which raced progressive widening (visits piled onto the first-found turns:
# 79 of 400 on turns with Q < 0.3 vs 6 serial); fixed in 9cbde00. Data of
# gens 742-753 moved to data_biased/ (out of the window). Self-play: 16
# games x 8 in flight with a 60 s ramp, anchored turn choice (--anchor: the
# played turn drawn from a rooted tier-2 search at a node on the path to
# the noisily picked turn), every game from the initial position
# (--from-start; the opening pool is unused). Gates: steps-match defaults
# (16 in flight, fixed). Run with T1_ARCH=pos:96x8 T2_ARCH=96x6 RESET_MIN=0
# START=754 GEN_FLAGS="--workers 16 --games 16 --inflight 8 --ramp-secs 60
# --anchor --from-start".
# 2026-10-10 01:00 (user): the stepwise tier-2 targets (tier-1 marginals) cost
# ~100+ Elo: gates vs 660 fell 0.492, 0.383, 0.367, 0.359, 0.273 (gens
# 664-680). From gen 684: one search a turn, the played turn chosen by
# stepping down its lattice with marginals + noise (no re-search;
# --stepwise without --step-search), tier 2 trained on the rooted phase
# again (its nodes drawn from that path). Chain reset to 660 (nets/gen683 is
# a copy of it); the marginal records of gens 664-683 moved to t2_marginal/.
# Run with T2_RECORDS="--stepwise --rooted-frac 0.15 --rooted-secs 190".
# 2026-10-07 23:00: TIER-1 PRIOR UNIFORM from gen 424 (6d04480): the lattice
# path prior lost to a uniform one 0.427 over 384 games; VPRIOR (100, i.e.
# --value-prior-tau: softmax(child value / tau)) feeds self-play and both
# gate seats (VPRIOR=0: the path prior again).
# 2026-10-06 22:00: LATTICE VIEW (f97c06c, the user's design). Tier 2 reads the
# original position + decisions (lview.rs), outputs per-kind slots (fates /
# moves / spawns) plus node value, position value (= tier 1) and energy
# (trained on t1e/ groups). gen 300 = 274 redistilled on Athenan-537 lview
# data (distill_lv/); from gen 301 self-distill (--sd-frac 0.3) lview data.
# Completed-Q (gens 278-290) never promoted (0.42-0.53 vs 274).
# 2026-10-07 00:50: translated/Athenan-trained lview nets lost 0.36-0.42 vs 274
# (gens 300-308): the weight translation alone scored 0.219. gen 299 = 274
# function-matched on its own outputs (--teacher, teacher_lv/) with tier 1 =
# node value at the root (--t1-node; the separate position-value output did
# not generalize from record roots): 0.500 vs 274. Champion 299 from gen 311.
# 2026-10-07 02:55: gens 310-320 at parity with 299 (0.47-0.55): from gen 323
# self-distill takes the best of 4 descents per kid (--sd-descents 4).
# 2026-10-07 03:50: CHAINED from gen 327 (CHAIN=1): every gen trained from the
# champion could never accumulate sub-gate gains; now each trains from the
# previous one (chain file), self-play uses the newest, reset at <= 0.40.
cd /home/matir/playground; source scripts/ort-env.sh >/dev/null
D=data/models/minions/lattice537
# The lineage's scripts (tracked; data stays in $D, which links back to them).
S=scripts/minions/lattice537
S537=data/models/minions/steps/nets/gen537
# BIN may come from start_cycle.sh (2026-11-04: the research build, not target/release).
BIN=${BIN:-./target/release/minions-engine}
PY=python/.venv/bin/python
GEN_SECS=${GEN_SECS:-400}
WINDOW=${WINDOW:-8}
EPOCHS=${EPOCHS:-1}
LR=${LR:-1e-3}
T1_ARCH=${T1_ARCH:-pos:64x6}
# 2026-10-25: value losses MSE (learner default --value-loss mse; MSE vs BCE 0.484 +- 0.044 over 128 games).
LEARN_FLAGS=${LEARN_FLAGS:---lview --t1-node --energy-weight 0.2 --value-loss mse}
# Lattice-view records (lview.rs) for generation; empty for the old view.
LV=${LV---lview}
T2_ARCH=${T2_ARCH:-64x4}
EVAL_EVERY=${EVAL_EVERY:-20}
KEEP_DATA=${KEEP_DATA:-12}
# 2026-11-24: calibrated on champ 1452 @ 4000v (0.50 = 53.1% Blue, 30Y-34B).
export EVEN_BID_TARGET=${EVEN_BID_TARGET:-0.53}
# Optional floor on generation numbers included in training windows (0 = no floor).
DATA_MIN_GEN=${DATA_MIN_GEN:-0}
mkdir -p $D/data $D/nets $D/explorer
rm -f $D/gate.lock $D/evals.lock $D/training.busy $D/gate.busy
if [ ! -f $D/nets/gen0/meta.json ]; then
  echo "=== gen 0: steps gen 537 + lt1 tier 2 ($(date +%T))"
  $PY python/minions_lattice_learner.py --export-only --t1 $S537/net.pt --t1-arch $T1_ARCH --init $D/seed/lt1_t2.pt --arch $T2_ARCH --out $D/nets/gen0 > $D/nets/gen0.train.log 2>&1 || { tail $D/nets/gen0.train.log; exit 1; }
fi
is_lview_v2_net() {  # returns 0 iff net dir $1 has "lview_v2": true in meta.json or lattice.json
  local d=$1 f
  for f in "$d/meta.json" "$d/lattice.json"; do
    [ -f "$f" ] && grep -q '"lview_v2"[[:space:]]*:[[:space:]]*true' "$f" && return 0
  done
  return 1
}
if [ -z "$START" ]; then
  START=1
  for g in $(ls $D/data | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do [ -f $D/data/gen$g/DONE ] && START=$((g + 1)); done
  # Resuming from a freshly prepared seed net (e.g. nets/gen1366 in $D/chain while last DONE data is gen1365):
  # advance START to chain + 1 so new data does not collide with the seed net generation.
  if [ "${CHAIN:-1}" = 1 ] && [ -f "$D/chain" ]; then
    b_init=$(cat "$D/chain" 2>/dev/null || true)
    if [[ "$b_init" =~ ^[0-9]+$ ]] && [ -f "$D/nets/gen$b_init/meta.json" ] && [ $((b_init + 1)) -gt $START ]; then
      START=$((b_init + 1))
    fi
  fi
fi
gen=$START
POOL=$D/openings.bin
pool_size() { [ -f $POOL ] && echo $((($(stat -c %s $POOL) - 8) / 133)) || echo 0; }
onnx_of() { echo $D/nets/gen$1; }
champ() { cat $D/champion 2>/dev/null || echo 200; }
# CHAIN=1: each generation trains from the previous one and self-play uses
# the newest net (the chain); the gate still promotes champions, and a chain
# gen scoring <= RESET_MIN vs the champion resets the chain to it.
base() { if [ "${CHAIN:-1}" = 1 ] && [ -f $D/chain ]; then cat $D/chain; else champ; fi; }
# Gate candidate $1: it takes over at >= GATE_MIN vs the champion AND an
# Athenan-537 (no search) score within ANCHOR_SLACK of the champion's
# (champion.anchor). The chain resets to the champion at <= RESET_MIN vs it
# or an Athenan score more than ANCHOR_DROP below the champion's: in-lineage
# gates alone let the chain drift (2026-10-07: 0.719 -> 0.531 vs Athenan
# over gens 299-348 while every gate read ~0.5).
# User (10:20): keep training the chain through such readjustment, so both
# anchor conditions are OFF by default (slack/drop 1): the score is logged.
anchor_score() {  # anchor_score <gen>
  timeout ${GATE_TIMEOUT:-7200} $BIN steps-match --a $D/nets/gen$1 --b $S537/value_sparse.onnx --pairs ${GATE_PAIRS:-32} --n1 ${EVAL_N1:-800} --threads 16 --seed $(($1 * 1000 + 11)) 2>&1 \
    | sed -n 's/^A score \([0-9.]*\).*/\1/p'
}
# Even gate starts (user, 2026-10-11): the champion's own even openings,
# generated once per champion -- candidates as the self-play pool's (start
# turn 1-10, commitments weighted toward even, handicap 3: the champion may
# not price money), then kept only if a 400-visit search by the champion
# values them within 0.08 of even (static values predicted that for 18%).
# The old starts (2 random turns at handicap 3) were lopsided: in gate 856
# the same colour won both games of 49 of 64 pairs.
gate_openings() {  # gate_openings <champion>: prints the file
  local c=$1 f=$D/gate_openings_$1.bin t=$D/gate_openings_tmp
  if [ ! -f $f ]; then
    rm -rf $t; mkdir -p $t
    $BIN lattice-gen --out $t/out --onnx $D/nets/gen$c --start-turn-mean 10 --seed $((c * 7 + 1)) --pool $t/cand.bin --refill-to 600 \
      --start-turn-max 10 --even-open-tau 0.05 --even-open-tol 0.1 --handicap 3 --workers 8 > $t/refill.log 2>&1
    $BIN filter-openings --net "${PW_SPEC-pw=4/0.5:}vprior=$VPRIOR:$D/nets/gen$c" --pool $t/cand.bin --out $f --n1 400 --tol 0.08 \
      --count ${GATE_PAIRS:-64} --threads 8 > $t/filter.log 2>&1 || cp $t/cand.bin $f
    rm -rf $t
  fi
  echo $f
}
VPRIOR=${VPRIOR:-100}
VP=$([ "$VPRIOR" != 0 ] && echo "vprior=$VPRIOR:")
# Gates and self-checks search with the self-play widening (PW_SPEC; the
# match default is k = ceil(1 * N^0.5)).
VP="${PW_SPEC-pw=4/0.5:}$VP"
gate_gen() {  # 2026-10-19 (user): 64 games, 8 of them featured: gate.sh
  BIN=$BIN VP=$VP bash $S/gate.sh $1
}
check_gen() {  # 2026-11-28 (user): smaller periodic eval match every CHECK_EVERY (4) gens: eval_match.sh
  BIN=$BIN VP=$VP bash $S/eval_match.sh $1
}
# Featured games (user, 2026-10-11): every trained gen plays FEATURED_PAIRS
# (8) pairs against the champion at EVAL_N1 visits with both nets searching
# every turn (steps-match --shadow; only the mover's search is played), for
# the explorer's node-by-node comparison: explorer/featured<g>.jsonl.
featured_gen() {
  local g=$1 c=$(champ)
  [ -f $D/nets/gen$g/COPY ] && return 0
  timeout ${GATE_TIMEOUT:-21600} python3 $S/chunked_match.py $BIN steps-match --a $VP$D/nets/gen$g --b $VP$D/nets/gen$c --pairs ${FEATURED_PAIRS:-8} --n1 ${EVAL_N1:-800} --threads 16 --seed $((g * 1000 + 3)) --opening-turns 2 --even-bid --game-log $D/explorer/featured$g.jsonl --shadow 2>&1 \
    | sed -n "s/^A score \([0-9.]*\).*/  featured: gen $g vs champion gen $c scored \1 (16 games, both nets searching every turn)/p"
}
refill() {  # refill <net> <mean> <cap>
  local t=$(date +%s)
  $BIN lattice-gen --out $D/data/refill --onnx $(onnx_of $1) --start-turn-mean $2 --seed $RANDOM \
    --pool $POOL --refill-to $3 $OPEN_FLAGS > $D/data/refill.log 2>&1 || { echo "  pool refill failed"; tail -3 $D/data/refill.log; }
  rm -rf $D/data/refill
  echo "  pool refilled to $(pool_size) (cap $3) in $(($(date +%s) - t))s with gen$1"
}
START_MEAN=${START_MEAN:-10}
train_gen() {
  local g=$1 data="" w try
  local prev=$D/nets/gen$(base)
  # Clean V1/V2 window isolation: never mix V1 and lview_v2 data in the same training window.
  local want_v2=0
  if is_lview_v2_net "$prev" || [[ " $LEARN_FLAGS " == *" --lview-v2 "* ]]; then
    want_v2=1
  fi
  for w in $(seq $((g - WINDOW + 1)) $g); do
    [ "$w" -lt "${DATA_MIN_GEN:-0}" ] && continue
    [ -f $D/data/gen$w/DONE ] || continue
    if [ "$want_v2" = 1 ]; then
      [ -f $D/data/gen$w/LVIEW_V2 ] || continue
    else
      [ ! -f $D/data/gen$w/LVIEW_V2 ] || continue
    fi
    { [ "${T2M_ONLY:-0}" = 0 ] || [ -d $D/data/gen$w/t2m ]; } && data="$data $D/data/gen$w"
  done
  # Large-tree data (BIG_SECS): the last BIG_WINDOW generations' harvested records, a fixed BIG_SHARE of each tier-2
  # batch; the steps over the cycle records stay as without them (--steps-from other).
  local big="" bflags=""
  for w in $(seq $((g - ${BIG_WINDOW:-4} + 1)) $g); do
    [ "$w" -lt "${DATA_MIN_GEN:-0}" ] && continue
    [ -f $D/data/big$w/DONE ] || continue
    if [ "$want_v2" = 1 ]; then
      [ -f $D/data/big$w/LVIEW_V2 ] || continue
    else
      [ ! -f $D/data/big$w/LVIEW_V2 ] || continue
    fi
    big="$big $D/data/big$w"
  done
  [ -n "$big" ] && bflags="--t2-sub t2,t2h --t2h-share ${BIG_SHARE:-0.25} --steps-from other"
  data="$data$big"
  # MIN_WINDOW: below that many generations of compatible data, no training -- gen g
  # is a copy of the chain's net (marked COPY; gates and evals skip it).
  # One generation from scratch cost 660 -> 0.23 (2026-10-10, gen 754).
  local have=$(echo $data | wc -w)
  if [ $have -lt ${MIN_WINDOW:-1} ]; then
    echo "=== gen $g: $have of ${MIN_WINDOW} generations of $([ "$want_v2" = 1 ] && echo v2 || echo v1) data: no training, a copy of gen $(base) ($(date +%T))"
    rm -rf $D/nets/gen$g; cp -r $prev $D/nets/gen$g; touch $D/nets/gen$g/COPY
    return 0
  fi
  local ep=$EPOCHS
  if [ "${EXCLUSIVE:-0}" = 1 ]; then
    # Exclusive large-tree data: every gen dir holds harvested tier-2 records (t2h); TRAIN_STEPS fixed steps per gen
    # (the record count grows with the harvest, so epochs would not hold the training compute fixed).
    bflags="--t2-sub t2,t2h"
    local n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[1:], sub='t2,t2h'); print(len(r))" $data)
    ep=$(python3 -c "print(${TRAIN_STEPS:-268}*512/(max($n,1)*0.95))")
  fi
  echo "=== gen $g: train on$data ($(date +%T))"
  for try in 1 2; do
    $PY python/minions_lattice_learner.py --data $data --t1 $prev/net.pt --t1-arch $T1_ARCH --init $prev/t2.pt --arch $T2_ARCH \
      --out $D/nets/gen$g.tmp --epochs $ep --lr $LR --seed $g --t1-batch ${T1_BATCH:-256} $LEARN_FLAGS $bflags > $D/nets/gen$g.train.log 2>&1 && break
    echo "train failed (try $try)"; tail -5 $D/nets/gen$g.train.log
    [ $try = 2 ] && return 1
    sleep 30
  done
  if [ "${AVG_K:-0}" -gt 0 ]; then
    # The trained ("raw") net continues the chain; the true gen-g net is the
    # mean of the last AVG_K raw nets' weights (BatchNorm re-estimated).
    rm -rf $D/nets/gen${g}raw; mv $D/nets/gen$g.tmp $D/nets/gen${g}raw
    [ "${CHAIN:-1}" = 1 ] && echo ${g}raw > $D/chain
    echo ${g}raw >> $D/raw_hist
    grep -E '^(t2:|holdout)' $D/nets/gen$g.train.log | sed 's/^/  /'
    local avg=$(tail -n ${AVG_K} $D/raw_hist | sed "s|^|$D/nets/gen|" | tr '\n' ' ')
    $PY python/minions_lattice_learner.py --data $data --t1 $D/nets/gen${g}raw/net.pt --t1-arch $T1_ARCH --init $D/nets/gen${g}raw/t2.pt --arch $T2_ARCH \
      --out $D/nets/gen$g.tmp --seed $g --average $avg $LEARN_FLAGS > $D/nets/gen$g.avg.log 2>&1 || { echo "average failed"; tail -5 $D/nets/gen$g.avg.log; return 1; }
    rm -rf $D/nets/gen$g; mv $D/nets/gen$g.tmp $D/nets/gen$g; touch $D/nets/gen$g/AVG
    echo "  gen $g = mean of $(tail -n ${AVG_K} $D/raw_hist | tr '\n' ' ')"
    grep -E '^holdout after' $D/nets/gen$g.avg.log | sed 's/^/  (mean) /'
    return 0
  fi
  rm -rf $D/nets/gen$g; mv $D/nets/gen$g.tmp $D/nets/gen$g
  [ "${CHAIN:-1}" = 1 ] && echo $g > $D/chain
  grep -E '^(t2:|holdout)' $D/nets/gen$g.train.log | sed 's/^/  /'
}
# SELF_BACK (8): at gate gens, the true gen g also plays gen g - SELF_BACK
# (both true nets) -- progress against itself, beside the champion gate.
self_gate() {
  local g=$1 b=$(($1 - ${SELF_BACK:-8})) sc
  [ -f $D/nets/gen$g/meta.json ] && [ -f $D/nets/gen$b/meta.json ] && [ ! -f $D/nets/gen$g/COPY ] && [ ! -f $D/nets/gen$b/COPY ] || return 0
  sc=$(timeout ${GATE_TIMEOUT:-7200} $BIN steps-match --a $VP$D/nets/gen$g --b $VP$D/nets/gen$b --pairs ${GATE_PAIRS:-64} --n1 ${EVAL_N1:-800} --threads 16 --seed $((g * 1000 + 5)) --game-log $D/explorer/self$g.jsonl 2>&1 \
    | sed -n 's/^A score \([0-9.]*\).*/\1/p')
  echo "  self: gen $g vs gen $b scored $sc ($(date +%T))"
}
# SHADOW=1: a second chain trained on the same windows with the rooted
# records' MEAN targets (t2m/, lattice-gen --rooted-mean-too) instead of the
# best-completion ones: nets/gen<g>m, chain file chain_m. Logged only, never
# promoted: "gate-m" vs the champion (same seed, so the same openings as the
# main gate) and "h2h" mean vs max at gens = 2 mod GATE_EVERY.
shadow_gen() {
  local g=$1 data="" w try
  local cm=$(cat $D/chain_m)
  local prev=$D/nets/gen$cm
  local want_v2=0
  if is_lview_v2_net "$prev" || [[ " $LEARN_FLAGS " == *" --lview-v2 "* ]]; then
    want_v2=1
  fi
  for w in $(seq $((g - WINDOW + 1)) $g); do
    [ "$w" -lt "${DATA_MIN_GEN:-0}" ] && continue
    [ -f $D/data/gen$w/DONE ] && [ -d $D/data/gen$w/t2m ] || continue
    if [ "$want_v2" = 1 ]; then
      [ -f $D/data/gen$w/LVIEW_V2 ] || continue
    else
      [ ! -f $D/data/gen$w/LVIEW_V2 ] || continue
    fi
    data="$data $D/data/gen$w"
  done
  local have=$(echo $data | wc -w)
  if [ $have -lt ${MIN_WINDOW:-1} ]; then
    echo "=== gen ${g}m: $have of ${MIN_WINDOW} generations of mean-target data: no training, a copy of gen $cm ($(date +%T))"
    rm -rf $D/nets/gen${g}m; cp -r $prev $D/nets/gen${g}m; touch $D/nets/gen${g}m/COPY
    return 0
  fi
  echo "=== gen ${g}m: train (mean targets) on$data ($(date +%T))"
  for try in 1 2; do
    $PY python/minions_lattice_learner.py --data $data --t2-sub t2m --t1 $prev/net.pt --t1-arch $T1_ARCH --init $prev/t2.pt --arch $T2_ARCH \
      --out $D/nets/gen${g}m.tmp --epochs $EPOCHS --lr $LR --seed $g --t1-batch ${T1_BATCH:-256} $LEARN_FLAGS > $D/nets/gen${g}m.train.log 2>&1 && break
    echo "train (mean) failed (try $try)"; tail -5 $D/nets/gen${g}m.train.log
    [ $try = 2 ] && return 1
    sleep 30
  done
  rm -rf $D/nets/gen${g}m; mv $D/nets/gen${g}m.tmp $D/nets/gen${g}m
  echo ${g}m > $D/chain_m
  grep -E '^(t2:|holdout)' $D/nets/gen${g}m.train.log | sed 's/^/  /'
}
shadow_gate() {
  local g=$1 c=$(champ) sc
  [ -f $D/nets/gen${g}m/COPY ] && return 0
  sc=$(timeout ${GATE_TIMEOUT:-7200} $BIN steps-match --a $VP$D/nets/gen${g}m --b $VP$D/nets/gen$c --pairs ${GATE_PAIRS:-64} --n1 ${EVAL_N1:-800} --threads 16 --seed $((g * 1000 + 7)) 2>&1 \
    | sed -n 's/^A score \([0-9.]*\).*/\1/p')
  echo "  gate-m: gen ${g}m vs champion gen $c scored $sc ($(date +%T))"
}
shadow_h2h() {
  local g=$1 sc
  { [ -f $D/nets/gen${g}m/COPY ] || [ -f $D/nets/gen$g/COPY ]; } && return 0
  sc=$(timeout ${GATE_TIMEOUT:-7200} $BIN steps-match --a $VP$D/nets/gen${g}m --b $VP$D/nets/gen$g --pairs ${GATE_PAIRS:-64} --n1 ${EVAL_N1:-800} --threads 16 --seed $((g * 1000 + 9)) 2>&1 \
    | sed -n 's/^A score \([0-9.]*\).*/\1/p')
  echo "  h2h: gen ${g}m (mean) vs gen $g (max) scored $sc ($(date +%T))"
}
# Every MONEY_EVERY (8) gens: how the new net(s) value money (money-probe:
# yellow's value vs extra dollars after sampled openings; gen 660's curve
# is flat, slope 0.0000/$). Gates move to --even-bid once it is steep and
# monotone (the user's plan, 2026-10-10).
money_gen() {
  local g=$1 t
  for t in $g ${SHADOW:+${g}m}; do
    [ -f $D/nets/gen$t/COPY ] && continue
    flock $D/gpu_match.lock $BIN money-probe --net $D/nets/gen$t --positions 64 --seed $((g * 1000 + 3)) 2>/dev/null | sed -n '2,5p' | sed "s/^ */  money gen $t: /"
  done
}
# Matches against earlier generations: EVAL_PAIRS pairs (random openings,
# seats swapped) at EVAL_N1 tier-1 visits a turn, against gens g-10, g-20,
# g-40 where they exist (~90 s per opponent beside generation: ~4% of the
# cycle at EVAL_EVERY 10).
eval_gen() {
  local g=$1 bs="" k
  [ -f $D/nets/gen$g/COPY ] && return 0
  for k in 10 20 40; do [ $((g - k)) -ge 0 ] && [ -f $D/nets/gen$((g - k))/meta.json ] && bs="$bs $D/nets/gen$((g - k))"; done
  bs="$bs $D/nets/gen100 $S537/value_sparse.onnx"
  echo "=== gen $g: matches ($(date +%T))"
  # One opponent at a time through chunked_match.py (never beside training).
  for b in $bs; do
    echo "  B $b"
    timeout ${GATE_TIMEOUT:-7200} python3 $S/chunked_match.py $BIN steps-match --a $D/nets/gen$g --b $b --pairs ${EVAL_PAIRS:-4} --n1 ${EVAL_N1:-800} --threads 16 --seed $((g * 1000)) 2>&1 \
      | grep -E 'A score|^Error' | sed "s/^/  /"
  done
  echo "  matches done ($(date +%T))"
}
while [ ! -f $D/STOP ]; do
  lagged=""
  if [ -f $D/nets/gen$((gen - 1))/meta.json ]; then
    spnet=$((gen - 1))
  elif [ -f $D/nets/gen$((gen - 2))/meta.json ]; then
    spnet=$((gen - 2)); lagged=$((gen - 1))
  else
    echo "missing $D/nets/gen$((gen - 1))"; exit 1
  fi
  f=$START_MEAN
  if [ -n "$lagged" ]; then
    # Touch training.busy synchronously before spawning the subshell so the wait loop
    # below cannot race ahead of it (eliminates the old `sleep 2` workaround).
    touch $D/training.busy
    (
      train_gen $lagged || { rm -f $D/training.busy; exit 1; }
      do_gate=0
      do_check=0
      if [ "${GATE_EVERY:-0}" -gt 0 ] && [ $(( lagged % ${GATE_EVERY:-0} )) = 0 ]; then
        do_gate=1
      elif [ "${CHECK_EVERY:-4}" -gt 0 ] && [ $(( lagged % ${CHECK_EVERY:-4} )) = 0 ]; then
        do_check=1
      fi
      if [ "${GATE_SYNC:-0}" = 1 ] && [ $((do_gate + do_check)) -gt 0 ] && [ ! -f $D/evals.lock ]; then
        touch $D/gate.busy
      fi
      rm -f $D/training.busy
      if [ "${SHADOW:-0}" = 1 ]; then shadow_gen $lagged || { rm -f $D/gate.busy; exit 1; }; fi
      # Evals run detached (featured games, then the gate): self-play and
      # training go on with the current champion, and a promotion applies
      # from the generation after the gate ends. One eval job at a time
      # ($D/evals.lock holds its gen): featured games are skipped while one
      # runs, a gate waits for it.
      # 2026-10-19 (user: "we don't need this many evals"): the gate is the
      # only eval -- 64 games every GATE_EVERY gens, 8 of them the featured
      # games (gate.sh); the separate featured matches and the ladder are
      # retired. A gate due while another still runs is skipped, not queued
      # (three stale gates had queued up behind slow ones).
      # 2026-11-23: GATE_SYNC=1 runs the gate synchronously while holding
      # $D/gate.busy so self-play waits. With LATTICE_SESSIONS=3 + CUDA graphs
      # (~4.5 GB VRAM), a concurrent two-net steps-match (~3.5 GB) fills the
      # 8 GB card and slows both ~30x; uncontended 64g takes ~5 min every 12 gens.
      # 2026-11-28 (user): also run smaller eval-only matches every CHECK_EVERY (4)
      # gens (CHECK_PAIRS=16 -> 32 games in 1 wave) on non-gate multiples of 4.
      if [ "$do_gate" = 1 ] || [ "$do_check" = 1 ]; then
        if [ "$do_gate" = 1 ]; then eval_kind=gate; eval_fn=gate_gen; else eval_kind=eval; eval_fn=check_gen; fi
        if [ "${GATE_SYNC:-0}" = 1 ]; then
          if [ ! -f $D/evals.lock ]; then
            echo $lagged > $D/evals.lock
            echo "  evals: gen $lagged $eval_kind synchronous ($(date +%T))"
            $eval_fn $lagged >> $D/cycle.log 2>&1
            rm -f $D/evals.lock
          else
            echo "  evals: gen $lagged $eval_kind skipped (gen $(cat $D/evals.lock) still evaluating)"
          fi
          rm -f $D/gate.busy
        elif [ ! -f $D/evals.lock ]; then
          echo $lagged > $D/evals.lock
          ( $eval_fn $lagged; rm -f $D/evals.lock ) >> $D/cycle.log 2>&1 &
          echo "  evals: gen $lagged $eval_kind in the background ($(date +%T))"
        else
          echo "  evals: gen $lagged $eval_kind skipped (gen $(cat $D/evals.lock) still evaluating)"
        fi
      fi
      if [ "${SELF_EVERY:-0}" -gt 0 ] && [ $((lagged % ${SELF_EVERY:-0})) = 0 ]; then self_gate $lagged; fi
      if [ "${SHADOW:-0}" = 1 ] && [ "${GATE_EVERY:-0}" -gt 0 ] && [ $((lagged % ${GATE_EVERY:-0})) = 2 ]; then shadow_h2h $lagged; fi
      # The ladder runs detached so it never holds up the next generation
      # (2026-10-13: waiting on it idled self-play 13 min); the money probe
      # is retired (money is priced: ~0.09/$ from gen 868 on).
      # Ladder retired 2026-10-19 (user); eval_gen is kept but never called.
      exit 0
    ) > $D/nets/gen$lagged.cycle.out 2>&1 &
    lagpid=$!
  fi
  # Training (and synchronous gates when GATE_SYNC=1) never share the GPU with
  # self-play: together they fill the 8 GB card (thrashing ~30x or resetting).
  while [ -f $D/training.busy ] || [ -f $D/gate.busy ]; do sleep 1; done
  # Resolve spnet AFTER training/gate finishes so self-play uses the freshly trained
  # gen-(g-1) net (and newly promoted champion if SP_CHAMP=1) instead of a 1-gen stale net.
  spnet=$(base)
  # SP_CHAMP=1: the champion plays self-play; training still continues the
  # chain (AlphaGo Zero's split: best player generates, trainer keeps going).
  [ "${SP_CHAMP:-0}" = 1 ] && spnet=$(champ)
  echo "=== gen $gen: generate with gen$spnet (champion $(champ)), start-turn mean $f ($(date +%T))"
  if [ ! -f $POOL ]; then refill $spnet $f ${POOL_MIN:-4096}; fi
  for try in 1 2; do
    rm -rf $D/data/gen$gen
    if [ "${EXCLUSIVE:-0}" = 1 ]; then
      # Exclusive large trees (2026-10-25, user: the only data, tier 1 and tier 2, so no visit is wasted): BIG_SECS
      # of stepwise self-play at BIG_N1 visits per base move; --keep-tree (the played turn's search goes on),
      # --harvest-t1 (each tier-1 node one record with final statistics when it leaves the search), tier-2 harvest
      # >= BIG_HMIN with kid targets; SEARCH_FLAGS (quickp + rp2: 0.594 vs plain at equal time).
      $BIN lattice-gen --out $D/data/gen$gen --onnx $(onnx_of $spnet) --secs $BIG_SECS --start-turn-mean $f --seed $((1000 + gen)) \
        --pool $POOL --n1 ${BIG_N1:-4000} --n2 ${N2:-20} --stepwise --step-search --step-n1 ${BIG_N1:-4000} --rooted-frac 0 \
        --value-prior-tau $VPRIOR $LV --workers 8 --games 2 --inflight 16 --pw-c ${PW_C:-16} --pw-alpha ${PW_ALPHA:-0.5} --game-log --cuda-graph \
        --backup-p ${BACKUP_P:-inf} --harvest-min ${BIG_HMIN:-400} --random-handicap --keep-tree --harvest-t1 --energy-min-visits 800 \
        ${BIG_FLAGS---harvest-kid-turns 1 --harvest-implicit --step-uniform-frac 0.25} $SEARCH_FLAGS > $D/data/gen$gen.log 2>&1
      st=$?
      ls $D/data/gen$gen/t2h/chunk_*.bin > /dev/null 2>&1 && [ $st = 0 ] && break
    else
      $BIN lattice-gen --out $D/data/gen$gen --onnx $(onnx_of $spnet) --secs $GEN_SECS --start-turn-mean $f \
        --seed $((1000 + gen)) --pool $POOL --n1 ${N1:-800} --n2 ${N2:-20} ${T2_RECORDS:---rooted-frac 0.15 --rooted-secs 190} $LV --value-prior-tau $VPRIOR $GEN_FLAGS $SEARCH_FLAGS > $D/data/gen$gen.log 2>&1
      st=$?
      ls $D/data/gen$gen/t2/chunk_*.bin > /dev/null 2>&1 && [ $st = 0 ] && break
    fi
    echo "generation failed (status $st, try $try)"; tail -5 $D/data/gen$gen.log
    if [ $try = 2 ]; then [ -n "$lagged" ] && wait $lagpid; exit 1; fi
    sleep 60
  done
  if is_lview_v2_net $(onnx_of $spnet); then touch $D/data/gen$gen/LVIEW_V2; fi
  touch $D/data/gen$gen/DONE
  grep -E '^  [0-9]+s:' $D/data/gen$gen.log | tail -1
  # Large trees (2026-10-25, user: switch as long as they are no worse; big chain vs control pooled 0.539 +- 0.025):
  # BIG_SECS of stepwise self-play, each base move searched to BIG_N1 tier-1 visits (inherited visits count), the
  # tier-2 nodes with >= BIG_HMIN visits below harvested (node targets, and kid targets from them: BIG_FLAGS).
  if [ "${BIG_SECS:-0}" -gt 0 ] && [ "${EXCLUSIVE:-0}" != 1 ]; then
    rm -rf $D/data/big$gen; cp $D/openings.bin $D/data/big$gen.pool.bin
    $BIN lattice-gen --out $D/data/big$gen --onnx $(onnx_of $spnet) --secs $BIG_SECS --start-turn-mean $f --seed $((5000 + gen)) \
      --pool $D/data/big$gen.pool.bin --n1 ${BIG_N1:-4000} --n2 ${N2:-20} --stepwise --step-search --step-n1 ${BIG_N1:-4000} --rooted-frac 0 \
      --value-prior-tau $VPRIOR $LV --workers 8 --games 2 --inflight 16 --pw-c ${PW_C:-16} --pw-alpha ${PW_ALPHA:-0.5} --game-log --cuda-graph \
      --backup-p ${BACKUP_P:-inf} --harvest-min ${BIG_HMIN:-400} --random-handicap ${BIG_FLAGS---harvest-kid-turns 1 --harvest-implicit --step-uniform-frac 0.25} \
      > $D/data/big$gen.log 2>&1 && ls $D/data/big$gen/t2h/chunk_*.bin > /dev/null 2>&1 && { if is_lview_v2_net $(onnx_of $spnet); then touch $D/data/big$gen/LVIEW_V2; fi; touch $D/data/big$gen/DONE; }
    rm -f $D/data/big$gen.pool.bin
    echo "  big trees: $(grep -E '^ *[0-9]+s: games' $D/data/big$gen.log | tail -1 | cut -c1-160) $([ -f $D/data/big$gen/DONE ] || echo FAILED)"
  fi
  grep -E '^    (thread|lattice runner)' $D/data/gen$gen.log | tail -2
  echo "  data: $(du -sh $D/data/gen$gen | cut -f1)"
  games=$(grep -E '^  [0-9]+s: games' $D/data/gen$gen.log | tail -1 | sed 's/.*games \([0-9]*\).*/\1/')
  cap=$((${POOL_GENS:-10} * ${games:-0})); [ $cap -lt ${POOL_MIN:-4096} ] && cap=${POOL_MIN:-4096}
  left=$(pool_size)
  echo "  pool: $left left of cap $cap"
  if [ $left -lt $((cap / 2)) ]; then refill $spnet $f $cap; fi
  # Keep the newest KEEP_DATA generations of data.
  for g in $(ls $D/data | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do
    [ $g -le $((gen - KEEP_DATA)) ] && rm -rf $D/data/gen$g $D/data/gen$g.log $D/data/big$g $D/data/big$g.log
  done
  if [ -n "$lagged" ]; then
    wait $lagpid; st=$?
    cat $D/nets/gen$lagged.cycle.out
    [ $st = 0 ] || { echo "gen $lagged training failed"; exit 1; }
  fi
  gen=$((gen + 1))
done
echo "stopped ($(date +%T))"
