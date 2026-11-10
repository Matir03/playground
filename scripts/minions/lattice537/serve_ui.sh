#!/bin/bash
# The lattice player for the UI (bot vs human / bot vs bot), with the best single-game settings found 2026-11-05 (overnight.md, sgq122,
# m116, m120): CUDA graphs (serve now defaults them on; 3.3x), p=16 backup (scales with visits), 64 in flight + drop end stragglers
# (tail .95; ~free in strength at 3200, 1.7x faster), 3200 visits a turn (~1.2-1.5 s/turn on this laptop). The panel can change visits.
# Keep in flight <= visits/50 (64 at 3200; at 1600 use 32 -- 64 pooled 0.42 there). Below ~1600 visits use bp=inf (max) and ifr=12.
# 2026-11-10 (user): + continuous batching, lattice prepares on 1 worker thread, waiting visits woken on change
# (t1x cb=16+ap=1+wake=1: ~8% faster per search, run-level ap190) and exact state eviction (LATTICE_EVICT=1).
# Usage: scripts/minions/lattice537/serve_ui.sh [net dir] [visits]
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
NET=${1:-data/models/minions/lattice537/nets/gen1365}
N1=${2:-3200}
SPEC="pw=16/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dp=1+si=1+tail=0.95+cb=16+ap=1+wake=1:vprior=100:$NET"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 LATTICE_EVICT=1
exec ${BIN:-data/models/minions/lattice537/bin/minions-engine.ui} serve --lattice-net "$SPEC" --lattice-n1 $N1 --lattice-inflight 64
