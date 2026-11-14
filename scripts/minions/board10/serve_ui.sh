#!/bin/bash
# The 10x10 lattice player for the UI (2026-11-13, user: "serve the 10x10 on the UI"): engine :7105 + lattice panel
# :7107 from the board10 build (bin/minions-engine.ui, a copy of target-b10's), with the cycle's eval search (PW_SPEC,
# vprior 100, 800 visits a turn -- the setting that beat greedy 32-0; the panel can change visits) and the newest net.
# Frontend: cd web && VITE_MINIONS_N=10 npm run dev (http://127.0.0.1:5173). Run only on demand; stop after.
# Usage: scripts/minions/board10/serve_ui.sh [net dir] [visits]
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/board10
NET=${1:-$D/nets/$(ls $D/nets | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n | tail -1 | sed 's/^/gen/')}
N1=${2:-800}
SPEC="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100:$NET"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 LATTICE_EVICT=1 STEPS_INC=1
echo "serving $NET at $N1 visits"
exec ${BIN:-$D/bin/minions-engine.ui} serve --lattice-net "$SPEC" --lattice-n1 $N1 --lattice-inflight 16
