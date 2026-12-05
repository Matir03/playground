#!/bin/bash
# The 10x10 lattice player for the UI: engine :7105 + lattice panel :7107 from
# the board10 cycle build (bin/minions-engine.cycle), with the current V2 + Section 5 +
# CorePool + within-Core Energy search and the newest net (default 800 visits; panel can change).
# Frontend: cd web && VITE_MINIONS_N=10 npm run dev (http://127.0.0.1:5173). Run only on demand; stop after.
# Usage: scripts/minions/board10/serve_ui.sh [net dir] [visits]
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/board10
NET=${1:-$D/nets/$(ls $D/nets | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n | tail -1 | sed 's/^/gen/')}
N1=${2:-800}
SPEC="pw=12/0.5:quickp:t1x=bp=16+rp=0.25+rl=2+take=1+dc=4+cth=1+tsa=0.0008+tsb=0.0001+cpool=1+cpcs=2.5+cpew=0.035+cpburst=16+cpbscreen=4+cpbmin=2+cpdmin=48+cpbcap=0.5+e1n=0.025+e1nc=1+e1nstrict=1+pd=1+kws=1+csplit=1+t2ec=1+t2kr=1+pdc=256+mut=0.5+mf=1+mgt=1.5+vpnoinh=1+mutd=0+c=0.75+ews=1:vprior=100:$NET"
export LATTICE_CUDA_GRAPH=1 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 LATTICE_EVICT=1 STEPS_INC=1 LATTICE_ONE_STREAM=1 LATTICE_HS_CACHE=1 LATTICE_SINK_TRUNKS=0 STEPS_HANDOFF_BUDGET=64 STEPS_FATE_DISPROVE=1 STEPS_LEGAL=1 STEPS_EXACT_MEMO=1 MIMALLOC_PURGE_DELAY=500
echo "serving $NET at $N1 visits"
exec ${BIN:-$D/bin/minions-engine.cycle} serve --lattice-net "$SPEC" --lattice-n1 $N1 --lattice-inflight 16
