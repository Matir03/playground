#!/bin/bash
# Flat CPU profile of board10 production self-play (user 2026-11-15: can tier 2 be made cheaper on CPU?), 150 s of
# gen109 self-play with the cycle's flags and env, the tier-1 phase only (no rooted tier-2 records). Waits for the
# deep-game pilot. perf: flat (perf_event_paranoid 2: no call graphs).
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/board10; O=$D/prof
source <(grep '^export' scripts/minions/board10/start_cycle.sh)
while ps -eo args | grep -q "^/bin/bash scripts/minions/lattice537/policy/deepgame_mix.sh"; do sleep 15; done
cp $D/openings.bin $O/pool.bin
/usr/lib/linux-tools/6.8.0-149-generic/perf record -F 299 -o $O/perf.data -- $D/bin/minions-engine lattice-gen --out $O/gen --onnx $D/nets/gen109 \
  --secs ${SECS:-150} --start-turn-mean 0 --seed 4242 --pool $O/pool.bin --n1 200 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 \
  $GEN_FLAGS --open-turns-median 10 --open-turns-spread 3 $SEARCH_FLAGS > $O/gen.log 2>&1
/usr/lib/linux-tools/6.8.0-149-generic/perf report -i $O/perf.data --stdio --sort sym 2>/dev/null | grep -v "^#" | grep -v "^$" | head -80 > $O/flat.txt
echo "done $(date +%T)"
