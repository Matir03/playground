#!/bin/bash
# Balanced match openings (2026-10-27): in the random 2-turn even-bid openings, 42-58 of 64 pairs were won by the same
# seat in both games, so only the discordant pairs carried information (~1/4 of the nominal power). Keep openings of the
# lattice-gen pool whose gen1365 search (400 visits) is within 0.08 of even; 256 of them -> openings_even256.bin.
cd /home/matir/playground
while pgrep -x phase.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537
[ -f $D/openings_even256.bin ] || $D/xchain3/minions-engine filter-openings --net "pw=16/0.5:vprior=100:$D/nets/gen1365" --pool $D/openings.bin \
  --out $D/openings_even256.bin --n1 400 --tol 0.08 --count 256 --threads 8 > $D/openings_even256.log 2>&1
echo "$(date +%H:%M) fopen: $(tail -1 $D/openings_even256.log)" >> $D/xchain3/night.txt
