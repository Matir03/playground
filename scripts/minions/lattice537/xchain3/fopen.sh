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
# Smoke match with the file (2 pairs, 100 visits); on failure drop it so the chains fall back to random openings.
if [ -f $D/openings_even256.bin ]; then
  $D/xchain3/minions-engine steps-match --a "pw=16/0.5:t1x=bp=inf:vprior=100:$D/nets/gen1365" --b "pw=16/0.5:t1x=bp=inf:vprior=100:$D/nets/gen1365" \
    --pairs 2 --n1 100 --threads 4 --seed 1 --openings $D/openings_even256.bin --even-bid > $D/openings_even256.smoke.log 2>&1
  if grep -q '^A score' $D/openings_even256.smoke.log; then echo "$(date +%H:%M) fopen smoke ok: $(grep '^A score' $D/openings_even256.smoke.log)" >> $D/xchain3/night.txt
  else mv $D/openings_even256.bin $D/openings_even256.bin.failed; echo "$(date +%H:%M) fopen smoke FAILED (random openings kept): $(tail -1 $D/openings_even256.smoke.log)" >> $D/xchain3/night.txt; fi
fi
