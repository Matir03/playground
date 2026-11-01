#!/bin/bash
# Queue (2026-11-01 00:10): (1) user: with a much wider tier 2 (qprp2 + pw32), does bsn beat production's tier 1?
# bsnw12 tier 1 vs max-backup PUCT, both qprp2 pw32, gen1365 both seats, 800 visits, 32 pairs. (2) slot-head data:
# rw-value on 1500 unused game positions with RW_EXP_DUMP (per expansion: parent row + option slots) beside the usual
# rows + .prior sidecar (teacher prior per option), for the per-node policy/value head.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt
while pgrep -x poolg.sh > /dev/null; do sleep 30; done
BSN="pw=32/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+bsn=1+tsso=1+bspk=100000+tsa=0.0135:vprior=100:$G"
PRD="pw=32/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
if [ ! -f $O/bsn32.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "$BSN" --b "$PRD" --n1 800 --pairs 32 --threads 32 --seed 9801 --lattice-inflight 16 \
    --openings $D/openings_even256.bin --even-bid --game-log $O/bsn32.jsonl > $O/bsn32.log 2>&1 && touch $O/bsn32.done
fi
echo "$(date +%H:%M) q2 bsn tier 1 vs production tier 1, both qprp2 pw32, 800 visits: $(grep '^A score' $O/bsn32.log || tail -1 $O/bsn32.log)" >> $R
[ -f $O/slot_rows.done ] || { RW_GUIDE_PRIOR=1 RW_EXP_DUMP=$O/rows_slot.exp $BIN rw-value --positions $O/game_pool2.bin --net $D/nets/gen1356 \
  --first 4000 --count 1500 --k 16 --secs 30 --threads 16 --ep trt --guide-tau 0.03 --guide-c 1.0 --seed 111 --dump $O/rows_slot.bin \
  > /dev/null 2> $O/rows_slot.err && touch $O/slot_rows.done; }
echo "$(date +%H:%M) q2 slot rows: $(( $(stat -c %s $O/rows_slot.bin) / 262 )) rows, exp $(stat -c %s $O/rows_slot.exp) bytes" >> $R
echo "$(date +%H:%M) q2 done" >> $R
