#!/bin/bash
# Hard exclusion in tier 2 (user 2026-10-30): every turn returned to tier 1 is taken out of its lattice (Lattice::take;
# t1x take=1, lattice-gen --t2-take), so descents never repeat a known turn and exhausted subtrees die. 66% of
# production widening descents were repeats; soft inhibition (backing up 0) only cut that to 55% and was null.
# 1) repeat rate / turns in 150 s self-play, ABBA; 2) take vs plain, 256 games, gen1365 both sides.
cd /home/matir/playground
while pgrep -x vc2.sh > /dev/null; do sleep 30; done
WATCH=vtake.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/take; BIN=$O/minions-engine; G=$D/nets/gen1365; R=$O/results.txt
GF="--workers 16 --games 4 --inflight 16 --ramp-secs 30 --random-handicap --lattice-sessions 2 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.5 --reuse-level 2"
run() {  # run <tag> <extra>
  rm -rf "${O:?}/rep_$1"; cp $D/openings.bin $O/rep_$1.pool.bin
  $BIN lattice-gen --out $O/rep_$1 --onnx $G --secs 150 --start-turn-mean 10 --seed 4711 --pool $O/rep_$1.pool.bin \
    --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 $GF $2 > $O/rep_$1.log 2>&1
  echo "$(date +%H:%M) $1 exit $?: $(grep -E '^ *[0-9]+s: games' $O/rep_$1.log | tail -1 | grep -oE 'turns [0-9]+|widening descents [0-9]+ \([0-9.]+% repeats\)' | tr '\n' ' ') $(grep -iE 'panic|error' $O/rep_$1.log | head -1 | cut -c1-150)" >> $R
  rm -rf "${O:?}/rep_$1"
}
# 2026-10-30 13:30: run 1 (results_run1.txt): repeats 66% -> 1%, turns +15%, but takeA panicked -- a taken lattice was
# handed to the next search without the played child's children (fixed in search()); rerun with the fix.
[ -n "$SKIP_RUNS" ] || { run plainA ""; run takeA "--t2-take"; run takeB "--t2-take"; run plainB ""; }
if grep -E "take[AB] exit" $R | grep -qv "exit 0"; then echo "$(date +%H:%M) take runs failed: no match" >> $R; exit 1; fi
OPEN="--openings $D/openings_even256.bin --even-bid"; Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2"
if [ ! -f $O/take_vs_plain.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "$Q+take=1:vprior=100:$G" --b "$Q:vprior=100:$G" --pairs 128 --n1 800 --threads 32 --seed 7301 $OPEN \
    --game-log $O/take_vs_plain.jsonl > $O/take_vs_plain.log 2>&1 && touch $O/take_vs_plain.done
  echo "$(date +%H:%M) take_vs_plain: $(grep '^A score' $O/take_vs_plain.log || tail -2 $O/take_vs_plain.log)" >> $R
fi
# 13:57: take vs plain at equal visits 0.500+-0.031. Equal time: take is ~20% faster in self-play (1313 vs 1093
# turns per 150 s), so take n1 960 vs plain 800.
if [ ! -f $O/take960_vs_plain800.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a "$Q+take=1:vprior=100:$G" --b "$Q:vprior=100:$G" --pairs 128 --n1 960 --n1-b 800 --threads 32 --seed 7302 $OPEN \
    --game-log $O/take960_vs_plain800.jsonl > $O/take960_vs_plain800.log 2>&1 && touch $O/take960_vs_plain800.done
  echo "$(date +%H:%M) take960_vs_plain800: $(grep '^A score' $O/take960_vs_plain800.log || tail -2 $O/take960_vs_plain800.log)" >> $R
fi
echo "$(date +%H:%M) vtake done" >> $R
