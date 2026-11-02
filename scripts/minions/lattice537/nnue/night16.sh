#!/bin/bash
# Follow-up to night15 (2026-11-02): more seeds so the m6e/m7e/m8e comparison is paired on >= 2 seeds (64-game SE
# ~0.06): m6e at 10011; m8e and m7e at 10021 (m5e has sc_10011, sc_10021). Pooled paired diffs at the end.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.slot
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x night15.sh > /dev/null; do sleep 60; done
game() { # tag net seed
  [ -f $O/$1.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1@$2:$G" \
    --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $3 --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
    --game-log $O/$1.jsonl > $O/$1.log 2>&1 && touch $O/$1.done; }
  echo "$(date +%H:%M) night16 $1 (seed $3): $(grep '^A score' $O/$1.log || tail -1 $O/$1.log)" >> $R
}
pd() { [ -f $O/$1.jsonl ] && [ -f $O/$2.jsonl ] && python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*'; }
game g13_m6e_s2 $O/m6e/n8.bin 10011
[ -f $O/m8e/n8.bin ] && game g21_m8e_s3 $O/m8e/n8.bin 10021
game g20_m7e_s3 $O/m7e/n8.bin 10021
for pair in "m8e-m7e|g20_m7e g21_m8e|g20_m7e_s2 g21_m8e_s2|g20_m7e_s3 g21_m8e_s3" "m8e-m6e|g13_m6e g21_m8e|g13_m6e_s2 g21_m8e_s2" \
            "m7e-m6e|g13_m6e g20_m7e|g13_m6e_s2 g20_m7e_s2" "m8e-m5e|rc_slot g21_m8e|sc_10011 g21_m8e_s2|sc_10021 g21_m8e_s3"; do
  IFS='|' read -r name p1 p2 p3 <<< "$pair"
  echo "$(date +%H:%M) night16 paired $name per seed: $(for p in "$p1" "$p2" "$p3"; do [ -n "$p" ] && echo -n "[$(pd $p)] "; done)" >> $R
done
echo "$(date +%H:%M) night16 done" >> $R
