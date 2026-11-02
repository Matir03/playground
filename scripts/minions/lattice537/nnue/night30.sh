#!/bin/bash
# Stochastic tier-1 selection instead of virtual loss (2026-11-02, the user's idea): in-flight descents spread by
# sampling. vlk=2 (no virtual loss) + sel=1 (sample from Grill et al.'s pi-bar) / sel=2 (Thompson over bsn's Gaussians),
# m6e 2000 vs prod 800, in-flight 16 (as the baselines), 3 seeds, paired vs deterministic no-vl (g30_vlk2, 0.414) and
# vl (g29_n2000, 0.312); rows/call from the runner report (no-vl ~8, vl larger).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.sel
R=$O/results.txt
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
while pgrep -x satcap14.sh > /dev/null; do sleep 30; done
pd() { python3 $S/nnue/paired.py $O/$1.jsonl $O/$2.jsonl | grep -o 'diff [-+0-9.]*' | cut -d' ' -f2; }
for k in 1 2; do
  for sd in 9601 10011 10021; do
    tag=g33_sel${k}_$sd
    [ -f $O/$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,vlk=2,sel=$k@$O/m6e/n8.bin:$G" \
      --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 32 --seed $sd --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid \
      --game-log $O/$tag.jsonl > $O/$tag.log 2>&1 && touch $O/$tag.done; }
    echo "$(date +%H:%M) night30 sel=$k seed $sd (no vl; m6e 2000 vs prod 800): $(grep '^A score' $O/$tag.log || tail -1 $O/$tag.log) | paired vs det no-vl: $(pd g30_vlk2_$sd $tag) | vs vl: $(pd g29_n2000_$sd $tag) | $(grep -o '[0-9.]* rows/call' $O/$tag.log | tail -1)" >> $R
  done
done
echo "$(date +%H:%M) night30 done" >> $R
