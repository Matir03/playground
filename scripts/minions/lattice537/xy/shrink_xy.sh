#!/bin/bash
# x-vs-y analysis of shrink (shmax) vs plain max (2026-10-25, user): a --shadow match (both strategies search every
# position), the disputed positions (different picks, largest root-value gap), then 16k-visit plain-max searches of
# each disputed position (trees saved) and of the positions after each strategy's pick (the picks' deep values).
cd /home/matir/playground
WATCH=shrink_xy.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/xy/shrink; BIN=$D/xy/minions-engine; G=$D/nets/gen1365
P=pw=16/0.5:t1x=bp=inf
if [ ! -f $O/match.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a $P,shr=1,shrk=0.5,shrm=4:vprior=100:$G --b $P:vprior=100:$G --pairs 32 --n1 800 \
    --threads 32 --seed 4031 --opening-turns 2 --even-bid --shadow --game-log $O/match.jsonl > $O/match.log 2>&1 && touch $O/match.done
  echo "$(date +%H:%M) match: $(grep '^A score' $O/match.log)" >> $O/status
fi
python3 $S/xy/select.py $O/match.jsonl $O 30 >> $O/status 2>&1
for w in roots posts; do
  [ -f $O/$w.done ] && continue
  /usr/bin/time -v $BIN lattice-pick --spec $P:vprior=100:$G --positions $O/$w.bin --first 0 --count 999 --threads 6 --inflight 32 \
    --checkpoints 800,4000,16000 --out $O/$w.jsonl --refs $O/$w.refs.bin --save-trees $O/trees_$w > $O/$w.log 2>&1 && touch $O/$w.done
  echo "$(date +%H:%M) deep $w: exit $? $(grep Elapsed $O/$w.log)" >> $O/status
done
echo "$(date +%H:%M) done" >> $O/status
