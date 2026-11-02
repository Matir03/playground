#!/bin/bash
# Cheap breadth (2026-11-02): wod lost even at equal time (-0.109 +- 0.054): the NNUE-only children (PUCT picks among
# many NNUE-ranked candidates before spending GPU visits) are worth their CPU. So keep breadth, make it cheaper: the
# slot walk (s5, slot values) is ~2x cheaper per turn -> wider widening at similar time. Non-wod, virtual-loss binary,
# m5e, 2000 visits vs prod 800, seed 9601 (paired with per-child pw16 rc_slot 0.328): slot pw16 / pw24 / pw32, and
# per-child pw24 as the width control.
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; S=scripts/minions/lattice537; G=$D/nets/gen1365; BIN=$O/minions-engine.wod; R=$O/results.txt
PY=python/.venv/bin/python
Q="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
for v in "slot16|16|,slot=$O/s5/slot.bin,slv=1" "slot24|24|,slot=$O/s5/slot.bin,slv=1" "slot32|32|,slot=$O/s5/slot.bin,slv=1" "pc24|24|"; do
  IFS='|' read -r tag pw extra <<< "$v"
  A="pw=$pw/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1,pwi=16$extra@$O/m5e/n8.bin:$G"
  [ "$pw" = 16 ] && A="pw=16/0.5:cheap=1.0,lite=2,fpu=0,ws=1,wq=1,lz=1$extra@$O/m5e/n8.bin:$G"
  [ -f $O/s13_$tag.done ] || { python3 $S/chunked_match.py $BIN steps-match --a "$A" --b "$Q" --n1 2000 --n1-b 800 --pairs 32 --threads 24 --seed 9601 \
    --lattice-inflight 16 --openings $D/openings_even256.bin --even-bid --game-log $O/s13_$tag.jsonl > $O/s13_$tag.log 2>&1 && touch $O/s13_$tag.done; }
  echo "$(date +%H:%M) satcap13 $tag (pw $pw$extra, root only beyond 16; 2000 vs prod 800, seed 9601): $(grep '^A score' $O/s13_$tag.log || tail -1 $O/s13_$tag.log) | paired vs per-child pw16: $(python3 $S/nnue/paired.py $O/rc_slot.jsonl $O/s13_$tag.jsonl | grep -o 'diff [-+0-9.]* +- [0-9.]*') | s/turn: $($PY $S/nnue/secs_per_visit.py $O/s13_$tag.jsonl | tr '\n' ' ')" >> $R
done
echo "$(date +%H:%M) satcap13 done" >> $R
