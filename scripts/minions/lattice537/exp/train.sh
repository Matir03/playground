#!/bin/bash
# Overnight variants (2026-10-24), all from gen1362 on gens 1357-1363 + x1..x3 (bp16 + t2b data):
# train.sh <name> <extra learner flags...>. Waits for data gen and any match to finish (never beside them).
cd /home/matir/playground
D=data/models/minions/lattice537; E=$D/exp
name=$1; shift
while ps -eo args | grep -qE "^python3 .*chunked_match.py|^\./target-ts/release/minions-engine (lattice-gen|steps-match)"; do sleep 30; done
data="$(for g in $(seq 1357 1363); do printf "$D/data/gen$g "; done)$(for x in $E/data/x*; do [ -f $x/DONE ] && printf "$x "; done)"
# Equal steps across variants: with t2b the window has ~2.35x the records (2 gens x 110k back-filled
# beside 9 x 18k rooted), so it takes proportionally fewer epochs.
[[ " $* " == *t2b* ]] && EPOCHS=$(python3 -c "print(round(${EPOCHS:-1} * ${T2B_RATIO:-162 / 382}, 3))")
echo "$name start $(date +%T): $* epochs ${EPOCHS:-1} on $data" >> $E/train.status
rm -rf $E/nets/$name; mkdir -p $E/nets
python/.venv/bin/python python/minions_lattice_learner.py --data $data --t1 $D/nets/gen1362/net.pt --t1-arch pos:96x8 \
  --init $D/nets/gen1362/t2.pt --arch 96x6 --out $E/nets/$name --epochs ${EPOCHS:-1} --lr 3e-4 --seed 7 --t1-batch 256 \
  --lview ${T1NODE---t1-node} --energy-weight 0.2 --energy-min-group-visits 800 --cdf --cdf2 "$@" > $E/nets/$name.train.log 2>&1
echo "$name end $(date +%T) status $? : $(grep -o '"holdout": {[^}]*}' $E/nets/$name.train.log | tail -1)" >> $E/train.status
