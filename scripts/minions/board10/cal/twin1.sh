#!/bin/bash
# twin1 (2026-11-10, user: verify 16 descents in flight is comparable): after gen 9 (STOP), one lattice-gen whose tier-2 phase searches
# every queued node at 8 in flight (the cycle's) plus twins at 4 and 16 (LATTICE_ROOTED_TWIN=4,16), cycle settings otherwise; twin
# lines in cal/twin1/twin_w*.jsonl, compared by cal/twin_cmp.py. Then removes STOP and restarts the cycle.
cd /home/matir/playground
D=data/models/minions/board10; C=$D/cal; R=$C/twin1.txt
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 30; done
source scripts/ort-env.sh > /dev/null
eval "$(grep '^export' scripts/minions/board10/start_cycle.sh)"
export MINIONS_N=10
NET=$D/nets/$(ls $D/nets | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n | tail -1 | sed 's/^/gen/')
echo "$(date +%H:%M) twin1 on $NET" >> $R
rm -rf $C/twin1; cp $D/openings.bin $C/pool_twin.bin
t=$(date +%s)
LATTICE_ROOTED_TWIN=4,16 timeout 3600 $D/bin/minions-engine.twin lattice-gen --out $C/twin1 --onnx $NET --secs 0 --seed 4242 --pool $C/pool_twin.bin \
  --n1 $N1 --n2 20 --target-t1 1000 --rooted-per-t1 2 --rooted-frac 1.0 --rooted-secs 0 --rooted-n 512 --rooted-budget 16000 --lview \
  --value-prior-tau 100 $GEN_FLAGS $SEARCH_FLAGS > $C/twin1.log 2>&1
echo "$(date +%H:%M) twin1 run status $? in $(( $(date +%s) - t ))s; $(cat $C/twin1/twin_w*.jsonl 2>/dev/null | wc -l) twin lines" >> $R
python3 scripts/minions/board10/cal/twin_cmp.py $C/twin1 >> $R 2>&1
rm -f $D/STOP
echo "=== resume after twin1 ($(date '+%m-%d %T'))" >> $D/cycle.log
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
