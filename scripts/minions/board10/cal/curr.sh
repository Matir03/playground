#!/bin/bash
# curr (user 2026-11-13): "if it's fitting so well, slowly move the distribution earlier and increase the turns left".
# At the next generation boundary: stop the cycle; install cycle.sh.new (curriculum: after each trained gen with tier-1
# t1_excess < 0.01 and >= 2 gens since the last step, opening depth median -1 (to 4) and turns-left median +1 (to 18))
# and start_cycle.sh.new (opening medians now come only from $D/curriculum); install the binary with the unbiased parity
# fix-up (bin/minions-engine.curr-staged; old kept as bin/minions-engine.pre-curr); seed the curriculum at 16 / 6 as of
# the gen just trained (so the first step can come 2 gens later); mark the current pool as made under 16 / 6; restart.
cd /home/matir/playground
D=data/models/minions/board10
S=scripts/minions/board10
n0=$(grep -c "^=== stopped" $D/cycle.log)
touch $D/STOP
until [ "$(grep -c '^=== stopped' $D/cycle.log)" -gt "$n0" ]; do sleep 30; done
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 10; done
cp $D/bin/minions-engine $D/bin/minions-engine.pre-curr
cp $D/bin/minions-engine.curr-staged $D/bin/minions-engine.tmp && mv $D/bin/minions-engine.tmp $D/bin/minions-engine
mv $S/cycle.sh.new $S/cycle.sh
mv $S/start_cycle.sh.new $S/start_cycle.sh
chmod +x $S/cycle.sh $S/start_cycle.sh
last=0
for g in $(ls $D/data | sed -n 's/^gen\([0-9]*\)$/\1/p' | sort -n); do [ -f $D/data/gen$g/DONE ] && last=$g; done
echo "16 6 $last" > $D/curriculum
echo "--open-turns-median 16 --open-turns-spread 3 --turns-left-median 6" > $D/openings.bin.curr
rm -f $D/STOP
echo "=== curr: curriculum on (depth 16 / turns left 6 as of gen $last; -1 / +1 every >= 2 gens while t1_excess < 0.01, to 4 / 18), parity fix-up unbiased; binary $(git rev-parse --short HEAD) ($(date '+%m-%d %T'))" >> $D/cycle.log
echo "$(date '+%m-%d %T') [board10] curriculum on (user): depth median 16 -> 4, turns-left median 6 -> 18, one step per >= 2 gens while tier-1 t1_excess < 0.01; old binary bin/minions-engine.pre-curr" >> data/models/minions/lattice537/overnight.md
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
