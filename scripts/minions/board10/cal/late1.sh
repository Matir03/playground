#!/bin/bash
# late1 (2026-11-11): gen 12 lost 0-32 to greedy from the standard opening (greedy wins by turns 9-16), but training starts
# ~turn 25 (endgame-heavy pool), so that eval measures an untrained phase. After gen 13 (STOP), adds a late-start greedy eval
# (--opening-turns 20, colour-paired) to cycle.sh's eval_gen, runs it for gen 0 (random init: baseline), 12 and 13, restarts.
cd /home/matir/playground
D=data/models/minions/board10; R=$D/cal/late1.txt
while ps -eo args | grep -q "^bash data/models/minions/board10/cycle.sh"; do sleep 20; done
python3 - <<'PY'
p = 'scripts/minions/board10/cycle.sh'; s = open(p).read()
a = '  for opp in greedy gen$b; do\n    local spec=greedy\n    [ $opp != greedy ] && spec=$VP$D/nets/$opp\n    [ $opp != greedy ] && [ ! -f $D/nets/$opp/meta.json ] && continue'
assert s.count(a) == 1
s = s.replace(a, '  # greedy_late (2026-11-11): vs greedy from turn 20 (random turns), where the endgame-heavy curriculum trains first.\n  for opp in greedy greedy_late gen$b; do\n    local spec=greedy ot=2\n    [ $opp = greedy_late ] && ot=${LATE_TURNS:-20}\n    [ ${opp#greedy} = $opp ] && spec=$VP$D/nets/$opp\n    [ ${opp#greedy} = $opp ] && [ ! -f $D/nets/$opp/meta.json ] && continue')
a = '--seed $((g * 1000 + 7)) --opening-turns 2 --even-bid'
assert s.count(a) == 1
s = s.replace(a, '--seed $((g * 1000 + 7)) --opening-turns $ot --even-bid')
open(p, 'w').write(s)
PY
bash -n scripts/minions/board10/cycle.sh || { echo "$(date +%T) patch broke cycle.sh" >> $R; exit 1; }
source scripts/ort-env.sh > /dev/null
eval "$(grep '^export' scripts/minions/board10/start_cycle.sh)"
export MINIONS_N=10
S7=scripts/minions/lattice537; VPRIOR=100; VP="$PW_SPEC"vprior=$VPRIOR:
for g in 0 12 13; do
  MATCH_LOCKS=gpu_match.lock timeout 3600 python3 $S7/chunked_match.py $D/bin/minions-engine steps-match --a $VP$D/nets/gen$g --b greedy \
    --pairs 16 --n1 800 --threads 16 --seed $((g * 1000 + 7)) --opening-turns 20 --even-bid \
    --game-log $D/explorer/eval${g}_greedy_late.jsonl > $D/explorer/eval${g}_greedy_late.log 2>&1
  echo "$(date +%T) gen $g vs greedy from turn 20: $(grep '^A score' $D/explorer/eval${g}_greedy_late.log || tail -1 $D/explorer/eval${g}_greedy_late.log)" >> $R
done
rm -f $D/STOP
echo "=== resume after late1 (late-start greedy eval added) ($(date '+%m-%d %T'))" >> $D/cycle.log
setsid bash $D/start_cycle.sh < /dev/null > /dev/null 2>&1 &
