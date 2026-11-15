#!/bin/bash
# Policy ceiling (2026-11-14): how repeatable is the energy target? Two self-play runs of gen 1356 (production
# search, 800 visits) start from the same pool positions with different seeds; their first-turn root groups are
# matched by the root record and compared (analysis/repeat_groups.py): top turn agreement, top-10 overlap.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/repeat${N1:+_n$N1}${TAG:+_$TAG}; mkdir -p $O
export PW_C=${PW_C:-16} PW_ALPHA=${PW_ALPHA:-0.5}
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
SEARCH_FLAGS="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
for s in 1 2; do
  [ -f $O/run$s/DONE ] && continue
  cp $D/openings_std1.bin $O/pool$s.bin; rm -rf $O/run$s
  ${RBIN:-$D/bin/minions-engine.cycle} lattice-gen --out $O/run$s --onnx $D/nets/gen1356 --secs ${SECS:-300} --start-turn-mean 10 --seed $((500 + s)) \
    --pool $O/pool$s.bin --n1 ${N1:-800} --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 $GEN_FLAGS $SEARCH_FLAGS $EXTRA > $O/run$s.log 2>&1
  touch $O/run$s/DONE
done
echo done
