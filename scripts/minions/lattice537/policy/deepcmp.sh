#!/bin/bash
# Deep vs 800-visit searches (user 2026-11-14): the 308 saved 32k-visit trees (gen 1356, pw16, mean backup) vs
# K fresh 800-visit searches of the same positions, children by position (LATGEN_ROOT_DUMP): production search
# (prod) and the deep trees' own settings (deepcfg). Waits for the GPU (smooth_ab.sh). Analysis: deepcmp.py.
cd /home/matir/playground; source scripts/ort-env.sh > /dev/null
D=data/models/minions/lattice537; O=$D/policy/deepcmp
while ps -eo args | grep -q "^/bin/bash scripts/minions/lattice537/policy/smooth_ab.sh"; do sleep 30; done
export PW_C=16 PW_ALPHA=0.5
source <(grep '^export' scripts/minions/lattice537/start_cycle.sh)
PROD="--quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --t2-take"
for cfg in prod deepcfg; do
  for k in 1 2 3; do
    out=$O/${cfg}_$k; [ -f $out/DONE ] && continue
    cp $O/pool308.bin $O/pool_${cfg}_$k.bin; rm -rf $out
    if [ $cfg = prod ]; then flags="$GEN_FLAGS $PROD"; else flags="${GEN_FLAGS/--backup-p inf/}"; fi
    echo "=== $cfg run $k ($(date +%T))"
    LATGEN_ROOT_DUMP=1 $O/../minions-engine.dc lattice-gen --out $out --onnx $D/nets/gen1356 --secs ${SECS:-180} --start-turn-mean 10 \
      --seed $((900 + k)) --pool $O/pool_${cfg}_$k.bin --n1 800 --n2 20 --rooted-frac 0 --lview --value-prior-tau 100 $flags > $out.log 2>&1
    touch $out/DONE
  done
done
echo "done ($(date +%T))"
