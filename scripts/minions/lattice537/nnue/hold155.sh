#!/bin/bash
# hold155 (2026-11-09): the fixed held-out set bn8 was deleted by cleanup_20261104.sh (its chunk_*.bin under chainexp/), so build
# a new unseen one: bn9 = standard self-play from gen1365 (no value batching, sink trunks on, new seed), 1200 s + the 190 s tier-2
# phase; then held-out passes on bn9 (CPU) for gen1365, vb154's net_off and net_on_eq.
cd /home/matir/playground
while pgrep -x vb154.sh > /dev/null; do sleep 30; done
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/vb154; G=$D/nets/gen1365; R=$D/nnue8/results.txt; PY=python/.venv/bin/python
BIN=$D/nnue8/minions-engine.strunk; H=$D/heldout/bn9
log() { echo "$(date +%H:%M) hold155 $*" >> $R; }
mkdir -p $D/heldout
if [ ! -f $H.done ]; then
  rm -rf $H
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 2400 $BIN lattice-gen --out $H --onnx $G --secs 1200 --start-turn-mean 10 --seed 9090 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.15 --rooted-secs 190 --t2-take --lview --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 \
    --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 \
    --games 24 --inflight 16 > $H.log 2>&1 && touch $H.done
  log "bn9 gen: exit $? | $(grep -a 'tier-2 phase' $H.log | tail -1 | sed 's/^ *//' | cut -c1-90)"
fi
for net in gen1365:$G net_off:$O/net_off net_on_eq:$O/net_on_eq; do
  name=${net%%:*}; dir=${net#*:}
  [ -f $dir/meta.json ] || { log "$name: missing net"; continue; }
  init=$dir/t2.pt; [ -f $init ] || init=$G/t2.pt
  CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $H --t1 $dir/net.pt --init $init --out $O/$name.bn9 --epochs 0.0001 --seed 1 \
    --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 \
    --freeze-bn --bn-recal 0 > $O/$name.bn9.log 2>&1
  log "holdout $name on bn9: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','t1_root_bce_excess')))" $O/$name.bn9/meta.json 2>&1 | tail -1)"
done
log "done"
