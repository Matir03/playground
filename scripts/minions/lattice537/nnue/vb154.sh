#!/bin/bash
# vb154 (2026-11-08, user: value batching in the cycle after a data-quality check): self-play data with tier-1 value batching
# (hold all values, 50 ms epochs: +3-8% turns/s) vs without, same production-like flags (800 visits max, 24 games, sink trunks off),
# 1200 s each; train gen1365 134 steps on each (frozen-BN recipe J1); held-out losses on unseen bn8; match the two nets (128 games).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/vb154; S=scripts/minions/lattice537; G=$D/nets/gen1365; R=$D/nnue8/results.txt
BIN=$D/nnue8/minions-engine.strunk; PY=python/.venv/bin/python; A=$D/chainexp
mkdir -p $O
log() { echo "$(date +%H:%M) vb154 $*" >> $R; }
common="--onnx $G --secs 1200 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin --n1 800 --n2 20 --rooted-frac 0.15 --rooted-secs 190 --t2-take --lview --value-prior-tau 100 --workers 16 --ramp-secs 60 --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick --quick-visited-plain --reuse-p 0.25 --reuse-level 2 --games 24 --inflight 16"
for arm in off on; do
  [ -f $O/$arm.gen.done ] && continue
  rm -rf $O/$arm
  if [ $arm = on ]; then vb="LATTICE_T1_MIN=100000 LATTICE_T1_WAIT_US=150000 LATTICE_T1_EPOCH_US=50000 LATTICE_T1_HOLD_IDLE=1 LATTICE_T1_ALL=1"; else vb=""; fi
  env $vb LATTICE_SINK_TRUNKS=0 LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 2400 $BIN lattice-gen --out $O/$arm $common > $O/$arm.gen.log 2>&1 \
    && touch $O/$arm.gen.done
  log "gen $arm: exit $? | $(grep -a -iE 'records|turns' $O/$arm.gen.log | tail -1 | cut -c1-160) | $(du -sh $O/$arm | cut -f1)"
done
LEARN="--lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --freeze-bn --bn-recal 0"
# 22:20: the arms' tier-2 phases ran at different thermal states (13.3k vs 29.1k records); training uses on_eq (the on arm's
# tier-1 data + the first 45.8% of each tier-2 chunk = 13.3k records) so both nets see equal data.
for arm in off on_eq; do
  [ -f $O/net_$arm/meta.json ] && continue
  n=$($PY -c "
import sys; sys.path.insert(0,'python'); import minions_lattice_learner as L
r,_=L.load_t2(sys.argv[2:], sub=sys.argv[1]); print(len(r))" t2 $O/$arm 2>/dev/null); ep=$(python3 -c "print(134*512/(max(${n:-1},1)*0.95))")
  # 11-08 22:30 the host hung (forced restart) training on the GPU at 100% / 82 C without the cooling pad: train on the CPU
  CUDA_VISIBLE_DEVICES= nice -n 10 $PY python/minions_lattice_learner.py --data $O/$arm --t2-sub t2 --t1 $G/net.pt --init $G/t2.pt --out $O/net_$arm.tmp --epochs $ep --seed 8301 $LEARN \
    > $O/net_$arm.train.log 2>&1 && mv $O/net_$arm.tmp $O/net_$arm
  log "train $arm: exit $? ($n t2 records, epochs $ep)"
  CUDA_VISIBLE_DEVICES= nice -n 19 $PY python/minions_lattice_learner.py --data $A/data/bn8 --t1 $O/net_$arm/net.pt --init $O/net_$arm/t2.pt \
    --out $O/net_$arm.holdout --epochs 0.0001 --seed 1 --lview --t1-node --energy-weight 0.2 --energy-min-group-visits 800 --cdf \
    --t1-arch pos:96x8 --arch 96x6 --lr 3e-4 --value-loss bce --energy-recal-batch 8 --freeze-bn --bn-recal 0 > $O/net_$arm.holdout.log 2>&1
  log "holdout $arm on bn8: $($PY -c "
import json,sys; m=json.load(open(sys.argv[1]))['holdout_before']; print(' '.join(f'{k} {m[k]:.4f}' for k in ('prior_excess','value','node','t1_root_bce_excess')))" $O/net_$arm.holdout/meta.json 2>&1 | tail -1)"
done
QP="pw=16/0.5:quickp:t1x=bp=inf+rp=0.25+rl=2+take=1:vprior=100"
if [ -f $O/net_on_eq/meta.json ] && [ -f $O/net_off/meta.json ] && [ ! -f $O/match.done ]; then
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 python3 $S/chunked_match.py $BIN steps-match --a "$QP:$O/net_on_eq" --b "$QP:$O/net_off" --pairs 64 --n1 800 \
    --threads 16 --seed 6401 --openings $D/openings_even256.bin --even-bid --game-log $O/match.jsonl > $O/match.log 2>&1 && touch $O/match.done
  log "match net_on_eq vs net_off (800, 128 games): $(grep '^A score' $O/match.log || tail -2 $O/match.log)"
fi
log "done"
