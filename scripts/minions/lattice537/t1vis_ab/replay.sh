#!/bin/bash
# Replay the chain's trainings for gens 548..555 from gen 547, per tier-1 visit floor.
cd /home/matir/playground
D=data/models/minions/lattice537; X=$D/t1vis_ab; PY=python/.venv/bin/python
for mv in 0 64 128; do
  prev=$D/nets/gen547
  for g in $(seq 548 555); do
    data=""; for w in $(seq $((g - 7)) $g); do [ -f $D/data/gen$w/DONE ] && data="$data $D/data/gen$w"; done
    out=$X/v$mv/gen$g
    $PY python/minions_lattice_learner.py --data $data --t1 $prev/net.pt --t1-arch pos:96x8 --init $prev/t2.pt --arch 96x6 \
      --out $out.tmp --epochs 1 --lr 1e-3 --seed $g --t1-batch 256 --lview --t1-node --energy-weight 0.2 --t1-min-visits $mv \
      > $X/v$mv.gen$g.log 2>&1 || { echo "v$mv gen$g failed"; tail -3 $X/v$mv.gen$g.log; exit 1; }
    rm -rf $out; mv $out.tmp $out; prev=$out
    echo "v$mv gen$g $(grep -o '"t1_root_bce_excess": [0-9.e-]*' $X/v$mv.gen$g.log | tail -1) ($(date +%T))"
  done
done
echo done
