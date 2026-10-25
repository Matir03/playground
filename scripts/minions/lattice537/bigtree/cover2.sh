#!/bin/bash
# Harvest coverage test 2 (2026-10-25): as cover1 with the depth-split search (pw 4 and mean backup below the root).
# Harvest coverage test (2026-10-25): is the harvested-node bias (targets -0.13..-0.27 below the net at root stage 2)
# selection on abandoned branches (max over the few explored completions = a lower bound)? 5-min run with the
# number of turns behind each value in the kid pad's high byte, gen1365 predictions, bias by that count.
cd /home/matir/playground
D=data/models/minions/lattice537; O=$D/bigtree/cover2; P=$D/nets/gen1365
EXTRA="--pw-c-deep 4 --backup-p-deep 0"; export EXTRA
scripts/minions/lattice537/bigtree/smoke.sh $O 300
source scripts/ort-env.sh > /dev/null 2>&1
python/.venv/bin/python python/minions_lattice_learner.py --data $O --t2-sub t2h --t1 $P/net.pt --t1-arch pos:96x8 --init $P/t2.pt --arch 96x6 \
  --lview --t1-node --out $O.tmpnet --dump-preds $O.preds.npz > $O.dump.log 2>&1
python/.venv/bin/python - > $O.result.txt 2>&1 <<'PYEOF'
import sys, numpy as np
sys.path.insert(0,'python'); import minions_lattice_learner as L
d='data/models/minions/lattice537/bigtree/cover2'
z=np.load(d+'.preds.npz'); _,k=L.load_t2([d],sub='t2h')
nk=z['nkids'].astype(int); off=np.cumsum(nk)-nk
pad=k['pad'][off].astype(int); src=pad&0xff; nturn=pad>>8
q,nv,st=z['q'],z['nv'],z['stage']
for s,g in ((1,2),(1,1),(1,0),(2,0),(2,1)):
    m=(src==s)&(st==g)
    if m.sum()<30: continue
    print(f'src {s} stage {g}: {m.sum()} records, bias {(q[m]-nv[m]).mean():+.3f}')
    for lo,hi in ((1,2),(2,4),(4,8),(8,16),(16,32),(32,256)):
        mm=m&(nturn>=lo)&(nturn<hi)
        if mm.sum()>=30: print(f'   turns {lo:3d}-{hi-1:<3d}: {mm.sum():5d}  target {q[mm].mean():.3f} net {nv[mm].mean():.3f} bias {(q[mm]-nv[mm]).mean():+.3f}')
PYEOF
echo done >> $O.result.txt
