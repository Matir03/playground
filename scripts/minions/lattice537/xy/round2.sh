#!/bin/bash
# x-vs-y round 2 (2026-10-25): the disputed positions by PICK QUALITY. 120 random distinct disputed positions of the
# shadow match; both picks' post positions searched to 4000 visits (plain max); then the 20 with the largest
# |deep(A pick) - deep(B pick)| get 16k searches of their posts and roots (trees saved) for explanation.
# Usage: round2.sh DIR (holding match.jsonl).
cd /home/matir/playground
O=${1:?}
while pgrep -x shrink_xy.sh > /dev/null || pgrep -x qbench.sh > /dev/null || pgrep -x eqtime.sh > /dev/null; do sleep 30; done
WATCH=round2.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; BIN=$D/xy/minions-engine; G=$D/nets/gen1365
SPEC=pw=16/0.5:t1x=bp=inf:vprior=100:$G
python3 $S/xy/select.py $O/match.jsonl $O 120 r2_ random:7 >> $O/status 2>&1
if [ ! -f $O/r2_posts.done ]; then
  $BIN lattice-pick --spec $SPEC --positions $O/r2_posts.bin --first 0 --count 999 --threads 6 --inflight 32 --checkpoints 800,4000 \
    --out $O/r2_posts.jsonl --refs $O/r2_posts.refs.bin > $O/r2_posts.log 2>&1 && touch $O/r2_posts.done
  echo "$(date +%H:%M) r2 posts 4k: exit $?" >> $O/status
fi
# The 20 largest pick-quality gaps -> r3_ pools.
python3 - $O <<'PY'
import json, struct, sys
o = sys.argv[1]
sel = json.load(open(f"{o}/r2_disputed.json"))["selected"]
rows = {r["i"]: r for r in map(json.loads, open(f"{o}/r2_posts.jsonl")) if "checkpoints" in r}  # skip per-position summary lines
gap = []
for i, s in enumerate(sel):
    if 2 * i in rows and 2 * i + 1 in rows:
        da = 1 - rows[2 * i]["checkpoints"][-1]["root_q"]; db = 1 - rows[2 * i + 1]["checkpoints"][-1]["root_q"]
        gap.append((abs(da - db), i))
top = [sel[i] for _, i in sorted(gap, reverse=True)[:20]]
def pool(path, hexes):
    recs = [bytes.fromhex(x) for x in hexes]
    open(path, "wb").write(b"MOPN" + struct.pack("<I", len(recs[0])) + b"".join(recs))
pool(f"{o}/r3_roots.bin", [r["pos"] for r in top]); pool(f"{o}/r3_posts.bin", [x for r in top for x in (r["a_post"], r["b_post"])])
d = json.load(open(f"{o}/r2_disputed.json")); d["selected"] = top; json.dump(d, open(f"{o}/r3_disputed.json", "w"))
PY
for w in posts roots; do
  [ -f $O/r3_$w.done ] && continue
  $BIN lattice-pick --spec $SPEC --positions $O/r3_$w.bin --first 0 --count 999 --threads 6 --inflight 32 --checkpoints 800,4000,16000 \
    --out $O/r3_$w.jsonl --refs $O/r3_$w.refs.bin --save-trees $O/r3_trees_$w --save-lattice-depth 99 > $O/r3_$w.log 2>&1 && touch $O/r3_$w.done
  echo "$(date +%H:%M) r3 $w 16k: exit $?" >> $O/status
done
echo "$(date +%H:%M) round2 done" >> $O/status
