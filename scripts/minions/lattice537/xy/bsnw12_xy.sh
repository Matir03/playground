#!/bin/bash
# x-vs-y of bsnw12 (refutation-balance selection, one-visit sd 0.12, PW widening, most-visited pick; 0.509 +- 0.018
# over 768 games) vs qprp2 (2026-10-26, user: find where each outperforms -- balancing should stop max propagation from
# randomly discounting strong candidates). Shadow match, 120 random disputed positions, both picks' posts to 4k,
# classify.py (who was right, how the loser failed: never found / neglected / discounted, by turn, phase, breadth),
# then the 20 largest gaps to 16k with trees.
cd /home/matir/playground
while pgrep -x xscreen.sh > /dev/null || pgrep -x t2vp.sh > /dev/null; do sleep 30; done
WATCH=bsnw12_xy.sh setsid nohup scripts/minions/lattice537/chainexp/keepdisplay.sh < /dev/null > /dev/null 2>&1 &
source scripts/ort-env.sh > /dev/null 2>&1
export LATTICE_CUDA_GRAPH=1
D=data/models/minions/lattice537; S=scripts/minions/lattice537; O=$D/xy/bsnw12; BIN=$O/minions-engine; G=$D/nets/gen1365
BASE="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2:vprior=100:$G"
BSSO="pw=16/0.5:quickp:t1x=bp=inf+rp=0.5+rl=2+bsn=1+tsso=1+bspk=100000+tsa=0.0135:vprior=100:$G"
if [ ! -f $O/match.done ]; then
  python3 $S/chunked_match.py $BIN steps-match --a $BSSO --b $BASE --pairs 32 --n1 800 --threads 32 --seed 4911 \
    --opening-turns 2 --even-bid --shadow --game-log $O/match.jsonl > $O/match.log 2>&1 && touch $O/match.done
  echo "$(date +%H:%M) shadow match: $(grep '^A score' $O/match.log)" >> $O/status
fi
python3 $S/xy/select.py $O/match.jsonl $O 120 r2_ random:7 >> $O/status 2>&1
if [ ! -f $O/r2_posts.done ]; then
  $BIN lattice-pick --spec $BASE --positions $O/r2_posts.bin --first 0 --count 999 --threads 6 --inflight 32 --checkpoints 800,4000 \
    --out $O/r2_posts.jsonl --refs $O/r2_posts.refs.bin > $O/r2_posts.log 2>&1 && touch $O/r2_posts.done
  echo "$(date +%H:%M) r2 posts 4k: exit $?" >> $O/status
fi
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
  $BIN lattice-pick --spec $BASE --positions $O/r3_$w.bin --first 0 --count 999 --threads 6 --inflight 32 --checkpoints 800,4000,16000 \
    --out $O/r3_$w.jsonl --refs $O/r3_$w.refs.bin --save-trees $O/r3_trees_$w --save-lattice-depth 99 > $O/r3_$w.log 2>&1 && touch $O/r3_$w.done
  echo "$(date +%H:%M) r3 $w 16k: exit $?" >> $O/status
done
python3 $S/xy/analyze.py $O bsnw12 qprp2 r2_ > $O/r2_analysis.txt 2>&1
python3 $S/xy/classify.py $O bsnw12 qprp2 > $O/r2_classify.txt 2>&1
python3 $S/xy/analyze.py $O bsnw12 qprp2 r3_ > $O/r3_analysis.txt 2>&1
echo "$(date +%H:%M) bsnw12_xy done" >> $O/status
