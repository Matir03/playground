#!/bin/bash
# smaps88: where the fixed ~6.3 GB (and the per-game RSS) lives: /proc smaps of self-play at 2 and 24 games at 150 s,
# summed by mapping kind (anon heap / file-backed libs / device-mapped / other).
cd /home/matir/playground
source scripts/ort-env.sh > /dev/null 2>&1
D=data/models/minions/lattice537; O=$D/nnue8; G=$D/nets/gen1365; R=$O/results.txt
SP=/tmp/claude-1002/-home-matir-playground/4f13305c-c279-48f0-a72f-0d38b0f34cbe/scratchpad
for g in 2 24; do
  rm -rf $SP/lg_s88; log=$O/smaps88_$g.log
  LATTICE_SPAWN_INHERIT=1 STEPS_DP_REALIZE=1 timeout 400 $O/minions-engine.slim lattice-gen --out $SP/lg_s88 --onnx $G --secs 180 --start-turn-mean 10 --seed 4242 --pool $D/openings.bin \
    --n1 800 --n2 20 --rooted-frac 0.000001 --rooted-secs 0 --lview --value-prior-tau 100 --workers 16 --games $g --inflight 16 --ramp-secs 30 \
    --random-handicap --lattice-sessions 3 --pw-c 16 --pw-alpha 0.5 --cuda-graph --energy-min-visits 0 --t2-cache-mb 2048 --backup-p inf --quick \
    --quick-visited-plain --reuse-p 0.25 --reuse-level 2 > $log 2>&1 &
  pid=$!; sleep 150; ep=$(pgrep -P $pid | head -1)
  python3 - $ep > $O/smaps88_$g.txt <<'PY'
import sys, collections
pid = sys.argv[1]
agg = collections.Counter(); cur = None
for line in open(f"/proc/{pid}/smaps"):
    parts = line.split()
    if '-' in parts[0] and len(parts) >= 5 and ':' in parts[3]:
        name = parts[5] if len(parts) > 5 else "[anon]"
        if name.startswith("/dev/nvidia") or "nvidia" in name: k = "nvidia-dev"
        elif name.startswith("/") and (".so" in name): k = "so:" + name.rsplit("/", 1)[-1].split(".so")[0]
        elif name.startswith("/"): k = "file:" + name.rsplit("/", 1)[-1]
        else: k = name
        cur = k
    elif parts[0] == "Rss:" and cur:
        agg[cur] += int(parts[1])
tot = sum(agg.values())
print(f"total RSS {tot/1048576:.2f} GB")
for k, v in agg.most_common(15):
    print(f"{v/1048576:7.2f} GB  {k}")
PY
  wait $pid
  echo "$(date +%H:%M) smaps88 games $g: $(head -8 $O/smaps88_$g.txt | tr '\n' ';' | sed 's/  */ /g')" >> $R
  rm -rf $SP/lg_s88
done
echo "$(date +%H:%M) smaps88 done" >> $R
