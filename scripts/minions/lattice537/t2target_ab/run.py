#!/usr/bin/env python3
"""Mean vs max tier-2 targets on tier-1-pick data (2026-10-12): two nets
from gen 660, the same window (gens 866-873, all champion-660 self-play with
tier-1's pick), seed and settings (the cycle's: LR 3e-4, 0.5 epochs x2 =
1 epoch here, --lview --t1-node --energy-weight 0.2); only --t2-sub differs
(t2m = mean, t2 = max). Then mean vs max head to head at 800 visits, 2-turn
+ even-bid openings, sequential 32-game batches to 2 SE (max 192 games)."""
import json, math, os, subprocess, time

R = "/home/matir/playground"
D = "data/models/minions/lattice537"
X = f"{D}/t2target_ab"
GENS = range(866, 874)


def wait_for_memory(gb=11):
    """Start a match only with >= gb GB available (a match takes ~5 GB; the
    cycle's self-play and its background evals come first: no swap here)."""
    while True:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                if int(line.split()[1]) / 1048576 >= gb:
                    return
        time.sleep(60)


def log(m):
    with open(f"{R}/{X}/results.txt", "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M')} {m}\n")


while not os.path.exists(f"{R}/{D}/data/gen{max(GENS)}/DONE"):
    time.sleep(60)
data = " ".join(f"{D}/data/gen{g}" for g in GENS)
for name, sub in [("mean", "t2m"), ("max", "t2")]:
    out = f"{X}/{name}"
    if os.path.exists(f"{R}/{out}/meta.json"):
        continue
    t = time.time()
    cmd = (f"python/.venv/bin/python python/minions_lattice_learner.py --data {data} --t2-sub {sub} "
           f"--t1 {D}/nets/gen660/net.pt --t1-arch pos:96x8 --init {D}/nets/gen660/t2.pt --arch 96x6 "
           f"--out {out} --epochs 1 --lr 3e-4 --seed 7 --t1-batch 256 --lview --t1-node --energy-weight 0.2")
    with open(f"{R}/{X}/{name}.train.log", "w") as f:
        r = subprocess.run(cmd, shell=True, cwd=R, stdout=f, stderr=subprocess.STDOUT)
    log(f"trained {name} ({sub}): exit {r.returncode} in {(time.time() - t) / 60:.0f} min")
    if r.returncode:
        raise SystemExit(1)

spec = lambda n: f"pw=4/0.5:vprior=100:{X}/{n}"
scores = []
for k in range(6):
    glog = f"{R}/{X}/match_b{k}.jsonl"
    t = time.time()
    # A batch whose 32 games are all logged is reused (restarts are cheap).
    if not (os.path.exists(glog) and sum(1 for _ in open(glog)) >= 32):
        if os.path.exists(glog):
            os.remove(glog)
        wait_for_memory()
        t = time.time()
        with open(f"{R}/{X}/match_b{k}.log", "w") as f:
            subprocess.run(f"source scripts/ort-env.sh >/dev/null; {X}/minions-engine steps-match --a '{spec('mean')}' --b '{spec('max')}' "
                           f"--pairs 16 --n1 800 --threads 8 --seed {500 + k} --opening-turns 2 --even-bid --game-log {glog}",
                           shell=True, executable="/bin/bash", cwd=R, stdout=f, stderr=subprocess.STDOUT)
    pairs = {}
    for line in open(glog):
        g = json.loads(line)
        w = g["winner"]
        pairs.setdefault(g["pair"], []).append(0.5 if w == 3 else float((w == 1) == g["a_first"]))
    scores += [sum(v) / 2 for v in pairs.values() if len(v) == 2]
    m = sum(scores) / len(scores)
    se = math.sqrt(sum((x - m) ** 2 for x in scores) / max(len(scores) - 1, 1)) / math.sqrt(len(scores))
    log(f"mean vs max, 800 visits: {m:.3f} +- {se:.3f} over {2 * len(scores)} games (batch {k}, {(time.time() - t) / 60:.0f} min)")
    if abs(m - 0.5) > 2 * se:
        break
log(f"RESULT mean vs max: {m:.3f} +- {se:.3f} over {2 * len(scores)} games -> "
    f"{'mean better' if m - 0.5 > 2 * se else 'max better' if 0.5 - m > 2 * se else 'no detectable difference'}")
