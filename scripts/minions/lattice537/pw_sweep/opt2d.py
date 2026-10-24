#!/usr/bin/env python3
"""2-D widening optimum (user, 2026-10-11/12): k = ceil(c * n^alpha) at
every tier-1 node; find the single best (c, alpha) at a root budget N.

Coordinates: L = log2(k_N), k_N = c * N^alpha (the root's turns at the
budget), and alpha; moving alpha keeps k_N fixed, so the two axes are far
less coupled than (c, alpha). Coordinate descent: each pass tries +-step on
each axis against the current best, keeps moving while the step wins; a
pass with no win halves both steps (L 1 -> 0.5 -> 0.25, alpha 0.2 -> 0.1 ->
0.05); a pass at the finest steps with no win ends it.

Each comparison is sequential: batches of 16 pairs (32 games, both seats),
fresh openings each batch (2 net-sampled turns, then the nets' even bid;
each batch its own seed), scored
per pair; a win / loss once |mean - 0.5| > 2 SE (pair SE), else more
batches up to MAX_BATCHES; still unresolved = a tie (no move).
Gen 660 both seats. Log: results.txt; state: opt2d.json."""
import json, math, os, re, struct, subprocess, sys, time

O = "/home/matir/playground/data/models/minions/lattice537/pw_sweep"
NET = "data/models/minions/lattice537/nets/gen660"
MAX_BATCHES = 6
# One process per budget (2026-10-13 23:50): `opt2d.py 800`, `opt2d.py 200`,
# each with its own state file (seeded from the shared opt2d.json).
N = int(sys.argv[1]) if len(sys.argv) > 1 else 800
STATE = f"{O}/opt2d_{N}.json"
if os.path.exists(STATE):
    st = json.load(open(STATE))
else:
    old = json.load(open(f"{O}/opt2d.json")) if os.path.exists(f"{O}/opt2d.json") else {"cmp": {}, "runs": {}}
    st = {"cmp": {k: v for k, v in old["cmp"].items() if k.split()[0] == str(N)},
          "runs": {k: v for k, v in old["runs"].items() if k == str(N)}}
import threading
LOCK = threading.Lock()


def save():
    with LOCK:
        json.dump(st, open(STATE, "w"), indent=1)


def log(msg):
    with open(f"{O}/results.txt", "a") as r:
        r.write(f"{time.strftime('%m-%d %H:%M')} opt2d {msg}\n")


def wait_for_memory(gb=11):
    """Start a match only with >= gb GB available (a match takes ~5 GB; the
    cycle's self-play and its background evals come first: no swap here)."""
    while True:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                if int(line.split()[1]) / 1048576 >= gb:
                    return
        time.sleep(60)


EVALS_LOCK = "/home/matir/playground/data/models/minions/lattice537/evals.lock"


def gpu_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0])
    except Exception:
        return 0


def gpu_clear(start=True):
    """The GPU has room for a match: no cycle evals running. An over-full 8 GB GPU
    spills to host memory under WSL, and on 2026-10-12 07:54 that froze
    the cycle's self-play and training for an hour."""
    # Memory readings do not tell: ORT/TRT arenas grow to fill the GPU
    # (7.9 GB with only the cycle's self-play, learner and an eval match,
    # all running fine). What spilled was a 4th GPU process, so the gate is
    # the process count: no sweep match while the cycle runs evals.
    return not os.path.exists(EVALS_LOCK)


def c_of(n, p):
    L, a = p
    return 2 ** L / n ** a


def spec(n, p):
    return f"pw={c_of(n, p):.4g}/{p[1]:.3g}:vprior=100:{NET}"


def desc(n, p):
    return f"(c {c_of(n, p):.3g}, a {p[1]:.3g}; k {2 ** p[0]:.0f})"


def batch(n, a, b, k, tag):
    """One batch: A's per-pair scores."""
    glog = f"{O}/opt_logs/{tag}_b{k}.jsonl"
    os.makedirs(os.path.dirname(glog), exist_ok=True)
    # A batch whose 32 games are all logged is reused (restarts are cheap).
    if os.path.exists(glog) and sum(1 for _ in open(glog)) >= 32:
        return pair_scores(glog)
    if os.path.exists(glog):
        os.remove(glog)
    cmd = (
        f"source scripts/ort-env.sh >/dev/null; {O}/minions-engine steps-match --a '{spec(n, a)}' --b '{spec(n, b)}' "
        f"--pairs 16 --n1 {n} --threads 16 --seed {1000 * k + n} --opening-turns 2 --even-bid --game-log {glog}"
    )
    # Through chunked_match.py (2026-10-12): chunks never run beside the
    # cycle's training (killed and rerun if a learner starts), one GPU match
    # at a time, and with YIELD_TO_EVALS the cycle's evals go first.
    if os.path.exists(glog):
        os.remove(glog)
    wait_for_memory(6)
    wcmd = cmd.replace(f"{O}/minions-engine steps-match", f"python3 {os.path.dirname(O)}/chunked_match.py {O}/minions-engine steps-match")
    # 2026-10-13: a 16-pair chunk keeps all 16 threads busy (one pair per
    # thread; 4-pair chunks used 1.6 cores); the sweep has its own two lock
    # slots (the cycle's evals keep gpu_match.lock) and runs beside the
    # learner (3.3 GB since c1a9e8f); gpu.hold still stops it.
    env = dict(os.environ, YIELD_TO_EVALS="0", YIELD_TO_LEARNER="0", CHUNK_PAIRS="16",
               MATCH_LOCKS="gpu_match.lock.s1 gpu_match.lock.s2")
    with open(f"{O}/opt_logs/{tag}_b{k}.log", "w") as f:
        subprocess.run(wcmd, shell=True, executable="/bin/bash", cwd="/home/matir/playground", stdout=f,
                       stderr=subprocess.STDOUT, env=env)
    return pair_scores(glog)


def pair_scores(glog):
    pairs = {}
    for line in open(glog):
        g = json.loads(line)
        w = g["winner"]
        s = 0.5 if w == 3 else float((w == 1) == g["a_first"])
        pairs.setdefault(g["pair"], []).append(s)
    return [sum(v) / len(v) for v in pairs.values() if len(v) == 2]


def compare(n, a, b):
    """'win' / 'loss' / 'tie' for a vs b at budget n (sequential)."""
    key = f"{n} {spec(n, a)} {spec(n, b)}"
    if key in st["cmp"]:
        return st["cmp"][key]["result"]
    # The same pair measured the other way round (b vs a): flip it.
    rkey = f"{n} {spec(n, b)} {spec(n, a)}"
    if rkey in st["cmp"]:
        return {"win": "loss", "loss": "win"}.get(st["cmp"][rkey]["result"], "tie")
    tag = re.sub(r"[^0-9a-z._-]", "_", f"n{n}_{c_of(n, a):.3g}_{a[1]:.3g}_vs_{c_of(n, b):.3g}_{b[1]:.3g}")
    scores, t0 = [], time.time()
    for k in range(MAX_BATCHES):
        scores += batch(n, a, b, k, tag)
        m = sum(scores) / len(scores)
        sd = math.sqrt(sum((x - m) ** 2 for x in scores) / max(len(scores) - 1, 1))
        se = max(sd / math.sqrt(len(scores)), 1e-9)
        res = "win" if m - 0.5 > 2 * se else "loss" if 0.5 - m > 2 * se else None
        if res:
            break
    res = res or "tie"
    with LOCK:
        st["cmp"][key] = {"result": res, "mean": m, "se": se, "games": 2 * len(scores)}
    save()
    log(f"n {n}: {desc(n, a)} vs {desc(n, b)}: {m:.3f} +- {se:.3f} over {2 * len(scores)} games -> {res} ({(time.time() - t0) / 60:.0f} min)")
    return res


def optimize(n, start):
    """Each pass compares all four neighbours (+-step on each axis) of the
    best with it, concurrently; the winner with the highest score becomes
    the best (the next pass reuses cached comparisons). A pass with no win
    halves the steps; at the finest steps it ends."""
    from concurrent.futures import ThreadPoolExecutor
    run = st["runs"].setdefault(str(n), {"best": start, "sL": 1.0, "sa": 0.2})
    best, sL, sa = tuple(run["best"]), run["sL"], run["sa"]
    log(f"n {n}: start {desc(n, best)}, steps L {sL} a {sa}")
    while True:
        cands = []
        for axis, step in ((0, sL), (1, sa)):
            for d in (+1, -1):
                c = list(best)
                c[axis] = round(c[axis] + d * step, 4)
                c = tuple(c)
                if 0.1 <= c[1] <= 1.0 and c_of(n, c) >= 0.25:
                    cands.append(c)
        with ThreadPoolExecutor(len(cands)) as ex:
            res = list(ex.map(lambda c: compare(n, c, best), cands))
        wins = [c for c, r in zip(cands, res) if r == "win"]
        if wins:
            def score(c):
                e = st["cmp"].get(f"{n} {spec(n, c)} {spec(n, best)}")
                return e["mean"] if e else 1 - st["cmp"][f"{n} {spec(n, best)} {spec(n, c)}"]["mean"]
            best = max(wins, key=score)
            run["best"] = list(best)
            save()
            log(f"n {n}: best now {desc(n, best)}")
            continue
        if sL <= 0.25 and sa <= 0.05:
            break
        sL, sa = max(sL / 2, 0.25), max(sa / 2, 0.05)
        run["sL"], run["sa"] = sL, sa
        save()
        log(f"n {n}: no step won; steps now L {sL} (k x{2 ** sL:.2f}), a {sa}")
    log(f"n {n}: OPTIMUM {desc(n, best)}")
    return best


# Start at c=4, alpha 0.5 (best of the grid at 100-800 visits).
optimize(N, (math.log2(4 * N ** 0.5), 0.5))
log(f"done n {N}")
