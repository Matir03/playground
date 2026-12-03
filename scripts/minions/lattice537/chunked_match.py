#!/usr/bin/env python3
"""A steps-match run in chunks that never shares the GPU with training.

Usage: chunked_match.py <minions-engine binary> steps-match <steps-match args>

The 8 GB GPU holds self-play plus one more GPU process. A third one (an eval
match beside self-play and the learner) slowed training ~100x and, at full
VRAM, preceded a host crash (2026-10-12). SIGSTOP does not help: a paused
match keeps its VRAM. So the match runs as chunks of CHUNK_PAIRS pairs (env,
default 16), each one:
  - started only while no learner (minions_lattice_learner.py) runs, and,
    with YIELD_TO_EVALS=1 (side experiments), no cycle evals (evals.lock);
  - holding gpu_match.lock (flock), so one match chunk runs at a time;
  - with YIELD_TO_LEARNER=1 only, killed and rerun from scratch if a
    learner starts (off by default since 2026-10-14: the learner's window
    moved to host memory on 2026-10-13, it peaks ~3.3 GB, and a match
    beside it fits);
  - MATCH_LOCKS (env, space-separated file names in this dir, default
    gpu_match.lock): the lock slots it may take, any free one; the cycle's
    evals use the default slot, side experiments their own slots.
Chunk i uses seed + 7919 i, so chunks draw different openings. The chunks'
game logs are concatenated into --game-log with pair numbers offset, and
the last line printed is steps-match's own summary format, "A score s +- se
over n games (A wins a, B wins b, draws d) in t s", so callers parse it as
before. Exits non-zero if a chunk fails 3 times."""
import fcntl, json, math, os, re, signal, subprocess, sys, time

# The lineage's data dir (the script lives in scripts/minions/lattice537/; locks and chunk logs go with the data).
D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "data", "models", "minions", "lattice537")
D = os.path.normpath(D)
LOCK = os.path.join(D, "gpu_match.lock")
EVALS_LOCK = os.path.join(D, "evals.lock")
# 16 since 2026-10-24 (user): 4-pair chunks (8 games) left the GPU ~1 GB / ~1.2 cores busy; 16 pairs (32 games at
# once) ran a 32-game match 2.7x faster. A chunk that is running still finishes beside a learner (that fits).
CHUNK = int(os.environ.get("CHUNK_PAIRS", "16"))
# CUDA-graph replays in the match's lattice runner (2026-10-24): per-turn search 9.4 -> 5.9 s with 32 games in
# flight (a second runner session added nothing). Set LATTICE_CUDA_GRAPH=0 to turn them off.
os.environ.setdefault("LATTICE_CUDA_GRAPH", "1")
YIELD = os.environ.get("YIELD_TO_EVALS") == "1"
# Off by default since 2026-10-14 02:20: with the sweep running too, a
# 4-pair eval chunk outlasted the ~24 min between trainings, so killing it
# at each learner start livelocked featured 928 for 2 h.
YIELD_LEARNER = os.environ.get("YIELD_TO_LEARNER", "0") == "1"
LOCKS = [os.path.join(D, x) for x in os.environ.get("MATCH_LOCKS", "gpu_match.lock").split()]

argv = sys.argv[1:]
binary, rest = argv[0], argv[1:]


def take(flag, default=None):
    """Remove `flag value` from rest; return the value."""
    if flag in rest:
        i = rest.index(flag)
        v = rest[i + 1]
        del rest[i : i + 2]
        return v
    return default


pairs = int(take("--pairs", "16"))
seed = int(take("--seed", "1"))
glog = take("--game-log")
tmpdir = os.path.join(D, "chunk_tmp", f"{os.getpid()}")
os.makedirs(tmpdir, exist_ok=True)
current = None


def on_term(*_):
    if current is not None and current.poll() is None:
        os.killpg(current.pid, signal.SIGTERM)
    sys.exit(143)


signal.signal(signal.SIGTERM, on_term)


def learner_running():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read()
        except OSError:
            continue
        # A python process running the learner script (not a shell whose
        # command text merely mentions it).
        args = cmd.split(b"\0")
        if b"python" in args[0] and any(x.endswith(b"minions_lattice_learner.py") for x in args[1:3]):
            return True
    return False


HOLD = os.path.join(D, "gpu.hold")  # gpuwatch.py: GPU too full or too hot


def blocked():
    """A running chunk is killed on this."""
    return (YIELD_LEARNER and learner_running()) or os.path.exists(HOLD) or (YIELD and os.path.exists(EVALS_LOCK))


def start_blocked():
    """A new chunk does not start on this: also while the learner trains
    (2026-10-14: learner + 3 matches reached 7.9 GB of VRAM), though a
    running chunk is left to finish (killing it livelocked featured 928)."""
    return blocked() or learner_running()


def take_slot():
    """An open file holding one free lock slot (waits for one)."""
    while True:
        for path in LOCKS:
            lk = open(path, "w")
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return lk
            except OSError:
                lk.close()
        time.sleep(2)


def run_chunk(i, n):
    """Run chunk i (n pairs) to completion; its game log path."""
    global current
    out = os.path.join(tmpdir, f"c{i}.jsonl")
    for attempt in range(1000):
        while start_blocked():
            time.sleep(5)
        with take_slot():
            if start_blocked():
                continue
            if os.path.exists(out):
                os.remove(out)
            cmd = [binary] + rest + ["--pairs", str(n), "--seed", str(seed + 7919 * i), "--game-log", out]
            with open(os.path.join(tmpdir, f"c{i}.log"), "w") as f:
                current = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                killed = False
                while current.poll() is None:
                    time.sleep(1)
                    if current.poll() is None and blocked():
                        os.killpg(current.pid, signal.SIGTERM)
                        current.wait()
                        killed = True
            st = current.returncode
            current = None
        if killed:
            continue
        games = sum(1 for _ in open(out)) if os.path.exists(out) else 0
        if st == 0 and games >= 2 * n:
            return out
        print(f"chunk {i}: status {st}, {games} of {2 * n} games (attempt {attempt + 1})", file=sys.stderr)
        if attempt >= 2:
            print(open(os.path.join(tmpdir, f"c{i}.log")).read()[-2000:], file=sys.stderr)
            sys.exit(1)
    sys.exit(1)


t0 = time.time()
games, offset = [], 0
for i in range(math.ceil(pairs / CHUNK)):
    n = min(CHUNK, pairs - i * CHUNK)
    for line in open(run_chunk(i, n)):
        g = json.loads(line)
        if "pair" in g:
            g["pair"] += offset
        games.append(g)
    offset += n
if glog:
    with open(glog, "w") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")
std_g = [g for g in games if isinstance(g.get("map"), str) and g["map"].startswith("std:")]
rand_g = [g for g in games if g.get("map") == "random"]
if std_g:
    def _map_score(gs):
        if not gs:
            return 0.0
        w = sum(1 for g in gs if g["winner"] in (1, 2) and (g["winner"] == 1) == g["a_first"])
        d = sum(1 for g in gs if g["winner"] == 3)
        return (w + 0.5 * d) / len(gs)

    print(f"  maps: std {_map_score(std_g):.3f} ({len(std_g)}g) / rand {_map_score(rand_g):.3f} ({len(rand_g)}g)")
wa = sum(1 for g in games if g["winner"] in (1, 2) and (g["winner"] == 1) == g["a_first"])
dr = sum(1 for g in games if g["winner"] == 3)
wb = len(games) - wa - dr
m = (wa + 0.5 * dr) / max(len(games), 1)
se = math.sqrt(m * (1 - m) / max(len(games), 1))
print(f"A score {m:.3f} +- {se:.3f} over {len(games)} games (A wins {wa}, B wins {wb}, draws {dr}) in {time.time() - t0:.0f}s")
subprocess.run(["rm", "-rf", tmpdir])
