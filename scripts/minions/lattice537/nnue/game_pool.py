"""A position pool (latgen MOPN format) from self-play game logs: every turn's position ('pos', the encoded state),
deduplicated, sampled. Usage: game_pool.py OUT.bin N 'glob of games/w*.jsonl' ..."""
import glob, json, random, sys
out, n = sys.argv[1], int(sys.argv[2])
seen = set()
for pat in sys.argv[3:]:
    for f in glob.glob(pat):
        for line in open(f):
            try:
                g = json.loads(line)
            except ValueError:
                continue
            for t in g.get("turns", []):
                p = t.get("pos")
                if p:
                    seen.add(p)
pos = sorted(seen)
random.Random(1).shuffle(pos)
pos = pos[:n]
rec = len(pos[0]) // 2
with open(out, "wb") as fh:
    fh.write(b"MOPN" + rec.to_bytes(4, "little"))
    for p in pos:
        b = bytes.fromhex(p)
        assert len(b) == rec
        fh.write(b)
print(f"{len(seen)} distinct positions, {len(pos)} written to {out} ({rec} bytes each)")
