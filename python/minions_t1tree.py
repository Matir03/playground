"""Read a tier-1 tree saved by `lattice-pick --save-trees` (pickbench::save_tree).

    t = load(path)
    t.parent[i], t.n[i], t.q[i] (mean for node i's mover), t.kids[i] (in the order found),
    t.log(i) -> (visit numbers, values for node i's mover), t.commits(i) -> [(var, choice)],
    t.trace(i) -> [(commitments made, kid value for the parent's mover)], t.terminal[i] (NaN if not).
"""
import sys
import numpy as np

NODE = np.dtype([("parent", "<u4"), ("sink", "<u4"), ("found", "<u4"), ("found_visit", "<u4"), ("n", "<u4"),
                 ("pre0", "<u4"), ("pre1", "<u4"), ("flags", "<u4"), ("w", "<f8"), ("terminal", "<f4"), ("lat_nodes", "<u4")])
NONE = 2**32 - 1


class Tree:
    def __init__(self, b):
        assert b[:8] == b"T1TREE01", b[:8]
        o = 8
        self.n_nodes, self.visits_done, n_log, n_commit, n_trace = np.frombuffer(b, "<u4", 5, o); o += 20
        (sl,) = np.frombuffer(b, "<u4", 1, o); o += 4
        self.state = b[o:o + sl]; o += sl
        N = int(self.n_nodes)
        self.nodes = np.frombuffer(b, NODE, N, o); o += N * NODE.itemsize
        def arr(count, dt, o):
            a = np.frombuffer(b, dt, count, o)
            return a, o + a.nbytes
        self.log_off, o = arr(N + 1, "<u4", o)
        self._log, o = arr(int(n_log), np.dtype([("g", "<u4"), ("v", "<f4")]), o)
        self.commit_off, o = arr(N + 1, "<u4", o)
        self._commits, o = arr(int(n_commit), np.dtype([("var", "u1"), ("choice", "u1")]), o)
        self.trace_off, o = arr(N + 1, "<u4", o)
        self._trace, o = arr(int(n_trace), np.dtype([("d", "<u4"), ("v", "<f4")]), o)
        assert o == len(b), (o, len(b))
        self.parent = self.nodes["parent"].astype(np.int64)
        self.parent[self.parent == NONE] = -1
        self.n = self.nodes["n"]
        self.q = self.nodes["w"] / np.maximum(self.n, 1)
        self.terminal = self.nodes["terminal"]
        self.kids = [[] for _ in range(N)]
        for i in range(1, N):
            self.kids[self.parent[i]].append(i)

    def log(self, i):
        e = self._log[self.log_off[i]:self.log_off[i + 1]]
        return e["g"], e["v"]

    def commits(self, i):
        e = self._commits[self.commit_off[i]:self.commit_off[i + 1]]
        return list(zip(e["var"].tolist(), e["choice"].tolist()))

    def trace(self, i):
        e = self._trace[self.trace_off[i]:self.trace_off[i + 1]]
        return list(zip(e["d"].tolist(), e["v"].tolist()))

    def check(self):
        """Visits add up: a non-terminal node's visits are its own first one plus its children's."""
        bad = 0
        for i in range(len(self.n)):
            if np.isnan(self.terminal[i]):
                s = 1 + sum(int(self.n[c]) for c in self.kids[i])
                bad += s != self.n[i]
            assert len(self.log(i)[0]) == self.n[i], i
        return bad


def _read(path):
    b = open(path, "rb").read()
    if b[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard
        b = zstandard.ZstdDecompressor().decompressobj().decompress(b)
    return b


def load(path):
    return Tree(_read(path))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        t = load(p)
        r = t.kids[0]
        best = max(r, key=lambda c: (t.n[c], -t.q[c])) if r else None
        print(f"{p}: {t.n_nodes} nodes, {t.visits_done} visits, root children {len(r)}, "
              f"best child n {t.n[best] if best else 0}, visit-sum mismatches {t.check()}")


LNODE = np.dtype([("mask", "<u8"), ("packed", "<u8", (7,)), ("kind", "u1"), ("expanded", "u1"), ("nkids", "<u2"),
                  ("value", "<f4"), ("n", "<u4"), ("w", "<f8")])
LKID = np.dtype([("var", "u1"), ("choice", "u1"), ("dead", "u1"), ("pad", "u1"), ("logp", "<f4"), ("v", "<f4"), ("node", "<u4")])


class Lattice:
    """One tier-1 node's commitment lattice. kind: 0 inner, 1 sink, 2 dead. value/v are for the lattice's mover."""
    def __init__(self, nodes, kid_off, kids):
        self.nodes, self.kid_off, self._kids = nodes, kid_off, kids

    def kids(self, j):
        return self._kids[self.kid_off[j]:self.kid_off[j + 1]]


def load_lattices(path):
    """{tier-1 node index: Lattice} from a pos_XXXX.lat.bin."""
    b = _read(path)
    assert b[:8] == b"T1LATT02", b[:8]
    (count,) = np.frombuffer(b, "<u4", 1, 8)
    o, out = 12, {}
    for _ in range(int(count)):
        i, m, nk = (int(x) for x in np.frombuffer(b, "<u4", 3, o)); o += 12
        nodes = np.frombuffer(b, LNODE, m, o); o += nodes.nbytes
        kids = np.frombuffer(b, LKID, nk, o); o += kids.nbytes
        kid_off = np.zeros(m + 1, np.int64)
        np.cumsum(nodes["nkids"], out=kid_off[1:])
        out[i] = Lattice(nodes, kid_off, kids)
    assert o == len(b), (o, len(b))
    return out
