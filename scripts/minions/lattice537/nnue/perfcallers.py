#!/usr/bin/env python3
"""Callers of leaf hot spots in symbolized perf call chains (companion to perfsym.py, 2026-11-09).
Usage: perfcallers.py BINARY PERF_SCRIPT_TXT TIDS(comma) TARGET[,TARGET...]: for each target leaf (substring), the first
non-runtime frame above it."""
import bisect, collections, re, subprocess, sys
binary, txt, tids, targets = sys.argv[1], sys.argv[2], set(sys.argv[3].split(',')), sys.argv[4].split(',')
syms = []
for l in subprocess.run(['nm', '-n', '--demangle', binary], capture_output=True, text=True).stdout.splitlines():
    p = l.split(' ', 2)
    if len(p) == 3 and p[1] in ('t', 'T', 'w', 'W') and p[0]:
        syms.append((int(p[0], 16), re.sub(r'::h[0-9a-f]{16}$', '', p[2])[:110]))
addrs = [a for a, _ in syms]
seg = subprocess.run(['readelf', '-lW', binary], capture_output=True, text=True).stdout
delta = next(int(f[2], 16) - int(f[1], 16) for f in (l.split() for l in seg.splitlines()) if f and f[0] == 'LOAD' and 'E' in f[-2])
base = pgoff = None
skip = ('core::', 'alloc::', 'hashbrown', 'std::', '__rustc', 'libc', 'mi_', '_mi_', 'libm', '[vdso]')
def nm(ip):
    i = bisect.bisect_right(addrs, ip - base + pgoff + delta) - 1
    return syms[i][1]
callers = collections.defaultdict(collections.Counter); total = 0; tid = None; chain = []
def flush():
    global total
    if tid in tids and chain:
        total += 1
        for t in targets:
            if t in chain[0]:
                nxt = next((c for c in chain[1:] if not c.startswith(skip) and t not in c), '?')
                callers[t][nxt] += 1
for l in open(txt, errors='replace'):
    if 'PERF_RECORD_MMAP' in l:
        m = re.search(r'\[0x([0-9a-f]+)\(0x[0-9a-f]+\) @ 0x([0-9a-f]+)', l)
        if m and 'r-xp' in l and l.rstrip().endswith('/' + binary.split('/')[-1]):
            base, pgoff = int(m.group(1), 16), int(m.group(2), 16)
        continue
    if not l.strip():
        flush(); tid = None; chain = []; continue
    if not l[0].isspace():
        flush(); chain = []; tid = l.split()[1]; continue
    f = l.split()
    try:
        ip = int(f[0], 16)
    except ValueError:
        continue
    d = l.strip().split()[-1]
    chain.append(nm(ip) if binary.split('/')[-1] in d else d.strip('()').split('/')[-1])
flush()
for t, c in callers.items():
    n = sum(c.values())
    print(f'{t}: {100*n/total:.1f}% of samples')
    for k, v in c.most_common(10):
        print(f'   {100*v/n:4.0f}%  {k}')
