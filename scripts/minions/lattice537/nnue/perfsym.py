#!/usr/bin/env python3
"""Symbolize `perf script` call chains for a binary perf cannot symbolize on this box (2026-11-09; see the memory note
minions-lattice-stats-perf): addr = ip - map_base + map_pgoff + (seg_vaddr - seg_offset). Prints self and inclusive time
per function, per thread name. Usage: perfsym.py BINARY PERF_SCRIPT_TXT [thread-substring] [top]"""
import bisect, collections, re, subprocess, sys

binary, txt = sys.argv[1], sys.argv[2]
want = sys.argv[3] if len(sys.argv) > 3 else ''
top = int(sys.argv[4]) if len(sys.argv) > 4 else 40
syms = []
for l in subprocess.run(['nm', '-n', '--demangle', binary], capture_output=True, text=True).stdout.splitlines():
    p = l.split(' ', 2)
    if len(p) == 3 and p[1] in ('t', 'T', 'w', 'W') and p[0]:
        syms.append((int(p[0], 16), p[2]))
addrs = [a for a, _ in syms]
seg = subprocess.run(['readelf', '-lW', binary], capture_output=True, text=True).stdout
delta = None
for l in seg.splitlines():
    f = l.split()
    if f and f[0] == 'LOAD' and 'E' in f[-2]:
        delta = int(f[2], 16) - int(f[1], 16)
base = pgoff = None

def name(ip):
    a = ip - base + pgoff + delta
    i = bisect.bisect_right(addrs, a) - 1
    if i < 0:
        return '?'
    s = syms[i][1]
    s = re.sub(r'::h[0-9a-f]{16}$', '', s)
    s = re.sub(r'<[^<>]*>', '<>', s) if len(s) > 120 else s
    return s

selfc = collections.Counter(); incl = collections.Counter(); total = 0
comm = None; chain = []
def flush():
    global total
    if comm is None or not chain or (want and not any(w in comm for w in want.split(','))):
        return
    total += 1
    selfc[chain[0]] += 1
    for f in set(chain):
        incl[f] += 1
for l in open(txt, errors='replace'):
    if 'PERF_RECORD_MMAP' in l:
        m = re.search(r'\[0x([0-9a-f]+)\(0x[0-9a-f]+\) @ 0x([0-9a-f]+)', l)
        if m and 'r-xp' in l and l.rstrip().endswith('/' + binary.split('/')[-1]):
            base, pgoff = int(m.group(1), 16), int(m.group(2), 16)
        continue
    if not l.strip():
        flush(); comm = None; chain = []
        continue
    if not l[0].isspace():
        flush(); chain = []
        comm = ' '.join(l.split()[:2])
        continue
    f = l.split()
    try:
        ip = int(f[0], 16)
    except ValueError:
        continue
    dso = l.strip().split()[-1]
    chain.append(name(ip) if binary.split('/')[-1] in dso else dso.strip('()').split('/')[-1])
flush()
print(f'{total} samples (thread filter {want!r})')
print('--- self'); [print(f'{100*c/total:5.1f}%  {s}') for s, c in selfc.most_common(top)]
print('--- inclusive'); [print(f'{100*c/total:5.1f}%  {s}') for s, c in incl.most_common(top)]
