import sys,subprocess,collections,re
B, f, lo, delta = sys.argv[1], sys.argv[2], int(sys.argv[3],16), int(sys.argv[4],16)
size=0xaaa000
samples=[];cur=[]
for l in open(f):
    l=l.strip()
    if not l:
        if cur: samples.append(cur); cur=[]
        continue
    cur.append(int(l.split()[0],16))
if cur: samples.append(cur)
eng=lambda a: lo<=a<lo+size
addrs=sorted({a for s in samples for a in s if eng(a)})
name={}
for i in range(0,len(addrs),4000):
    ch=addrs[i:i+4000]
    out=subprocess.run(['addr2line','-f','-C','-e',B]+[hex(a-lo+delta) for a in ch],capture_output=True,text=True).stdout.split('\n')[0::2]
    for a,n in zip(ch,out): name[a]=re.sub(r'::\{\{closure\}\}','',n)[:95]
nm=lambda a: name.get(a,'<ext>') if eng(a) else '<ext>'
T=len(samples)
inc=collections.Counter(); mic=collections.Counter(); self_=collections.Counter()
ismi=lambda n: n.startswith('mi_') or n.startswith('_mi') or 'alloc::' in n or 'RawVec' in n or n.startswith('__rust') or 'drop_in_place' in n
for s in samples:
    names=[nm(a) for a in s]
    self_[names[0]]+=1
    for n in set(names): inc[n]+=1
    if ismi(names[0]):
        for n in names[1:]:
            if n!='<ext>' and not ismi(n) and 'from_iter' not in n and 'Vec<T' not in n and 'clone' not in n.lower():
                mic[n]+=1;break
print(f"{T} samples; allocator-leaf samples {sum(mic.values())/T*100:.1f}%")
print("allocation callers (first non-allocator frame):")
for n,c in mic.most_common(18): print(f"  {100*c/T:5.2f}% {n}")
print("inclusive (engine):")
for n,c in inc.most_common(60):
    if n!='<ext>' and ('lattice' in n or 'tier1' in n or 'steps' in n or 'latgen' in n): print(f"  {100*c/T:5.1f}% {n}")
