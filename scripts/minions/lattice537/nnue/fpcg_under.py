# fpcg_under.py BIN CG LO DELTA ANCESTOR [N]: of the samples whose stack contains ANCESTOR, the share (of all samples)
# going through each engine function below it -- the inclusive breakdown fpcg.py cannot give.
import sys,subprocess,collections,re
B, f, lo, delta, anc = sys.argv[1], sys.argv[2], int(sys.argv[3],16), int(sys.argv[4],16), sys.argv[5]
N = int(sys.argv[6]) if len(sys.argv) > 6 else 30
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
T=len(samples); under=collections.Counter(); k=0; leaf=collections.Counter()
for s in samples:
    names=[name.get(a,'<ext>') if eng(a) else '<ext>' for a in s]
    idx=[i for i,n in enumerate(names) if n.endswith(anc)]
    if not idx: continue
    k+=1; top=max(idx)  # outermost occurrence (stack is leaf-first)
    for n in set(names[:top]): under[n]+=1
    leaf[names[0]]+=1
print(f"{T} samples; under {anc}: {100*k/T:.1f}%")
for n,c in under.most_common(N): print(f"  {100*c/T:5.1f}%  {n}")
print("self (leaf) under it:")
for n,c in leaf.most_common(15): print(f"  {100*c/T:5.1f}%  {n}")
