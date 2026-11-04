# fpline.py BIN CG LO DELTA [N]: leaf samples by source line (needs line tables), innermost inlined frame + its caller.
import sys,subprocess,collections
B,f,lo,delta=sys.argv[1],sys.argv[2],int(sys.argv[3],16),int(sys.argv[4],16)
N=int(sys.argv[5]) if len(sys.argv)>5 else 40
leaf=collections.Counter(); T=0; first=True
for l in open(f):
    l=l.strip()
    if not l: first=True; continue
    if first:
        a=int(l.split()[0],16); T+=1
        if lo<=a<lo+0x2000000: leaf[a-lo+delta]+=1
        else: leaf[-1]+=1
        first=False
items=[(a,c) for a,c in leaf.items() if a>=0]
by=collections.Counter()
for i in range(0,len(items),3000):
    ch=items[i:i+3000]
    out=subprocess.run(['addr2line','-i','-a','-e',B]+[hex(a) for a,_ in ch],capture_output=True,text=True).stdout
    blocks=out.split('0x')[1:]
    for (a,c),blk in zip(ch,blocks):
        lines=[x.split('/src/')[-1] for x in blk.strip().split('\n')[1:]]
        key=lines[0] if lines else '?'
        if len(lines)>1 and ('library/' in lines[0] or 'rustc' in lines[0] or '.cargo' in lines[0]): key=lines[0].split('/')[-1]+' <- '+next((x for x in lines[1:] if 'library/' not in x and 'rustc' not in x and '.cargo' not in x), lines[-1])
        if len(lines)>1 and (key.startswith('bitboard.rs') or key.startswith('game.rs') or ' <- ' in key):
            key=key+' <- '+' <- '.join(x for x in lines[1:4] if 'library/' not in x and 'rustc' not in x)
        by[key]+=c
print(T,"samples; external leaf",round(100*leaf[-1]/T,1),"%")
for k,c in by.most_common(N): print(f"{100*c/T:5.1f}% {k}")
