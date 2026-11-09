import json,sys,math
A={0:{},1:{}}; seq=[]
for l in open(sys.argv[1]):
    sq=[]
    for x in json.loads(l)['turns']:
        s=x.get('search',{}); s1=s.get('t1',{})
        if not s1: continue
        a=1 if s1.get('cb_used') else 0; t=A[a]; t['n']=t.get('n',0)+1; t['secs']=t.get('secs',0)+s['secs']
        for k in ('advance_secs','eval_secs','lat_secs','prep_jobs','prep_main_secs','prep_pool_secs','adv_calls','passes','wake_skips','eval_calls'):
            t[k]=t.get(k,0)+s1.get(k,0)
        sq.append((a,s['secs']))
    seq.append(sq)
pairs=[]
for sq in seq:
    for i in range(len(sq)-2):
        if sq[i][0]!=sq[i+2][0]:
            on,off=(sq[i][1],sq[i+2][1]) if sq[i][0] else (sq[i+2][1],sq[i][1]); pairs.append(math.log(on/off))
for a in (0,1):
    t=A[a]; n=max(t.get('n',1),1)
    print('cb' if a else 'plain', ' '.join(f"{k}={(v/n):.3f}" if isinstance(v,float) else f"{k}={v//n}" for k,v in t.items()))
m=sum(pairs)/len(pairs); sd=(sum((x-m)**2 for x in pairs)/(len(pairs)-1))**.5
print(f"paired cb/plain {math.exp(m):.3f} x/÷ {math.exp(sd/len(pairs)**.5):.3f} ({len(pairs)} pairs)")
