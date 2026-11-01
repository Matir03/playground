"""Summarize a turn-compare output: A's turns vs B's under the reference, and A's search stats (cheap logs)."""
import json, statistics as st, sys
r = [json.loads(l) for l in open(sys.argv[1])]
r = [x for x in r if x["va"] is not None and x["vb"] is not None]
d = [x["va"] - x["vb"] for x in r]
out = (f"{len(r)} pos; same {sum(x['same'] for x in r)}; ref A {st.mean(x['va'] for x in r):.3f} B {st.mean(x['vb'] for x in r):.3f}; "
       f"A-B {st.mean(d):+.3f} +- {st.stdev(d) / len(d) ** 0.5:.3f}; worse>0.1 {sum(1 for x in d if x < -0.1)}, better>0.1 {sum(1 for x in d if x > 0.1)}")
logs = [x.get("a_log") for x in r if x.get("a_log") and "t_walk" in x["a_log"]]
if logs:
    m = lambda k: st.median([l[k] for l in logs if k in l] or [float("nan")])
    out += f" | med secs {m('secs'):.2f} walk {m('t_walk'):.2f} gpu {m('t_gpu'):.2f} kids {m('kids'):.0f}"
    if any("best1" in l for l in logs):
        out += f" best1 {st.mean(l['best1'] for l in logs if 'best1' in l):.3f}"
    if logs[0].get("et"):
        out += (f" depth {m('mean_depth'):.2f} top1 {st.median(l['top_n'][0] for l in logs if l.get('top_n')):.0f}"
                f" picked_n {m('picked_n'):.0f} batches {m('gpu_batches'):.0f} stuck {m('stuck'):.0f} illegal {m('t1_illegal'):.0f}")
    else:
        out += f" pooled {m('pooled'):.0f} pool_k {m('pool_k'):.0f} pw_c {m('pw_c'):.0f}"
print(out)
