"""Cheap player's GPU rows per batch from a game log: per search, gpu_calls / gpu_batches (median, mean over searches)."""
import json, statistics as st, sys
r = [t["search"] for l in open(sys.argv[1]) for t in json.loads(l)["turns"]
     if (t.get("search") or {}).get("gpu_batches")]
x = [s["gpu_calls"] / s["gpu_batches"] for s in r]
print(f"rows/batch med {st.median(x):.1f} mean {st.mean(x):.1f}" if x else "rows/batch n/a")
