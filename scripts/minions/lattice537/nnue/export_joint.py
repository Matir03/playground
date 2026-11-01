"""A lattice net dir whose tier-1 call returns the production value (v1, from NET's own trunk + tier-2 head, exactly as
the cycle exports it) but the trunk image h from a jointly fine-tuned trunk (n8train --joint's trunk.pt), so a
trunk-conditioned NNUE trained jointly gets its own images in the search. Tier 2 is NET's.

Usage: export_joint.py NET_DIR TRUNK_PT OUT_DIR   (cycle flags: pos:96x8 / 96x6 / --lview --t1-node)"""
import os, shutil, sys

import torch

sys.path.insert(0, "python")
import minions_lattice_learner as LL

net_dir, trunk_pt, out = sys.argv[1:4]
t2 = LL.build_t1("pos:96x8")
LL.load_lenient(t2, LL.pos_from_res(torch.load(trunk_pt, map_location="cpu")), "tuned trunk")
tuned = LL.Trunk(t2).eval()
Base = LL.Tier1Export


class Dual(Base):
    def __init__(self, trunk, t2h=None, pos_value=True):
        super().__init__(trunk, t2h, pos_value)
        self.tuned = tuned.to(next(trunk.parameters()).device)

    def forward(self, ridx, rscal):
        v1, _ = super().forward(ridx, rscal)
        h, _ = self.tuned(LL.dense_x(ridx, rscal))
        return v1, h.half()


LL.Tier1Export = Dual
sys.argv = ["minions_lattice_learner.py", "--export-only", "--t1", f"{net_dir}/net.pt", "--t1-arch", "pos:96x8", "--init",
            f"{net_dir}/t2.pt", "--arch", "96x6", "--lview", "--t1-node", "--energy-weight", "0.2", "--value-loss", "mse",
            "--out", out]
LL.main()
for f in ("cdf.bin", "cdf.pt"):
    if os.path.exists(f"{net_dir}/{f}"):
        shutil.copy(f"{net_dir}/{f}", out)
print(f"joint tier-1 export in {out}")
