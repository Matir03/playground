"""CPU-only verification suite for Phase 2 surgical upgrades in minions_lattice_learner.py:
  1. Per-record & stage-balanced T2 loss normalization (--t2-per-record-norm, --t2-stage-weights)
     + composition with --min-cell-support 2 (all-forced Fates NaN safety).
  2. Within-Fate pair upweighting in pairwise_ver (--energy-within-fate-weight, --energy-within-fate-dq)
     using exact lview.rs enemy fate planes 13..16 (stay, killed, unsummoned).

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES="" before importing torch).
"""

import json
import os
import re
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L


GEN140_DIR = "/home/matir/playground/data/models/minions/board10/data/gen140"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LVIEW_RS = os.path.join(REPO_ROOT, "crates", "games", "minions", "src", "lview.rs")


def _make_small_nets(lview=True, seed=0):
    torch.manual_seed(seed)
    net1 = L.build_t1("pos:16x1")
    trunk = L.Trunk(net1, update_unused_head_bn=False)
    t2 = L.T2Net(16, 16, 1, lview=lview, energy_arch="conv3x3_pool")
    trunk.eval()
    t2.eval()
    return net1, trunk, t2


def _make_synth_t2(rec_specs, dev="cpu"):
    """Build a synthetic T2Set from a list of dicts:
      {stage, q, qok, n, kids: [(cell, slot, kn, kq, kqok), ...]}
    """
    n_recs = len(rec_specs)
    recs = np.zeros(n_recs, dtype=L.T2_DTYPE)
    kids_list = []
    for i, sp in enumerate(rec_specs):
        recs["stage"][i] = sp["stage"]
        recs["sink"][i] = 1
        recs["n"][i] = sp.get("n", 32.0)
        recs["q"][i] = sp["q"] if sp.get("qok", True) else -1.0
        recs["rn"][i] = 2
        recs["ract"][i, 0] = 0 * L.CELLS + (i % L.CELLS)
        recs["ract"][i, 1] = 6 * L.CELLS + ((i + 7) % L.CELLS)
        recs["nn"][i] = 2
        recs["nact"][i, 0] = 0 * L.CELLS + (i % L.CELLS)
        recs["nact"][i, 1] = 13 * L.CELLS + ((i + 7) % L.CELLS)
        ks = sp["kids"]
        recs["kids"][i] = len(ks)
        for cell, slot, kn, kq, kqok in ks:
            k = np.zeros(1, dtype=L.KID_DTYPE)
            k["cell"][0] = cell
            k["slot"][0] = slot
            k["n"][0] = kn
            k["q"][0] = kq if kqok else -1.0
            kids_list.append(k)
    kids = np.concatenate(kids_list) if kids_list else np.zeros(0, dtype=L.KID_DTYPE)
    return L.T2Set(recs, kids, dev, all_visit_targets=False, slots=L.LV_SLOTS)


def _make_synth_eset(groups, dev="cpu"):
    """Build a synthetic ESet from a list of groups, each a list of child dicts:
      {visits, q, fate_planes: [(plane, cell), ...], extra_planes: [(plane, cell), ...]}
    """
    rows = []
    for g in groups:
        r0 = np.zeros(1, dtype=L.E_DTYPE)
        r0["kind"][0] = 0
        r0["n_active"][0] = 1
        r0["active"][0, 0] = 0
        r0["visits"][0] = sum(c["visits"] for c in g)
        r0["q"][0] = 0.5
        r0["sv"][0] = np.nan
        r0["prior"][0] = 1.0
        rows.append(r0)
        for c in g:
            rc = np.zeros(1, dtype=L.E_DTYPE)
            rc["kind"][0] = 1
            rc["visits"][0] = c["visits"]
            rc["q"][0] = c["q"]
            rc["sv"][0] = c.get("sv", 0.5)
            rc["prior"][0] = 0.01
            acts = list(c.get("fate_planes", [])) + list(c.get("extra_planes", []))
            rc["n_active"][0] = len(acts)
            for j, (pl, cell) in enumerate(acts):
                rc["active"][0, j] = pl * L.CELLS + cell
            rows.append(rc)
    return L.ESet(np.concatenate(rows), dev)


def test_lview_rs_plane_constants():
    """Verify Python LV_FATE / LV_FATE_PLANES match crates/games/minions/src/lview.rs exactly."""
    with open(LVIEW_RS) as f:
        src = f.read()
    m_fate = re.search(r"pub const LV_FATE:\s*usize\s*=\s*(\d+);", src)
    m_dec = re.search(r"pub const LV_DECIDED:\s*usize\s*=\s*(\d+);", src)
    assert m_fate and m_dec, "Could not parse LV_FATE / LV_DECIDED in lview.rs"
    lv_fate = int(m_fate.group(1))
    lv_decided = int(m_dec.group(1))
    assert L.LV_FATE == lv_fate == 13, (L.LV_FATE, lv_fate)
    assert L.LV_FATE_PLANES == (lv_decided - lv_fate) == 3, (L.LV_FATE_PLANES, lv_decided - lv_fate)

    # Verify _lview_fates_key distinguishes planes 13 (stay), 14 (kill), 15 (unsummon)
    # and is completely invariant to all non-fate planes (0..12, 16..24).
    base = torch.zeros(5, L.SPARSE_PLANES, L.N, L.N)
    # Child 0: stay at cell 5, kill at cell 12
    base[0, 13, 0, 5] = 1.0
    base[0, 14, 1, 2] = 1.0
    # Child 1: identical fates as Child 0, but different non-fate planes (units, moves, spawns, spawn_skip)
    base[1, 13, 0, 5] = 1.0
    base[1, 14, 1, 2] = 1.0
    base[1, 0, 0, 0] = 1.0
    base[1, 16, 2, 3] = 1.0
    base[1, 17, 4, 4] = 1.0
    base[1, 23, 5, 5] = 1.0
    base[1, 24, 6, 6] = 1.0
    # Child 2: differs ONLY on plane 15 (TARGET_UNSUMMON) -> catches the 13:15 off-by-one bug!
    base[2, 13, 0, 5] = 1.0
    base[2, 14, 1, 2] = 1.0
    base[2, 15, 3, 4] = 1.0
    # Child 3: differs ONLY on plane 14 (TARGET_KILL)
    base[3, 13, 0, 5] = 1.0
    base[3, 14, 1, 3] = 1.0
    # Child 4: differs ONLY on plane 13 (TARGET_STAY)
    base[4, 13, 0, 6] = 1.0
    base[4, 14, 1, 2] = 1.0

    fk = L._lview_fates_key(base)
    same = (fk[:, None, :] == fk[None, :, :]).all(dim=-1)
    assert bool(same[0, 1]), "Non-fate planes must NOT change fates_key"
    assert not bool(same[0, 2]), "Plane 15 (TARGET_UNSUMMON) MUST change fates_key"
    assert not bool(same[0, 3]), "Plane 14 (TARGET_KILL) MUST change fates_key"
    assert not bool(same[0, 4]), "Plane 13 (TARGET_STAY) MUST change fates_key"
    print("[PASS] test_lview_rs_plane_constants (exact match LV_FATE=13..16 incl. unsummoned plane 15)")


def test_parse_stage_weights():
    assert L.parse_stage_weights("") is None
    assert L.parse_stage_weights("1.5,1.5,0.5") == (1.5, 1.5, 0.5, 1.0)
    assert L.parse_stage_weights("1, 0, 2.5") == (1.0, 0.0, 2.5, 1.0)
    for bad in ("1,2", "1,2,3,4", "-1,1,1", "0,0,0", "nan,1,1", "inf,1,1", "a,b,c"):
        try:
            L.parse_stage_weights(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass
    print("[PASS] test_parse_stage_weights")


def test_t2_backward_compat_and_edge_cases():
    """Verify bit-exact legacy T2 loss + analytical accuracy & NaN safety for all-forced batches."""
    _, trunk, t2 = _make_small_nets(lview=True, seed=42)
    # Mix: rec0 = Fates all-forced (2 cells, 1 kid each), rec1 = Fates 2-choice,
    # rec2 = Moves (2 cells, 3 kids each), rec3 = Spawns (4 cells, 3 kids each),
    # rec4 = Moves with invalid q/kq (-1).
    ds = _make_synth_t2([
        {"stage": 0, "q": 0.4, "kids": [(1, 0, 16.0, 0.41, True), (2, 0, 16.0, 0.39, True)]},
        {"stage": 0, "q": 0.6, "kids": [(3, 0, 12.0, 0.62, True), (3, 1, 4.0, 0.52, True)]},
        {"stage": 1, "q": 0.5, "kids": [
            (4, 3, 10.0, 0.51, True), (4, 4, 6.0, 0.48, True), (4, 5, 2.0, 0.44, True),
            (5, 3, 8.0, 0.53, True), (5, 4, 8.0, 0.49, True), (5, 5, 4.0, 0.45, True),
        ]},
        {"stage": 2, "q": 0.7, "kids": [
            (10 + c, 40 + s, float(10 - 2 * s), 0.7 - 0.03 * s, True)
            for c in range(4) for s in range(3)
        ]},
        {"stage": 1, "q": -1.0, "qok": False, "kids": [(6, 3, 5.0, -1.0, False), (6, 4, 5.0, -1.0, False)]},
    ])
    idx = torch.arange(ds.n, dtype=torch.long)

    # 1. Bit-exact legacy comparison when all new flags are OFF
    ds.min_support = 1
    lp, lv, ln, ht = L.losses(trunk, t2, ds, idx)
    with torch.no_grad():
        h = trunk.forward_trunk(ds.rx(idx))
        logit, vlog, v, _ = t2(h, ds.nx(idx))
        rec_of, kid = ds.batch(idx)
        flat = ds.kflat[kid].long()
        lg, vl = logit[rec_of, flat], vlog[rec_of, flat]
        group = rec_of * L.CELLS + ds.kcell[kid].long()
        ng = len(idx) * L.CELLS
        logp = L.group_log_softmax(lg, group, ng)
        kn = ds.kn[kid]
        tot = torch.zeros(ng).index_add_(0, group, kn)
        tgt = kn / tot[group].clamp(min=1e-9)
        supp = torch.zeros(ng).index_add_(0, group, (kn > 0).float())
        cell_ok = (tot > 0) & (supp >= 1)
        tgt = tgt * cell_ok[group]
        nc = cell_ok.sum().clamp(min=1)
        ref_lp = -(tgt * logp).sum() / nc
        ref_ht = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / nc
        ref_lv = L.masked_bce(vl, ds.kq[kid], ds.kqok[kid])
        ref_ln = L.masked_bce(v, ds.q[idx], ds.qok[idx])
    assert lp.item() == ref_lp.item(), (lp.item(), ref_lp.item())
    assert lv.item() == ref_lv.item(), (lv.item(), ref_lv.item())
    assert ln.item() == ref_ln.item(), (ln.item(), ref_ln.item())
    assert ht.item() == ref_ht.item(), (ht.item(), ref_ht.item())

    # 2. Exact analytical check for --t2-per-record-norm + --min-cell-support 2 + --t2-stage-weights 1.5,1.5,0.5
    # Test under both mse and bce, and with node_visit_n0 > 0
    sw = L.parse_stage_weights("1.5,1.5,0.5")
    for vloss_mode in ("mse", "bce"):
        saved_vl = L.VALUE_LOSS
        L.VALUE_LOSS = vloss_mode
        try:
            ds.min_support = 2
            lp_n, lv_n, ln_n, ht_n = L.losses(
                trunk, t2, ds, idx, node_visit_n0=16.0, per_record_norm=True, stage_weights=sw
            )
            # Manual ground truth:
            # Active prior cells with support>=2: rec0=0 (skipped!), rec1=1 (st0, w=1.5),
            # rec2=2 (st1, w=1.5), rec3=4 (st2, w=0.5), rec4=1 (st1, w=1.5).
            with torch.no_grad():
                cell_ok2 = (tot > 0) & (supp >= 2)
                tgt2 = (kn / tot[group].clamp(min=1e-9)) * cell_ok2[group]
                kid_ce = -(tgt2 * logp)
                kid_h = -(tgt2 * torch.log(tgt2.clamp(min=1e-9)))
                sw_arr = [1.5, 1.5, 0.5, 1.0]
                p_num = p_den = h_num = 0.0
                v_num = v_den = 0.0
                n_num = n_den = 0.0
                for r in range(ds.n):
                    w_r = sw_arr[int(ds.stage[r])]
                    c_r = int(cell_ok2[r * L.CELLS : (r + 1) * L.CELLS].sum())
                    m_r = rec_of == r
                    if c_r > 0:
                        p_num += w_r * float(kid_ce[m_r].sum()) / c_r
                        h_num += w_r * float(kid_h[m_r].sum()) / c_r
                        p_den += w_r
                    km_r = m_r & ds.kqok[kid]
                    if bool(km_r.any()):
                        v_num += w_r * float(L.vloss_elem(vl[km_r], ds.kq[kid][km_r]).mean())
                        v_den += w_r
                    if bool(ds.qok[r]):
                        vw = float(ds.rec_n[r]) / (float(ds.rec_n[r]) + 16.0)
                        n_num += w_r * vw * float(L.vloss_elem(v[r : r + 1], ds.q[r : r + 1]).item())
                        n_den += w_r * vw
                assert abs(lp_n.item() - p_num / p_den) < 1e-6, (lp_n.item(), p_num / p_den)
                assert abs(ht_n.item() - h_num / p_den) < 1e-6, (ht_n.item(), h_num / p_den)
                assert abs(lv_n.item() - v_num / v_den) < 1e-6, (lv_n.item(), v_num / v_den)
                assert abs(ln_n.item() - n_num / n_den) < 1e-6, (ln_n.item(), n_num / n_den)
            t2.zero_grad(set_to_none=True)
            (lp_n + lv_n + ln_n).backward()
            for name, p in t2.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
        finally:
            L.VALUE_LOSS = saved_vl

    # 3. Extreme NaN guard: batch consisting 100% of all-forced Fates records (0 cells pass support>=2)
    #    AND a batch with 0 valid kid/node values!
    ds_forced = _make_synth_t2([
        {"stage": 0, "q": 0.4, "qok": False, "kids": [(1, 0, 16.0, -1.0, False), (2, 0, 16.0, -1.0, False)]},
        {"stage": 0, "q": 0.5, "qok": False, "kids": [(3, 0, 16.0, -1.0, False)]},
    ])
    ds_forced.min_support = 2
    idx_f = torch.arange(ds_forced.n, dtype=torch.long)
    t2.zero_grad(set_to_none=True)
    lp_f, lv_f, ln_f, ht_f = L.losses(
        trunk, t2, ds_forced, idx_f, per_record_norm=True, stage_weights=sw
    )
    assert lp_f.item() == 0.0 and lv_f.item() == 0.0 and ln_f.item() == 0.0 and ht_f.item() == 0.0
    (lp_f + lv_f + ln_f).backward()
    for name, p in t2.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all() and float(p.grad.abs().max()) == 0.0, (name, p.grad)

    # 4. Also test stage_weights WITHOUT per_record_norm (stage_weights="1,1,1" matches legacy!)
    ds.min_support = 1
    lp_u, lv_u, ln_u, ht_u = L.losses(
        trunk, t2, ds, idx, per_record_norm=False, stage_weights=L.parse_stage_weights("1,1,1")
    )
    assert abs(lp_u.item() - lp.item()) < 1e-6
    assert abs(lv_u.item() - lv.item()) < 1e-6
    assert abs(ln_u.item() - ln.item()) < 1e-6
    assert abs(ht_u.item() - ht.item()) < 1e-6
    print("[PASS] test_t2_backward_compat_and_edge_cases (bit-exact legacy + analytical + all-forced 0-NaN)")


def test_t2_real_gen140_stage_balance():
    """Verify per-stage gradient share shifts from ~7/20/73% to balanced on real board10/data/gen140."""
    if L.N != 10 or not os.path.isdir(GEN140_DIR):
        print(f"[SKIP] gen140 T2 test (N={L.N})")
        return
    recs, kids = L.load_t2([GEN140_DIR])
    # Subsample 2048 records preserving exact stage distribution
    rng = np.random.default_rng(7)
    sel = np.sort(rng.choice(len(recs), size=min(2048, len(recs)), replace=False))
    nk = recs["kids"].astype(np.int64)
    offs = np.cumsum(nk) - nk
    sub_recs = recs[sel]
    sub_kids = np.concatenate([kids[offs[i] : offs[i] + nk[i]] for i in sel])
    ds = L.T2Set(sub_recs, sub_kids, "cpu", all_visit_targets=False, slots=L.LV_SLOTS)
    _, trunk, t2 = _make_small_nets(lview=True, seed=1)
    idx = torch.arange(ds.n, dtype=torch.long)

    def stage_grad_shares(min_sup, per_rec, sw_str):
        ds.min_support = min_sup
        sw = L.parse_stage_weights(sw_str)
        # Compute exact per-stage share of d(l_prior)/d(lg) and d(l_val)/d(vl) L1 mass
        with torch.no_grad():
            h = trunk.forward_trunk(ds.rx(idx))
            logit, vlog, v, _ = t2(h, ds.nx(idx))
        logit = logit.detach().requires_grad_(True)
        vlog = vlog.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)

        class _StubT2(torch.nn.Module):
            def forward(self, h_, nx_):
                return logit, vlog, v, None

        lp, lv, ln, _ = L.losses(trunk, _StubT2(), ds, idx, per_record_norm=per_rec, stage_weights=sw)
        assert torch.isfinite(lp) and torch.isfinite(lv) and torch.isfinite(ln)
        g_lp = torch.autograd.grad(lp, logit, retain_graph=True)[0].abs().sum(dim=1)
        g_lv = torch.autograd.grad(lv, vlog, retain_graph=True)[0].abs().sum(dim=1)
        st = ds.stage_t[idx].long()
        p_sh = [float(g_lp[st == s].sum()) / max(float(g_lp.sum()), 1e-12) for s in range(3)]
        v_sh = [float(g_lv[st == s].sum()) / max(float(g_lv.sum()), 1e-12) for s in range(3)]
        return p_sh, v_sh, (lp.item(), lv.item(), ln.item())

    p_base, v_base, _ = stage_grad_shares(1, False, "")
    p_rec, v_rec, _ = stage_grad_shares(2, True, "")
    p_wgt, v_wgt, _ = stage_grad_shares(2, True, "1.5,1.5,0.5")

    print(
        f"  gen140 T2 prior grad shares F/M/S: "
        f"base={[round(x, 3) for x in p_base]} -> "
        f"rec_norm+sup2={[round(x, 3) for x in p_rec]} -> "
        f"+sw(1.5,1.5,0.5)={[round(x, 3) for x in p_wgt]}"
    )
    print(
        f"  gen140 T2 val   grad shares F/M/S: "
        f"base={[round(x, 3) for x in v_base]} -> "
        f"rec_norm+sup2={[round(x, 3) for x in v_rec]} -> "
        f"+sw(1.5,1.5,0.5)={[round(x, 3) for x in v_wgt]}"
    )
    # Baseline has Spawns monopoly (>60% on both prior and val)
    assert p_base[2] > 0.60 and v_base[2] > 0.60, (p_base, v_base)
    # Per-record norm cuts Spawns share sharply and lifts Fates+Moves
    assert p_rec[2] < p_base[2] - 0.15 and v_rec[2] < v_base[2] - 0.15, (p_rec, v_rec)
    assert p_rec[0] > p_base[0] * 1.8 and v_rec[0] > v_base[0] * 2.5, (p_base, p_rec, v_base, v_rec)
    # Stage weights 1.5,1.5,0.5 crush Spawns monopoly and put Fates+Moves in the clear majority
    # (note: at zero-init uniform prior, Spawns cells have sharper targets -> larger |p-tgt|_1 per cell,
    # so prior grad is ~37/33/30% while val grad matches exact record weights ~43/39/18%).
    assert p_wgt[2] < 0.35 and (p_wgt[0] + p_wgt[1]) > 0.65, p_wgt
    assert v_wgt[2] < 0.25 and (v_wgt[0] + v_wgt[1]) > 0.75, v_wgt

    # Also test a batch composed EXCLUSIVELY of all-forced Fates records from real gen140
    all_forced_ids = []
    for r in range(ds.n):
        if ds.stage[r] != 0:
            continue
        o = int(ds.off[r])
        k = int(ds.nkids[r])
        kc = ds.kcell[o : o + k].numpy()
        kn_ = ds.kn[o : o + k].numpy()
        # Check if every cell has <= 1 visited kid
        by_c = {}
        for c_, n_ in zip(kc, kn_):
            if n_ > 0:
                by_c[int(c_)] = by_c.get(int(c_), 0) + 1
        if all(cnt < 2 for cnt in by_c.values()):
            all_forced_ids.append(r)
        if len(all_forced_ids) >= 32:
            break
    assert len(all_forced_ids) >= 10, f"Expected real all-forced Fates records in gen140, found {len(all_forced_ids)}"
    ds.min_support = 2
    idx_af = torch.tensor(all_forced_ids, dtype=torch.long)
    t2.zero_grad(set_to_none=True)
    lp_af, lv_af, ln_af, ht_af = L.losses(
        trunk, t2, ds, idx_af, per_record_norm=True, stage_weights=L.parse_stage_weights("1.5,1.5,0.5")
    )
    assert lp_af.item() == 0.0 and ht_af.item() == 0.0
    assert torch.isfinite(lv_af) and torch.isfinite(ln_af)
    (lp_af + lv_af + ln_af).backward()
    for name, p in t2.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on real all-forced Fates batch: {name}"
    print(f"[PASS] test_t2_real_gen140_stage_balance ({len(all_forced_ids)} real all-forced Fates recs NaN-safe)")


def test_energy_within_fate_synth_and_real():
    """Verify bit-exact legacy pairwise_ver, analytical within-Fate blending, 0-wf fallback, and real gen140."""
    _, trunk, t2 = _make_small_nets(lview=True, seed=7)

    # Group 0: 2 Fates (Fate A: 2 kids with dq=0.010 in (0.006, 0.015]; Fate B: 2 kids with dq=0.030)
    #   + 1 bad unverified kid (n=1).
    # Group 1: 3 verified kids ALL with DISTINCT Fates (including unsummoned plane 15!) -> 0 valid within-Fate pairs -> fallback to loss_all!
    es = _make_synth_eset([
        [
            {"visits": 20.0, "q": 0.600, "fate_planes": [(13, 1), (14, 2)], "extra_planes": [(17, 10)]},
            {"visits": 10.0, "q": 0.590, "fate_planes": [(13, 1), (14, 2)], "extra_planes": [(17, 11)]},
            {"visits": 8.0,  "q": 0.540, "fate_planes": [(13, 1), (15, 2)], "extra_planes": [(17, 12)]},
            {"visits": 4.0,  "q": 0.510, "fate_planes": [(13, 1), (15, 2)], "extra_planes": [(17, 13)]},
            {"visits": 1.0,  "q": 0.400, "fate_planes": [(13, 1), (13, 2)], "extra_planes": [(17, 14)]},
        ],
        [
            {"visits": 15.0, "q": 0.700, "fate_planes": [(13, 5)], "extra_planes": [(17, 20)]},
            {"visits": 10.0, "q": 0.650, "fate_planes": [(14, 5)], "extra_planes": [(17, 21)]},
            {"visits": 5.0,  "q": 0.600, "fate_planes": [(15, 5)], "extra_planes": [(17, 22)]},
        ],
    ])
    g = torch.tensor([0, 1], dtype=torch.long)

    # 1. Analytical check for both pair_rel=False and pair_rel=True, wf_weight in (0.0, 0.5, 1.0)
    saved_et = dict(L.ENERGY_TARGET)
    try:
        for pair_rel in (False, True):
            for wf_w in (0.0, 0.5, 1.0):
                L.ENERGY_TARGET.update(
                    kind="pairwise_ver",
                    rng=np.random.default_rng(123),
                    strat_top=32,
                    pair_rel=pair_rel,
                    l2=0.0,
                    within_fate_weight=wf_w,
                    within_fate_dq=0.006,
                )
                t2.zero_grad(set_to_none=True)
                ce, hf = L.energy_loss(trunk, t2, es, g, grad_trunk=False, detach_body=True)
                assert hf.item() == 0.0 and torch.isfinite(ce)
                ce.backward()
                for name, p in t2.ehead.named_parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all(), name
                # Body must have zero grad when detach_body=True
                for p in t2.inp.parameters():
                    assert p.grad is None

                # Compute exact reference on the same batched forward pass (bit-exact when wf_w == 0.0)
                with torch.no_grad():
                    h = trunk.forward_trunk(es.x_cpu(es.root_cpu[g]))
                    grp_b = torch.repeat_interleave(torch.arange(2, dtype=torch.long), es.nkids_cpu[g])
                    rows_b = torch.cat([es.child_cpu[int(es.off_cpu[gi]) : int(es.off_cpu[gi] + es.nkids_cpu[gi])] for gi in [0, 1]])
                    planes_b, scal_b = es.planes_scal_cpu(rows_b)
                    e_b = t2.forward_energy(h, grp_b, planes_b, scal_b).float()
                    q_b = es.q[rows_b].float()
                    v_b = es.visits[rows_b].float()
                    tau2_b = 0.032 / (v_b - 1.0).clamp(min=1.0).pow(0.53)
                    ref_tot = e_b.new_tensor(0.0)
                    lo_b = 0
                    for gi in [0, 1]:
                        nk = int(es.nkids_cpu[gi])
                        hi_b = lo_b + nk
                        eg, qg, vg, tg = e_b[lo_b:hi_b], q_b[lo_b:hi_b], v_b[lo_b:hi_b], tau2_b[lo_b:hi_b]
                        pg = planes_b[lo_b:hi_b]
                        lo_b = hi_b
                        nv = int((vg >= 2.0).sum())
                        qv, ev = qg[:nv], eg[:nv]
                        dq = qv[:, None] - qv[None, :]
                        de = ev[:, None] - ev[None, :]
                        if pair_rel:
                            rd = torch.sqrt(tg[:nv, None] + tg[None, :nv] + 0.0016)
                            w_all = torch.where(dq > 0.015, dq / rd, 0.0)
                        else:
                            w_all = torch.where(dq > 0.015, dq, 0.0)
                        l_all = (w_all * F.softplus(-de)).sum() / w_all.sum().clamp(min=1e-6)
                        if wf_w > 0.0:
                            fk = L._lview_fates_key(pg[:nv])
                            sf = (fk[:, None, :] == fk[None, :, :]).all(dim=-1)
                            if pair_rel:
                                w_wf = torch.where(sf & (dq > 0.006), dq / rd, 0.0)
                            else:
                                w_wf = torch.where(sf & (dq > 0.006), dq, 0.0)
                            if float(w_wf.sum()) > 0.0:
                                l_wf = (w_wf * F.softplus(-de)).sum() / w_wf.sum()
                                l_vv = (1.0 - wf_w) * l_all + wf_w * l_wf
                            else:
                                # Group 1 MUST hit this fallback (0 valid within-Fate pairs)
                                assert gi == 1
                                l_vv = l_all
                        else:
                            l_vv = l_all
                        if nv < nk:
                            dq2 = qv[:, None] - qg[nv:][None, :]
                            de2 = ev[:, None] - eg[nv:][None, :]
                            if pair_rel:
                                w2 = torch.where(dq2 > 0.04, dq2 / torch.sqrt(tg[:nv, None] + tg[None, nv:] + 0.0016), 0.0)
                            else:
                                w2 = torch.where(dq2 > 0.04, dq2, 0.0)
                            w2s = w2.sum()
                            l_vu = (w2 * F.softplus(-de2)).sum() / w2s.clamp(min=1e-6)
                            lg_k = torch.where(w2s > 0, 0.7 * l_vv + 0.3 * l_vu, l_vv)
                        else:
                            lg_k = l_vv
                        ref_tot = ref_tot + lg_k
                    ref_ce = (ref_tot / 2).item()
                tol = 0.0 if wf_w == 0.0 else 1e-6
                assert abs(ce.item() - ref_ce) <= tol, (pair_rel, wf_w, ce.item(), ref_ce)

        # Verify Group 1 alone gives EXACT same loss for wf_w=0.0, 0.5, 1.0 (pure fallback)
        g1 = torch.tensor([1], dtype=torch.long)
        vals = []
        for wf_w in (0.0, 0.5, 1.0):
            L.ENERGY_TARGET.update(kind="pairwise_ver", pair_rel=True, within_fate_weight=wf_w, within_fate_dq=0.006)
            ce1, _ = L.energy_loss(trunk, t2, es, g1, grad_trunk=False, detach_body=True)
            vals.append(ce1.item())
        assert vals[0] == vals[1] == vals[2], f"0-wf fallback mismatch: {vals}"
        print("[PASS] test_energy_within_fate_synth (bit-exact legacy + analytical blend + 0-wf fallback)")

        # 2. Real board10/data/gen140/t1e test (batch=128, strat_top=32, pair_rel=True, wf=0.5, dq=0.006)
        if L.N != 10 or not os.path.isdir(GEN140_DIR):
            print(f"[SKIP] gen140 t1e test (N={L.N})")
            return
        es_real, _, _ = L.ESet.from_dirs([GEN140_DIR], "cpu", min_visits=600)
        g_real = torch.arange(min(128, es_real.n), dtype=torch.long)
        L.ENERGY_TARGET.update(
            kind="pairwise_ver",
            rng=np.random.default_rng(77),
            strat_top=32,
            pair_rel=True,
            l2=0.0,
            within_fate_weight=0.0,
            within_fate_dq=0.006,
        )
        t2.zero_grad(set_to_none=True)
        ce_base, _ = L.energy_loss(trunk, t2, es_real, g_real, grad_trunk=False, max_kids=1024, detach_body=True)
        ce_base.backward()
        gnorm_base = sum(float(p.grad.pow(2).sum()) for p in t2.ehead.parameters() if p.grad is not None) ** 0.5

        L.ENERGY_TARGET.update(
            kind="pairwise_ver",
            rng=np.random.default_rng(77),
            strat_top=32,
            pair_rel=True,
            l2=0.0,
            within_fate_weight=0.5,
            within_fate_dq=0.006,
        )
        t2.zero_grad(set_to_none=True)
        ce_wf, _ = L.energy_loss(trunk, t2, es_real, g_real, grad_trunk=False, max_kids=1024, detach_body=True)
        ce_wf.backward()
        gnorm_wf = sum(float(p.grad.pow(2).sum()) for p in t2.ehead.parameters() if p.grad is not None) ** 0.5
        assert torch.isfinite(ce_base) and torch.isfinite(ce_wf)
        assert gnorm_base > 0.0 and gnorm_wf > 0.0 and np.isfinite(gnorm_wf)
        assert abs(ce_base.item() - ce_wf.item()) > 1e-5, "within_fate_weight=0.5 should change loss on gen140"

        # Measure within-Fate normalized pair weight fraction across those 128 real groups
        rng = np.random.default_rng(77)
        L.ENERGY_TARGET["strat_top"] = 32
        g_kept, counts, nvers, rows_parts = L._energy_subset_batch(es_real, g_real, "pairwise_ver", rng)
        wf_fracs_base, wf_fracs_new = [], []
        for cnt_k, nv_k, r_np in zip(counts, nvers, rows_parts):
            r_ver = torch.from_numpy(r_np[:nv_k].astype(np.int64))
            pl, _ = es_real.planes_scal_cpu(r_ver)
            fk = L._lview_fates_key(pl)
            sf = (fk[:, None, :] == fk[None, :, :]).all(dim=-1)
            qv = es_real.q[r_ver].float()
            vv = es_real.visits[r_ver].float()
            dq = qv[:, None] - qv[None, :]
            tau2 = 0.032 / (vv - 1.0).clamp(min=1.0).pow(0.53)
            rd = torch.sqrt(tau2[:, None] + tau2[None, :] + 0.0016)
            w_all = torch.where(dq > 0.015, dq / rd, 0.0)
            w_wf = torch.where(sf & (dq > 0.006), dq / rd, 0.0)
            fb = float(w_all[sf].sum() / w_all.sum().clamp(min=1e-9))
            wf_fracs_base.append(fb)
            wf_fracs_new.append(0.5 * fb + 0.5 if float(w_wf.sum()) > 0 else fb)
        m_base, m_new = float(np.mean(wf_fracs_base)), float(np.mean(wf_fracs_new))
        print(
            f"  gen140 t1e (batch=128, kept={len(g_kept)}): ce_base={ce_base.item():.4f} (gnorm={gnorm_base:.4f}), "
            f"ce_wf={ce_wf.item():.4f} (gnorm={gnorm_wf:.4f}), "
            f"within-Fate pair weight share: {m_base:.3f} -> {m_new:.3f}"
        )
        assert m_new > m_base + 0.25, (m_base, m_new)
        print("[PASS] test_energy_within_fate_real_gen140")
    finally:
        L.ENERGY_TARGET.clear()
        L.ENERGY_TARGET.update(saved_et)


def _write_chunk(path, magic, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        hdr = magic + np.array([1, len(arr), arr.dtype.itemsize], dtype="<u4").tobytes()
        f.write(hdr)
        f.write(arr.tobytes())


def test_cli_end_to_end_cpu():
    """End-to-end CPU subprocess smoke test of minions_lattice_learner.py with new flags OFF and ON."""
    py = sys.executable
    learner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minions_lattice_learner.py")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MINIONS_N"] = str(L.N)

    with tempfile.TemporaryDirectory() as td:
        ddir = os.path.join(td, "gen0")
        # Write tiny valid t1, t2 (incl. all-forced Fates), and t1e chunks
        from minions_steps_learner import REC_DTYPE
        r1 = np.zeros(40, dtype=REC_DTYPE)
        r1["n_active"] = 2
        r1["stage"] = 0
        r1["visits"] = 800
        r1["target"] = np.linspace(0.3, 0.7, 40, dtype=np.float32)
        r1["active"][:, 0] = 0
        r1["active"][:, 1] = 6 * L.CELLS + 5
        _write_chunk(os.path.join(ddir, "t1", "chunk_0000.bin"), b"MSTP", r1)

        recs = np.zeros(45, dtype=L.T2_DTYPE)
        kids_l = []
        for i in range(45):
            st = i % 3
            recs["stage"][i] = st
            recs["sink"][i] = 1
            recs["n"][i] = 32.0
            recs["q"][i] = 0.4 + 0.005 * i
            recs["rn"][i] = 1
            recs["nn"][i] = 1
            if st == 0 and i % 6 == 0:
                # All-forced Fates record
                ks = [(1, 0, 16.0, 0.5)]
            elif st == 0:
                ks = [(1, 0, 10.0, 0.55), (1, 1, 6.0, 0.45)]
            elif st == 1:
                ks = [(2, 3, 10.0, 0.52), (2, 4, 6.0, 0.48), (3, 3, 8.0, 0.51), (3, 4, 8.0, 0.49)]
            else:
                ks = [(10 + c, 40 + s, float(8 - 2 * s), 0.55 - 0.02 * s) for c in range(3) for s in range(3)]
            recs["kids"][i] = len(ks)
            for cell, slot, kn, kq in ks:
                k = np.zeros(1, dtype=L.KID_DTYPE)
                k["cell"][0], k["slot"][0], k["n"][0], k["q"][0] = cell, slot, kn, kq
                kids_l.append(k)
        kids = np.concatenate(kids_l)
        _write_chunk(os.path.join(ddir, "t2", "chunk_0000.bin"), b"MLT2", recs)
        _write_chunk(os.path.join(ddir, "t2", "chunk_0000.kids"), b"MLTK", kids)

        e_rows = []
        for gi in range(25):
            r0 = np.zeros(1, dtype=L.E_DTYPE)
            r0["kind"][0] = 0
            r0["n_active"][0] = 1
            r0["visits"][0] = 800.0
            r0["q"][0] = 0.5
            r0["sv"][0] = np.nan
            r0["prior"][0] = 1.0
            e_rows.append(r0)
            for ci, (vis, qv, fpl) in enumerate([
                (30.0, 0.62, [(13, 1), (14, 2)]),
                (20.0, 0.60, [(13, 1), (14, 2)]),
                (10.0, 0.55, [(13, 1), (15, 2)]),
                (5.0,  0.52, [(13, 1), (15, 2)]),
                (1.0,  0.40, [(13, 1), (13, 2)]),
            ]):
                rc = np.zeros(1, dtype=L.E_DTYPE)
                rc["kind"][0] = 1
                rc["visits"][0] = vis
                rc["q"][0] = qv
                rc["sv"][0] = 0.5
                rc["prior"][0] = 0.2
                rc["n_active"][0] = len(fpl) + 1
                for j, (pl, cell) in enumerate(fpl):
                    rc["active"][0, j] = pl * L.CELLS + cell
                rc["active"][0, len(fpl)] = 17 * L.CELLS + ci
                e_rows.append(rc)
        _write_chunk(os.path.join(ddir, "t1e", "chunk_0000.bin"), b"MLTE", np.concatenate(e_rows))

        # Run A: ALL new flags OFF (verify backward-compatible meta.json & holdout schema, kid_adv OFF)
        out_off = os.path.join(td, "out_off")
        cmd_off = [
            py, learner, "--data", ddir, "--out", out_off,
            "--t1-arch", "pos:16x1", "--arch", "16x1", "--lview", "--lview-v2", "--t1-node",
            "--energy-arch", "conv3x3_pool", "--energy-target", "pairwise_ver", "--energy-detach",
            "--energy-batch", "8", "--batch", "16", "--t1-batch", "16", "--epochs", "0.5",
            "--bn-recal", "0", "--energy-bn-recal", "0", "--freeze-bn", "--amp", "off",
            "--holdout-every", "5", "--seed", "0",
        ]
        res_off = subprocess.run(cmd_off, env=env, capture_output=True, text=True)
        if res_off.returncode != 0:
            raise RuntimeError(f"cmd_off failed ({res_off.returncode}):\nSTDOUT:\n{res_off.stdout}\nSTDERR:\n{res_off.stderr}")
        meta_off = json.load(open(os.path.join(out_off, "meta.json")))
        assert "kid_adv" not in meta_off
        assert "t2_per_record_norm" not in meta_off
        assert "t2_stage_weights" not in meta_off
        assert "energy_within_fate_weight" not in meta_off
        assert "e_wf_loss" not in meta_off["holdout"]
        assert "prior_excess_f" not in meta_off["holdout"]
        base_ho_keys = set(meta_off["holdout"].keys())

        # Run B: ALL new flags ON
        out_on = os.path.join(td, "out_on")
        cmd_on = [out_on if x == out_off else x for x in cmd_off] + [
            "--t2-per-record-norm", "--min-cell-support", "2", "--t2-stage-weights", "1.5,1.5,0.5",
            "--energy-strat-top", "32", "--energy-pair-rel",
            "--energy-within-fate-weight", "0.5", "--energy-within-fate-dq", "0.006",
        ]
        res_on = subprocess.run(cmd_on, env=env, capture_output=True, text=True)
        if res_on.returncode != 0:
            raise RuntimeError(f"cmd_on failed ({res_on.returncode}):\nSTDOUT:\n{res_on.stdout}\nSTDERR:\n{res_on.stderr}")
        meta_on = json.load(open(os.path.join(out_on, "meta.json")))
        assert "kid_adv" not in meta_on, "kid_adv must NEVER be silently flipped on!"
        assert meta_on["t2_per_record_norm"] is True
        assert meta_on["t2_stage_weights"] == [1.5, 1.5, 0.5]
        assert meta_on["energy_within_fate_weight"] == 0.5
        assert meta_on["energy_within_fate_dq"] == 0.006
        # All existing holdout keys preserved!
        assert base_ho_keys.issubset(set(meta_on["holdout"].keys())), (
            base_ho_keys - set(meta_on["holdout"].keys())
        )
        # Concise additive breakdown keys present and finite
        for k in ("prior_excess_f", "prior_excess_m", "prior_excess_s",
                  "value_mse_f", "value_mse_m", "value_mse_s", "e_wf_loss", "e_wf_acc"):
            assert k in meta_on["holdout"], f"Missing additive holdout key: {k}"
            assert np.isfinite(meta_on["holdout"][k]), (k, meta_on["holdout"][k])
        assert 0.0 <= meta_on["holdout"]["e_wf_acc"] <= 1.0
        print("[PASS] test_cli_end_to_end_cpu (schema preserved + opt-in meta/holdout breakdown verified)")


if __name__ == "__main__":
    assert not torch.cuda.is_available(), "STRICT RULE VIOLATION: CUDA must be disabled!"
    test_lview_rs_plane_constants()
    test_parse_stage_weights()
    test_t2_backward_compat_and_edge_cases()
    test_t2_real_gen140_stage_balance()
    test_energy_within_fate_synth_and_real()
    test_cli_end_to_end_cpu()
    print("\nALL PHASE 2 PYTHON LEARNER CPU TESTS PASSED!")
