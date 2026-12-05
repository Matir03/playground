"""CPU-only verification tests for Step 1 (Randomized Maps) in minions_lattice_learner.py.

Verifies:
  1. `board_state_holdout_mask` produces distinct CRC32 hashes for positions identical
     except for Plane 12 (graveyard cells), while remaining invariant to active-slot
     permutation, inactive-slot garbage, and -0.0/+0.0 scalar sign.
  2. Sparse tensor loading across all three binary formats (`MSTP` / `SparseSet`,
     `MLT2` / `T2Set`, and `MLTE` / `ESet` both in-memory and memmapped `from_dirs`)
     preserves arbitrary Plane 12 graveyard placements with zero hardcoded default
     graveyard assumptions.
  3. `turn_records`, `PosNet`, and `T2Net` (including `conv3x3_pool` `forward_energy`)
     handle arbitrary Plane 12 graveyard layouts on CPU cleanly and respond to graveyard
     placement changes.

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES="" before importing torch).
"""

import os
import struct
import sys
import tempfile
import unittest
import zlib

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minions_lattice_learner as L
from minions_steps_learner import (
    CELLS,
    MAX_ACTIVE,
    N,
    N_SCALARS,
    REC_BYTES,
    REC_DTYPE,
    SPARSE_DIM,
    SPARSE_PLANES,
    SparseSet,
    load_chunks,
)

P_GRAVE = 12  # steps.rs / lview.rs: plane 12 is always graveyards (P_GRAVE / LV_GRAVE)
P_WATER = 25  # steps.rs / lview.rs: plane 25 is water (P_WATER / LV_WATER)


def _canonical_crc32(active_row, n_active, scalars_row):
    """Mirror the exact canonical CRC32 computed inside board_state_holdout_mask."""
    n_max = len(active_row)
    a = np.full(n_max, 0xFFFF, dtype="<u2")
    if n_active > 0:
        a[:n_active] = np.asarray(active_row[:n_active], dtype="<u2")
    a.sort()
    s = np.asarray(scalars_row, dtype="<f4").copy()
    s[s == 0.0] = np.float32(0.0)
    return zlib.crc32(s.tobytes(), zlib.crc32(a.tobytes()))


def _pack_active(indices):
    """Pack a list of sparse feature indices into (active[MAX_ACTIVE] u16, n_active u8)."""
    arr = np.zeros(MAX_ACTIVE, dtype="<u2")
    n = len(indices)
    assert n <= MAX_ACTIVE
    if n > 0:
        arr[:n] = np.asarray(indices, dtype="<u2")
    return arr, n


def _make_position_indices(unit_indices, graveyard_cells, extra_indices=(), water_cells=()):
    """Combine unit features, Plane-12 graveyard cells, optional Plane-25 water cells, and optional decision features."""
    gy_idx = [P_GRAVE * CELLS + int(c) for c in graveyard_cells]
    wa_idx = [P_WATER * CELLS + int(c) for c in water_cells]
    return list(unit_indices) + gy_idx + wa_idx + list(extra_indices)


def _write_chunk(path, magic, version, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = magic + struct.pack("<III", version, len(recs), recs.dtype.itemsize)
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(recs).tobytes())


class TestRandomMapsLearner(unittest.TestCase):
    def setUp(self):
        self.assertIn(N, (7, 10))
        self.assertEqual(CELLS, N * N)
        self.assertEqual(SPARSE_PLANES, 26)
        self.assertEqual(L.POS_BOARD_PLANES, 13)
        self.assertEqual(L.POS_PLANES, 14)
        self.assertEqual(L.LV_WATER, 25)
        self.assertEqual(MAX_ACTIVE, 96 if N == 7 else 192)
        self.dev = torch.device("cpu")
        self.n_gy = 6 if N == 7 else 10
        self.unit_idx = [0 * CELLS + 8, 6 * CELLS + (CELLS - 9), 1 * CELLS + 7, 7 * CELLS + (CELLS - 8)]

    def test_holdout_mask_distinguishes_plane12_graveyards(self):
        """Identical positions differing only in Plane 12 must hash distinctly in board_state_holdout_mask."""
        unit_idx = self.unit_idx
        scal = np.linspace(-0.5, 0.5, N_SCALARS, dtype=np.float32)

        # Two layouts identical except for Plane 12 graveyards (even a single moved graveyard).
        if N == 10:
            gy_default = [4, 15, 29, 41, 44, 55, 58, 70, 84, 95]
            gy_shifted = [4, 15, 29, 41, 44, 55, 58, 70, 84, 96]
            gy_corners = [0, 9, 13, 36, 46, 53, 63, 86, 90, 99]
        else:
            gy_default = [3, 18, 22, 26, 30, 45]
            gy_shifted = [3, 18, 22, 26, 30, 46]
            gy_corners = [0, 6, 15, 33, 42, 48]

        a1, n1 = _pack_active(_make_position_indices(unit_idx, gy_default))
        a2, n2 = _pack_active(_make_position_indices(unit_idx, gy_shifted))
        a3, n3 = _pack_active(_make_position_indices(unit_idx, gy_corners))

        h1 = _canonical_crc32(a1, n1, scal)
        h2 = _canonical_crc32(a2, n2, scal)
        h3 = _canonical_crc32(a3, n3, scal)
        self.assertNotEqual(h1, h2, "Single Plane-12 graveyard shift must produce distinct CRC32")
        self.assertNotEqual(h1, h3, "Distinct Plane-12 graveyard layout must produce distinct CRC32")
        self.assertNotEqual(h2, h3)

        # Find a small modulus where h1 % m == 0 and h2 % m != 0 (guaranteed since h1 != h2),
        # and verify board_state_holdout_mask splits them accordingly.
        found_split_mod = None
        for mod in range(2, 500):
            if (h1 % mod == 0) != (h2 % mod == 0):
                found_split_mod = mod
                break
        if found_split_mod is None:
            found_split_mod = max(h1, h2)
        self.assertIsNotNone(found_split_mod)

        active = np.stack([a1, a2], axis=0)
        n_active = np.array([n1, n2], dtype=np.uint8)
        scalars = np.stack([scal, scal], axis=0)
        mask = L.board_state_holdout_mask(active, n_active, scalars, holdout_every=found_split_mod)
        self.assertEqual(bool(mask[0]), h1 % found_split_mod == 0)
        self.assertEqual(bool(mask[1]), h2 % found_split_mod == 0)
        self.assertNotEqual(bool(mask[0]), bool(mask[1]))

        # Permutation of active[:n_active], garbage in active[n_active:], and -0.0 scalars
        # must preserve exact hash equality for the same map+position.
        rng = np.random.default_rng(12345)
        idx1 = _make_position_indices(unit_idx, gy_default)
        perm_idx1 = list(idx1)
        rng.shuffle(perm_idx1)
        a1_perm, n1_perm = _pack_active(perm_idx1)
        a1_perm[n1_perm:] = rng.integers(0, SPARSE_DIM, size=MAX_ACTIVE - n1_perm, dtype=np.uint16)
        scal_neg0 = scal.copy()
        scal_neg0[0] = np.float32(-0.0)
        scal_pos0 = scal.copy()
        scal_pos0[0] = np.float32(0.0)
        for mod in (2, 3, 5, 17, 20):
            m_eq = L.board_state_holdout_mask(
                np.stack([a1, a1_perm], axis=0),
                np.array([n1, n1_perm], dtype=np.uint8),
                np.stack([scal_pos0, scal_neg0], axis=0),
                holdout_every=mod,
            )
            self.assertEqual(bool(m_eq[0]), bool(m_eq[1]))

        # Across 200 distinct random graveyard layouts on identical units+scalars,
        # verify 0 CRC32 collisions and non-trivial holdout split at holdout_every=20.
        n_maps = 200
        seen_maps = set()
        act_batch = np.zeros((n_maps, MAX_ACTIVE), dtype="<u2")
        na_batch = np.zeros(n_maps, dtype=np.uint8)
        scal_batch = np.repeat(scal[None, :], n_maps, axis=0)
        hashes = set()
        k = 0
        while k < n_maps:
            gy = tuple(sorted(int(c) for c in rng.choice(CELLS, size=self.n_gy, replace=False)))
            if gy in seen_maps:
                continue
            seen_maps.add(gy)
            a_k, n_k = _pack_active(_make_position_indices(unit_idx, gy))
            act_batch[k] = a_k
            na_batch[k] = n_k
            hashes.add(_canonical_crc32(a_k, n_k, scal))
            k += 1
        self.assertEqual(len(hashes), n_maps, "Expected 0 CRC32 collisions across 200 distinct random maps")
        mask_20 = L.board_state_holdout_mask(act_batch, na_batch, scal_batch, holdout_every=20)
        n_hold = int(mask_20.sum())
        self.assertGreater(n_hold, 0, "Expected some random maps in holdout")
        self.assertLess(n_hold, n_maps, "Expected some random maps in train")

    def test_mstp_sparse_loading_and_posnet_arbitrary_graveyards(self):
        """MSTP loading, SparseSet, turn_records, and PosNet handle arbitrary Plane-12 graveyards."""
        unit_idx = self.unit_idx[:2]
        layouts = [
            [],  # edge: 0 graveyards
            [0, CELLS - 1],  # edge: corner cells 0 and CELLS-1
            [1, 5, 11, 17, 23, CELLS - 2] if N == 7 else [1, 14, 27, 33, 48, 51, 66, 72, 85, 98],
            [2, 9, 14, 20, 29, 34, 41, CELLS - 3] if N == 7 else [2, 11, 20, 35, 42, 57, 64, 79, 88, 97, 3, 96],
        ]
        recs = np.zeros(len(layouts), dtype=REC_DTYPE)
        for i, gy in enumerate(layouts):
            act, na = _pack_active(_make_position_indices(unit_idx, gy))
            recs[i]["n_active"] = na
            recs[i]["stage"] = 0
            recs[i]["visits"] = 100
            recs[i]["target"] = 0.5
            recs[i]["prior"] = 0.5
            recs[i]["turn"] = i
            recs[i]["outcome"] = 0
            recs[i]["active"] = act
            recs[i]["scalars"] = np.full(N_SCALARS, 0.1 * (i + 1), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            t1_dir = os.path.join(tmp, "t1")
            _write_chunk(os.path.join(t1_dir, "chunk_0000.bin"), b"MSTP", 1, recs)
            loaded, held, n_files = load_chunks([t1_dir])
            self.assertEqual(n_files, 1)
            self.assertEqual(len(held), 0)
            self.assertEqual(len(loaded), len(layouts))

            # Plane 12 (< POS_PLANES=13) must never be filtered out as a mid-turn decision plane.
            self.assertTrue(bool(L.turn_records(loaded).all()))

            ss = SparseSet(loaded, self.dev)
            x = ss.dense(torch.arange(len(layouts)))
            planes = x[:, :SPARSE_DIM].reshape(len(layouts), SPARSE_PLANES, CELLS)
            for i, gy in enumerate(layouts):
                expected = np.zeros(CELLS, dtype=np.float32)
                for c in gy:
                    expected[c] = 1.0
                np.testing.assert_array_equal(planes[i, P_GRAVE].numpy(), expected)
                # Adjacent planes 11 and 13 must stay zero.
                np.testing.assert_array_equal(planes[i, 11].numpy(), np.zeros(CELLS, dtype=np.float32))
                np.testing.assert_array_equal(planes[i, 13].numpy(), np.zeros(CELLS, dtype=np.float32))

            # PosNet.inputs (both hex_planes=False and hex_planes=True) must preserve Plane 12 exactly.
            torch.manual_seed(0)
            for hp in (False, True):
                net = L.PosNet(ch=16, blocks=1, hex_planes=hp).eval()
                inp = net.inputs(x)
                for i, gy in enumerate(layouts):
                    expected = np.zeros((N, N), dtype=np.float32)
                    for c in gy:
                        expected[c // N, c % N] = 1.0
                    np.testing.assert_array_equal(inp[i, P_GRAVE].numpy(), expected)

                # Two records with identical units & scalars but different Plane 12 produce distinct outputs.
                x_pair = x[2:4].clone()
                x_pair[1, SPARSE_DIM:] = x_pair[0, SPARSE_DIM:]
                with torch.no_grad():
                    v_pair = net(x_pair)
                self.assertEqual(tuple(v_pair.shape), (2,))
                self.assertTrue(torch.isfinite(v_pair).all())
                self.assertNotEqual(float(v_pair[0]), float(v_pair[1]))

    def test_mlt2_sparse_loading_and_t2net_arbitrary_graveyards(self):
        """MLT2/MLTK loading, T2Set, and T2Net handle arbitrary Plane-12 graveyards."""
        unit_idx = self.unit_idx[:2]
        if N == 10:
            gy_a = [0, 7, 19, 31, 45, 54, 68, 80, 92, 99]
            gy_b = [3, 12, 26, 38, 49, 50, 61, 73, 87, 96]
        else:
            gy_a = [0, 5, 19, 29, 43, 48]
            gy_b = [2, 11, 21, 27, 37, 46]
        target_cell = CELLS - 9

        recs = np.zeros(2, dtype=L.T2_DTYPE)
        kids = np.zeros(4, dtype=L.KID_DTYPE)
        for i, gy in enumerate((gy_a, gy_b)):
            ract, rn = _pack_active(_make_position_indices(unit_idx, gy))
            # Node adds one decision feature on plane 13 (LV_FATE) alongside the same Plane 12 graveyards.
            nact, nn_ = _pack_active(_make_position_indices(unit_idx, gy, extra_indices=[13 * CELLS + target_cell]))
            recs[i]["rn"] = rn
            recs[i]["nn"] = nn_
            recs[i]["stage"] = 0
            recs[i]["sink"] = 1
            recs[i]["kids"] = 2
            recs[i]["turn"] = 4
            recs[i]["n"] = 16.0
            recs[i]["q"] = 0.5
            recs[i]["ract"] = ract
            recs[i]["rscal"] = np.zeros(N_SCALARS, dtype=np.float32)
            recs[i]["nact"] = nact
            recs[i]["nscal"] = np.zeros(N_SCALARS, dtype=np.float32)
            for k in range(2):
                kids[2 * i + k]["cell"] = target_cell
                kids[2 * i + k]["slot"] = k
                kids[2 * i + k]["n"] = 8.0
                kids[2 * i + k]["q"] = 0.5

        with tempfile.TemporaryDirectory() as tmp:
            t2_dir = os.path.join(tmp, "t2")
            _write_chunk(os.path.join(t2_dir, "chunk_0000.bin"), b"MLT2", 1, recs)
            _write_chunk(os.path.join(t2_dir, "chunk_0000.kids"), b"MLTK", 1, kids)

            loaded_r, loaded_k = L.load_t2([tmp])
            self.assertEqual(len(loaded_r), 2)
            self.assertEqual(len(loaded_k), 4)

            t2s = L.T2Set(loaded_r, loaded_k, self.dev, slots=L.LV_SLOTS)
            idx = torch.tensor([0, 1])
            rx = t2s.rx(idx)
            nx = t2s.nx(idx)
            r_planes = rx[:, :SPARSE_DIM].reshape(2, SPARSE_PLANES, CELLS)
            n_planes = nx[:, :SPARSE_DIM].reshape(2, SPARSE_PLANES, CELLS)
            for i, gy in enumerate((gy_a, gy_b)):
                expected = np.zeros(CELLS, dtype=np.float32)
                for c in gy:
                    expected[c] = 1.0
                np.testing.assert_array_equal(r_planes[i, P_GRAVE].numpy(), expected)
                np.testing.assert_array_equal(n_planes[i, P_GRAVE].numpy(), expected)

            torch.manual_seed(1)
            trunk = L.Trunk(L.PosNet(ch=16, blocks=1)).eval()
            t2 = L.T2Net(c_trunk=16, ch=16, blocks=1, lview=True, energy_arch="conv3x3_pool").eval()
            with torch.no_grad():
                h, _ = trunk(rx)
                logits, qv, v2, extra = t2(h, nx)
            self.assertEqual(tuple(extra.shape), (2, 2))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue(torch.isfinite(qv).all())
            self.assertTrue(torch.isfinite(v2).all())
            self.assertTrue(torch.isfinite(extra).all())
            self.assertNotEqual(float(v2[0]), float(v2[1]))
            self.assertNotEqual(float(extra[0, 1]), float(extra[1, 1]))

    def test_mlte_sparse_loading_in_memory_and_memmap_arbitrary_graveyards(self):
        """MLTE loading via both load_energy/ESet and memmapped ESet.from_dirs preserves Plane 12."""
        unit_idx = self.unit_idx[:2]
        if N == 10:
            gy_groups = [
                [0, 8, 17, 25, 43, 56, 74, 82, 91, 99],
                [5, 16, 24, 39, 47, 52, 60, 75, 83, 94],
            ]
        else:
            gy_groups = [
                [0, 4, 16, 32, 44, 48],
                [1, 12, 20, 28, 36, 47],
            ]
        # 2 groups, each with 1 root (kind=0) + 2 children (kind=1) = 6 rows.
        recs = np.zeros(6, dtype=L.E_DTYPE)
        row = 0
        for g_idx, gy in enumerate(gy_groups):
            r_act, r_n = _pack_active(_make_position_indices(unit_idx, gy))
            recs[row]["kind"] = 0
            recs[row]["n_active"] = r_n
            recs[row]["visits"] = 20.0
            recs[row]["q"] = 0.5
            recs[row]["sv"] = np.nan
            recs[row]["prior"] = 1.0
            recs[row]["active"] = r_act
            recs[row]["scalars"] = np.zeros(N_SCALARS, dtype=np.float32)
            row += 1
            for k in range(2):
                c_act, c_n = _pack_active(_make_position_indices(unit_idx, gy, extra_indices=[13 * CELLS + (20 + k)]))
                recs[row]["kind"] = 1
                recs[row]["n_active"] = c_n
                recs[row]["visits"] = 10.0
                recs[row]["q"] = 0.45 + 0.1 * k
                recs[row]["sv"] = 0.45 + 0.1 * k
                recs[row]["prior"] = 0.5
                recs[row]["active"] = c_act
                recs[row]["scalars"] = np.zeros(N_SCALARS, dtype=np.float32)
                row += 1

        with tempfile.TemporaryDirectory() as tmp:
            t1e_dir = os.path.join(tmp, "t1e")
            _write_chunk(os.path.join(t1e_dir, "chunk_0000.bin"), b"MLTE", 2, recs)

            # Path A: in-memory ESet
            raw = L.load_energy([tmp])
            es_mem = L.ESet(raw, self.dev)
            # Path B: zero-copy memmapped ESet.from_dirs
            es_mm, group_dirs, keep_g = L.ESet.from_dirs([tmp], self.dev, min_visits=0)
            self.assertEqual(len(group_dirs), 1)
            self.assertEqual(group_dirs[0][1], 2)
            self.assertTrue(bool(keep_g.all()))

            all_rows = torch.arange(6, dtype=torch.long)
            for label, es in (("in_memory", es_mem), ("memmap", es_mm)):
                planes, scal = es.planes_scal_cpu(all_rows)
                x = es.x_cpu(all_rows)
                self.assertEqual(tuple(planes.shape), (6, SPARSE_PLANES, N, N))
                self.assertEqual(tuple(x.shape), (6, SPARSE_DIM + N_SCALARS))
                for g_idx, gy in enumerate(gy_groups):
                    expected = np.zeros((N, N), dtype=np.float32)
                    for c in gy:
                        expected[c // N, c % N] = 1.0
                    for off in range(3):
                        r_i = 3 * g_idx + off
                        np.testing.assert_array_equal(
                            planes[r_i, P_GRAVE].numpy(),
                            expected,
                            err_msg=f"{label} row {r_i} Plane 12 mismatch",
                        )

                # Root board-state extraction for --hash-holdout distinguishes the two maps.
                r_act, r_cnt, r_scal = es.root_board_state_cpu()
                h0 = _canonical_crc32(r_act[0], int(r_cnt[0]), r_scal[0])
                h1 = _canonical_crc32(r_act[1], int(r_cnt[1]), r_scal[1])
                self.assertNotEqual(h0, h1, f"{label}: root_board_state_cpu must preserve Plane 12")

            # forward_energy on CPU with conv3x3_pool responds cleanly to Plane-12 differences.
            torch.manual_seed(2)
            trunk = L.Trunk(L.PosNet(ch=16, blocks=1)).eval()
            t2 = L.T2Net(c_trunk=16, ch=16, blocks=1, lview=True, energy_arch="conv3x3_pool").eval()
            with torch.no_grad():
                h_roots, _ = trunk(es_mm.x_cpu(es_mm.root_cpu))
                c_planes, c_scal = es_mm.planes_scal_cpu(es_mm.child_cpu)
                e_out = t2.forward_energy(h_roots, es_mm.cgroup, c_planes, c_scal)
            self.assertEqual(tuple(e_out.shape), (4,))
            self.assertTrue(torch.isfinite(e_out).all())
            self.assertNotEqual(float(e_out[0]), float(e_out[2]))

    def test_plane25_water_holdout_turn_records_and_models(self):
        """Plane 25 (LV_WATER) hashes distinctly, survives turn_records, and reaches PosNet/T2Net/forward_energy."""
        unit_idx = self.unit_idx[:2]
        if N == 10:
            gy = [4, 15, 29, 41, 44, 55, 58, 70, 84, 95]
            water_a = [22, 23, 32, 67, 76, 77]
            water_b = [12, 13, 21, 78, 86, 87]
        else:
            gy = [3, 18, 22, 26, 30, 45]
            water_a = [10, 17, 31, 38]
            water_b = [9, 16, 32, 39]
        scal = np.linspace(-0.4, 0.4, N_SCALARS, dtype=np.float32)

        # 1. board_state_holdout_mask distinguishes water_a vs water_b vs water=[]
        a0, n0 = _pack_active(_make_position_indices(unit_idx, gy, water_cells=[]))
        a1, n1 = _pack_active(_make_position_indices(unit_idx, gy, water_cells=water_a))
        a2, n2 = _pack_active(_make_position_indices(unit_idx, gy, water_cells=water_b))
        h0 = _canonical_crc32(a0, n0, scal)
        h1 = _canonical_crc32(a1, n1, scal)
        h2 = _canonical_crc32(a2, n2, scal)
        self.assertEqual(len({h0, h1, h2}), 3, "Water placements must hash distinctly")

        # 2. turn_records keeps Plane 25 (LV_WATER) while still filtering decision planes (13..15, 17..24)
        recs = np.zeros(4, dtype=REC_DTYPE)
        recs[0]["active"], recs[0]["n_active"] = a0, n0
        recs[1]["active"], recs[1]["n_active"] = a1, n1
        recs[2]["active"], recs[2]["n_active"] = a2, n2
        # Record 3 has water + mid-turn decision plane 13 -> must be filtered out
        a3, n3 = _pack_active(_make_position_indices(unit_idx, gy, extra_indices=[13 * CELLS + 5], water_cells=water_a))
        recs[3]["active"], recs[3]["n_active"] = a3, n3
        for i in range(4):
            recs[i]["scalars"] = scal
        keep = L.turn_records(recs)
        np.testing.assert_array_equal(keep, np.array([True, True, True, False]))

        # 3. SparseSet + PosNet.inputs places LV_WATER at PosNet plane idx 13 (after LV_GRAVE at idx 12)
        ss = SparseSet(recs[:3], self.dev)
        x = ss.dense(torch.arange(3))
        planes = x[:, :SPARSE_DIM].reshape(3, SPARSE_PLANES, CELLS)
        for i, wc in enumerate(([], water_a, water_b)):
            expected = np.zeros(CELLS, dtype=np.float32)
            for c in wc:
                expected[c] = 1.0
            np.testing.assert_array_equal(planes[i, P_WATER].numpy(), expected)

        torch.manual_seed(7)
        for hp in (False, True):
            net = L.PosNet(ch=16, blocks=1, hex_planes=hp).eval()
            inp = net.inputs(x)
            self.assertEqual(inp.shape[1], L.POS_PLANES + net.pos_scalars + 1 + (L.HEX_PLANES_COUNT if hp else 0))
            for i, wc in enumerate(([], water_a, water_b)):
                expected = np.zeros((N, N), dtype=np.float32)
                for c in wc:
                    expected[c // N, c % N] = 1.0
                np.testing.assert_array_equal(inp[i, L.POS_BOARD_PLANES].numpy(), expected)
            with torch.no_grad():
                v = net(x)
            self.assertEqual(tuple(v.shape), (3,))
            self.assertTrue(torch.isfinite(v).all())
            self.assertNotEqual(float(v[0]), float(v[1]))
            self.assertNotEqual(float(v[1]), float(v[2]))

        # 4. T2Net + forward_energy respond cleanly to Plane 25 (LV_WATER)
        torch.manual_seed(9)
        trunk = L.Trunk(L.PosNet(ch=16, blocks=1)).eval()
        t2 = L.T2Net(c_trunk=16, ch=16, blocks=1, lview=True, energy_arch="conv3x3_pool").eval()
        with torch.no_grad():
            h, _ = trunk(x)
            logits, qv, v2, extra = t2(h, x)
            e_out = t2.forward_energy(
                h,
                torch.arange(3, dtype=torch.long),
                x[:, :SPARSE_DIM].reshape(3, SPARSE_PLANES, N, N),
                x[:, SPARSE_DIM:],
            )
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(qv).all())
        self.assertTrue(torch.isfinite(v2).all() and torch.isfinite(extra).all() and torch.isfinite(e_out).all())
        self.assertNotEqual(float(v2[0]), float(v2[1]))
        self.assertNotEqual(float(e_out[0]), float(e_out[1]))
        self.assertNotEqual(float(e_out[1]), float(e_out[2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
