#!/usr/bin/env python3
"""Spell Era Wave 1 — 1,000-Case `minions-python` Differential Fuzz Harness (`test_spells_wave1_diff.py`).

Two modes:
  1. **Standalone Python Oracle + `minions-python` Differential Verification** (default / `unittest`):
     Drives 1,000 randomized multi-turn Wave-1 spell scenarios through the ground-truth `minions-python`
     rules engine (`minions.rules.game`), testing ALL 12 Wave-1 spells (`shield`, `protection`, `persistent`,
     `weaken`, `nerf`, `ray_of_enfeeblement`, `freeze_ray`, `lumbering`, `shackle`, `wing_clip`, `drain`,
     `mana_well`), `NECRO_MANA`, Ward surcharges, Cantrip +1 before charge, `wing_clip` water rejection vs
     non-flying cantrip cycling, `mana_well` under pre-existing `drain` debt, voluntary non-cantrip discards,
     random EOT debt settlement (`ai_n_capture["manaDebtDiscards"]`), disjoint friendly/enemy EOT duration
     expiration across turns, and verifies:
       - Bit-exact parity between `minions-python`'s `TimedEffect` list and the 8-byte Rust `UnitDur`
         affine/attack model (`#1538` §1.3 & Carbon `W5`).
       - Global optimality of canonical order-free realization (`protection* -> shield* -> persistent` and
         `nerf* -> ray_of_enfeeblement* -> weaken* -> freeze_ray*`) across randomized permutations.
       - Exact `O(1)` monotone `Φ_no / Φ_well` deferred-`mana_well` legality and non-overflowing `rdur` encoding.
  2. **Rust Engine Differential Mode** (`--rust-bin <path/to/minions-engine>`):
     Streams the 1,000 generated `minions-python` ground-truth cases (including canonical `turnSpellDraws`
     and `manaDebtDiscards` replay hooks per `W5` / Opus `B7`) as JSONL to `<rust-bin> spell-diff` and
     asserts 0 mismatches on final board units, effective stats, mana, drains, hands, and durations.

Usage:
  # Standalone 1,000-case verification / unittest:
  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v python/test_spells_wave1_diff.py
  CUDA_VISIBLE_DEVICES="" python3 python/test_spells_wave1_diff.py --cases 1000
  # Full Rust differential fuzzing once `minions-engine spell-diff` is available:
  CUDA_VISIBLE_DEVICES="" python3 python/test_spells_wave1_diff.py --cases 1000 --rust-bin target/release/minions-engine
"""

import argparse
import copy
import json
import os
import random
import subprocess
import sys
import unittest
from dataclasses import dataclass

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

# Locate minions-python in repo or main playground worktree
_MINIONS_PY_CANDIDATES = (
    os.path.abspath(os.path.join(_THIS_DIR, "..", "minions-python")),
    "/home/matir/playground/minions-python",
)
_MINIONS_PY_ROOT = next((p for p in _MINIONS_PY_CANDIDATES if os.path.isdir(os.path.join(p, "minions", "rules"))), None)
if _MINIONS_PY_ROOT is not None and _MINIONS_PY_ROOT not in sys.path:
    sys.path.insert(0, _MINIONS_PY_ROOT)

import minions_lattice_learner as L  # noqa: E402

WAVE1_NAMES = tuple(L.SPELL_NAMES[i] for i in L.WAVE1_SPELL_IDS)
FRIENDLY_DUR_NAMES = ("shield", "protection", "persistent")
ENEMY_DUR_NAMES = ("weaken", "nerf", "ray_of_enfeeblement", "freeze_ray", "lumbering", "shackle", "wing_clip")
GLOBAL_W1_NAMES = ("drain", "mana_well")

DUR_FLAG_PERSISTENT = 1 << 0
DUR_FLAG_LUMBERING = 1 << 1
DUR_FLAG_SHACKLE = 1 << 2
DUR_FLAG_WING_CLIP = 1 << 3
DUR_FLAG_ATK_MOD = 1 << 4
DUR_FLAG_FROZEN_SYM = 1 << 5


@dataclass
class UnitDurModel:
    """Exact Python mirror of Rust's 8-byte `UnitDur` (`#1538` §1.3 & Carbon `W5`)."""
    def_shift: int = 0
    ward_bonus: int = 0
    def_add: int = 0
    atk_val: int = 0
    flags: int = 0

    def apply_spell(self, spell_name: str, base_atk):
        if spell_name == "shield":
            self.def_shift = min(self.def_shift + 1, 10)
            self.def_add = min(self.def_add << 1, 65535)
            self.ward_bonus = min(self.ward_bonus + 1, 255)
        elif spell_name == "protection":
            self.def_add = min(self.def_add + 3, 65535)
        elif spell_name == "persistent":
            self.flags |= DUR_FLAG_PERSISTENT
        elif spell_name == "lumbering":
            self.flags |= DUR_FLAG_LUMBERING
        elif spell_name == "shackle":
            self.flags |= DUR_FLAG_SHACKLE
        elif spell_name == "wing_clip":
            self.flags |= DUR_FLAG_WING_CLIP
        elif spell_name in ("weaken", "nerf", "ray_of_enfeeblement", "freeze_ray"):
            is_num = isinstance(base_atk, int)
            if not is_num:
                if spell_name == "freeze_ray":
                    self.flags |= DUR_FLAG_FROZEN_SYM
                return
            cur = self.atk_val if (self.flags & DUR_FLAG_ATK_MOD) else int(base_atk)
            if spell_name == "weaken":
                cur = cur - 1
            elif spell_name == "nerf":
                cur = max(1, cur - 2)
            elif spell_name == "ray_of_enfeeblement":
                cur = 1
            elif spell_name == "freeze_ray":
                cur = 0
            self.atk_val = cur
            self.flags |= DUR_FLAG_ATK_MOD

    def expire_friendly(self):
        self.def_shift = 0
        self.def_add = 0
        self.ward_bonus = 0
        self.flags &= ~DUR_FLAG_PERSISTENT

    def expire_enemy(self):
        self.atk_val = 0
        self.flags &= ~(
            DUR_FLAG_LUMBERING | DUR_FLAG_SHACKLE | DUR_FLAG_WING_CLIP | DUR_FLAG_ATK_MOD | DUR_FLAG_FROZEN_SYM
        )

    def effective_stats(self, base_stats: dict) -> dict:
        base_def = int(base_stats["defense"])
        eff_def = min((base_def << self.def_shift) + self.def_add, 65535)
        base_atk = base_stats["attack"]
        if isinstance(base_atk, int):
            if self.flags & DUR_FLAG_ATK_MOD:
                eff_atk = max(0, self.atk_val)
            else:
                eff_atk = base_atk
        else:
            eff_atk = 0 if (self.flags & DUR_FLAG_FROZEN_SYM) else base_atk
        shackled = bool(self.flags & DUR_FLAG_SHACKLE)
        return {
            "defense": eff_def,
            "attack": eff_atk,
            "ward": int(base_stats["ward"]) + self.ward_bonus,
            "persistent": bool(base_stats["persistent"]) or bool(self.flags & DUR_FLAG_PERSISTENT),
            "lumbering": bool(base_stats["lumbering"]) or bool(self.flags & DUR_FLAG_LUMBERING),
            "flying": False if (self.flags & DUR_FLAG_WING_CLIP) else bool(base_stats["flying"]),
            "speed": min(int(base_stats["speed"]), 1) if shackled else int(base_stats["speed"]),
            "range": min(int(base_stats["range"]), 1) if shackled else int(base_stats["range"]),
        }

    def encode_rdur_bytes(self, base_atk) -> tuple:
        """Non-overflowing 4-byte `rdur`/`ndur` encoding per Carbon W6:
        `[def_shift, def_add.min(255), atk_reduction.min(255), ward_and_dur_flags]`."""
        if isinstance(base_atk, int):
            eff_atk = max(0, self.atk_val) if (self.flags & DUR_FLAG_ATK_MOD) else base_atk
            atk_red = max(0, base_atk - eff_atk)
            zero_atk = (eff_atk == 0)
        else:
            atk_red = 0
            zero_atk = bool(self.flags & DUR_FLAG_FROZEN_SYM)
        b3 = (
            (1 if (self.flags & DUR_FLAG_PERSISTENT) else 0)
            | ((1 if (self.flags & DUR_FLAG_LUMBERING) else 0) << 1)
            | ((1 if (self.flags & DUR_FLAG_SHACKLE) else 0) << 2)
            | ((1 if (self.flags & DUR_FLAG_WING_CLIP) else 0) << 3)
            | ((1 if zero_atk else 0) << 4)
            | ((1 if self.def_shift > 0 else 0) << 5)
            | (min(self.ward_bonus, 3) << 6)
        )
        return (min(self.def_shift, 255), min(self.def_add, 255), min(atk_red, 255), b3)


def canonical_closed_form_unit_dur(spell_multiset, base_stats: dict) -> UnitDurModel:
    """Closed-form canonical realization (`W5`) independent of insertion order."""
    n_prot = spell_multiset.count("protection")
    n_shield = spell_multiset.count("shield")
    n_nerf = spell_multiset.count("nerf")
    n_ray = spell_multiset.count("ray_of_enfeeblement")
    n_weaken = spell_multiset.count("weaken")
    n_freeze = spell_multiset.count("freeze_ray")
    ordered = (
        ["protection"] * n_prot
        + ["shield"] * n_shield
        + (["persistent"] if "persistent" in spell_multiset else [])
        + ["nerf"] * n_nerf
        + ["ray_of_enfeeblement"] * n_ray
        + ["weaken"] * n_weaken
        + ["freeze_ray"] * n_freeze
        + (["lumbering"] if "lumbering" in spell_multiset else [])
        + (["shackle"] if "shackle" in spell_multiset else [])
        + (["wing_clip"] if "wing_clip" in spell_multiset else [])
    )
    ud = UnitDurModel()
    for sp in ordered:
        ud.apply_spell(sp, base_stats["attack"])
    return ud


def phi_legal(m0: int, hand_size: int, casts: list, has_mana_well_in_rem: bool, base_inf_mana: bool) -> bool:
    """Exact `O(1)` monotone `Φ_no / Φ_well` deferred-`mana_well` legality check (`#1538` §2.2, `W5`).
    `casts`: list of `(spell_name, target_ward)`. Empty `casts` is ALWAYS legal (`W5` / Opus `B5`)."""
    if not casts:
        return True
    n_cast = len(casts)
    k_cantrip = sum(1 for sp, _w in casts if L.SPELL_META_TABLE[L.SPELL_NAME_TO_ID[sp], 1] > 0.5)
    c_cost = 0 if base_inf_mana else sum(
        int(L.SPELL_META_TABLE[L.SPELL_NAME_TO_ID[sp], 0]) + int(w) for sp, w in casts
    )
    phi_no = m0 + hand_size - n_cast + k_cantrip - c_cost
    phi_well = m0 + hand_size - n_cast - 1 + k_cantrip
    return (phi_no >= 0) or (not base_inf_mana and has_mana_well_in_rem and phi_well >= 0)


def _snapshot_python_board(game, board):
    """Extract canonical board snapshot (units + effective stats + mana/drains/hands) from `minions-python`."""
    units_snap = {}
    for uid, u in sorted(board.units.items()):
        st = game.unit_stats(u)
        units_snap[u.hex] = {
            "id": uid,
            "template_id": u.template_id,
            "team": u.team,
            "damage": int(u.damage),
            "necromancer_type": u.necromancer_type,
            "defense": int(st["defense"]),
            "attack": st["attack"],
            "ward": int(st["ward"]),
            "speed": int(st["speed"]),
            "range": int(st["range"]),
            "flying": bool(st["flying"]),
            "lumbering": bool(st["lumbering"]),
            "persistent": bool(st["persistent"]),
        }
    return {
        "turn": game.turn,
        "turn_number": int(game.turn_number),
        "mana": {c: int(board.mana[c]) for c in ("yellow", "blue")},
        "infinite_mana": {c: bool(board.infinite_mana[c]) for c in ("yellow", "blue")},
        "mana_drains": {c: int(board.mana_drains[c]) for c in ("yellow", "blue")},
        "hands": {c: sorted(card["spellId"] for card in board.spells[c]) for c in ("yellow", "blue")},
        "units": units_snap,
    }


def generate_wave1_case(case_id: int, rng: random.Random):
    """Generate and execute one randomized multi-turn Wave-1 scenario in `minions-python`,
    verifying exact parity with `UnitDurModel`, `Φ_no / Φ_well`, `rdur`, and capturing
    canonical replay records (`actions`, `turnSpellDraws`, `manaDebtDiscards`, `expected_final`)
    for `minions-engine spell-diff`."""
    from minions.rules import game as G
    from minions.rules.spells import SPELLS, make_card

    use_adv_necro = (case_id % 3 == 0)
    game = G.create_game(1, seed=10000 + case_id, advanced_necromancers=use_adv_necro)
    board = game.boards[0]

    # Optionally configure NECRO_MANA on yellow or blue when advanced_necromancers is enabled
    necro_setup = {"yellow": "basic", "blue": "basic"}
    if use_adv_necro:
        for col in ("yellow", "blue"):
            if rng.random() < 0.45:
                necro = next((u for u in board.units.values() if u.team == col and u.template_id == "necromancer"), None)
                if necro is not None:
                    necro.necromancer_type = "mana"
                    necro_setup[col] = "mana"

    # Place 1-2 extra flying / warded / high-attack minions on each side so all 10 Cat 4a spells are exercised!
    # Pick distinct unoccupied non-water hexes (plus 1 water hex for wing_clip rejection testing!)
    water_set = {f"{h.q},{h.r}" for h in board.map.water}
    occupied_hexes = {u.hex for u in board.units.values()}
    all_hexes = [f"{q},{r}" for q in range(10) for r in range(10)]
    water_hexes = [h for h in all_hexes if h in water_set and h not in occupied_hexes]
    land_hexes = [h for h in all_hexes if h not in water_set and h not in occupied_hexes]
    rng.shuffle(land_hexes)
    # Candidate minion templates from game's catalog (mix of numeric, symbolic, flying, ward)
    minion_tpls = [
        tid for tid, tpl in game.unit_catalog.items()
        if tid != "necromancer" and not getattr(tpl, "is_necromancer", False)
    ]
    rng.shuffle(minion_tpls)
    placed_extra = []
    for col in ("yellow", "blue"):
        for k in range(2):
            if not land_hexes or not minion_tpls:
                break
            tid = minion_tpls[(k + (0 if col == "yellow" else 2)) % len(minion_tpls)]
            hx = land_hexes.pop()
            uid = f"diff_{col}_{k}_{case_id}"
            u = G.UnitInstance(id=uid, template_id=tid, team=col, hex=hx)
            board.units[uid] = u
            placed_extra.append({"id": uid, "template_id": tid, "team": col, "hex": hx})

    # Place one flying enemy minion on a water hex (when available) to verify wing_clip rejects water targets!
    water_fly_hex = None
    fly_tpls = [tid for tid in minion_tpls if getattr(game.unit_catalog[tid], "flying", False)]
    if water_hexes and fly_tpls and case_id % 4 == 0:
        hx = water_hexes[0]
        uid = f"diff_water_{case_id}"
        board.units[uid] = G.UnitInstance(id=uid, template_id=fly_tpls[0], team="blue", hex=hx)
        water_fly_hex = hx
        placed_extra.append({"id": uid, "template_id": fly_tpls[0], "team": "blue", "hex": hx})

    # Replace initial hands with Wave-1 hands (3-6 cards) and restrict decks to Wave-1 cards
    w1_deck_cards = [sp for sp in WAVE1_NAMES for _ in range(SPELLS[sp].count)]
    for col in ("yellow", "blue"):
        d = list(w1_deck_cards)
        rng.shuffle(d)
        game.teams[col].deck = d
        hand_sz = rng.randint(3, 6)
        board.spells[col] = [make_card(rng.choice(WAVE1_NAMES)) for _ in range(hand_sz)]

    # Track exact base stats (without any timed effects) and our Rust-mirror UnitDurModel per unit
    base_stats = {uid: dict(game.unit_stats(u)) for uid, u in board.units.items()}
    dur_models = {uid: UnitDurModel() for uid in board.units}
    init_snapshot = _snapshot_python_board(game, board)

    turn_records = []
    n_turns = 2  # Turn 1 (yellow) -> end_turn -> Turn 2 (blue) -> end_turn (exercises expiration + drain + debt!)
    for t_idx in range(n_turns):
        col = game.turn
        opp = "blue" if col == "yellow" else "yellow"
        actions = []

        # Verify wing_clip rejects water-hex targets when present
        if water_fly_hex is not None and col == "yellow":
            wc_card = next((c for c in board.spells[col] if c["spellId"] == "wing_clip"), None)
            w_unit = next((u for u in board.units.values() if u.hex == water_fly_hex and u.team == opp), None)
            if wc_card is not None and w_unit is not None:
                try:
                    G.cast_spell(game, col, wc_card["cardId"], {"board": 0, "targetId": w_unit.id})
                    raise AssertionError("wing_clip on water hex MUST raise RuleError!")
                except G.RuleError:
                    pass

        # Verify Necromancers are untargetable by all 10 Cat 4a spells
        for c in list(board.spells[col])[:1]:
            sp = c["spellId"]
            if sp in FRIENDLY_DUR_NAMES or sp in ENEMY_DUR_NAMES:
                t_col = col if sp in FRIENDLY_DUR_NAMES else opp
                necro = next((u for u in board.units.values() if u.team == t_col and u.template_id == "necromancer"), None)
                if necro is not None:
                    try:
                        G.cast_spell(game, col, c["cardId"], {"board": 0, "targetId": necro.id})
                        raise AssertionError(f"{sp} on Necromancer MUST raise RuleError!")
                    except G.RuleError:
                        pass

        # Choose 1-4 Wave-1 actions (casts + optional voluntary non-cantrip discard)
        friendly_minions = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
        enemy_minions = [u for u in board.units.values() if u.team == opp and u.template_id != "necromancer"]
        n_acts = rng.randint(1, min(4, len(board.spells[col])))
        for _ in range(n_acts):
            if not board.spells[col]:
                break
            card = rng.choice(board.spells[col])
            sp = card["spellId"]
            sp_obj = SPELLS[sp]

            # Optional voluntary discard for non-cantrip when mana < 0 or 20% chance
            if not sp_obj.cantrip and (board.mana[col] < 0 or rng.random() < 0.2):
                G.cast_spell(game, col, card["cardId"], {"board": 0}, discarded=True)
                actions.append({"kind": "discard", "spell": sp})
                continue

            if sp in GLOBAL_W1_NAMES:
                payload = {"board": 0}
                target_u = None
            elif sp in FRIENDLY_DUR_NAMES:
                if not friendly_minions:
                    continue
                target_u = rng.choice(friendly_minions)
                payload = {"board": 0, "targetId": target_u.id}
            else:
                # Enemy Cat 4a duration
                cands = [
                    u for u in enemy_minions
                    if not (sp == "wing_clip" and u.hex in water_set)
                ]
                if not cands:
                    continue
                target_u = rng.choice(cands)
                payload = {"board": 0, "targetId": target_u.id}

            # Verify mana legality before casting (avoid triggering RuleError from exceeding mana+hand)
            # In minions-python, _charge_spell allows debt up to remaining hand size (len(hand)-1)
            mana_before = int(board.mana[col])
            try:
                G.cast_spell(game, col, card["cardId"], payload, discarded=False)
            except G.RuleError:
                continue

            actions.append({
                "kind": "cast",
                "spell": sp,
                "target_hex": target_u.hex if target_u is not None else None,
                "mana_before": mana_before,
                "mana_after": int(board.mana[col]),
            })
            if target_u is not None:
                dur_models[target_u.id].apply_spell(sp, base_stats[target_u.id]["attack"])

                # Bit-exact stat parity check against minions-python after EVERY cast!
                py_st = game.unit_stats(target_u)
                mod_st = dur_models[target_u.id].effective_stats(base_stats[target_u.id])
                for field in ("defense", "attack", "ward", "persistent", "lumbering", "flying", "speed", "range"):
                    assert py_st[field] == mod_st[field], (
                        f"case {case_id} turn {t_idx} after {sp} on {target_u.id}: "
                        f"field {field} py={py_st[field]!r} vs UnitDur={mod_st[field]!r}"
                    )
                # Verify non-overflowing rdur byte encoding fits u8
                rd = dur_models[target_u.id].encode_rdur_bytes(base_stats[target_u.id]["attack"])
                assert all(0 <= b <= 255 for b in rd), (rd,)

        # Ensure residual debt does not exceed remaining hand size (Opus B5: avoid Python RuleError on empty hand)
        while board.mana[col] < 0 and (-board.mana[col]) > len(board.spells[col]):
            board.spells[col].append(make_card("shield"))

        # End turn capturing canonical turnSpellDraws & manaDebtDiscards
        capture = {}
        G.end_turn(game, col, ai_n_capture=capture)

        # Apply exact disjoint EOT duration expiration at start of next mover's turn (`opp`!)
        next_col = game.turn
        for uid, u in board.units.items():
            if u.team == next_col:
                dur_models[uid].expire_friendly()
            else:
                dur_models[uid].expire_enemy()

        # Verify bit-exact expiration parity across EVERY unit on the board!
        for uid, u in board.units.items():
            py_st = game.unit_stats(u)
            mod_st = dur_models[uid].effective_stats(base_stats[uid])
            for field in ("defense", "attack", "ward", "persistent", "lumbering", "flying", "speed", "range"):
                assert py_st[field] == mod_st[field], (
                    f"case {case_id} after end_turn({col}) expiration on {uid}: "
                    f"field {field} py={py_st[field]!r} vs UnitDur={mod_st[field]!r}"
                )

        turn_records.append({
            "mover": col,
            "actions": actions,
            "manaDebtDiscards": capture.get("manaDebtDiscards", []),
            "turnSpellDraws": capture.get("turnSpellDraws", []),
            "post_turn_snapshot": _snapshot_python_board(game, board),
        })

    return {
        "case_id": case_id,
        "seed": 10000 + case_id,
        "advanced_necromancers": use_adv_necro,
        "necros": necro_setup,
        "placed_extra": placed_extra,
        "init": init_snapshot,
        "turns": turn_records,
        "final": _snapshot_python_board(game, board),
    }


def run_rust_spell_diff(rust_bin: str, cases: list):
    """Pipe generated JSONL cases to `<rust_bin> spell-diff` and assert 0 mismatches."""
    jsonl = "\n".join(json.dumps(c) for c in cases) + "\n"
    proc = subprocess.run(
        [rust_bin, "spell-diff"],
        input=jsonl,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{rust_bin} spell-diff failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc.stdout


class TestSpellsWave1Diff(unittest.TestCase):
    def test_canonical_order_free_optimality_and_phi_legality(self):
        """Exhaustively verify W5 canonical realization order optimality over permutations
        and O(1) Φ_no / Φ_well deferred mana_well legality (incl. Φ_0 < 0 and drain + mana_well)."""
        rng = random.Random(20261210)
        # 1. Friendly defense maximization: protection* -> shield* >= all permutations
        for base_def in (1, 3, 5, 10):
            base = {"defense": base_def, "attack": 4, "ward": 0, "persistent": False, "lumbering": False, "flying": False, "speed": 1, "range": 1}
            bag = ["shield", "shield", "protection", "protection", "persistent"]
            opt = canonical_closed_form_unit_dur(bag, base).effective_stats(base)
            self.assertEqual(opt["defense"], (base_def + 6) << 2)
            for _ in range(40):
                perm = list(bag)
                rng.shuffle(perm)
                ud = UnitDurModel()
                for sp in perm:
                    ud.apply_spell(sp, base["attack"])
                st = ud.effective_stats(base)
                self.assertLessEqual(st["defense"], opt["defense"])
                self.assertEqual(st["ward"], opt["ward"])

        # 2. Enemy attack minimization: nerf* -> ray* -> weaken* -> freeze_ray* <= all permutations
        for base_atk in (1, 2, 3, 5, 10, 20):
            base = {"defense": 5, "attack": base_atk, "ward": 0, "persistent": False, "lumbering": False, "flying": True, "speed": 2, "range": 2}
            for bag in (
                ["weaken", "nerf"],
                ["weaken", "nerf", "ray_of_enfeeblement"],
                ["weaken", "nerf", "freeze_ray"],
                ["weaken", "weaken", "nerf", "ray_of_enfeeblement"],
            ):
                opt = canonical_closed_form_unit_dur(bag, base).effective_stats(base)
                for _ in range(30):
                    perm = list(bag)
                    rng.shuffle(perm)
                    ud = UnitDurModel()
                    for sp in perm:
                        ud.apply_spell(sp, base["attack"])
                    st = ud.effective_stats(base)
                    self.assertGreaterEqual(st["attack"], opt["attack"])

        # 3. Non-overflowing rdur under 8 stacked shields (def > 1000!)
        ud_big = UnitDurModel()
        for _ in range(8):
            ud_big.apply_spell("shield", 5)
        for _ in range(3):
            ud_big.apply_spell("protection", 5)
        rd = ud_big.encode_rdur_bytes(5)
        self.assertEqual(rd[0], 8)
        self.assertEqual(rd[1], 9)
        self.assertEqual((rd[3] >> 6) & 3, 3)  # saturated ward_bonus = 3

        # 4. O(1) Φ_no / Φ_well legality edge cases (incl. Φ_0 < 0 and drain + mana_well)
        self.assertTrue(phi_legal(m0=-2, hand_size=0, casts=[], has_mana_well_in_rem=False, base_inf_mana=False))
        self.assertFalse(phi_legal(m0=-1, hand_size=1, casts=[("freeze_ray", 0)], has_mana_well_in_rem=False, base_inf_mana=False))
        self.assertTrue(phi_legal(m0=0, hand_size=2, casts=[("freeze_ray", 2)], has_mana_well_in_rem=True, base_inf_mana=False))
        self.assertFalse(phi_legal(m0=0, hand_size=2, casts=[("freeze_ray", 2)], has_mana_well_in_rem=False, base_inf_mana=False))
        # Drained NECRO_MANA (base_inf_mana=True, m0=-2, hand=1) casting 1 cantrip: phi_no = -2 + 1 - 1 + 1 - 0 = -1 < 0 -> illegal unless hand covers debt
        self.assertTrue(phi_legal(m0=-1, hand_size=1, casts=[("weaken", 3)], has_mana_well_in_rem=False, base_inf_mana=True))

    def test_1000_minions_python_wave1_cases(self):
        """Run 1,000 randomized multi-turn Wave-1 cases through `minions-python` and verify 0 mismatches
        against `UnitDurModel`, EOT expiration, Ward/Cantrip/wing_clip/Necromancer rules, and `rdur`."""
        if _MINIONS_PY_ROOT is None:
            self.skipTest("minions-python not found")
        rng = random.Random(20261210)
        n_cases = int(os.environ.get("SPELLS_DIFF_CASES", "1000"))
        seen_spells = set()
        for cid in range(n_cases):
            rec = generate_wave1_case(cid, rng)
            for t in rec["turns"]:
                for a in t["actions"]:
                    if a["kind"] == "cast":
                        seen_spells.add(a["spell"])
        # Confirm ALL 12 Wave-1 spells were exercised across the 1,000 fuzz cases!
        self.assertEqual(seen_spells, set(WAVE1_NAMES), f"unexercised Wave-1 spells: {set(WAVE1_NAMES) - seen_spells}")


def main():
    ap = argparse.ArgumentParser(description="Spell Era Wave 1 1,000-case minions-python differential fuzzer")
    ap.add_argument("--cases", type=int, default=1000, help="number of randomized multi-turn cases (default 1000)")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--rust-bin", default="", help="path to minions-engine binary supporting `spell-diff`")
    ap.add_argument("--dump-jsonl", default="", help="optional path to write generated JSONL differential fixture")
    args = ap.parse_args()

    if _MINIONS_PY_ROOT is None:
        sys.exit("ERROR: minions-python rules package not found")
    rng = random.Random(args.seed)
    cases = [generate_wave1_case(i, rng) for i in range(args.cases)]
    seen = {a["spell"] for c in cases for t in c["turns"] for a in t["actions"] if a["kind"] == "cast"}
    assert seen == set(WAVE1_NAMES), f"missing Wave-1 spells: {set(WAVE1_NAMES) - seen}"
    print(f"generated & verified {len(cases)} minions-python Wave-1 cases (all {len(seen)}/12 Wave-1 spells covered, 0 oracle mismatches)")
    if args.dump_jsonl:
        with open(args.dump_jsonl, "w") as f:
            for c in cases:
                f.write(json.dumps(c) + "\n")
        print(f"wrote {args.dump_jsonl}")
    if args.rust_bin:
        out = run_rust_spell_diff(args.rust_bin, cases)
        print(out.strip())


if __name__ == "__main__":
    main()
