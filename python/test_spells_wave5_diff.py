#!/usr/bin/env python3
"""Spell Era Wave 5 — 1,050+-Case `minions-python` Differential Fuzz Harness (`test_spells_wave5_diff.py`).

Tests all 41 Wave-5 spells (35 Wave 4 + 6 Wave 5: `taunt`, `sticky`, `absorb`, `undying`,
`soul_catcher`, `impending_doom`) live against `<rust-bin> spell-diff`, covering every rule
and Carbon FINAL JUDGE amendment (`#1611`, `#1620 M2.1/M2.3/M2.4/M4/M6.1/M10`):
  1. `taunt`: single/multi adjacent taunters, ranged minion blocked, Necro exempt (`Attack` &
     `unholy_might`), Flurry kill taunter -> hit non-taunter, `AttackSplit` & Cat 1c rejections.
  2. `sticky`: ground & flying minions pinned to `speed=0`, Necro exempt, `Move`/`Cycle` rejected,
     kill/unsummon sticky enemy -> moves same turn, `Reposition`/`Portal`/`Retreat` still legal,
     and `M2.4` spawning onto `Earthquake` adjacent to enemy `Sticky` rejected.
  3. `absorb`: 1x/2x/3x stacking, normal/Necro/`*`/`**`/Cat 1c absorbed, default Flurry vs
     `AttackSplit(1)`, `CriticalHit` consumed, `ATTACKED` set (`Retreat` legal), 0-atk cannot pop,
     Cat 1a (`fester`/`dismember`/`unsummon`) bypasses Absorb.
  4. `undying`: lethal revival at 0 dmg, strips friendly `duration=True` while keeping enemy
     debuffs & friendly `duration=False` `spawn` grants, 2x `Undying` = 1 life, non-persistent `*`
     bypasses `Undying`, Life 1 kill (`Persistent` dur) + Life 2 `*`, Life 1 overkill no-carryover,
     and `M2.1` active-side Flurry partial -> `Undying` + `ImpendingDoom` -> `Exile` keeps Flurry!
  5. `soul_catcher`: Cantrip `+1M`, lethal damage -> reinforcements ($0 rebate), Raised Zombie ->
     reinforcements, `SC + Undying` (`SC` wins), `2x SC + 1x Doom` combat -> reinforcements,
     `1x SC + 1x Undying + 1x Doom` combat -> revives on board.
  6. `impending_doom`: `damage == 0` / Necro reject, Ward surcharge, same-turn cast + `*` kill,
     `Blink`/`Exile` + Doom -> death (+rebate) / `SC` -> reinf / `Undying` -> board,
     `M6.1` `SC(1) + 1x Doom + *` -> reinf vs `+ lethal` -> death, EOT BEFORE income & win-check,
     `1x Doom + 1x SC` at EOT (saved!) vs `2x Doom + 1x SC` at EOT (dies!), `1x`/`2x` Doom +
     `Undying` at EOT, and `M2.3` `Resign` with doomed unit on graveyard in `points_to_win=2`!
  7. 3-Banner Cap & Cross-Caster Mixing + `Repeat` non-bounce (`2x taunt + 1x doom`, `lesser_spawn`
     + 2 banners, `3x doom` blocks `SC`/`Undying`, `2x Absorb + 1x SC` pop Absorb -> Doom legal,
     `Undying` pop frees banner slots).
  8. Multi-turn expiry + V8 wire roundtrip + `rotated()` parity (checked on EVERY case in Rust!).
  9. 1,000+ randomized multi-turn cases across all 41/41 Wave-5 spells!

Usage:
  CUDA_VISIBLE_DEVICES="" python3 python/test_spells_wave5_diff.py --cases 1000 --rust-bin target/debug/minions-engine
  CUDA_VISIBLE_DEVICES="" python3 -m unittest -v python/test_spells_wave5_diff.py
"""

import argparse
import json
import os
import random
import subprocess
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MINIONS_N", "10")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_MINIONS_PY_CANDIDATES = (
    os.path.abspath(os.path.join(_THIS_DIR, "..", "minions-python")),
    "/home/matir/playground/minions-python",
)
_MINIONS_PY_ROOT = next(
    (p for p in _MINIONS_PY_CANDIDATES if os.path.isdir(os.path.join(p, "minions", "rules"))),
    None,
)
if _MINIONS_PY_ROOT is not None and _MINIONS_PY_ROOT not in sys.path:
    sys.path.insert(0, _MINIONS_PY_ROOT)

CAT1A_NAMES = ("fester", "dismember", "unsummon")
CAT1B_NAMES = ("critical_hit",)
CAT1C_MINION_NAMES = ("cleave", "sunder", "into_the_void")
CAT1C_NAMES = CAT1C_MINION_NAMES + ("unholy_might",)
CAT1_NAMES = CAT1A_NAMES + CAT1B_NAMES + CAT1C_NAMES

WAVE1_NAMES = (
    "shield",
    "protection",
    "persistent",
    "weaken",
    "nerf",
    "ray_of_enfeeblement",
    "freeze_ray",
    "lumbering",
    "shackle",
    "wing_clip",
    "drain",
    "mana_well",
)
CAT3_NAMES = (
    "reposition",
    "portal",
    "retreat",
    "spawn",
    "lesser_spawn",
    "farspawn",
    "raise_zombie",
)
CAT2B_NAMES = (
    "normalize",
    "firestorm",
    "earthquake",
    "flood",
    "whirlwind",
    "terraform",
)
TERRAIN_SPELLS = ("firestorm", "earthquake", "flood", "whirlwind")
WAVE3_NEW_NAMES = CAT2B_NAMES + ("blockade",)
WAVE5_FRIENDLY_NAMES = ("taunt", "sticky", "absorb", "undying", "soul_catcher")
WAVE5_NEW_NAMES = WAVE5_FRIENDLY_NAMES + ("impending_doom",)
WAVE5_NAMES = CAT1_NAMES + WAVE1_NAMES + CAT3_NAMES + WAVE3_NEW_NAMES + ("repeat",) + WAVE5_NEW_NAMES

FRIENDLY_DUR_NAMES = ("shield", "protection", "persistent") + WAVE5_FRIENDLY_NAMES
ENEMY_DUR_NAMES = (
    "weaken",
    "nerf",
    "ray_of_enfeeblement",
    "freeze_ray",
    "lumbering",
    "shackle",
    "wing_clip",
)

# 14 authentic EXISTING_UNITS (<= MAX_ROSTER_SLOTS = 24) covering Flurry, Unsummon(2),
# Unsummon(1), Blink, Persistent, Ward, Flying, Lumbering, Ranged, Spawner, and terrain spawners.
ROSTER_IDS = (
    "warg",
    "ghost",
    "haunt",
    "void",
    "cerberus",
    "serpent",
    "gargoyle",
    "vampire",
    "lich",
    "wight",
    "sorcerer",
    "wraith",
)


def _hex_dist(h1: str, h2: str) -> int:
    q1, r1 = map(int, h1.split(","))
    q2, r2 = map(int, h2.split(","))
    dq = q2 - q1
    dr = r2 - r1
    return max(abs(dq), abs(dr), abs(dq - dr))


def _hex_neighbors(h: str):
    q, r = map(int, h.split(","))
    out = []
    for dq, dr in ((-1, 0), (-1, -1), (0, -1), (1, 0), (1, 1), (0, 1)):
        nq, nr = q + dq, r + dr
        if 0 <= nq < 10 and 0 <= nr < 10:
            out.append(f"{nq},{nr}")
    return out


def _hex_ball(h: str, radius: int):
    q0, r0 = map(int, h.split(","))
    out = []
    for q in range(max(0, q0 - radius), min(10, q0 + radius + 1)):
        for r in range(max(0, r0 - radius), min(10, r0 + radius + 1)):
            cand = f"{q},{r}"
            d = _hex_dist(h, cand)
            if 1 <= d <= radius:
                out.append(cand)
    return out


def _template_dict(tpl) -> dict:
    return {
        "cost": int(tpl.cost),
        "rebate": int(tpl.rebate),
        "attack": tpl.attack,
        "defense": int(tpl.defense),
        "speed": int(tpl.speed),
        "range": int(tpl.range),
        "flying": bool(tpl.flying),
        "lumbering": bool(tpl.lumbering),
        "persistent": bool(tpl.persistent),
        "spawn": bool(tpl.spawn),
        "flurry": bool(tpl.flurry),
        "blink": bool(tpl.blink),
        "ward": int(tpl.ward),
        "terrain_spawn": list(tpl.terrain_spawn),
    }


def _crit_stacks_on(unit, active_color: str) -> int:
    return sum(
        1
        for eff in unit.effects
        if eff.critical and eff.critical_against_minion and eff.caster == active_color
    )


def _snapshot_python_board(game, board, *, include_units: bool = True) -> dict:
    active_col = game.turn
    units_snap = None
    if include_units:
        units_snap = {}
        for uid, u in sorted(board.units.items()):
            st = game.unit_stats(u)
            entry = {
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
                "spawn": bool(st["spawn"]),
                "exhausted": bool(u.exhausted),
                "attacked": bool(u.attacked),
                "moved": bool(u.moved),
                "crit_stacks": int(_crit_stacks_on(u, active_col)),
                "banner_count": int(sum(1 for e in u.effects if e.banner)),
                "taunt": any(e.taunt for e in u.effects),
                "sticky": any(e.sticky for e in u.effects),
                "undying": any(e.undying for e in u.effects),
                "absorb": int(sum(1 for e in u.effects if e.absorb)),
                "soul_catcher": int(sum(1 for e in u.effects if e.soul_catcher)),
                "impending_doom": int(sum(1 for e in u.effects if e.impending_doom)),
            }
            if u.team == active_col and st["flurry"] and isinstance(st["attack"], int) and not u.exhausted and not (st["lumbering"] and u.moved):
                rem = int(st["attack"]) if u.flurry_remaining is None else int(u.flurry_remaining)
                entry["flurry_remaining"] = max(0, rem)
            units_snap[u.hex] = entry
    terrain_snap = {t: board.terrain.get(t) for t in TERRAIN_SPELLS}
    blockades_snap = {c: sorted(board.blockades.get(c, [])) for c in ("yellow", "blue")}
    out = {
        "turn": game.turn,
        "turn_number": int(game.turn_number),
        "spawn_locked": {c: bool(board.spawn_locked.get(c, False)) for c in ("yellow", "blue")},
        "water": sorted(f"{h.q},{h.r}" for h in board.map.water),
        "graveyards": sorted(f"{h.q},{h.r}" for h in board.map.graveyards),
        "terrain": terrain_snap,
        "blockades": blockades_snap,
        "money": {c: int(game.teams[c].souls) for c in ("yellow", "blue")},
        "reinforcements": {c: sorted(board.reinforcements[c]) for c in ("yellow", "blue")},
        "mana": {c: int(board.mana[c]) for c in ("yellow", "blue")},
        "infinite_mana": {c: bool(board.infinite_mana[c]) for c in ("yellow", "blue")},
        "repeat_spell": {c: bool(board.repeat_spell[c]) for c in ("yellow", "blue")},
        "mana_drains": {c: int(board.mana_drains[c]) for c in ("yellow", "blue")},
        "hands": {c: sorted(card["spellId"] for card in board.spells[c]) for c in ("yellow", "blue")},
        "scores": {c: int(game.scores[c]) for c in ("yellow", "blue")},
        "winner": game.winner or "",
    }
    if include_units:
        out["units"] = units_snap
    return out


def _setup_base_game(
    seed: int,
    adv_necro: bool = False,
    spawn_locked_yellow: bool = False,
    fixed_water=None,
    fixed_graveyards=None,
    points_to_win: int = 1,
):
    from minions.rules import game as G
    from minions.rules import units as U
    from minions.rules.spells import SPELLS

    game = G.create_game(1, seed=seed, advanced_necromancers=adv_necro)
    board = game.boards[0]
    if points_to_win != 1:
        game.board_count = int(points_to_win)
    board.spawn_locked["yellow"] = bool(spawn_locked_yellow)
    board.spawn_locked["blue"] = False
    if fixed_water is not None:
        board.map.water = {G.Hex(q, r) for q, r in fixed_water}
    if fixed_graveyards is not None:
        board.map.graveyards = {G.Hex(q, r) for q, r in fixed_graveyards}

    existing_by_id = {u.id: u for u in U.EXISTING_UNITS}
    templates = {}
    for tid in ROSTER_IDS:
        if tid in existing_by_id:
            tpl = existing_by_id[tid]
            game.unit_catalog[tid] = tpl
            game.teams["yellow"].researched[tid] = 1
            game.teams["blue"].researched[tid] = 1
            templates[tid] = _template_dict(tpl)

    w5_deck = [sp for sp in WAVE5_NAMES for _ in range(SPELLS[sp].count)]
    rng_d = random.Random(seed ^ 0x55AA55)
    for col in ("yellow", "blue"):
        d = list(w5_deck)
        rng_d.shuffle(d)
        game.teams[col].deck = d

    return game, board, templates


def _cast_py(game, col: str, card_id: str, payload: dict):
    from minions.rules import game as G

    G.apply_action(
        game,
        col,
        "cast_spell",
        {"board": 0, "cardId": card_id, **payload},
        clear_redo=False,
        record_undo=False,
        ai_version=None,
    )


def _assert_py_reject(fn, label: str):
    from minions.rules import game as G

    try:
        fn()
    except G.RuleError:
        return
    raise AssertionError(f"minions-python ACCEPTED expected-illegal action: {label}")


def _find_card(board, col: str, spell_id: str):
    return next((c for c in board.spells[col] if c["spellId"] == spell_id), None)


def _finish_turn_py(game, board, col: str, actions: list, turn_records: list, *, resigned: bool = False):
    from minions.rules import game as G
    from minions.rules.spells import make_card

    if resigned:
        G.resign_board(game, col, 0)
    while board.mana[col] < 0 and (-board.mana[col]) > len(board.spells[col]):
        board.spells[col].append(make_card("shield"))
    capture = {}
    G.end_turn(game, col, ai_n_capture=capture)
    turn_records.append(
        {
            "mover": col,
            "actions": actions,
            "resigned": bool(resigned),
            "manaDebtDiscards": capture.get("manaDebtDiscards", []),
            "turnSpellDraws": capture.get("turnSpellDraws", []),
            "post_turn_snapshot": _snapshot_python_board(game, board, include_units=not resigned),
        }
    )


def _make_case(
    case_id: int,
    seed: int,
    templates: dict,
    init_snap: dict,
    turns: list,
    game,
    board,
    *,
    points_to_win: int = 1,
    include_final_units: bool = True,
) -> dict:
    return {
        "case_id": case_id,
        "wave": 5,
        "seed": seed,
        "points_to_win": points_to_win,
        "advanced_necromancers": False,
        "necros": {"yellow": "basic", "blue": "basic"},
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board, include_units=include_final_units),
    }


def generate_targeted_edge_cases() -> list:
    """50+ deterministic stratified edge cases across all Wave-5 mechanics & Carbon M10."""
    from minions.rules import game as G
    from minions.rules.spells import make_card

    cases = []
    cid = 0

    def next_id():
        nonlocal cid
        v = cid
        cid += 1
        return v

    # ── Bucket 1: TAUNT (cases 0..4) ────────────────────────────────────────────
    # Case 0: Single & multi adjacent taunters, ranged minion forced onto taunter,
    # Necro exempt (normal attack & unholy_might), Cat 1c Cleave blocked, Flurry kill taunter frees non-taunter!
    game, board, templates = _setup_base_game(seed=95000, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "2,2")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "8,8")
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "3,3")        # flurry atk 5, rng 2
    board.units["ys"] = G.UnitInstance("ys", "haunt", "yellow", "4,4")        # ranged (rng 3)
    board.units["bz1"] = G.UnitInstance("bz1", "zombie", "blue", "3,2")       # adj to yn(2,2) & yc(3,3)
    board.units["bz2"] = G.UnitInstance("bz2", "zombie", "blue", "2,1")       # adj to yn(2,2) only
    board.units["bw"] = G.UnitInstance("bw", "void", "blue", "4,3")           # adj to yc(3,3) & ys(4,4), def 2
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "5,4")       # adj to ys(4,4), def 7
    board.mana["yellow"] = 4
    board.mana["blue"] = 4
    board.spells["yellow"] = [make_card("cleave"), make_card("unholy_might"), make_card("shield")]
    board.spells["blue"] = [make_card("taunt"), make_card("taunt"), make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    # Turn 0 (yellow): pass to blue so blue casts Taunt on bz1 & bw
    _finish_turn_py(game, board, "yellow", [], turns)
    # Turn 1 (blue): cast Taunt on bz1 and bw, reject Taunt on Necro bn
    acts = []
    c_t = _find_card(board, "blue", "taunt")
    _assert_py_reject(lambda: _cast_py(game, "blue", c_t["cardId"], {"targetId": "bn"}), "taunt necro")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "taunt", "target_hex": "8,8"}})
    _cast_py(game, "blue", c_t["cardId"], {"targetId": "bz1"})
    acts.append({"kind": "cast", "spell": "taunt", "target_hex": "3,2", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})
    c_t2 = _find_card(board, "blue", "taunt")
    _cast_py(game, "blue", c_t2["cardId"], {"targetId": "bw"})
    acts.append({"kind": "cast", "spell": "taunt", "target_hex": "4,3", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    # Turn 2 (yellow):
    acts = []
    # Ranged ys(4,4) is adj to taunting bw(4,3) -> attacking bg(5,4) REJECTED!
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "ys", "bg"), "ranged blocked by taunt")
    acts.append({"kind": "reject", "action": {"kind": "attack", "from_hex": "4,4", "to_hex": "5,4"}})
    # Necro yn(2,2) is adj to taunting bz1(3,2), yet CAN attack non-taunting bz2(2,1)!
    G.attack_unit(game, "yellow", 0, "yn", "bz2")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "2,1", "snapshot": _snapshot_python_board(game, board)})
    # yc(3,3) is adj to BOTH taunting bz1(3,2) and bw(4,3): can attack bz1 with AttackSplit(1) (kills def=1!)
    G.attack_unit(game, "yellow", 0, "yc", "bz1", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 1, "snapshot": _snapshot_python_board(game, board)})
    # yc(3,3) kills bw(4,3) with remaining flurry 2 -> frees ys(4,4) to attack bg(5,4)!
    G.attack_unit(game, "yellow", 0, "yc", "bw", amount=2)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "4,3", "dmg": 2})
    # Now ys(4,4) CAN legally attack bg(5,4)!
    G.attack_unit(game, "yellow", 0, "ys", "bg")
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "5,4", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95000, templates, init_snap, turns, game, board))

    # Case 1: Taunt blocks AttackSplit AND Cat 1c Cleave on non-taunter, allows Cleave on second taunter!
    game, board, templates = _setup_base_game(seed=95001, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "3,3")        # flurry atk 5, rng 2
    board.units["bt1"] = G.UnitInstance("bt1", "gargoyle", "blue", "3,2")     # def 7
    board.units["bt2"] = G.UnitInstance("bt2", "vampire", "blue", "4,3")      # def 5
    board.units["bo"] = G.UnitInstance("bo", "warg", "blue", "4,4")           # non-taunting adj to yc
    board.mana["blue"] = 3
    board.mana["yellow"] = 4
    board.spells["yellow"] = [make_card("cleave"), make_card("sunder"), make_card("shield")]
    board.spells["blue"] = [make_card("taunt"), make_card("taunt")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    for tid in ("bt1", "bt2"):
        c_t = _find_card(board, "blue", "taunt")
        _cast_py(game, "blue", c_t["cardId"], {"targetId": tid})
        acts.append({"kind": "cast", "spell": "taunt", "target_hex": board.units[tid].hex, "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Reject AttackSplit onto non-taunter bo(4,4)
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "yc", "bo", amount=1), "attack_split taunt")
    acts.append({"kind": "reject", "action": {"kind": "attack_split", "from_hex": "3,3", "to_hex": "4,4", "dmg": 1}})
    # Hit taunter bt1(3,2) with AttackSplit(1)
    G.attack_unit(game, "yellow", 0, "yc", "bt1", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 1})
    # Reject Cleave onto non-taunter bo(4,4)
    c_cl = _find_card(board, "yellow", "cleave")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yc", "targetId": "bo"}), "cleave taunt")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "4,4"}})
    # Accept Cleave onto second taunter bt2(4,3)!
    _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yc", "targetId": "bt2"})
    acts.append({"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "4,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95001, templates, init_snap, turns, game, board))

    # ── Bucket 2: STICKY + M2.4 STICKY+EARTHQUAKE (cases 2..4) ─────────────────
    # Case 2: Ground & flying minions pinned to speed=0, Necro exempt, Move & Cycle rejected,
    # Reposition works to plain hex, kill sticky enemy -> adjacent minion moves same turn!
    game, board, templates = _setup_base_game(seed=95002, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "2,2")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yg"] = G.UnitInstance("yg", "ghost", "yellow", "3,3")        # flying spd 2, adj to bs(3,2)
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "4,2")         # ground spd 3, adj to bs(3,2)
    board.units["ya"] = G.UnitInstance("ya", "vampire", "yellow", "4,3")      # adj to yg & yw & bs(3,2)
    board.units["bs"] = G.UnitInstance("bs", "zombie", "blue", "3,2")         # def 1, will get Sticky!
    board.mana["blue"] = 3
    board.mana["yellow"] = 4
    board.spells["yellow"] = [make_card("reposition"), make_card("shield")]
    board.spells["blue"] = [make_card("sticky")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    c_st = _find_card(board, "blue", "sticky")
    _cast_py(game, "blue", c_st["cardId"], {"targetId": "bs"})
    acts.append({"kind": "cast", "spell": "sticky", "target_hex": "3,2", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Flying yg(3,3) is pinned (speed=0) -> Move rejected!
    _assert_py_reject(lambda: G.move_unit(game, "yellow", 0, "yg", 3, 4), "flying sticky move")
    acts.append({"kind": "reject", "action": {"kind": "move", "from_hex": "3,3", "to_hex": "3,4"}})
    # Ground yw(4,2) is pinned (speed=0) -> Move rejected!
    _assert_py_reject(lambda: G.move_unit(game, "yellow", 0, "yw", 5, 2), "ground sticky move")
    acts.append({"kind": "reject", "action": {"kind": "move", "from_hex": "4,2", "to_hex": "5,2"}})
    # Cycle involving pinned yg(3,3) rejected!
    acts.append({"kind": "reject", "action": {"kind": "cycle", "cells": ["3,3", "4,3"]}})
    # Necro yn(2,2) adj to bs(3,2) is EXEMPT -> Move succeeds!
    G.move_unit(game, "yellow", 0, "yn", 1, 2)
    acts.append({"kind": "move", "from_hex": "2,2", "to_hex": "1,2"})
    # Reposition on pinned yg(3,3) -> (3,4) succeeds!
    c_rp = _find_card(board, "yellow", "reposition")
    _cast_py(game, "yellow", c_rp["cardId"], {"targetId": "yg", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "reposition", "target_hex": "3,3", "target2_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Kill sticky bs(3,2) with ya(4,3) -> immediately un-sticks yw(4,2)!
    G.attack_unit(game, "yellow", 0, "ya", "bs")
    acts.append({"kind": "attack", "from_hex": "4,3", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # Now yw(4,2) CAN move to (5,2) on the SAME turn!
    G.move_unit(game, "yellow", 0, "yw", 5, 2)
    acts.append({"kind": "move", "from_hex": "4,2", "to_hex": "5,2", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95002, templates, init_snap, turns, game, board))

    # Case 3 (M2.4): Spawning onto Earthquake adjacent to enemy Sticky REJECTED!
    # Also Repositioning sticky-pinned unit onto Earthquake REJECTED!
    game, board, templates = _setup_base_game(seed=95003, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "2,2")   # spawner! adj to (3,3) EQ & (2,1)
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "3,2")         # spd 3, adj to bs(4,3) & EQ(3,3)
    board.units["bs"] = G.UnitInstance("bs", "gargoyle", "blue", "4,3")       # adj to EQ(3,3) & yw(3,2)
    board.terrain["earthquake"] = "3,3"
    board.reinforcements["yellow"] = ["warg", "wraith"]
    board.mana["blue"] = 3
    board.mana["yellow"] = 4
    board.spells["yellow"] = [make_card("reposition"), make_card("shield")]
    board.spells["blue"] = [make_card("sticky")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    c_st = _find_card(board, "blue", "sticky")
    _cast_py(game, "blue", c_st["cardId"], {"targetId": "bs"})
    acts.append({"kind": "cast", "spell": "sticky", "target_hex": "4,3", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Reposition sticky-pinned yw(3,2) onto Earthquake(3,3) REJECTED (speed=0 < 2)!
    c_rp = _find_card(board, "yellow", "reposition")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_rp["cardId"], {"targetId": "yw", "q": 3, "r": 3}), "repo sticky onto EQ")
    acts.append({"kind": "reject", "action": {"kind": "cast2", "spell": "reposition", "target_hex": "3,2", "target2_hex": "3,3"}})
    # Enter PHASE_SPAWN: spawn warg (spd 3) AND wraith (flying spd 2) onto Earthquake(3,3) adj to Sticky bs(4,3) -> BOTH REJECTED!
    acts.append({"kind": "end_phase"})
    _assert_py_reject(lambda: G.spawn_reinforcement(game, "yellow", 0, None, "warg", 3, 3), "M2.4 warg EQ+sticky")
    acts.append({"kind": "reject", "action": {"kind": "spawn", "template_id": "warg", "at_hex": "3,3"}})
    _assert_py_reject(lambda: G.spawn_reinforcement(game, "yellow", 0, None, "wraith", 3, 3), "M2.4 flying wraith EQ+sticky")
    acts.append({"kind": "reject", "action": {"kind": "spawn", "template_id": "wraith", "at_hex": "3,3"}})
    # Spawning warg onto non-Earthquake plain hex (2,1) SUCCEEDS!
    G.spawn_reinforcement(game, "yellow", 0, None, "warg", 2, 1)
    acts.append({"kind": "spawn", "template_id": "warg", "at_hex": "2,1", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95003, templates, init_snap, turns, game, board))

    # ── Bucket 3: ABSORB (cases 4..7) ──────────────────────────────────────────
    # Case 4: 3x Absorb stacking, Flurry AttackSplit(1) vs default Attack, CriticalHit consumption,
    # ATTACKED -> Retreat legal after absorbed hit, Cat 1c Cleave/UnholyMight absorbed, Cat 1a Fester bypasses!
    game, board, templates = _setup_base_game(seed=95004, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "2,2")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "3,3")        # flurry atk 5
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "3,1")         # atk 1, adj to bg(3,2)
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "3,2")       # def 7, ward 1
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "4,3")        # def 5
    board.mana["blue"] = 5
    board.mana["yellow"] = 8
    board.spells["yellow"] = [
        make_card("critical_hit"),
        make_card("retreat"),
        make_card("cleave"),
        make_card("fester"),
        make_card("shield"),
    ]
    board.spells["blue"] = [
        make_card("absorb"),
        make_card("absorb"),
        make_card("absorb"),
        make_card("absorb"),  # 4th rejected by 3-banner cap!
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    for _ in range(3):
        c_a = _find_card(board, "blue", "absorb")
        _cast_py(game, "blue", c_a["cardId"], {"targetId": "bg"})
        acts.append({"kind": "cast", "spell": "absorb", "target_hex": "3,2", "mana_after": int(board.mana["blue"])})
    # 4th Absorb on bg rejected (banner_count == 3)!
    c_a4 = _find_card(board, "blue", "absorb")
    _assert_py_reject(lambda: _cast_py(game, "blue", c_a4["cardId"], {"targetId": "bg"}), "4th absorb cap")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "absorb", "target_hex": "3,2"}})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Cast CriticalHit on bg(3,2)
    c_cr = _find_card(board, "yellow", "critical_hit")
    _cast_py(game, "yellow", c_cr["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "critical_hit", "target_hex": "3,2", "mana_after": int(board.mana["yellow"])})
    # Hit 1: AttackSplit(1) from yc(3,3) -> pops Absorb 3->2, consumes CriticalHit 1->0, flurry rem 3->2, 0 dmg!
    G.attack_unit(game, "yellow", 0, "yc", "bg", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 1, "snapshot": _snapshot_python_board(game, board)})
    # Hit 2: Default Flurry Attack from yc(3,3) -> spends ALL remaining 2 flurry BEFORE Absorb (rem 2->0), pops Absorb 2->1, 0 dmg!
    G.attack_unit(game, "yellow", 0, "yc", "bg")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # Hit 3: Necro yn(2,2) `*` absorbed (Necro NOT exempt from Absorb!), pops Absorb 1->0!
    G.attack_unit(game, "yellow", 0, "yn", "bg")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # Now Absorb == 0: yw(3,1) deals 1 dmg to bg(3,2)!
    G.attack_unit(game, "yellow", 0, "yw", "bg")
    acts.append({"kind": "attack", "from_hex": "3,1", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # Retreat on yc(3,3) LEGAL because absorbed attacks still set ATTACKED!
    c_rt = _find_card(board, "yellow", "retreat")
    _cast_py(game, "yellow", c_rt["cardId"], {"targetId": "yc", "q": 3, "r": 4})
    acts.append({"kind": "cast2", "spell": "retreat", "target_hex": "3,3", "target2_hex": "3,4", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95004, templates, init_snap, turns, game, board))

    # Case 5: Cat 1a Fester/Unsummon bypass Absorb, Cat 1c Cleave & UnholyMight absorbed, 0-atk cannot pop Absorb!
    game, board, templates = _setup_base_game(seed=95005, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "2,2")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "3,3")         # atk 1
    board.units["yz"] = G.UnitInstance("yz", "zombie", "yellow", "2,4")       # will get FreezeRay -> 0 atk, adj to bv(2,3)
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "4,3")       # adj to yw, will have 2x Absorb
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "2,3")        # adj to yn & yw, will have 1x Absorb
    board.units["bz"] = G.UnitInstance("bz", "zombie", "blue", "1,1")         # adj to yn
    board.mana["blue"] = 6
    board.mana["yellow"] = 8
    board.spells["yellow"] = [
        make_card("cleave"),
        make_card("unholy_might"),
        make_card("fester"),
        make_card("unsummon"),
        make_card("shield"),
    ]
    board.spells["blue"] = [
        make_card("absorb"),
        make_card("absorb"),
        make_card("absorb"),
        make_card("freeze_ray"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    for tid in ("bg", "bg", "bv"):
        c_a = _find_card(board, "blue", "absorb")
        _cast_py(game, "blue", c_a["cardId"], {"targetId": tid})
        acts.append({"kind": "cast", "spell": "absorb", "target_hex": board.units[tid].hex, "mana_after": int(board.mana["blue"])})
    c_fr = _find_card(board, "blue", "freeze_ray")
    _cast_py(game, "blue", c_fr["cardId"], {"targetId": "yz"})
    acts.append({"kind": "cast", "spell": "freeze_ray", "target_hex": "2,4", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Frozen 0-atk yz(2,4) CANNOT pop Absorb on bv(2,3)!
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "yz", "bv"), "0-atk cannot pop absorb")
    acts.append({"kind": "reject", "action": {"kind": "attack", "from_hex": "2,4", "to_hex": "2,3"}})
    # yn(2,2) attacks bz(1,1) (unsummons bz), then UnholyMight on bv(2,3) -> ABSORBED! (bv keeps 0 dmg, absorb 1->0)
    G.attack_unit(game, "yellow", 0, "yn", "bz")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "1,1"})
    c_um = _find_card(board, "yellow", "unholy_might")
    _cast_py(game, "yellow", c_um["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "unholy_might", "target_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # yw(3,3) attacks bv(2,3) (deals 1 dmg now that bv absorb==0), then Cleave(yw, bg) -> ABSORBED (bg absorb 2->1)!
    G.attack_unit(game, "yellow", 0, "yw", "bv")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "2,3"})
    c_cl = _find_card(board, "yellow", "cleave")
    _cast_py(game, "yellow", c_cl["cardId"], {"sourceId": "yw", "targetId": "bg"})
    acts.append({"kind": "cast2", "spell": "cleave", "target_hex": "3,3", "target2_hex": "4,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Give bv a Fester & Unsummon check: bv is damaged; cast Fester -> 2 dmg, then Unsummon -> bounced!
    c_fe = _find_card(board, "yellow", "fester")
    _cast_py(game, "yellow", c_fe["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "fester", "target_hex": "2,3", "mana_after": int(board.mana["yellow"])})
    c_un = _find_card(board, "yellow", "unsummon")
    _cast_py(game, "yellow", c_un["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "unsummon", "target_hex": "2,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95005, templates, init_snap, turns, game, board))

    # ── Bucket 4: UNDYING + M2.1 ACTIVE-SIDE FLURRY (cases 6..9) ───────────────
    # Case 6: Undying lethal combat revival, strips friendly durations (Shield+Protection+Persistent+Taunt+Undying)
    # while KEEPING enemy debuffs (Weaken/ImpendingDoom); 2x Undying = still only 1 life;
    # Life 1 kill (strips Persistent dur) + Life 2 `*` unsummon; overkill no-carryover!
    game, board, templates = _setup_base_game(seed=95006, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "2,2")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ya"] = G.UnitInstance("ya", "wraith", "yellow", "3,3")       # atk 4
    board.units["yv"] = G.UnitInstance("yv", "void", "yellow", "3,1")         # `*`, adj to bw(3,2)
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "4,3")        # flurry atk 5
    board.units["bw"] = G.UnitInstance("bw", "haunt", "blue", "3,2")          # base def 2, !persistent, atk 2
    board.mana["blue"] = 8
    board.mana["yellow"] = 8
    board.spells["yellow"] = [make_card("weaken"), make_card("dismember"), make_card("shield")]
    board.spells["blue"] = [
        make_card("undying"),
        make_card("undying"),
        make_card("persistent"),
        make_card("protection"),
        make_card("taunt"),
        make_card("shield"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    # Turn 0 (yellow): weaken bw (atk 1->0)
    acts = []
    c_wk = _find_card(board, "yellow", "weaken")
    _cast_py(game, "yellow", c_wk["cardId"], {"targetId": "bw"})
    acts.append({"kind": "cast", "spell": "weaken", "target_hex": "3,2", "mana_after": int(board.mana["yellow"])})
    _finish_turn_py(game, board, "yellow", acts, turns)
    # Turn 1 (blue): stack 2x Undying + Taunt (=3 banners!) + Persistent + Protection on bw (def 2+3=5, pers=True)!
    acts = []
    for sp in ("undying", "undying", "taunt", "persistent", "protection"):
        c = _find_card(board, "blue", sp)
        _cast_py(game, "blue", c["cardId"], {"targetId": "bw"})
        acts.append({"kind": "cast", "spell": sp, "target_hex": "3,2", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    # Turn 2 (yellow):
    acts = []
    # Hit 1: ya(3,3) deals 4 dmg to bw(3,2) (4/5), then yc(4,3) deals 3 dmg -> overkill 7 >= 5!
    # Undying pops: revives with 0 dmg (NO overkill carryover!), strips ALL friendly durations
    # (2x Undying, Taunt, Persistent, Protection -> base def=2, !persistent, 0 banners!),
    # while KEEPING yellow's Weaken (wait: Weaken expired at start of yellow's turn 2! Let's check snapshot!)
    G.attack_unit(game, "yellow", 0, "ya", "bw")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,2"})
    G.attack_unit(game, "yellow", 0, "yc", "bw")
    acts.append({"kind": "attack", "from_hex": "4,3", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # Life 2: bw now has !persistent AND !undying (2x Undying gave ONLY 1 life!) -> yv `*` UNSUMMONS bw to blue reinf!
    G.attack_unit(game, "yellow", 0, "yv", "bw")
    acts.append({"kind": "attack", "from_hex": "3,1", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95006, templates, init_snap, turns, game, board))

    # Case 7 (M2.1 CRITICAL!): Active-side Flurry partial attack -> Undying + ImpendingDoom -> Exile
    # -> Undying revives in place KEEPING remaining Flurry AND friendly `spawn` grant!
    game, board, templates = _setup_base_game(seed=95007, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "3,3")        # flurry atk 5, def 3
    board.units["bg"] = G.UnitInstance("bg", "haunt", "blue", "3,2")          # def 2, atk 2 (chips yc 2/3!)
    board.mana["yellow"] = 6
    board.mana["blue"] = 6
    board.spells["yellow"] = [make_card("undying"), make_card("spawn"), make_card("shield")]
    board.spells["blue"] = [make_card("impending_doom"), make_card("weaken"), make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    # Turn 0 (yellow): pass to blue
    _finish_turn_py(game, board, "yellow", [], turns)
    # Turn 1 (blue): attack yc(3,3) with bg(3,2) for 2 dmg (2/3), cast ImpendingDoom & Weaken on yc!
    acts = []
    G.attack_unit(game, "blue", 0, "bg", "yc")
    acts.append({"kind": "attack", "from_hex": "3,2", "to_hex": "3,3"})
    c_id = _find_card(board, "blue", "impending_doom")
    _cast_py(game, "blue", c_id["cardId"], {"targetId": "yc"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "3,3", "mana_after": int(board.mana["blue"])})
    c_wk = _find_card(board, "blue", "weaken")
    _cast_py(game, "blue", c_wk["cardId"], {"targetId": "yc"})
    acts.append({"kind": "cast", "spell": "weaken", "target_hex": "3,3", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "blue", acts, turns)
    # Turn 2 (yellow): yc has atk 5-1=4 (flurry), ImpendingDoom, Weaken.
    # Cast Undying & Spawn (duration=False!) on yc; AttackSplit(1) on bg (flurry rem 4->3);
    # Exile yc -> leave-play doom converts Exile to _kill_unit -> Undying revives yc in place!
    # Verify: flurry_remaining is STILL 3 (NOT reset to 4!), Weaken KEPT, Spawn KEPT, Undying & Doom gone!
    acts = []
    c_un = _find_card(board, "yellow", "undying")
    _cast_py(game, "yellow", c_un["cardId"], {"targetId": "yc"})
    acts.append({"kind": "cast", "spell": "undying", "target_hex": "3,3", "mana_after": int(board.mana["yellow"])})
    c_sp = _find_card(board, "yellow", "spawn")
    _cast_py(game, "yellow", c_sp["cardId"], {"targetId": "yc"})
    acts.append({"kind": "cast", "spell": "spawn", "target_hex": "3,3", "mana_after": int(board.mana["yellow"])})
    G.attack_unit(game, "yellow", 0, "yc", "bg", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 1, "snapshot": _snapshot_python_board(game, board)})
    G.exile_unit(game, "yellow", 0, "yc")
    acts.append({"kind": "exile", "target_hex": "3,3", "snapshot": _snapshot_python_board(game, board)})
    # Reject spending 4 flurry (only 3 remaining!), accept spending 1!
    _assert_py_reject(lambda: G.attack_unit(game, "yellow", 0, "yc", "bg", amount=4), "M2.1 flurry over-spend after revive")
    acts.append({"kind": "reject", "action": {"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 4}})
    G.attack_unit(game, "yellow", 0, "yc", "bg", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 1, "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95007, templates, init_snap, turns, game, board))

    # ── Bucket 5: SOUL CATCHER + IMPENDING DOOM INTERACTIONS (cases 8..14) ─────
    # Case 8: SoulCatcher Cantrip +1M, lethal damage -> reinforcements ($0 rebate),
    # Raised Zombie -> reinforcements, SoulCatcher + Undying (SC wins!).
    game, board, templates = _setup_base_game(seed=95008, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["ya"] = G.UnitInstance("ya", "vampire", "yellow", "3,3")      # atk 4
    board.units["yb"] = G.UnitInstance("yb", "vampire", "yellow", "4,4")      # atk 4
    board.units["bw"] = G.UnitInstance("bw", "warg", "blue", "3,2")           # def 2, rebate 1
    board.units["bz"] = G.UnitInstance("bz", "zombie", "blue", "4,3")         # def 1, rebate 0
    board.mana["blue"] = 1
    board.mana["yellow"] = 4
    board.spells["blue"] = [make_card("soul_catcher"), make_card("soul_catcher"), make_card("undying")]
    board.spells["yellow"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    # SoulCatcher Cantrip +1M on bw (mana 1->2), then Undying (cost 1 -> mana 1), then SC on bz (mana 1->2)!
    c_sc1 = _find_card(board, "blue", "soul_catcher")
    _cast_py(game, "blue", c_sc1["cardId"], {"targetId": "bw"})
    acts.append({"kind": "cast", "spell": "soul_catcher", "target_hex": "3,2", "mana_after": int(board.mana["blue"])})
    c_u = _find_card(board, "blue", "undying")
    _cast_py(game, "blue", c_u["cardId"], {"targetId": "bw"})
    acts.append({"kind": "cast", "spell": "undying", "target_hex": "3,2", "mana_after": int(board.mana["blue"])})
    c_sc2 = _find_card(board, "blue", "soul_catcher")
    _cast_py(game, "blue", c_sc2["cardId"], {"targetId": "bz"})
    acts.append({"kind": "cast", "spell": "soul_catcher", "target_hex": "4,3", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Kill bw (SC + Undying -> SC wins, returns warg to blue reinf, $0 rebate!)
    G.attack_unit(game, "yellow", 0, "ya", "bw")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # Kill bz (SC -> returns zombie to blue reinf!)
    G.attack_unit(game, "yellow", 0, "yb", "bz")
    acts.append({"kind": "attack", "from_hex": "4,4", "to_hex": "4,3", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95008, templates, init_snap, turns, game, board))

    # Case 9 (M6.1): SoulCatcher(1) + 1x Doom + `*` -> reinforcements VS SoulCatcher(1) + 1x Doom + lethal dmg -> DEATH!
    # Also 2x SC + 1x Doom + lethal -> reinforcements, and 1x SC + 1x Undying + 1x Doom + lethal -> revives!
    game, board, templates = _setup_base_game(seed=95009, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw1"] = G.UnitInstance("yw1", "warg", "yellow", "2,2")       # atk 1
    board.units["yv1"] = G.UnitInstance("yv1", "void", "yellow", "3,1")       # `*`, adj to ba(3,2)
    board.units["ya1"] = G.UnitInstance("ya1", "wraith", "yellow", "4,2")     # atk 4
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "4,3")       # atk 1
    board.units["ba"] = G.UnitInstance("ba", "vampire", "blue", "3,2")        # def 5, adj to yw1/yv1/ya1 (SC1 + Doom + `*`)
    board.units["bb"] = G.UnitInstance("bb", "vampire", "blue", "5,3")        # def 5, adj to ya1/yw2 (SC1 + Doom + lethal)
    board.mana["blue"] = 5
    board.mana["yellow"] = 8
    board.spells["blue"] = [make_card("soul_catcher"), make_card("soul_catcher")]
    board.spells["yellow"] = [make_card("impending_doom"), make_card("impending_doom"), make_card("dismember")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    for tid in ("ba", "bb"):
        c_sc = _find_card(board, "blue", "soul_catcher")
        _cast_py(game, "blue", c_sc["cardId"], {"targetId": tid})
        acts.append({"kind": "cast", "spell": "soul_catcher", "target_hex": board.units[tid].hex, "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # Reject ImpendingDoom on undamaged ba!
    c_id = _find_card(board, "yellow", "impending_doom")
    _assert_py_reject(lambda: _cast_py(game, "yellow", c_id["cardId"], {"targetId": "ba"}), "doom undamaged")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "impending_doom", "target_hex": "3,2"}})
    # Chip ba(3,2) with yw1(2,2), cast ImpendingDoom, then `*` from yv1(2,3) -> BOUNCES to blue reinf (SC saves!)
    G.attack_unit(game, "yellow", 0, "yw1", "ba")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,2"})
    _cast_py(game, "yellow", c_id["cardId"], {"targetId": "ba"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "3,2", "mana_after": int(board.mana["yellow"])})
    G.attack_unit(game, "yellow", 0, "yv1", "ba")
    acts.append({"kind": "attack", "from_hex": "3,1", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # Chip bb(5,3) with yw2(4,3) (1/5), cast ImpendingDoom, then lethal hit ya1(4,2) (5/5) -> DIES (+rebate 2)!
    G.attack_unit(game, "yellow", 0, "yw2", "bb")
    acts.append({"kind": "attack", "from_hex": "4,3", "to_hex": "5,3"})
    c_id2 = _find_card(board, "yellow", "impending_doom")
    _cast_py(game, "yellow", c_id2["cardId"], {"targetId": "bb"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "5,3", "mana_after": int(board.mana["yellow"])})
    G.attack_unit(game, "yellow", 0, "ya1", "bb")
    acts.append({"kind": "attack", "from_hex": "4,2", "to_hex": "5,3", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95009, templates, init_snap, turns, game, board))

    # Case 10: 2x SC + 1x Doom combat survival AND 1x SC + 1x Undying + 1x Doom combat revival!
    game, board, templates = _setup_base_game(seed=95010, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw1"] = G.UnitInstance("yw1", "warg", "yellow", "2,2")       # atk 1
    board.units["ya1"] = G.UnitInstance("ya1", "wraith", "yellow", "3,3")     # atk 4
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "5,4")       # atk 1
    board.units["ya2"] = G.UnitInstance("ya2", "wraith", "yellow", "5,5")     # atk 4
    board.units["ba"] = G.UnitInstance("ba", "vampire", "blue", "3,2")        # def 5 (2x SC + 1x Doom)
    board.units["bb"] = G.UnitInstance("bb", "vampire", "blue", "6,5")        # def 5 (1x SC + 1x Undying + 1x Doom)
    board.mana["blue"] = 6
    board.mana["yellow"] = 6
    board.spells["blue"] = [
        make_card("soul_catcher"),
        make_card("soul_catcher"),
        make_card("soul_catcher"),
        make_card("undying"),
    ]
    board.spells["yellow"] = [
        make_card("impending_doom"),
        make_card("impending_doom"),
        make_card("shield"),
        make_card("shield"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    for tid, sp in (("ba", "soul_catcher"), ("ba", "soul_catcher"), ("bb", "soul_catcher"), ("bb", "undying")):
        c = _find_card(board, "blue", sp)
        _cast_py(game, "blue", c["cardId"], {"targetId": tid})
        acts.append({"kind": "cast", "spell": sp, "target_hex": board.units[tid].hex, "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    acts = []
    # ba: chip -> Doom -> lethal => 1st SC pops -> Doom clears & recurses -> 2nd SC pops -> REINFORCEMENTS!
    G.attack_unit(game, "yellow", 0, "yw1", "ba")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,2"})
    c1 = _find_card(board, "yellow", "impending_doom")
    _cast_py(game, "yellow", c1["cardId"], {"targetId": "ba"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "3,2", "mana_after": int(board.mana["yellow"])})
    G.attack_unit(game, "yellow", 0, "ya1", "ba")
    acts.append({"kind": "attack", "from_hex": "3,3", "to_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # bb: chip -> Doom -> lethal => SC pops -> Doom clears & recurses -> UNDYING REVIVES IN PLACE!
    G.attack_unit(game, "yellow", 0, "yw2", "bb")
    acts.append({"kind": "attack", "from_hex": "5,4", "to_hex": "6,5"})
    c2 = _find_card(board, "yellow", "impending_doom")
    _cast_py(game, "yellow", c2["cardId"], {"targetId": "bb"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "6,5", "mana_after": int(board.mana["yellow"])})
    G.attack_unit(game, "yellow", 0, "ya2", "bb")
    acts.append({"kind": "attack", "from_hex": "5,5", "to_hex": "6,5", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95010, templates, init_snap, turns, game, board))

    # Case 11: EOT ImpendingDoom: 1x Doom + 1x SC (SAVED!) vs 2x Doom + 1x SC (DIES!) vs 2x Doom + Undying (SAVED & 2nd expires!)
    game, board, templates = _setup_base_game(seed=95011, fixed_water=[], fixed_graveyards=[(3, 2), (5, 5), (7, 7)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw1"] = G.UnitInstance("yw1", "warg", "yellow", "2,2")
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "4,5")
    board.units["yw3"] = G.UnitInstance("yw3", "warg", "yellow", "6,7")
    board.units["ba"] = G.UnitInstance("ba", "vampire", "blue", "3,2")        # on graveyard! 1x Doom + 1x SC
    board.units["bb"] = G.UnitInstance("bb", "vampire", "blue", "5,5")        # on graveyard! 2x Doom + 1x SC
    board.units["bc"] = G.UnitInstance("bc", "vampire", "blue", "7,7")        # on graveyard! 2x Doom + Undying
    board.mana["yellow"] = 8
    board.mana["blue"] = 8
    board.spells["yellow"] = [make_card("impending_doom") for _ in range(5)]
    board.spells["blue"] = [make_card("soul_catcher"), make_card("soul_catcher"), make_card("undying")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    # Turn 0 (yellow): chip all three blue vampires and cast 1x Doom on ba, 2x on bb, 2x on bc!
    acts = []
    for att, tgt, cnt in (("yw1", "ba", 1), ("yw2", "bb", 2), ("yw3", "bc", 2)):
        G.attack_unit(game, "yellow", 0, att, tgt)
        acts.append({"kind": "attack", "from_hex": board.units[att].hex, "to_hex": board.units[tgt].hex})
        for _ in range(cnt):
            c = _find_card(board, "yellow", "impending_doom")
            _cast_py(game, "yellow", c["cardId"], {"targetId": tgt})
            acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": board.units[tgt].hex, "mana_after": int(board.mana["yellow"])})
    _finish_turn_py(game, board, "yellow", acts, turns)
    # Turn 1 (blue): cast 1x SC on ba, 1x SC on bb, 1x Undying on bc -> END TURN!
    # EOT:
    # - ba (1x Doom + 1x SC): pops 1 doom (0 left) -> SC SAVES to reinf! Vacates graveyard (3,2) before income!
    # - bb (2x Doom + 1x SC): pops 1 doom (1 left) -> SC sees remaining doom -> DIES (+2 rebate)! Vacates graveyard (5,5)!
    # - bc (2x Doom + Undying): pops 1 doom (1 left) -> Undying revives in place! Holds graveyard (7,7) for income!
    #   Then yellow start_turn_checks expires the 2nd doom on bc!
    acts = []
    for tid, sp in (("ba", "soul_catcher"), ("bb", "soul_catcher"), ("bc", "undying")):
        c = _find_card(board, "blue", sp)
        _cast_py(game, "blue", c["cardId"], {"targetId": tid})
        acts.append({"kind": "cast", "spell": sp, "target_hex": board.units[tid].hex, "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    # Turn 2 (yellow): verify bc still alive with 0 banners & 0 doom!
    _finish_turn_py(game, board, "yellow", [], turns)
    cases.append(_make_case(next_id(), 95011, templates, init_snap, turns, game, board))

    # Case 12 (M2.3): Resign with doomed unit on graveyard in points_to_win=2!
    game, board, templates = _setup_base_game(
        seed=95012, fixed_water=[], fixed_graveyards=[(3, 2), (9, 0)], points_to_win=2
    )
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")         # atk 1
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "3,2")        # on graveyard! rebate 2
    board.mana["yellow"] = 4
    board.mana["blue"] = 2
    board.spells["yellow"] = [make_card("impending_doom")]
    board.spells["blue"] = [make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    G.attack_unit(game, "yellow", 0, "yw", "bv")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,2"})
    c_id = _find_card(board, "yellow", "impending_doom")
    _cast_py(game, "yellow", c_id["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "3,2", "mana_after": int(board.mana["yellow"])})
    _finish_turn_py(game, board, "yellow", acts, turns)
    # Turn 1 (blue): RESIGNS while doomed bv stands on graveyard (3,2)!
    # EOT doom fires FIRST -> bv dies (+2 rebate), vacates graveyard (3,2) BEFORE income (+2 base, 0 gy)!
    _finish_turn_py(game, board, "blue", [], turns, resigned=True)
    cases.append(_make_case(next_id(), 95012, templates, init_snap, turns, game, board, points_to_win=2, include_final_units=False))

    # Case 13: Blink + Doom, Exile + Doom, Exile + Doom + SoulCatcher, Blink + Doom + Undying!
    game, board, templates = _setup_base_game(seed=95013, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw1"] = G.UnitInstance("yw1", "warg", "yellow", "2,2")
    board.units["yw2"] = G.UnitInstance("yw2", "warg", "yellow", "4,4")
    board.units["yw3"] = G.UnitInstance("yw3", "warg", "yellow", "6,6")
    board.units["b1"] = G.UnitInstance("b1", "haunt", "blue", "3,2")          # blink! def 2, rebate 1
    board.units["b2"] = G.UnitInstance("b2", "vampire", "blue", "5,4")        # exile + doom + SC -> reinf!
    board.units["b3"] = G.UnitInstance("b3", "haunt", "blue", "7,6")          # blink + doom + Undying -> stays on board!
    board.mana["yellow"] = 8
    board.mana["blue"] = 8
    board.spells["yellow"] = [make_card("impending_doom") for _ in range(3)]
    board.spells["blue"] = [make_card("soul_catcher"), make_card("undying")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    acts = []
    for att, tgt in (("yw1", "b1"), ("yw2", "b2"), ("yw3", "b3")):
        G.attack_unit(game, "yellow", 0, att, tgt)
        acts.append({"kind": "attack", "from_hex": board.units[att].hex, "to_hex": board.units[tgt].hex})
        c = _find_card(board, "yellow", "impending_doom")
        _cast_py(game, "yellow", c["cardId"], {"targetId": tgt})
        acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": board.units[tgt].hex, "mana_after": int(board.mana["yellow"])})
    _finish_turn_py(game, board, "yellow", acts, turns)
    # Turn 1 (blue):
    acts = []
    c_sc = _find_card(board, "blue", "soul_catcher")
    _cast_py(game, "blue", c_sc["cardId"], {"targetId": "b2"})
    acts.append({"kind": "cast", "spell": "soul_catcher", "target_hex": "5,4", "mana_after": int(board.mana["blue"])})
    c_un = _find_card(board, "blue", "undying")
    _cast_py(game, "blue", c_un["cardId"], {"targetId": "b3"})
    acts.append({"kind": "cast", "spell": "undying", "target_hex": "7,6", "mana_after": int(board.mana["blue"])})
    # Blink b1 (doomed, no SC/Undying) -> DIES with rebate instead of returning to reinf!
    G.blink_unit(game, "blue", 0, "b1")
    acts.append({"kind": "exile", "target_hex": "3,2", "snapshot": _snapshot_python_board(game, board)})
    # Exile b2 (doomed + SC) -> leave-play doom strips doom -> SC returns b2 to blue reinf!
    G.exile_unit(game, "blue", 0, "b2")
    acts.append({"kind": "exile", "target_hex": "5,4", "snapshot": _snapshot_python_board(game, board)})
    # Blink b3 (doomed + Undying) -> leave-play doom strips doom -> Undying revives b3 ON BOARD!
    G.blink_unit(game, "blue", 0, "b3")
    acts.append({"kind": "exile", "target_hex": "7,6", "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "blue", acts, turns)
    cases.append(_make_case(next_id(), 95013, templates, init_snap, turns, game, board))

    # ── Bucket 6: 3-BANNER CAP, M6.1 POST-ABSORB DOOM, M4 3x DOOM, REPEAT NON-BOUNCE (cases 14..16) ──
    # Case 14: 2x Absorb + 1x SC (=3 banners) -> ImpendingDoom REJECTED; pop 1 Absorb -> ImpendingDoom LEGAL!
    # Also 3x ImpendingDoom blocks Undying/SC next turn! Repeat does NOT bounce Wave-5 duration spells!
    game, board, templates = _setup_base_game(seed=95014, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yc"] = G.UnitInstance("yc", "wight", "yellow", "3,3")        # flurry atk 5
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "5,4")         # atk 1
    board.units["bg"] = G.UnitInstance("bg", "gargoyle", "blue", "3,2")       # def 7, ward 1
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "5,5")        # def 5 (gets 3x Doom!)
    board.mana["blue"] = 8
    board.mana["yellow"] = 10
    board.spells["blue"] = [
        make_card("absorb"),
        make_card("absorb"),
        make_card("soul_catcher"),
        make_card("undying"),
        make_card("taunt"),
    ]
    board.spells["yellow"] = [
        make_card("mana_well"),
        make_card("repeat"),
        make_card("taunt"),
        make_card("impending_doom"),
        make_card("impending_doom"),
        make_card("impending_doom"),
        make_card("impending_doom"),
        make_card("fester"),
    ]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    # Blue puts 2x Absorb + 1x SC on bg (=3 banners!)
    for sp in ("absorb", "absorb", "soul_catcher"):
        c = _find_card(board, "blue", sp)
        _cast_py(game, "blue", c["cardId"], {"targetId": "bg"})
        acts.append({"kind": "cast", "spell": sp, "target_hex": "3,2", "mana_after": int(board.mana["blue"])})
    _finish_turn_py(game, board, "blue", acts, turns)
    # Turn 2 (yellow):
    acts = []
    # Cast ManaWell so yellow has inf_mana for Repeat + Taunt + 4x ImpendingDoom!
    c_mw = _find_card(board, "yellow", "mana_well")
    _cast_py(game, "yellow", c_mw["cardId"], {})
    acts.append({"kind": "cast", "spell": "mana_well", "mana_after": int(board.mana["yellow"])})
    # Cast Repeat, then Taunt (duration=True -> Repeat stays armed & Taunt card IS consumed!)
    c_rp = _find_card(board, "yellow", "repeat")
    _cast_py(game, "yellow", c_rp["cardId"], {})
    acts.append({"kind": "cast", "spell": "repeat", "mana_after": int(board.mana["yellow"])})
    c_ta = _find_card(board, "yellow", "taunt")
    _cast_py(game, "yellow", c_ta["cardId"], {"targetId": "yc"})
    acts.append({"kind": "cast", "spell": "taunt", "target_hex": "3,3", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    # Pop BOTH Absorbs on bg(3,2) with AttackSplit(1) x2, then deal 1 dmg -> bg now has banner_count=1 (only SC), dmg=1!
    G.attack_unit(game, "yellow", 0, "yc", "bg", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 1})
    G.attack_unit(game, "yellow", 0, "yc", "bg", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 1})
    G.attack_unit(game, "yellow", 0, "yc", "bg", amount=1)
    acts.append({"kind": "attack_split", "from_hex": "3,3", "to_hex": "3,2", "dmg": 1, "snapshot": _snapshot_python_board(game, board)})
    # Now ImpendingDoom on bg(3,2) is LEGAL (pays 1 + ward 1 = 2)!
    c_id0 = _find_card(board, "yellow", "impending_doom")
    _cast_py(game, "yellow", c_id0["cardId"], {"targetId": "bg"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "3,2", "mana_after": int(board.mana["yellow"])})
    # Chip bv(5,5) and stack 3x ImpendingDoom on bv!
    G.attack_unit(game, "yellow", 0, "yw", "bv")
    acts.append({"kind": "attack", "from_hex": "5,4", "to_hex": "5,5"})
    for _ in range(3):
        c_id = _find_card(board, "yellow", "impending_doom")
        _cast_py(game, "yellow", c_id["cardId"], {"targetId": "bv"})
        acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "5,5", "mana_after": int(board.mana["yellow"])})
    _finish_turn_py(game, board, "yellow", acts, turns)
    # Turn 3 (blue): bv has 3x ImpendingDoom -> Undying & Taunt on bv REJECTED by 3-banner cap!
    acts = []
    c_u = _find_card(board, "blue", "undying")
    _assert_py_reject(lambda: _cast_py(game, "blue", c_u["cardId"], {"targetId": "bv"}), "M4: 3x doom blocks undying")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "undying", "target_hex": "5,5"}})
    c_t = _find_card(board, "blue", "taunt")
    _assert_py_reject(lambda: _cast_py(game, "blue", c_t["cardId"], {"targetId": "bv"}), "M4: 3x doom blocks taunt")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "taunt", "target_hex": "5,5"}})
    _finish_turn_py(game, board, "blue", acts, turns)
    cases.append(_make_case(next_id(), 95014, templates, init_snap, turns, game, board))

    # Case 15: Duplicate friendly banners (`2x taunt + lesser_spawn = 3`, `2x taunt + 1x doom = 3`) & Undying pop frees banner slots!
    game, board, templates = _setup_base_game(seed=95015, fixed_water=[], fixed_graveyards=[(0, 9), (9, 0)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    board.units["yw"] = G.UnitInstance("yw", "warg", "yellow", "2,2")         # atk 1
    board.units["ya"] = G.UnitInstance("ya", "vampire", "yellow", "3,3")      # atk 4
    board.units["bv"] = G.UnitInstance("bv", "vampire", "blue", "3,2")        # def 5
    board.mana["blue"] = 6
    board.mana["yellow"] = 8
    board.spells["blue"] = [
        make_card("taunt"),
        make_card("taunt"),
        make_card("lesser_spawn"),
        make_card("undying"),
        make_card("shield"),
    ]
    board.spells["yellow"] = [make_card("impending_doom"), make_card("fester"), make_card("shield")]
    init_snap = _snapshot_python_board(game, board)
    turns = []
    _finish_turn_py(game, board, "yellow", [], turns)
    acts = []
    # Blue puts 2x Taunt + LesserSpawn (=3 banners!) on bv -> Undying REJECTED!
    for sp in ("taunt", "taunt", "lesser_spawn"):
        c = _find_card(board, "blue", sp)
        _cast_py(game, "blue", c["cardId"], {"targetId": "bv"})
        acts.append({"kind": "cast", "spell": sp, "target_hex": "3,2", "mana_after": int(board.mana["blue"])})
    c_un = _find_card(board, "blue", "undying")
    _assert_py_reject(lambda: _cast_py(game, "blue", c_un["cardId"], {"targetId": "bv"}), "2x taunt + lesser_spawn blocks 4th")
    acts.append({"kind": "reject", "action": {"kind": "cast", "spell": "undying", "target_hex": "3,2"}})
    # Also cast Shield on bv (M2.2: Shield must not clobber FRIENDLY_DUP_MASK!)
    c_sh = _find_card(board, "blue", "shield")
    _cast_py(game, "blue", c_sh["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "shield", "target_hex": "3,2", "mana_after": int(board.mana["blue"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "blue", acts, turns)
    # Turn 2 (yellow): LesserSpawn expired at blue EOT -> bv now has 2x Taunt (=2 banners), Shield (def 10, ward 1)!
    # Chip bv with yw(2,2) -> cast ImpendingDoom (=3rd banner, pays 1+1=2) -> LEGAL!
    acts = []
    G.attack_unit(game, "yellow", 0, "yw", "bv")
    acts.append({"kind": "attack", "from_hex": "2,2", "to_hex": "3,2"})
    c_id = _find_card(board, "yellow", "impending_doom")
    _cast_py(game, "yellow", c_id["cardId"], {"targetId": "bv"})
    acts.append({"kind": "cast", "spell": "impending_doom", "target_hex": "3,2", "mana_after": int(board.mana["yellow"]), "snapshot": _snapshot_python_board(game, board)})
    _finish_turn_py(game, board, "yellow", acts, turns)
    cases.append(_make_case(next_id(), 95015, templates, init_snap, turns, game, board))

    # ── Bucket 7: 35 Stratified Focused Wave-5 Micro-Scenarios (cases 16..50) ───
    # Ensures >= 50 deterministic targeted cases covering combinations of all 6 Wave-5 spells!
    rng_s = random.Random(20261215)
    for idx_s in range(35):
        mode = idx_s % 7  # 0:taunt, 1:sticky, 2:absorb, 3:undying, 4:sc, 5:doom, 6:mix
        cases.append(_generate_stratified_w5_case(next_id(), rng_s, mode))

    return cases


def _generate_stratified_w5_case(case_id: int, rng: random.Random, mode: int) -> dict:
    """Generate a compact 3-turn Wave-5 stress case biased strongly toward `mode`."""
    from minions.rules import game as G
    from minions.rules.spells import make_card

    seed = rng.randrange(1, 1 << 30)
    game, board, templates = _setup_base_game(seed=seed, fixed_water=[(0, 5), (9, 4)], fixed_graveyards=[(2, 3), (7, 6)])
    board.units.clear()
    board.units["yn"] = G.UnitInstance("yn", "necromancer", "yellow", "0,0")
    board.units["bn"] = G.UnitInstance("bn", "necromancer", "blue", "9,9")
    coords_y = ["3,3", "3,4", "2,3", "4,4"]
    coords_b = ["4,3", "3,2", "5,4", "2,2"]
    pool_y = ["wight", "cerberus", "void", "vampire", "warg", "ghost", "sorcerer", "haunt", "wraith"]
    pool_b = ["gargoyle", "vampire", "warg", "ghost", "haunt", "zombie", "cerberus", "wraith"]
    for i, hx in enumerate(coords_y):
        tid = rng.choice(pool_y)
        board.units[f"y{i}"] = G.UnitInstance(f"y{i}", tid, "yellow", hx)
    for i, hx in enumerate(coords_b):
        tid = rng.choice(pool_b)
        board.units[f"b{i}"] = G.UnitInstance(f"b{i}", tid, "blue", hx)

    mode_spells = {
        0: ("taunt", "cleave", "sunder", "shield"),
        1: ("sticky", "earthquake", "reposition", "portal"),
        2: ("absorb", "critical_hit", "cleave", "fester", "retreat"),
        3: ("undying", "shield", "persistent", "impending_doom", "weaken"),
        4: ("soul_catcher", "undying", "impending_doom", "dismember"),
        5: ("impending_doom", "soul_catcher", "undying", "unsummon", "into_the_void"),
        6: ("taunt", "sticky", "absorb", "undying", "soul_catcher", "impending_doom"),
    }[mode]

    board.mana["yellow"] = rng.randint(4, 8)
    board.mana["blue"] = rng.randint(4, 8)
    board.spells["yellow"] = [make_card(rng.choice(mode_spells)) for _ in range(5)] + [make_card(rng.choice(WAVE5_NEW_NAMES))]
    board.spells["blue"] = [make_card(rng.choice(mode_spells)) for _ in range(5)] + [make_card(rng.choice(WAVE5_NEW_NAMES))]
    board.reinforcements["yellow"] = ["warg", "ghost"]
    board.reinforcements["blue"] = ["warg", "ghost"]
    init_snap = _snapshot_python_board(game, board)
    turns = []

    for _ in range(3):
        if game.winner:
            break
        col = game.turn
        actions = _play_random_w5_turn(game, board, col, rng)
        _finish_turn_py(game, board, col, actions, turns)

    return _make_case(case_id, seed, templates, init_snap, turns, game, board)


def _play_random_w5_turn(game, board, col: str, rng: random.Random) -> list:
    from minions.rules import game as G

    opp = "blue" if col == "yellow" else "yellow"
    actions = []
    water_set = {f"{h.q},{h.r}" for h in board.map.water}
    gy_set = {f"{h.q},{h.r}" for h in board.map.graveyards}

    def try_spell_step():
        if not board.spells[col]:
            return
        card = rng.choice(board.spells[col])
        sp = card["spellId"]
        f_min = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
        f_all = [u for u in board.units.values() if u.team == col]
        e_min = [u for u in board.units.values() if u.team == opp and u.template_id != "necromancer"]
        all_u = list(board.units.values())
        occ = {u.hex for u in all_u}

        # Occasional voluntary discard of non-cantrip
        if rng.random() < 0.08:
            from minions.rules.spells import SPELLS
            if not SPELLS[sp].cantrip:
                G.apply_action(
                    game,
                    col,
                    "discard_spell",
                    {"board": 0, "cardId": card["cardId"]},
                    clear_redo=False,
                    record_undo=False,
                    ai_version=None,
                )
                actions.append({"kind": "discard", "spell": sp})
                return

        if sp in ("drain", "mana_well", "repeat"):
            try:
                _cast_py(game, col, card["cardId"], {})
                actions.append({"kind": "cast", "spell": sp, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp}})
            return

        if sp in FRIENDLY_DUR_NAMES:
            pool = f_min if (f_min and rng.random() < 0.90) else f_all
            if not pool:
                return
            tgt = rng.choice(pool)
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
            return

        if sp in ENEMY_DUR_NAMES or sp in CAT1A_NAMES or sp in CAT1B_NAMES or sp == "impending_doom":
            if not e_min:
                return
            if sp in CAT1A_NAMES or sp == "impending_doom":
                dmgd = [u for u in e_min if u.damage > 0]
                tgt = rng.choice(dmgd) if (dmgd and rng.random() < 0.85) else rng.choice(e_min)
            else:
                tgt = rng.choice(e_min)
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
            return

        if sp == "unholy_might":
            necro = next((u for u in f_all if u.template_id == "necromancer"), None)
            if not necro or not e_min:
                return
            adj = [e for e in e_min if _hex_dist(necro.hex, e.hex) <= 1]
            tgt = rng.choice(adj) if (adj and rng.random() < 0.85) else rng.choice(e_min)
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
            return

        if sp in CAT1C_MINION_NAMES:
            if not f_min or not e_min:
                return
            atkd = [u for u in f_min if u.attacked]
            src = rng.choice(atkd) if (atkd and rng.random() < 0.90) else rng.choice(f_min)
            in_r = [e for e in e_min if _hex_dist(src.hex, e.hex) <= int(game.unit_stats(src)["range"])]
            tgt = rng.choice(in_r) if (in_r and rng.random() < 0.85) else rng.choice(e_min)
            try:
                _cast_py(game, col, card["cardId"], {"sourceId": src.id, "targetId": tgt.id})
                actions.append({"kind": "cast2", "spell": sp, "target_hex": src.hex, "target2_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp, "target_hex": src.hex, "target2_hex": tgt.hex}})
            return

        if sp == "normalize":
            active_t = [hx for hx in board.terrain.values() if hx is not None]
            if not active_t:
                return
            dst = rng.choice(active_t)
            q, r = map(int, dst.split(","))
            try:
                _cast_py(game, col, card["cardId"], {"q": q, "r": r})
                actions.append({"kind": "cast", "spell": "normalize", "target_hex": dst, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": "normalize", "target_hex": dst}})
            return

        if sp == "blockade":
            ready = [u for u in f_all if not u.exhausted]
            if not ready:
                return
            anchor = rng.choice(ready)
            nbrs = _hex_neighbors(anchor.hex)
            t_set = {hx for hx in board.terrain.values() if hx is not None}
            blk_set = set(board.blockades["yellow"]) | set(board.blockades["blue"])
            good = [h for h in nbrs if h not in occ and h not in water_set and h not in gy_set and h not in t_set and h not in blk_set]
            dst = rng.choice(good) if (good and rng.random() < 0.80) else rng.choice(nbrs)
            q, r = map(int, dst.split(","))
            try:
                _cast_py(game, col, card["cardId"], {"q": q, "r": r})
                actions.append({"kind": "cast", "spell": "blockade", "target_hex": dst, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": "blockade", "target_hex": dst}})
            return

        if sp in TERRAIN_SPELLS:
            ready = [u for u in f_all if not u.exhausted]
            if not ready:
                return
            anchor = rng.choice(ready)
            nbrs = _hex_neighbors(anchor.hex)
            t_set = {hx for hx in board.terrain.values() if hx is not None}
            good = [h for h in nbrs if h not in occ and h not in water_set and h not in gy_set and h not in t_set]
            dst = rng.choice(good) if (good and rng.random() < 0.80) else rng.choice(nbrs)
            q, r = map(int, dst.split(","))
            try:
                _cast_py(game, col, card["cardId"], {"targetId": anchor.id, "q": q, "r": r})
                actions.append({"kind": "cast2", "spell": sp, "target_hex": anchor.hex, "target2_hex": dst, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp, "target_hex": anchor.hex, "target2_hex": dst}})
            return

        if sp == "terraform":
            ready = [u for u in all_u if not u.exhausted]
            if not ready:
                return
            anchor = rng.choice(ready)
            nbrs = _hex_neighbors(anchor.hex)
            t_set = {hx for hx in board.terrain.values() if hx is not None}
            good = [h for h in nbrs if h not in occ and h not in water_set and h not in gy_set and h not in t_set]
            dst = rng.choice(good) if (good and rng.random() < 0.80) else rng.choice(nbrs)
            t_name = rng.choice(TERRAIN_SPELLS)
            q, r = map(int, dst.split(","))
            try:
                _cast_py(game, col, card["cardId"], {"targetId": anchor.id, "terrain": t_name, "q": q, "r": r})
                actions.append({"kind": "cast3", "spell": "terraform", "target_hex": anchor.hex, "target2_hex": dst, "terrain": t_name, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast3", "spell": "terraform", "target_hex": anchor.hex, "target2_hex": dst, "terrain": t_name}})
            return

        if sp in ("spawn", "lesser_spawn", "farspawn"):
            pool = f_all if sp == "farspawn" else f_min
            ready = [u for u in pool if not u.exhausted]
            if not pool:
                return
            tgt = rng.choice(ready) if (ready and rng.random() < 0.85) else rng.choice(pool)
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id})
                actions.append({"kind": "cast", "spell": sp, "target_hex": tgt.hex, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast", "spell": sp, "target_hex": tgt.hex}})
            return

        if sp in ("reposition", "retreat"):
            if not f_min:
                return
            cands = [u for u in f_min if (sp == "reposition" or u.attacked)]
            tgt = rng.choice(cands) if cands else rng.choice(f_min)
            nbrs = [h for h in _hex_neighbors(tgt.hex) if h not in occ]
            if not nbrs:
                return
            dst = rng.choice(nbrs)
            q, r = map(int, dst.split(","))
            shx = tgt.hex
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id, "q": q, "r": r})
                actions.append({"kind": "cast2", "spell": sp, "target_hex": shx, "target2_hex": dst, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": sp, "target_hex": shx, "target2_hex": dst}})
            return

        if sp == "portal":
            if len(f_min) < 2:
                return
            u1, u2 = rng.sample(f_min, 2)
            h1, h2 = u1.hex, u2.hex
            try:
                _cast_py(game, col, card["cardId"], {"targetId": u1.id, "otherTargetId": u2.id})
                actions.append({"kind": "cast2", "spell": "portal", "target_hex": h1, "target2_hex": h2, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": "portal", "target_hex": h1, "target2_hex": h2}})
            return

        if sp == "raise_zombie":
            if not f_min:
                return
            ready = [u for u in f_min if not u.exhausted]
            tgt = rng.choice(ready) if ready else rng.choice(f_min)
            has_far = any(e.farspawn for e in tgt.effects)
            ball = [h for h in _hex_ball(tgt.hex, 2 if has_far else 1) if h not in occ]
            if not ball:
                return
            dst = rng.choice(ball)
            q, r = map(int, dst.split(","))
            try:
                _cast_py(game, col, card["cardId"], {"targetId": tgt.id, "q": q, "r": r})
                actions.append({"kind": "cast2", "spell": "raise_zombie", "target_hex": tgt.hex, "target2_hex": dst, "mana_after": int(board.mana[col])})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "cast2", "spell": "raise_zombie", "target_hex": tgt.hex, "target2_hex": dst}})

    # 1. Pre-attack spell step
    for _ in range(rng.randint(1, 2)):
        try_spell_step()

    # 2. Optional move (also tests Sticky rejections!)
    f_movers = [u for u in board.units.values() if u.team == col and not u.moved and not u.exhausted]
    if f_movers and rng.random() < 0.70:
        u = rng.choice(f_movers)
        st = game.unit_stats(u)
        occ = {x.hex for x in board.units.values()}
        rad = max(1, int(st["speed"]))  # probe dist 1 even when sticky speed==0 to test rejection!
        ball = [h for h in _hex_ball(u.hex, rad) if h not in occ]
        if ball:
            dst = rng.choice(ball)
            q, r = map(int, dst.split(","))
            src = u.hex
            try:
                G.move_unit(game, col, 0, u.id, q, r)
                actions.append({"kind": "move", "from_hex": src, "to_hex": dst})
            except G.RuleError:
                actions.append({"kind": "reject", "action": {"kind": "move", "from_hex": src, "to_hex": dst}})

    # 3. 1-3 attacks (probing Taunt, Absorb, Undying, SoulCatcher, Flurry split, stars)
    for _ in range(rng.randint(1, 3)):
        f_att = [u for u in board.units.values() if u.team == col and not u.exhausted]
        rng.shuffle(f_att)
        e_min = [u for u in board.units.values() if u.team == opp and u.template_id != "necromancer"]
        did_atk = False
        for att in f_att:
            st = game.unit_stats(att)
            if st["attack"] == 0 or (st["lumbering"] and att.moved):
                continue
            if isinstance(st["attack"], str):
                max_stars = {"*": 1, "**": 2, "***": 3}[st["attack"]]
                rem_s = max_stars if att.star_attacks_remaining is None else att.star_attacks_remaining
                if rem_s <= 0:
                    continue
            elif st["flurry"]:
                rem_f = int(st["attack"]) if att.flurry_remaining is None else att.flurry_remaining
                if rem_f <= 0:
                    continue
            elif att.attacked:
                continue
            in_rng = [e for e in e_min if _hex_dist(att.hex, e.hex) <= int(st["range"])]
            if not in_rng:
                continue
            victim = rng.choice(in_rng)
            a_hex, v_hex = att.hex, victim.hex
            if st["flurry"] and isinstance(st["attack"], int) and rng.random() < 0.55:
                rem_f = int(st["attack"]) if att.flurry_remaining is None else att.flurry_remaining
                amt = rng.randint(1, rem_f)
                try:
                    G.attack_unit(game, col, 0, att.id, victim.id, amount=amt)
                    actions.append({"kind": "attack_split", "from_hex": a_hex, "to_hex": v_hex, "dmg": amt})
                    did_atk = True
                    break
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "attack_split", "from_hex": a_hex, "to_hex": v_hex, "dmg": amt}})
            else:
                try:
                    G.attack_unit(game, col, 0, att.id, victim.id)
                    actions.append({"kind": "attack", "from_hex": a_hex, "to_hex": v_hex})
                    did_atk = True
                    break
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "attack", "from_hex": a_hex, "to_hex": v_hex}})
        if not did_atk:
            break

    # 4. 2-4 post-attack spell casts (triggers ImpendingDoom on damaged enemies + friendly banners!)
    for _ in range(rng.randint(2, 4)):
        try_spell_step()

    # 5. Optional buy
    if rng.random() < 0.25:
        tid = rng.choice(("zombie",) + tuple(t for t in ROSTER_IDS if t in game.unit_catalog))
        if (tid == "zombie" or tid in game.teams[col].researched) and game.teams[col].souls >= game.template(tid).cost:
            G.buy_reinforcement(game, col, 0, tid)
            actions.append({"kind": "buy", "template_id": tid})

    # 6. Optional exile / blink (triggers leave-play ImpendingDoom + Undying/SC!)
    f_min_ex = [u for u in board.units.values() if u.team == col and u.template_id != "necromancer"]
    if len(f_min_ex) >= 2 and rng.random() < 0.22:
        u_ex = rng.choice(f_min_ex)
        hx = u_ex.hex
        if game.unit_stats(u_ex)["blink"] and not u_ex.exhausted:
            G.blink_unit(game, col, 0, u_ex.id)
        else:
            G.exile_unit(game, col, 0, u_ex.id)
        actions.append({"kind": "exile", "target_hex": hx})

    # 7. PHASE_SPAWN (if not spawn_locked)
    if not board.spawn_locked.get(col, False):
        actions.append({"kind": "end_phase"})
        try_spell_step()
        if board.reinforcements[col]:
            tid = rng.choice(board.reinforcements[col])
            occ = {u.hex for u in board.units.values()}
            cand_hexes = set()
            for u in board.units.values():
                if u.team != col or u.exhausted:
                    continue
                if game.unit_stats(u)["spawn"]:
                    cand_hexes.update(_hex_neighbors(u.hex))
                for eff in u.effects:
                    if eff.farspawn:
                        cand_hexes.update(_hex_ball(u.hex, 2))
                    elif eff.lesser_spawn:
                        cand_hexes.update(_hex_neighbors(u.hex))
            cand_list = sorted(h for h in cand_hexes if h not in occ)
            if cand_list:
                dst = rng.choice(cand_list)
                q, r = map(int, dst.split(","))
                try:
                    G.spawn_reinforcement(game, col, 0, None, tid, q, r)
                    actions.append({"kind": "spawn", "template_id": tid, "at_hex": dst})
                except G.RuleError:
                    actions.append({"kind": "reject", "action": {"kind": "spawn", "template_id": tid, "at_hex": dst}})
        try_spell_step()

    return actions


def generate_random_wave5_case(case_id: int, rng: random.Random) -> dict:
    """Generate a randomized 3-4 turn Wave-5 differential case across all 41 spells."""
    from minions.rules import game as G
    from minions.rules.spells import make_card

    seed = rng.randrange(1, 1 << 30)
    use_adv_necro = rng.random() < 0.25
    game, board, templates = _setup_base_game(seed=seed, adv_necro=use_adv_necro)
    necro_setup = {"yellow": "basic", "blue": "basic"}
    if use_adv_necro:
        adv_choices = ("basic", "mana", "army", "combat", "terrain")
        for col in ("yellow", "blue"):
            nc = rng.choice(adv_choices)
            necro_setup[col] = nc
            necro = next(u for u in board.units.values() if u.team == col and u.template_id == "necromancer")
            necro.necromancer_type = nc
            if nc == "mana":
                board.infinite_mana[col] = True

    # Place a compact skirmish cluster in the center so attacks, Taunt, Sticky, Absorb, Doom interact!
    water_set = {f"{h.q},{h.r}" for h in board.map.water}
    occ = {u.hex for u in board.units.values()}
    center = [f"{q},{r}" for q in range(2, 8) for r in range(2, 8) if f"{q},{r}" not in occ and f"{q},{r}" not in water_set]
    rng.shuffle(center)
    avail_tids = [t for t in ROSTER_IDS if t in game.unit_catalog]
    n_each = rng.randint(3, 5)
    for col, pref in (("yellow", "ry"), ("blue", "rb")):
        for i in range(n_each):
            if not center:
                break
            hx = center.pop()
            tid = rng.choice(avail_tids)
            u = G.UnitInstance(f"{pref}{i}", tid, col, hx)
            board.units[u.id] = u

    for col in ("yellow", "blue"):
        board.mana[col] = rng.randint(1, 6)
        hand_n = rng.randint(4, 7)
        cards = [make_card(rng.choice(WAVE5_NEW_NAMES)) for _ in range(2)]
        cards += [make_card(rng.choice(WAVE5_NAMES)) for _ in range(hand_n - 2)]
        board.spells[col] = cards
        board.reinforcements[col] = [rng.choice(("zombie",) + tuple(avail_tids)) for _ in range(rng.randint(1, 3))]

    init_snap = _snapshot_python_board(game, board)
    turns = []
    n_turns = rng.randint(3, 4)
    for _ in range(n_turns):
        if game.winner:
            break
        col = game.turn
        actions = _play_random_w5_turn(game, board, col, rng)
        _finish_turn_py(game, board, col, actions, turns)

    return {
        "case_id": case_id,
        "wave": 5,
        "seed": seed,
        "advanced_necromancers": use_adv_necro,
        "necros": necro_setup,
        "templates": templates,
        "init": init_snap,
        "turns": turns,
        "final": _snapshot_python_board(game, board),
    }


def _find_rust_bin() -> str:
    root = os.path.abspath(os.path.join(_THIS_DIR, ".."))
    for rel in ("target/debug/minions-engine", "target/release/minions-engine"):
        p = os.path.join(root, rel)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return ""


def run_rust_spell_diff(rust_bin: str, cases: list) -> str:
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
            f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    return proc.stdout


def build_all_cases(n_random: int = 1000, seed: int = 20261215) -> list:
    cases = generate_targeted_edge_cases()
    rng = random.Random(seed)
    base_id = len(cases)
    for i in range(n_random):
        cases.append(generate_random_wave5_case(base_id + i, rng))
    return cases


class TestSpellsWave5Diff(unittest.TestCase):
    def test_1050_plus_minions_python_wave5_cases_and_rust_diff(self):
        if _MINIONS_PY_ROOT is None:
            self.skipTest("minions-python not found")
        n_random = int(os.environ.get("SPELLS_W5_DIFF_CASES", "1000"))
        cases = build_all_cases(n_random=n_random, seed=20261215)
        self.assertGreaterEqual(len(cases), 1050)

        seen_spells = set()
        seen_kinds = set()
        n_rejects = 0
        for c in cases:
            for t in c["turns"]:
                for a in t["actions"]:
                    k = a["kind"]
                    seen_kinds.add(k)
                    if k in ("cast", "cast2", "cast3"):
                        seen_spells.add(a["spell"])
                    elif k == "reject":
                        n_rejects += 1

        self.assertEqual(
            seen_spells,
            set(WAVE5_NAMES),
            f"unexercised Wave-5 spells: {set(WAVE5_NAMES) - seen_spells}",
        )
        for req_k in (
            "cast",
            "cast2",
            "cast3",
            "discard",
            "move",
            "attack",
            "attack_split",
            "buy",
            "spawn",
            "exile",
            "reject",
        ):
            self.assertIn(req_k, seen_kinds, f"missing action kind {req_k}")
        self.assertGreaterEqual(n_rejects, 200)

        rust_bin = os.environ.get("MINIONS_RUST_BIN", "") or _find_rust_bin()
        if rust_bin:
            out = run_rust_spell_diff(rust_bin, cases)
            self.assertIn(f"{len(cases)}/{len(cases)} PASS", out)


def main():
    ap = argparse.ArgumentParser(description="Spell Era Wave 5 1,050+-case minions-python differential fuzzer")
    ap.add_argument("--cases", type=int, default=1000, help="number of randomized multi-turn cases (plus 51 targeted/stratified cases)")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--rust-bin", default="", help="path to minions-engine binary supporting `spell-diff`")
    ap.add_argument("--dump-jsonl", default="", help="optional path to write generated JSONL differential fixture")
    args = ap.parse_args()

    if _MINIONS_PY_ROOT is None:
        sys.exit("ERROR: minions-python rules package not found")
    cases = build_all_cases(n_random=args.cases, seed=args.seed)
    seen = {
        a["spell"]
        for c in cases
        for t in c["turns"]
        for a in t["actions"]
        if a["kind"] in ("cast", "cast2", "cast3")
    }
    n_rej = sum(1 for c in cases for t in c["turns"] for a in t["actions"] if a["kind"] == "reject")
    n_split = sum(1 for c in cases for t in c["turns"] for a in t["actions"] if a["kind"] == "attack_split")
    assert seen == set(WAVE5_NAMES), f"missing Wave-5 spells: {set(WAVE5_NAMES) - seen}"
    assert n_rej >= 200, f"expected >= 200 negative rejections, got {n_rej}"
    print(
        f"generated {len(cases)} minions-python Wave-5 cases "
        f"(all {len(seen)}/41 Wave-5 spells covered, {n_split} attack_split, {n_rej} negative rejection checks)"
    )
    if args.dump_jsonl:
        with open(args.dump_jsonl, "w") as f:
            for c in cases:
                f.write(json.dumps(c) + "\n")
        print(f"wrote {args.dump_jsonl}")
    rust_bin = args.rust_bin or _find_rust_bin()
    if not rust_bin:
        sys.exit("ERROR: minions-engine binary not found (pass --rust-bin)")
    out = run_rust_spell_diff(rust_bin, cases)
    print(out.strip())


if __name__ == "__main__":
    main()
