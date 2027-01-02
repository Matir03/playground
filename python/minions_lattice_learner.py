"""Nets for the turn-lattice search (docs/minions-lattice.md).

Tier 1 is the steps-mode ResNet (minions_steps_learner.py, `res:CxB`): its
stem + blocks are the trunk, emitting a C x 7 x 7 image of the turn start,
and its value head is the tier-1 value. Tier-1 records (`lattice-gen` output
`t1/`) are steps-format, so the steps learner trains it unchanged.

Tier 2 (this script) is a small net reading the trunk's image of the turn
start plus the lattice node's own feature planes (the steps view without the
`next` plane). Per cell it emits prior logits and value logits over 37
slots -- the choice of whatever variable sits on that cell: a fate code, a
move offset, a spawn's unit code -- and one scalar value for the node.

Training (`--data`: `lattice-gen` output dirs, reading `t2/`):
  prior   cross-entropy, per record and cell, between the softmax over that
          cell's offered slots and its children's visit shares
  values  BCE of each child's value against its mean value in the search
  node    BCE of the node value against the node's mean value
  t1      BCE of the tier-1 value against the tier-1 search value (`t1/`)
trained jointly: the tier-2 losses train the trunk too, so the trunk learns
from the (many more) tier-2 records. `--freeze-trunk` trains tier 2 alone on
a fixed tier 1. Tier 1 starts from `--t1` (a steps net.pt) or random weights.

Export (`--out`), two graphs so the trunk runs once per turn start:
  tier1.onnx  ridx [B,96] int32, rscal [B,16] (the turn start)
              -> v1 [B] tier-1 value, h [B,C,7,7] fp16 trunk image
  tier2.onnx  h [B,C,7,7] fp16, nidx [B,96] int32, nscal [B,16] (the node),
              kid [T] int32 (row * 49*37 + cell * 37 + slot, all rows' children)
              -> logit [T] prior logits, value [T] child values, v2 [B]
  lattice.json  {"c_trunk": C}
plus net.pt / t2.pt and the tier-1 net alone as a steps value net
(value.onnx, value_sparse.onnx).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import glob
import json
import math
import os
import sys
import time
import zlib

import numpy as np

# Energy batches vary in size (children per group), which fragments the
# caching allocator: gen 960 OOMed under its 4.8 GB cap with 0.83 GB reserved
# but unusable (2026-10-14). Expandable segments grow in place instead.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn as nn
import torch.nn.functional as F

from minions_steps_learner import (
    CELLS,
    MAX_ACTIVE,
    N,
    N_MP_SCALARS,
    N_SCALARS,
    N_SCALARS_S16,
    SPARSE_DIM,
    SPARSE_PLANES,
    VALID_N_SCALARS,
    RMSNorm,
    ResBlock,
    TfBlock,
    ValueHead,
    init_trunk,
    norm2d,
    ResNet,
    SparseSet,
    build,
    load_chunks,
    upcast_mp_scalars,
)
from minions_steps_learner import export_onnx as steps_export_onnx

SLOTS = 37
# The lattice view (lview.rs, `--lview`): original position plus decisions,
# and per-cell output slots in separate ranges per kind of variable.
LV_FATE_OFF, LV_MOVE_OFF, LV_SPAWN_OFF = 0, 3, 40
LV_SLOTS_V46 = 46
LV_EXILE_SLOT = 46
LV_SLOTS = 47
VALID_LV_SLOTS = (LV_SLOTS_V46, LV_SLOTS)
EXILE_POLICY_INIT_BIAS = -4.0
EXILE_VALUE_BIAS_MARGIN = -1.5
# lview.rs: LV_GRAVE = 12, LV_FATE = 13 (planes 13=TARGET_STAY, 14=TARGET_KILL, 15=TARGET_UNSUMMON; LV_DECIDED = 16), LV_WATER = 25.
LV_GRAVE = 12
LV_FATE = 13
LV_FATE_PLANES = 3
LV_WATER = 25
LEGACY_SPARSE_PLANES = 25

# =============================================================================
# Arbitrary Units / 24-Slot Variable Roster + T0 -> T1 -> T2 (`arb24`) Contract
# =============================================================================
# Authoritative frozen contracts matching Rust `arb-rules` / `arb-search` / `arb-ort-gen`:
#
# 1. Per-Unit Stat Vector (`D_UNIT = 15`, all O(1) float32; empty cell/slot = all 0s):
#      [0]  present        (1.0 if occupied, else 0.0)
#      [1]  is_necro       (flags b0)
#      [2]  attack_dmg/10  (0.0 if unsummon, else attack_dmg / 10.0)
#      [3]  unsummon_count (0.0 if damage, else max(attack_dmg, 1): 1.0 for *, 2.0 for **, etc.)
#      [4]  defense/10     (defense / 10.0)
#      [5]  speed/3        (speed / 3.0)
#      [6]  range/3        (range / 3.0)
#      [7]  cost/10        (cost / 10.0)
#      [8]  rebate/10      (rebate / 10.0)
#      [9]  lumbering      (flags b1)
#      [10] flying         (flags b2)
#      [11] persistent     (flags b3)
#      [12] spawn          (flags b4)
#      [13] flurry         (flags2 b0)
#      [14] blink          (flags2 b1)
#
# 2. Unit & Cell Codes (mover-relative):
#      Unit id: 0 = Necromancer, 1 = Zombie, 2..26 = roster slots 0..23.
#      rboard / uboard (`u8` on disk, `i32[B, CELLS]` in ONNX, values 0..52):
#        0       = empty
#        1..26   = mover unit `u = code - 1` (1=Necro, 2=Zombie, 3+s=slot s)
#        27..52  = opp   unit `u = code - 27` (27=Necro, 28=Zombie, 29+s=slot s)
#      rterr / uterr (`u8` on disk, `i32[B, CELLS]` in ONNX, values 0..3):
#        bit 0 (1) = graveyard, bit 1 (2) = water
#      nfinal (`u8` on disk, `i32[B, CELLS]` in ONNX, values 0..26):
#        0 = none, 1..26 = final friendly unit `u = code - 1`
#      nflags (`u8` on disk, `i32[B, CELLS]` in ONNX, 6-bit bitmask 0..63):
#        bit 0 (1)  = TARGET_STAY    (T2 plane LV_FATE_ARB + 0 = 32)
#        bit 1 (2)  = TARGET_KILL    (T2 plane LV_FATE_ARB + 1 = 33)
#        bit 2 (4)  = TARGET_UNSUMMON(T2 plane LV_FATE_ARB + 2 = 34)
#        bit 3 (8)  = LV_DECIDED     (T2 plane LV_DECIDED_ARB  = 35)
#        bit 4 (16) = LV_SPAWNED     (T2 plane LV_SPAWNED_ARB  = 51)
#        bit 5 (32) = LV_SPAWN_SKIP  (T2 plane LV_SPAWN_SKIP_ARB = 52)
#
# 3. Global Scalars (`N_GLOBAL_SCALARS_S18 = 18`, `N_GLOBAL_SCALARS_S22 = 22`, `N_GLOBAL_SCALARS_S36 = 36`, mover-relative):
#      0..9   : my_money/10, opp_money/10, my_zombie_reinf, opp_zombie_reinf,
#               turns_left/30, (my_nw-opp_nw)/20, my_necro_esc/6, opp_necro_esc/6,
#               (my_gy-opp_gy)/4
#      9..12  : is_moves, is_spawns, undecided_spawns/10  (T2-only; 0 in T1)
#      12..18 : spawn_locked, pts_left_me/3, pts_left_opp/3, pts_diff/3, me_gt1, opp_gt1
#      18..22 : base_income_me/3, base_income_opp/3, extra_zombies_me, extra_zombies_opp
#               (Basic Necro default: [1.0, 1.0, 0.0, 0.0]; padded automatically on legacy s18 chunks)
#      22..28 : used_me[0..6]   (6-bit advanced necro used mask, mover-relative)
#      28..34 : used_opp[0..6]  (6-bit advanced necro used mask, opponent-relative)
#      34     : necro_pick_pending_me   (1.0 on Stage::PickNecro / pending pick)
#      35     : necro_pick_pending_opp  (1.0 when opponent has not picked on new board yet)
#    Legacy 22-scalar remap: legacy[LEGACY_TO_ARB_SCALAR_IDX] -> arb[0..18];
#    legacy sc[4,5] (my R/W reinf) and sc[9,10] (opp R/W reinf) map via `reinf_stat`.
#
# 4. Kid Output Slots (`LV_SLOTS_ARB_K67 = 67`, `LV_SLOTS_ARB_K73 = 73`):
#      0..3   : Fates (stay, kill, unsummon)
#      3..40  : Moves (37 hex offsets)
#      40     : SpawnSkip
#      41     : SpawnZombie
#      42..66 : SpawnSlot 0..23
#      66     : LV_EXILE_SLOT_ARB (MoveGather self-cell dp[:,:,0:1]/dv[:,:,0:1] added here)
#      67..73 : PickNecro(0..6) (`LV_NECRO_PICK_BASE_ARB = 67`, zero MoveGather/SpawnGather residual)
#
# 5. Frozen On-Disk Binary Formats (ALL little-endian, 16-byte header:
#      magic[4], u32 version, u32 count, u32 rec_bytes):
#    Perspective convention: ALL board/terr/final/flags/reinf/scal arrays in MSTA/MLA2/MLAE
#    are ALREADY MOVER-RELATIVE. Each `.rosters` (`MLRS`) entry stores canonical game
#    `(avail[0], avail[1], slots[24], [necros[2], necro_econ[2,2]])`; each record carries
#    `(roster_idx: u16, side: u8)` where `side = 0` means mover is P0 (`can_buy_me = avail[0]`,
#    `can_buy_opp = avail[1]`, `necro_me = necros[0]`, `necro_opp = necros[1]`) and `side = 1`
#    means mover is P1 (`can_buy_me = avail[1]`, `can_buy_opp = avail[0]`,
#    `necro_me = necros[1]`, `necro_opp = necros[0]`).
#    Companion `.rosters` path: `chunk_XXXX.rosters` alongside `chunk_XXXX.bin`
#    (with fallback to `<subdir>/rosters.bin`).
#    In Python RAM, `(chunk, roster_idx, side)` is widened & deduplicated into a global
#    `int32` oriented-roster table so multi-gen replay windows (>65k rosters) never overflow.
#
#    (a) `MLRS` (`.rosters`):
#          v1 (version=1, rec_bytes=200): implicit `[NECRO_BASIC; 2]`
#            0..8   : avail: <u4[2]    (bit `2+s` set iff side can buy slot `s`, bit 1=Zombie)
#            8..200 : slots: 24 x 8B UnitDef (attack_dmg, defense, speed, range, cost, rebate, flags, flags2)
#                     flags : b0=necro, b1=lumb, b2=fly, b3=pers, b4=spawn, b5=unsummon, b6=occupied, b7=0
#                     flags2: b0=flurry, b1=blink, b2..b7=0
#          v2 (version=2, rec_bytes=220, 4B-aligned):
#            0..200 : same as v1
#            200..208: necro_p0: 8B UnitDef
#            208..216: necro_p1: 8B UnitDef
#            216..220: [base_income_p0: u8, extra_zombies_p0: u8, base_income_p1: u8, extra_zombies_p1: u8]
#
#    (b) `MSTA` (`t1/chunk_*.bin`, version=1, rec_bytes=356 s22 / 340 s18 at N=10; 256 s22 / 240 s18 at N=7):
#          0..2   : roster_idx: <u2  (local index into companion .rosters)
#          2      : side: u1         (0=P0 mover, 1=P1 mover)
#          3      : stage: u1        (0=turn start)
#          4..6   : visits: <u2      (0=fast-PCR outcome-only sentinel)
#          6..8   : turn: <u2
#          8..10  : outcome: <u2     (stepsp::outcome_code)
#          10..12 : pad: <u2         (0)
#          12..16 : target: <f4      (search value target in [0, 1])
#          16..20 : prior: <f4       (root_v / prior)
#          20..20+4S : rscal: <f4[S] (S=18 legacy or S=22 necro-variants)
#          rboard: u1[CELLS], rterr: u1[CELLS], rreinf: u1[24, 2]
#          [+ 2B tail pad when CELLS is odd, so rec_bytes is always 4-byte aligned]
#
#    (c) `MLA2` (`t2/chunk_*.bin` + `.kids` MLTK + `.rosters` MLRS, version=1,
#                rec_bytes=692 s22 / 660 s18 at N=10; 488 s22 / 456 s18 at N=7):
#          0..20  : header (roster_idx, side, stage, sink, pad0, kids, turn, pad1, n, q)
#          rscal: <f4[S], nscal: <f4[S], rboard, rterr, rreinf, nfinal, nflags, nreinf
#
#    (d) `MLAE` (`t1e/chunk_*.bin` + `.rosters` MLRS, version=1,
#                rec_bytes=356 s22 / 340 s18 at N=10; 256 s22 / 240 s18 at N=7):
#          0..20  : header (kind, side, roster_idx, visits, q, sv, prior)
#          scal: <f4[S], c0: u1[CELLS], c1: u1[CELLS], reinf: u1[24, 2] [+ 2B tail pad when CELLS is odd]
# =============================================================================
MAX_ROSTER_SLOTS = 24
ARB_NUM_UNITS = 26
ARB_NUM_BUYABLE = 25
D_UNIT = 15
D_UNIT_LEGACY = 13
D_UNIT_SPELLS = 16
D_UNIT_SPELLS_FULL = 20
D_UNIT_PAD = 16
D_UNIT_PAD_FULL = 24
ROSTER_STATIC_DIM = D_UNIT + 2  # 17: [stat_vec(15), can_buy_me, can_buy_opp]
T0_DIM = 64
T0_HEADS = 4
T0_FFN = 128
T0_LAYERS = 2
T0_CTX_DIM = 32
T0_SLOT_DIM = 32
N_GLOBAL_SCALARS_S18 = 18
N_GLOBAL_SCALARS_S22 = 22
N_GLOBAL_SCALARS_S36 = 36
N_GLOBAL_SCALARS_S50 = 50
N_GLOBAL_SCALARS = N_GLOBAL_SCALARS_S22
VALID_ARB_N_SCALARS = (N_GLOBAL_SCALARS_S18, N_GLOBAL_SCALARS_S22, N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50)
ARB_POS_SCALARS_S18 = 15  # global scalars 0..9 + 12..18 (skips T2-only 9..12)
ARB_POS_SCALARS_S22 = 19  # global scalars 0..9 + 12..22 (skips T2-only 9..12)
ARB_POS_SCALARS_S36 = 33  # global scalars 0..9 + 12..36 (skips T2-only 9..12)
ARB_POS_SCALARS_S50 = 47  # global scalars 0..9 + 12..50 (skips T2-only 9..12; 46..48 masked at T1 root)
ARB_POS_SCALARS = ARB_POS_SCALARS_S22
N_ADV_NECROS = 6
N_ADV_NECROS_FULL = 8
N_NECRO_SEL_SCALARS = 14  # used_me[6] + used_opp[6] + pending_me + pending_opp
N_SPELL_EXTRA_SCALARS = 14  # sc[36..50]: used_{me,opp}[6..8], mana/5, inf_mana, drains, hand_sizes, stage4/5, necro_inf_mana
ADV_NECRO_NAMES = ("arcane", "zombie", "deadly", "ranged", "flurry", "mounted")
ADV_NECRO_NAMES_FULL = ADV_NECRO_NAMES + ("mana", "terrain")
LEGACY_NECRO_SCALARS = (1.0, 1.0, 0.0, 0.0)  # Basic Necro: [base_income_me/3, base_income_opp/3, extra_zombies_me, extra_zombies_opp]
ARB_REINF_ORD_DIM = 16
ARB_MAX_KIDS = 2048
POS_ARB_BOARD_PLANES = 2 * D_UNIT + 2   # 32: 0..15 my, 15..30 opp, 30 grave, 31 water
T2_ARB_PLANES = 3 * D_UNIT + 8          # 53: 0..32 base, 32..35 fates, 35 decided, 36..51 final, 51 spawned, 52 spawn_skip
LV_FATE_ARB = POS_ARB_BOARD_PLANES      # 32
LV_DECIDED_ARB = LV_FATE_ARB + 3        # 35
LV_FINAL_ARB = LV_DECIDED_ARB + 1       # 36
LV_SPAWNED_ARB = LV_FINAL_ARB + D_UNIT  # 51
LV_SPAWN_SKIP_ARB = LV_SPAWNED_ARB + 1  # 52
LV_SPAWN_SLOT0_ARB = 42
LV_EXILE_SLOT_ARB = 66
LV_NECRO_PICK_BASE_ARB = 67
LV_END_DUR_DONE_SLOT = 75
LV_END_DUR_CAT4A_BASE = 76   # 76..86: 10 Wave-1 Cat 4a spatial unit durations (SpellId 27..37)
LV_END_DUR_DRAIN_SLOT = 86   # 86: Wave-1 Cat 4b global drain (SpellId 37)
LV_END_DUR_CAT4C_BASE = 87   # 87..93: 6 reserved Cat 4c spatial durations (SpellId 38..44)
LV_SETTLE_USE_MANA_WELL_SLOT = 93   # global
LV_SETTLE_SKIP_MANA_WELL_SLOT = 94  # global (also SETTLE_RANDOM_DEBT)
LV_SETTLE_DISCARD_SPELL_SLOT = 95   # global + cell = spell_id in 0..46
LV_SETTLE_PICK_OFFER_SLOT = 96      # global + cell = spell_id in 0..46
LV_SETTLE_ALT_CARD_SLOT = 97        # global + cell = spell_id in 0..46 (reserved Wave 2/4)
LV_TERRAIN_NORMALIZE_SLOT = 98      # spatial SpellGather slot: Normalize (SpellId 14)
LV_TERRAIN_PLACE_BASE = 99          # 99..103: spatial Firestorm/Earthquake/Flood/Whirlwind (SpellId 15..19)
LV_IMPENDING_DOOM_SLOT = 103        # spatial SpellGather slot: ImpendingDoom (SpellId 13)
LV_POST_MOVE_REPO1_SLOT = 104       # Stage 2 board-wide PostMoves Reposition/Retreat (1-card)
LV_POST_MOVE_REPO2_SLOT = 105       # Stage 2 board-wide PostMoves Reposition (2-card)
LV_POST_PORTAL_SWAP_SLOT = 106      # Stage 2 board-wide PostPortal swap (src=c1, dst=c2)
LV_SPAWN_RAISE_ZOMBIE_SLOT = 107    # Stage 2 Spawns free RaiseZombie spell spawn (spatial)
K104_EXTRA_SPELL_IDS = (14, 15, 16, 17, 18, 13)
GLOBAL_SPELL_SLOTS = (
    LV_END_DUR_DONE_SLOT,
    LV_END_DUR_DRAIN_SLOT,
    LV_SETTLE_USE_MANA_WELL_SLOT,
    LV_SETTLE_SKIP_MANA_WELL_SLOT,
    LV_SETTLE_DISCARD_SPELL_SLOT,
    LV_SETTLE_PICK_OFFER_SLOT,
    LV_SETTLE_ALT_CARD_SLOT,
)
LV_SLOTS_ARB_K67 = 67
LV_SLOTS_ARB_K73 = 73
LV_SLOTS_SPELLS_K98 = 98
LV_SLOTS_ARB_K98 = LV_SLOTS_SPELLS_K98
LV_SLOTS_SPELLS_K104 = 104
LV_SLOTS_ARB_K104 = LV_SLOTS_SPELLS_K104
LV_SLOTS_SPELLS_K108 = 108
LV_SLOTS_ARB_K108 = LV_SLOTS_SPELLS_K108
LV_SLOTS_ARB = LV_SLOTS_ARB_K67
assert LV_SLOTS_SPELLS_K108 <= 128, "7-bit k_pack requires lv_slots <= 128"
SPELL_LV_SLOTS = (LV_SLOTS_SPELLS_K98, LV_SLOTS_SPELLS_K104, LV_SLOTS_SPELLS_K108)
VALID_ARB_LV_SLOTS = (
    LV_SLOTS_ARB_K67,
    LV_SLOTS_ARB_K73,
    LV_SLOTS_SPELLS_K98,
    LV_SLOTS_SPELLS_K104,
    LV_SLOTS_SPELLS_K108,
)

# Canonical 46-spell enum (exact SpellPipelineComplete.lean:64-136 & minions_spells_t2_taxonomy.md order):
NUM_SPELLS = 46
SPELL_CHANNELS = 4  # [my_hand, pub_spent, my_passed, offer_mask] -> uint8[B, 4, 46] (184B/row)
SPELL_WORLD_CHANNELS = 5  # [my_hand, opp_hand, pub_spent, my_passed, offer_mask] -> uint8[B, 5, 46] (230B/row)
VALID_WORLD_RSPELL_CHANNELS = (SPELL_CHANNELS, SPELL_WORLD_CHANNELS)
SPELL_CNT_SCALE_4 = (0.25, 0.1, 0.25, 1.0)
SPELL_CNT_SCALE_5 = (0.25, 0.25, 0.1, 0.25, 1.0)
RSPELL_4_TO_5_DST_IDX = (0, 2, 3, 4)  # old 4-ch [0,1,2,3] -> new 5-ch [0,2,3,4]; channel 1 = opp_hand
SPELL_EMB_DIM = 24
SPELL_H_DIM = 32
SPELL_CTX_DIM = 32
DUR_BYTES = 4       # [def_shift(+tb_code), def_add.min(255), atk_red(+doom)/w5_banners, ward_and_dur_flags] -> uint8[B, CELLS, 4]
DUR_FEAT_DIM = 10   # Legacy W1/W2: 3 scaled numeric + 6 binary dur flags + ward_bonus/3
DUR_FEAT_DIM_FULL = 21  # Full-46: [0..10] W1/W2 identical + [10..15] W3 terrain/blockade + [15..21] W5 banners/doom
VALID_DUR_FEAT_DIMS = (DUR_FEAT_DIM, DUR_FEAT_DIM_FULL)
DUR_NUM_SCALE = (0.25, 0.1, 0.1)
FLAGS_DIM_LEGACY = 6
FLAGS_DIM_FULL = 8
VALID_FLAGS_DIMS = (FLAGS_DIM_LEGACY, FLAGS_DIM_FULL)

SPELL_NAMES = (
    # 0..3 Cat 1a: Damaged-Enemy Finishers (3)
    "fester", "dismember", "unsummon",
    # 3 Cat 1b: Attack Multiplier (1)
    "critical_hit",
    # 4..8 Cat 1c: Post-Attack Additional Attacks (4)
    "cleave", "sunder", "into_the_void", "unholy_might",
    # 8..14 Cat 2a: Surviving-Enemy Displacement & Doom (6)
    "stumble", "double_stumble", "force_back", "wild_card", "trap", "impending_doom",
    # 14..20 Cat 2b: Terrain (6)
    "normalize", "firestorm", "earthquake", "flood", "whirlwind", "terraform",
    # 20..23 Cat 3a: Friendly Positioning (3)
    "reposition", "portal", "retreat",
    # 23..27 Cat 3b: Spawn Enablers & Free Spawn (4)
    "spawn", "lesser_spawn", "farspawn", "raise_zombie",
    # 27..37 Cat 4a [Wave 1]: EOT Durations — Stat / Keyword Modifiers (10)
    "shield", "protection", "persistent", "weaken", "nerf",
    "ray_of_enfeeblement", "freeze_ray", "lumbering", "shackle", "wing_clip",
    # 37 Cat 4b [Wave 1]: EOT Durations — Opponent Economy (1)
    "drain",
    # 38..44 Cat 4c: EOT Durations — Stateful Next-Turn Triggers, Auras & Blockade (6)
    "taunt", "sticky", "absorb", "undying", "soul_catcher", "blockade",
    # 44..46 Cat 4d: Economy & Meta (2)
    "mana_well", "repeat",
)
assert len(SPELL_NAMES) == NUM_SPELLS
SPELL_NAME_TO_ID = {name: i for i, name in enumerate(SPELL_NAMES)}
WAVE1_SPELL_IDS = tuple(range(27, 38)) + (44,)  # 11 durations (27..37 + 37 drain) + 44 mana_well = 12 spells
WAVE1_SPELL_MASK = sum(1 << i for i in WAVE1_SPELL_IDS)
CAT3_SPELL_IDS = tuple(range(20, 27))  # 7 Cat 3 spells: reposition..raise_zombie (20..=26)
CAT3_SPELL_MASK = sum(1 << i for i in CAT3_SPELL_IDS)
WAVE2_SPELL_IDS = CAT3_SPELL_IDS + WAVE1_SPELL_IDS  # 19 spells (54 cards) in canonical ID order
WAVE2_SPELL_MASK = WAVE1_SPELL_MASK | CAT3_SPELL_MASK
CAT2B_SPELL_IDS = tuple(range(14, 20))  # 6 Cat 2b terrain spells: normalize..terraform (14..=19)
CAT2B_SPELL_MASK = sum(1 << i for i in CAT2B_SPELL_IDS)
BLOCKADE_SPELL_ID = 43
BLOCKADE_SPELL_MASK = 1 << BLOCKADE_SPELL_ID
WAVE3_SPELL_IDS = tuple(sorted(WAVE2_SPELL_IDS + CAT2B_SPELL_IDS + (BLOCKADE_SPELL_ID,)))  # 26 spells (68 cards)
WAVE3_SPELL_MASK = sum(1 << i for i in WAVE3_SPELL_IDS)
CAT1_SPELL_IDS = tuple(range(0, 8))  # 8 Cat 1 combat spells: fester..unholy_might (0..=7)
CAT1_SPELL_MASK = sum(1 << i for i in CAT1_SPELL_IDS)
REPEAT_SPELL_ID = 45
WAVE4_ADDED_IDS = CAT1_SPELL_IDS + (REPEAT_SPELL_ID,)  # 9 Wave 4 spells (34 cards)
WAVE4_SPELL_IDS = tuple(sorted(WAVE3_SPELL_IDS + WAVE4_ADDED_IDS))  # 35 spells (102 cards)
WAVE4_SPELL_MASK = sum(1 << i for i in WAVE4_SPELL_IDS)
WAVE5_ADDED_IDS = (13, 38, 39, 40, 41, 42)  # 6 Wave 5 spells: impending_doom + taunt..soul_catcher (12 cards)
WAVE5_SPELL_IDS = tuple(sorted(WAVE4_SPELL_IDS + WAVE5_ADDED_IDS))  # 41 spells (114 cards)
WAVE5_SPELL_MASK = sum(1 << i for i in WAVE5_SPELL_IDS)
WAVE6_ADDED_IDS = (8, 9, 10, 11, 12)  # 5 Wave 6 spells: stumble..trap (18 cards)
FULL_46_SPELL_IDS = tuple(range(NUM_SPELLS))  # 46 spells (132 cards)
FULL_46_SPELL_MASK = (1 << NUM_SPELLS) - 1

# Exact per-spell static metadata matching minions-python/minions/rules/spells.py:
# (cost, cantrip, duration, copies, cat_group 1..4)
_SPELL_META_RAW = (
    # Cat 1a (0..3)
    (0, 0, 0, 10, 1),  # 0: fester
    (1, 0, 0,  2, 1),  # 1: dismember
    (0, 0, 0, 10, 1),  # 2: unsummon
    # Cat 1b (3)
    (1, 0, 0,  2, 1),  # 3: critical_hit
    # Cat 1c (4..8)
    (0, 0, 0,  2, 1),  # 4: cleave
    (1, 0, 0,  2, 1),  # 5: sunder
    (1, 0, 0,  2, 1),  # 6: into_the_void
    (0, 0, 0,  2, 1),  # 7: unholy_might
    # Cat 2a (8..14)
    (0, 0, 0, 10, 2),  # 8: stumble
    (1, 0, 0,  2, 2),  # 9: double_stumble
    (0, 1, 0,  2, 2),  # 10: force_back
    (1, 0, 0,  2, 2),  # 11: wild_card
    (1, 0, 0,  2, 2),  # 12: trap
    (1, 0, 1,  2, 2),  # 13: impending_doom
    # Cat 2b (14..20)
    (0, 1, 0,  2, 2),  # 14: normalize
    (0, 0, 0,  2, 2),  # 15: firestorm
    (0, 0, 0,  2, 2),  # 16: earthquake
    (0, 0, 0,  2, 2),  # 17: flood
    (0, 0, 0,  2, 2),  # 18: whirlwind
    (1, 0, 0,  2, 2),  # 19: terraform
    # Cat 3a (20..23)
    (0, 0, 0, 10, 3),  # 20: reposition
    (0, 0, 0,  2, 3),  # 21: portal
    (0, 1, 0,  2, 3),  # 22: retreat
    # Cat 3b (23..27)
    (0, 0, 0,  2, 3),  # 23: spawn
    (0, 1, 0,  2, 3),  # 24: lesser_spawn
    (0, 0, 0,  2, 3),  # 25: farspawn
    (0, 0, 0,  2, 3),  # 26: raise_zombie
    # Cat 4a [Wave 1] (27..37)
    (0, 0, 1, 10, 4),  # 27: shield
    (0, 1, 1,  2, 4),  # 28: protection
    (0, 0, 1,  2, 4),  # 29: persistent
    (0, 1, 1,  2, 4),  # 30: weaken
    (0, 1, 1,  2, 4),  # 31: nerf
    (0, 0, 1,  2, 4),  # 32: ray_of_enfeeblement
    (1, 0, 1,  2, 4),  # 33: freeze_ray
    (0, 0, 1,  2, 4),  # 34: lumbering
    (0, 0, 1,  2, 4),  # 35: shackle
    (0, 1, 1,  2, 4),  # 36: wing_clip
    # Cat 4b [Wave 1] (37)
    (0, 1, 1,  2, 4),  # 37: drain
    # Cat 4c (38..44)
    (0, 0, 1,  2, 4),  # 38: taunt
    (0, 0, 1,  2, 4),  # 39: sticky
    (0, 0, 1,  2, 4),  # 40: absorb
    (1, 0, 1,  2, 4),  # 41: undying
    (0, 1, 1,  2, 4),  # 42: soul_catcher
    (0, 0, 1,  2, 4),  # 43: blockade
    # Cat 4d (44..46)
    (0, 0, 0,  2, 4),  # 44: mana_well [Wave 1]
    (1, 0, 0,  2, 4),  # 45: repeat
)
assert len(_SPELL_META_RAW) == NUM_SPELLS and sum(r[3] for r in _SPELL_META_RAW) == 132
SPELL_META_TABLE = np.array(
    [
        [
            float(cost),
            float(cantrip),
            float(dur),
            float(copies) / 10.0,
            1.0 if cat == 1 else 0.0,
            1.0 if cat == 2 else 0.0,
            1.0 if cat == 3 else 0.0,
            1.0 if cat == 4 else 0.0,
        ]
        for (cost, cantrip, dur, copies, cat) in _SPELL_META_RAW
    ],
    dtype=np.float32,
)
assert SPELL_META_TABLE.shape == (NUM_SPELLS, 8)

# Exact index map from legacy 22-scalar layout -> s18 global scalar layout:
LEGACY_TO_ARB_SCALAR_IDX = (0, 1, 2, 7, 12, 3, 6, 8, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21)
assert len(LEGACY_TO_ARB_SCALAR_IDX) == N_GLOBAL_SCALARS_S18

UNIT_FLAG_NECRO = 1 << 0
UNIT_FLAG_LUMBERING = 1 << 1
UNIT_FLAG_FLYING = 1 << 2
UNIT_FLAG_PERSISTENT = 1 << 3
UNIT_FLAG_SPAWN = 1 << 4
UNIT_FLAG_UNSUMMON = 1 << 5
UNIT_FLAG_OCCUPIED = 1 << 6

FLAG2_FLURRY = 1 << 0
FLAG2_BLINK = 1 << 1
FLAG2_WARD = 1 << 2
FLAG2_INF_MANA = 1 << 3
FLAG2_TERRAIN_FIRESTORM = 1 << 4
FLAG2_TERRAIN_EARTHQUAKE = 1 << 5
FLAG2_TERRAIN_FLOOD = 1 << 6
FLAG2_TERRAIN_WHIRLWIND = 1 << 7
FLAG2_TERRAIN_MASK = 0xF0

NFLAG_STAY = 1 << 0
NFLAG_KILL = 1 << 1
NFLAG_UNSUMMON = 1 << 2
NFLAG_DECIDED = 1 << 3
NFLAG_SPAWNED = 1 << 4
NFLAG_SPAWN_SKIP = 1 << 5
NFLAG_ENEMY_DISPLACED_FROM = 1 << 6
NFLAG_ENEMY_DISPLACED_TO = 1 << 7

NECRO_STAT_VEC = (1.0, 1.0, 0.0, 1.0, 0.7, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
ZOMBIE_STAT_VEC = (1.0, 0.0, 0.1, 0.0, 0.1, 1.0 / 3.0, 1.0 / 3.0, 0.2, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
CLASSIC_SLOT_STAT_VECS = (
    # Skeleton (K): atk=5, def=2, spd=1, rng=1, cost=4, reb=2, fly, pers
    (1.0, 0.0, 0.5, 0.0, 0.2, 1.0 / 3.0, 1.0 / 3.0, 0.4, 0.2, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    # Classic Serpent (R): atk=3, def=1, spd=2, rng=1, cost=4, reb=2 (classic spawn=false)
    (1.0, 0.0, 0.3, 0.0, 0.1, 2.0 / 3.0, 1.0 / 3.0, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Warg (W): atk=1, def=1, spd=3, rng=1, cost=3, reb=1
    (1.0, 0.0, 0.1, 0.0, 0.1, 3.0 / 3.0, 1.0 / 3.0, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Classic Ghost (G): atk=1, def=4, spd=1, rng=1, cost=3, reb=0, fly, pers
    (1.0, 0.0, 0.1, 0.0, 0.4, 1.0 / 3.0, 1.0 / 3.0, 0.3, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0),
)
CLASSIC_ALL_STAT_VECS = (NECRO_STAT_VEC, ZOMBIE_STAT_VEC) + CLASSIC_SLOT_STAT_VECS
assert all(len(v) == D_UNIT for v in CLASSIC_ALL_STAT_VECS)
CLASSIC_BUYABLE_STAT_VECS = (ZOMBIE_STAT_VEC,) + CLASSIC_SLOT_STAT_VECS
CLASSIC_KRWG_STAT_VECS = CLASSIC_SLOT_STAT_VECS

# Frozen on-disk dtypes for MLRS / MSTA / MLA2 / MLAE
MLRS_MAGIC = b"MLRS"
MSTA_MAGIC = b"MSTA"
MLA2_MAGIC = b"MLA2"
MLAE_MAGIC = b"MLAE"
ARB_BIN_VERSION = 1
ARB_BIN_VERSION_SPELLS = 2
ARB_BIN_VERSION_V3 = 3
MLRS_V1_VERSION = 1
MLRS_V2_VERSION = 2

UNIT_DEF_DTYPE = np.dtype(
    [
        ("attack_dmg", "u1"),
        ("defense", "u1"),
        ("speed", "u1"),
        ("range", "u1"),
        ("cost", "u1"),
        ("rebate", "u1"),
        ("flags", "u1"),
        ("flags2", "u1"),
    ]
)
assert UNIT_DEF_DTYPE.itemsize == 8

_NECRO_BASE_FLAGS = UNIT_FLAG_NECRO | UNIT_FLAG_PERSISTENT | UNIT_FLAG_SPAWN | UNIT_FLAG_OCCUPIED
NECRO_BASIC_DEF = (0, 7, 1, 1, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON, 0)
NECRO_BASIC_BASE_INCOME = 3
NECRO_BASIC_EXTRA_ZOMBIES = 0

# All 7 canonical Necromancer variants (exact parity with crates/games/minions/src/units.rs):
# name -> (UnitDef_8tuple, base_income, extra_zombies)
NECRO_SPECS = {
    "basic":   ((0,  7, 1, 1, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON, 0), 3, 0),
    "arcane":  ((0, 10, 1, 1, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON, 0), 3, 0),
    "zombie":  ((0, 10, 1, 1, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON, 0), 2, 1),
    "deadly":  ((10, 15, 1, 1, 0, 0, _NECRO_BASE_FLAGS, 0), 2, 0),
    "ranged":  ((0, 15, 1, 2, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON, 0), 2, 0),
    "flurry":  ((3, 15, 1, 1, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON | UNIT_FLAG_FLYING, FLAG2_FLURRY), 2, 0),
    "mounted": ((0, 15, 2, 1, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON | UNIT_FLAG_LUMBERING, 0), 2, 0),
}
# Spell-Era extended Necromancer specs (keeps `NECRO_SPECS` at the 7 legacy keys for spell-less tests):
# `mana` = NECRO_MANA (def 10, *, s1 r1, pers, spawn, base_income=2, extra_zombies=0, FLAG2_INF_MANA).
# `terrain` = NECRO_TERRAIN (def 10, *, s1 r1, pers, spawn, base_income=2, extra_zombies=0, FLAG2_TERRAIN_MASK).
NECRO_SPECS_SPELLS = dict(NECRO_SPECS) | {
    "mana": ((0, 10, 1, 1, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON, FLAG2_INF_MANA), 2, 0),
    "terrain": ((0, 10, 1, 1, 0, 0, _NECRO_BASE_FLAGS | UNIT_FLAG_UNSUMMON, FLAG2_TERRAIN_MASK), 2, 0),
}
# Exact (UnitDef_bytes, base_income, extra_zombies) -> adv slot 0..5 (disambiguates arcane vs zombie!)
_NECRO_KEY_TO_ADV_SLOT = {
    (np.array([NECRO_SPECS[name][0]], dtype=UNIT_DEF_DTYPE).tobytes(), int(NECRO_SPECS[name][1]), int(NECRO_SPECS[name][2])): k
    for k, name in enumerate(ADV_NECRO_NAMES)
}
assert len(_NECRO_KEY_TO_ADV_SLOT) == N_ADV_NECROS

MLRS_V1_DTYPE = np.dtype(
    [
        ("avail", "<u4", (2,)),
        ("slots", UNIT_DEF_DTYPE, (MAX_ROSTER_SLOTS,)),
    ]
)
MLRS_V1_REC_BYTES = 200
assert MLRS_V1_DTYPE.itemsize == MLRS_V1_REC_BYTES

MLRS_V2_DTYPE = np.dtype(
    [
        ("avail", "<u4", (2,)),
        ("slots", UNIT_DEF_DTYPE, (MAX_ROSTER_SLOTS,)),
        ("necros", UNIT_DEF_DTYPE, (2,)),
        ("necro_econ", "u1", (2, 2)),  # [side, 0]=base_income, [side, 1]=extra_zombies
    ]
)
MLRS_V2_REC_BYTES = 220
assert MLRS_V2_DTYPE.itemsize == MLRS_V2_REC_BYTES
assert MLRS_V2_DTYPE.fields["necros"][1] == 200 and MLRS_V2_DTYPE.fields["necro_econ"][1] == 216

MLRS_DTYPE = MLRS_V2_DTYPE
MLRS_REC_BYTES = MLRS_V2_REC_BYTES

# Exact 20-byte tail for canonical Basic Necros ([NECRO_BASIC; 2]) used for v1/v2 holdout CRC parity
_BASIC_NECRO_TAIL_20B = (
    np.array([NECRO_BASIC_DEF, NECRO_BASIC_DEF], dtype=UNIT_DEF_DTYPE).tobytes()
    + bytes((NECRO_BASIC_BASE_INCOME, NECRO_BASIC_EXTRA_ZOMBIES, NECRO_BASIC_BASE_INCOME, NECRO_BASIC_EXTRA_ZOMBIES))
)
assert len(_BASIC_NECRO_TAIL_20B) == 20

_ARB_TAIL_PAD = [("tail_pad", "u1", (2,))] if (CELLS % 2 == 1) else []


def _make_msta_dtype(n_scalars, spells=False, world_rspell_channels=SPELL_CHANNELS):
    wch = int(world_rspell_channels)
    assert wch in VALID_WORLD_RSPELL_CHANNELS, wch
    fields = [
        ("roster_idx", "<u2"),
        ("side", "u1"),
        ("stage", "u1"),
        ("visits", "<u2"),
        ("turn", "<u2"),
        ("outcome", "<u2"),
        ("pad", "<u2"),
        ("target", "<f4"),
        ("prior", "<f4"),
        ("rscal", "<f4", (int(n_scalars),)),
        ("rboard", "u1", (CELLS,)),
        ("rterr", "u1", (CELLS,)),
        ("rreinf", "u1", (MAX_ROSTER_SLOTS, 2)),
    ] + _ARB_TAIL_PAD
    if spells:
        fields += [
            ("rspell", "u1", (wch, NUM_SPELLS)),
            ("rdur", "u1", (CELLS, DUR_BYTES)),
        ]
        if wch == SPELL_WORLD_CHANNELS:
            fields += [("pad_v3", "u1", (2,))]
    return np.dtype(fields)


def _make_mla2_dtype(n_scalars, spells=False):
    fields = [
        ("roster_idx", "<u2"),
        ("side", "u1"),
        ("stage", "u1"),
        ("sink", "u1"),
        ("pad0", "u1"),
        ("kids", "<u2"),
        ("turn", "<u2"),
        ("pad1", "<u2"),
        ("n", "<f4"),
        ("q", "<f4"),
        ("rscal", "<f4", (int(n_scalars),)),
        ("nscal", "<f4", (int(n_scalars),)),
        ("rboard", "u1", (CELLS,)),
        ("rterr", "u1", (CELLS,)),
        ("rreinf", "u1", (MAX_ROSTER_SLOTS, 2)),
        ("nfinal", "u1", (CELLS,)),
        ("nflags", "u1", (CELLS,)),
        ("nreinf", "u1", (MAX_ROSTER_SLOTS, 2)),
    ]
    if spells:
        fields += [
            ("rspell", "u1", (SPELL_CHANNELS, NUM_SPELLS)),
            ("rdur", "u1", (CELLS, DUR_BYTES)),
            ("nspell", "u1", (SPELL_CHANNELS, NUM_SPELLS)),
            ("ndur", "u1", (CELLS, DUR_BYTES)),
        ]
    return np.dtype(fields)


def _make_mlae_dtype(n_scalars, spells=False, world_rspell_channels=SPELL_CHANNELS):
    wch = int(world_rspell_channels)
    assert wch in VALID_WORLD_RSPELL_CHANNELS, wch
    fields = [
        ("kind", "u1"),
        ("side", "u1"),
        ("roster_idx", "<u2"),
        ("visits", "<f4"),
        ("q", "<f4"),
        ("sv", "<f4"),
        ("prior", "<f4"),
        ("scal", "<f4", (int(n_scalars),)),
        ("c0", "u1", (CELLS,)),
        ("c1", "u1", (CELLS,)),
        ("reinf", "u1", (MAX_ROSTER_SLOTS, 2)),
    ] + _ARB_TAIL_PAD
    if spells:
        fields += [
            ("spell", "u1", (wch, NUM_SPELLS)),
            ("dur", "u1", (CELLS, DUR_BYTES)),
        ]
        if wch == SPELL_WORLD_CHANNELS:
            fields += [("pad_v3", "u1", (2,))]
    return np.dtype(fields)


MSTA_DTYPE_S18 = _make_msta_dtype(N_GLOBAL_SCALARS_S18)
MSTA_REC_BYTES_S18 = MSTA_DTYPE_S18.itemsize
MSTA_DTYPE_S22 = _make_msta_dtype(N_GLOBAL_SCALARS_S22)
MSTA_REC_BYTES_S22 = MSTA_DTYPE_S22.itemsize
MSTA_DTYPE_S36 = _make_msta_dtype(N_GLOBAL_SCALARS_S36)
MSTA_REC_BYTES_S36 = MSTA_DTYPE_S36.itemsize
MSTA_DTYPE_S50 = _make_msta_dtype(N_GLOBAL_SCALARS_S50, spells=True)
MSTA_REC_BYTES_S50 = MSTA_DTYPE_S50.itemsize
MSTA_DTYPE_S50_V3 = _make_msta_dtype(N_GLOBAL_SCALARS_S50, spells=True, world_rspell_channels=SPELL_WORLD_CHANNELS)
MSTA_REC_BYTES_S50_V3 = MSTA_DTYPE_S50_V3.itemsize
MSTA_DTYPE = MSTA_DTYPE_S22
MSTA_REC_BYTES = MSTA_REC_BYTES_S22
assert (
    MSTA_REC_BYTES_S18 % 4 == 0
    and MSTA_REC_BYTES_S22 % 4 == 0
    and MSTA_REC_BYTES_S36 % 4 == 0
    and MSTA_REC_BYTES_S50 % 4 == 0
    and MSTA_REC_BYTES_S50_V3 % 4 == 0
)
assert MSTA_REC_BYTES_S18 == (340 if CELLS == 100 else 240 if CELLS == 49 else MSTA_REC_BYTES_S18)
assert MSTA_REC_BYTES_S22 == (356 if CELLS == 100 else 256 if CELLS == 49 else MSTA_REC_BYTES_S22)
assert MSTA_REC_BYTES_S36 == (412 if CELLS == 100 else 312 if CELLS == 49 else MSTA_REC_BYTES_S36)
assert MSTA_REC_BYTES_S50 == (1052 if CELLS == 100 else 748 if CELLS == 49 else MSTA_REC_BYTES_S50)
assert MSTA_REC_BYTES_S50_V3 == (1100 if CELLS == 100 else 796 if CELLS == 49 else MSTA_REC_BYTES_S50_V3)

MLA2_DTYPE_S18 = _make_mla2_dtype(N_GLOBAL_SCALARS_S18)
MLA2_REC_BYTES_S18 = MLA2_DTYPE_S18.itemsize
MLA2_DTYPE_S22 = _make_mla2_dtype(N_GLOBAL_SCALARS_S22)
MLA2_REC_BYTES_S22 = MLA2_DTYPE_S22.itemsize
MLA2_DTYPE_S36 = _make_mla2_dtype(N_GLOBAL_SCALARS_S36)
MLA2_REC_BYTES_S36 = MLA2_DTYPE_S36.itemsize
MLA2_DTYPE_S50 = _make_mla2_dtype(N_GLOBAL_SCALARS_S50, spells=True)
MLA2_REC_BYTES_S50 = MLA2_DTYPE_S50.itemsize
MLA2_DTYPE = MLA2_DTYPE_S22
MLA2_REC_BYTES = MLA2_REC_BYTES_S22
assert (
    MLA2_REC_BYTES_S18 % 4 == 0
    and MLA2_REC_BYTES_S22 % 4 == 0
    and MLA2_REC_BYTES_S36 % 4 == 0
    and MLA2_REC_BYTES_S50 % 4 == 0
)
assert MLA2_REC_BYTES_S18 == (660 if CELLS == 100 else 456 if CELLS == 49 else MLA2_REC_BYTES_S18)
assert MLA2_REC_BYTES_S22 == (692 if CELLS == 100 else 488 if CELLS == 49 else MLA2_REC_BYTES_S22)
assert MLA2_REC_BYTES_S36 == (804 if CELLS == 100 else 600 if CELLS == 49 else MLA2_REC_BYTES_S36)
assert MLA2_REC_BYTES_S50 == (2084 if CELLS == 100 else 1472 if CELLS == 49 else MLA2_REC_BYTES_S50)

MLAE_DTYPE_S18 = _make_mlae_dtype(N_GLOBAL_SCALARS_S18)
MLAE_REC_BYTES_S18 = MLAE_DTYPE_S18.itemsize
MLAE_DTYPE_S22 = _make_mlae_dtype(N_GLOBAL_SCALARS_S22)
MLAE_REC_BYTES_S22 = MLAE_DTYPE_S22.itemsize
MLAE_DTYPE_S36 = _make_mlae_dtype(N_GLOBAL_SCALARS_S36)
MLAE_REC_BYTES_S36 = MLAE_DTYPE_S36.itemsize
MLAE_DTYPE_S50 = _make_mlae_dtype(N_GLOBAL_SCALARS_S50, spells=True)
MLAE_REC_BYTES_S50 = MLAE_DTYPE_S50.itemsize
MLAE_DTYPE_S50_V3 = _make_mlae_dtype(N_GLOBAL_SCALARS_S50, spells=True, world_rspell_channels=SPELL_WORLD_CHANNELS)
MLAE_REC_BYTES_S50_V3 = MLAE_DTYPE_S50_V3.itemsize
MLAE_DTYPE = MLAE_DTYPE_S22
MLAE_REC_BYTES = MLAE_REC_BYTES_S22
assert (
    MLAE_REC_BYTES_S18 % 4 == 0
    and MLAE_REC_BYTES_S22 % 4 == 0
    and MLAE_REC_BYTES_S36 % 4 == 0
    and MLAE_REC_BYTES_S50 % 4 == 0
    and MLAE_REC_BYTES_S50_V3 % 4 == 0
)
assert MLAE_REC_BYTES_S18 == (340 if CELLS == 100 else 240 if CELLS == 49 else MLAE_REC_BYTES_S18)
assert MLAE_REC_BYTES_S22 == (356 if CELLS == 100 else 256 if CELLS == 49 else MLAE_REC_BYTES_S22)
assert MLAE_REC_BYTES_S36 == (412 if CELLS == 100 else 312 if CELLS == 49 else MLAE_REC_BYTES_S36)
assert MLAE_REC_BYTES_S50 == (1052 if CELLS == 100 else 748 if CELLS == 49 else MLAE_REC_BYTES_S50)
assert MLAE_REC_BYTES_S50_V3 == (1100 if CELLS == 100 else 796 if CELLS == 49 else MLAE_REC_BYTES_S50_V3)

_MSTA_DTYPE_BY_NS = {
    N_GLOBAL_SCALARS_S18: MSTA_DTYPE_S18,
    N_GLOBAL_SCALARS_S22: MSTA_DTYPE_S22,
    N_GLOBAL_SCALARS_S36: MSTA_DTYPE_S36,
    N_GLOBAL_SCALARS_S50: MSTA_DTYPE_S50,
}
_MSTA_DTYPE_BY_BYTES = {
    MSTA_REC_BYTES_S18: MSTA_DTYPE_S18,
    MSTA_REC_BYTES_S22: MSTA_DTYPE_S22,
    MSTA_REC_BYTES_S36: MSTA_DTYPE_S36,
    MSTA_REC_BYTES_S50: MSTA_DTYPE_S50,
    MSTA_REC_BYTES_S50_V3: MSTA_DTYPE_S50_V3,
}
_MLA2_DTYPE_BY_NS = {
    N_GLOBAL_SCALARS_S18: MLA2_DTYPE_S18,
    N_GLOBAL_SCALARS_S22: MLA2_DTYPE_S22,
    N_GLOBAL_SCALARS_S36: MLA2_DTYPE_S36,
    N_GLOBAL_SCALARS_S50: MLA2_DTYPE_S50,
}
_MLAE_DTYPE_BY_NS = {
    N_GLOBAL_SCALARS_S18: MLAE_DTYPE_S18,
    N_GLOBAL_SCALARS_S22: MLAE_DTYPE_S22,
    N_GLOBAL_SCALARS_S36: MLAE_DTYPE_S36,
    N_GLOBAL_SCALARS_S50: MLAE_DTYPE_S50,
}
_MLAE_DTYPE_BY_BYTES = {
    MLAE_REC_BYTES_S18: MLAE_DTYPE_S18,
    MLAE_REC_BYTES_S22: MLAE_DTYPE_S22,
    MLAE_REC_BYTES_S36: MLAE_DTYPE_S36,
    MLAE_REC_BYTES_S50: MLAE_DTYPE_S50,
    MLAE_REC_BYTES_S50_V3: MLAE_DTYPE_S50_V3,
}
_MSTA_NS_BY_BYTES = {
    MSTA_REC_BYTES_S18: N_GLOBAL_SCALARS_S18,
    MSTA_REC_BYTES_S22: N_GLOBAL_SCALARS_S22,
    MSTA_REC_BYTES_S36: N_GLOBAL_SCALARS_S36,
    MSTA_REC_BYTES_S50: N_GLOBAL_SCALARS_S50,
    MSTA_REC_BYTES_S50_V3: N_GLOBAL_SCALARS_S50,
}
_MLA2_NS_BY_BYTES = {
    MLA2_REC_BYTES_S18: N_GLOBAL_SCALARS_S18,
    MLA2_REC_BYTES_S22: N_GLOBAL_SCALARS_S22,
    MLA2_REC_BYTES_S36: N_GLOBAL_SCALARS_S36,
    MLA2_REC_BYTES_S50: N_GLOBAL_SCALARS_S50,
}
_MLAE_NS_BY_BYTES = {
    MLAE_REC_BYTES_S18: N_GLOBAL_SCALARS_S18,
    MLAE_REC_BYTES_S22: N_GLOBAL_SCALARS_S22,
    MLAE_REC_BYTES_S36: N_GLOBAL_SCALARS_S36,
    MLAE_REC_BYTES_S50: N_GLOBAL_SCALARS_S50,
    MLAE_REC_BYTES_S50_V3: N_GLOBAL_SCALARS_S50,
}

MLAE_HDR_DTYPE = np.dtype(
    [
        ("kind", "u1"),
        ("side", "u1"),
        ("roster_idx", "<u2"),
        ("visits", "<f4"),
        ("q", "<f4"),
        ("sv", "<f4"),
        ("prior", "<f4"),
    ]
)
assert (
    MLAE_HDR_DTYPE.itemsize == 20
    and MLAE_DTYPE_S18.fields["scal"][1] == 20
    and MLAE_DTYPE_S22.fields["scal"][1] == 20
    and MLAE_DTYPE_S36.fields["scal"][1] == 20
    and MLAE_DTYPE_S50.fields["scal"][1] == 20
    and MLAE_DTYPE_S50_V3.fields["scal"][1] == 20
)


def resolve_arb_scalar_cfg(n_global_scalars=None, per_side_necro=None):
    """Validate and normalize `(n_global_scalars, per_side_necro)` for `arb24`,
    enforcing `n_global_scalars in {18, 22, 36, 50}` and `per_side_necro == (n_global_scalars >= 22)`."""
    ns = N_GLOBAL_SCALARS if n_global_scalars is None else int(n_global_scalars)
    if ns not in VALID_ARB_N_SCALARS:
        raise ValueError(
            f"unsupported arb n_global_scalars={ns}; expected one of {VALID_ARB_N_SCALARS}"
        )
    expected_psn = ns >= N_GLOBAL_SCALARS_S22
    psn = expected_psn if per_side_necro is None else bool(per_side_necro)
    if psn != expected_psn:
        raise ValueError(
            f"per_side_necro ({psn}) must equal (n_global_scalars >= {N_GLOBAL_SCALARS_S22}) for n_global_scalars={ns}"
        )
    return ns, psn


def d_unit_pad_for(d_unit):
    """Padded unit stat width for folded T0/T2 export: 16 for legacy `d_unit <= 16`, 24 for Full-46 `d_unit > 16`."""
    d = int(d_unit)
    if d <= D_UNIT_PAD:
        return D_UNIT_PAD
    if d <= D_UNIT_PAD_FULL:
        return D_UNIT_PAD_FULL
    raise ValueError(f"unsupported d_unit={d} > D_UNIT_PAD_FULL={D_UNIT_PAD_FULL}")


def resolve_arb_lv_slots(n_global_scalars, lv_slots=None):
    """Validate and normalize `lv_slots` paired with `n_global_scalars`:
    `(ns, ls) in {(18, 67), (22, 67), (36, 73), (50, 98), (50, 104), (50, 108)}`."""
    ns = int(n_global_scalars)
    if ns not in VALID_ARB_N_SCALARS:
        raise ValueError(f"unsupported arb n_global_scalars={ns}; expected one of {VALID_ARB_N_SCALARS}")
    if ns == N_GLOBAL_SCALARS_S50:
        ls = LV_SLOTS_SPELLS_K98 if lv_slots is None else int(lv_slots)
        if ls not in SPELL_LV_SLOTS:
            raise ValueError(
                f"unsupported arb (n_global_scalars={ns}, lv_slots={ls}); expected lv_slots in {SPELL_LV_SLOTS}"
            )
        return ls
    expected = LV_SLOTS_ARB_K73 if ns == N_GLOBAL_SCALARS_S36 else LV_SLOTS_ARB_K67
    ls = expected if lv_slots is None else int(lv_slots)
    if ls != expected:
        raise ValueError(
            f"unsupported arb (n_global_scalars={ns}, lv_slots={ls}); expected lv_slots={expected}"
        )
    return ls


def infer_arb_lv_slots(t2_sd=None, meta=None, lat=None, n_global_scalars=None):
    """Infer and validate `lv_slots in {67, 73, 98, 104, 108}` from `t2.pt` and/or `meta.json`/`lattice.json`."""
    ls_sd = None
    if t2_sd is not None and "kid.weight" in t2_sd:
        out_ch = int(t2_sd["kid.weight"].shape[0])
        if out_ch % 2 != 0:
            raise ValueError(f"unexpected odd t2.kid.weight out_channels={out_ch}")
        ls_sd = out_ch // 2
    meta_ls = None
    for src in (lat, meta):
        if src and src.get("lv_slots") is not None:
            meta_ls = int(src["lv_slots"])
            break
    if ls_sd is not None and meta_ls is not None and ls_sd != meta_ls:
        raise ValueError(f"lv_slots mismatch: meta/lattice={meta_ls} vs t2.pt={ls_sd}")
    ls = ls_sd if ls_sd is not None else meta_ls
    if n_global_scalars is not None:
        ls = resolve_arb_lv_slots(n_global_scalars, ls)
    elif ls is None:
        ls = LV_SLOTS_ARB
    elif ls not in VALID_ARB_LV_SLOTS:
        raise ValueError(f"unsupported arb lv_slots={ls}; expected one of {VALID_ARB_LV_SLOTS}")
    for src in (lat, meta):
        if src and src.get("adv_necro_sel") is not None:
            ans = bool(src["adv_necro_sel"])
            expected_ans = (ls in (LV_SLOTS_ARB_K73,) + SPELL_LV_SLOTS) and (
                n_global_scalars is None or int(n_global_scalars) in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50)
            )
            if ans != expected_ans:
                raise ValueError(
                    f"adv_necro_sel={ans} inconsistent with (n_global_scalars={n_global_scalars}, lv_slots={ls})"
                )
            break
    for src in (lat, meta):
        if src and src.get("spells_enabled") is not None:
            se = bool(src["spells_enabled"])
            expected_se = (ls >= LV_SLOTS_SPELLS_K98) and (
                n_global_scalars is None or int(n_global_scalars) == N_GLOBAL_SCALARS_S50
            )
            if se != expected_se:
                raise ValueError(
                    f"spells_enabled={se} inconsistent with (n_global_scalars={n_global_scalars}, lv_slots={ls})"
                )
            break
    return ls


def infer_world_rspell_channels(t2_sd=None, n1_sd=None, meta=None, lat=None):
    """Infer `world_rspell_channels in {4, 5}` from `t2.pt`/`lattice.json`/`meta.json` (default `4`).
    Note: `PosNetArb.spell_enc` is always strictly 4-ch mover-observable so `h_trunk`/`yh_base` never leaks `opp_hand`;
    5-ch dual-hand encoding lives strictly in `t2.world_spell_enc` for the Tier-1 root/world value head."""
    ch_sd = None
    if t2_sd is not None and "world_spell_enc.in_proj.weight" in t2_sd:
        emb_d = int(t2_sd["world_spell_enc.spell_emb"].shape[1]) if "world_spell_enc.spell_emb" in t2_sd else SPELL_EMB_DIM
        ch_sd = int(t2_sd["world_spell_enc.in_proj.weight"].shape[1]) - (8 + emb_d)
    meta_ch = None
    for src in (lat, meta):
        if src and src.get("world_rspell_channels") is not None:
            meta_ch = int(src["world_rspell_channels"])
            break
    if ch_sd is not None and meta_ch is not None and ch_sd != meta_ch:
        raise ValueError(f"world_rspell_channels mismatch: meta/lattice={meta_ch} vs state_dict={ch_sd}")
    wch = ch_sd if ch_sd is not None else (meta_ch if meta_ch is not None else SPELL_CHANNELS)
    if wch not in VALID_WORLD_RSPELL_CHANNELS:
        raise ValueError(f"unsupported world_rspell_channels={wch}; expected one of {VALID_WORLD_RSPELL_CHANNELS}")
    return wch


def is_joint_stage_tensor(stage_u8):
    """True for single-variable joint stages matching Rust `Stage::is_joint_stage`:
    EndDurations(4), CardSettlement(5), PostCombatBoard(6), CombatSpells(7), PostPortal(9).
    False for per-cell stages: Fates(0), Moves(1), Spawns(2), PickNecro(3), PostMoves(8)."""
    return (stage_u8 >= 4) & (stage_u8 != 8)


def infer_arb_flags_dim(t2_sd=None, n1_sd=None, d_unit=D_UNIT, hex_planes=False, meta=None, lat=None, lv_slots=None):
    """Infer `flags_dim in {6, 8}` (`flags6` legacy/W1/W2 vs `flags8` Full-46) from `t2.pt`/`net.pt`/meta."""
    d = int(d_unit)
    h_p = HEX_PLANES_COUNT if hex_planes else 0
    c_trunk = None
    ns_from_n1 = None
    if n1_sd is not None and "stem.0.weight" in n1_sd:
        w1 = n1_sd["stem.0.weight"]
        c_trunk = int(w1.shape[0])
        in1 = int(w1.shape[1])
        ns_from_n1 = in1 - (4 * d + 3 + h_p + T0_CTX_DIM + ARB_REINF_ORD_DIM) + 3
    if c_trunk is None:
        for src in (lat, meta):
            if src and "c_trunk" in src:
                c_trunk = int(src["c_trunk"])
                break
    fl_sd = None
    if t2_sd is not None and "inp.0.weight" in t2_sd and c_trunk is not None:
        in2 = int(t2_sd["inp.0.weight"].shape[1])
        rem = in2 - c_trunk - 5 * d
        if ns_from_n1 is not None:
            diff = rem - ns_from_n1
            if diff == 8:
                fl_sd = FLAGS_DIM_LEGACY
            elif diff == 10:
                fl_sd = FLAGS_DIM_FULL
        else:
            # VALID_ARB_N_SCALARS = (18, 22, 36, 50) have min gap 4 while flags8 - flags6 = 2 -> uniquely identifiable!
            if (rem - 8) in VALID_ARB_N_SCALARS:
                fl_sd = FLAGS_DIM_LEGACY
            elif (rem - 10) in VALID_ARB_N_SCALARS:
                fl_sd = FLAGS_DIM_FULL
    meta_fl = None
    for src in (lat, meta):
        if src and src.get("flags_dim") is not None:
            meta_fl = int(src["flags_dim"])
            break
    if fl_sd is not None and meta_fl is not None and fl_sd != meta_fl:
        raise ValueError(f"flags_dim mismatch: meta/lattice={meta_fl} vs state_dict={fl_sd}")
    fl = fl_sd if fl_sd is not None else meta_fl
    if fl is None:
        is_full = (d >= D_UNIT_SPELLS_FULL) or (lv_slots is not None and int(lv_slots) >= LV_SLOTS_SPELLS_K104)
        fl = FLAGS_DIM_FULL if is_full else FLAGS_DIM_LEGACY
    if fl not in VALID_FLAGS_DIMS:
        raise ValueError(f"unsupported arb flags_dim={fl}; expected one of {VALID_FLAGS_DIMS}")
    return fl


def infer_arb_dur_feat_dim(t2_sd=None, n1_sd=None, meta=None, lat=None, lv_slots=None, d_unit=None):
    """Infer `dur_feat_dim in {10, 21}` (`dur10` W1/W2 vs `dur21` Full-46) from `t2.pt`/`net.pt`/meta."""
    dur_n1 = int(n1_sd["rdur_proj.weight"].shape[1]) if (n1_sd is not None and "rdur_proj.weight" in n1_sd) else None
    dur_t2 = int(t2_sd["rdur_to_inp.weight"].shape[1]) if (t2_sd is not None and "rdur_to_inp.weight" in t2_sd) else None
    if dur_n1 is not None and dur_t2 is not None and dur_n1 != dur_t2:
        raise ValueError(f"inconsistent dur_feat_dim: net.pt implies {dur_n1}, t2.pt implies {dur_t2}")
    dur_sd = dur_t2 if dur_t2 is not None else dur_n1
    meta_dur = None
    for src in (lat, meta):
        if src and src.get("dur_feat_dim") is not None:
            meta_dur = int(src["dur_feat_dim"])
            break
    if dur_sd is not None and meta_dur is not None and dur_sd != meta_dur:
        raise ValueError(f"dur_feat_dim mismatch: meta/lattice={meta_dur} vs state_dict={dur_sd}")
    dur = dur_sd if dur_sd is not None else meta_dur
    if dur is None:
        is_full = (
            (lv_slots is not None and int(lv_slots) >= LV_SLOTS_SPELLS_K104)
            or (d_unit is not None and int(d_unit) >= D_UNIT_SPELLS_FULL)
        )
        dur = DUR_FEAT_DIM_FULL if is_full else DUR_FEAT_DIM
    if dur not in VALID_DUR_FEAT_DIMS:
        raise ValueError(f"unsupported arb dur_feat_dim={dur}; expected one of {VALID_DUR_FEAT_DIMS}")
    return dur


def infer_arb_scalar_cfg(t2_sd=None, n1_sd=None, d_unit=D_UNIT, hex_planes=False, meta=None, lat=None, flags_dim=None):
    """Infer `(n_global_scalars, per_side_necro)` from `t2.pt`/`net.pt` shapes and/or `meta.json`/`lattice.json`."""
    d = int(d_unit)
    h_p = HEX_PLANES_COUNT if hex_planes else 0
    ns_from_n1 = None
    c_trunk = None
    if n1_sd is not None and "stem.0.weight" in n1_sd:
        w1 = n1_sd["stem.0.weight"]
        c_trunk = int(w1.shape[0])
        in1 = int(w1.shape[1])
        pos_sc = in1 - (4 * d + 3 + h_p + T0_CTX_DIM + ARB_REINF_ORD_DIM)
        ns_from_n1 = pos_sc + 3
    if c_trunk is None:
        if lat and "c_trunk" in lat:
            c_trunk = int(lat["c_trunk"])
        elif meta and "c_trunk" in meta:
            c_trunk = int(meta["c_trunk"])
    ns_from_t2 = None
    if t2_sd is not None and "inp.0.weight" in t2_sd and c_trunk is not None:
        in2 = int(t2_sd["inp.0.weight"].shape[1])
        fl_d = (
            int(flags_dim)
            if flags_dim is not None
            else infer_arb_flags_dim(t2_sd=t2_sd, n1_sd=n1_sd, d_unit=d, hex_planes=hex_planes, meta=meta, lat=lat)
        )
        ns_from_t2 = in2 - c_trunk - (5 * d + (10 if fl_d == FLAGS_DIM_FULL else 8))
    if ns_from_n1 is not None and ns_from_t2 is not None and ns_from_n1 != ns_from_t2:
        raise ValueError(
            f"inconsistent arb scalar width: net.pt implies {ns_from_n1}, t2.pt implies {ns_from_t2}"
        )
    ns = ns_from_t2 if ns_from_t2 is not None else ns_from_n1
    meta_ns = None
    for src in (lat, meta):
        if src and src.get("n_global_scalars") is not None:
            meta_ns = int(src["n_global_scalars"])
            break
    if ns is None:
        ns = meta_ns if meta_ns is not None else N_GLOBAL_SCALARS
    elif meta_ns is not None and meta_ns != ns:
        raise ValueError(f"n_global_scalars mismatch: meta/lattice={meta_ns} vs state_dict={ns}")
    meta_psn = None
    for src in (lat, meta):
        if src and src.get("per_side_necro") is not None:
            meta_psn = bool(src["per_side_necro"])
            break
    return resolve_arb_scalar_cfg(ns, meta_psn)


def parse_stage_weights(spec):
    """Parse --t2-stage-weights 'w_fates,w_moves,w_spawns[,w_pick_necro[,w_end_dur,w_card_settle[,w_pcb[,w_cs[,w_pm[,w_pp]]]]]]' -> tuple or None."""
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) not in (3, 4, 6, 7, 8, 9, 10):
        raise ValueError(
            f"--t2-stage-weights must have 3, 4, 6, 7, 8, 9, or 10 comma-separated floats, got {spec!r}"
        )
    vals = []
    for p in parts:
        v = float(p)
        if not np.isfinite(v) or v < 0.0:
            raise ValueError(f"--t2-stage-weights entries must be finite and >= 0, got {spec!r}")
        vals.append(v)
    if sum(vals) <= 0.0:
        raise ValueError(f"--t2-stage-weights must have at least one positive weight, got {spec!r}")
    if len(vals) in (6, 7, 8, 9, 10):
        return tuple(vals)
    return (vals[0], vals[1], vals[2], vals[3] if len(vals) == 4 else 1.0)


def parse_stage_tau(spec):
    """Parse --t2-stage-tau 'tau_0,...,tau_7[,tau_8,tau_9]' (8 or 10 floats for stages 0..7 or 0..9; 0 = disabled) -> tuple or None."""
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) not in (8, 10):
        raise ValueError(
            f"--t2-stage-tau must have 8 or 10 comma-separated floats for stages 0..7 (or 0..9), got {spec!r}"
        )
    vals = []
    for p in parts:
        v = float(p)
        if not np.isfinite(v) or v < 0.0:
            raise ValueError(f"--t2-stage-tau entries must be finite and >= 0, got {spec!r}")
        vals.append(v)
    if not any(v > 0.0 for v in vals):
        return None
    return tuple(vals)


_LVIEW_FATE_OFF_BY_PLANES = {
    3 * D_UNIT_LEGACY + 8: 2 * D_UNIT_LEGACY + 2,             # 47 -> 28
    3 * D_UNIT + 8: 2 * D_UNIT + 2,                           # 53 -> 32
    3 * D_UNIT_SPELLS + 8: 2 * D_UNIT_SPELLS + 2,             # 56 -> 34
    3 * D_UNIT_SPELLS + 10: 2 * D_UNIT_SPELLS + 2,            # 58 -> 34
    3 * D_UNIT_SPELLS_FULL + 8: 2 * D_UNIT_SPELLS_FULL + 2,   # 68 -> 42
    3 * D_UNIT_SPELLS_FULL + 10: 2 * D_UNIT_SPELLS_FULL + 2,  # 70 -> 42
}


def _lview_fates_key(planes):
    """Exact per-cell enemy-fate bitmask [M, CELLS] uint8 from lview decision planes:
      - legacy 26-plane lview: planes 13..16 (`LV_FATE = 13`)
      - arb24 d_unit=13 47-plane lview: planes 28..31
      - arb24 d_unit=15 53-plane lview: planes 32..35 (`LV_FATE_ARB = 32`)
      - arb24 d_unit=16 56/58-plane lview: planes 34..37 (`2 * 16 + 2 = 34`)
      - arb24 d_unit=20 68/70-plane lview: planes 42..45 (`2 * 20 + 2 = 42`)
    Bits: b0=TARGET_STAY, b1=TARGET_KILL, b2=TARGET_UNSUMMON."""
    fate_off = _LVIEW_FATE_OFF_BY_PLANES.get(int(planes.shape[1]), LV_FATE)
    p = planes[:, fate_off : fate_off + LV_FATE_PLANES] > 0.5
    return (
        p[:, 0].to(torch.uint8)
        | (p[:, 1].to(torch.uint8) << 1)
        | (p[:, 2].to(torch.uint8) << 2)
    ).reshape(planes.shape[0], -1)


def _lview_fates_key_from_nflags(nflags):
    """Exact per-cell enemy-fate bitmask [M, CELLS] uint8 directly from arb24 `nflags` (bits 0..2)."""
    return (nflags.to(torch.uint8) & 0x07).reshape(nflags.shape[0], -1)


def _pack_fates_words(fates_u8):
    """Losslessly pack [..., CELLS] uint8 fate codes (values 0..7, 3 bits/cell) into
    [..., ceil(CELLS / 21)] int64 words (21 cells * 3 bits = 63 bits, zero sign overflow)."""
    cells = fates_u8.shape[-1]
    n_words = (cells + 20) // 21
    pad_c = n_words * 21 - cells
    if pad_c > 0:
        fates_u8 = F.pad(fates_u8, (0, pad_c))
    chunks = fates_u8.reshape(*fates_u8.shape[:-1], n_words, 21).to(torch.int64)
    shifts = torch.arange(0, 63, 3, dtype=torch.int64, device=fates_u8.device)
    return (chunks << shifts).sum(dim=-1)
def _make_e_dtype_v1(n_scalars):
    return np.dtype(
        [
            ("kind", "u1"),  # 0: a turn start (opens a group), 1: one of its tier-1 children
            ("n_active", "u1"),
            ("pad", "<u2"),
            ("visits", "<f4"),
            ("active", "<u2", (MAX_ACTIVE,)),
            ("scalars", "<f4", (n_scalars,)),
        ]
    )


def _make_e_dtype(n_scalars):
    # Version 2 (2026-10-07): also each child's searched value and static value
    # for the turn start's mover, and its tier-1 prior (a turn start: its own
    # searched value, NaN, 1).
    return np.dtype(
        [
            ("kind", "u1"),
            ("n_active", "u1"),
            ("pad", "<u2"),
            ("visits", "<f4"),
            ("q", "<f4"),
            ("sv", "<f4"),
            ("prior", "<f4"),
            ("active", "<u2", (MAX_ACTIVE,)),
            ("scalars", "<f4", (n_scalars,)),
        ]
    )


E_DTYPE_V1_S16 = _make_e_dtype_v1(N_SCALARS_S16)
E_DTYPE_V1 = _make_e_dtype_v1(N_SCALARS)
E_DTYPE_S16 = _make_e_dtype(N_SCALARS_S16)
E_DTYPE = _make_e_dtype(N_SCALARS)
E_REC_BYTES_S16 = 20 + 2 * MAX_ACTIVE + 4 * N_SCALARS_S16
E_REC_BYTES = 20 + 2 * MAX_ACTIVE + 4 * N_SCALARS
assert E_DTYPE_S16.itemsize == E_REC_BYTES_S16
assert E_DTYPE.itemsize == E_REC_BYTES

T2_REC_BYTES_S16 = 16 + 4 * MAX_ACTIVE + 8 * N_SCALARS_S16  # 528 at 7x7, 912 at 10x10
T2_REC_BYTES = 16 + 4 * MAX_ACTIVE + 8 * N_SCALARS  # 576 at 7x7, 960 at 10x10
T2_KID_BYTES = 12


def _make_t2_dtype(n_scalars):
    return np.dtype(
        [
            ("rn", "u1"),
            ("nn", "u1"),
            ("stage", "u1"),
            # 1: the values average sink returns only (-1 = no target); 0: older
            # records, whose values averaged every visit (intermediate ones too).
            ("sink", "u1"),
            ("kids", "<u2"),
            ("turn", "<u2"),
            ("n", "<f4"),
            ("q", "<f4"),
            ("ract", "<u2", (MAX_ACTIVE,)),
            ("rscal", "<f4", (n_scalars,)),
            ("nact", "<u2", (MAX_ACTIVE,)),
            ("nscal", "<f4", (n_scalars,)),
        ]
    )


T2_DTYPE_S16 = _make_t2_dtype(N_SCALARS_S16)
T2_DTYPE = _make_t2_dtype(N_SCALARS)
assert T2_DTYPE_S16.itemsize == T2_REC_BYTES_S16
assert T2_DTYPE.itemsize == T2_REC_BYTES
KID_DTYPE = np.dtype([("cell", "u1"), ("slot", "u1"), ("pad", "<u2"), ("n", "<f4"), ("q", "<f4")])
assert KID_DTYPE.itemsize == T2_KID_BYTES
KID_V2_VERSION = 2
T2_KID_V2_BYTES = 16
KID_V2_DTYPE = np.dtype(
    [
        ("cell", "u1"),      # src (0..=CELLS)
        ("slot", "u1"),      # slot (0..127)
        ("dst", "u1"),       # explicit dst (0..CELLS-1)
        ("kid_tag", "u1"),   # low byte tag
        ("kid_tag2", "u1"),  # high byte tag (harvested min_turns)
        ("pad0", "u1"),
        ("pad1", "u1"),
        ("pad2", "u1"),
        ("n", "<f4"),
        ("q", "<f4"),
    ]
)
assert KID_V2_DTYPE.itemsize == T2_KID_V2_BYTES

OLD_REC_BYTES_S16 = 4 + 4 * MAX_ACTIVE + 8 * N_SCALARS_S16
OLD_REC_BYTES = 4 + 4 * MAX_ACTIVE + 8 * N_SCALARS


def _make_old_dtype(n_scalars):
    return np.dtype(
        [
            ("rn", "u1"),
            ("nn", "u1"),
            ("pad", "<u2"),
            ("ract", "<u2", (MAX_ACTIVE,)),
            ("rscal", "<f4", (n_scalars,)),
            ("nact", "<u2", (MAX_ACTIVE,)),
            ("nscal", "<f4", (n_scalars,)),
        ]
    )


OLD_DTYPE_S16 = _make_old_dtype(N_SCALARS_S16)
OLD_DTYPE = _make_old_dtype(N_SCALARS)
assert OLD_DTYPE_S16.itemsize == OLD_REC_BYTES_S16
assert OLD_DTYPE.itemsize == OLD_REC_BYTES


def _read_header(path, magic, itemsize):
    with open(path, "rb") as f:
        head = f.read(16)
    assert head[:4] == magic, (path, head[:4])
    count, rec = np.frombuffer(head[8:16], "<u4")
    assert rec == itemsize, (path, rec)
    return int(count)


def _read_header_any(path, magic, valid_sizes):
    with open(path, "rb") as f:
        head = f.read(16)
    assert head[:4] == magic, (path, head[:4])
    count, rec = np.frombuffer(head[8:16], "<u4")
    rec = int(rec)
    assert rec in valid_sizes, (path, rec, valid_sizes)
    return int(count), rec


def _read_into(path, dest, itemsize):
    if len(dest) == 0:
        return
    with open(path, "rb") as f:
        f.seek(16)
        got = f.readinto(dest.view(np.uint8))
    assert got == len(dest) * itemsize, (path, got)


def _read_t2_into(path, dest, rec_bytes, n_scalars):
    if len(dest) == 0:
        return
    if rec_bytes == dest.dtype.itemsize:
        _read_into(path, dest, rec_bytes)
    elif rec_bytes == T2_REC_BYTES_S16 and n_scalars == N_SCALARS:
        tmp = np.empty(len(dest), T2_DTYPE_S16)
        _read_into(path, tmp, T2_REC_BYTES_S16)
        for k in T2_DTYPE_S16.names:
            if k not in ("rscal", "nscal"):
                dest[k] = tmp[k]
        dest["rscal"] = upcast_mp_scalars(tmp["rscal"], turn=tmp["turn"], exact_turn=True)
        dest["nscal"] = upcast_mp_scalars(tmp["nscal"], turn=tmp["turn"], exact_turn=True)
    else:
        assert rec_bytes == T2_REC_BYTES and n_scalars == N_SCALARS_S16, (path, rec_bytes, n_scalars)
        tmp = np.empty(len(dest), T2_DTYPE)
        _read_into(path, tmp, T2_REC_BYTES)
        for k in T2_DTYPE.names:
            if k not in ("rscal", "nscal"):
                dest[k] = tmp[k]
        dest["rscal"] = tmp["rscal"][:, :N_SCALARS_S16]
        dest["nscal"] = tmp["nscal"][:, :N_SCALARS_S16]


def _read_old_into(path, dest, rec_bytes, n_scalars):
    if len(dest) == 0:
        return
    if rec_bytes == dest.dtype.itemsize:
        _read_into(path, dest, rec_bytes)
    elif rec_bytes == OLD_REC_BYTES_S16 and n_scalars == N_SCALARS:
        tmp = np.empty(len(dest), OLD_DTYPE_S16)
        _read_into(path, tmp, OLD_REC_BYTES_S16)
        for k in OLD_DTYPE_S16.names:
            if k not in ("rscal", "nscal"):
                dest[k] = tmp[k]
        dest["rscal"] = upcast_mp_scalars(tmp["rscal"], turn=None, exact_turn=False)
        dest["nscal"] = upcast_mp_scalars(tmp["nscal"], turn=None, exact_turn=False)
    else:
        assert rec_bytes == OLD_REC_BYTES and n_scalars == N_SCALARS_S16, (path, rec_bytes, n_scalars)
        tmp = np.empty(len(dest), OLD_DTYPE)
        _read_into(path, tmp, OLD_REC_BYTES)
        for k in OLD_DTYPE.names:
            if k not in ("rscal", "nscal"):
                dest[k] = tmp[k]
        dest["rscal"] = tmp["rscal"][:, :N_SCALARS_S16]
        dest["nscal"] = tmp["nscal"][:, :N_SCALARS_S16]


def read_chunk(path, magic, dtype):
    with open(path, "rb") as f:
        head = f.read(16)
        assert head[:4] == magic, (path, head[:4])
        count, rec = np.frombuffer(head[8:16], "<u4")
        assert rec == dtype.itemsize, (path, rec)
        return np.frombuffer(f.read(), dtype, count=count)


# Per record of the last load_t2 call: from a t2h/ (harvested) chunk.
LOAD_T2_HARVESTED = np.zeros(0, bool)
# Per record of the last load_t2_arb call: from a t2/ (sub == "t2") chunk.
LOAD_T2_IS_T2 = np.zeros(0, bool)
# Per record of the last load_t2 call: its rank targets (lattice-gen --rank-visits, `.rank` side files of t2r/: the
# searched values of the turns found below the node, descending; NaN beyond those), or None if no chunk had any.
RANKS = 512
RANK_DTYPE = np.dtype([("m", "<u4"), ("v", "<f4", (RANKS,))])
LOAD_T2_RANKS = None
# Per kid of the last load_t2 call: k-th birth CDF targets (lattice-gen --kth-cdf, `.kth` side files of t2c/): the
# first KTH_BIRTHS turns found through the kid, each (location, scale, static) on the logit scale; NaN padded.
KTH_BIRTHS = 8
KTH_DTYPE = np.dtype([("t", "<f2", (KTH_BIRTHS, 3))])
LOAD_T2_KTH = None
# Per-dir record origins from the last load_t2 call: list of (dir_path, count_or_idx_array) for --hash-holdout.
LOAD_T2_ORIGIN = []
# Per-dir group counts from the last load_energy call: list of (dir_path, group_count) for --hash-holdout.
LOAD_ENERGY_GROUP_DIRS = []


def board_state_holdout_mask(active, n_active, scalars, holdout_every, chunk_rows=65536):
    """Per-record deterministic holdout mask via CRC32 of canonical board-state bytes:
    sorted active feature indices (`active[:n_active]` with inactive slots masked to 0xFFFF)
    plus normalized `scalars` (`-0.0 -> +0.0`). Identical board states ALWAYS land in the same
    train/holdout split (0.00% exact-duplicate leakage), invariant to sliding-window directory
    membership and record ordering."""
    n = len(n_active)
    if n == 0 or holdout_every <= 0:
        return np.zeros(n, dtype=bool)
    out = np.empty(n, dtype=bool)
    n_max = active.shape[1]
    slots = np.arange(n_max, dtype=np.uint16)[None, :]
    ab = n_max * 2
    sb = scalars.shape[1] * 4
    for lo in range(0, n, chunk_rows):
        hi = min(lo + chunk_rows, n)
        m = hi - lo
        na = np.asarray(n_active[lo:hi], dtype=np.uint16)
        act_sub = np.asarray(active[lo:hi], dtype=np.uint16)
        live = slots < na[:, None]
        a_canon = np.where(live, act_sub, np.uint16(0xFFFF))
        a_canon.sort(axis=1)
        s_sub = np.asarray(scalars[lo:hi], dtype=np.float32)
        s_canon = np.where(s_sub == 0.0, np.float32(0.0), s_sub)
        a_bytes = np.ascontiguousarray(a_canon, dtype="<u2")
        s_bytes = np.ascontiguousarray(s_canon, dtype="<f4")
        amv = memoryview(a_bytes).cast("B")
        smv = memoryview(s_bytes).cast("B")
        out[lo:hi] = np.fromiter(
            ((zlib.crc32(smv[i * sb : (i + 1) * sb], zlib.crc32(amv[i * ab : (i + 1) * ab])) % holdout_every) == 0 for i in range(m)),
            dtype=bool,
            count=m,
        )
    return out


def hash_holdout_mask(dir_items, holdout_every):
    """Per-record deterministic holdout mask via CRC32 of '{basename(dir)}:{local_idx}'.
    dir_items: sequence of (dir_path, count_or_idx_array) in exact concatenation order.
    Invariant to adding or dropping other directories from the sliding window."""
    parts = []
    for d, item in dir_items:
        base = os.path.basename(os.path.normpath(d))
        if isinstance(item, (int, np.integer)):
            cnt = int(item)
            if cnt <= 0:
                continue
            if holdout_every <= 0:
                parts.append(np.zeros(cnt, dtype=bool))
            else:
                parts.append(
                    np.fromiter(
                        ((zlib.crc32(f"{base}:{i}".encode()) % holdout_every) == 0 for i in range(cnt)),
                        dtype=bool,
                        count=cnt,
                    )
                )
        else:
            n = len(item)
            if n == 0:
                continue
            if holdout_every <= 0:
                parts.append(np.zeros(n, dtype=bool))
            else:
                parts.append(
                    np.fromiter(
                        ((zlib.crc32(f"{base}:{int(i)}".encode()) % holdout_every) == 0 for i in item),
                        dtype=bool,
                        count=n,
                    )
                )
    return np.concatenate(parts) if parts else np.zeros(0, dtype=bool)


def _t1_dir_counts(dirs):
    """Read 16-byte MSTP headers for each dir's t1/chunk_*.bin to recover exact per-dir raw record counts."""
    out = []
    for d in dirs:
        tot = 0
        for f in sorted(glob.glob(os.path.join(d, "t1", "chunk_*.bin"))):
            with open(f, "rb") as fh:
                head = fh.read(16)
            assert head[:4] == b"MSTP", f
            _, count, _ = np.frombuffer(head[4:], "<u4")
            tot += int(count)
        out.append((d, tot))
    return out


def load_t2(dirs, old=False, sub="t2", min_turns=0, drop_t2h_kids=False, n_scalars=N_SCALARS):
    """Records and kids from each dir's `sub` (t2/, t2m/: rooted records
    with mean targets, t2b/: back-filled from tier 1); with `old`, only chunks with `.old` side files
    (--teacher-view) and those too. Auto-detects legacy 16-scalar (`T2_REC_BYTES_S16` / `OLD_REC_BYTES_S16`)
    and 22-scalar (`T2_REC_BYTES` / `OLD_REC_BYTES`) chunks by header `rec_bytes`."""
    global LOAD_T2_HARVESTED, LOAD_T2_RANKS, LOAD_T2_KTH, LOAD_T2_ORIGIN
    n_scalars = int(n_scalars)
    assert n_scalars in VALID_N_SCALARS, n_scalars
    t2_dt = T2_DTYPE_S16 if n_scalars == N_SCALARS_S16 else T2_DTYPE
    old_dt = OLD_DTYPE_S16 if n_scalars == N_SCALARS_S16 else OLD_DTYPE
    # A comma list (e.g. "t2,t2b") reads each; dirs without one skip it.
    path_dirs = [(d, p) for d in dirs for sb in sub.split(",") for p in sorted(glob.glob(os.path.join(d, sb, "chunk_*.bin")))]
    if old:
        path_dirs = [(d, p) for d, p in path_dirs if os.path.exists(p[:-4] + ".old")]
    if not min_turns and path_dirs:
        # Fast pre-allocated readinto path: single allocation for recs/kids, no double-copy concatenate.
        meta = []
        tot_r = tot_k = 0
        any_rank = any_kth = False
        dir_counts = []
        for d, p in path_dirs:
            nr, rb = _read_header_any(p, b"MLT2", (T2_REC_BYTES_S16, T2_REC_BYTES))
            nk = _read_header(p[:-4] + ".kids", b"MLTK", KID_DTYPE.itemsize)
            rk = p[:-4] + ".rank"
            has_rk = os.path.exists(rk)
            if has_rk:
                assert _read_header(rk, b"MLTR", RANK_DTYPE.itemsize) == nr, p
                any_rank = True
            kt = p[:-4] + ".kth"
            has_kt = os.path.exists(kt)
            if has_kt:
                assert _read_header(kt, b"MLTC", KTH_DTYPE.itemsize) == nk, p
                any_kth = True
            old_rb = 0
            if old:
                onr, old_rb = _read_header_any(p[:-4] + ".old", b"MLTO", (OLD_REC_BYTES_S16, OLD_REC_BYTES))
                assert onr == nr, p
            meta.append((p, nr, rb, nk, os.path.basename(os.path.dirname(p)) == "t2h", has_rk, has_kt, old_rb))
            if dir_counts and dir_counts[-1][0] == d:
                dir_counts[-1][1] += nr
            else:
                dir_counts.append([d, nr])
            tot_r += nr
            tot_k += nk
        recs = np.empty(tot_r, t2_dt)
        kids = np.empty(tot_k, KID_DTYPE)
        harv = np.empty(tot_r, bool)
        olds = np.empty(tot_r, old_dt) if old else None
        ranks = np.full((tot_r, RANKS), np.nan, np.float16) if any_rank else None
        kths = np.full((tot_k, KTH_BIRTHS, 3), np.nan, np.float16) if any_kth else None
        rp = kp = 0
        for p, nr, rb, nk, is_t2h, has_rk, has_kt, old_rb in meta:
            rs = recs[rp : rp + nr]
            ks = kids[kp : kp + nk]
            _read_t2_into(p, rs, rb, n_scalars)
            _read_into(p[:-4] + ".kids", ks, KID_DTYPE.itemsize)
            assert int(rs["kids"].sum()) == nk, p
            if drop_t2h_kids and is_t2h:
                ks["q"] = -1
            harv[rp : rp + nr] = is_t2h
            if has_rk:
                rr = read_chunk(p[:-4] + ".rank", b"MLTR", RANK_DTYPE)
                ranks[rp : rp + nr] = rr["v"].astype(np.float16)
            if has_kt:
                kk = read_chunk(p[:-4] + ".kth", b"MLTC", KTH_DTYPE)
                kths[kp : kp + nk] = kk["t"]
            if old:
                _read_old_into(p[:-4] + ".old", olds[rp : rp + nr], old_rb, n_scalars)
            rp += nr
            kp += nk
        LOAD_T2_HARVESTED = harv
        LOAD_T2_KTH = kths
        LOAD_T2_RANKS = ranks
        LOAD_T2_ORIGIN = [(d, cnt) for d, cnt in dir_counts]
        if old:
            return recs, kids, olds
        return recs, kids
    recs, kids, olds, harv, ranks, kths, origins = [], [], [], [], [], [], []
    dir_local_off = {}
    for d, p in path_dirs:
        nr, rb = _read_header_any(p, b"MLT2", (T2_REC_BYTES_S16, T2_REC_BYTES))
        r = np.empty(nr, t2_dt)
        _read_t2_into(p, r, rb, n_scalars)
        k = read_chunk(p[:-4] + ".kids", b"MLTK", KID_DTYPE)
        assert int(r["kids"].sum()) == len(k), p
        orig_nr = len(r)
        off_d = dir_local_off.get(d, 0)
        dir_local_off[d] = off_d + orig_nr
        local_idx = np.arange(off_d, off_d + orig_nr, dtype=np.int64)
        if min_turns and os.path.basename(os.path.dirname(p)) == "t2h":
            # Harvested records: the number of turns behind the value sits in
            # each kid's pad high byte (lattice-gen kid_tag2); keep those with
            # at least min_turns (few explored completions = a lower bound).
            nk = r["kids"].astype(np.int64)
            off = np.cumsum(nk) - nk
            keep = (k["pad"][off].astype(np.int64) >> 8) >= min_turns
            r, k = r[keep], k[np.repeat(keep, nk)]
            local_idx = local_idx[keep]
        if drop_t2h_kids and os.path.basename(os.path.dirname(p)) == "t2h":
            # Harvested kid targets off: those records train node values only.
            k = k.copy()
            k["q"] = -1
        rk = p[:-4] + ".rank"
        if os.path.exists(rk):
            rr = read_chunk(rk, b"MLTR", RANK_DTYPE)
            assert len(rr) == len(r), p
            ranks.append(rr["v"].astype(np.float16))
        else:
            ranks.append(None)
        kt = p[:-4] + ".kth"
        if os.path.exists(kt):
            kk = read_chunk(kt, b"MLTC", KTH_DTYPE)
            assert len(kk) == len(k), (p, len(kk), len(k))
            kths.append(kk["t"])
        else:
            kths.append(None)
        recs.append(r)
        kids.append(k)
        origins.append((d, local_idx))
        harv.append(np.full(len(r), os.path.basename(os.path.dirname(p)) == "t2h"))
        if old:
            onr, old_rb = _read_header_any(p[:-4] + ".old", b"MLTO", (OLD_REC_BYTES_S16, OLD_REC_BYTES))
            assert onr == len(r), p
            o = np.empty(onr, old_dt)
            _read_old_into(p[:-4] + ".old", o, old_rb, n_scalars)
            olds.append(o)
    LOAD_T2_HARVESTED = np.concatenate(harv) if harv else np.zeros(0, bool)
    LOAD_T2_ORIGIN = origins
    LOAD_T2_KTH = None
    if any(x is not None for x in kths):
        LOAD_T2_KTH = np.concatenate([x if x is not None else np.full((len(kk_), KTH_BIRTHS, 3), np.nan, np.float16) for x, kk_ in zip(kths, kids)])
    LOAD_T2_RANKS = None
    if any(x is not None for x in ranks):
        LOAD_T2_RANKS = np.concatenate([x if x is not None else np.full((len(r), RANKS), np.nan, np.float16) for x, r in zip(ranks, recs)])
    if not recs:
        if old:
            return np.zeros(0, t2_dt), np.zeros(0, KID_DTYPE), np.zeros(0, old_dt)
        return np.zeros(0, t2_dt), np.zeros(0, KID_DTYPE)
    if old:
        return np.concatenate(recs), np.concatenate(kids), np.concatenate(olds)
    return np.concatenate(recs), np.concatenate(kids)


# The trunk's input is a full-turn position only (2026-10-04, the user's
# call): unit and graveyard planes (steps.rs P_UNITS..P_GRAVE, 0..13), plus
# water (plane 25, LV_WATER, inserted at PosNet plane idx 13), and the
# position scalars (money, reinforcements, turns left: scalars 0..12), plus
# one constant plane. Decision planes and stage flags -- partial turns --
# are not part of it; they reach tier 2 only, on top of the trunk.
POS_BOARD_PLANES = 13
POS_PLANES = 14
LEGACY_POS_PLANES = 13
POS_SCALARS_S16 = 13
POS_SCALARS_S22 = POS_SCALARS_S16 + N_MP_SCALARS  # 19 (sc[0..13] + sc[16..22])
POS_SCALARS = POS_SCALARS_S16
P_NEXT = 16
HEX_PLANES_COUNT = 3


def pos_scalars_for(n_scalars):
    """Number of position scalars fed into PosNet: 13 for n_scalars=16 (sc[0..13]),
    19 for n_scalars=22 (sc[0..13] + sc[16..22], skipping T2-only stage scalars sc[13..16])."""
    n_scalars = int(n_scalars)
    if n_scalars == N_SCALARS_S16:
        return POS_SCALARS_S16
    if n_scalars == N_SCALARS:
        return POS_SCALARS_S22
    raise ValueError(f"Unsupported n_scalars={n_scalars}; expected one of {VALID_N_SCALARS}")


def make_hex_planes(n=None):
    """3 canonical static [1, 3, N, N] hex geometry planes (all x<->y symmetric; inputs are mover-relative):
    (0) hex neighbor degree / 6 (180°-invariant), (1) mover forward progress (x+y)/(2N-2), (2) flank distance |x-y|/(N-1) (180°-invariant)."""
    n = N if n is None else n
    dirs = ((-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1))
    out = torch.zeros(1, HEX_PLANES_COUNT, n, n, dtype=torch.float32)
    denom2 = float(max(2 * (n - 1), 1))
    denom1 = float(max(n - 1, 1))
    for y in range(n):
        for x in range(n):
            deg = sum(1 for dx, dy in dirs if 0 <= x + dx < n and 0 <= y + dy < n)
            out[0, 0, y, x] = deg / 6.0
            out[0, 1, y, x] = (x + y) / denom2
            out[0, 2, y, x] = abs(x - y) / denom1
    return out


def build_hex_dist_matrix(n=None):
    """Static [CELLS, CELLS] int64 hex distance matrix matching crates/games/minions/src/map.rs::dist."""
    n = N if n is None else n
    cells = n * n
    out = torch.empty((cells, cells), dtype=torch.int64)
    for u in range(cells):
        xu, yu = u % n, u // n
        for v in range(cells):
            dx = xu - (v % n)
            dy = yu - (v // n)
            out[u, v] = max(abs(dx), abs(dy), abs(dx + dy))
    return out


def build_move_offsets():
    """Exact 37 hex relative move offsets (dx, dy) matching crates/games/minions/src/turn.rs::OFFSETS."""
    out = [(0, 0)]
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if max(abs(dx), abs(dy), abs(dx + dy)) <= 3 and not (dx == 0 and dy == 0):
                out.append((dx, dy))
    assert len(out) == 37, len(out)
    return out


def build_move_dest(n=None):
    """Exact MOVE_DEST[CELLS, 37] flat index table & valid mask matching crates/games/minions/src/turn.rs::MOVE_DEST."""
    n = N if n is None else n
    cells = n * n
    offsets = build_move_offsets()
    flat_idx = torch.zeros(cells * 37, dtype=torch.int64)
    valid = torch.zeros(cells, 37, dtype=torch.float32)
    for c in range(cells):
        x, y = c % n, c // n
        for k, (dx, dy) in enumerate(offsets):
            nx, ny = x + dx, y + dy
            if 0 <= nx < n and 0 <= ny < n:
                flat_idx[c * 37 + k] = c * cells + (ny * n + nx)
                valid[c, k] = 1.0
            else:
                flat_idx[c * 37 + k] = c * cells
    return flat_idx, valid


class HexBiasTfBlock(nn.Module):
    """Zero-init transformer block for PosNet (--pos-tf) with static learned relative hex-distance bias
    and native opset-17 LayerNorm (TRT FP32-accumulated, no FP16 Pow/ReduceMean overflow, no RoPE matmuls).
    Takes and returns [B, C, N, N]."""

    def __init__(self, ch, heads=4, ffn_mult=8 / 3):
        super().__init__()
        assert ch % heads == 0, (ch, heads)
        self.heads, self.hd = heads, ch // heads
        self.n1, self.n2 = nn.LayerNorm(ch), nn.LayerNorm(ch)
        self.qkv = nn.Linear(ch, 3 * ch, bias=False)
        self.o = nn.Linear(ch, ch, bias=False)
        self.hid = int(round(ch * ffn_mult / 8)) * 8
        self.up = nn.Linear(ch, 2 * self.hid, bias=False)
        self.down = nn.Linear(self.hid, ch, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(heads, 2 * N - 1))
        self.register_buffer("dist_idx", build_hex_dist_matrix(N), persistent=False)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x):
        c, nt = self.heads * self.hd, N * N
        t = x.reshape(-1, c, nt).transpose(1, 2)  # [B, CELLS, C]
        qkv = self.qkv(self.n1(t)).reshape(-1, nt, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = self.rel_bias[:, self.dist_idx].unsqueeze(0).to(dtype=q.dtype)  # [1, H, CELLS, CELLS]
        if torch.onnx.is_in_onnx_export():
            y = torch.softmax(q @ k.transpose(-1, -2) * (self.hd ** -0.5) + bias, -1) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        t = t + self.o(y.transpose(1, 2).reshape(-1, nt, c))
        gu = self.up(self.n2(t))
        g, u = gu[..., : self.hid], gu[..., self.hid :]
        t = t + self.down(F.silu(g) * u)
        return t.transpose(1, 2).reshape(-1, c, N, N)


class Conv3x3PoolHead(nn.Module):
    """Conv3x3(ch->16)+norm2d+SiLU -> [Conv1x1(16->4)+norm2d+SiLU flat, GAP(16), GMP(16)]
    -> LayerNorm -> Linear(4*CELLS+32 -> 64) -> SiLU -> Linear(64 -> out_dim).
    Works for both 7x7 (CELLS=49) and board10 (CELLS=100)."""

    def __init__(self, ch, out_dim=1, zero_init=False):
        super().__init__()
        self.c3 = nn.Sequential(nn.Conv2d(ch, 16, 3, padding=1, bias=False), norm2d(16), nn.SiLU())
        self.sp = nn.Sequential(nn.Conv2d(16, 4, 1, bias=False), norm2d(4), nn.SiLU(), nn.Flatten())
        self.mlp = nn.Sequential(
            nn.LayerNorm(4 * CELLS + 32),
            nn.Linear(4 * CELLS + 32, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )
        if zero_init:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, y):
        z = self.c3(y)
        feat = torch.cat([self.sp(z), z.mean(dim=(2, 3)), z.amax(dim=(2, 3))], dim=1)
        return self.mlp(feat)


class RichValueHead(nn.Module):
    """Conv3x3Pool-style ValueHead for PosNet (--t1-rich-head): returns [B] value logits."""

    def __init__(self, ch):
        super().__init__()
        self.head = Conv3x3PoolHead(ch, out_dim=1, zero_init=False)

    def forward(self, h):
        return self.head(h).squeeze(1)


class MoveGather(nn.Module):
    """Zero-init Q(src).K(dst) (16d) bilinear gather over static MOVE_DEST[CELLS, 37]
    for move prior and move value logits (--kid-move-gather). Exact 0.0 at step 0."""

    def __init__(self, ch, dim=16):
        super().__init__()
        self.dim = dim
        self.q = nn.Conv2d(ch, 2 * dim, 1, bias=False)
        self.k = nn.Conv2d(ch, 2 * dim, 1, bias=False)
        nn.init.zeros_(self.q.weight)
        flat_idx, valid = build_move_dest(N)
        self.register_buffer("flat_idx", flat_idx, persistent=False)
        self.register_buffer("scale_mask", (valid * (dim ** -0.5)).unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, y):
        d = self.dim
        q = self.q(y).reshape(-1, 2, d, CELLS).transpose(2, 3)  # [B, 2, CELLS, D]
        k = self.k(y).reshape(-1, 2, d, CELLS)  # [B, 2, D, CELLS]
        sim = torch.matmul(q, k).reshape(-1, 2, CELLS * CELLS)  # [B, 2, CELLS*CELLS]
        dots = sim.index_select(2, self.flat_idx).reshape(-1, 2, CELLS, 37)
        dots = dots * self.scale_mask.to(dtype=dots.dtype)
        return dots[:, 0], dots[:, 1]


class PosNet(ResNet):
    """The steps ResNet on full-turn positions: reads the steps feature
    layout but only its position channels (sc[0..13] for n_scalars=16,
    or sc[0..13] + sc[16..22] for n_scalars=22, skipping T2-only stage scalars sc[13..16])."""

    def __init__(self, ch, blocks, hex_planes=False, rich_head=False, pos_tf=0, n_scalars=N_SCALARS):
        super().__init__(ch, blocks, n_scalars=n_scalars)
        self.n_scalars = int(n_scalars)
        self.pos_scalars = pos_scalars_for(self.n_scalars)
        self.hex_planes = bool(hex_planes)
        self.rich_head = bool(rich_head)
        self.pos_tf = int(pos_tf)
        in_ch = POS_PLANES + self.pos_scalars + 1 + (HEX_PLANES_COUNT if self.hex_planes else 0)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1, bias=False), norm2d(ch), nn.ReLU()
        )
        if self.hex_planes:
            self.register_buffer("hex_geom", make_hex_planes(N), persistent=False)
        self.tf_blocks = nn.Sequential(*[HexBiasTfBlock(ch, heads=4) for _ in range(self.pos_tf)]) if self.pos_tf > 0 else None
        if self.rich_head:
            self.head = RichValueHead(ch)

    def inputs(self, x):
        b = x.shape[0]
        all_p = x[:, :SPARSE_DIM].reshape(b, SPARSE_PLANES, N, N)
        planes = torch.cat([all_p[:, :POS_BOARD_PLANES], all_p[:, LV_WATER : LV_WATER + 1]], 1)
        sc_raw = x[:, SPARSE_DIM : SPARSE_DIM + self.n_scalars]
        if self.n_scalars == N_SCALARS_S16:
            sc_pos = sc_raw[:, :POS_SCALARS_S16]
        else:
            sc_pos = torch.cat([sc_raw[:, :POS_SCALARS_S16], sc_raw[:, N_SCALARS_S16 : self.n_scalars]], 1)
        sc = sc_pos.reshape(b, self.pos_scalars, 1, 1).expand(b, self.pos_scalars, N, N)
        parts = [planes, sc, torch.ones(b, 1, N, N, device=x.device, dtype=x.dtype)]
        if self.hex_planes:
            parts.append(self.hex_geom.to(dtype=x.dtype).expand(b, -1, -1, -1))
        return torch.cat(parts, 1)

    def forward(self, x):
        h = self.blocks(self.stem(self.inputs(x)))
        if self.tf_blocks is not None:
            h = self.tf_blocks(h)
        return self.head(h)


def widen_pos_stem_mp(w):
    """Widen a 16-scalar 26-plane PosNet stem.0.weight (28 or 31 in_ch) to 22-scalar (34 or 37)
    by inserting 6 exact 0.0 multi-point scalar channels at dim-1 index POS_PLANES + 13 (27),
    right after sc[0..13] and before ones(1) / hex_geom."""
    s16_in = (
        POS_PLANES + POS_SCALARS_S16 + 1,
        POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
    )
    if w.shape[1] not in s16_in:
        return w, False
    idx = POS_PLANES + POS_SCALARS_S16
    z = torch.zeros((w.shape[0], N_MP_SCALARS, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
    return torch.cat([w[:, :idx], z, w[:, idx:]], 1), True


def widen_resnet_stem_mp(w):
    """Widen a 16-scalar 26-plane ResNet stem.0.weight (42 in_ch) to 22-scalar (48)
    by appending 6 exact 0.0 multi-point scalar channels at dim-1 index 42..48."""
    if w.shape[1] != SPARSE_PLANES + N_SCALARS_S16:
        return w, False
    z = torch.zeros((w.shape[0], N_MP_SCALARS, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
    return torch.cat([w, z], 1), True


def widen_t2_inp_mp(w, c_trunk):
    """Widen a 16-scalar 26-plane T2Net inp.0.weight (c_trunk + 26 + 16) to 22-scalar (c_trunk + 26 + 22)
    by appending 6 exact 0.0 multi-point scalar channels at dim-1 index old_in..old_in+6."""
    if w.shape[1] != c_trunk + SPARSE_PLANES + N_SCALARS_S16:
        return w, False
    z = torch.zeros((w.shape[0], N_MP_SCALARS, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
    return torch.cat([w, z], 1), True


def widen_pos_stem_weight(w, n_scalars=None):
    """Widen a legacy 25-plane PosNet stem.0.weight (27/30 for s16, or 33/36 for s22) to 26-plane
    (28/31 or 34/37) by inserting an exact 0.0 water channel at dim-1 index POS_BOARD_PLANES (13)."""
    ps_list = (pos_scalars_for(n_scalars),) if n_scalars is not None else (POS_SCALARS_S16, POS_SCALARS_S22)
    legacy_in = tuple(
        LEGACY_POS_PLANES + ps + 1 + extra
        for ps in ps_list
        for extra in (0, HEX_PLANES_COUNT)
    )
    if w.shape[1] not in legacy_in:
        return w, False
    z = torch.zeros((w.shape[0], 1, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
    return torch.cat([w[:, :POS_BOARD_PLANES], z, w[:, POS_BOARD_PLANES:]], 1), True


def widen_resnet_stem_weight(w, n_scalars=None):
    """Widen a legacy 25-plane ResNet stem.0.weight (41 for s16, 47 for s22) to 26-plane (42 or 48)
    by inserting an exact 0.0 water channel at dim-1 index LV_WATER (25)."""
    ns_list = (int(n_scalars),) if n_scalars is not None else VALID_N_SCALARS
    legacy_in = tuple(LEGACY_SPARSE_PLANES + ns for ns in ns_list)
    if w.shape[1] not in legacy_in:
        return w, False
    z = torch.zeros((w.shape[0], 1, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
    return torch.cat([w[:, :LV_WATER], z, w[:, LV_WATER:]], 1), True


def widen_t2_inp_weight(w, c_trunk, n_scalars=None):
    """Widen a legacy 25-plane T2Net inp.0.weight (c_trunk + 25 + ns) to 26-plane (c_trunk + 26 + ns)
    by inserting an exact 0.0 water channel at dim-1 index c_trunk + LV_WATER (c_trunk + 25)."""
    ns_list = (int(n_scalars),) if n_scalars is not None else VALID_N_SCALARS
    legacy_in = tuple(c_trunk + LEGACY_SPARSE_PLANES + ns for ns in ns_list)
    if w.shape[1] not in legacy_in:
        return w, False
    idx = c_trunk + LV_WATER
    z = torch.zeros((w.shape[0], 1, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
    return torch.cat([w[:, :idx], z, w[:, idx:]], 1), True


def widen_t2_kid_for_exile(sd, policy_bias=EXILE_POLICY_INIT_BIAS, value_bias_margin=EXILE_VALUE_BIAS_MARGIN):
    """Widen a 46-slot (92-ch) T2Net kid head to 47-slot (94-ch) by inserting LV_EXILE_SLOT=46.

    Layout (strictly relative to stay slot `LV_MOVE_OFF = 3`, immune to cross-entropy logit drift):
      - Policy row 46: cloned from stay-policy row old[LV_MOVE_OFF] (idx 3) with
        bias = old_bias[3] + policy_bias (-4.0), paired with self-cell MoveGather `dp[:, :, 0]`
        in `T2Net.forward` so `logit(exile) - logit(stay) == -4.0` everywhere.
      - Old value rows 46..92 shift to 47..93 unchanged.
      - Value row 93: cloned from stay-value row old[46 + LV_MOVE_OFF] (idx 49) with
        bias = old_bias[49] + value_bias_margin (-1.5) — NEVER 0.0 (Carbon #1048 CRITICAL-7),
        paired with self-cell MoveGather `dv[:, :, 0]` so `vlog(exile) - vlog(stay) == -1.5`.
    Returns `(new_sd, widened: bool)`.
    """
    w = sd.get("kid.weight")
    b = sd.get("kid.bias")
    if w is None or b is None:
        return sd, False
    if w.shape[0] != 2 * LV_SLOTS_V46 or b.shape[0] != 2 * LV_SLOTS_V46:
        return sd, False
    stay_pol_idx = LV_MOVE_OFF                 # 3
    stay_val_idx = LV_SLOTS_V46 + LV_MOVE_OFF  # 46 + 3 = 49
    exile_pol_w = w[stay_pol_idx : stay_pol_idx + 1].clone()
    exile_val_w = w[stay_val_idx : stay_val_idx + 1].clone()
    w_new = torch.cat([w[:LV_SLOTS_V46], exile_pol_w, w[LV_SLOTS_V46:], exile_val_w], 0)

    exile_pol_b = b[stay_pol_idx : stay_pol_idx + 1].clone() + float(policy_bias)
    exile_val_b = b[stay_val_idx : stay_val_idx + 1].clone() + float(value_bias_margin)
    b_new = torch.cat([b[:LV_SLOTS_V46], exile_pol_b, b[LV_SLOTS_V46:], exile_val_b], 0)

    out = dict(sd)
    out["kid.weight"] = w_new
    out["kid.bias"] = b_new
    return out, True


def pos_from_res(sd, n_scalars=None):
    """A steps ResNet's weights for a PosNet: the stem keeps the position
    channels (0..13 plus water plane 25 at idx 13), and the constant plane
    takes the turn-start stage flag (fates, scalar 13), so turn starts read
    as before but for the `next` marker, which is dropped. Also auto-widens
    legacy 25-plane PosNet (27/30/33/36 ch) and ResNet (41/47 ch) stems, and
    16-scalar -> 22-scalar stems when `n_scalars == 22`."""
    w = sd["stem.0.weight"]
    pos_26_in = (
        POS_PLANES + POS_SCALARS_S16 + 1,
        POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
        POS_PLANES + POS_SCALARS_S22 + 1,
        POS_PLANES + POS_SCALARS_S22 + 1 + HEX_PLANES_COUNT,
    )
    if w.shape[1] in pos_26_in:
        if n_scalars == N_SCALARS:
            w_mp, mp_w = widen_pos_stem_mp(w)
            if mp_w:
                sd = dict(sd)
                sd["stem.0.weight"] = w_mp
        return sd
    w_widened, widened = widen_pos_stem_weight(w)
    if widened:
        sd = dict(sd)
        if n_scalars == N_SCALARS:
            w_widened, _ = widen_pos_stem_mp(w_widened)
        sd["stem.0.weight"] = w_widened
        return sd
    if w.shape[1] == LEGACY_SPARSE_PLANES + N_SCALARS_S16:
        sd = dict(sd)
        z = torch.zeros((w.shape[0], 1, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
        w_pos = torch.cat(
            [
                w[:, :POS_BOARD_PLANES],
                z,
                w[:, LEGACY_SPARSE_PLANES : LEGACY_SPARSE_PLANES + POS_SCALARS_S16],
                w[:, LEGACY_SPARSE_PLANES + 13 : LEGACY_SPARSE_PLANES + 14],
            ],
            1,
        )
        if n_scalars == N_SCALARS:
            w_pos, _ = widen_pos_stem_mp(w_pos)
        sd["stem.0.weight"] = w_pos
        return sd
    if w.shape[1] == SPARSE_PLANES + N_SCALARS_S16:
        sd = dict(sd)
        w_pos = torch.cat(
            [
                w[:, :POS_BOARD_PLANES],
                w[:, LV_WATER : LV_WATER + 1],
                w[:, SPARSE_PLANES : SPARSE_PLANES + POS_SCALARS_S16],
                w[:, SPARSE_PLANES + 13 : SPARSE_PLANES + 14],
            ],
            1,
        )
        if n_scalars == N_SCALARS:
            w_pos, _ = widen_pos_stem_mp(w_pos)
        sd["stem.0.weight"] = w_pos
        return sd
    if w.shape[1] == LEGACY_SPARSE_PLANES + N_SCALARS:
        sd = dict(sd)
        z = torch.zeros((w.shape[0], 1, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
        sd["stem.0.weight"] = torch.cat(
            [
                w[:, :POS_BOARD_PLANES],
                z,
                w[:, LEGACY_SPARSE_PLANES : LEGACY_SPARSE_PLANES + POS_SCALARS_S16],
                w[:, LEGACY_SPARSE_PLANES + N_SCALARS_S16 : LEGACY_SPARSE_PLANES + N_SCALARS],
                w[:, LEGACY_SPARSE_PLANES + 13 : LEGACY_SPARSE_PLANES + 14],
            ],
            1,
        )
        return sd
    assert w.shape[1] == SPARSE_PLANES + N_SCALARS, w.shape
    sd = dict(sd)
    sd["stem.0.weight"] = torch.cat(
        [
            w[:, :POS_BOARD_PLANES],
            w[:, LV_WATER : LV_WATER + 1],
            w[:, SPARSE_PLANES : SPARSE_PLANES + POS_SCALARS_S16],
            w[:, SPARSE_PLANES + N_SCALARS_S16 : SPARSE_PLANES + N_SCALARS],
            w[:, SPARSE_PLANES + 13 : SPARSE_PLANES + 14],
        ],
        1,
    )
    return sd


def promote_rspell_4_to_5_tensor(rspell):
    """Promote 4-ch `[..., 4, 46]` (`[my_hand, pub_spent, my_passed, offer_mask]`) to 5-ch
    `[..., 5, 46]` (`[my_hand, 0, pub_spent, my_passed, offer_mask]`). No-op if already 5-ch."""
    if rspell is None:
        return None
    if rspell.shape[-2] == SPELL_WORLD_CHANNELS:
        return rspell
    assert rspell.shape[-2] == SPELL_CHANNELS, rspell.shape
    z = torch.zeros_like(rspell[..., :1, :])
    return torch.cat([rspell[..., :1, :], z, rspell[..., 1:, :]], dim=-2)


def demote_rspell_5_to_4_tensor(rspell):
    """Slice 5-ch `[..., 5, 46]` (`[my_hand, opp_hand, pub_spent, my_passed, offer_mask]`) to 4-ch
    `[..., 4, 46]` (`[my_hand, pub_spent, my_passed, offer_mask]`). No-op if already 4-ch."""
    if rspell is None:
        return None
    if rspell.shape[-2] == SPELL_CHANNELS:
        return rspell
    assert rspell.shape[-2] == SPELL_WORLD_CHANNELS, rspell.shape
    return torch.cat([rspell[..., :1, :], rspell[..., 2:, :]], dim=-2)


def promote_rspell_4_to_5_np(rspell):
    """NumPy 4-ch `[..., 4, 46]` -> 5-ch `[..., 5, 46]` with zero `opp_hand` channel 1."""
    arr = np.asarray(rspell)
    if arr.shape[-2] == SPELL_WORLD_CHANNELS:
        return arr
    assert arr.shape[-2] == SPELL_CHANNELS, arr.shape
    out = np.zeros(arr.shape[:-2] + (SPELL_WORLD_CHANNELS, arr.shape[-1]), dtype=arr.dtype)
    out[..., 0, :] = arr[..., 0, :]
    out[..., 2:, :] = arr[..., 1:, :]
    return out


def demote_rspell_5_to_4_np(rspell):
    """NumPy 5-ch `[..., 5, 46]` -> 4-ch `[..., 4, 46]` slicing `[0, 2, 3, 4]`."""
    arr = np.asarray(rspell)
    if arr.shape[-2] == SPELL_CHANNELS:
        return arr
    assert arr.shape[-2] == SPELL_WORLD_CHANNELS, arr.shape
    return np.ascontiguousarray(arr[..., RSPELL_4_TO_5_DST_IDX, :])


def widen_spell_encoder_sd_4_to_5(src_sd, src_prefix="", dst_prefix=None):
    """Exact function-preserving 4->5 warm-start weight transfer for `SpellEncoder`:
    maps input channels `[0, 1, 2, 3] -> [0, 2, 3, 4]` and zero-initializes channel `1` (`opp_hand`)
    in both `in_proj.weight` and `ctx_proj.weight` so outputs are bit-for-bit identical for ANY `opp_hand`!

    Returns a new dict of widened tensors keyed with `dst_prefix` (defaults to `src_prefix`)."""
    dp = src_prefix if dst_prefix is None else dst_prefix
    emb_k = f"{src_prefix}spell_emb"
    ipw_k = f"{src_prefix}in_proj.weight"
    ipb_k = f"{src_prefix}in_proj.bias"
    cpw_k = f"{src_prefix}ctx_proj.weight"
    cpb_k = f"{src_prefix}ctx_proj.bias"
    if ipw_k not in src_sd or cpw_k not in src_sd:
        return {}
    emb = src_sd[emb_k]
    ipw = src_sd[ipw_k]
    ipb = src_sd[ipb_k]
    cpw = src_sd[cpw_k]
    cpb = src_sd[cpb_k]
    emb_dim = int(emb.shape[1])
    h_dim = int(ipw.shape[0])
    ctx_dim = int(cpw.shape[0])
    base_in = 8 + emb_dim
    assert ipw.shape == (h_dim, base_in + SPELL_CHANNELS), (ipw.shape, base_in)
    assert cpw.shape == (ctx_dim, SPELL_CHANNELS * h_dim), (cpw.shape, h_dim)

    ipw_new = torch.zeros((h_dim, base_in + SPELL_WORLD_CHANNELS), dtype=ipw.dtype, device=ipw.device)
    ipw_new[:, :base_in] = ipw[:, :base_in]
    for old_c, new_c in enumerate(RSPELL_4_TO_5_DST_IDX):
        ipw_new[:, base_in + new_c] = ipw[:, base_in + old_c]

    cpw_4 = cpw.reshape(ctx_dim, SPELL_CHANNELS, h_dim)
    cpw_5 = torch.zeros((ctx_dim, SPELL_WORLD_CHANNELS, h_dim), dtype=cpw.dtype, device=cpw.device)
    for old_c, new_c in enumerate(RSPELL_4_TO_5_DST_IDX):
        cpw_5[:, new_c, :] = cpw_4[:, old_c, :]
    cpw_new = cpw_5.reshape(ctx_dim, SPELL_WORLD_CHANNELS * h_dim)

    return {
        f"{dp}spell_emb": emb.clone(),
        f"{dp}in_proj.weight": ipw_new,
        f"{dp}in_proj.bias": ipb.clone(),
        f"{dp}ctx_proj.weight": cpw_new,
        f"{dp}ctx_proj.bias": cpb.clone(),
    }


def widen_arb_t2_kid_sd(sd, target_lv_slots):
    """Exact function-preserving `old_k -> target_lv_slots` (e.g. `k73/k98/k104 -> k108`) warm-start
    on `T2NetArb` `kid.weight` / `kid.bias`: copies slots `0..old_k` verbatim for both policy and value
    rows and zero-initializes new slots `old_k..target_lv_slots`.
    Returns `(new_sd, widened: bool)`."""
    w = sd.get("kid.weight")
    b = sd.get("kid.bias")
    if w is None or b is None:
        return sd, False
    new_k = int(target_lv_slots)
    if w.shape[0] % 2 != 0 or b.shape[0] != w.shape[0]:
        return sd, False
    old_k = int(w.shape[0] // 2)
    if old_k >= new_k:
        return sd, False
    w_new = torch.zeros((2 * new_k,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device)
    b_new = torch.zeros((2 * new_k,), dtype=b.dtype, device=b.device)
    w_new[:old_k] = w[:old_k]
    w_new[new_k : new_k + old_k] = w[old_k : 2 * old_k]
    b_new[:old_k] = b[:old_k]
    b_new[new_k : new_k + old_k] = b[old_k : 2 * old_k]
    out = dict(sd)
    out["kid.weight"] = w_new
    out["kid.bias"] = b_new
    return out, True


def load_lenient(m, sd, what, allow_fresh_ehead=False, allow_fresh_head=False):
    """Load a checkpoint that may predate zero-init riders (--gpool, --gpool-se, --hex-planes,
    --vhead-res, --kid-move-gather, --pos-tf, Step-2 LV_WATER plane 25, or Wave-2 MP scalars
    16..22), or when `allow_fresh_ehead`/`allow_fresh_head` is True, a checkpoint whose
    `ehead.*`/`head.*` architecture differs from `m`'s.
    Returns True if `ehead` started fresh; records `m._fresh_parts` for fresh BN tracking."""
    sd = dict(sd)
    cur = m.state_dict()
    fresh_ehead = False
    fresh_parts = set()
    if isinstance(m, PosNet) and "stem.0.weight" in sd:
        w = sd["stem.0.weight"]
        w_new, widened = widen_pos_stem_weight(w)
        if widened:
            sd["stem.0.weight"] = w_new
            print(f"{what}: zero-initialized LV_WATER plane (ch {POS_BOARD_PLANES}) in PosNet stem ({w.shape[1]} -> {w_new.shape[1]})")
            w = w_new
        if m.n_scalars == N_SCALARS:
            w_mp, mp_widened = widen_pos_stem_mp(w)
            if mp_widened:
                sd["stem.0.weight"] = w_mp
                print(f"{what}: zero-initialized {N_MP_SCALARS} MP scalar channels (ch {POS_PLANES + POS_SCALARS_S16}..{POS_PLANES + POS_SCALARS_S22}) in PosNet stem ({w.shape[1]} -> {w_mp.shape[1]})")
    elif not isinstance(m, PosNet) and "stem.0.weight" in sd and "stem.0.weight" in cur:
        w = sd["stem.0.weight"]
        m_ns = int(getattr(m, "n_scalars", N_SCALARS))
        if cur["stem.0.weight"].shape[1] == SPARSE_PLANES + m_ns:
            w_new, widened = widen_resnet_stem_weight(w)
            if widened:
                sd["stem.0.weight"] = w_new
                print(f"{what}: zero-initialized LV_WATER plane (ch {LV_WATER}) in ResNet stem ({w.shape[1]} -> {w_new.shape[1]})")
                w = w_new
            if m_ns == N_SCALARS:
                w_mp, mp_widened = widen_resnet_stem_mp(w)
                if mp_widened:
                    sd["stem.0.weight"] = w_mp
                    print(f"{what}: zero-initialized {N_MP_SCALARS} MP scalar channels in ResNet stem ({w.shape[1]} -> {w_mp.shape[1]})")
    if isinstance(m, PosNet) and m.hex_planes and "stem.0.weight" in sd:
        w = sd["stem.0.weight"]
        base_in = POS_PLANES + m.pos_scalars + 1
        if w.shape[1] == base_in and cur["stem.0.weight"].shape[1] == base_in + HEX_PLANES_COUNT:
            pad = torch.zeros((w.shape[0], HEX_PLANES_COUNT, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
            sd["stem.0.weight"] = torch.cat([w, pad], 1)
            print(f"{what}: zero-initialized {HEX_PLANES_COUNT} hex_planes stem channels")
    if isinstance(m, T2Net) and "inp.0.weight" in sd and "inp.0.weight" in cur:
        w = sd["inp.0.weight"]
        m_ns = int(getattr(m, "n_scalars", N_SCALARS))
        c_trunk = getattr(m, "c_trunk", cur["inp.0.weight"].shape[1] - SPARSE_PLANES - m_ns)
        if cur["inp.0.weight"].shape[1] == c_trunk + SPARSE_PLANES + m_ns:
            w_new, widened = widen_t2_inp_weight(w, c_trunk)
            if widened:
                sd["inp.0.weight"] = w_new
                print(f"{what}: zero-initialized LV_WATER plane (ch {c_trunk + LV_WATER}) in T2Net inp ({w.shape[1]} -> {w_new.shape[1]})")
                w = w_new
            if m_ns == N_SCALARS:
                w_mp, mp_widened = widen_t2_inp_mp(w, c_trunk)
                if mp_widened:
                    sd["inp.0.weight"] = w_mp
                    print(f"{what}: zero-initialized {N_MP_SCALARS} MP scalar channels (ch {w.shape[1]}..{w_mp.shape[1]}) in T2Net inp ({w.shape[1]} -> {w_mp.shape[1]})")
    if isinstance(m, T2Net) and m.lview and "kid.weight" in sd and "kid.weight" in cur:
        if sd["kid.weight"].shape[0] == 2 * LV_SLOTS_V46 and cur["kid.weight"].shape[0] == 2 * LV_SLOTS:
            sd, widened_ex = widen_t2_kid_for_exile(sd)
            if widened_ex:
                print(
                    f"{what}: widened T2Net kid head 46 -> 47 slots "
                    f"(LV_EXILE_SLOT={LV_EXILE_SLOT}, policy=stay{EXILE_POLICY_INIT_BIAS:+.1f}, value=stay{EXILE_VALUE_BIAS_MARGIN:+.1f})"
                )
    if allow_fresh_ehead:
        cur_e = {k: v.shape for k, v in cur.items() if k.startswith("ehead.")}
        sd_e = {k: v.shape for k, v in sd.items() if k.startswith("ehead.")}
        if cur_e and cur_e != sd_e:
            sd = {k: v for k, v in sd.items() if not k.startswith("ehead.")}
            fresh_ehead = True
            fresh_parts.add("ehead")
            arch = getattr(m, "energy_arch", "orig")
            print(f"{what}: fresh {arch} ehead (dropped {len(sd_e)} mismatched ehead tensors from checkpoint)")
    if allow_fresh_head:
        cur_h = {k: v.shape for k, v in cur.items() if k.startswith("head.")}
        sd_h = {k: v.shape for k, v in sd.items() if k.startswith("head.")}
        if cur_h and cur_h != sd_h:
            sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
            fresh_parts.add("head")
            print(f"{what}: fresh value head (dropped {len(sd_h)} mismatched head tensors from checkpoint)")
    if getattr(m, "t1_split_world", False):
        drop_sp = [k for k in sd if k.startswith("spell_enc.") or k.startswith("spell_film.")]
        if drop_sp:
            sd = {k: v for k, v in sd.items() if not (k.startswith("spell_enc.") or k.startswith("spell_film."))}
            print(f"{what}: dropped {len(drop_sp)} spell_enc/spell_film tensors for t1_split_world=True")
    # Stage 2/3 arb24 warm-start: k73/k98/k104 -> k108 kid widening + 4->5 SpellEncoder transfer
    if "kid.weight" in sd and "kid.weight" in cur and getattr(m, "lv_slots", None) in VALID_ARB_LV_SLOTS:
        old_k = int(sd["kid.weight"].shape[0] // 2)
        new_k = int(cur["kid.weight"].shape[0] // 2)
        if old_k < new_k and sd["kid.weight"].shape[1:] == cur["kid.weight"].shape[1:]:
            sd, widened_k = widen_arb_t2_kid_sd(sd, new_k)
            if widened_k:
                print(
                    f"{what}: widened T2NetArb kid head {old_k} -> {new_k} slots "
                    f"(copied 0..{old_k - 1} verbatim, zero-init {old_k}..{new_k - 1})"
                )
    if (
        "spell_enc.in_proj.weight" in cur
        and "spell_enc.in_proj.weight" in sd
        and int(cur["spell_enc.in_proj.weight"].shape[1]) == int(sd["spell_enc.in_proj.weight"].shape[1]) + 1
    ):
        w45 = widen_spell_encoder_sd_4_to_5(sd, src_prefix="spell_enc.", dst_prefix="spell_enc.")
        if w45:
            sd.update(w45)
            print(f"{what}: function-preserving 4->5 SpellEncoder warm-start on spell_enc (opp_hand ch 1 zero-init)")
    if "world_spell_enc.in_proj.weight" in cur:
        if "world_spell_enc.in_proj.weight" not in sd and "spell_enc.in_proj.weight" in sd:
            w45 = widen_spell_encoder_sd_4_to_5(sd, src_prefix="spell_enc.", dst_prefix="world_spell_enc.")
            if w45:
                sd.update(w45)
                print(f"{what}: function-preserving 4->5 SpellEncoder warm-start spell_enc -> world_spell_enc (opp_hand ch 1 zero-init)")
        elif (
            "world_spell_enc.in_proj.weight" in sd
            and int(cur["world_spell_enc.in_proj.weight"].shape[1]) == int(sd["world_spell_enc.in_proj.weight"].shape[1]) + 1
        ):
            w45 = widen_spell_encoder_sd_4_to_5(sd, src_prefix="world_spell_enc.", dst_prefix="world_spell_enc.")
            if w45:
                sd.update(w45)
                print(f"{what}: function-preserving 4->5 SpellEncoder warm-start on world_spell_enc (opp_hand ch 1 zero-init)")
    missing = [k for k in cur if k not in sd]
    ok_missing = lambda k: (
        ".gp." in k
        or ".se." in k
        or k.startswith("vhead_res.")
        or k.startswith("move_gather.")
        or k.startswith("tf_blocks.")
        or (fresh_ehead and k.startswith("ehead."))
        or ("head" in fresh_parts and k.startswith("head."))
    )
    assert all(ok_missing(k) for k in missing), (what, [k for k in missing if not ok_missing(k)][:5])
    m.load_state_dict(sd, strict=not missing)
    for label, pred in (
        ("global-pooling", lambda k: ".gp." in k),
        ("gpool-se", lambda k: ".se." in k),
        ("vhead_res", lambda k: k.startswith("vhead_res.")),
        ("move_gather", lambda k: k.startswith("move_gather.")),
        ("tf_blocks", lambda k: k.startswith("tf_blocks.")),
    ):
        cnt = sum(1 for k in missing if pred(k))
        if cnt:
            print(f"{what}: {cnt} {label} tensors start at zero")
            if label == "vhead_res":
                fresh_parts.add("vhead_res")
    m._fresh_parts = fresh_parts
    return fresh_ehead


def _meta_of(path):
    if not path:
        return {}
    m = os.path.join(os.path.dirname(path), "meta.json")
    if os.path.exists(m):
        with open(m) as f:
            return json.load(f)
    return {}


def norm_of(path):
    """The --norm a checkpoint was trained with (its dir's meta.json; "bn" before 2026-10-28)."""
    return _meta_of(path).get("norm", "bn")


_SD_SHAPES_CACHE = {}


def _sd_shapes(path):
    """Cached {key: tuple(shape)} dict for a checkpoint path, avoiding 7 redundant torch.load calls."""
    if not path or not os.path.exists(path):
        return {}
    res = _SD_SHAPES_CACHE.get(path)
    if res is None:
        sd = torch.load(path, map_location="cpu")
        res = {k: tuple(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
        _SD_SHAPES_CACHE[path] = res
    return res


def energy_arch_of(path):
    """The --energy-arch a checkpoint was trained with (its dir's meta.json, else inspect t2.pt keys; default 'orig')."""
    if not path:
        return "orig"
    ea = _meta_of(path).get("energy_arch")
    if ea:
        return ea
    if any(k.startswith("ehead.c3.") for k in _sd_shapes(path)):
        return "conv3x3_pool"
    return "orig"


def has_gpool(path):
    return bool(path) and (bool(_meta_of(path).get("gpool")) or any(".gp." in k for k in _sd_shapes(path)))


def has_gpool_se(path):
    return bool(path) and (bool(_meta_of(path).get("gpool_se")) or any(".se." in k for k in _sd_shapes(path)))


def has_hex_planes(path):
    if not path:
        return False
    if _meta_of(path).get("hex_planes"):
        return True
    sh = _sd_shapes(path).get("stem.0.weight")
    return sh is not None and len(sh) >= 2 and sh[1] in (
        POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
        LEGACY_POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
        POS_PLANES + POS_SCALARS_S22 + 1 + HEX_PLANES_COUNT,
        LEGACY_POS_PLANES + POS_SCALARS_S22 + 1 + HEX_PLANES_COUNT,
    )


def n_scalars_of(path, default=N_SCALARS_S16):
    """Detect `n_scalars` (16 or 22) for a checkpoint path from meta.json, lattice.json,
    or stem/inp tensor shape. Defaults to `16` when absent on legacy checkpoints."""
    if not path:
        return default
    d = os.path.dirname(path)
    for fn in ("meta.json", "lattice.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            with open(p) as f:
                val = json.load(f).get("n_scalars")
            if val is not None:
                return int(val)
    shapes = _sd_shapes(path)
    sh = shapes.get("stem.0.weight")
    if sh is not None and len(sh) >= 2:
        if sh[1] in (
            POS_PLANES + POS_SCALARS_S22 + 1,
            POS_PLANES + POS_SCALARS_S22 + 1 + HEX_PLANES_COUNT,
            LEGACY_POS_PLANES + POS_SCALARS_S22 + 1,
            LEGACY_POS_PLANES + POS_SCALARS_S22 + 1 + HEX_PLANES_COUNT,
            SPARSE_PLANES + N_SCALARS,
            LEGACY_SPARSE_PLANES + N_SCALARS,
        ):
            return N_SCALARS
        if sh[1] in (
            POS_PLANES + POS_SCALARS_S16 + 1,
            POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
            LEGACY_POS_PLANES + POS_SCALARS_S16 + 1,
            LEGACY_POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
            SPARSE_PLANES + N_SCALARS_S16,
            LEGACY_SPARSE_PLANES + N_SCALARS_S16,
        ):
            return N_SCALARS_S16
    sh_t2 = shapes.get("inp.0.weight")
    if sh_t2 is not None and len(sh_t2) >= 2:
        c_trunk = None
        lat_p = os.path.join(d, "lattice.json")
        if os.path.exists(lat_p):
            with open(lat_p) as f:
                c_trunk = json.load(f).get("c_trunk")
        if c_trunk is None:
            net_p = os.path.join(d, "net.pt")
            if os.path.exists(net_p):
                net_sh = _sd_shapes(net_p).get("stem.0.weight")
                if net_sh:
                    c_trunk = net_sh[0]
        if c_trunk is not None:
            rem = sh_t2[1] - int(c_trunk)
            if rem in (SPARSE_PLANES + N_SCALARS, LEGACY_SPARSE_PLANES + N_SCALARS):
                return N_SCALARS
            if rem in (SPARSE_PLANES + N_SCALARS_S16, LEGACY_SPARSE_PLANES + N_SCALARS_S16):
                return N_SCALARS_S16
    return default


def lv_slots_of(meta_or_path, default=LV_SLOTS_V46):
    """Detect `lv_slots` (46 or 47) from a meta/lattice dict OR checkpoint file/dir path.

    Defaults to `46` when `"lv_slots"` is absent on legacy checkpoints/dicts.
    Validates that any resolved value is in `(46, 47)`.
    """
    default = int(default)
    if default not in VALID_LV_SLOTS:
        raise ValueError(f"invalid default lv_slots={default!r}, expected one of {VALID_LV_SLOTS}")
    if meta_or_path is None or meta_or_path == "":
        return default
    if isinstance(meta_or_path, dict):
        val = meta_or_path.get("lv_slots")
        if val is None:
            return default
        v = int(val)
        if v not in VALID_LV_SLOTS:
            raise ValueError(f"invalid lv_slots={v!r}, expected one of {VALID_LV_SLOTS}")
        return v
    p_str = os.fspath(meta_or_path)
    if os.path.isdir(p_str):
        d = p_str
        t2_p = os.path.join(d, "t2.pt")
    else:
        d = os.path.dirname(p_str)
        t2_p = p_str
    if d and os.path.isdir(d):
        for fn in ("lattice.json", "meta.json"):
            jp = os.path.join(d, fn)
            if os.path.exists(jp):
                with open(jp) as f:
                    val = json.load(f).get("lv_slots")
                if val is not None:
                    v = int(val)
                    if v not in VALID_LV_SLOTS:
                        raise ValueError(f"invalid lv_slots={v!r} in {jp}, expected one of {VALID_LV_SLOTS}")
                    return v
    if t2_p and os.path.isfile(t2_p):
        sh = _sd_shapes(t2_p).get("kid.weight")
        if sh is not None and len(sh) >= 1:
            if sh[0] == 2 * LV_SLOTS:
                return LV_SLOTS
            if sh[0] == 2 * LV_SLOTS_V46:
                return LV_SLOTS_V46
    return default


def has_t1_rich_head(path):
    if not path:
        return False
    if _meta_of(path).get("t1_rich_head"):
        return True
    return any(k.startswith("head.head.c3.") for k in _sd_shapes(path))


def pos_tf_of(path):
    if not path:
        return 0
    v = _meta_of(path).get("pos_tf")
    if v:
        return int(v)
    idxs = {int(k.split(".")[1]) for k in _sd_shapes(path) if k.startswith("tf_blocks.") and k.split(".")[1].isdigit()}
    return max(idxs) + 1 if idxs else 0


def has_vhead_res(path):
    return bool(path) and (bool(_meta_of(path).get("vhead_res")) or any(k.startswith("vhead_res.") for k in _sd_shapes(path)))


def has_kid_move_gather(path):
    return bool(path) and (bool(_meta_of(path).get("kid_move_gather")) or any(k.startswith("move_gather.") for k in _sd_shapes(path)))


def has_kid_adv(path):
    return bool(path) and bool(_meta_of(path).get("kid_adv"))


def has_t1_split_world(path):
    """Detect whether a checkpoint file or dir uses `--t1-split-world` (public-only `PosNetArb` trunk)."""
    if not path:
        return False
    d = path if os.path.isdir(path) else os.path.dirname(path)
    if d and os.path.isdir(d):
        for fn in ("lattice.json", "meta.json"):
            jp = os.path.join(d, fn)
            if os.path.exists(jp):
                with open(jp) as f:
                    val = json.load(f).get("t1_split_world")
                if val is not None:
                    return bool(val)
    net_p = os.path.join(path, "net.pt") if os.path.isdir(path) else path
    if net_p and os.path.isfile(net_p):
        shapes = _sd_shapes(net_p)
        if (
            "stem.0.weight" in shapes
            and "rdur_proj.weight" in shapes
            and "spell_film.weight" not in shapes
            and not any(k.startswith("spell_enc.") for k in shapes)
        ):
            return True
    return False


def has_k_pack_v2(path):
    """Detect whether a checkpoint dir/file has `k_pack_v2: true` in `lattice.json`/`meta.json`."""
    if not path:
        return False
    d = path if os.path.isdir(path) else os.path.dirname(path)
    if d and os.path.isdir(d):
        for fn in ("lattice.json", "meta.json"):
            jp = os.path.join(d, fn)
            if os.path.exists(jp):
                with open(jp) as f:
                    val = json.load(f).get("k_pack_v2")
                if val is not None:
                    return bool(val)
    return False


def world_rspell_channels_of(path, default=SPELL_CHANNELS):
    """Detect `world_rspell_channels` (`4` or `5`) from checkpoint `lattice.json`/`meta.json` or `t2.pt`/`net.pt`."""
    if not path:
        return int(default)
    d = path if os.path.isdir(path) else os.path.dirname(path)
    if d and os.path.isdir(d):
        for fn in ("lattice.json", "meta.json"):
            jp = os.path.join(d, fn)
            if os.path.exists(jp):
                with open(jp) as f:
                    val = json.load(f).get("world_rspell_channels")
                if val is not None:
                    return int(val)
        for fn in ("t2.pt", "net.pt"):
            fp = os.path.join(d, fn)
            if os.path.isfile(fp):
                shapes = _sd_shapes(fp)
                for pfx in ("world_spell_enc.", "spell_enc."):
                    if f"{pfx}in_proj.weight" in shapes and f"{pfx}spell_emb" in shapes:
                        wch = int(shapes[f"{pfx}in_proj.weight"][1]) - (8 + int(shapes[f"{pfx}spell_emb"][1]))
                        if wch in VALID_WORLD_RSPELL_CHANNELS:
                            return wch
    return int(default)


def lview_v2_of(path):
    """Whether a checkpoint uses lview_v2 encoding (its dir's meta.json or lattice.json)."""
    if not path:
        return False
    d = os.path.dirname(path)
    for fn in ("meta.json", "lattice.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            with open(p) as f:
                if json.load(f).get("lview_v2"):
                    return True
    return False


# Exact V1-dead input channels activated by lview_v2 (1-to-1 with crates/games/minions/src/lview.rs):
# - plane 24: LV_SPAWN_SKIP (decided spawn == 0)
# - sc[3, 6, 8, 11]: 4 persistent reinforcement slots (Skeleton=slot 1, Ghost=slot 4 for mover & opp),
#   repurposed in lview_v2 for net-worth diff, mover/opp necro escapes, and graveyard diff
# - sc[13, 14, 15]: Stage::Moves flag, Stage::Spawns flag, remaining undecided spawn cells / 10
V2_DEAD_PLANES = (24,)
V2_DEAD_POS_SCALARS = (3, 6, 8, 11)
V2_DEAD_EXTRA_SCALARS = (13, 14, 15)
V2_DEAD_ALL_SCALARS = V2_DEAD_POS_SCALARS + V2_DEAD_EXTRA_SCALARS


def t2_dead_input_indices(c_trunk, sparse_planes=SPARSE_PLANES):
    """Input channel indices in T2Net.inp[0].weight corresponding to V1-dead lview_v2 channels."""
    return [c_trunk + p for p in V2_DEAD_PLANES] + [c_trunk + sparse_planes + s for s in V2_DEAD_ALL_SCALARS]


def net1_dead_input_indices(net1):
    """Input channel indices in net1.stem[0].weight corresponding to V1-dead lview_v2 channels."""
    w = net1.stem[0].weight
    if isinstance(net1, PosNet):
        legacy_pos_in = (
            LEGACY_POS_PLANES + POS_SCALARS_S16 + 1,
            LEGACY_POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
            LEGACY_POS_PLANES + POS_SCALARS_S22 + 1,
            LEGACY_POS_PLANES + POS_SCALARS_S22 + 1 + HEX_PLANES_COUNT,
        )
        pos_p = LEGACY_POS_PLANES if w.shape[1] in legacy_pos_in else POS_PLANES
        return [pos_p + s for s in V2_DEAD_POS_SCALARS]
    ns = int(getattr(net1, "n_scalars", N_SCALARS_S16 if w.shape[1] in (LEGACY_SPARSE_PLANES + N_SCALARS_S16, SPARSE_PLANES + N_SCALARS_S16) else N_SCALARS))
    sp = w.shape[1] - ns
    assert sp in (LEGACY_SPARSE_PLANES, SPARSE_PLANES), (w.shape, ns)
    return list(V2_DEAD_PLANES) + [sp + s for s in V2_DEAD_ALL_SCALARS]


def zero_v2_dead_channels(net1=None, t2=None, c_trunk=None):
    """Zero V1-dead lview_v2 input columns in net1.stem[0].weight and/or t2.inp[0].weight."""
    info = {}
    with torch.no_grad():
        if net1 is not None and hasattr(net1, "stem"):
            cols = net1_dead_input_indices(net1)
            w = net1.stem[0].weight
            before = {c: float(w[:, c].norm().item()) for c in cols}
            w[:, cols] = 0.0
            after = {c: float(w[:, c].norm().item()) for c in cols}
            info["net1_cols"] = cols
            info["net1_norm_before"] = before
            info["net1_norm_after"] = after
        if t2 is not None:
            w = t2.inp[0].weight
            ns = int(getattr(t2, "n_scalars", N_SCALARS))
            ct = c_trunk if c_trunk is not None else getattr(t2, "c_trunk", None)
            if ct is not None:
                sp = w.shape[1] - ct - ns
                assert sp in (LEGACY_SPARSE_PLANES, SPARSE_PLANES), (w.shape, ct, ns)
            else:
                sp = SPARSE_PLANES
                ct = w.shape[1] - sp - ns
            cols = t2_dead_input_indices(ct, sparse_planes=sp)
            before = {c: float(w[:, c].norm().item()) for c in cols}
            w[:, cols] = 0.0
            after = {c: float(w[:, c].norm().item()) for c in cols}
            info["t2_cols"] = cols
            info["t2_norm_before"] = before
            info["t2_norm_after"] = after
    return info


def parse_arch(arch):
    """"CHxBLOCKS" (ResBlocks) or "CHxBLOCKS:tfHEADS" (TfBlocks with that many heads) -> (ch, blocks, heads; 0 = ResNet)."""
    body, _, kind = arch.partition(":")
    ch, blocks = (int(v) for v in body.split("x"))
    heads = int(kind[2:]) if kind.startswith("tf") else 0
    assert kind == "" or heads > 0, arch
    return ch, blocks, heads


def build_t1(arch, hex_planes=False, rich_head=False, pos_tf=0, n_scalars=N_SCALARS):
    if arch.startswith("pos:"):
        ch, blocks, heads = parse_arch(arch[4:])
        net = PosNet(ch, blocks, hex_planes=hex_planes, rich_head=rich_head, pos_tf=pos_tf, n_scalars=n_scalars)
        if heads:
            net.blocks = init_trunk(nn.Sequential(*[TfBlock(ch, heads) for _ in range(blocks)]), ch)
        return net
    net = build(arch, n_scalars=n_scalars)
    if rich_head and hasattr(net, "head") and hasattr(net, "stem"):
        net.head = RichValueHead(net.stem[0].out_channels)
    return net


def turn_records(r1):
    """Tier-1 records of turn starts only: older generations also wrote
    mid-turn records (decision planes or a later stage)."""
    plane = r1["active"].astype(np.int64) // CELLS
    live = np.arange(MAX_ACTIVE)[None, :] < r1["n_active"][:, None]
    dec = live & (plane >= POS_BOARD_PLANES) & (plane != P_NEXT) & (plane != LV_WATER)
    return (r1["stage"] == 0) & ~dec.any(1)


def _mask_inactive_(act, cnt):
    """Mask inactive slots (slot >= cnt) in-place to SPARSE_DIM in L3-friendly chunks."""
    n = act.shape[0]
    slots = torch.arange(MAX_ACTIVE, device=act.device, dtype=torch.int16)[None, :]
    chunk = 1 << 18
    for i in range(0, n, chunk):
        a = act[i : i + chunk]
        c = cnt[i : i + chunk, None].to(torch.int16)
        a.masked_fill_(slots >= c, SPARSE_DIM)


def dense_masked(act, scal):
    """Pre-masked sparse rows (inactive slots == SPARSE_DIM) -> dense [B, SPARSE_DIM + n_scalars] on act's device."""
    b = act.shape[0]
    ns = scal.shape[1]
    x = torch.zeros(b, SPARSE_DIM + ns, device=act.device, dtype=scal.dtype)
    x.scatter_(1, act.long(), 1.0)
    x[:, SPARSE_DIM:] = scal
    return x


def sparse_planes_masked(act):
    """Pre-masked sparse rows (inactive slots == SPARSE_DIM) -> [B, SPARSE_PLANES, N, N]."""
    b = act.shape[0]
    x = torch.zeros(b, SPARSE_DIM + 1, device=act.device)
    x.scatter_(1, act.long(), 1.0)
    return x[:, :SPARSE_DIM].reshape(b, SPARSE_PLANES, N, N)


def dense(act, cnt, scal):
    """Sparse feature rows -> dense [B, SPARSE_DIM + n_scalars] on act's device."""
    b = act.shape[0]
    ns = scal.shape[1]
    slots = torch.arange(MAX_ACTIVE, device=act.device)[None, :]
    a = act.long().masked_fill(slots >= cnt[:, None].long(), SPARSE_DIM)
    x = torch.zeros(b, SPARSE_DIM + ns, device=act.device, dtype=scal.dtype)
    x.scatter_(1, a, 1.0)
    x[:, SPARSE_DIM:] = scal
    return x


def planes_of(x, n_scalars=None):
    b = x.shape[0]
    ns = int(x.shape[1] - SPARSE_DIM) if n_scalars is None else int(n_scalars)
    p = x[:, :SPARSE_DIM].reshape(b, SPARSE_PLANES, N, N)
    s = x[:, SPARSE_DIM : SPARSE_DIM + ns].reshape(b, ns, 1, 1).expand(b, ns, N, N)
    return torch.cat([p, s], 1)


def _in_autocast(t):
    return torch.is_autocast_enabled() if t.device.type == "cuda" else torch.is_autocast_cpu_enabled()


class Trunk(nn.Module):
    """The steps ResNet split: trunk image and value logit."""

    def __init__(self, net, update_unused_head_bn=True):
        super().__init__()
        self.net = net
        self.update_unused_head_bn = bool(update_unused_head_bn)

    def _trunk_h(self, x):
        inp = self.net.inputs(x) if hasattr(self.net, "inputs") else planes_of(x, n_scalars=getattr(self.net, "n_scalars", None))
        h = self.net.blocks(self.net.stem(inp))
        tf_blocks = getattr(self.net, "tf_blocks", None)
        if tf_blocks is not None:
            h = tf_blocks(h)
        return h

    def forward_trunk(self, x):
        h = self._trunk_h(x)
        if self.training and self.update_unused_head_bn and hasattr(self.net, "head") and _has_training_bn(self.net.head):
            with torch.no_grad():
                self.net.head(h)
        return h

    def forward(self, x):
        h = self._trunk_h(x)
        if _in_autocast(h):
            with torch.amp.autocast(h.device.type, enabled=False):
                return h, self.net.head(h.float())
        return h, self.net.head(h)


def _has_training_bn(mod):
    return any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) and m.training for m in mod.modules())


class Conv3x3PoolEHead(Conv3x3PoolHead):
    """--energy-arch conv3x3_pool: local 3x3 spatial conv (16ch) + 4ch spatial flatten + GAP/GMP(16)
    -> LayerNorm -> MLP(4*CELLS+32 -> 64 -> 1). Works for both 7x7 (CELLS=49) and board10 (CELLS=100),
    emitting the exact same [B, 1] energy scalar (0 Rust/ONNX API change)."""

    def __init__(self, ch):
        super().__init__(ch, out_dim=1, zero_init=False)


class T2Net(nn.Module):
    def __init__(self, c_trunk, ch, blocks, lview=False, heads=0, energy_arch="orig",
                 vhead_res=False, kid_move_gather=False, kid_adv=False, n_scalars=N_SCALARS,
                 lv_slots=LV_SLOTS):
        super().__init__()
        self.c_trunk = int(c_trunk)
        self.n_scalars = int(n_scalars)
        assert self.n_scalars in VALID_N_SCALARS, self.n_scalars
        self.lview = lview
        self.energy_arch = energy_arch
        self.kid_adv = bool(kid_adv)
        self.lv_slots = int(lv_slots)
        if lview and self.lv_slots not in VALID_LV_SLOTS:
            raise ValueError(f"invalid lv_slots={self.lv_slots!r}, expected one of {VALID_LV_SLOTS}")
        self.slots = SLOTS = self.lv_slots if lview else globals()["SLOTS"]
        # Scalar outputs: the node value; with --lview also the input
        # position's value (tier 1) and the energy of a complete turn.
        self.n_scalar = 3 if lview else 1
        self.inp = nn.Sequential(
            nn.Conv2d(c_trunk + SPARSE_PLANES + self.n_scalars, ch, 1, bias=False), norm2d(ch), nn.ReLU()
        )
        self.blocks = init_trunk(nn.Sequential(*[TfBlock(ch, heads) if heads else ResBlock(ch) for _ in range(blocks)]), ch)
        assert not kid_move_gather or lview, "--kid-move-gather requires --lview (move slots are shared with fates/spawns in legacy 37-slot layout)"
        self.kid = nn.Conv2d(ch, 2 * SLOTS, 1)
        self.move_gather = MoveGather(ch, dim=16) if kid_move_gather else None
        self.vconv = nn.Sequential(nn.Conv2d(ch, 4, 1, bias=False), norm2d(4), nn.ReLU())
        self.vfc = nn.Sequential(nn.Linear(4 * CELLS, 64), nn.ReLU(), nn.Linear(64, self.n_scalar))
        self.vhead_res = Conv3x3PoolHead(ch, out_dim=self.n_scalar, zero_init=True) if vhead_res else None
        # --lview: the energy's own head (vfc's third output is unused), so
        # it can be trained alone (--energy-only) without moving the values.
        if lview:
            if energy_arch == "conv3x3_pool":
                self.ehead = Conv3x3PoolEHead(ch)
            elif energy_arch == "orig":
                self.ehead = nn.Sequential(
                    nn.Conv2d(ch, 4, 1, bias=False), norm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(4 * CELLS, 64), nn.ReLU(), nn.Linear(64, 1)
                )
            else:
                raise ValueError(f"unknown energy_arch: {energy_arch}")
        # Start from uniform priors.
        nn.init.zeros_(self.kid.weight[:SLOTS])
        nn.init.zeros_(self.kid.bias[:SLOTS])

    def _scalar_values(self, y):
        sv = self.vfc(self.vconv(y).flatten(1))
        if self.vhead_res is not None:
            sv = sv + self.vhead_res(y)
        return sv

    def _run_unused_head_bn(self, y, skip_vconv=False, skip_ehead=False):
        if not self.training:
            return
        if not skip_vconv and _has_training_bn(self.vconv):
            with torch.no_grad():
                self.vconv(y)
        if not skip_ehead and self.lview and _has_training_bn(self.ehead):
            with torch.no_grad():
                self.ehead(y)

    def forward_features(self, h, x):
        return self.blocks(self.inp(torch.cat([h, planes_of(x, n_scalars=self.n_scalars)], 1)))

    def forward_root(self, h, x):
        """Node value and (for --lview) position value without computing kid logits or energy."""
        y = self.forward_features(h, x)
        if _in_autocast(y):
            with torch.amp.autocast(y.device.type, enabled=False):
                sv = self._scalar_values(y.float())
        else:
            sv = self._scalar_values(y)
        self._run_unused_head_bn(y, skip_vconv=True, skip_ehead=(self.energy_arch != "orig"))
        return sv[:, 0], (sv[:, 1] if self.lview else None)

    def forward_energy(self, h_roots, grp, planes, scal, detach=False):
        """Energy scalar [M] for M children sharing G root trunk images h_roots[grp].
        Exploits exact linearity of the 1x1 input conv (bias=False) to avoid expanding h_roots[grp]
        and concatenating/broadcasting scalars, and skips unused kid/value heads.
        With `detach=True` (--energy-detach), runs the T2Net body under no_grad and detaches `y`
        before `ehead` so energy gradients never flow into trunk or T2Net body."""
        with torch.set_grad_enabled(not detach and torch.is_grad_enabled()):
            w = self.inp[0].weight
            c = h_roots.shape[1]
            yh = F.conv2d(h_roots, w[:, :c])
            yp = F.conv2d(planes, w[:, c : c + SPARSE_PLANES])
            ys = F.linear(scal[:, : self.n_scalars], w[:, c + SPARSE_PLANES :, 0, 0])[:, :, None, None]
            y = self.blocks(self.inp[2](self.inp[1](yh[grp] + yp + ys)))
        if detach:
            y = y.detach()
        else:
            self._run_unused_head_bn(y, skip_vconv=False, skip_ehead=True)
        if _in_autocast(y):
            with torch.amp.autocast(y.device.type, enabled=False):
                return self.ehead(y.float()).squeeze(1)
        return self.ehead(y).squeeze(1)

    def forward(self, h, x):
        """h: trunk image [B, C, N, N]; x: the node's dense features. Returns
        per-(cell, slot) logits and value logits, flattened as cell * slots +
        slot, the node's value logit and the other scalar outputs [B, 0 or 2]
        (position value logit, energy)."""
        SLOTS = self.slots
        y = self.forward_features(h, x)
        # For heads that read the block features after the fact (--cdf2).
        self.last_y = y
        out = self.kid(y)  # [B, 2 * slots, N, N]
        b = out.shape[0]
        logit = out[:, :SLOTS].reshape(b, SLOTS, CELLS).transpose(1, 2)
        vlog = out[:, SLOTS:].reshape(b, SLOTS, CELLS).transpose(1, 2)
        if self.move_gather is not None:
            dp, dv = self.move_gather(y)
            if self.lview:
                if SLOTS == LV_SLOTS:
                    logit = torch.cat(
                        [
                            logit[:, :, :LV_MOVE_OFF],
                            logit[:, :, LV_MOVE_OFF : LV_MOVE_OFF + 37] + dp,
                            logit[:, :, LV_MOVE_OFF + 37 : LV_EXILE_SLOT],
                            logit[:, :, LV_EXILE_SLOT : LV_EXILE_SLOT + 1] + dp[:, :, 0:1],
                        ],
                        2,
                    )
                    vlog = torch.cat(
                        [
                            vlog[:, :, :LV_MOVE_OFF],
                            vlog[:, :, LV_MOVE_OFF : LV_MOVE_OFF + 37] + dv,
                            vlog[:, :, LV_MOVE_OFF + 37 : LV_EXILE_SLOT],
                            vlog[:, :, LV_EXILE_SLOT : LV_EXILE_SLOT + 1] + dv[:, :, 0:1],
                        ],
                        2,
                    )
                else:
                    logit = torch.cat([logit[:, :, :LV_MOVE_OFF], logit[:, :, LV_MOVE_OFF : LV_MOVE_OFF + 37] + dp, logit[:, :, LV_MOVE_OFF + 37 :]], 2)
                    vlog = torch.cat([vlog[:, :, :LV_MOVE_OFF], vlog[:, :, LV_MOVE_OFF : LV_MOVE_OFF + 37] + dv, vlog[:, :, LV_MOVE_OFF + 37 :]], 2)
            else:
                logit = logit + dp
                vlog = vlog + dv
        logit = logit.reshape(b, CELLS * SLOTS)
        vlog = vlog.reshape(b, CELLS * SLOTS)
        if _in_autocast(y):
            with torch.amp.autocast(y.device.type, enabled=False):
                yf = y.float()
                sv = self._scalar_values(yf)
                if self.lview:
                    sv = torch.cat([sv[:, :2], self.ehead(yf)], 1)
        else:
            sv = self._scalar_values(y)
            if self.lview:
                sv = torch.cat([sv[:, :2], self.ehead(y)], 1)
        if self.kid_adv:
            # Detach sv[:, 0] so ~30x child-value gradients do not flood the node/tier-1 value head.
            vlog = vlog.float() + sv[:, 0].detach().float()[:, None]
        return logit, vlog, sv[:, 0], sv[:, 1:]


def translate_t2(sd, lview, c_trunk=None, n_scalars=None, lv_slots=None):
    """Translate tier-2 weights to the target layout:
      - Legacy 37 shared slots (74 rows) -> lview (92 or 94 rows).
      - Legacy 46-slot lview (92 rows) -> 47-slot lview (94 rows) with LV_EXILE_SLOT=46
        (policy row 46: weight=0.0, bias=-4.0; old value rows 46..92 -> 47..93;
         value row 93: stay-value row old[46+3] with bias - 1.5 — NEVER 0.0).
      - Matching lview (92->92 or 94->94) -> preserves kid rows, adds ehead if absent.
    When `c_trunk` is supplied, also auto-widens legacy 25-plane `inp.0.weight`
    with an exact 0.0 LV_WATER column, and 16->22 scalar `inp.0.weight` when
    `n_scalars == 22`."""
    def _widen_inp_if_needed(d):
        if c_trunk is not None and "inp.0.weight" in d:
            w = d["inp.0.weight"]
            w_new, widened = widen_t2_inp_weight(w, c_trunk)
            if widened:
                d = dict(d)
                d["inp.0.weight"] = w_new
                w = w_new
            if n_scalars == N_SCALARS:
                w_mp, mp_w = widen_t2_inp_mp(w, c_trunk)
                if mp_w:
                    d = dict(d)
                    d["inp.0.weight"] = w_mp
        return d

    if not lview:
        return _widen_inp_if_needed(sd)

    target_slots = LV_SLOTS if lv_slots is None else int(lv_slots)
    if target_slots not in VALID_LV_SLOTS:
        raise ValueError(f"translate_t2: invalid lv_slots={target_slots!r}, expected one of {VALID_LV_SLOTS}")

    kid_rows = sd["kid.weight"].shape[0]
    if kid_rows == 2 * target_slots:
        return _widen_inp_if_needed(with_ehead(sd))

    # Explicit 92 -> 94 (46 -> 47) branch: NEVER falls through into the 37-slot branch!
    if kid_rows == 2 * LV_SLOTS_V46 and target_slots == LV_SLOTS:
        sd = with_ehead(sd)
        sd, widened = widen_t2_kid_for_exile(sd)
        assert widened, f"translate_t2: failed to widen 92->94 kid head ({kid_rows})"
        return _widen_inp_if_needed(sd)

    if kid_rows != 2 * SLOTS:
        raise ValueError(
            f"translate_t2: unexpected kid.weight rows={kid_rows} for lview target lv_slots={target_slots} "
            f"(expected {2 * SLOTS}, {2 * LV_SLOTS_V46}, or {2 * LV_SLOTS})"
        )

    sd = dict(sd)
    for k in ("kid.weight", "kid.bias"):
        w = sd[k]
        new = torch.zeros((2 * target_slots,) + w.shape[1:], dtype=w.dtype, device=w.device)
        for half in range(2):
            o, n = half * SLOTS, half * target_slots
            new[n + LV_FATE_OFF : n + LV_FATE_OFF + 3] = w[o : o + 3]
            new[n + LV_MOVE_OFF : n + LV_MOVE_OFF + 37] = w[o : o + 37]
            new[n + LV_SPAWN_OFF : n + LV_SPAWN_OFF + 6] = w[o : o + 6]
        if target_slots == LV_SLOTS:
            stay_pol_idx = LV_MOVE_OFF
            stay_val_idx = target_slots + LV_MOVE_OFF
            exile_val_idx = target_slots + LV_EXILE_SLOT
            new[LV_EXILE_SLOT] = new[stay_pol_idx].clone()
            new[exile_val_idx] = new[stay_val_idx].clone()
            if k == "kid.bias":
                new[LV_EXILE_SLOT] = new[stay_pol_idx] + EXILE_POLICY_INIT_BIAS
                new[exile_val_idx] = new[stay_val_idx] + EXILE_VALUE_BIAS_MARGIN
        sd[k] = new
    w, bias = sd["vfc.2.weight"], sd["vfc.2.bias"]
    sd["vfc.2.weight"] = torch.cat([w, w, torch.zeros_like(w)], 0)
    sd["vfc.2.bias"] = torch.cat([bias, bias, torch.zeros_like(bias)], 0)
    w = sd["inp.0.weight"]
    if c_trunk is not None:
        c = int(c_trunk)
        rem = w.shape[1] - c
        if rem in (LEGACY_SPARSE_PLANES + N_SCALARS_S16, SPARSE_PLANES + N_SCALARS_S16):
            sp_in = rem - N_SCALARS_S16
        else:
            sp_in = rem - N_SCALARS
        assert sp_in in (LEGACY_SPARSE_PLANES, SPARSE_PLANES), (w.shape, c_trunk)
    else:
        ns_guess = int(n_scalars) if n_scalars is not None else N_SCALARS_S16
        c_26 = w.shape[1] - SPARSE_PLANES - ns_guess
        c_25 = w.shape[1] - LEGACY_SPARSE_PLANES - ns_guess
        if c_25 > 0 and c_25 % 8 == 0 and c_26 % 8 != 0:
            c, sp_in = c_25, LEGACY_SPARSE_PLANES
        else:
            c, sp_in = c_26, SPARSE_PLANES
    old = lambda p: w[:, c + p]
    new = w.clone()
    # Old: 13 decided friend (at its destination), 14 decided enemy, 15
    # decided spawn, 16 next, 17 killed, 18 unsummoned, 19..24 gone units.
    # New: 13..16 fate stay/killed/unsummoned, 16 decided friend (origin),
    # 17..23 final friendly units, 23 the final unit is a spawn.
    new[:, c + 13] = old(14)
    new[:, c + 14] = old(14) + old(17)
    new[:, c + 15] = old(14) + old(18)
    new[:, c + 16] = 0
    for u in range(6):
        new[:, c + 17 + u] = old(13) + old(u)
    new[:, c + 23] = old(15)
    new[:, c + 24] = 0
    if sp_in == LEGACY_SPARSE_PLANES:
        new, _ = widen_t2_inp_weight(new, c)
    if n_scalars == N_SCALARS:
        new, _ = widen_t2_inp_mp(new, c)
    sd["inp.0.weight"] = new
    return with_ehead(sd)


def with_ehead(sd):
    """`T2Net.ehead` for --lview weights without one: the value head's conv,
    BatchNorm and hidden layer, and the energy row of its output layer."""
    if any(k.startswith("ehead.") for k in sd):
        return sd
    sd = dict(sd)
    for k, v in list(sd.items()):
        if k.startswith("vconv.0.") or k.startswith("vconv.1."):
            sd["ehead." + k[len("vconv.") :]] = v.clone()
        elif k.startswith("vfc.0."):
            sd["ehead.4." + k[len("vfc.0.") :]] = v.clone()
    sd["ehead.6.weight"] = sd["vfc.2.weight"][2:3].clone()
    sd["ehead.6.bias"] = sd["vfc.2.bias"][2:3].clone()
    return sd


def dense_x(idx, scal):
    b = idx.shape[0]
    ones = torch.ones(b, MAX_ACTIVE, device=scal.device, dtype=scal.dtype)
    x = torch.zeros(b, SPARSE_DIM + 1, device=scal.device, dtype=scal.dtype)
    x = x.scatter(1, idx.long(), ones)[:, :SPARSE_DIM]
    return torch.cat([x, scal], 1)


class Tier1Export(nn.Module):
    def __init__(self, trunk, t2=None, pos_value=True):
        super().__init__()
        self.trunk = trunk
        self.t2 = t2
        self.pos_value = pos_value

    def forward(self, ridx, rscal):
        x = dense_x(ridx, rscal)
        if self.t2 is not None:
            # One value function: the tier-2 head's value at the lattice root
            # (the turn start, nothing committed) via forward_root (drops dead kid/ehead ONNX nodes).
            h = self.trunk.forward_trunk(x)
            v_node, v_pos = self.t2.forward_root(h, x)
            v1 = v_pos if (self.t2.lview and self.pos_value) else v_node
        else:
            h, v1 = self.trunk(x)
        return torch.sigmoid(v1), h.half()


class Tier2Export(nn.Module):
    def __init__(self, t2):
        super().__init__()
        self.t2 = t2

    def forward(self, hs, hidx, nidx, nscal, kid):
        # hs: the call's distinct trunk images [U, C, N, N]; hidx [B] each
        # row's (one upload per turn start, not per row).
        # kid: flat [T] indices row * CELLS * slots + cell * slots + slot (no padding),
        # where slots is t2.slots (46 or 47 for --lview, 37 legacy).
        h = hs.index_select(0, hidx.long())
        logit, vlog, v2, extra = self.t2(h.float(), dense_x(nidx, nscal))
        k = kid.long()
        out = (logit.reshape(-1).gather(0, k), torch.sigmoid(vlog.reshape(-1).gather(0, k)), torch.sigmoid(v2))
        if self.t2.lview:
            out = out + (extra[:, 1],)
        return out


def export_tier2_onnx(t2, c_trunk, out_path, dev, n_scalars=None):
    """Export only `tier2.onnx` on `dev` with gather stride `row * CELLS * t2.slots + cell * t2.slots + slot`."""
    t2.eval()
    ns = int(n_scalars) if n_scalars is not None else int(getattr(t2, "n_scalars", N_SCALARS))
    assert ns in VALID_N_SCALARS, ns
    assert int(getattr(t2, "n_scalars", ns)) == ns, (getattr(t2, "n_scalars", None), ns)
    b, k = 64, 24
    c = int(c_trunk)
    pad = torch.full((b, MAX_ACTIVE), SPARSE_DIM, dtype=torch.int32, device=dev)
    sc = torch.zeros(b, ns, device=dev)
    torch.onnx.export(
        Tier2Export(t2).to(dev).eval(),
        (
            torch.zeros(8, c, N, N, dtype=torch.float16, device=dev),
            torch.zeros(b, dtype=torch.int32, device=dev),
            pad,
            sc,
            torch.zeros(b * k, dtype=torch.int32, device=dev),
        ),
        out_path,
        input_names=["hs", "hidx", "nidx", "nscal", "kid"],
        output_names=["logit", "value", "v2"] + (["energy"] if t2.lview else []),
        dynamic_axes={
            "hs": {0: "u"},
            "hidx": {0: "b"},
            "nidx": {0: "b"},
            "nscal": {0: "b"},
            "kid": {0: "t"},
            "logit": {0: "t"},
            "value": {0: "t"},
            "v2": {0: "b"},
            "energy": {0: "b"},
        },
        opset_version=17,
        dynamo=False,
    )


def export_onnx(trunk, t2, out, dev, value_prior_tau=0.0, t1_from_t2=False, t1_node=False, t1_trunk=False, lview_v2=False, n_scalars=None, lv_slots=None):
    """`tier1.onnx` (turn start -> value, fp16 trunk image), `tier2.onnx`
    (trunk image + node + children -> children's logits and values, node
    value) and `lattice.json` (the trunk's width, sparse_planes, n_scalars, lv_slots)."""
    trunk.eval()
    t2.eval()
    ns = int(n_scalars) if n_scalars is not None else int(getattr(t2, "n_scalars", getattr(trunk.net, "n_scalars", N_SCALARS)))
    assert ns in VALID_N_SCALARS, ns
    assert int(getattr(trunk.net, "n_scalars", ns)) == ns, (getattr(trunk.net, "n_scalars", None), ns)
    assert int(getattr(t2, "n_scalars", ns)) == ns, (getattr(t2, "n_scalars", None), ns)
    lvs = int(lv_slots) if lv_slots is not None else int(getattr(t2, "lv_slots", t2.slots if t2.lview else LV_SLOTS_V46))
    if t2.lview:
        if lvs not in VALID_LV_SLOTS:
            raise ValueError(f"export_onnx: invalid lv_slots={lvs!r}, expected one of {VALID_LV_SLOTS}")
        assert int(t2.slots) == lvs, (t2.slots, lvs)
    b = 64
    c = trunk.net.stem[0].out_channels
    pad = torch.full((b, MAX_ACTIVE), SPARSE_DIM, dtype=torch.int32, device=dev)
    sc = torch.zeros(b, ns, device=dev)
    torch.onnx.export(
        Tier1Export(trunk, None if t1_trunk else t2 if t1_from_t2 or t2.lview else None, not t1_node).to(dev).eval(),
        (pad, sc),
        os.path.join(out, "tier1.onnx"),
        input_names=["ridx", "rscal"],
        output_names=["v1", "h"],
        dynamic_axes={"ridx": {0: "b"}, "rscal": {0: "b"}, "v1": {0: "b"}, "h": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )
    export_tier2_onnx(t2, c, os.path.join(out, "tier2.onnx"), dev, n_scalars=ns)
    with open(os.path.join(out, "lattice.json"), "w") as f:
        meta = {"c_trunk": c, "trunk_gather": True, "sparse_planes": SPARSE_PLANES, "n_scalars": ns}
        if t2.lview:
            meta["lview"] = True
            meta["lv_slots"] = lvs
        if lview_v2:
            meta["lview_v2"] = True
        if value_prior_tau > 0:
            # The search's priors: children's values over this temperature.
            meta["value_prior_tau"] = value_prior_tau
        json.dump(meta, f)


# =============================================================================
# Arb24 Neural Stack: RosterT0Net -> PosNetArb -> T2NetArb + Static TRT10 ONNX
# =============================================================================


def _make_flags_lut(flags_dim=FLAGS_DIM_LEGACY):
    """Static LUT decoding `nflags` bitmask:
      - `flags_dim == 6`: `[64, 6]` -> `[stay, kill, unsummon, decided, spawned, spawn_skip]`
      - `flags_dim == 8`: `[256, 8]` -> `+ [enemy_displaced_from, enemy_displaced_to]`."""
    fd = int(flags_dim)
    assert fd in VALID_FLAGS_DIMS, fd
    n_ent = 1 << fd
    lut = torch.zeros(n_ent, fd, dtype=torch.float32)
    for m in range(n_ent):
        for j in range(fd):
            if (m >> j) & 1:
                lut[m, j] = 1.0
    return lut


def _make_terr_lut():
    """Static [4, 2] LUT decoding 2-bit `rterr` -> [graveyard, water]."""
    return torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)


def _pad_stat_vec(vec, d_unit):
    """Slice or zero-pad a canonical unit stat vector (len 15) to `d_unit` (e.g. 13, 15, 16, or 20)."""
    d = int(d_unit)
    if d <= len(vec):
        return tuple(vec[:d])
    return tuple(vec) + (0.0,) * (d - len(vec))


def _make_dur_flags_lut():
    """Static [256, 7] float32 LUT decoding `rdur`/`ndur` byte 3 (`ward_and_dur_flags`):
      b0=persistent, b1=lumbering, b2=shackle, b3=wing_clip, b4=zero_atk, b5=has_shield, b6..7=ward_bonus(0..3)/3.0.
    Row 0 is all zeros so zero-duration cells contribute exact 0.0."""
    lut = np.zeros((256, 7), dtype=np.float32)
    for v in range(256):
        for bit in range(6):
            lut[v, bit] = 1.0 if ((v >> bit) & 1) else 0.0
        lut[v, 6] = float((v >> 6) & 0x3) / 3.0
    return torch.from_numpy(lut)


def _make_dur_b0_lut():
    """Static [256, 6] float32 LUT decoding Full-46 `rdur`/`ndur` byte 0:
      `byte0 = (def_shift & 0x0F) | (tb_code << 4)`, `tb_code = terrain_0_to_4 + 5 * blockaded in 0..9`
      -> `[def_shift (raw 0..15, scaled by DUR_NUM_SCALE[0] in encode_dur_cells), firestorm, earthquake, flood, whirlwind, blockaded]`.
    Keeping col 0 as exact integer `def_shift` and applying `dur_num_scale` in `encode_dur_cells` guarantees
    0-ULP bit-for-bit parity with legacy W1/W2 `dur10` in both FP32 and FP64."""
    lut = np.zeros((256, 6), dtype=np.float32)
    for v in range(256):
        lut[v, 0] = float(v & 0x0F)
        tb = (v >> 4) & 0x0F
        if tb < 10:
            terr = tb % 5
            if 1 <= terr <= 4:
                lut[v, terr] = 1.0
            if tb >= 5:
                lut[v, 5] = 1.0
    return torch.from_numpy(lut)


def _make_dur_b2_lut():
    """Static [256, 7] float32 LUT decoding Full-46 `rdur`/`ndur` byte 2:
      - `bit 7 == 0`: `(atk_red.min(31)) | (doom_cnt.min(3) << 5)`
      - `bit 7 == 1`: `taunt | (sticky << 1) | (undying << 2) | (soul_catcher_cnt.min(3) << 3) | (absorb_cnt.min(3) << 5) | 0x80`
      -> `[atk_red (raw 0..31, scaled by DUR_NUM_SCALE[2] in encode_dur_cells), taunt, sticky, absorb/3.0, undying, soul_catcher/3.0, doom/2.0]`.
    Keeping col 0 as exact integer `atk_red` and applying `dur_num_scale` in `encode_dur_cells` guarantees
    0-ULP bit-for-bit parity with legacy W1/W2 `dur10` in both FP32 and FP64."""
    lut = np.zeros((256, 7), dtype=np.float32)
    for v in range(256):
        if (v & 0x80) == 0:
            atk_red = v & 0x1F
            doom_cnt = (v >> 5) & 0x03
            lut[v, 0] = float(atk_red)
            lut[v, 6] = float(doom_cnt) / 2.0
        else:
            taunt = v & 0x01
            sticky = (v >> 1) & 0x01
            undying = (v >> 2) & 0x01
            sc_cnt = (v >> 3) & 0x03
            abs_cnt = (v >> 5) & 0x03
            lut[v, 1] = float(taunt)
            lut[v, 2] = float(sticky)
            lut[v, 3] = float(abs_cnt) / 3.0
            lut[v, 4] = float(undying)
            lut[v, 5] = float(sc_cnt) / 3.0
    return torch.from_numpy(lut)


def encode_dur_cells(
    dur_u8, dur_flags_lut, dur_num_scale, dtype=torch.float32, dur_b0_lut=None, dur_b2_lut=None
):
    """Decode `uint8[B, CELLS, 4]` into `[B, CELLS, 10]` (legacy W1/W2 `dur10`) or `[B, CELLS, 21]` (Full-46 `dur21`).
    Output order for `dur21`:
      `[0..10]`  bit-identical to W1/W2 `dur10` (`def_shift*0.25, def_add*0.1, atk_red*0.1, dur_flags[7]`)
      `[10..15]` W3 `[firestorm, earthquake, flood, whirlwind, blockaded]`
      `[15..21]` W5 `[taunt, sticky, absorb/3.0, undying, soul_catcher/3.0, doom/2.0]`.
    TRT-10 UINT8 rule (`10d3855`, W2): Casts `dur_u8.long()` as OP #1 BEFORE any Slice/Reshape/Gather!"""
    dur_i = dur_u8.long()  # OP #1: Cast UINT8 -> INT64 before any Slice/Reshape/Gather
    if dur_b0_lut is None or dur_b2_lut is None:
        d_num = dur_i[:, :, :3].to(dtype=dtype) * dur_num_scale.to(dtype=dtype)
        d_fl_idx = dur_i[:, :, 3].reshape(-1)
        d_fl = dur_flags_lut.to(dtype=dtype).index_select(0, d_fl_idx).reshape(-1, CELLS, 7)
        return torch.cat([d_num, d_fl], dim=2)
    b0_f = dur_b0_lut.to(dtype=dtype).index_select(0, dur_i[:, :, 0].reshape(-1)).reshape(-1, CELLS, 6)
    b1_f = dur_i[:, :, 1:2].to(dtype=dtype)
    b2_f = dur_b2_lut.to(dtype=dtype).index_select(0, dur_i[:, :, 2].reshape(-1)).reshape(-1, CELLS, 7)
    b3_f = dur_flags_lut.to(dtype=dtype).index_select(0, dur_i[:, :, 3].reshape(-1)).reshape(-1, CELLS, 7)
    d_num = torch.cat([b0_f[:, :, 0:1], b1_f, b2_f[:, :, 0:1]], dim=2) * dur_num_scale.to(dtype=dtype)
    return torch.cat([d_num, b3_f, b0_f[:, :, 1:6], b2_f[:, :, 1:7]], dim=2)


def encode_dur_planes(
    dur_u8, dur_flags_lut, dur_num_scale, dtype=torch.float32, dur_b0_lut=None, dur_b2_lut=None
):
    """Decode `uint8[B, CELLS, 4]` into spatial feature map `[B, dur_feat_dim, N, N]` (`10` or `21`)."""
    feat_dim = DUR_FEAT_DIM_FULL if (dur_b0_lut is not None and dur_b2_lut is not None) else DUR_FEAT_DIM
    return (
        encode_dur_cells(
            dur_u8, dur_flags_lut, dur_num_scale, dtype=dtype, dur_b0_lut=dur_b0_lut, dur_b2_lut=dur_b2_lut
        )
        .transpose(1, 2)
        .reshape(-1, feat_dim, N, N)
    )


class SpellEncoder(nn.Module):
    """Lightweight Spell-Era encoder (shared architecture in T1 & T2):
      - `spell_channels == 4`: `[my_hand, pub_spent, my_passed, offer_mask]` (`cnt_scale = [0.25, 0.1, 0.25, 1.0]`)
      - `spell_channels == 5`: `[my_hand, opp_hand, pub_spent, my_passed, offer_mask]` (`cnt_scale = [0.25, 0.25, 0.1, 0.25, 1.0]`)
      - Op #1: `spell_u8.float()` BEFORE any Transpose/Slice/Reshape/Gather (TRT-10 UINT8 rule)
      - Per-spell embedding: `[SPELL_META(8), spell_emb(24), cnts_norm(C)] -> Linear(32+C -> 32) + SiLU` -> `spell_h[B, 46, 32]`
      - C-bucket weighted pool: `bmm([B, C, 46] @ [B, 46, 32]) -> Linear(C*32 -> 32) + SiLU` -> `spell_ctx[B, 32]`.
    Kaiming-initialized so downstream zero-init receivers (`spell_film`, `spell_to_inp`, `SpellGather`) get O(1) step-1 grads."""

    def __init__(self, emb_dim=SPELL_EMB_DIM, h_dim=SPELL_H_DIM, ctx_dim=SPELL_CTX_DIM, spell_channels=SPELL_CHANNELS):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.h_dim = int(h_dim)
        self.ctx_dim = int(ctx_dim)
        self.spell_channels = int(spell_channels)
        if self.spell_channels not in VALID_WORLD_RSPELL_CHANNELS:
            raise ValueError(
                f"unsupported SpellEncoder spell_channels={self.spell_channels}; expected one of {VALID_WORLD_RSPELL_CHANNELS}"
            )
        scales = SPELL_CNT_SCALE_5 if self.spell_channels == SPELL_WORLD_CHANNELS else SPELL_CNT_SCALE_4
        self.register_buffer("spell_meta", torch.from_numpy(SPELL_META_TABLE.copy()), persistent=False)
        self.register_buffer("cnt_scale", torch.tensor(scales, dtype=torch.float32).view(1, self.spell_channels, 1), persistent=False)
        self.spell_emb = nn.Parameter(torch.randn(NUM_SPELLS, self.emb_dim) * 0.05)
        self.in_proj = nn.Linear(8 + self.emb_dim + self.spell_channels, self.h_dim)
        self.ctx_proj = nn.Linear(self.spell_channels * self.h_dim, self.ctx_dim)

    @classmethod
    def from_4ch(cls, src_enc):
        """Construct a 5-channel `SpellEncoder` with exact function-preserving warm-start weights
        transferred from a 4-channel `SpellEncoder` (channel 1 `opp_hand` zero-initialized)."""
        assert int(src_enc.spell_channels) == SPELL_CHANNELS, src_enc.spell_channels
        mod = cls(
            emb_dim=src_enc.emb_dim,
            h_dim=src_enc.h_dim,
            ctx_dim=src_enc.ctx_dim,
            spell_channels=SPELL_WORLD_CHANNELS,
        ).to(device=src_enc.spell_emb.device)
        w45 = widen_spell_encoder_sd_4_to_5(src_enc.state_dict(), src_prefix="", dst_prefix="")
        mod.load_state_dict(w45, strict=True)
        return mod

    def forward_float(self, sp_f, dtype=None):
        """Run on an already-cast float tensor `sp_f: float[B, C, 46]` (`C == self.spell_channels`)."""
        dt = sp_f.dtype if dtype is None else dtype
        if sp_f.dtype != dt:
            sp_f = sp_f.to(dtype=dt)
        sp_norm = sp_f * self.cnt_scale.to(dtype=dt)  # [B, C, 46]
        sp_cnts = sp_norm.transpose(1, 2)  # [B, 46, C]
        base_s = torch.cat([self.spell_meta.to(dtype=dt), self.spell_emb.to(dtype=dt)], dim=1)  # [46, 32]
        # Broadcast [1, 46, 32] -> [B, 46, 32] via zero-add (no dynamic Shape/Expand in ONNX)
        base_b = base_s.unsqueeze(0) + (sp_cnts[:, :, :1] * 0.0)
        spell_h = F.silu(self.in_proj(torch.cat([base_b, sp_cnts], dim=2)))  # [B, 46, 32]
        pooled = torch.bmm(sp_norm, spell_h).reshape(-1, self.spell_channels * self.h_dim)  # [B, C*32]
        spell_ctx = F.silu(self.ctx_proj(pooled))  # [B, 32]
        return spell_ctx, spell_h

    def forward(self, spell_u8, dtype=None):
        # OP #1: Cast UINT8 -> FLOAT32 before ANY Mul/Transpose/Reshape (TRT-10 UINT8 rule)
        return self.forward_float(spell_u8.float(), dtype=dtype)


class SpellGather(nn.Module):
    """Shared spell-head residual added onto `T2NetArb.kid` slots:
      - `76..93` (17 `EndDurations` slots -> `SpellId 27..44`, with global `slot 86 = drain` evaluated at `g_y`)
      - `95` (`SETTLE_DISCARD_SPELL`, global `g_y`, `cell = spell_id in 0..46`)
      - `96` (`SETTLE_PICK_OFFER`, global `g_y`, `cell = spell_id in 0..46`; exact A/B permutation symmetry!)
      - `97` (`SETTLE_ALT_CARD`, global `g_y`, `cell = spell_id in 0..46`, reserved Wave 2/4)
    `k_proj` has Kaiming init; all receiving query/bias projections (`q_dur`, `q_disc`, `q_pick`, `q_alt`, `b_proj`)
    are zero-init -> exact `0.0` at step 0 with O(1) step-1 gradients."""

    def __init__(self, ch, spell_dim=SPELL_H_DIM, dim=16):
        super().__init__()
        self.ch = int(ch)
        self.spell_dim = int(spell_dim)
        self.dim = int(dim)
        self.k_proj = nn.Linear(self.spell_dim, 2 * self.dim, bias=False)
        self.b_proj = nn.Linear(self.spell_dim, 4 * 2, bias=False)
        self.q_dur = nn.Conv2d(self.ch, 2 * self.dim, 1, bias=False)
        self.q_disc = nn.Linear(self.ch, 2 * self.dim, bias=False)
        self.q_pick = nn.Linear(self.ch, 2 * self.dim, bias=False)
        self.q_alt = nn.Linear(self.ch, 2 * self.dim, bias=False)
        nn.init.zeros_(self.b_proj.weight)
        nn.init.zeros_(self.q_dur.weight)
        nn.init.zeros_(self.q_disc.weight)
        nn.init.zeros_(self.q_pick.weight)
        nn.init.zeros_(self.q_alt.weight)
        self.register_buffer("k104_ids", torch.tensor(K104_EXTRA_SPELL_IDS, dtype=torch.int64), persistent=False)

    def forward(self, y, g_y, spell_h, extra_spatial=False):
        d = self.dim
        scale = d ** -0.5
        dt = y.dtype
        sh = spell_h.to(dtype=dt)
        k_sp = self.k_proj(sh).reshape(-1, NUM_SPELLS, 2, d)  # [B, 46, 2, d]
        b_sp = self.b_proj(sh).reshape(-1, NUM_SPELLS, 4, 2)  # [B, 46, 4, 2]

        # 1. EndDurations slots 76..93 (17 slots -> SpellId 27..44; slot 86 = idx 10 = drain uses g_y)
        q_dur_y = self.q_dur(y).reshape(-1, 2, d, CELLS).transpose(2, 3)  # [B, 2, CELLS, d]
        q_dur_g = F.linear(g_y, self.q_dur.weight[:, :, 0, 0]).reshape(-1, 2, 1, d)  # [B, 2, 1, d]
        k_dur = k_sp[:, 27:44].permute(0, 2, 3, 1)  # [B, 2, d, 17]
        b_dur = b_sp[:, 27:44, 0, :].transpose(1, 2).unsqueeze(2)  # [B, 2, 1, 17]
        d_dur = torch.matmul(q_dur_y, k_dur) * scale + b_dur  # [B, 2, CELLS, 17]
        d_drain = torch.matmul(q_dur_g, k_dur[:, :, :, 10:11]) * scale + b_dur[:, :, :, 10:11]  # [B, 2, 1, 1]
        d_dur = torch.cat([d_dur[:, :, :, :10], d_drain.expand(-1, -1, CELLS, -1), d_dur[:, :, :, 11:]], dim=3)

        # 2. Card-settlement slots 95 (disc), 96 (pick), 97 (alt): cell = spell_id in 0..46, padded to CELLS
        k_all = k_sp.permute(0, 2, 3, 1)  # [B, 2, d, 46]
        pad_c = CELLS - NUM_SPELLS
        assert pad_c >= 0, (CELLS, NUM_SPELLS)
        card_modes = []
        for mode_i, q_lin in ((1, self.q_disc), (2, self.q_pick), (3, self.q_alt)):
            q_m = q_lin(g_y).reshape(-1, 2, 1, d)  # [B, 2, 1, d]
            s_46 = (torch.matmul(q_m, k_all) * scale).squeeze(2) + b_sp[:, :, mode_i, :].transpose(1, 2)  # [B, 2, 46]
            if pad_c > 0:
                s_c = F.pad(s_46, (0, pad_c))  # [B, 2, CELLS]
            else:
                s_c = s_46
            card_modes.append(s_c)
        d_card = torch.stack(card_modes, dim=3)  # [B, 2, CELLS, 3]
        if extra_spatial:
            # 3. Full-46 k104 spatial slots 98..104 -> SpellIds [14, 15, 16, 17, 18, 13] via q_dur_y + b_sp[:, ids, 0, :]
            k_cs = k_sp.index_select(1, self.k104_ids).permute(0, 2, 3, 1)  # [B, 2, d, 6]
            b_cs = b_sp.index_select(1, self.k104_ids)[:, :, 0, :].transpose(1, 2).unsqueeze(2)  # [B, 2, 1, 6]
            d_cs = torch.matmul(q_dur_y, k_cs) * scale + b_cs  # [B, 2, CELLS, 6]
            return d_dur[:, 0], d_dur[:, 1], d_card[:, 0], d_card[:, 1], d_cs[:, 0], d_cs[:, 1]
        return d_dur[:, 0], d_dur[:, 1], d_card[:, 0], d_card[:, 1]


def _arb_build_u26(tbl, necro_vec, zombie_vec, necro_override=None):
    """Build [B, 26, d_unit] unit stat table (0=Necro, 1=Zombie, 2..26=slots 0..23) without dynamic Shape ops."""
    z1 = tbl[:, :1, :] * 0.0
    necro_b = (z1 + necro_vec.to(dtype=tbl.dtype)) if necro_override is None else necro_override.to(dtype=tbl.dtype)
    zombie_b = z1 + zombie_vec.to(dtype=tbl.dtype)
    return torch.cat([necro_b, zombie_b, tbl], dim=1), z1


def _arb_expand_base_planes(
    rboard, rterr, rtbl, eye53, terr_lut, necro_vec, zombie_vec, d_unit=D_UNIT, rnecro=None
):
    """Expand turn-start `(rboard[B,CELLS], rterr[B,CELLS], rtbl[B,24,d_unit])`
    (plus optional per-side `rnecro[B,2,d_unit]` = `[necro_me, necro_opp]`) into `[B, 2*d_unit+2, N, N]`
    (`0..d` my stats, `d..2d` opp stats, `2d` grave, `2d+1` water).
    Uses direct LUT `index_select` in eager training/holdout and preserves static `EYE53 + bmm` during ONNX export."""
    d = int(d_unit)
    if rnecro is None:
        u26_my, z1 = _arb_build_u26(rtbl, necro_vec, zombie_vec)
        u26_opp = u26_my
    else:
        rn = rnecro.to(dtype=rtbl.dtype)
        u26_my, z1 = _arb_build_u26(rtbl, necro_vec, zombie_vec, necro_override=rn[:, 0:1, :])
        u26_opp, _ = _arb_build_u26(rtbl, necro_vec, zombie_vec, necro_override=rn[:, 1:2, :])
    z26 = u26_my * 0.0
    z1_26 = torch.cat([z1, z1], dim=2)
    cell_lut = torch.cat([z1_26, torch.cat([u26_my, z26], dim=2), torch.cat([z26, u26_opp], dim=2)], dim=1)  # [B, 53, 2*d]
    if torch.onnx.is_in_onnx_export():
        oh = eye53.to(dtype=rtbl.dtype).index_select(0, rboard.reshape(-1).long()).reshape(-1, CELLS, 53)
        board_stats = torch.bmm(oh, cell_lut).transpose(1, 2).reshape(-1, 2 * d, N, N)
    else:
        b_sz = rboard.shape[0]
        flat_idx = (torch.arange(b_sz, device=rboard.device, dtype=torch.int64)[:, None] * 53 + rboard.long()).reshape(-1)
        board_stats = cell_lut.reshape(-1, 2 * d).index_select(0, flat_idx).reshape(b_sz, CELLS, 2 * d).transpose(1, 2).reshape(b_sz, 2 * d, N, N)
    terr = terr_lut.to(dtype=rtbl.dtype).index_select(0, rterr.reshape(-1).long()).reshape(-1, CELLS, 2).transpose(1, 2).reshape(-1, 2, N, N)
    return torch.cat([board_stats, terr], dim=1), u26_my, z1


def _arb_expand_child_planes(
    rtbl_roots, grp, nfinal, nflags, flags_lut, necro_vec, zombie_vec, d_unit=D_UNIT, rnecro_roots=None, flags_dim=None
):
    """Direct LUT gather of child-only T2 planes `[M, d_unit + flags_dim, N, N]`
    (`fl[:, :4]`, `final_stats[d_unit]`, `fl[:, 4:]`) for M children sharing G roots via `grp`."""
    d = int(d_unit)
    dt = rtbl_roots.dtype
    fl_dim = int(flags_dim) if flags_dim is not None else int(flags_lut.shape[1])
    necro_me = rnecro_roots.to(dtype=dt)[:, 0:1, :] if rnecro_roots is not None else None
    u26_my, z1 = _arb_build_u26(rtbl_roots, necro_vec, zombie_vec, necro_override=necro_me)
    final_lut = torch.cat([z1, u26_my], dim=1)  # [G, 27, d]
    m = nfinal.shape[0]
    flat_idx = (grp.long()[:, None] * 27 + nfinal.long()).reshape(-1)
    final_stats = final_lut.reshape(-1, d).index_select(0, flat_idx).reshape(m, CELLS, d).transpose(1, 2).reshape(m, d, N, N)
    fl = flags_lut.to(dtype=dt).index_select(0, nflags.reshape(-1).long()).reshape(m, CELLS, fl_dim).transpose(1, 2).reshape(m, fl_dim, N, N)
    return torch.cat([fl[:, :4], final_stats, fl[:, 4:]], dim=1)


def _arb_expand_t2_planes_from_base(
    base_p, rtbl, nfinal, nflags, flags_lut, necro_vec, zombie_vec, d_unit=D_UNIT, rnecro=None, flags_dim=None
):
    """Expand child planes `[B, d_unit + flags_dim, N, N]` via direct LUT gather and concat onto precomputed `base_p`."""
    d = int(d_unit)
    dt = rtbl.dtype
    fl_dim = int(flags_dim) if flags_dim is not None else int(flags_lut.shape[1])
    necro_me = rnecro.to(dtype=dt)[:, 0:1, :] if rnecro is not None else None
    u26_my, z1 = _arb_build_u26(rtbl, necro_vec, zombie_vec, necro_override=necro_me)
    final_lut = torch.cat([z1, u26_my], dim=1)  # [B, 27, d]
    b_sz = nfinal.shape[0]
    flat_idx = (torch.arange(b_sz, device=nfinal.device, dtype=torch.int64)[:, None] * 27 + nfinal.long()).reshape(-1)
    final_stats = final_lut.reshape(-1, d).index_select(0, flat_idx).reshape(b_sz, CELLS, d).transpose(1, 2).reshape(b_sz, d, N, N)
    fl = flags_lut.to(dtype=dt).index_select(0, nflags.reshape(-1).long()).reshape(b_sz, CELLS, fl_dim).transpose(1, 2).reshape(b_sz, fl_dim, N, N)
    return torch.cat([base_p.to(dtype=dt), fl[:, :4], final_stats, fl[:, 4:]], dim=1)


def _arb_expand_t2_planes(
    rboard, rterr, rtbl, nfinal, nflags, eye53, eye27, terr_lut, flags_lut, necro_vec, zombie_vec, d_unit=D_UNIT, rnecro=None, flags_dim=None
):
    """Expand T2 arb node into `[B, 3*d_unit + 2 + flags_dim, N, N]`:
    `0..2d+2` base, `2d+2..2d+5` fates, `2d+5` decided, `2d+6..3d+6` final friendly stats, `3d+6..3d+2+flags_dim` post-final flags.
    Uses direct LUT `index_select` in eager mode and preserves static `EYE53/EYE27 + bmm` during ONNX export."""
    d = int(d_unit)
    fl_dim = int(flags_dim) if flags_dim is not None else int(flags_lut.shape[1])
    base_p, u26_my, z1 = _arb_expand_base_planes(
        rboard, rterr, rtbl, eye53, terr_lut, necro_vec, zombie_vec, d_unit=d, rnecro=rnecro
    )
    final_lut = torch.cat([z1, u26_my], dim=1)  # [B, 27, d]
    if torch.onnx.is_in_onnx_export():
        oh_f = eye27.to(dtype=rtbl.dtype).index_select(0, nfinal.reshape(-1).long()).reshape(-1, CELLS, 27)
        final_stats = torch.bmm(oh_f, final_lut).transpose(1, 2).reshape(-1, d, N, N)
    else:
        b_sz = nfinal.shape[0]
        flat_idx = (torch.arange(b_sz, device=nfinal.device, dtype=torch.int64)[:, None] * 27 + nfinal.long()).reshape(-1)
        final_stats = final_lut.reshape(-1, d).index_select(0, flat_idx).reshape(b_sz, CELLS, d).transpose(1, 2).reshape(b_sz, d, N, N)
    fl = flags_lut.to(dtype=rtbl.dtype).index_select(0, nflags.reshape(-1).long()).reshape(-1, CELLS, fl_dim).transpose(1, 2).reshape(-1, fl_dim, N, N)
    return torch.cat([base_p, fl[:, :4], final_stats, fl[:, 4:]], dim=1)


def _arb_reinf_stat(reinf, tbl, d_unit=D_UNIT):
    """Stat-weighted reinforcement sums `[B, 2*d_unit]` (`d` my + `d` opp) = `einsum('bsr,bsd->brd', reinf, tbl).flatten(1)`."""
    return torch.bmm(reinf.to(dtype=tbl.dtype).transpose(1, 2), tbl).reshape(-1, 2 * int(d_unit))


class RosterT0Block(nn.Module):
    """Pre-RMSNorm SwiGLU Transformer block over 24 ordered roster slots with learned `pos_bias[H, 24, 24]`."""

    def __init__(self, dim=T0_DIM, heads=T0_HEADS, ffn_dim=T0_FFN):
        super().__init__()
        assert dim % heads == 0, (dim, heads)
        self.dim = int(dim)
        self.heads = int(heads)
        self.hd = self.dim // self.heads
        self.ffn_dim = int(ffn_dim)
        self.n1 = RMSNorm(self.dim)
        self.n2 = RMSNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.o = nn.Linear(self.dim, self.dim, bias=False)
        # Zero-init so T0 starts permutation-equivariant and learns slot order from data;
        # excluded from AdamW decay under --adam-no-decay-1d.
        self.pos_bias = nn.Parameter(torch.zeros(self.heads, MAX_ROSTER_SLOTS, MAX_ROSTER_SLOTS))
        self.up = nn.Linear(self.dim, 2 * self.ffn_dim, bias=False)
        self.down = nn.Linear(self.ffn_dim, self.dim, bias=False)

    def forward(self, x):
        qkv = self.qkv(self.n1(x)).reshape(-1, MAX_ROSTER_SLOTS, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = self.pos_bias.unsqueeze(0).to(dtype=q.dtype)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * (self.hd ** -0.5) + bias, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(-1, MAX_ROSTER_SLOTS, self.dim)
        x = x + self.o(y)
        gu = self.up(self.n2(x))
        g, u = gu[..., : self.ffn_dim], gu[..., self.ffn_dim :]
        x = x + self.down(F.silu(g) * u)
        return x


class RosterT0Net(nn.Module):
    """Per-game static roster/techline preprocessor (`t0.onnx`, fp32, CPU EP at inference).

    Input:  `roster_static: float32[B, 24, 15]` = `[stat_vec(13), can_buy_me(1), can_buy_opp(1)]`
    Output: `t0_ctx: float32[B, 32]`, `t0_slot: float32[B, 24, 32]`

    Ordered (NO permutation equivariance): `slot_pos [1,24,64]` and `pos_bias [4,24,24]` start at 0
    (excluded from AdamW decay under `--adam-no-decay-1d`), while all Linear/Norm weights keep standard
    O(1) init so step-1 updates into zero-init T1/T2 receiving projections immediately unlock T0 gradients.
    """

    def __init__(self, dim=T0_DIM, heads=T0_HEADS, ffn_dim=T0_FFN, layers=T0_LAYERS, ctx_dim=T0_CTX_DIM, slot_dim=T0_SLOT_DIM, d_unit=D_UNIT):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.ffn_dim = int(ffn_dim)
        self.layers = int(layers)
        self.ctx_dim = int(ctx_dim)
        self.slot_dim = int(slot_dim)
        self.d_unit = int(d_unit)
        self.roster_static_dim = self.d_unit + 2
        self.in_proj = nn.Linear(self.roster_static_dim, self.dim)
        self.slot_pos = nn.Parameter(torch.zeros(1, MAX_ROSTER_SLOTS, self.dim))
        self.blocks = nn.ModuleList([RosterT0Block(self.dim, self.heads, self.ffn_dim) for _ in range(self.layers)])
        self.ctx_slot = nn.Linear(self.dim, 16)
        self.ctx_mlp = nn.Sequential(
            nn.LayerNorm(MAX_ROSTER_SLOTS * 16),
            nn.Linear(MAX_ROSTER_SLOTS * 16, 64),
            nn.SiLU(),
            nn.Linear(64, self.ctx_dim),
        )
        self.slot_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.slot_dim),
        )

    def forward(self, roster_static):
        x = self.in_proj(roster_static) + self.slot_pos.to(dtype=roster_static.dtype)
        for blk in self.blocks:
            x = blk(x)
        ctx_flat = self.ctx_slot(x).reshape(-1, MAX_ROSTER_SLOTS * 16)
        t0_ctx = self.ctx_mlp(ctx_flat)
        t0_slot = self.slot_head(x)
        return t0_ctx, t0_slot


class T0Export(nn.Module):
    def __init__(self, t0_net):
        super().__init__()
        self.t0_net = t0_net

    def forward(self, roster_static):
        t0_ctx, t0_slot = self.t0_net(roster_static.float())
        return t0_ctx.float(), t0_slot.float()


class PosNetArb(nn.Module):
    """Arbitrary-roster Tier-1 trunk (`tier1.onnx`), matching `PosNet` body (`blocks`, `tf_blocks`, `head`)
    with static TRT-10 on-GPU stat expansion (`EYE53 + bmm`), `reinf_stat` border-exact stem channels,
    optional per-side `rnecro` (`n_global_scalars=22`), and zero-init receiving projections for `t0_ctx`
    and ordered `rreinf`."""

    def __init__(
        self,
        ch,
        blocks,
        hex_planes=False,
        rich_head=False,
        pos_tf=0,
        heads=0,
        d_unit=D_UNIT,
        n_global_scalars=N_GLOBAL_SCALARS,
        per_side_necro=None,
        dur_feat_dim=None,
        t1_split_world=False,
        world_rspell_channels=SPELL_CHANNELS,
    ):
        super().__init__()
        self.ch = int(ch)
        self.n_blocks = int(blocks)
        self.heads = int(heads)
        self.hex_planes = bool(hex_planes)
        self.rich_head = bool(rich_head)
        self.pos_tf = int(pos_tf)
        self.d_unit = int(d_unit)
        self.board_planes = 2 * self.d_unit + 2
        self.n_scalars, self.per_side_necro = resolve_arb_scalar_cfg(n_global_scalars, per_side_necro)
        self.pos_scalars = self.n_scalars - 3
        self.spells_enabled = (self.n_scalars == N_GLOBAL_SCALARS_S50)
        self.t1_split_world = bool(t1_split_world)
        self.world_rspell_channels = int(world_rspell_channels)
        if self.world_rspell_channels not in VALID_WORLD_RSPELL_CHANNELS:
            raise ValueError(
                f"unsupported world_rspell_channels={self.world_rspell_channels}; expected one of {VALID_WORLD_RSPELL_CHANNELS}"
            )
        if self.t1_split_world:
            assert self.spells_enabled, "PosNetArb(t1_split_world=True) requires spells_enabled (n_global_scalars=50)"
        if self.world_rspell_channels == SPELL_WORLD_CHANNELS:
            assert self.t1_split_world, (
                "PosNetArb(world_rspell_channels=5) requires t1_split_world=True "
                "(monolithic tier1.onnx with 5-ch rspell is disallowed; mirrors Rust lattice_ort.rs)"
            )
        if dur_feat_dim is None:
            self.dur_feat_dim = DUR_FEAT_DIM_FULL if self.d_unit >= D_UNIT_SPELLS_FULL else DUR_FEAT_DIM
        else:
            self.dur_feat_dim = int(dur_feat_dim)
            if self.dur_feat_dim not in VALID_DUR_FEAT_DIMS:
                raise ValueError(f"unsupported dur_feat_dim={self.dur_feat_dim}; expected one of {VALID_DUR_FEAT_DIMS}")
        # Stem input channel layout (d = self.d_unit, P = self.pos_scalars = 19/33/47):
        #   0..2d+2            : board planes (d my, d opp, grave, water)
        #   2d+2..2d+2+P       : P pos global scalars (rscal[0..9] + rscal[12..n_scalars])
        #   2d+2+P..4d+2+P     : 2d stat-weighted reinforcement sums (d my + d opp)
        #   4d+2+P             : constant ones plane
        #   [4d+3+P..4d+6+P    : optional 3 hex geometry planes]
        #   off..off+32        : rt0_ctx (32, zero-init in stem[0].weight)
        #   off+32..off+48     : rreinf_proj(rreinf) (16, Kaiming-init proj -> zero-init in stem[0].weight)
        self.base_in_ch = self.board_planes + self.pos_scalars + 2 * self.d_unit + 1 + (HEX_PLANES_COUNT if self.hex_planes else 0)
        in_ch = self.base_in_ch + T0_CTX_DIM + ARB_REINF_ORD_DIM
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, self.ch, 3, padding=1, bias=False), norm2d(self.ch), nn.ReLU()
        )
        # Kaiming-init ordered rreinf projection; receiving columns in stem[0] are zero-init (no double-zero saddle).
        self.rreinf_proj = nn.Linear(MAX_ROSTER_SLOTS * 2, ARB_REINF_ORD_DIM, bias=False)
        with torch.no_grad():
            self.stem[0].weight[:, self.base_in_ch :].zero_()
        # Zero-init post-stem FiLM from t0_ctx: exact identity at step 0, O(1) grad on step 1.
        self.t0_film = nn.Linear(T0_CTX_DIM, 2 * self.ch)
        nn.init.zeros_(self.t0_film.weight)
        nn.init.zeros_(self.t0_film.bias)

        if self.spells_enabled:
            if self.t1_split_world:
                self.spell_enc = None
                self.spell_film = None
            else:
                # Strictly 4-ch mover-observable in trunk so h_trunk/yh_base NEVER leaks opp_hand into Tier 2!
                self.spell_enc = SpellEncoder(spell_channels=SPELL_CHANNELS)
                self.spell_film = nn.Linear(SPELL_CTX_DIM, 2 * self.ch)
                nn.init.zeros_(self.spell_film.weight)
                nn.init.zeros_(self.spell_film.bias)
            self.rdur_proj = nn.Conv2d(self.dur_feat_dim, self.ch, 1, bias=False)
            nn.init.zeros_(self.rdur_proj.weight)
            self.register_buffer("dur_flags_lut", _make_dur_flags_lut(), persistent=False)
            self.register_buffer("dur_num_scale", torch.tensor(DUR_NUM_SCALE, dtype=torch.float32).view(1, 1, 3), persistent=False)
            if self.dur_feat_dim == DUR_FEAT_DIM_FULL:
                self.register_buffer("dur_b0_lut", _make_dur_b0_lut(), persistent=False)
                self.register_buffer("dur_b2_lut", _make_dur_b2_lut(), persistent=False)
            else:
                self.dur_b0_lut = None
                self.dur_b2_lut = None
        else:
            self.spell_enc = None
            self.spell_film = None
            self.rdur_proj = None
            self.dur_b0_lut = None
            self.dur_b2_lut = None

        self.blocks = init_trunk(
            nn.Sequential(*[TfBlock(self.ch, self.heads) if self.heads else ResBlock(self.ch) for _ in range(self.n_blocks)]),
            self.ch,
        )
        self.tf_blocks = nn.Sequential(*[HexBiasTfBlock(self.ch, heads=4) for _ in range(self.pos_tf)]) if self.pos_tf > 0 else None
        self.head = RichValueHead(self.ch) if self.rich_head else ValueHead(self.ch)

        self.register_buffer("eye53", torch.eye(53, dtype=torch.float32), persistent=False)
        self.register_buffer("terr_lut", _make_terr_lut(), persistent=False)
        self.register_buffer("necro_vec", torch.tensor(_pad_stat_vec(NECRO_STAT_VEC, self.d_unit), dtype=torch.float32).view(1, 1, self.d_unit), persistent=False)
        self.register_buffer("zombie_vec", torch.tensor(_pad_stat_vec(ZOMBIE_STAT_VEC, self.d_unit), dtype=torch.float32).view(1, 1, self.d_unit), persistent=False)
        if self.hex_planes:
            self.register_buffer("hex_geom", make_hex_planes(N), persistent=False)

    def inputs_with_base(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None):
        dtype = rscal.dtype
        rtbl_d = rtbl.to(dtype=dtype)
        rreinf_d = rreinf.to(dtype=dtype)
        rt0_d = rt0_ctx.to(dtype=dtype)
        rn = rnecro if (self.per_side_necro and rnecro is not None) else None
        base_p, _, _ = _arb_expand_base_planes(
            rboard, rterr, rtbl_d, self.eye53, self.terr_lut, self.necro_vec, self.zombie_vec,
            d_unit=self.d_unit, rnecro=rn,
        )
        reinf_stat = _arb_reinf_stat(rreinf_d, rtbl_d, d_unit=self.d_unit)  # [B, 2*d_unit]
        sc_pos = torch.cat([rscal[:, :9], rscal[:, 12 : self.n_scalars]], dim=1)  # [B, pos_scalars]
        reinf_ord = self.rreinf_proj(rreinf_d.reshape(-1, MAX_ROSTER_SLOTS * 2))  # [B, 16]
        ones = (rscal[:, :1] * 0.0 + 1.0)
        sc_vec = torch.cat([sc_pos, reinf_stat, ones], dim=1)  # [B, pos_scalars + 2*d_unit + 1]
        sc_ch = self.pos_scalars + 2 * self.d_unit + 1
        sc_planes = sc_vec.reshape(-1, sc_ch, 1, 1).expand(-1, sc_ch, N, N)
        ctx_vec = torch.cat([rt0_d, reinf_ord], dim=1)  # [B, 48]
        ctx_planes = ctx_vec.reshape(-1, T0_CTX_DIM + ARB_REINF_ORD_DIM, 1, 1).expand(-1, T0_CTX_DIM + ARB_REINF_ORD_DIM, N, N)
        if self.hex_planes:
            hex_p = self.hex_geom.to(dtype=dtype) + (rscal[:, :1] * 0.0).reshape(-1, 1, 1, 1)
            inp = torch.cat([base_p, sc_planes, hex_p, ctx_planes], dim=1)
        else:
            inp = torch.cat([base_p, sc_planes, ctx_planes], dim=1)
        return inp, base_p, reinf_stat

    def forward_trunk_with_base(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        inp, base28, reinf_stat = self.inputs_with_base(rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rnecro)
        h = self.stem(inp)
        gb = self.t0_film(rt0_ctx.to(dtype=h.dtype))
        g = gb[:, : self.ch].reshape(-1, self.ch, 1, 1)
        b = gb[:, self.ch :].reshape(-1, self.ch, 1, 1)
        if self.spells_enabled:
            bsz = h.shape[0]
            if self.spell_enc is not None:
                if rspell is None:
                    rspell_4 = torch.zeros((bsz, SPELL_CHANNELS, NUM_SPELLS), dtype=torch.uint8, device=h.device)
                elif not torch.onnx.is_in_onnx_export() and int(rspell.shape[1]) == SPELL_WORLD_CHANNELS:
                    # Strictly drop opp_hand (ch 1) in trunk so h_trunk/yh_base never depends on opp_hand
                    rspell_4 = demote_rspell_5_to_4_tensor(rspell)
                else:
                    rspell_4 = rspell
                sp_ctx, _ = self.spell_enc(rspell_4, dtype=h.dtype)
                sgb = self.spell_film(sp_ctx)
                g = g + sgb[:, : self.ch].reshape(-1, self.ch, 1, 1)
                b = b + sgb[:, self.ch :].reshape(-1, self.ch, 1, 1)
            if rdur is None:
                rdur = torch.zeros((bsz, CELLS, DUR_BYTES), dtype=torch.uint8, device=h.device)
            y_rdur = self.rdur_proj(
                encode_dur_planes(
                    rdur, self.dur_flags_lut, self.dur_num_scale, dtype=h.dtype,
                    dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
                )
            )
            h = h * (1.0 + torch.tanh(g)) + b + y_rdur
        else:
            h = h * (1.0 + torch.tanh(g)) + b
        h = self.blocks(h)
        if self.tf_blocks is not None:
            h = self.tf_blocks(h)
        return h, base28, reinf_stat

    def forward_trunk(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        h, _, _ = self.forward_trunk_with_base(
            rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rnecro, rspell=rspell, rdur=rdur
        )
        return h

    def forward(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        h = self.forward_trunk(
            rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rnecro, rspell=rspell, rdur=rdur
        )
        return self.head(h)


class TrunkArb(nn.Module):
    """Wrapper matching `Trunk` API for `PosNetArb`."""

    def __init__(self, net, update_unused_head_bn=True):
        super().__init__()
        self.net = net
        self.update_unused_head_bn = bool(update_unused_head_bn)

    def forward_trunk_with_base(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        h, base28, reinf_stat = self.net.forward_trunk_with_base(
            rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rnecro, rspell=rspell, rdur=rdur
        )
        if self.training and self.update_unused_head_bn and hasattr(self.net, "head") and _has_training_bn(self.net.head):
            with torch.no_grad():
                self.net.head(h)
        return h, base28, reinf_stat

    def forward_trunk(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        h, _, _ = self.forward_trunk_with_base(
            rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rnecro, rspell=rspell, rdur=rdur
        )
        return h

    def forward(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        h = self.net.forward_trunk(
            rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rnecro, rspell=rspell, rdur=rdur
        )
        if _in_autocast(h):
            with torch.amp.autocast(h.device.type, enabled=False):
                return h, self.net.head(h.float())
        return h, self.net.head(h)


class SpawnGather(nn.Module):
    """Per-cell x 24-slot spawn policy/value head added onto `kid` slots `42..66`:
      1. Stat-linear skip (`stat_q(y) @ tbl^T + stat_b(tbl)`) initialized via `pinv(S_buyable_no_range)`
         for exact `< 1e-6` step-0 spawn parity under ANY 24-slot permutation.
      2. Contextual `[t0_slot, nreinf]` branch (`SiLU(Linear(34->32))` -> Kaiming `K_sp`, zero-init `Q_sp`
         and zero-init `b_sp`), exact `0.0` at step 0 with O(1) step-1 gradients (no dead saddle).
    """

    def __init__(self, ch, slot_dim=T0_SLOT_DIM, dim=16, d_unit=D_UNIT):
        super().__init__()
        self.dim = int(dim)
        self.d_unit = int(d_unit)
        # 1. Stat-linear skip (zero-init from scratch; filled by pinv in upgrade_to_arb24.py)
        self.stat_q = nn.Conv2d(ch, 2 * self.d_unit, 1, bias=False)
        self.stat_b = nn.Linear(self.d_unit, 2, bias=False)
        nn.init.zeros_(self.stat_q.weight)
        nn.init.zeros_(self.stat_b.weight)
        # 2. Contextual [t0_slot(32), nreinf(2)] branch
        self.slot_fc = nn.Linear(slot_dim + 2, 32)
        self.k_proj = nn.Linear(32, 2 * self.dim, bias=False)
        self.q_proj = nn.Conv2d(ch, 2 * self.dim, 1, bias=False)
        self.b_proj = nn.Linear(32, 2, bias=False)
        nn.init.zeros_(self.q_proj.weight)
        nn.init.zeros_(self.b_proj.weight)

    def forward(self, y, tbl, t0_slot, nreinf):
        d = self.dim
        dt = y.dtype
        tbl_d = tbl.to(dtype=dt)
        sq = self.stat_q(y).reshape(-1, 2, self.d_unit, CELLS).transpose(2, 3)  # [B, 2, CELLS, d_unit]
        sb = self.stat_b(tbl_d).transpose(1, 2).unsqueeze(2)  # [B, 2, 1, 24]
        d_stat = torch.matmul(sq, tbl_d.transpose(1, 2).unsqueeze(1)) + sb  # [B, 2, CELLS, 24]

        slot_in = torch.cat([t0_slot.to(dtype=dt), nreinf.to(dtype=dt)], dim=-1)  # [B, 24, 34]
        slot_h = F.silu(self.slot_fc(slot_in))  # [B, 24, 32]
        k_sp = self.k_proj(slot_h).reshape(-1, MAX_ROSTER_SLOTS, 2, d).permute(0, 2, 3, 1)  # [B, 2, 16, 24]
        q_sp = self.q_proj(y).reshape(-1, 2, d, CELLS).transpose(2, 3)  # [B, 2, CELLS, 16]
        b_sp = self.b_proj(slot_h).transpose(1, 2).unsqueeze(2)  # [B, 2, 1, 24]
        d_ctx = torch.matmul(q_sp, k_sp) * (d ** -0.5) + b_sp  # [B, 2, CELLS, 24]

        tot = d_stat + d_ctx
        return tot[:, 0], tot[:, 1]


class T2NetArb(nn.Module):
    """Arbitrary-roster Tier-2 lattice net (`tier2.onnx`), 53 board+decision planes (`d_unit=15`),
    `n_global_scalars in {18, 22, 36}`, `2*d_unit` `reinf_stat` channels, pre-BN `[t0_ctx, reinf_ord]` branch,
    `MoveGather` (`LV_EXILE_SLOT_ARB=66`), `SpawnGather` (`42..66`), `lv_slots in {67, 73}`
    (slots `67..73` = `PickNecro(0..6)` with zero MoveGather/SpawnGather residual)."""

    def __init__(
        self,
        c_trunk,
        ch,
        blocks,
        lview=True,
        heads=0,
        energy_arch="orig",
        vhead_res=False,
        kid_move_gather=False,
        kid_adv=False,
        d_unit=D_UNIT,
        n_global_scalars=N_GLOBAL_SCALARS,
        per_side_necro=None,
        lv_slots=None,
        dur_feat_dim=None,
        flags_dim=None,
        world_rspell_channels=SPELL_CHANNELS,
    ):
        super().__init__()
        assert lview, "T2NetArb requires lview=True"
        self.c_trunk = int(c_trunk)
        self.ch = int(ch)
        self.d_unit = int(d_unit)
        self.n_scalars, self.per_side_necro = resolve_arb_scalar_cfg(n_global_scalars, per_side_necro)
        self.lv_slots = resolve_arb_lv_slots(self.n_scalars, lv_slots)
        self.slots = self.lv_slots
        self.spells_enabled = (self.n_scalars == N_GLOBAL_SCALARS_S50 and self.lv_slots >= LV_SLOTS_SPELLS_K98)
        self.world_rspell_channels = int(world_rspell_channels)
        if self.world_rspell_channels not in VALID_WORLD_RSPELL_CHANNELS:
            raise ValueError(
                f"unsupported world_rspell_channels={self.world_rspell_channels}; expected one of {VALID_WORLD_RSPELL_CHANNELS}"
            )
        self.adv_necro_sel = (
            self.n_scalars in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50)
            and self.lv_slots in (LV_SLOTS_ARB_K73,) + SPELL_LV_SLOTS
        )
        if flags_dim is None:
            self.flags_dim = (
                FLAGS_DIM_FULL
                if (self.lv_slots >= LV_SLOTS_SPELLS_K104 or self.d_unit >= D_UNIT_SPELLS_FULL)
                else FLAGS_DIM_LEGACY
            )
        else:
            self.flags_dim = int(flags_dim)
            if self.flags_dim not in VALID_FLAGS_DIMS:
                raise ValueError(f"unsupported flags_dim={self.flags_dim}; expected one of {VALID_FLAGS_DIMS}")
        if dur_feat_dim is None:
            self.dur_feat_dim = (
                DUR_FEAT_DIM_FULL
                if (self.lv_slots >= LV_SLOTS_SPELLS_K104 or self.d_unit >= D_UNIT_SPELLS_FULL)
                else DUR_FEAT_DIM
            )
        else:
            self.dur_feat_dim = int(dur_feat_dim)
            if self.dur_feat_dim not in VALID_DUR_FEAT_DIMS:
                raise ValueError(f"unsupported dur_feat_dim={self.dur_feat_dim}; expected one of {VALID_DUR_FEAT_DIMS}")
        self.board_planes = 2 * self.d_unit + 2
        self.t2_planes = 3 * self.d_unit + 2 + self.flags_dim
        self.lview = True
        self.energy_arch = energy_arch
        self.kid_adv = bool(kid_adv)
        self.n_scalar = 3

        # inp[0] channels: h(c_trunk) + planes(3*d_unit + 2 + flags_dim) + nscal(n_scalars) + reinf_stat(2*d_unit)
        in_ch = self.c_trunk + self.t2_planes + self.n_scalars + 2 * self.d_unit
        self.inp = nn.Sequential(
            nn.Conv2d(in_ch, self.ch, 1, bias=False), norm2d(self.ch), nn.ReLU()
        )
        # Pre-BN additive branch from [t0_ctx(32), reinf_proj(nreinf)(16)]: Kaiming first layer, zero-init receiver.
        self.reinf_proj = nn.Linear(MAX_ROSTER_SLOTS * 2, ARB_REINF_ORD_DIM, bias=False)
        self.ctx_to_inp = nn.Linear(T0_CTX_DIM + ARB_REINF_ORD_DIM, self.ch, bias=False)
        nn.init.zeros_(self.ctx_to_inp.weight)

        if self.spells_enabled:
            self.rdur_to_inp = nn.Conv2d(self.dur_feat_dim, self.ch, 1, bias=False)
            self.ndur_to_inp = nn.Conv2d(self.dur_feat_dim, self.ch, 1, bias=False)
            nn.init.zeros_(self.rdur_to_inp.weight)
            nn.init.zeros_(self.ndur_to_inp.weight)
            # Strictly 4-channel mover-observable encoder for tier2 `nspell: [B, 4, 46]`
            self.spell_enc = SpellEncoder(spell_channels=SPELL_CHANNELS)
            # Optional 5-channel dual-hand encoder for tier1 root world head `rspell: [B, 5, 46]`
            self.world_spell_enc = (
                SpellEncoder(spell_channels=SPELL_WORLD_CHANNELS)
                if self.world_rspell_channels == SPELL_WORLD_CHANNELS
                else None
            )
            self.spell_to_inp = nn.Linear(SPELL_CTX_DIM, self.ch, bias=False)
            nn.init.zeros_(self.spell_to_inp.weight)
            self.spell_gather = SpellGather(self.ch, spell_dim=SPELL_H_DIM, dim=16)
            self.register_buffer("dur_flags_lut", _make_dur_flags_lut(), persistent=False)
            self.register_buffer("dur_num_scale", torch.tensor(DUR_NUM_SCALE, dtype=torch.float32).view(1, 1, 3), persistent=False)
            if self.dur_feat_dim == DUR_FEAT_DIM_FULL:
                self.register_buffer("dur_b0_lut", _make_dur_b0_lut(), persistent=False)
                self.register_buffer("dur_b2_lut", _make_dur_b2_lut(), persistent=False)
            else:
                self.dur_b0_lut = None
                self.dur_b2_lut = None
        else:
            self.rdur_to_inp = None
            self.ndur_to_inp = None
            self.spell_enc = None
            self.world_spell_enc = None
            self.spell_to_inp = None
            self.spell_gather = None
            self.dur_b0_lut = None
            self.dur_b2_lut = None

        self.blocks = init_trunk(
            nn.Sequential(*[TfBlock(self.ch, heads) if heads else ResBlock(self.ch) for _ in range(blocks)]),
            self.ch,
        )
        self.kid = nn.Conv2d(self.ch, 2 * self.lv_slots, 1)
        self.move_gather = MoveGather(self.ch, dim=16) if kid_move_gather else None
        self.spawn_gather = SpawnGather(self.ch, slot_dim=T0_SLOT_DIM, dim=16, d_unit=self.d_unit)
        self.vconv = nn.Sequential(nn.Conv2d(self.ch, 4, 1, bias=False), norm2d(4), nn.ReLU())
        self.vfc = nn.Sequential(nn.Linear(4 * CELLS, 64), nn.ReLU(), nn.Linear(64, self.n_scalar))
        self.vhead_res = Conv3x3PoolHead(self.ch, out_dim=self.n_scalar, zero_init=True) if vhead_res else None
        if energy_arch == "conv3x3_pool":
            self.ehead = Conv3x3PoolEHead(self.ch)
        elif energy_arch == "orig":
            self.ehead = nn.Sequential(
                nn.Conv2d(self.ch, 4, 1, bias=False),
                norm2d(4),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(4 * CELLS, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
        else:
            raise ValueError(f"unknown energy_arch: {energy_arch}")
        # Uniform initial policy priors.
        nn.init.zeros_(self.kid.weight[: self.lv_slots])
        nn.init.zeros_(self.kid.bias[: self.lv_slots])

        self.register_buffer("eye53", torch.eye(53, dtype=torch.float32), persistent=False)
        self.register_buffer("eye27", torch.eye(27, dtype=torch.float32), persistent=False)
        self.register_buffer("terr_lut", _make_terr_lut(), persistent=False)
        self.register_buffer("flags_lut", _make_flags_lut(self.flags_dim), persistent=False)
        self.register_buffer("necro_vec", torch.tensor(_pad_stat_vec(NECRO_STAT_VEC, self.d_unit), dtype=torch.float32).view(1, 1, self.d_unit), persistent=False)
        self.register_buffer("zombie_vec", torch.tensor(_pad_stat_vec(ZOMBIE_STAT_VEC, self.d_unit), dtype=torch.float32).view(1, 1, self.d_unit), persistent=False)
        root_mask = torch.ones(1, self.n_scalars, dtype=torch.float32)
        root_mask[0, 9:12] = 0.0  # T2-only stage scalars zeroed at turn start
        if self.n_scalars >= N_GLOBAL_SCALARS_S50:
            root_mask[0, 46:48] = 0.0  # T2-only EndDurations / CardSettlement stage scalars zeroed at turn start
        self.register_buffer("root_scal_mask", root_mask, persistent=False)

    def _scalar_values(self, y):
        sv = self.vfc(self.vconv(y).flatten(1))
        if self.vhead_res is not None:
            sv = sv + self.vhead_res(y)
        return sv

    def _run_unused_head_bn(self, y, skip_vconv=False, skip_ehead=False):
        if not self.training:
            return
        if not skip_vconv and _has_training_bn(self.vconv):
            with torch.no_grad():
                self.vconv(y)
        if not skip_ehead and _has_training_bn(self.ehead):
            with torch.no_grad():
                self.ehead(y)

    def _ctx_bias(self, t0_ctx, nreinf, dtype):
        reinf_ord = self.reinf_proj(nreinf.to(dtype=dtype).reshape(-1, MAX_ROSTER_SLOTS * 2))
        return self.ctx_to_inp(torch.cat([t0_ctx.to(dtype=dtype), reinf_ord], dim=1)).reshape(-1, self.ch, 1, 1)

    def expand_planes(self, rboard, rterr, rtbl, nfinal, nflags, rnecro=None):
        rn = rnecro if (self.per_side_necro and rnecro is not None) else None
        return _arb_expand_t2_planes(
            rboard, rterr, rtbl, nfinal, nflags,
            self.eye53, self.eye27, self.terr_lut, self.flags_lut, self.necro_vec, self.zombie_vec,
            d_unit=self.d_unit, rnecro=rn, flags_dim=self.flags_dim,
        )

    def root_spell_encoder(self):
        """Return the SpellEncoder used for Tier-1 root/world `rspell` (`world_spell_enc` 5-ch when enabled, else 4-ch `spell_enc`)."""
        return self.world_spell_enc if self.world_spell_enc is not None else self.spell_enc

    def add_explicit_move_gather(self, y, rec_of, ksrc, kslot, kdst, lg, vl):
        """Add explicit board-wide `Q(y_src) · K(y_dst) * (dim ** -0.5)` MoveGather residual for
        k108 board-wide slots (`104=PostMoveRepo1`, `105=PostMoveRepo2`, `106=PostPortalSwap`),
        making T2 training 100% mathematically identical to `Tier2ExportArbCompact(k_pack_v2=True)`."""
        if self.move_gather is None or kdst is None or len(rec_of) == 0:
            return lg, vl
        is_bw = (kslot >= LV_POST_MOVE_REPO1_SLOT) & (kslot <= LV_POST_PORTAL_SWAP_SLOT)
        if not bool(is_bw.any()):
            return lg, vl
        bw_idx = torch.nonzero(is_bw, as_tuple=False).squeeze(1)
        d = int(self.move_gather.dim)
        scale = float(d ** -0.5)
        r_bw = rec_of.index_select(0, bw_idx).long()
        src_bw = ksrc.index_select(0, bw_idx).long().clamp(0, CELLS - 1)
        dst_bw = kdst.index_select(0, bw_idx).long().clamp(0, CELLS - 1)
        y_in = y if torch.is_autocast_enabled(y.device.type) else y.to(dtype=self.move_gather.q.weight.dtype)
        q = self.move_gather.q(y_in).reshape(-1, 2, d, CELLS).transpose(2, 3)  # [B, 2, CELLS, d]
        k = self.move_gather.k(y_in).reshape(-1, 2, d, CELLS).transpose(2, 3)  # [B, 2, CELLS, d]
        dots = (q[r_bw, :, src_bw, :] * k[r_bw, :, dst_bw, :]).sum(dim=-1) * scale  # [M, 2]
        lg_out = lg.clone()
        vl_out = vl.clone()
        lg_out.index_add_(0, bw_idx, dots[:, 0].to(dtype=lg_out.dtype))
        vl_out.index_add_(0, bw_idx, dots[:, 1].to(dtype=vl_out.dtype))
        return lg_out, vl_out

    def _forward_features_from_planes_with_spell(
        self, h, planes47, nscal, reinf_stat, nreinf, t0_ctx, rdur=None, ndur=None, nspell=None, spell_enc=None
    ):
        dt = h.dtype
        sc_all = torch.cat([nscal.to(dtype=dt), reinf_stat.to(dtype=dt)], dim=1)  # [B, n_scalars + 2*d_unit]
        sc_ch = self.n_scalars + 2 * self.d_unit
        sc_planes = sc_all.reshape(-1, sc_ch, 1, 1).expand(-1, sc_ch, N, N)
        pre_bn = self.inp[0](torch.cat([h, planes47.to(dtype=dt), sc_planes], dim=1)) + self._ctx_bias(t0_ctx, nreinf, dt)
        spell_h = None
        if self.spells_enabled:
            bsz = h.shape[0]
            if rdur is not None:
                pre_bn = pre_bn + self.rdur_to_inp(
                    encode_dur_planes(
                        rdur, self.dur_flags_lut, self.dur_num_scale, dtype=dt,
                        dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
                    )
                )
            if ndur is not None:
                pre_bn = pre_bn + self.ndur_to_inp(
                    encode_dur_planes(
                        ndur, self.dur_flags_lut, self.dur_num_scale, dtype=dt,
                        dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
                    )
                )
            enc = self.spell_enc if spell_enc is None else spell_enc
            exp_ch = int(getattr(enc, "spell_channels", SPELL_CHANNELS))
            if nspell is None:
                nspell = torch.zeros((bsz, exp_ch, NUM_SPELLS), dtype=torch.uint8, device=h.device)
            elif not torch.onnx.is_in_onnx_export() and int(nspell.shape[1]) != exp_ch:
                nspell = (
                    promote_rspell_4_to_5_tensor(nspell)
                    if exp_ch == SPELL_WORLD_CHANNELS
                    else demote_rspell_5_to_4_tensor(nspell)
                )
            spell_ctx, spell_h = enc(nspell, dtype=dt)
            pre_bn = pre_bn + self.spell_to_inp(spell_ctx).reshape(-1, self.ch, 1, 1)
        return self.blocks(self.inp[2](self.inp[1](pre_bn))), spell_h

    def forward_features_from_planes(
        self, h, planes47, nscal, reinf_stat, nreinf, t0_ctx, rdur=None, ndur=None, nspell=None, spell_enc=None
    ):
        y, _ = self._forward_features_from_planes_with_spell(
            h, planes47, nscal, reinf_stat, nreinf, t0_ctx, rdur=rdur, ndur=ndur, nspell=nspell, spell_enc=spell_enc
        )
        return y

    def _forward_features_with_spell(
        self, h, rboard, rterr, rtbl, t0_ctx, nfinal, nflags, nreinf, nscal,
        rnecro=None, base_p=None, rdur=None, ndur=None, nspell=None,
    ):
        dt = h.dtype
        rtbl_d = rtbl.to(dtype=dt)
        if base_p is not None and not torch.onnx.is_in_onnx_export():
            rn = rnecro if (self.per_side_necro and rnecro is not None) else None
            planes47 = _arb_expand_t2_planes_from_base(
                base_p, rtbl_d, nfinal, nflags, self.flags_lut, self.necro_vec, self.zombie_vec,
                d_unit=self.d_unit, rnecro=rn, flags_dim=self.flags_dim,
            )
        else:
            planes47 = self.expand_planes(rboard, rterr, rtbl_d, nfinal, nflags, rnecro=rnecro)
        reinf_stat = _arb_reinf_stat(nreinf.to(dtype=dt), rtbl_d, d_unit=self.d_unit)
        return self._forward_features_from_planes_with_spell(
            h, planes47, nscal, reinf_stat, nreinf, t0_ctx, rdur=rdur, ndur=ndur, nspell=nspell
        )

    def forward_features(
        self, h, rboard, rterr, rtbl, t0_ctx, nfinal, nflags, nreinf, nscal,
        rnecro=None, base_p=None, rdur=None, ndur=None, nspell=None,
    ):
        y, _ = self._forward_features_with_spell(
            h, rboard, rterr, rtbl, t0_ctx, nfinal, nflags, nreinf, nscal,
            rnecro=rnecro, base_p=base_p, rdur=rdur, ndur=ndur, nspell=nspell,
        )
        return y

    def forward_root_from_base(self, h, base28, reinf_stat, rscal, rreinf, rt0_ctx, rspell=None, rdur=None):
        """Turn-start root value (`v_node, v_pos`) reusing already-expanded `base_p` and `reinf_stat`."""
        dt = h.dtype
        z_dec = (rscal[:, :1].to(dtype=dt) * 0.0).reshape(-1, 1, 1, 1).expand(-1, self.t2_planes - self.board_planes, N, N)
        planes47 = torch.cat([base28.to(dtype=dt), z_dec], dim=1)
        rscal_root = rscal.to(dtype=dt) * self.root_scal_mask.to(dtype=dt)
        y = self.forward_features_from_planes(
            h, planes47, rscal_root, reinf_stat, rreinf, rt0_ctx, rdur=rdur, ndur=None, nspell=rspell,
            spell_enc=self.root_spell_encoder(),
        )
        if _in_autocast(y):
            with torch.amp.autocast(y.device.type, enabled=False):
                sv = self._scalar_values(y.float())
        else:
            sv = self._scalar_values(y)
        self._run_unused_head_bn(y, skip_vconv=True, skip_ehead=(self.energy_arch != "orig"))
        return sv[:, 0], sv[:, 1]

    def forward_root(self, h, rboard, rterr, rtbl, rt0_ctx, rreinf, rscal, rnecro=None, rspell=None, rdur=None):
        """Turn-start root value (`v_node, v_pos`): zeroed T2 decision planes and stage scalars `9..12` (and `46..48` for s50)."""
        dt = h.dtype
        rtbl_d = rtbl.to(dtype=dt)
        rn = rnecro if (self.per_side_necro and rnecro is not None) else None
        base28, _, _ = _arb_expand_base_planes(
            rboard, rterr, rtbl_d, self.eye53, self.terr_lut, self.necro_vec, self.zombie_vec,
            d_unit=self.d_unit, rnecro=rn,
        )
        reinf_stat = _arb_reinf_stat(rreinf.to(dtype=dt), rtbl_d, d_unit=self.d_unit)
        return self.forward_root_from_base(h, base28, reinf_stat, rscal, rreinf, rt0_ctx, rspell=rspell, rdur=rdur)

    def forward_energy(self, h_roots, grp, planes47, nscal, nreinf, tbl, t0_ctx, detach=False, rdur_roots=None, nspell=None, ndur=None):
        """Energy scalar [M] for M children sharing G root trunk images `h_roots[grp]`.
        Exact linear equivalence to `forward_features` (`inp[0]` 1x1 conv + `reinf_stat` + `ctx_to_inp` + spell/dur)."""
        with torch.set_grad_enabled(not detach and torch.is_grad_enabled()):
            w = self.inp[0].weight
            c = h_roots.shape[1]
            dt = h_roots.dtype
            yh = F.conv2d(h_roots, w[:, :c])
            if self.spells_enabled and rdur_roots is not None:
                yh = yh + self.rdur_to_inp(
                    encode_dur_planes(
                        rdur_roots, self.dur_flags_lut, self.dur_num_scale, dtype=dt,
                        dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
                    )
                )
            yp = F.conv2d(planes47.to(dtype=dt), w[:, c : c + self.t2_planes])
            reinf_stat = _arb_reinf_stat(nreinf.to(dtype=dt), tbl.to(dtype=dt), d_unit=self.d_unit)
            sc_all = torch.cat([nscal.to(dtype=dt), reinf_stat], dim=1)
            ys = F.linear(sc_all, w[:, c + self.t2_planes :, 0, 0]).reshape(-1, self.ch, 1, 1)
            yc = self._ctx_bias(t0_ctx, nreinf, dt)
            pre = yh[grp] + yp + ys + yc
            if self.spells_enabled:
                if ndur is not None:
                    pre = pre + self.ndur_to_inp(
                        encode_dur_planes(
                            ndur, self.dur_flags_lut, self.dur_num_scale, dtype=dt,
                            dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
                        )
                    )
                if nspell is None:
                    nspell = torch.zeros((pre.shape[0], SPELL_CHANNELS, NUM_SPELLS), dtype=torch.uint8, device=pre.device)
                sp_ctx, _ = self.spell_enc(nspell, dtype=dt)
                pre = pre + self.spell_to_inp(sp_ctx).reshape(-1, self.ch, 1, 1)
            y = self.blocks(self.inp[2](self.inp[1](pre)))
        if detach:
            y = y.detach()
        else:
            self._run_unused_head_bn(y, skip_vconv=False, skip_ehead=True)
        if _in_autocast(y):
            with torch.amp.autocast(y.device.type, enabled=False):
                return self.ehead(y.float()).squeeze(1)
        return self.ehead(y).squeeze(1)

    def forward_energy_factored(
        self, h_roots, base_p_roots, t0_ctx_roots, rtbl_roots, grp, nfinal, nflags, nscal, nreinf,
        rnecro_roots=None, detach=False, rdur_roots=None, nspell=None, ndur=None,
    ):
        """Root-factored energy scalar [M] for M children sharing G roots via `grp`:
        Computes `inp[0]` for `h_roots`, `base_p_roots`, `t0_ctx_roots`, and optional `rdur_roots` ONCE per G unique roots
        and expands only the `d_unit + 6` child-specific planes (`nfinal`, `nflags`, plus optional `nspell`, `ndur`) across M children.
        Mathematically identical to `expand_planes + forward_energy`."""
        with torch.set_grad_enabled(not detach and torch.is_grad_enabled()):
            w = self.inp[0].weight
            c = h_roots.shape[1]
            dt = h_roots.dtype
            rtbl_r = rtbl_roots.to(dtype=dt)
            rn_r = rnecro_roots.to(dtype=dt) if (self.per_side_necro and rnecro_roots is not None) else None
            yh_h = F.conv2d(h_roots, w[:, :c])
            yh_base = F.conv2d(base_p_roots.to(dtype=dt), w[:, c : c + self.board_planes])
            w_ctx = self.ctx_to_inp.weight
            yh_ctx = F.linear(t0_ctx_roots.to(dtype=dt), w_ctx[:, :T0_CTX_DIM]).reshape(-1, self.ch, 1, 1)
            yh_roots = yh_h + yh_base + yh_ctx  # [G, ch, N, N]
            if self.spells_enabled and rdur_roots is not None:
                yh_roots = yh_roots + self.rdur_to_inp(
                    encode_dur_planes(
                        rdur_roots, self.dur_flags_lut, self.dur_num_scale, dtype=dt,
                        dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
                    )
                )

            child_p = _arb_expand_child_planes(
                rtbl_r, grp, nfinal, nflags, self.flags_lut, self.necro_vec, self.zombie_vec,
                d_unit=self.d_unit, rnecro_roots=rn_r, flags_dim=self.flags_dim,
            )
            yp_child = F.conv2d(child_p, w[:, c + self.board_planes : c + self.t2_planes])

            nreinf_d = nreinf.to(dtype=dt)
            tbl_c = rtbl_r.index_select(0, grp)
            reinf_stat = _arb_reinf_stat(nreinf_d, tbl_c, d_unit=self.d_unit)
            sc_all = torch.cat([nscal.to(dtype=dt), reinf_stat], dim=1)
            ys = F.linear(sc_all, w[:, c + self.t2_planes :, 0, 0], self.inp[0].bias)
            reinf_ord = self.reinf_proj(nreinf_d.reshape(-1, MAX_ROSTER_SLOTS * 2))
            yc_reinf = F.linear(reinf_ord, w_ctx[:, T0_CTX_DIM:], self.ctx_to_inp.bias)
            y_bias = (ys + yc_reinf).reshape(-1, self.ch, 1, 1)
            pre = yh_roots[grp] + yp_child + y_bias
            if self.spells_enabled:
                if ndur is not None:
                    pre = pre + self.ndur_to_inp(
                        encode_dur_planes(
                            ndur, self.dur_flags_lut, self.dur_num_scale, dtype=dt,
                            dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
                        )
                    )
                if nspell is None:
                    nspell = torch.zeros((pre.shape[0], SPELL_CHANNELS, NUM_SPELLS), dtype=torch.uint8, device=pre.device)
                sp_ctx, _ = self.spell_enc(nspell, dtype=dt)
                pre = pre + self.spell_to_inp(sp_ctx).reshape(-1, self.ch, 1, 1)

            y = self.blocks(self.inp[2](self.inp[1](pre)))
        if detach:
            y = y.detach()
        else:
            self._run_unused_head_bn(y, skip_vconv=False, skip_ehead=True)
        if _in_autocast(y):
            with torch.amp.autocast(y.device.type, enabled=False):
                return self.ehead(y.float()).squeeze(1)
        return self.ehead(y).squeeze(1)

    def forward(
        self, h, rboard, rterr, rtbl, t0_ctx, t0_slot, nfinal, nflags, nreinf, nscal,
        rnecro=None, base_p=None, need_ehead=True, rdur=None, ndur=None, nspell=None,
    ):
        SLOTS = self.lv_slots
        y, spell_h = self._forward_features_with_spell(
            h, rboard, rterr, rtbl, t0_ctx, nfinal, nflags, nreinf, nscal,
            rnecro=rnecro, base_p=base_p, rdur=rdur, ndur=ndur, nspell=nspell,
        )
        self.last_y = y
        out = self.kid(y)  # [B, 2 * SLOTS, N, N]
        logit = out[:, :SLOTS].reshape(-1, SLOTS, CELLS).transpose(1, 2)  # [B, CELLS, SLOTS]
        vlog = out[:, SLOTS:].reshape(-1, SLOTS, CELLS).transpose(1, 2)
        sp, sv_sp = self.spawn_gather(y, rtbl, t0_slot, nreinf)  # [B, CELLS, 24]
        if self.move_gather is not None:
            dp, dv = self.move_gather(y)  # [B, CELLS, 37]
            logit_parts = [
                logit[:, :, :LV_MOVE_OFF],
                logit[:, :, LV_MOVE_OFF : LV_MOVE_OFF + 37] + dp,
                logit[:, :, LV_SPAWN_OFF:LV_SPAWN_SLOT0_ARB],
                logit[:, :, LV_SPAWN_SLOT0_ARB:LV_EXILE_SLOT_ARB] + sp,
                logit[:, :, LV_EXILE_SLOT_ARB : LV_EXILE_SLOT_ARB + 1] + dp[:, :, 0:1],
            ]
            vlog_parts = [
                vlog[:, :, :LV_MOVE_OFF],
                vlog[:, :, LV_MOVE_OFF : LV_MOVE_OFF + 37] + dv,
                vlog[:, :, LV_SPAWN_OFF:LV_SPAWN_SLOT0_ARB],
                vlog[:, :, LV_SPAWN_SLOT0_ARB:LV_EXILE_SLOT_ARB] + sv_sp,
                vlog[:, :, LV_EXILE_SLOT_ARB : LV_EXILE_SLOT_ARB + 1] + dv[:, :, 0:1],
            ]
        else:
            logit_parts = [
                logit[:, :, :LV_SPAWN_SLOT0_ARB],
                logit[:, :, LV_SPAWN_SLOT0_ARB:LV_EXILE_SLOT_ARB] + sp,
                logit[:, :, LV_EXILE_SLOT_ARB : LV_EXILE_SLOT_ARB + 1],
            ]
            vlog_parts = [
                vlog[:, :, :LV_SPAWN_SLOT0_ARB],
                vlog[:, :, LV_SPAWN_SLOT0_ARB:LV_EXILE_SLOT_ARB] + sv_sp,
                vlog[:, :, LV_EXILE_SLOT_ARB : LV_EXILE_SLOT_ARB + 1],
            ]
        if self.spells_enabled:
            # W2 [SHOWSTOPPER FIX]: replace global-slot slices (75, 86, 93..98) of `self.kid(y)`
            # with their spatial mean (equivalent by 1x1-conv linearity to `kid(y.mean(H, W))`),
            # matching `Tier2ExportArbCompact`'s virtual cell `y_ext[:, CELLS]` to < 1e-6 and
            # guaranteeing exact Offer A/B permutation symmetry in BOTH training and inference!
            g_y = y.mean(dim=(2, 3))  # [B, ch]
            if SLOTS > LV_SLOTS_SPELLS_K98:
                dur_p, dur_v, card_p, card_v, cs_dur_p, cs_dur_v = self.spell_gather(
                    y, g_y, spell_h, extra_spatial=True
                )
            else:
                dur_p, dur_v, card_p, card_v = self.spell_gather(y, g_y, spell_h)
                cs_dur_p = cs_dur_v = None
            # 67..75: PickNecro(0..8) — spatial, zero MoveGather/SpawnGather/SpellGather residual
            logit_parts.append(logit[:, :, LV_EXILE_SLOT_ARB + 1 : LV_END_DUR_DONE_SLOT])
            vlog_parts.append(vlog[:, :, LV_EXILE_SLOT_ARB + 1 : LV_END_DUR_DONE_SLOT])
            # 75: END_DUR_DONE (global)
            logit_parts.append(logit[:, :, LV_END_DUR_DONE_SLOT : LV_END_DUR_DONE_SLOT + 1].mean(dim=1, keepdim=True).expand(-1, CELLS, -1))
            vlog_parts.append(vlog[:, :, LV_END_DUR_DONE_SLOT : LV_END_DUR_DONE_SLOT + 1].mean(dim=1, keepdim=True).expand(-1, CELLS, -1))
            # 76..86: Cat 4a spatial durations (10 slots) + SpellGather dur[0..10]
            logit_parts.append(logit[:, :, LV_END_DUR_CAT4A_BASE:LV_END_DUR_DRAIN_SLOT] + dur_p[:, :, :10])
            vlog_parts.append(vlog[:, :, LV_END_DUR_CAT4A_BASE:LV_END_DUR_DRAIN_SLOT] + dur_v[:, :, :10])
            # 86: drain (global) + SpellGather dur[10] (already evaluated at g_y)
            logit_parts.append(
                logit[:, :, LV_END_DUR_DRAIN_SLOT : LV_END_DUR_DRAIN_SLOT + 1].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
                + dur_p[:, :, 10:11]
            )
            vlog_parts.append(
                vlog[:, :, LV_END_DUR_DRAIN_SLOT : LV_END_DUR_DRAIN_SLOT + 1].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
                + dur_v[:, :, 10:11]
            )
            # 87..93: Cat 4c reserved spatial durations (6 slots) + SpellGather dur[11..17]
            logit_parts.append(logit[:, :, LV_END_DUR_CAT4C_BASE:LV_SETTLE_USE_MANA_WELL_SLOT] + dur_p[:, :, 11:17])
            vlog_parts.append(vlog[:, :, LV_END_DUR_CAT4C_BASE:LV_SETTLE_USE_MANA_WELL_SLOT] + dur_v[:, :, 11:17])
            # 93..95: USE_MANA_WELL / SKIP_MANA_WELL (global, zero SpellGather residual)
            logit_parts.append(logit[:, :, LV_SETTLE_USE_MANA_WELL_SLOT:LV_SETTLE_DISCARD_SPELL_SLOT].mean(dim=1, keepdim=True).expand(-1, CELLS, -1))
            vlog_parts.append(vlog[:, :, LV_SETTLE_USE_MANA_WELL_SLOT:LV_SETTLE_DISCARD_SPELL_SLOT].mean(dim=1, keepdim=True).expand(-1, CELLS, -1))
            # 95..98: DISCARD_SPELL, PICK_OFFER, ALT_CARD (global + SpellGather card[0..3])
            card_end = LV_SETTLE_ALT_CARD_SLOT + 1
            logit_parts.append(
                logit[:, :, LV_SETTLE_DISCARD_SPELL_SLOT:card_end].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
                + card_p
            )
            vlog_parts.append(
                vlog[:, :, LV_SETTLE_DISCARD_SPELL_SLOT:card_end].mean(dim=1, keepdim=True).expand(-1, CELLS, -1)
                + card_v
            )
            if SLOTS > LV_SLOTS_SPELLS_K98:
                # 98..104: Normalize(14), Firestorm..Whirlwind(15..18), ImpendingDoom(13) — spatial + SpellGather cs_dur
                cs_end = min(SLOTS, LV_SLOTS_SPELLS_K104)
                logit_parts.append(logit[:, :, LV_SLOTS_SPELLS_K98:cs_end] + cs_dur_p)
                vlog_parts.append(vlog[:, :, LV_SLOTS_SPELLS_K98:cs_end] + cs_dur_v)
                if SLOTS > LV_SLOTS_SPELLS_K104:
                    # 104..108: PostMoveRepo1(104), PostMoveRepo2(105), PostPortalSwap(106), RaiseZombie(107)
                    # Base spatial kid(y); board-wide MoveGather Q(src).K(dst) for 104..106 is added per-kid via add_explicit_move_gather.
                    logit_parts.append(logit[:, :, LV_SLOTS_SPELLS_K104:SLOTS])
                    vlog_parts.append(vlog[:, :, LV_SLOTS_SPELLS_K104:SLOTS])
        elif SLOTS > LV_EXILE_SLOT_ARB + 1:
            # PickNecro slots 67..73: zero MoveGather / SpawnGather residual
            logit_parts.append(logit[:, :, LV_EXILE_SLOT_ARB + 1 : SLOTS])
            vlog_parts.append(vlog[:, :, LV_EXILE_SLOT_ARB + 1 : SLOTS])
        logit = torch.cat(logit_parts, dim=2)
        vlog = torch.cat(vlog_parts, dim=2)
        logit = logit.reshape(-1, CELLS * SLOTS)
        vlog = vlog.reshape(-1, CELLS * SLOTS)
        if _in_autocast(y):
            with torch.amp.autocast(y.device.type, enabled=False):
                yf = y.float()
                sv = self._scalar_values(yf)
                if need_ehead:
                    sv = torch.cat([sv[:, :2], self.ehead(yf)], 1)
                else:
                    sv = sv[:, :2]
        else:
            sv = self._scalar_values(y)
            if need_ehead:
                sv = torch.cat([sv[:, :2], self.ehead(y)], 1)
            else:
                sv = sv[:, :2]
        if not need_ehead:
            self._run_unused_head_bn(y, skip_vconv=True, skip_ehead=(self.energy_arch != "orig"))
        if self.kid_adv:
            out_dt = torch.float64 if vlog.dtype == torch.float64 else torch.float32
            vlog = vlog.to(out_dt) + sv[:, 0].detach().to(out_dt)[:, None]
        return logit, vlog, sv[:, 0], sv[:, 1:]


class RootValueArb(nn.Module):
    """Turn-start value for `arb24`: `TrunkArb` -> `T2NetArb.forward_root_from_base`."""

    def __init__(self, trunk, t2, node=False):
        super().__init__()
        self.trunk = trunk
        self.t2 = t2
        self.node = bool(node)

    def forward(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        h, base28, reinf_stat = self.trunk.forward_trunk_with_base(
            rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rnecro, rspell=rspell, rdur=rdur
        )
        v_node, v_pos = self.t2.forward_root_from_base(
            h, base28, reinf_stat, rscal, rreinf, rt0_ctx, rspell=rspell, rdur=rdur
        )
        return v_pos if not self.node else v_node


class Tier1ExportArb(nn.Module):
    """Exact `tier1.onnx` export wrapper for `arb24`.

    Inputs:  `rboard: i32[B, CELLS]`, `rterr: i32[B, CELLS]`, `rscal: f32[B, n_scalars]`,
             `rreinf: f32[B, 24, 2]`, `rtbl: f32[B, 24, d_unit]`, `rt0_ctx: f32[B, 32]`,
             plus `rnecro: f32[B, 2, d_unit]` when `per_side_necro=True` (`n_scalars=22`).
    Outputs: `v1: f32[B]` (sigmoid), `h: f16[B, c_trunk, N, N]`.
    """

    def __init__(self, trunk, t2=None, pos_value=True):
        super().__init__()
        self.trunk = trunk
        self.t2 = t2
        self.pos_value = bool(pos_value)
        self.n_scalars = int(trunk.net.n_scalars)
        self.per_side_necro = bool(trunk.net.per_side_necro)
        self.spells_enabled = bool(getattr(trunk.net, "spells_enabled", False))
        if t2 is not None:
            assert int(t2.n_scalars) == self.n_scalars and bool(t2.per_side_necro) == self.per_side_necro, (
                self.n_scalars, self.per_side_necro, t2.n_scalars, t2.per_side_necro
            )
            assert bool(getattr(t2, "spells_enabled", False)) == self.spells_enabled

    def forward(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        rn = rnecro if self.per_side_necro else None
        rs_p = rspell if self.spells_enabled else None
        rd_p = rdur if self.spells_enabled else None
        if self.t2 is not None:
            h, base28, reinf_stat = self.trunk.forward_trunk_with_base(
                rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rn, rspell=rs_p, rdur=rd_p
            )
            v_node, v_pos = self.t2.forward_root_from_base(
                h, base28, reinf_stat, rscal, rreinf, rt0_ctx, rspell=rs_p, rdur=rd_p
            )
            v1 = v_pos if self.pos_value else v_node
        else:
            h, v1 = self.trunk(rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=rn, rspell=rs_p, rdur=rd_p)
        return torch.sigmoid(v1), h.half()


class Tier2ExportArb(nn.Module):
    """Exact `tier2.onnx` export wrapper for `arb24` with `HsCache` ring-buffer fix (#1234 #9):
    `index_select(0, hidx.long())` FIRST on `(hs, uboard, uterr, utbl, ut0_ctx, ut0_slot[, unecro[, udur]])` so ALL
    stat expansion runs on `[B, ...]` (`<= 512`), NEVER across all `U = 4096` `HsCache` slots!"""

    def __init__(self, t2):
        super().__init__()
        self.t2 = t2
        self.n_scalars = int(t2.n_scalars)
        self.per_side_necro = bool(t2.per_side_necro)
        self.spells_enabled = bool(getattr(t2, "spells_enabled", False))

    def forward(
        self, hs, hidx, uboard, uterr, utbl, ut0_ctx, ut0_slot, nfinal, nflags, nreinf, nscal, kid,
        unecro=None, udur=None, nspell=None, ndur=None,
    ):
        hi = hidx.long()
        h = hs.index_select(0, hi).float()
        rboard = uboard.index_select(0, hi)
        rterr = uterr.index_select(0, hi)
        rtbl = utbl.index_select(0, hi)
        rt0_ctx = ut0_ctx.index_select(0, hi)
        rt0_slot = ut0_slot.index_select(0, hi)
        rnecro = unecro.index_select(0, hi) if (self.per_side_necro and unecro is not None) else None
        rdur = udur.index_select(0, hi) if (self.spells_enabled and udur is not None) else None
        ns_p = nspell if self.spells_enabled else None
        nd_p = ndur if self.spells_enabled else None
        logit, vlog, v2, extra = self.t2(
            h, rboard, rterr, rtbl, rt0_ctx, rt0_slot, nfinal, nflags, nreinf, nscal,
            rnecro=rnecro, rdur=rdur, ndur=nd_p, nspell=ns_p,
        )
        k = kid.long()
        return (
            logit.reshape(-1).index_select(0, k),
            torch.sigmoid(vlog.reshape(-1).index_select(0, k)),
            torch.sigmoid(v2),
            extra[:, 1],
        )


def fold_t2_arb_weights(t2):
    """Algebraically fold `T2NetArb.inp[0]` + eval-mode `inp[1]` (BatchNorm2d or Affine2d) +
    `reinf_proj` + `ctx_to_inp` (+ `rdur_to_inp`, `ndur_to_inp`, `spell_to_inp` when `spells_enabled`)
    into static FP32 matrices for `V3b` folded ONNX export."""
    w = t2.inp[0].weight.detach().float()[:, :, 0, 0]  # [ch, c_trunk + 5*d_unit + 8 + n_scalars]
    norm = t2.inp[1]
    if isinstance(norm, nn.BatchNorm2d):
        scale = norm.weight.detach().float() / torch.sqrt(norm.running_var.detach().float() + norm.eps)
        shift = norm.bias.detach().float() - norm.running_mean.detach().float() * scale
    elif hasattr(norm, "gamma") and hasattr(norm, "beta"):
        s_const = norm.scale.detach().float() if hasattr(norm, "scale") else 1.0
        scale = (norm.gamma.detach().float() * s_const).reshape(-1)
        shift = norm.beta.detach().float().reshape(-1)
    else:
        raise TypeError(f"unsupported T2NetArb.inp[1] norm type for folding: {type(norm)}")
    if t2.inp[0].bias is not None:
        shift = shift + t2.inp[0].bias.detach().float() * scale

    w_eff = w * scale[:, None]
    c = int(t2.c_trunk)
    d = int(t2.d_unit)
    ns = int(t2.n_scalars)
    flags_dim = int(getattr(t2, "flags_dim", FLAGS_DIM_LEGACY))
    post_fl = flags_dim - 4
    pos_board = 2 * d + 2
    t2_planes = int(t2.t2_planes)
    w_h = w_eff[:, 0:c]
    w_base = w_eff[:, c : c + pos_board]
    off = c + pos_board
    w_fl0 = w_eff[:, off : off + 4]
    w_final = w_eff[:, off + 4 : off + 4 + d]
    w_fl1 = w_eff[:, off + 4 + d : off + 4 + d + post_fl]
    off2 = c + t2_planes
    assert off + 4 + d + post_fl == off2, (off, d, post_fl, off2)
    w_scal = w_eff[:, off2 : off2 + ns]
    w_reinf_stat = w_eff[:, off2 + ns : off2 + ns + 2 * d]

    w_flags = torch.cat([w_fl0, w_fl1], dim=1)  # [ch, 6] or [ch, 8]
    flags_48_lut = t2.flags_lut.detach().float().to(w.device) @ w_flags.T  # [64, ch] or [256, ch]

    w_ctx_all = t2.ctx_to_inp.weight.detach().float() * scale[:, None]  # [ch, 48]
    w_t0_ctx = w_ctx_all[:, :T0_CTX_DIM]  # [ch, 32]
    w_ctx_reinf = w_ctx_all[:, T0_CTX_DIM:]  # [ch, 16]
    w_reinf_ord = w_ctx_reinf @ t2.reinf_proj.weight.detach().float()  # [ch, 48]
    if t2.ctx_to_inp.bias is not None:
        shift = shift + t2.ctx_to_inp.bias.detach().float() * scale
    if t2.reinf_proj.bias is not None:
        shift = shift + (w_ctx_reinf @ t2.reinf_proj.bias.detach().float())

    out = {
        "scale": scale,
        "bn_bias": shift,
        "w_h": w_h,
        "w_base": w_base,
        "w_final": w_final,
        "w_scal": w_scal,
        "w_reinf_stat": w_reinf_stat,
        "flags_48_lut": flags_48_lut,
        "w_t0_ctx": w_t0_ctx,
        "w_reinf_ord": w_reinf_ord,
    }
    if getattr(t2, "spells_enabled", False):
        out["w_rdur"] = t2.rdur_to_inp.weight.detach().float()[:, :, 0, 0] * scale[:, None]  # [ch, DUR_FEAT_DIM]
        out["w_ndur"] = t2.ndur_to_inp.weight.detach().float()[:, :, 0, 0] * scale[:, None]  # [ch, DUR_FEAT_DIM]
        out["w_spell_ctx"] = t2.spell_to_inp.weight.detach().float() * scale[:, None]  # [ch, SPELL_CTX_DIM]
    return out


def pack_arb_sparse_kids(kid, move_flat_idx=None, move_valid=None, lv_slots=LV_SLOTS_ARB):
    """Pack dense `kid` indices (`row * CELLS * lv_slots + cell * lv_slots + slot`) into the 6 sparse
    `Tier2ExportArbFolded` kid tensors `(k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask)`.
    Accepts either a `torch.Tensor` or `np.ndarray` and returns the same type."""
    ls = int(lv_slots)
    is_np = isinstance(kid, np.ndarray)
    k_t = torch.from_numpy(kid) if is_np else kid
    dev = k_t.device
    if move_flat_idx is None or move_valid is None:
        move_flat_idx, move_valid = build_move_dest(N)
    mv_flat = move_flat_idx.to(device=dev)
    mv_valid = move_valid.to(device=dev)

    k_long = k_t.long()
    row = torch.div(k_long, CELLS * ls, rounding_mode="floor")
    rem = k_long % (CELLS * ls)
    cell = torch.div(rem, ls, rounding_mode="floor")
    slot = rem % ls

    k_slot = slot.to(torch.int32)
    k_src = (row * CELLS + cell).to(torch.int32)

    is_move = (slot >= LV_MOVE_OFF) & (slot < LV_MOVE_OFF + 37)
    is_exile = slot == LV_EXILE_SLOT_ARB
    mv_dir = torch.where(is_move, slot - LV_MOVE_OFF, torch.zeros_like(slot))
    flat_pair = mv_flat[cell * 37 + mv_dir]
    dst_cell = flat_pair % CELLS
    valid_mv = mv_valid[cell, mv_dir]
    mv_active = (is_move | is_exile) & (valid_mv > 0.0)
    k_dst = torch.where(mv_active, (row * CELLS + dst_cell).to(torch.int32), k_src)
    k_mv_scale = torch.where(mv_active, torch.full_like(valid_mv, 0.25), torch.zeros_like(valid_mv)).to(torch.float32)

    is_sp = (slot >= LV_SPAWN_SLOT0_ARB) & (slot < LV_EXILE_SLOT_ARB)
    sp_slot = torch.where(is_sp, slot - LV_SPAWN_SLOT0_ARB, torch.zeros_like(slot))
    k_sp_idx = (row * MAX_ROSTER_SLOTS + sp_slot).to(torch.int32)
    k_sp_mask = is_sp.to(torch.float32)

    out = (k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask)
    if is_np:
        return tuple(t.cpu().numpy() for t in out)
    return out


class T0ExportFolded(nn.Module):
    """Folded `t0.onnx` export wrapper for `arb24` `V3b` (CPU EP at inference).

    Inputs: `roster_static: f32[B, 24, d_unit + 2]`, plus `rnecro: f32[B, 2, d_unit]` when `per_side_necro=True`.
    Outputs:
      1. `t0_ctx: f32[B, 32]`
      2. `t0_slot: f32[B, 24, 32]`
      3. `r_final48: f16[B, 27, ch]`  (slot 1 folded from `rnecro[:, 0, :] @ w_final_t` when `per_side_necro`)
      4. `r_reinf48: f16[B, 48, ch]`
      5. `r_tbl16: f16[B, 24, 16]`
      6. `r_slot_fc: f16[B, 24, 32]`
      7. `r_stat_b: f16[B, 24, 2]`
    """

    def __init__(self, t0_net, t2, folded=None, fp16_out=True, per_side_necro=None):
        super().__init__()
        self.t0_net = t0_net
        self.ch = int(t2.ch)
        self.d_unit = int(t0_net.d_unit)
        assert self.d_unit == int(t2.d_unit), (self.d_unit, t2.d_unit)
        self.d_unit_pad = d_unit_pad_for(self.d_unit)
        assert self.d_unit <= self.d_unit_pad, (self.d_unit, self.d_unit_pad)
        self.per_side_necro = bool(t2.per_side_necro) if per_side_necro is None else bool(per_side_necro)
        assert self.per_side_necro == bool(t2.per_side_necro), (self.per_side_necro, t2.per_side_necro)
        self.fp16_out = bool(fp16_out)
        f = fold_t2_arb_weights(t2) if folded is None else folded
        dev = f["w_final"].device
        self.register_buffer("necro_vec", t2.necro_vec.detach().float().to(dev).clone(), persistent=False)
        self.register_buffer("zombie_vec", t2.zombie_vec.detach().float().to(dev).clone(), persistent=False)
        self.register_buffer("w_final_t", f["w_final"].T.clone(), persistent=False)  # [d_unit, ch]
        self.register_buffer("w_reinf_my_t", f["w_reinf_stat"][:, : self.d_unit].T.clone(), persistent=False)  # [d_unit, ch]
        self.register_buffer("w_reinf_opp_t", f["w_reinf_stat"][:, self.d_unit :].T.clone(), persistent=False)  # [d_unit, ch]
        self.register_buffer("w_reinf_ord_t", f["w_reinf_ord"].T.unsqueeze(0).clone(), persistent=False)  # [1, 48, ch]
        fc = t2.spawn_gather.slot_fc
        self.register_buffer("slot_fc_w", fc.weight.detach().float().to(dev)[:, :T0_SLOT_DIM].clone(), persistent=False)
        self.register_buffer("slot_fc_b", fc.bias.detach().float().to(dev).clone(), persistent=False)
        sb = t2.spawn_gather.stat_b
        self.register_buffer("stat_b_w", sb.weight.detach().float().to(dev).clone(), persistent=False)
        self.register_buffer(
            "stat_b_b",
            sb.bias.detach().float().to(dev).clone() if sb.bias is not None else torch.zeros(2, dtype=torch.float32, device=dev),
            persistent=False,
        )

    def forward(self, roster_static, rnecro=None):
        rs = roster_static.float()
        t0_ctx, t0_slot = self.t0_net(rs)
        t0_ctx = t0_ctx.float()
        t0_slot = t0_slot.float()
        tbl = rs[:, :, : self.d_unit]  # [B, 24, d_unit]

        necro_me = rnecro.float()[:, 0:1, :] if (self.per_side_necro and rnecro is not None) else None
        u26, z1 = _arb_build_u26(tbl, self.necro_vec, self.zombie_vec, necro_override=necro_me)
        final_lut = torch.cat([z1, u26], dim=1)  # [B, 27, d_unit]
        r_final48 = torch.matmul(final_lut, self.w_final_t)  # [B, 27, ch]

        m_my = torch.matmul(tbl, self.w_reinf_my_t)  # [B, 24, ch]
        m_opp = torch.matmul(tbl, self.w_reinf_opp_t)  # [B, 24, ch]
        m_stat = torch.stack([m_my, m_opp], dim=2).reshape(-1, MAX_ROSTER_SLOTS * 2, self.ch)
        r_reinf48 = m_stat + self.w_reinf_ord_t  # [B, 48, ch]

        pad_w = self.d_unit_pad - self.d_unit
        if pad_w > 0:
            pad_z = tbl[:, :, :pad_w] * 0.0  # [B, 24, d_unit_pad - d_unit]
            r_tbl16 = torch.cat([tbl, pad_z], dim=2)  # [B, 24, d_unit_pad]
        else:
            r_tbl16 = tbl

        r_slot_fc = F.linear(t0_slot, self.slot_fc_w, self.slot_fc_b)  # [B, 24, 32]
        r_stat_b = F.linear(tbl, self.stat_b_w, self.stat_b_b)  # [B, 24, 2]

        if self.fp16_out:
            return (
                t0_ctx,
                t0_slot,
                r_final48.half(),
                r_reinf48.half(),
                r_tbl16.half(),
                r_slot_fc.half(),
                r_stat_b.half(),
            )
        return t0_ctx, t0_slot, r_final48, r_reinf48, r_tbl16, r_slot_fc, r_stat_b


class FusedResBlockExport(nn.Module):
    """Export-only lossless replacement for `ResBlock` using 4D `avg_pool2d` + `max_pool2d`
    and a single fused `Conv2d(2C -> 2C or C, 1x1)` (Lever C).

    Algebraically identical to `ResBlock`:
      - `gp + se`: `gate = 1.0 + tanh(s); y = y * gate + g * gate` (exact FMA form)
      - `gp` only: `y = y + g`
      - `se` only: `y = y * (1.0 + tanh(s))`
    Never mutates `orig` (deep-copies submodules and clones fused weights).
    """

    def __init__(self, orig: ResBlock, board_n: int = N):
        super().__init__()
        self.board_n = int(board_n)
        self.pre = bool(orig.pre)
        self.c1 = copy.deepcopy(orig.c1)
        self.c2 = copy.deepcopy(orig.c2)
        if self.pre:
            self.n1 = copy.deepcopy(orig.n1)
            self.n2 = copy.deepcopy(orig.n2)
        else:
            self.b1 = copy.deepcopy(orig.b1)
            self.b2 = copy.deepcopy(orig.b2)

        self.ch = int(orig.c1.out_channels)
        self.has_gp = orig.gp is not None
        self.has_se = orig.se is not None
        dev = orig.c1.weight.device
        dtype = orig.c1.weight.dtype
        if self.has_gp and self.has_se:
            self.gp_se_conv = nn.Conv2d(2 * self.ch, 2 * self.ch, kernel_size=1, bias=True, device=dev, dtype=dtype)
            with torch.no_grad():
                w = torch.cat([orig.gp.weight.detach(), orig.se.weight.detach()], dim=0)
                b = torch.cat([orig.gp.bias.detach(), orig.se.bias.detach()], dim=0)
                self.gp_se_conv.weight.copy_(w[:, :, None, None])
                self.gp_se_conv.bias.copy_(b)
        elif self.has_gp:
            self.gp_se_conv = nn.Conv2d(2 * self.ch, self.ch, kernel_size=1, bias=True, device=dev, dtype=dtype)
            with torch.no_grad():
                self.gp_se_conv.weight.copy_(orig.gp.weight.detach()[:, :, None, None])
                self.gp_se_conv.bias.copy_(orig.gp.bias.detach())
        elif self.has_se:
            self.gp_se_conv = nn.Conv2d(2 * self.ch, self.ch, kernel_size=1, bias=True, device=dev, dtype=dtype)
            with torch.no_grad():
                self.gp_se_conv.weight.copy_(orig.se.weight.detach()[:, :, None, None])
                self.gp_se_conv.bias.copy_(orig.se.bias.detach())
        else:
            self.gp_se_conv = None

    def _apply_pool(self, y):
        if self.gp_se_conv is None:
            return y
        k = (self.board_n, self.board_n)
        pool = torch.cat([F.avg_pool2d(y, k), F.max_pool2d(y, k)], dim=1)
        gs = self.gp_se_conv(pool)
        if self.has_gp and self.has_se:
            g, s = torch.split(gs, self.ch, dim=1)
            gate = 1.0 + torch.tanh(s)
            return y * gate + g * gate
        if self.has_gp:
            return y + gs
        return y * (1.0 + torch.tanh(gs))

    def forward(self, x):
        if self.pre:
            y = self._apply_pool(F.relu(self.n2(self.c1(F.relu(self.n1(x))))))
            return x + self.c2(y)
        y = self._apply_pool(F.relu(self.b1(self.c1(x))))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


def fuse_resblocks_for_export(module, board_n=N):
    """Return an export-only deep copy of `module` with every `ResBlock` that has `gp` or `se`
    replaced by `FusedResBlockExport` (Lever C). NEVER mutates `module` in-place!"""
    if isinstance(module, ResBlock):
        if module.gp is not None or module.se is not None:
            return FusedResBlockExport(module, board_n=board_n)
        return copy.deepcopy(module)

    cloned = copy.deepcopy(module)

    def _replace(mod):
        for name, child in list(mod.named_children()):
            if isinstance(child, ResBlock) and (child.gp is not None or child.se is not None):
                fused = FusedResBlockExport(child, board_n=board_n)
                if isinstance(mod, nn.ModuleList):
                    mod[int(name)] = fused
                else:
                    setattr(mod, name, fused)
            else:
                _replace(child)

    _replace(cloned)
    return cloned


def ut0_pack_dim(ch, d_unit=None):
    """Total `f16` elements per `HsCache` slot in coalesced `ut0_pack: f16[U, D]`
    (`75 * ch + 1200` for legacy `d_unit <= 16`, `75 * ch + 1392` for Full-46 `d_unit > 16`)."""
    d_pad = D_UNIT_PAD if d_unit is None else d_unit_pad_for(d_unit)
    return (27 + MAX_ROSTER_SLOTS * 2) * int(ch) + MAX_ROSTER_SLOTS * (d_pad + T0_SLOT_DIM + 2)


def pack_ut0_tensors(r_final48, r_reinf48, r_tbl16, r_slot_fc, r_stat_b):
    """Pack the 5 folded `T0ExportFolded` per-slot tables into a single contiguous `[U, ut0_pack_dim(ch)]` tensor/array."""
    is_np = isinstance(r_final48, np.ndarray)
    if is_np:
        u = r_final48.shape[0]
        return np.ascontiguousarray(
            np.concatenate(
                [
                    r_final48.reshape(u, -1),
                    r_reinf48.reshape(u, -1),
                    r_tbl16.reshape(u, -1),
                    r_slot_fc.reshape(u, -1),
                    r_stat_b.reshape(u, -1),
                ],
                axis=1,
            )
        )
    u = r_final48.shape[0]
    return torch.cat(
        [
            r_final48.reshape(u, -1),
            r_reinf48.reshape(u, -1),
            r_tbl16.reshape(u, -1),
            r_slot_fc.reshape(u, -1),
            r_stat_b.reshape(u, -1),
        ],
        dim=1,
    )


def pack_arb_compact_kids_v2(row, slot, src, dst):
    """Pack explicit board-wide `(row, slot, src, dst)` into 31-bit i32 `k_pack_v2`:
    `k_pack = (row << 21) | (slot << 14) | (src << 7) | dst`
    where `row < 1024`, `slot < 128`, `src <= CELLS` (`CELLS` = virtual global cell), `dst < CELLS`.
    Accepts either `torch.Tensor` or `np.ndarray` inputs and returns `int32` of the same type."""
    is_np = isinstance(row, np.ndarray) or isinstance(slot, np.ndarray) or isinstance(src, np.ndarray) or isinstance(dst, np.ndarray)
    to_t = lambda x: torch.as_tensor(x, dtype=torch.int64)
    r_t, sl_t, s_t, d_t = to_t(row), to_t(slot), to_t(src), to_t(dst)
    if r_t.numel() > 0:
        assert int(r_t.min()) >= 0 and int(r_t.max()) < 1024, (int(r_t.min()), int(r_t.max()))
        assert int(sl_t.min()) >= 0 and int(sl_t.max()) < 128, (int(sl_t.min()), int(sl_t.max()))
        assert int(s_t.min()) >= 0 and int(s_t.max()) <= CELLS, (int(s_t.min()), int(s_t.max()), CELLS)
        assert int(d_t.min()) >= 0 and int(d_t.max()) < CELLS, (int(d_t.min()), int(d_t.max()), CELLS)
    packed = ((r_t << 21) | (sl_t << 14) | (s_t << 7) | d_t).to(torch.int32)
    return packed.cpu().numpy() if is_np else packed


def _build_k_pack_v2_slot_luts(lv_slots, dev, mv_dim=16):
    """Build tiny 128-entry static slot LUTs for `k_pack_v2`:
      - `slot_lut_i32[128, 4]` = `[is_glob, sp_off, fixed_spell_id, use_src_spell_id]`
        * `is_glob = 1` for `GLOBAL_SPELL_SLOTS` (`75, 86, 93, 94, 95, 96, 97`), mapping `y_src -> g_y` (cell `CELLS`)
        * `sp_off = slot - 42` for `42 <= slot < 66`, else `0`
        * `fixed_spell_id = 27 + (slot - 76)` for `76..92`, `K104_EXTRA_SPELL_IDS[slot - 98]` for `98..103`, else `0`
        * `use_src_spell_id = 1` for card slots `95, 96, 97` (where Rust packs `src = spell_id` in `0..46`), else `0`
      - `slot_lut_f32[128, 6]` = `[mv_scale, sp_mask, dur_mask, disc_mask, pick_mask, alt_mask]`
        * `mv_scale = mv_dim ** -0.5` (`0.25`) for `3..=39` (`Moves`/`CombatSpells`), `66` (`EXILE`),
          and `104..=106` (`PostMoveRepo1`, `PostMoveRepo2`, `PostPortalSwap`); `0.0` otherwise (incl. `107=RaiseZombie`).
    """
    ls = int(lv_slots)
    assert 1 <= ls <= 128 and CELLS <= 128, (ls, CELLS)
    spells = (ls >= LV_SLOTS_SPELLS_K98)
    mv_sc = float(int(mv_dim) ** -0.5)
    lut_i = np.zeros((128, 4), dtype=np.int32)
    lut_f = np.zeros((128, 6), dtype=np.float32)
    global_set = set(GLOBAL_SPELL_SLOTS) if spells else set()
    for slot in range(ls):
        is_mv = (
            (LV_MOVE_OFF <= slot < LV_MOVE_OFF + 37)
            or (slot == LV_EXILE_SLOT_ARB)
            or (LV_POST_MOVE_REPO1_SLOT <= slot <= LV_POST_PORTAL_SWAP_SLOT)
        )
        is_sp = LV_SPAWN_SLOT0_ARB <= slot < LV_EXILE_SLOT_ARB
        is_glob = slot in global_set
        is_dur = spells and (LV_END_DUR_CAT4A_BASE <= slot < LV_SETTLE_USE_MANA_WELL_SLOT)
        is_cs_dur = spells and (LV_TERRAIN_NORMALIZE_SLOT <= slot < LV_SLOTS_SPELLS_K104)
        is_disc = spells and (slot == LV_SETTLE_DISCARD_SPELL_SLOT)
        is_pick = spells and (slot == LV_SETTLE_PICK_OFFER_SLOT)
        is_alt = spells and (slot == LV_SETTLE_ALT_CARD_SLOT)
        lut_i[slot, 0] = 1 if is_glob else 0
        lut_i[slot, 1] = (slot - LV_SPAWN_SLOT0_ARB) if is_sp else 0
        if is_dur:
            lut_i[slot, 2] = 27 + (slot - LV_END_DUR_CAT4A_BASE)
            lut_f[slot, 2] = 1.0
        elif is_cs_dur:
            lut_i[slot, 2] = K104_EXTRA_SPELL_IDS[slot - LV_TERRAIN_NORMALIZE_SLOT]
            lut_f[slot, 2] = 1.0
        elif is_disc or is_pick or is_alt:
            lut_i[slot, 3] = 1
            if is_disc:
                lut_f[slot, 3] = 1.0
            elif is_pick:
                lut_f[slot, 4] = 1.0
            else:
                lut_f[slot, 5] = 1.0
        lut_f[slot, 0] = mv_sc if is_mv else 0.0
        lut_f[slot, 1] = 1.0 if is_sp else 0.0
    return (
        torch.from_numpy(lut_i).to(device=dev),
        torch.from_numpy(lut_f).to(device=dev),
    )


def pack_arb_compact_kids(kid, lv_slots=LV_SLOTS_ARB):
    """Pack dense `kid` indices (`row * CELLS * lv_slots + cell * lv_slots + slot`) into single `i32`
    `k_pack = (row << 14) | (slot << 7) | cell` (7-bit `cell < 128`, 7-bit `slot < 128`, supporting `k67` and `k73`).
    Accepts either a `torch.Tensor` or `np.ndarray` and returns the same type (`int32`)."""
    ls = int(lv_slots)
    assert ls <= 128 and CELLS <= 128, (ls, CELLS)
    is_np = isinstance(kid, np.ndarray)
    k_t = torch.from_numpy(kid) if is_np else kid
    k_long = k_t.long()
    row = torch.div(k_long, CELLS * ls, rounding_mode="floor")
    rem = k_long % (CELLS * ls)
    cell = torch.div(rem, ls, rounding_mode="floor")
    slot = rem % ls
    packed = ((row << 14) | (slot << 7) | cell).to(torch.int32)
    return packed.cpu().numpy() if is_np else packed


def _build_k_pack_luts(lv_slots, dev):
    """Build static L2-resident unpack LUTs indexed by `sc_idx = (slot << 7) | cell` (`0 .. lv_slots * 128`):
      - Non-spell (`k67`/`k73`):
        - `k_lut_i32[lv_slots * 128, 4]` = `[slot, cell, dst_cell, sp_off]`
        - `k_lut_f32[lv_slots * 128, 2]` = `[mv_scale (0.25 or 0.0), sp_mask (1.0 or 0.0)]`
      - Spell-era (`k98`):
        - `k_lut_i32[98 * 128, 5]` = `[slot, y_idx, dst_cell, sp_off, spell_id]`
          where `y_idx = CELLS` (virtual global-pool `g_y`) for global slots `(75, 86, 93, 94, 95, 96, 97)`
          and `cell` otherwise; `spell_id = 27 + (slot - 76)` for `76..93` and `cell` for `95..98` (`cell < 46`).
        - `k_lut_f32[98 * 128, 6]` = `[mv_scale, sp_mask, dur_mask, disc_mask, pick_mask, alt_mask]`
    Out-of-range cell entries (`cell >= CELLS`) stay zero so even unreferenced entries are valid."""
    ls = int(lv_slots)
    assert 1 <= ls <= 128 and CELLS <= 128, (ls, CELLS)
    spells = (ls >= LV_SLOTS_SPELLS_K98)
    mv_flat, mv_valid = build_move_dest(N)
    mv_flat_np = mv_flat.cpu().numpy()
    mv_valid_np = mv_valid.cpu().numpy()
    n_ent = ls * 128
    lut_i = np.zeros((n_ent, 5 if spells else 4), dtype=np.int32)
    lut_f = np.zeros((n_ent, 6 if spells else 2), dtype=np.float32)
    global_set = set(GLOBAL_SPELL_SLOTS) if spells else set()
    for slot in range(ls):
        is_mv = LV_MOVE_OFF <= slot < LV_MOVE_OFF + 37
        is_ex = slot == LV_EXILE_SLOT_ARB
        is_sp = LV_SPAWN_SLOT0_ARB <= slot < LV_EXILE_SLOT_ARB
        is_glob = slot in global_set
        is_dur = spells and (LV_END_DUR_CAT4A_BASE <= slot < LV_SETTLE_USE_MANA_WELL_SLOT)
        is_cs_dur = spells and (LV_TERRAIN_NORMALIZE_SLOT <= slot < LV_SLOTS_SPELLS_K104)
        is_disc = spells and (slot == LV_SETTLE_DISCARD_SPELL_SLOT)
        is_pick = spells and (slot == LV_SETTLE_PICK_OFFER_SLOT)
        is_alt = spells and (slot == LV_SETTLE_ALT_CARD_SLOT)
        sp_off = (slot - LV_SPAWN_SLOT0_ARB) if is_sp else 0
        mv_dir = (slot - LV_MOVE_OFF) if is_mv else 0
        base = slot << 7
        for cell in range(CELLS):
            idx = base | cell
            dst = cell
            mv_sc = 0.0
            if is_mv or is_ex:
                if mv_valid_np[cell, mv_dir] > 0.0:
                    dst = int(mv_flat_np[cell * 37 + mv_dir] % CELLS)
                    mv_sc = 0.25
            lut_i[idx, 0] = slot
            lut_i[idx, 1] = CELLS if is_glob else cell
            lut_i[idx, 2] = dst
            lut_i[idx, 3] = sp_off
            lut_f[idx, 0] = mv_sc
            lut_f[idx, 1] = 1.0 if is_sp else 0.0
            if spells:
                if is_dur:
                    lut_i[idx, 4] = 27 + (slot - LV_END_DUR_CAT4A_BASE)
                    lut_f[idx, 2] = 1.0
                elif is_cs_dur:
                    lut_i[idx, 4] = K104_EXTRA_SPELL_IDS[slot - LV_TERRAIN_NORMALIZE_SLOT]
                    lut_f[idx, 2] = 1.0
                elif (is_disc or is_pick or is_alt) and cell < NUM_SPELLS:
                    lut_i[idx, 4] = cell
                    if is_disc:
                        lut_f[idx, 3] = 1.0
                    elif is_pick:
                        lut_f[idx, 4] = 1.0
                    else:
                        lut_f[idx, 5] = 1.0
    return (
        torch.from_numpy(lut_i).to(device=dev),
        torch.from_numpy(lut_f).to(device=dev),
    )


def _slice_linear_col(lin, col):
    """Return a new `nn.Linear(in_features, 1)` cloned from output row `col` of `lin` (never mutates `lin`)."""
    c = int(col)
    has_bias = lin.bias is not None
    out = nn.Linear(lin.in_features, 1, bias=has_bias, device=lin.weight.device, dtype=lin.weight.dtype)
    with torch.no_grad():
        out.weight.copy_(lin.weight.detach()[c : c + 1])
        if has_bias:
            out.bias.copy_(lin.bias.detach()[c : c + 1])
    return out


def _slice_vhead_col(vfc, vhead_res, col):
    """Deep-copy `vfc` and optional `vhead_res`, slicing their final `Linear(64 -> 3)` to `Linear(64 -> 1)` at `col`."""
    vfc_1 = copy.deepcopy(vfc)
    vfc_1[-1] = _slice_linear_col(vfc[-1], col)
    if vhead_res is None:
        return vfc_1, None
    vres_1 = copy.deepcopy(vhead_res)
    vres_1.mlp[-1] = _slice_linear_col(vhead_res.mlp[-1], col)
    return vfc_1, vres_1


def fold_posnet_arb_stem(net):
    """Exact 9-region border-exact fold of `PosNetArb.stem[0]` + `stem[1]` + `rreinf_proj`.

    Splits `Conv2d(in_ch -> ch, 3x3, pad=1)` + `norm2d` into:
      - `stem_base_w`: `[ch, board_planes, 3, 3]` (convolved on spatially varying `base_p`)
      - `stem_dyn_w`: `[ch * 9, pos_scalars + 2*d_unit + T0_CTX_DIM + 48]` (linear on spatially-constant dynamic channels)
      - `stem_const_map`: `[1, ch, N, N]` (pre-convolved `ones` plane + optional `hex_geom` + bias/norm shift)
      - `region_idx`: `i64[CELLS]` mapping each cell `(r, c)` to its exact `0..8` border/interior region.
    Parameterized by `net.n_scalars`, `net.d_unit`, `net.hex_planes`, and board size `N`."""
    conv = net.stem[0]
    norm = net.stem[1]
    w = conv.weight.detach().float()  # [ch, in_ch, 3, 3]
    dev = w.device
    ch = int(net.ch)
    if isinstance(norm, nn.BatchNorm2d):
        scale = norm.weight.detach().float() / torch.sqrt(norm.running_var.detach().float() + norm.eps)
        shift = norm.bias.detach().float() - norm.running_mean.detach().float() * scale
    elif hasattr(norm, "gamma") and hasattr(norm, "beta"):
        s_const = norm.scale.detach().float() if hasattr(norm, "scale") else 1.0
        scale = (norm.gamma.detach().float() * s_const).reshape(-1)
        shift = norm.beta.detach().float().reshape(-1)
    else:
        raise TypeError(f"unsupported PosNetArb.stem[1] norm type for folding: {type(norm)}")
    if conv.bias is not None:
        shift = shift + conv.bias.detach().float() * scale

    w_eff = w * scale[:, None, None, None]  # [ch, in_ch, 3, 3]
    bp = int(net.board_planes)
    ps = int(net.pos_scalars)
    d = int(net.d_unit)
    sc_start = bp
    sc_end = sc_start + ps
    rs_start = sc_end
    rs_end = rs_start + 2 * d
    ones_idx = rs_end
    off = ones_idx + 1
    if net.hex_planes:
        hex_start = off
        hex_end = off + HEX_PLANES_COUNT
        off = hex_end
    ctx_start = off
    t0_end = ctx_start + T0_CTX_DIM
    ro_end = t0_end + ARB_REINF_ORD_DIM

    stem_base_w = w_eff[:, :bp].clone()

    # Exact pre-convolved constant spatial map: ones + optional hex_geom + shift
    ones_p = torch.ones(1, 1, N, N, dtype=torch.float32, device=dev)
    const_map = F.conv2d(ones_p, w_eff[:, ones_idx : ones_idx + 1], padding=1)
    if net.hex_planes:
        const_map = const_map + F.conv2d(
            net.hex_geom.detach().float().to(dev), w_eff[:, hex_start:hex_end], padding=1
        )
    const_map = const_map + shift.reshape(1, ch, 1, 1)

    rreinf_w = net.rreinf_proj.weight.detach().float().to(dev)  # [16, 48]
    rreinf_b = net.rreinf_proj.bias.detach().float().to(dev) if net.rreinf_proj.bias is not None else None

    band_slices = (slice(1, 3), slice(0, 3), slice(0, 2))
    region_idx = np.zeros(CELLS, dtype=np.int64)
    for r in range(N):
        rb = 0 if r == 0 else (2 if r == N - 1 else 1)
        for c in range(N):
            cb = 0 if c == 0 else (2 if c == N - 1 else 1)
            region_idx[r * N + c] = rb * 3 + cb

    w_regs = []
    for rb in range(3):
        dr_s = band_slices[rb]
        for cb in range(3):
            dc_s = band_slices[cb]
            w_sc = w_eff[:, sc_start:sc_end, dr_s, dc_s].sum(dim=(2, 3))
            w_rs = w_eff[:, rs_start:rs_end, dr_s, dc_s].sum(dim=(2, 3))
            w_t0 = w_eff[:, ctx_start:t0_end, dr_s, dc_s].sum(dim=(2, 3))
            w_ro = w_eff[:, t0_end:ro_end, dr_s, dc_s].sum(dim=(2, 3))
            w_rr = w_ro @ rreinf_w
            if rreinf_b is not None:
                reg = rb * 3 + cb
                rb_add = (w_ro @ rreinf_b).reshape(1, ch, 1, 1)
                mask = torch.from_numpy((region_idx.reshape(N, N) == reg).astype(np.float32)).to(dev).reshape(1, 1, N, N)
                const_map = const_map + rb_add * mask
            w_regs.append(torch.cat([w_sc, w_rs, w_t0, w_rr], dim=1))

    # [ch, 9, dyn_dim] -> [ch * 9, dyn_dim] so Gather(axis=2, region_idx) lands directly in NCHW!
    stem_dyn_w = torch.stack(w_regs, dim=1).reshape(ch * 9, -1).contiguous()
    return {
        "stem_base_w": stem_base_w.contiguous(),
        "stem_dyn_w": stem_dyn_w,
        "stem_const_map": const_map.contiguous(),
        "region_idx": torch.from_numpy(region_idx).to(dev),
    }


class Tier1ExportArbFolded(nn.Module):
    """Folded `tier1.onnx` export wrapper for `arb24` (GPU TRT EP).

    Applies export-only lossless optimizations without touching `PosNetArb` training forward:
      - Direct `Gather` on `cell_lut` via static `row_iota` slice (removes `EYE53 + bmm`, zero `Range` op)
      - Exact 9-region border-exact `stem.0` + `norm` + `rreinf_proj` fold (parameterized by `n_scalars`)
      - Sliced `vfc[-1]` / `vhead_res` `-> 1` output column when `use_t2_value=True`

    Inputs:
      `rboard: i32[B, CELLS]`, `rterr: i32[B, CELLS]`, `rscal: f32[B, n_scalars]`,
      `rreinf: f32[B, 24, 2]`, `rtbl: f32[B, 24, d_unit]`, `rt0_ctx: f32[B, 32]`,
      plus `rnecro: f32[B, 2, d_unit]` when `per_side_necro=True` (`n_scalars=22`).
    Outputs (SAME NAMES):
      `v1: f32[B]` (sigmoid), `h: f16[B, ch, N, N]` (pre-ReLU folded `yh_base`).
    """

    def __init__(self, trunk, t2=None, use_t2_value=True, pos_value=True, folded=None, fp16_out=True, fuse_gpool_se=True):
        super().__init__()
        self.trunk = fuse_resblocks_for_export(trunk) if fuse_gpool_se else trunk
        self.pos_value = bool(pos_value)
        self.fp16_out = bool(fp16_out)
        self.n_scalars = int(trunk.net.n_scalars)
        self.per_side_necro = bool(trunk.net.per_side_necro)
        self.spells_enabled = bool(getattr(trunk.net, "spells_enabled", False))
        self.world_rspell_channels = int(
            getattr(t2, "world_rspell_channels", getattr(trunk.net, "world_rspell_channels", SPELL_CHANNELS))
        )
        self.dur_feat_dim = int(getattr(trunk.net, "dur_feat_dim", DUR_FEAT_DIM))
        self.d_unit = int(trunk.net.d_unit)
        self.trunk_ch = int(trunk.net.ch)
        if t2 is not None:
            assert int(t2.n_scalars) == self.n_scalars and bool(t2.per_side_necro) == self.per_side_necro, (
                self.n_scalars, self.per_side_necro, t2.n_scalars, t2.per_side_necro
            )
            assert bool(getattr(t2, "spells_enabled", False)) == self.spells_enabled
            if self.spells_enabled:
                assert int(getattr(t2, "dur_feat_dim", DUR_FEAT_DIM)) == self.dur_feat_dim, (
                    self.dur_feat_dim, getattr(t2, "dur_feat_dim", DUR_FEAT_DIM)
                )
        self.has_folded = t2 is not None or folded is not None
        self.use_t2_value = bool(use_t2_value) and (t2 is not None)
        if self.world_rspell_channels == SPELL_WORLD_CHANNELS:
            assert self.use_t2_value, (
                "Tier1ExportArbFolded(world_rspell_channels=5) requires use_t2_value=True "
                "(trunk is strictly 4-ch mover-observable; 5-ch opp_hand is consumed only by t2.world_spell_enc for v1)"
            )
        sf = fold_posnet_arb_stem(trunk.net)
        dev = sf["stem_base_w"].device
        bp = int(sf["stem_base_w"].shape[1])
        self.stem_base = nn.Conv2d(bp, self.trunk_ch, 3, padding=1, bias=False).to(dev)
        with torch.no_grad():
            self.stem_base.weight.copy_(sf["stem_base_w"])
        self.register_buffer("stem_dyn_w", sf["stem_dyn_w"], persistent=False)
        self.register_buffer("stem_const_map", sf["stem_const_map"], persistent=False)
        self.register_buffer("region_idx", sf["region_idx"], persistent=False)
        self.register_buffer("row_iota", torch.arange(4096, dtype=torch.int64, device=dev), persistent=False)
        self.register_buffer("terr_lut", trunk.net.terr_lut.detach().float().to(dev).clone(), persistent=False)
        self.register_buffer("necro_vec", trunk.net.necro_vec.detach().float().to(dev).clone(), persistent=False)
        self.register_buffer("zombie_vec", trunk.net.zombie_vec.detach().float().to(dev).clone(), persistent=False)
        if self.spells_enabled:
            self.register_buffer("dur_flags_lut", _make_dur_flags_lut().to(dev), persistent=False)
            self.register_buffer("dur_num_scale", torch.tensor(DUR_NUM_SCALE, dtype=torch.float32, device=dev).view(1, 1, 3), persistent=False)
            if self.dur_feat_dim == DUR_FEAT_DIM_FULL:
                self.register_buffer("dur_b0_lut", _make_dur_b0_lut().to(dev), persistent=False)
                self.register_buffer("dur_b2_lut", _make_dur_b2_lut().to(dev), persistent=False)
            else:
                self.dur_b0_lut = None
                self.dur_b2_lut = None
        else:
            self.dur_b0_lut = None
            self.dur_b2_lut = None
        if self.has_folded:
            f = fold_t2_arb_weights(t2) if folded is None else folded
            self.ch = int(f["w_h"].shape[0])
            self.register_buffer("w_h", f["w_h"][:, :, None, None].clone(), persistent=False)
            self.register_buffer("w_base", f["w_base"][:, :, None, None].clone(), persistent=False)
            self.register_buffer("w_t0_ctx", f["w_t0_ctx"].clone(), persistent=False)
            self.register_buffer("bn_bias", f["bn_bias"].clone(), persistent=False)
            if self.spells_enabled:
                self.register_buffer("w_rdur_t", f["w_rdur"].T.clone(), persistent=False)  # [DUR_FEAT_DIM, ch]
                if self.use_t2_value:
                    self.t2_spell_enc = copy.deepcopy(t2.root_spell_encoder()).to(dev)
                    self.register_buffer("w_spell_ctx", f["w_spell_ctx"].clone(), persistent=False)
                else:
                    self.t2_spell_enc = None
            if self.use_t2_value:
                self.blocks = fuse_resblocks_for_export(t2.blocks) if fuse_gpool_se else t2.blocks
                self.vconv = copy.deepcopy(t2.vconv)
                col = 1 if self.pos_value else 0
                self.vfc, self.vhead_res = _slice_vhead_col(t2.vfc, t2.vhead_res, col)
                root_mask = t2.root_scal_mask.detach().float().to(f["w_scal"].device)  # [1, n_scalars]
                self.register_buffer("w_scal_root", (f["w_scal"] * root_mask).clone(), persistent=False)
                self.register_buffer("w_reinf_stat", f["w_reinf_stat"].clone(), persistent=False)
                self.register_buffer("w_reinf_ord", f["w_reinf_ord"].clone(), persistent=False)
        else:
            self.ch = int(trunk.net.stem[0].out_channels)

    def _expand_base_direct(self, rboard, rterr, rtbl_d, rn):
        d = self.d_unit
        if rn is None:
            u26_my, z1 = _arb_build_u26(rtbl_d, self.necro_vec, self.zombie_vec)
            u26_opp = u26_my
        else:
            rn_d = rn.to(dtype=rtbl_d.dtype)
            u26_my, z1 = _arb_build_u26(rtbl_d, self.necro_vec, self.zombie_vec, necro_override=rn_d[:, 0:1, :])
            u26_opp, _ = _arb_build_u26(rtbl_d, self.necro_vec, self.zombie_vec, necro_override=rn_d[:, 1:2, :])
        z26 = u26_my * 0.0
        z1_26 = torch.cat([z1, z1], dim=2)
        cell_lut = torch.cat([z1_26, torch.cat([u26_my, z26], dim=2), torch.cat([z26, u26_opp], dim=2)], dim=1)
        b_idx = self.row_iota[: rboard.shape[0]]
        flat_idx = (b_idx.unsqueeze(1) * 53 + rboard.long()).reshape(-1)
        board_stats = cell_lut.reshape(-1, 2 * d).index_select(0, flat_idx).reshape(-1, CELLS, 2 * d).transpose(1, 2).reshape(-1, 2 * d, N, N)
        terr = self.terr_lut.to(dtype=rtbl_d.dtype).index_select(0, rterr.reshape(-1).long()).reshape(-1, CELLS, 2).transpose(1, 2).reshape(-1, 2, N, N)
        return torch.cat([board_stats, terr], dim=1)

    def _forward_trunk_folded(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rn, rspell_f=None, rdur_cells=None):
        dtype = rscal.dtype
        rtbl_d = rtbl.to(dtype=dtype)
        rreinf_d = rreinf.to(dtype=dtype)
        rt0_d = rt0_ctx.to(dtype=dtype)
        base_p = self._expand_base_direct(rboard, rterr, rtbl_d, rn)
        reinf_stat = _arb_reinf_stat(rreinf_d, rtbl_d, d_unit=self.d_unit)
        sc_pos = torch.cat([rscal[:, :9], rscal[:, 12 : self.n_scalars]], dim=1)
        dyn_vec = torch.cat([sc_pos, reinf_stat, rt0_d, rreinf_d.reshape(-1, MAX_ROSTER_SLOTS * 2)], dim=1)
        y_dyn = (
            F.linear(dyn_vec, self.stem_dyn_w)
            .reshape(-1, self.trunk_ch, 9)
            .index_select(2, self.region_idx)
            .reshape(-1, self.trunk_ch, N, N)
        )
        h = F.relu(self.stem_base(base_p) + y_dyn + self.stem_const_map)
        gb = self.trunk.net.t0_film(rt0_d)
        g = gb[:, : self.trunk_ch].reshape(-1, self.trunk_ch, 1, 1)
        b = gb[:, self.trunk_ch :].reshape(-1, self.trunk_ch, 1, 1)
        if self.spells_enabled:
            if self.trunk.net.spell_enc is not None:
                # Trunk spell_enc is strictly 4-ch mover-observable: drop ch 1 (opp_hand) AFTER uint8->f32 Cast
                rspell_4f = (
                    torch.cat([rspell_f[:, :1, :], rspell_f[:, 2:, :]], dim=1)
                    if self.world_rspell_channels == SPELL_WORLD_CHANNELS
                    else rspell_f
                )
                sp_ctx, _ = self.trunk.net.spell_enc.forward_float(rspell_4f, dtype=dtype)
                sgb = self.trunk.net.spell_film(sp_ctx)
                g = g + sgb[:, : self.trunk_ch].reshape(-1, self.trunk_ch, 1, 1)
                b = b + sgb[:, self.trunk_ch :].reshape(-1, self.trunk_ch, 1, 1)
            rdur_p = rdur_cells.transpose(1, 2).reshape(-1, self.dur_feat_dim, N, N)
            h = h * (1.0 + torch.tanh(g)) + b + self.trunk.net.rdur_proj(rdur_p)
        else:
            h = h * (1.0 + torch.tanh(g)) + b
        h = self.trunk.net.blocks(h)
        if self.trunk.net.tf_blocks is not None:
            h = self.trunk.net.tf_blocks(h)
        return h, base_p, reinf_stat

    def forward(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro=None, rspell=None, rdur=None):
        rn = rnecro if self.per_side_necro else None
        # OP #1 on uint8 rspell: Cast UINT8 -> FLOAT32 before ANY Slice/Transpose (TRT-10 UINT8 rule)
        rspell_f = rspell.float() if (self.spells_enabled and rspell is not None) else None
        rdur_cells = (
            encode_dur_cells(
                rdur, self.dur_flags_lut, self.dur_num_scale, dtype=rscal.dtype,
                dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
            )
            if self.spells_enabled
            else None
        )
        h_trunk, base28, reinf_stat = self._forward_trunk_folded(
            rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rn, rspell_f=rspell_f, rdur_cells=rdur_cells
        )
        if not self.has_folded:
            v1 = self.trunk.net.head(h_trunk).reshape(-1)
            return torch.sigmoid(v1), (h_trunk.half() if self.fp16_out else h_trunk.float())

        yh = F.conv2d(h_trunk, self.w_h)
        yb = F.conv2d(base28, self.w_base)
        yt = (F.linear(rt0_ctx, self.w_t0_ctx) + self.bn_bias).reshape(-1, self.ch, 1, 1)
        yh_base = yh + yb + yt
        if self.spells_enabled:
            y_rdur = torch.matmul(rdur_cells, self.w_rdur_t).transpose(1, 2).reshape(-1, self.ch, N, N)
            yh_base = yh_base + y_rdur

        if self.use_t2_value:
            r_bias_v = (
                F.linear(rscal, self.w_scal_root)
                + F.linear(reinf_stat, self.w_reinf_stat)
                + F.linear(rreinf.reshape(-1, MAX_ROSTER_SLOTS * 2), self.w_reinf_ord)
            )
            if self.spells_enabled:
                t2_sp_ctx, _ = self.t2_spell_enc.forward_float(rspell_f, dtype=rscal.dtype)
                r_bias_v = r_bias_v + F.linear(t2_sp_ctx, self.w_spell_ctx)
            r_bias = r_bias_v.reshape(-1, self.ch, 1, 1)
            y = self.blocks(F.relu(yh_base + r_bias))
            sv = self.vfc(self.vconv(y).flatten(1))
            if self.vhead_res is not None:
                sv = sv + self.vhead_res(y)
            v1 = sv.reshape(-1)
        else:
            v1 = self.trunk.net.head(h_trunk).reshape(-1)

        return torch.sigmoid(v1), (yh_base.half() if self.fp16_out else yh_base.float())


class Tier1BoardExportArbFolded(nn.Module):
    """Folded public-board `tier1_board.onnx` export wrapper for `arb24` `--t1-split-world` (GPU TRT EP).

    Runs `PosNetArb` trunk + folded `T2NetArb` public base stem (`yh_base`) + precomputed public root bias
    (`r_bias_pub`) ONCE per unique public board `u`, with ZERO `rspell` input.

    Inputs (8, exact `tier1.onnx` order & dtypes minus `rspell`):
      `rboard: i32[u, CELLS]`, `rterr: i32[u, CELLS]`, `rscal: f32[u, n_scalars]`,
      `rreinf: f32[u, 24, 2]`, `rtbl: f32[u, 24, d_unit]`, `rt0_ctx: f32[u, 32]`,
      `rnecro: f32[u, 2, d_unit]`, `rdur: u8[u, CELLS, 4]`.
    Outputs (2):
      `h: f16[u, ch, N, N]` (pre-ReLU folded `yh_base`, exact same layout as `tier1.onnx`'s `h`),
      `r_bias_pub: f32[u, ch]` (`F.linear(rscal, w_scal_root) + F.linear(reinf_stat, w_reinf_stat) + F.linear(rreinf.reshape(-1, 48), w_reinf_ord)`).
    """

    def __init__(self, trunk, t2, folded=None, fp16_out=True, fuse_gpool_se=True):
        super().__init__()
        assert bool(getattr(trunk.net, "spells_enabled", False)), "Tier1BoardExportArbFolded requires spells_enabled=True"
        assert bool(getattr(trunk.net, "t1_split_world", False)), "Tier1BoardExportArbFolded requires trunk.net.t1_split_world=True"
        assert trunk.net.spell_enc is None and trunk.net.spell_film is None, (
            "Tier1BoardExportArbFolded requires public-only PosNetArb (spell_enc=None, spell_film=None)"
        )
        assert bool(trunk.net.per_side_necro), "Tier1BoardExportArbFolded requires per_side_necro=True"
        assert t2 is not None, "Tier1BoardExportArbFolded requires t2"
        assert int(t2.n_scalars) == int(trunk.net.n_scalars) and bool(t2.per_side_necro) == bool(trunk.net.per_side_necro), (
            trunk.net.n_scalars, trunk.net.per_side_necro, t2.n_scalars, t2.per_side_necro
        )
        assert bool(getattr(t2, "spells_enabled", False))
        assert int(getattr(t2, "dur_feat_dim", DUR_FEAT_DIM)) == int(getattr(trunk.net, "dur_feat_dim", DUR_FEAT_DIM))

        self.trunk = fuse_resblocks_for_export(trunk) if fuse_gpool_se else trunk
        self.fp16_out = bool(fp16_out)
        self.n_scalars = int(trunk.net.n_scalars)
        self.per_side_necro = True
        self.spells_enabled = True
        self.dur_feat_dim = int(getattr(trunk.net, "dur_feat_dim", DUR_FEAT_DIM))
        self.d_unit = int(trunk.net.d_unit)
        self.trunk_ch = int(trunk.net.ch)

        sf = fold_posnet_arb_stem(trunk.net)
        dev = sf["stem_base_w"].device
        bp = int(sf["stem_base_w"].shape[1])
        self.stem_base = nn.Conv2d(bp, self.trunk_ch, 3, padding=1, bias=False).to(dev)
        with torch.no_grad():
            self.stem_base.weight.copy_(sf["stem_base_w"])
        self.register_buffer("stem_dyn_w", sf["stem_dyn_w"], persistent=False)
        self.register_buffer("stem_const_map", sf["stem_const_map"], persistent=False)
        self.register_buffer("region_idx", sf["region_idx"], persistent=False)
        self.register_buffer("row_iota", torch.arange(4096, dtype=torch.int64, device=dev), persistent=False)
        self.register_buffer("terr_lut", trunk.net.terr_lut.detach().float().to(dev).clone(), persistent=False)
        self.register_buffer("necro_vec", trunk.net.necro_vec.detach().float().to(dev).clone(), persistent=False)
        self.register_buffer("zombie_vec", trunk.net.zombie_vec.detach().float().to(dev).clone(), persistent=False)
        self.register_buffer("dur_flags_lut", _make_dur_flags_lut().to(dev), persistent=False)
        self.register_buffer("dur_num_scale", torch.tensor(DUR_NUM_SCALE, dtype=torch.float32, device=dev).view(1, 1, 3), persistent=False)
        if self.dur_feat_dim == DUR_FEAT_DIM_FULL:
            self.register_buffer("dur_b0_lut", _make_dur_b0_lut().to(dev), persistent=False)
            self.register_buffer("dur_b2_lut", _make_dur_b2_lut().to(dev), persistent=False)
        else:
            self.dur_b0_lut = None
            self.dur_b2_lut = None

        f = fold_t2_arb_weights(t2) if folded is None else folded
        self.ch = int(f["w_h"].shape[0])
        self.register_buffer("w_h", f["w_h"][:, :, None, None].clone(), persistent=False)
        self.register_buffer("w_base", f["w_base"][:, :, None, None].clone(), persistent=False)
        self.register_buffer("w_t0_ctx", f["w_t0_ctx"].clone(), persistent=False)
        self.register_buffer("bn_bias", f["bn_bias"].clone(), persistent=False)
        self.register_buffer("w_rdur_t", f["w_rdur"].T.clone(), persistent=False)  # [DUR_FEAT_DIM, ch]
        root_mask = t2.root_scal_mask.detach().float().to(f["w_scal"].device)  # [1, n_scalars]
        self.register_buffer("w_scal_root", (f["w_scal"] * root_mask).clone(), persistent=False)
        self.register_buffer("w_reinf_stat", f["w_reinf_stat"].clone(), persistent=False)
        self.register_buffer("w_reinf_ord", f["w_reinf_ord"].clone(), persistent=False)

    def _expand_base_direct(self, rboard, rterr, rtbl_d, rn):
        d = self.d_unit
        rn_d = rn.to(dtype=rtbl_d.dtype)
        u26_my, z1 = _arb_build_u26(rtbl_d, self.necro_vec, self.zombie_vec, necro_override=rn_d[:, 0:1, :])
        u26_opp, _ = _arb_build_u26(rtbl_d, self.necro_vec, self.zombie_vec, necro_override=rn_d[:, 1:2, :])
        z26 = u26_my * 0.0
        z1_26 = torch.cat([z1, z1], dim=2)
        cell_lut = torch.cat([z1_26, torch.cat([u26_my, z26], dim=2), torch.cat([z26, u26_opp], dim=2)], dim=1)
        b_idx = self.row_iota[: rboard.shape[0]]
        flat_idx = (b_idx.unsqueeze(1) * 53 + rboard.long()).reshape(-1)
        board_stats = cell_lut.reshape(-1, 2 * d).index_select(0, flat_idx).reshape(-1, CELLS, 2 * d).transpose(1, 2).reshape(-1, 2 * d, N, N)
        terr = self.terr_lut.to(dtype=rtbl_d.dtype).index_select(0, rterr.reshape(-1).long()).reshape(-1, CELLS, 2).transpose(1, 2).reshape(-1, 2, N, N)
        return torch.cat([board_stats, terr], dim=1)

    def _forward_trunk_folded(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro, rdur_cells):
        dtype = rscal.dtype
        rtbl_d = rtbl.to(dtype=dtype)
        rreinf_d = rreinf.to(dtype=dtype)
        rt0_d = rt0_ctx.to(dtype=dtype)
        base_p = self._expand_base_direct(rboard, rterr, rtbl_d, rnecro)
        reinf_stat = _arb_reinf_stat(rreinf_d, rtbl_d, d_unit=self.d_unit)
        sc_pos = torch.cat([rscal[:, :9], rscal[:, 12 : self.n_scalars]], dim=1)
        dyn_vec = torch.cat([sc_pos, reinf_stat, rt0_d, rreinf_d.reshape(-1, MAX_ROSTER_SLOTS * 2)], dim=1)
        y_dyn = (
            F.linear(dyn_vec, self.stem_dyn_w)
            .reshape(-1, self.trunk_ch, 9)
            .index_select(2, self.region_idx)
            .reshape(-1, self.trunk_ch, N, N)
        )
        h = F.relu(self.stem_base(base_p) + y_dyn + self.stem_const_map)
        gb = self.trunk.net.t0_film(rt0_d)
        g = gb[:, : self.trunk_ch].reshape(-1, self.trunk_ch, 1, 1)
        b = gb[:, self.trunk_ch :].reshape(-1, self.trunk_ch, 1, 1)
        rdur_p = rdur_cells.transpose(1, 2).reshape(-1, self.dur_feat_dim, N, N)
        h = h * (1.0 + torch.tanh(g)) + b + self.trunk.net.rdur_proj(rdur_p)
        h = self.trunk.net.blocks(h)
        if self.trunk.net.tf_blocks is not None:
            h = self.trunk.net.tf_blocks(h)
        return h, base_p, reinf_stat

    def forward(self, rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro, rdur):
        rdur_cells = encode_dur_cells(
            rdur, self.dur_flags_lut, self.dur_num_scale, dtype=rscal.dtype,
            dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
        )
        h_trunk, base28, reinf_stat = self._forward_trunk_folded(
            rboard, rterr, rscal, rreinf, rtbl, rt0_ctx, rnecro, rdur_cells
        )
        yh = F.conv2d(h_trunk, self.w_h)
        yb = F.conv2d(base28, self.w_base)
        yt = (F.linear(rt0_ctx, self.w_t0_ctx) + self.bn_bias).reshape(-1, self.ch, 1, 1)
        y_rdur = torch.matmul(rdur_cells, self.w_rdur_t).transpose(1, 2).reshape(-1, self.ch, N, N)
        yh_base = yh + yb + yt + y_rdur
        r_bias_pub = (
            F.linear(rscal, self.w_scal_root)
            + F.linear(reinf_stat, self.w_reinf_stat)
            + F.linear(rreinf.reshape(-1, MAX_ROSTER_SLOTS * 2), self.w_reinf_ord)
        )
        return (yh_base.half() if self.fp16_out else yh_base.float()), r_bias_pub.float()


class Tier1WorldHeadExportArbFolded(nn.Module):
    """Folded per-world `tier1_world_head.onnx` export wrapper for `arb24` `--t1-split-world` (GPU TRT EP).

    Option 1 (shared T2 `48x6` root-value head): gathers public `(h_pub, r_bias_pub)` via `pub_idx`,
    adds per-world `w_spell_ctx(t2_spell_enc(rspell))`, and evaluates `t2.blocks -> vconv/vfc[col] + vhead_res`.

    Inputs (4, exact names, order, & dtypes):
      `h_pub: f16[u, ch, N, N]`, `r_bias_pub: f32[u, ch]`, `pub_idx: i32[b]`, `rspell: u8[b, 4, 46]`.
    Output (1):
      `v1: f32[b]` (sigmoid).
    """

    def __init__(self, t2, pos_value=True, folded=None, fuse_gpool_se=True):
        super().__init__()
        assert t2 is not None, "Tier1WorldHeadExportArbFolded requires t2"
        assert bool(getattr(t2, "spells_enabled", False)), "Tier1WorldHeadExportArbFolded requires spells_enabled=True"
        f = fold_t2_arb_weights(t2) if folded is None else folded
        dev = f["w_h"].device
        self.ch = int(f["w_h"].shape[0])
        self.pos_value = bool(pos_value)
        self.t2_spell_enc = copy.deepcopy(t2.root_spell_encoder()).to(dev)
        self.world_rspell_channels = int(getattr(self.t2_spell_enc, "spell_channels", SPELL_CHANNELS))
        self.register_buffer("w_spell_ctx", f["w_spell_ctx"].clone(), persistent=False)
        self.blocks = fuse_resblocks_for_export(t2.blocks) if fuse_gpool_se else copy.deepcopy(t2.blocks)
        self.vconv = copy.deepcopy(t2.vconv)
        col = 1 if self.pos_value else 0
        self.vfc, self.vhead_res = _slice_vhead_col(t2.vfc, t2.vhead_res, col)

    def forward(self, h_pub, r_bias_pub, pub_idx, rspell):
        idx = pub_idx.long()
        yh = h_pub.index_select(0, idx).float()
        rb = r_bias_pub.index_select(0, idx)
        t2_sp_ctx, _ = self.t2_spell_enc(rspell, dtype=rb.dtype)
        r_bias = (rb + F.linear(t2_sp_ctx, self.w_spell_ctx)).reshape(-1, self.ch, 1, 1)
        y = self.blocks(F.relu(yh + r_bias))
        sv = self.vfc(self.vconv(y).flatten(1))
        if self.vhead_res is not None:
            sv = sv + self.vhead_res(y)
        return torch.sigmoid(sv.reshape(-1))


class Tier2ExportArbFolded(nn.Module):
    """Folded + UltraSparse (`V3b`) `tier2.onnx` export wrapper for `arb24` (GPU TRT EP).

    ZERO dense 134ch kid conv, ZERO dense 100x100 MoveGather / 100x24 SpawnGather matmuls,
    ZERO 6700-slot concat! Gathers `y_src = y_flat[k_src]` and `y_dst = y_flat[k_dst]` (`[K, ch]`)
    and computes ALL kid heads purely on the `K` sparse kids, with 16-aligned `utbl16: f16[U, 24, 16]`.
    """

    def __init__(self, t2, folded=None, fuse_gpool_se=True):
        super().__init__()
        self.ch = int(t2.ch)
        self.n_scalars = int(t2.n_scalars)
        self.per_side_necro = bool(t2.per_side_necro)
        self.kid_adv = bool(t2.kid_adv)
        self.sp_dim = int(t2.spawn_gather.dim)
        self.sp_scale = float(self.sp_dim ** -0.5)
        self.mv_dim = int(t2.move_gather.dim) if t2.move_gather is not None else 16
        assert self.mv_dim == 16, f"Tier2ExportArbFolded expects MoveGather dim=16, got {self.mv_dim}"

        f = fold_t2_arb_weights(t2) if folded is None else folded
        dev = f["w_scal"].device
        self.register_buffer("flags_48_lut", f["flags_48_lut"].clone(), persistent=False)  # [64, ch]
        self.register_buffer("w_scal_t", f["w_scal"].T.clone(), persistent=False)  # [18, ch]

        self.blocks = fuse_resblocks_for_export(t2.blocks) if fuse_gpool_se else t2.blocks

        # Kid weights stored as [lv_slots, 2, ch] and bias [lv_slots, 2]
        self.lv_slots = int(t2.kid.out_channels // 2)
        ls = self.lv_slots
        w_k = t2.kid.weight.detach().float().to(dev)[:, :, 0, 0]  # [2 * ls, ch]
        b_k = t2.kid.bias.detach().float().to(dev)  # [2 * ls]
        self.register_buffer("w_kid", torch.stack([w_k[:ls], w_k[ls:]], dim=1), persistent=False)
        self.register_buffer("b_kid", torch.stack([b_k[:ls], b_k[ls:]], dim=1), persistent=False)

        # Pad SpawnGather.stat_q from d_unit -> d_unit_pad (16 or 24) (trailing zeros matching utbl16)
        d = int(t2.d_unit)
        self.d_unit_pad = d_unit_pad_for(d)
        d_pad = self.d_unit_pad
        assert d <= d_pad, (d, d_pad)
        sq_w = t2.spawn_gather.stat_q.weight.detach().float().to(dev)[:, :, 0, 0].reshape(2, d, self.ch)
        if d_pad > d:
            sq_pad = torch.zeros(2, d_pad - d, self.ch, dtype=torch.float32, device=dev)
            sq_w16 = torch.cat([sq_w, sq_pad], dim=1).reshape(2 * d_pad, self.ch)
        else:
            sq_w16 = sq_w.reshape(2 * d_pad, self.ch)

        if t2.move_gather is not None:
            mv_q_w = t2.move_gather.q.weight.detach().float().to(dev)[:, :, 0, 0]  # [32, ch]
            mv_k_w = t2.move_gather.k.weight.detach().float().to(dev)[:, :, 0, 0]  # [32, ch]
        else:
            mv_q_w = torch.zeros(2 * self.mv_dim, self.ch, dtype=torch.float32, device=dev)
            mv_k_w = torch.zeros(2 * self.mv_dim, self.ch, dtype=torch.float32, device=dev)

        sp_q_w = t2.spawn_gather.q_proj.weight.detach().float().to(dev)[:, :, 0, 0]  # [2 * sp_dim, ch]

        # Single fused linear for y_src: [2*mv_dim + 2*d_pad + 2*sp_dim, ch]
        self.w_src = nn.Linear(self.ch, 2 * self.mv_dim + 2 * d_pad + 2 * self.sp_dim, bias=False).to(dev)
        self.w_dst = nn.Linear(self.ch, 2 * self.mv_dim, bias=False).to(dev)
        with torch.no_grad():
            self.w_src.weight.copy_(torch.cat([mv_q_w, sq_w16, sp_q_w], dim=0))
            self.w_dst.weight.copy_(mv_k_w)

        self.register_buffer(
            "fc_reinf_w",
            t2.spawn_gather.slot_fc.weight.detach().float().to(dev)[:, T0_SLOT_DIM:].clone(),  # [32, 2]
            persistent=False,
        )
        self.k_proj = t2.spawn_gather.k_proj
        self.b_proj = t2.spawn_gather.b_proj
        self.vconv = t2.vconv
        self.vfc = t2.vfc
        self.vhead_res = t2.vhead_res
        self.ehead = t2.ehead

    def forward(
        self,
        yh_base,
        ufinal48,
        ureinf48,
        utbl16,
        uslot_fc,
        ustat_b,
        hidx,
        nfinal,
        nflags,
        nreinf,
        nscal,
        k_slot,
        k_src,
        k_dst,
        k_mv_scale,
        k_sp_idx,
        k_sp_mask,
    ):
        hi = hidx.long()
        ch = self.ch
        yh = yh_base.index_select(0, hi).float()
        fidx = (hi.unsqueeze(1) * 27 + nfinal.long()).reshape(-1)
        yf = (
            ufinal48.reshape(-1, ch)
            .index_select(0, fidx)
            .float()
            .reshape(-1, CELLS, ch)
            .transpose(1, 2)
            .reshape(-1, ch, N, N)
        )
        yfl = (
            self.flags_48_lut.index_select(0, nflags.reshape(-1).long())
            .reshape(-1, CELLS, ch)
            .transpose(1, 2)
            .reshape(-1, ch, N, N)
        )
        ys = torch.matmul(nscal, self.w_scal_t)
        ur = ureinf48.index_select(0, hi).float()
        yr = torch.bmm(nreinf.reshape(-1, 1, MAX_ROSTER_SLOTS * 2), ur).squeeze(1)
        x = F.relu(yh + yf + yfl + (ys + yr).reshape(-1, ch, 1, 1))
        y = self.blocks(x)

        # Gather y_src [K, ch] and y_dst [K, ch]
        y_flat = y.reshape(-1, ch, CELLS).transpose(1, 2).reshape(-1, ch)
        y_src = y_flat.index_select(0, k_src.long())
        y_dst = y_flat.index_select(0, k_dst.long())

        # Base kid dot: [K, 1, ch] * [K, 2, ch] -> [K, 2]
        sl = k_slot.long()
        wk = self.w_kid.index_select(0, sl)
        bk = self.b_kid.index_select(0, sl)
        base = (y_src.unsqueeze(1) * wk).sum(dim=-1) + bk

        # Sparse MoveGather + SpawnGather (d_unit_pad-aligned!)
        ps_k = self.w_src(y_src)
        pd_k = self.w_dst(y_dst)
        m2 = 2 * self.mv_dim
        s2 = m2 + 2 * self.d_unit_pad
        mv_dot = (
            ps_k[:, :m2].reshape(-1, 2, self.mv_dim) * pd_k.reshape(-1, 2, self.mv_dim)
        ).sum(dim=-1) * k_mv_scale.unsqueeze(1)

        rtbl16 = utbl16.index_select(0, hi).float()
        slot_h = F.silu(uslot_fc.index_select(0, hi).float() + F.linear(nreinf, self.fc_reinf_w))
        k_sp = self.k_proj(slot_h).reshape(-1, 2 * self.sp_dim)
        b_sp = self.b_proj(slot_h).reshape(-1, 2) + ustat_b.index_select(0, hi).float().reshape(-1, 2)
        tbl_flat = rtbl16.reshape(-1, self.d_unit_pad)

        sp_i = k_sp_idx.long()
        tbl_k = tbl_flat.index_select(0, sp_i)
        ksp_k = k_sp.index_select(0, sp_i).reshape(-1, 2, self.sp_dim)
        bsp_k = b_sp.index_select(0, sp_i)
        sp_dot = (
            (ps_k[:, m2:s2].reshape(-1, 2, self.d_unit_pad) * tbl_k.unsqueeze(1)).sum(dim=-1)
            + (ps_k[:, s2:].reshape(-1, 2, self.sp_dim) * ksp_k).sum(dim=-1) * self.sp_scale
            + bsp_k
        ) * k_sp_mask.unsqueeze(1)

        tot = base + mv_dot + sp_dot
        sv = self.vfc(self.vconv(y).flatten(1))
        if self.vhead_res is not None:
            sv = sv + self.vhead_res(y)
        vlog = tot[:, 1]
        if self.kid_adv:
            k_row = torch.div(k_src.long(), CELLS, rounding_mode="floor")
            vlog = vlog + sv[:, 0].index_select(0, k_row)
        en = self.ehead(y).squeeze(1)
        return tot[:, 0], torch.sigmoid(vlog), torch.sigmoid(sv[:, 0]), en


class T2CompactStem(nn.Module):
    """Shared compact folded Tier-2 stem (`tier2.onnx` & `tier2_energy.onnx`):
      - Single coalesced `ut0_pack: f16[U, 75*ch + 1200]` Gather on `hidx` (replaces 5 separate Gathers)
      - Compact `u8` `nfinal`/`nflags`/`nreinf` and `f16` `nscal` (parameterized by `n_scalars`)
      - When `spells_enabled`: threads `nspell: u8[B, 4, 46]` & `ndur: u8[B, CELLS, 4]` with Cast as OP #1 (TRT-10 rule)
      - Sums `yf + yfl (+ y_ndur)` BEFORE 1 single `Transpose` (halves transpose traffic)
      - Uses `.reshape(-1, ch)` (eliminates `/If` dynamic Squeeze subgraph)
    """

    def __init__(self, t2, folded=None, fp16_io=True):
        super().__init__()
        self.ch = int(t2.ch)
        self.n_scalars = int(t2.n_scalars)
        self.d_unit_pad = d_unit_pad_for(t2.d_unit)
        self.spells_enabled = bool(getattr(t2, "spells_enabled", False))
        self.dur_feat_dim = int(getattr(t2, "dur_feat_dim", DUR_FEAT_DIM))
        self.fp16_io = bool(fp16_io)
        self.pack_dim = ut0_pack_dim(self.ch, d_unit=t2.d_unit)
        f = fold_t2_arb_weights(t2) if folded is None else folded
        dev = f["w_scal"].device
        self.register_buffer("flags_48_lut", f["flags_48_lut"].clone(), persistent=False)
        self.register_buffer("w_scal_t", f["w_scal"].T.clone(), persistent=False)  # [n_scalars, ch]
        self.register_buffer("row_iota", torch.arange(4096, dtype=torch.int64, device=dev), persistent=False)
        if self.spells_enabled:
            self.spell_enc = copy.deepcopy(t2.spell_enc).to(dev)
            self.register_buffer("w_ndur_t", f["w_ndur"].T.clone(), persistent=False)  # [dur_feat_dim, ch]
            self.register_buffer("w_spell_ctx", f["w_spell_ctx"].clone(), persistent=False)  # [ch, SPELL_CTX_DIM]
            self.register_buffer("dur_flags_lut", _make_dur_flags_lut().to(dev), persistent=False)
            self.register_buffer("dur_num_scale", torch.tensor(DUR_NUM_SCALE, dtype=torch.float32, device=dev).view(1, 1, 3), persistent=False)
            if self.dur_feat_dim == DUR_FEAT_DIM_FULL:
                self.register_buffer("dur_b0_lut", _make_dur_b0_lut().to(dev), persistent=False)
                self.register_buffer("dur_b2_lut", _make_dur_b2_lut().to(dev), persistent=False)
            else:
                self.dur_b0_lut = None
                self.dur_b2_lut = None
        else:
            self.spell_enc = None
            self.dur_b0_lut = None
            self.dur_b2_lut = None

    def forward(self, yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, nspell=None, ndur=None):
        hi = hidx.long()
        ch = self.ch
        b_idx = self.row_iota[: hidx.shape[0]]
        u_t0 = ut0_pack.index_select(0, hi)  # [B, 75*ch + 1200 or 1392]
        u_final_raw, u_reinf_raw, u_rest = torch.split(
            u_t0, [27 * ch, MAX_ROSTER_SLOTS * 2 * ch, MAX_ROSTER_SLOTS * (self.d_unit_pad + T0_SLOT_DIM + 2)], dim=1
        )
        u_final = u_final_raw.reshape(-1, ch)
        fidx = (b_idx.unsqueeze(1) * 27 + nfinal.long()).reshape(-1)
        yf = u_final.index_select(0, fidx).reshape(-1, CELLS, ch).float()
        yfl = self.flags_48_lut.index_select(0, nflags.long().reshape(-1)).reshape(-1, CELLS, ch)
        y_sum_cell = yf + yfl
        if self.spells_enabled:
            ndur_feat = encode_dur_cells(
                ndur, self.dur_flags_lut, self.dur_num_scale, dtype=torch.float32,
                dur_b0_lut=self.dur_b0_lut, dur_b2_lut=self.dur_b2_lut,
            )
            y_sum_cell = y_sum_cell + torch.matmul(ndur_feat, self.w_ndur_t)
        y_cell = y_sum_cell.transpose(1, 2).reshape(-1, ch, N, N)
        yh_cell = yh_base.index_select(0, hi).float() + y_cell
        ys = torch.matmul(nscal.float(), self.w_scal_t)
        ur = u_reinf_raw.reshape(-1, MAX_ROSTER_SLOTS * 2, ch).float()
        nreinf_f = nreinf.float()
        yr = torch.bmm(nreinf_f.reshape(-1, 1, MAX_ROSTER_SLOTS * 2), ur).reshape(-1, ch)
        if self.spells_enabled:
            spell_ctx, spell_h = self.spell_enc(nspell, dtype=torch.float32)
            ysp = F.linear(spell_ctx, self.w_spell_ctx)
            x = F.relu(yh_cell + (ys + yr + ysp).reshape(-1, ch, 1, 1))
            return x, u_rest, nreinf_f, spell_h
        x = F.relu(yh_cell + (ys + yr).reshape(-1, ch, 1, 1))
        return x, u_rest, nreinf_f


class Tier2ExportArbCompact(nn.Module):
    """Wave-1 Compact Folded + UltraSparse `tier2.onnx` export wrapper for `arb24` (GPU TRT EP).

    8 inputs (`yh_base`, `ut0_pack`, `hidx`, `nfinal:u8`, `nflags:u8`, `nreinf:u8`, `nscal:f16`, `k_pack:i32`)
    for `s18/s22/s36`, or 10 inputs (+ `nspell:u8[B,4,46]`, `ndur:u8[B,CELLS,4]`) for `s50/k98` spells;
    2 outputs (`v2:f32[B]`, `kid_lv:f16[T,2]`), or 3 outputs (`v2`, `kid_lv`, `energy`) when `include_ehead=True`.
    Parameterized by `t2.n_scalars` and 7-bit `lv_slots <= 128` (`k67`, `k73`, `k98`).
    """

    def __init__(self, t2, folded=None, fuse_gpool_se=True, fp16_io=True, include_ehead=False, k_pack_v2=False):
        super().__init__()
        self.ch = int(t2.ch)
        self.n_scalars = int(t2.n_scalars)
        self.per_side_necro = bool(t2.per_side_necro)
        self.spells_enabled = bool(getattr(t2, "spells_enabled", False))
        self.kid_adv = bool(t2.kid_adv)
        self.fp16_io = bool(fp16_io)
        self.include_ehead = bool(include_ehead)
        self.k_pack_v2 = bool(k_pack_v2)
        self.lv_slots = int(t2.kid.out_channels // 2)
        assert 1 <= self.lv_slots <= 128, f"lv_slots {self.lv_slots} must fit in 7 bits (<= 128)"
        self.sp_dim = int(t2.spawn_gather.dim)
        self.sp_scale = float(self.sp_dim ** -0.5)
        self.mv_dim = int(t2.move_gather.dim) if t2.move_gather is not None else 16
        assert self.mv_dim == 16, f"Tier2ExportArbCompact expects MoveGather dim=16, got {self.mv_dim}"

        f = fold_t2_arb_weights(t2) if folded is None else folded
        dev = f["w_scal"].device
        self.stem = T2CompactStem(t2, folded=f, fp16_io=self.fp16_io)
        self.blocks = fuse_resblocks_for_export(t2.blocks) if fuse_gpool_se else copy.deepcopy(t2.blocks)

        # Merged kid weight + bias: [lv_slots, 2, ch + 1] -> 1 Gather on k_slot instead of 2
        ls = self.lv_slots
        w_k = t2.kid.weight.detach().float().to(dev)[:, :, 0, 0]  # [2 * ls, ch]
        b_k = t2.kid.bias.detach().float().to(dev)  # [2 * ls]
        wk_s = torch.stack([w_k[:ls], w_k[ls:]], dim=1)  # [ls, 2, ch]
        bk_s = torch.stack([b_k[:ls], b_k[ls:]], dim=1).unsqueeze(-1)  # [ls, 2, 1]
        self.register_buffer("wb_kid", torch.cat([wk_s, bk_s], dim=-1).contiguous(), persistent=False)

        # Pad SpawnGather.stat_q from d_unit -> d_unit_pad (16 or 24) and interleave per head with sp_q_w
        # so spawn dot products collapse into 1 single ReduceSum over [K, 2, d_unit_pad + sp_dim]!
        d = int(t2.d_unit)
        self.d_unit_pad = d_unit_pad_for(d)
        d_pad = self.d_unit_pad
        assert d <= d_pad, (d, d_pad)
        sq_w = t2.spawn_gather.stat_q.weight.detach().float().to(dev)[:, :, 0, 0].reshape(2, d, self.ch)
        if d_pad > d:
            sq_pad = torch.zeros(2, d_pad - d, self.ch, dtype=torch.float32, device=dev)
            sq_w16 = torch.cat([sq_w, sq_pad], dim=1)  # [2, d_pad, ch]
        else:
            sq_w16 = sq_w
        sp_q_w = t2.spawn_gather.q_proj.weight.detach().float().to(dev)[:, :, 0, 0].reshape(2, self.sp_dim, self.ch)
        sp_src_w = torch.cat([sq_w16, sp_q_w], dim=1).reshape(2 * (d_pad + self.sp_dim), self.ch)

        if t2.move_gather is not None:
            mv_q_w = t2.move_gather.q.weight.detach().float().to(dev)[:, :, 0, 0]  # [32, ch]
            mv_k_w = t2.move_gather.k.weight.detach().float().to(dev)[:, :, 0, 0]  # [32, ch]
        else:
            mv_q_w = torch.zeros(2 * self.mv_dim, self.ch, dtype=torch.float32, device=dev)
            mv_k_w = torch.zeros(2 * self.mv_dim, self.ch, dtype=torch.float32, device=dev)

        self.w_src = nn.Linear(self.ch, 2 * self.mv_dim + 2 * (d_pad + self.sp_dim), bias=False).to(dev)
        self.w_dst = nn.Linear(self.ch, 2 * self.mv_dim, bias=False).to(dev)
        with torch.no_grad():
            self.w_src.weight.copy_(torch.cat([mv_q_w, sp_src_w], dim=0))
            self.w_dst.weight.copy_(mv_k_w)

        self.register_buffer(
            "fc_reinf_w",
            t2.spawn_gather.slot_fc.weight.detach().float().to(dev)[:, T0_SLOT_DIM:].clone(),  # [32, 2]
            persistent=False,
        )

        # Fuse k_proj (with sp_scale folded in!) + b_proj into 1 Linear(32 -> 2*sp_dim + 2)
        kp = t2.spawn_gather.k_proj
        bp = t2.spawn_gather.b_proj
        kp_w = kp.weight.detach().float().to(dev) * self.sp_scale
        kp_b = (
            kp.bias.detach().float().to(dev) * self.sp_scale
            if kp.bias is not None
            else torch.zeros(2 * self.sp_dim, dtype=torch.float32, device=dev)
        )
        bp_w = bp.weight.detach().float().to(dev)
        bp_b = (
            bp.bias.detach().float().to(dev)
            if bp.bias is not None
            else torch.zeros(2, dtype=torch.float32, device=dev)
        )
        self.kb_proj = nn.Linear(kp.in_features, 2 * self.sp_dim + 2, bias=True).to(dev)
        with torch.no_grad():
            self.kb_proj.weight.copy_(torch.cat([kp_w, bp_w], dim=0))
            self.kb_proj.bias.copy_(torch.cat([kp_b, bp_b], dim=0))

        if self.spells_enabled:
            sg = t2.spell_gather
            self.spell_dim = int(sg.dim)
            s_scale = float(self.spell_dim ** -0.5)
            # Fuse q_dur, q_disc, q_pick, q_alt -> 1 Linear(ch -> 4 * 2 * spell_dim)
            self.w_spell_q = nn.Linear(self.ch, 4 * 2 * self.spell_dim, bias=False).to(dev)
            with torch.no_grad():
                self.w_spell_q.weight.copy_(
                    torch.cat(
                        [
                            sg.q_dur.weight.detach().float().to(dev)[:, :, 0, 0],
                            sg.q_disc.weight.detach().float().to(dev),
                            sg.q_pick.weight.detach().float().to(dev),
                            sg.q_alt.weight.detach().float().to(dev),
                        ],
                        dim=0,
                    )
                )
            # Fuse k_proj (with s_scale folded!) + b_proj -> 1 Linear(32 -> 2*spell_dim + 8)
            self.spell_kb_proj = nn.Linear(sg.spell_dim, 2 * self.spell_dim + 8, bias=False).to(dev)
            with torch.no_grad():
                self.spell_kb_proj.weight.copy_(
                    torch.cat(
                        [
                            sg.k_proj.weight.detach().float().to(dev) * s_scale,
                            sg.b_proj.weight.detach().float().to(dev),
                        ],
                        dim=0,
                    )
                )
        else:
            self.spell_dim = 0
            self.w_spell_q = None
            self.spell_kb_proj = None

        # Static L2-resident k_pack unpack LUTs (tiny 128-entry slot LUT for k_pack_v2, or lv_slots*128 for v1)
        if self.k_pack_v2:
            slot_i, slot_f = _build_k_pack_v2_slot_luts(self.lv_slots, dev, mv_dim=self.mv_dim)
            self.register_buffer("slot_lut_i32", slot_i, persistent=False)
            self.register_buffer("slot_lut_f", slot_f, persistent=False)
            self.k_lut_i32 = None
            self.k_lut_f = None
        else:
            lut_i, lut_f = _build_k_pack_luts(self.lv_slots, dev)
            self.register_buffer("k_lut_i32", lut_i, persistent=False)
            self.register_buffer("k_lut_f", lut_f, persistent=False)
            self.slot_lut_i32 = None
            self.slot_lut_f = None

        self.vconv = copy.deepcopy(t2.vconv)
        self.vfc, self.vhead_res = _slice_vhead_col(t2.vfc, t2.vhead_res, 0)
        self.ehead = copy.deepcopy(t2.ehead) if self.include_ehead else None

    def forward(self, yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, *rest):
        ch = self.ch
        if self.spells_enabled:
            nspell, ndur, k_pack = rest
            x, u_rest, nreinf_f, spell_h = self.stem(yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, nspell, ndur)
        else:
            (k_pack,) = rest
            x, u_rest, nreinf_f = self.stem(yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal)
            spell_h = None
        y = self.blocks(x)

        k_i64 = k_pack.long()
        if self.k_pack_v2:
            # Unpack non-negative k_pack_v2 = (row << 21) | (slot << 14) | (src << 7) | dst via 4 integer ops + 128-entry slot_lut
            k_row = torch.div(k_i64, 2097152, rounding_mode="trunc")
            rem0 = k_i64 - k_row * 2097152
            k_slot = torch.div(rem0, 16384, rounding_mode="trunc")
            rem1 = rem0 - k_slot * 16384
            k_src_cell = torch.div(rem1, 128, rounding_mode="trunc")
            k_dst_cell = rem1 - k_src_cell * 128
            si = self.slot_lut_i32.index_select(0, k_slot).long()
            sf = self.slot_lut_f.index_select(0, k_slot)
            is_glob_c, sp_off_c, fixed_sp_c, use_src_sp_c = torch.split(si, 1, dim=1)
            is_glob = is_glob_c.reshape(-1)
            k_sp_idx = k_row * MAX_ROSTER_SLOTS + sp_off_c.reshape(-1)
            k_mv_scale, k_sp_mask, k_spell_masks = torch.split(sf, [1, 1, 4], dim=1)
            k_y_src_cell = k_src_cell * (1 - is_glob) + is_glob * CELLS
            if self.spells_enabled:
                stride_y = CELLS + 1
                k_src = k_row * stride_y + k_y_src_cell
                k_dst = k_row * stride_y + k_dst_cell
                use_src_sp = use_src_sp_c.reshape(-1)
                k_spell_id = fixed_sp_c.reshape(-1) * (1 - use_src_sp) + k_src_cell * use_src_sp
                k_spell_idx = k_row * NUM_SPELLS + k_spell_id
                y_cells = y.reshape(-1, ch, CELLS).transpose(1, 2)  # [B, CELLS, ch]
                g_y = y.mean(dim=(2, 3))  # [B, ch] -> virtual global cell index CELLS
                y_flat = torch.cat([y_cells, g_y.unsqueeze(1)], dim=1).reshape(-1, ch)
            else:
                k_src = k_row * CELLS + k_src_cell
                k_dst = k_row * CELLS + k_dst_cell
                y_flat = y.reshape(-1, ch, CELLS).transpose(1, 2).reshape(-1, ch)
        else:
            # Unpack non-negative k_pack = (row << 14) | (slot << 7) | cell via 1 trunc Div + 2 L2-resident LUT Gathers
            k_row = torch.div(k_i64, 16384, rounding_mode="trunc")
            sc_idx = k_i64 - k_row * 16384
            ki = self.k_lut_i32.index_select(0, sc_idx).long()
            kf = self.k_lut_f.index_select(0, sc_idx)
            if self.spells_enabled:
                k_slot_c, k_yidx_c, k_dst_c, k_sp_off_c, k_spell_id_c = torch.split(ki, 1, dim=1)
                k_slot = k_slot_c.reshape(-1)
                stride_y = CELLS + 1
                k_src = k_row * stride_y + k_yidx_c.reshape(-1)
                k_dst = k_row * stride_y + k_dst_c.reshape(-1)
                k_sp_idx = k_row * MAX_ROSTER_SLOTS + k_sp_off_c.reshape(-1)
                k_spell_idx = k_row * NUM_SPELLS + k_spell_id_c.reshape(-1)
                k_mv_scale, k_sp_mask, k_spell_masks = torch.split(kf, [1, 1, 4], dim=1)
                y_cells = y.reshape(-1, ch, CELLS).transpose(1, 2)  # [B, CELLS, ch]
                g_y = y.mean(dim=(2, 3))  # [B, ch] -> virtual cell index CELLS!
                y_flat = torch.cat([y_cells, g_y.unsqueeze(1)], dim=1).reshape(-1, ch)
            else:
                k_slot_c, k_cell_c, k_dst_c, k_sp_off_c = torch.split(ki, 1, dim=1)
                k_slot = k_slot_c.reshape(-1)
                k_src = k_row * CELLS + k_cell_c.reshape(-1)
                k_dst = k_row * CELLS + k_dst_c.reshape(-1)
                k_sp_idx = k_row * MAX_ROSTER_SLOTS + k_sp_off_c.reshape(-1)
                k_mv_scale, k_sp_mask = torch.split(kf, 1, dim=1)
                y_flat = y.reshape(-1, ch, CELLS).transpose(1, 2).reshape(-1, ch)

        # Gather y_src [K, ch] and y_dst [K, ch]
        y_src = y_flat.index_select(0, k_src)
        y_dst = y_flat.index_select(0, k_dst)

        # Base kid dot: 1 merged Gather on wb_kid [lv_slots, 2, ch + 1]
        wbk = self.wb_kid.index_select(0, k_slot)
        wk, bk_1 = torch.split(wbk, [ch, 1], dim=2)
        base = (y_src.unsqueeze(1) * wk).sum(dim=-1) + bk_1.reshape(-1, 2)

        # Sparse MoveGather + fused SpawnGather (1 Gather + 1 ReduceSum!)
        ps_k = self.w_src(y_src)
        pd_k = self.w_dst(y_dst)
        m2 = 2 * self.mv_dim
        sp_tot = self.d_unit_pad + self.sp_dim
        ps_mv, ps_sp = torch.split(ps_k, [m2, 2 * sp_tot], dim=1)
        mv_dot = (
            ps_mv.reshape(-1, 2, self.mv_dim) * pd_k.reshape(-1, 2, self.mv_dim)
        ).sum(dim=-1) * k_mv_scale

        n_tbl16 = MAX_ROSTER_SLOTS * self.d_unit_pad
        n_sfc = MAX_ROSTER_SLOTS * T0_SLOT_DIM
        n_stb = MAX_ROSTER_SLOTS * 2
        u_tbl_raw, u_sfc_raw, u_stb_raw = torch.split(u_rest.float(), [n_tbl16, n_sfc, n_stb], dim=1)
        tbl_flat = u_tbl_raw.reshape(-1, self.d_unit_pad)
        usfc = u_sfc_raw.reshape(-1, MAX_ROSTER_SLOTS, T0_SLOT_DIM)
        ustb_flat = u_stb_raw.reshape(-1, 2)

        slot_h = F.silu(usfc + F.linear(nreinf_f, self.fc_reinf_w))
        kb = self.kb_proj(slot_h).reshape(-1, 2 * self.sp_dim + 2)
        k_sp0, k_sp1, b_sp_raw = torch.split(kb, [self.sp_dim, self.sp_dim, 2], dim=1)
        sp_pack = torch.cat([tbl_flat, k_sp0, tbl_flat, k_sp1, b_sp_raw + ustb_flat], dim=1)
        sp_k = sp_pack.index_select(0, k_sp_idx)
        sp_feat, sp_bias = torch.split(sp_k, [2 * sp_tot, 2], dim=1)
        sp_dot = (
            (ps_sp.reshape(-1, 2, sp_tot) * sp_feat.reshape(-1, 2, sp_tot)).sum(dim=-1) + sp_bias
        ) * k_sp_mask

        tot = base + mv_dot + sp_dot
        if self.spells_enabled:
            sq_all = self.w_spell_q(y_src).reshape(-1, 4, 2, self.spell_dim)
            q_sp_k = (sq_all * k_spell_masks.unsqueeze(2).unsqueeze(3)).sum(dim=1)  # [K, 2, spell_dim]
            kb_sp = self.spell_kb_proj(spell_h).reshape(-1, 2 * self.spell_dim + 8)
            kb_sp_k = kb_sp.index_select(0, k_spell_idx)
            k_sp_k, b_sp_k = torch.split(kb_sp_k, [2 * self.spell_dim, 8], dim=1)
            spell_dot = (
                (q_sp_k * k_sp_k.reshape(-1, 2, self.spell_dim)).sum(dim=-1)
                + (b_sp_k.reshape(-1, 4, 2) * k_spell_masks.unsqueeze(-1)).sum(dim=1)
            )
            tot = tot + spell_dot

        sv0 = self.vfc(self.vconv(y).flatten(1))
        if self.vhead_res is not None:
            sv0 = sv0 + self.vhead_res(y)
        sv0_1d = sv0.reshape(-1)
        tot_l, tot_v = torch.split(tot, 1, dim=1)
        vlog = tot_v.reshape(-1)
        if self.kid_adv:
            vlog = vlog + sv0_1d.index_select(0, k_row)
        kid_lv = torch.cat([tot_l, torch.sigmoid(vlog).unsqueeze(1)], dim=1)
        if self.fp16_io:
            kid_lv = kid_lv.half()
        v2 = torch.sigmoid(sv0_1d)
        if self.ehead is not None:
            return v2, kid_lv, self.ehead(y).reshape(-1)
        return v2, kid_lv


class Tier2EnergyExportArbFolded(nn.Module):
    """Split `tier2_energy.onnx` export wrapper (`stem + 48x6 trunk + vhead(1) + ehead`, zero kid head).

    Serves the `~1.7%` of T2 rows submitted with `slots.is_empty()` (`kids_len == 0`), removing
    `Conv3x3PoolEHead` + FP32 `LayerNorm(432)` from 98.3% of T2 expand compute.
    Shares the exact same GPU-resident `yh_base` + `ut0_pack` tensors as `tier2.onnx`."""

    def __init__(self, t2, folded=None, fuse_gpool_se=True, fp16_io=True):
        super().__init__()
        self.ch = int(t2.ch)
        self.n_scalars = int(t2.n_scalars)
        self.spells_enabled = bool(getattr(t2, "spells_enabled", False))
        self.fp16_io = bool(fp16_io)
        f = fold_t2_arb_weights(t2) if folded is None else folded
        self.stem = T2CompactStem(t2, folded=f, fp16_io=self.fp16_io)
        self.blocks = fuse_resblocks_for_export(t2.blocks) if fuse_gpool_se else copy.deepcopy(t2.blocks)
        self.vconv = copy.deepcopy(t2.vconv)
        self.vfc, self.vhead_res = _slice_vhead_col(t2.vfc, t2.vhead_res, 0)
        self.ehead = copy.deepcopy(t2.ehead)

    def forward(self, yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, *rest):
        if self.spells_enabled:
            nspell, ndur = rest
            x, _, _, _ = self.stem(yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, nspell, ndur)
        else:
            x, _, _ = self.stem(yh_base, ut0_pack, hidx, nfinal, nflags, nreinf, nscal)
        y = self.blocks(x)
        sv0 = self.vfc(self.vconv(y).flatten(1))
        if self.vhead_res is not None:
            sv0 = sv0 + self.vhead_res(y)
        v2 = torch.sigmoid(sv0.reshape(-1))
        en = self.ehead(y).reshape(-1)
        return v2, en


def export_t0_onnx(t0_net, out_path, dev):
    """Export legacy (unfolded) `t0.onnx` in fp32 (CPU EP at inference)."""
    t0_net.eval()
    b = 2
    rs_dim = int(t0_net.roster_static_dim)
    rs = torch.zeros(b, MAX_ROSTER_SLOTS, rs_dim, dtype=torch.float32, device=dev)
    torch.onnx.export(
        T0Export(t0_net).to(dev).eval(),
        (rs,),
        out_path,
        input_names=["roster_static"],
        output_names=["t0_ctx", "t0_slot"],
        dynamic_axes={"roster_static": {0: "b"}, "t0_ctx": {0: "b"}, "t0_slot": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )


def export_t0_onnx_folded(t0_net, t2, out_path, dev, folded=None):
    """Export folded `t0.onnx` (`T0ExportFolded`, CPU EP) emitting 2 f32 + 5 f16 static roster buffers."""
    t0_net.eval()
    t2.eval()
    b = 2
    d_unit = int(t0_net.d_unit)
    rs_dim = int(t0_net.roster_static_dim)
    per_side_necro = bool(t2.per_side_necro)
    rs = torch.zeros(b, MAX_ROSTER_SLOTS, rs_dim, dtype=torch.float32, device=dev)
    if per_side_necro:
        rn = torch.zeros(b, 2, d_unit, dtype=torch.float32, device=dev)
        args_in = (rs, rn)
        in_names = ["roster_static", "rnecro"]
        dyn_in = {"roster_static": {0: "b"}, "rnecro": {0: "b"}}
    else:
        args_in = (rs,)
        in_names = ["roster_static"]
        dyn_in = {"roster_static": {0: "b"}}
    torch.onnx.export(
        T0ExportFolded(t0_net, t2, folded=folded, per_side_necro=per_side_necro).to(dev).eval(),
        args_in,
        out_path,
        input_names=in_names,
        output_names=["t0_ctx", "t0_slot", "r_final48", "r_reinf48", "r_tbl16", "r_slot_fc", "r_stat_b"],
        dynamic_axes=dyn_in | {
            "t0_ctx": {0: "b"},
            "t0_slot": {0: "b"},
            "r_final48": {0: "b"},
            "r_reinf48": {0: "b"},
            "r_tbl16": {0: "b"},
            "r_slot_fc": {0: "b"},
            "r_stat_b": {0: "b"},
        },
        opset_version=17,
        dynamo=False,
    )


def export_tier2_onnx_arb(t2, c_trunk, out_path, dev):
    """Export legacy (unfolded) `tier2.onnx` for `arb24` with gather stride `row * CELLS * 67 + cell * 67 + slot`."""
    t2.eval()
    u, b, k = 8, 16, 24
    c = int(c_trunk)
    d = int(t2.d_unit)
    ns = int(t2.n_scalars)
    per_side_necro = bool(t2.per_side_necro)
    args_in = [
        torch.zeros(u, c, N, N, dtype=torch.float16, device=dev),
        torch.zeros(b, dtype=torch.int32, device=dev),
        torch.zeros(u, CELLS, dtype=torch.int32, device=dev),
        torch.zeros(u, CELLS, dtype=torch.int32, device=dev),
        torch.zeros(u, MAX_ROSTER_SLOTS, d, dtype=torch.float32, device=dev),
        torch.zeros(u, T0_CTX_DIM, dtype=torch.float32, device=dev),
        torch.zeros(u, MAX_ROSTER_SLOTS, T0_SLOT_DIM, dtype=torch.float32, device=dev),
        torch.zeros(b, CELLS, dtype=torch.int32, device=dev),
        torch.zeros(b, CELLS, dtype=torch.int32, device=dev),
        torch.zeros(b, MAX_ROSTER_SLOTS, 2, dtype=torch.float32, device=dev),
        torch.zeros(b, ns, dtype=torch.float32, device=dev),
        torch.zeros(b * k, dtype=torch.int32, device=dev),
    ]
    in_names = [
        "hs", "hidx", "uboard", "uterr", "utbl", "ut0_ctx", "ut0_slot",
        "nfinal", "nflags", "nreinf", "nscal", "kid",
    ]
    dyn = {
        "hs": {0: "u"},
        "hidx": {0: "b"},
        "uboard": {0: "u"},
        "uterr": {0: "u"},
        "utbl": {0: "u"},
        "ut0_ctx": {0: "u"},
        "ut0_slot": {0: "u"},
        "nfinal": {0: "b"},
        "nflags": {0: "b"},
        "nreinf": {0: "b"},
        "nscal": {0: "b"},
        "kid": {0: "t"},
        "logit": {0: "t"},
        "value": {0: "t"},
        "v2": {0: "b"},
        "energy": {0: "b"},
    }
    if per_side_necro:
        args_in.append(torch.zeros(u, 2, d, dtype=torch.float32, device=dev))
        in_names.append("unecro")
        dyn["unecro"] = {0: "u"}
    if getattr(t2, "spells_enabled", False):
        args_in.append(torch.zeros(u, CELLS, DUR_BYTES, dtype=torch.uint8, device=dev))
        args_in.append(torch.zeros(b, SPELL_CHANNELS, NUM_SPELLS, dtype=torch.uint8, device=dev))
        args_in.append(torch.zeros(b, CELLS, DUR_BYTES, dtype=torch.uint8, device=dev))
        in_names.extend(["udur", "nspell", "ndur"])
        dyn["udur"] = {0: "u"}
        dyn["nspell"] = {0: "b"}
        dyn["ndur"] = {0: "b"}
    torch.onnx.export(
        Tier2ExportArb(t2).to(dev).eval(),
        tuple(args_in),
        out_path,
        input_names=in_names,
        output_names=["logit", "value", "v2", "energy"],
        dynamic_axes=dyn,
        opset_version=17,
        dynamo=False,
    )


def export_tier2_onnx_arb_folded(t2, out_path, dev, folded=None):
    """Export `V3b` Folded + UltraSparse `tier2.onnx` for `arb24` (17 inputs, 4 outputs; ZERO new inputs for s22!)."""
    t2.eval()
    u, b, k = 8, 16, 24
    ch = int(t2.ch)
    ns = int(t2.n_scalars)
    d_pad = d_unit_pad_for(t2.d_unit)
    k_tot = b * k
    torch.onnx.export(
        Tier2ExportArbFolded(t2, folded=folded).to(dev).eval(),
        (
            torch.zeros(u, ch, N, N, dtype=torch.float16, device=dev),
            torch.zeros(u, 27, ch, dtype=torch.float16, device=dev),
            torch.zeros(u, MAX_ROSTER_SLOTS * 2, ch, dtype=torch.float16, device=dev),
            torch.zeros(u, MAX_ROSTER_SLOTS, d_pad, dtype=torch.float16, device=dev),
            torch.zeros(u, MAX_ROSTER_SLOTS, 32, dtype=torch.float16, device=dev),
            torch.zeros(u, MAX_ROSTER_SLOTS, 2, dtype=torch.float16, device=dev),
            torch.zeros(b, dtype=torch.int32, device=dev),
            torch.zeros(b, CELLS, dtype=torch.int32, device=dev),
            torch.zeros(b, CELLS, dtype=torch.int32, device=dev),
            torch.zeros(b, MAX_ROSTER_SLOTS, 2, dtype=torch.float32, device=dev),
            torch.zeros(b, ns, dtype=torch.float32, device=dev),
            torch.zeros(k_tot, dtype=torch.int32, device=dev),
            torch.zeros(k_tot, dtype=torch.int32, device=dev),
            torch.zeros(k_tot, dtype=torch.int32, device=dev),
            torch.zeros(k_tot, dtype=torch.float32, device=dev),
            torch.zeros(k_tot, dtype=torch.int32, device=dev),
            torch.zeros(k_tot, dtype=torch.float32, device=dev),
        ),
        out_path,
        input_names=[
            "yh_base", "ufinal48", "ureinf48", "utbl16", "uslot_fc", "ustat_b",
            "hidx", "nfinal", "nflags", "nreinf", "nscal",
            "k_slot", "k_src", "k_dst", "k_mv_scale", "k_sp_idx", "k_sp_mask",
        ],
        output_names=["logit", "value", "v2", "energy"],
        dynamic_axes={
            "yh_base": {0: "u"},
            "ufinal48": {0: "u"},
            "ureinf48": {0: "u"},
            "utbl16": {0: "u"},
            "uslot_fc": {0: "u"},
            "ustat_b": {0: "u"},
            "hidx": {0: "b"},
            "nfinal": {0: "b"},
            "nflags": {0: "b"},
            "nreinf": {0: "b"},
            "nscal": {0: "b"},
            "k_slot": {0: "t"},
            "k_src": {0: "t"},
            "k_dst": {0: "t"},
            "k_mv_scale": {0: "t"},
            "k_sp_idx": {0: "t"},
            "k_sp_mask": {0: "t"},
            "logit": {0: "t"},
            "value": {0: "t"},
            "v2": {0: "b"},
            "energy": {0: "b"},
        },
        opset_version=17,
        dynamo=False,
    )


def export_tier2_onnx_arb_compact(t2, out_path, dev, folded=None, include_ehead=False, k_pack_v2=False):
    """Export Wave-1 Compact Folded + UltraSparse `tier2.onnx` for `arb24`:
    8 inputs (`yh_base`, `ut0_pack`, `hidx`, `nfinal:u8`, `nflags:u8`, `nreinf:u8`, `nscal:f16`, `k_pack:i32`),
    or 10 inputs (+ `nspell:u8[B,4,46]`, `ndur:u8[B,CELLS,4]`) when `t2.spells_enabled`;
    2 outputs (`v2:f32[B]`, `kid_lv:f16[T,2]`) (or 3 with `energy` when `include_ehead=True`)."""
    t2.eval()
    u, b, k = 8, 16, 24
    ch = int(t2.ch)
    ns = int(t2.n_scalars)
    spells = bool(getattr(t2, "spells_enabled", False))
    k_tot = b * k
    p_dim = ut0_pack_dim(ch, d_unit=t2.d_unit)
    out_names = ["v2", "kid_lv", "energy"] if include_ehead else ["v2", "kid_lv"]
    args_in = [
        torch.zeros(u, ch, N, N, dtype=torch.float16, device=dev),
        torch.zeros(u, p_dim, dtype=torch.float16, device=dev),
        torch.zeros(b, dtype=torch.int32, device=dev),
        torch.zeros(b, CELLS, dtype=torch.uint8, device=dev),
        torch.zeros(b, CELLS, dtype=torch.uint8, device=dev),
        torch.zeros(b, MAX_ROSTER_SLOTS, 2, dtype=torch.uint8, device=dev),
        torch.zeros(b, ns, dtype=torch.float16, device=dev),
    ]
    in_names = ["yh_base", "ut0_pack", "hidx", "nfinal", "nflags", "nreinf", "nscal"]
    dyn = {
        "yh_base": {0: "u"},
        "ut0_pack": {0: "u"},
        "hidx": {0: "b"},
        "nfinal": {0: "b"},
        "nflags": {0: "b"},
        "nreinf": {0: "b"},
        "nscal": {0: "b"},
        "k_pack": {0: "t"},
        "v2": {0: "b"},
        "kid_lv": {0: "t"},
    }
    if spells:
        args_in.append(torch.zeros(b, SPELL_CHANNELS, NUM_SPELLS, dtype=torch.uint8, device=dev))
        args_in.append(torch.zeros(b, CELLS, DUR_BYTES, dtype=torch.uint8, device=dev))
        in_names.extend(["nspell", "ndur"])
        dyn["nspell"] = {0: "b"}
        dyn["ndur"] = {0: "b"}
    args_in.append(torch.zeros(k_tot, dtype=torch.int32, device=dev))
    in_names.append("k_pack")
    if include_ehead:
        dyn["energy"] = {0: "b"}
    torch.onnx.export(
        Tier2ExportArbCompact(t2, folded=folded, fp16_io=True, include_ehead=include_ehead, k_pack_v2=k_pack_v2).to(dev).eval(),
        tuple(args_in),
        out_path,
        input_names=in_names,
        output_names=out_names,
        dynamic_axes=dyn,
        opset_version=17,
        dynamo=False,
    )


def export_tier2_energy_onnx_arb_folded(t2, out_path, dev, folded=None):
    """Export split `tier2_energy.onnx` for zero-kid energy queries (`7` inputs, or `9` with `nspell`/`ndur`, `v2` + `energy` outputs)."""
    t2.eval()
    u, b = 8, 16
    ch = int(t2.ch)
    ns = int(t2.n_scalars)
    spells = bool(getattr(t2, "spells_enabled", False))
    p_dim = ut0_pack_dim(ch, d_unit=t2.d_unit)
    args_in = [
        torch.zeros(u, ch, N, N, dtype=torch.float16, device=dev),
        torch.zeros(u, p_dim, dtype=torch.float16, device=dev),
        torch.zeros(b, dtype=torch.int32, device=dev),
        torch.zeros(b, CELLS, dtype=torch.uint8, device=dev),
        torch.zeros(b, CELLS, dtype=torch.uint8, device=dev),
        torch.zeros(b, MAX_ROSTER_SLOTS, 2, dtype=torch.uint8, device=dev),
        torch.zeros(b, ns, dtype=torch.float16, device=dev),
    ]
    in_names = ["yh_base", "ut0_pack", "hidx", "nfinal", "nflags", "nreinf", "nscal"]
    dyn = {
        "yh_base": {0: "u"},
        "ut0_pack": {0: "u"},
        "hidx": {0: "b"},
        "nfinal": {0: "b"},
        "nflags": {0: "b"},
        "nreinf": {0: "b"},
        "nscal": {0: "b"},
        "v2": {0: "b"},
        "energy": {0: "b"},
    }
    if spells:
        args_in.append(torch.zeros(b, SPELL_CHANNELS, NUM_SPELLS, dtype=torch.uint8, device=dev))
        args_in.append(torch.zeros(b, CELLS, DUR_BYTES, dtype=torch.uint8, device=dev))
        in_names.extend(["nspell", "ndur"])
        dyn["nspell"] = {0: "b"}
        dyn["ndur"] = {0: "b"}
    torch.onnx.export(
        Tier2EnergyExportArbFolded(t2, folded=folded, fp16_io=True).to(dev).eval(),
        tuple(args_in),
        out_path,
        input_names=in_names,
        output_names=["v2", "energy"],
        dynamic_axes=dyn,
        opset_version=17,
        dynamo=False,
    )


T1_INT8_CAL_SAMPLES = 512
T1_INT8_PERCENTILE = 99.99
T1_INT8_TARGET_CH = 128


def find_t1_int8_target_convs(model, target_ch=T1_INT8_TARGET_CH):
    """Return `[(node_idx, node), ...]` for ONLY the `target_ch -> target_ch` 3x3 ResBlock convs
    inside `PosNetArb` (excluding stem/stem_base, SpellEncoder, rdur_proj, gpool-se 1x1 convs,
    yh_base 1x1 convs, T2 root 6x48 blocks, vhead/vhead_res, and ehead)."""
    from onnx import numpy_helper

    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    ch = int(target_ch)
    targets = []
    for idx, n in enumerate(model.graph.node):
        if n.op_type != "Conv" or len(n.input) < 2:
            continue
        w = inits.get(n.input[1])
        if w is None or w.ndim != 4 or w.shape != (ch, ch, 3, 3):
            continue
        nm = n.name or ""
        if any(
            skip in nm
            for skip in (
                "/stem/",
                "/stem_base/",
                "/rdur_proj/",
                "/spell_enc/",
                "/t2_spell_enc/",
                "/ehead/",
                "/vhead_res/",
                "/head/",
                "/c1_1/",
                "/c2_1/",
            )
        ):
            continue
        targets.append((idx, n))
    return targets


def sample_t1_cal_inputs_from_set(t0_net, xs1, n_samples=T1_INT8_CAL_SAMPLES, seed=20261208, n_scalars=None):
    """Sample up to `n_samples` real `arb24` T1 positions from an `ArbT1Set` and run `t0_net`
    in eval FP32 to build the exact `tier1.onnx` input dict of CPU numpy arrays (including `rnecro`)."""
    n_avail = len(xs1)
    if n_avail == 0:
        raise ValueError("--t1-int8 requires at least 1 T1 calibration record")
    k = min(n_avail, int(n_samples))
    rng = np.random.default_rng(seed)
    sel = rng.choice(n_avail, size=k, replace=False)
    sel_t = torch.from_numpy(sel.astype(np.int64)).to(xs1.rids.device)
    was_train = t0_net.training
    t0_net.eval()
    cols = {name: [] for name in ("rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx", "rnecro")}
    want_spells = bool(xs1.has_spells) or (n_scalars is not None and int(n_scalars) == N_GLOBAL_SCALARS_S50)
    if want_spells:
        cols["rspell"] = []
        cols["rdur"] = []
    try:
        with torch.no_grad(), _fp32():
            for s in range(0, k, 256):
                sl_t = sel_t[s : s + 256]
                rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, sl_t)
                if n_scalars is not None and rs.shape[1] != int(n_scalars):
                    rs_np = rs.cpu().numpy().astype(np.float32, copy=False)
                    rids_np = xs1.rids[sl_t].cpu().numpy()
                    pad14 = xs1.bank.necro_sel_pad_numpy()[rids_np] if int(n_scalars) in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50) else None
                    rs_np = convert_arb_scalars(rs_np, int(n_scalars), necro_sel_pad=pad14)
                else:
                    rs_np = rs.cpu().numpy().astype(np.float32, copy=False)
                cols["rboard"].append(rb.cpu().numpy().astype(np.int32, copy=False))
                cols["rterr"].append(rt.cpu().numpy().astype(np.int32, copy=False))
                cols["rscal"].append(rs_np)
                cols["rreinf"].append(rr.cpu().numpy().astype(np.float32, copy=False))
                cols["rtbl"].append(rtbl.cpu().numpy().astype(np.float32, copy=False))
                cols["rt0_ctx"].append(rt0_ctx.cpu().numpy().astype(np.float32, copy=False))
                cols["rnecro"].append(rnecro.cpu().numpy().astype(np.float32, copy=False))
                if want_spells:
                    rsp, rdr = xs1.batch_spell_inputs(sl_t)
                    if rsp is not None:
                        cols["rspell"].append(rsp.cpu().numpy().astype(np.uint8, copy=False))
                        cols["rdur"].append(rdr.cpu().numpy().astype(np.uint8, copy=False))
                    else:
                        cols["rspell"].append(np.zeros((len(sl_t), SPELL_CHANNELS, NUM_SPELLS), dtype=np.uint8))
                        cols["rdur"].append(np.zeros((len(sl_t), CELLS, DUR_BYTES), dtype=np.uint8))
    finally:
        t0_net.train(was_train)
    return {name: np.ascontiguousarray(np.concatenate(parts, axis=0)) for name, parts in cols.items()}


def load_t1_cal_inputs(
    t0_net, data_dirs, n_samples=T1_INT8_CAL_SAMPLES, n_eval=0, seed=20261208, dev="cpu", n_scalars=N_GLOBAL_SCALARS
):
    """Load real `arb24` T1 (`MSTA`, `stage == 0`) records from `data_dirs`, run `t0_net` in eval FP32,
    and return `cal_inputs` (or `(cal_inputs, eval_inputs, eval_is_disjoint)` when `n_eval > 0`)."""
    dirs = [data_dirs] if isinstance(data_dirs, str) else list(data_dirs)
    d_unit = int(t0_net.d_unit)
    ns = int(n_scalars)
    bank = RosterBank(d_unit=d_unit)
    recs, rids, _ = load_t1_arb(dirs, bank, n_scalars=ns)
    if len(recs):
        keep = np.isin(recs["stage"], (0, 3))
        recs = recs[keep]
        rids = rids[keep]
    n_avail = len(recs)
    if n_avail == 0:
        raise ValueError(f"--t1-int8 calibration found 0 stage-0/3 T1 records in {dirs}")

    rng = np.random.default_rng(seed)
    n_cal = min(n_avail, int(n_samples))
    perm = rng.permutation(n_avail)
    cal_idx = perm[:n_cal]
    stat_np = bank.static_numpy()
    necro_np = bank.necro_numpy()

    def _pack(idxs):
        sub = recs[idxs]
        rs = stat_np[rids[idxs]]  # [M, 24, d_unit + 2] float32
        rn = necro_np[rids[idxs]]  # [M, 2, d_unit] float32
        was_train = t0_net.training
        t0_net.eval()
        ctx_parts = []
        try:
            with torch.no_grad(), _fp32():
                for s in range(0, len(idxs), 256):
                    rs_t = torch.from_numpy(np.ascontiguousarray(rs[s : s + 256], dtype=np.float32)).to(dev)
                    t0_ctx, _ = t0_net(rs_t)
                    ctx_parts.append(t0_ctx.cpu().numpy().astype(np.float32, copy=False))
        finally:
            t0_net.train(was_train)
        out_d = {
            "rboard": np.ascontiguousarray(sub["rboard"], dtype=np.int32),
            "rterr": np.ascontiguousarray(sub["rterr"], dtype=np.int32),
            "rscal": np.ascontiguousarray(sub["rscal"], dtype=np.float32),
            "rreinf": np.ascontiguousarray(sub["rreinf"], dtype=np.float32),
            "rtbl": np.ascontiguousarray(rs[:, :, :d_unit], dtype=np.float32),
            "rt0_ctx": np.ascontiguousarray(np.concatenate(ctx_parts, axis=0), dtype=np.float32),
            "rnecro": np.ascontiguousarray(rn, dtype=np.float32),
        }
        if "rspell" in sub.dtype.names:
            out_d["rspell"] = np.ascontiguousarray(sub["rspell"], dtype=np.uint8)
            out_d["rdur"] = np.ascontiguousarray(sub["rdur"], dtype=np.uint8)
        return out_d

    cal_inputs = _pack(cal_idx)
    if int(n_eval) <= 0:
        return cal_inputs
    if n_avail > n_cal:
        ev_idx = perm[n_cal : n_cal + min(int(n_eval), n_avail - n_cal)]
        return cal_inputs, _pack(ev_idx), True
    ev_idx = cal_idx[: min(int(n_eval), n_cal)]
    return cal_inputs, _pack(ev_idx), False


def quantize_t1_onnx_int8_qdq(
    src_onnx,
    dst_onnx,
    cal_inputs,
    target_ch=T1_INT8_TARGET_CH,
    percentile=T1_INT8_PERCENTILE,
    batch_size=256,
    ort_threads=0,
):
    """Insert opset-17 symmetric INT8 Q/DQ (`QuantizeLinear` + `DequantizeLinear`) ONLY on
    `PosNetArb`'s `target_ch -> target_ch` 3x3 ResBlock convs (`t1_lc_int8_128only` recipe).

    - Per-channel (axis=0) symmetric INT8 weights
    - Per-tensor symmetric INT8 activations calibrated at `percentile` (default 99.99%) on `cal_inputs`
    - Keeps stem, gpool-se, yh_base, T2 root 6x48 blocks, and vhead untouched in pure FP16/FP32.
    - Runs ORT calibration on CPU EP so live GPU memory is never touched.
    """
    import tempfile
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    m = onnx.load(src_onnx)
    targets = find_t1_int8_target_convs(m, target_ch=target_ch)
    if not targets:
        raise ValueError(
            f"--t1-int8 found 0 target {target_ch}->{target_ch} 3x3 PosNetArb Conv nodes in {src_onnx}"
        )
    target_idx_set = {idx for idx, _ in targets}
    tap_names = sorted({n.input[0] for _, n in targets})

    # Calibrate exact activation percentile scales on CPU ORT
    m_tap = copy.deepcopy(m)
    orig_outs = {o.name for o in m_tap.graph.output}
    for tn in tap_names:
        if tn not in orig_outs:
            m_tap.graph.output.append(helper.make_tensor_value_info(tn, TensorProto.FLOAT, None))

    n_cal = int(len(cal_inputs["rboard"]))
    if n_cal == 0:
        raise ValueError("--t1-int8 calibration requires non-empty cal_inputs")

    pcts = {tn: [] for tn in tap_names}
    with tempfile.TemporaryDirectory() as td:
        tap_path = os.path.join(td, "_t1_cal_tap.onnx")
        onnx.save(m_tap, tap_path)
        so = ort.SessionOptions()
        if ort_threads > 0:
            so.intra_op_num_threads = int(ort_threads)
            so.inter_op_num_threads = 1
        sess = ort.InferenceSession(tap_path, so, providers=["CPUExecutionProvider"])
        in_names = [i.name for i in sess.get_inputs()]
        bs = max(1, int(batch_size))
        for s in range(0, n_cal, bs):
            feed = {k: cal_inputs[k][s : s + bs] for k in in_names}
            outs = sess.run(tap_names, feed)
            for tn, arr in zip(tap_names, outs):
                a = np.abs(arr.astype(np.float32, copy=False)).ravel()
                pcts[tn].append(float(np.percentile(a, percentile)))
        del sess

    act_scales = {tn: max(max(vals), 1e-6) for tn, vals in pcts.items()}

    # Insert opset-17 INT8 Q/DQ nodes ONLY on target_idx_set Conv nodes
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    qmax = 127.0
    new_nodes = []
    new_inits = []
    q_idx = 0
    for idx, n in enumerate(m.graph.node):
        if idx not in target_idx_set:
            new_nodes.append(n)
            continue
        x_name = n.input[0]
        w_name = n.input[1]
        w = inits[w_name].astype(np.float32, copy=False)
        c_out = int(w.shape[0])
        tag = f"t1_i8_qdq_{q_idx}"
        q_idx += 1

        # Per-tensor symmetric INT8 activation Q -> DQ
        x_scale = np.array(max(act_scales[x_name] / qmax, 1e-6), dtype=np.float32)
        xs_n, xz_n, xq_n, xdq_n = f"{tag}_xs", f"{tag}_xz", f"{tag}_xq", f"{tag}_xdq"
        new_inits.append(numpy_helper.from_array(x_scale, name=xs_n))
        new_inits.append(numpy_helper.from_array(np.zeros((), dtype=np.int8), name=xz_n))
        new_nodes.append(helper.make_node("QuantizeLinear", [x_name, xs_n, xz_n], [xq_n], name=f"{tag}_x_q"))
        new_nodes.append(helper.make_node("DequantizeLinear", [xq_n, xs_n, xz_n], [xdq_n], name=f"{tag}_x_dq"))

        # Per-channel (axis=0) symmetric INT8 weight Q -> DQ
        w_max = np.maximum(np.abs(w).reshape(c_out, -1).max(axis=1), 1e-7)
        w_scale = (w_max / qmax).astype(np.float32)
        ws_n, wz_n, wq_n, wdq_n = f"{tag}_ws", f"{tag}_wz", f"{tag}_wq", f"{tag}_wdq"
        new_inits.append(numpy_helper.from_array(w_scale, name=ws_n))
        new_inits.append(numpy_helper.from_array(np.zeros((c_out,), dtype=np.int8), name=wz_n))
        new_nodes.append(helper.make_node("QuantizeLinear", [w_name, ws_n, wz_n], [wq_n], name=f"{tag}_w_q", axis=0))
        new_nodes.append(helper.make_node("DequantizeLinear", [wq_n, ws_n, wz_n], [wdq_n], name=f"{tag}_w_dq", axis=0))

        n_copy = copy.deepcopy(n)
        n_copy.input[0] = xdq_n
        n_copy.input[1] = wdq_n
        new_nodes.append(n_copy)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    m.graph.initializer.extend(new_inits)

    # Verify zero UINT8 initializers (TRT 10.x rejects uint8 Q/DQ weights) and valid ONNX graph.
    u8_inits = [t.name for t in m.graph.initializer if t.data_type == TensorProto.UINT8]
    if u8_inits:
        raise RuntimeError(
            f"--t1-int8 produced {len(u8_inits)} unexpected uint8 initializers (e.g. {u8_inits[:4]})"
        )
    onnx.checker.check_model(m)

    dst_abs = os.path.abspath(dst_onnx)
    dst_dir = os.path.dirname(dst_abs)
    os.makedirs(dst_dir, exist_ok=True)
    fd, tmp_out = tempfile.mkstemp(prefix=".t1_int8_", suffix=".onnx", dir=dst_dir)
    os.close(fd)
    try:
        onnx.save(m, tmp_out)
        os.replace(tmp_out, dst_abs)
    except Exception:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise

    return {
        "n_convs": len(targets),
        "n_cal": n_cal,
        "target_ch": int(target_ch),
        "percentile": float(percentile),
        "uint8_init": len(u8_inits),
    }


def _check_onnx_no_uint8_init(path):
    """Verify ONNX graph validity (`onnx.checker.check_model`) and `uint8_init == 0` (TRT-10 UINT8 rule)."""
    import onnx
    from onnx import TensorProto

    m = onnx.load(path)
    u8_inits = [t.name for t in m.graph.initializer if t.data_type == TensorProto.UINT8]
    if u8_inits:
        raise RuntimeError(
            f"{os.path.basename(path)} contains {len(u8_inits)} unexpected uint8 initializer(s) (e.g. {u8_inits[:4]})"
        )
    onnx.checker.check_model(m)


def export_onnx_arb(
    t0_net,
    trunk,
    t2,
    out,
    dev,
    value_prior_tau=0.0,
    t1_node=False,
    t1_trunk=False,
    folded=True,
    t1_int8=False,
    t1_cal_inputs=None,
    compact=True,
    split_ehead=True,
    t1_split_world=None,
    k_pack_v2=None,
):
    """Export `t0.onnx`, `tier1.onnx` (or `tier1_board.onnx` + `tier1_world_head.onnx` when `t1_split_world=True`),
    `tier2.onnx`, (optional `tier2_energy.onnx`), and `lattice.json` for `arb24`.
    Defaults to lossless Wave-1 Compact Folded + UltraSparse + Lever C fused 4D gpool-se + split `tier2_energy.onnx`
    (`folded=True`, `compact=True`, `split_ehead=True`). Pass `compact=False` for legacy 17-input V3b `tier2.onnx`.
    When `t1_int8=True`, quantizes ONLY `PosNetArb`'s `128->128` 3x3 convs in `tier1.onnx` (or `tier1_board.onnx`)
    via opset-17 INT8 Q/DQ calibrated on `t1_cal_inputs` and writes `"t1_int8": true` into `lattice.json`."""
    if t1_int8:
        if not folded:
            raise ValueError("--t1-int8 requires folded=True")
        if t1_cal_inputs is None:
            raise ValueError("--t1-int8 requires t1_cal_inputs (real arb24 T1 calibration positions)")
    trunk_split = bool(getattr(trunk.net, "t1_split_world", False))
    if t1_split_world is None:
        t1_split_world = trunk_split
    else:
        t1_split_world = bool(t1_split_world)
        assert t1_split_world == trunk_split, (
            f"export_onnx_arb t1_split_world={t1_split_world} disagrees with trunk.net.t1_split_world={trunk_split}"
        )
    t0_net.eval()
    trunk.eval()
    t2.eval()
    d_unit = int(t0_net.d_unit)
    assert int(trunk.net.d_unit) == d_unit and int(t2.d_unit) == d_unit, (
        d_unit, trunk.net.d_unit, t2.d_unit
    )
    n_global_scalars, per_side_necro = resolve_arb_scalar_cfg(t2.n_scalars, t2.per_side_necro)
    assert int(trunk.net.n_scalars) == n_global_scalars and bool(trunk.net.per_side_necro) == per_side_necro, (
        trunk.net.n_scalars, trunk.net.per_side_necro, n_global_scalars, per_side_necro
    )
    lv_slots = resolve_arb_lv_slots(n_global_scalars, int(t2.kid.out_channels // 2))
    spells_enabled = (n_global_scalars == N_GLOBAL_SCALARS_S50 and lv_slots >= LV_SLOTS_SPELLS_K98)
    world_rspell_channels = int(getattr(t2, "world_rspell_channels", SPELL_CHANNELS)) if spells_enabled else SPELL_CHANNELS
    if world_rspell_channels == SPELL_WORLD_CHANNELS:
        assert t1_split_world, (
            "export_onnx_arb(world_rspell_channels=5) requires t1_split_world=True "
            "(monolithic tier1.onnx with 5-ch rspell is disallowed; mirrors Rust lattice_ort.rs)"
        )
        assert not t1_trunk, "--world-rspell-channels 5 is incompatible with --t1-trunk (trunk is strictly 4-ch mover-observable)"
    if spells_enabled and not t1_split_world and getattr(trunk.net, "spell_enc", None) is not None:
        assert int(trunk.net.spell_enc.spell_channels) == SPELL_CHANNELS, (
            f"PosNetArb.spell_enc must stay strictly 4-ch mover-observable, got {trunk.net.spell_enc.spell_channels}"
        )
    if k_pack_v2 is None:
        k_pack_v2 = (lv_slots >= LV_SLOTS_SPELLS_K108)
    else:
        k_pack_v2 = bool(k_pack_v2)
    if t1_split_world:
        assert not (t1_split_world and t1_trunk), "--t1-split-world is incompatible with --t1-trunk"
        assert spells_enabled, "--t1-split-world requires spells_enabled=True"
        assert folded and compact, "--t1-split-world requires folded=True and compact=True"
    adv_necro_sel = (
        n_global_scalars in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50)
        and lv_slots in (LV_SLOTS_ARB_K73,) + SPELL_LV_SLOTS
    )
    d_pad = d_unit_pad_for(d_unit)
    flags_dim = int(getattr(t2, "flags_dim", FLAGS_DIM_LEGACY))
    dur_feat_dim = int(getattr(t2, "dur_feat_dim", DUR_FEAT_DIM))
    c = trunk.net.stem[0].out_channels
    b = 16
    t1_path = os.path.join(out, "tier1.onnx")
    t1_board_path = os.path.join(out, "tier1_board.onnx")
    t1_world_path = os.path.join(out, "tier1_world_head.onnx")
    t0_path_out = os.path.join(out, "t0.onnx")
    t2_path_out = os.path.join(out, "tier2.onnx")
    t2e_path = os.path.join(out, "tier2_energy.onnx")
    eff_compact = bool(folded and compact)
    eff_split_ehead = bool(eff_compact and split_ehead)
    if t1_split_world:
        u = 8
        t1b_inputs = (
            torch.zeros(u, CELLS, dtype=torch.int32, device=dev),
            torch.zeros(u, CELLS, dtype=torch.int32, device=dev),
            torch.zeros(u, n_global_scalars, dtype=torch.float32, device=dev),
            torch.zeros(u, MAX_ROSTER_SLOTS, 2, dtype=torch.float32, device=dev),
            torch.zeros(u, MAX_ROSTER_SLOTS, d_unit, dtype=torch.float32, device=dev),
            torch.zeros(u, T0_CTX_DIM, dtype=torch.float32, device=dev),
            torch.zeros(u, 2, d_unit, dtype=torch.float32, device=dev),
            torch.zeros(u, CELLS, DUR_BYTES, dtype=torch.uint8, device=dev),
        )
        t1b_in_names = ["rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx", "rnecro", "rdur"]
        t1b_dyn = {name: {0: "u"} for name in t1b_in_names}
        t1b_dyn["h"] = {0: "u"}
        t1b_dyn["r_bias_pub"] = {0: "u"}
        t1w_inputs = (
            torch.zeros(u, int(t2.ch), N, N, dtype=torch.float16, device=dev),
            torch.zeros(u, int(t2.ch), dtype=torch.float32, device=dev),
            (torch.arange(b, dtype=torch.int32, device=dev) % u),
            torch.zeros(b, world_rspell_channels, NUM_SPELLS, dtype=torch.uint8, device=dev),
        )
        t1w_in_names = ["h_pub", "r_bias_pub", "pub_idx", "rspell"]
        t1w_dyn = {
            "h_pub": {0: "u"},
            "r_bias_pub": {0: "u"},
            "pub_idx": {0: "b"},
            "rspell": {0: "b"},
            "v1": {0: "b"},
        }
        f_w = fold_t2_arb_weights(t2)
        export_t0_onnx_folded(t0_net, t2, t0_path_out, dev, folded=f_w)
        t1b_mod = Tier1BoardExportArbFolded(trunk, t2, folded=f_w).to(dev).eval()
        torch.onnx.export(
            t1b_mod,
            t1b_inputs,
            t1_board_path,
            input_names=t1b_in_names,
            output_names=["h", "r_bias_pub"],
            dynamic_axes=t1b_dyn,
            opset_version=17,
            dynamo=False,
        )
        if t1_int8:
            qinfo = quantize_t1_onnx_int8_qdq(t1_board_path, t1_board_path, t1_cal_inputs, target_ch=int(c))
            print(
                f"t1_int8 (split-world): quantized {qinfo['n_convs']} PosNetArb {qinfo['target_ch']}->{qinfo['target_ch']} 3x3 convs "
                f"in tier1_board.onnx (opset 17 INT8 Q/DQ, uint8_init={qinfo['uint8_init']}, {qinfo['n_cal']} cal samples @ p{qinfo['percentile']})"
            )
        t1w_mod = Tier1WorldHeadExportArbFolded(t2, pos_value=not t1_node, folded=f_w).to(dev).eval()
        torch.onnx.export(
            t1w_mod,
            t1w_inputs,
            t1_world_path,
            input_names=t1w_in_names,
            output_names=["v1"],
            dynamic_axes=t1w_dyn,
            opset_version=17,
            dynamo=False,
        )
        if os.path.exists(t1_path):
            os.remove(t1_path)
        export_tier2_onnx_arb_compact(
            t2, t2_path_out, dev, folded=f_w, include_ehead=not eff_split_ehead, k_pack_v2=k_pack_v2
        )
        checked_paths = [t0_path_out, t1_board_path, t1_world_path, t2_path_out]
        if eff_split_ehead:
            export_tier2_energy_onnx_arb_folded(t2, t2e_path, dev, folded=f_w)
            checked_paths.append(t2e_path)
        elif os.path.exists(t2e_path):
            os.remove(t2e_path)
        for p_chk in checked_paths:
            _check_onnx_no_uint8_init(p_chk)
    else:
        t1_inputs = [
            torch.zeros(b, CELLS, dtype=torch.int32, device=dev),
            torch.zeros(b, CELLS, dtype=torch.int32, device=dev),
            torch.zeros(b, n_global_scalars, dtype=torch.float32, device=dev),
            torch.zeros(b, MAX_ROSTER_SLOTS, 2, dtype=torch.float32, device=dev),
            torch.zeros(b, MAX_ROSTER_SLOTS, d_unit, dtype=torch.float32, device=dev),
            torch.zeros(b, T0_CTX_DIM, dtype=torch.float32, device=dev),
        ]
        t1_in_names = ["rboard", "rterr", "rscal", "rreinf", "rtbl", "rt0_ctx"]
        t1_dyn = {
            "rboard": {0: "b"},
            "rterr": {0: "b"},
            "rscal": {0: "b"},
            "rreinf": {0: "b"},
            "rtbl": {0: "b"},
            "rt0_ctx": {0: "b"},
            "v1": {0: "b"},
            "h": {0: "b"},
        }
        if per_side_necro:
            t1_inputs.append(torch.zeros(b, 2, d_unit, dtype=torch.float32, device=dev))
            t1_in_names.append("rnecro")
            t1_dyn["rnecro"] = {0: "b"}
        if spells_enabled:
            t1_inputs.append(torch.zeros(b, world_rspell_channels, NUM_SPELLS, dtype=torch.uint8, device=dev))
            t1_inputs.append(torch.zeros(b, CELLS, DUR_BYTES, dtype=torch.uint8, device=dev))
            t1_in_names.extend(["rspell", "rdur"])
            t1_dyn["rspell"] = {0: "b"}
            t1_dyn["rdur"] = {0: "b"}
        t1_inputs = tuple(t1_inputs)
        for stale_p in (t1_board_path, t1_world_path):
            if os.path.exists(stale_p):
                os.remove(stale_p)
        if folded:
            f_w = fold_t2_arb_weights(t2)
            export_t0_onnx_folded(t0_net, t2, t0_path_out, dev, folded=f_w)
            t1_mod = Tier1ExportArbFolded(
                trunk, t2, use_t2_value=not t1_trunk, pos_value=not t1_node, folded=f_w
            ).to(dev).eval()
            torch.onnx.export(
                t1_mod,
                t1_inputs,
                t1_path,
                input_names=t1_in_names,
                output_names=["v1", "h"],
                dynamic_axes=t1_dyn,
                opset_version=17,
                dynamo=False,
            )
            if t1_int8:
                # Note: Ada sm_89 FP8 (`FLOAT8E4M3FN` opset 19/21 Q/DQ) is intentionally not wired:
                # ORT 1.26.0's TensorRT EP exposes neither `trt_fp8_enable` nor `kSTRONGLY_TYPED`,
                # so TRT 10.13 emits 160 strongly-typed warnings, breaks Conv+Add+ReLU fusion, and
                # runs 0.76-0.81x slower than FP16, whereas INT8 Q/DQ fuses all 20/20 ResBlock convs
                # onto native `sm86_xmma_fprop_implicit_gemm_..._i8f16_i8i32` INT8 Tensor Core tactics.
                qinfo = quantize_t1_onnx_int8_qdq(t1_path, t1_path, t1_cal_inputs, target_ch=int(c))
                print(
                    f"t1_int8: quantized {qinfo['n_convs']} PosNetArb {qinfo['target_ch']}->{qinfo['target_ch']} 3x3 convs "
                    f"(opset 17 INT8 Q/DQ, uint8_init={qinfo['uint8_init']}, {qinfo['n_cal']} cal samples @ p{qinfo['percentile']})"
                )
            if eff_compact:
                export_tier2_onnx_arb_compact(
                    t2, t2_path_out, dev, folded=f_w, include_ehead=not eff_split_ehead, k_pack_v2=k_pack_v2
                )
                if eff_split_ehead:
                    export_tier2_energy_onnx_arb_folded(t2, t2e_path, dev, folded=f_w)
                elif os.path.exists(t2e_path):
                    os.remove(t2e_path)
            else:
                export_tier2_onnx_arb_folded(t2, t2_path_out, dev, folded=f_w)
                if os.path.exists(t2e_path):
                    os.remove(t2e_path)
        else:
            export_t0_onnx(t0_net, t0_path_out, dev)
            torch.onnx.export(
                Tier1ExportArb(trunk, None if t1_trunk else t2, pos_value=not t1_node).to(dev).eval(),
                t1_inputs,
                t1_path,
                input_names=t1_in_names,
                output_names=["v1", "h"],
                dynamic_axes=t1_dyn,
                opset_version=17,
                dynamo=False,
            )
            export_tier2_onnx_arb(t2, c, t2_path_out, dev)
            if os.path.exists(t2e_path):
                os.remove(t2e_path)
    meta = {
        "c_trunk": int(c),
        "trunk_gather": True,
        "arb_roster": True,
        "t0_ctx_dim": T0_CTX_DIM,
        "t0_slot_dim": T0_SLOT_DIM,
        "lv_slots": lv_slots,
        "n_global_scalars": int(n_global_scalars),
        "per_side_necro": bool(per_side_necro),
        "d_unit": int(d_unit),
        "d_unit_pad": int(d_pad),
        "max_roster_slots": MAX_ROSTER_SLOTS,
        "max_kids": ARB_MAX_KIDS,
        "lview": True,
        "lview_v2": True,
        "t1_split_world": bool(t1_split_world),
    }
    if adv_necro_sel:
        meta["adv_necro_sel"] = True
    if spells_enabled:
        meta["spells_enabled"] = True
        meta["num_spells"] = NUM_SPELLS
        meta["dur_feat_dim"] = int(dur_feat_dim)
        meta["world_rspell_channels"] = int(world_rspell_channels)
    if flags_dim != FLAGS_DIM_LEGACY or spells_enabled:
        meta["flags_dim"] = int(flags_dim)
    if folded:
        meta["arb_folded"] = True
        meta["c_hs"] = int(t2.ch)
        meta["d_unit_pad"] = int(d_pad)
    if eff_compact:
        meta["arb_compact"] = True
        meta["split_ehead"] = bool(eff_split_ehead)
        meta["ut0_pack_dim"] = ut0_pack_dim(int(t2.ch), d_unit=d_unit)
        if k_pack_v2:
            meta["k_pack_v2"] = True
    if t1_int8:
        meta["t1_int8"] = True
    if value_prior_tau > 0:
        meta["value_prior_tau"] = value_prior_tau
    with open(os.path.join(out, "lattice.json"), "w") as f:
        json.dump(meta, f)


def has_arb_roster(path):
    """Detect whether a checkpoint file or dir is an `arb24` model."""
    if not path:
        return False
    d = path if os.path.isdir(path) else os.path.dirname(path)
    if d and os.path.isdir(d):
        for fn in ("lattice.json", "meta.json"):
            jp = os.path.join(d, fn)
            if os.path.exists(jp):
                with open(jp) as f:
                    if json.load(f).get("arb_roster"):
                        return True
    if os.path.isfile(path):
        shapes = _sd_shapes(path)
        if "t0_film.weight" in shapes or "spawn_gather.slot_fc.weight" in shapes or "slot_pos" in shapes:
            return True
    return False


def resolve_t0_path(t0_arg="", init_arg="", t1_arg=""):
    """Resolve `t0.pt` path: explicit `--t0` first, else auto-discover `dirname(--init)/t0.pt`
    then `dirname(--t1)/t0.pt` (Carbon #1234 #8)."""
    if t0_arg:
        return t0_arg
    for cand_base in (init_arg, t1_arg):
        if cand_base:
            d = cand_base if os.path.isdir(cand_base) else os.path.dirname(cand_base)
            cand = os.path.join(d, "t0.pt")
            if os.path.exists(cand):
                return cand
    return ""


def build_t1_arb(
    arch, hex_planes=False, rich_head=False, pos_tf=0, d_unit=D_UNIT,
    n_global_scalars=N_GLOBAL_SCALARS, per_side_necro=None, dur_feat_dim=None,
    t1_split_world=False, world_rspell_channels=SPELL_CHANNELS,
):
    body = arch[4:] if arch.startswith("pos:") else arch[4:] if arch.startswith("res:") else arch
    ch, blocks, heads = parse_arch(body)
    return PosNetArb(
        ch, blocks, hex_planes=hex_planes, rich_head=rich_head, pos_tf=pos_tf, heads=heads,
        d_unit=d_unit, n_global_scalars=n_global_scalars, per_side_necro=per_side_necro,
        dur_feat_dim=dur_feat_dim, t1_split_world=t1_split_world,
        world_rspell_channels=world_rspell_channels,
    )


def _fp32():
    return torch.amp.autocast("cuda", enabled=False)


def group_log_softmax(logit, group, n_groups):
    """log-softmax of `logit` within each group id (always in fp32)."""
    with _fp32():
        logit = logit.float()
        m = torch.full((n_groups,), -1e30, device=logit.device, dtype=torch.float32).scatter_reduce(0, group, logit, "amax")
        e = torch.exp(logit - m[group])
        s = torch.zeros(n_groups, device=logit.device, dtype=torch.float32).index_add_(0, group, e)
        return logit - m[group] - torch.log(s[group])


class HostCol:
    """A per-kid column kept in pinned host memory: indexing with a device index tensor gathers on the host and
    moves the rows to the device (a batch's ~13k kids), so large-tree data (40M+ kids) leaves the VRAM free."""

    def __init__(self, a, dev):
        self.a = torch.from_numpy(np.ascontiguousarray(a)).pin_memory() if torch.cuda.is_available() else torch.from_numpy(np.ascontiguousarray(a))
        self.dev = dev

    def __getitem__(self, idx):
        return self.a[idx.cpu()].to(self.dev, non_blocking=True)


KIDS_HOST_MIN = int(os.environ.get("KIDS_HOST_MIN", 20_000_000))  # more kids than this: kid columns on the host


class T2Set:
    """Records and kids on the device, with CSR offsets (kid columns on the host beyond KIDS_HOST_MIN kids)."""

    def __init__(self, recs, kids, dev, all_visit_targets=False, slots=SLOTS):
        slots = int(slots)
        self.slots = slots
        if len(kids):
            slot_arr = kids["slot"]
            if slots == LV_SLOTS_V46 and bool((slot_arr >= LV_SLOTS_V46).any()):
                if bool((slot_arr >= LV_SLOTS).any()):
                    bad = int(slot_arr.max())
                    raise ValueError(f"T2Set: kid slot {bad} out of range for slots={slots} (max valid {LV_SLOTS - 1})")
                keep = slot_arr < LV_SLOTS_V46
                nk_orig = recs["kids"].astype(np.int64)
                rec_of = np.repeat(np.arange(len(recs), dtype=np.int64), nk_orig)
                nk_new = np.bincount(rec_of[keep], minlength=len(recs)).astype(recs["kids"].dtype)
                n_dropped = int((~keep).sum())
                recs = recs.copy()
                recs["kids"] = nk_new
                kids = kids[keep]
                print(f"T2Set: filtered {n_dropped} exile kid(s) (slot=={LV_EXILE_SLOT}) for slots={slots}")
            elif bool((slot_arr >= slots).any()):
                bad = int(slot_arr.max())
                raise ValueError(f"T2Set: kid slot {bad} out of range for slots={slots}")
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(dev)
        host = len(kids) > KIDS_HOST_MIN
        tk = (lambda a, dt=None: HostCol(np.ascontiguousarray(a, dtype=dt), dev)) if host else t
        if host:
            print(f"T2Set: {len(kids)} kids > {KIDS_HOST_MIN}: kid columns in pinned host memory")
        self.ract = t(recs["ract"].view(np.int16))
        self.rn = t(recs["rn"])
        _mask_inactive_(self.ract, self.rn)
        self.rscal = t(recs["rscal"], np.float32)
        self.nact = t(recs["nact"].view(np.int16))
        self.nn = t(recs["nn"])
        _mask_inactive_(self.nact, self.nn)
        self.nscal = t(recs["nscal"], np.float32)
        self.q = t(recs["q"], np.float32)
        self.rec_n = t(recs["n"], np.float32)
        self.nkids = t(recs["kids"], np.int64)
        self.off = torch.cumsum(self.nkids, 0) - self.nkids
        # Per-kid indices as int32 (widened per batch): large-tree data has 40M+ kids (2026-10-26: int64 OOMed).
        self.kflat = tk(kids["cell"].astype(np.int32) * slots + kids["slot"].astype(np.int32))
        self.kcell = tk(kids["cell"], np.int32)
        self.kn = tk(kids["n"], np.float32)
        self.kq = tk(kids["q"], np.float32)
        # Value targets: sink-return means only (unless the older all-visit
        # values are asked for); records without one train the priors only.
        ok = (recs["sink"] == 1) | all_visit_targets
        self.qok = t(ok & (recs["q"] >= 0))
        kqok = np.repeat(ok, recs["kids"].astype(np.int64)) & (kids["q"] >= 0)
        self.kqok_frac = float(kqok.mean()) if len(kqok) else 0.0
        self.kqok = tk(kqok)
        self.stage = recs["stage"]
        self.stage_t = t(recs["stage"], np.uint8)
        self.n = len(recs)
        if slots in VALID_LV_SLOTS:
            # The old (37 shared slots) slot of each kid, for a legacy 37-slot teacher.
            # Mark LV_EXILE_SLOT (46) as -1 so legacy 37-slot teacher synthesizes exile targets
            # (-4.0 logit, stay_vlog - 1.5 value) rather than clamping onto move slot 36.
            off = np.array([LV_FATE_OFF, LV_MOVE_OFF, LV_SPAWN_OFF, LV_SPAWN_OFF])[np.repeat(recs["stage"], recs["kids"].astype(np.int64))]
            ks = kids["slot"].astype(np.int64)
            kold = np.where(ks == LV_EXILE_SLOT, -1, ks - off)
            self.kslot_old = tk(kold.astype(np.int32))

    def set_old(self, old, dev):
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(dev)
        self.oract = t(old["ract"].view(np.int16))
        self.orn = t(old["rn"])
        _mask_inactive_(self.oract, self.orn)
        self.orscal = t(old["rscal"], np.float32)
        self.onact = t(old["nact"].view(np.int16))
        self.onn = t(old["nn"])
        _mask_inactive_(self.onact, self.onn)
        self.onscal = t(old["nscal"], np.float32)

    def rx(self, idx):
        return dense_masked(self.ract[idx], self.rscal[idx])

    def nx(self, idx):
        return dense_masked(self.nact[idx], self.nscal[idx])

    def orx(self, idx):
        return dense_masked(self.oract[idx], self.orscal[idx])

    def onx(self, idx):
        return dense_masked(self.onact[idx], self.onscal[idx])

    def batch(self, idx):
        cnt = self.nkids[idx]
        rec_of = torch.repeat_interleave(torch.arange(len(idx), device=idx.device), cnt)
        start = torch.repeat_interleave(self.off[idx], cnt)
        first = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        kid = start + torch.arange(len(rec_of), device=idx.device) - first
        return rec_of, kid


VALUE_LOSS = "mse"  # 2026-10-25: MSE vs BCE 0.484 +- 0.044 (128 games), switched as neutral
MSE_SCALE = 2.5


def vloss(logit, y):
    """A value loss on soft targets in [0, 1]: BCE, or with --value-loss mse
    MSE_SCALE * (sigmoid(logit) - y)^2. Both are minimized at p = E[y]; the
    scale makes MSE's logit gradient 2 k (p - y) p (1 - p) match BCE's (p - y)
    at p (1 - p) = 0.2, the targets' mean, so only the tails are reweighted."""
    with _fp32():
        logit, y = logit.float(), y.float()
        if VALUE_LOSS == "mse":
            return MSE_SCALE * F.mse_loss(torch.sigmoid(logit), y)
        if VALUE_LOSS == "mse_raw":  # holdout readout only: unscaled MSE
            return F.mse_loss(torch.sigmoid(logit), y)
        if VALUE_LOSS == "bce_excess":  # holdout readout only: BCE minus the targets' entropy (its floor)
            yc = y.clamp(1e-6, 1 - 1e-6)
            return F.binary_cross_entropy_with_logits(logit, y) + (yc * yc.log() + (1 - yc) * (1 - yc).log()).mean()
        return F.binary_cross_entropy_with_logits(logit, y)


def masked_bce(logit, y, m, vis=None, visit_n0=0.0):
    if not bool(m.any()):
        return logit.float().sum() * 0.0
    if visit_n0 <= 0.0 or vis is None:
        return vloss(logit[m], y[m])
    with _fp32():
        per = vloss_elem(logit[m], y[m])
        n = vis[m].float().clamp(min=0.0)
        w = n / (n + visit_n0)
        w_mean = w.mean()
        w = torch.where(w_mean > 1e-6, w / w_mean.clamp(min=1e-6), torch.ones_like(w))
        return (per * w).mean()


def _lview_teacher_targets(tlog, tvlog, rec_of, kcell, flat, ds_slots, t_slots):
    """Gather teacher `(policy_logit, value_logit)` for an lview teacher.
    When a 46-slot teacher trains a 47-slot student, kids with `slot >= t_slots` (LV_EXILE_SLOT=46)
    synthesize `policy_logit = stay_logit + EXILE_POLICY_INIT_BIAS (stay_logit - 4.0)` and
    `value_logit = stay_vlog + EXILE_VALUE_BIAS_MARGIN (stay_vlog - 1.5)` matching `widen_t2_kid_for_exile`,
    instead of clamping onto spawn slot 45."""
    if t_slots == ds_slots:
        return tlog[rec_of, flat], tvlog[rec_of, flat].float()
    slot = flat % ds_slots
    is_exile = slot >= t_slots
    safe_slot = torch.where(is_exile, torch.full_like(slot, LV_MOVE_OFF), slot)
    tflat = kcell * t_slots + safe_slot
    tl = tlog[rec_of, tflat]
    tvl = tvlog[rec_of, tflat].float()
    if bool(is_exile.any()):
        tl = torch.where(is_exile, tl + EXILE_POLICY_INIT_BIAS, tl)
        tvl = torch.where(is_exile, tvl + EXILE_VALUE_BIAS_MARGIN, tvl)
    return tl, tvl


def _old_teacher_targets(tlog, tvlog, rec_of, kcell, kslot_old):
    """Gather teacher `(policy_logit, value_logit)` for a legacy 37-slot teacher.
    Kids marked `kslot_old < 0` (LV_EXILE_SLOT=46) synthesize `stay_logit - 4.0` and `stay_vlog - 1.5`."""
    is_exile = kslot_old < 0
    safe_slot = torch.where(is_exile, torch.zeros_like(kslot_old), kslot_old)
    oflat = kcell * SLOTS + safe_slot
    tl = tlog[rec_of, oflat]
    tvl = tvlog[rec_of, oflat].float()
    if bool(is_exile.any()):
        tl = torch.where(is_exile, tl + EXILE_POLICY_INIT_BIAS, tl)
        tvl = torch.where(is_exile, tvl + EXILE_VALUE_BIAS_MARGIN, tvl)
    return tl, tvl


def losses(trunk, t2, ds, idx, grad_trunk=False, counts=False, cdf2=None, aux=None, rank=None, node_visit_n0=0.0,
           per_record_norm=None, stage_weights=None):
    with torch.set_grad_enabled(grad_trunk and torch.is_grad_enabled()):
        rx = ds.rx(idx)
        h = trunk.forward_trunk(rx) if hasattr(trunk, "forward_trunk") else trunk(rx)[0]
    nx = ds.nx(idx)
    logit, vlog, v, _ = t2(h, nx)
    rec_of, kid = ds.batch(idx)
    flat = ds.kflat[kid].long()
    lg = logit[rec_of, flat]
    vl = vlog[rec_of, flat]
    # Groups: (record in batch, cell).
    group = rec_of * CELLS + ds.kcell[kid].long()
    ng = len(idx) * CELLS
    lp = group_log_softmax(lg, group, ng)
    teach = getattr(ds, "teacher", None)
    if teach is not None and getattr(ds, "teacher_lview", False):
        # A lattice-view teacher (growing a net by function matching): its
        # outputs on the very same inputs are the targets.
        tt, tt2 = teach
        with torch.no_grad():
            th, _ = tt(rx)
            tlog, tvlog, tv, _ = tt2(th, nx)
            tl, tvl = _lview_teacher_targets(tlog, tvlog, rec_of, ds.kcell[kid].long(), flat, ds.slots, tt2.slots)
            tp = torch.exp(group_log_softmax(tl, group, ng))
            tkv = torch.sigmoid(tvl)
            tnv = torch.sigmoid(tv.float())
        with _fp32():
            n_cells = (torch.zeros(ng, device=lg.device).index_add_(0, group, torch.ones_like(tp)) > 0).sum().clamp(min=1)
            h_t = -(tp * torch.log(tp.clamp(min=1e-9))).sum() / n_cells
            l_prior = -(tp * lp).sum() / n_cells
            l_val = vloss(vl, tkv)
            l_node = vloss(v, tnv)
        if counts:
            return l_prior, l_val, l_node, h_t, len(kid), len(idx)
        return l_prior, l_val, l_node, h_t
    if teach is not None:
        # An old-view teacher's outputs on the same nodes are the targets:
        # per-cell prior softmax over the offered kids, kid and node values,
        # and its tier-1 value for the position value at the root.
        tt, tt2 = teach
        with torch.no_grad():
            orx = ds.orx(idx)
            th, _ = tt(orx)
            tlog, tvlog, tv, _ = tt2(th, ds.onx(idx))
            tl, tvl = _old_teacher_targets(tlog, tvlog, rec_of, ds.kcell[kid].long(), ds.kslot_old[kid].long())
            tp = torch.exp(group_log_softmax(tl, group, ng))
            tkv = torch.sigmoid(tvl)
            tnv = torch.sigmoid(tv.float())
            troot = torch.sigmoid(tt2(th, orx)[2].float())
        with _fp32():
            n_cells = (torch.zeros(ng, device=lg.device).index_add_(0, group, torch.ones_like(tl)) > 0).sum().clamp(min=1)
            h_t = -(tp * torch.log(tp.clamp(min=1e-9))).sum() / n_cells
            l_prior = -(tp * lp).sum() / n_cells
            l_val = vloss(vl, tkv)
            l_node = vloss(v, tnv)
        pv = t2.forward_root(h, rx)[1] if hasattr(t2, "forward_root") else t2(h, rx)[3][:, 0]
        l_root = vloss(pv, troot)
        ds.last_root = l_root
        if counts:
            return l_prior, l_val, l_node, h_t, len(kid), len(idx)
        return l_prior, l_val, l_node, h_t
    with _fp32():
        kn = ds.kn[kid]
        tot = torch.zeros(ng, device=lg.device).index_add_(0, group, kn)
        tgt = kn / tot[group].clamp(min=1e-9)
        # Cells where fewer than min_support kids have visits carry no
        # comparison between choices (one-hot: the only one tried); skip them.
        supp = torch.zeros(ng, device=lg.device).index_add_(0, group, (kn > 0).float())
        cell_ok = (tot > 0) & (supp >= getattr(ds, "min_support", 1))
        tgt = tgt * cell_ok[group]
        km, qm = ds.kqok[kid], ds.qok[idx]
        kq = ds.kq[kid]
        use_per_rec = getattr(ds, "per_record_norm", False) if per_record_norm is None else bool(per_record_norm)
        sw_spec = getattr(ds, "stage_weights", None) if stage_weights is None else stage_weights
        if not use_per_rec and sw_spec is None:
            n_cells = cell_ok.sum().clamp(min=1)
            l_prior = -(tgt * lp).sum() / n_cells
            # Its floor: the targets' own entropy.
            h_tgt = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n_cells
            l_val = masked_bce(vl, kq, km)
            l_node = masked_bce(v, ds.q[idx], qm, vis=ds.rec_n[idx], visit_n0=node_visit_n0)
        else:
            nb = len(idx)
            if sw_spec is not None:
                stage_b = (
                    ds.stage_t[idx].long()
                    if hasattr(ds, "stage_t")
                    else torch.as_tensor(ds.stage[idx.cpu().numpy()], device=lg.device, dtype=torch.long)
                )
                sw_tbl = torch.tensor(sw_spec, device=lg.device, dtype=torch.float32)
                sw = sw_tbl[stage_b.clamp(0, sw_tbl.numel() - 1)]
            else:
                sw = None
            kid_ce = -(tgt * lp)
            kid_h = -(tgt * torch.log(tgt.clamp(min=1e-9)))
            km_f = km.float()
            kq_safe = torch.where(km, kq, torch.zeros_like(kq))
            per_kid_val = vloss_elem(vl, kq_safe) * km_f
            if use_per_rec:
                rec_cells = cell_ok.view(nb, CELLS).sum(dim=1)
                rec_has_prior = rec_cells > 0
                rec_ce = torch.zeros(nb, device=lg.device, dtype=torch.float32).index_add_(0, rec_of, kid_ce)
                rec_h = torch.zeros(nb, device=lg.device, dtype=torch.float32).index_add_(0, rec_of, kid_h)
                rec_prior = rec_ce / rec_cells.clamp(min=1).float()
                rec_h_mean = rec_h / rec_cells.clamp(min=1).float()
                wp = sw * rec_has_prior.float() if sw is not None else rec_has_prior.float()
                wp_sum = wp.sum()
                l_prior = torch.where(wp_sum > 0, (rec_prior * wp).sum() / wp_sum.clamp(min=1e-9), lg.float().sum() * 0.0)
                h_tgt = torch.where(wp_sum > 0, (rec_h_mean * wp).sum() / wp_sum.clamp(min=1e-9), lg.new_zeros((), dtype=torch.float32))

                rec_kcnt = torch.zeros(nb, device=vl.device, dtype=torch.float32).index_add_(0, rec_of, km_f)
                rec_ksum = torch.zeros(nb, device=vl.device, dtype=torch.float32).index_add_(0, rec_of, per_kid_val)
                rec_has_val = rec_kcnt > 0
                rec_val = rec_ksum / rec_kcnt.clamp(min=1.0)
                wv = sw * rec_has_val.float() if sw is not None else rec_has_val.float()
                wv_sum = wv.sum()
                l_val = torch.where(wv_sum > 0, (rec_val * wv).sum() / wv_sum.clamp(min=1e-9), vl.float().sum() * 0.0)
            else:
                cell_w = (cell_ok.view(nb, CELLS).float() * sw[:, None]).sum()
                kid_sw = sw[rec_of]
                l_prior = torch.where(cell_w > 0, (kid_ce * kid_sw).sum() / cell_w.clamp(min=1e-9), lg.float().sum() * 0.0)
                h_tgt = torch.where(cell_w > 0, (kid_h * kid_sw).sum() / cell_w.clamp(min=1e-9), lg.new_zeros((), dtype=torch.float32))
                kid_vw = kid_sw * km_f
                kid_vw_sum = kid_vw.sum()
                l_val = torch.where(kid_vw_sum > 0, (per_kid_val * kid_sw).sum() / kid_vw_sum.clamp(min=1e-9), vl.float().sum() * 0.0)
            if sw is None:
                l_node = masked_bce(v, ds.q[idx], qm, vis=ds.rec_n[idx], visit_n0=node_visit_n0)
            else:
                q_safe = torch.where(qm, ds.q[idx], torch.zeros_like(v))
                per_node = vloss_elem(v, q_safe)
                qm_f = qm.float()
                if node_visit_n0 > 0.0:
                    nv_ = ds.rec_n[idx].float().clamp(min=0.0)
                    vw = nv_ / (nv_ + node_visit_n0)
                    vw_sum = (vw * qm_f).sum()
                    vw = torch.where(vw_sum > 1e-6, vw, torch.ones_like(vw))
                    wn = qm_f * vw * sw
                else:
                    wn = qm_f * sw
                wn_sum = wn.sum()
                l_node = torch.where(wn_sum > 0, (per_node * wn).sum() / wn_sum.clamp(min=1e-9), v.float().sum() * 0.0)
    if cdf2 is not None and aux is not None:
        aux["cdf2"], aux["cdf2_cover"] = cdf2_terms(cdf2, t2, rec_of, flat, kq, km,
                                                    kth=ds.kth[kid] if getattr(ds, "kth", None) is not None else None)
    if rank is not None and aux is not None and getattr(ds, "ranks", None) is not None:
        rt = rank_terms(rank, t2, ds, idx)
        if rt is not None:
            aux["rank"], aux["rank_cover"] = rt
    if counts:
        return l_prior, l_val, l_node, h_tgt, int(km.sum()), int(qm.sum())
    return l_prior, l_val, l_node, h_tgt


def vloss_elem(logit, y):
    """Per-element version of `vloss`, for per-record blending with real game outcomes."""
    with _fp32():
        logit, y = logit.float(), y.float()
        if VALUE_LOSS == "mse":
            return MSE_SCALE * (torch.sigmoid(logit) - y).pow(2)
        if VALUE_LOSS == "mse_raw":
            return (torch.sigmoid(logit) - y).pow(2)
        if VALUE_LOSS == "bce_excess":
            yc = y.clamp(1e-6, 1 - 1e-6)
            return F.binary_cross_entropy_with_logits(logit, y, reduction="none") + (
                yc * yc.log() + (1 - yc) * (1 - yc).log()
            )
        return F.binary_cross_entropy_with_logits(logit, y, reduction="none")


def t1_loss_from_logit(
    logit,
    ys,
    idx,
    out=None,
    has_out=None,
    outcome_weight=0.0,
    fast_out=None,
    vis=None,
    visit_n0=0.0,
    turn=None,
    outcome_weight_min=None,
    outcome_weight_max=None,
):
    with _fp32():
        use_ramp = (outcome_weight_min is not None) or (outcome_weight_max is not None)
        if use_ramp:
            if outcome_weight_min is None or outcome_weight_max is None:
                raise ValueError("outcome_weight_min and outcome_weight_max must both be set or both be None")
            if not (0.0 <= outcome_weight_min <= 1.0) or not (0.0 <= outcome_weight_max <= 1.0):
                raise ValueError(f"outcome_weight_min/max must be in [0, 1], got ({outcome_weight_min}, {outcome_weight_max})")
            if turn is None:
                raise ValueError("turn tensor is required when outcome_weight_min/outcome_weight_max are set")
            has_ow = (outcome_weight_min > 0.0) or (outcome_weight_max > 0.0)
            if has_ow:
                t_frac = (turn[idx].float() / 29.0).clamp(0.0, 1.0)
                ow = outcome_weight_min + (outcome_weight_max - outcome_weight_min) * t_frac
            else:
                ow = 0.0
        else:
            has_ow = outcome_weight > 0.0
            ow = outcome_weight
        use_vw = visit_n0 > 0.0 and vis is not None
        if not use_vw:
            if not has_ow or out is None or has_out is None:
                return vloss(logit, ys[idx])
            m = has_out[idx]
            lo = vloss_elem(logit, out[idx])
            if fast_out is None:
                ls = vloss_elem(logit, ys[idx])
                return torch.where(m, (1.0 - ow) * ls + ow * lo, ls).mean()
            fo = fast_out[idx]
            # Fast-PCR sentinel rows (visits == 0 & has_out): train ONLY on real outcome `lo` (never `ys[idx]`,
            # masking `ys_b` so even non-finite/garbage `ys` on `fo` rows produces zero gradient leakage).
            # Weight is `ow * lo` (exact 1.0 at ow=1.0; matches full turns' outcome weight at 0 < ow < 1).
            # Branchless (no per-step CUDA->CPU sync on `fo.any()`); bit-exact when `fo` is all-False.
            ys_b = torch.where(fo, out[idx], ys[idx])
            ls = vloss_elem(logit, ys_b)
            reg = torch.where(m, (1.0 - ow) * ls + ow * lo, ls)
            return torch.where(fo, ow * lo, reg).mean()
        # Visit-precision weighted path: w = n / (n + n0), mean-normalized -> 1.0x batch loss scale (strictly proper).
        n = vis[idx].float().clamp(min=0.0)
        if not has_ow or out is None or has_out is None:
            per = vloss_elem(logit, ys[idx])
            w = n / (n + visit_n0)
        else:
            m = has_out[idx]
            lo = vloss_elem(logit, out[idx])
            fo = fast_out[idx] if fast_out is not None else None
            if fo is not None:
                ys_b = torch.where(fo, out[idx], ys[idx])
                ls = vloss_elem(logit, ys_b)
                reg = torch.where(m, (1.0 - ow) * ls + ow * lo, ls)
                per = torch.where(fo, ow * lo, reg)
                w = torch.where(fo, torch.ones_like(n), n / (n + visit_n0))
            else:
                ls = vloss_elem(logit, ys[idx])
                per = torch.where(m, (1.0 - ow) * ls + ow * lo, ls)
                w = n / (n + visit_n0)
        w_mean = w.mean()
        w = torch.where(w_mean > 1e-6, w / w_mean.clamp(min=1e-6), torch.ones_like(w))
        return (per * w).mean()


def t1_loss(
    net,
    xs,
    ys,
    idx,
    out=None,
    has_out=None,
    outcome_weight=0.0,
    fast_out=None,
    vis=None,
    visit_n0=0.0,
    turn=None,
    outcome_weight_min=None,
    outcome_weight_max=None,
):
    logit = net(xs.dense(idx))
    return t1_loss_from_logit(
        logit,
        ys,
        idx,
        out,
        has_out,
        outcome_weight,
        fast_out=fast_out,
        vis=vis,
        visit_n0=visit_n0,
        turn=turn,
        outcome_weight_min=outcome_weight_min,
        outcome_weight_max=outcome_weight_max,
    )


class RootValue(nn.Module):
    """Tier 1 as the tier-2 head's node value at the lattice root: trunk
    image, then the head on the same (turn-start) features. With --lview
    its position-value output instead, unless `node`."""

    def __init__(self, trunk, t2, node=False):
        super().__init__()
        self.trunk = trunk
        self.t2 = t2
        self.node = node

    def forward(self, x):
        h = self.trunk.forward_trunk(x) if hasattr(self.trunk, "forward_trunk") else self.trunk(x)[0]
        v_node, v_pos = self.t2.forward_root(h, x)
        return v_pos if self.t2.lview and not self.node else v_node


CDF_BINS = 64
_SH4_THRESH = {}


def _sh4_thresholds(device):
    key = str(device)
    res = _SH4_THRESH.get(key)
    if res is None:
        t = (torch.arange(CDF_BINS, device=device, dtype=torch.float32) + 0.5) / CDF_BINS
        lt = (torch.log(t) - torch.log1p(-t))[None, :]
        res = (t, lt)
        _SH4_THRESH[key] = res
    return res


class CdfHead(nn.Module):
    """--cdf: the distribution of a turn start's tier-1 target. kind "bins":
    output k is a logit for target > (k + 0.5) / 64, each trained by BCE on
    that 0/1 event. kind "sh4" (the default since 2026-10-25): 4 scalars of
    a sinh-arcsinh distribution on the logit scale (sh4_g), trained by the
    same 64-event BCE; it kept ~99% of the 64-output head's gain over one
    shared CDF (cdfparam/fit.py, early-stopped). It reads the trunk image
    detached, so it learns beside the nets without changing them (nor the
    exported ONNX)."""

    def __init__(self, c, kind="bins"):
        super().__init__()
        self.kind = kind
        self.conv = nn.Conv2d(c, 8, 1)
        self.fc1 = nn.Linear(8 * CELLS, 128)
        self.fc2 = nn.Linear(128, CDF_BINS if kind == "bins" else 4)
        if kind == "sh4":
            nn.init.zeros_(self.fc2.weight)

    def forward(self, h):
        y = F.relu(self.conv(h.detach())).flatten(1)
        return self.fc2(F.relu(self.fc1(y)))


SH4_CLAMP = 8.0


def sh4_g(o, lt):
    """The standard-normal argument of a sinh-arcsinh distribution on the
    logit scale at logit thresholds lt: o[..., :4] = location, log scale,
    skew, log tail weight; P(value <= t) = Phi(sh4_g(o, logit t))."""
    with _fp32():
        o = o.float()
        mu, s = o[..., 0:1], torch.exp(o[..., 1:2].clamp(-4, 3))
        eps, d = o[..., 2:3].clamp(-5, 5), torch.exp(o[..., 3:4].clamp(-2, 2))
        return torch.sinh((d * torch.asinh((lt - mu) / s) - eps).clamp(-SH4_CLAMP, SH4_CLAMP))


def sh4_bce(o, y):
    """Mean BCE of a sh4 distribution ([N, 4]) on the 64 events y > (k + 0.5) / 64."""
    with _fp32():
        t, lt = _sh4_thresholds(y.device)
        g = sh4_g(o, lt)
        return -torch.special.log_ndtr(torch.where(y.float()[:, None] > t[None, :], -g, g)).mean()


def sh4_pit(o, y):
    """P(value <= y) under each sh4 distribution (uniform when calibrated)."""
    with _fp32():
        yc = y.float().clamp(1e-4, 1 - 1e-4)
        return torch.special.ndtr(sh4_g(o, (torch.log(yc) - torch.log1p(-yc))[:, None])[:, 0])


class Cdf2Head(nn.Module):
    """--cdf2: per tier-2 child (cell, slot), the distribution of its value
    target from the tier-2 block features (detached, so the nets are
    unchanged). kind "ln": logit-normal (mean, log-sd), trained by NLL;
    kind "sh4" (the default since 2026-10-25): sinh-arcsinh on the logit
    scale, trained by the 64-event BCE as the tier-1 head."""

    def __init__(self, ch, slots, kind="ln"):
        super().__init__()
        self.slots = slots
        self.kind = kind
        k = 2 if kind == "ln" else 4
        self.out = nn.Conv2d(ch, k * slots, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if kind == "kth":
            # (a, b, c, d): location a + b log k, log-scale c + d log k, logit scale.
            with torch.no_grad():
                self.out.bias[:slots] = -0.4
                self.out.bias[2 * slots : 3 * slots] = -0.9
        if kind == "sh4":
            with torch.no_grad():
                self.out.bias[:slots] = -0.37  # logit of the kid targets' mean (~0.41)
                self.out.bias[slots : 2 * slots] = 0.2

    def forward(self, y):
        o = self.out(y.detach())
        b, S = o.shape[0], self.slots
        if self.kind in ("sh4", "kth"):
            return o.reshape(b, 4, S, CELLS).permute(0, 3, 2, 1).reshape(b, CELLS * S, 4)
        o2 = o.reshape(b, 2, S, CELLS).permute(0, 1, 3, 2).reshape(b, 2, CELLS * S)
        return o2[:, 0], o2[:, 1].clamp(-6, 3)


class RankHead(nn.Module):
    """--rank-head (2026-10-27, user): per tier-2 node, the distribution of the k-th best searched value among the
    turns found below it (k = 1..RANKS; lattice-gen --rank-visits: a rooted search's turns re-searched by tier 1 and
    sorted), each a sinh-arcsinh distribution (sh4) trained by the 64-event BCE. Reads the tier-2 block features
    detached (the nets are unchanged). Locations decrease with k: rank 1's, minus a cumulative softplus."""

    def __init__(self, ch, ranks=RANKS):
        super().__init__()
        self.ranks = ranks
        self.conv = nn.Conv2d(ch, 8, 1)
        self.fc1 = nn.Linear(8 * CELLS, 256)
        self.fc2 = nn.Linear(256, 4 * ranks)
        nn.init.zeros_(self.fc2.weight)
        with torch.no_grad():
            b = self.fc2.bias.view(ranks, 4)
            b.zero_()
            b[0, 0] = 0.0  # rank 1 near even
            b[1:, 0] = -4.0  # softplus(-4) ~ 0.018 logits per rank
            b[:, 1] = 0.0

    def forward(self, y):
        o = self.fc2(F.relu(self.fc1(F.relu(self.conv(y.detach())).flatten(1)))).view(-1, self.ranks, 4)
        mu = torch.cat([o[:, :1, 0], o[:, :1, 0] - torch.cumsum(F.softplus(o[:, 1:, 0]), 1)], 1)
        return torch.cat([mu[..., None], o[..., 1:]], -1)


def rank_terms(rank, t2, ds, idx):
    """--rank-head: the 64-event BCE over the (record, rank) pairs of the batch with targets, and the share inside
    the central 68.3% (0.683 when calibrated); None if the batch has none."""
    y = ds.ranks[idx].float()
    m = ~torch.isnan(y)
    if not bool(m.any()):
        return None
    o = rank(t2.last_y)[m]
    pit = sh4_pit(o, y[m])
    return sh4_bce(o, y[m]), ((pit > 0.15866) & (pit < 0.84134)).float().mean()


def kid_rank_loss(trunk, t2, ds, idx, tau, grad_trunk=True):
    """Kid-floor records (lattice-gen --kid-floor, t2k/): kids compared at
    an equal visit budget. Listwise: within each (record, cell) with at least
    two targeted kids, cross-entropy from softmax(target / tau) to
    softmax(kid value / tau) -- the search's priors from kid values
    (value_prior_tau) are exactly that softmax. Also returns the absolute
    kid-value BCE and the node-value BCE on these records."""
    with torch.set_grad_enabled(grad_trunk and torch.is_grad_enabled()):
        rx = ds.rx(idx)
        h = trunk.forward_trunk(rx) if hasattr(trunk, "forward_trunk") else trunk(rx)[0]
    _, vlog, v, _ = t2(h, ds.nx(idx))
    rec_of, kid = ds.batch(idx)
    vl = vlog[rec_of, ds.kflat[kid].long()]
    km = ds.kqok[kid]
    l_abs = masked_bce(vl, ds.kq[kid], km)
    l_node = masked_bce(v, ds.q[idx], ds.qok[idx])
    with _fp32():
        group = (rec_of * CELLS + ds.kcell[kid].long())[km]
        ng = len(idx) * CELLS
        cnt = torch.zeros(ng, device=vl.device).index_add_(0, group, torch.ones_like(group, dtype=torch.float32))
        ok = cnt[group] >= 2
        if not bool(ok.any()):
            return vl.float().sum() * 0.0, l_abs, l_node
        g = group[ok]
        pt = torch.exp(group_log_softmax(ds.kq[kid][km][ok] / tau, g, ng))
        lp = group_log_softmax(torch.sigmoid(vl[km][ok].float()) / tau, g, ng)
        l_rank = -(pt * lp).sum() / (cnt >= 2).sum().clamp(min=1)
    return l_rank, l_abs, l_node


def cdf2_terms(cdf2, t2, rec_of, flat, kq, km, kth=None):
    """The children's value-target loss (ln: mean NLL on the logit scale;
    sh4: the 64-event BCE) and the share inside the central 68.3% (0.683
    when calibrated). kth (2026-10-28, user): per kid and birth k, the KL from
    the k-th turn's tier-1 CDF (logit-normal: location, scale) to the head's
    logit-normal for birth k (location a + b log k, log-scale c + d log k);
    the share of targets whose location is within one predicted sd."""
    if cdf2.kind == "kth":
        o = cdf2(t2.last_y)[rec_of, flat].float()
        with _fp32():
            t = kth.float()
            mt, st = t[..., 0], t[..., 1]
            ok = ~torch.isnan(mt) & ~torch.isnan(st)
            if not bool(ok.any()):
                z0 = o.sum() * 0.0
                return z0, z0
            lk = torch.log(torch.arange(1, t.shape[1] + 1, device=o.device, dtype=o.dtype))[None, :]
            mp = o[:, :1] + o[:, 1:2] * lk
            sp = torch.exp((o[:, 2:3] + o[:, 3:4] * lk).clamp(-4, 2))
            mt, st, mp, sp = mt[ok], st[ok].clamp(min=0.02), mp[ok], sp[ok]
            kl = torch.log(sp / st) + (st * st + (mt - mp) ** 2) / (2 * sp * sp) - 0.5
            return kl.mean(), ((mt - mp).abs() < sp).float().mean()
    if cdf2.kind == "sh4":
        o = cdf2(t2.last_y)[rec_of[km], flat[km]]
        if len(o) == 0:
            z0 = o.float().sum() * 0.0
            return z0, z0
        kqm = kq[km]
        pit = sh4_pit(o, kqm)
        return sh4_bce(o, kqm), ((pit > 0.15866) & (pit < 0.84134)).float().mean()
    mu, ls = cdf2(t2.last_y)
    r_m, f_m = rec_of[km], flat[km]
    mu, ls = mu[r_m, f_m].float(), ls[r_m, f_m].float()
    if len(mu) == 0:
        z0 = mu.sum() * 0.0
        return z0, z0
    with _fp32():
        q = kq[km].float().clamp(1e-3, 1 - 1e-3)
        z = torch.log(q) - torch.log1p(-q)
        r = (z - mu) * torch.exp(-ls)
        return (0.5 * r * r + ls).mean() + 0.9189385, (r.abs() < 1).float().mean()


def cdf_loss_from_h(head, h, y):
    if head.kind == "sh4":
        return sh4_bce(head(h), y)
    with _fp32():
        t, _ = _sh4_thresholds(y.device)
        return F.binary_cross_entropy_with_logits(head(h).float(), (y.float()[:, None] > t[None, :]).float())


def cdf_loss(trunk, head, xs, ys, idx, x=None):
    # The trunk in eval mode, as the head is read: train-mode (batch
    # statistic) features left it miscalibrated at inference (2026-10-22:
    # mean P(target > t) 0.290 vs 0.324 observed, BCE 0.164 vs 0.153).
    modes = [m.training for m in trunk.modules()]
    trunk.eval()
    with torch.no_grad():
        xb = xs.dense(idx) if x is None else x
        h = trunk.forward_trunk(xb) if hasattr(trunk, "forward_trunk") else trunk(xb)[0]
    for m, t in zip(trunk.modules(), modes):
        m.training = t
    return cdf_loss_from_h(head, h, ys[idx])


def _convert_e_scalars(sc, target_n_scalars):
    src_ns = sc.shape[-1]
    if src_ns == target_n_scalars:
        return sc
    if src_ns == N_SCALARS_S16 and target_n_scalars == N_SCALARS:
        return upcast_mp_scalars(sc, turn=None, exact_turn=False)
    assert src_ns == N_SCALARS and target_n_scalars == N_SCALARS_S16, (src_ns, target_n_scalars)
    return sc[..., :N_SCALARS_S16]


def load_energy(dirs, n_scalars=N_SCALARS):
    global LOAD_ENERGY_GROUP_DIRS
    n_scalars = int(n_scalars)
    assert n_scalars in VALID_N_SCALARS, n_scalars
    target_dt = E_DTYPE_S16 if n_scalars == N_SCALARS_S16 else E_DTYPE
    rec_to_dt = {
        E_DTYPE.itemsize: (E_DTYPE, False),
        E_DTYPE_S16.itemsize: (E_DTYPE_S16, False),
        E_DTYPE_V1.itemsize: (E_DTYPE_V1, True),
        E_DTYPE_V1_S16.itemsize: (E_DTYPE_V1_S16, True),
    }
    path_dirs = [(d, p) for d in dirs for p in sorted(glob.glob(os.path.join(d, "t1e", "chunk_*.bin")))]
    if not path_dirs:
        LOAD_ENERGY_GROUP_DIRS = []
        return np.zeros(0, target_dt)
    meta = []
    tot = 0
    for d, p in path_dirs:
        with open(p, "rb") as f:
            head = f.read(16)
        assert head[:4] == b"MLTE", (p, head[:4])
        count, rec = np.frombuffer(head[8:16], "<u4")
        count, rec = int(count), int(rec)
        assert rec in rec_to_dt, (p, rec)
        meta.append((d, p, count, rec))
        tot += count
    out = np.empty(tot, target_dt)
    pos = 0
    dir_groups = []
    for d, p, count, rec in meta:
        if count == 0:
            continue
        sl = out[pos : pos + count]
        if rec == target_dt.itemsize:
            _read_into(p, sl, rec)
        else:
            src_dt, is_v1 = rec_to_dt[rec]
            tmp = np.empty(count, src_dt)
            _read_into(p, tmp, rec)
            for k in src_dt.names:
                if k != "scalars":
                    sl[k] = tmp[k]
            sl["scalars"] = _convert_e_scalars(tmp["scalars"], n_scalars)
            if is_v1:
                sl["q"] = sl["sv"] = sl["prior"] = np.nan
        ng_chunk = int((sl["kind"] == 0).sum())
        if dir_groups and dir_groups[-1][0] == d:
            dir_groups[-1][1] += ng_chunk
        else:
            dir_groups.append([d, ng_chunk])
        pos += count
    LOAD_ENERGY_GROUP_DIRS = [(d, cnt) for d, cnt in dir_groups]
    return out


MAX_TURNS = 30
DEPTH_LAMBDA = 0.5
GENERALING_BASE_TURN_CAP = 120


def infer_t1_turn_cap(recs, gctx=None, base_turn_cap=None, max_turns=MAX_TURNS):
    """Infer per-record `turn_cap` (`int32[N]`) for `MSTA` or `REC_DTYPE` tier-1 records so
    `outcome_value_discounted` matches Rust `StepState::terminal_value` (`steps.rs:6897-6913`)
    across legacy `turn_cap=30`, `board10_spells` `virtual_turn` (`0..=30`), `fixed_holdout`
    (`turn_cap=50`), and Generaling (`turn_cap = 120 * points_to_win`, plus `clamp_reset_turn_cap`).

    Resolution order per record:
      1. Explicit positive `"turn_cap"` field on `recs` (if present).
      2. Exact tail `turn + round(turns_left_frac * max_turns)` when `0 < turns_left_frac < 1`
         and `turns_left >= delta` (exact in the final 29 turns, including clamped resets).
      3. For clamped `turns_left_frac >= 1` (`turns_left >= 30`):
         - With real `MLGC` `.gctx` (`gen_scal[:, 7] = points_to_win / 5.0`):
           `eff_base_cap * p2w`, where `eff_base_cap` is inferred from `base_turn_cap`, else
           `p2w == 1` (or all) tail records, else `GENERALING_BASE_TURN_CAP` (`120`).
         - Without real `.gctx`: if the batch contains raw-turn records with `turn_cap > max_turns`
           (tail `turn + tl > 30`, or `tl_frac >= 1` with `turn > 0` or `end_t > 30`), uses the
           inferred raw cap (or `GENERALING_BASE_TURN_CAP`), floored at `turn + max_turns`.
         - Otherwise defaults to `max_turns` (`30`, 100% backward-compatible with legacy/virtual_turn).
    """
    n = len(recs)
    mt = int(max_turns)
    if n == 0:
        return np.zeros(0, dtype=np.int32)

    names = recs.dtype.names or ()
    turn = recs["turn"].astype(np.int32)
    delta = (recs["outcome"] >> 2).astype(np.int32)
    end_t = turn + delta

    explicit_cap = None
    if "turn_cap" in names:
        explicit_cap = recs["turn_cap"].astype(np.int32)

    tl_frac = None
    if "rscal" in names and recs["rscal"].ndim == 2 and recs["rscal"].shape[1] >= 5:
        tl_frac = recs["rscal"][:, 4].astype(np.float32)
    elif "scalars" in names and recs["scalars"].ndim == 2 and recs["scalars"].shape[1] >= 13:
        tl_frac = recs["scalars"][:, 12].astype(np.float32)

    valid_tail = np.zeros(n, dtype=bool)
    tail_cap = np.full(n, mt, dtype=np.int32)
    at_clamped_tl = np.zeros(n, dtype=bool)
    if tl_frac is not None:
        in_tail = np.isfinite(tl_frac) & (tl_frac > np.float32(0.0)) & (tl_frac < np.float32(1.0 - 1e-4))
        tl = np.rint(np.clip(np.nan_to_num(tl_frac, nan=0.0), 0.0, 1.0) * float(mt)).astype(np.int32)
        valid_tail = in_tail & (tl >= delta)
        tail_cap = turn + tl
        at_clamped_tl = np.isfinite(tl_frac) & (tl_frac >= np.float32(1.0 - 1e-4))

    has_gctx_p2w = False
    p2w = np.ones(n, dtype=np.int32)
    if gctx is not None and len(gctx) == n:
        gs7 = gctx.gen_scal[:, 7].detach().cpu().float().numpy()
        if bool(np.any(gs7 > 0.05)):
            has_gctx_p2w = True
            p2w = np.maximum(np.rint(gs7 * 5.0).astype(np.int32), 1)

    cap = np.full(n, mt, dtype=np.int32)
    if has_gctx_p2w:
        if base_turn_cap is not None and int(base_turn_cap) > 0:
            eff_base_cap = int(base_turn_cap)
        elif bool(np.any(valid_tail)):
            vt1 = valid_tail & (p2w == 1)
            if bool(np.any(vt1)):
                eff_base_cap = max(int(np.max(tail_cap[vt1])), mt)
            else:
                ratios = tail_cap[valid_tail].astype(np.float64) / p2w[valid_tail].astype(np.float64)
                eff_base_cap = max(int(np.rint(np.max(ratios))), mt)
        else:
            eff_base_cap = int(GENERALING_BASE_TURN_CAP)
        cap = (eff_base_cap * p2w).astype(np.int32)
        cap = np.where(valid_tail, tail_cap, cap)
        cap = np.where(at_clamped_tl, np.maximum(cap, turn + mt), cap)
    else:
        has_long_tail = bool(np.any(valid_tail & (tail_cap > mt)))
        is_raw_long = at_clamped_tl & ((turn > 0) | (end_t > mt))
        cap = np.where(valid_tail, tail_cap, cap)
        if has_long_tail or bool(np.any(is_raw_long)):
            if base_turn_cap is not None and int(base_turn_cap) > 0:
                eff_base_cap = int(base_turn_cap)
            elif has_long_tail:
                eff_base_cap = int(np.max(tail_cap[valid_tail]))
            else:
                eff_base_cap = int(GENERALING_BASE_TURN_CAP)
            cap = np.where(at_clamped_tl, np.maximum(eff_base_cap, turn + mt), cap)

    if explicit_cap is not None:
        cap = np.where(explicit_cap > 0, explicit_cap, cap)
    return cap.astype(np.int32)


def outcome_value_discounted(recs, max_turns=MAX_TURNS, depth_lambda=DEPTH_LAMBDA, turn_cap=None):
    """Exact Rust `steps.rs:6897-6913` (`StepState::terminal_value`) depth-discounted outcome target.
    Returns `(z_d, known)` for `MSTA` / `REC_DTYPE` records where `outcome` encodes `stepsp::outcome_code`:
    bits 0-1 = result for record's mover (1 loss, 2 draw, 3 win, 0 unknown),
    bits 2-15 = turns from `rec["turn"]` to `end_turn`.

    Discounts ONLY in the final `max_turns` (30) turns before `turn_cap`:
      rem = max(turn_cap - end_turn, 0)
      eff_end = max(max_turns - min(rem, max_turns), 0)
      margin = 0.5 * (1 - depth_lambda * eff_end / max_turns)
      z_d = 0.5 + margin * sign   (win=+1, loss=-1, draw=0)

    When `turn_cap` is provided (scalar or per-record array), entries `<= 0` default to `max_turns` (30).
    When `turn_cap` is `None`, per-record caps are inferred via `infer_t1_turn_cap(recs)` (100%
    backward-compatible with legacy `turn_cap=30` and `virtual_turn` records).
    """
    n = len(recs)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
    mt = int(max_turns)
    code = recs["outcome"] & 3
    delta = (recs["outcome"] >> 2).astype(np.int32)
    turn = recs["turn"].astype(np.int32)
    end_t = turn + delta
    if turn_cap is not None:
        cap_arr = np.broadcast_to(np.asarray(turn_cap, dtype=np.int32), (n,))
        cap = np.where(cap_arr > 0, cap_arr, np.int32(mt))
    else:
        cap = infer_t1_turn_cap(recs, gctx=None, max_turns=mt)
    rem = np.maximum(cap - end_t, 0)
    eff_end = np.maximum(mt - np.minimum(rem, mt), 0).astype(np.float32)
    margin = np.float32(0.5) * (np.float32(1.0) - np.float32(depth_lambda) * eff_end / np.float32(mt))
    sign = np.where(code == 3, np.float32(1.0), np.where(code == 1, np.float32(-1.0), np.float32(0.0)))
    z_d = np.where(code != 0, np.float32(0.5) + margin * sign, np.float32(0.0)).astype(np.float32)
    return z_d, code != 0


def select_energy_dirs(dirs, max_gens):
    """Select directories for `load_energy`. When `max_gens > 0`, filters `dirs` to directories
    containing a non-empty `t1e/` (`t1e/chunk_*.bin` > 16-byte header) BEFORE slicing `[-max_gens:]`
    so non-`t1e` directories (e.g. `big*` or header-only stubs) never displace real `t1e` generations.
    Returns `(selected, eligible)`."""
    if max_gens <= 0:
        dlist = list(dirs)
        return dlist, dlist
    elig = [d for d in dirs if any(os.path.getsize(p) > 16 for p in glob.glob(os.path.join(d, "t1e", "chunk_*.bin")))]
    return elig[-max_gens:], elig


def root_groups(recs, min_visits, return_mask=False):
    """Only the energy groups whose children's visits total at least
    `min_visits` (searched roots; interior turns under ~256 visits have one
    visit per child under progressive widening: uniform targets)."""
    if min_visits <= 0 or len(recs) == 0:
        if return_mask:
            ng = int((recs["kind"] == 0).sum()) if len(recs) else 0
            return recs, np.ones(ng, dtype=bool)
        return recs
    kind = recs["kind"]
    starts = np.flatnonzero(kind == 0)
    if len(starts) == 0:
        if return_mask:
            return recs[:0], np.zeros(0, dtype=bool)
        return recs[:0]
    first = int(starts[0])
    k_tail = kind[first:]
    v = recs["visits"][first:].astype(np.float64)
    v[k_tail != 1] = 0.0
    tot = np.add.reduceat(v, starts - first)
    keep_g = tot >= min_visits
    if first == 0 and bool(keep_g.all()):
        return (recs, keep_g) if return_mask else recs
    if not bool(keep_g.any()):
        return (recs[:0], keep_g) if return_mask else recs[:0]
    lens = np.empty(len(starts), dtype=np.int64)
    lens[:-1] = starts[1:] - starts[:-1]
    lens[-1] = len(recs) - starts[-1]
    out = recs[first:][np.repeat(keep_g, lens)]
    return (out, keep_g) if return_mask else out


E_HDR_DTYPE = np.dtype(
    [
        ("kind", "u1"),
        ("n_active", "u1"),
        ("pad", "<u2"),
        ("visits", "<f4"),
        ("q", "<f4"),
        ("sv", "<f4"),
        ("prior", "<f4"),
    ]
)
assert E_HDR_DTYPE.itemsize == 20 and E_DTYPE.fields["active"][1] == 20 and E_DTYPE_S16.fields["active"][1] == 20


class ESet:
    """Energy groups: a turn start, then its tier-1 children (complete
    declarations) with their visits. Sparse rows stay in host memory (or
    zero-copy memmapped chunk files via `from_dirs`) and transfer via
    double-buffered pinned staging."""

    def __init__(self, recs, dev):
        self._init_meta(recs, dev)
        self.n_scalars = int(recs["scalars"].shape[1]) if len(recs) > 0 else int(recs.dtype["scalars"].shape[0])
        host = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a, dtype=dt))
        self._mms = None
        self._mm_n_scalars = None
        self._chunk_offs = None
        self._chunk_offs_hi = None
        self._row_map = None
        self.act = host(recs["active"].view(np.int16))
        self.cnt = host(recs["n_active"])
        _mask_inactive_(self.act, self.cnt)
        self.scal = host(recs["scalars"], np.float32)

    def _init_meta(self, hdr, dev):
        kind = hdr["kind"]
        start = np.flatnonzero(kind == 0)
        gid = np.cumsum(kind == 0) - 1
        child = np.flatnonzero((kind == 1) & (gid >= 0))
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(dev)
        self.dev = dev
        self._is_cuda = torch.device(dev).type == "cuda"
        v_np = np.ascontiguousarray(hdr["visits"], dtype=np.float32)
        q_np = np.ascontiguousarray(hdr["q"], dtype=np.float32)
        self.visits_cpu_np = v_np
        self.q_cpu_np = q_np
        self.visits = torch.from_numpy(v_np).to(dev)
        self.q = torch.from_numpy(q_np).to(dev)
        self.prior = t(hdr["prior"], np.float32)
        # Static values -- or, from LATGEN_ENERGY_SMOOTH data, visits beyond the first pooled over near-duplicates.
        sv_np = np.ascontiguousarray(hdr["sv"], dtype=np.float32)
        self.sv_cpu_np = sv_np
        self.sv = torch.from_numpy(sv_np).to(dev)
        self.root_cpu = torch.from_numpy(start.astype(np.int64))
        self.child_cpu = torch.from_numpy(child.astype(np.int64))
        self.root = self.root_cpu.to(dev)
        # Children in CSR order per group.
        self.child = self.child_cpu.to(dev)
        self.cgroup = t(gid[child], np.int64)
        n = np.bincount(gid[child], minlength=len(start))
        self.n = len(start)
        self.nkids_cpu = torch.from_numpy(n.astype(np.int64))
        self.off_cpu = torch.cumsum(self.nkids_cpu, 0) - self.nkids_cpu
        self.nkids = self.nkids_cpu.to(dev)
        self.off = self.off_cpu.to(dev)
        self._pin_act = [None, None]
        self._pin_cnt = [None, None]
        self._pin_scal = [None, None]
        self._pin_ev = [None, None]
        self._pin_slot = 0

    @classmethod
    def from_dirs(cls, dirs, dev, min_visits=0, n_scalars=N_SCALARS):
        """Zero-copy memmap + 8-thread 20B-header ESet loader for v2 `t1e/chunk_*.bin`
        (supports mixed 16-scalar `E_REC_BYTES_S16` and 22-scalar `E_REC_BYTES` chunks
        with on-demand exact 1-pt ground-truth upcast).
        Avoids allocating ~10 GB of anonymous RAM (active/scalars stay page-cached on disk
        and gather on demand per batch). Falls back to `load_energy` if any v1 chunk exists.
        Returns `(es, group_dirs, keep_g)`."""
        global LOAD_ENERGY_GROUP_DIRS
        n_scalars = int(n_scalars)
        assert n_scalars in VALID_N_SCALARS, n_scalars
        target_dt = E_DTYPE_S16 if n_scalars == N_SCALARS_S16 else E_DTYPE
        path_dirs = [(d, p) for d in dirs for p in sorted(glob.glob(os.path.join(d, "t1e", "chunk_*.bin")))]
        if not path_dirs:
            LOAD_ENERGY_GROUP_DIRS = []
            return cls(np.zeros(0, target_dt), dev), [], np.zeros(0, dtype=bool)
        meta = []
        tot_rows = 0
        all_v2 = True
        valid_recs = (E_DTYPE.itemsize, E_DTYPE_S16.itemsize, E_DTYPE_V1.itemsize, E_DTYPE_V1_S16.itemsize)
        for d, p in path_dirs:
            with open(p, "rb") as f:
                head = f.read(16)
            assert head[:4] == b"MLTE", (p, head[:4])
            count, rec = np.frombuffer(head[8:16], "<u4")
            count, rec = int(count), int(rec)
            assert rec in valid_recs, (p, rec)
            if count == 0:
                continue
            if rec not in (E_DTYPE.itemsize, E_DTYPE_S16.itemsize):
                all_v2 = False
            meta.append((d, p, count, rec))
            tot_rows += count
        if tot_rows == 0:
            LOAD_ENERGY_GROUP_DIRS = []
            return cls(np.zeros(0, target_dt), dev), [], np.zeros(0, dtype=bool)
        if not all_v2:
            e_raw = load_energy(dirs, n_scalars=n_scalars)
            e_gd = list(LOAD_ENERGY_GROUP_DIRS)
            e_filt, keep_g = root_groups(e_raw, min_visits, return_mask=True)
            del e_raw
            return cls(e_filt, dev), e_gd, keep_g
        mms = []
        mm_ns = []
        offs = np.empty(len(meta) + 1, dtype=np.int64)
        offs[0] = 0
        for i, (_, p, cnt, rec) in enumerate(meta):
            dt_i = E_DTYPE_S16 if rec == E_DTYPE_S16.itemsize else E_DTYPE
            mms.append(np.memmap(p, dtype=dt_i, mode="r", offset=16, shape=(cnt,)))
            mm_ns.append(N_SCALARS_S16 if rec == E_DTYPE_S16.itemsize else N_SCALARS)
            offs[i + 1] = offs[i] + cnt
        hdr = np.empty(tot_rows, dtype=E_HDR_DTYPE)
        hdr_u8 = hdr.view(np.uint8).reshape(tot_rows, 20)
        chunk_ng = [0] * len(mms)

        def _scan(idx):
            mm_i = mms[idx]
            a, b = int(offs[idx]), int(offs[idx + 1])
            raw = np.ndarray((len(mm_i), mm_i.dtype.itemsize), dtype=np.uint8, buffer=mm_i)
            hdr_u8[a:b] = raw[:, :20]
            chunk_ng[idx] = int((hdr["kind"][a:b] == 0).sum())

        n_workers = min(8, len(mms))
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(_scan, range(len(mms))))
        else:
            _scan(0)
        dir_groups = []
        for (d, _, _, _), ng_c in zip(meta, chunk_ng):
            if dir_groups and dir_groups[-1][0] == d:
                dir_groups[-1][1] += ng_c
            else:
                dir_groups.append([d, ng_c])
        group_dirs = [(d, cnt) for d, cnt in dir_groups]
        LOAD_ENERGY_GROUP_DIRS = group_dirs
        kind = hdr["kind"]
        starts = np.flatnonzero(kind == 0)
        if len(starts) == 0:
            return cls(np.zeros(0, target_dt), dev), group_dirs, np.zeros(0, dtype=bool)
        first = int(starts[0])
        if min_visits > 0:
            k_tail = kind[first:]
            v_f = hdr["visits"][first:].astype(np.float64)
            v_f[k_tail != 1] = 0.0
            tot = np.add.reduceat(v_f, starts - first)
            keep_g = tot >= min_visits
            if not bool(keep_g.any()):
                return cls(np.zeros(0, target_dt), dev), group_dirs, keep_g
        else:
            keep_g = np.ones(len(starts), dtype=bool)
        if first == 0 and bool(keep_g.all()):
            row_map = None
            hdr_use = hdr
        else:
            lens = np.empty(len(starts), dtype=np.int64)
            lens[:-1] = starts[1:] - starts[:-1]
            lens[-1] = tot_rows - starts[-1]
            row_keep = np.repeat(keep_g, lens)
            row_map = (first + np.flatnonzero(row_keep)).astype(np.int64)
            hdr_use = hdr[row_map]
        obj = cls.__new__(cls)
        obj._init_meta(hdr_use, dev)
        obj.n_scalars = n_scalars
        obj._mms = mms
        obj._mm_n_scalars = mm_ns
        obj._chunk_offs = offs
        obj._chunk_offs_hi = offs[1:]
        obj._row_map = row_map
        obj.act = None
        obj.cnt = None
        obj.scal = None
        return obj, group_dirs, keep_g

    def _fill_memmap(self, rows_np, act_np, cnt_np, scal_np):
        if len(rows_np) == 0:
            return
        phys = self._row_map[rows_np] if self._row_map is not None else rows_np
        cids = np.searchsorted(self._chunk_offs_hi, phys, side="right")
        c0 = int(cids[0])
        if bool((cids == c0).all()):
            sub = self._mms[c0][phys - self._chunk_offs[c0]]
            act_np[:] = sub["active"].view(np.int16)
            cnt_np[:] = sub["n_active"]
            scal_np[:] = _convert_e_scalars(sub["scalars"], self.n_scalars)
            return
        order = np.argsort(cids)
        c_sorted = cids[order]
        p_sorted = phys[order]
        splits = np.flatnonzero(np.diff(c_sorted)) + 1
        starts_s = np.empty(len(splits) + 1, dtype=np.int64)
        ends_s = np.empty(len(splits) + 1, dtype=np.int64)
        starts_s[0] = 0
        starts_s[1:] = splits
        ends_s[:-1] = splits
        ends_s[-1] = len(rows_np)
        for s_, e_ in zip(starts_s, ends_s):
            cid = int(c_sorted[s_])
            loc = p_sorted[s_:e_] - self._chunk_offs[cid]
            pos_idx = order[s_:e_]
            sub = self._mms[cid][loc]
            act_np[pos_idx] = sub["active"].view(np.int16)
            cnt_np[pos_idx] = sub["n_active"]
            scal_np[pos_idx] = _convert_e_scalars(sub["scalars"], self.n_scalars)

    def _gather_to_dev(self, rows_cpu):
        m = len(rows_cpu)
        ns = self.n_scalars
        if m == 0:
            return (
                torch.empty((0, MAX_ACTIVE), dtype=torch.int16, device=self.dev),
                torch.empty((0, ns), dtype=torch.float32, device=self.dev),
            )
        if self._mms is not None:
            rows_np = rows_cpu.numpy()
            if self._is_cuda:
                s = self._pin_slot
                self._pin_slot = 1 - s
                if self._pin_ev[s] is not None:
                    self._pin_ev[s].synchronize()
                if self._pin_act[s] is None or self._pin_act[s].shape[0] < m:
                    cap = max(m, 4096)
                    self._pin_act[s] = torch.empty((cap, MAX_ACTIVE), dtype=torch.int16, pin_memory=True)
                    self._pin_cnt[s] = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
                    self._pin_scal[s] = torch.empty((cap, ns), dtype=torch.float32, pin_memory=True)
                pa = self._pin_act[s][:m]
                pc = self._pin_cnt[s][:m]
                ps = self._pin_scal[s][:m]
                self._fill_memmap(rows_np, pa.numpy(), pc.numpy(), ps.numpy())
                act_d = pa.to(self.dev, non_blocking=True)
                cnt_d = pc.to(self.dev, non_blocking=True)
                scal_d = ps.to(self.dev, non_blocking=True)
                _mask_inactive_(act_d, cnt_d)
                ev = self._pin_ev[s]
                if ev is None:
                    ev = torch.cuda.Event()
                    self._pin_ev[s] = ev
                ev.record()
                return act_d, scal_d
            act_t = torch.empty((m, MAX_ACTIVE), dtype=torch.int16)
            cnt_t = torch.empty(m, dtype=torch.uint8)
            scal_t = torch.empty((m, ns), dtype=torch.float32)
            self._fill_memmap(rows_np, act_t.numpy(), cnt_t.numpy(), scal_t.numpy())
            _mask_inactive_(act_t, cnt_t)
            return act_t.to(self.dev), scal_t.to(self.dev)
        if self._is_cuda:
            s = self._pin_slot
            self._pin_slot = 1 - s
            if self._pin_ev[s] is not None:
                self._pin_ev[s].synchronize()
            if self._pin_act[s] is None or self._pin_act[s].shape[0] < m:
                cap = max(m, 4096)
                self._pin_act[s] = torch.empty((cap, MAX_ACTIVE), dtype=self.act.dtype, pin_memory=True)
                self._pin_scal[s] = torch.empty((cap, ns), dtype=self.scal.dtype, pin_memory=True)
            pa = self._pin_act[s][:m]
            ps = self._pin_scal[s][:m]
            torch.index_select(self.act, 0, rows_cpu, out=pa)
            torch.index_select(self.scal, 0, rows_cpu, out=ps)
            act_d = pa.to(self.dev, non_blocking=True)
            scal_d = ps.to(self.dev, non_blocking=True)
            ev = self._pin_ev[s]
            if ev is None:
                ev = torch.cuda.Event()
                self._pin_ev[s] = ev
            ev.record()
            return act_d, scal_d
        return self.act[rows_cpu].to(self.dev), self.scal[rows_cpu].to(self.dev)

    def x_cpu(self, rows_cpu):
        act_d, scal_d = self._gather_to_dev(rows_cpu)
        return dense_masked(act_d, scal_d)

    def planes_scal_cpu(self, rows_cpu):
        act_d, scal_d = self._gather_to_dev(rows_cpu)
        return sparse_planes_masked(act_d), scal_d

    def x(self, rows):
        r = rows.cpu() if rows.device.type != "cpu" else rows
        return self.x_cpu(r)

    def root_board_state_cpu(self):
        """Return `(active_u16, n_active_u8, scalars_f32)` numpy arrays for the `self.n` root rows."""
        m = self.n
        ns = self.n_scalars
        if m == 0:
            return (
                np.empty((0, MAX_ACTIVE), dtype=np.uint16),
                np.empty(0, dtype=np.uint8),
                np.empty((0, ns), dtype=np.float32),
            )
        if self._mms is not None:
            act_i16 = np.empty((m, MAX_ACTIVE), dtype=np.int16)
            cnt_u8 = np.empty(m, dtype=np.uint8)
            scal_f32 = np.empty((m, ns), dtype=np.float32)
            self._fill_memmap(self.root_cpu.numpy(), act_i16, cnt_u8, scal_f32)
            return act_i16.view(np.uint16), cnt_u8, scal_f32
        r = self.root_cpu
        return (
            self.act[r].numpy().view(np.uint16),
            self.cnt[r].numpy().astype(np.uint8, copy=False),
            self.scal[r].numpy(),
        )


ENERGY_TARGET = {
    "kind": "visits",
    "tau": 0.02,
    "cq_visit": 50.0,
    "cq_scale": 0.1,
    "rng": np.random.default_rng(0),
    "strat_top": 0,
    "pair_rel": False,
    "l2": 0.0,
    "var_l2": 0.0,
    "within_fate_weight": 0.0,
    "within_fate_dq": 0.006,
    "within_fate_min_visits": 0,
    "v0_distill_weight": 0.0,
    "v0_tau": 0.05,
}


def _energy_v0_kl(e_u, sv_u, tau):
    """Shift-invariant, scale-calibrated listwise KL(softmax(sv_u / tau) || softmax(e_u))
    over `n == 1` finite-`sv` children in one energy group. Caller guarantees len(e_u) >= 2 and tau > 0."""
    log_tgt = F.log_softmax(sv_u / tau, dim=0)
    tgt = torch.exp(log_tgt)
    log_p = F.log_softmax(e_u, dim=0)
    return (tgt * (log_tgt - log_p)).sum()


def energy_targets(es, rows, grp, n_groups):
    """Per child its target share in its group. `visits`: visit shares.
    `value`: softmax of searched values / tau. `cq` (Gumbel MuZero's
    completed-Q policy): softmax(log prior + (cq_visit + max visits) *
    cq_scale * q), q min-max normalized per group. `boltz_ver_neg` /
    `pairwise_ver` use their compact subset path in `energy_loss`, and report
    standard full-group Boltzmann `softmax(q / tau)` here (e.g. in `holdout`).
    Groups from records without values (version 1) fall back to visit shares."""
    with _fp32():
        dev = rows.device
        n = es.visits[rows]
        tot = torch.zeros(n_groups, device=dev).index_add_(0, grp, n)
        vis = n / tot[grp].clamp(min=1e-9)
        kind = ENERGY_TARGET["kind"]
        if kind == "visits":
            return vis
        if kind == "smooth":
            # LATGEN_ENERGY_SMOOTH data (2026-11-14): visits beyond the first pooled over near-duplicate turns.
            m = torch.nan_to_num(es.sv[rows], nan=0.0).clamp(min=0.0)
            mt = torch.zeros(n_groups, device=dev).index_add_(0, grp, m)
            return torch.where(mt[grp] > 0, m / mt[grp].clamp(min=1e-9), vis)
        if kind == "visits1":
            # Without each child's first visit (its value evaluation when widening found it; user 2026-11-14, as
            # KataGo's policy target pruning): ~half of a root's visit target was that floor over ~450 sampled turns.
            # Groups where no child got a second visit fall back to visit shares.
            m = (n - 1.0).clamp(min=0.0)
            mt = torch.zeros(n_groups, device=dev).index_add_(0, grp, m)
            return torch.where(mt[grp] > 0, m / mt[grp].clamp(min=1e-9), vis)
        q = es.q[rows]
        bad = torch.zeros(n_groups, device=dev).index_add_(0, grp, torch.isnan(q).float()) > 0
        q = torch.nan_to_num(q, nan=0.0)
        if kind in ("value", "boltz_ver_neg", "pairwise_ver"):
            score = q / ENERGY_TARGET["tau"]
        else:
            big = torch.full((n_groups,), -1e30, device=dev)
            qmax = big.scatter_reduce(0, grp, q, "amax")
            qmin = -big.scatter_reduce(0, grp, -q, "amax")
            qn = (q - qmin[grp]) / (qmax - qmin).clamp(min=1e-6)[grp]
            nmax = big.scatter_reduce(0, grp, n, "amax")
            sigma = (ENERGY_TARGET["cq_visit"] + nmax[grp]) * ENERGY_TARGET["cq_scale"]
            lp = torch.log(torch.nan_to_num(es.prior[rows], nan=1.0).clamp(min=1e-9))
            score = lp + sigma * qn
        t = torch.exp(group_log_softmax(score, grp, n_groups))
        return torch.where(bad[grp], vis, t)


def _energy_subset_batch(es, g_cpu, kind, rng, include_v0_extra=False):
    """Pre-select verified (`visits >= 2`) + up to 48 bad unverified (`visits < 2`,
    `q < max_ver_q - 0.02`, or lowest-q fallback for `pairwise_ver`) children per group
    BEFORE `T2Net.forward_energy` (3.5x-5x fewer rows/step; exact `minions_energy_lab.py` rules).
    When `include_v0_extra=True`, appends all remaining `visits == 1` finite-`sv` kids per group
    after `[vi, bad_u]` and returns a 5-tuple `(kept_g, counts, nvers, nbads, rows_parts)`."""
    g_list = g_cpu.tolist()
    child_np = es.child_cpu.numpy()
    off_np = es.off_cpu.numpy()
    nk_np = es.nkids_cpu.numpy()
    v_np = es.visits_cpu_np
    q_np = es.q_cpu_np
    sv_np = es.sv_cpu_np if include_v0_extra else None
    kept_g, counts, nvers, nbads, rows_parts = [], [], [], [], []
    is_pair = kind == "pairwise_ver"
    strat_top = int(ENERGY_TARGET.get("strat_top", 0))
    for gi in g_list:
        nk = int(nk_np[gi])
        if nk < 2:
            continue
        o = int(off_np[gi])
        rg = child_np[o : o + nk]
        qg = q_np[rg]
        vg = v_np[rg]
        valid = ~np.isnan(qg)
        vi = rg[valid & (vg >= 2.0)]
        if len(vi) < 2:
            continue
        if is_pair and len(vi) > 96:
            if strat_top > 0:
                k_top = min(strat_top, 96)
                # Top-K verified kids by descending visits (deterministic ascending row-index tie-break)
                # plus uniform random coverage from the remaining verified kids.
                vi_sorted = vi[np.lexsort((vi, -v_np[vi]))]
                if k_top < 96:
                    vi_rem = rng.choice(vi_sorted[k_top:], size=96 - k_top, replace=False)
                    vi = np.concatenate([vi_sorted[:k_top], vi_rem])
                else:
                    vi = vi_sorted[:96]
            else:
                vi = rng.choice(vi, size=96, replace=False)
        q_vi = q_np[vi]
        if is_pair and float(q_vi.max() - q_vi.min()) <= 0.015:
            continue
        ui = rg[valid & (vg < 2.0)]
        bad_u = ui[q_np[ui] < float(q_vi.max()) - 0.02] if len(ui) > 0 else ui
        if len(bad_u) > 48:
            bad_u = rng.choice(bad_u, size=48, replace=False)
        elif is_pair and len(bad_u) == 0 and len(ui) > 0:
            k_take = min(48, len(ui))
            bad_u = ui[np.argpartition(q_np[ui], k_take - 1)[:k_take]] if len(ui) > k_take else ui
        if include_v0_extra:
            n1_fin = rg[(vg == 1.0) & np.isfinite(sv_np[rg])]
            if len(bad_u) > 0 and len(n1_fin) > 0:
                extra_u = n1_fin[~np.isin(n1_fin, bad_u)]
            else:
                extra_u = n1_fin
            parts = [vi]
            if len(bad_u) > 0:
                parts.append(bad_u)
            if len(extra_u) > 0:
                parts.append(extra_u)
            rows_g = np.concatenate(parts) if len(parts) > 1 else vi
            nbads.append(len(bad_u))
        else:
            rows_g = np.concatenate([vi, bad_u]) if len(bad_u) > 0 else vi
        kept_g.append(gi)
        counts.append(len(rows_g))
        nvers.append(len(vi))
        rows_parts.append(rows_g)
    if not kept_g:
        if include_v0_extra:
            return torch.empty(0, dtype=torch.int64), [], [], [], []
        return torch.empty(0, dtype=torch.int64), [], [], []
    if include_v0_extra:
        return torch.tensor(kept_g, dtype=torch.int64), counts, nvers, nbads, rows_parts
    return torch.tensor(kept_g, dtype=torch.int64), counts, nvers, rows_parts


def energy_chunks(cnt, max_kids):
    """Contiguous ranges of groups holding at most `max_kids` children each
    (a bigger group alone)."""
    out, start, tot = [], 0, 0
    for i, k in enumerate(cnt.tolist()):
        if i > start and tot + k > max_kids:
            out.append((start, i))
            start, tot = i, 0
        tot += k
    out.append((start, len(cnt)))
    return out


def _energy_chunk_rows_cpu(es, gc_cpu, cc_cpu):
    grp_cpu = torch.repeat_interleave(torch.arange(len(gc_cpu), dtype=torch.int64), cc_cpu)
    if len(grp_cpu) == 0:
        return grp_cpu, torch.empty(0, dtype=torch.int64)
    first = torch.repeat_interleave(torch.cumsum(cc_cpu, 0) - cc_cpu, cc_cpu)
    rows_cpu = es.child_cpu[torch.repeat_interleave(es.off_cpu[gc_cpu], cc_cpu) + torch.arange(len(grp_cpu), dtype=torch.int64) - first]
    return grp_cpu, rows_cpu


def _accum_sharpness_chunk(e, p, n, sv, cc_list, out):
    """Accumulate the 7 sharpness read-outs over a chunk's contiguous groups on CPU (zero per-group GPU syncs)."""
    e_c = e.float().cpu()
    p_c = p.float().cpu()
    n_c = n.float().cpu()
    sv_c = torch.nan_to_num(sv, nan=0.0).float().cpu()
    lo = 0
    for k in cc_list:
        if k <= 0:
            continue
        hi = lo + k
        nk, pk, ek, sk = n_c[lo:hi], p_c[lo:hi], e_c[lo:hi], sv_c[lo:hi]
        lo = hi
        order = torch.argsort(nk, descending=True)
        top_e = int(torch.argmax(ek))
        top_n = int(order[0])
        out[0] += float(pk[top_n])
        out[1] += float(pk[order[:10]].sum())
        out[2] += float(top_e == top_n or nk[top_e] == nk[top_n])
        out[3] += float(pk[nk <= 1].sum())
        out[4] += float(ek.std()) if k > 1 else 0.0
        fam = sk >= 0.5 * sk.max()
        out[5] += float(pk[fam].sum())
        out[6] += float(fam[top_e])


@torch.no_grad()
def energy_sharpness(trunk, t2, es, g, max_kids=None):
    """Target-independent energy read-outs over groups `g` (user 2026-11-14, policy sharpness): the softmax's mass
    on the most-visited child and on the 10 most visited, how often the top energy is the most-visited child, its
    mass on children with one visit, and the energies' sd within a group. Sums over the groups (divide by len(g))."""
    g_cpu = g.cpu() if g.device.type != "cpu" else g
    dev = es.visits.device
    out_np = np.zeros(7, dtype=np.float64)
    if len(g_cpu) == 0:
        return torch.zeros(7, device=g.device)
    rx = es.x_cpu(es.root_cpu[g_cpu])
    h = trunk.forward_trunk(rx) if hasattr(trunk, "forward_trunk") else trunk(rx)[0]
    cnt_cpu = es.nkids_cpu[g_cpu]
    ranges = energy_chunks(cnt_cpu, max_kids) if max_kids else [(0, len(g_cpu))]
    for a, b in ranges:
        gc_cpu, cc_cpu = g_cpu[a:b], cnt_cpu[a:b]
        grp_cpu, rows_cpu = _energy_chunk_rows_cpu(es, gc_cpu, cc_cpu)
        if len(rows_cpu) == 0:
            continue
        grp_dev = grp_cpu.to(dev, non_blocking=True)
        rows_dev = rows_cpu.to(dev, non_blocking=True)
        planes, scal = es.planes_scal_cpu(rows_cpu)
        e = t2.forward_energy(h[a:b], grp_dev, planes, scal)
        p = torch.exp(group_log_softmax(e, grp_dev, b - a))
        _accum_sharpness_chunk(e, p, es.visits[rows_dev], es.sv[rows_dev], cc_cpu.tolist(), out_np)
    return torch.from_numpy(out_np.astype(np.float32)).to(g.device)


def _pairwise_ver_chunk_loss(
    e_all,
    q_all,
    counts_c,
    nvers_c,
    nbads_c,
    ng,
    pair_rel=False,
    tau2_all=None,
    wf_weight=0.0,
    wf_dq=0.006,
    wf_min_visits=0,
    planes=None,
    nflags=None,
    energy_l2=0.0,
    energy_var_l2=0.0,
    v0_w=0.0,
    v0_tau=0.05,
    vis_all=None,
    sv_all=None,
    grp_dev=None,
):
    """Vectorized chunk loss for `pairwise_ver` (replaces the per-group Python loop with
    padded [G, V, V] / [G, V, B] masked tensor ops; bit-exact fate comparison via packed int64 words)."""
    G = len(counts_c)
    if G == 0 or e_all.numel() == 0:
        return e_all.new_tensor(0.0)
    dev = e_all.device
    V = max(nvers_c)
    B = max(nbads_c)
    offs_list = [0] * G
    acc = 0
    for idx_g, c_k in enumerate(counts_c):
        offs_list[idx_g] = acc
        acc += c_k
    meta_dev = torch.tensor([offs_list, list(nvers_c), list(nbads_c)], dtype=torch.int64).to(dev, non_blocking=True)
    offs_t, nv_t, nb_t = meta_dev[0], meta_dev[1], meta_dev[2]

    v_col = torch.arange(V, device=dev, dtype=torch.int64)[None, :]
    v_mask = v_col < nv_t[:, None]
    v_idx = torch.where(v_mask, offs_t[:, None] + v_col, 0)
    qv = q_all[v_idx]
    ev = e_all[v_idx]
    vv_valid = v_mask[:, :, None] & v_mask[:, None, :]
    dq = qv[:, :, None] - qv[:, None, :]
    de = ev[:, :, None] - ev[:, None, :]
    mask_vv = vv_valid & (dq > 0.015)
    if pair_rel:
        tv = tau2_all[v_idx]
        rel_denom = torch.sqrt(tv[:, :, None] + tv[:, None, :] + 0.0016)
        w = torch.where(mask_vv, dq / rel_denom, 0.0)
    else:
        tv = None
        rel_denom = None
        w = torch.where(mask_vv, dq, 0.0)
    sp = F.softplus(-de)
    w_sum = w.sum(dim=(1, 2))
    loss_all = (w * sp).sum(dim=(1, 2)) / w_sum.clamp(min=1e-6)

    if wf_weight > 0.0:
        fates_u8 = _lview_fates_key_from_nflags(nflags) if nflags is not None else _lview_fates_key(planes)
        fates_w = _pack_fates_words(fates_u8)
        fg_w = fates_w[v_idx]
        same_fate = fg_w[:, :, None, 0] == fg_w[:, None, :, 0]
        for wi in range(1, fg_w.shape[-1]):
            same_fate &= fg_w[:, :, None, wi] == fg_w[:, None, :, wi]
        wf_mask = vv_valid & same_fate & (dq > wf_dq)
        if wf_min_visits > 0:
            if vis_all is None:
                raise ValueError("wf_min_visits > 0 requires vis_all")
            nv_ok = vis_all[v_idx] >= float(wf_min_visits)
            wf_mask = wf_mask & nv_ok[:, :, None] & nv_ok[:, None, :]
        if pair_rel:
            w_wf = torch.where(wf_mask, dq / rel_denom, 0.0)
        else:
            w_wf = torch.where(wf_mask, dq, 0.0)
        w_wf_sum = w_wf.sum(dim=(1, 2))
        loss_wf = (w_wf * sp).sum(dim=(1, 2)) / w_wf_sum.clamp(min=1e-6)
        loss_vv = torch.where(
            w_wf_sum > 0,
            torch.where(w_sum > 0, (1.0 - wf_weight) * loss_all + wf_weight * loss_wf, loss_wf),
            loss_all,
        )
    else:
        loss_vv = loss_all

    if B > 0:
        b_col = torch.arange(B, device=dev, dtype=torch.int64)[None, :]
        b_mask = b_col < nb_t[:, None]
        b_idx = torch.where(b_mask, (offs_t + nv_t)[:, None] + b_col, 0)
        qb = q_all[b_idx]
        eb = e_all[b_idx]
        vb_valid = v_mask[:, :, None] & b_mask[:, None, :]
        dq2 = qv[:, :, None] - qb[:, None, :]
        de2 = ev[:, :, None] - eb[:, None, :]
        mask_vu = vb_valid & (dq2 > 0.04)
        if pair_rel:
            tb = tau2_all[b_idx]
            w2 = torch.where(mask_vu, dq2 / torch.sqrt(tv[:, :, None] + tb[:, None, :] + 0.0016), 0.0)
        else:
            w2 = torch.where(mask_vu, dq2, 0.0)
        w2_sum = w2.sum(dim=(1, 2))
        loss_vu = (w2 * F.softplus(-de2)).sum(dim=(1, 2)) / w2_sum.clamp(min=1e-6)
        lg = torch.where((nb_t > 0) & (w2_sum > 0), 0.7 * loss_vv + 0.3 * loss_vu, loss_vv)
    else:
        lg = loss_vv

    if energy_l2 > 0.0:
        ev_sq_mean = torch.where(v_mask, ev.pow(2), 0.0).sum(dim=1) / nv_t.clamp(min=1).float()
        lg = lg + energy_l2 * ev_sq_mean
    if energy_var_l2 > 0.0:
        nv_f = nv_t.clamp(min=1).float()
        ev_mean = torch.where(v_mask, ev, 0.0).sum(dim=1) / nv_f
        ev_var = torch.where(v_mask, (ev - ev_mean[:, None]).pow(2), 0.0).sum(dim=1) / nv_f
        lg = lg + energy_var_l2 * ev_var

    c_ce = lg.sum() / ng

    if v0_w > 0.0:
        v0_m = (vis_all == 1.0) & torch.isfinite(sv_all)
        v0_cnt = torch.zeros(G, dtype=torch.int64, device=dev).index_add_(0, grp_dev, v0_m.to(torch.int64))
        v0_row = v0_m & (v0_cnt[grp_dev] >= 2)
        if bool(v0_row.any()):
            g_v0 = grp_dev[v0_row]
            log_tgt = group_log_softmax(sv_all[v0_row] / v0_tau, g_v0, G)
            tgt = torch.exp(log_tgt)
            log_p = group_log_softmax(e_all[v0_row], g_v0, G)
            c_ce = c_ce + (v0_w * (tgt * (log_tgt - log_p)).sum()) / ng

    return c_ce


def energy_loss(trunk, t2, es, g, grad_trunk=True, max_kids=None, backward_scale=None, amp_ctx=None, scaler=None, detach_body=False):
    """Energy head loss over groups `g` (`energy_targets`, or compact verified+negatives
    subset path for `boltz_ver_neg` / `pairwise_ver`, cutting T2Net rows 3.5x-5x);
    and its floor (the targets' entropy, 0 for `pairwise_ver`).

    `max_kids`: tier 2 runs over chunks of whole groups of at most that many
    children. The loss is per group, so chunking is exact; in training mode
    only BatchNorm's batch statistics differ. `backward_scale`: each chunk's
    share of backward_scale * ce is back-propagated as soon as it is computed,
    so only one chunk's activations are held, and the returned ce is detached.
    Trunk gradients are accumulated into `h_grad` and back-propagated through
    `trunk` ONCE after the chunk loop (exact chain rule, avoiding N_chunks
    redundant trunk backwards)."""
    g_cpu = g.cpu() if g.device.type != "cpu" else g
    dev = es.visits.device
    if len(g_cpu) == 0:
        z = torch.zeros((), device=dev)
        return z, z
    ctx = amp_ctx if amp_ctx is not None else _fp32
    kind = ENERGY_TARGET["kind"]
    v0_w = float(ENERGY_TARGET.get("v0_distill_weight", 0.0))
    v0_tau = float(ENERGY_TARGET.get("v0_tau", 0.05))
    if not math.isfinite(v0_w) or v0_w < 0.0:
        raise ValueError(f"ENERGY_TARGET['v0_distill_weight'] must be finite and >= 0, got {v0_w}")
    if v0_w > 0.0 and (not math.isfinite(v0_tau) or v0_tau <= 0.0):
        raise ValueError(f"ENERGY_TARGET['v0_tau'] must be finite and > 0, got {v0_tau}")
    use_subset = kind in ("boltz_ver_neg", "pairwise_ver")
    if use_subset:
        rng = ENERGY_TARGET.get("rng")
        if rng is None:
            rng = np.random.default_rng()
        if v0_w > 0.0:
            g_cpu, counts, nvers, nbads, rows_parts = _energy_subset_batch(es, g_cpu, kind, rng, include_v0_extra=True)
        else:
            g_cpu, counts, nvers, rows_parts = _energy_subset_batch(es, g_cpu, kind, rng)
            nbads = [c - nv for c, nv in zip(counts, nvers)]
        if len(g_cpu) == 0:
            z = torch.zeros((), device=dev)
            return z, z
        cnt_cpu = torch.tensor(counts, dtype=torch.int64)
    else:
        cnt_cpu = es.nkids_cpu[g_cpu]
    rx = es.x_cpu(es.root_cpu[g_cpu])
    use_grad_trunk = grad_trunk and not detach_body
    body_mods, body_modes = [], []
    if detach_body:
        ehead_set = set(t2.ehead.modules()) if hasattr(t2, "ehead") else set()
        body_mods = [m for m in list(trunk.modules()) + list(t2.modules()) if m not in ehead_set]
        body_modes = [m.training for m in body_mods]
        for m in body_mods:
            m.training = False
    try:
        with torch.set_grad_enabled(use_grad_trunk and torch.is_grad_enabled()):
            with ctx():
                h = trunk.forward_trunk(rx) if hasattr(trunk, "forward_trunk") else trunk(rx)[0]
        ng = max(len(g_cpu), 1)
        ranges = energy_chunks(cnt_cpu, max_kids) if max_kids else [(0, len(g_cpu))]
        decouple_trunk = backward_scale is not None and use_grad_trunk and torch.is_grad_enabled() and h.requires_grad
        h_grad = torch.zeros_like(h) if decouple_trunk else None
        any_grad = False
        ce = torch.zeros((), device=dev)
        hf = torch.zeros((), device=dev)
        for a, b in ranges:
            gc_cpu, cc_cpu = g_cpu[a:b], cnt_cpu[a:b]
            if use_subset:
                grp_cpu = torch.repeat_interleave(torch.arange(b - a, dtype=torch.int64), cc_cpu)
                if len(grp_cpu) == 0:
                    continue
                rows_cpu = torch.from_numpy(np.concatenate(rows_parts[a:b]).astype(np.int64, copy=False))
            else:
                grp_cpu, rows_cpu = _energy_chunk_rows_cpu(es, gc_cpu, cc_cpu)
                if len(rows_cpu) == 0:
                    continue
            grp_dev = grp_cpu.to(dev, non_blocking=True)
            rows_dev = rows_cpu.to(dev, non_blocking=True)
            planes, scal = es.planes_scal_cpu(rows_cpu)
            h_in = h[a:b].detach().requires_grad_(True) if decouple_trunk else h[a:b]
            with ctx():
                e = t2.forward_energy(h_in, grp_dev, planes, scal, detach=detach_body)
            with _fp32():
                energy_l2 = float(ENERGY_TARGET.get("l2", 0.0))
                if kind == "boltz_ver_neg":
                    if v0_w > 0.0:
                        e_all = e.float()
                        vis_all = es.visits[rows_dev].float()
                        sv_all = es.sv[rows_dev].float()
                        is_bvn_np = np.zeros(len(rows_cpu), dtype=np.bool_)
                        is_neg_parts = []
                        lo = 0
                        for cnt_k, nv_k, nb_k in zip(counts[a:b], nvers[a:b], nbads[a:b]):
                            u_end = nv_k + nb_k
                            is_bvn_np[lo : lo + u_end] = True
                            is_neg_parts.append(np.zeros(nv_k, dtype=np.float32))
                            if nb_k > 0:
                                is_neg_parts.append(np.ones(nb_k, dtype=np.float32))
                            lo += cnt_k
                        bvn_mask = torch.from_numpy(is_bvn_np).to(dev, non_blocking=True)
                        is_neg_dev = torch.from_numpy(np.concatenate(is_neg_parts)).to(dev, non_blocking=True)
                        q_sub = es.q[rows_dev[bvn_mask]].float() - 0.01 * is_neg_dev
                        lp = group_log_softmax(e[bvn_mask], grp_dev[bvn_mask], b - a)
                        tgt = torch.exp(group_log_softmax(q_sub / ENERGY_TARGET["tau"], grp_dev[bvn_mask], b - a))
                        c_ce = -(tgt * lp).sum() / ng
                        if energy_l2 > 0.0:
                            l2_sum = e_all.new_tensor(0.0)
                            lo = 0
                            for cnt_k, nv_k in zip(counts[a:b], nvers[a:b]):
                                l2_sum = l2_sum + e_all[lo : lo + nv_k].pow(2).mean()
                                lo += cnt_k
                            c_ce = c_ce + (energy_l2 * l2_sum) / ng
                        v0_sum = e_all.new_tensor(0.0)
                        lo = 0
                        for cnt_k in counts[a:b]:
                            hi = lo + cnt_k
                            v0_m = (vis_all[lo:hi] == 1.0) & torch.isfinite(sv_all[lo:hi])
                            if int(v0_m.sum().item()) >= 2:
                                v0_sum = v0_sum + _energy_v0_kl(e_all[lo:hi][v0_m], sv_all[lo:hi][v0_m], v0_tau)
                            lo = hi
                        c_ce = c_ce + (v0_w * v0_sum) / ng
                        c_hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / ng
                    else:
                        is_neg_np = np.empty(len(rows_cpu), dtype=np.float32)
                        lo = 0
                        for cnt_k, nv_k in zip(counts[a:b], nvers[a:b]):
                            is_neg_np[lo : lo + nv_k] = 0.0
                            is_neg_np[lo + nv_k : lo + cnt_k] = 1.0
                            lo += cnt_k
                        is_neg_dev = torch.from_numpy(is_neg_np).to(dev, non_blocking=True)
                        q_sub = es.q[rows_dev].float() - 0.01 * is_neg_dev
                        lp = group_log_softmax(e, grp_dev, b - a)
                        tgt = torch.exp(group_log_softmax(q_sub / ENERGY_TARGET["tau"], grp_dev, b - a))
                        c_ce = -(tgt * lp).sum() / ng
                        if energy_l2 > 0.0:
                            e_all = e.float()
                            l2_sum = e_all.new_tensor(0.0)
                            lo = 0
                            for cnt_k, nv_k in zip(counts[a:b], nvers[a:b]):
                                l2_sum = l2_sum + e_all[lo : lo + nv_k].pow(2).mean()
                                lo += cnt_k
                            c_ce = c_ce + (energy_l2 * l2_sum) / ng
                        c_hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / ng
                elif kind == "pairwise_ver":
                    pair_rel = bool(ENERGY_TARGET.get("pair_rel", False))
                    wf_weight = float(ENERGY_TARGET.get("within_fate_weight", 0.0))
                    wf_dq = float(ENERGY_TARGET.get("within_fate_dq", 0.006))
                    wf_min_visits = int(ENERGY_TARGET.get("within_fate_min_visits", 0))
                    energy_var_l2 = float(ENERGY_TARGET.get("var_l2", 0.0))
                    q_all = es.q[rows_dev].float()
                    e_all = e.float()
                    vis_all = es.visits[rows_dev].float() if (pair_rel or v0_w > 0.0 or (wf_weight > 0.0 and wf_min_visits > 0)) else None
                    sv_all = es.sv[rows_dev].float() if v0_w > 0.0 else None
                    tau2_all = (0.032 / (vis_all - 1.0).clamp(min=1.0).pow(0.53)) if pair_rel else None
                    c_ce = _pairwise_ver_chunk_loss(
                        e_all,
                        q_all,
                        counts[a:b],
                        nvers[a:b],
                        nbads[a:b],
                        ng,
                        pair_rel=pair_rel,
                        tau2_all=tau2_all,
                        wf_weight=wf_weight,
                        wf_dq=wf_dq,
                        wf_min_visits=wf_min_visits,
                        planes=planes if wf_weight > 0.0 else None,
                        energy_l2=energy_l2,
                        energy_var_l2=energy_var_l2,
                        v0_w=v0_w,
                        v0_tau=v0_tau,
                        vis_all=vis_all,
                        sv_all=sv_all,
                        grp_dev=grp_dev,
                    )
                    c_hf = e_all.new_tensor(0.0)
                else:
                    lp = group_log_softmax(e, grp_dev, b - a)
                    tgt = energy_targets(es, rows_dev, grp_dev, b - a)
                    c_ce = -(tgt * lp).sum() / ng
                    if energy_l2 > 0.0:
                        c_ce = c_ce + energy_l2 * e.float().pow(2).mean() * ((b - a) / ng)
                    if v0_w > 0.0:
                        e_all = e.float()
                        vis_all = es.visits[rows_dev].float()
                        sv_all = es.sv[rows_dev].float()
                        v0_sum = e_all.new_tensor(0.0)
                        lo = 0
                        for cnt_k in cc_cpu.tolist():
                            hi = lo + cnt_k
                            v0_m = (vis_all[lo:hi] == 1.0) & torch.isfinite(sv_all[lo:hi])
                            if int(v0_m.sum().item()) >= 2:
                                v0_sum = v0_sum + _energy_v0_kl(e_all[lo:hi][v0_m], sv_all[lo:hi][v0_m], v0_tau)
                            lo = hi
                        c_ce = c_ce + (v0_w * v0_sum) / ng
                    c_hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / ng
            if backward_scale is not None and c_ce.requires_grad:
                loss_chunk = backward_scale * c_ce
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss_chunk).backward()
                else:
                    loss_chunk.backward()
                if decouple_trunk and h_in.grad is not None:
                    h_grad[a:b] = h_in.grad
                    any_grad = True
                c_ce = c_ce.detach()
            ce = ce + c_ce
            hf = hf + c_hf
        if decouple_trunk and any_grad:
            h.backward(h_grad)
        return ce, hf
    finally:
        for m, t_ in zip(body_mods, body_modes):
            m.training = t_


# =============================================================================
# Arb24 Binary I/O (`MLRS`/`MSTA`/`MLA2`/`MLAE`), `RosterBank`, Datasets & Losses
# =============================================================================


def _write_chunk_file(path, magic, arr, version=ARB_BIN_VERSION):
    """Write a 16-byte header (`magic[4], version:u32, count:u32, rec_bytes:u32`) + raw records."""
    arr = np.ascontiguousarray(arr)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header = magic + np.array([version, len(arr), arr.dtype.itemsize], dtype="<u4").tobytes()
    with open(path, "wb") as f:
        f.write(header)
        if len(arr):
            f.write(arr.tobytes())


def pad_necro_scalars(scal):
    """Pad `s18` global scalars `[..., 18]` -> `s22` `[..., 22]` with Basic Necro defaults `[1.0, 1.0, 0.0, 0.0]`."""
    a = np.asarray(scal, dtype=np.float32)
    if a.shape[-1] == N_GLOBAL_SCALARS_S22:
        return np.ascontiguousarray(a, dtype=np.float32)
    assert a.shape[-1] == N_GLOBAL_SCALARS_S18, a.shape
    out = np.empty(a.shape[:-1] + (N_GLOBAL_SCALARS_S22,), dtype=np.float32)
    out[..., :N_GLOBAL_SCALARS_S18] = a
    out[..., N_GLOBAL_SCALARS_S18:] = np.asarray(LEGACY_NECRO_SCALARS, dtype=np.float32)
    return out


def convert_arb_scalars(scal, target_ns, necro_sel_pad=None):
    """Convert arb24 global scalars across `n_scalars in {18, 22, 36, 50}`.
    When widening to `36` or `50`, populates `sc[..., 22:36]` from `necro_sel_pad` (oriented by `side` from `RosterBank`)
    or zeros when `necro_sel_pad is None`, and zero-fills `sc[..., 36:50]` when widening to `50`."""
    a = np.asarray(scal, dtype=np.float32)
    src_ns = int(a.shape[-1])
    tgt = int(target_ns)
    assert src_ns in VALID_ARB_N_SCALARS and tgt in VALID_ARB_N_SCALARS, (src_ns, tgt)
    if src_ns == tgt:
        return np.ascontiguousarray(a, dtype=np.float32)
    if tgt < src_ns:
        return np.ascontiguousarray(a[..., :tgt], dtype=np.float32)
    out = np.empty(a.shape[:-1] + (tgt,), dtype=np.float32)
    out[..., :src_ns] = a
    if src_ns == N_GLOBAL_SCALARS_S18:
        out[..., N_GLOBAL_SCALARS_S18:N_GLOBAL_SCALARS_S22] = np.asarray(LEGACY_NECRO_SCALARS, dtype=np.float32)
    if src_ns < N_GLOBAL_SCALARS_S36 and tgt >= N_GLOBAL_SCALARS_S36:
        if necro_sel_pad is not None:
            out[..., N_GLOBAL_SCALARS_S22:N_GLOBAL_SCALARS_S36] = np.asarray(necro_sel_pad, dtype=np.float32)
        else:
            out[..., N_GLOBAL_SCALARS_S22:N_GLOBAL_SCALARS_S36] = 0.0
    if src_ns < N_GLOBAL_SCALARS_S50 and tgt >= N_GLOBAL_SCALARS_S50:
        out[..., N_GLOBAL_SCALARS_S36:N_GLOBAL_SCALARS_S50] = 0.0
    return out


def mlrs_entry_to_necro_sel_pad(entry, side):
    """Compute mover-relative 14-float `necro_sel_pad` (`[used_me[0..6], used_opp[0..6], 0.0, 0.0]`)
    from an `MLRS_V2_DTYPE` entry and perspective `side in (0, 1)` (swapping `used_me <-> used_opp`
    when `side == 1`). Satisfies Invariant 2 on legacy `s18`/`s22` chunks upgraded to `s36`."""
    out = np.zeros(N_NECRO_SEL_SCALARS, dtype=np.float32)
    if "necros" not in entry.dtype.names or "necro_econ" not in entry.dtype.names:
        return out
    me = int(side)
    opp = me ^ 1
    for off, s in ((0, me), (N_ADV_NECROS, opp)):
        key = (bytes(entry["necros"][s].tobytes()), int(entry["necro_econ"][s, 0]), int(entry["necro_econ"][s, 1]))
        slot = _NECRO_KEY_TO_ADV_SLOT.get(key)
        if slot is not None:
            out[off + slot] = 1.0
    return out


def _resolve_necro_spec(spec):
    if isinstance(spec, str):
        if spec in NECRO_SPECS_SPELLS:
            return NECRO_SPECS_SPELLS[spec]
        raise ValueError(f"unknown necro spec name {spec!r}; valid={sorted(NECRO_SPECS_SPELLS)}")
    udef, base_inc, extra_z = spec
    return udef, int(base_inc), int(extra_z)


def set_mlrs_necros(entry, necro_p0="basic", necro_p1="basic"):
    """Populate `necros` and `necro_econ` on an `MLRS_V2_DTYPE` entry (mutates and returns `entry`)."""
    for side, sp in ((0, necro_p0), (1, necro_p1)):
        udef, base_inc, extra_z = _resolve_necro_spec(sp)
        entry["necros"][side] = udef
        entry["necro_econ"][side, 0] = base_inc
        entry["necro_econ"][side, 1] = extra_z
    return entry


def mlrs_v1_to_v2(arr):
    """Normalize `MLRS` v1 (`200B`) or v2 (`220B`) structured array -> canonical `MLRS_V2_DTYPE` (`220B`),
    hydrating v1 rows with `[NECRO_BASIC, NECRO_BASIC]`."""
    a = np.asarray(arr)
    if a.dtype == MLRS_V2_DTYPE:
        return np.ascontiguousarray(a)
    a1 = np.ascontiguousarray(a, dtype=MLRS_V1_DTYPE)
    out = np.empty(len(a1), dtype=MLRS_V2_DTYPE)
    if len(a1):
        out["avail"] = a1["avail"]
        out["slots"] = a1["slots"]
        out["necros"][:, 0] = NECRO_BASIC_DEF
        out["necros"][:, 1] = NECRO_BASIC_DEF
        out["necro_econ"][:, 0, 0] = NECRO_BASIC_BASE_INCOME
        out["necro_econ"][:, 0, 1] = NECRO_BASIC_EXTRA_ZOMBIES
        out["necro_econ"][:, 1, 0] = NECRO_BASIC_BASE_INCOME
        out["necro_econ"][:, 1, 1] = NECRO_BASIC_EXTRA_ZOMBIES
    return out


def read_mlrs(path):
    """Read an `MLRS` v1 (`version=1, 200B`) or v2 (`version=2, 220B`) file -> canonical `MLRS_V2_DTYPE`."""
    with open(path, "rb") as f:
        head = f.read(16)
        assert head[:4] == MLRS_MAGIC, (path, head[:4])
        ver, count, rec = np.frombuffer(head[4:16], "<u4")
        ver, count, rec = int(ver), int(count), int(rec)
        if ver == MLRS_V1_VERSION and rec == MLRS_V1_REC_BYTES:
            raw = np.frombuffer(f.read(), MLRS_V1_DTYPE, count=count)
            return mlrs_v1_to_v2(raw)
        if ver == MLRS_V2_VERSION and rec == MLRS_V2_REC_BYTES:
            return np.ascontiguousarray(np.frombuffer(f.read(), MLRS_V2_DTYPE, count=count))
        raise ValueError(f"unsupported MLRS header in {path}: version={ver}, rec_bytes={rec}")


def write_mlrs(path, rosters):
    arr = np.asarray(rosters)
    if arr.dtype == MLRS_V1_DTYPE:
        _write_chunk_file(path, MLRS_MAGIC, arr, version=MLRS_V1_VERSION)
    else:
        _write_chunk_file(path, MLRS_MAGIC, np.asarray(arr, dtype=MLRS_V2_DTYPE), version=MLRS_V2_VERSION)


def _read_arb_header_any(path, magic, valid_sizes, spells_size, v3_size=None):
    """Read 16B `MSTA`/`MLA2`/`MLAE` header validating version=1 for v1 sizes, version=2 for v2 spells size,
    and version=3 for v3 dual-hand spells size (`1100B` at N=10, `796B` at N=7)."""
    with open(path, "rb") as f:
        head = f.read(16)
    assert head[:4] == magic, (path, head[:4])
    ver, count, rec = np.frombuffer(head[4:16], "<u4")
    ver, count, rec = int(ver), int(count), int(rec)
    assert rec in valid_sizes, (path, rec, valid_sizes)
    if v3_size is not None and rec == int(v3_size):
        exp_ver = ARB_BIN_VERSION_V3
    elif rec == int(spells_size):
        exp_ver = ARB_BIN_VERSION_SPELLS
    else:
        exp_ver = ARB_BIN_VERSION
    assert ver == exp_ver, (path, ver, exp_ver, rec)
    return count, rec


def _read_mltk_header_any(path):
    """Read 16B `MLTK` header auto-detecting v1 (`rec_bytes == 12`, ver in {1, 2}) and v2 (`rec_bytes == 16`, ver in {2, 3})."""
    with open(path, "rb") as f:
        head = f.read(16)
    assert head[:4] == b"MLTK", (path, head[:4])
    ver, count, rec = np.frombuffer(head[4:16], "<u4")
    ver, count, rec = int(ver), int(count), int(rec)
    if rec == KID_DTYPE.itemsize:
        assert ver in (1, 2), (path, ver, rec)
    elif rec == KID_V2_DTYPE.itemsize:
        assert ver in (KID_V2_VERSION, ARB_BIN_VERSION_V3), (path, ver, rec)
    else:
        raise AssertionError((path, rec, (KID_DTYPE.itemsize, KID_V2_DTYPE.itemsize)))
    return count, rec


_STATIC_MOVE_DEST_NP = None


def _v1_kids_dst_np(cell_u8, slot_u8):
    """Derive explicit `dst` (`u8`) for legacy `MLTK` v1 kids from `(cell, slot)` via static `build_move_dest(N)`."""
    global _STATIC_MOVE_DEST_NP
    if _STATIC_MOVE_DEST_NP is None:
        mv_flat, mv_valid = build_move_dest(N)
        _STATIC_MOVE_DEST_NP = (
            (mv_flat.cpu().numpy() % CELLS).reshape(CELLS, 37).astype(np.uint8),
            (mv_valid.cpu().numpy() > 0.0),
        )
    dst_tbl, valid_tbl = _STATIC_MOVE_DEST_NP
    c = np.asarray(cell_u8, dtype=np.int64)
    s = np.asarray(slot_u8, dtype=np.int64)
    dst = np.where(c < CELLS, c, 0).astype(np.uint8)
    is_mv = (s >= LV_MOVE_OFF) & (s < LV_MOVE_OFF + 37) & (c < CELLS)
    if bool(is_mv.any()):
        mv_c = c[is_mv]
        mv_d = s[is_mv] - LV_MOVE_OFF
        dst[is_mv] = np.where(valid_tbl[mv_c, mv_d], dst_tbl[mv_c, mv_d], mv_c).astype(np.uint8)
    return dst


def _read_mltk_into(path, dest, rec_bytes):
    """Read `MLTK` v1 (`12B`) or v2 (`16B`) into `dest` (`KID_DTYPE` or `KID_V2_DTYPE`)."""
    if len(dest) == 0:
        return
    if rec_bytes == dest.dtype.itemsize:
        _read_into(path, dest, rec_bytes)
        return
    if rec_bytes == KID_DTYPE.itemsize and dest.dtype == KID_V2_DTYPE:
        tmp = np.empty(len(dest), KID_DTYPE)
        _read_into(path, tmp, rec_bytes)
        dest["cell"] = tmp["cell"]
        dest["slot"] = tmp["slot"]
        dest["dst"] = _v1_kids_dst_np(tmp["cell"], tmp["slot"])
        dest["kid_tag"] = (tmp["pad"] & 0xFF).astype(np.uint8)
        dest["kid_tag2"] = (tmp["pad"] >> 8).astype(np.uint8)
        dest["pad0"] = 0
        dest["pad1"] = 0
        dest["pad2"] = 0
        dest["n"] = tmp["n"]
        dest["q"] = tmp["q"]
        return
    if rec_bytes == KID_V2_DTYPE.itemsize and dest.dtype == KID_DTYPE:
        tmp = np.empty(len(dest), KID_V2_DTYPE)
        _read_into(path, tmp, rec_bytes)
        dest["cell"] = tmp["cell"]
        dest["slot"] = tmp["slot"]
        dest["pad"] = tmp["kid_tag"].astype(np.uint16) | (tmp["kid_tag2"].astype(np.uint16) << 8)
        dest["n"] = tmp["n"]
        dest["q"] = tmp["q"]
        return
    raise AssertionError((path, rec_bytes, dest.dtype))


def write_msta(path, recs):
    arr = np.asarray(recs)
    if arr.dtype not in (MSTA_DTYPE_S18, MSTA_DTYPE_S22, MSTA_DTYPE_S36, MSTA_DTYPE_S50, MSTA_DTYPE_S50_V3):
        arr = np.asarray(arr, dtype=MSTA_DTYPE)
    if arr.dtype == MSTA_DTYPE_S50_V3:
        ver = ARB_BIN_VERSION_V3
    elif arr.dtype == MSTA_DTYPE_S50:
        ver = ARB_BIN_VERSION_SPELLS
    else:
        ver = ARB_BIN_VERSION
    _write_chunk_file(path, MSTA_MAGIC, arr, version=ver)


def write_mla2(path, recs, kids):
    arr = np.asarray(recs)
    if arr.dtype not in (MLA2_DTYPE_S18, MLA2_DTYPE_S22, MLA2_DTYPE_S36, MLA2_DTYPE_S50):
        arr = np.asarray(arr, dtype=MLA2_DTYPE)
    ver = ARB_BIN_VERSION_SPELLS if arr.dtype == MLA2_DTYPE_S50 else ARB_BIN_VERSION
    _write_chunk_file(path, MLA2_MAGIC, arr, version=ver)
    k_arr = np.asarray(kids)
    if k_arr.dtype == KID_V2_DTYPE:
        _write_chunk_file(path[:-4] + ".kids", b"MLTK", k_arr, version=KID_V2_VERSION)
    else:
        _write_chunk_file(path[:-4] + ".kids", b"MLTK", np.asarray(k_arr, dtype=KID_DTYPE), version=1)


def write_mlae(path, recs):
    arr = np.asarray(recs)
    if arr.dtype not in (MLAE_DTYPE_S18, MLAE_DTYPE_S22, MLAE_DTYPE_S36, MLAE_DTYPE_S50, MLAE_DTYPE_S50_V3):
        arr = np.asarray(arr, dtype=MLAE_DTYPE)
    if arr.dtype == MLAE_DTYPE_S50_V3:
        ver = ARB_BIN_VERSION_V3
    elif arr.dtype == MLAE_DTYPE_S50:
        ver = ARB_BIN_VERSION_SPELLS
    else:
        ver = ARB_BIN_VERSION
    _write_chunk_file(path, MLAE_MAGIC, arr, version=ver)


def _read_msta_into(path, dest, rec_bytes, n_scalars, necro_sel_pad=None):
    if len(dest) == 0:
        return
    if rec_bytes == dest.dtype.itemsize:
        _read_into(path, dest, rec_bytes)
        return
    src_dt = _MSTA_DTYPE_BY_BYTES.get(rec_bytes)
    assert src_dt is not None and int(n_scalars) in VALID_ARB_N_SCALARS, (path, rec_bytes, n_scalars)
    tmp = np.empty(len(dest), src_dt)
    _read_into(path, tmp, rec_bytes)
    for k in dest.dtype.names:
        if k == "rscal":
            continue
        if k == "rspell" and k in src_dt.names:
            dst_ch = dest["rspell"].shape[1]
            src_ch = tmp["rspell"].shape[1]
            if dst_ch == src_ch:
                dest["rspell"] = tmp["rspell"]
            elif dst_ch == SPELL_WORLD_CHANNELS and src_ch == SPELL_CHANNELS:
                dest["rspell"] = promote_rspell_4_to_5_np(tmp["rspell"])
            elif dst_ch == SPELL_CHANNELS and src_ch == SPELL_WORLD_CHANNELS:
                dest["rspell"] = demote_rspell_5_to_4_np(tmp["rspell"])
            else:
                raise AssertionError((path, src_ch, dst_ch))
        elif k in src_dt.names:
            dest[k] = tmp[k]
        else:
            dest[k] = 0
    dest["rscal"] = convert_arb_scalars(tmp["rscal"], n_scalars, necro_sel_pad=necro_sel_pad)


def _read_mla2_into(path, dest, rec_bytes, n_scalars, necro_sel_pad=None):
    if len(dest) == 0:
        return
    if rec_bytes == dest.dtype.itemsize:
        _read_into(path, dest, rec_bytes)
        return
    src_ns = _MLA2_NS_BY_BYTES.get(rec_bytes)
    assert src_ns is not None and int(n_scalars) in VALID_ARB_N_SCALARS, (path, rec_bytes, n_scalars)
    src_dt = _MLA2_DTYPE_BY_NS[src_ns]
    tmp = np.empty(len(dest), src_dt)
    _read_into(path, tmp, rec_bytes)
    for k in dest.dtype.names:
        if k in ("rscal", "nscal"):
            continue
        if k in src_dt.names:
            dest[k] = tmp[k]
        else:
            dest[k] = 0
    dest["rscal"] = convert_arb_scalars(tmp["rscal"], n_scalars, necro_sel_pad=necro_sel_pad)
    dest["nscal"] = convert_arb_scalars(tmp["nscal"], n_scalars, necro_sel_pad=necro_sel_pad)


def _read_mlae_into(path, dest, rec_bytes, n_scalars, necro_sel_pad=None):
    if len(dest) == 0:
        return
    if rec_bytes == dest.dtype.itemsize:
        _read_into(path, dest, rec_bytes)
        return
    src_dt = _MLAE_DTYPE_BY_BYTES.get(rec_bytes)
    assert src_dt is not None and int(n_scalars) in VALID_ARB_N_SCALARS, (path, rec_bytes, n_scalars)
    tmp = np.empty(len(dest), src_dt)
    _read_into(path, tmp, rec_bytes)
    for k in dest.dtype.names:
        if k == "scal":
            continue
        if k == "spell" and k in src_dt.names:
            dst_ch = dest["spell"].shape[1]
            src_ch = tmp["spell"].shape[1]
            if dst_ch == src_ch:
                dest["spell"] = tmp["spell"]
            elif dst_ch == SPELL_WORLD_CHANNELS and src_ch == SPELL_CHANNELS:
                dest["spell"] = promote_rspell_4_to_5_np(tmp["spell"])
            elif dst_ch == SPELL_CHANNELS and src_ch == SPELL_WORLD_CHANNELS:
                dest["spell"] = demote_rspell_5_to_4_np(tmp["spell"])
            else:
                raise AssertionError((path, src_ch, dst_ch))
        elif k in src_dt.names:
            dest[k] = tmp[k]
        else:
            dest[k] = 0
    dest["scal"] = convert_arb_scalars(tmp["scal"], n_scalars, necro_sel_pad=necro_sel_pad)


def _resolve_rosters_path(chunk_path):
    cand = chunk_path[:-4] + ".rosters"
    if os.path.exists(cand):
        return cand
    fallback = os.path.join(os.path.dirname(chunk_path), "rosters.bin")
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(f"missing MLRS roster sidecar for {chunk_path} (tried {cand} and {fallback})")


def unit_defs_to_stat_vecs(slots_arr, d_unit=None):
    """Convert structured `UNIT_DEF_DTYPE` array `[..., 24]` -> `float32[..., 24, d_unit]` (default `D_UNIT = 15`)."""
    d = D_UNIT if d_unit is None else int(d_unit)
    slots = np.asarray(slots_arr, dtype=UNIT_DEF_DTYPE)
    out = np.zeros(slots.shape + (d,), dtype=np.float32)
    flags = slots["flags"]
    flags2 = slots["flags2"]
    occ = (flags & UNIT_FLAG_OCCUPIED) != 0
    occ_f = occ.astype(np.float32)
    is_unsummon = (flags & UNIT_FLAG_UNSUMMON) != 0
    is_unsummon_f = is_unsummon.astype(np.float32)
    atk_raw = slots["attack_dmg"]
    out[..., 0] = occ_f
    out[..., 1] = ((flags & UNIT_FLAG_NECRO) != 0).astype(np.float32) * occ_f
    out[..., 2] = (atk_raw.astype(np.float32) / 10.0) * (1.0 - is_unsummon_f) * occ_f
    out[..., 3] = np.where(is_unsummon, np.maximum(atk_raw, 1).astype(np.float32), 0.0) * occ_f
    out[..., 4] = (slots["defense"].astype(np.float32) / 10.0) * occ_f
    out[..., 5] = (slots["speed"].astype(np.float32) / 3.0) * occ_f
    out[..., 6] = (slots["range"].astype(np.float32) / 3.0) * occ_f
    out[..., 7] = (slots["cost"].astype(np.float32) / 10.0) * occ_f
    out[..., 8] = (slots["rebate"].astype(np.float32) / 10.0) * occ_f
    out[..., 9] = ((flags & UNIT_FLAG_LUMBERING) != 0).astype(np.float32) * occ_f
    out[..., 10] = ((flags & UNIT_FLAG_FLYING) != 0).astype(np.float32) * occ_f
    out[..., 11] = ((flags & UNIT_FLAG_PERSISTENT) != 0).astype(np.float32) * occ_f
    out[..., 12] = ((flags & UNIT_FLAG_SPAWN) != 0).astype(np.float32) * occ_f
    if d >= 15:
        out[..., 13] = ((flags2 & FLAG2_FLURRY) != 0).astype(np.float32) * occ_f
        out[..., 14] = ((flags2 & FLAG2_BLINK) != 0).astype(np.float32) * occ_f
    if d >= 16:
        out[..., 15] = ((flags2 & FLAG2_WARD) != 0).astype(np.float32) * occ_f
    if d >= 20:
        out[..., 16] = ((flags2 & FLAG2_TERRAIN_FIRESTORM) != 0).astype(np.float32) * occ_f
        out[..., 17] = ((flags2 & FLAG2_TERRAIN_EARTHQUAKE) != 0).astype(np.float32) * occ_f
        out[..., 18] = ((flags2 & FLAG2_TERRAIN_FLOOD) != 0).astype(np.float32) * occ_f
        out[..., 19] = ((flags2 & FLAG2_TERRAIN_WHIRLWIND) != 0).astype(np.float32) * occ_f
    return out


def to_stat_vec_20(slots_arr):
    """Full-46 `d20` unit stat extractor appending the 4 native `terrain_spawn` bits (`flags2[4..8]`) after `ward`."""
    return unit_defs_to_stat_vecs(slots_arr, d_unit=D_UNIT_SPELLS_FULL)


def mlrs_entry_to_roster_static(entry, side, d_unit=None):
    """Convert one `MLRS_DTYPE` entry + mover perspective `side in (0, 1)` -> `float32[24, d_unit + 2]`."""
    d = D_UNIT if d_unit is None else int(d_unit)
    out = np.zeros((MAX_ROSTER_SLOTS, d + 2), dtype=np.float32)
    stats = unit_defs_to_stat_vecs(entry["slots"], d_unit=d)
    out[:, :d] = stats
    occ = stats[:, 0] > 0.5
    av_me = int(entry["avail"][int(side)])
    av_opp = int(entry["avail"][int(side) ^ 1])
    for s in range(MAX_ROSTER_SLOTS):
        if occ[s]:
            bit_i = 2 + s
            out[s, d] = 1.0 if ((av_me >> bit_i) & 1) else 0.0
            out[s, d + 1] = 1.0 if ((av_opp >> bit_i) & 1) else 0.0
    return out


def mlrs_entry_to_necro_vecs(entry, side, d_unit=None):
    """Convert one `MLRS_V2_DTYPE` (or `MLRS_V1_DTYPE`) entry + mover perspective `side in (0, 1)`
    -> `float32[2, d_unit]` oriented `[necro_me, necro_opp]`."""
    d = D_UNIT if d_unit is None else int(d_unit)
    if "necros" in entry.dtype.names:
        s = int(side)
        defs = np.empty(2, dtype=UNIT_DEF_DTYPE)
        defs[0] = entry["necros"][s]
        defs[1] = entry["necros"][s ^ 1]
        return unit_defs_to_stat_vecs(defs, d_unit=d)
    nv = np.asarray(_pad_stat_vec(NECRO_STAT_VEC, d), dtype=np.float32)
    return np.stack([nv, nv], axis=0)


def make_classic_mlrs_entry(slot_perm=None, avail_p0=None, avail_p1=None, necro_p0="basic", necro_p1="basic"):
    """Build a single `MLRS_V2_DTYPE` entry for Classic-4 `[K, R, W, G]` placed at `slot_perm` (default `[0, 1, 2, 3]`)."""
    if slot_perm is None:
        slot_perm = (0, 1, 2, 3)
    assert len(slot_perm) == 4 and len(set(slot_perm)) == 4 and all(0 <= s < MAX_ROSTER_SLOTS for s in slot_perm)
    entry = np.zeros(1, dtype=MLRS_V2_DTYPE)[0]
    classic_defs = (
        (5, 2, 1, 1, 4, 2, UNIT_FLAG_FLYING | UNIT_FLAG_PERSISTENT | UNIT_FLAG_OCCUPIED, 0),  # K
        (3, 1, 2, 1, 4, 2, UNIT_FLAG_OCCUPIED, 0),                                           # R
        (1, 1, 3, 1, 3, 1, UNIT_FLAG_OCCUPIED, 0),                                           # W
        (1, 4, 1, 1, 3, 0, UNIT_FLAG_FLYING | UNIT_FLAG_PERSISTENT | UNIT_FLAG_OCCUPIED, 0),  # G
    )
    mask_all = 1 << 1  # Zombie always buyable
    for udef, s in zip(classic_defs, slot_perm):
        entry["slots"][s] = udef
        mask_all |= 1 << (2 + s)
    entry["avail"][0] = mask_all if avail_p0 is None else int(avail_p0)
    entry["avail"][1] = mask_all if avail_p1 is None else int(avail_p1)
    set_mlrs_necros(entry, necro_p0=necro_p0, necro_p1=necro_p1)
    return entry


class RosterBank:
    """Global deduplicated `int32` oriented-roster table across multi-chunk / multi-gen replay windows.

    Normalizes both `MLRS` v1 (`200B`) and v2 (`220B`) entries to canonical `220B` and deduplicates
    `(MLRS_220B_entry, side)` into a global `int32` ID (`0..R-1`), storing oriented `roster_static`
    `[R, 24, d_unit + 2]` and per-side `rnecro` `[R, 2, d_unit]` (`[necro_me, necro_opp]`).
    For holdout stability (N7), `_crc_list` hashes `b200 + side` when both necros are Basic and
    `b220 + side` otherwise, preserving 100% identical train/holdout splits on legacy v1/s18 data.
    """

    def __init__(self, d_unit=None):
        self.d_unit = D_UNIT if d_unit is None else int(d_unit)
        self.roster_static_dim = self.d_unit + 2
        self._key_to_id = {}
        self._static_list = []
        self._necro_list = []
        self._necro_sel_pad_list = []
        self._crc_list = []
        self._static_np = None
        self._necro_np = None
        self._necro_sel_pad_np = None
        self._static_t = None
        self._tbl_t = None
        self._necro_t = None
        self._dev = None

    def __len__(self):
        return len(self._static_list)

    def add_mlrs_array(self, mlrs_arr):
        """Register all entries of a chunk's `MLRS` v1 (`200B`) or v2 (`220B`) array for both perspectives
        (`side=0` and `side=1`). Returns `pair_ids: int32[K, 2]`."""
        arr = mlrs_v1_to_v2(mlrs_arr)
        k = len(arr)
        pair_ids = np.empty((k, 2), dtype=np.int32)
        raw_u8 = arr.view(np.uint8).reshape(k, MLRS_V2_REC_BYTES)
        for i in range(k):
            b220 = raw_u8[i].tobytes()
            is_basic = b220[MLRS_V1_REC_BYTES:] == _BASIC_NECRO_TAIL_20B
            entry = arr[i]
            for side in (0, 1):
                key = b220 + bytes((side,))
                gid = self._key_to_id.get(key)
                if gid is None:
                    gid = len(self._static_list)
                    self._key_to_id[key] = gid
                    self._static_list.append(mlrs_entry_to_roster_static(entry, side, d_unit=self.d_unit))
                    self._necro_list.append(mlrs_entry_to_necro_vecs(entry, side, d_unit=self.d_unit))
                    self._necro_sel_pad_list.append(mlrs_entry_to_necro_sel_pad(entry, side))
                    crc_key = (b220[:MLRS_V1_REC_BYTES] + bytes((side,))) if is_basic else key
                    self._crc_list.append(zlib.crc32(crc_key) & 0xFFFFFFFF)
                    self._static_np = None
                    self._necro_np = None
                    self._necro_sel_pad_np = None
                    self._static_t = None
                    self._tbl_t = None
                    self._necro_t = None
                pair_ids[i, side] = gid
        return pair_ids

    def add_mlrs_file(self, path):
        rosters = read_mlrs(path)
        return self.add_mlrs_array(rosters)

    def map_records(self, pair_ids, roster_idx_u16, side_u8):
        """Map per-record local `(roster_idx: u16, side: u8)` -> global `int32` IDs."""
        ridx = np.asarray(roster_idx_u16, dtype=np.int64)
        side = np.asarray(side_u8, dtype=np.int64)
        assert len(ridx) == 0 or (int(ridx.max()) < len(pair_ids) and int(side.max()) <= 1), (
            len(pair_ids), int(ridx.max()) if len(ridx) else -1, int(side.max()) if len(side) else -1
        )
        return pair_ids[ridx, side].astype(np.int32, copy=False)

    def static_numpy(self):
        if self._static_np is None:
            if self._static_list:
                self._static_np = np.stack(self._static_list, axis=0).astype(np.float32, copy=False)
            else:
                self._static_np = np.zeros((0, MAX_ROSTER_SLOTS, self.roster_static_dim), dtype=np.float32)
        return self._static_np

    def necro_numpy(self):
        if self._necro_np is None:
            if self._necro_list:
                self._necro_np = np.stack(self._necro_list, axis=0).astype(np.float32, copy=False)
            else:
                self._necro_np = np.zeros((0, 2, self.d_unit), dtype=np.float32)
        return self._necro_np

    def necro_sel_pad_numpy(self):
        if self._necro_sel_pad_np is None:
            if self._necro_sel_pad_list:
                self._necro_sel_pad_np = np.stack(self._necro_sel_pad_list, axis=0).astype(np.float32, copy=False)
            else:
                self._necro_sel_pad_np = np.zeros((0, N_NECRO_SEL_SCALARS), dtype=np.float32)
        return self._necro_sel_pad_np

    def crc_numpy(self):
        return np.asarray(self._crc_list, dtype=np.uint32)

    def to_device(self, dev):
        dev_str = str(dev)
        if self._static_t is None or self._necro_t is None or self._dev != dev_str:
            arr = self.static_numpy()
            narr = self.necro_numpy()
            self._static_t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
            self._tbl_t = self._static_t[:, :, : self.d_unit]
            self._necro_t = torch.from_numpy(np.ascontiguousarray(narr)).to(dev)
            self._dev = dev_str
        return self

    def eval_t0(self, t0_net, rids):
        """Deduplicated per-minibatch T0 forward: runs `t0_net` ONLY on unique `rids` in the batch
        and gathers `(t0_ctx[B,32], t0_slot[B,24,32], tbl[B,24,d_unit], rnecro[B,2,d_unit])` with exact gradients.
        Accepts either CPU `rids` (uses `np.unique`, zero CUDA sync) or device `rids`."""
        dev = self._static_t.device
        if rids.device.type == "cpu":
            r_np = rids.numpy()
            uniq_np, inv_np = np.unique(r_np, return_inverse=True)
            uniq_r = torch.from_numpy(uniq_np.astype(np.int64, copy=False)).to(dev, non_blocking=True)
            inv = torch.from_numpy(inv_np.astype(np.int64, copy=False)).to(dev, non_blocking=True)
            rids_l = torch.from_numpy(r_np.astype(np.int64, copy=False)).to(dev, non_blocking=True)
        else:
            rids_l = rids.long()
            uniq_r, inv = torch.unique(rids_l, return_inverse=True)
        ctx_u, slot_u = t0_net(self._static_t.index_select(0, uniq_r))
        return (
            ctx_u.index_select(0, inv),
            slot_u.index_select(0, inv),
            self._tbl_t.index_select(0, rids_l),
            self._necro_t.index_select(0, rids_l),
        )


def arb_board_state_holdout_mask(roster_ids, rboard, rterr, rreinf, rscal, holdout_every, roster_crcs):
    """Deterministic holdout mask via CRC32 of `(roster_crc32, rboard, rterr, rreinf, normalized rscal[:, :18])`.
    Invariant to directory membership, record ordering, chunk-local roster numbering, and s18->s22 padding (N7).
    Packs fields into a single contiguous byte slab per row (1 CRC32 call/row; 100% bit-identical)."""
    n = len(roster_ids)
    if n == 0 or holdout_every <= 0:
        return np.zeros(n, dtype=bool)
    r_crcs = np.asarray(roster_crcs, dtype=np.uint32)
    rids = np.asarray(roster_ids, dtype=np.int64)
    rb = np.asarray(rboard, dtype=np.uint8)
    rt = np.asarray(rterr, dtype=np.uint8)
    rr = np.asarray(rreinf, dtype=np.uint8).reshape(n, -1)
    rs = np.asarray(rscal, dtype=np.float32)[:, :N_GLOBAL_SCALARS_S18]
    rs = np.ascontiguousarray(np.where(rs == 0.0, np.float32(0.0), rs), dtype="<f4")
    c_rb = rb.shape[1]
    c_rt = rt.shape[1]
    c_rr = rr.shape[1]
    c_rs = rs.shape[1] * 4
    stride = c_rb + c_rt + c_rr + c_rs
    packed = np.empty((n, stride), dtype=np.uint8)
    packed[:, :c_rb] = rb
    packed[:, c_rb : c_rb + c_rt] = rt
    packed[:, c_rb + c_rt : c_rb + c_rt + c_rr] = rr
    packed[:, c_rb + c_rt + c_rr :] = rs.view(np.uint8).reshape(n, c_rs)
    mv = memoryview(packed).cast("B")
    init_crcs = r_crcs[rids].tolist()
    crc32 = zlib.crc32
    mod = int(holdout_every)
    return np.fromiter(
        ((crc32(mv[i * stride : (i + 1) * stride], init_crcs[i]) % mod) == 0 for i in range(n)),
        dtype=bool,
        count=n,
    )


def load_t1_arb(dirs, bank, n_scalars=N_GLOBAL_SCALARS, int_min_visits=0, world_rspell_channels=None):
    """Load `MSTA` (`t1/chunk_*.bin`, s18, s22, s36, s50 v2 1052B, or s50 v3 1100B) + companion `.rosters`
    (`MLRS` v1 or v2) into `bank`. Auto-detects v3 (`1100B` at N=10, `796B` at N=7) when `world_rspell_channels=None`.
    Returns `(recs, global_rids: int32[N], n_files: int)` normalized to `(n_scalars, world_rspell_channels)`."""
    ns = int(n_scalars)
    assert ns in VALID_ARB_N_SCALARS, ns
    if world_rspell_channels is not None:
        wch = int(world_rspell_channels)
        assert wch in VALID_WORLD_RSPELL_CHANNELS, wch
    else:
        wch = None
    files = [p for d in dirs for p in sorted(glob.glob(os.path.join(d, "t1", "chunk_*.bin")))]
    if not files:
        out_dt = MSTA_DTYPE_S50_V3 if (ns == N_GLOBAL_SCALARS_S50 and wch == SPELL_WORLD_CHANNELS) else _MSTA_DTYPE_BY_NS[ns]
        return np.zeros(0, out_dt), np.zeros(0, np.int32), 0
    meta = []
    tot = 0
    any_v3 = False
    for p in files:
        cnt, rec_b = _read_arb_header_any(
            p, MSTA_MAGIC,
            (MSTA_REC_BYTES_S18, MSTA_REC_BYTES_S22, MSTA_REC_BYTES_S36, MSTA_REC_BYTES_S50, MSTA_REC_BYTES_S50_V3),
            MSTA_REC_BYTES_S50,
            v3_size=MSTA_REC_BYTES_S50_V3,
        )
        if rec_b == MSTA_REC_BYTES_S50_V3:
            any_v3 = True
        if cnt > 0:
            meta.append((p, cnt, rec_b, tot))
            tot += cnt
    eff_wch = (SPELL_WORLD_CHANNELS if any_v3 else SPELL_CHANNELS) if wch is None else wch
    out_dt = MSTA_DTYPE_S50_V3 if (ns == N_GLOBAL_SCALARS_S50 and eff_wch == SPELL_WORLD_CHANNELS) else _MSTA_DTYPE_BY_NS[ns]
    recs = np.empty(tot, out_dt)
    g_rids = np.empty(tot, np.int32)
    if not meta:
        return recs, g_rids, len(files)
    rosters_list = [None] * len(meta)

    def _read_chunk(idx):
        p, cnt, rec_b, pos = meta[idx]
        _read_msta_into(p, recs[pos : pos + cnt], rec_b, ns)
        rosters_list[idx] = read_mlrs(_resolve_rosters_path(p))

    n_workers = min(8, len(meta))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_read_chunk, range(len(meta))))
    else:
        _read_chunk(0)
    legacy_s36_slices = []
    for (_, cnt, rec_b, pos), rosters_i in zip(meta, rosters_list):
        sl = recs[pos : pos + cnt]
        pair_ids = bank.add_mlrs_array(rosters_i)
        g_rids[pos : pos + cnt] = bank.map_records(pair_ids, sl["roster_idx"], sl["side"])
        if ns in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50) and rec_b in (MSTA_REC_BYTES_S18, MSTA_REC_BYTES_S22):
            legacy_s36_slices.append((pos, pos + cnt))
    if legacy_s36_slices:
        pad_tbl = bank.necro_sel_pad_numpy()
        for a, b in legacy_s36_slices:
            recs["rscal"][a:b, N_GLOBAL_SCALARS_S22:N_GLOBAL_SCALARS_S36] = pad_tbl[g_rids[a:b]]
    if int_min_visits > 0 and len(recs):
        n_before = len(recs)
        keep = ((recs["outcome"] & 3) != 0) | (recs["visits"] >= int_min_visits)
        recs = recs[keep]
        g_rids = g_rids[keep]
        print(f"t1_int_min_visits={int_min_visits}: kept {len(recs)}/{n_before} T1 records (dropped {n_before - len(recs)} shallow outcome==0 interior records)")
    return recs, g_rids, len(files)


def load_t2_arb(dirs, bank, sub="t2", min_turns=0, drop_t2h_kids=False, n_scalars=N_GLOBAL_SCALARS):
    """Load `MLA2` (`sub/chunk_*.bin`, s18, s22, or s36) + `.kids` (`MLTK`) + `.rosters` (`MLRS` v1 or v2) into `bank`.
    Preallocates output arrays and reads chunk files in parallel (zero concatenate copy when `min_turns == 0`),
    registering rosters sequentially in deterministic chunk order (and filling mover-relative `necro_sel_pad` on
    legacy `s18`/`s22` chunks upgraded to `s36`).
    Returns `(recs, kids: KID_DTYPE, global_rids: int32[N])` normalized to `n_scalars`."""
    global LOAD_T2_HARVESTED, LOAD_T2_IS_T2, LOAD_T2_RANKS, LOAD_T2_KTH, LOAD_T2_ORIGIN
    ns = int(n_scalars)
    assert ns in VALID_ARB_N_SCALARS, ns
    out_dt = _MLA2_DTYPE_BY_NS[ns]
    path_dirs = [(d, p) for d in dirs for sb in sub.split(",") for p in sorted(glob.glob(os.path.join(d, sb, "chunk_*.bin")))]
    if not path_dirs:
        LOAD_T2_HARVESTED = np.zeros(0, bool)
        LOAD_T2_IS_T2 = np.zeros(0, bool)
        LOAD_T2_RANKS = None
        LOAD_T2_KTH = None
        LOAD_T2_ORIGIN = []
        return np.zeros(0, out_dt), np.zeros(0, KID_DTYPE), np.zeros(0, np.int32)
    meta = []
    tot_r = 0
    tot_k = 0
    any_kid_v2 = False
    for d, p in path_dirs:
        nr, rec_b = _read_arb_header_any(
            p, MLA2_MAGIC,
            (MLA2_REC_BYTES_S18, MLA2_REC_BYTES_S22, MLA2_REC_BYTES_S36, MLA2_REC_BYTES_S50),
            MLA2_REC_BYTES_S50,
        )
        nk, krec_b = _read_mltk_header_any(p[:-4] + ".kids")
        if krec_b == KID_V2_DTYPE.itemsize:
            any_kid_v2 = True
        sb_name = os.path.basename(os.path.dirname(p))
        is_t2h = sb_name == "t2h"
        is_t2 = sb_name == "t2"
        meta.append((d, p, nr, rec_b, nk, krec_b, is_t2h, is_t2, tot_r, tot_k))
        tot_r += nr
        tot_k += nk
    kid_dt = KID_V2_DTYPE if any_kid_v2 else KID_DTYPE
    rosters_list = [None] * len(meta)
    n_workers = min(8, len(meta))
    if not min_turns:
        recs = np.empty(tot_r, out_dt)
        kids = np.empty(tot_k, kid_dt)
        g_rids = np.empty(tot_r, np.int32)
        harv = np.empty(tot_r, bool)
        is_t2_arr = np.empty(tot_r, bool)

        def _read_chunk(idx):
            _, p, nr, rec_b, nk, krec_b, is_t2h, is_t2, ra, ka = meta[idx]
            if nr > 0:
                _read_mla2_into(p, recs[ra : ra + nr], rec_b, ns)
                harv[ra : ra + nr] = is_t2h
                is_t2_arr[ra : ra + nr] = is_t2
            if nk > 0:
                _read_mltk_into(p[:-4] + ".kids", kids[ka : ka + nk], krec_b)
                if drop_t2h_kids and is_t2h:
                    kids["q"][ka : ka + nk] = -1
            assert int(recs["kids"][ra : ra + nr].sum()) == nk, p
            rosters_list[idx] = read_mlrs(_resolve_rosters_path(p))

        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(_read_chunk, range(len(meta))))
        else:
            _read_chunk(0)
        origins = []
        legacy_s36_slices = []
        for (d, _, nr, rec_b, _, _, _, _, ra, _), rosters_i in zip(meta, rosters_list):
            pair_ids = bank.add_mlrs_array(rosters_i)
            if nr > 0:
                sl = recs[ra : ra + nr]
                g_rids[ra : ra + nr] = bank.map_records(pair_ids, sl["roster_idx"], sl["side"])
                if ns in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50) and rec_b in (MLA2_REC_BYTES_S18, MLA2_REC_BYTES_S22):
                    legacy_s36_slices.append((ra, ra + nr))
            origins.append((d, nr))
        if legacy_s36_slices:
            pad_tbl = bank.necro_sel_pad_numpy()
            for a, b in legacy_s36_slices:
                p_ab = pad_tbl[g_rids[a:b]]
                recs["rscal"][a:b, N_GLOBAL_SCALARS_S22:N_GLOBAL_SCALARS_S36] = p_ab
                recs["nscal"][a:b, N_GLOBAL_SCALARS_S22:N_GLOBAL_SCALARS_S36] = p_ab
        LOAD_T2_HARVESTED = harv
        LOAD_T2_IS_T2 = is_t2_arr
        LOAD_T2_RANKS = None
        LOAD_T2_KTH = None
        LOAD_T2_ORIGIN = origins
        return recs, kids, g_rids

    chunks_r = [None] * len(meta)
    chunks_k = [None] * len(meta)

    def _read_chunk_filt(idx):
        _, p, nr, rec_b, nk, krec_b, is_t2h, _, _, _ = meta[idx]
        r = np.empty(nr, out_dt)
        k = np.empty(nk, kid_dt)
        _read_mla2_into(p, r, rec_b, ns)
        _read_mltk_into(p[:-4] + ".kids", k, krec_b)
        assert int(r["kids"].sum()) == nk, p
        chunks_r[idx] = r
        chunks_k[idx] = k
        rosters_list[idx] = read_mlrs(_resolve_rosters_path(p))

    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(_read_chunk_filt, range(len(meta))))
    else:
        _read_chunk_filt(0)
    recs_l, kids_l, rids_l, harv_l, is_t2_l, origins = [], [], [], [], [], []
    legacy_s36_flags = []
    for (d, _, _, rec_b, _, _, is_t2h, is_t2, _, _), r, k, rosters_i in zip(meta, chunks_r, chunks_k, rosters_list):
        pair_ids = bank.add_mlrs_array(rosters_i)
        g_rids_i = bank.map_records(pair_ids, r["roster_idx"], r["side"])
        if is_t2h and len(r):
            nk_arr = r["kids"].astype(np.int64)
            off = np.cumsum(nk_arr) - nk_arr
            tag2 = k["kid_tag2"][off].astype(np.int64) if "kid_tag2" in k.dtype.names else (k["pad"][off].astype(np.int64) >> 8)
            keep = tag2 >= min_turns
            r, k, g_rids_i = r[keep], k[np.repeat(keep, nk_arr)], g_rids_i[keep]
        if drop_t2h_kids and is_t2h:
            k = k.copy()
            k["q"] = -1
        recs_l.append(r)
        kids_l.append(k)
        rids_l.append(g_rids_i)
        legacy_s36_flags.append(ns in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50) and rec_b in (MLA2_REC_BYTES_S18, MLA2_REC_BYTES_S22))
        harv_l.append(np.full(len(r), is_t2h, dtype=bool))
        is_t2_l.append(np.full(len(r), is_t2, dtype=bool))
        origins.append((d, len(r)))
    if any(legacy_s36_flags):
        pad_tbl = bank.necro_sel_pad_numpy()
        for r, g_rids_i, is_leg in zip(recs_l, rids_l, legacy_s36_flags):
            if is_leg and len(r):
                p_i = pad_tbl[g_rids_i]
                r["rscal"][:, N_GLOBAL_SCALARS_S22:N_GLOBAL_SCALARS_S36] = p_i
                r["nscal"][:, N_GLOBAL_SCALARS_S22:N_GLOBAL_SCALARS_S36] = p_i
    LOAD_T2_HARVESTED = np.concatenate(harv_l) if harv_l else np.zeros(0, bool)
    LOAD_T2_IS_T2 = np.concatenate(is_t2_l) if is_t2_l else np.zeros(0, bool)
    LOAD_T2_RANKS = None
    LOAD_T2_KTH = None
    LOAD_T2_ORIGIN = origins
    return np.concatenate(recs_l), np.concatenate(kids_l), np.concatenate(rids_l)


class ArbT1Set:
    """Compact `MSTA` tier-1 records on device (`rboard/rterr/rreinf` [+ `rspell/rdur` for v2] as uint8 + `roster_id` as int32)."""

    def __init__(self, recs, global_rids, bank, dev):
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(dev)
        self.bank = bank
        self.rids = t(global_rids, np.int32)
        self.rboard = t(recs["rboard"], np.uint8)
        self.rterr = t(recs["rterr"], np.uint8)
        self.rreinf = t(recs["rreinf"], np.uint8)
        self.rscal = t(recs["rscal"], np.float32)
        self.stage = t(recs["stage"], np.uint8)
        self.has_spells = bool(recs.dtype.names and "rspell" in recs.dtype.names)
        if self.has_spells:
            self.rspell = t(recs["rspell"], np.uint8)
            self.rdur = t(recs["rdur"], np.uint8)
        else:
            self.rspell = None
            self.rdur = None
        self.n = len(recs)

    def __len__(self):
        return self.n

    def batch_inputs(self, t0_net, idx):
        t0_ctx, _, rtbl, rnecro = self.bank.eval_t0(t0_net, self.rids[idx])
        return (
            self.rboard[idx].to(torch.int32),
            self.rterr[idx].to(torch.int32),
            self.rscal[idx],
            self.rreinf[idx].float(),
            rtbl,
            t0_ctx,
            rnecro,
        )

    def batch_spell_inputs(self, idx):
        if not self.has_spells:
            return None, None
        return self.rspell[idx], self.rdur[idx]


class ArbT2Set:
    """Compact `MLA2` tier-2 records and kids on device with CSR offsets and global `int32` roster IDs."""

    def __init__(self, recs, kids, global_rids, bank, dev, all_visit_targets=False, lv_slots=None, is_t2=None, sub=None):
        if lv_slots is None:
            ns_rec = int(recs["nscal"].shape[1]) if recs.dtype.names and "nscal" in recs.dtype.names else N_GLOBAL_SCALARS
            lv_slots = resolve_arb_lv_slots(ns_rec)
        ls = int(lv_slots)
        if ls not in VALID_ARB_LV_SLOTS:
            raise ValueError(f"ArbT2Set: unsupported lv_slots={ls}; expected one of {VALID_ARB_LV_SLOTS}")
        self.slots = ls
        self.lv_slots = ls
        self.bank = bank
        if len(kids):
            slot_arr = kids["slot"]
            if bool((slot_arr >= ls).any()):
                raise ValueError(f"ArbT2Set: kid slot {int(slot_arr.max())} out of range for slots={ls}")
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(dev)
        host = len(kids) > KIDS_HOST_MIN
        tk = (lambda a, dt=None: HostCol(np.ascontiguousarray(a, dtype=dt), dev)) if host else t
        self.rids = t(global_rids, np.int32)
        self.rboard = t(recs["rboard"], np.uint8)
        self.rterr = t(recs["rterr"], np.uint8)
        self.rreinf = t(recs["rreinf"], np.uint8)
        self.rscal = t(recs["rscal"], np.float32)
        self.nfinal = t(recs["nfinal"], np.uint8)
        self.nflags = t(recs["nflags"], np.uint8)
        self.nreinf = t(recs["nreinf"], np.uint8)
        self.nscal = t(recs["nscal"], np.float32)
        self.has_spells = bool(recs.dtype.names and "rspell" in recs.dtype.names)
        if self.has_spells:
            self.rspell = t(recs["rspell"], np.uint8)
            self.rdur = t(recs["rdur"], np.uint8)
            self.nspell = t(recs["nspell"], np.uint8)
            self.ndur = t(recs["ndur"], np.uint8)
        else:
            self.rspell = None
            self.rdur = None
            self.nspell = None
            self.ndur = None
        self.q = t(recs["q"], np.float32)
        self.rec_n = t(recs["n"], np.float32)
        self.nkids = t(recs["kids"], np.int64)
        self.off = torch.cumsum(self.nkids, 0) - self.nkids
        src_raw = kids["cell"].astype(np.int32)
        cell_clamped = np.where(src_raw >= CELLS, 0, src_raw).astype(np.int32)
        slot_raw = kids["slot"].astype(np.int32)
        self.kflat = tk(cell_clamped * ls + slot_raw)
        self.kcell = tk(cell_clamped, np.int32)
        self.ksrc = tk(src_raw, np.int32)
        self.kslot = tk(slot_raw, np.int32)
        self.has_kdst = bool(kids.dtype.names and "dst" in kids.dtype.names)
        self.kdst = tk(kids["dst"], np.int32) if self.has_kdst else None
        self.kn = tk(kids["n"], np.float32)
        self.kq = tk(kids["q"], np.float32)
        ok = (recs["sink"] == 1) | all_visit_targets
        self.sink = t(recs["sink"] == 1)
        self.qok = t(ok & (recs["q"] >= 0))
        kqok = np.repeat(ok, recs["kids"].astype(np.int64)) & (kids["q"] >= 0)
        self.kqok_frac = float(kqok.mean()) if len(kqok) else 0.0
        self.kqok = tk(kqok)
        self.stage = recs["stage"]
        self.stage_t = t(recs["stage"], np.uint8)
        self.sub = sub
        if is_t2 is not None:
            is_t2_arr = np.asarray(is_t2, dtype=bool)
            if len(is_t2_arr) != len(recs):
                raise ValueError(f"ArbT2Set: is_t2 length {len(is_t2_arr)} != len(recs) {len(recs)}")
            self.is_t2 = t(is_t2_arr)
        else:
            self.is_t2 = None
        self.stage_tau = None
        self.n = len(recs)
        self.ranks = None
        self.kth = None

    def batch(self, idx):
        cnt = self.nkids[idx]
        rec_of = torch.repeat_interleave(torch.arange(len(idx), device=idx.device), cnt)
        start = torch.repeat_interleave(self.off[idx], cnt)
        first = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        kid = start + torch.arange(len(rec_of), device=idx.device) - first
        return rec_of, kid


class ArbESet:
    """Arbitrary-roster energy groups (`MLAE` + companion `MLRS`).
    Rows stay in zero-copy memmapped chunk files (via `from_dirs`) or host memory
    with global `int32` roster IDs and double-buffered pinned H2D staging."""

    def __init__(self, recs, global_rids, bank, dev, world_rspell_channels=None):
        self.bank = bank
        self.dev = dev
        self._is_cuda = torch.device(dev).type == "cuda"
        self.n_scalars = int(recs["scal"].shape[1]) if recs.dtype.names and "scal" in recs.dtype.names else N_GLOBAL_SCALARS
        self.has_spells = bool(recs.dtype.names and "spell" in recs.dtype.names)
        rec_sp_ch = int(recs["spell"].shape[1]) if self.has_spells else SPELL_CHANNELS
        self.world_rspell_channels = rec_sp_ch if world_rspell_channels is None else int(world_rspell_channels)
        self._mms = None
        self._mm_n_scalars = None
        self._mm_spell_ch = None
        self._chunk_offs = None
        self._chunk_offs_hi = None
        self._row_map = None
        self.rids_cpu = torch.from_numpy(np.ascontiguousarray(global_rids, dtype=np.int32))
        self.c0_cpu = torch.from_numpy(np.ascontiguousarray(recs["c0"], dtype=np.uint8))
        self.c1_cpu = torch.from_numpy(np.ascontiguousarray(recs["c1"], dtype=np.uint8))
        self.reinf_cpu = torch.from_numpy(np.ascontiguousarray(recs["reinf"], dtype=np.uint8))
        self.scal_cpu = torch.from_numpy(np.ascontiguousarray(recs["scal"], dtype=np.float32))
        if self.has_spells:
            self.spell_cpu = torch.from_numpy(np.ascontiguousarray(recs["spell"], dtype=np.uint8))
            self.dur_cpu = torch.from_numpy(np.ascontiguousarray(recs["dur"], dtype=np.uint8))
        else:
            self.spell_cpu = None
            self.dur_cpu = None
        self._init_meta(recs, dev)

    def _init_meta(self, hdr, dev):
        kind = hdr["kind"]
        start = np.flatnonzero(kind == 0)
        gid = np.cumsum(kind == 0) - 1
        child = np.flatnonzero((kind == 1) & (gid >= 0))
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(dev)
        v_np = np.ascontiguousarray(hdr["visits"], dtype=np.float32)
        q_np = np.ascontiguousarray(hdr["q"], dtype=np.float32)
        sv_np = np.ascontiguousarray(hdr["sv"], dtype=np.float32)
        self.visits_cpu_np = v_np
        self.q_cpu_np = q_np
        self.sv_cpu_np = sv_np
        self.visits = torch.from_numpy(v_np).to(dev)
        self.q = torch.from_numpy(q_np).to(dev)
        self.prior = t(hdr["prior"], np.float32)
        self.sv = torch.from_numpy(sv_np).to(dev)
        self.root_cpu = torch.from_numpy(start.astype(np.int64))
        self.child_cpu = torch.from_numpy(child.astype(np.int64))
        self.root = self.root_cpu.to(dev)
        self.child = self.child_cpu.to(dev)
        self.cgroup = t(gid[child], np.int64)
        n = np.bincount(gid[child], minlength=len(start))
        self.n = len(start)
        self.nkids_cpu = torch.from_numpy(n.astype(np.int64))
        self.off_cpu = torch.cumsum(self.nkids_cpu, 0) - self.nkids_cpu
        self.nkids = self.nkids_cpu.to(dev)
        self.off = self.off_cpu.to(dev)
        self._pin_rids = [None, None]
        self._pin_c0 = [None, None]
        self._pin_c1 = [None, None]
        self._pin_reinf = [None, None]
        self._pin_scal = [None, None]
        self._pin_spell = [None, None]
        self._pin_dur = [None, None]
        self._pin_ev = [None, None]
        self._pin_slot = 0
        self._pin_sp_ev = [None, None]
        self._pin_sp_slot = 0

    @classmethod
    def from_dirs(cls, dirs, bank, dev, min_visits=0, n_scalars=N_GLOBAL_SCALARS, world_rspell_channels=None):
        """Zero-copy memmap + 8-thread 20B `MLAE_HDR_DTYPE` scan loader for `t1e/chunk_*.bin`
        (supports mixed `s18`, `s22`, `s36`, `s50` v2 1052B, and `s50` v3 1100B chunks + `MLRS` v1/v2 sidecars
        across `N=10` and `N=7`). Gathers only sampled rows on demand into double-buffered pinned H2D staging."""
        global LOAD_ENERGY_GROUP_DIRS
        ns = int(n_scalars)
        assert ns in VALID_ARB_N_SCALARS, ns
        wch_req = None if world_rspell_channels is None else int(world_rspell_channels)
        if wch_req is not None:
            assert wch_req in VALID_WORLD_RSPELL_CHANNELS, wch_req
        out_dt = MLAE_DTYPE_S50_V3 if (ns == N_GLOBAL_SCALARS_S50 and wch_req == SPELL_WORLD_CHANNELS) else _MLAE_DTYPE_BY_NS[ns]
        path_dirs = [(d, p) for d in dirs for p in sorted(glob.glob(os.path.join(d, "t1e", "chunk_*.bin")))]
        if not path_dirs:
            LOAD_ENERGY_GROUP_DIRS = []
            return cls(np.zeros(0, out_dt), np.zeros(0, np.int32), bank, dev, world_rspell_channels=wch_req), [], np.zeros(0, dtype=bool)
        meta = []
        tot = 0
        any_v3 = False
        for d, p in path_dirs:
            cnt, rec_b = _read_arb_header_any(
                p, MLAE_MAGIC,
                (MLAE_REC_BYTES_S18, MLAE_REC_BYTES_S22, MLAE_REC_BYTES_S36, MLAE_REC_BYTES_S50, MLAE_REC_BYTES_S50_V3),
                MLAE_REC_BYTES_S50,
                v3_size=MLAE_REC_BYTES_S50_V3,
            )
            if rec_b == MLAE_REC_BYTES_S50_V3:
                any_v3 = True
            if cnt == 0:
                continue
            meta.append((d, p, cnt, rec_b))
            tot += cnt
        eff_wch = (SPELL_WORLD_CHANNELS if any_v3 else SPELL_CHANNELS) if wch_req is None else wch_req
        if tot == 0:
            LOAD_ENERGY_GROUP_DIRS = []
            return cls(np.zeros(0, out_dt), np.zeros(0, np.int32), bank, dev, world_rspell_channels=eff_wch), [], np.zeros(0, dtype=bool)
        mms = []
        mm_ns = []
        mm_sp_ch = []
        offs = np.empty(len(meta) + 1, dtype=np.int64)
        offs[0] = 0
        for i, (_, p, cnt, rec_b) in enumerate(meta):
            src_ns = _MLAE_NS_BY_BYTES[rec_b]
            dt_i = _MLAE_DTYPE_BY_BYTES[rec_b]
            mms.append(np.memmap(p, dtype=dt_i, mode="r", offset=16, shape=(cnt,)))
            mm_ns.append(src_ns)
            mm_sp_ch.append(SPELL_WORLD_CHANNELS if rec_b == MLAE_REC_BYTES_S50_V3 else (SPELL_CHANNELS if src_ns == N_GLOBAL_SCALARS_S50 else 0))
            offs[i + 1] = offs[i] + cnt
        hdr = np.empty(tot, dtype=MLAE_HDR_DTYPE)
        hdr_u8 = hdr.view(np.uint8).reshape(tot, 20)
        chunk_ng = [0] * len(mms)
        chunk_rosters = [None] * len(mms)

        def _scan(idx):
            mm_i = mms[idx]
            a, b = int(offs[idx]), int(offs[idx + 1])
            raw = np.ndarray((len(mm_i), mm_i.dtype.itemsize), dtype=np.uint8, buffer=mm_i)
            hdr_u8[a:b] = raw[:, :20]
            chunk_ng[idx] = int((hdr["kind"][a:b] == 0).sum())
            chunk_rosters[idx] = read_mlrs(_resolve_rosters_path(meta[idx][1]))

        n_workers = min(8, len(mms))
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(_scan, range(len(mms))))
        else:
            _scan(0)
        g_rids = np.empty(tot, np.int32)
        dir_groups = []
        for idx, ((d, _, _, _), ng_c, rosters_i) in enumerate(zip(meta, chunk_ng, chunk_rosters)):
            a, b = int(offs[idx]), int(offs[idx + 1])
            pair_ids = bank.add_mlrs_array(rosters_i)
            g_rids[a:b] = bank.map_records(pair_ids, hdr["roster_idx"][a:b], hdr["side"][a:b])
            if dir_groups and dir_groups[-1][0] == d:
                dir_groups[-1][1] += ng_c
            else:
                dir_groups.append([d, ng_c])
        group_dirs = [(d, cnt) for d, cnt in dir_groups]
        LOAD_ENERGY_GROUP_DIRS = group_dirs
        kind = hdr["kind"]
        starts = np.flatnonzero(kind == 0)
        if len(starts) == 0:
            return cls(np.zeros(0, out_dt), np.zeros(0, np.int32), bank, dev), group_dirs, np.zeros(0, dtype=bool)
        first = int(starts[0])
        if min_visits > 0:
            k_tail = kind[first:]
            v_f = hdr["visits"][first:].astype(np.float64)
            v_f[k_tail != 1] = 0.0
            tot_v = np.add.reduceat(v_f, starts - first)
            keep_g = tot_v >= min_visits
            if not bool(keep_g.any()):
                return cls(np.zeros(0, out_dt), np.zeros(0, np.int32), bank, dev), group_dirs, keep_g
        else:
            keep_g = np.ones(len(starts), dtype=bool)
        if first == 0 and bool(keep_g.all()):
            row_map = None
            hdr_use = hdr
            g_rids_use = g_rids
        else:
            lens = np.empty(len(starts), dtype=np.int64)
            lens[:-1] = starts[1:] - starts[:-1]
            lens[-1] = tot - starts[-1]
            row_keep = np.repeat(keep_g, lens)
            row_map = (first + np.flatnonzero(row_keep)).astype(np.int64)
            hdr_use = hdr[row_map]
            g_rids_use = g_rids[row_map]
        obj = cls.__new__(cls)
        obj.bank = bank
        obj.dev = dev
        obj._is_cuda = torch.device(dev).type == "cuda"
        obj.n_scalars = ns
        obj.has_spells = (ns == N_GLOBAL_SCALARS_S50)
        obj.world_rspell_channels = eff_wch
        obj._mms = mms
        obj._mm_n_scalars = mm_ns
        obj._mm_spell_ch = mm_sp_ch
        obj._chunk_offs = offs
        obj._chunk_offs_hi = offs[1:]
        obj._row_map = row_map
        obj.rids_cpu = torch.from_numpy(np.ascontiguousarray(g_rids_use, dtype=np.int32))
        obj.c0_cpu = None
        obj.c1_cpu = None
        obj.reinf_cpu = None
        obj.scal_cpu = None
        obj.spell_cpu = None
        obj.dur_cpu = None
        obj._init_meta(hdr_use, dev)
        return obj, group_dirs, keep_g

    def _convert_mlae_scal(self, scal, src_ns, rids_sub=None):
        if src_ns == self.n_scalars:
            return scal
        pad14 = (
            self.bank.necro_sel_pad_numpy()[rids_sub]
            if (self.n_scalars in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50) and src_ns < N_GLOBAL_SCALARS_S36 and rids_sub is not None and self.bank is not None)
            else None
        )
        return convert_arb_scalars(scal, self.n_scalars, necro_sel_pad=pad14)

    def _fill_memmap(self, rows_np, c0_np, c1_np, reinf_np, scal_np):
        if len(rows_np) == 0:
            return
        phys = self._row_map[rows_np] if self._row_map is not None else rows_np
        cids = np.searchsorted(self._chunk_offs_hi, phys, side="right")
        c0_id = int(cids[0])
        rids_all = self.rids_cpu.numpy() if self.n_scalars in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50) else None
        if bool((cids == c0_id).all()):
            sub = self._mms[c0_id][phys - self._chunk_offs[c0_id]]
            c0_np[:] = sub["c0"]
            c1_np[:] = sub["c1"]
            reinf_np[:] = sub["reinf"]
            rids_sub = rids_all[rows_np] if (rids_all is not None and self._mm_n_scalars[c0_id] != self.n_scalars) else None
            scal_np[:] = self._convert_mlae_scal(sub["scal"], self._mm_n_scalars[c0_id], rids_sub=rids_sub)
            return
        order = np.argsort(cids)
        c_sorted = cids[order]
        p_sorted = phys[order]
        splits = np.flatnonzero(np.diff(c_sorted)) + 1
        starts_s = np.empty(len(splits) + 1, dtype=np.int64)
        ends_s = np.empty(len(splits) + 1, dtype=np.int64)
        starts_s[0] = 0
        starts_s[1:] = splits
        ends_s[:-1] = splits
        ends_s[-1] = len(rows_np)
        for s_, e_ in zip(starts_s, ends_s):
            cid = int(c_sorted[s_])
            loc = p_sorted[s_:e_] - self._chunk_offs[cid]
            pos_idx = order[s_:e_]
            sub = self._mms[cid][loc]
            c0_np[pos_idx] = sub["c0"]
            c1_np[pos_idx] = sub["c1"]
            reinf_np[pos_idx] = sub["reinf"]
            rids_sub = rids_all[rows_np[pos_idx]] if (rids_all is not None and self._mm_n_scalars[cid] != self.n_scalars) else None
            scal_np[pos_idx] = self._convert_mlae_scal(sub["scal"], self._mm_n_scalars[cid], rids_sub=rids_sub)

    def _gather_rows_dev(self, rows_cpu, include_rids=False):
        if rows_cpu.device.type != "cpu" or rows_cpu.dtype != torch.int64:
            rows_cpu = rows_cpu.to(device="cpu", dtype=torch.int64)
        m = len(rows_cpu)
        ns = self.n_scalars
        if m == 0:
            c0_d = torch.empty((0, CELLS), dtype=torch.int32, device=self.dev)
            c1_d = torch.empty((0, CELLS), dtype=torch.int32, device=self.dev)
            reinf_d = torch.empty((0, MAX_ROSTER_SLOTS, 2), dtype=torch.float32, device=self.dev)
            scal_d = torch.empty((0, ns), dtype=torch.float32, device=self.dev)
            if include_rids:
                return torch.empty(0, dtype=torch.int32, device=self.dev), c0_d, c1_d, reinf_d, scal_d
            return c0_d, c1_d, reinf_d, scal_d
        if self._is_cuda:
            s = self._pin_slot
            self._pin_slot = 1 - s
            if self._pin_ev[s] is not None:
                self._pin_ev[s].synchronize()
            if self._pin_c0[s] is None or self._pin_c0[s].shape[0] < m:
                cap = max(m, 4096)
                self._pin_rids[s] = torch.empty(cap, dtype=torch.int32, pin_memory=True)
                self._pin_c0[s] = torch.empty((cap, CELLS), dtype=torch.uint8, pin_memory=True)
                self._pin_c1[s] = torch.empty((cap, CELLS), dtype=torch.uint8, pin_memory=True)
                self._pin_reinf[s] = torch.empty((cap, MAX_ROSTER_SLOTS, 2), dtype=torch.uint8, pin_memory=True)
                self._pin_scal[s] = torch.empty((cap, ns), dtype=torch.float32, pin_memory=True)
            pc0 = self._pin_c0[s][:m]
            pc1 = self._pin_c1[s][:m]
            preinf = self._pin_reinf[s][:m]
            pscal = self._pin_scal[s][:m]
            if self._mms is not None:
                self._fill_memmap(rows_cpu.numpy(), pc0.numpy(), pc1.numpy(), preinf.numpy(), pscal.numpy())
            else:
                torch.index_select(self.c0_cpu, 0, rows_cpu, out=pc0)
                torch.index_select(self.c1_cpu, 0, rows_cpu, out=pc1)
                torch.index_select(self.reinf_cpu, 0, rows_cpu, out=preinf)
                torch.index_select(self.scal_cpu, 0, rows_cpu, out=pscal)
            if include_rids:
                prids = self._pin_rids[s][:m]
                torch.index_select(self.rids_cpu, 0, rows_cpu, out=prids)
                rids_d = prids.to(self.dev, non_blocking=True)
            c0_d = pc0.to(self.dev, non_blocking=True).to(torch.int32)
            c1_d = pc1.to(self.dev, non_blocking=True).to(torch.int32)
            reinf_d = preinf.to(self.dev, non_blocking=True).float()
            scal_d = pscal.to(self.dev, non_blocking=True)
            ev = self._pin_ev[s]
            if ev is None:
                ev = torch.cuda.Event()
                self._pin_ev[s] = ev
            ev.record()
            if include_rids:
                return rids_d, c0_d, c1_d, reinf_d, scal_d
            return c0_d, c1_d, reinf_d, scal_d
        if self._mms is not None:
            c0_t = torch.empty((m, CELLS), dtype=torch.uint8)
            c1_t = torch.empty((m, CELLS), dtype=torch.uint8)
            reinf_t = torch.empty((m, MAX_ROSTER_SLOTS, 2), dtype=torch.uint8)
            scal_t = torch.empty((m, ns), dtype=torch.float32)
            self._fill_memmap(rows_cpu.numpy(), c0_t.numpy(), c1_t.numpy(), reinf_t.numpy(), scal_t.numpy())
            c0_d = c0_t.to(self.dev).to(torch.int32)
            c1_d = c1_t.to(self.dev).to(torch.int32)
            reinf_d = reinf_t.to(self.dev).float()
            scal_d = scal_t.to(self.dev)
        else:
            c0_d = self.c0_cpu[rows_cpu].to(self.dev).to(torch.int32)
            c1_d = self.c1_cpu[rows_cpu].to(self.dev).to(torch.int32)
            reinf_d = self.reinf_cpu[rows_cpu].to(self.dev).float()
            scal_d = self.scal_cpu[rows_cpu].to(self.dev)
        if include_rids:
            return self.rids_cpu[rows_cpu].to(self.dev), c0_d, c1_d, reinf_d, scal_d
        return c0_d, c1_d, reinf_d, scal_d

    def _fill_memmap_spells(self, rows_np, spell_np, dur_np, target_ch=SPELL_CHANNELS):
        if len(rows_np) == 0:
            return
        phys = self._row_map[rows_np] if self._row_map is not None else rows_np
        cids = np.searchsorted(self._chunk_offs_hi, phys, side="right")
        c0_id = int(cids[0])
        tch = int(target_ch)

        def _copy_sp(sub_sp, src_ch):
            if src_ch == tch:
                return sub_sp
            if tch == SPELL_WORLD_CHANNELS and src_ch == SPELL_CHANNELS:
                return promote_rspell_4_to_5_np(sub_sp)
            if tch == SPELL_CHANNELS and src_ch == SPELL_WORLD_CHANNELS:
                return demote_rspell_5_to_4_np(sub_sp)
            raise AssertionError((src_ch, tch))

        if bool((cids == c0_id).all()):
            src_ch = self._mm_spell_ch[c0_id] if self._mm_spell_ch is not None else (SPELL_CHANNELS if self._mm_n_scalars[c0_id] == N_GLOBAL_SCALARS_S50 else 0)
            if src_ch > 0:
                sub = self._mms[c0_id][phys - self._chunk_offs[c0_id]]
                spell_np[:] = _copy_sp(sub["spell"], src_ch)
                dur_np[:] = sub["dur"]
            else:
                spell_np.fill(0)
                dur_np.fill(0)
            return
        order = np.argsort(cids)
        c_sorted = cids[order]
        p_sorted = phys[order]
        splits = np.flatnonzero(np.diff(c_sorted)) + 1
        starts_s = np.empty(len(splits) + 1, dtype=np.int64)
        ends_s = np.empty(len(splits) + 1, dtype=np.int64)
        starts_s[0] = 0
        starts_s[1:] = splits
        ends_s[:-1] = splits
        ends_s[-1] = len(rows_np)
        for s_, e_ in zip(starts_s, ends_s):
            cid = int(c_sorted[s_])
            pos_idx = order[s_:e_]
            src_ch = self._mm_spell_ch[cid] if self._mm_spell_ch is not None else (SPELL_CHANNELS if self._mm_n_scalars[cid] == N_GLOBAL_SCALARS_S50 else 0)
            if src_ch > 0:
                loc = p_sorted[s_:e_] - self._chunk_offs[cid]
                sub = self._mms[cid][loc]
                spell_np[pos_idx] = _copy_sp(sub["spell"], src_ch)
                dur_np[pos_idx] = sub["dur"]
            else:
                spell_np[pos_idx] = 0
                dur_np[pos_idx] = 0

    def _gather_spell_rows_dev(self, rows_cpu, target_ch=SPELL_CHANNELS):
        if not self.has_spells:
            return None, None
        if rows_cpu.device.type != "cpu" or rows_cpu.dtype != torch.int64:
            rows_cpu = rows_cpu.to(device="cpu", dtype=torch.int64)
        m = len(rows_cpu)
        tch = int(target_ch)
        if m == 0:
            return (
                torch.empty((0, tch, NUM_SPELLS), dtype=torch.uint8, device=self.dev),
                torch.empty((0, CELLS, DUR_BYTES), dtype=torch.uint8, device=self.dev),
            )
        if self._is_cuda:
            s = self._pin_sp_slot
            self._pin_sp_slot = 1 - s
            if self._pin_sp_ev[s] is not None:
                self._pin_sp_ev[s].synchronize()
            if self._pin_spell[s] is None or self._pin_spell[s].shape[0] < m or self._pin_spell[s].shape[1] != tch:
                cap = max(m, 4096)
                self._pin_spell[s] = torch.empty((cap, tch, NUM_SPELLS), dtype=torch.uint8, pin_memory=True)
                self._pin_dur[s] = torch.empty((cap, CELLS, DUR_BYTES), dtype=torch.uint8, pin_memory=True)
            psp = self._pin_spell[s][:m]
            pdr = self._pin_dur[s][:m]
            if self._mms is not None:
                self._fill_memmap_spells(rows_cpu.numpy(), psp.numpy(), pdr.numpy(), target_ch=tch)
            else:
                sp_sel = self.spell_cpu[rows_cpu]
                if sp_sel.shape[1] == tch:
                    psp.copy_(sp_sel)
                elif tch == SPELL_WORLD_CHANNELS:
                    psp.copy_(promote_rspell_4_to_5_tensor(sp_sel))
                else:
                    psp.copy_(demote_rspell_5_to_4_tensor(sp_sel))
                torch.index_select(self.dur_cpu, 0, rows_cpu, out=pdr)
            sp_d = psp.to(self.dev, non_blocking=True)
            dr_d = pdr.to(self.dev, non_blocking=True)
            ev = self._pin_sp_ev[s]
            if ev is None:
                ev = torch.cuda.Event()
                self._pin_sp_ev[s] = ev
            ev.record()
            return sp_d, dr_d
        if self._mms is not None:
            sp_t = torch.empty((m, tch, NUM_SPELLS), dtype=torch.uint8)
            dr_t = torch.empty((m, CELLS, DUR_BYTES), dtype=torch.uint8)
            self._fill_memmap_spells(rows_cpu.numpy(), sp_t.numpy(), dr_t.numpy(), target_ch=tch)
            return sp_t.to(self.dev), dr_t.to(self.dev)
        sp_sel = self.spell_cpu[rows_cpu]
        if sp_sel.shape[1] != tch:
            sp_sel = promote_rspell_4_to_5_tensor(sp_sel) if tch == SPELL_WORLD_CHANNELS else demote_rspell_5_to_4_tensor(sp_sel)
        return sp_sel.to(self.dev), self.dur_cpu[rows_cpu].to(self.dev)

    def root_rows_dev(self, g_cpu):
        rows = self.root_cpu[g_cpu]
        return self._gather_rows_dev(rows, include_rids=True)

    def child_rows_dev(self, rows_cpu):
        return self._gather_rows_dev(rows_cpu, include_rids=False)

    def root_spell_rows_dev(self, g_cpu):
        if not self.has_spells:
            return None, None
        return self._gather_spell_rows_dev(self.root_cpu[g_cpu], target_ch=self.world_rspell_channels)

    def child_spell_rows_dev(self, rows_cpu):
        if not self.has_spells:
            return None, None
        # T2 children are strictly 4-channel mover-observable (slicing [0, 2, 3, 4] on MLAE v3!)
        return self._gather_spell_rows_dev(rows_cpu, target_ch=SPELL_CHANNELS)

    def root_board_state_cpu(self):
        r = self.root_cpu
        rids_np = self.rids_cpu[r].numpy()
        if self._mms is not None:
            m = len(r)
            c0_np = np.empty((m, CELLS), dtype=np.uint8)
            c1_np = np.empty((m, CELLS), dtype=np.uint8)
            reinf_np = np.empty((m, MAX_ROSTER_SLOTS, 2), dtype=np.uint8)
            scal_np = np.empty((m, self.n_scalars), dtype=np.float32)
            self._fill_memmap(r.numpy(), c0_np, c1_np, reinf_np, scal_np)
            return rids_np, c0_np, c1_np, reinf_np, scal_np
        return (
            rids_np,
            self.c0_cpu[r].numpy(),
            self.c1_cpu[r].numpy(),
            self.reinf_cpu[r].numpy(),
            self.scal_cpu[r].numpy(),
        )


def losses_arb(t0_net, trunk, t2, ds, idx, grad_trunk=False, counts=False, cdf2=None, aux=None, rank=None,
               node_visit_n0=0.0, per_record_norm=None, stage_weights=None, stage_tau=None, sub=None):
    """Joint `T0 -> T1 -> T2` tier-2 loss on `ArbT2Set`."""
    rids = ds.rids[idx]
    rboard = ds.rboard[idx].to(torch.int32)
    rterr = ds.rterr[idx].to(torch.int32)
    rreinf = ds.rreinf[idx].float()
    rscal = ds.rscal[idx]
    nfinal = ds.nfinal[idx].to(torch.int32)
    nflags = ds.nflags[idx].to(torch.int32)
    nreinf = ds.nreinf[idx].float()
    nscal = ds.nscal[idx]
    has_sp = bool(getattr(ds, "has_spells", False))
    rspell = ds.rspell[idx] if has_sp else None
    rdur = ds.rdur[idx] if has_sp else None
    nspell = ds.nspell[idx] if has_sp else None
    ndur = ds.ndur[idx] if has_sp else None
    with torch.set_grad_enabled(grad_trunk and torch.is_grad_enabled()):
        t0_ctx, t0_slot, rtbl, rnecro = ds.bank.eval_t0(t0_net, rids)
        h, base_p, _ = trunk.forward_trunk_with_base(
            rboard, rterr, rscal, rreinf, rtbl, t0_ctx, rnecro=rnecro, rspell=rspell, rdur=rdur
        )
    logit, vlog, v, _ = t2(
        h, rboard, rterr, rtbl, t0_ctx, t0_slot, nfinal, nflags, nreinf, nscal,
        rnecro=rnecro, base_p=base_p, need_ehead=False, rdur=rdur, ndur=ndur, nspell=nspell,
    )
    rec_of, kid = ds.batch(idx)
    flat = ds.kflat[kid].long()
    lg = logit[rec_of, flat]
    vl = vlog[rec_of, flat]
    if getattr(ds, "has_kdst", False):
        lg, vl = t2.add_explicit_move_gather(
            t2.last_y, rec_of, ds.ksrc[kid], ds.kslot[kid], ds.kdst[kid], lg, vl
        )
    # Single-variable joint stages (EndDurations=4, CardSettlement=5, PostCombatBoard=6, CombatSpells=7,
    # PostPortal=9) collapse kcell -> 0; per-cell stages (incl. PostMoves=8) keep kcell!
    stage_b_u8 = ds.stage_t[idx]
    group_cell = torch.where(is_joint_stage_tensor(stage_b_u8[rec_of]), 0, ds.kcell[kid].long())
    group = rec_of * CELLS + group_cell
    ng = len(idx) * CELLS
    lp = group_log_softmax(lg, group, ng)
    with _fp32():
        kn = ds.kn[kid]
        tot = torch.zeros(ng, device=lg.device).index_add_(0, group, kn)
        tgt = kn / tot[group].clamp(min=1e-9)
        tau_spec = getattr(ds, "stage_tau", None) if stage_tau is None else stage_tau
        if tau_spec is not None:
            if len(tau_spec) not in (8, 10):
                raise ValueError(f"stage_tau must have 8 or 10 entries for stages 0..7/0..9, got {tau_spec!r}")
            if any((not math.isfinite(float(v))) or float(v) < 0.0 for v in tau_spec):
                raise ValueError(f"stage_tau entries must be finite and >= 0, got {tau_spec!r}")
            if not any(float(v) > 0.0 for v in tau_spec):
                tau_spec = None
        if tau_spec is not None:
            nb_tau = len(idx)
            tau_vals = tuple(float(x) for x in tau_spec) + (0.0,) * max(0, 10 - len(tau_spec))
            tau_key = (tau_vals[:10], str(lg.device))
            tau_cache = getattr(ds, "_tau_tbl_cache", None)
            if tau_cache is not None and tau_cache[0] == tau_key:
                tau_tbl = tau_cache[1]
            else:
                tau_tbl = torch.tensor(tau_key[0], device=lg.device, dtype=torch.float32)
                ds._tau_tbl_cache = (tau_key, tau_tbl)
            if sub is not None:
                rec_is_t2 = torch.full((nb_tau,), sub == "t2", dtype=torch.bool, device=lg.device)
            elif getattr(ds, "is_t2", None) is not None:
                rec_is_t2 = ds.is_t2[idx]
            else:
                rec_is_t2 = torch.full((nb_tau,), getattr(ds, "sub", None) == "t2", dtype=torch.bool, device=lg.device)
            ds_sink = getattr(ds, "sink", None)
            if ds_sink is not None:
                rec_sink = ds_sink[idx]
            else:
                rec_sink = torch.zeros(nb_tau, dtype=torch.bool, device=lg.device)
            stage_l = stage_b_u8.long()
            tau_rec = torch.where(
                stage_l < 10,
                tau_tbl[stage_l.clamp(0, 9)],
                torch.zeros(nb_tau, device=lg.device, dtype=torch.float32),
            )
            retau_rec = rec_is_t2 & rec_sink & (tau_rec > 0.0)
            retau_kid = retau_rec[rec_of]
            pos = kn > 0
            retau_pos = retau_kid & pos
            tau_k = torch.where(retau_kid, tau_rec[rec_of], torch.ones_like(kn, dtype=torch.float32))
            log_w = (0.02 / tau_k) * torch.log(kn.float().clamp(min=1e-37))
            log_w = torch.where(retau_pos, log_w, torch.full_like(log_w, float("-inf")))
            m = torch.full((ng,), float("-inf"), device=lg.device, dtype=torch.float32).scatter_reduce(0, group, log_w, "amax")
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            w = torch.where(retau_pos, torch.exp(log_w - m_safe[group]), torch.zeros_like(log_w))
            s = torch.zeros(ng, device=lg.device, dtype=torch.float32).index_add_(0, group, w)
            tgt_retau = w / s[group].clamp(min=1e-9)
            tgt = torch.where(retau_kid, tgt_retau, tgt)
        supp = torch.zeros(ng, device=lg.device).index_add_(0, group, (kn > 0).float())
        cell_ok = (tot > 0) & (supp >= getattr(ds, "min_support", 1))
        tgt = tgt * cell_ok[group]
        km, qm = ds.kqok[kid], ds.qok[idx]
        kq = ds.kq[kid]
        use_per_rec = getattr(ds, "per_record_norm", False) if per_record_norm is None else bool(per_record_norm)
        sw_spec = getattr(ds, "stage_weights", None) if stage_weights is None else stage_weights
        if sw_spec is not None and len(sw_spec) > 0 and all(v == sw_spec[0] and v > 0 for v in sw_spec):
            sw_spec = None
        if not use_per_rec and sw_spec is None:
            n_cells = cell_ok.sum().clamp(min=1)
            l_prior = -(tgt * lp).sum() / n_cells
            h_tgt = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n_cells
            l_val = masked_bce(vl, kq, km)
            l_node = masked_bce(v, ds.q[idx], qm, vis=ds.rec_n[idx], visit_n0=node_visit_n0)
        else:
            nb = len(idx)
            if sw_spec is not None:
                stage_b = ds.stage_t[idx].long()
                sw_key = (tuple(float(x) for x in sw_spec), str(lg.device))
                sw_cache = getattr(ds, "_sw_tbl_cache", None)
                if sw_cache is not None and sw_cache[0] == sw_key:
                    sw_tbl = sw_cache[1]
                else:
                    sw_vals = list(sw_spec)
                    if len(sw_vals) < 10:
                        sw_vals = sw_vals + [1.0] * (10 - len(sw_vals))
                    sw_tbl = torch.tensor(sw_vals[:10], device=lg.device, dtype=torch.float32)
                    ds._sw_tbl_cache = (sw_key, sw_tbl)
                sw = sw_tbl[stage_b.clamp(0, sw_tbl.numel() - 1)]
            else:
                sw = None
            kid_ce = -(tgt * lp)
            kid_h = -(tgt * torch.log(tgt.clamp(min=1e-9)))
            km_f = km.float()
            kq_safe = torch.where(km, kq, torch.zeros_like(kq))
            per_kid_val = vloss_elem(vl, kq_safe) * km_f
            if use_per_rec:
                rec_cells = cell_ok.view(nb, CELLS).sum(dim=1)
                rec_has_prior = rec_cells > 0
                rec_ce = torch.zeros(nb, device=lg.device, dtype=torch.float32).index_add_(0, rec_of, kid_ce)
                rec_h = torch.zeros(nb, device=lg.device, dtype=torch.float32).index_add_(0, rec_of, kid_h)
                rec_prior = rec_ce / rec_cells.clamp(min=1).float()
                rec_h_mean = rec_h / rec_cells.clamp(min=1).float()
                wp = sw * rec_has_prior.float() if sw is not None else rec_has_prior.float()
                wp_sum = wp.sum()
                l_prior = torch.where(wp_sum > 0, (rec_prior * wp).sum() / wp_sum.clamp(min=1e-9), lg.float().sum() * 0.0)
                h_tgt = torch.where(wp_sum > 0, (rec_h_mean * wp).sum() / wp_sum.clamp(min=1e-9), lg.new_zeros((), dtype=torch.float32))

                rec_kcnt = torch.zeros(nb, device=vl.device, dtype=torch.float32).index_add_(0, rec_of, km_f)
                rec_ksum = torch.zeros(nb, device=vl.device, dtype=torch.float32).index_add_(0, rec_of, per_kid_val)
                rec_has_val = rec_kcnt > 0
                rec_val = rec_ksum / rec_kcnt.clamp(min=1.0)
                wv = sw * rec_has_val.float() if sw is not None else rec_has_val.float()
                wv_sum = wv.sum()
                l_val = torch.where(wv_sum > 0, (rec_val * wv).sum() / wv_sum.clamp(min=1e-9), vl.float().sum() * 0.0)
            else:
                cell_w = (cell_ok.view(nb, CELLS).float() * sw[:, None]).sum()
                kid_sw = sw[rec_of]
                l_prior = torch.where(cell_w > 0, (kid_ce * kid_sw).sum() / cell_w.clamp(min=1e-9), lg.float().sum() * 0.0)
                h_tgt = torch.where(cell_w > 0, (kid_h * kid_sw).sum() / cell_w.clamp(min=1e-9), lg.new_zeros((), dtype=torch.float32))
                kid_vw = kid_sw * km_f
                kid_vw_sum = kid_vw.sum()
                l_val = torch.where(kid_vw_sum > 0, (per_kid_val * kid_sw).sum() / kid_vw_sum.clamp(min=1e-9), vl.float().sum() * 0.0)
            if sw is None:
                l_node = masked_bce(v, ds.q[idx], qm, vis=ds.rec_n[idx], visit_n0=node_visit_n0)
            else:
                q_safe = torch.where(qm, ds.q[idx], torch.zeros_like(v))
                per_node = vloss_elem(v, q_safe)
                qm_f = qm.float()
                if node_visit_n0 > 0.0:
                    nv_ = ds.rec_n[idx].float().clamp(min=0.0)
                    vw = nv_ / (nv_ + node_visit_n0)
                    vw_sum = (vw * qm_f).sum()
                    vw = torch.where(vw_sum > 1e-6, vw, torch.ones_like(vw))
                    wn = qm_f * vw * sw
                else:
                    wn = qm_f * sw
                wn_sum = wn.sum()
                l_node = torch.where(wn_sum > 0, (per_node * wn).sum() / wn_sum.clamp(min=1e-9), v.float().sum() * 0.0)
    if cdf2 is not None and aux is not None:
        aux["cdf2"], aux["cdf2_cover"] = cdf2_terms(cdf2, t2, rec_of, flat, kq, km,
                                                    kth=ds.kth[kid] if getattr(ds, "kth", None) is not None else None)
    if rank is not None and aux is not None and getattr(ds, "ranks", None) is not None:
        rt = rank_terms(rank, t2, ds, idx)
        if rt is not None:
            aux["rank"], aux["rank_cover"] = rt
    if counts:
        return l_prior, l_val, l_node, h_tgt, int(km.sum()), int(qm.sum())
    return l_prior, l_val, l_node, h_tgt


def energy_loss_arb(t0_net, trunk, t2, es, g, grad_trunk=True, max_kids=None, backward_scale=None,
                    amp_ctx=None, scaler=None, detach_body=False):
    """Joint `T0 -> T1 -> T2` energy loss on `ArbESet` (`MLAE`), using 47-plane `T2NetArb.forward_energy`
    and exact `LV_FATE_ARB = 28..31` fate grouping."""
    g_cpu = g.cpu() if g.device.type != "cpu" else g
    dev = es.visits.device
    if len(g_cpu) == 0:
        z = torch.zeros((), device=dev)
        return z, z
    ctx = amp_ctx if amp_ctx is not None else _fp32
    kind = ENERGY_TARGET["kind"]
    v0_w = float(ENERGY_TARGET.get("v0_distill_weight", 0.0))
    v0_tau = float(ENERGY_TARGET.get("v0_tau", 0.05))
    use_subset = kind in ("boltz_ver_neg", "pairwise_ver")
    if use_subset:
        rng = ENERGY_TARGET.get("rng")
        if rng is None:
            rng = np.random.default_rng()
        if v0_w > 0.0:
            g_cpu, counts, nvers, nbads, rows_parts = _energy_subset_batch(es, g_cpu, kind, rng, include_v0_extra=True)
        else:
            g_cpu, counts, nvers, rows_parts = _energy_subset_batch(es, g_cpu, kind, rng)
            nbads = [c - nv for c, nv in zip(counts, nvers)]
        if len(g_cpu) == 0:
            z = torch.zeros((), device=dev)
            return z, z
        cnt_cpu = torch.tensor(counts, dtype=torch.int64)
    else:
        cnt_cpu = es.nkids_cpu[g_cpu]
    _, rboard_r, rterr_r, rreinf_r, rscal_r = es.root_rows_dev(g_cpu)
    rspell_r, rdur_r = es.root_spell_rows_dev(g_cpu)
    rids_r_cpu = es.rids_cpu[es.root_cpu[g_cpu]]
    use_grad_trunk = grad_trunk and not detach_body
    body_mods, body_modes = [], []
    if detach_body:
        ehead_set = set(t2.ehead.modules()) if hasattr(t2, "ehead") else set()
        body_mods = [m for m in list(t0_net.modules()) + list(trunk.modules()) + list(t2.modules()) if m not in ehead_set]
        body_modes = [m.training for m in body_mods]
        for m in body_mods:
            m.training = False
    try:
        with torch.set_grad_enabled(use_grad_trunk and torch.is_grad_enabled()):
            with ctx():
                rt0_ctx_r, _, rtbl_r, rnecro_r = es.bank.eval_t0(t0_net, rids_r_cpu)
                h, base_p_r, _ = trunk.forward_trunk_with_base(
                    rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, rt0_ctx_r,
                    rnecro=rnecro_r, rspell=rspell_r, rdur=rdur_r,
                )
        ng = max(len(g_cpu), 1)
        ranges = energy_chunks(cnt_cpu, max_kids) if max_kids else [(0, len(g_cpu))]
        decouple_trunk = backward_scale is not None and use_grad_trunk and torch.is_grad_enabled() and h.requires_grad
        h_grad = torch.zeros_like(h) if decouple_trunk else None
        ctx_grad = torch.zeros_like(rt0_ctx_r) if (decouple_trunk and rt0_ctx_r.requires_grad) else None
        any_grad = False
        ce = torch.zeros((), device=dev)
        hf = torch.zeros((), device=dev)
        for a, b in ranges:
            gc_cpu, cc_cpu = g_cpu[a:b], cnt_cpu[a:b]
            if use_subset:
                grp_cpu = torch.repeat_interleave(torch.arange(b - a, dtype=torch.int64), cc_cpu)
                if len(grp_cpu) == 0:
                    continue
                rows_cpu = torch.from_numpy(np.concatenate(rows_parts[a:b]).astype(np.int64, copy=False))
            else:
                grp_cpu, rows_cpu = _energy_chunk_rows_cpu(es, gc_cpu, cc_cpu)
                if len(rows_cpu) == 0:
                    continue
            grp_dev = grp_cpu.to(dev, non_blocking=True)
            rows_dev = rows_cpu.to(dev, non_blocking=True)
            nfinal_c, nflags_c, nreinf_c, nscal_c = es.child_rows_dev(rows_cpu)
            nspell_c, ndur_c = es.child_spell_rows_dev(rows_cpu)
            h_in = h[a:b].detach().requires_grad_(True) if decouple_trunk else h[a:b]
            ctx_chunk = rt0_ctx_r[a:b].detach().requires_grad_(True) if (ctx_grad is not None) else rt0_ctx_r[a:b]
            rdur_chunk = rdur_r[a:b] if rdur_r is not None else None
            with ctx():
                e = t2.forward_energy_factored(
                    h_in, base_p_r[a:b], ctx_chunk, rtbl_r[a:b], grp_dev,
                    nfinal_c, nflags_c, nscal_c, nreinf_c,
                    rnecro_roots=rnecro_r[a:b], detach=detach_body,
                    rdur_roots=rdur_chunk, nspell=nspell_c, ndur=ndur_c,
                )
            with _fp32():
                energy_l2 = float(ENERGY_TARGET.get("l2", 0.0))
                if kind == "boltz_ver_neg":
                    is_neg_np = np.empty(len(rows_cpu), dtype=np.float32)
                    lo = 0
                    for cnt_k, nv_k in zip(counts[a:b], nvers[a:b]):
                        is_neg_np[lo : lo + nv_k] = 0.0
                        is_neg_np[lo + nv_k : lo + cnt_k] = 1.0
                        lo += cnt_k
                    is_neg_dev = torch.from_numpy(is_neg_np).to(dev, non_blocking=True)
                    q_sub = es.q[rows_dev].float() - 0.01 * is_neg_dev
                    lp = group_log_softmax(e, grp_dev, b - a)
                    tgt = torch.exp(group_log_softmax(q_sub / ENERGY_TARGET["tau"], grp_dev, b - a))
                    c_ce = -(tgt * lp).sum() / ng
                    if energy_l2 > 0.0:
                        e_all = e.float()
                        l2_sum = e_all.new_tensor(0.0)
                        lo = 0
                        for cnt_k, nv_k in zip(counts[a:b], nvers[a:b]):
                            l2_sum = l2_sum + e_all[lo : lo + nv_k].pow(2).mean()
                            lo += cnt_k
                        c_ce = c_ce + (energy_l2 * l2_sum) / ng
                    c_hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / ng
                elif kind == "pairwise_ver":
                    pair_rel = bool(ENERGY_TARGET.get("pair_rel", False))
                    wf_weight = float(ENERGY_TARGET.get("within_fate_weight", 0.0))
                    wf_dq = float(ENERGY_TARGET.get("within_fate_dq", 0.006))
                    wf_min_visits = int(ENERGY_TARGET.get("within_fate_min_visits", 0))
                    energy_var_l2 = float(ENERGY_TARGET.get("var_l2", 0.0))
                    q_all = es.q[rows_dev].float()
                    e_all = e.float()
                    vis_all = es.visits[rows_dev].float() if (pair_rel or v0_w > 0.0 or (wf_weight > 0.0 and wf_min_visits > 0)) else None
                    sv_all = es.sv[rows_dev].float() if v0_w > 0.0 else None
                    tau2_all = (0.032 / (vis_all - 1.0).clamp(min=1.0).pow(0.53)) if pair_rel else None
                    c_ce = _pairwise_ver_chunk_loss(
                        e_all,
                        q_all,
                        counts[a:b],
                        nvers[a:b],
                        nbads[a:b],
                        ng,
                        pair_rel=pair_rel,
                        tau2_all=tau2_all,
                        wf_weight=wf_weight,
                        wf_dq=wf_dq,
                        wf_min_visits=wf_min_visits,
                        nflags=nflags_c if wf_weight > 0.0 else None,
                        energy_l2=energy_l2,
                        energy_var_l2=energy_var_l2,
                        v0_w=v0_w,
                        v0_tau=v0_tau,
                        vis_all=vis_all,
                        sv_all=sv_all,
                        grp_dev=grp_dev,
                    )
                    c_hf = e_all.new_tensor(0.0)
                else:
                    lp = group_log_softmax(e, grp_dev, b - a)
                    tgt = energy_targets(es, rows_dev, grp_dev, b - a)
                    c_ce = -(tgt * lp).sum() / ng
                    if energy_l2 > 0.0:
                        c_ce = c_ce + energy_l2 * e.float().pow(2).mean() * ((b - a) / ng)
                    c_hf = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / ng
            if backward_scale is not None and c_ce.requires_grad:
                loss_chunk = backward_scale * c_ce
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss_chunk).backward()
                else:
                    loss_chunk.backward()
                if decouple_trunk:
                    if h_in.grad is not None:
                        h_grad[a:b] = h_in.grad
                        any_grad = True
                    if ctx_grad is not None and ctx_chunk.grad is not None:
                        ctx_grad[a:b] = ctx_chunk.grad
                        any_grad = True
                c_ce = c_ce.detach()
            ce = ce + c_ce
            hf = hf + c_hf
        if decouple_trunk and any_grad:
            if ctx_grad is not None:
                torch.autograd.backward([h, rt0_ctx_r], [h_grad, ctx_grad])
            else:
                h.backward(h_grad)
        return ce, hf
    finally:
        for m, t_ in zip(body_mods, body_modes):
            m.training = t_


def load_teacher_models(teacher_dir, dev, need_t2=False, tag="teacher"):
    """Load a frozen teacher directory (net.pt + optional t2.pt + meta.json), auto-detecting
    its arch/norm/gpool/gpool_se/hex_planes/t1_rich_head/pos_tf/vhead_res/kid_move_gather/
    kid_adv/lview/lview_v2/t1_trunk/t1_node without mutating student globals.
    Returns (t_trunk, tt2, tv1, info)."""
    import minions_steps_learner as _sl

    tm_path = os.path.join(teacher_dir, "meta.json")
    tm = json.load(open(tm_path)) if os.path.exists(tm_path) else {}
    tn1_path = os.path.join(teacher_dir, "net.pt")
    tt2_path = os.path.join(teacher_dir, "t2.pt")
    t_t1_arch = tm.get("t1_arch", "pos:96x8")
    t_arch = tm.get("arch", "96x6")
    t_lview = bool(tm.get("lview", True))
    t_t1_from_t2 = bool(tm.get("t1_from_t2", False))
    t_t1_trunk = bool(tm.get("t1_trunk", False))
    t_t1_node = bool(
        tm.get("t1_node", False)
        or ("pos_value_bce_excess" in (tm.get("holdout") or {}))
        or ("pos_value_bce_excess" in (tm.get("holdout_before") or {}))
    )
    t_n_scalars = int(tm.get("n_scalars") or n_scalars_of(tn1_path, default=N_SCALARS_S16))
    t_lv_slots = lv_slots_of(tt2_path, default=LV_SLOTS_V46) if t_lview else LV_SLOTS_V46
    saved = (_sl.NORM, _sl.GPOOL, _sl.GPOOL_SE)
    try:
        _sl.NORM = tm.get("norm", "bn")
        _sl.GPOOL = bool(tm.get("gpool") or has_gpool(tn1_path) or has_gpool(tt2_path))
        _sl.GPOOL_SE = bool(tm.get("gpool_se") or has_gpool_se(tn1_path) or has_gpool_se(tt2_path))
        tn1 = build_t1(
            t_t1_arch,
            hex_planes=bool(tm.get("hex_planes") or has_hex_planes(tn1_path)),
            rich_head=bool(tm.get("t1_rich_head") or has_t1_rich_head(tn1_path)),
            pos_tf=int(tm.get("pos_tf") or pos_tf_of(tn1_path)),
            n_scalars=t_n_scalars,
        ).to(dev)
        sd1 = torch.load(tn1_path, map_location=dev)
        if isinstance(tn1, PosNet):
            sd1 = pos_from_res(sd1, n_scalars=t_n_scalars)
        load_lenient(tn1, sd1, f"{tag} net1")
        tn1.eval()
        for p in tn1.parameters():
            p.requires_grad_(False)
        t_trunk = Trunk(tn1).eval()
        tt2 = None
        if need_t2 or not (t_t1_trunk or not (t_t1_from_t2 or t_lview)):
            tch, tbl, thd = parse_arch(t_arch)
            tt2 = T2Net(
                tn1.stem[0].out_channels,
                tch,
                tbl,
                t_lview,
                thd,
                energy_arch=energy_arch_of(tt2_path),
                vhead_res=bool(tm.get("vhead_res") or has_vhead_res(tt2_path)),
                kid_move_gather=bool(tm.get("kid_move_gather") or has_kid_move_gather(tt2_path)),
                kid_adv=bool(tm.get("kid_adv") or has_kid_adv(tt2_path)),
                n_scalars=t_n_scalars,
                lv_slots=t_lv_slots,
            ).to(dev)
            load_lenient(tt2, translate_t2(torch.load(tt2_path, map_location=dev), t_lview, c_trunk=tn1.stem[0].out_channels, n_scalars=t_n_scalars, lv_slots=t_lv_slots), f"{tag} t2")
            tt2.eval()
            for p in tt2.parameters():
                p.requires_grad_(False)
        if t_t1_trunk or not (t_t1_from_t2 or t_lview):
            tv1 = tn1
        else:
            tv1 = RootValue(t_trunk, tt2, t_t1_node).eval()
    finally:
        _sl.NORM, _sl.GPOOL, _sl.GPOOL_SE = saved
    info = {
        "t1_arch": t_t1_arch,
        "arch": t_arch,
        "t1_trunk": t_t1_trunk,
        "t1_node": t_t1_node,
        "lview": t_lview,
        "lview_v2": bool(tm.get("lview_v2") or lview_v2_of(tn1_path)),
        "n_scalars": t_n_scalars,
        "lv_slots": t_lv_slots,
    }
    return t_trunk, tt2, tv1, info


def load_t1_teacher(teacher_dir, dev):
    """Load a frozen teacher's tier-1 value model for --distill-t1."""
    _, _, tv1, info = load_teacher_models(teacher_dir, dev, need_t2=False, tag="distill-t1")
    return tv1, info


def _bn_stats_crc(*mods):
    """Fast deterministic CRC32 over all BatchNorm running_mean / running_var buffers in `mods`.
    Detects in-place Surgery A BN refolds when loading a previous gen's opt.pt."""
    crc = 0
    for mod in mods:
        if mod is None:
            continue
        for name, m in mod.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                crc = zlib.crc32(name.encode(), crc)
                for buf in (m.running_mean, m.running_var):
                    if buf is not None:
                        arr = np.ascontiguousarray(buf.detach().float().cpu().numpy(), dtype="<f4")
                        crc = zlib.crc32(arr.tobytes(), crc)
    return int(crc & 0xFFFFFFFF)


def _is_no_decay_param(name, param):
    """Under `--adam-no-decay-1d`, exclude 1D/0D params (biases, norms) AND 3D T0 positional params
    (`slot_pos [1,24,64]`, `pos_bias [4,24,24]`) from AdamW weight decay (Carbon #1234 #8)."""
    if param.ndim < 2:
        return True
    return name.endswith(".slot_pos") or name.endswith(".pos_bias") or name in ("slot_pos", "pos_bias")


def _build_opt_groups(named_param_sets, wd, no_decay_1d):
    """Build AdamW param groups and logical clip-group param lists.
    `named_param_sets`: list of `(tag, [(param_name, param), ...], lr)`.
    When `no_decay_1d=True`, splits each set into decay (`weight_decay=wd`)
    and no-decay (`_is_no_decay_param`, `weight_decay=0.0`).
    Returns `(groups, group_names, group_shapes, clip_param_lists)`."""
    groups = []
    group_names = []
    group_shapes = []
    clip_param_lists = []
    for _tag, named_ps, lr in named_param_sets:
        if not named_ps:
            continue
        clip_param_lists.append([p for _, p in named_ps])
        if no_decay_1d:
            dec = [(n, p) for n, p in named_ps if not _is_no_decay_param(n, p)]
            nodec = [(n, p) for n, p in named_ps if _is_no_decay_param(n, p)]
            if dec:
                groups.append({"params": [p for _, p in dec], "lr": lr, "weight_decay": wd})
                group_names.append([n for n, _ in dec])
                group_shapes.append([list(p.shape) for _, p in dec])
            if nodec:
                groups.append({"params": [p for _, p in nodec], "lr": lr, "weight_decay": 0.0})
                group_names.append([n for n, _ in nodec])
                group_shapes.append([list(p.shape) for _, p in nodec])
        else:
            groups.append({"params": [p for _, p in named_ps], "lr": lr})
            group_names.append([n for n, _ in named_ps])
            group_shapes.append([list(p.shape) for _, p in named_ps])
    return groups, group_names, group_shapes, clip_param_lists


def _opt_compat_dict(
    group_names,
    group_shapes,
    lr,
    wd,
    no_decay_1d,
    t2_per_record_norm,
    t2_stage_weights,
    freeze_trunk,
    energy_only,
    bn_stats_crc,
):
    return {
        "version": 1,
        "param_count": sum(len(s) for s in group_shapes),
        "group_shapes": group_shapes,
        "param_names": group_names,
        "lr": float(lr),
        "wd": float(wd),
        "no_decay_1d": bool(no_decay_1d),
        "t2_per_record_norm": bool(t2_per_record_norm),
        "stage_weights": list(t2_stage_weights[:3]) if t2_stage_weights is not None else [1.0, 1.0, 1.0],
        "freeze_trunk": bool(freeze_trunk),
        "energy_only": bool(energy_only),
        "bn_stats_crc": int(bn_stats_crc),
    }


def widen_opt_payload_for_water(payload, expected_group_shapes=None, c_trunk=None):
    """Widen a legacy 25-plane AdamW opt.pt payload to 26-plane (LV_WATER = 25).

    For `net1.stem.0.weight` (27->28 or 30->31 at dim-1 idx 13; or 41->42 at idx 25)
    and `t2.inp.0.weight` (c_trunk+25+16 -> c_trunk+26+16 at dim-1 idx c_trunk+25):
      - `exp_avg`: insert exact 0.0 slice
      - `exp_avg_sq` / `max_exp_avg_sq`: insert clone of `LV_GRAVE` slice (idx 12 / c_trunk+12)
      - `step` and `compat.bn_stats_crc`: untouched
      - `compat.group_shapes`: updated to the widened shapes
    Returns `(new_payload, widened_info)` where `widened_info` is a list of
    `(param_name, old_shape, new_shape, insert_idx, grave_idx)`.
    """
    if not isinstance(payload, dict) or "compat" not in payload or "state_dict" not in payload:
        return payload, []
    compat = payload["compat"]
    sd = payload["state_dict"]
    if not isinstance(compat, dict) or not isinstance(sd, dict):
        return payload, []
    param_names = compat.get("param_names")
    group_shapes = compat.get("group_shapes")
    param_groups = sd.get("param_groups")
    state = sd.get("state")
    if not (
        isinstance(param_names, list)
        and isinstance(group_shapes, list)
        and isinstance(param_groups, list)
        and isinstance(state, dict)
        and len(param_names) == len(group_shapes) == len(param_groups)
    ):
        return payload, []
    if expected_group_shapes is not None and (
        not isinstance(expected_group_shapes, list) or len(expected_group_shapes) != len(group_shapes)
    ):
        return payload, []

    pos_legacy_in = (
        LEGACY_POS_PLANES + POS_SCALARS_S16 + 1,
        LEGACY_POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
        LEGACY_POS_PLANES + POS_SCALARS_S22 + 1,
        LEGACY_POS_PLANES + POS_SCALARS_S22 + 1 + HEX_PLANES_COUNT,
    )
    res_legacy_in = (LEGACY_SPARSE_PLANES + N_SCALARS_S16, LEGACY_SPARSE_PLANES + N_SCALARS)

    targets = []
    for gi, (names, shapes, pg) in enumerate(zip(param_names, group_shapes, param_groups)):
        pids = pg.get("params", ())
        if len(names) != len(shapes) or len(names) != len(pids):
            return payload, []
        if expected_group_shapes is not None and len(expected_group_shapes[gi]) != len(shapes):
            return payload, []
        for pi, (name, sh, pid) in enumerate(zip(names, shapes, pids)):
            if not (isinstance(sh, list) and len(sh) == 4):
                continue
            exp_sh = expected_group_shapes[gi][pi] if expected_group_shapes is not None else None
            if exp_sh is not None:
                if sh == exp_sh:
                    continue
                if not (isinstance(exp_sh, list) and len(exp_sh) == 4 and sh[0] == exp_sh[0] and sh[2:] == exp_sh[2:] and sh[1] + 1 == exp_sh[1]):
                    continue
            if name == "net1.stem.0.weight":
                if sh[1] in pos_legacy_in:
                    targets.append((gi, pi, pid, name, sh, POS_BOARD_PLANES, LV_GRAVE))
                elif sh[1] in res_legacy_in:
                    targets.append((gi, pi, pid, name, sh, LV_WATER, LV_GRAVE))
            elif name == "t2.inp.0.weight":
                for ns in VALID_N_SCALARS:
                    ct = (exp_sh[1] - SPARSE_PLANES - ns) if exp_sh is not None else c_trunk
                    if ct is not None and ct > 0 and sh[1] == ct + LEGACY_SPARSE_PLANES + ns:
                        targets.append((gi, pi, pid, name, sh, ct + LV_WATER, ct + LV_GRAVE))
                        break

    if not targets:
        return payload, []

    new_compat = dict(compat)
    new_group_shapes = [list(g) for g in group_shapes]
    new_state = dict(state)
    widened_info = []
    for gi, pi, pid, name, sh, insert_idx, grave_idx in targets:
        new_sh = list(sh)
        new_sh[1] = sh[1] + 1
        new_group_shapes[gi][pi] = new_sh
        if pid in new_state:
            st = dict(new_state[pid])
            if "exp_avg" in st:
                t = st["exp_avg"]
                if tuple(t.shape) != tuple(sh):
                    return payload, []
                st["exp_avg"] = torch.cat([t[:, :insert_idx], torch.zeros_like(t[:, :1]), t[:, insert_idx:]], 1)
            for sk in ("exp_avg_sq", "max_exp_avg_sq"):
                if sk in st:
                    t = st[sk]
                    if tuple(t.shape) != tuple(sh):
                        return payload, []
                    st[sk] = torch.cat([t[:, :insert_idx], t[:, grave_idx : grave_idx + 1].clone(), t[:, insert_idx:]], 1)
            new_state[pid] = st
        widened_info.append((name, tuple(sh), tuple(new_sh), insert_idx, grave_idx))

    new_compat["group_shapes"] = new_group_shapes
    new_sd = dict(sd)
    new_sd["state"] = new_state
    new_payload = dict(payload)
    new_payload["compat"] = new_compat
    new_payload["state_dict"] = new_sd
    return new_payload, widened_info


def widen_opt_payload_for_mp(payload, expected_group_shapes=None, c_trunk=None):
    """Widen a 16-scalar 26-plane AdamW opt.pt payload to 22-scalar (6 MP scalars sc[16..22]).

    For `net1.stem.0.weight` (PosNet 28->34 or 31->37 at dim-1 idx 27; or ResNet 42->48 at idx 42)
    and `t2.inp.0.weight` (c_trunk+26+16 -> c_trunk+26+22 at dim-1 idx c_trunk+42):
      - `exp_avg`: insert 6 exact 0.0 slices
      - `exp_avg_sq` / `max_exp_avg_sq`: seed 6 slices by cloning `sc[12]` (`turns_left`)
        second-moment slice (dim-1 idx 26 in PosNet, idx 38 in ResNet, idx c_trunk+26+12 in T2Net)
        so AdamW has well-scaled [0, 1] variance from step 1
      - `step` and `compat.bn_stats_crc`: untouched
      - `compat.group_shapes`: updated to the widened shapes
    Returns `(new_payload, widened_info)` where `widened_info` is a list of
    `(param_name, old_shape, new_shape, insert_idx, turns_left_idx)`.
    """
    if not isinstance(payload, dict) or "compat" not in payload or "state_dict" not in payload:
        return payload, []
    compat = payload["compat"]
    sd = payload["state_dict"]
    if not isinstance(compat, dict) or not isinstance(sd, dict):
        return payload, []
    param_names = compat.get("param_names")
    group_shapes = compat.get("group_shapes")
    param_groups = sd.get("param_groups")
    state = sd.get("state")
    if not (
        isinstance(param_names, list)
        and isinstance(group_shapes, list)
        and isinstance(param_groups, list)
        and isinstance(state, dict)
        and len(param_names) == len(group_shapes) == len(param_groups)
    ):
        return payload, []
    if expected_group_shapes is not None and (
        not isinstance(expected_group_shapes, list) or len(expected_group_shapes) != len(group_shapes)
    ):
        return payload, []

    pos_s16_in = (
        POS_PLANES + POS_SCALARS_S16 + 1,
        POS_PLANES + POS_SCALARS_S16 + 1 + HEX_PLANES_COUNT,
    )
    res_s16_in = SPARSE_PLANES + N_SCALARS_S16

    targets = []
    for gi, (names, shapes, pg) in enumerate(zip(param_names, group_shapes, param_groups)):
        pids = pg.get("params", ())
        if len(names) != len(shapes) or len(names) != len(pids):
            return payload, []
        if expected_group_shapes is not None and len(expected_group_shapes[gi]) != len(shapes):
            return payload, []
        for pi, (name, sh, pid) in enumerate(zip(names, shapes, pids)):
            if not (isinstance(sh, list) and len(sh) == 4):
                continue
            exp_sh = expected_group_shapes[gi][pi] if expected_group_shapes is not None else None
            if exp_sh is not None:
                if sh == exp_sh:
                    continue
                if not (
                    isinstance(exp_sh, list)
                    and len(exp_sh) == 4
                    and sh[0] == exp_sh[0]
                    and sh[2:] == exp_sh[2:]
                    and sh[1] + N_MP_SCALARS == exp_sh[1]
                ):
                    continue
            if name == "net1.stem.0.weight":
                if sh[1] in pos_s16_in:
                    targets.append((gi, pi, pid, name, sh, POS_PLANES + POS_SCALARS_S16, POS_PLANES + 12))
                elif sh[1] == res_s16_in:
                    targets.append((gi, pi, pid, name, sh, res_s16_in, SPARSE_PLANES + 12))
            elif name == "t2.inp.0.weight":
                ct = (exp_sh[1] - SPARSE_PLANES - N_SCALARS) if exp_sh is not None else c_trunk
                if ct is not None and ct > 0 and sh[1] == ct + SPARSE_PLANES + N_SCALARS_S16:
                    targets.append((gi, pi, pid, name, sh, ct + SPARSE_PLANES + N_SCALARS_S16, ct + SPARSE_PLANES + 12))

    if not targets:
        return payload, []

    new_compat = dict(compat)
    new_group_shapes = [list(g) for g in group_shapes]
    new_state = dict(state)
    widened_info = []
    for gi, pi, pid, name, sh, insert_idx, tl_idx in targets:
        new_sh = list(sh)
        new_sh[1] = sh[1] + N_MP_SCALARS
        new_group_shapes[gi][pi] = new_sh
        if pid in new_state:
            st = dict(new_state[pid])
            if "exp_avg" in st:
                t = st["exp_avg"]
                if tuple(t.shape) != tuple(sh):
                    return payload, []
                z = torch.zeros((sh[0], N_MP_SCALARS, sh[2], sh[3]), dtype=t.dtype, device=t.device)
                st["exp_avg"] = torch.cat([t[:, :insert_idx], z, t[:, insert_idx:]], 1)
            for sk in ("exp_avg_sq", "max_exp_avg_sq"):
                if sk in st:
                    t = st[sk]
                    if tuple(t.shape) != tuple(sh):
                        return payload, []
                    seed_sq = t[:, tl_idx : tl_idx + 1].expand(-1, N_MP_SCALARS, -1, -1).clone()
                    st[sk] = torch.cat([t[:, :insert_idx], seed_sq, t[:, insert_idx:]], 1)
            new_state[pid] = st
        widened_info.append((name, tuple(sh), tuple(new_sh), insert_idx, tl_idx))

    new_compat["group_shapes"] = new_group_shapes
    new_sd = dict(sd)
    new_sd["state"] = new_state
    new_payload = dict(payload)
    new_payload["compat"] = new_compat
    new_payload["state_dict"] = new_sd
    return new_payload, widened_info


def widen_opt_payload_for_exile(payload, expected_group_shapes=None):
    """Widen a 46-slot (92-row) AdamW opt.pt payload to 47-slot (94-row) for LV_EXILE_SLOT=46.

    For `t2.kid.weight` ([92, C, 1, 1] -> [94, C, 1, 1]) and `t2.kid.bias` ([92] -> [94]):
      - `exp_avg`: insert exact 0.0 row at policy idx 46 and value idx 93 (shifting old 46..92 -> 47..93)
      - `exp_avg_sq` / `max_exp_avg_sq`: insert clone of stay-policy row `LV_MOVE_OFF` (idx 3) at idx 46
        and clone of stay-value row `46 + LV_MOVE_OFF` (idx 49) at idx 93
      - `step` and `compat.bn_stats_crc`: untouched
      - `compat.group_shapes`: updated to the widened shapes
    Returns `(new_payload, widened_info)` where `widened_info` is a list of
    `(param_name, old_shape, new_shape, stay_pol_idx, stay_val_idx)`.
    """
    if not isinstance(payload, dict) or "compat" not in payload or "state_dict" not in payload:
        return payload, []
    compat = payload["compat"]
    sd = payload["state_dict"]
    if not isinstance(compat, dict) or not isinstance(sd, dict):
        return payload, []
    param_names = compat.get("param_names")
    group_shapes = compat.get("group_shapes")
    param_groups = sd.get("param_groups")
    state = sd.get("state")
    if not (
        isinstance(param_names, list)
        and isinstance(group_shapes, list)
        and isinstance(param_groups, list)
        and isinstance(state, dict)
        and len(param_names) == len(group_shapes) == len(param_groups)
    ):
        return payload, []
    if expected_group_shapes is not None and (
        not isinstance(expected_group_shapes, list) or len(expected_group_shapes) != len(group_shapes)
    ):
        return payload, []

    old_rows = 2 * LV_SLOTS_V46  # 92
    new_rows = 2 * LV_SLOTS      # 94
    stay_pol_idx = LV_MOVE_OFF                 # 3
    stay_val_idx = LV_SLOTS_V46 + LV_MOVE_OFF  # 49

    targets = []
    for gi, (names, shapes, pg) in enumerate(zip(param_names, group_shapes, param_groups)):
        pids = pg.get("params", ())
        if len(names) != len(shapes) or len(names) != len(pids):
            return payload, []
        if expected_group_shapes is not None and len(expected_group_shapes[gi]) != len(shapes):
            return payload, []
        for pi, (name, sh, pid) in enumerate(zip(names, shapes, pids)):
            if not isinstance(sh, list) or not sh:
                continue
            exp_sh = expected_group_shapes[gi][pi] if expected_group_shapes is not None else None
            if exp_sh is not None:
                if sh == exp_sh:
                    continue
                if not (
                    isinstance(exp_sh, list)
                    and len(exp_sh) == len(sh)
                    and sh[0] == old_rows
                    and exp_sh[0] == new_rows
                    and sh[1:] == exp_sh[1:]
                ):
                    continue
            if name == "t2.kid.weight" and len(sh) == 4 and sh[0] == old_rows:
                targets.append((gi, pi, pid, name, sh))
            elif name == "t2.kid.bias" and len(sh) == 1 and sh[0] == old_rows:
                targets.append((gi, pi, pid, name, sh))

    if not targets:
        return payload, []

    new_compat = dict(compat)
    new_group_shapes = [list(g) for g in group_shapes]
    new_state = dict(state)
    widened_info = []
    for gi, pi, pid, name, sh in targets:
        new_sh = list(sh)
        new_sh[0] = new_rows
        new_group_shapes[gi][pi] = new_sh
        if pid in new_state:
            st = dict(new_state[pid])
            if "exp_avg" in st:
                t = st["exp_avg"]
                if tuple(t.shape) != tuple(sh):
                    return payload, []
                z_pol = torch.zeros((1,) + t.shape[1:], dtype=t.dtype, device=t.device)
                z_val = torch.zeros((1,) + t.shape[1:], dtype=t.dtype, device=t.device)
                st["exp_avg"] = torch.cat([t[:LV_SLOTS_V46], z_pol, t[LV_SLOTS_V46:], z_val], 0)
            for sk in ("exp_avg_sq", "max_exp_avg_sq"):
                if sk in st:
                    t = st[sk]
                    if tuple(t.shape) != tuple(sh):
                        return payload, []
                    pol_sq = t[stay_pol_idx : stay_pol_idx + 1].clone()
                    val_sq = t[stay_val_idx : stay_val_idx + 1].clone()
                    st[sk] = torch.cat([t[:LV_SLOTS_V46], pol_sq, t[LV_SLOTS_V46:], val_sq], 0)
            new_state[pid] = st
        widened_info.append((name, tuple(sh), tuple(new_sh), stay_pol_idx, stay_val_idx))

    new_compat["group_shapes"] = new_group_shapes
    new_sd = dict(sd)
    new_sd["state"] = new_state
    new_payload = dict(payload)
    new_payload["compat"] = new_compat
    new_payload["state_dict"] = new_sd
    return new_payload, widened_info


def regroup_opt_payload_by_name(payload, expected_param_names, expected_group_shapes):
    """Remap an AdamW opt.pt payload across param-group splits (e.g. switching `--trunk-lr-scale`
    from `None`/`1.0` [2 groups] to `0.3` [4 groups]) whenever the flat `(param_name, shape)` set
    is an exact 1-to-1 bijection. Preserves every parameter's `exp_avg`, `exp_avg_sq`, `step`,
    and `compat.bn_stats_crc`. Returns `(new_payload, remapped_desc | None)`."""
    if not isinstance(payload, dict) or "compat" not in payload or "state_dict" not in payload:
        return payload, None
    compat = payload["compat"]
    sd = payload["state_dict"]
    if not isinstance(compat, dict) or not isinstance(sd, dict):
        return payload, None
    saved_names = compat.get("param_names")
    saved_shapes = compat.get("group_shapes")
    saved_groups = sd.get("param_groups")
    saved_state = sd.get("state")
    if not (
        isinstance(saved_names, list)
        and isinstance(saved_shapes, list)
        and isinstance(saved_groups, list)
        and isinstance(saved_state, dict)
        and isinstance(expected_param_names, list)
        and isinstance(expected_group_shapes, list)
        and len(saved_names) == len(saved_shapes) == len(saved_groups)
        and len(expected_param_names) == len(expected_group_shapes)
        and len(saved_groups) > 0
    ):
        return payload, None

    name_to_entry = {}
    for names, shapes, pg in zip(saved_names, saved_shapes, saved_groups):
        pids = pg.get("params", ())
        if len(names) != len(shapes) or len(names) != len(pids):
            return payload, None
        for nm, sh, pid in zip(names, shapes, pids):
            if nm in name_to_entry:
                return payload, None
            name_to_entry[nm] = (list(sh), pid)

    exp_total = sum(len(g) for g in expected_param_names)
    if exp_total != len(name_to_entry):
        return payload, None

    base_pg = {k: v for k, v in saved_groups[0].items() if k != "params"}
    new_param_groups = []
    new_state = {}
    seen = set()
    next_pid = 0
    for names, shapes in zip(expected_param_names, expected_group_shapes):
        if len(names) != len(shapes):
            return payload, None
        g_pids = []
        for nm, exp_sh in zip(names, shapes):
            if nm in seen or nm not in name_to_entry:
                return payload, None
            old_sh, old_pid = name_to_entry[nm]
            if old_sh != list(exp_sh):
                return payload, None
            seen.add(nm)
            if old_pid in saved_state:
                new_state[next_pid] = dict(saved_state[old_pid])
            g_pids.append(next_pid)
            next_pid += 1
        pg_new = dict(base_pg)
        pg_new["params"] = g_pids
        new_param_groups.append(pg_new)

    new_compat = dict(compat)
    new_compat["param_names"] = [list(g) for g in expected_param_names]
    new_compat["group_shapes"] = [[list(s) for s in g] for g in expected_group_shapes]
    new_sd = dict(sd)
    new_sd["param_groups"] = new_param_groups
    new_sd["state"] = new_state
    new_payload = dict(payload)
    new_payload["compat"] = new_compat
    new_payload["state_dict"] = new_sd
    return new_payload, f"remapped param groups {len(saved_groups)}->{len(new_param_groups)}"


def _try_load_opt_init(opt, opt_init_path, expected_compat, dev):
    """Attempt to warm-start AdamW from `opt_init_path`. Returns `(loaded: bool, message: str | None)`.
    Never raises on missing file, corrupted checkpoint, or any compat/shape mismatch."""
    if not opt_init_path:
        return False, None
    if not os.path.exists(opt_init_path):
        return False, f"[opt-init] mismatch/reset: file not found ({opt_init_path}); falling back to fresh AdamW"
    try:
        payload = torch.load(opt_init_path, map_location=dev, weights_only=False)
    except Exception as exc:
        return False, f"[opt-init] mismatch/reset: failed to load {opt_init_path} ({exc}); falling back to fresh AdamW"
    if not isinstance(payload, dict) or "compat" not in payload or "state_dict" not in payload:
        return False, f"[opt-init] mismatch/reset: missing compat/state_dict keys in {opt_init_path}; falling back to fresh AdamW"
    saved_compat = payload["compat"]
    if not isinstance(saved_compat, dict):
        return False, f"[opt-init] mismatch/reset: invalid compat header in {opt_init_path}; falling back to fresh AdamW"
    widened_water = []
    widened_mp = []
    widened_exile = []
    regroup_note = None
    if (
        saved_compat.get("no_decay_1d") == expected_compat.get("no_decay_1d")
        and saved_compat.get("param_names") != expected_compat.get("param_names")
    ):
        payload, regroup_note = regroup_opt_payload_by_name(
            payload,
            expected_compat.get("param_names"),
            expected_compat.get("group_shapes"),
        )
        saved_compat = payload["compat"]
    if saved_compat.get("param_names") == expected_compat.get("param_names") and saved_compat.get("group_shapes") != expected_compat.get("group_shapes"):
        payload, widened_water = widen_opt_payload_for_water(payload, expected_group_shapes=expected_compat.get("group_shapes"))
        saved_compat = payload["compat"]
        if saved_compat.get("group_shapes") != expected_compat.get("group_shapes"):
            payload, widened_mp = widen_opt_payload_for_mp(payload, expected_group_shapes=expected_compat.get("group_shapes"))
            saved_compat = payload["compat"]
        if saved_compat.get("group_shapes") != expected_compat.get("group_shapes"):
            payload, widened_exile = widen_opt_payload_for_exile(payload, expected_group_shapes=expected_compat.get("group_shapes"))
            saved_compat = payload["compat"]
    reasons = []
    lr_change_note = None
    for k, exp_v in expected_compat.items():
        got_v = saved_compat.get(k)
        if got_v != exp_v:
            if k == "lr":
                # AdamW first/second moments (exp_avg, exp_avg_sq) are LR-scale-invariant, and
                # orig_lrs is restored onto opt.param_groups immediately after load_state_dict;
                # allow smooth LR cooldown without discarding warm AdamW state.
                if got_v is not None and exp_v is not None:
                    lr_change_note = f"lr {float(got_v):.3e}->{float(exp_v):.3e}"
                continue
            if k in ("group_shapes", "param_names"):
                g_len = len(got_v) if isinstance(got_v, list) else None
                reasons.append(f"{k}(groups {g_len} vs {len(exp_v)})")
            else:
                reasons.append(f"{k}({got_v!r} vs {exp_v!r})")
    sd = payload["state_dict"]
    if not reasons:
        if not isinstance(sd, dict) or "param_groups" not in sd or "state" not in sd:
            reasons.append("malformed state_dict")
        elif len(sd["param_groups"]) != len(opt.param_groups):
            reasons.append(f"param_groups({len(sd['param_groups'])} vs {len(opt.param_groups)})")
        else:
            for gi, (sg, tg) in enumerate(zip(sd["param_groups"], opt.param_groups)):
                if len(sg.get("params", ())) != len(tg["params"]):
                    reasons.append(f"group[{gi}].len({len(sg.get('params', ()))} vs {len(tg['params'])})")
                    break
            if not reasons:
                id_to_param = {}
                for sg, tg in zip(sd["param_groups"], opt.param_groups):
                    for pid, p in zip(sg["params"], tg["params"]):
                        id_to_param[pid] = p
                for pid, st in sd["state"].items():
                    p = id_to_param.get(pid)
                    if p is None:
                        reasons.append(f"orphan state id {pid}")
                        break
                    for sk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if sk in st and tuple(st[sk].shape) != tuple(p.shape):
                            reasons.append(f"state[{pid}].{sk}({tuple(st[sk].shape)} vs {tuple(p.shape)})")
                            break
                    if reasons:
                        break
    if reasons:
        return False, f"[opt-init] mismatch/reset ({', '.join(reasons)}); falling back to fresh AdamW"
    orig_lrs = [g["lr"] for g in opt.param_groups]
    orig_wds = [g["weight_decay"] for g in opt.param_groups]
    orig_fused = [bool(g.get("fused", False)) for g in opt.param_groups]
    orig_foreach = [g.get("foreach", None) for g in opt.param_groups]
    try:
        opt.load_state_dict(sd)
    except Exception as exc:
        return False, f"[opt-init] mismatch/reset (load_state_dict failed: {exc}); falling back to fresh AdamW"
    # Restore configured lr/wd/betas/fused/foreach, align step tensor device with fused mode,
    # and strip stale OneCycleLR keys so the new gen's scheduler starts cleanly.
    for g, lr_, wd_, fused_, foreach_ in zip(opt.param_groups, orig_lrs, orig_wds, orig_fused, orig_foreach):
        g["lr"] = lr_
        g["weight_decay"] = wd_
        g["betas"] = (0.9, 0.999)
        if "fused" in g or fused_:
            g["fused"] = fused_
        if "foreach" in g or foreach_ is not None:
            g["foreach"] = foreach_
        for k in ("initial_lr", "max_lr", "min_lr", "base_momentum", "max_momentum"):
            g.pop(k, None)
        for p in g["params"]:
            st = opt.state.get(p)
            if st and "step" in st and torch.is_tensor(st["step"]):
                if fused_:
                    st["step"] = st["step"].to(device=p.device, dtype=torch.float32)
                elif not g.get("capturable", False):
                    st["step"] = st["step"].to(device="cpu", dtype=torch.float32)
    w_notes = []
    if regroup_note:
        w_notes.append(regroup_note)
    if lr_change_note:
        w_notes.append(lr_change_note)
    if widened_water:
        w_notes.append(f"auto-widened {len(widened_water)} tensor(s) for LV_WATER=25")
    if widened_mp:
        w_notes.append(f"auto-widened {len(widened_mp)} tensor(s) for MP scalars=22")
    if widened_exile:
        w_notes.append(f"auto-widened {len(widened_exile)} tensor(s) for LV_EXILE_SLOT={LV_EXILE_SLOT}")
    w_note = (", " + ", ".join(w_notes)) if w_notes else ""
    return True, f"[opt-init] loaded warm AdamW state from {opt_init_path} ({expected_compat['param_count']} params, {len(opt.param_groups)} groups{w_note})"


def _warm_cosine_mult(step, total_steps):
    """Smooth per-step LR multiplier for warm AdamW across gens:
    15% gentle cosine rise 0.50 -> 0.70, then 85% cosine decay 0.70 -> 0.30.
    Mean multiplier across a typical gen (~133 steps) is ~0.515 (mean_lr ~ 7.72e-5 at lr=1.5e-4)."""
    if total_steps <= 1:
        return 0.50
    if total_steps < 4:
        t = min(max(step, 0), total_steps - 1) / (total_steps - 1)
        return 0.35 + 0.30 * 0.5 * (1.0 + math.cos(math.pi * t))
    warmup = max(int(round(0.15 * total_steps)), 1)
    decay = max(total_steps - warmup, 1)
    if step < warmup:
        t = step / warmup
        return 0.50 + 0.20 * 0.5 * (1.0 - math.cos(math.pi * t))
    if decay <= 1:
        return 0.30
    t = min(max(step - warmup, 0) / (decay - 1), 1.0)
    return 0.30 + 0.40 * 0.5 * (1.0 + math.cos(math.pi * t))


def _build_scheduler(opt, groups, steps, opt_warm_loaded, opt_init_requested, warm_schedule):
    """Create LR scheduler matched to warm vs cold AdamW state.
    Returns `(sched, sched_name, mean_lr_main)`."""
    total_steps = max(steps, 1)
    base_lr = float(groups[0]["lr"]) if groups else 0.0
    if opt_warm_loaded:
        if warm_schedule == "cosine":
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: _warm_cosine_mult(s, total_steps))
            mean_mult = sum(_warm_cosine_mult(s, total_steps) for s in range(total_steps)) / total_steps
            return sched, "warm_cosine", base_lr * mean_mult
        if warm_schedule == "constant":
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 0.50)
            return sched, "warm_constant", base_lr * 0.50
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total_steps, pct_start=0.20)
        return sched, "warm_onecycle_0.20", base_lr * 0.504
    pct = 0.20 if opt_init_requested else 0.05
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total_steps, pct_start=pct)
    name = "cold_onecycle_0.20" if opt_init_requested else "onecycle_0.05"
    return sched, name, base_lr * (0.504 if opt_init_requested else 0.497)


def _global_grad_norm(param_list):
    """Compute global L2 gradient norm over `param_list` on device (no host sync)."""
    grads = [p.grad.detach() for p in param_list if p.grad is not None]
    if not grads:
        return None
    if hasattr(torch, "_foreach_norm"):
        norms = torch._foreach_norm(grads, 2.0)
    else:
        norms = [g.float().norm(2) for g in grads]
    return torch.linalg.vector_norm(torch.stack([n.float() for n in norms]), 2.0)


def _run_arb_roster_main(
    args, dev, amp_mode, use_amp, amp_ctx, scaler, mem, _sl,
    hex_planes, t1_rich_head, pos_tf, vhead_res, kid_move_gather, kid_adv,
    t2_stage_weights, use_ow_ramp, t2_stage_tau=None,
):
    """Full joint `T0 -> T1 -> T2` training/averaging/export pipeline for `--arb-roster`."""
    args.lview = True
    lview_v2 = True
    avg_last_t0 = os.path.join(args.average[-1], "t0.pt") if args.average else ""
    avg_last_n1 = os.path.join(args.average[-1], "net.pt") if args.average else ""
    avg_last_t2 = os.path.join(args.average[-1], "t2.pt") if args.average else ""
    t0_path = resolve_t0_path(args.t0, args.init, args.t1)
    if not t0_path and avg_last_t0 and os.path.exists(avg_last_t0):
        t0_path = avg_last_t0
    sd1 = torch.load(args.t1, map_location=dev, weights_only=False) if args.t1 else None
    sd2 = torch.load(args.init, map_location=dev, weights_only=False) if args.init else None
    probe_n1 = sd1 if sd1 is not None else (torch.load(avg_last_n1, map_location="cpu", weights_only=False) if avg_last_n1 and os.path.exists(avg_last_n1) else None)
    probe_t2 = sd2 if sd2 is not None else (torch.load(avg_last_t2, map_location="cpu", weights_only=False) if avg_last_t2 and os.path.exists(avg_last_t2) else None)
    t0_sd = torch.load(t0_path, map_location=dev, weights_only=False) if t0_path else None
    want_full46_arg = bool(getattr(args, "spells_full46", False))
    want_spells_arg = bool(getattr(args, "spells_enabled", False)) or want_full46_arg
    if t0_sd is not None:
        d_unit = int(t0_sd["in_proj.weight"].shape[1]) - 2
    elif want_full46_arg:
        d_unit = D_UNIT_SPELLS_FULL
    elif want_spells_arg:
        d_unit = D_UNIT_SPELLS
    else:
        d_unit = D_UNIT
    req_lv_slots = getattr(args, "lv_slots", None)
    if probe_t2 is None and probe_n1 is None and want_full46_arg:
        n_global_scalars, per_side_necro = resolve_arb_scalar_cfg(N_GLOBAL_SCALARS_S50, True)
        lv_slots = resolve_arb_lv_slots(n_global_scalars, req_lv_slots if req_lv_slots is not None else LV_SLOTS_SPELLS_K104)
        flags_dim = FLAGS_DIM_FULL
        dur_feat_dim = DUR_FEAT_DIM_FULL
    elif probe_t2 is None and probe_n1 is None and want_spells_arg:
        n_global_scalars, per_side_necro = resolve_arb_scalar_cfg(N_GLOBAL_SCALARS_S50, True)
        lv_slots = resolve_arb_lv_slots(n_global_scalars, req_lv_slots if req_lv_slots is not None else LV_SLOTS_SPELLS_K98)
        flags_dim = FLAGS_DIM_FULL if lv_slots >= LV_SLOTS_SPELLS_K104 else FLAGS_DIM_LEGACY
        dur_feat_dim = DUR_FEAT_DIM_FULL if lv_slots >= LV_SLOTS_SPELLS_K104 else DUR_FEAT_DIM
    elif probe_t2 is None and probe_n1 is None and getattr(args, "adv_necro_sel", False):
        n_global_scalars, per_side_necro = resolve_arb_scalar_cfg(N_GLOBAL_SCALARS_S36, True)
        lv_slots = resolve_arb_lv_slots(n_global_scalars, req_lv_slots if req_lv_slots is not None else LV_SLOTS_ARB_K73)
        flags_dim = FLAGS_DIM_LEGACY
        dur_feat_dim = DUR_FEAT_DIM
    else:
        flags_dim = infer_arb_flags_dim(t2_sd=probe_t2, n1_sd=probe_n1, d_unit=d_unit, hex_planes=hex_planes)
        n_global_scalars, per_side_necro = infer_arb_scalar_cfg(
            t2_sd=probe_t2, n1_sd=probe_n1, d_unit=d_unit, hex_planes=hex_planes, flags_dim=flags_dim
        )
        inferred_ls = infer_arb_lv_slots(t2_sd=probe_t2, n_global_scalars=n_global_scalars)
        if req_lv_slots is not None:
            lv_slots = resolve_arb_lv_slots(n_global_scalars, req_lv_slots)
            if lv_slots < inferred_ls:
                raise ValueError(f"--lv-slots {lv_slots} < checkpoint lv_slots {inferred_ls}")
        else:
            lv_slots = inferred_ls
        dur_feat_dim = infer_arb_dur_feat_dim(
            t2_sd=probe_t2, n1_sd=probe_n1, lv_slots=lv_slots, d_unit=d_unit
        )
        if want_spells_arg and not (
            n_global_scalars == N_GLOBAL_SCALARS_S50 and lv_slots >= LV_SLOTS_SPELLS_K98
        ):
            raise ValueError(
                f"--spells-enabled requires an s50/k98, s50/k104, or s50/k108 checkpoint (got n_global_scalars={n_global_scalars}, lv_slots={lv_slots}); "
                "run python/upgrade_to_spells.py first."
            )
        if getattr(args, "adv_necro_sel", False) and not (
            n_global_scalars in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50)
            and lv_slots in (LV_SLOTS_ARB_K73,) + SPELL_LV_SLOTS
        ):
            raise ValueError(
                f"--adv-necro-sel requires an s36/k73 or s50/k98|k104|k108 checkpoint (got n_global_scalars={n_global_scalars}, lv_slots={lv_slots}); "
                "run python/upgrade_necro_sel.py first."
            )
    spells_enabled = (n_global_scalars == N_GLOBAL_SCALARS_S50 and lv_slots >= LV_SLOTS_SPELLS_K98)
    explicit = getattr(args, "_explicit_cli_flags", frozenset())
    want_split_global_pre = bool(getattr(args, "t1_split_global", False))
    has_ckpt_split_world = bool(
        has_t1_split_world(args.t1)
        or has_t1_split_world(args.init)
        or (args.average and any(has_t1_split_world(d) for d in args.average))
    )
    if "t1_split_world" in explicit:
        t1_split_world = bool(args.t1_split_world)
    elif not spells_enabled or args.t1_trunk:
        t1_split_world = False
    elif want_split_global_pre or has_ckpt_split_world:
        t1_split_world = True
    elif probe_n1 is not None and any(
        k == "spell_film.weight" or k.startswith("spell_enc.") for k in probe_n1
    ):
        t1_split_world = False
    else:
        t1_split_world = bool(getattr(args, "t1_split_world", False))
    if t1_split_world:
        assert not (t1_split_world and args.t1_trunk), "--t1-split-world is incompatible with --t1-trunk"
        assert spells_enabled, "--t1-split-world requires spells_enabled (s50/k98, k104, or k108)"
    req_wch = getattr(args, "world_rspell_channels", None)
    if req_wch is not None:
        world_rspell_channels = int(req_wch)
    elif spells_enabled:
        world_rspell_channels = infer_world_rspell_channels(t2_sd=probe_t2, n1_sd=probe_n1)
        if world_rspell_channels == SPELL_CHANNELS:
            for cand_p in (args.init, args.t1, *(args.average or ())):
                if cand_p and world_rspell_channels_of(cand_p, default=SPELL_CHANNELS) == SPELL_WORLD_CHANNELS:
                    world_rspell_channels = SPELL_WORLD_CHANNELS
                    break
    else:
        world_rspell_channels = SPELL_CHANNELS
    if world_rspell_channels == SPELL_WORLD_CHANNELS:
        if not spells_enabled:
            raise ValueError("--world-rspell-channels 5 requires spells_enabled (s50)")
        if args.t1_trunk:
            raise ValueError("--world-rspell-channels 5 is incompatible with --t1-trunk")
        if not t1_split_world:
            raise ValueError(
                "--world-rspell-channels 5 requires --t1-split-world "
                "(monolithic tier1.onnx with 5-ch rspell is disallowed; mirrors Rust lattice_ort.rs)"
            )
    req_kp2 = getattr(args, "k_pack_v2", None)
    if req_kp2 is not None:
        k_pack_v2 = bool(req_kp2)
    else:
        has_ckpt_kp2 = bool(
            has_k_pack_v2(args.init)
            or has_k_pack_v2(args.t1)
            or (args.average and any(has_k_pack_v2(d) for d in args.average))
        )
        k_pack_v2 = bool(has_ckpt_kp2 or (lv_slots >= LV_SLOTS_SPELLS_K108))
    adv_necro_sel = (
        n_global_scalars in (N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50)
        and lv_slots in (LV_SLOTS_ARB_K73,) + SPELL_LV_SLOTS
    )
    print(
        f"arb_roster: enabled (D_UNIT={d_unit}, MAX_ROSTER_SLOTS={MAX_ROSTER_SLOTS}, "
        f"LV_SLOTS_ARB={lv_slots}, N_GLOBAL_SCALARS={n_global_scalars}, "
        f"per_side_necro={per_side_necro}, adv_necro_sel={adv_necro_sel}, "
        f"spells_enabled={spells_enabled}, dur_feat_dim={dur_feat_dim}, flags_dim={flags_dim}, "
        f"t1_split_world={t1_split_world}, world_rspell_channels={world_rspell_channels}, k_pack_v2={k_pack_v2})"
    )
    t0_net = RosterT0Net(d_unit=d_unit).to(dev)
    if t0_sd is not None:
        t0_net.load_state_dict(t0_sd, strict=True)
        print(f"tier 0 (RosterT0Net): loaded {t0_path}")
    else:
        print("tier 0 (RosterT0Net): fresh O(1) init (zero-init slot_pos & pos_bias)")
    net1 = build_t1_arb(
        args.t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf,
        d_unit=d_unit, n_global_scalars=n_global_scalars, per_side_necro=per_side_necro,
        dur_feat_dim=dur_feat_dim, t1_split_world=t1_split_world,
        world_rspell_channels=world_rspell_channels,
    ).to(dev)
    if sd1 is not None:
        load_lenient(net1, sd1, "tier 1 (arb)", allow_fresh_head=t1_rich_head)
    trunk = TrunkArb(net1, update_unused_head_bn=not args.t1_trunk).to(dev)
    c_trunk = net1.stem[0].out_channels
    ch, blocks, heads = parse_arch(args.arch)
    ckpt_t2_ref = args.init or avg_last_t2
    if "energy_arch" in explicit:
        energy_arch = args.energy_arch or energy_arch_of(ckpt_t2_ref)
    elif ckpt_t2_ref:
        energy_arch = energy_arch_of(ckpt_t2_ref)
    else:
        energy_arch = args.energy_arch or "orig"
    t2 = T2NetArb(
        c_trunk, ch, blocks, lview=True, heads=heads,
        energy_arch=energy_arch, vhead_res=vhead_res, kid_move_gather=kid_move_gather, kid_adv=kid_adv,
        d_unit=d_unit, n_global_scalars=n_global_scalars, per_side_necro=per_side_necro, lv_slots=lv_slots,
        dur_feat_dim=dur_feat_dim, flags_dim=flags_dim, world_rspell_channels=world_rspell_channels,
    ).to(dev)
    fresh_ehead = not bool(args.init) and not bool(args.average)
    if sd2 is not None:
        fresh_ehead = load_lenient(t2, sd2, "tier 2 (arb)", allow_fresh_ehead=True)

    # Generaling / Split-Global opt-in dispatch (100% no-op when all 3 flags are OFF)
    want_split_global = bool(getattr(args, "t1_split_global", False))
    want_distill_teacher = bool(getattr(args, "distill_teacher", ""))
    want_generaling = bool(getattr(args, "generaling", False))
    if want_split_global or want_distill_teacher or want_generaling:
        import minions_generaling_nets as GN

        if want_distill_teacher and not want_split_global:
            sys.exit("--distill-teacher requires --t1-split-global")
        if want_split_global and not (spells_enabled and t1_split_world):
            sys.exit("--t1-split-global requires spells_enabled=True and t1_split_world=True")
        gen_path = getattr(args, "gen_init", "")
        if not gen_path:
            for cand_pt in (args.init, args.t1):
                if cand_pt:
                    gp = os.path.join(os.path.dirname(cand_pt), "gen.pt")
                    if os.path.exists(gp):
                        gen_path = gp
                        break
        gen_bundle = GN.GeneralingBundle(
            ch_t2=int(t2.ch),
            trunk_ch=int(net1.ch),
            spell_enc_init=t2.spell_enc if spells_enabled else None,
        ).to(dev)
        if gen_path and os.path.exists(gen_path):
            gen_sd = torch.load(gen_path, map_location=dev, weights_only=False)
            gen_bundle.load_state_dict(gen_sd, strict=True)
            print(f"generaling bundle: loaded {gen_path}")
        else:
            print("generaling bundle: fresh LayerNorm/RMSNorm init (zero-init PostCacheFiLM)")

        if want_distill_teacher:
            if not args.data:
                sys.exit("--distill-teacher requires --data <gen_dirs...>")
            distill_tls = 0.1 if getattr(args, "trunk_lr_scale", None) is None else float(args.trunk_lr_scale)
            res_p0 = GN.run_split_global_distill(
                t0_net,
                trunk,
                t2,
                gen_bundle,
                args.distill_teacher,
                args.data,
                args.out,
                dev,
                args,
                amp_ctx,
                scaler,
                fixed_holdout_dir=args.fixed_holdout_dir,
                trunk_lr_scale=distill_tls,
                t1_node=bool(args.t1_node),
            )
            print("final split_global_distill", json.dumps({"steps": res_p0["steps"], "bn_stats_crc": res_p0["bn_stats_crc"]}))
            return
        if want_split_global:
            if args.export_only:
                meta_eo = {
                    "arb_roster": True,
                    "t0": t0_path or None,
                    "t1": args.t1,
                    "init": args.init,
                    "export_only": True,
                    "t1_arch": args.t1_arch,
                    "arch": args.arch,
                    "t1_node": bool(args.t1_node),
                    "t1_split_world": True,
                    "t1_split_global": True,
                    "generaling_enabled": True,
                    "b_max": GN.B_MAX,
                    "film_dim": 2 * int(t2.ch),
                    "ctx_dim": GN.GEN_CTX_DIM,
                    "in_graph_post_film": True,
                    "lv_slots": int(lv_slots),
                    "n_global_scalars": int(n_global_scalars),
                    "d_unit": int(d_unit),
                    "dur_feat_dim": int(dur_feat_dim),
                    "flags_dim": int(flags_dim),
                    "spells_enabled": True,
                    "adv_necro_sel": True,
                    "world_rspell_channels": int(world_rspell_channels),
                    "k_pack_v2": bool(k_pack_v2),
                    "bn_stats_crc": _bn_stats_crc(net1, t2, t0_net, gen_bundle),
                }
                GN.export_split_global_checkpoint(
                    t0_net, trunk, t2, gen_bundle, args.out,
                    pos_value=not args.t1_node, meta_out=meta_eo,
                    value_prior_tau=args.value_prior_tau, fp16_io=True,
                    k_pack_v2=k_pack_v2,
                )
                print(f"split_global export-only complete -> {args.out}")
                return
            if not args.data and not args.average:
                sys.exit("--t1-split-global requires --data <gen_dirs...> (or --export-only / --average)")
            GN.run_split_global_rl_train(
                t0_net,
                trunk,
                t2,
                gen_bundle,
                args.data or [],
                args.out,
                dev,
                args,
                amp_ctx,
                scaler,
                amp_mode=amp_mode,
                use_amp=use_amp,
                t2_stage_weights=t2_stage_weights,
                t2_stage_tau=t2_stage_tau,
                use_ow_ramp=use_ow_ramp,
                train_generaling=want_generaling,
                t0_path=t0_path,
                hex_planes=hex_planes,
                t1_rich_head=t1_rich_head,
                pos_tf=pos_tf,
                vhead_res=vhead_res,
                kid_move_gather=kid_move_gather,
                kid_adv=kid_adv,
                energy_arch=energy_arch,
                fresh_ehead=fresh_ehead,
                _sl=_sl,
            )
            return
        if want_generaling:
            if not args.data:
                sys.exit("--generaling requires --data <gen_dirs...>")
            res_g = GN.run_generaling_train(
                gen_bundle,
                args.data,
                args.out,
                dev=dev,
                epochs=float(args.epochs),
                batch=int(args.batch),
                lr=float(args.lr),
                wd=float(args.wd),
                holdout_every=int(args.holdout_every),
                energy_var_l2=float(args.gen_e_var_l2),
                wf_min_visits=int(args.energy_wf_min_visits) if int(args.energy_wf_min_visits) > 0 else 4,
                t1_min_visits=int(args.t1_min_visits) if int(args.t1_min_visits) > 0 else 16,
                seed=int(args.seed),
                export_onnx=True,
                fp16_io=True,
            )
            print("final generaling", json.dumps(res_g))
            return

    v1net = RootValueArb(trunk, t2, args.t1_node) if not args.t1_trunk else net1
    pvnet = RootValueArb(trunk, t2, False) if args.t1_node and not args.t1_trunk else None
    use_root_v1 = isinstance(v1net, RootValueArb)

    opt_save_info = None
    opt_warm_loaded = False
    opt_sched_name = ""
    t1_cal_source = [None]

    def save(meta):
        torch.save(t0_net.state_dict(), os.path.join(args.out, "t0.pt"))
        torch.save(net1.state_dict(), os.path.join(args.out, "net.pt"))
        torch.save(t2.state_dict(), os.path.join(args.out, "t2.pt"))
        if opt_save_info is not None:
            opt_, compat_ = opt_save_info
            compat_out = dict(compat_)
            compat_out["bn_stats_crc"] = _bn_stats_crc(net1, t2, t0_net)
            torch.save({"compat": compat_out, "state_dict": opt_.state_dict()}, os.path.join(args.out, "opt.pt"))
        t1_cal_inputs = None
        if args.t1_int8:
            if t1_cal_source[0] is not None:
                t1_cal_inputs = sample_t1_cal_inputs_from_set(
                    t0_net, t1_cal_source[0], n_samples=T1_INT8_CAL_SAMPLES, seed=args.seed or 20261208,
                    n_scalars=n_global_scalars,
                )
            elif args.data:
                t1_cal_inputs = load_t1_cal_inputs(
                    t0_net, args.data, n_samples=T1_INT8_CAL_SAMPLES, seed=args.seed or 20261208, dev=dev,
                    n_scalars=n_global_scalars,
                )
            else:
                sys.exit("--t1-int8 requires --data <gen_dir> with T1 records for calibration")
        export_onnx_arb(
            t0_net, trunk, t2, args.out, dev,
            value_prior_tau=args.value_prior_tau,
            t1_node=args.t1_node,
            t1_trunk=args.t1_trunk,
            t1_int8=args.t1_int8,
            t1_cal_inputs=t1_cal_inputs,
            t1_split_world=t1_split_world,
            k_pack_v2=k_pack_v2,
        )
        extra_meta = {
            "arb_roster": True,
            "t0": t0_path or None,
            "t0_ctx_dim": T0_CTX_DIM,
            "t0_slot_dim": T0_SLOT_DIM,
            "lv_slots": int(lv_slots),
            "n_global_scalars": int(n_global_scalars),
            "per_side_necro": bool(per_side_necro),
            "d_unit": int(d_unit),
            "d_unit_pad": int(d_unit_pad_for(d_unit)),
            "max_roster_slots": MAX_ROSTER_SLOTS,
            "max_kids": ARB_MAX_KIDS,
            "lview_v2": True,
            "t1_split_world": bool(t1_split_world),
            "energy_target": args.energy_target,
            "energy_tau": args.energy_tau,
            "energy_arch": energy_arch,
            "energy_detach": args.energy_detach,
        }
        if adv_necro_sel:
            extra_meta["adv_necro_sel"] = True
        if spells_enabled:
            extra_meta["spells_enabled"] = True
            extra_meta["num_spells"] = NUM_SPELLS
            extra_meta["dur_feat_dim"] = int(dur_feat_dim)
            extra_meta["world_rspell_channels"] = int(world_rspell_channels)
        if k_pack_v2:
            extra_meta["k_pack_v2"] = True
        if flags_dim != FLAGS_DIM_LEGACY or spells_enabled:
            extra_meta["flags_dim"] = int(flags_dim)
        if args.t1_trunk:
            extra_meta["t1_trunk"] = True
        if args.t1_node:
            extra_meta["t1_node"] = True
        if args.t1_int8:
            extra_meta["t1_int8"] = True
        if _sl.GPOOL:
            extra_meta["gpool"] = True
        if _sl.GPOOL_SE:
            extra_meta["gpool_se"] = True
        if hex_planes:
            extra_meta["hex_planes"] = True
        if t1_rich_head:
            extra_meta["t1_rich_head"] = True
        if pos_tf > 0:
            extra_meta["pos_tf"] = pos_tf
        if vhead_res:
            extra_meta["vhead_res"] = True
        if kid_move_gather:
            extra_meta["kid_move_gather"] = True
        if kid_adv:
            extra_meta["kid_adv"] = True
        if args.energy_max_gens > 0:
            extra_meta["energy_max_gens"] = args.energy_max_gens
        if args.energy_strat_top > 0:
            extra_meta["energy_strat_top"] = args.energy_strat_top
        if args.energy_pair_rel:
            extra_meta["energy_pair_rel"] = True
        if args.energy_within_fate_weight > 0.0:
            extra_meta["energy_within_fate_weight"] = args.energy_within_fate_weight
            extra_meta["energy_within_fate_dq"] = args.energy_within_fate_dq
            if args.energy_wf_min_visits > 0:
                extra_meta["energy_wf_min_visits"] = args.energy_wf_min_visits
        if args.energy_v0_distill_weight > 0.0:
            extra_meta["energy_v0_distill_weight"] = args.energy_v0_distill_weight
            extra_meta["energy_v0_tau"] = args.energy_v0_tau
        if args.energy_l2 > 0.0:
            extra_meta["energy_l2"] = args.energy_l2
        if args.energy_var_l2 > 0.0:
            extra_meta["energy_var_l2"] = args.energy_var_l2
        if args.t1_int_min_visits > 0:
            extra_meta["t1_int_min_visits"] = args.t1_int_min_visits
        if args.t2_per_record_norm:
            extra_meta["t2_per_record_norm"] = True
        if t2_stage_weights is not None:
            extra_meta["t2_stage_weights"] = list(t2_stage_weights[:3])
        if args.hash_holdout:
            extra_meta["hash_holdout"] = True
        if args.holdout_energy_max > 0:
            extra_meta["holdout_energy_max"] = args.holdout_energy_max
        if args.skip_holdout_before:
            extra_meta["skip_holdout_before"] = True
        if args.bn_momentum is not None:
            extra_meta["bn_momentum"] = args.bn_momentum
        if args.fixed_holdout_dir is not None:
            extra_meta["fixed_holdout_dir"] = args.fixed_holdout_dir
        if args.t1_visit_n0 > 0.0:
            extra_meta["t1_visit_n0"] = args.t1_visit_n0
        if args.node_visit_n0 > 0.0:
            extra_meta["node_visit_n0"] = args.node_visit_n0
        if args.swa_start > 0.0:
            extra_meta["swa_start"] = args.swa_start
        if args.ema_decay > 0.0:
            extra_meta["ema_decay"] = args.ema_decay
        if args.grad_clip > 0.0:
            extra_meta["grad_clip"] = args.grad_clip
        if args.adam_no_decay_1d:
            extra_meta["adam_no_decay_1d"] = True
        if args.opt_init:
            extra_meta["opt_init"] = args.opt_init
            extra_meta["opt_warm_loaded"] = opt_warm_loaded
        if opt_sched_name:
            extra_meta["opt_schedule"] = opt_sched_name
        if args.outcome_discount:
            extra_meta["outcome_discount"] = True
        if use_ow_ramp:
            extra_meta["outcome_weight_min"] = args.outcome_weight_min
            extra_meta["outcome_weight_max"] = args.outcome_weight_max
        if use_amp:
            extra_meta["amp"] = amp_mode
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(
                meta | {"t1_arch": args.t1_arch, "arch": args.arch, "t1_from_t2": args.t1_from_t2, "lview": True, "norm": _sl.NORM} | extra_meta,
                f,
                indent=1,
            )

    if args.export_only:
        save({"t1": args.t1, "init": args.init, "export_only": True})
        print(f"exported arb24 to {args.out}")
        return

    t0 = time.time()
    bank = RosterBank(d_unit=d_unit)
    recs, kids, t2_rids = load_t2_arb(
        args.data, bank, sub=args.t2_sub, min_turns=args.t2h_min_turns, drop_t2h_kids=args.t2h_drop_kids,
        n_scalars=n_global_scalars,
    )
    harvested = torch.from_numpy(LOAD_T2_HARVESTED.copy()) if len(LOAD_T2_HARVESTED) == len(recs) else torch.zeros(len(recs), dtype=torch.bool)
    is_t2_sub = LOAD_T2_IS_T2.copy() if len(LOAD_T2_IS_T2) == len(recs) else np.zeros(len(recs), dtype=bool)
    nk_ = recs["kids"].astype(np.int64)
    if len(recs):
        nz = kids["n"] > 0
        cs = np.empty(len(nz) + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(nz, out=cs[1:])
        end = np.cumsum(nk_)
        has_prior = (cs[end] - cs[end - nk_]) > 0
    else:
        has_prior = np.zeros(0, bool)
    prior_share = float(has_prior.mean()) if len(recs) else 0.0
    print(f"tier-2 (arb) records with prior targets: {has_prior.sum()} of {len(recs)} ({prior_share:.1%})")
    if prior_share < args.min_prior_share and not args.energy_only and not args.average:
        sys.exit(f"only {prior_share:.2%} of tier-2 records have prior targets (< --min-prior-share {args.min_prior_share})")

    r1, t1_rids, nf1 = load_t1_arb(
        args.data, bank, n_scalars=n_global_scalars, int_min_visits=args.t1_int_min_visits,
        world_rspell_channels=world_rspell_channels if spells_enabled else None,
    )
    if len(r1):
        keep1 = np.isin(r1["stage"], (0, 3))
        r1 = r1[keep1]
        t1_rids = t1_rids[keep1]
    e_dirs, e_elig = select_energy_dirs(args.data, args.energy_max_gens)
    es, e_group_dirs, e_keep_g = ArbESet.from_dirs(
        e_dirs, bank, dev, min_visits=args.energy_min_group_visits, n_scalars=n_global_scalars,
        world_rspell_channels=world_rspell_channels if spells_enabled else None,
    )
    bank.to_device(dev)
    roster_crcs = bank.crc_numpy()
    print(f"RosterBank: {len(bank)} unique oriented rosters (int32 IDs)")

    ds = ArbT2Set(recs, kids, t2_rids, bank, dev, args.all_visit_targets, lv_slots=lv_slots, is_t2=is_t2_sub, sub=args.t2_sub)
    ds.min_support = args.min_cell_support
    ds.per_record_norm = args.t2_per_record_norm
    ds.stage_weights = t2_stage_weights
    ds.stage_tau = t2_stage_tau
    if t2_stage_tau is not None:
        print(f"t2 policy re-tau enabled (sub=='t2' & sink==1): stage_tau={list(t2_stage_tau)} (eligible_t2_recs={int((is_t2_sub & (recs['sink'] == 1)).sum())}/{len(recs)})")
    xs1 = ArbT1Set(r1, t1_rids, bank, dev)
    t1_cal_source[0] = xs1
    ys1 = torch.from_numpy(r1["target"].astype(np.float32)).to(dev)
    stage1 = xs1.stage
    out1_np, has_out1_np = outcome_value_discounted(r1) if args.outcome_discount else _sl.outcome_value(r1)
    has_out1 = torch.from_numpy(has_out1_np).to(dev)
    out1 = torch.from_numpy(out1_np).to(dev)
    vis1 = torch.from_numpy(r1["visits"].astype(np.float32)).to(dev)
    turn1 = torch.from_numpy(r1["turn"].astype(np.float32)).to(dev)
    ow_active = (args.outcome_weight_min > 0.0 or args.outcome_weight_max > 0.0) if use_ow_ramp else (args.outcome_weight > 0.0)
    is_fast_out = (vis1 == 0) & has_out1
    has_fast_vis = bool((vis1 == 0).any().item()) if len(vis1) else False
    n_fast_out = int(is_fast_out.sum().item()) if has_fast_vis else 0

    all_idx = torch.arange(ds.n, device=dev)
    if args.hash_holdout:
        ho_mask = torch.from_numpy(
            arb_board_state_holdout_mask(t2_rids, recs["rboard"], recs["rterr"], recs["rreinf"], recs["rscal"], args.holdout_every, roster_crcs)
        ).to(dev)
    else:
        ho_mask = (all_idx % args.holdout_every) == 0
    ho, tr = all_idx[ho_mask], all_idx[~ho_mask]
    hv = harvested.to(dev)
    tr_h, tr_o = tr[hv[tr]], tr[~hv[tr]]

    def t2_batch():
        if args.t2h_share > 0 and len(tr_h) and len(tr_o):
            nh = int(round(args.batch * args.t2h_share))
            return torch.cat([tr_h[torch.randint(len(tr_h), (nh,), device=dev)], tr_o[torch.randint(len(tr_o), (args.batch - nh,), device=dev)]])
        return tr[torch.randint(len(tr), (args.batch,), device=dev)]

    i1 = torch.arange(len(r1), device=dev)
    if args.hash_holdout:
        ho1_mask = torch.from_numpy(
            arb_board_state_holdout_mask(t1_rids, r1["rboard"], r1["rterr"], r1["rreinf"], r1["rscal"], args.holdout_every, roster_crcs)
        ).to(dev)
    else:
        ho1_mask = (i1 % args.holdout_every) == 0
    ho1, tr1 = i1[ho1_mask], i1[~ho1_mask]
    if has_fast_vis:
        min_v = max(args.t1_min_visits, 1)
        tr1 = tr1[(vis1[tr1] >= min_v) | (is_fast_out[tr1] if ow_active else False)]
    elif args.t1_min_visits:
        tr1 = tr1[vis1[tr1] >= args.t1_min_visits]
    ho1_search = ho1[vis1[ho1] > 0] if has_fast_vis else ho1

    eg_cpu = torch.arange(es.n, dtype=torch.int64)
    if args.hash_holdout and es.n > 0:
        er_ids, er_b, er_t, er_r, er_s = es.root_board_state_cpu()
        hoe_mask_cpu = torch.from_numpy(arb_board_state_holdout_mask(er_ids, er_b, er_t, er_r, er_s, args.holdout_every, roster_crcs))
        hoe_cpu, tre_cpu = eg_cpu[hoe_mask_cpu], eg_cpu[~hoe_mask_cpu]
    else:
        hoe_cpu, tre_cpu = eg_cpu[eg_cpu % args.holdout_every == 0], eg_cpu[eg_cpu % args.holdout_every != 0]

    def _val_metrics_sum(logit, y):
        logit, y = logit.float(), y.float()
        bce = F.binary_cross_entropy_with_logits(logit, y, reduction="sum")
        yc = y.clamp(1e-6, 1 - 1e-6)
        ent = -(yc * yc.log() + (1 - yc) * (1 - yc).log()).sum()
        mse = (torch.sigmoid(logit) - y).pow(2).sum()
        return bce.item(), (bce - ent).item(), mse.item()

    def holdout(
        ds=ds, ho=ho,
        xs1=xs1, ys1=ys1, vis1=vis1, out1=out1, has_out1=has_out1, stage1=stage1,
        has_fast_vis=has_fast_vis, n_fast_out=n_fast_out, ho1=ho1, ho1_search=ho1_search,
        es=es, hoe_cpu=hoe_cpu,
    ):
        mods_ = list(t0_net.modules()) + list(trunk.modules()) + list(t2.modules())
        modes = [m.training for m in mods_]
        t0_net.eval()
        trunk.eval()
        t2.eval()
        ex = {}
        try:
            with torch.no_grad(), _fp32():
                prior_sum = h_sum = 0.0
                n_rec = 0
                val_bce = val_exc = val_mse = 0.0
                node_bce = node_exc = node_mse = 0.0
                n_val = n_node = 0
                pn_t2_recs = 0
                pn_prior_sum = pn_h_sum = 0.0
                pn_prior_cells = 0
                pn_val_exc = pn_val_mse = 0.0
                pn_node_exc = pn_node_mse = 0.0
                pn_n_val = pn_n_node = 0
                sp_stage_stats = {
                    4: [0, 0.0, 0.0, 0, 0.0, 0.0, 0],  # recs, prior_sum, h_sum, prior_cells, val_exc, val_mse, n_val
                    5: [0, 0.0, 0.0, 0, 0.0, 0.0, 0],
                    6: [0, 0.0, 0.0, 0, 0.0, 0.0, 0],
                    7: [0, 0.0, 0.0, 0, 0.0, 0.0, 0],
                    8: [0, 0.0, 0.0, 0, 0.0, 0.0, 0],
                    9: [0, 0.0, 0.0, 0, 0.0, 0.0, 0],
                }
                if ds is not None and len(ho):
                    has_sp_ds = bool(getattr(ds, "has_spells", False))
                    for i in range(0, len(ho), 2048):
                        b = ho[i : i + 2048]
                        nb = len(b)
                        with amp_ctx():
                            t0_ctx, t0_slot, rtbl, rnecro = ds.bank.eval_t0(t0_net, ds.rids[b])
                            rb = ds.rboard[b].to(torch.int32)
                            rt = ds.rterr[b].to(torch.int32)
                            rr = ds.rreinf[b].float()
                            rs = ds.rscal[b]
                            rsp_b = ds.rspell[b] if has_sp_ds else None
                            rdr_b = ds.rdur[b] if has_sp_ds else None
                            nsp_b = ds.nspell[b] if has_sp_ds else None
                            ndr_b = ds.ndur[b] if has_sp_ds else None
                            h, base_p, _ = trunk.forward_trunk_with_base(
                                rb, rt, rs, rr, rtbl, t0_ctx, rnecro=rnecro, rspell=rsp_b, rdur=rdr_b
                            )
                            logit, vlog, v, _ = t2(
                                h, rb, rt, rtbl, t0_ctx, t0_slot,
                                ds.nfinal[b].to(torch.int32), ds.nflags[b].to(torch.int32),
                                ds.nreinf[b].float(), ds.nscal[b], rnecro=rnecro,
                                base_p=base_p, need_ehead=False, rdur=rdr_b, ndur=ndr_b, nspell=nsp_b,
                            )
                        rec_of, kid = ds.batch(b)
                        flat = ds.kflat[kid].long()
                        lg = logit[rec_of, flat].float()
                        vl = vlog[rec_of, flat].float()
                        if getattr(ds, "has_kdst", False):
                            lg, vl = t2.add_explicit_move_gather(
                                t2.last_y, rec_of, ds.ksrc[kid], ds.kslot[kid], ds.kdst[kid], lg, vl
                            )
                        v = v.float()
                        # Single-variable joint stages (4, 5, 6, 7, 9) collapse kcell -> 0; per-cell stages (incl. PostMoves=8) keep kcell
                        group_cell = torch.where(is_joint_stage_tensor(ds.stage_t[b][rec_of]), 0, ds.kcell[kid].long())
                        group = rec_of * CELLS + group_cell
                        ng = nb * CELLS
                        lp = group_log_softmax(lg, group, ng)
                        kn = ds.kn[kid]
                        tot = torch.zeros(ng, device=lg.device).index_add_(0, group, kn)
                        tgt = kn / tot[group].clamp(min=1e-9)
                        supp = torch.zeros(ng, device=lg.device).index_add_(0, group, (kn > 0).float())
                        cell_ok = (tot > 0) & (supp >= getattr(ds, "min_support", 1))
                        tgt = tgt * cell_ok[group]
                        n_cells = cell_ok.sum().clamp(min=1)
                        prior_sum += (-(tgt * lp).sum() / n_cells).item() * nb
                        h_sum += (-(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n_cells).item() * nb
                        n_rec += nb
                        km, qm = ds.kqok[kid], ds.qok[b]
                        kq = ds.kq[kid]
                        nk = int(km.sum().item())
                        nq = int(qm.sum().item())
                        if nk > 0:
                            vb, ve, vm = _val_metrics_sum(vl[km], kq[km])
                            val_bce += vb
                            val_exc += ve
                            val_mse += vm
                            n_val += nk
                        if nq > 0:
                            nb_, ne_, nm_ = _val_metrics_sum(v[qm], ds.q[b][qm])
                            node_bce += nb_
                            node_exc += ne_
                            node_mse += nm_
                            n_node += nq
                        is_pn = ds.stage_t[b] == 3
                        if bool(is_pn.any()):
                            pn_t2_recs += int(is_pn.sum().item())
                            cell_ok_pn = cell_ok & is_pn.unsqueeze(1).expand(nb, CELLS).reshape(-1)
                            n_pn_c = int(cell_ok_pn.sum().item())
                            if n_pn_c > 0:
                                tgt_pn = tgt * cell_ok_pn[group]
                                pn_prior_sum += (-(tgt_pn * lp).sum()).item()
                                pn_h_sum += (-(tgt_pn * torch.log(tgt_pn.clamp(min=1e-9))).sum()).item()
                                pn_prior_cells += n_pn_c
                            km_pn = km & is_pn[rec_of]
                            n_km_pn = int(km_pn.sum().item())
                            if n_km_pn > 0:
                                _, pve, pvm = _val_metrics_sum(vl[km_pn], kq[km_pn])
                                pn_val_exc += pve
                                pn_val_mse += pvm
                                pn_n_val += n_km_pn
                            qm_pn = qm & is_pn
                            n_qm_pn = int(qm_pn.sum().item())
                            if n_qm_pn > 0:
                                _, pne, pnm = _val_metrics_sum(v[qm_pn], ds.q[b][qm_pn])
                                pn_node_exc += pne
                                pn_node_mse += pnm
                                pn_n_node += n_qm_pn
                        for st_code in (4, 5, 6, 7, 8, 9):
                            is_st = ds.stage_t[b] == st_code
                            if bool(is_st.any()):
                                st_acc = sp_stage_stats[st_code]
                                st_acc[0] += int(is_st.sum().item())
                                cell_ok_st = cell_ok & is_st.unsqueeze(1).expand(nb, CELLS).reshape(-1)
                                n_st_c = int(cell_ok_st.sum().item())
                                if n_st_c > 0:
                                    tgt_st = tgt * cell_ok_st[group]
                                    st_acc[1] += (-(tgt_st * lp).sum()).item()
                                    st_acc[2] += (-(tgt_st * torch.log(tgt_st.clamp(min=1e-9))).sum()).item()
                                    st_acc[3] += n_st_c
                                km_st = km & is_st[rec_of]
                                n_km_st = int(km_st.sum().item())
                                if n_km_st > 0:
                                    _, sve, svm = _val_metrics_sum(vl[km_st], kq[km_st])
                                    st_acc[4] += sve
                                    st_acc[5] += svm
                                    st_acc[6] += n_km_st

                t1_bce = t1_exc = t1_mse = pv_bce = 0.0
                omse_sum = 0.0
                omse_cnt = 0
                pn_t1_exc = pn_t1_mse = 0.0
                pn_t1_n = 0
                pn_t1_omse_sum = 0.0
                pn_t1_omse_cnt = 0
                if xs1 is not None and len(ho1):
                    for i in range(0, len(ho1), 4096):
                        b = ho1[i : i + 4096]
                        yb = ys1[b]
                        with amp_ctx():
                            rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, b)
                            rsp1, rdr1 = xs1.batch_spell_inputs(b)
                            if use_root_v1:
                                h1, b28, rstat = trunk.forward_trunk_with_base(
                                    rb, rt, rs, rr, rtbl, rt0_ctx, rnecro=rnecro, rspell=rsp1, rdur=rdr1
                                )
                                v_node, v_pos = t2.forward_root_from_base(
                                    h1, b28, rstat, rs, rr, rt0_ctx, rspell=rsp1, rdur=rdr1
                                )
                                v1_l = v_pos if not v1net.node else v_node
                                pv_l = v_pos if pvnet is not None else None
                            else:
                                _, v1_l = trunk(
                                    rb, rt, rs, rr, rtbl, rt0_ctx, rnecro=rnecro, rspell=rsp1, rdur=rdr1
                                )
                                pv_l = None
                        v1_l = v1_l.float()
                        sm = (vis1[b] > 0) if has_fast_vis else torch.ones(len(b), dtype=torch.bool, device=dev)
                        if bool(sm.any()):
                            tb, te, tm_ = _val_metrics_sum(v1_l[sm], yb[sm])
                            t1_bce += tb
                            t1_exc += te
                            t1_mse += tm_
                            if pv_l is not None:
                                pv_bce += F.binary_cross_entropy_with_logits(pv_l[sm].float(), yb[sm].float(), reduction="sum").item()
                        om = has_out1[b]
                        if bool(om.any()):
                            omse_sum += (torch.sigmoid(v1_l[om]) - out1[b][om].float()).pow(2).sum().item()
                            omse_cnt += int(om.sum().item())
                        if stage1 is not None:
                            is_pn1 = stage1[b] == 3
                            if bool(is_pn1.any()):
                                sm_pn = sm & is_pn1
                                if bool(sm_pn.any()):
                                    _, pte, ptm = _val_metrics_sum(v1_l[sm_pn], yb[sm_pn])
                                    pn_t1_exc += pte
                                    pn_t1_mse += ptm
                                    pn_t1_n += int(sm_pn.sum().item())
                                om_pn = om & is_pn1
                                if bool(om_pn.any()):
                                    pn_t1_omse_sum += (torch.sigmoid(v1_l[om_pn]) - out1[b][om_pn].float()).pow(2).sum().item()
                                    pn_t1_omse_cnt += int(om_pn.sum().item())
                n_ho1 = len(ho1_search)
                y_ho = ys1[ho1_search].clamp(1e-6, 1 - 1e-6) if n_ho1 else torch.empty(0, device=dev)
                h1_ent = -(y_ho * y_ho.log() + (1 - y_ho) * (1 - y_ho).log()).mean().item() if n_ho1 else 0.0
                if omse_cnt > 0:
                    ex["t1_outcome_mse"] = omse_sum / omse_cnt
                if pn_t2_recs > 0:
                    ex["pick_necro_t2_n"] = pn_t2_recs
                    if pn_prior_cells > 0:
                        ex["pick_necro_prior"] = pn_prior_sum / pn_prior_cells
                        ex["pick_necro_prior_excess"] = (pn_prior_sum - pn_h_sum) / pn_prior_cells
                    if pn_n_val > 0:
                        ex["pick_necro_value_excess"] = pn_val_exc / pn_n_val
                        ex["pick_necro_value_mse"] = pn_val_mse / pn_n_val
                    if pn_n_node > 0:
                        ex["pick_necro_node_excess"] = pn_node_exc / pn_n_node
                        ex["pick_necro_node_mse"] = pn_node_mse / pn_n_node
                for st_code, st_pfx in ((4, "end_dur"), (5, "card_settle"), (6, "pcb"), (7, "cs"), (8, "post_moves"), (9, "post_portal")):
                    st_acc = sp_stage_stats[st_code]
                    if st_acc[0] > 0:
                        ex[f"{st_pfx}_t2_n"] = st_acc[0]
                        if st_acc[3] > 0:
                            ex[f"{st_pfx}_prior"] = st_acc[1] / st_acc[3]
                            ex[f"{st_pfx}_prior_excess"] = (st_acc[1] - st_acc[2]) / st_acc[3]
                        if st_acc[6] > 0:
                            ex[f"{st_pfx}_value_excess"] = st_acc[4] / st_acc[6]
                            ex[f"{st_pfx}_value_mse"] = st_acc[5] / st_acc[6]
                if pn_t1_n > 0 or pn_t1_omse_cnt > 0:
                    ex["pick_necro_t1_n"] = pn_t1_n
                    if pn_t1_n > 0:
                        ex["pick_necro_t1_excess"] = pn_t1_exc / pn_t1_n
                        ex["pick_necro_t1_mse"] = pn_t1_mse / pn_t1_n
                    if pn_t1_omse_cnt > 0:
                        ex["pick_necro_t1_outcome_mse"] = pn_t1_omse_sum / pn_t1_omse_cnt

                if es is not None and hoe_cpu is not None and len(hoe_cpu):
                    hoe_eval = hoe_cpu
                    if args.holdout_energy_max > 0 and len(hoe_cpu) > args.holdout_energy_max:
                        sel = torch.linspace(0, len(hoe_cpu) - 1, steps=args.holdout_energy_max).round().long()
                        hoe_eval = hoe_cpu[sel]
                    ho_chunk_kids = max(args.energy_chunk_kids, 8192) if args.energy_chunk_kids else 0
                    ce_sum = hf_sum = 0.0
                    sh_np = np.zeros(7, dtype=np.float64)
                    for i in range(0, len(hoe_eval), 128):
                        gb_cpu = hoe_eval[i : i + 128]
                        _, rboard_r, rterr_r, rreinf_r, rscal_r = es.root_rows_dev(gb_cpu)
                        rspell_r, rdur_r = es.root_spell_rows_dev(gb_cpu)
                        rids_r_cpu = es.rids_cpu[es.root_cpu[gb_cpu]]
                        with amp_ctx():
                            rt0_ctx_r, _, rtbl_r, rnecro_r = es.bank.eval_t0(t0_net, rids_r_cpu)
                            he, base_p_r, _ = trunk.forward_trunk_with_base(
                                rboard_r, rterr_r, rscal_r, rreinf_r, rtbl_r, rt0_ctx_r,
                                rnecro=rnecro_r, rspell=rspell_r, rdur=rdur_r,
                            )
                        cnt_cpu = es.nkids_cpu[gb_cpu]
                        ranges = energy_chunks(cnt_cpu, ho_chunk_kids) if ho_chunk_kids else [(0, len(gb_cpu))]
                        for a, b_ in ranges:
                            gc_cpu, cc_cpu = gb_cpu[a:b_], cnt_cpu[a:b_]
                            grp_cpu, rows_cpu = _energy_chunk_rows_cpu(es, gc_cpu, cc_cpu)
                            if len(rows_cpu) == 0:
                                continue
                            grp_dev = grp_cpu.to(dev, non_blocking=True)
                            rows_dev = rows_cpu.to(dev, non_blocking=True)
                            nfinal_c, nflags_c, nreinf_c, nscal_c = es.child_rows_dev(rows_cpu)
                            nspell_c, ndur_c = es.child_spell_rows_dev(rows_cpu)
                            rdur_chunk = rdur_r[a:b_] if rdur_r is not None else None
                            with amp_ctx():
                                e = t2.forward_energy_factored(
                                    he[a:b_], base_p_r[a:b_], rt0_ctx_r[a:b_], rtbl_r[a:b_], grp_dev,
                                    nfinal_c, nflags_c, nscal_c, nreinf_c,
                                    rnecro_roots=rnecro_r[a:b_],
                                    rdur_roots=rdur_chunk, nspell=nspell_c, ndur=ndur_c,
                                )
                            e = e.float()
                            lp = group_log_softmax(e, grp_dev, b_ - a)
                            tgt = energy_targets(es, rows_dev, grp_dev, b_ - a)
                            ce_sum += (-(tgt * lp).sum()).item()
                            hf_sum += (-(tgt * torch.log(tgt.clamp(min=1e-9))).sum()).item()
                            _accum_sharpness_chunk(e, torch.exp(lp), es.visits[rows_dev], es.sv[rows_dev], cc_cpu.tolist(), sh_np)
                    n_hoe = len(hoe_eval)
                    ex |= {"energy": ce_sum / n_hoe, "energy_excess": (ce_sum - hf_sum) / n_hoe}
                    ex |= {k: float(sh_np[j] / n_hoe) for j, k in enumerate(("e_p_top", "e_p_top10", "e_top1_agree", "e_p_one_visit", "e_sd", "e_p_topfam", "e_topfam_agree"))}

                if pvnet is not None:
                    ex["pos_value_bce_excess"] = pv_bce / max(n_ho1, 1) - h1_ent
                ex |= {
                    "value_excess": val_exc / max(n_val, 1),
                    "node_excess": node_exc / max(n_node, 1),
                    "t1_excess": t1_exc / max(n_ho1, 1),
                    "value_mse": val_mse / max(n_val, 1),
                    "node_mse": node_mse / max(n_node, 1),
                    "t1_mse": t1_mse / max(n_ho1, 1),
                }
                p_mean = prior_sum / max(n_rec, 1)
                h_mean = h_sum / max(n_rec, 1)
                return {
                    "prior": p_mean,
                    "prior_excess": p_mean - h_mean,
                    "value": val_bce / max(n_val, 1),
                    "node": node_bce / max(n_node, 1),
                    "t1_bce_excess": t1_bce / max(n_ho1, 1) - h1_ent,
                } | ex
        finally:
            for m, t_ in zip(mods_, modes):
                m.training = t_

    base = None if args.skip_holdout_before else holdout()
    if base is not None:
        print("holdout before:", json.dumps(base))

    if args.average:
        with torch.no_grad():
            for m, fn in ((t0_net, "t0.pt"), (net1, "net.pt"), (t2, "t2.pt")):
                sds = [torch.load(os.path.join(d, fn), map_location=dev, weights_only=False) for d in args.average]
                cur = m.state_dict()
                avg = {}
                for k, v in cur.items():
                    src = [x for x in sds if k in x and x[k].shape == v.shape]
                    if not src:
                        avg[k] = v
                    elif v.dtype.is_floating_point:
                        avg[k] = torch.stack([x[k].float() for x in src]).mean(0).to(v.dtype)
                    else:
                        avg[k] = src[0][k]
                m.load_state_dict(avg)
        print(f"averaged {len(args.average)} arb24 nets: {' '.join(args.average)}")
        args.epochs = 0

    w0 = {
        k: v.detach().clone()
        for k, v in (
            list(net1.state_dict().items())
            + [("t2." + k, v) for k, v in t2.state_dict().items()]
            + [("t0." + k, v) for k, v in t0_net.state_dict().items()]
        )
    }
    if args.energy_only:
        for p in list(t0_net.parameters()) + list(net1.parameters()) + list(t2.parameters()):
            p.requires_grad_(False)
        main_named = [(f"t2.ehead.{n}", p) for n, p in t2.ehead.named_parameters()]
        for _, p in main_named:
            p.requires_grad_(True)
        args.bn_recal = 0
    elif args.freeze_trunk:
        for p in list(t0_net.parameters()) + list(trunk.parameters()):
            p.requires_grad_(False)
        main_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()]
    else:
        main_named = (
            [(f"t0.{n}", p) for n, p in t0_net.named_parameters()]
            + [(f"t2.{n}", p) for n, p in t2.named_parameters()]
            + [(f"net1.{n}", p) for n, p in net1.named_parameters()]
        )
    groups, group_names, group_shapes, clip_param_lists = _build_opt_groups([("main", main_named, args.lr)], args.wd, args.adam_no_decay_1d)
    if args.adam_no_decay_1d:
        n_dec = sum(len(g["params"]) for g in groups if g.get("weight_decay", args.wd) > 0.0)
        n_nodec = sum(len(g["params"]) for g in groups if g.get("weight_decay", args.wd) == 0.0)
        print(f"adam_no_decay_1d (arb): {n_dec} decay (wd={args.wd}) / {n_nodec} no-decay (incl. slot_pos & pos_bias, wd=0.0) params")
    use_fused_opt = torch.device(dev).type == "cuda"
    try:
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, fused=use_fused_opt)
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)

    steps = 0 if args.average else max(int(args.epochs * len(tr) / args.batch), 1)
    if args.energy_only:
        steps = max(int(args.epochs * len(tre_cpu) / args.energy_batch), 1)
    opt_compat = _opt_compat_dict(
        group_names, group_shapes, args.lr, args.wd, args.adam_no_decay_1d,
        args.t2_per_record_norm, t2_stage_weights, args.freeze_trunk, args.energy_only,
        _bn_stats_crc(net1, t2, t0_net),
    )
    opt_warm_loaded, opt_init_msg = _try_load_opt_init(opt, args.opt_init, opt_compat, dev) if steps > 0 else (False, None)
    sched, opt_sched_name, mean_lr_main = _build_scheduler(opt, groups, steps, opt_warm_loaded, bool(args.opt_init), args.opt_warm_schedule)
    if opt_init_msg is not None:
        print(f"{opt_init_msg}; schedule={opt_sched_name} (mean_lr={mean_lr_main:.3e})", flush=True)

    t0_net.train(not (args.energy_only or args.freeze_trunk))
    trunk.train(not (args.energy_only or args.freeze_trunk))
    t2.train(not args.energy_only)
    bn_all = [m for m in list(t0_net.modules()) + list(net1.modules()) + list(t2.modules()) if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    ehead_bns = [m for m in t2.ehead.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    train_ehead_bn = bool(ehead_bns) and (args.energy_only or fresh_ehead)
    if args.freeze_bn:
        for m in bn_all:
            m.eval()
    elif args.bn_momentum is not None:
        for m in bn_all:
            m.momentum = args.bn_momentum
    bn_mom_restore = args.bn_momentum if (args.bn_momentum is not None and not args.freeze_bn) else 0.1
    if args.energy_only:
        t0_net.eval()
        trunk.eval()
        t2.eval()
    if train_ehead_bn:
        for m in ehead_bns:
            m.train()

    ckpt = os.path.join(args.out, "ckpt.pt")
    mods = {"t0": t0_net, "net1": net1, "t2": t2}
    use_wavg = (args.swa_start > 0.0) or (args.ema_decay > 0.0)
    swa_start_step = int(args.swa_start * steps) if args.swa_start > 0.0 else 0
    wavg_params = []
    wavg_state = None
    wavg_bufs = []
    wavg_ps = []
    wavg_all_fp32 = False
    wavg_count = 0
    if use_wavg:
        wavg_mods = [("t0", t0_net), ("net1", net1), ("t2", t2)]
        wavg_params = [
            (f"{mk}.{pk}", p)
            for mk, m in wavg_mods
            for pk, p in m.named_parameters()
            if p.requires_grad and p.dtype.is_floating_point
        ]
        wavg_state = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in wavg_params}
        wavg_bufs = [wavg_state[k] for k, _ in wavg_params]
        wavg_ps = [p.detach() for _, p in wavg_params]
        wavg_all_fp32 = bool(wavg_ps) and all(p.dtype == torch.float32 for p in wavg_ps)
    sig = {
        "arb_roster": True, "n_global_scalars": int(n_global_scalars), "per_side_necro": bool(per_side_necro),
        "lv_slots": int(lv_slots), "adv_necro_sel": bool(adv_necro_sel), "spells_enabled": bool(spells_enabled),
        "d_unit": int(d_unit), "steps": steps, "batch": args.batch, "seed": args.seed, "lr": args.lr,
        "t1_arch": args.t1_arch, "arch": args.arch, "norm": _sl.NORM, "gpool": _sl.GPOOL, "gpool_se": _sl.GPOOL_SE,
        "hex_planes": hex_planes, "t1_rich_head": t1_rich_head, "pos_tf": pos_tf, "vhead_res": vhead_res,
        "kid_move_gather": kid_move_gather, "kid_adv": kid_adv, "t1_trunk": args.t1_trunk, "t1_node": args.t1_node,
        "t1_split_world": bool(t1_split_world),
        "world_rspell_channels": int(world_rspell_channels),
        "k_pack_v2": bool(k_pack_v2),
        "swa_start": args.swa_start, "ema_decay": args.ema_decay, "adam_no_decay_1d": args.adam_no_decay_1d,
        "data": [os.path.abspath(d) for d in args.data], "t2_sub": args.t2_sub,
    }
    if args.energy_wf_min_visits > 0:
        sig["energy_wf_min_visits"] = args.energy_wf_min_visits
    if args.energy_var_l2 > 0.0:
        sig["energy_var_l2"] = args.energy_var_l2
    if args.t1_int_min_visits > 0:
        sig["t1_int_min_visits"] = args.t1_int_min_visits
    gn_sum = torch.zeros((), device=dev, dtype=torch.float32)
    gn_max = torch.zeros((), device=dev, dtype=torch.float32)
    gn_cnt = torch.zeros((), device=dev, dtype=torch.int64)
    gn_clip_cnt = torch.zeros((), device=dev, dtype=torch.int64)
    gn_zero = torch.zeros((), device=dev, dtype=torch.float32)
    start = 0
    if args.ckpt_every > 0 and os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        if c.get("sig") == sig:
            for k, m in mods.items():
                m.load_state_dict(c["mods"][k])
            opt.load_state_dict(c["opt"])
            sched.load_state_dict(c["sched"])
            if scaler.is_enabled() and c.get("scaler") is not None:
                scaler.load_state_dict(c["scaler"])
            if use_wavg and c.get("wavg_state") is not None:
                wavg_state = {k: v.to(dev) for k, v in c["wavg_state"].items()}
                wavg_bufs = [wavg_state[k] for k, _ in wavg_params]
                wavg_count = int(c.get("wavg_count", 0))
            if c.get("gn_stats") is not None:
                gn_sum.fill_(float(c["gn_stats"][0]))
                gn_max.fill_(float(c["gn_stats"][1]))
                gn_cnt.fill_(int(c["gn_stats"][2]))
                gn_clip_cnt.fill_(int(c["gn_stats"][3]))
            torch.set_rng_state(c["rng"].cpu())
            if c["cuda_rng"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(c["cuda_rng"].cpu())
            start = c["step"]
            print(f"resumed arb24 from {ckpt} at step {start}/{steps}", flush=True)

    def save_ckpt(step):
        tmp = ckpt + ".tmp"
        torch.save(
            {
                "sig": sig, "step": step,
                "mods": {k: m.state_dict() for k, m in mods.items()},
                "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "wavg_state": wavg_state if use_wavg else None, "wavg_count": wavg_count,
                "gn_stats": (float(gn_sum.item()), float(gn_max.item()), int(gn_cnt.item()), int(gn_clip_cnt.item())),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            },
            tmp,
        )
        os.replace(tmp, ckpt)

    def _measure_and_clip_grads():
        nonlocal gn_sum, gn_max, gn_cnt, gn_clip_cnt
        gn = None
        if args.grad_clip > 0.0:
            for ci, pl in enumerate(clip_param_lists):
                n_ = torch.nn.utils.clip_grad_norm_(pl, args.grad_clip)
                if ci == 0:
                    gn = n_
        elif clip_param_lists:
            gn = _global_grad_norm(clip_param_lists[0])
        if gn is not None:
            gn_f = gn.float()
            fin = torch.isfinite(gn_f)
            gn_safe = torch.where(fin, gn_f, gn_zero)
            gn_sum = gn_sum + gn_safe
            gn_max = torch.maximum(gn_max, gn_safe)
            gn_cnt = gn_cnt + fin.to(torch.int64)
            if args.grad_clip > 0.0:
                gn_clip_cnt = gn_clip_cnt + (fin & (gn_f > args.grad_clip)).to(torch.int64)

    def _wavg_update(step):
        nonlocal wavg_count
        if not use_wavg:
            return
        with torch.no_grad():
            if args.swa_start > 0.0:
                if step >= swa_start_step:
                    wavg_count += 1
                    if wavg_all_fp32 and hasattr(torch, "_foreach_add_"):
                        torch._foreach_add_(wavg_bufs, wavg_ps)
                    else:
                        for k_, p_ in wavg_params:
                            wavg_state[k_].add_(p_.detach().float())
            else:
                d_ = args.ema_decay
                wavg_count += 1
                if wavg_all_fp32 and hasattr(torch, "_foreach_mul_") and hasattr(torch, "_foreach_add_"):
                    torch._foreach_mul_(wavg_bufs, d_)
                    torch._foreach_add_(wavg_bufs, wavg_ps, alpha=1.0 - d_)
                else:
                    for k_, p_ in wavg_params:
                        wavg_state[k_].mul_(d_).add_(p_.detach().float(), alpha=1.0 - d_)

    t_train = time.time()
    for step in range(start, steps):
        if args.ckpt_every > 0 and step > start and step % args.ckpt_every == 0:
            save_ckpt(step)
        if args.energy_only:
            opt.zero_grad(set_to_none=True)
            eg_b = tre_cpu[torch.randint(len(tre_cpu), (args.energy_batch,))]
            le, _ = energy_loss_arb(
                t0_net, trunk, t2, es, eg_b, grad_trunk=False,
                max_kids=args.energy_chunk_kids, backward_scale=1.0,
                amp_ctx=amp_ctx, scaler=scaler,
            )
            if scaler.is_enabled():
                scaler.unscale_(opt)
                _measure_and_clip_grads()
                scaler.step(opt)
                scaler.update()
            else:
                _measure_and_clip_grads()
                opt.step()
            _wavg_update(step)
            sched.step()
            if step % max(steps // 10, 1) == 0 or step == steps - 1:
                print(f"step {step}/{steps} energy {le.item():.4f} ({time.time() - t_train:.0f}s)", flush=True)
            continue

        opt.zero_grad(set_to_none=True)
        idx = t2_batch()
        with amp_ctx():
            lp, lv, ln, _ = losses_arb(
                t0_net, trunk, t2, ds, idx,
                grad_trunk=not (args.freeze_trunk or args.t2_detach),
                node_visit_n0=args.node_visit_n0,
            )
        if len(tr1) and not (args.freeze_trunk and not use_root_v1):
            b1 = tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)]
            fo_arg = is_fast_out if has_fast_vis else None
            if use_root_v1:
                rsp1, rdr1 = xs1.batch_spell_inputs(b1)
                if args.freeze_trunk:
                    with torch.no_grad(), amp_ctx():
                        rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, b1)
                        h1, b28, rstat = trunk.forward_trunk_with_base(
                            rb, rt, rs, rr, rtbl, rt0_ctx, rnecro=rnecro, rspell=rsp1, rdur=rdr1
                        )
                    with amp_ctx():
                        v_node, v_pos = t2.forward_root_from_base(
                            h1, b28, rstat, rs, rr, rt0_ctx, rspell=rsp1, rdur=rdr1
                        )
                else:
                    with amp_ctx():
                        rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, b1)
                        h1, b28, rstat = trunk.forward_trunk_with_base(
                            rb, rt, rs, rr, rtbl, rt0_ctx, rnecro=rnecro, rspell=rsp1, rdur=rdr1
                        )
                        v_node, v_pos = t2.forward_root_from_base(
                            h1, b28, rstat, rs, rr, rt0_ctx, rspell=rsp1, rdur=rdr1
                        )
                v1_l = v_pos if not v1net.node else v_node
                l1 = t1_loss_from_logit(
                    v1_l, ys1, b1, out1, has_out1, args.outcome_weight,
                    fast_out=fo_arg, vis=vis1, visit_n0=args.t1_visit_n0,
                    turn=turn1, outcome_weight_min=args.outcome_weight_min, outcome_weight_max=args.outcome_weight_max,
                )
                if pvnet is not None:
                    l1 = l1 + t1_loss_from_logit(
                        v_pos, ys1, b1, out1, has_out1, args.outcome_weight,
                        fast_out=fo_arg, vis=vis1, visit_n0=args.t1_visit_n0,
                        turn=turn1, outcome_weight_min=args.outcome_weight_min, outcome_weight_max=args.outcome_weight_max,
                    )
            else:
                rsp1, rdr1 = xs1.batch_spell_inputs(b1)
                with amp_ctx():
                    rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, b1)
                    _, v1_l = trunk(rb, rt, rs, rr, rtbl, rt0_ctx, rnecro=rnecro, rspell=rsp1, rdur=rdr1)
                l1 = t1_loss_from_logit(
                    v1_l, ys1, b1, out1, has_out1, args.outcome_weight,
                    fast_out=fo_arg, vis=vis1, visit_n0=args.t1_visit_n0,
                    turn=turn1, outcome_weight_min=args.outcome_weight_min, outcome_weight_max=args.outcome_weight_max,
                )
        else:
            l1 = torch.zeros((), device=dev)

        le = torch.zeros((), device=dev)
        if es is not None and len(tre_cpu) and args.energy_weight > 0:
            eg_b = tre_cpu[torch.randint(len(tre_cpu), (args.energy_batch,))]
            le, _ = energy_loss_arb(
                t0_net, trunk, t2, es, eg_b,
                grad_trunk=not (args.freeze_trunk or args.t2_detach),
                max_kids=args.energy_chunk_kids, backward_scale=args.energy_weight,
                amp_ctx=amp_ctx, scaler=scaler, detach_body=args.energy_detach,
            )
        loss = args.prior_weight * lp + args.value_weight * (lv + ln) + args.t1_weight * l1 + args.energy_weight * le
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            _measure_and_clip_grads()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            _measure_and_clip_grads()
            opt.step()
        _wavg_update(step)
        sched.step()
        if step % max(steps // 10, 1) == 0 or step == steps - 1:
            print(f"step {step}/{steps} prior {lp.item():.4f} value {lv.item():.4f} node {ln.item():.4f} t1 {l1.item():.4f} energy {le.item():.4f} ({time.time() - t_train:.0f}s)", flush=True)

    if os.path.exists(ckpt):
        os.remove(ckpt)
    grad_norm_mean = grad_norm_max = None
    if steps > 0:
        gn_steps = int(gn_cnt.item())
        grad_norm_mean = float((gn_sum / max(gn_steps, 1)).item()) if gn_steps > 0 else 0.0
        grad_norm_max = float(gn_max.item()) if gn_steps > 0 else 0.0
        print(f"grad_norm: mean={grad_norm_mean:.4f} max={grad_norm_max:.4f} steps={gn_steps}")
        opt_save_info = (opt, opt_compat)

    if use_wavg and wavg_count > 0:
        with torch.no_grad():
            if args.swa_start > 0.0:
                scale = 1.0 / wavg_count
                for k_, p_ in wavg_params:
                    p_.copy_((wavg_state[k_] * scale).to(p_.dtype))
                print(f"swa (arb): swapped uniform average of last {wavg_count}/{steps} steps (incl. t0, start step {swa_start_step})")
            else:
                denom = 1.0 - (args.ema_decay ** wavg_count)
                for k_, p_ in wavg_params:
                    p_.copy_((wavg_state[k_] / denom).to(p_.dtype))
                print(f"ema (arb): swapped bias-corrected EMA (incl. t0, decay={args.ema_decay}, steps={wavg_count})")

    if args.bn_recal > 0 and not args.freeze_bn and len(tr):
        bns = [m for m in (t2.modules() if args.freeze_trunk else list(t0_net.modules()) + list(net1.modules()) + list(t2.modules())) if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d))]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        t0_net.train(not args.freeze_trunk)
        trunk.train(not args.freeze_trunk)
        t2.train()
        with torch.no_grad():
            for _ in range(args.bn_recal):
                losses_arb(t0_net, trunk, t2, ds, t2_batch())
                if len(tr1) and (not args.freeze_trunk or use_root_v1):
                    b1_r = tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)]
                    rb, rt, rs, rr, rtbl, rt0_ctx, rnecro = xs1.batch_inputs(t0_net, b1_r)
                    rsp_r, rdr_r = xs1.batch_spell_inputs(b1_r)
                    v1net(rb, rt, rs, rr, rtbl, rt0_ctx, rnecro=rnecro, rspell=rsp_r, rdur=rdr_r)
                if args.energy_weight > 0 and not args.energy_detach and es is not None and len(tre_cpu):
                    energy_loss_arb(t0_net, trunk, t2, es, tre_cpu[torch.randint(len(tre_cpu), (args.energy_recal_batch or args.energy_batch,))], max_kids=args.energy_recal_kids or None)
        for m in bns:
            m.momentum = bn_mom_restore
        print(f"BatchNorm statistics re-estimated (arb) over {args.bn_recal} batches")

    if args.anchor > 0:
        a = args.anchor
        with torch.no_grad():
            for m, pre in ((net1, ""), (t2, "t2."), (t0_net, "t0.")):
                sd = m.state_dict()
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        v.mul_(1 - a).add_(w0[pre + k], alpha=a)

    need_ehead_recal = (
        bool(ehead_bns)
        and (args.energy_only or args.energy_weight > 0)
        and (
            train_ehead_bn
            or (
                not args.freeze_bn
                and not (args.average and args.bn_recal == 0)
                and (energy_arch != "orig" or args.energy_detach or ENERGY_TARGET["kind"] in ("boltz_ver_neg", "pairwise_ver"))
            )
        )
    )
    if need_ehead_recal and es is not None and len(tre_cpu) and args.energy_bn_recal > 0:
        mods_ = list(t0_net.modules()) + list(trunk.modules()) + list(t2.modules())
        modes_ = [m.training for m in mods_]
        t0_net.eval()
        trunk.eval()
        t2.eval()
        for m in ehead_bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        recal_kids = args.energy_chunk_kids or 2048
        g_per_step = max(1, min(len(tre_cpu), args.energy_recal_batch or args.energy_batch))
        with torch.no_grad(), _fp32():
            for _ in range(args.energy_bn_recal):
                gb_cpu = tre_cpu[torch.randint(len(tre_cpu), (g_per_step,))]
                energy_loss_arb(t0_net, trunk, t2, es, gb_cpu, grad_trunk=False, max_kids=recal_kids)
        for m in ehead_bns:
            m.momentum = bn_mom_restore
        for m, t_ in zip(mods_, modes_):
            m.training = t_
        print(f"ehead BatchNorm statistics re-estimated (arb) over {args.energy_bn_recal} batches")

    final = holdout()
    print("holdout after:", json.dumps(final))
    fixed_final = None
    if args.fixed_holdout_dir is not None:
        fdir = args.fixed_holdout_dir
        f_bank = RosterBank(d_unit=d_unit)
        f_recs, f_kids, f_t2_rids = load_t2_arb([fdir], f_bank, sub=args.t2_sub, n_scalars=n_global_scalars)
        f_r1, f_t1_rids, _ = load_t1_arb(
            [fdir], f_bank, n_scalars=n_global_scalars,
            world_rspell_channels=world_rspell_channels if spells_enabled else None,
        )
        if len(f_r1):
            m1 = np.isin(f_r1["stage"], (0, 3))
            f_r1, f_t1_rids = f_r1[m1], f_t1_rids[m1]
        es_f, _, _ = ArbESet.from_dirs(
            [fdir], f_bank, dev, min_visits=args.energy_min_group_visits, n_scalars=n_global_scalars,
            world_rspell_channels=world_rspell_channels if spells_enabled else None,
        )
        f_bank.to_device(dev)
        ds_f = ArbT2Set(f_recs, f_kids, f_t2_rids, f_bank, dev, args.all_visit_targets, lv_slots=lv_slots) if len(f_recs) else None
        ho_f = torch.arange(ds_f.n, device=dev) if ds_f is not None else torch.empty(0, dtype=torch.long, device=dev)
        xs1_f = ArbT1Set(f_r1, f_t1_rids, f_bank, dev) if len(f_r1) else None
        ys1_f = torch.from_numpy(f_r1["target"].astype(np.float32)).to(dev) if len(f_r1) else torch.empty(0, device=dev)
        stage1_f = xs1_f.stage if xs1_f is not None else None
        out1_f_np, has_out1_f_np = outcome_value_discounted(f_r1) if args.outcome_discount else _sl.outcome_value(f_r1)
        has_out1_f = torch.from_numpy(has_out1_f_np).to(dev)
        out1_f = torch.from_numpy(out1_f_np).to(dev)
        vis1_f = torch.from_numpy(f_r1["visits"].astype(np.float32)).to(dev) if len(f_r1) else torch.empty(0, device=dev)
        has_fast_vis_f = bool((vis1_f == 0).any().item()) if len(vis1_f) else False
        n_fast_out_f = int(((vis1_f == 0) & has_out1_f).sum().item()) if has_fast_vis_f else 0
        ho1_f = torch.arange(len(f_r1), device=dev)
        ho1_search_f = ho1_f[vis1_f[ho1_f] > 0] if has_fast_vis_f else ho1_f
        hoe_f_cpu = torch.arange(es_f.n, dtype=torch.int64) if es_f.n > 0 else torch.empty(0, dtype=torch.int64)
        fixed_final = holdout(
            ds=ds_f, ho=ho_f, xs1=xs1_f, ys1=ys1_f, vis1=vis1_f, out1=out1_f, has_out1=has_out1_f, stage1=stage1_f,
            has_fast_vis=has_fast_vis_f, n_fast_out=n_fast_out_f, ho1=ho1_f, ho1_search=ho1_search_f,
            es=es_f, hoe_cpu=hoe_f_cpu,
        )
        print("fixed_holdout after:", json.dumps(fixed_final))

    save_meta = {
        "t1": args.t1, "init": args.init, "data": args.data,
        "records": ds.n, "t1_records": len(r1),
        "holdout_before": base, "holdout": final,
        "average": args.average, "steps": steps, "train_seconds": time.time() - t0,
    }
    if fixed_final is not None:
        save_meta["fixed_holdout"] = fixed_final
    if grad_norm_mean is not None:
        save_meta["grad_norm_mean"] = grad_norm_mean
        save_meta["grad_norm_max"] = grad_norm_max
    save(save_meta)
    final_summary = {"holdout": final, "records": ds.n, "t1_records": len(r1), "steps": steps}
    if grad_norm_mean is not None:
        final_summary["grad_norm_mean"] = round(grad_norm_mean, 6)
        final_summary["grad_norm_max"] = round(grad_norm_max, 6)
    print("final", json.dumps(final_summary))


# Canonical s*-era (board10_spells aab0502) training defaults.
# Applied automatically under `--preset s-era` (the default preset);
# pass `--preset legacy` or explicit `--flag` / `--no-flag` to override.
S_ERA_LEARN_DEFAULTS = {
    "outcome_weight": 0.2,
    "outcome_discount": True,
    "t1_visit_n0": 16.0,
    "t1_int_min_visits": 16,
    "energy_weight": 0.2,
    "energy_arch": "conv3x3_pool",
    "energy_target": "pairwise_ver",
    "energy_tau": 0.05,
    "energy_min_group_visits": 150,
    "energy_chunk_kids": 4096,
    "energy_strat_top": 32,
    "energy_pair_rel": True,
    "energy_batch": 128,
    "energy_var_l2": 5e-3,
    "energy_within_fate_weight": 0.1,
    "energy_within_fate_dq": 0.015,
    "energy_wf_min_visits": 4,
    "energy_detach": True,
    "energy_max_gens": 4,
    "t2_per_record_norm": True,
    "t2_stage_weights": "1.0,1.0,1.0",
    "swa_start": 0.5,
    "adam_no_decay_1d": True,
    "opt_warm_schedule": "cosine",
    "value_loss": "mse",
    "freeze_bn": True,
    "hash_holdout": True,
    "holdout_energy_max": 512,
    "t1_split_world": True,
    "t1_node": True,
    "gpool": True,
    "gpool_se": True,
    "kid_move_gather": True,
    "lview": True,
    "lview_v2": True,
    "norm": "bn",
    "t1_batch": 512,
    "batch": 512,
    "lr": 1.5e-4,
}

LEGACY_LEARN_DEFAULTS = {
    "outcome_weight": 0.0,
    "outcome_discount": False,
    "t1_visit_n0": 0.0,
    "t1_int_min_visits": 0,
    "energy_weight": 1.0,
    "energy_arch": None,
    "energy_target": "visits",
    "energy_tau": 0.02,
    "energy_min_group_visits": 0,
    "energy_chunk_kids": 2048,
    "energy_strat_top": 0,
    "energy_pair_rel": False,
    "energy_batch": 64,
    "energy_var_l2": 0.0,
    "energy_within_fate_weight": 0.0,
    "energy_within_fate_dq": 0.006,
    "energy_wf_min_visits": 0,
    "energy_detach": False,
    "energy_max_gens": 0,
    "t2_per_record_norm": False,
    "t2_stage_weights": "",
    "swa_start": 0.0,
    "adam_no_decay_1d": False,
    "opt_warm_schedule": "cosine",
    "value_loss": "mse",
    "freeze_bn": False,
    "hash_holdout": False,
    "holdout_energy_max": 0,
    "t1_split_world": False,
    "t1_node": False,
    "gpool": False,
    "gpool_se": False,
    "kid_move_gather": False,
    "lview": False,
    "lview_v2": False,
    "norm": None,
    "t1_batch": 256,
    "batch": 512,
    "lr": 1e-3,
}


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=("s-era", "legacy"), default=None,
                    help="training defaults preset: 's-era' (canonical board10_spells aab0502 recipe in S_ERA_LEARN_DEFAULTS; auto-selected when omitted with --arb-roster + --spells-enabled/--t1-split-global/--generaling) or 'legacy' (pre-s-era defaults); any explicit CLI flag overrides the preset")
    ap.add_argument("--data", nargs="+", help="lattice-gen output dirs (their t1/ and t2/)")
    ap.add_argument("--t2-sub", default="t2", help="tier-2 records subdir(s), comma-separated: t2, t2m (rooted records with mean targets, lattice-gen --rooted-mean-too), t2b (back-filled from tier 1, lattice-gen --t2-backfill)")
    ap.add_argument("--t1", help="tier-1 steps net.pt to start from (default: random init)")
    ap.add_argument("--t0", default="", help="arb24 tier-0 RosterT0Net weights (t0.pt); auto-discovered from dirname(--init)/t0.pt when --arb-roster is active")
    ap.add_argument("--arb-roster", action="store_true", help="enable Arbitrary Units / 24-slot variable roster + T0 -> T1 -> T2 architecture and MSTA/MLA2/MLAE/MLRS loaders")
    ap.add_argument("--adv-necro-sel", action="store_true", help="enable Board-Reset Advanced Necromancer Selection (s36/k73) when initializing an arb24 net from scratch")
    ap.add_argument("--spells-enabled", action="store_true", help="enable Spell Era (s50/k98/d16 or Full-46 s50/k104/d20 + v2 MSTA/MLA2/MLAE + SpellEncoder/SpellGather)")
    ap.add_argument("--spells-full46", action="store_true", help="initialize Spell Era Full-46 schema (s50/k104/d20/dur21/flags8) when training an arb24 net from scratch")
    ap.add_argument("--t1-arch", default="res:32x4")
    ap.add_argument("--arch", default="32x2", help="tier-2 CHANNELSxBLOCKS")
    ap.add_argument("--init", help="tier-2 weights to start from (t2.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0, help="passes over the tier-2 records")
    ap.add_argument("--steps-from", choices=("all", "other"), default="all", help="with --t2h-share: 'other' counts --epochs as passes over the non-harvested records at their (1 - share) of each batch, so adding harvested data keeps the steps over the rest unchanged")
    ap.add_argument("--batch", type=int, default=None, help="tier-2 records per step (s-era default: 512)")
    ap.add_argument("--t1-batch", type=int, default=None, help="tier-1 records per step (s-era default: 512; legacy: 256)")
    ap.add_argument("--t1-weight", type=float, default=1.0)
    ap.add_argument("--freeze-bn", action=argparse.BooleanOptionalAction, default=None, help="keep BatchNorm statistics fixed (layers in eval mode) while training the weights (s-era default: True)")
    ap.add_argument("--bn-momentum", type=float, default=None, help="BatchNorm EMA momentum during training when --freeze-bn is off (default None = unchanged PyTorch default 0.1)")
    ap.add_argument("--norm", choices=["bn", "fixup", "fixscale", "onenorm"], default=None,
                    help="normalization (KataGo's kinds; see minions_steps_learner.NORM); s-era default: bn")
    ap.add_argument("--gpool", action=argparse.BooleanOptionalAction, default=None, help="global pooling bias in every residual block (trunk and tier 2; zero-initialized, so older checkpoints load as they were); s-era default: True")
    ap.add_argument("--gpool-se", action=argparse.BooleanOptionalAction, default=None, help="zero-init multiplicative SE gate y * (1 + tanh(se(pool))) beside additive gp in ResBlock (PosNet & T2Net); s-era default: True")
    ap.add_argument("--hex-planes", action="store_true", help="bake 3 static canonical hex-geometry planes (deg/6, (x+y)/(2N-2), |x-y|/(N-1)) into PosNet.inputs (3 new stem channels zero-init on warm-start)")
    ap.add_argument("--vhead-res", action="store_true", help="zero-init residual Conv3x3Pool branch added to T2Net vconv+vfc scalar values (exact 0.0 step-0 diff)")
    ap.add_argument("--kid-move-gather", action=argparse.BooleanOptionalAction, default=None, help="zero-init 16d Q(src).K(dst) bilinear gather over static MOVE_DEST[CELLS, 37] added to move prior & value logits (s-era default: True)")
    ap.add_argument("--kid-adv", action="store_true", help="anchor T2Net kid value logits as vlog = sv[:, 0].detach() + delta_kid (detached so child-value grads do not flood v1)")
    ap.add_argument("--t1-rich-head", action="store_true", help="use Conv3x3Pool-style RichValueHead on PosNet (with --t1-trunk) instead of 1x1 ReLU ValueHead")
    ap.add_argument("--pos-tf", type=int, default=0, help="append K zero-init HexBiasTfBlock(ch, heads=4) blocks to PosNet ONLY (static learned relative hex-distance bias)")
    ap.add_argument("--distill-t1", default="", help="frozen teacher net dir (net.pt, t2.pt, meta.json): blend teacher v1 targets into t1 loss via --distill-weight")
    ap.add_argument("--distill-weight", type=float, default=0.5, help="blend weight in [0, 1] on --distill-t1 teacher v1 targets (default 0.5)")
    ap.add_argument("--bn-recal-sub", default="", help="the BatchNorm re-estimate's tier-2 batches from these record dirs (e.g. t2b: lattice nodes self-play search expanded) instead of the training records")
    ap.add_argument("--bn-recal", type=int, default=None, help="re-estimate BatchNorm statistics exactly over this many batches after training (0 = keep the moving estimate; default 200; passing >0 explicitly without --freeze-bn disables preset --freeze-bn)")
    ap.add_argument("--prior-weight", type=float, default=1.0)
    ap.add_argument("--t1-from-t2", action="store_true", help="no separate tier-1 value: tier 1 is the tier-2 head's node value at the lattice root (turn records train it there)")
    ap.add_argument("--value-prior-tau", type=float, default=0.0, help="export with value-based search priors at this temperature (lattice.json); the prior head is then unused")
    ap.add_argument("--lview", action=argparse.BooleanOptionalAction, default=None, help="lattice-view records (lview.rs): per-kind output slots, a position-value output (tier 1 reads it) and an energy output trained on t1e/ groups (s-era default: True)")
    ap.add_argument("--lview-v2", action=argparse.BooleanOptionalAction, default=None, help="lattice-view v2 encoding (plane 24 spawn-skip, stage/net-worth/necro-escape/gy scalars); s-era default: True")
    ap.add_argument("--n-scalars", type=int, choices=VALID_N_SCALARS, default=None, help="input scalar count (16 legacy or 22 multi-point; default: infer from --t1/--init/--average, defaulting to 16 on legacy checkpoints, or 22 from scratch)")
    ap.add_argument("--lv-slots", type=int, choices=VALID_LV_SLOTS + VALID_ARB_LV_SLOTS, default=None, help="lview kid slot count (46/47 legacy or 67/73/98/104/108 arb24; default: infer from --init/--average)")
    ap.add_argument("--k-pack-v2", action=argparse.BooleanOptionalAction, default=None, help="use 31-bit k_pack_v2 = (row<<21)|(slot<<14)|(src<<7)|dst for board-wide (src, dst) MoveGather (auto-enabled for --lv-slots 108; persisted in lattice.json)")
    ap.add_argument("--world-rspell-channels", type=int, choices=VALID_WORLD_RSPELL_CHANNELS, default=None, help="rspell channel count for tier1_world_head & monolithic tier1 (4=mover-only default, 5=dual-hand [my_hand, opp_hand, pub_spent, my_passed, offer_mask]; tier2 & GenCore remain strictly 4-ch)")
    ap.add_argument("--outcome-weight", type=float, default=None, help="blend weight in [0, 1] on real game outcome loss for t1 records stamped with stepsp::outcome_code at offset 14 (s-era default: 0.2; legacy: 0.0)")
    ap.add_argument("--outcome-weight-min", type=float, default=None, help="opt-in depth-ramped outcome weight at turn 0 (requires --outcome-weight-max; linear in clamp(turn / 29, 0, 1); default None = scalar --outcome-weight)")
    ap.add_argument("--outcome-weight-max", type=float, default=None, help="opt-in depth-ramped outcome weight at turn >= 29 (requires --outcome-weight-min; linear in clamp(turn / 29, 0, 1); default None = scalar --outcome-weight)")
    ap.add_argument("--outcome-discount", action=argparse.BooleanOptionalAction, default=None, help="discount --outcome-weight targets to exact steps.rs terminal_value scale (DEPTH_LAMBDA=0.5, MAX_TURNS=30) using rec['turn'] + (outcome >> 2); s-era default: True")
    ap.add_argument("--t1-trunk", action="store_true", help="tier 1 is the trunk's own value head, trained on the tier-1 targets alone (not the tier-2 node value, whose rooted records carry best-completion targets); overrides --t1-node / --lview's position value for export")
    ap.add_argument("--t1-node", action=argparse.BooleanOptionalAction, default=None, help="--lview: export tier 1 as the node value at the root (as --t1-from-t2) instead of the position-value output (s-era default: True)")
    ap.add_argument("--t1-int8", action="store_true", help="opt-in INT8 Q/DQ (opset 17) on PosNetArb 128->128 3x3 ResBlock convs in tier1.onnx (calibrated at 99.99%% percentile on 512 real arb24 T1 positions; writes t1_int8: true to lattice.json; default off)")
    ap.add_argument("--t1-split-world", action=argparse.BooleanOptionalAction, default=None, help="split Spell-Era Tier 1 into public-only PosNetArb trunk (tier1_board.onnx, no rspell) + shared-T2 per-world hand head (tier1_world_head.onnx); s-era default: True (when spells_enabled and not --t1-trunk)")
    ap.add_argument("--t1-split-global", action="store_true", help="split global scalars out of PosNetArb stem (canonical mu_glob + board_nw_diff) with in-graph PostCacheFiLM (global_scal[B,8], ctx_128[B,128]) and embedded FP32 w_scal_global in tier1_world_head.onnx")
    ap.add_argument("--distill-teacher", default="", help="frozen teacher checkpoint dir (e.g. nets/gens114) for Phase-0 --t1-split-global offline distillation (frozen BN, shift-invariant centered energy + pairwise ranking)")
    ap.add_argument("--distill-cf", action="store_true", help="enable physically consistent paired counterfactual (money, scores, turns) Phase-0 distillation against --distill-teacher")
    ap.add_argument("--distill-steps", type=int, default=0, help="explicit Phase-0 distillation step count override (0 = derive from --epochs)")
    ap.add_argument("--distill-cf-delta-weight", type=float, default=1.0, help="weight on paired counterfactual sensitivity delta loss ((s_cf - s_orig) - (t_cf - t_orig))^2")
    ap.add_argument("--distill-cf-score-prob", type=float, default=0.0, help="probability of perturbing multi-point score scalars rscal[13..18] during --distill-cf (default 0.0: focus 100%% of CF budget on in-distribution money/turns)")
    ap.add_argument("--distill-eval-every", type=int, default=0, help="run intermediate fixed_holdout check every N steps during Phase-0 distillation (0 = off)")
    ap.add_argument("--trunk-lr-scale", type=float, default=None, help="trunk LR multiplier relative to --lr (default: 0.1 for --distill-teacher, 1.0 for --t1-split-global RL self-play; 0.0 = frozen trunk)")
    ap.add_argument("--generaling", action="store_true", help="train Engine 1 (gen_core.onnx) + Engine 2 (board_ebm.onnx) on MLG1/MLG2/MLBD chunks with game_id-disjoint holdout")
    ap.add_argument("--gen-init", default="", help="path to gen.pt (GeneralingBundle weights); auto-discovered beside --init/--t1 when omitted")
    ap.add_argument("--teacher", help="an old-view lattice net dir (net.pt, t2.pt, meta.json): tier-2 targets are its outputs on the same nodes (records need --teacher-view .old files); the position value learns its tier-1 value")
    ap.add_argument("--energy-weight", type=float, default=None, help="energy loss weight (s-era default: 0.2; legacy: 1.0)")
    ap.add_argument("--energy-arch", choices=("orig", "conv3x3_pool"), default=None,
                    help="T2Net.ehead architecture (s-era default: conv3x3_pool; preserves checkpoint arch when omitted with --init)")
    ap.add_argument("--energy-target", choices=["visits", "visits1", "smooth", "value", "cq", "boltz_ver_neg", "pairwise_ver"], default=None,
                    help="energy targets over a turn start's tier-1 children (s-era default: pairwise_ver; legacy: visits)")
    ap.add_argument("--energy-tau", type=float, default=None, help="energy target temperature (s-era default: 0.05; legacy: 0.02)")
    ap.add_argument("--energy-batch", type=int, default=None, help="energy groups per step (s-era default: 128; legacy: 64)")
    ap.add_argument("--energy-chunk-kids", type=int, default=None, help="tier 2 runs the energy batch in chunks of whole groups with at most this many children (s-era default: 4096; legacy: 2048; 0 = one pass)")
    ap.add_argument("--energy-min-group-visits", type=int, default=None, help="train and report energy only on groups whose children's visits total at least this (s-era default: 150; legacy: 0)")
    ap.add_argument("--energy-only", action="store_true", help="train the energy head (T2Net.ehead) alone, on the energy loss, with trunk/body frozen (ehead's own BatchNorm trains and re-calibrates before save; the other outputs stay exactly as they were); steps = --epochs passes over the energy groups")
    ap.add_argument("--energy-detach", action=argparse.BooleanOptionalAction, default=None, help="detach trunk and T2Net block features before T2Net.ehead during energy_loss (s-era default: True)")
    ap.add_argument("--energy-max-gens", type=int, default=None, help="load t1e/ energy data only from the newest K --data dirs (s-era default: 4; 0 = all dirs)")
    ap.add_argument("--energy-strat-top", type=int, default=None, help="pairwise_ver: when > 0 and >96 verified kids, keep top min(K,96) by descending visits + uniform random remainder up to 96 (s-era default: 32; 0 = legacy uniform)")
    ap.add_argument("--energy-pair-rel", action=argparse.BooleanOptionalAction, default=None, help="pairwise_ver: weight each valid pair (a, b) by dq / sqrt(tau2(n_a) + tau2(n_b) + 0.04^2) (s-era default: True)")
    ap.add_argument("--energy-within-fate-weight", type=float, default=None, help="pairwise_ver: blend weight w in [0, 1] on within-Fate pairs with dq > --energy-within-fate-dq (s-era default: 0.1; legacy: 0.0)")
    ap.add_argument("--energy-within-fate-dq", type=float, default=None, help="pairwise_ver: minimum dq threshold for within-Fate pairs when --energy-within-fate-weight > 0 (s-era default: 0.015; legacy: 0.006)")
    ap.add_argument("--energy-wf-min-visits", type=int, default=None, help="pairwise_ver: require min(n_i, n_j) >= K visits on within-Fate pairs when --energy-within-fate-weight > 0 (s-era default: 4; legacy: 0)")
    ap.add_argument("--energy-v0-distill-weight", type=float, default=0.0, help="additive listwise KL(softmax(sv / --energy-v0-tau) || softmax(e)) distillation weight on all n==1 kids with finite sv per t1e group (0 = off / legacy)")
    ap.add_argument("--energy-v0-tau", type=float, default=0.05, help="temperature for --energy-v0-distill-weight target softmax(sv / tau) (default 0.05)")
    ap.add_argument("--energy-l2", type=float, default=0.0, help="L2 regularization weight W * e_ver.pow(2).mean() inside energy_loss (0 = off)")
    ap.add_argument("--energy-var-l2", type=float, default=None, help="pairwise_ver: shift-invariant within-group centered variance penalty W * ((e_ver - e_ver_mean)^2).mean() anchoring e_sd (s-era default: 5e-3; legacy: 0.0)")
    ap.add_argument("--gen-e-var-l2", type=float, default=5e-3, help="GenT2 energy_g: shift-invariant within-group centered variance penalty W * mean((e_g2 - mean_g(e_g2))^2) across valid candidates anchoring gen_e_sd (default: 5e-3)")
    ap.add_argument("--gen-v-scale", type=float, default=2.5, help="GenCore value MSE scale applied to l_g1 and l_g2_v, matching board MSE_SCALE=2.5 (default: 2.5)")
    ap.add_argument("--gen-e-weight", type=float, default=0.15, help="GenT2 energy ranking loss weight (l_g2_e), matching board energy_weight=0.2 and preventing AdamW sqrt(v_t) starvation of l_g1 (default: 0.15)")
    ap.add_argument("--gen-e-dq-margin", type=float, default=0.01, help="GenT2 gen_energy_loss minimum |dq| margin filtering tiny-noise sibling pairs (default: 0.01)")
    ap.add_argument("--gen-tw-weight", type=float, default=0.0, help="GenT1 l_g1 weight on t1_world_v MSE (default: 0.0; redundant with search_q)")
    ap.add_argument("--gen-outcome-weight", type=float, default=0.5, help="GenT1 l_g1 weight on (discounted when --outcome-discount) MLG1 game outcome MSE (default: 0.5)")
    ap.add_argument("--techline-board-grad-scale", type=float, default=0.0, help="gradient scale flowing from board T1/T2/T1E losses through live_techline_ctx into TechlineEncoder (default: 0.0 = stop-grad)")
    ap.add_argument("--mlbd-weight", type=float, default=1.0, help="weight on MLBD (CurriedBoardEbm + BoardProposalNet) loss; 0.0 skips MLBD forward/backward steps while still exporting board_ebm.onnx (default: 1.0)")
    ap.add_argument("--energy-bn-recal", type=int, default=100, help="cumulative BatchNorm re-estimate batches for t2.ehead alone when --energy-only or fresh ehead under --freeze-bn (0 = off)")
    ap.add_argument("--energy-recal-kids", type=int, default=0, help="the same for the BatchNorm re-estimate (no gradients; 0 = one pass)")
    ap.add_argument("--energy-recal-batch", type=int, default=0,
                    help="energy groups per BatchNorm re-estimate pass (0 = --energy-batch); large-tree groups (~700 children) need fewer")
    ap.add_argument("--t1-min-visits", type=int, default=0, help="train tier 1 only on value targets searched at least this deep (the holdout keeps them all)")
    ap.add_argument("--t1-int-min-visits", type=int, default=None, help="drop outcome==0 interior T1 records with visits < K at load time (s-era default: 16; legacy: 0)")
    ap.add_argument("--t1-visit-n0", type=float, default=None, help="when > 0, weight per-sample t1 loss by mean-normalized w = n / (n + n0) using t1 record visits (s-era default: 16.0; legacy: 0.0)")
    ap.add_argument("--node-visit-n0", type=float, default=0.0, help="when > 0, weight per-sample t2_node loss by mean-normalized w = n / (n + n0) using t2 root visits (0 = off)")
    ap.add_argument("--t1-root-visits", type=int, default=600, help="holdout also reports tier 1 on targets at least this deep (searched roots)")
    ap.add_argument("--min-cell-support", type=int, default=1, help="prior targets only for cells where at least this many kids have visits")
    ap.add_argument("--t2-per-record-norm", action=argparse.BooleanOptionalAction, default=None, help="normalize T2 l_prior and l_val per active record (s-era default: True)")
    ap.add_argument("--t2-stage-weights", default=None, help="comma-separated Fates,Moves,Spawns loss weights applied per record in l_prior, l_val, and l_node (s-era default: '1.0,1.0,1.0')")
    ap.add_argument("--t2-stage-tau", default="0,0,0,0,0,0,0,0", help="8 comma-separated policy target re-tempering taus for stages 0..7 (recomputed from stored tau=0.02 weights in FP32 log-space, strictly gated on sub=='t2' & sink==1 & tau_s>0; default all zeros = disabled)")
    ap.add_argument("--value-weight", type=float, default=1.0, help="tier-2 child and node values")
    ap.add_argument("--value-loss", choices=("bce", "mse"), default=None, help="loss on every soft value target (s-era default: mse)")
    ap.add_argument("--mse-scale", type=float, default=2.5)
    ap.add_argument("--freeze-trunk", action="store_true", help="train tier 2 only, on a fixed tier 1")
    ap.add_argument("--t2-detach", action="store_true", help="tier-2 losses do not train the shared trunk (tier 1 learns from its own targets only)")
    ap.add_argument("--all-visit-targets", action="store_true", help="also train values on older records, whose values averaged every visit")
    ap.add_argument("--anchor", type=float, default=0.0, help="blend the trained weights toward the starting ones: w = a * w0 + (1 - a) * w")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (s-era default: 1.5e-4; legacy: 1e-3)")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--opt-init", default="", help="path to previous gen's opt.pt to warm-start AdamW state when compatible (auto-resets cleanly on arch/config/BN-refold mismatch or missing file)")
    ap.add_argument("--opt-warm-schedule", choices=("cosine", "constant", "onecycle"), default=None,
                    help="LR schedule when warm --opt-init state loads (s-era default: cosine)")
    ap.add_argument("--adam-no-decay-1d", action=argparse.BooleanOptionalAction, default=None, help="split AdamW param groups so 1D/0D params use weight_decay=0.0 while ndim>=2 weights use --wd (s-era default: True)")
    ap.add_argument("--swa-start", type=float, default=None, help="when in (0, 1), uniformly average trainable model weights over steps int(F*steps)..steps (s-era default: 0.5; legacy: 0.0)")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="when in (0, 1), bias-corrected EMA ema/(1-D^k) starting at step 1 (zero theta_init weight), swapped in before BN recal / holdout / export (0 = off; mutually exclusive with --swa-start)")
    ap.add_argument("--grad-clip", type=float, default=0.0, help="when > 0, clip global gradient norm per logical param group to this value before opt.step (0 = off)")
    ap.add_argument("--sh4-clamp", type=float, default=8.0, help="clamp argument of sinh in sh4_g to [-C, +C] (default 8.0 = legacy exact)")
    ap.add_argument("--holdout-every", type=int, default=20)
    ap.add_argument("--hash-holdout", action=argparse.BooleanOptionalAction, default=None, help="assign holdout membership deterministically via CRC32 of canonical board-state bytes across t2, t1, and t1e (s-era default: True)")
    ap.add_argument("--holdout-energy-max", type=int, default=None, help="cap held-out energy groups evaluated in holdout() via uniform strided subsample across gens (s-era default: 512; 0 = all)")
    ap.add_argument("--skip-holdout-before", action="store_true", help="skip the initial holdout() evaluation before training (saves ~10-25s/gen; holdout_before is recorded as null in meta.json)")
    ap.add_argument("--skip-fixed-holdout-before", action="store_true", help="skip the initial fixed_holdout evaluation before training (redundant when CHAIN=1 since g's before == g-1's after)")
    ap.add_argument("--fixed-holdout-dir", default=None, help="frozen never-trained data dir (with t1/, t2/, optional t1e/) evaluated after training without training on it; prints 'fixed_holdout after: <json>'")
    ap.add_argument("--export-only", action="store_true", help="export --t1/--init (or random weights) to --out")
    ap.add_argument(
        "--no-steps-export-onnx",
        action="store_true",
        help="skip exporting legacy steps-format value.onnx and value_sparse.onnx (saves ~11s/gen and ~27 MB/gen; lattice search/matches use tier1.onnx + tier2.onnx)",
    )
    ap.add_argument("--t2h-share", type=float, default=0.0, help="each tier-2 batch takes this fraction from harvested (t2h/) records and the rest from the others (0: uniform over all records)")
    ap.add_argument("--t2h-prior-q", type=float, default=0.0, help="harvested prior targets = softmax(kid q / TAU) over kids with value targets (0 = their visits)")
    ap.add_argument("--t2h-prior-temp", type=float, default=1.0, help="harvested prior targets = visits^(1/T)")
    ap.add_argument("--min-prior-share", type=float, default=0.05, help="refuse to train when fewer tier-2 records than this have prior targets (kid visits)")
    ap.add_argument("--t2h-drop-kids", action="store_true", help="ignore harvested (t2h/) kid targets (lattice-gen --harvest-kid-turns): node values only")
    ap.add_argument("--t2h-min-turns", type=int, default=0, help="harvested (t2h/) records only with at least this many turns behind their value (lattice-gen kid pad high byte)")
    ap.add_argument("--kid-rank-sub", default="", help="tier-2 records subdir (e.g. t2k, lattice-gen --kid-floor) whose kid targets train the kid values listwise (kid_rank_loss); its node values train too")
    ap.add_argument("--kid-rank-tau", type=float, default=0.1, help="kid_rank_loss temperature (as the search's value_prior_tau)")
    ap.add_argument("--kid-rank-weight", type=float, default=1.0)
    ap.add_argument("--kid-abs-weight", type=float, default=0.1, help="absolute BCE on the --kid-rank-sub kid targets (their level is noise-biased, their ranking is not)")
    ap.add_argument("--kid-rank-batch", type=int, default=256)
    ap.add_argument("--dump-preds", default="", help="diagnostic: save the starting net's node values and kid values on every tier-2 record (with their targets) to this .npz and exit")
    ap.add_argument("--average", nargs="+", default=None, help="net dirs: no training; --out gets the mean of their weights (net.pt, t2.pt), BatchNorm re-estimated on --data (--bn-recal) and the holdout reported")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cdf", action="store_true", help="also train a 64-output head on the trunk image (detached) for P(tier-1 target > (k + 0.5) / 64), saved as cdf.pt and continued from the --init net's directory")
    ap.add_argument("--cdf2", action="store_true", help="also train a per-child logit-normal head on the tier-2 block features (detached) for the children's value targets, saved as cdf2.pt (continued from beside --init)")
    ap.add_argument("--cdf-kind", choices=("bins", "sh4"), default="sh4", help="the --cdf head: 64 thresholds (cdf.pt) or 4 sinh-arcsinh scalars (cdf_sh4.pt)")
    ap.add_argument("--rank-head", action="store_true", help="also train the rank head (RankHead: the k-th best searched value below a node, k = 1..512, sh4) on records with .rank targets (t2r/), saved as rank.pt (continued from beside --init)")
    ap.add_argument("--cdf2-kind", choices=("ln", "sh4", "kth"), default="sh4", help="the --cdf2 head: logit-normal (cdf2.pt) or sinh-arcsinh (cdf2_sh4.pt)")
    ap.add_argument("--ckpt-every", type=int, default=250,
                    help="every this many steps, save the training state to --out/ckpt.pt; a rerun with the same --out and the same run "
                         "(data, archs, steps, seed) resumes from it; removed when training ends (0 = off)")
    ap.add_argument("--cdf-eval-every", type=int, default=20, help="early stopping for the --cdf/--cdf2 heads: every this many steps, their loss on held-out records; each keeps its best state of the run (the start included); 0 = off")
    ap.add_argument("--cdf-init", default="", help="cdf.pt to start the --cdf head from (default: beside --init)")
    ap.add_argument("--cdf-weight", type=float, default=1.0, help="the --cdf head's loss weight (it only trains the head)")
    ap.add_argument("--kth-dump", default="", help="with --cdf2-kind kth: after training, save the held-out kids' head outputs (a, b, c, d) and their .kth targets to this .npz")
    ap.add_argument("--cdf-lr", type=float, default=1e-3, help="the --cdf head's peak learning rate")
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto",
                    help="mixed precision on CUDA (auto: bf16 when supported else fp16; off on CPU); losses, holdout, and ONNX export stay fp32")
    ap.add_argument("--vram-frac", type=float, default=0.7, help="cap on this process's share of GPU memory (1 = none); a full 8 GB card preceded two host crashes. 0.75 let the caching allocator hold ~4.4 GB beside 3 matches (7.9 GB total, 2026-10-14). Peak allocated grows with children per energy group: 2.8 GB at 18/group (c4 widening), 3.77 GB at 36/group (c16; 0.45 OOMed), 4.46 GB at 49/group (gen 960, with expandable segments; it OOMed at 0.6 without them). Self-play waits for training and no new match chunk starts during it, so the card holds the learner plus at most one running match")
    return ap


def parse_learner_args(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.preset is None:
        is_s_era_invocation = bool(
            args.arb_roster and (args.spells_enabled or args.t1_split_global or args.generaling)
        )
        args.preset = "s-era" if is_s_era_invocation else "legacy"
    explicit = {k for k in S_ERA_LEARN_DEFAULTS if getattr(args, k) is not None}
    explicit_bn_recal = args.bn_recal is not None
    if args.bn_recal is None:
        args.bn_recal = 200
    defaults = S_ERA_LEARN_DEFAULTS if args.preset == "s-era" else LEGACY_LEARN_DEFAULTS
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    # Under s-era, when loading an existing checkpoint without explicit --norm, keep norm=None so
    # norm_of(...) auto-detects the checkpoint's normalization (e.g. fixup vs bn).
    if args.preset == "s-era" and "norm" not in explicit and (args.init or args.t1 or args.average):
        args.norm = None
    # When --bn-recal (> 0) or --bn-momentum is explicitly passed without explicit --freeze-bn,
    # auto-disable preset freeze_bn so explicit BN recalibration / momentum takes effect.
    if "freeze_bn" not in explicit and (
        (explicit_bn_recal and args.bn_recal > 0) or (args.bn_momentum is not None)
    ):
        args.freeze_bn = False
    # If --ema-decay > 0 was requested without explicit --swa-start, disable preset SWA cleanly.
    if args.ema_decay > 0.0 and "swa_start" not in explicit:
        args.swa_start = 0.0
    # Phase-0 offline distillation (--distill-teacher) uses teacher-energy scaling calibrated at energy_weight=1.0
    # unless explicitly overridden on CLI.
    if args.distill_teacher and "energy_weight" not in explicit:
        args.energy_weight = 1.0
    args._explicit_cli_flags = frozenset(explicit)
    return args


def main():
    args = parse_learner_args()
    print(f"learner preset: {args.preset}", flush=True)
    if not (0.0 <= args.outcome_weight <= 1.0):
        sys.exit(f"--outcome-weight must be in [0, 1], got {args.outcome_weight}")
    if (args.outcome_weight_min is None) != (args.outcome_weight_max is None):
        sys.exit("--outcome-weight-min and --outcome-weight-max must both be set or both omitted")
    use_ow_ramp = args.outcome_weight_min is not None
    if use_ow_ramp:
        if not (0.0 <= args.outcome_weight_min <= 1.0):
            sys.exit(f"--outcome-weight-min must be in [0, 1], got {args.outcome_weight_min}")
        if not (0.0 <= args.outcome_weight_max <= 1.0):
            sys.exit(f"--outcome-weight-max must be in [0, 1], got {args.outcome_weight_max}")
    if not (0.0 <= args.distill_weight <= 1.0):
        sys.exit(f"--distill-weight must be in [0, 1], got {args.distill_weight}")
    if args.pos_tf < 0:
        sys.exit(f"--pos-tf must be >= 0, got {args.pos_tf}")
    if args.energy_max_gens < 0:
        sys.exit(f"--energy-max-gens must be >= 0, got {args.energy_max_gens}")
    if args.energy_strat_top < 0:
        sys.exit(f"--energy-strat-top must be >= 0, got {args.energy_strat_top}")
    if args.energy_l2 < 0.0:
        sys.exit(f"--energy-l2 must be >= 0, got {args.energy_l2}")
    if args.energy_var_l2 < 0.0 or not math.isfinite(args.energy_var_l2):
        sys.exit(f"--energy-var-l2 must be finite and >= 0, got {args.energy_var_l2}")
    if args.gen_e_var_l2 < 0.0 or not math.isfinite(args.gen_e_var_l2):
        sys.exit(f"--gen-e-var-l2 must be finite and >= 0, got {args.gen_e_var_l2}")
    for _gflag, _gval in (
        ("--gen-v-scale", args.gen_v_scale),
        ("--gen-e-weight", args.gen_e_weight),
        ("--gen-e-dq-margin", args.gen_e_dq_margin),
        ("--gen-tw-weight", args.gen_tw_weight),
        ("--gen-outcome-weight", args.gen_outcome_weight),
        ("--techline-board-grad-scale", args.techline_board_grad_scale),
        ("--mlbd-weight", args.mlbd_weight),
    ):
        if _gval < 0.0 or not math.isfinite(_gval):
            sys.exit(f"{_gflag} must be finite and >= 0, got {_gval}")
    if not (0.0 <= args.energy_within_fate_weight <= 1.0):
        sys.exit(f"--energy-within-fate-weight must be in [0, 1], got {args.energy_within_fate_weight}")
    if args.energy_within_fate_dq < 0.0:
        sys.exit(f"--energy-within-fate-dq must be >= 0, got {args.energy_within_fate_dq}")
    if args.energy_wf_min_visits < 0:
        sys.exit(f"--energy-wf-min-visits must be >= 0, got {args.energy_wf_min_visits}")
    if args.t1_int_min_visits < 0:
        sys.exit(f"--t1-int-min-visits must be >= 0, got {args.t1_int_min_visits}")
    if args.energy_v0_distill_weight < 0.0 or not math.isfinite(args.energy_v0_distill_weight):
        sys.exit(f"--energy-v0-distill-weight must be finite and >= 0, got {args.energy_v0_distill_weight}")
    if args.energy_v0_tau <= 0.0 or not math.isfinite(args.energy_v0_tau):
        sys.exit(f"--energy-v0-tau must be finite and > 0, got {args.energy_v0_tau}")
    try:
        t2_stage_weights = parse_stage_weights(args.t2_stage_weights)
    except ValueError as e:
        sys.exit(str(e))
    try:
        t2_stage_tau = parse_stage_tau(args.t2_stage_tau)
    except ValueError as e:
        sys.exit(str(e))
    if args.t1_visit_n0 < 0.0:
        sys.exit(f"--t1-visit-n0 must be >= 0, got {args.t1_visit_n0}")
    if args.node_visit_n0 < 0.0:
        sys.exit(f"--node-visit-n0 must be >= 0, got {args.node_visit_n0}")
    if not (0.0 <= args.swa_start < 1.0):
        sys.exit(f"--swa-start must be in [0, 1), got {args.swa_start}")
    if not (0.0 <= args.ema_decay < 1.0):
        sys.exit(f"--ema-decay must be in [0, 1), got {args.ema_decay}")
    if args.swa_start > 0.0 and args.ema_decay > 0.0:
        sys.exit("cannot combine --swa-start and --ema-decay")
    if args.grad_clip < 0.0:
        sys.exit(f"--grad-clip must be >= 0, got {args.grad_clip}")
    if args.sh4_clamp <= 0.0:
        sys.exit(f"--sh4-clamp must be > 0, got {args.sh4_clamp}")
    if args.holdout_energy_max < 0:
        sys.exit(f"--holdout-energy-max must be >= 0, got {args.holdout_energy_max}")
    if args.bn_momentum is not None and (not math.isfinite(args.bn_momentum) or not (0.0 < args.bn_momentum <= 1.0)):
        sys.exit(f"--bn-momentum must be finite and in (0, 1], got {args.bn_momentum}")
    if args.fixed_holdout_dir is not None and not os.path.isdir(args.fixed_holdout_dir):
        sys.exit(f"--fixed-holdout-dir does not exist or is not a directory: {args.fixed_holdout_dir}")
    if args.arb_roster or args.t0:
        args.lview = True
    if args.kid_move_gather and not args.lview:
        sys.exit("--kid-move-gather requires --lview")
    if args.energy_target in ("value", "boltz_ver_neg") and args.energy_tau <= 0.0:
        sys.exit(f"--energy-tau must be > 0 with --energy-target {args.energy_target}, got {args.energy_tau}")
    globals().update(VALUE_LOSS=args.value_loss, MSE_SCALE=args.mse_scale, SH4_CLAMP=args.sh4_clamp)
    torch.manual_seed(args.seed)
    ENERGY_TARGET.update(
        kind=args.energy_target,
        tau=args.energy_tau,
        rng=np.random.default_rng(args.seed + 1337),
        strat_top=args.energy_strat_top,
        pair_rel=args.energy_pair_rel,
        l2=args.energy_l2,
        var_l2=args.energy_var_l2,
        within_fate_weight=args.energy_within_fate_weight,
        within_fate_dq=args.energy_within_fate_dq,
        within_fate_min_visits=args.energy_wf_min_visits,
        v0_distill_weight=args.energy_v0_distill_weight,
        v0_tau=args.energy_v0_tau,
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp_mode = args.amp
    if amp_mode == "auto":
        if dev == "cuda":
            amp_mode = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            amp_mode = "off"
    elif dev != "cuda" and amp_mode != "off":
        amp_mode = "off"
    use_amp = dev == "cuda" and amp_mode != "off"
    amp_dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"amp: {amp_mode} (tf32 enabled; losses/holdout/export fp32)")

    def amp_ctx():
        return torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp)

    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and amp_mode == "fp16"))

    def mem(stage):
        """LEARNER_MEM set: peak GPU memory since the previous stage."""
        if dev == "cuda" and os.environ.get("LEARNER_MEM"):
            g = 2**30
            print(f"mem {stage}: peak allocated {torch.cuda.max_memory_allocated() / g:.2f} GB, reserved {torch.cuda.max_memory_reserved() / g:.2f} GB", flush=True)
            torch.cuda.reset_peak_memory_stats()

    if dev == "cuda" and args.vram_frac < 1:
        # A hard cap: past it the allocator frees its cache, then fails
        # (out of memory) rather than filling the card.
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    os.makedirs(args.out, exist_ok=True)
    import minions_steps_learner as _sl
    avg_last_n1 = os.path.join(args.average[-1], "net.pt") if args.average else ""
    avg_last_t2 = os.path.join(args.average[-1], "t2.pt") if args.average else ""
    _sl.GPOOL = args.gpool or has_gpool(args.t1) or has_gpool(args.init) or has_gpool(avg_last_n1) or has_gpool(avg_last_t2)
    _sl.GPOOL_SE = args.gpool_se or has_gpool_se(args.t1) or has_gpool_se(args.init) or has_gpool_se(avg_last_n1) or has_gpool_se(avg_last_t2)
    _sl.NORM = args.norm or norm_of(args.t1 or args.init or avg_last_n1)
    hex_planes = args.hex_planes or has_hex_planes(args.t1) or has_hex_planes(avg_last_n1)
    t1_rich_head = args.t1_rich_head or has_t1_rich_head(args.t1) or has_t1_rich_head(avg_last_n1)
    pos_tf = args.pos_tf or pos_tf_of(args.t1) or pos_tf_of(avg_last_n1)
    vhead_res = args.vhead_res or has_vhead_res(args.init) or has_vhead_res(avg_last_t2)
    kid_move_gather = args.kid_move_gather or has_kid_move_gather(args.init) or has_kid_move_gather(avg_last_t2)
    kid_adv = args.kid_adv or has_kid_adv(args.init) or has_kid_adv(avg_last_t2)
    lview_v2 = bool(
        args.lview_v2
        or lview_v2_of(args.t1)
        or lview_v2_of(args.init)
        or (args.average and any(lview_v2_of(os.path.join(d, "net.pt")) for d in args.average))
    )
    arb_roster = bool(
        args.arb_roster
        or args.t0
        or has_arb_roster(args.t1)
        or has_arb_roster(args.init)
        or (args.average and any(has_arb_roster(d) for d in args.average))
    )
    if arb_roster:
        return _run_arb_roster_main(
            args, dev, amp_mode, use_amp, amp_ctx, scaler, mem, _sl,
            hex_planes, t1_rich_head, pos_tf, vhead_res, kid_move_gather, kid_adv,
            t2_stage_weights, use_ow_ramp, t2_stage_tau=t2_stage_tau,
        )
    explicit = getattr(args, "_explicit_cli_flags", frozenset())
    if t2_stage_tau is not None:
        sys.exit("--t2-stage-tau requires --arb-roster")
    if args.t1_int8:
        sys.exit("--t1-int8 requires --arb-roster")
    if args.t1_split_world and "t1_split_world" in explicit:
        sys.exit("--t1-split-world requires --arb-roster")
    if args.t1_split_global or args.distill_teacher or args.generaling:
        sys.exit("--t1-split-global / --distill-teacher / --generaling require --arb-roster")
    if args.n_scalars is not None:
        n_scalars = int(args.n_scalars)
    else:
        ckpt_paths = [p for p in (args.t1, args.init, avg_last_n1, avg_last_t2) if p]
        if ckpt_paths:
            n_scalars = max(n_scalars_of(p, default=N_SCALARS_S16) for p in ckpt_paths)
        else:
            n_scalars = N_SCALARS
    if args.lv_slots is not None:
        lv_slots = int(args.lv_slots)
    else:
        t2_ckpt_paths = [p for p in (args.init, avg_last_t2) if p]
        if t2_ckpt_paths:
            lv_slots = max(lv_slots_of(p, default=LV_SLOTS_V46) for p in t2_ckpt_paths)
        else:
            lv_slots = LV_SLOTS
    if _sl.NORM != "bn":
        print(f"normalization: {_sl.NORM} (no batch statistics{'' if _sl.NORM != 'onenorm' else ' but the trunk ends'})")
    if _sl.GPOOL:
        print("global pooling bias in every residual block")
    if _sl.GPOOL_SE:
        print("gpool-se multiplicative SE gate enabled in every residual block")
    if hex_planes:
        print("hex_planes enabled (3 static canonical geometry planes in PosNet.inputs)")
    if t1_rich_head:
        print("t1_rich_head enabled (Conv3x3Pool-style RichValueHead on PosNet)")
    if pos_tf > 0:
        print(f"pos_tf enabled ({pos_tf} zero-init HexBiasTfBlock(s) on PosNet)")
    if vhead_res:
        print("vhead_res enabled (zero-init residual Conv3x3Pool value branch on T2Net)")
    if kid_move_gather:
        print("kid_move_gather enabled (zero-init 16d Q(src).K(dst) MOVE_DEST gather on T2Net)")
    if kid_adv:
        print("kid_adv enabled (vlog anchored as sv[:,0].detach() + delta_kid)")
    if lview_v2:
        print("lview_v2 enabled (meta.json and lattice.json will carry lview_v2: true)")
    print(f"n_scalars: {n_scalars} (PosNet scalars={pos_scalars_for(n_scalars)}, T2Net scalars={n_scalars})")
    if args.lview:
        print(f"lv_slots: {lv_slots}")
    net1 = build_t1(args.t1_arch, hex_planes=hex_planes, rich_head=t1_rich_head, pos_tf=pos_tf, n_scalars=n_scalars).to(dev)
    if args.t1:
        sd = torch.load(args.t1, map_location=dev)
        if isinstance(net1, PosNet):
            sd = pos_from_res(sd, n_scalars=n_scalars)
        load_lenient(net1, sd, "tier 1", allow_fresh_head=t1_rich_head)
    trunk = Trunk(net1, update_unused_head_bn=not args.t1_trunk).to(dev)
    c_trunk = net1.stem[0].out_channels
    ch, blocks, heads = parse_arch(args.arch)
    ckpt_t2_ref = args.init or avg_last_t2
    if "energy_arch" in explicit:
        energy_arch = args.energy_arch or energy_arch_of(ckpt_t2_ref)
    elif ckpt_t2_ref:
        energy_arch = energy_arch_of(ckpt_t2_ref)
    else:
        energy_arch = args.energy_arch or "orig"
    if args.lview and energy_arch != "orig":
        print(f"energy_arch: {energy_arch}")
    t2 = T2Net(
        c_trunk, ch, blocks, args.lview, heads,
        energy_arch=energy_arch, vhead_res=vhead_res, kid_move_gather=kid_move_gather, kid_adv=kid_adv,
        n_scalars=n_scalars, lv_slots=lv_slots,
    ).to(dev)
    fresh_ehead = args.lview and not bool(args.init) and not bool(args.average)
    if args.init:
        fresh_ehead = load_lenient(t2, translate_t2(torch.load(args.init, map_location=dev), args.lview, c_trunk=c_trunk, n_scalars=n_scalars, lv_slots=lv_slots), "tier 2", allow_fresh_ehead=args.lview)
        if kid_adv and not has_kid_adv(args.init):
            print("tier 2: --kid-adv warm-start from non-kid-adv checkpoint (step-0 kid.v baseline shifts until fine-tuned)")
    if lview_v2:
        if args.t1 and not lview_v2_of(args.t1) and hasattr(net1, "stem"):
            z1 = zero_v2_dead_channels(net1=net1)
            mx = max(z1["net1_norm_before"].values())
            print(f"lview_v2 guard: zeroed V1-dead net1 stem columns {z1['net1_cols']} from non-v2 checkpoint {args.t1} (before max norm {mx:.4f} -> 0.0)")
        if args.init and not lview_v2_of(args.init):
            z2 = zero_v2_dead_channels(t2=t2, c_trunk=c_trunk)
            mx = max(z2["t2_norm_before"].values())
            print(f"lview_v2 guard: zeroed V1-dead t2 inp columns {z2['t2_cols']} from non-v2 checkpoint {args.init} (before max norm {mx:.4f} -> 0.0)")
    v1net = RootValue(trunk, t2, args.t1_node) if (args.t1_from_t2 or args.lview) and not args.t1_trunk else net1
    # --t1-node: the position-value output learns the tier-1 targets too
    # (beside the node value at the root, which tier 1 reads).
    pvnet = RootValue(trunk, t2) if args.lview and args.t1_node and not args.t1_trunk else None
    cdf2 = None
    cdf2_file = {"ln": "cdf2.pt", "sh4": "cdf2_sh4.pt", "kth": "cdf2_kth.pt"}[args.cdf2_kind]
    if args.cdf2:
        cdf2 = Cdf2Head(ch, t2.slots, args.cdf2_kind).to(dev)
        src2 = os.path.join(os.path.dirname(args.init), cdf2_file) if args.init else ""
        if src2 and os.path.exists(src2):
            cdf2.load_state_dict(torch.load(src2, map_location=dev))
            print(f"cdf2 head from {src2}")
        else:
            print("cdf2 head from scratch")
    rank = None
    if args.rank_head:
        rank = RankHead(ch).to(dev)
        srcr = os.path.join(os.path.dirname(args.init), "rank.pt") if args.init else ""
        if srcr and os.path.exists(srcr):
            rank.load_state_dict(torch.load(srcr, map_location=dev))
            print(f"rank head from {srcr}")
        else:
            print("rank head from scratch")
    cdf = None
    cdf_file = "cdf.pt" if args.cdf_kind == "bins" else "cdf_sh4.pt"
    if args.cdf:
        cdf = CdfHead(trunk.net.stem[0].out_channels, args.cdf_kind).to(dev)
        src = args.cdf_init or (os.path.join(os.path.dirname(args.init), cdf_file) if args.init else "")
        if src and os.path.exists(src):
            cdf.load_state_dict(torch.load(src, map_location=dev))
            print(f"cdf head from {src}")
        else:
            print("cdf head from scratch")
            cdf.fresh = True

    opt_save_info = None
    opt_warm_loaded = False
    opt_sched_name = ""

    def save(meta):
        torch.save(net1.state_dict(), os.path.join(args.out, "net.pt"))
        torch.save(t2.state_dict(), os.path.join(args.out, "t2.pt"))
        if opt_save_info is not None:
            opt_, compat_ = opt_save_info
            compat_out = dict(compat_)
            compat_out["bn_stats_crc"] = _bn_stats_crc(net1, t2)
            torch.save({"compat": compat_out, "state_dict": opt_.state_dict()}, os.path.join(args.out, "opt.pt"))
        if cdf is not None:
            torch.save(cdf.state_dict(), os.path.join(args.out, cdf_file))
        if cdf2 is not None:
            torch.save(cdf2.state_dict(), os.path.join(args.out, cdf2_file))
        if rank is not None:
            torch.save(rank.state_dict(), os.path.join(args.out, "rank.pt"))
        export_onnx(trunk, t2, args.out, dev, args.value_prior_tau, args.t1_from_t2, args.t1_node, args.t1_trunk, lview_v2=lview_v2, n_scalars=n_scalars, lv_slots=lv_slots)
        # The tier-1 net alone, as a steps value net (legacy steps-match / MONEY_PROBE_STEPS=1).
        if not args.no_steps_export_onnx:
            steps_export_onnx(net1, args.out, dev, n_scalars=n_scalars)
        extra_meta = {}
        if lview_v2:
            extra_meta["lview_v2"] = True
        if args.t1_trunk:
            extra_meta["t1_trunk"] = True
        if args.t1_node:
            extra_meta["t1_node"] = True
        if _sl.GPOOL:
            extra_meta["gpool"] = True
        if _sl.GPOOL_SE:
            extra_meta["gpool_se"] = True
        if hex_planes:
            extra_meta["hex_planes"] = True
        if t1_rich_head:
            extra_meta["t1_rich_head"] = True
        if pos_tf > 0:
            extra_meta["pos_tf"] = pos_tf
        if vhead_res:
            extra_meta["vhead_res"] = True
        if kid_move_gather:
            extra_meta["kid_move_gather"] = True
        if kid_adv:
            extra_meta["kid_adv"] = True
        if args.distill_t1:
            extra_meta["distill_t1"] = args.distill_t1
            extra_meta["distill_weight"] = args.distill_weight
        if args.lview:
            extra_meta["lv_slots"] = lv_slots
            extra_meta["energy_target"] = args.energy_target
            extra_meta["energy_tau"] = args.energy_tau
            extra_meta["energy_arch"] = energy_arch
            extra_meta["energy_detach"] = args.energy_detach
            if args.energy_max_gens > 0:
                extra_meta["energy_max_gens"] = args.energy_max_gens
            if args.energy_strat_top > 0:
                extra_meta["energy_strat_top"] = args.energy_strat_top
            if args.energy_pair_rel:
                extra_meta["energy_pair_rel"] = True
            if args.energy_within_fate_weight > 0.0:
                extra_meta["energy_within_fate_weight"] = args.energy_within_fate_weight
                extra_meta["energy_within_fate_dq"] = args.energy_within_fate_dq
                if args.energy_wf_min_visits > 0:
                    extra_meta["energy_wf_min_visits"] = args.energy_wf_min_visits
            if args.energy_v0_distill_weight > 0.0:
                extra_meta["energy_v0_distill_weight"] = args.energy_v0_distill_weight
                extra_meta["energy_v0_tau"] = args.energy_v0_tau
            if args.energy_l2 > 0.0:
                extra_meta["energy_l2"] = args.energy_l2
            if args.energy_var_l2 > 0.0:
                extra_meta["energy_var_l2"] = args.energy_var_l2
        if args.t1_int_min_visits > 0:
            extra_meta["t1_int_min_visits"] = args.t1_int_min_visits
        if args.t2_per_record_norm:
            extra_meta["t2_per_record_norm"] = True
        if t2_stage_weights is not None:
            extra_meta["t2_stage_weights"] = list(t2_stage_weights[:3])
        if args.hash_holdout:
            extra_meta["hash_holdout"] = True
        if args.holdout_energy_max > 0:
            extra_meta["holdout_energy_max"] = args.holdout_energy_max
        if args.skip_holdout_before:
            extra_meta["skip_holdout_before"] = True
        if args.bn_momentum is not None:
            extra_meta["bn_momentum"] = args.bn_momentum
        if args.fixed_holdout_dir is not None:
            extra_meta["fixed_holdout_dir"] = args.fixed_holdout_dir
        if args.t1_visit_n0 > 0.0:
            extra_meta["t1_visit_n0"] = args.t1_visit_n0
        if args.node_visit_n0 > 0.0:
            extra_meta["node_visit_n0"] = args.node_visit_n0
        if args.swa_start > 0.0:
            extra_meta["swa_start"] = args.swa_start
        if args.ema_decay > 0.0:
            extra_meta["ema_decay"] = args.ema_decay
        if args.grad_clip > 0.0:
            extra_meta["grad_clip"] = args.grad_clip
        if args.adam_no_decay_1d:
            extra_meta["adam_no_decay_1d"] = True
        if args.opt_init:
            extra_meta["opt_init"] = args.opt_init
            extra_meta["opt_warm_loaded"] = opt_warm_loaded
        if opt_sched_name:
            extra_meta["opt_schedule"] = opt_sched_name
        if args.sh4_clamp != 8.0:
            extra_meta["sh4_clamp"] = args.sh4_clamp
        if args.outcome_discount:
            extra_meta["outcome_discount"] = True
        if use_ow_ramp:
            extra_meta["outcome_weight_min"] = args.outcome_weight_min
            extra_meta["outcome_weight_max"] = args.outcome_weight_max
        if use_amp:
            extra_meta["amp"] = amp_mode
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(
                meta | {"t1_arch": args.t1_arch, "arch": args.arch, "t1_from_t2": args.t1_from_t2, "lview": args.lview, "norm": _sl.NORM, "sparse_planes": SPARSE_PLANES, "n_scalars": n_scalars} | extra_meta,
                f,
                indent=1,
            )

    if args.export_only:
        save({"t1": args.t1, "init": args.init, "export_only": True})
        print(f"exported to {args.out}")
        return
    t0 = time.time()
    tm = json.load(open(os.path.join(args.teacher, "meta.json"))) if args.teacher else {}
    lv_teacher = bool(tm.get("lview"))
    if args.teacher and not lv_teacher:
        recs, kids, old = load_t2(args.data, old=True, n_scalars=n_scalars)
    else:
        recs, kids = load_t2(args.data, sub=args.t2_sub, min_turns=args.t2h_min_turns, drop_t2h_kids=args.t2h_drop_kids, n_scalars=n_scalars)
    t2_origin = list(LOAD_T2_ORIGIN)
    harvested = torch.from_numpy(LOAD_T2_HARVESTED.copy()) if len(LOAD_T2_HARVESTED) == len(recs) else torch.zeros(len(recs), dtype=torch.bool)
    if args.t2h_prior_q > 0 or args.t2h_prior_temp != 1.0:
        # Harvested (t2h/) prior targets rewritten (2026-10-26: their tier-1-visits-below targets are peaked -- 2.0
        # visited kids per cell vs 4.4 in rooted records -- and training on them degraded the prior): with
        # --t2h-prior-q TAU, softmax(q / TAU) over the kids with value targets (their deep max-backup values); else
        # visits^(1 / --t2h-prior-temp). Cells with fewer than 2 such kids get no target.
        kids = kids.copy()
        hk = np.repeat(LOAD_T2_HARVESTED[: len(recs)], recs["kids"].astype(np.int64))
        cellkey = np.repeat(np.arange(len(recs), dtype=np.int64), recs["kids"].astype(np.int64)) * 256 + kids["cell"].astype(np.int64)
        _, inv = np.unique(cellkey, return_inverse=True)
        if args.t2h_prior_q > 0:
            ok = hk & (kids["q"] >= 0)
            qmax = np.full(inv.max() + 1, -np.inf)
            np.maximum.at(qmax, inv[ok], kids["q"][ok])
            w = np.where(ok, np.exp((kids["q"] - qmax[inv]) / args.t2h_prior_q), 0.0)
        else:
            ok = hk & (kids["n"] > 0)
            w = np.where(ok, np.power(np.maximum(kids["n"], 0), 1.0 / args.t2h_prior_temp), 0.0)
        cnt = np.bincount(inv, weights=ok.astype(float))
        w = np.where(cnt[inv] >= 2, w, 0.0)
        kids["n"] = np.where(hk, w * 1000.0, kids["n"]).astype(np.float32)
        print(f"t2h prior targets rewritten ({'q tau ' + str(args.t2h_prior_q) if args.t2h_prior_q > 0 else 'visit temp ' + str(args.t2h_prior_temp)}): "
              f"{int(((w > 0) & hk).sum())} harvested kids with targets")
    # Records with prior targets (any kid visits). 2026-10-26: the exclusive large-tree chain had 0.35% (harvested
    # kids carried no visits), so ~2 records per batch trained the tier-2 prior and one round broke the net.
    nk_ = recs["kids"].astype(np.int64)
    if len(recs):
        nz = kids["n"] > 0
        cs = np.empty(len(nz) + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(nz, out=cs[1:])
        end = np.cumsum(nk_)
        has_prior = (cs[end] - cs[end - nk_]) > 0
    else:
        has_prior = np.zeros(0, bool)
    prior_share = float(has_prior.mean()) if len(recs) else 0.0
    print(f"tier-2 records with prior targets: {has_prior.sum()} of {len(recs)} ({prior_share:.1%})")
    if prior_share < args.min_prior_share and not args.teacher:
        sys.exit(f"only {prior_share:.2%} of tier-2 records have prior targets (< --min-prior-share {args.min_prior_share}): "
                 "the prior would train on a handful of records per batch")
    ds = T2Set(recs, kids, dev, args.all_visit_targets, t2.slots)
    ds.ranks = None
    ds.kth = None
    if LOAD_T2_KTH is not None and len(LOAD_T2_KTH) == len(kids):
        ds.kth = torch.from_numpy(LOAD_T2_KTH).to(dev)
        print(f"k-th birth targets: {int((~np.isnan(LOAD_T2_KTH[:, 0, 0])).sum())} of {len(kids)} kids, mean births {float((~np.isnan(LOAD_T2_KTH[:, :, 0])).sum(1).mean()):.2f}")
    elif args.cdf2 and args.cdf2_kind == "kth":
        sys.exit("--cdf2-kind kth: no .kth targets in the data (lattice-gen --kth-cdf writes them in t2c/)")
    if LOAD_T2_RANKS is not None and len(LOAD_T2_RANKS) == len(recs):
        ds.ranks = torch.from_numpy(LOAD_T2_RANKS).to(dev)
        print(f"rank targets: {int((~np.isnan(LOAD_T2_RANKS[:, 0])).sum())} records, mean turns {float((~np.isnan(LOAD_T2_RANKS)).sum(1).mean()):.1f}")
    elif rank is not None:
        sys.exit("--rank-head: no .rank targets in the data (lattice-gen --rank-visits writes them in t2r/)")
    tv1 = None
    if lv_teacher:
        # Same view: no side files. Tier 1 (turn-start values, the t1 records) matches the teacher's own tier 1.
        t_trunk, tt2, tv1, t_info = load_teacher_models(args.teacher, dev, need_t2=True, tag="teacher")
        ds.teacher = (t_trunk, tt2)
        ds.teacher_lview = True
        print(
            f"teacher (lview) from {args.teacher}: t1_arch={t_info['t1_arch']} arch={t_info['arch']} "
            f"t1_trunk={t_info['t1_trunk']} t1_node={t_info['t1_node']} lview_v2={t_info['lview_v2']}"
        )
    elif args.teacher:
        ds.set_old(old, dev)
        del old
        t_trunk, tt2, _, _ = load_teacher_models(args.teacher, dev, need_t2=True, tag="teacher")
        assert tm.get("t1_from_t2"), "teacher's tier-1 value must be its tier-2 root value"
        ds.teacher = (t_trunk, tt2)
    distill_tv1 = None
    if args.distill_t1:
        distill_tv1, dt_info = load_t1_teacher(args.distill_t1, dev)
        print(
            f"distill_t1 teacher from {args.distill_t1}: t1_arch={dt_info['t1_arch']} arch={dt_info['arch']} "
            f"t1_trunk={dt_info['t1_trunk']} t1_node={dt_info['t1_node']} lview_v2={dt_info['lview_v2']} weight={args.distill_weight}"
        )
    if args.lview:
        e_dirs, e_elig = select_energy_dirs(args.data, args.energy_max_gens)
        es, e_group_dirs, e_keep_g = ESet.from_dirs(e_dirs, dev, min_visits=args.energy_min_group_visits, n_scalars=n_scalars)
    else:
        e_dirs, e_elig, e_group_dirs, e_keep_g = [], [], [], None
        es = None
    hoe_cpu = tre_cpu = None
    if es is not None:
        eg_cpu = torch.arange(es.n, dtype=torch.int64)
        if args.hash_holdout:
            e_act, e_cnt, e_scal = es.root_board_state_cpu()
            hoe_mask_np = board_state_holdout_mask(e_act, e_cnt, e_scal, args.holdout_every)
            assert len(hoe_mask_np) == es.n, (len(hoe_mask_np), es.n)
            hoe_mask_cpu = torch.from_numpy(hoe_mask_np)
            hoe_cpu, tre_cpu = eg_cpu[hoe_mask_cpu], eg_cpu[~hoe_mask_cpu]
        else:
            hoe_cpu, tre_cpu = eg_cpu[eg_cpu % args.holdout_every == 0], eg_cpu[eg_cpu % args.holdout_every != 0]
        hoe, tre = hoe_cpu.to(dev), tre_cpu.to(dev)
        dir_note = f" from newest {len(e_dirs)}/{len(e_elig)} t1e dirs" if args.energy_max_gens > 0 else ""
        print(f"energy: {es.n} groups, {len(es.child)} children ({len(es.child) / max(es.n, 1):.1f}/group){dir_note}")
    ds.min_support = args.min_cell_support
    ds.per_record_norm = args.t2_per_record_norm
    ds.stage_weights = t2_stage_weights
    if args.t2_per_record_norm or t2_stage_weights is not None:
        print(f"t2 loss norm: per_record={args.t2_per_record_norm} stage_weights={t2_stage_weights[:3] if t2_stage_weights is not None else 'uniform'} min_cell_support={args.min_cell_support}")
    if args.lview and args.energy_within_fate_weight > 0.0:
        wf_mv_note = f" min_visits={args.energy_wf_min_visits}" if args.energy_wf_min_visits > 0 else ""
        print(f"energy within_fate: weight={args.energy_within_fate_weight} dq={args.energy_within_fate_dq}{wf_mv_note} (target={args.energy_target}, pair_rel={args.energy_pair_rel})")
    dsk = None
    hok = None
    if args.kid_rank_sub:
        krecs, kkids = load_t2(args.data, sub=args.kid_rank_sub, n_scalars=n_scalars)
        dsk_origin = list(LOAD_T2_ORIGIN)
        dsk = T2Set(krecs, kkids, dev, args.all_visit_targets, t2.slots)
        ik = torch.arange(dsk.n, device=dev)
        if args.hash_holdout:
            hok_mask = torch.from_numpy(board_state_holdout_mask(krecs["ract"], krecs["rn"], krecs["rscal"], args.holdout_every)).to(dev)
            assert len(hok_mask) == dsk.n, (len(hok_mask), dsk.n)
            hok, trk = ik[hok_mask], ik[~hok_mask]
        else:
            hok, trk = ik[ik % args.holdout_every == 0], ik[ik % args.holdout_every != 0]
        print(f"kid rank ({args.kid_rank_sub}): {dsk.n} records, {len(kkids)} kids, {dsk.kqok_frac:.3f} with targets")
    all_idx = torch.arange(ds.n, device=dev)
    if args.hash_holdout:
        ho_mask = torch.from_numpy(board_state_holdout_mask(recs["ract"], recs["rn"], recs["rscal"], args.holdout_every)).to(dev)
        assert len(ho_mask) == ds.n, (len(ho_mask), ds.n)
    else:
        ho_mask = (all_idx % args.holdout_every) == 0
    ho, tr = all_idx[ho_mask], all_idx[~ho_mask]
    hv = harvested.to(dev)
    tr_h, tr_o = tr[hv[tr]], tr[~hv[tr]]
    if args.t2h_share > 0:
        print(f"t2h share {args.t2h_share}: {len(tr_h)} harvested / {len(tr_o)} other train records")

    def t2_batch():
        """A tier-2 batch: uniform over the train records, or with --t2h-share that fraction from harvested
        (t2h/) records and the rest from the others, whatever their counts."""
        if args.t2h_share > 0 and len(tr_h) and len(tr_o):
            nh = int(round(args.batch * args.t2h_share))
            return torch.cat([tr_h[torch.randint(len(tr_h), (nh,), device=dev)], tr_o[torch.randint(len(tr_o), (args.batch - nh,), device=dev)]])
        return tr[torch.randint(len(tr), (args.batch,), device=dev)]
    r1, _, nf1 = load_chunks([os.path.join(d, "t1") for d in args.data], n_scalars=n_scalars)
    keep = turn_records(r1)
    if args.t1_int_min_visits > 0 and len(r1):
        n_turn = int(keep.sum())
        keep &= ((r1["outcome"] & 3) != 0) | (r1["visits"] >= args.t1_int_min_visits)
        print(f"t1_int_min_visits={args.t1_int_min_visits}: kept {int(keep.sum())}/{n_turn} turn-start T1 records (dropped {n_turn - int(keep.sum())} shallow outcome==0 interior records)")
    print(f"t1: {len(r1)} records, {keep.sum()} turn starts kept")
    r1 = r1[keep]
    t1_ho_mask_np = board_state_holdout_mask(r1["active"], r1["n_active"], r1["scalars"], args.holdout_every) if args.hash_holdout else None
    xs1 = SparseSet(r1, dev)
    ys1 = torch.from_numpy(r1["target"].astype(np.float32)).to(dev)
    # Unified stepsp::outcome_code at offset 14 (REC_DTYPE "outcome"): bits 0-1 encode
    # 0 = unknown/legacy/unfinished, 1 = loss (0.0), 2 = draw (0.5), 3 = win (1.0),
    # bits 2-15 encode turns from record turn to game end (--outcome-discount -> steps.rs terminal_value).
    out1_np, has_out1_np = outcome_value_discounted(r1) if args.outcome_discount else _sl.outcome_value(r1)
    has_out1 = torch.from_numpy(has_out1_np).to(dev)
    out1 = torch.from_numpy(out1_np).to(dev)
    vis1 = torch.from_numpy(r1["visits"].astype(np.float32)).to(dev)
    turn1 = torch.from_numpy(r1["turn"].astype(np.float32)).to(dev)
    ow_active = (
        (args.outcome_weight_min > 0.0 or args.outcome_weight_max > 0.0)
        if use_ow_ramp
        else (args.outcome_weight > 0.0)
    )
    is_fast_out = (vis1 == 0) & has_out1
    has_fast_vis = bool((vis1 == 0).any().item())
    n_fast_out = int(is_fast_out.sum().item()) if has_fast_vis else 0
    if bool(has_out1.any()) or ow_active:
        n_out = int(has_out1.sum().item())
        disc_note = ", discounted z_d" if args.outcome_discount else ""
        fv_note = f", incl. {n_fast_out} fast-PCR vis=0" if n_fast_out else ""
        ow_desc = (
            f"outcome_weight={args.outcome_weight_min}..{args.outcome_weight_max} (turn-ramped)"
            if use_ow_ramp
            else f"outcome_weight={args.outcome_weight}"
        )
        print(f"t1 outcomes: {n_out} of {len(r1)} records ({n_out / max(len(r1), 1):.1%}) carry real game outcomes ({ow_desc}{disc_note}{fv_note})")
    if cdf is not None and cdf.kind == "sh4" and getattr(cdf, "fresh", False) and len(ys1):
        # A new sh4 head starts at the searched targets' logit mean and spread (excluding vis1 == 0 fast-PCR rows).
        ys1_cdf = ys1[vis1 > 0] if has_fast_vis else ys1
        if len(ys1_cdf):
            z = torch.logit(ys1_cdf.clamp(1e-4, 1 - 1e-4))
            with torch.no_grad():
                cdf.fc2.bias.copy_(torch.tensor([z.mean().item(), z.std().log().item(), 0.0, 0.0], device=dev))
    i1 = torch.arange(len(r1), device=dev)
    if args.hash_holdout:
        ho1_mask = torch.from_numpy(t1_ho_mask_np).to(dev)
        assert len(ho1_mask) == len(r1), (len(ho1_mask), len(r1))
        ho1, tr1 = i1[ho1_mask], i1[~ho1_mask]
        e_note = f", t1e {len(hoe_cpu)}/{es.n} ({len(hoe_cpu) / max(es.n, 1):.2%})" if es is not None else ""
        print(f"hash-holdout: t2 {len(ho)}/{ds.n} ({len(ho) / max(ds.n, 1):.2%}), t1 {len(ho1)}/{len(r1)} ({len(ho1) / max(len(r1), 1):.2%}){e_note}")
    else:
        ho1, tr1 = i1[i1 % args.holdout_every == 0], i1[i1 % args.holdout_every != 0]
    if has_fast_vis:
        min_v = max(args.t1_min_visits, 1)
        tr1_keep = (vis1[tr1] >= min_v) | (is_fast_out[tr1] if ow_active else False)
        tr1 = tr1[tr1_keep]
        if args.t1_min_visits:
            n_fv_tr = int(is_fast_out[tr1].sum().item())
            extra = f" (+ {n_fv_tr} fast-PCR outcome rows)" if n_fv_tr else ""
            print(f"t1: training on {len(tr1)} targets with at least {args.t1_min_visits} visits{extra}")
    elif args.t1_min_visits:
        tr1 = tr1[vis1[tr1] >= args.t1_min_visits]
        print(f"t1: training on {len(tr1)} targets with at least {args.t1_min_visits} visits")
    ho1_search = ho1[vis1[ho1] > 0] if has_fast_vis else ho1
    ho1r = ho1[(vis1[ho1] >= args.t1_root_visits) & (vis1[ho1] > 0)] if has_fast_vis else ho1[vis1[ho1] >= args.t1_root_visits]
    r1_stat = r1[r1["visits"] > 0] if has_fast_vis else r1
    print(
        f"t2: {ds.n} records ({len(kids)} kids, {len(kids) / max(ds.n, 1):.1f}/record), {len(tr)} train; "
        f"t1: {len(r1)} records ({nf1} chunks, visits median {int(np.median(r1_stat['visits'])) if len(r1_stat) else 0}), "
        f"target mean {r1_stat['target'].mean() if len(r1_stat) else 0.0:.3f} std {r1_stat['target'].std() if len(r1_stat) else 0.0:.3f}; load {time.time() - t0:.0f}s"
    )
    print("t2 stages:", np.bincount(ds.stage, minlength=8).tolist())
    print(
        f"value targets: {ds.qok.float().mean().item():.3f} of records, "
        f"{ds.kqok_frac:.3f} of kids (sink-return records {(recs['sink'] == 1).mean():.3f})"
    )

    def _val_metrics_sum(logit, y):
        logit, y = logit.float(), y.float()
        bce = F.binary_cross_entropy_with_logits(logit, y, reduction="sum")
        yc = y.clamp(1e-6, 1 - 1e-6)
        ent = -(yc * yc.log() + (1 - yc) * (1 - yc).log()).sum()
        mse = (torch.sigmoid(logit) - y).pow(2).sum()
        return bce.item(), (bce - ent).item(), mse.item()

    def holdout(
        ds=ds, ho=ho,
        xs1=xs1, ys1=ys1, vis1=vis1, out1=out1, has_out1=has_out1,
        has_fast_vis=has_fast_vis, n_fast_out=n_fast_out, ho1=ho1, ho1_search=ho1_search,
        es=es, hoe_cpu=hoe_cpu, dsk=dsk, hok=hok,
    ):
        # Single-pass fp32 holdout: computes BCE, BCE-excess, and raw MSE for T2/T1/node,
        # plus pvnet, root/outcome T1 subsets, cdf, cdf2, and energy loss + sharpness in ONE pass
        # over ho / ho1 / hoe (eliminating 3x ho, 7x ho1, and 2x hoe redundant forward passes).
        mods_ = list(trunk.modules()) + list(t2.modules())
        modes = [m.training for m in mods_]
        trunk.eval()
        t2.eval()
        ex = {}
        try:
            with torch.no_grad(), _fp32():
                # 1. Single pass over T2 holdout `ho`
                prior_sum = h_sum = 0.0
                n_rec = 0
                val_bce = val_exc = val_mse = 0.0
                node_bce = node_exc = node_mse = 0.0
                n_val = n_node = 0
                c2s = np.zeros(3)
                log_stage_ho = args.t2_per_record_norm or (t2_stage_weights is not None)
                st_p_exc = np.zeros(3, dtype=np.float64)
                st_p_cnt = np.zeros(3, dtype=np.float64)
                st_v_mse = np.zeros(3, dtype=np.float64)
                st_v_cnt = np.zeros(3, dtype=np.float64)
                teach = getattr(ds, "teacher", None)
                teach_lv = getattr(ds, "teacher_lview", False)
                for i in range(0, len(ho), 4096):
                    b = ho[i : i + 4096]
                    nb = len(b)
                    rx = ds.rx(b)
                    nx = ds.nx(b)
                    with amp_ctx():
                        h = trunk.forward_trunk(rx)
                        logit, vlog, v, _ = t2(h, nx)
                    rec_of, kid = ds.batch(b)
                    flat = ds.kflat[kid].long()
                    lg = logit[rec_of, flat].float()
                    vl = vlog[rec_of, flat].float()
                    v = v.float()
                    group = rec_of * CELLS + ds.kcell[kid].long()
                    ng = nb * CELLS
                    lp = group_log_softmax(lg, group, ng)
                    if teach is not None and teach_lv:
                        tt, tt2 = teach
                        with amp_ctx():
                            th = tt.forward_trunk(rx) if hasattr(tt, "forward_trunk") else tt(rx)[0]
                            tlog, tvlog, tv, _ = tt2(th, nx)
                        tl, tvl = _lview_teacher_targets(tlog, tvlog, rec_of, ds.kcell[kid].long(), flat, ds.slots, tt2.slots)
                        tp = torch.exp(group_log_softmax(tl, group, ng))
                        tkv = torch.sigmoid(tvl)
                        tnv = torch.sigmoid(tv.float())
                        n_cells = (torch.zeros(ng, device=lg.device).index_add_(0, group, torch.ones_like(tp)) > 0).sum().clamp(min=1)
                        h_t = -(tp * torch.log(tp.clamp(min=1e-9))).sum() / n_cells
                        l_prior = -(tp * lp).sum() / n_cells
                        prior_sum += l_prior.item() * nb
                        h_sum += h_t.item() * nb
                        n_rec += nb
                        if len(kid):
                            vb, ve, vm = _val_metrics_sum(vl, tkv)
                            val_bce += vb
                            val_exc += ve
                            val_mse += vm
                            n_val += len(kid)
                        if nb:
                            nb_, ne_, nm_ = _val_metrics_sum(v, tnv)
                            node_bce += nb_
                            node_exc += ne_
                            node_mse += nm_
                            n_node += nb
                    elif teach is not None:
                        tt, tt2 = teach
                        orx = ds.orx(b)
                        with amp_ctx():
                            th = tt.forward_trunk(orx) if hasattr(tt, "forward_trunk") else tt(orx)[0]
                            tlog, tvlog, tv, _ = tt2(th, ds.onx(b))
                        tl, tvl = _old_teacher_targets(tlog, tvlog, rec_of, ds.kcell[kid].long(), ds.kslot_old[kid].long())
                        tp = torch.exp(group_log_softmax(tl, group, ng))
                        tkv = torch.sigmoid(tvl)
                        tnv = torch.sigmoid(tv.float())
                        n_cells = (torch.zeros(ng, device=lg.device).index_add_(0, group, torch.ones_like(tl)) > 0).sum().clamp(min=1)
                        h_t = -(tp * torch.log(tp.clamp(min=1e-9))).sum() / n_cells
                        l_prior = -(tp * lp).sum() / n_cells
                        prior_sum += l_prior.item() * nb
                        h_sum += h_t.item() * nb
                        n_rec += nb
                        if len(kid):
                            vb, ve, vm = _val_metrics_sum(vl, tkv)
                            val_bce += vb
                            val_exc += ve
                            val_mse += vm
                            n_val += len(kid)
                        if nb:
                            nb_, ne_, nm_ = _val_metrics_sum(v, tnv)
                            node_bce += nb_
                            node_exc += ne_
                            node_mse += nm_
                            n_node += nb
                    else:
                        kn = ds.kn[kid]
                        tot = torch.zeros(ng, device=lg.device).index_add_(0, group, kn)
                        tgt = kn / tot[group].clamp(min=1e-9)
                        supp = torch.zeros(ng, device=lg.device).index_add_(0, group, (kn > 0).float())
                        cell_ok = (tot > 0) & (supp >= getattr(ds, "min_support", 1))
                        tgt = tgt * cell_ok[group]
                        n_cells = cell_ok.sum().clamp(min=1)
                        l_prior = -(tgt * lp).sum() / n_cells
                        h_tgt = -(tgt * torch.log(tgt.clamp(min=1e-9))).sum() / n_cells
                        prior_sum += l_prior.item() * nb
                        h_sum += h_tgt.item() * nb
                        n_rec += nb
                        km, qm = ds.kqok[kid], ds.qok[b]
                        kq = ds.kq[kid]
                        nk = int(km.sum().item())
                        nq = int(qm.sum().item())
                        if nk > 0:
                            vb, ve, vm = _val_metrics_sum(vl[km], kq[km])
                            val_bce += vb
                            val_exc += ve
                            val_mse += vm
                            n_val += nk
                        if nq > 0:
                            nb_, ne_, nm_ = _val_metrics_sum(v[qm], ds.q[b][qm])
                            node_bce += nb_
                            node_exc += ne_
                            node_mse += nm_
                            n_node += nq
                        if log_stage_ho:
                            st_b = ds.stage_t[b].long()
                            rec_ce_h = torch.zeros(nb, device=lg.device, dtype=torch.float32).index_add_(
                                0, rec_of, -(tgt * (lp - torch.log(tgt.clamp(min=1e-9))))
                            )
                            rec_c_h = cell_ok.view(nb, CELLS).sum(dim=1)
                            kid_st = st_b[rec_of]
                            for si in range(3):
                                sm_r = st_b == si
                                nc_s = int(rec_c_h[sm_r].sum().item())
                                if nc_s > 0:
                                    st_p_exc[si] += float(rec_ce_h[sm_r].sum().item())
                                    st_p_cnt[si] += nc_s
                                sm_k = km & (kid_st == si)
                                nk_s = int(sm_k.sum().item())
                                if nk_s > 0:
                                    st_v_mse[si] += float((torch.sigmoid(vl[sm_k]) - kq[sm_k]).pow(2).sum().item())
                                    st_v_cnt[si] += nk_s
                        if cdf2 is not None:
                            with amp_ctx():
                                c2_l, c2_c = cdf2_terms(cdf2, t2, rec_of, flat, kq, km,
                                                        kth=ds.kth[kid] if getattr(ds, "kth", None) is not None else None)
                            c2s += np.array([c2_l.item() * nk, c2_c.item() * nk, nk])

                # 2. Single pass over T1 holdout `ho1`
                t1_bce = t1_exc = t1_mse = 0.0
                pv_bce = 0.0
                root_bce = root_ent = 0.0
                root_cnt = 0
                omse_sum = 0.0
                omse_cnt = 0
                omse_full_sum = 0.0
                omse_full_cnt = 0
                cdf_sum = 0.0
                use_root_v1 = isinstance(v1net, RootValue)
                for i in range(0, len(ho1), 8192):
                    b = ho1[i : i + 8192]
                    nb = len(b)
                    xb = xs1.dense(b)
                    yb = ys1[b]
                    with amp_ctx():
                        if use_root_v1:
                            h1 = trunk.forward_trunk(xb)
                            v_node, v_pos = t2.forward_root(h1, xb)
                            v1_l = v_pos if (t2.lview and not v1net.node) else v_node
                            pv_l = v_pos if pvnet is not None else None
                        else:
                            h1, v1_l = trunk(xb)
                            pv_l = None
                    v1_l = v1_l.float()
                    if pv_l is not None:
                        pv_l = pv_l.float()
                    if has_fast_vis:
                        sm = vis1[b] > 0
                        if bool(sm.any()):
                            tb, te, tm_ = _val_metrics_sum(v1_l[sm], yb[sm])
                            t1_bce += tb
                            t1_exc += te
                            t1_mse += tm_
                            if pv_l is not None:
                                pv_bce += F.binary_cross_entropy_with_logits(pv_l[sm].float(), yb[sm].float(), reduction="sum").item()
                            if cdf is not None:
                                with amp_ctx():
                                    cdf_sum += cdf_loss_from_h(cdf, h1[sm], yb[sm]).item() * int(sm.sum().item())
                        rm = (vis1[b] >= args.t1_root_visits) & sm
                    else:
                        tb, te, tm_ = _val_metrics_sum(v1_l, yb)
                        t1_bce += tb
                        t1_exc += te
                        t1_mse += tm_
                        if pv_l is not None:
                            pv_bce += F.binary_cross_entropy_with_logits(pv_l.float(), yb.float(), reduction="sum").item()
                        if cdf is not None:
                            with amp_ctx():
                                cdf_sum += cdf_loss_from_h(cdf, h1, yb).item() * nb
                        rm = vis1[b] >= args.t1_root_visits
                    if bool(rm.any()):
                        yr = yb[rm].float()
                        yrc = yr.clamp(1e-6, 1 - 1e-6)
                        root_bce += F.binary_cross_entropy_with_logits(v1_l[rm].float(), yr, reduction="sum").item()
                        root_ent += (-(yrc * yrc.log() + (1 - yrc) * (1 - yrc).log())).sum().item()
                        root_cnt += int(rm.sum().item())
                    om = has_out1[b]
                    if bool(om.any()):
                        omse_sum += (torch.sigmoid(v1_l[om].float()) - out1[b][om].float()).pow(2).sum().item()
                        omse_cnt += int(om.sum().item())
                        if has_fast_vis:
                            omf = om & sm
                            if bool(omf.any()):
                                omse_full_sum += (torch.sigmoid(v1_l[omf].float()) - out1[b][omf].float()).pow(2).sum().item()
                                omse_full_cnt += int(omf.sum().item())

                n_ho1 = len(ho1_search)
                y = ys1[ho1_search].clamp(1e-6, 1 - 1e-6)
                h1_ent = -(y * y.log() + (1 - y) * (1 - y).log()).mean().item() if n_ho1 else 0.0
                if root_cnt > 0:
                    ex["t1_root_bce_excess"] = (root_bce - root_ent) / root_cnt
                if omse_cnt > 0:
                    ex["t1_outcome_mse"] = omse_sum / omse_cnt
                if has_fast_vis:
                    ex["fast_out_n"] = n_fast_out
                    if omse_full_cnt > 0:
                        ex["t1_outcome_mse_full"] = omse_full_sum / omse_full_cnt

                # 3. Single pass over energy holdout `hoe` (loss + sharpness together)
                if es is not None and len(hoe_cpu):
                    hoe_eval = hoe_cpu
                    if args.holdout_energy_max > 0 and len(hoe_cpu) > args.holdout_energy_max:
                        sel = torch.linspace(0, len(hoe_cpu) - 1, steps=args.holdout_energy_max).round().long()
                        hoe_eval = hoe_cpu[sel]
                    ho_chunk_kids = max(args.energy_chunk_kids, 8192) if args.energy_chunk_kids else 0
                    ce_sum = hf_sum = 0.0
                    sh_np = np.zeros(7, dtype=np.float64)
                    wf_ho_w = args.energy_within_fate_weight
                    wf_ho_dq = args.energy_within_fate_dq
                    wf_ho_min_v = args.energy_wf_min_visits
                    wf_loss_sum = wf_acc_sum = 0.0
                    wf_grp_cnt = 0
                    v0_ho_w = args.energy_v0_distill_weight
                    v0_ho_tau = args.energy_v0_tau
                    v0_loss_sum = 0.0
                    v0_grp_cnt = 0
                    for i in range(0, len(hoe_eval), 128):
                        gb_cpu = hoe_eval[i : i + 128]
                        with amp_ctx():
                            he = trunk.forward_trunk(es.x_cpu(es.root_cpu[gb_cpu]))
                        cnt_cpu = es.nkids_cpu[gb_cpu]
                        ranges = energy_chunks(cnt_cpu, ho_chunk_kids) if ho_chunk_kids else [(0, len(gb_cpu))]
                        for a, b_ in ranges:
                            gc_cpu, cc_cpu = gb_cpu[a:b_], cnt_cpu[a:b_]
                            grp_cpu, rows_cpu = _energy_chunk_rows_cpu(es, gc_cpu, cc_cpu)
                            if len(rows_cpu) == 0:
                                continue
                            grp_dev = grp_cpu.to(dev, non_blocking=True)
                            rows_dev = rows_cpu.to(dev, non_blocking=True)
                            planes, scal = es.planes_scal_cpu(rows_cpu)
                            with amp_ctx():
                                e = t2.forward_energy(he[a:b_], grp_dev, planes, scal)
                            e = e.float()
                            lp = group_log_softmax(e, grp_dev, b_ - a)
                            tgt = energy_targets(es, rows_dev, grp_dev, b_ - a)
                            ce_sum += (-(tgt * lp).sum()).item()
                            hf_sum += (-(tgt * torch.log(tgt.clamp(min=1e-9))).sum()).item()
                            _accum_sharpness_chunk(e, torch.exp(lp), es.visits[rows_dev], es.sv[rows_dev], cc_cpu.tolist(), sh_np)
                            if wf_ho_w > 0.0:
                                e_lo = 0
                                for k_c in cc_cpu.tolist():
                                    e_hi = e_lo + k_c
                                    qg = es.q[rows_dev[e_lo:e_hi]].float()
                                    vg = es.visits[rows_dev[e_lo:e_hi]].float()
                                    eg = e[e_lo:e_hi]
                                    pg = planes[e_lo:e_hi]
                                    e_lo = e_hi
                                    vmask = (~torch.isnan(qg)) & (vg >= 2.0)
                                    nv = int(vmask.sum().item())
                                    if nv < 2:
                                        continue
                                    vidx = torch.nonzero(vmask, as_tuple=False).squeeze(1)
                                    if nv > 96:
                                        top_ord = torch.argsort(vg[vidx], descending=True, stable=True)[:96]
                                        vidx = vidx[top_ord]
                                    qv, ev = qg[vidx], eg[vidx]
                                    fk = _lview_fates_key(pg[vidx])
                                    same_f = (fk[:, None, :] == fk[None, :, :]).all(dim=-1)
                                    dq = qv[:, None] - qv[None, :]
                                    wf_m = same_f & (dq > wf_ho_dq)
                                    if wf_ho_min_v > 0:
                                        v_ok = vg[vidx] >= float(wf_ho_min_v)
                                        wf_m = wf_m & v_ok[:, None] & v_ok[None, :]
                                    w_wf = torch.where(wf_m, dq, 0.0)
                                    w_wf_s = w_wf.sum()
                                    if float(w_wf_s.item()) > 0.0:
                                        de = ev[:, None] - ev[None, :]
                                        wf_loss_sum += float(((w_wf * F.softplus(-de)).sum() / w_wf_s).item())
                                        wf_acc_sum += float(((w_wf * ((de > 0).float() + 0.5 * (de == 0).float())).sum() / w_wf_s).item())
                                        wf_grp_cnt += 1
                            if v0_ho_w > 0.0:
                                v0_lo = 0
                                for k_c in cc_cpu.tolist():
                                    v0_hi = v0_lo + k_c
                                    vg = es.visits[rows_dev[v0_lo:v0_hi]].float()
                                    svg = es.sv[rows_dev[v0_lo:v0_hi]].float()
                                    eg = e[v0_lo:v0_hi]
                                    v0_lo = v0_hi
                                    v0_m = (vg == 1.0) & torch.isfinite(svg)
                                    if int(v0_m.sum().item()) >= 2:
                                        v0_loss_sum += float(_energy_v0_kl(eg[v0_m], svg[v0_m], v0_ho_tau).item())
                                        v0_grp_cnt += 1
                    n_hoe = len(hoe_eval)
                    ex |= {"energy": ce_sum / n_hoe, "energy_excess": (ce_sum - hf_sum) / n_hoe}
                    ex |= {k: float(sh_np[j] / n_hoe) for j, k in enumerate(("e_p_top", "e_p_top10", "e_top1_agree", "e_p_one_visit", "e_sd", "e_p_topfam", "e_topfam_agree"))}
                    if wf_ho_w > 0.0 and wf_grp_cnt > 0:
                        ex["e_wf_loss"] = wf_loss_sum / wf_grp_cnt
                        ex["e_wf_acc"] = wf_acc_sum / wf_grp_cnt
                    if v0_ho_w > 0.0 and v0_grp_cnt > 0:
                        ex["e_v0_loss"] = v0_loss_sum / v0_grp_cnt
                if log_stage_ho and teach is None:
                    for si, sn in enumerate(("f", "m", "s")):
                        if st_p_cnt[si] > 0:
                            ex[f"prior_excess_{sn}"] = float(st_p_exc[si] / st_p_cnt[si])
                        if st_v_cnt[si] > 0:
                            ex[f"value_mse_{sn}"] = float(st_v_mse[si] / st_v_cnt[si])

                if pvnet is not None:
                    ex["pos_value_bce_excess"] = pv_bce / max(n_ho1, 1) - h1_ent
                if cdf2 is not None and c2s[2] > 0:
                    ex["cdf2_loss"], ex["cdf2_cover1"] = float(c2s[0] / c2s[2]), float(c2s[1] / c2s[2])
                if dsk is not None and len(hok):
                    g_dict, saved_vl = globals(), VALUE_LOSS
                    g_dict["VALUE_LOSS"] = "bce"
                    try:
                        acc = np.zeros(3)
                        for i in range(0, len(hok), 2048):
                            acc += np.array([x.item() for x in kid_rank_loss(trunk, t2, dsk, hok[i : i + 2048], args.kid_rank_tau)]) * len(hok[i : i + 2048])
                        acc /= len(hok)
                        ex |= {"kid_rank": float(acc[0]), "kid_abs": float(acc[1]), "kid_node": float(acc[2])}
                    finally:
                        g_dict["VALUE_LOSS"] = saved_vl
                if cdf is not None and n_ho1:
                    ex["cdf"] = cdf_sum / n_ho1
                ex |= {
                    "value_excess": val_exc / max(n_val, 1),
                    "node_excess": node_exc / max(n_node, 1),
                    "t1_excess": t1_exc / max(n_ho1, 1),
                    "value_mse": val_mse / max(n_val, 1),
                    "node_mse": node_mse / max(n_node, 1),
                    "t1_mse": t1_mse / max(n_ho1, 1),
                }
                p_mean = prior_sum / max(n_rec, 1)
                h_mean = h_sum / max(n_rec, 1)
                return {
                    "prior": p_mean,
                    "prior_excess": p_mean - h_mean,
                    "value": val_bce / max(n_val, 1),
                    "node": node_bce / max(n_node, 1),
                    "t1_bce_excess": t1_bce / max(n_ho1, 1) - h1_ent,
                } | ex
        finally:
            for m, t_ in zip(mods_, modes):
                m.training = t_

    if args.skip_holdout_before:
        base = None
    else:
        base = holdout()
        print("holdout before:", json.dumps(base))
    if args.dump_preds:
        trunk.eval()
        t2.eval()
        nv, kv = [], []
        with torch.no_grad():
            for i in range(0, ds.n, 4096):
                idx = all_idx[i : i + 4096]
                h = trunk.forward_trunk(ds.rx(idx))
                _, vlog, v, _ = t2(h, ds.nx(idx))
                rec_of, kid = ds.batch(idx)
                nv.append(torch.sigmoid(v).cpu().numpy())
                kv.append(torch.sigmoid(vlog[rec_of, ds.kflat[kid].long()]).cpu().numpy())
        np.savez(args.dump_preds, nv=np.concatenate(nv), kv=np.concatenate(kv), q=recs["q"], n=recs["n"], nkids=recs["kids"],
                 stage=recs["stage"], sink=recs["sink"], turn=recs["turn"], kq=kids["q"], kn=kids["n"])
        print("predictions saved to", args.dump_preds)
        return
    mem("load + holdout before")
    if args.average:
        # The mean of the given nets' weights (float tensors; the rest, e.g.
        # BatchNorm's batch counter, from the first); BatchNorm statistics are
        # re-estimated below rather than averaged.
        with torch.no_grad():
            for m, f in ((net1, "net.pt"), (t2, "t2.pt")):
                sds = [torch.load(os.path.join(d, f), map_location=dev) for d in args.average]
                cur = m.state_dict()
                if f == "net.pt" and isinstance(net1, PosNet):
                    sds = [pos_from_res(x, n_scalars=n_scalars) for x in sds]
                elif f == "net.pt" and "stem.0.weight" in cur and cur["stem.0.weight"].shape[1] == SPARSE_PLANES + n_scalars:
                    widened_sds = []
                    for x in sds:
                        if "stem.0.weight" in x:
                            w_cur = x["stem.0.weight"]
                            w_new, widened = widen_resnet_stem_weight(w_cur)
                            if widened:
                                x = dict(x)
                                x["stem.0.weight"] = w_new
                                w_cur = w_new
                            if n_scalars == N_SCALARS:
                                w_mp, mp_w = widen_resnet_stem_mp(w_cur)
                                if mp_w:
                                    x = dict(x)
                                    x["stem.0.weight"] = w_mp
                        widened_sds.append(x)
                    sds = widened_sds
                if f == "t2.pt":
                    sds = [translate_t2(x, args.lview, c_trunk=c_trunk, n_scalars=n_scalars, lv_slots=lv_slots) for x in sds]
                cur_e = {k: v.shape for k, v in cur.items() if k.startswith("ehead.")} if f == "t2.pt" else {}
                sds_e = [x for x in sds if {k: v.shape for k, v in x.items() if k.startswith("ehead.")} == cur_e] if cur_e else []
                avg = {}
                partial_riders = {}
                for k, v in cur.items():
                    if f == "net.pt" and k == "stem.0.weight" and isinstance(m, PosNet) and m.hex_planes:
                        base_in = POS_PLANES + m.pos_scalars + 1
                        base_avg = torch.stack([x[k][:, :base_in].float() for x in sds]).mean(0).to(v.dtype)
                        hex_src = [x[k][:, base_in:].float() for x in sds if x[k].shape[1] == v.shape[1]]
                        hex_avg = torch.stack(hex_src).mean(0).to(v.dtype) if hex_src else v[:, base_in:]
                        avg[k] = torch.cat([base_avg, hex_avg], 1)
                        if len(hex_src) < len(sds):
                            partial_riders["hex_planes"] = len(hex_src)
                        continue
                    if f == "t2.pt" and k.startswith("ehead."):
                        src = sds_e
                    else:
                        src = [x for x in sds if k in x and x[k].shape == v.shape]
                    if not src:
                        avg[k] = v
                    elif v.dtype.is_floating_point:
                        avg[k] = torch.stack([x[k].float() for x in src]).mean(0).to(v.dtype)
                    else:
                        avg[k] = src[0][k]
                    if len(src) < len(sds) and not (f == "t2.pt" and k.startswith("ehead.")):
                        tag = k.split(".")[0] if "." in k else k
                        if ".se." in k:
                            tag = "gpool_se"
                        elif ".gp." in k:
                            tag = "gpool"
                        partial_riders[tag] = min(partial_riders.get(tag, len(sds)), len(src))
                if cur_e and len(sds_e) < len(sds):
                    print(f"average: ehead averaged over {len(sds_e)}/{len(sds)} matching {energy_arch} checkpoints")
                if cur_e and not sds_e:
                    fresh_ehead = True
                for tag, cnt in partial_riders.items():
                    print(f"average ({f}): {tag} averaged over {cnt}/{len(sds)} matching checkpoints")
                m.load_state_dict(avg)
        print(f"averaged {len(args.average)} nets: {' '.join(args.average)}")
        args.epochs = 0
    w0 = {k: v.detach().clone() for k, v in list(net1.state_dict().items()) + [("t2." + k, v) for k, v in t2.state_dict().items()]}
    if args.energy_only:
        for p in list(net1.parameters()) + list(t2.parameters()):
            p.requires_grad_(False)
        main_named = [(f"t2.ehead.{n}", p) for n, p in t2.ehead.named_parameters()]
        for _, p in main_named:
            p.requires_grad_(True)
        args.bn_recal = 0
    elif args.freeze_trunk:
        for p in trunk.parameters():
            p.requires_grad_(False)
        main_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()]
    else:
        main_named = [(f"t2.{n}", p) for n, p in t2.named_parameters()] + [(f"net1.{n}", p) for n, p in net1.named_parameters()]
    named_param_sets = [("main", main_named, args.lr)]
    if cdf is not None:
        # Its own rate: Adam ignores the loss weight, and the head starts
        # from scratch.
        named_param_sets.append(("cdf", [(f"cdf.{n}", p) for n, p in cdf.named_parameters()], args.cdf_lr))
    if cdf2 is not None:
        named_param_sets.append(("cdf2", [(f"cdf2.{n}", p) for n, p in cdf2.named_parameters()], args.cdf_lr))
    if rank is not None:
        named_param_sets.append(("rank", [(f"rank.{n}", p) for n, p in rank.named_parameters()], args.cdf_lr))
    groups, group_names, group_shapes, clip_param_lists = _build_opt_groups(named_param_sets, args.wd, args.adam_no_decay_1d)
    if args.adam_no_decay_1d:
        n_dec = sum(len(g["params"]) for g in groups if g.get("weight_decay", args.wd) > 0.0)
        n_nodec = sum(len(g["params"]) for g in groups if g.get("weight_decay", args.wd) == 0.0)
        print(f"adam_no_decay_1d: {n_dec} decay (ndim>=2, wd={args.wd}) / {n_nodec} no-decay (ndim<2, wd=0.0) params")
    use_fused_opt = torch.device(dev).type == "cuda"
    try:
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, fused=use_fused_opt)
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    steps = 0 if args.average else max(int(args.epochs * len(tr) / args.batch), 1)
    if not args.average and args.steps_from == "other" and args.t2h_share > 0 and len(tr_h) and len(tr_o):
        steps = max(int(args.epochs * len(tr_o) / (args.batch * (1 - args.t2h_share))), 1)
    if args.energy_only:
        steps = max(int(args.epochs * len(tre_cpu) / args.energy_batch), 1)
    opt_compat = _opt_compat_dict(
        group_names,
        group_shapes,
        args.lr,
        args.wd,
        args.adam_no_decay_1d,
        args.t2_per_record_norm,
        t2_stage_weights,
        args.freeze_trunk,
        args.energy_only,
        _bn_stats_crc(net1, t2),
    )
    opt_warm_loaded, opt_init_msg = _try_load_opt_init(opt, args.opt_init, opt_compat, dev) if steps > 0 else (False, None)
    sched, opt_sched_name, mean_lr_main = _build_scheduler(
        opt, groups, steps, opt_warm_loaded, bool(args.opt_init), args.opt_warm_schedule
    )
    if opt_init_msg is not None:
        print(f"{opt_init_msg}; schedule={opt_sched_name} (mean_lr={mean_lr_main:.3e})", flush=True)
    trunk.train(not args.freeze_trunk)
    t2.train()
    bn_all = [m for m in list(net1.modules()) + list(t2.modules()) if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    ehead_bns = [m for m in t2.ehead.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))] if args.lview else []
    train_ehead_bn = bool(ehead_bns) and (args.energy_only or fresh_ehead)
    fresh_vhead_res = bool(t2.vhead_res is not None) and ("vhead_res" in getattr(t2, "_fresh_parts", ()) or (not args.init and not args.average))
    vhead_res_bns = [m for m in t2.vhead_res.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))] if t2.vhead_res is not None else []
    train_vhead_res_bn = bool(vhead_res_bns) and fresh_vhead_res and not args.energy_only
    fresh_t1_head = t1_rich_head and ("head" in getattr(net1, "_fresh_parts", ()) or (not args.t1 and not args.average))
    t1_head_bns = [m for m in net1.head.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))] if hasattr(net1, "head") else []
    train_t1_head_bn = bool(t1_head_bns) and fresh_t1_head and args.t1_trunk and not args.energy_only and not args.freeze_trunk
    if args.freeze_bn:
        for m in bn_all:
            m.eval()
    elif args.bn_momentum is not None:
        for m in bn_all:
            m.momentum = args.bn_momentum
        print(f"bn_momentum: {args.bn_momentum} applied to {len(bn_all)} BatchNorm layers")
    bn_mom_restore = args.bn_momentum if (args.bn_momentum is not None and not args.freeze_bn) else 0.1
    if args.energy_only:
        trunk.eval()
        t2.eval()
    if train_ehead_bn:
        for m in ehead_bns:
            m.train()
    if train_vhead_res_bn:
        for m in vhead_res_bns:
            m.train()
    if train_t1_head_bn:
        for m in t1_head_bns:
            m.train()
    bn_frozen_in_trunk = args.freeze_bn or _sl.NORM != "bn" or args.freeze_trunk

    def cdf_val():
        """The --cdf / --cdf2 heads' losses on held-out records (eval mode, fp32)."""
        out = {}
        with torch.no_grad(), _fp32():
            if cdf is not None and len(ho1_search):
                out["cdf"] = cdf_loss(trunk, cdf, xs1, ys1, ho1_search[:8192]).item()
            if (cdf2 is not None or rank is not None) and len(ho):
                mods_ = list(trunk.modules()) + list(t2.modules())
                modes = [m.training for m in mods_]
                trunk.eval()
                t2.eval()
                hr = ho
                if rank is not None and ds.ranks is not None:
                    # Held-out records with rank targets first (they may be a small share).
                    hm = ~torch.isnan(ds.ranks[ho, 0].float())
                    hr = torch.cat([ho[hm], ho[~hm]])
                hr_sub = hr[:2048]
                h = trunk.forward_trunk(ds.rx(hr_sub))
                t2.last_y = t2.forward_features(h, ds.nx(hr_sub))
                if cdf2 is not None:
                    rec_of, kid = ds.batch(hr_sub)
                    flat = ds.kflat[kid].long()
                    c2_l, _ = cdf2_terms(cdf2, t2, rec_of, flat, ds.kq[kid], ds.kqok[kid],
                                         kth=ds.kth[kid] if ds.kth is not None else None)
                    out["cdf2"] = c2_l.item()
                if rank is not None and ds.ranks is not None:
                    rt = rank_terms(rank, t2, ds, hr_sub)
                    if rt is not None:
                        out["rank"] = rt[0].item()
                for m, t in zip(mods_, modes):
                    m.training = t
        return out

    # Early stopping for the distribution heads: each keeps its best held-out state of this run.
    cdf_heads = {k: h for k, h in (("cdf", cdf), ("cdf2", cdf2), ("rank", rank)) if h is not None}
    cdf_best = {}
    if args.cdf_eval_every > 0 and cdf_heads:
        for k, v in cdf_val().items():
            cdf_best[k] = (v, 0, copy.deepcopy(cdf_heads[k].state_dict()))
    # Checkpoints (2026-10-28: a 3 h distillation was killed to reprioritize the GPU and had to restart from scratch).
    ckpt = os.path.join(args.out, "ckpt.pt")
    mods = {k: m for k, m in (("net1", net1), ("t2", t2), ("cdf", cdf), ("cdf2", cdf2), ("rank", rank)) if m is not None}
    use_wavg = (args.swa_start > 0.0) or (args.ema_decay > 0.0)
    swa_start_step = int(args.swa_start * steps) if args.swa_start > 0.0 else 0
    wavg_params = []
    wavg_state = None
    wavg_bufs = []
    wavg_ps = []
    wavg_all_fp32 = False
    wavg_count = 0
    if use_wavg:
        wavg_mods = [("net1", net1), ("t2", t2)]
        if not cdf_best:
            for ck, cm in (("cdf", cdf), ("cdf2", cdf2), ("rank", rank)):
                if cm is not None:
                    wavg_mods.append((ck, cm))
        wavg_params = [
            (f"{mk}.{pk}", p)
            for mk, m in wavg_mods
            for pk, p in m.named_parameters()
            if p.requires_grad and p.dtype.is_floating_point
        ]
        wavg_state = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in wavg_params}
        wavg_bufs = [wavg_state[k] for k, _ in wavg_params]
        wavg_ps = [p.detach() for _, p in wavg_params]
        wavg_all_fp32 = bool(wavg_ps) and all(p.dtype == torch.float32 for p in wavg_ps)
    sig = {"steps": steps, "batch": args.batch, "seed": args.seed, "lr": args.lr, "t1_arch": args.t1_arch, "arch": args.arch,
           "norm": _sl.NORM, "gpool": _sl.GPOOL, "gpool_se": _sl.GPOOL_SE, "hex_planes": hex_planes, "t1_rich_head": t1_rich_head,
           "pos_tf": pos_tf, "vhead_res": vhead_res, "kid_move_gather": kid_move_gather, "kid_adv": kid_adv,
           "lview_v2": lview_v2, "n_scalars": n_scalars, "t1_trunk": args.t1_trunk, "t1_node": args.t1_node, "t1_weight": args.t1_weight,
           "outcome_weight": args.outcome_weight, "outcome_weight_min": args.outcome_weight_min,
           "outcome_weight_max": args.outcome_weight_max, "outcome_discount": args.outcome_discount,
           "distill_t1": os.path.abspath(args.distill_t1) if args.distill_t1 else None, "distill_weight": args.distill_weight,
           "energy_arch": energy_arch, "energy_target": args.energy_target, "energy_tau": args.energy_tau,
           "energy_detach": args.energy_detach, "energy_max_gens": args.energy_max_gens,
           "energy_strat_top": args.energy_strat_top, "energy_pair_rel": args.energy_pair_rel, "energy_l2": args.energy_l2,
           "energy_within_fate_weight": args.energy_within_fate_weight, "energy_within_fate_dq": args.energy_within_fate_dq,
           "energy_v0_distill_weight": args.energy_v0_distill_weight, "energy_v0_tau": args.energy_v0_tau,
           "t2_per_record_norm": args.t2_per_record_norm, "t2_stage_weights": t2_stage_weights,
           "hash_holdout": args.hash_holdout, "t1_visit_n0": args.t1_visit_n0, "node_visit_n0": args.node_visit_n0,
           "bn_momentum": args.bn_momentum,
           "swa_start": args.swa_start, "ema_decay": args.ema_decay, "grad_clip": args.grad_clip, "sh4_clamp": args.sh4_clamp,
           "adam_no_decay_1d": args.adam_no_decay_1d, "opt_init": os.path.abspath(args.opt_init) if args.opt_init else "",
           "opt_warm_schedule": args.opt_warm_schedule,
           "amp": amp_mode, "data": [os.path.abspath(d) for d in args.data], "t2_sub": args.t2_sub, "teacher": args.teacher}
    if args.energy_wf_min_visits > 0:
        sig["energy_wf_min_visits"] = args.energy_wf_min_visits
    if args.energy_var_l2 > 0.0:
        sig["energy_var_l2"] = args.energy_var_l2
    if args.t1_int_min_visits > 0:
        sig["t1_int_min_visits"] = args.t1_int_min_visits
    gn_sum = torch.zeros((), device=dev, dtype=torch.float32)
    gn_max = torch.zeros((), device=dev, dtype=torch.float32)
    gn_cnt = torch.zeros((), device=dev, dtype=torch.int64)
    gn_clip_cnt = torch.zeros((), device=dev, dtype=torch.int64)
    gn_zero = torch.zeros((), device=dev, dtype=torch.float32)
    start = 0
    if args.ckpt_every > 0 and os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        if c["sig"] == sig:
            for k, m in mods.items():
                m.load_state_dict(c["mods"][k])
            opt.load_state_dict(c["opt"])
            sched.load_state_dict(c["sched"])
            if scaler.is_enabled() and c.get("scaler") is not None:
                scaler.load_state_dict(c["scaler"])
            cdf_best = c["cdf_best"]
            if use_wavg and c.get("wavg_state") is not None:
                wavg_state = {k: v.to(dev) for k, v in c["wavg_state"].items()}
                wavg_bufs = [wavg_state[k] for k, _ in wavg_params]
                wavg_count = int(c.get("wavg_count", 0))
            if c.get("gn_stats") is not None:
                gn_sum.fill_(float(c["gn_stats"][0]))
                gn_max.fill_(float(c["gn_stats"][1]))
                gn_cnt.fill_(int(c["gn_stats"][2]))
                gn_clip_cnt.fill_(int(c["gn_stats"][3]))
            # RNG states are CPU ByteTensors (map_location moved them; 2026-10-29: every resume failed).
            torch.set_rng_state(c["rng"].cpu())
            if c["cuda_rng"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(c["cuda_rng"].cpu())
            start = c["step"]
            print(f"resumed from {ckpt} at step {start}/{steps}", flush=True)
        else:
            print(f"ignoring {ckpt}: a different run ({ {k: (c['sig'].get(k), v) for k, v in sig.items() if c['sig'].get(k) != v} })", flush=True)

    def save_ckpt(step):
        tmp = ckpt + ".tmp"
        torch.save({"sig": sig, "step": step, "mods": {k: m.state_dict() for k, m in mods.items()}, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "cdf_best": cdf_best, "wavg_state": wavg_state if use_wavg else None, "wavg_count": wavg_count,
                    "gn_stats": (float(gn_sum.item()), float(gn_max.item()), int(gn_cnt.item()), int(gn_clip_cnt.item())),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, tmp)
        os.replace(tmp, ckpt)

    def _measure_and_clip_grads():
        nonlocal gn_sum, gn_max, gn_cnt, gn_clip_cnt
        gn = None
        if args.grad_clip > 0.0:
            for ci, pl in enumerate(clip_param_lists):
                n_ = torch.nn.utils.clip_grad_norm_(pl, args.grad_clip)
                if ci == 0:
                    gn = n_
        elif clip_param_lists:
            gn = _global_grad_norm(clip_param_lists[0])
        if gn is not None:
            gn_f = gn.float()
            fin = torch.isfinite(gn_f)
            gn_safe = torch.where(fin, gn_f, gn_zero)
            gn_sum = gn_sum + gn_safe
            gn_max = torch.maximum(gn_max, gn_safe)
            gn_cnt = gn_cnt + fin.to(torch.int64)
            if args.grad_clip > 0.0:
                gn_clip_cnt = gn_clip_cnt + (fin & (gn_f > args.grad_clip)).to(torch.int64)

    def _wavg_update(step):
        nonlocal wavg_count
        if not use_wavg:
            return
        with torch.no_grad():
            if args.swa_start > 0.0:
                if step >= swa_start_step:
                    wavg_count += 1
                    if wavg_all_fp32 and hasattr(torch, "_foreach_add_"):
                        torch._foreach_add_(wavg_bufs, wavg_ps)
                    else:
                        for k_, p_ in wavg_params:
                            wavg_state[k_].add_(p_.detach().float())
            else:
                d_ = args.ema_decay
                wavg_count += 1
                if wavg_all_fp32 and hasattr(torch, "_foreach_mul_") and hasattr(torch, "_foreach_add_"):
                    torch._foreach_mul_(wavg_bufs, d_)
                    torch._foreach_add_(wavg_bufs, wavg_ps, alpha=1.0 - d_)
                else:
                    for k_, p_ in wavg_params:
                        wavg_state[k_].mul_(d_).add_(p_.detach().float(), alpha=1.0 - d_)

    use_root_v1 = isinstance(v1net, RootValue)
    t0 = time.time()
    for step in range(start, steps):
        if args.ckpt_every > 0 and step > start and step % args.ckpt_every == 0:
            save_ckpt(step)
        if args.energy_only:
            opt.zero_grad(set_to_none=True)
            eg_b = tre_cpu[torch.randint(len(tre_cpu), (args.energy_batch,))]
            le, _ = energy_loss(trunk, t2, es, eg_b, False,
                                max_kids=args.energy_chunk_kids, backward_scale=1.0,
                                amp_ctx=amp_ctx, scaler=scaler)
            if scaler.is_enabled():
                scaler.unscale_(opt)
                _measure_and_clip_grads()
                scaler.step(opt)
                scaler.update()
            else:
                _measure_and_clip_grads()
                opt.step()
            _wavg_update(step)
            sched.step()
            if step % max(steps // 10, 1) == 0 or step == steps - 1:
                print(f"step {step}/{steps} energy {le.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            continue
        opt.zero_grad(set_to_none=True)
        idx = t2_batch()
        aux2 = {}
        with amp_ctx():
            lp, lv, ln, _ = losses(trunk, t2, ds, idx, grad_trunk=not (args.freeze_trunk or args.t2_detach), cdf2=cdf2, aux=aux2, rank=rank, node_visit_n0=args.node_visit_n0)
        lc = None
        if tv1 is not None:
            b1 = tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)]
            x1 = xs1.dense(b1)
            with torch.no_grad(), amp_ctx():
                y1 = torch.sigmoid(tv1(x1).float())
            if use_root_v1:
                if args.freeze_trunk:
                    with torch.no_grad(), amp_ctx():
                        h1 = trunk.forward_trunk(x1)
                    with amp_ctx():
                        v_node, v_pos = t2.forward_root(h1, x1)
                else:
                    with amp_ctx():
                        h1 = trunk.forward_trunk(x1)
                        v_node, v_pos = t2.forward_root(h1, x1)
                v1_l = v_pos if (t2.lview and not v1net.node) else v_node
                l1 = vloss(v1_l, y1)
                if pvnet is not None:
                    l1 = l1 + vloss(v_pos, y1)
            else:
                with amp_ctx():
                    v1_l = v1net(x1)
                l1 = vloss(v1_l, y1)
                if pvnet is not None:
                    with amp_ctx():
                        l1 = l1 + vloss(pvnet(x1), y1)
        elif args.teacher:
            l1 = ds.last_root
        elif args.freeze_trunk and not use_root_v1:
            l1 = torch.zeros((), device=dev)
        else:
            if len(tr1):
                b1 = tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)]
                x1 = xs1.dense(b1)
                ty1 = None
                if distill_tv1 is not None and args.distill_weight > 0.0:
                    with torch.no_grad(), amp_ctx():
                        ty1 = torch.sigmoid(distill_tv1(x1).float())
                dw = args.distill_weight
                fo_arg = is_fast_out if has_fast_vis else None
                if use_root_v1:
                    if args.freeze_trunk:
                        with torch.no_grad(), amp_ctx():
                            h1 = trunk.forward_trunk(x1)
                        with amp_ctx():
                            v_node, v_pos = t2.forward_root(h1, x1)
                    else:
                        with amp_ctx():
                            h1 = trunk.forward_trunk(x1)
                            v_node, v_pos = t2.forward_root(h1, x1)
                    v1_l = v_pos if (t2.lview and not v1net.node) else v_node
                    l1 = t1_loss_from_logit(
                        v1_l, ys1, b1, out1, has_out1, args.outcome_weight,
                        fast_out=fo_arg, vis=vis1, visit_n0=args.t1_visit_n0,
                        turn=turn1, outcome_weight_min=args.outcome_weight_min, outcome_weight_max=args.outcome_weight_max,
                    )
                    if ty1 is not None:
                        l1 = (1.0 - dw) * l1 + dw * vloss(v1_l, ty1)
                    if pvnet is not None:
                        lpv = t1_loss_from_logit(
                            v_pos, ys1, b1, out1, has_out1, args.outcome_weight,
                            fast_out=fo_arg, vis=vis1, visit_n0=args.t1_visit_n0,
                            turn=turn1, outcome_weight_min=args.outcome_weight_min, outcome_weight_max=args.outcome_weight_max,
                        )
                        if ty1 is not None:
                            lpv = (1.0 - dw) * lpv + dw * vloss(v_pos, ty1)
                        l1 = l1 + lpv
                else:
                    with amp_ctx():
                        h1, v1_l = trunk(x1)
                    l1 = t1_loss_from_logit(
                        v1_l, ys1, b1, out1, has_out1, args.outcome_weight,
                        fast_out=fo_arg, vis=vis1, visit_n0=args.t1_visit_n0,
                        turn=turn1, outcome_weight_min=args.outcome_weight_min, outcome_weight_max=args.outcome_weight_max,
                    )
                    if ty1 is not None:
                        l1 = (1.0 - dw) * l1 + dw * vloss(v1_l, ty1)
                if cdf is not None:
                    cdf_m = (vis1[b1] > 0) if has_fast_vis else None
                    if cdf_m is None or bool(cdf_m.any()):
                        if bn_frozen_in_trunk:
                            with amp_ctx():
                                if cdf_m is None:
                                    lc = cdf_loss_from_h(cdf, h1.detach(), ys1[b1])
                                else:
                                    lc = cdf_loss_from_h(cdf, h1[cdf_m].detach(), ys1[b1[cdf_m]])
                        else:
                            if cdf_m is None:
                                lc = cdf_loss(trunk, cdf, xs1, ys1, b1, x=x1)
                            else:
                                lc = cdf_loss(trunk, cdf, xs1, ys1, b1[cdf_m], x=x1[cdf_m])
            else:
                l1 = torch.zeros((), device=dev)
        le = torch.zeros((), device=dev)
        # Energy chunks back-propagate as they go (with single trunk backward at the end).
        if es is not None and len(tre_cpu) and args.energy_weight > 0:
            eg_b = tre_cpu[torch.randint(len(tre_cpu), (args.energy_batch,))]
            le, _ = energy_loss(trunk, t2, es, eg_b, not (args.freeze_trunk or args.t2_detach),
                                max_kids=args.energy_chunk_kids, backward_scale=args.energy_weight,
                                amp_ctx=amp_ctx, scaler=scaler, detach_body=args.energy_detach)
        loss = args.prior_weight * lp + args.value_weight * (lv + ln) + args.t1_weight * l1 + args.energy_weight * le
        if lc is not None:
            loss = loss + args.cdf_weight * lc
        if "cdf2" in aux2:
            loss = loss + args.cdf_weight * aux2["cdf2"]
        if "rank" in aux2:
            loss = loss + args.cdf_weight * aux2["rank"]
        lk = None
        if dsk is not None and len(trk):
            with amp_ctx():
                lk = kid_rank_loss(trunk, t2, dsk, trk[torch.randint(len(trk), (args.kid_rank_batch,), device=dev)], args.kid_rank_tau,
                                   grad_trunk=not (args.freeze_trunk or args.t2_detach))
            loss = loss + args.kid_rank_weight * lk[0] + args.kid_abs_weight * lk[1] + args.value_weight * lk[2]
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            _measure_and_clip_grads()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            _measure_and_clip_grads()
            opt.step()
        _wavg_update(step)
        sched.step()
        if step % max(steps // 10, 1) == 0 or step == steps - 1:
            cdf_s = (f" kid_rank {lk[0].item():.4f} kid_abs {lk[1].item():.4f} kid_node {lk[2].item():.4f}" if lk is not None else "") + (f" cdf {lc.item():.4f}" if lc is not None else "") + (f" cdf2 {aux2['cdf2'].item():.4f} cover {aux2['cdf2_cover'].item():.3f}" if "cdf2" in aux2 else "") + (f" rank {aux2['rank'].item():.4f} cover {aux2['rank_cover'].item():.3f}" if "rank" in aux2 else "")
            print(f"step {step}/{steps} prior {lp.item():.4f} value {lv.item():.4f} node {ln.item():.4f} t1 {l1.item():.4f} energy {le.item():.4f}{cdf_s} ({time.time() - t0:.0f}s)", flush=True)
        if cdf_best and ((step + 1) % args.cdf_eval_every == 0 or step == steps - 1):
            for k, v in cdf_val().items():
                if v < cdf_best[k][0]:
                    cdf_best[k] = (v, step + 1, copy.deepcopy(cdf_heads[k].state_dict()))
    if os.path.exists(ckpt):
        os.remove(ckpt)
    grad_norm_mean = None
    grad_norm_max = None
    if steps > 0:
        gn_steps = int(gn_cnt.item())
        grad_norm_mean = float((gn_sum / max(gn_steps, 1)).item()) if gn_steps > 0 else 0.0
        grad_norm_max = float(gn_max.item()) if gn_steps > 0 else 0.0
        clip_note = f" clipped={int(gn_clip_cnt.item())}/{gn_steps}" if args.grad_clip > 0.0 else ""
        print(f"grad_norm: mean={grad_norm_mean:.4f} max={grad_norm_max:.4f} steps={gn_steps}{clip_note}")
        opt_save_info = (opt, opt_compat)
    if use_wavg and wavg_count > 0:
        with torch.no_grad():
            if args.swa_start > 0.0:
                scale = 1.0 / wavg_count
                for k_, p_ in wavg_params:
                    p_.copy_((wavg_state[k_] * scale).to(p_.dtype))
                print(f"swa: swapped uniform average of last {wavg_count}/{steps} steps (start step {swa_start_step})")
            else:
                denom = 1.0 - (args.ema_decay ** wavg_count)
                for k_, p_ in wavg_params:
                    p_.copy_((wavg_state[k_] / denom).to(p_.dtype))
                print(f"ema: swapped bias-corrected EMA (decay={args.ema_decay}, steps={wavg_count}, denom={denom:.6f})")
    for k, (v, st, sd) in cdf_best.items():
        cdf_heads[k].load_state_dict(sd)
        print(f"{k} head: best held-out {v:.4f} at step {st} of {steps}")
    if args.kth_dump and cdf2 is not None and cdf2.kind == "kth" and ds.kth is not None:
        mods_ = list(trunk.modules()) + list(t2.modules())
        modes_ = [m.training for m in mods_]
        trunk.eval()
        t2.eval()
        outs, tg, cells, kv = [], [], [], []
        with torch.no_grad():
            for i in range(0, len(ho), 2048):
                idx_ = ho[i : i + 2048]
                # The kids' prior logits, value logits and the node's value logit too (tier 2's ranking today).
                h_, _ = trunk(dense(ds.ract[idx_], ds.rn[idx_], ds.rscal[idx_]))
                lg_, vl_, v_, _ = t2(h_, dense(ds.nact[idx_], ds.nn[idx_], ds.nscal[idx_]))
                rec_of_, kid_ = ds.batch(idx_)
                fl_ = ds.kflat[kid_].long()
                kv.append(torch.stack([lg_[rec_of_, fl_], vl_[rec_of_, fl_], v_.reshape(-1)[rec_of_]], 1).float().cpu().numpy())
                outs.append(cdf2(t2.last_y)[rec_of_, fl_].float().cpu().numpy())
                tg.append(ds.kth[kid_].float().cpu().numpy())
                cells.append(np.stack([(idx_[rec_of_]).cpu().numpy(), ds.kcell[kid_].long().cpu().numpy()], 1))
        for m, t_ in zip(mods_, modes_):
            m.training = t_
        np.savez_compressed(args.kth_dump, out=np.concatenate(outs), target=np.concatenate(tg), rec_cell=np.concatenate(cells), kid=np.concatenate(kv))
        print(f"kth dump: {sum(len(o) for o in outs)} held-out kids -> {args.kth_dump}")
    if args.bn_recal > 0 and not args.freeze_bn:
        # BatchNorm's moving estimate (momentum 0.1) follows the last few
        # dozen batches; a rare feature's channel then gets a near-zero
        # variance and the net breaks at inference (2026-10-05: training at
        # lr 1e-8 alone cost gen 45 0.30 vs itself). Re-estimate exactly:
        # a cumulative average over many batches of both streams.
        mem("training steps")
        if args.freeze_trunk:
            bns = [m for m in t2.modules() if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d))]
        else:
            bns = [m for m in list(net1.modules()) + list(t2.modules()) if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d))]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        trunk.train(not args.freeze_trunk)
        t2.train()
        dsb = ds
        if args.bn_recal_sub:
            br, bk = load_t2(args.data, sub=args.bn_recal_sub, n_scalars=n_scalars)
            dsb = T2Set(br, bk, dev, args.all_visit_targets, t2.slots)
            print(f"BatchNorm re-estimate: tier-2 batches from {args.bn_recal_sub} ({dsb.n} records)")
        with torch.no_grad():
            for _ in range(args.bn_recal):
                idx = t2_batch() if dsb is ds else torch.randint(dsb.n, (args.batch,), device=dev)
                losses(trunk, t2, dsb, idx)
                if len(tr1) and (not args.freeze_trunk or use_root_v1):
                    v1net(xs1.dense(tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)]))
                if args.energy_weight > 0 and not args.energy_detach and es is not None and len(tre_cpu):
                    energy_loss(trunk, t2, es, tre_cpu[torch.randint(len(tre_cpu), (args.energy_recal_batch or args.energy_batch,))],
                                max_kids=args.energy_recal_kids or None)
        for m in bns:
            m.momentum = bn_mom_restore
        scope_note = " (t2 only; trunk frozen)" if args.freeze_trunk else ""
        print(f"BatchNorm statistics re-estimated over {args.bn_recal} batches{scope_note}")
        mem("BatchNorm re-estimate")
    if args.anchor > 0:
        a = args.anchor
        with torch.no_grad():
            for m, pre in ((net1, ""), (t2, "t2.")):
                sd = m.state_dict()
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        v.mul_(1 - a).add_(w0[pre + k], alpha=a)
    need_ehead_recal = (
        bool(ehead_bns)
        and (args.energy_only or args.energy_weight > 0)
        and (
            train_ehead_bn
            or (
                not args.freeze_bn
                and not (args.average and args.bn_recal == 0)
                and (energy_arch != "orig" or args.energy_detach or ENERGY_TARGET["kind"] in ("boltz_ver_neg", "pairwise_ver"))
            )
        )
    )
    if need_ehead_recal and es is not None and len(tre_cpu) and args.energy_bn_recal > 0:
        # Cumulative BatchNorm re-estimate for t2.ehead ONLY (trunk & t2 body stay strictly in eval mode),
        # using `energy_loss` so BN stats match the exact training batch distribution (subset for
        # `pairwise_ver`/`boltz_ver_neg`, full groups otherwise) with zero T2/root-batch pollution.
        mods_ = list(trunk.modules()) + list(t2.modules())
        modes_ = [m.training for m in mods_]
        trunk.eval()
        t2.eval()
        for m in ehead_bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        recal_kids = args.energy_chunk_kids or 2048
        if ENERGY_TARGET["kind"] in ("boltz_ver_neg", "pairwise_ver"):
            g_per_step = max(1, min(len(tre_cpu), args.energy_recal_batch or args.energy_batch))
        else:
            avg_k = max(float(es.nkids_cpu[tre_cpu].float().mean().item()), 1.0)
            g_per_step = max(1, min(len(tre_cpu), int(round(recal_kids / avg_k))))
        with torch.no_grad(), _fp32():
            for _ in range(args.energy_bn_recal):
                gb_cpu = tre_cpu[torch.randint(len(tre_cpu), (g_per_step,))]
                energy_loss(trunk, t2, es, gb_cpu, grad_trunk=False, max_kids=recal_kids)
        for m in ehead_bns:
            m.momentum = bn_mom_restore
        for m, t_ in zip(mods_, modes_):
            m.training = t_
        print(f"ehead BatchNorm statistics re-estimated over {args.energy_bn_recal} batches ({g_per_step} groups/batch)")
    n_rider_recal = args.energy_bn_recal if args.energy_bn_recal > 0 else min(args.bn_recal, 100)
    if train_vhead_res_bn and (args.freeze_bn or args.bn_recal == 0) and not args.average and len(tr) and n_rider_recal > 0:
        mods_ = list(trunk.modules()) + list(t2.modules())
        modes_ = [m.training for m in mods_]
        trunk.eval()
        t2.eval()
        for m in vhead_res_bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        with torch.no_grad(), _fp32():
            for _ in range(n_rider_recal):
                idx = t2_batch()
                t2._scalar_values(t2.forward_features(trunk.forward_trunk(ds.rx(idx)), ds.nx(idx)))
                if len(tr1):
                    x1 = xs1.dense(tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)])
                    t2._scalar_values(t2.forward_features(trunk.forward_trunk(x1), x1))
        for m in vhead_res_bns:
            m.momentum = bn_mom_restore
        for m, t_ in zip(mods_, modes_):
            m.training = t_
        print(f"vhead_res BatchNorm statistics re-estimated over {n_rider_recal} batches")
    need_t1_head_recal = (
        args.t1_trunk
        and bool(t1_head_bns)
        and not args.energy_only
        and not args.freeze_trunk
        and len(tr1) > 0
        and (train_t1_head_bn or (not args.freeze_bn and args.bn_recal > 0))
    )
    n_t1_head_recal = args.bn_recal if (not args.freeze_bn and args.bn_recal > 0) else n_rider_recal
    if need_t1_head_recal and n_t1_head_recal > 0:
        # Cumulative BatchNorm re-estimate for net1.head ONLY with trunk in eval mode on pure t1 batches
        # (zero t2/t2b/t1e domain shift and exact inference trunk statistics).
        mods_ = list(trunk.modules())
        modes_ = [m.training for m in mods_]
        trunk.eval()
        for m in t1_head_bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        with torch.no_grad(), _fp32():
            for _ in range(n_t1_head_recal):
                x1 = xs1.dense(tr1[torch.randint(len(tr1), (args.t1_batch,), device=dev)])
                trunk(x1)
        for m in t1_head_bns:
            m.momentum = bn_mom_restore
        for m, t_ in zip(mods_, modes_):
            m.training = t_
        print(f"t1_head BatchNorm statistics re-estimated over {n_t1_head_recal} pure-t1 batches")
    final = holdout()
    print("holdout after:", json.dumps(final))
    mem("holdout after")
    fixed_final = None
    if args.fixed_holdout_dir is not None:
        fdir = args.fixed_holdout_dir
        f_t2_paths = [p for sb in args.t2_sub.split(",") for p in sorted(glob.glob(os.path.join(fdir, sb, "chunk_*.bin")))]
        if f_t2_paths:
            f_recs, f_kids = load_t2([fdir], sub=args.t2_sub, min_turns=args.t2h_min_turns, drop_t2h_kids=args.t2h_drop_kids, n_scalars=n_scalars)
            ds_f = T2Set(f_recs, f_kids, dev, args.all_visit_targets, t2.slots)
            ds_f.teacher = None
            ds_f.min_support = args.min_cell_support
            ds_f.per_record_norm = args.t2_per_record_norm
            ds_f.stage_weights = t2_stage_weights
            ds_f.ranks = None
            ds_f.kth = None
            ho_f = torch.arange(ds_f.n, device=dev)
        else:
            ds_f = None
            ho_f = torch.empty(0, dtype=torch.long, device=dev)
        f_t1_paths = sorted(glob.glob(os.path.join(fdir, "t1", "chunk_*.bin")))
        if f_t1_paths:
            r1_f, _, _ = load_chunks([os.path.join(fdir, "t1")], n_scalars=n_scalars)
            r1_f = r1_f[turn_records(r1_f)]
            xs1_f = SparseSet(r1_f, dev)
            ys1_f = torch.from_numpy(r1_f["target"].astype(np.float32)).to(dev)
            out1_f_np, has_out1_f_np = outcome_value_discounted(r1_f) if args.outcome_discount else _sl.outcome_value(r1_f)
            has_out1_f = torch.from_numpy(has_out1_f_np).to(dev)
            out1_f = torch.from_numpy(out1_f_np).to(dev)
            vis1_f = torch.from_numpy(r1_f["visits"].astype(np.float32)).to(dev)
            has_fast_vis_f = bool((vis1_f == 0).any().item())
            n_fast_out_f = int(((vis1_f == 0) & has_out1_f).sum().item()) if has_fast_vis_f else 0
            ho1_f = torch.arange(len(r1_f), device=dev)
            ho1_search_f = ho1_f[vis1_f[ho1_f] > 0] if has_fast_vis_f else ho1_f
        else:
            xs1_f = None
            ys1_f = torch.empty(0, device=dev)
            vis1_f = torch.empty(0, device=dev)
            out1_f = torch.empty(0, device=dev)
            has_out1_f = torch.empty(0, dtype=torch.bool, device=dev)
            has_fast_vis_f = False
            n_fast_out_f = 0
            ho1_f = torch.empty(0, dtype=torch.long, device=dev)
            ho1_search_f = ho1_f
        f_t1e_paths = sorted(glob.glob(os.path.join(fdir, "t1e", "chunk_*.bin")))
        if args.lview and f_t1e_paths:
            es_f, _, _ = ESet.from_dirs([fdir], dev, min_visits=args.energy_min_group_visits, n_scalars=n_scalars)
            hoe_f_cpu = torch.arange(es_f.n, dtype=torch.int64) if es_f is not None else torch.empty(0, dtype=torch.int64)
        else:
            es_f = None
            hoe_f_cpu = None
        fixed_final = holdout(
            ds=ds_f, ho=ho_f,
            xs1=xs1_f, ys1=ys1_f, vis1=vis1_f, out1=out1_f, has_out1=has_out1_f,
            has_fast_vis=has_fast_vis_f, n_fast_out=n_fast_out_f, ho1=ho1_f, ho1_search=ho1_search_f,
            es=es_f, hoe_cpu=hoe_f_cpu, dsk=None, hok=None,
        )
        print("fixed_holdout after:", json.dumps(fixed_final))
    save_meta = {
        "t1": args.t1,
        "init": args.init,
        "data": args.data,
        "records": ds.n,
        "t1_records": len(r1),
        "holdout_before": base,
        "holdout": final,
        "average": args.average,
        "steps": steps,
        "train_seconds": time.time() - t0,
    }
    if fixed_final is not None:
        save_meta["fixed_holdout"] = fixed_final
    if grad_norm_mean is not None:
        save_meta["grad_norm_mean"] = grad_norm_mean
        save_meta["grad_norm_max"] = grad_norm_max
    save(save_meta)
    final_summary = {"holdout": final, "records": ds.n, "t1_records": len(r1), "steps": steps}
    if grad_norm_mean is not None:
        final_summary["grad_norm_mean"] = round(grad_norm_mean, 6)
        final_summary["grad_norm_max"] = round(grad_norm_max, 6)
    print("final", json.dumps(final_summary))
    mem("save + export")


if __name__ == "__main__":
    main()
