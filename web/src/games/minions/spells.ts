/** Full-46 Minions Spell Era taxonomy, terrain definitions, per-unit duration
 *  decoding (`UnitDur`), and backend catalog hydration.
 *
 *  Strict alignment with `crates/games/minions/src/spells.rs` (46 canonical
 *  spell IDs `0..45`), `units.rs` (`TerrainKind`), and `game.rs` (`MinionsMove`
 *  wire tags `10..=15`). Runtime catalog data returned by `/latapi/spells` (or
 *  equivalent backend endpoint) can hydrate/override descriptions & metadata via
 *  `setRuntimeSpellCatalog` so UI text never drifts from the Rust backend.
 */

// ── Terrains (units.rs::TerrainKind) ─────────────────────────────────────────

export type TerrainId = 0 | 1 | 2 | 3;

export interface TerrainInfo {
  id: TerrainId;
  key: "firestorm" | "earthquake" | "flood" | "whirlwind";
  name: string;
  short: string;
  glyph: string;
  rule: string;
  /** Primary accent / border colour on the hex board. */
  color: string;
  /** Translucent hex fill tint. */
  fill: string;
  /** Contrasting dark ink / badge bg. */
  badgeBg: string;
}

export const TERRAINS: readonly TerrainInfo[] = [
  {
    id: 0,
    key: "firestorm",
    name: "Firestorm",
    short: "Fire",
    glyph: "🔥",
    rule: "Only units with Defense ≥ 4 may enter or occupy.",
    color: "#f97316",
    fill: "rgba(249, 115, 22, 0.24)",
    badgeBg: "#431407",
  },
  {
    id: 1,
    key: "earthquake",
    name: "Earthquake",
    short: "Quake",
    glyph: "⚡",
    rule: "Only units with Speed ≥ 2 may enter or occupy.",
    color: "#eab308",
    fill: "rgba(234, 179, 8, 0.22)",
    badgeBg: "#422006",
  },
  {
    id: 2,
    key: "flood",
    name: "Flood",
    short: "Flood",
    glyph: "≈",
    rule: "Only Flying units may enter or occupy.",
    color: "#06b6d4",
    fill: "rgba(6, 182, 212, 0.25)",
    badgeBg: "#083344",
  },
  {
    id: 3,
    key: "whirlwind",
    name: "Whirlwind",
    short: "Wind",
    glyph: "◎",
    rule: "Only Persistent units may enter or occupy.",
    color: "#a855f7",
    fill: "rgba(168, 85, 247, 0.23)",
    badgeBg: "#3b0764",
  },
] as const;

export const TERRAIN_BY_KEY: Record<string, TerrainInfo> = Object.fromEntries(
  TERRAINS.map((t) => [t.key, t]),
);

export const NUM_TERRAINS = 4;
export const NO_CELL = 0xff;

// ── Spell Taxonomy (spells.rs::SpellId / SPELL_META) ─────────────────────────

export const NUM_SPELLS = 46;
export const MAX_SPELLS_WAVE = 6;

export const WILD_CARD_MODE_DAMAGE = 0xfe;
export const WILD_CARD_MODE_UNSUMMON = 0xfd;

export const WAVE1_SPELL_MASK = (((1n << 11n) - 1n) << 27n) | (1n << 44n);
export const CAT3_SPELL_MASK = ((1n << 7n) - 1n) << 20n;
export const WAVE2_SPELL_MASK = WAVE1_SPELL_MASK | CAT3_SPELL_MASK;
export const CAT2B_SPELL_MASK = ((1n << 6n) - 1n) << 14n;
export const BLOCKADE_SPELL_MASK = 1n << 43n;
export const WAVE3_SPELL_MASK = WAVE2_SPELL_MASK | CAT2B_SPELL_MASK | BLOCKADE_SPELL_MASK;
export const CAT1_SPELL_MASK = (1n << 8n) - 1n;
export const WAVE4_SPELL_MASK = WAVE3_SPELL_MASK | CAT1_SPELL_MASK | (1n << 45n);
export const WAVE5_ONLY_SPELL_MASK = (1n << 13n) | (((1n << 5n) - 1n) << 38n);
export const WAVE5_SPELL_MASK = WAVE4_SPELL_MASK | WAVE5_ONLY_SPELL_MASK;
export const CAT2A_SPELL_MASK = ((1n << 5n) - 1n) << 8n;
export const FULL_46_SPELL_MASK = (1n << 46n) - 1n;
export const WAVE6_SPELL_MASK = FULL_46_SPELL_MASK;

export function spellMaskForWave(wave: number): bigint {
  switch (wave) {
    case 0: return 0n;
    case 1: return WAVE1_SPELL_MASK;
    case 2: return WAVE2_SPELL_MASK;
    case 3: return WAVE3_SPELL_MASK;
    case 4: return WAVE4_SPELL_MASK;
    case 5: return WAVE5_SPELL_MASK;
    case 6: return WAVE6_SPELL_MASK;
    default: return 0n;
  }
}

export function waveFromActiveMask(mask: bigint): number {
  if (mask === 0n) return 0;
  if (mask === WAVE1_SPELL_MASK) return 1;
  if (mask === WAVE2_SPELL_MASK) return 2;
  if (mask === WAVE3_SPELL_MASK) return 3;
  if (mask === WAVE4_SPELL_MASK) return 4;
  if (mask === WAVE5_SPELL_MASK) return 5;
  if (mask === WAVE6_SPELL_MASK) return 6;
  // Fallback: highest wave whose added spells are represented.
  if ((mask & CAT2A_SPELL_MASK) !== 0n) return 6;
  if ((mask & WAVE5_ONLY_SPELL_MASK) !== 0n) return 5;
  if ((mask & (CAT1_SPELL_MASK | (1n << 45n))) !== 0n) return 4;
  if ((mask & (CAT2B_SPELL_MASK | BLOCKADE_SPELL_MASK)) !== 0n) return 3;
  if ((mask & CAT3_SPELL_MASK) !== 0n) return 2;
  return 1;
}

export type SpellCategory =
  | "cat1a"
  | "cat1b"
  | "cat1c"
  | "cat2a"
  | "cat2b"
  | "cat3a"
  | "cat3b"
  | "cat4a"
  | "cat4b"
  | "cat4c"
  | "cat4d";

export type SpellTargetMode =
  | "global"       // 0 targets (Drain, ManaWell, Repeat) -> CastSpell(id, NO_CELL)
  | "friendly"     // 1 friendly unit -> CastSpell(id, cell)
  | "enemy"        // 1 enemy unit -> CastSpell(id, cell)
  | "cell"         // 1 hex (Normalize, Blockade, Farspawn) -> CastSpell(id, cell)
  | "pair"         // 2 hexes (Reposition, Portal, Retreat, RaiseZombie, Firestorm..Whirlwind, Stumble..Trap, Cleave..IntoTheVoid) -> CastSpell2
  | "wild_card"    // enemy + (dst cell | damage | unsummon) -> CastSpell2
  | "terraform";   // anchor + dst + terrain kind (0..3) -> CastSpell3

export interface SpellMeta {
  id: number;
  name: string;
  label: string;
  cost: number;
  cantrip: boolean;
  duration: boolean;
  banner: boolean;
  copies: number;
  wave: number;
  category: SpellCategory;
  targetMode: SpellTargetMode;
  targetHint: string;
  description: string;
}

export const SPELL_CATEGORY_STYLE: Record<SpellCategory, { label: string; color: string; bg: string }> = {
  cat1a: { label: "Combat · Finish", color: "#f87171", bg: "rgba(239,68,68,0.16)" },
  cat1b: { label: "Combat · Crit", color: "#fb7185", bg: "rgba(244,63,94,0.16)" },
  cat1c: { label: "Combat · Strike", color: "#f97316", bg: "rgba(249,115,22,0.16)" },
  cat2a: { label: "Displace / Doom", color: "#fbbf24", bg: "rgba(245,158,11,0.16)" },
  cat2b: { label: "Terrain", color: "#2dd4bf", bg: "rgba(20,184,166,0.16)" },
  cat3a: { label: "Positioning", color: "#38bdf8", bg: "rgba(56,189,248,0.16)" },
  cat3b: { label: "Spawning", color: "#4ade80", bg: "rgba(74,222,128,0.16)" },
  cat4a: { label: "Duration · Stat", color: "#a78bfa", bg: "rgba(167,139,250,0.16)" },
  cat4b: { label: "Economy · Drain", color: "#e879f9", bg: "rgba(232,121,249,0.16)" },
  cat4c: { label: "Banner / Aura", color: "#818cf8", bg: "rgba(129,140,248,0.16)" },
  cat4d: { label: "Meta / Mana", color: "#facc15", bg: "rgba(250,204,21,0.16)" },
};

function sm(
  id: number,
  name: string,
  label: string,
  cost: number,
  cantrip: boolean,
  duration: boolean,
  banner: boolean,
  copies: number,
  wave: number,
  category: SpellCategory,
  targetMode: SpellTargetMode,
  targetHint: string,
  description: string,
): SpellMeta {
  return { id, name, label, cost, cantrip, duration, banner, copies, wave, category, targetMode, targetHint, description };
}

/** Static canonical fallback table for all 46 spells (exact `spells.rs::SPELL_META` order). */
export const DEFAULT_SPELL_CATALOG: readonly SpellMeta[] = [
  // Cat 1a: Damaged-Enemy Finishers (0..2)
  sm(0, "fester", "Fester", 0, false, false, false, 10, 4, "cat1a", "enemy", "Damaged enemy minion", "Deal +1 damage to a damaged enemy minion."),
  sm(1, "dismember", "Dismember", 1, false, false, false, 2, 4, "cat1a", "enemy", "Damaged enemy minion", "Deal +3 damage to a damaged enemy minion."),
  sm(2, "unsummon", "Unsummon", 0, false, false, false, 10, 4, "cat1a", "enemy", "Damaged enemy minion", "Unsummon a damaged enemy minion (1 dmg if Persistent)."),
  // Cat 1b: Attack Multiplier (3)
  sm(3, "critical_hit", "Critical Hit", 1, false, false, false, 2, 4, "cat1b", "enemy", "Enemy unit", "Next attack on target enemy deals double damage."),
  // Cat 1c: Post-Attack Additional Attacks (4..7)
  sm(4, "cleave", "Cleave", 0, false, false, false, 2, 4, "cat1c", "pair", "Attacker → adjacent enemy", "After attacking, deal 1 dmg to another enemy adjacent to attacker & target."),
  sm(5, "sunder", "Sunder", 1, false, false, false, 2, 4, "cat1c", "pair", "Attacker → enemy", "After attacking, deal extra damage equal to attacker's attack."),
  sm(6, "into_the_void", "Into the Void", 1, false, false, false, 2, 4, "cat1c", "pair", "Attacker → enemy", "After attacking, unsummon target (2 dmg if Persistent)."),
  sm(7, "unholy_might", "Unholy Might", 0, false, false, false, 2, 4, "cat1c", "enemy", "Enemy unit", "Grant bonus unsummon strike on damaged enemy."),
  // Cat 2a: Surviving-Enemy Displacement & Doom (8..13)
  sm(8, "stumble", "Stumble", 0, false, false, false, 10, 6, "cat2a", "pair", "Enemy minion → adjacent hex", "Move an enemy minion 1 hex."),
  sm(9, "double_stumble", "Double Stumble", 1, false, false, false, 2, 6, "cat2a", "pair", "Enemy minion → hex (≤2)", "Move an enemy minion up to 2 hexes."),
  sm(10, "force_back", "Force Back", 0, true, false, false, 2, 6, "cat2a", "pair", "Enemy minion → hex away", "Cantrip. Push an enemy minion 1 hex farther away."),
  sm(11, "wild_card", "Wild Card", 1, false, false, false, 2, 6, "cat2a", "wild_card", "Enemy → move / +1 dmg / unsummon", "Choose: move enemy 1 hex, deal +1 dmg, or unsummon."),
  sm(12, "trap", "Trap", 1, false, false, false, 2, 6, "cat2a", "pair", "Enemy minion → hex", "Displace & trap an enemy minion."),
  sm(13, "impending_doom", "Impending Doom", 1, false, true, true, 2, 5, "cat2a", "enemy", "Enemy minion", "Banner. Kills target if it leaves play or at end of next turn."),
  // Cat 2b: Terrain (14..19)
  sm(14, "normalize", "Normalize", 0, true, false, false, 2, 3, "cat2b", "cell", "Terrain hex", "Cantrip. Remove terrain from a hex."),
  sm(15, "firestorm", "Firestorm", 0, false, false, false, 2, 3, "cat2b", "pair", "Anchor → destination hex", "Place Firestorm terrain (Def ≥ 4 only)."),
  sm(16, "earthquake", "Earthquake", 0, false, false, false, 2, 3, "cat2b", "pair", "Anchor → destination hex", "Place Earthquake terrain (Speed ≥ 2 only)."),
  sm(17, "flood", "Flood", 0, false, false, false, 2, 3, "cat2b", "pair", "Anchor → destination hex", "Place Flood terrain (Flying only)."),
  sm(18, "whirlwind", "Whirlwind", 0, false, false, false, 2, 3, "cat2b", "pair", "Anchor → destination hex", "Place Whirlwind terrain (Persistent only)."),
  sm(19, "terraform", "Terraform", 1, false, false, false, 2, 3, "cat2b", "terraform", "Anchor → destination + terrain", "Place any of the 4 terrains at target hex."),
  // Cat 3a: Friendly Positioning (20..22)
  sm(20, "reposition", "Reposition", 0, false, false, false, 10, 2, "cat3a", "pair", "Friendly minion → adjacent hex", "Move a friendly minion 1 hex without spending its move."),
  sm(21, "portal", "Portal", 0, false, false, false, 2, 2, "cat3a", "pair", "Friendly minion ↔ friendly minion", "Swap positions of two friendly minions."),
  sm(22, "retreat", "Retreat", 0, true, false, false, 2, 2, "cat3a", "pair", "Friendly minion → hex", "Cantrip. Pull a friendly minion back toward safety."),
  // Cat 3b: Spawn Enablers & Free Spawn (23..26)
  sm(23, "spawn", "Spawn", 0, false, false, false, 2, 2, "cat3b", "friendly", "Friendly minion", "Grant Spawn to a friendly minion this turn."),
  sm(24, "lesser_spawn", "Lesser Spawn", 0, true, false, true, 2, 2, "cat3b", "friendly", "Friendly minion", "Cantrip. Grant single-use Spawn to a friendly minion this turn."),
  sm(25, "farspawn", "Farspawn", 0, false, false, true, 2, 2, "cat3b", "cell", "Empty hex", "Allow spawning a reinforcement onto a distant empty hex."),
  sm(26, "raise_zombie", "Raise Zombie", 0, false, false, false, 2, 2, "cat3b", "pair", "Anchor → empty hex", "Create a free exhausted Zombie on target hex."),
  // Cat 4a: EOT Durations — Stat / Keyword Modifiers (27..36) [Wave 1]
  sm(27, "shield", "Shield", 0, false, true, false, 10, 1, "cat4a", "friendly", "Friendly minion", "Double target's Defense and grant +1 Ward until your next turn."),
  sm(28, "protection", "Protection", 0, true, true, false, 2, 1, "cat4a", "friendly", "Friendly minion", "Cantrip. Grant +3 Defense until your next turn."),
  sm(29, "persistent", "Persistent", 0, false, true, false, 2, 1, "cat4a", "friendly", "Friendly minion", "Grant Persistent until your next turn."),
  sm(30, "weaken", "Weaken", 0, true, true, false, 2, 1, "cat4a", "enemy", "Enemy minion", "Cantrip. Reduce target's Attack by 1 until your next turn."),
  sm(31, "nerf", "Nerf", 0, true, true, false, 2, 1, "cat4a", "enemy", "Enemy minion", "Cantrip. Reduce target's Attack by 2 (min 1) until your next turn."),
  sm(32, "ray_of_enfeeblement", "Ray of Enfeeblement", 0, false, true, false, 2, 1, "cat4a", "enemy", "Enemy minion", "Set target's Attack to 1 until your next turn."),
  sm(33, "freeze_ray", "Freeze Ray", 1, false, true, false, 2, 1, "cat4a", "enemy", "Enemy minion", "Set target's Attack to 0 (or freeze *) until your next turn."),
  sm(34, "lumbering", "Lumbering", 0, false, true, false, 2, 1, "cat4a", "enemy", "Enemy minion", "Make target Lumbering until your next turn."),
  sm(35, "shackle", "Shackle", 0, false, true, false, 2, 1, "cat4a", "enemy", "Enemy minion", "Clamp target's Speed and Range to 1 until your next turn."),
  sm(36, "wing_clip", "Wing Clip", 0, true, true, false, 2, 1, "cat4a", "enemy", "Enemy minion", "Cantrip. Remove Flying from target until your next turn."),
  // Cat 4b: Opponent Economy (37) [Wave 1]
  sm(37, "drain", "Drain", 0, true, true, false, 2, 1, "cat4b", "global", "Global (no target)", "Cantrip. Drain 1 mana from opponent on their next turn."),
  // Cat 4c: Stateful Triggers, Auras & Blockade (38..43)
  sm(38, "taunt", "Taunt", 0, false, true, true, 2, 5, "cat4c", "friendly", "Friendly minion", "Banner. Adjacent enemies must attack this unit if able."),
  sm(39, "sticky", "Sticky", 0, false, true, true, 2, 5, "cat4c", "friendly", "Friendly minion", "Banner. Adjacent enemy minions cannot move away."),
  sm(40, "absorb", "Absorb", 0, false, true, true, 2, 5, "cat4c", "friendly", "Friendly minion", "Banner. Negate the next attack against this minion."),
  sm(41, "undying", "Undying", 1, false, true, true, 2, 5, "cat4c", "friendly", "Friendly minion", "Banner. If killed, revive in place with friendly durations cleared."),
  sm(42, "soul_catcher", "Soul Catcher", 0, true, true, true, 2, 5, "cat4c", "friendly", "Friendly minion", "Cantrip Banner. Gain bonus gold/soul when this minion kills or dies."),
  sm(43, "blockade", "Blockade", 0, false, true, false, 2, 3, "cat4c", "cell", "Empty hex", "Block movement onto an empty hex until your next turn."),
  // Cat 4d: Economy & Meta (44..45)
  sm(44, "mana_well", "Mana Well", 0, false, false, false, 2, 1, "cat4d", "global", "Global (no target)", "Gain +2 mana this turn (and +1 debt on future turns if applicable)."),
  sm(45, "repeat", "Repeat", 1, false, false, false, 2, 4, "cat4d", "global", "Global (no target)", "Repeat / recover a spell effect this turn."),
];

let runtimeCatalog: SpellMeta[] | null = null;
const SPELL_BY_NAME_DEFAULT: Record<string, SpellMeta> = Object.fromEntries(
  DEFAULT_SPELL_CATALOG.map((s) => [s.name, s]),
);

/** Shape accepted from backend `GET /latapi/spells/catalog` (contract #32). */
export interface BackendSpellCatalogEntry {
  id: number;
  name: string;
  display_name?: string;
  label?: string;
  cost?: number;
  cantrip?: boolean;
  duration?: boolean;
  banner?: boolean;
  copies?: number;
  deck_count?: number;
  wave?: number;
  category?: string;
  target_type?: string;
  target_kind?: string;
  target_mode?: string;
  move_arity?: number;
  target_hint?: string;
  description?: string;
}

export interface BackendNecroCatalogEntry {
  name: string;
  adv_slot: number | null;
  min_wave: number;
  defense: number;
  attack: string;
  speed: number;
  range: number;
  ward: number;
  inf_mana: boolean;
  terrain_spawn: string[];
  flurry: boolean;
  blink: boolean;
  flying: boolean;
  lumbering: boolean;
  persistent: boolean;
  spawn: boolean;
}

export interface BackendTerrainCatalogEntry {
  id: number;
  name: string;
  spell_id: number;
  rule: string;
}

export interface SpellCatalogResponse {
  board_n: number;
  num_spells: number;
  max_wave: number;
  wave_masks: Record<string, string>;
  spells: BackendSpellCatalogEntry[];
  necros: BackendNecroCatalogEntry[];
  terrains: BackendTerrainCatalogEntry[];
  lattice_stages: string[];
  card_settlement_phases: string[];
}

export interface SpellHandItemJson {
  id: number;
  name: string;
  count: number;
}

export interface SpellOfferItemJson {
  id: number;
  name: string;
}

export interface TerrainJson {
  kind: string;
  kind_id: number;
  cell: number;
  cell_name: string;
  xy: [number, number];
  owner: number | null;
}

export interface BlockadeJson {
  cell: number;
  cell_name: string;
  xy: [number, number];
  owner: 0 | 1;
}

export interface UnitDurJson {
  cell?: number;
  cell_name?: string;
  xy?: [number, number];
  def_shift: number;
  def_add: number;
  ward_bonus: number;
  atk_mod: number | null;
  frozen_sym: boolean;
  persistent: boolean;
  lumbering: boolean;
  shackle: boolean;
  wing_clip: boolean;
  taunt: boolean;
  sticky: boolean;
  undying: boolean;
  absorb: number;
  soul_catcher: number;
  impending_doom: number;
  banner_count: number;
}

export interface SpellStateJson {
  spells_wave: number;
  active_mask: string;
  active_mask_u64: number;
  offer_mode: boolean;
  mana: number;
  mana_debt: number;
  inf_mana: boolean;
  mana_well_used: boolean;
  mana_drains: [number, number];
  repeat_spell: boolean;
  terrain_necro_just_picked: [boolean, boolean];
  spell_hand: SpellHandItemJson[];
  spell_hand_counts: number[];
  opp_hand_count: number;
  reveal: boolean;
  opp_spell_hand: SpellHandItemJson[] | null;
  hands: [number[], number[]] | null;
  deck_total: number;
  spell_deck_counts: number[] | null;
  spell_discard_counts: number[];
  discard_total: number;
  my_passed_counts: number[];
  pub_passed_cnt: [number, number];
  spell_offer: SpellOfferItemJson[] | null;
  offer_pending: boolean;
  offer_must_pick: boolean;
  terrains: TerrainJson[];
  blockades: BlockadeJson[];
  durations: UnitDurJson[];
}

export interface StateJson {
  board_n: number;
  side: number;
  phase: number;
  phase_name: "attack" | "spawn";
  turn: number;
  ply: number;
  winner: number;
  terminal: boolean;
  money: [number, number];
  scores: [number, number];
  points_to_win: number;
  turn_cap: number;
  spawn_locked: boolean;
  post_reset_same_turn: boolean;
  adv_necro_sel: boolean;
  necros_used: [number, number];
  necro_pick_pending: [boolean, boolean];
  spells_enabled: boolean;
  spells_wave: number;
  spells: SpellStateJson | null;
}

export interface LegalMoveItem {
  type: string;
  label: string;
  mv_hex: string;
  spell?: string | null;
  spell_id?: number | null;
  target?: string | null;
  target_xy?: [number, number] | null;
  target2?: string | null;
  target2_xy?: [number, number] | null;
  mode?: "damage" | "unsummon" | null;
  arg?: number | null;
  terrain?: string | null;
  terrain_id?: number | null;
  unit?: string | null;
  unit_xy?: [number, number] | null;
  dst?: string | null;
  dst_xy?: [number, number] | null;
  idx?: number | null;
  slot?: number | null;
  necro?: string | null;
}

export interface LegalMovesResponse {
  board_n?: number;
  moves: LegalMoveItem[];
  spells_enabled?: boolean;
  necro_pick_pending?: [boolean, boolean] | boolean;
  offer_pending?: boolean;
  offer_must_pick?: boolean;
  state_json?: StateJson;
}

export interface ApplyMoveResponse {
  state: string;
  move_label?: string;
  state_json?: StateJson;
}

export interface NewGameApiResponse {
  board_n: number;
  seed: number;
  spells_wave: number;
  state: string;
  state_json?: StateJson;
}

export interface NetCapabilities {
  dir: string;
  n_scalars: number;
  lv_slots: number;
  d_unit: number;
  sparse_planes: number;
  arb_roster: boolean;
  arb_folded: boolean;
  per_side_necro: boolean;
  spells_capable: boolean;
  full46_capable: boolean;
  dur21: boolean;
  flags8: boolean;
  t1_split_global?: boolean;
  has_gen_core?: boolean;
  has_board_ebm?: boolean;
}

/** Merge authoritative backend spell catalog into the runtime lookup table. */
export function setRuntimeSpellCatalog(entries: readonly BackendSpellCatalogEntry[] | null): void {
  if (!entries || entries.length === 0) {
    runtimeCatalog = null;
    return;
  }
  const next = DEFAULT_SPELL_CATALOG.map((d) => ({ ...d }));
  for (const e of entries) {
    if (!Number.isInteger(e.id) || e.id < 0 || e.id >= NUM_SPELLS) continue;
    const base = next[e.id];
    next[e.id] = {
      ...base,
      name: e.name || base.name,
      label: e.display_name || e.label || formatSpellName(e.name || base.name),
      cost: e.cost ?? base.cost,
      cantrip: e.cantrip ?? base.cantrip,
      duration: e.duration ?? base.duration,
      banner: e.banner ?? base.banner,
      copies: e.deck_count ?? e.copies ?? base.copies,
      wave: e.wave ?? base.wave,
      targetHint: e.target_hint || base.targetHint,
      description: e.description || base.description,
    };
  }
  runtimeCatalog = next;
}

export function getSpellCatalog(): readonly SpellMeta[] {
  return runtimeCatalog ?? DEFAULT_SPELL_CATALOG;
}

export function spellMetaById(id: number): SpellMeta | null {
  const cat = getSpellCatalog();
  return Number.isInteger(id) && id >= 0 && id < cat.length ? cat[id] : null;
}

export function spellMetaByName(name: string): SpellMeta | null {
  const key = name.trim().toLowerCase().replace(/[\s-]+/g, "_");
  const cat = runtimeCatalog;
  if (cat) {
    const found = cat.find((s) => s.name === key);
    if (found) return found;
  }
  return SPELL_BY_NAME_DEFAULT[key] ?? null;
}

export function formatSpellName(name: string): string {
  const found = spellMetaByName(name);
  if (found) return found.label;
  return name
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

// ── Per-Unit Durations (`UnitDur`, 8B, exact parity with spells.rs) ──────────

export const DUR_PERSISTENT = 1 << 0;
export const DUR_LUMBERING = 1 << 1;
export const DUR_SHACKLE = 1 << 2;
export const DUR_WING_CLIP = 1 << 3;
export const DUR_ATK_MOD = 1 << 4;
export const DUR_FROZEN_SYM = 1 << 5;
export const DUR_DOOM_SHIFT = 6;
export const DUR_DOOM_MASK = 0xc0;

export const DEF_SHIFT_MASK = 0x0f;
export const FRIENDLY_DUP_SHIFT = 4;
export const FRIENDLY_DUP_MASK = 0x30;

export const BANNER_ABSORB_MASK = 0x03;
export const BANNER_SOUL_CATCHER_SHIFT = 2;
export const BANNER_SOUL_CATCHER_MASK = 0x0c;
export const BANNER_TAUNT = 1 << 4;
export const BANNER_STICKY = 1 << 5;
export const BANNER_UNDYING = 1 << 6;

export interface UnitDur {
  defShift: number;
  wardBonus: number;
  defAdd: number;
  atkVal: number;
  flags: number;
  banners: number;
}

export function decodeUnitDurBytes(b: Uint8Array, offset = 0): UnitDur {
  const dv = new DataView(b.buffer, b.byteOffset + offset, 8);
  return {
    defShift: b[offset],
    wardBonus: b[offset + 1],
    defAdd: dv.getUint16(2, true),
    atkVal: dv.getInt16(4, true),
    flags: b[offset + 6],
    banners: b[offset + 7],
  };
}

export function encodeUnitDurBytes(d: UnitDur): Uint8Array {
  const out = new Uint8Array(8);
  const dv = new DataView(out.buffer);
  out[0] = d.defShift & 0xff;
  out[1] = d.wardBonus & 0xff;
  dv.setUint16(2, d.defAdd & 0xffff, true);
  dv.setInt16(4, d.atkVal, true);
  out[6] = d.flags & 0xff;
  out[7] = d.banners & 0xff;
  return out;
}

export function isUnitDurEmpty(d: UnitDur | null | undefined): boolean {
  if (!d) return true;
  return (
    d.defShift === 0 &&
    d.wardBonus === 0 &&
    d.defAdd === 0 &&
    d.atkVal === 0 &&
    d.flags === 0 &&
    d.banners === 0
  );
}

export interface DurationBadge {
  key: string;
  short: string;
  label: string;
  detail: string;
  tone: "buff" | "debuff" | "banner" | "doom";
  color: string;
}

/** Human-readable & hex-overlay badges for one cell's active `UnitDur`. */
export function durationBadgesOf(d: UnitDur | null | undefined): DurationBadge[] {
  if (!d || isUnitDurEmpty(d)) return [];
  const out: DurationBadge[] = [];
  const shieldStacks = d.defShift & DEF_SHIFT_MASK;
  if (shieldStacks > 0) {
    out.push({
      key: "shield",
      short: shieldStacks > 1 ? `SH${shieldStacks}` : "SH",
      label: shieldStacks > 1 ? `Shield ×${shieldStacks}` : "Shield",
      detail: `Defense ×${1 << shieldStacks}${d.wardBonus > 0 ? `, +${d.wardBonus} Ward` : ""}`,
      tone: "buff",
      color: "#38bdf8",
    });
  } else if (d.wardBonus > 0) {
    out.push({
      key: "ward",
      short: `W+${d.wardBonus}`,
      label: `Ward +${d.wardBonus}`,
      detail: `Opponent pays +${d.wardBonus} mana to target with spells`,
      tone: "buff",
      color: "#60a5fa",
    });
  }
  if (d.defAdd > 0) {
    out.push({
      key: "protection",
      short: `+${d.defAdd}D`,
      label: `Protection +${d.defAdd}`,
      detail: `+${d.defAdd} Defense until caster's next turn`,
      tone: "buff",
      color: "#4ade80",
    });
  }
  if ((d.flags & DUR_PERSISTENT) !== 0) {
    out.push({
      key: "persistent",
      short: "PER",
      label: "Persistent",
      detail: "Immune to Unsummon until caster's next turn",
      tone: "buff",
      color: "#a78bfa",
    });
  }
  const absorb = d.banners & BANNER_ABSORB_MASK;
  if (absorb > 0) {
    out.push({
      key: "absorb",
      short: absorb > 1 ? `AB${absorb}` : "AB",
      label: absorb > 1 ? `Absorb ×${absorb}` : "Absorb",
      detail: `Negates next ${absorb} attack${absorb > 1 ? "s" : ""}`,
      tone: "banner",
      color: "#22d3ee",
    });
  }
  if ((d.banners & BANNER_TAUNT) !== 0) {
    out.push({
      key: "taunt",
      short: "TNT",
      label: "Taunt",
      detail: "Adjacent enemies must attack this unit if able",
      tone: "banner",
      color: "#f59e0b",
    });
  }
  if ((d.banners & BANNER_STICKY) !== 0) {
    out.push({
      key: "sticky",
      short: "STK",
      label: "Sticky",
      detail: "Adjacent enemies cannot move away",
      tone: "banner",
      color: "#84cc16",
    });
  }
  if ((d.banners & BANNER_UNDYING) !== 0) {
    out.push({
      key: "undying",
      short: "UND",
      label: "Undying",
      detail: "Revives in place if killed (clears friendly durations)",
      tone: "banner",
      color: "#c084fc",
    });
  }
  const sc = (d.banners & BANNER_SOUL_CATCHER_MASK) >> BANNER_SOUL_CATCHER_SHIFT;
  if (sc > 0) {
    out.push({
      key: "soul_catcher",
      short: sc > 1 ? `SC${sc}` : "SC",
      label: sc > 1 ? `Soul Catcher ×${sc}` : "Soul Catcher",
      detail: `Soul Catcher banner (×${sc})`,
      tone: "banner",
      color: "#e879f9",
    });
  }
  if ((d.flags & DUR_FROZEN_SYM) !== 0) {
    out.push({
      key: "freeze_ray",
      short: "FRZ",
      label: "Frozen",
      detail: "Symbolic attack frozen to 0 until caster's next turn",
      tone: "debuff",
      color: "#67e8f9",
    });
  } else if ((d.flags & DUR_ATK_MOD) !== 0) {
    const eff = Math.max(0, d.atkVal);
    out.push({
      key: "atk_mod",
      short: `A=${eff}`,
      label: eff === 0 ? "Freeze Ray (0 atk)" : `Attack = ${eff}`,
      detail: `Numeric attack modified to ${eff} until caster's next turn`,
      tone: "debuff",
      color: "#fb923c",
    });
  }
  if ((d.flags & DUR_LUMBERING) !== 0) {
    out.push({
      key: "lumbering",
      short: "LMB",
      label: "Lumbering",
      detail: "Cannot both move and attack this turn",
      tone: "debuff",
      color: "#f97316",
    });
  }
  if ((d.flags & DUR_SHACKLE) !== 0) {
    out.push({
      key: "shackle",
      short: "SHK",
      label: "Shackle",
      detail: "Speed and Range clamped to 1",
      tone: "debuff",
      color: "#f43f5e",
    });
  }
  if ((d.flags & DUR_WING_CLIP) !== 0) {
    out.push({
      key: "wing_clip",
      short: "WCL",
      label: "Wing Clip",
      detail: "Loses Flying until caster's next turn",
      tone: "debuff",
      color: "#fb7185",
    });
  }
  const doom = (d.flags & DUR_DOOM_MASK) >> DUR_DOOM_SHIFT;
  if (doom > 0) {
    out.push({
      key: "impending_doom",
      short: doom > 1 ? `DM${doom}` : "DM",
      label: doom > 1 ? `Impending Doom ×${doom}` : "Impending Doom",
      detail: "Target dies if it leaves play or at end of next turn",
      tone: "doom",
      color: "#ef4444",
    });
  }
  return out;
}

/** Effective defense of a unit after applying `UnitDur` (`(base << defShift) + defAdd`). */
export function effectiveDefense(baseDefense: number, dur: UnitDur | null | undefined): number {
  if (!dur) return baseDefense;
  const shift = dur.defShift & DEF_SHIFT_MASK;
  const scaled = shift > 0 ? baseDefense * (1 << Math.min(shift, 10)) : baseDefense;
  return scaled + dur.defAdd;
}

/** Effective ward of a unit (`baseWard + dur.wardBonus`). */
export function effectiveWard(baseWard: number, dur: UnitDur | null | undefined): number {
  return baseWard + (dur?.wardBonus ?? 0);
}
