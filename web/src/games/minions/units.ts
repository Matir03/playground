/** The unit table, shared by the board and the move record.
 *
 * One copy, because there were two and they disagreed: the record's private
 * copy had an extra unit in it and named every index above zombie wrongly.
 * The layout is already hand-duplicated across the Rust crate, the learner and
 * the record format, so the web side at least gets to have a single source.
 *
 * Extended for arb24 variable rosters (`NUM_UNITS_EXT = 26`), Wave-3+ keywords
 * (`flurry`, `blink`, `ward`, `infMana`, `terrainSpawn`), and all 9 canonical
 * Spell-Era Necromancers (`basic`, `arcane`, `zombie`, `deadly`, `ranged`,
 * `flurry`, `mounted`, `mana`, `terrain`).
 */

import type { TerrainId } from "./spells";

export interface UnitDef {
  name: string;
  ch: string;
  attack: string;
  damage: number; // 0 for unsummon
  /** Number of unsummon stars (`1` for `*`, `2` for `**`, `3` for `***`, `0` for numeric damage). */
  unsummonCount?: number;
  defense: number;
  speed: number;
  range: number;
  cost: number;
  rebate: number;
  necromancer?: boolean;
  lumbering?: boolean;
  flying?: boolean;
  persistent?: boolean;
  spawn?: boolean;
  flurry?: boolean;
  blink?: boolean;
  ward?: number;
  infMana?: boolean;
  /** Native Wave-3+ `terrain_spawn` terrains (`0..3`: Firestorm, Earthquake, Flood, Whirlwind). */
  terrainSpawn?: readonly TerrainId[];
  occupied?: boolean;
}

// ── Wire bitflags (exact parity with crates/games/minions/src/units.rs) ──────

export const MAX_ROSTER_SLOTS = 24;
export const NUM_UNITS_EXT = 2 + MAX_ROSTER_SLOTS; // 26
export const NUM_BUYABLE_EXT = 1 + MAX_ROSTER_SLOTS; // 25

export const FLAG_NECRO = 1 << 0;
export const FLAG_LUMBERING = 1 << 1;
export const FLAG_FLYING = 1 << 2;
export const FLAG_PERSISTENT = 1 << 3;
export const FLAG_SPAWN = 1 << 4;
export const FLAG_UNSUMMON = 1 << 5;
export const FLAG_OCCUPIED = 1 << 6;

export const FLAG2_FLURRY = 1 << 0;
export const FLAG2_BLINK = 1 << 1;
export const FLAG2_WARD = 1 << 2;
export const FLAG2_INF_MANA = 1 << 3;
export const FLAG2_TERRAIN_FIRESTORM = 1 << 4;
export const FLAG2_TERRAIN_EARTHQUAKE = 1 << 5;
export const FLAG2_TERRAIN_FLOOD = 1 << 6;
export const FLAG2_TERRAIN_WHIRLWIND = 1 << 7;

export const FALLBACK_UNIT_NAMES: readonly string[] = [
  "necromancer",
  "zombie",
  "skeleton",
  "serpent",
  "warg",
  "ghost",
  "slot4",
  "slot5",
  "slot6",
  "slot7",
  "slot8",
  "slot9",
  "slot10",
  "slot11",
  "slot12",
  "slot13",
  "slot14",
  "slot15",
  "slot16",
  "slot17",
  "slot18",
  "slot19",
  "slot20",
  "slot21",
  "slot22",
  "slot23",
];

export const FALLBACK_UNIT_CHARS: readonly string[] = [
  "N", "Z", "K", "R", "W", "G",
  "A", "B", "C", "D", "E", "F", "H", "I", "J", "L", "M", "O", "P", "Q", "S", "T", "U", "V", "X", "Y",
];

/** Classic 6 units (index = unit byte in legacy/v4 payloads). Must match crates/games/minions/src/units.rs. */
export const UNITS: UnitDef[] = [
  { name: "necromancer", ch: "N", attack: "unsummon", damage: 0, unsummonCount: 1, defense: 7, speed: 1, range: 1, cost: 0, rebate: 0, necromancer: true, persistent: true, spawn: true, occupied: true },
  { name: "zombie", ch: "Z", attack: "1", damage: 1, defense: 1, speed: 1, range: 1, cost: 2, rebate: 0, lumbering: true, spawn: true, occupied: true },
  { name: "skeleton", ch: "K", attack: "5", damage: 5, defense: 2, speed: 1, range: 1, cost: 4, rebate: 2, flying: true, persistent: true, occupied: true },
  { name: "serpent", ch: "R", attack: "3", damage: 3, defense: 1, speed: 2, range: 1, cost: 4, rebate: 2, occupied: true },
  { name: "warg", ch: "W", attack: "1", damage: 1, defense: 1, speed: 3, range: 1, cost: 3, rebate: 1, occupied: true },
  { name: "ghost", ch: "G", attack: "1", damage: 1, defense: 4, speed: 1, range: 1, cost: 3, rebate: 0, flying: true, persistent: true, occupied: true },
];
/** Buyable classic units, as unit indices (everything but the necromancer). Index =
 *  reinforcement slot (`Unit::reinforcement_slot` in units.rs). */
export const BUYABLE = [1, 2, 3, 4, 5];

/** All 25 buyable unit indices (`1..=25`) in v5+ variable-roster states. */
export const BUYABLE_EXT: readonly number[] = Array.from({ length: NUM_BUYABLE_EXT }, (_, k) => k + 1);

/** Side colours, indexed by side (0 = yellow / first, 1 = blue / second). */
export const SIDE_FILL = ["#eab308", "#3b82f6"] as const;
/** Side names, indexed by side. */
export const SIDE_NAME = ["Yellow", "Blue"] as const;

/** Unit by its one-letter symbol (`N`, `Z`, `K`, `R`, `W`, `G`), as the engine's
 *  labels print it (`u.stats().ch.to_ascii_uppercase()`). */
export const UNIT_BY_CH: Record<string, { idx: number; def: UnitDef }> = Object.fromEntries(
  UNITS.map((def, idx) => [def.ch, { idx, def }]),
);

/** Unit index by its full name (`zombie`, ...), as `step_label` prints it. */
export const UNIT_BY_NAME: Record<string, { idx: number; def: UnitDef }> = Object.fromEntries(
  UNITS.map((def, idx) => [def.name, { idx, def }]),
);

// ── 9 Canonical Spell-Era Necromancers (units.rs::NECRO_CATALOG_WAVE3) ──────

export interface NecroSpec {
  name: string;
  label: string;
  def: UnitDef;
  baseIncome: number;
  extraZombies: number;
  /** Raw 8-byte UnitDef wire bytes for exact matching & re-encoding. */
  rawDefBytes?: Uint8Array;
}

export const ADV_NECRO_FULL_NAMES = [
  "arcane",
  "zombie",
  "deadly",
  "ranged",
  "flurry",
  "mounted",
  "mana",
  "terrain",
] as const;

export type AdvNecroName = (typeof ADV_NECRO_FULL_NAMES)[number];

export const NECRO_CATALOG_WAVE3: readonly NecroSpec[] = [
  {
    name: "basic",
    label: "Basic Necromancer",
    def: { ...UNITS[0] },
    baseIncome: 3,
    extraZombies: 0,
  },
  {
    name: "arcane",
    label: "Arcane Necromancer",
    def: { ...UNITS[0], name: "arcane necro", defense: 10 },
    baseIncome: 3,
    extraZombies: 0,
  },
  {
    name: "zombie",
    label: "Zombie Necromancer",
    def: { ...UNITS[0], name: "zombie necro", defense: 10 },
    baseIncome: 2,
    extraZombies: 1,
  },
  {
    name: "deadly",
    label: "Deadly Necromancer",
    def: {
      name: "deadly necro",
      ch: "N",
      attack: "10",
      damage: 10,
      unsummonCount: 0,
      defense: 15,
      speed: 1,
      range: 1,
      cost: 0,
      rebate: 0,
      necromancer: true,
      persistent: true,
      spawn: true,
      occupied: true,
    },
    baseIncome: 2,
    extraZombies: 0,
  },
  {
    name: "ranged",
    label: "Ranged Necromancer",
    def: { ...UNITS[0], name: "ranged necro", defense: 15, range: 2 },
    baseIncome: 2,
    extraZombies: 0,
  },
  {
    name: "flurry",
    label: "Flurry Necromancer",
    def: {
      ...UNITS[0],
      name: "flurry necro",
      attack: "unsummon",
      unsummonCount: 3,
      defense: 15,
      flying: true,
      flurry: true,
    },
    baseIncome: 2,
    extraZombies: 0,
  },
  {
    name: "mounted",
    label: "Mounted Necromancer",
    def: {
      ...UNITS[0],
      name: "mounted necro",
      defense: 15,
      speed: 2,
      lumbering: true,
    },
    baseIncome: 2,
    extraZombies: 0,
  },
  {
    name: "mana",
    label: "Mana Necromancer",
    def: {
      ...UNITS[0],
      name: "mana necro",
      defense: 10,
      infMana: true,
    },
    baseIncome: 2,
    extraZombies: 0,
  },
  {
    name: "terrain",
    label: "Terrain Necromancer",
    def: {
      ...UNITS[0],
      name: "terrain necro",
      defense: 10,
      terrainSpawn: [0, 1, 2, 3],
    },
    baseIncome: 2,
    extraZombies: 0,
  },
];

/** Decode an 8-byte wire `UnitDef` (`units.rs::UnitDef::from_bytes`). */
export function decodeUnitDefBytes(b: Uint8Array, offset: number, unitIdx: number): UnitDef | null {
  const attackDmg = b[offset];
  const defense = b[offset + 1];
  const speed = b[offset + 2];
  const range = b[offset + 3];
  const cost = b[offset + 4];
  const rebate = b[offset + 5];
  const flags = b[offset + 6];
  const flags2 = b[offset + 7];
  const occupied = (flags & FLAG_OCCUPIED) !== 0;
  if (!occupied) return null;

  const isUnsummon = (flags & FLAG_UNSUMMON) !== 0;
  const unsummonCount = isUnsummon ? (attackDmg === 0 ? 1 : attackDmg) : 0;
  const terrainSpawn: TerrainId[] = [];
  if ((flags2 & FLAG2_TERRAIN_FIRESTORM) !== 0) terrainSpawn.push(0);
  if ((flags2 & FLAG2_TERRAIN_EARTHQUAKE) !== 0) terrainSpawn.push(1);
  if ((flags2 & FLAG2_TERRAIN_FLOOD) !== 0) terrainSpawn.push(2);
  if ((flags2 & FLAG2_TERRAIN_WHIRLWIND) !== 0) terrainSpawn.push(3);

  const fallbackName = FALLBACK_UNIT_NAMES[unitIdx] ?? `unit${unitIdx}`;
  const fallbackCh = FALLBACK_UNIT_CHARS[unitIdx] ?? "?";
  // Match classic units when stats match exactly so classic labels stay familiar.
  const classic = unitIdx < UNITS.length ? UNITS[unitIdx] : null;
  const matchesClassic =
    classic &&
    classic.defense === defense &&
    classic.speed === speed &&
    classic.range === range &&
    classic.cost === cost &&
    classic.rebate === rebate &&
    !!classic.lumbering === ((flags & FLAG_LUMBERING) !== 0) &&
    !!classic.flying === ((flags & FLAG_FLYING) !== 0) &&
    !!classic.persistent === ((flags & FLAG_PERSISTENT) !== 0) &&
    !!classic.spawn === ((flags & FLAG_SPAWN) !== 0) &&
    (classic.attack === "unsummon") === isUnsummon &&
    (isUnsummon || classic.damage === attackDmg) &&
    flags2 === 0;

  return {
    name: matchesClassic ? classic.name : fallbackName,
    ch: matchesClassic ? classic.ch : fallbackCh,
    attack: isUnsummon ? "unsummon" : String(attackDmg),
    damage: isUnsummon ? 0 : attackDmg,
    unsummonCount,
    defense,
    speed,
    range,
    cost,
    rebate,
    necromancer: (flags & FLAG_NECRO) !== 0 || undefined,
    lumbering: (flags & FLAG_LUMBERING) !== 0 || undefined,
    flying: (flags & FLAG_FLYING) !== 0 || undefined,
    persistent: (flags & FLAG_PERSISTENT) !== 0 || undefined,
    spawn: (flags & FLAG_SPAWN) !== 0 || undefined,
    flurry: (flags2 & FLAG2_FLURRY) !== 0 || undefined,
    blink: (flags2 & FLAG2_BLINK) !== 0 || undefined,
    ward: (flags2 & FLAG2_WARD) !== 0 ? 1 : undefined,
    infMana: (flags2 & FLAG2_INF_MANA) !== 0 || undefined,
    terrainSpawn: terrainSpawn.length > 0 ? terrainSpawn : undefined,
    occupied: true,
  };
}

/** Decode a 10-byte wire `NecroSpec` (`units.rs::NecroSpec::from_bytes`). */
export function decodeNecroSpecBytes(b: Uint8Array, offset: number): NecroSpec {
  const def = decodeUnitDefBytes(b, offset, 0) ?? { ...UNITS[0] };
  const baseIncome = b[offset + 8];
  const extraZombies = b[offset + 9];
  const rawDefBytes = b.slice(offset, offset + 8);
  const matched = matchNecroCatalog(def, baseIncome, extraZombies);
  return {
    name: matched?.name ?? "custom",
    label: matched?.label ?? "Custom Necromancer",
    def: { ...def, name: matched ? `${matched.name} necro` : def.name },
    baseIncome,
    extraZombies,
    rawDefBytes,
  };
}

function matchNecroCatalog(def: UnitDef, baseIncome: number, extraZombies: number): NecroSpec | null {
  for (const n of NECRO_CATALOG_WAVE3) {
    const nd = n.def;
    if (
      n.baseIncome === baseIncome &&
      n.extraZombies === extraZombies &&
      nd.defense === def.defense &&
      nd.speed === def.speed &&
      nd.range === def.range &&
      nd.damage === def.damage &&
      (nd.unsummonCount ?? 0) === (def.unsummonCount ?? 0) &&
      !!nd.flying === !!def.flying &&
      !!nd.lumbering === !!def.lumbering &&
      !!nd.flurry === !!def.flurry &&
      !!nd.infMana === !!def.infMana &&
      (nd.terrainSpawn?.length ?? 0) === (def.terrainSpawn?.length ?? 0)
    ) {
      return n;
    }
  }
  return null;
}

/** Format a unit's attack string cleanly (`1`, `5`, `*`, `**`, `***`). */
export function formatUnitAttack(def: UnitDef): string {
  if (def.attack === "unsummon") {
    const k = def.unsummonCount ?? 1;
    return k <= 1 ? "*" : k <= 3 ? "*".repeat(k) : `${k}*`;
  }
  return String(def.damage);
}
