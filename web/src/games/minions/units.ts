/** The unit table, shared by the board and the move record.
 *
 * One copy, because there were two and they disagreed: the record's private
 * copy had an extra unit in it and named every index above zombie wrongly.
 * The layout is already hand-duplicated across the Rust crate, the learner and
 * the record format, so the web side at least gets to have a single source.
 */

export interface UnitDef {
  name: string;
  ch: string;
  attack: string;
  damage: number; // 0 for unsummon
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
}

/** Index = unit byte in the payload. Must match crates/games/minions/src/units.rs. */
export const UNITS: UnitDef[] = [
  { name: "necromancer", ch: "N", attack: "unsummon", damage: 0, defense: 7, speed: 1, range: 1, cost: 0, rebate: 0, necromancer: true, persistent: true, spawn: true },
  { name: "zombie", ch: "Z", attack: "1", damage: 1, defense: 1, speed: 1, range: 1, cost: 2, rebate: 0, lumbering: true, spawn: true },
  { name: "skeleton", ch: "K", attack: "5", damage: 5, defense: 2, speed: 1, range: 1, cost: 4, rebate: 2, flying: true, persistent: true },
  { name: "serpent", ch: "R", attack: "3", damage: 3, defense: 1, speed: 2, range: 1, cost: 4, rebate: 2 },
  { name: "warg", ch: "W", attack: "1", damage: 1, defense: 1, speed: 3, range: 1, cost: 3, rebate: 1 },
  { name: "ghost", ch: "G", attack: "1", damage: 1, defense: 4, speed: 1, range: 1, cost: 3, rebate: 0, flying: true, persistent: true },
];
/** Buyable units, as unit indices (everything but the necromancer). Index =
 *  reinforcement slot (`Unit::reinforcement_slot` in units.rs). */
export const BUYABLE = [1, 2, 3, 4, 5];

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
