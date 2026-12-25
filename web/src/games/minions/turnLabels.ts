/** Parsing the engine's move labels, for either board size.
 *
 * Reads every label format the engine and the record print:
 *
 * - complete turns (`lattice_ui::turn_label`, the logged turns): whitespace-
 *   separated `Zc0→d1`, `d1✕e2`, `+Z`, `Z@b1`, or `pass`;
 * - tier-2 commitments (`StepState::step_label`), one per label: `move zombie
 *   c0d1`, `hold zombie c0`, `kill zombie e2`, `unsummon zombie e2`, `spare
 *   zombie e2`, `Z@b1`, `no spawn b1`. A fate names only its target (who
 *   attacks is decided later);
 * - the record's notation (`history.ts` `moveLabel`): `c0–d1`, `c0×d1`,
 *   `(a0 b0 c0)` cyclic moves, `+Z`, `Z@c0`;
 * - `MinionsMove`'s Display: `move c0d1`, `attack c0d1`, `cycle a0 b0`, `buy
 *   zombie`, `spawn zombie b1`.
 *
 * tree_serve.rs's decorations (`✕ impossible`, `✕ dead`, `⟶ end of turn`, `⟶ game
 * over`) and the UI's `◀ played` are stripped first. Cell names are the
 * engine's 0-based ones (`a0`..`g6`, `a0`..`j9`), validated against the board.
 */

import {
  type BoardSize,
  type DecodedBoard,
  damageOn,
  encodeCell,
  getBoardSpec,
  pieceSide,
  pieceUnit,
  unitDefFor,
} from "./boardModel";
import { isGeneralingToken } from "./generaling";
import { TERRAINS, formatSpellName, spellMetaById, spellMetaByName } from "./spells";
import { FALLBACK_UNIT_CHARS, UNITS, UNIT_BY_CH, UNIT_BY_NAME } from "./units";

export interface Marks {
  moves: [number, number][];
  attacks: [number, number][];
  /** [cell, unit letter]. */
  spawns: [number, string][];
  /** Unit letters bought (`+Z`). */
  buys: string[];
  /** Tier-2 commitments that name one cell. */
  holds: number[];
  kills: number[];
  unsummons: number[];
  spares: number[];
  noSpawns: number[];
  /** Exiled friendly minions (by pre-turn origin cell). */
  exiles: number[];
  /** Cyclic moves, as their cells in ring order. Their relocations are in `moves` too. */
  cycles: number[][];
  /** Single-cell spell targets (durations, finishers, normalize, blockade, farspawn). */
  spellTargets: { spell: string; cell: number }[];
  /** Two-cell spell vectors (reposition, portal, retreat, stumble, terrain placement, cleave, etc.). */
  spellArrows: { spell: string; from: number; to: number }[];
  /** Native terrain_spawn placements (`terrain kind@unit->dst`). */
  terrainPlacements: { terrain: string; from: number; to: number }[];
  /** Voluntarily discarded spells. */
  discards: string[];
  /** 1-of-2 spell picks (`idx`, or `-1` when formatted by spell name only). */
  spellPicks: number[];
  /** Advanced necromancer picks (`pick mana`, `pick terrain`, ...). */
  necroPicks: string[];
}

export const emptyMarks = (): Marks => ({
  moves: [],
  attacks: [],
  spawns: [],
  buys: [],
  holds: [],
  kills: [],
  unsummons: [],
  spares: [],
  noSpawns: [],
  exiles: [],
  cycles: [],
  spellTargets: [],
  spellArrows: [],
  terrainPlacements: [],
  discards: [],
  spellPicks: [],
  necroPicks: [],
});

/** One action read off a label, in label order. Unit letters are uppercase
 *  symbols (`UNIT_BY_CH`), null when the label does not say. */
export type TurnAction =
  | { kind: "move"; from: number; to: number; unit: string | null }
  | { kind: "cycle"; cells: number[] }
  | { kind: "attack"; from: number; to: number; dmg?: number }
  | { kind: "buy"; unit: string }
  | { kind: "spawn"; cell: number; unit: string }
  | { kind: "exile"; cell: number; unit: string | null }
  | { kind: "hold"; cell: number; unit: string | null }
  | { kind: "fate"; fate: "kill" | "unsummon" | "spare"; cell: number; unit: string | null }
  | { kind: "noSpawn"; cell: number }
  | {
      kind: "spell";
      spell: string;
      target?: number | null;
      target2?: number | null;
      mode?: "damage" | "unsummon" | null;
      terrain?: string | null;
    }
  | { kind: "spawnTerrain"; terrain: string; unit: number; dst: number }
  | { kind: "discardSpell"; spell: string }
  | { kind: "pickSpell"; idx: number; spell?: string | null }
  | { kind: "pickNecro"; necro: string }
  | { kind: "pass" };

const SUFFIX = /\s*(?:✕\s*(?:impossible|dead)|⟶\s*end of turn|⟶\s*game over|◀\s*played)\s*/g;

/** A label without tree_serve.rs's / the UI's decorations. */
export function stripLabelSuffix(label: string): string {
  return label.replace(SUFFIX, " ").trim();
}

const asList = (labels?: string | string[]): string[] => (typeof labels === "string" ? [labels] : labels ?? []);

/** A unit named by letter or full name, as its uppercase letter; null if unknown. */
function unitLetter(s: string | undefined): string | null {
  if (!s) return null;
  if (s.length === 1 && /^[A-Z]$/i.test(s)) {
    const up = s.toUpperCase();
    if (UNIT_BY_CH[up] || FALLBACK_UNIT_CHARS.includes(up)) return up;
  }
  return UNIT_BY_NAME[s.toLowerCase()]?.def.ch ?? null;
}

function terrainLabelFromArg(arg: string): string {
  const n = Number(arg);
  if (Number.isInteger(n) && n >= 0 && n < TERRAINS.length) return TERRAINS[n].key;
  return arg.toLowerCase();
}

const C = "([a-j]\\d)";
const RE_STEP_MOVE = new RegExp(`^move (?:(\\S+) )?${C}${C}$`);
const RE_STEP_ATTACK = new RegExp(`^attack (?:(\\S+) )?${C}${C}(?: \\((\\d+)\\))?$`);
const RE_STEP_ONE = new RegExp(`^(hold|kill|unsummon|spare) (?:(\\S+) )?${C}$`);
const RE_STEP_EXILE = new RegExp(`^exile (?:(\\S+) )?${C}$`);
const RE_NO_SPAWN = new RegExp(`^no spawn ${C}$`);
const RE_SPAWN_LONG = new RegExp(`^spawn (\\S+) ${C}$`);
const RE_BUY_LONG = /^buy (\S+)$/;
const RE_CYCLE_LONG = /^cycle((?:\s+[a-j]\d)+)$/;
const RE_TOK_MOVE = new RegExp(`^([A-Z])?${C}(?:→|–|->)${C}$`);
const RE_TOK_ATTACK = new RegExp(`^${C}(?:✕|×)${C}(?:\\((\\d+)\\))?$`);
const RE_TOK_EXILE = new RegExp(`^(?:✕|×)([A-Z])?${C}$`);
const RE_TOK_BUY = /^\+([A-Z])$/;
const RE_TOK_SPAWN = new RegExp(`^([A-Z])@${C}$`);
// Spell / terrain / necro label patterns (both `format_actions_label` & `Display` & `moveLabel`):
const RE_CAST3_AT = new RegExp(`^([a-z_]+)@${C}(?:->|→)${C}\\(([^)]+)\\)$`);
const RE_CAST2_AT = new RegExp(`^([a-z_]+)@${C}(?:->|→)(damage|unsummon|[a-j]\\d)$`);
const RE_CAST1_AT = new RegExp(`^([a-z_]+)@${C}$`);
const RE_TERRAIN_AT = new RegExp(`^([a-z_]+)@${C}(?:->|→)${C}$`);
const RE_CAST_DISPLAY = new RegExp(`^cast ([a-z_]+)(?: ${C})?$`);
const RE_CAST2_DISPLAY = new RegExp(`^cast2 ([a-z_]+) ${C} (damage|unsummon|[a-j]\\d)$`);
const RE_CAST3_DISPLAY = new RegExp(`^cast3 ([a-z_]+) ${C} ${C} (\\S+)$`);
const RE_SPAWN_TERRAIN_DISPLAY = new RegExp(`^spawn_terrain ([a-z_]+) ${C} ${C}$`);
const RE_DISCARD_DISPLAY = /^discard ([a-z_]+)$/;
const RE_PICK_SPELL_DISPLAY = /^pick_spell (?:(\d+)(?: \(([a-z_]+)\))?|([a-z_]+))$/i;
const RE_PICK_NECRO_DISPLAY = /^(?:pick_necro|pick) ([a-z_]+)$/;

/** Every action in `labels`, in order. Cells off an `n`×`n` board drop the action. */
export function parseActions(labels?: string | string[], n: BoardSize = 7): TurnAction[] {
  const spec = getBoardSpec(n);
  const cell = (s: string) => spec.parseCell(s);
  const out: TurnAction[] = [];
  const cycle = (names: string[]) => {
    const cells = names.map(cell);
    if (cells.length >= 2 && cells.every((c): c is number => c !== null)) out.push({ kind: "cycle", cells });
  };
  for (const raw of asList(labels)) {
    const cleaned = stripLabelSuffix(raw);
    if (!cleaned) continue;
    // Double-space-separated segments allow Stage-1 Generaling tokens (`⚙March #0 Skeleton`)
    // to sit alongside Stage-2 board tokens without confusing the board action parser.
    const segments = cleaned.includes("  ") ? cleaned.split(/\s{2,}/) : [cleaned];
    for (const seg of segments) {
      const l = seg.trim();
      if (!l || isGeneralingToken(l)) continue;
      parseSingleLabel(l, cell, cycle, out);
    }
  }
  return out;
}

function parseSingleLabel(
  l: string,
  cell: (s: string) => number | null,
  cycle: (names: string[]) => void,
  out: TurnAction[],
): void {
  {
    let x: RegExpExecArray | null;
    if ((x = RE_STEP_MOVE.exec(l))) {
      const [a, b] = [cell(x[2]), cell(x[3])];
      if (a !== null && b !== null) out.push({ kind: "move", from: a, to: b, unit: unitLetter(x[1]) });
      return;
    }
    if ((x = RE_STEP_ATTACK.exec(l))) {
      const [a, b] = [cell(x[2]), cell(x[3])];
      if (a !== null && b !== null) out.push({ kind: "attack", from: a, to: b, ...(x[4] ? { dmg: Number(x[4]) } : null) });
      return;
    }
    if ((x = RE_CAST3_DISPLAY.exec(l))) {
      const [a, b] = [cell(x[2]), cell(x[3])];
      if (a !== null && b !== null) out.push({ kind: "spell", spell: x[1], target: a, target2: b, terrain: terrainLabelFromArg(x[4]) });
      return;
    }
    if ((x = RE_CAST2_DISPLAY.exec(l))) {
      const a = cell(x[2]);
      if (a !== null) {
        if (x[3] === "damage" || x[3] === "unsummon") {
          out.push({ kind: "spell", spell: x[1], target: a, mode: x[3] });
        } else {
          const b = cell(x[3]);
          if (b !== null) out.push({ kind: "spell", spell: x[1], target: a, target2: b });
        }
      }
      return;
    }
    if ((x = RE_CAST_DISPLAY.exec(l))) {
      out.push({ kind: "spell", spell: x[1], target: x[2] ? cell(x[2]) : null });
      return;
    }
    if ((x = RE_SPAWN_TERRAIN_DISPLAY.exec(l))) {
      const [u, d] = [cell(x[2]), cell(x[3])];
      if (u !== null && d !== null) out.push({ kind: "spawnTerrain", terrain: x[1], unit: u, dst: d });
      return;
    }
    if ((x = RE_DISCARD_DISPLAY.exec(l))) {
      out.push({ kind: "discardSpell", spell: x[1] });
      return;
    }
    if ((x = RE_PICK_SPELL_DISPLAY.exec(l))) {
      if (x[1] !== undefined) {
        out.push({ kind: "pickSpell", idx: Number(x[1]), spell: x[2] ? x[2].toLowerCase() : null });
      } else if (x[3] !== undefined) {
        out.push({ kind: "pickSpell", idx: -1, spell: x[3].toLowerCase() });
      }
      return;
    }
    if ((x = RE_PICK_NECRO_DISPLAY.exec(l))) {
      out.push({ kind: "pickNecro", necro: x[1] });
      return;
    }
    if ((x = RE_STEP_ONE.exec(l))) {
      const c = cell(x[3]);
      if (c !== null) {
        const unit = unitLetter(x[2]);
        if (x[1] === "hold") out.push({ kind: "hold", cell: c, unit });
        else out.push({ kind: "fate", fate: x[1] as "kill" | "unsummon" | "spare", cell: c, unit });
      }
      return;
    }
    if ((x = RE_STEP_EXILE.exec(l))) {
      const c = cell(x[2]);
      if (c !== null) out.push({ kind: "exile", cell: c, unit: unitLetter(x[1]) });
      return;
    }
    if ((x = RE_NO_SPAWN.exec(l))) {
      const c = cell(x[1]);
      if (c !== null) out.push({ kind: "noSpawn", cell: c });
      return;
    }
    if ((x = RE_SPAWN_LONG.exec(l))) {
      const [c, u] = [cell(x[2]), unitLetter(x[1])];
      if (c !== null && u) out.push({ kind: "spawn", cell: c, unit: u });
      return;
    }
    if ((x = RE_BUY_LONG.exec(l))) {
      const u = unitLetter(x[1]);
      if (u) out.push({ kind: "buy", unit: u });
      return;
    }
    if ((x = RE_CYCLE_LONG.exec(l))) {
      cycle(x[1].trim().split(/\s+/));
      return;
    }
    // Token form: pull out `(a0 b0 ...)` cycles in place without tearing `(n)` / `(terrain)`
    // suffixes off split-attack or CastSpell3 tokens, then split whitespace tokens.
    const parts = l.split(/(\([a-j]\d(?:\s+[a-j]\d)+\))/);
    for (const part of parts) {
      const cy = /^\(([a-j]\d(?:\s+[a-j]\d)+)\)$/.exec(part);
      if (cy) {
        cycle(cy[1].trim().split(/\s+/));
        continue;
      }
      const toks = part.split(/\s+/).filter(Boolean);
      for (let ti = 0; ti < toks.length; ti++) {
        const tok = toks[ti];
        if (tok.startsWith("⚙")) continue;
        if (tok === "pass") {
          out.push({ kind: "pass" });
        } else if ((tok === "cast" || tok === "cast2" || tok === "cast3") && ti + 1 < toks.length) {
          const arg = toks[++ti];
          let m: RegExpExecArray | null;
          if ((m = RE_CAST3_AT.exec(arg))) {
            const [a, b] = [cell(m[2]), cell(m[3])];
            if (a !== null && b !== null) out.push({ kind: "spell", spell: m[1], target: a, target2: b, terrain: terrainLabelFromArg(m[4]) });
          } else if ((m = RE_CAST2_AT.exec(arg))) {
            const a = cell(m[2]);
            if (a !== null) {
              if (m[3] === "damage" || m[3] === "unsummon") out.push({ kind: "spell", spell: m[1], target: a, mode: m[3] });
              else {
                const b = cell(m[3]);
                if (b !== null) out.push({ kind: "spell", spell: m[1], target: a, target2: b });
              }
            }
          } else if ((m = RE_CAST1_AT.exec(arg))) {
            const a = cell(m[2]);
            if (a !== null) out.push({ kind: "spell", spell: m[1], target: a });
          } else if (/^[a-z_]+$/.test(arg)) {
            out.push({ kind: "spell", spell: arg, target: null });
          }
        } else if (tok === "terrain" && ti + 1 < toks.length) {
          const arg = toks[++ti];
          const m = RE_TERRAIN_AT.exec(arg);
          if (m) {
            const [u, d] = [cell(m[2]), cell(m[3])];
            if (u !== null && d !== null) out.push({ kind: "spawnTerrain", terrain: m[1], unit: u, dst: d });
          }
        } else if (tok === "discard" && ti + 1 < toks.length) {
          out.push({ kind: "discardSpell", spell: toks[++ti] });
        } else if (tok === "pick_spell" && ti + 1 < toks.length) {
          const arg = toks[++ti];
          if (/^\d+$/.test(arg)) {
            let spell: string | null = null;
            if (ti + 1 < toks.length) {
              const spMatch = /^\(([a-z_]+)\)$/i.exec(toks[ti + 1]);
              if (spMatch) {
                spell = spMatch[1].toLowerCase();
                ti++;
              }
            }
            out.push({ kind: "pickSpell", idx: Number(arg), spell });
          } else if (/^[a-z_]+$/i.test(arg)) {
            out.push({ kind: "pickSpell", idx: -1, spell: arg.toLowerCase() });
          }
        } else if ((tok === "pick" || tok === "pick_necro") && ti + 1 < toks.length) {
          out.push({ kind: "pickNecro", necro: toks[++ti] });
        } else if (tok.startsWith("−✦") || tok.startsWith("-✦")) {
          out.push({ kind: "discardSpell", spell: tok.slice(2) });
        } else if (tok.startsWith("✦")) {
          const body = tok.slice(1);
          let m: RegExpExecArray | null;
          if ((m = RE_CAST3_AT.exec(body))) {
            const [a, b] = [cell(m[2]), cell(m[3])];
            if (a !== null && b !== null) out.push({ kind: "spell", spell: m[1], target: a, target2: b, terrain: terrainLabelFromArg(m[4]) });
          } else if ((m = RE_CAST2_AT.exec(body))) {
            const a = cell(m[2]);
            if (a !== null) {
              if (m[3] === "damage" || m[3] === "unsummon") out.push({ kind: "spell", spell: m[1], target: a, mode: m[3] });
              else {
                const b = cell(m[3]);
                if (b !== null) out.push({ kind: "spell", spell: m[1], target: a, target2: b });
              }
            }
          } else if ((m = RE_CAST1_AT.exec(body))) {
            const a = cell(m[2]);
            if (a !== null) out.push({ kind: "spell", spell: m[1], target: a });
          } else if (/^[a-z_]+$/.test(body)) {
            out.push({ kind: "spell", spell: body, target: null });
          }
        } else if (tok.startsWith("⛰")) {
          const m = RE_TERRAIN_AT.exec(tok.slice(1));
          if (m) {
            const [u, d] = [cell(m[2]), cell(m[3])];
            if (u !== null && d !== null) out.push({ kind: "spawnTerrain", terrain: m[1], unit: u, dst: d });
          }
        } else if ((x = RE_TOK_MOVE.exec(tok))) {
          const [a, b] = [cell(x[2]), cell(x[3])];
          if (a !== null && b !== null) out.push({ kind: "move", from: a, to: b, unit: unitLetter(x[1]) });
        } else if ((x = RE_TOK_ATTACK.exec(tok))) {
          const [a, b] = [cell(x[1]), cell(x[2])];
          if (a !== null && b !== null) out.push({ kind: "attack", from: a, to: b, ...(x[3] ? { dmg: Number(x[3]) } : null) });
        } else if ((x = RE_TOK_EXILE.exec(tok))) {
          const c = cell(x[2]);
          if (c !== null) out.push({ kind: "exile", cell: c, unit: unitLetter(x[1]) });
        } else if ((x = RE_TOK_BUY.exec(tok))) {
          const u = unitLetter(x[1]);
          if (u) out.push({ kind: "buy", unit: u });
        } else if ((x = RE_TOK_SPAWN.exec(tok))) {
          const [c, u] = [cell(x[2]), unitLetter(x[1])];
          if (c !== null && u) out.push({ kind: "spawn", cell: c, unit: u });
        }
      }
    }
  }
}

/** The actions of turn labels and commitment labels (see the module doc). */
export function marksOf(labels?: string | string[], n: BoardSize = 7): Marks {
  const m = emptyMarks();
  // Track each moving unit's pre-turn origin so an exile after a move (`a → m`,
  // `✕m`) records `a` in `m.exiles` and removes `[a, m]` from `m.moves`,
  // preventing same-unit-type relays (`a → m`, `✕m`, `b0 → m`) from matching
  // `[a, m]` first in `diffPositions` and mislabeling survivor `b0` as exiled.
  const origin = new Map<number, number>();
  const spawnedHere = new Set<number>();
  for (const a of parseActions(labels, n)) {
    switch (a.kind) {
      case "move": {
        const orig = origin.get(a.from) ?? a.from;
        origin.delete(a.from);
        origin.set(a.to, orig);
        spawnedHere.delete(a.to);
        m.moves.push([a.from, a.to]);
        break;
      }
      case "cycle": {
        m.cycles.push(a.cells);
        const origs = a.cells.map((c) => origin.get(c) ?? c);
        for (const c of a.cells) {
          origin.delete(c);
          spawnedHere.delete(c);
        }
        a.cells.forEach((c, i) => {
          const to = a.cells[(i + 1) % a.cells.length];
          origin.set(to, origs[i]);
          m.moves.push([c, to]);
        });
        break;
      }
      case "attack":
        m.attacks.push([a.from, a.to]);
        break;
      case "buy":
        m.buys.push(a.unit);
        break;
      case "spawn":
        origin.delete(a.cell);
        spawnedHere.add(a.cell);
        m.spawns.push([a.cell, a.unit]);
        break;
      case "exile": {
        if (spawnedHere.has(a.cell)) {
          spawnedHere.delete(a.cell);
          for (let k = m.spawns.length - 1; k >= 0; k--) {
            if (m.spawns[k][0] === a.cell) {
              m.spawns.splice(k, 1);
              break;
            }
          }
        } else {
          const orig = origin.get(a.cell);
          if (orig !== undefined) {
            origin.delete(a.cell);
            for (let k = m.moves.length - 1; k >= 0; k--) {
              if (m.moves[k][1] === a.cell) {
                m.moves.splice(k, 1);
                break;
              }
            }
            m.exiles.push(orig);
          } else {
            m.exiles.push(a.cell);
          }
        }
        break;
      }
      case "hold":
        m.holds.push(a.cell);
        break;
      case "fate":
        ({ kill: m.kills, unsummon: m.unsummons, spare: m.spares })[a.fate].push(a.cell);
        break;
      case "noSpawn":
        m.noSpawns.push(a.cell);
        break;
      case "spell":
        if (a.target != null && a.target2 != null) {
          m.spellArrows.push({ spell: a.spell, from: a.target, to: a.target2 });
        } else if (a.target != null) {
          m.spellTargets.push({ spell: a.spell, cell: a.target });
        }
        break;
      case "spawnTerrain":
        m.terrainPlacements.push({ terrain: a.terrain, from: a.unit, to: a.dst });
        break;
      case "discardSpell":
        m.discards.push(a.spell);
        break;
      case "pickSpell":
        m.spellPicks.push(a.idx);
        break;
      case "pickNecro":
        m.necroPicks.push(a.necro);
        break;
      case "pass":
        break;
    }
  }
  return m;
}

// ── turn breakdown ──────────────────────────────────────────────────────────

export interface TurnFate {
  target: number;
  targetName: string;
  /** Unit index on the target, when known. */
  targetUnit: number | null;
  kind: "kill" | "unsummon" | "spare" | "damage";
  /** Cells the attacks came from (turn labels; empty for commitments). */
  attackers: number[];
  /** Damage dealt (turn labels with a board), or the damage a kill commitment needs. */
  totalDamage: number;
  /** Gold the target's owner gets back for a kill (game.rs pays the rebate to the dying unit's owner). */
  rebate: number;
}

export interface TurnMove {
  from: number;
  to: number;
  /** Unit letter, `?` when unknown. */
  unit: string;
  toName: string;
  fromName: string;
  /** Ends on a graveyard the mover did not already hold. */
  claimsGraveyard: boolean;
}

export interface TurnNonCombatMove extends TurnMove {
  kind: "move" | "hold" | "cycle";
  /** The whole ring, for a cyclic move's relocations. */
  cycle?: number[];
}

export interface TurnSpawn {
  cell: number;
  cellName: string;
  unit: string;
  /** Bought this turn (a matching `+U`), rather than from reinforcements already held. */
  bought: boolean;
  /** Cost paid this turn: the unit's cost when bought, else 0. */
  cost: number;
  onGraveyard: boolean;
}

export interface TurnExile {
  cell: number;
  cellName: string;
  /** Unit letter, `?` when unknown. */
  unit: string;
}

export interface TurnSpellCast {
  spell: string;
  label: string;
  target: number | null;
  targetName: string | null;
  target2: number | null;
  target2Name: string | null;
  mode: "damage" | "unsummon" | null;
  terrain: string | null;
}

export interface TurnTerrainSpawn {
  terrain: string;
  unit: number;
  unitName: string;
  dst: number;
  dstName: string;
}

export interface TurnBreakdown {
  fates: TurnFate[];
  /** Moves by units that then attack (or, for commitments, that end in range of a fate target). */
  combatMoves: TurnMove[];
  nonCombatMoves: TurnNonCombatMove[];
  exiles: TurnExile[];
  spawns: TurnSpawn[];
  buys: { unit: string; cost: number }[];
  noSpawns: number[];
  spells: TurnSpellCast[];
  discards: { spell: string; label: string }[];
  spellPicks: { idx: number; spell: string | null }[];
  necroPicks: string[];
  terrainSpawns: TurnTerrainSpawn[];
  /** Nothing moves, attacks, exiles, buys, spawns, or casts spells. */
  isPass: boolean;
  /** rebates: paid to the *opponent* for its killed units; spent: the mover's
   *  buys; net: the mover's own gold change from the turn's actions (-spent;
   *  end-of-turn income excluded). */
  projectedGoldDelta: { rebates: number; spent: number; net: number };
}

const unitCost = (ch: string) => UNIT_BY_CH[ch]?.def.cost ?? 0;

/** Contiguous runs of moves in `acts` that close into a ring
 *  (`Zc2→c3  Kc3→c2`: each move leaves from where the previous one arrived,
 *  the last arrives where the first left): start index -> run length (>= 2). */
function moveRings(acts: TurnAction[]): Map<number, number> {
  const out = new Map<number, number>();
  for (let i = 0; i < acts.length; i++) {
    const first = acts[i];
    if (first.kind !== "move") continue;
    for (let j = i; j + 1 < acts.length; j++) {
      const [cur, nxt] = [acts[j], acts[j + 1]];
      if (cur.kind !== "move" || nxt.kind !== "move" || cur.to !== nxt.from) break;
      if (nxt.to === first.from) {
        out.set(i, j + 2 - i);
        i = j + 1;
        break;
      }
    }
  }
  return out;
}

/** A turn (or a list of commitments) broken down for display. With `board`
 *  (the position the labels start from) the attacks are played out to find
 *  each target's fate, and unit letters and graveyard claims are exact.
 *  `n` sets the board size when no `board` is given. */
export function parseTurnBreakdown(labels?: string | string[], board?: DecodedBoard, boardN?: BoardSize): TurnBreakdown {
  const n: BoardSize = board?.n ?? boardN ?? 7;
  const spec = getBoardSpec(n);
  const isGy = board ? board.isGraveyard : spec.defaultIsGraveyard;
  const acts = parseActions(labels, n);
  // No attacks: tier-2 commitments (or a turn of moves and spawns only). The
  // engine may list `Stage::Moves` commitments in any order, so a mover is
  // read off the starting position rather than the partly-moved one.
  const commitments = !acts.some((a) => a.kind === "attack");
  const cells = board ? Uint8Array.from(board.cells) : null;
  const dmg = board ? Array.from({ length: board.spec.cells }, (_, i) => damageOn(board, i)) : null;
  /** The piece that leaves `i` in a move. */
  const moverAt = (i: number) => (board && commitments ? board.cells[i] : cells ? cells[i] : 0);
  const defOfCellByte = (c: number) => (board ? unitDefFor(board, pieceSide(c), pieceUnit(c)) : UNITS[pieceUnit(c)]);
  const letterAt = (i: number) => {
    const c = moverAt(i);
    return c ? (defOfCellByte(c)?.ch ?? "?") : null;
  };
  const ownerAt0 = (i: number) => (board && board.cells[i] ? pieceSide(board.cells[i]) : null);

  type Mv = TurnNonCombatMove & { combat: boolean };
  const moves: Mv[] = [];
  /** Current cell -> index in `moves` of the move that brought a unit there. */
  const arrivedBy = new Map<number, number>();
  const fates = new Map<number, TurnFate>();
  const exiles: TurnExile[] = [];
  const spawns: TurnSpawn[] = [];
  const buys: { unit: string; cost: number }[] = [];
  const noSpawns: number[] = [];
  const spells: TurnSpellCast[] = [];
  const discards: { spell: string; label: string }[] = [];
  const spellPicks: { idx: number; spell: string | null }[] = [];
  const necroPicks: string[] = [];
  const terrainSpawns: TurnTerrainSpawn[] = [];
  let active = false;

  const claims = (from: number, to: number) => {
    if (!isGy[to]) return false;
    const own = ownerAt0(to);
    const c = moverAt(from);
    const mover = board ? (c ? pieceSide(c) : board.side) : null;
    return !(own !== null && own === mover);
  };
  const fateOf = (t: number): TurnFate => {
    let f = fates.get(t);
    if (!f) {
      f = {
        target: t,
        targetName: spec.cellName(t),
        targetUnit: cells && cells[t] ? pieceUnit(cells[t]) : null,
        kind: "damage",
        attackers: [],
        totalDamage: 0,
        rebate: 0,
      };
      fates.set(t, f);
    }
    return f;
  };
  const addMove = (from: number, to: number, unit: string | null, kind: Mv["kind"], cycle?: number[]) => {
    moves.push({
      from,
      to,
      unit: unit ?? letterAt(from) ?? "?",
      fromName: spec.cellName(from),
      toName: spec.cellName(to),
      claimsGraveyard: kind !== "hold" && claims(from, to),
      kind,
      ...(cycle ? { cycle } : {}),
      combat: false,
    });
    return moves.length - 1;
  };

  /** Cells a move has landed on (commitment mode: never vacate them again). */
  const landed = new Set<number>();
  /** Relocate every unit of `ring` one step along it at once. */
  const rotate = (ring: number[], units: (string | null)[]) => {
    const len = ring.length;
    const ks = ring.map((c, i) => addMove(c, ring[(i + 1) % len], units[i], "cycle", ring));
    ring.forEach((c) => arrivedBy.delete(c));
    ks.forEach((k, i) => arrivedBy.set(ring[(i + 1) % len], k));
    if (cells && dmg) {
      const cs = ring.map((c) => moverAt(c));
      const ds = ring.map((c) => (board && commitments ? damageOn(board, c) : dmg[c]));
      cs.forEach((_, i) => {
        const to = ring[(i + 1) % len];
        cells[to] = cs[i];
        dmg[to] = ds[i];
        landed.add(to);
      });
    }
  };
  const rings = moveRings(acts);

  for (let ai = 0; ai < acts.length; ai++) {
    const a = acts[ai];
    const ringLen = rings.get(ai);
    if (ringLen !== undefined) {
      // `lattice_ui::turn_label` prints a cyclic move as its moves in ring
      // order; played one at a time they would overwrite each other.
      const run = acts.slice(ai, ai + ringLen) as Extract<TurnAction, { kind: "move" }>[];
      active = true;
      rotate(
        run.map((m) => m.from),
        run.map((m) => m.unit),
      );
      ai += ringLen - 1;
      continue;
    }
    switch (a.kind) {
      case "move": {
        active = true;
        const k = addMove(a.from, a.to, a.unit, "move");
        arrivedBy.delete(a.from);
        arrivedBy.set(a.to, k);
        if (cells && dmg) {
          const piece = moverAt(a.from);
          const d = board && commitments ? damageOn(board, a.from) : dmg[a.from];
          // Shuffled commitments: another unit may already have moved in.
          if (!(commitments && landed.has(a.from))) {
            cells[a.from] = 0;
            dmg[a.from] = 0;
          }
          cells[a.to] = piece;
          dmg[a.to] = d;
          landed.add(a.to);
        }
        break;
      }
      case "cycle":
        active = true;
        rotate(
          a.cells,
          a.cells.map(() => null),
        );
        break;
      case "hold":
        addMove(a.cell, a.cell, a.unit, "hold");
        break;
      case "attack": {
        active = true;
        const f = fateOf(a.to);
        f.attackers.push(a.from);
        const k = arrivedBy.get(a.from);
        if (k !== undefined) moves[k].combat = true;
        if (cells && dmg && cells[a.from] && cells[a.to]) {
          const att = defOfCellByte(cells[a.from]);
          const def = defOfCellByte(cells[a.to]);
          if (att && def) {
            let damage = a.dmg ?? att.damage;
            let bounce = false;
            if (att.attack === "unsummon") {
              if (def.persistent) damage = 1;
              else [damage, bounce] = [0, true];
            }
            f.totalDamage += damage;
            const total = dmg[a.to] + damage;
            if (bounce) {
              f.kind = "unsummon";
            } else if (total >= def.defense) {
              f.kind = "kill";
              f.rebate = def.necromancer ? 0 : def.rebate;
            } else {
              dmg[a.to] = total;
            }
            if (f.kind === "kill" || f.kind === "unsummon") {
              cells[a.to] = 0;
              dmg[a.to] = 0;
            }
          }
        }
        break;
      }
      case "fate": {
        if (a.fate !== "spare") active = true;
        const f = fateOf(a.cell);
        f.kind = a.fate;
        if (f.targetUnit === null && a.unit) f.targetUnit = UNIT_BY_CH[a.unit]?.idx ?? null;
        const def =
          f.targetUnit !== null ? (board ? unitDefFor(board, 1 - board.side, f.targetUnit) : UNITS[f.targetUnit]) : null;
        if (a.fate === "kill" && def) {
          f.rebate = def.necromancer ? 0 : def.rebate;
          f.totalDamage = Math.max(f.totalDamage, def.defense - (dmg ? dmg[a.cell] : 0));
        }
        break;
      }
      case "buy":
        active = true;
        buys.push({ unit: a.unit, cost: unitCost(a.unit) });
        break;
      case "spawn":
        active = true;
        spawns.push({
          cell: a.cell,
          cellName: spec.cellName(a.cell),
          unit: a.unit,
          bought: false,
          cost: 0,
          onGraveyard: isGy[a.cell],
        });
        if (cells && board) cells[a.cell] = encodeCell(board.side, UNIT_BY_CH[a.unit]?.idx ?? 1);
        break;
      case "exile":
        active = true;
        exiles.push({
          cell: a.cell,
          cellName: spec.cellName(a.cell),
          unit: a.unit ?? letterAt(a.cell) ?? "?",
        });
        arrivedBy.delete(a.cell);
        if (cells && dmg && !(commitments && landed.has(a.cell))) {
          cells[a.cell] = 0;
          dmg[a.cell] = 0;
        }
        break;
      case "noSpawn":
        noSpawns.push(a.cell);
        break;
      case "spell":
        active = true;
        spells.push({
          spell: a.spell,
          label: formatSpellName(a.spell),
          target: a.target ?? null,
          targetName: a.target != null ? spec.cellName(a.target) : null,
          target2: a.target2 ?? null,
          target2Name: a.target2 != null ? spec.cellName(a.target2) : null,
          mode: a.mode ?? null,
          terrain: a.terrain ?? null,
        });
        break;
      case "spawnTerrain":
        active = true;
        terrainSpawns.push({
          terrain: a.terrain,
          unit: a.unit,
          unitName: spec.cellName(a.unit),
          dst: a.dst,
          dstName: spec.cellName(a.dst),
        });
        break;
      case "discardSpell":
        active = true;
        discards.push({ spell: a.spell, label: formatSpellName(a.spell) });
        break;
      case "pickSpell": {
        active = true;
        let idx = a.idx;
        let spell = a.spell ?? null;
        if (idx < 0 && spell && board?.spells?.offered) {
          const meta = spellMetaByName(spell);
          if (meta) {
            const found = board.spells.offered.indexOf(meta.id);
            if (found >= 0) idx = found;
          }
        } else if (idx >= 0 && !spell && board?.spells?.offered) {
          const oid = board.spells.offered[idx];
          if (oid !== undefined) spell = spellMetaById(oid)?.name ?? null;
        }
        spellPicks.push({ idx, spell });
        break;
      }
      case "pickNecro":
        active = true;
        necroPicks.push(a.necro);
        break;
      case "pass":
        break;
    }
  }

  // Spawns paid for this turn: match each against an unconsumed buy of its unit.
  const unspent = buys.map((b) => b.unit);
  for (const s of spawns) {
    const j = unspent.indexOf(s.unit);
    if (j >= 0) {
      unspent.splice(j, 1);
      s.bought = true;
      s.cost = unitCost(s.unit);
    }
  }

  // Commitments say who dies but not who attacks: call a move combat when it
  // ends in range of a target that is not spared.
  const fateList = [...fates.values()];
  if (!acts.some((a) => a.kind === "attack")) {
    const hit = fateList.filter((f) => f.kind !== "spare").map((f) => f.target);
    for (const m of moves) {
      const u = UNIT_BY_CH[m.unit]?.def;
      // A lumbering unit that moves cannot attack this turn.
      if (m.kind === "hold" || u?.lumbering) continue;
      const range = u?.range ?? 1;
      if (hit.some((t) => spec.hexDist(m.to, t) <= range)) m.combat = true;
    }
  }

  const combatMoves: TurnMove[] = [];
  const nonCombatMoves: TurnNonCombatMove[] = [];
  for (const { combat, ...m } of moves) {
    if (combat) {
      const { from, to, unit, fromName, toName, claimsGraveyard } = m;
      combatMoves.push({ from, to, unit, fromName, toName, claimsGraveyard });
    } else {
      nonCombatMoves.push(m);
    }
  }

  const rebates = fateList.reduce((s, f) => s + (f.kind === "kill" ? f.rebate : 0), 0);
  const spent = buys.reduce((s, b) => s + b.cost, 0);
  return {
    fates: fateList,
    combatMoves,
    nonCombatMoves,
    exiles,
    spawns,
    buys,
    noSpawns,
    spells,
    discards,
    spellPicks,
    necroPicks,
    terrainSpawns,
    isPass: !active,
    projectedGoldDelta: { rebates, spent, net: -spent },
  };
}

/** The cell a tier-2 variable's label is about: the last cell named, or the
 *  first of a trailing pair (`move zombie c0d1` -> c0, `kill zombie e2` ->
 *  e2). Null when the label ends in no cell on an `n`×`n` board. */
export function varCellOf(label: string, n: BoardSize = 7): { cell: string; idx: number } | null {
  const m = /([a-j]\d)(?:[a-j]\d)?$/.exec(stripLabelSuffix(label));
  if (!m) return null;
  const idx = getBoardSpec(n).parseCell(m[1]);
  return idx === null ? null : { cell: m[1], idx };
}
