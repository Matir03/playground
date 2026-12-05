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
  damageOf,
  encodeCell,
  getBoardSpec,
  pieceSide,
  pieceUnit,
} from "./boardModel";
import { UNITS, UNIT_BY_CH, UNIT_BY_NAME } from "./units";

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
});

/** One action read off a label, in label order. Unit letters are uppercase
 *  symbols (`UNIT_BY_CH`), null when the label does not say. */
export type TurnAction =
  | { kind: "move"; from: number; to: number; unit: string | null }
  | { kind: "cycle"; cells: number[] }
  | { kind: "attack"; from: number; to: number }
  | { kind: "buy"; unit: string }
  | { kind: "spawn"; cell: number; unit: string }
  | { kind: "exile"; cell: number; unit: string | null }
  | { kind: "hold"; cell: number; unit: string | null }
  | { kind: "fate"; fate: "kill" | "unsummon" | "spare"; cell: number; unit: string | null }
  | { kind: "noSpawn"; cell: number }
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
  if (UNIT_BY_CH[s.toUpperCase()] && s.length === 1) return s.toUpperCase();
  return UNIT_BY_NAME[s.toLowerCase()]?.def.ch ?? null;
}

const C = "([a-j]\\d)";
const RE_STEP_MOVE = new RegExp(`^move (?:(\\S+) )?${C}${C}$`);
const RE_STEP_ATTACK = new RegExp(`^attack (?:(\\S+) )?${C}${C}$`);
const RE_STEP_ONE = new RegExp(`^(hold|kill|unsummon|spare) (?:(\\S+) )?${C}$`);
const RE_STEP_EXILE = new RegExp(`^exile (?:(\\S+) )?${C}$`);
const RE_NO_SPAWN = new RegExp(`^no spawn ${C}$`);
const RE_SPAWN_LONG = new RegExp(`^spawn (\\S+) ${C}$`);
const RE_BUY_LONG = /^buy (\S+)$/;
const RE_CYCLE_LONG = /^cycle((?:\s+[a-j]\d)+)$/;
const RE_TOK_MOVE = new RegExp(`^([A-Z])?${C}(?:→|–|->)${C}$`);
const RE_TOK_ATTACK = new RegExp(`^${C}(?:✕|×)${C}$`);
const RE_TOK_EXILE = new RegExp(`^(?:✕|×)([A-Z])?${C}$`);
const RE_TOK_BUY = /^\+([A-Z])$/;
const RE_TOK_SPAWN = new RegExp(`^([A-Z])@${C}$`);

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
    const l = stripLabelSuffix(raw);
    if (!l) continue;
    let x: RegExpExecArray | null;
    if ((x = RE_STEP_MOVE.exec(l))) {
      const [a, b] = [cell(x[2]), cell(x[3])];
      if (a !== null && b !== null) out.push({ kind: "move", from: a, to: b, unit: unitLetter(x[1]) });
      continue;
    }
    if ((x = RE_STEP_ATTACK.exec(l))) {
      const [a, b] = [cell(x[2]), cell(x[3])];
      if (a !== null && b !== null) out.push({ kind: "attack", from: a, to: b });
      continue;
    }
    if ((x = RE_STEP_ONE.exec(l))) {
      const c = cell(x[3]);
      if (c !== null) {
        const unit = unitLetter(x[2]);
        if (x[1] === "hold") out.push({ kind: "hold", cell: c, unit });
        else out.push({ kind: "fate", fate: x[1] as "kill" | "unsummon" | "spare", cell: c, unit });
      }
      continue;
    }
    if ((x = RE_STEP_EXILE.exec(l))) {
      const c = cell(x[2]);
      if (c !== null) out.push({ kind: "exile", cell: c, unit: unitLetter(x[1]) });
      continue;
    }
    if ((x = RE_NO_SPAWN.exec(l))) {
      const c = cell(x[1]);
      if (c !== null) out.push({ kind: "noSpawn", cell: c });
      continue;
    }
    if ((x = RE_SPAWN_LONG.exec(l))) {
      const [c, u] = [cell(x[2]), unitLetter(x[1])];
      if (c !== null && u) out.push({ kind: "spawn", cell: c, unit: u });
      continue;
    }
    if ((x = RE_BUY_LONG.exec(l))) {
      const u = unitLetter(x[1]);
      if (u) out.push({ kind: "buy", unit: u });
      continue;
    }
    if ((x = RE_CYCLE_LONG.exec(l))) {
      cycle(x[1].trim().split(/\s+/));
      continue;
    }
    // Token form: pull out `(a0 b0 c0)` cycles in place, then whitespace tokens.
    const parts = l.split(/(\([^)]*\))/);
    for (const part of parts) {
      const cy = /^\(([^)]*)\)$/.exec(part);
      if (cy) {
        cycle(cy[1].trim().split(/\s+/));
        continue;
      }
      for (const tok of part.split(/\s+/)) {
        if (!tok) continue;
        if (tok === "pass") {
          out.push({ kind: "pass" });
        } else if ((x = RE_TOK_MOVE.exec(tok))) {
          const [a, b] = [cell(x[2]), cell(x[3])];
          if (a !== null && b !== null) out.push({ kind: "move", from: a, to: b, unit: unitLetter(x[1]) });
        } else if ((x = RE_TOK_ATTACK.exec(tok))) {
          const [a, b] = [cell(x[1]), cell(x[2])];
          if (a !== null && b !== null) out.push({ kind: "attack", from: a, to: b });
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
  return out;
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

export interface TurnBreakdown {
  fates: TurnFate[];
  /** Moves by units that then attack (or, for commitments, that end in range of a fate target). */
  combatMoves: TurnMove[];
  nonCombatMoves: TurnNonCombatMove[];
  exiles: TurnExile[];
  spawns: TurnSpawn[];
  buys: { unit: string; cost: number }[];
  noSpawns: number[];
  /** Nothing moves, attacks, exiles, buys or spawns. */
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
  const dmg = board ? Array.from(board.pstate, damageOf) : null;
  /** The piece that leaves `i` in a move. */
  const moverAt = (i: number) => (board && commitments ? board.cells[i] : cells ? cells[i] : 0);
  const letterAt = (i: number) => {
    const c = moverAt(i);
    return c ? UNITS[pieceUnit(c)].ch : null;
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
      const ds = ring.map((c) => (board && commitments ? damageOf(board.pstate[c]) : dmg[c]));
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
          const d = board && commitments ? damageOf(board.pstate[a.from]) : dmg[a.from];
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
          const att = UNITS[pieceUnit(cells[a.from])];
          const def = UNITS[pieceUnit(cells[a.to])];
          let damage = att.damage;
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
        break;
      }
      case "fate": {
        if (a.fate !== "spare") active = true;
        const f = fateOf(a.cell);
        f.kind = a.fate;
        if (f.targetUnit === null && a.unit) f.targetUnit = UNIT_BY_CH[a.unit]?.idx ?? null;
        const def = f.targetUnit !== null ? UNITS[f.targetUnit] : null;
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
