/** What changed between two positions of the same board: which units moved,
 *  arrived, died or bounced, which graveyards changed hands, and the scalar
 *  swings (gold, net worth, graveyards, necromancer health, reinforcements).
 *
 * The labels of the turn in between (`marksOf`) make the match exact when
 * given; without them it is inferred from the two states alone:
 *
 *   - spawned: a unit that appeared carrying the exhausted bit (game.rs marks
 *     every spawn), or one that no vanished unit of its kind could have
 *     walked to;
 *   - moved: a unit that appeared where a vanished unit of the same side and
 *     kind could reach within its speed (closest first);
 *   - unsummoned: a vanished non-persistent unit matched by a rise in its
 *     owner's reinforcements of that kind;
 *   - killed: any other vanished unit.
 */

import {
  type DecodedBoard,
  damageOn,
  graveyardsHeld,
  hasMoved,
  isExhausted,
  netWorth,
  pieceSide,
  pieceUnit,
  remainingHpAt,
  unitDefFor,
} from "./boardModel";
import { NO_CELL, NUM_SPELLS, NUM_TERRAINS, type TerrainId, type UnitDur } from "./spells";
import type { Marks } from "./turnLabels";
import { BUYABLE, UNIT_BY_CH } from "./units";

export interface PieceRef {
  side: number;
  unit: number;
}

export interface PositionDiff {
  /** Origin cell -> destination cell. */
  movedFrom: Map<number, number>;
  /** Destination cell -> origin cell. */
  movedTo: Map<number, number>;
  /** Cells (in `next`) where a unit was placed. */
  spawned: Map<number, PieceRef>;
  /** Cells (in `prev`) whose unit was killed. */
  killed: Map<number, PieceRef>;
  /** Cells (in `prev`) whose unit was unsummoned to its owner's reinforcements. */
  unsummoned: Map<number, PieceRef>;
  /** Cells (in `prev`) whose friendly minion was exiled ($0 rebate). */
  exiled: Map<number, PieceRef>;
  /** Cells (in `next`) whose unit took damage: damage taken this turn before and after. */
  damaged: Map<number, { prev: number; next: number }>;
  /** Graveyards whose holder changed: the side holding it (null = nobody). */
  graveyardFlipped: Map<number, { prev: number | null; next: number | null }>;
  /** [yellow, blue], next minus prev. */
  moneyDelta: [number, number];
  netWorthDelta: [number, number];
  graveyardDelta: [number, number];
  /** Remaining necromancer defense (0 when gone). */
  necroHpDelta: [number, number];
  /** Per side, per reinforcement slot. */
  reinfDelta: [number[], number[]];
  /** Spell-era terrain changes (placed, moved, or normalized). */
  terrainsChanged: { kind: TerrainId; prev: number | null; next: number | null }[];
  /** Blockade hexes added (`cell -> owner`). */
  blockadesAdded: Map<number, 0 | 1>;
  /** Blockade hexes removed (`cell -> owner`). */
  blockadesRemoved: Map<number, 0 | 1>;
  /** Cells whose active `UnitDur` changed between `prev` and `next`. */
  durationsChanged: number[];
  /** Signed mana change (`next.spells.mana - prev.spells.mana`), null when spells disabled. */
  manaDelta: number | null;
  /** Publicly spent spells added between `prev` and `next` (`{ id, count }`). */
  spellsSpent: { id: number; count: number }[];
}

function durEqual(a: UnitDur | undefined, b: UnitDur | undefined): boolean {
  if (!a && !b) return true;
  if (!a || !b) return false;
  return (
    a.defShift === b.defShift &&
    a.wardBonus === b.wardBonus &&
    a.defAdd === b.defAdd &&
    a.atkVal === b.atkVal &&
    a.flags === b.flags &&
    a.banners === b.banners
  );
}

function necroHp(d: DecodedBoard, side: number): number {
  for (let i = 0; i < d.spec.cells; i++) {
    const c = d.cells[i];
    if (c !== 0 && pieceSide(c) === side && unitDefFor(d, side, pieceUnit(c)).necromancer) return remainingHpAt(d, i);
  }
  return 0;
}

/** The changes from `prev` to `next`; null when they are different boards. */
export function diffPositions(prev: DecodedBoard, next: DecodedBoard, marks?: Marks): PositionDiff | null {
  if (prev.n !== next.n || prev.graveyardMask !== next.graveyardMask || prev.waterMask !== next.waterMask) return null;
  const spec = prev.spec;
  const movedFrom = new Map<number, number>();
  const movedTo = new Map<number, number>();
  const spawned = new Map<number, PieceRef>();
  const killed = new Map<number, PieceRef>();
  const unsummoned = new Map<number, PieceRef>();
  const exiled = new Map<number, PieceRef>();
  const damaged = new Map<number, { prev: number; next: number }>();
  const graveyardFlipped = new Map<number, { prev: number | null; next: number | null }>();
  const ref = (c: number): PieceRef => ({ side: pieceSide(c), unit: pieceUnit(c) });

  // Cells whose occupant vanished / arrived. Every occupied cell starts as a
  // candidate: a unit can leave a cell that an identical unit then enters
  // (move chains, spawns onto a vacated hex, same-kind cycles), so equal
  // bytes alone do not mean "stayed put".
  const gone = new Set<number>();
  const came = new Set<number>();
  for (let i = 0; i < spec.cells; i++) {
    if (prev.cells[i] !== 0) gone.add(i);
    if (next.cells[i] !== 0) came.add(i);
  }
  const relocate = (a: number, b: number) => {
    movedFrom.set(a, b);
    movedTo.set(b, a);
    gone.delete(a);
    came.delete(b);
  };
  const spawn = (b: number) => {
    spawned.set(b, ref(next.cells[b]));
    came.delete(b);
  };

  // 1. What the labels say.
  const saidExile = new Set(marks?.exiles ?? []);
  if (marks) {
    const rel: [number, number][] = [...marks.moves];
    for (const cyc of marks.cycles) cyc.forEach((c, i) => rel.push([c, cyc[(i + 1) % cyc.length]]));
    for (const [a, b] of rel) {
      if (a === b || saidExile.has(a)) continue;
      if (gone.has(a) && came.has(b) && prev.cells[a] === next.cells[b]) relocate(a, b);
    }
    for (const [b, ch] of marks.spawns) {
      if (came.has(b) && UNIT_BY_CH[ch]?.idx === pieceUnit(next.cells[b])) spawn(b);
    }
  }

  // Units the labels did not account for and whose cell holds the same piece,
  // neither moved nor freshly spawned, stayed put. (A bit already set in
  // `prev` is the same unit's, from earlier in a turn: it cannot move twice.)
  const fresh = (i: number, bit: (p: number) => boolean) => bit(next.pstate[i]) && !bit(prev.pstate[i]);
  for (let i = 0; i < spec.cells; i++) {
    if (!gone.has(i) || !came.has(i)) continue;
    if (prev.cells[i] === next.cells[i] && !fresh(i, hasMoved) && !fresh(i, isExhausted)) {
      gone.delete(i);
      came.delete(i);
    }
  }

  // 2. Spawns carry the exhausted bit.
  for (const b of [...came]) if (isExhausted(next.pstate[b])) spawn(b);

  // 3. Moves: each arrival from the closest vanished unit of its kind in
  //    reach; arrivals flagged as moved first.
  const arrivals = [...came].sort((x, y) => Number(hasMoved(next.pstate[y])) - Number(hasMoved(next.pstate[x])) || x - y);
  for (const b of arrivals) {
    const c = next.cells[b];
    const speed = unitDefFor(next, pieceSide(c), pieceUnit(c)).speed;
    let best = -1;
    let bestD = Infinity;
    for (const a of gone) {
      if (a === b || prev.cells[a] !== c) continue;
      const dist = spec.hexDist(a, b);
      if (dist <= speed && dist < bestD) [best, bestD] = [a, dist];
    }
    if (best >= 0) relocate(best, b);
  }

  // 4. Anything else that appeared was placed.
  for (const b of [...came]) spawn(b);

  // 5. What vanished was exiled (mover's own non-Necromancer minion within a
  //    single turn of `prev.side`), unsummoned (back in its owner's
  //    reinforcements), or killed. Check exile BEFORE bounce so buying an
  //    unspawned reinforcement of the same unit type never mislabels an exiled
  //    friendly unit as unsummoned.
  const singleTurnOfPrevSide =
    next.scores[0] === prev.scores[0] &&
    next.scores[1] === prev.scores[1] &&
    ((next.turn === prev.turn && next.side === prev.side) || (next.turn === prev.turn + 1 && next.side !== prev.side));
  const reinfLen = Math.max(prev.reinforcements[0].length, next.reinforcements[0].length, BUYABLE.length);
  const reinfDelta: [number[], number[]] = [
    Array.from({ length: reinfLen }, (_, k) => (next.reinforcements[0][k] ?? 0) - (prev.reinforcements[0][k] ?? 0)),
    Array.from({ length: reinfLen }, (_, k) => (next.reinforcements[1][k] ?? 0) - (prev.reinforcements[1][k] ?? 0)),
  ];
  // Spawns came out of reinforcements, so add them back to see what went in.
  const bounced: [number[], number[]] = [reinfDelta[0].slice(), reinfDelta[1].slice()];
  for (const p of spawned.values()) {
    const slot = p.unit >= 1 ? p.unit - 1 : -1;
    if (slot >= 0 && slot < bounced[p.side].length) bounced[p.side][slot]++;
  }
  const saidUnsummon = new Set(marks?.unsummons ?? []);
  const saidKill = new Set(marks?.kills ?? []);
  for (const a of [...gone].sort((x, y) => x - y)) {
    const p = ref(prev.cells[a]);
    const u = unitDefFor(prev, p.side, p.unit);
    if (saidExile.has(a) || (p.side === prev.side && !u.necromancer && singleTurnOfPrevSide)) {
      exiled.set(a, p);
      continue;
    }
    const slot = p.unit >= 1 ? p.unit - 1 : -1;
    const canBounce = !u.persistent && slot >= 0 && slot < bounced[p.side].length;
    const bounce = canBounce && !saidKill.has(a) && (saidUnsummon.has(a) || bounced[p.side][slot] > 0);
    if (bounce) {
      unsummoned.set(a, p);
      bounced[p.side][slot]--;
    } else {
      killed.set(a, p);
    }
  }

  // Damage, following units that moved.
  for (let b = 0; b < spec.cells; b++) {
    const c = next.cells[b];
    if (c === 0 || spawned.has(b)) continue;
    const a = movedTo.get(b) ?? b;
    if (prev.cells[a] !== c) continue;
    const [pd, nd] = [damageOn(prev, a), damageOn(next, b)];
    if (nd > pd) damaged.set(b, { prev: pd, next: nd });
  }

  // Spell-era terrain, blockade, duration, mana, and spent-spell deltas.
  const terrainsChanged: { kind: TerrainId; prev: number | null; next: number | null }[] = [];
  const blockadesAdded = new Map<number, 0 | 1>();
  const blockadesRemoved = new Map<number, 0 | 1>();
  const durationsChanged: number[] = [];
  let manaDelta: number | null = null;
  const spellsSpent: { id: number; count: number }[] = [];
  if (prev.spells || next.spells) {
    const ps = prev.spells;
    const ns = next.spells;
    for (let ti = 0; ti < NUM_TERRAINS; ti++) {
      const pc = ps && ps.terrains[ti] !== NO_CELL ? ps.terrains[ti] : null;
      const nc = ns && ns.terrains[ti] !== NO_CELL ? ns.terrains[ti] : null;
      if (pc !== nc) terrainsChanged.push({ kind: ti as TerrainId, prev: pc, next: nc });
    }
    if (ns) {
      for (const [cell, owner] of ns.blockades) {
        if (ps?.blockades.get(cell) !== owner) blockadesAdded.set(cell, owner);
      }
    }
    if (ps) {
      for (const [cell, owner] of ps.blockades) {
        if (ns?.blockades.get(cell) !== owner) blockadesRemoved.set(cell, owner);
      }
    }
    for (let i = 0; i < spec.cells; i++) {
      if (!durEqual(ps?.unitDurs.get(i), ns?.unitDurs.get(i))) durationsChanged.push(i);
    }
    if (ps && ns) {
      manaDelta = ns.mana - ps.mana;
      for (let id = 0; id < NUM_SPELLS; id++) {
        const delta = (ns.pubSpent[id] ?? 0) - (ps.pubSpent[id] ?? 0);
        if (delta > 0) spellsSpent.push({ id, count: delta });
      }
    }
  }

  const holder = (d: DecodedBoard, g: number) => (d.cells[g] !== 0 ? pieceSide(d.cells[g]) : null);
  for (const g of next.graveyardCells) {
    const [hp, hn] = [holder(prev, g), holder(next, g)];
    if (hp !== hn) graveyardFlipped.set(g, { prev: hp, next: hn });
  }

  const per = (f: (d: DecodedBoard, side: number) => number): [number, number] => [
    f(next, 0) - f(prev, 0),
    f(next, 1) - f(prev, 1),
  ];
  return {
    movedFrom,
    movedTo,
    spawned,
    killed,
    unsummoned,
    exiled,
    damaged,
    graveyardFlipped,
    moneyDelta: per((d, s) => d.money[s]),
    netWorthDelta: per(netWorth),
    graveyardDelta: per(graveyardsHeld),
    necroHpDelta: per(necroHp),
    reinfDelta,
    terrainsChanged,
    blockadesAdded,
    blockadesRemoved,
    durationsChanged,
    manaDelta,
    spellsSpent,
  };
}
