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
  damageOf,
  graveyardsHeld,
  hasMoved,
  isExhausted,
  netWorth,
  pieceSide,
  pieceUnit,
  remainingHp,
} from "./boardModel";
import type { Marks } from "./turnLabels";
import { BUYABLE, UNITS, UNIT_BY_CH } from "./units";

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
}

function necroHp(d: DecodedBoard, side: number): number {
  for (let i = 0; i < d.spec.cells; i++) {
    const c = d.cells[i];
    if (c !== 0 && pieceSide(c) === side && UNITS[pieceUnit(c)].necromancer) return remainingHp(c, d.pstate[i]);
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
    const speed = UNITS[pieceUnit(c)].speed;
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
  const reinfDelta: [number[], number[]] = [
    next.reinforcements[0].map((v, k) => v - prev.reinforcements[0][k]),
    next.reinforcements[1].map((v, k) => v - prev.reinforcements[1][k]),
  ];
  // Spawns came out of reinforcements, so add them back to see what went in.
  const bounced: [number[], number[]] = [reinfDelta[0].slice(), reinfDelta[1].slice()];
  for (const p of spawned.values()) {
    const slot = BUYABLE.indexOf(p.unit);
    if (slot >= 0) bounced[p.side][slot]++;
  }
  const saidUnsummon = new Set(marks?.unsummons ?? []);
  const saidKill = new Set(marks?.kills ?? []);
  for (const a of [...gone].sort((x, y) => x - y)) {
    const p = ref(prev.cells[a]);
    const u = UNITS[p.unit];
    if (saidExile.has(a) || (p.side === prev.side && !u.necromancer && singleTurnOfPrevSide)) {
      exiled.set(a, p);
      continue;
    }
    const slot = BUYABLE.indexOf(p.unit);
    const canBounce = !u.persistent && slot >= 0;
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
    const [pd, nd] = [damageOf(prev.pstate[a]), damageOf(next.pstate[b])];
    if (nd > pd) damaged.set(b, { prev: pd, next: nd });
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
  };
}
