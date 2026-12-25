/** Unit tests for the pure Minions modules (boardModel, diff, turnLabels,
 *  units, history). Run:
 *
 *    ./node_modules/.bin/esbuild src/games/minions/core.test.ts --bundle --platform=node --format=esm \
 *      --outfile=/tmp/minions_core_test.mjs && node --test /tmp/minions_core_test.mjs
 *
 * node:test is loaded dynamically so `tsc --noEmit` needs no @types/node.
 */

import {
  ATTACKED,
  BASE_INCOME,
  BID_MAX,
  BID_MIN,
  DEFAULT_BID,
  DEFAULT_POINTS_TO_WIN,
  type BoardSize,
  type DecodedBoard,
  type LatBidResponse,
  EXHAUSTED,
  FLAG_POST_RESET_SAME_TURN,
  FLAG_SPAWN_LOCKED,
  MAX_CYCLE,
  MAX_CYCLE_LEN,
  MAX_TURNS,
  MOVE_EXILE_TAG,
  MOVE_RESIGN_TAG,
  MOVED,
  PHASE_ATTACK,
  PHASE_SPAWN,
  STANDARD_MAPS_10,
  START_MONEY_SECOND,
  START_REINFORCEMENTS,
  STATE_BYTES_10,
  STATE_BYTES_10_LEGACY,
  STATE_BYTES_10_V2,
  STATE_BYTES_10_V3,
  STATE_BYTES_7,
  STATE_BYTES_7_LEGACY,
  STATE_BYTES_7_V2,
  STATE_BYTES_7_V3,
  adjudicateLocal,
  advanceCycleChain,
  applyMoveLocal,
  applyStagedSpawns,
  attackTargets,
  attackersOfCell,
  boardGraveyardCells,
  boardWaterCells,
  bytesToHex,
  canAttackPiece,
  canExilePiece,
  canMovePiece,
  canResignBoard,
  canSwapUnits,
  cellsFromMask,
  clampBid,
  cycleClosers,
  damageOf,
  decodeBoard,
  decodeGameState,
  detectBoardSize,
  effectiveGoldMode,
  encodeAttackSplitMove,
  encodeBoard,
  encodeCastSpell2Move,
  encodeCastSpell3Move,
  encodeCastSpellMove,
  encodeCell,
  encodeDiscardSpellMove,
  encodeExileMove,
  encodePickNecroMove,
  encodePickSpellMove,
  encodeResignMove,
  encodeSpawnTerrainMove,
  effectiveUnitStatsAt,
  remainingHpAt,
  terrainAllowsEffective,
  unitDefFor,
  SPELL_WIRE_VERSION_V2,
  SPELL_WIRE_VERSION_V3,
  STATE_BYTES_10_V5,
  STATE_BYTES_10_V6,
  STATE_BYTES_10_V7,
  STATE_BYTES_7_V5,
  STATE_BYTES_7_V6,
  STATE_BYTES_7_V7,
  findStandardMapPreset,
  formatBidLabel,
  formatOpeningGold,
  futureAttackTargets,
  generateRandomMap,
  getBoardSpec,
  goldModeDisabledReason,
  isMatchStart,
  resetBoardLocal,
  v3StateBytes,
  graveyardsHeld,
  hasAdjacentEnemySticky,
  hexToBytes,
  initialBoard,
  initialRandomMapBoard,
  initialStandardMapBoard,
  isGoldModeEligible,
  isGraveyard,
  isValidStateHex,
  isWater,
  legacyStateBytes,
  maskFromCells,
  minimalMovementAttackOrigin,
  moveTargets,
  netWorth,
  openingGoldFromBidResponse,
  pieceSide,
  pieceUnit,
  removeUnitActionFromTurn,
  replayMovesLocal,
  remainingHp,
  ringTargets,
  sameBoardIgnoringPly,
  shortestMovePath,
  spawnCells,
  stateBytes,
  summarizeBoard,
  tauntAllows,
  threatCells,
  tryDecodeBoard,
  unitCouldAttack,
  v2StateBytes,
  withStartingBid,
} from "./boardModel";
import { diffPositions } from "./diff";
import { marksOf, parseActions, parseTurnBreakdown, stripLabelSuffix, varCellOf } from "./turnLabels";
import { BUYABLE, NECRO_CATALOG_WAVE3, SIDE_FILL, SIDE_NAME, UNITS, UNIT_BY_CH } from "./units";
import { cellName, isBoundary, moveLabel, newHistory, push, pushAt } from "./history";
import { classifyToken } from "./MoveList";
import {
  type MatchJson,
  type TechSlotJson,
  type TechlineJson,
  applyColorAssignment,
  countAvailSlots,
  computeHexZigzagLayout,
  countTechedSlots,
  defaultNewGameConfig,
  formatGeneralingMoveToken,
  formatGeneralingSummaryLabel,
  isBoardPlayActive,
  isGeneralingActive,
  isGeneralingToken,
  needsNecroPick,
  normalizeBoardMvs,
  randomizeSeatColors,
  sanitizeNewGameConfig,
  slotStatusForSide,
  specialTechMeta,
  stage1MoveLabel,
  summarizeActiveSettings,
} from "./generaling";
import { BOARD_COLORS, computeCornerReinforcementsLayout } from "./TurnBoard";
import { DEFAULT_N, N, CELLS, GRAVEYARDS_TO_WIN } from "./size";
import {
  BANNER_STICKY,
  BANNER_TAUNT,
  BANNER_UNDYING,
  DEFAULT_SPELL_CATALOG,
  DUR_DOOM_SHIFT,
  DUR_LUMBERING,
  DUR_PERSISTENT,
  DUR_SHACKLE,
  DUR_WING_CLIP,
  NO_CELL,
  NUM_SPELLS,
  TERRAINS,
  WAVE1_SPELL_MASK,
  WAVE6_SPELL_MASK,
  WILD_CARD_MODE_DAMAGE,
  WILD_CARD_MODE_UNSUMMON,
  decodeUnitDurBytes,
  durationBadgesOf,
  effectiveDefense,
  encodeUnitDurBytes,
  getSpellCatalog,
  setRuntimeSpellCatalog,
  spellMaskForWave,
  spellMetaById,
  spellMetaByName,
  waveFromActiveMask,
  type LegalMoveItem,
  type UnitDur,
} from "./spells";
import { computeSpellTargeting, legalMovesForSelection, resolveSpellCellClick } from "./SpellPanel";
import type { GameState } from "../../gen/playground/game/game_pb";

interface Assert {
  equal(actual: unknown, expected: unknown, msg?: string): void;
  deepEqual(actual: unknown, expected: unknown, msg?: string): void;
  ok(value: unknown, msg?: string): void;
  throws(fn: () => unknown, expected?: RegExp, msg?: string): void;
}
const nodeTest = "node:test";
const nodeAssert = "node:assert/strict";
const { test } = (await import(nodeTest)) as { test: (name: string, fn: () => void) => void };
const assert = ((await import(nodeAssert)) as { default: Assert }).default;

// ── fixtures ────────────────────────────────────────────────────────────────

const Z = 1, K = 2, R = 3, W = 4, G = 5, NEC = 0;

/** A board with `pieces` ([cell name, side, unit, pstate?]), round-tripped
 *  through the wire format so every test exercises the real decoder. */
function mk(
  n: BoardSize,
  pieces: [string, number, number, number?][],
  extra: Partial<Omit<DecodedBoard, "n" | "spec" | "cells" | "pstate">> = {},
): DecodedBoard {
  const spec = getBoardSpec(n);
  const cells = new Uint8Array(spec.cells);
  const pstate = new Uint8Array(spec.cells);
  for (const [name, side, unit, ps] of pieces) {
    const i = spec.parseCell(name);
    if (i === null) throw new Error(`bad cell ${name}`);
    cells[i] = encodeCell(side, unit);
    pstate[i] = ps ?? 0;
  }
  const turn = extra.turn ?? 3;
  const d: DecodedBoard = {
    n,
    spec,
    cells,
    pstate,
    money: [0, 0],
    reinforcements: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
    nwHist: [0, 0, 0, 0, 0, 0],
    side: 0,
    phase: 0,
    turn,
    ply: 0,
    winner: 0,
    turnCap: MAX_TURNS,
    scores: [0, 0],
    pointsToWin: DEFAULT_POINTS_TO_WIN,
    spawnLocked: extra.spawnLocked ?? turn === 0,
    postResetSameTurn: false,
    graveyardMask: spec.defaultGraveyardMask,
    waterMask: 0n,
    isGraveyard: spec.defaultIsGraveyard,
    graveyardCells: spec.defaultGraveyardCells,
    isWater: new Array<boolean>(spec.cells).fill(false),
    waterCells: [],
    ...extra,
  };
  return decodeBoard(encodeBoard(d));
}

/** MinionsState::default for size n: necromancers on NECRO_START ringed by zombies. */
function opening(n: BoardSize): DecodedBoard {
  const spec = getBoardSpec(n);
  const pieces: [string, number, number][] = [];
  for (const side of [0, 1]) {
    const s = spec.necroStart[side];
    pieces.push([spec.cellName(s), side, NEC]);
    for (const z of spec.neighbors[s]) pieces.push([spec.cellName(z), side, Z]);
  }
  return mk(n, pieces, { money: [0, 3], nwHist: [-3, -3, -3, -3, -3, -3], turn: 0 });
}

const c7 = (s: string) => getBoardSpec(7).parseCell(s)!;
const gs = (payload: Uint8Array) => ({ payload, outcome: 0 }) as unknown as GameState;
const sorted = (xs: number[]) => [...xs].sort((a, b) => a - b);

// ── units / size ────────────────────────────────────────────────────────────

test("units: shared helpers", () => {
  assert.deepEqual([...SIDE_FILL], ["#eab308", "#3b82f6"]);
  assert.deepEqual([...SIDE_NAME], ["Yellow", "Blue"]);
  assert.equal(UNIT_BY_CH.K.idx, 2);
  assert.equal(UNIT_BY_CH.K.def.name, "skeleton");
  assert.equal(UNIT_BY_CH.N.def.necromancer, true);
  assert.deepEqual(BUYABLE, [1, 2, 3, 4, 5]);
});

test("size.ts shim delegates to getBoardSpec", () => {
  assert.equal(DEFAULT_N, 7);
  assert.equal(N, 7);
  assert.equal(CELLS, 49);
  assert.equal(GRAVEYARDS_TO_WIN, 4);
});

// ── hex / sizes ─────────────────────────────────────────────────────────────

test("hexToBytes / bytesToHex", () => {
  assert.deepEqual(Array.from(hexToBytes("00ff 10\nAb")), [0, 255, 16, 171]);
  assert.equal(bytesToHex(new Uint8Array([0, 255, 16, 171])), "00ff10ab");
  assert.throws(() => hexToBytes("abc"), /odd number/);
  assert.throws(() => hexToBytes("zz"), /invalid hex character "z"/);
});

test("state sizes and detectBoardSize", () => {
  assert.equal(legacyStateBytes(7), STATE_BYTES_7_LEGACY);
  assert.equal(legacyStateBytes(10), STATE_BYTES_10_LEGACY);
  assert.equal(v2StateBytes(7), STATE_BYTES_7_V2);
  assert.equal(v2StateBytes(10), STATE_BYTES_10_V2);
  assert.equal(v3StateBytes(7), STATE_BYTES_7_V3);
  assert.equal(v3StateBytes(10), STATE_BYTES_10_V3);
  assert.equal(stateBytes(7), STATE_BYTES_7);
  assert.equal(stateBytes(10), STATE_BYTES_10);
  assert.equal(STATE_BYTES_7_LEGACY, 133);
  assert.equal(STATE_BYTES_10_LEGACY, 235);
  assert.equal(STATE_BYTES_7_V2, 165);
  assert.equal(STATE_BYTES_10_V2, 267);
  assert.equal(STATE_BYTES_7_V3, 167);
  assert.equal(STATE_BYTES_10_V3, 269);
  assert.equal(STATE_BYTES_7, 171);
  assert.equal(STATE_BYTES_10, 273);
  assert.equal(detectBoardSize(133), 7);
  assert.equal(detectBoardSize(165), 7);
  assert.equal(detectBoardSize(167), 7);
  assert.equal(detectBoardSize(171), 7);
  assert.equal(detectBoardSize(235), 10);
  assert.equal(detectBoardSize(267), 10);
  assert.equal(detectBoardSize(269), 10);
  assert.equal(detectBoardSize(273), 10);
  assert.equal(detectBoardSize(134), null);
  assert.equal(detectBoardSize(166), null);
  assert.equal(detectBoardSize(170), null);
  assert.equal(detectBoardSize(268), null);
  assert.equal(detectBoardSize(272), null);
});

// ── spec ────────────────────────────────────────────────────────────────────

test("getBoardSpec 7x7", () => {
  const s = getBoardSpec(7);
  assert.equal(s, getBoardSpec(7), "memoized");
  assert.equal(s.cells, 49);
  assert.equal(s.graveyardsToWin, 4);
  assert.equal(s.defaultGraveyardCells.length, 6);
  assert.equal(s.defaultIsGraveyard.filter(Boolean).length, 6);
  assert.ok(s.defaultIsGraveyard[s.cellIdx(1, 4)]);
  assert.equal(s.legacyStateBytes, 133);
  assert.equal(s.v2StateBytes, 165);
  assert.equal(s.v3StateBytes, 167);
  assert.equal(s.stateBytes, 171);
  assert.deepEqual(s.necroStart, [8, 40]);
  assert.equal(s.cellName(0), "a0");
  assert.equal(s.cellName(48), "g6");
  assert.equal(s.cellName(49), "??");
  assert.equal(s.parseCell("g6"), 48);
  assert.equal(s.parseCell("h7"), null);
  assert.equal(s.parseCell("a7"), null);
  assert.equal(s.parseCell("zz"), null);
  assert.equal(s.cellIdx(7, 0), -1);
  assert.deepEqual(s.neighbors[0], [7, 1]);
  assert.equal(s.neighbors[24].length, 6);
  assert.equal(s.hexDist(0, 48), 12);
  assert.equal(s.hexDist(s.cellIdx(0, 6), s.cellIdx(6, 0)), 6);
  // Board.tsx geometry.
  const hexH = Math.sqrt(3) * 21;
  const vSpan = 3 + 6;
  assert.equal(s.svgW, 20 + 42 + 31.5 * 6);
  assert.equal(s.svgH, 20 + hexH * (vSpan + 1));
  assert.equal(s.px(0), 10 + 21);
  assert.equal(s.py(0), 10 + hexH / 2 + hexH * vSpan);
  assert.equal(s.hexPoints.split(" ").length, 6);
});

test("getBoardSpec 10x10", () => {
  const s = getBoardSpec(10);
  assert.equal(s.cells, 100);
  assert.equal(s.graveyardsToWin, 8);
  assert.equal(s.defaultGraveyardCells.length, 10);
  assert.deepEqual(s.necroStart, [22, 77]);
  assert.equal(s.cellName(77), "h7");
  assert.equal(s.cellName(99), "j9");
  assert.equal(s.parseCell("j9"), 99);
  assert.equal(s.parseCell("h7"), 77);
  assert.equal(s.legacyStateBytes, 235);
  assert.equal(s.v2StateBytes, 267);
  assert.equal(s.v3StateBytes, 269);
  assert.equal(s.stateBytes, 273);
  assert.ok(s.svgW > getBoardSpec(7).svgW);
});

// ── decode ──────────────────────────────────────────────────────────────────

test("decodeBoard 7x7 opening", () => {
  const d = opening(7);
  assert.equal(d.n, 7);
  assert.equal(d.cells.length, 49);
  assert.equal(d.cells[8], encodeCell(0, NEC));
  assert.equal(d.cells[40], encodeCell(1, NEC));
  assert.deepEqual(d.money, [0, 3]);
  assert.deepEqual(d.nwHist, [-3, -3, -3, -3, -3, -3]);
  const bytes = encodeBoard(d);
  assert.equal(bytes.length, STATE_BYTES_7);
  const again = decodeBoard(bytesToHex(bytes));
  assert.deepEqual(Array.from(again.cells), Array.from(d.cells));
  assert.equal(again.graveyardMask, d.spec.defaultGraveyardMask);
  assert.equal(again.waterMask, 0n);
  assert.equal(again.turn, 0);
});

test("decodeBoard 10x10 fields", () => {
  const d = mk(10, [["h7", 1, NEC, MOVED | (3 << 3)], ["j9", 0, G]], {
    money: [513, 7],
    reinforcements: [[1, 2, 3, 4, 5], [0, 0, 0, 0, 9]],
    nwHist: [-300, 2, 0, 0, 0, 32000],
    side: 1,
    phase: 1,
    turn: 29,
    ply: 70000,
    winner: 3,
  });
  assert.equal(d.n, 10);
  assert.equal(d.spec.n, 10);
  assert.equal(pieceSide(d.cells[77]), 1);
  assert.equal(pieceUnit(d.cells[99]), G);
  assert.equal(damageOf(d.pstate[77]), 3);
  assert.deepEqual(d.money, [513, 7]);
  assert.deepEqual(d.reinforcements, [[1, 2, 3, 4, 5], [0, 0, 0, 0, 9]]);
  assert.deepEqual(d.nwHist, [-300, 2, 0, 0, 0, 32000]);
  assert.equal(d.side, 1);
  assert.equal(d.phase, 1);
  assert.equal(d.turn, 29);
  assert.equal(d.ply, 70000);
  assert.equal(d.winner, 3);
  assert.equal(summarizeBoard(d).turnsLeft, 1);
});

test("decodeBoard error cases", () => {
  assert.throws(
    () => decodeBoard(new Uint8Array(100)),
    /expected 133\/165\/167\/171\/411\/431\/434\/v8 \(7×7\) or 235\/267\/269\/273\/513\/533\/536\/v8 \(10×10\) bytes, got 100/,
  );
  const good = encodeBoard(opening(7));
  const badCell = good.slice();
  badCell[3] = 13;
  assert.throws(() => decodeBoard(badCell), /bad cell byte 13 at d0/);
  const badSide = good.slice();
  badSide[getBoardSpec(7).offsets.side] = 2;
  assert.throws(() => decodeBoard(badSide), /bad side byte 2/);
  assert.throws(() => decodeBoard("xyz"), /hexToBytes/);
  assert.equal(tryDecodeBoard(badSide), null);
  assert.equal(tryDecodeBoard(null), null);
  assert.equal(tryDecodeBoard(undefined), null);
  assert.equal(tryDecodeBoard(good)?.n, 7);
});

test("decodeGameState caches per GameState", () => {
  const st = gs(encodeBoard(opening(10)));
  const a = decodeGameState(st);
  assert.equal(a.n, 10);
  assert.equal(decodeGameState(st), a);
  assert.ok(decodeGameState(gs(encodeBoard(opening(10)))) !== a);
});

// ── pieces ──────────────────────────────────────────────────────────────────

test("piece helpers", () => {
  const c = encodeCell(1, K);
  assert.equal(c, 9);
  assert.equal(pieceSide(c), 1);
  assert.equal(pieceUnit(c), K);
  assert.equal(remainingHp(c, 1 << 3), 1);
  assert.equal(remainingHp(0, 0), 0);
  const d = mk(7, [["a0", 0, Z, MOVED], ["b0", 0, R, MOVED], ["c0", 0, W, EXHAUSTED], ["d0", 0, G, ATTACKED]]);
  assert.equal(canMovePiece(d, 0), false);
  assert.equal(canAttackPiece(d, 0), false, "lumbering + moved");
  assert.equal(canAttackPiece(d, 1), true, "moved serpent may still attack");
  assert.equal(canAttackPiece(d, 2), false);
  assert.equal(canMovePiece(d, 3), false, "attacked units cannot move");
  assert.equal(canMovePiece(d, 10), false, "empty");
});

// ── tactics ─────────────────────────────────────────────────────────────────

test("moveTargets: speed, enemy blocking, spent units", () => {
  const open = mk(7, [["d3", 0, R]]);
  assert.equal(moveTargets(open, c7("d3")).length, 18, "serpent: 6 + 12 cells within 2");
  const boxed = mk(7, [["a0", 0, W], ["b0", 1, Z], ["a1", 1, Z]]);
  assert.deepEqual(moveTargets(boxed, 0), [], "enemies block a non-flyer");
  const friends = mk(7, [["a0", 0, W], ["b0", 0, Z], ["a1", 0, Z]]);
  assert.ok(moveTargets(friends, 0).includes(c7("c0")), "friends are passable");
  assert.ok(!moveTargets(friends, 0).includes(c7("b0")), "but not destinations");
  const moved = mk(7, [["d3", 0, R, MOVED]]);
  assert.deepEqual(moveTargets(moved, c7("d3")), []);
  assert.equal(moveTargets(moved, c7("d3"), { ignoreSpent: true }).length, 18);
});

test("moveTargets / threatCells: flying passes through enemies", () => {
  const g = UNITS[G];
  const speed = g.speed;
  g.speed = 2; // no stock flyer is faster than 1, so widen the ghost to see the rule
  try {
    const d = mk(7, [["a0", 0, G], ["b0", 1, Z], ["a1", 1, Z]]);
    const t = moveTargets(d, 0);
    assert.ok(t.includes(c7("c0")) && t.includes(c7("a2")), "flies over the wall");
    const th = threatCells(d, 0);
    assert.ok(th.includes(c7("d0")), "threatens past the wall");
    const w = mk(7, [["a0", 0, R], ["b0", 1, Z], ["a1", 1, Z]]);
    assert.deepEqual(threatCells(w, 0), [c7("b0"), c7("a1")], "walled-in serpent strikes only its neighbours");
  } finally {
    g.speed = speed;
  }
});

test("ringTargets and attackTargets", () => {
  const d = mk(7, [["d3", 0, W], ["d4", 0, Z], ["e3", 0, Z, MOVED], ["c3", 1, Z], ["c4", 1, K]]);
  assert.deepEqual(ringTargets(d, c7("d3")), [c7("d4")], "moved friends are not ring targets");
  assert.deepEqual(attackTargets(d, c7("d3")), sorted([c7("c3"), c7("c4")]));
  const spent = mk(7, [["d3", 0, W, ATTACKED], ["c3", 1, Z]]);
  assert.deepEqual(attackTargets(spent, c7("d3")), []);
  assert.deepEqual(attackTargets(spent, c7("d3"), { ignoreSpent: true }), [c7("c3")]);
});

test("threatCells: move-then-attack, lumbering, already moved", () => {
  const ser = mk(7, [["d3", 0, R]]);
  assert.equal(threatCells(ser, c7("d3")).length, 36, "speed 2 + range 1 = every cell within 3");
  const zom = mk(7, [["d3", 0, Z]]);
  assert.deepEqual(threatCells(zom, c7("d3")), sorted(getBoardSpec(7).neighbors[c7("d3")]), "lumbering: neighbours only");
  const movedSer = mk(7, [["d3", 0, R, MOVED]]);
  assert.equal(threatCells(movedSer, c7("d3")).length, 6, "already moved: from its cell only");
  const att = mk(7, [["d3", 0, R, ATTACKED]]);
  assert.deepEqual(threatCells(att, c7("d3")), []);
  assert.equal(threatCells(att, c7("d3"), { ignoreSpent: true }).length, 36);
  const withFriend = mk(7, [["d3", 0, Z], ["d4", 0, Z], ["c3", 1, Z]]);
  const t = threatCells(withFriend, c7("d3"));
  assert.ok(!t.includes(c7("d4")) && t.includes(c7("c3")), "friendly cells are never threatened");
});

test("spawnCells skips exhausted spawners", () => {
  const d = mk(7, [["d3", 0, NEC], ["d4", 0, Z, EXHAUSTED], ["a0", 0, Z]]);
  const s = spawnCells(d, 0);
  assert.ok(!s.includes(c7("d4")));
  assert.ok(!s.includes(c7("d5")), "a fresh spawn does not spawn");
  assert.ok(s.includes(c7("b0")) && s.includes(c7("a1")));
  assert.equal(s.length, 5 + 2);
  assert.deepEqual(spawnCells(d, 1), []);
});

test("unitCouldAttack (steps::could_attack)", () => {
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, R], ["d0", 1, Z]]), 0), true);
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, R], ["e0", 1, Z]]), 0), false);
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, Z], ["c0", 1, Z]]), 0), false, "lumbering");
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, Z], ["b0", 1, Z]]), 0), true);
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, R, MOVED], ["c0", 1, Z]]), 0), false);
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, R, MOVED], ["c0", 1, Z]]), 0, { ignoreSpent: true }), true);
});

test("attackersOfCell: necromancer unsummon vs persistent", () => {
  const d = mk(7, [["d3", 0, NEC], ["f3", 0, R], ["d4", 1, Z], ["e3", 1, K]]);
  const z = attackersOfCell(d, c7("d4"), 0);
  assert.deepEqual(z.attackers.find((a) => a.cell === c7("d3")), { cell: c7("d3"), unit: NEC, damage: 0, unsummon: true });
  assert.ok(z.hasUnsummon && z.lethal);
  const k = attackersOfCell(d, c7("e3"), 0);
  const nec = k.attackers.find((a) => a.unit === NEC)!;
  assert.deepEqual([nec.damage, nec.unsummon], [1, false], "persistent: unsummon is 1 damage");
  assert.equal(k.attackers.length, 2);
  assert.equal(k.totalDamage, 4);
  assert.ok(k.lethal && !k.hasUnsummon);
  const necOnly = mk(7, [["d3", 0, NEC], ["e3", 1, K]]);
  assert.equal(attackersOfCell(necOnly, c7("e3"), 0).lethal, false, "skeleton survives 1 damage");
  const hurt = mk(7, [["d3", 1, NEC, 6 << 3], ["d4", 0, Z]]);
  const h = attackersOfCell(hurt, c7("d3"), 0);
  assert.ok(h.lethal, "1 zombie damage finishes a necromancer with 6 damage");
  assert.deepEqual(attackersOfCell(hurt, c7("d4"), 0).attackers, [], "own units are not targets");
});

test("summarizeBoard matches game.rs net_worth", () => {
  const s = summarizeBoard(opening(7));
  const [y, b] = s.sides;
  assert.deepEqual([y.money, b.money], [0, 3]);
  assert.deepEqual([y.boardValue, b.boardValue], [12, 12]);
  assert.deepEqual([y.netWorth, b.netWorth], [12, 15]);
  assert.equal(s.netWorthDiff, -3, "matches the primed nw_hist");
  assert.deepEqual([y.income, b.income], [3, 3]);
  assert.deepEqual([y.unitCount, b.unitCount], [7, 7]);
  assert.deepEqual([y.necroCell, b.necroCell], [8, 40]);
  assert.deepEqual([y.necroHp, y.necroMaxHp], [7, 7]);
  assert.equal(y.necroThreats?.attackers.length, 0);
  assert.equal(s.turnsLeft, 30);
  const d = mk(7, [["b4", 0, K, 1 << 3], ["a3", 0, Z], ["g6", 1, NEC, 2 << 3]], {
    money: [5, 1],
    reinforcements: [[0, 1, 0, 0, 0], [2, 0, 0, 0, 1]],
    turn: 40,
  });
  const t = summarizeBoard(d);
  assert.deepEqual(t.sides[0].graveyardCells, [c7("a3"), c7("b4")], "in ascending cell order");
  assert.equal(t.sides[0].income, 5);
  assert.equal(t.sides[0].reinfValue, 4);
  assert.equal(t.sides[0].netWorth, 5 + 6 + 4);
  assert.equal(t.sides[1].reinfValue, 4 + 3);
  assert.equal(t.sides[1].necroHp, 5);
  assert.equal(t.sides[0].necroCell, null);
  assert.equal(t.turnsLeft, 0);
});

// ── diff ────────────────────────────────────────────────────────────────────

test("diffPositions from states alone", () => {
  const prev = mk(7, [["d3", 0, NEC], ["d1", 0, R], ["d4", 1, Z], ["a3", 1, W], ["e3", 1, K]], { money: [4, 0] });
  const next = mk(
    7,
    [["d3", 0, NEC, ATTACKED], ["e1", 0, R, MOVED], ["c3", 0, Z, EXHAUSTED], ["e3", 1, K, 1 << 3]],
    { money: [2, 1], reinforcements: [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]] },
  );
  const d = diffPositions(prev, next)!;
  assert.deepEqual([...d.movedFrom], [[c7("d1"), c7("e1")]]);
  assert.deepEqual([...d.movedTo], [[c7("e1"), c7("d1")]]);
  assert.deepEqual([...d.spawned], [[c7("c3"), { side: 0, unit: Z }]]);
  assert.deepEqual([...d.unsummoned], [[c7("d4"), { side: 1, unit: Z }]]);
  assert.deepEqual([...d.killed], [[c7("a3"), { side: 1, unit: W }]]);
  assert.deepEqual([...d.damaged], [[c7("e3"), { prev: 0, next: 1 }]]);
  assert.deepEqual(
    new Map([...d.graveyardFlipped].sort((a, b) => a[0] - b[0])),
    new Map([[c7("e1"), { prev: null, next: 0 }], [c7("a3"), { prev: 1, next: null }]]),
  );
  assert.deepEqual(d.moneyDelta, [-2, 1]);
  assert.deepEqual(d.netWorthDelta, [0, -2]);
  assert.deepEqual(d.graveyardDelta, [1, -1]);
  assert.deepEqual(d.necroHpDelta, [0, 0]);
  assert.deepEqual(d.reinfDelta, [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]]);
});

test("diffPositions: marks disambiguate, size mismatch is null", () => {
  const prev = mk(7, [["a0", 0, W], ["c0", 0, W]]);
  const next = mk(7, [["b0", 0, W, MOVED], ["d0", 0, W, MOVED]]);
  const guess = diffPositions(prev, next)!;
  assert.equal(guess.movedFrom.size, 2);
  const told = diffPositions(prev, next, marksOf("Wa0→d0  Wc0→b0"))!;
  assert.deepEqual([...told.movedFrom].sort((a, b) => a[0] - b[0]), [[0, 3], [2, 1]]);
  const cyc = diffPositions(mk(7, [["a0", 0, W], ["b0", 0, Z]]), mk(7, [["b0", 0, W, MOVED], ["a0", 0, Z, MOVED]]), marksOf("(a0 b0)"))!;
  assert.deepEqual([...cyc.movedFrom].sort((a, b) => a[0] - b[0]), [[0, 1], [1, 0]]);
  const unsum = diffPositions(mk(7, [["d3", 0, NEC], ["d4", 1, Z]]), mk(7, [["d3", 0, NEC, ATTACKED]]), marksOf("unsummon zombie d4"))!;
  assert.equal(unsum.unsummoned.size, 1, "the label says unsummon even without the reinforcement");
  assert.equal(diffPositions(opening(7), opening(10)), null);
});

test("diffPositions: move chains, spawns on a vacated hex, same-kind cycles", () => {
  const sorted = (m: Map<number, number>) => [...m].sort((a, b) => a[0] - b[0]);
  // Zc3→c4  Zc2→c3: c3 holds a zombie before and after, but a different one.
  const chainPrev = mk(7, [["c3", 0, Z], ["c2", 0, Z], ["d3", 0, NEC]]);
  const chainNext = mk(7, [["c4", 0, Z, MOVED], ["c3", 0, Z, MOVED], ["d3", 0, NEC]]);
  const chainMoves = [[c7("c2"), c7("c3")], [c7("c3"), c7("c4")]];
  for (const marks of [undefined, marksOf("Zc3→c4  Zc2→c3")]) {
    const d = diffPositions(chainPrev, chainNext, marks)!;
    assert.deepEqual(sorted(d.movedFrom), chainMoves, marks ? "told" : "guessed");
    assert.deepEqual([d.spawned.size, d.killed.size, d.unsummoned.size], [0, 0, 0]);
  }
  // Zc2→c3  Z@c2: the vacated hex is refilled by a spawn.
  const spPrev = mk(7, [["c2", 0, Z]], { reinforcements: [[1, 0, 0, 0, 0], [0, 0, 0, 0, 0]] });
  const spNext = mk(7, [["c3", 0, Z, MOVED], ["c2", 0, Z, EXHAUSTED]]);
  for (const marks of [undefined, marksOf("Zc2→c3  Z@c2")]) {
    const d = diffPositions(spPrev, spNext, marks)!;
    assert.deepEqual(sorted(d.movedFrom), [[c7("c2"), c7("c3")]], marks ? "told" : "guessed");
    assert.deepEqual([...d.spawned], [[c7("c2"), { side: 0, unit: Z }]]);
    assert.deepEqual([d.killed.size, d.unsummoned.size], [0, 0]);
  }
  // (a0 b0) with two zombies: identical bytes, but both moved.
  const cyc = diffPositions(mk(7, [["a0", 0, Z], ["b0", 0, Z]]), mk(7, [["a0", 0, Z, MOVED], ["b0", 0, Z, MOVED]]), marksOf("(a0 b0)"))!;
  assert.deepEqual(sorted(cyc.movedFrom), [[0, 1], [1, 0]]);
  assert.deepEqual([cyc.spawned.size, cyc.killed.size], [0, 0]);
  // A unit that moved earlier in the turn and stayed is not re-matched.
  const mid = diffPositions(mk(7, [["c3", 0, Z, MOVED]]), mk(7, [["c3", 0, Z, MOVED]]))!;
  assert.deepEqual([mid.movedFrom.size, mid.spawned.size, mid.killed.size], [0, 0, 0]);
});

// ── labels ──────────────────────────────────────────────────────────────────

test("marksOf: turn labels, record notation, step labels, suffixes", () => {
  const m = marksOf("Zc0→d1  d1✕e2  +Z  Z@b1");
  assert.deepEqual(m.moves, [[c7("c0"), c7("d1")]]);
  assert.deepEqual(m.attacks, [[c7("d1"), c7("e2")]]);
  assert.deepEqual(m.buys, ["Z"]);
  assert.deepEqual(m.spawns, [[c7("b1"), "Z"]]);
  const rec = marksOf(["c0–d1", "d1×e2", "(a0 b0 c0)"]);
  assert.deepEqual(rec.cycles, [[0, 1, 2]]);
  assert.deepEqual(rec.moves, [[2, 10], [0, 1], [1, 2], [2, 0]]);
  assert.deepEqual(rec.attacks, [[10, 18]]);
  const st = marksOf([
    "move zombie c0d1  ⟶ end of turn",
    "kill zombie e2  ✕ impossible",
    "unsummon warg a3",
    "spare skeleton b4  ⟶ game over",
    "hold ghost g6 ◀ played",
    "no spawn a0",
    "G@a1",
  ]);
  assert.deepEqual(st.moves, [[2, 10]]);
  assert.deepEqual(st.kills, [18]);
  assert.deepEqual(st.unsummons, [c7("a3")]);
  assert.deepEqual(st.spares, [c7("b4")]);
  assert.deepEqual(st.holds, [48]);
  assert.deepEqual(st.noSpawns, [0]);
  assert.deepEqual(st.spawns, [[7, "G"]]);
  assert.deepEqual(marksOf().moves, []);
});

test("marksOf on 10x10 cells (h7, j9)", () => {
  const m10 = marksOf(["Kh7→j9", "kill zombie j9", "move warg h7i8"], 10);
  assert.deepEqual(m10.moves, [[77, 99], [77, 88]]);
  assert.deepEqual(m10.kills, [99]);
  const m7 = marksOf(["Kh7→j9", "kill zombie j9"]);
  assert.deepEqual([m7.moves, m7.kills], [[], []], "off a 7x7 board");
});

test("parseTurnBreakdown with a board plays the attacks out", () => {
  const board = mk(7, [
    ["d3", 0, NEC], ["a0", 0, R], ["a2", 0, Z], ["e2", 0, Z],
    ["c1", 1, W], ["d4", 1, Z], ["e3", 1, K],
  ]);
  const b = parseTurnBreakdown("Ra0→b1  b1✕c1  d3✕d4  Za2→a3  e2✕e3  +Z  Z@c3  G@c4  ⟶ end of turn", board);
  const fate = (cell: string) => b.fates.find((f) => f.targetName === cell)!;
  assert.deepEqual(fate("c1"), { target: c7("c1"), targetName: "c1", targetUnit: W, kind: "kill", attackers: [c7("b1")], totalDamage: 3, rebate: 1 });
  assert.equal(fate("d4").kind, "unsummon");
  assert.equal(fate("d4").totalDamage, 0);
  assert.deepEqual([fate("e3").kind, fate("e3").totalDamage, fate("e3").rebate], ["damage", 1, 0]);
  assert.deepEqual(b.combatMoves, [{ from: 0, to: c7("b1"), unit: "R", fromName: "a0", toName: "b1", claimsGraveyard: false }]);
  assert.deepEqual(b.nonCombatMoves, [
    { from: c7("a2"), to: c7("a3"), unit: "Z", fromName: "a2", toName: "a3", claimsGraveyard: true, kind: "move" },
  ]);
  assert.deepEqual(b.spawns, [
    { cell: c7("c3"), cellName: "c3", unit: "Z", bought: true, cost: 2, onGraveyard: false },
    { cell: c7("c4"), cellName: "c4", unit: "G", bought: false, cost: 0, onGraveyard: false },
  ]);
  assert.deepEqual(b.buys, [{ unit: "Z", cost: 2 }]);
  assert.deepEqual(b.projectedGoldDelta, { rebates: 1, spent: 2, net: -2 });
  assert.equal(b.isPass, false);
});

test("parseTurnBreakdown: commitments, no board, pass", () => {
  const board = mk(7, [["d3", 0, NEC], ["a0", 0, R], ["a2", 0, Z], ["e2", 0, Z], ["c1", 1, W], ["d4", 1, Z], ["e3", 1, K]]);
  const b = parseTurnBreakdown(
    ["kill warg c1", "unsummon zombie d4", "spare skeleton e3", "move serpent a0b1", "move zombie a2a3", "hold zombie e2", "Z@c3", "no spawn c4"],
    board,
  );
  assert.deepEqual(b.fates.map((f) => [f.targetName, f.kind, f.rebate]), [["c1", "kill", 1], ["d4", "unsummon", 0], ["e3", "spare", 0]]);
  assert.equal(b.fates[0].totalDamage, 1, "a kill needs the target's remaining defense");
  assert.deepEqual(b.combatMoves.map((m) => m.fromName + m.toName), ["a0b1"]);
  assert.deepEqual(b.nonCombatMoves.map((m) => [m.fromName + m.toName, m.kind]), [["a2a3", "move"], ["e2e2", "hold"]]);
  assert.deepEqual([b.spawns[0].bought, b.spawns[0].cost], [false, 0]);
  assert.deepEqual(b.noSpawns, [c7("c4")]);
  const nb = parseTurnBreakdown("Ra0→b1  b1✕c1");
  assert.deepEqual([nb.fates[0].kind, nb.fates[0].targetUnit, nb.combatMoves[0].unit], ["damage", null, "R"]);
  const cyc = parseTurnBreakdown("(a0 b0 c0)", mk(7, [["a0", 0, W], ["b0", 0, Z], ["c0", 0, R]]));
  assert.deepEqual(cyc.nonCombatMoves.map((m) => [m.unit, m.kind, m.cycle]), [["W", "cycle", [0, 1, 2]], ["Z", "cycle", [0, 1, 2]], ["R", "cycle", [0, 1, 2]]]);
  assert.equal(parseTurnBreakdown("pass").isPass, true);
  assert.equal(parseTurnBreakdown("pass  ⟶ end of turn").isPass, true);
  assert.equal(parseTurnBreakdown(["spare zombie e2", "no spawn a0"]).isPass, true);
  assert.equal(parseTurnBreakdown("+Z").isPass, false);
});

test("parseTurnBreakdown: turn-label cycles move simultaneously", () => {
  const board = mk(7, [["c2", 0, Z], ["c3", 0, K], ["c1", 1, G]]);
  const b = parseTurnBreakdown("Zc2→c3  Kc3→c2  c2✕c1  ⟶ end of turn", board);
  const f = b.fates[0];
  assert.deepEqual([f.targetName, f.kind, f.totalDamage, f.attackers], ["c1", "kill", 5, [c7("c2")]], "the skeleton attacks, not the zombie");
  assert.deepEqual(b.combatMoves.map((m) => [m.unit, m.fromName, m.toName]), [["K", "c3", "c2"]]);
  assert.deepEqual(b.nonCombatMoves.map((m) => [m.unit, m.fromName, m.toName, m.kind, m.cycle]), [["Z", "c2", "c3", "cycle", [c7("c2"), c7("c3")]]]);
});

test("parseTurnBreakdown: shuffled commitments read movers off the start", () => {
  const board = mk(7, [["c2", 0, Z], ["c3", 0, K], ["c5", 0, R]]);
  // Chain listed back to front: Zc2→c3 before Kc3→c4.
  const chain = parseTurnBreakdown(["move c2c3", "move c3c4"], board);
  assert.deepEqual(chain.nonCombatMoves.map((m) => [m.unit, m.fromName + m.toName]), [["Z", "c2c3"], ["K", "c3c4"]]);
  // A two-unit ring in either order.
  for (const labels of [["move c3c2", "move c2c3"], ["move c2c3", "move c3c2"]]) {
    const r = parseTurnBreakdown(labels, board);
    const unitAt = (from: string) => r.nonCombatMoves.find((m) => m.fromName === from)?.unit;
    assert.deepEqual([unitAt("c2"), unitAt("c3")], ["Z", "K"], labels.join(", "));
  }
});

test("parseTurnBreakdown: a moving lumbering unit is never a combat move", () => {
  const board = mk(7, [["b1", 0, Z], ["b0", 0, W], ["c2", 1, W]]);
  const b = parseTurnBreakdown(["kill warg c2", "move zombie b1c1", "move warg b0b2"], board);
  assert.deepEqual(b.combatMoves.map((m) => m.unit), ["W"]);
  assert.deepEqual(b.nonCombatMoves.map((m) => [m.unit, m.fromName + m.toName]), [["Z", "b1c1"]]);
});

test("labels: ✕ dead is stripped", () => {
  assert.equal(stripLabelSuffix("kill zombie e2  ✕ dead"), "kill zombie e2");
  assert.deepEqual(marksOf("kill zombie e2  ✕ dead").kills, [c7("e2")]);
  const b = parseTurnBreakdown(["kill zombie e2  ✕ dead", "Zc0→d1 ✕ dead"]);
  assert.deepEqual(b.fates.map((f) => [f.targetName, f.kind]), [["e2", "kill"]]);
  assert.deepEqual(b.nonCombatMoves.map((m) => m.fromName + m.toName), ["c0d1"]);
});

test("varCellOf", () => {
  assert.deepEqual(varCellOf("move zombie c0d1"), { cell: "c0", idx: 2 });
  assert.deepEqual(varCellOf("kill zombie e2  ⟶ end of turn"), { cell: "e2", idx: 18 });
  assert.deepEqual(varCellOf("no spawn j9", 10), { cell: "j9", idx: 99 });
  assert.equal(varCellOf("no spawn j9"), null);
  assert.equal(varCellOf("pass"), null);
});

// ── history ─────────────────────────────────────────────────────────────────

test("history: pushAt, push dedupe, 0-based cellName, moveLabel size inference", () => {
  const s0 = gs(encodeBoard(opening(7)));
  const s1 = gs(encodeBoard(opening(7)));
  const s2 = gs(encodeBoard(opening(7)));
  let h = newHistory(s0);
  h = push(h, new Uint8Array([0, 1, 2]), s1);
  assert.equal(h.current, 1);
  h = pushAt(h, 0, new Uint8Array([0, 3, 4]), s2);
  assert.equal(h.current, 2);
  assert.deepEqual(h.nodes.get(0)!.children, [1, 2]);
  assert.equal(h.nodes.get(2)!.parent, 0);
  const again = pushAt(h, 0, new Uint8Array([0, 1, 2]), s1);
  assert.equal(again.current, 1, "an existing child is followed");
  assert.equal(again.nextId, 3);
  assert.equal(pushAt(h, 99, new Uint8Array([4]), s1), h, "unknown parent: unchanged");
  const t = pushAt(h, 1, new Uint8Array([9]), s2, "turn", "Za1→a2");
  assert.equal(t.nodes.get(3)!.kind, "turn");
  assert.equal(moveLabel(new Uint8Array([9]), t.nodes.get(3)), "Za1→a2");

  assert.equal(cellName(0), "a0");
  assert.equal(cellName(48), "g6");
  assert.equal(cellName(49), "??");
  assert.equal(cellName(99, 10), "j9");
  const n10 = { ...h.nodes.get(1)!, state: gs(encodeBoard(opening(10))) };
  assert.equal(moveLabel(new Uint8Array([0, 77, 99]), n10), "h7–j9");
  assert.equal(moveLabel(new Uint8Array([0, 77, 99]), undefined, 10), "h7–j9");
  assert.equal(moveLabel(new Uint8Array([1, 0, 8])), "a0×b1");
  assert.equal(moveLabel(new Uint8Array([5, 0, 1, 2])), "(a0 b0 c0)");
  assert.equal(moveLabel(new Uint8Array([3, 2, 10])), "K@d1");
  assert.equal(moveLabel(new Uint8Array([2, 5])), "+G");
  assert.equal(moveLabel(new Uint8Array([4])), "end");
  assert.equal(moveLabel(null), "start");
});

test("applyStagedSpawns: buy+spawn preview, turn-0 buy allowed / spawn locked, no spawn-chaining, and invalidation reconciliation", () => {
  // Turn 0 with negative bid: buying is allowed, spawning is locked and dropped.
  const t0 = initialBoard(10, { bid: -6 });
  const t0Legal = spawnCells(t0, 0);
  assert.ok(t0Legal.length > 0);
  const r0 = applyStagedSpawns(t0, [
    { kind: "buy", unit: Z },
    { kind: "spawn", unit: Z, cell: t0Legal[0] },
  ]);
  assert.equal(r0.applied.length, 1, "turn-0 buy stages while turn-0 spawn is dropped");
  assert.equal(r0.applied[0].kind, "buy");
  assert.deepEqual(r0.droppedCells, [t0Legal[0]]);
  assert.equal(r0.board.money[0], 4);
  assert.equal(r0.board.reinforcements[0][0], 2, "starting 1 zombie + 1 bought zombie");
  assert.equal(r0.board.cells[t0Legal[0]], 0, "turn-0 spawn does not place on board");

  // Turn 0 default bid ($0): unaffordable buy is ignored and starting zombie still cannot spawn.
  const t0Default = initialBoard(10);
  const r0Default = applyStagedSpawns(t0Default, [
    { kind: "buy", unit: Z },
    { kind: "spawn", unit: Z, cell: t0Legal[0] },
  ]);
  assert.equal(r0Default.applied.length, 0);
  assert.deepEqual(r0Default.droppedCells, [t0Legal[0]]);
  assert.equal(r0Default.board.reinforcements[0][0], 1);

  // Turn 2: buy Zombie ($2) + Warg ($3), spawn Zombie on legal hex adjacent to friendly spawner.
  const base = opening(10);
  base.turn = 2;
  base.spawnLocked = false;
  base.money[0] = 5;
  const legal = spawnCells(base, 0);
  assert.ok(legal.length > 0);
  const c0 = legal[0];
  const prev = applyStagedSpawns(base, [
    { kind: "buy", unit: 1 },
    { kind: "spawn", unit: 1, cell: c0 },
    { kind: "buy", unit: 4 },
  ]);
  assert.equal(prev.applied.length, 3);
  assert.equal(prev.droppedCells.length, 0);
  assert.equal(prev.board.money[0], 0);
  assert.equal(prev.board.reinforcements[0][0], 0, "zombie consumed by spawn");
  assert.equal(prev.board.reinforcements[0][3], 1, "warg held in reinforcements");
  assert.equal(prev.board.cells[c0], 1 + 1, "yellow zombie placed at c0");
  assert.equal(prev.board.pstate[c0], 4, "newly spawned unit is EXHAUSTED (no spawn chaining)");
  assert.ok(prev.stagedCells.has(c0));
  assert.equal(base.cells[c0], 0, "base board is never mutated");

  // If a later attack-phase move occupies c0, reconciliation drops the spawn cleanly back to reinforcements.
  const moved = { ...base, cells: new Uint8Array(base.cells) };
  moved.cells[c0] = 1 + 1; // friendly zombie moved onto c0
  const rec = applyStagedSpawns(moved, [
    { kind: "buy", unit: 1 },
    { kind: "spawn", unit: 1, cell: c0 },
  ]);
  assert.deepEqual(rec.droppedCells, [c0]);
  assert.equal(rec.applied.length, 1, "buy stays staged; only invalidated spawn is dropped");
  assert.equal(rec.board.reinforcements[0][0], 1, "unit safely returned to reinforcements");
});

test("removeUnitActionFromTurn: removes latest attack before move, handles move-only and cycles", () => {
  const m1 = new Uint8Array([0, 10, 11]); // unit A moves 10 -> 11
  const m2 = new Uint8Array([0, 20, 21]); // unit B moves 20 -> 21
  const a1 = new Uint8Array([1, 11, 12]); // unit A attacks 12 from 11
  const cyc = new Uint8Array([5, 30, 31, 32]); // 3-cycle
  const seq = [m1, m2, a1, cyc];

  // Right-clicking unit A at 11 removes its attack first, keeping m1, m2, cyc.
  const r1 = removeUnitActionFromTurn(seq, 11);
  if (!r1) throw new Error("expected r1");
  assert.equal(r1.removedIndex, 2);
  assert.deepEqual(r1.keep, [m1, m2, cyc]);

  // Right-clicking unit A at 11 again removes its move m1, keeping m2 and cyc.
  const r2 = removeUnitActionFromTurn(r1.keep, 11);
  if (!r2) throw new Error("expected r2");
  assert.equal(r2.removedIndex, 0);
  assert.deepEqual(r2.keep, [m2, cyc]);

  // Right-clicking any unit in the cycle removes the cycle.
  const r3 = removeUnitActionFromTurn(seq, 31);
  if (!r3) throw new Error("expected r3");
  assert.equal(r3.removedIndex, 3);
  assert.deepEqual(r3.keep, [m1, m2, a1]);

  // Unacted cell returns null.
  assert.equal(removeUnitActionFromTurn(seq, 99), null);
});

// ── UX movement / attack / swap helpers ─────────────────────────────────────

test("shortestMovePath: speed, detour around enemies, friend passability, flying, spent, bounds", () => {
  // Open board: Warg (speed 3) at a0 -> d0 takes 3 hex-adjacent steps.
  const open = mk(7, [["a0", 0, W]]);
  const p = shortestMovePath(open, c7("a0"), c7("d0"));
  assert.deepEqual(p, [c7("a0"), c7("b0"), c7("c0"), c7("d0")]);
  assert.equal(shortestMovePath(open, c7("a0"), c7("e0")), null, "beyond speed 3");
  assert.equal(shortestMovePath(open, c7("a0"), c7("a0")), null, "same cell");
  assert.equal(shortestMovePath(open, c7("b0"), c7("c0")), null, "empty origin");
  assert.equal(shortestMovePath(open, -1, c7("b0")), null, "out of bounds");
  assert.equal(shortestMovePath(open, c7("a0"), 99), null, "out of bounds dest");

  // Enemy at b0 forces a 3-step detour a0 -> a1 -> b1 -> c0 for a Warg, and blocks a Serpent (speed 2) from c0.
  const detourW = mk(7, [["a0", 0, W], ["b0", 1, Z]]);
  const dp = shortestMovePath(detourW, c7("a0"), c7("c0"));
  assert.deepEqual(dp, [c7("a0"), c7("a1"), c7("b1"), c7("c0")]);
  assert.equal(shortestMovePath(detourW, c7("a0"), c7("d0")), null, "detour to d0 needs 4 steps > speed 3");
  assert.equal(shortestMovePath(detourW, c7("a0"), c7("b0")), null, "destination occupied by enemy");
  const detourR = mk(7, [["a0", 0, R], ["b0", 1, Z]]);
  assert.equal(shortestMovePath(detourR, c7("a0"), c7("c0")), null, "serpent speed 2 cannot make 3-step detour");

  // Friends are passable intermediate hexes, but not valid destinations.
  const friends = mk(7, [["a0", 0, W], ["b0", 0, Z], ["c0", 0, Z]]);
  assert.deepEqual(shortestMovePath(friends, c7("a0"), c7("d0")), [c7("a0"), c7("b0"), c7("c0"), c7("d0")]);
  assert.equal(shortestMovePath(friends, c7("a0"), c7("b0")), null, "destination occupied by friend");

  // Spent units return null unless ignoreSpent is set.
  const spent = mk(7, [["a0", 0, W, MOVED]]);
  assert.equal(shortestMovePath(spent, c7("a0"), c7("b0")), null);
  assert.deepEqual(shortestMovePath(spent, c7("a0"), c7("b0"), { ignoreSpent: true }), [c7("a0"), c7("b0")]);

  // Flying passes over enemy walls to an empty destination.
  const g = UNITS[G];
  const origSpeed = g.speed;
  g.speed = 2;
  try {
    const wall = mk(7, [["a0", 0, G], ["b0", 1, Z], ["a1", 1, Z]]);
    const fp = shortestMovePath(wall, c7("a0"), c7("c0"));
    assert.deepEqual(fp, [c7("a0"), c7("b0"), c7("c0")]);
    assert.equal(shortestMovePath(wall, c7("a0"), c7("b0")), null, "flyer still needs empty destination");
  } finally {
    g.speed = origSpeed;
  }

  // 10x10 sanity check.
  const b10 = mk(10, [["h7", 0, R]]);
  const s10 = getBoardSpec(10);
  const p10 = shortestMovePath(b10, s10.parseCell("h7")!, s10.parseCell("j7")!);
  assert.deepEqual(p10, [s10.parseCell("h7")!, s10.parseCell("i7")!, s10.parseCell("j7")!]);
});

test("minimalMovementAttackOrigin: minimum steps, blockers, lumbering, spent, immediate targets", () => {
  // Warg (speed 3, range 1) at a0, enemy at d0 (dist 3): minimum-step origin is c0 (2 steps).
  const d1 = mk(7, [["a0", 0, W], ["d0", 1, Z]]);
  assert.equal(minimalMovementAttackOrigin(d1, c7("a0"), c7("d0")), c7("c0"));

  // Enemy at e0 (dist 4): Warg must move all 3 steps to d0.
  const d2 = mk(7, [["a0", 0, W], ["e0", 1, Z]]);
  assert.equal(minimalMovementAttackOrigin(d2, c7("a0"), c7("e0")), c7("d0"));

  // Enemy at f0 (dist 5): unreachable (speed 3 + range 1 = 4).
  const d3 = mk(7, [["a0", 0, W], ["f0", 1, Z]]);
  assert.equal(minimalMovementAttackOrigin(d3, c7("a0"), c7("f0")), null);

  // Enemy already adjacent at b0: still finds a 1-step move destination (a1) within range 1 of b0.
  const adj = mk(7, [["a0", 0, W], ["b0", 1, Z]]);
  assert.equal(minimalMovementAttackOrigin(adj, c7("a0"), c7("b0")), c7("a1"));

  // Detour: enemy at b0 blocks straight line to d0; Warg detours a0->a1->b1->c0 (3 steps) to reach c0 adjacent to d0.
  const det = mk(7, [["a0", 0, W], ["b0", 1, Z], ["d0", 1, K]]);
  assert.equal(minimalMovementAttackOrigin(det, c7("a0"), c7("d0")), c7("c0"));

  // Lumbering units (Zombie) cannot move and then attack.
  const lum = mk(7, [["a0", 0, Z], ["c0", 1, Z]]);
  assert.equal(minimalMovementAttackOrigin(lum, c7("a0"), c7("c0")), null);

  // Friendly target returns null.
  const friendly = mk(7, [["a0", 0, W], ["c0", 0, Z]]);
  assert.equal(minimalMovementAttackOrigin(friendly, c7("a0"), c7("c0")), null);

  // Spent units return null unless ignoreSpent.
  const spent = mk(7, [["a0", 0, R, MOVED], ["c0", 1, Z]]);
  assert.equal(minimalMovementAttackOrigin(spent, c7("a0"), c7("c0")), null);
  assert.equal(minimalMovementAttackOrigin(spent, c7("a0"), c7("c0"), { ignoreSpent: true }), c7("b0"));

  // Boxed in completely -> null.
  const boxed = mk(7, [["a0", 0, W], ["b0", 1, Z], ["a1", 1, Z], ["c0", 1, K]]);
  assert.equal(minimalMovementAttackOrigin(boxed, c7("a0"), c7("c0")), null);
});

test("futureAttackTargets: excludes immediate targets, respects lumbering, blockers and spent", () => {
  // Serpent (speed 2, range 1) at a0:
  // - a1: immediate enemy (excluded from futureAttackTargets, included in attackTargets)
  // - c0: dist 2 -> reachable via b0 in 1 step (included)
  // - c1: dist 3 -> reachable via a0->b0->b1 in 2 steps (included)
  // - d0: dist 3 behind enemy at c0 -> blocked (excluded)
  // - e0: dist 4 -> too far (excluded)
  // - a2: friendly (excluded)
  const d = mk(7, [
    ["a0", 0, R],
    ["a2", 0, Z],
    ["a1", 1, Z],
    ["c0", 1, K],
    ["c1", 1, G],
    ["d0", 1, W],
    ["e0", 1, W],
  ]);
  assert.deepEqual(attackTargets(d, c7("a0")), [c7("a1")]);
  assert.deepEqual(futureAttackTargets(d, c7("a0")), sorted([c7("c0"), c7("c1")]));
  // Every future target has a valid minimalMovementAttackOrigin.
  for (const t of futureAttackTargets(d, c7("a0"))) {
    assert.ok(minimalMovementAttackOrigin(d, c7("a0"), t) !== null);
  }
  assert.equal(minimalMovementAttackOrigin(d, c7("a0"), c7("d0")), null, "c0 blocks reaching d0");

  // Lumbering Zombie has no future attack targets.
  const lum = mk(7, [["a0", 0, Z], ["b0", 1, Z], ["c0", 1, K]]);
  assert.deepEqual(futureAttackTargets(lum, c7("a0")), []);

  // Spent Serpent has no future attack targets unless ignoreSpent.
  const spent = mk(7, [["a0", 0, R, MOVED], ["c0", 1, K]]);
  assert.deepEqual(futureAttackTargets(spent, c7("a0")), []);
  assert.deepEqual(futureAttackTargets(spent, c7("a0"), { ignoreSpent: true }), [c7("c0")]);
});

test("canSwapUnits: symmetric reachability, speed mismatch, blockers, spent, sides", () => {
  // Adjacent movable friendlies (Zombie + Necromancer) can swap.
  const adj = mk(7, [["a0", 0, Z], ["b0", 0, NEC]]);
  assert.equal(canSwapUnits(adj, c7("a0"), c7("b0")), true);
  assert.equal(canSwapUnits(adj, c7("b0"), c7("a0")), true);
  assert.equal(canSwapUnits(adj, c7("a0"), c7("a0")), false, "cannot swap with self");

  // Speed asymmetry: Warg (3) at a0 and Zombie (1) at c0 (dist 2): Warg reaches c0, Zombie cannot reach a0.
  const asym = mk(7, [["a0", 0, W], ["c0", 0, Z]]);
  assert.equal(canSwapUnits(asym, c7("a0"), c7("c0")), false);

  // Both speed >= 2: Warg (3) at a0 and Serpent (2) at c0 (dist 2): valid 2-unit cycle.
  const sym = mk(7, [["a0", 0, W], ["c0", 0, R]]);
  assert.equal(canSwapUnits(sym, c7("a0"), c7("c0")), true);

  // Blocked between them: enemy at b0 blocks Serpent (speed 2) from detouring to a0 (3 steps), so false.
  const blocked = mk(7, [["a0", 0, W], ["c0", 0, R], ["b0", 1, Z]]);
  assert.equal(canSwapUnits(blocked, c7("a0"), c7("c0")), false);

  // Two Wargs (speed 3) CAN detour around a single enemy at b0 (a0->a1->b1->c0 is 3 steps each way)!
  const wargDetour = mk(7, [["a0", 0, W], ["c0", 0, W], ["b0", 1, Z]]);
  assert.equal(canSwapUnits(wargDetour, c7("a0"), c7("c0")), true);

  // Spent units (moved / attacked / exhausted) cannot swap.
  assert.equal(canSwapUnits(mk(7, [["a0", 0, Z, MOVED], ["b0", 0, NEC]]), c7("a0"), c7("b0")), false);
  assert.equal(canSwapUnits(mk(7, [["a0", 0, Z], ["b0", 0, NEC, ATTACKED]]), c7("a0"), c7("b0")), false);
  assert.equal(canSwapUnits(mk(7, [["a0", 0, Z, EXHAUSTED], ["b0", 0, NEC]]), c7("a0"), c7("b0")), false);

  // Enemies or empty cells or out-of-bounds cannot swap.
  assert.equal(canSwapUnits(mk(7, [["a0", 0, Z], ["b0", 1, Z]]), c7("a0"), c7("b0")), false);
  assert.equal(canSwapUnits(mk(7, [["a0", 0, Z]]), c7("a0"), c7("b0")), false);
  assert.equal(canSwapUnits(adj, -1, c7("b0")), false);
  assert.equal(canSwapUnits(adj, c7("a0"), 99), false);
});

function must<T>(v: T | null | undefined, msg = "expected non-null value"): T {
  assert.ok(v != null, msg);
  return v as T;
}

test("applyMoveLocal: Move, Attack (damage, kill+rebate, unsummon, persistent, necro win), Cycle", () => {
  // Move + Attack damage + kill with rebate.
  const b0 = mk(7, [
    ["a0", 0, R], // serpent: speed 2, dmg 3
    ["a1", 0, W], // warg: speed 3, dmg 1
    ["c0", 1, G], // ghost: def 4, persistent, rebate 0
    ["b1", 1, K], // skeleton: def 2, persistent, rebate 2
  ], { money: [4, 2], turn: 4, ply: 10 });

  // Serpent moves a0 -> b0, then hits Ghost at c0 for 3 damage (Ghost survives at 1 HP).
  const b1 = must(applyMoveLocal(b0, new Uint8Array([0, c7("a0"), c7("b0")])));
  assert.equal(b1.cells[c7("a0")], 0);
  assert.equal(b1.cells[c7("b0")], encodeCell(0, R));
  assert.equal(b1.pstate[c7("b0")], MOVED);
  assert.equal(b1.ply, 11);

  const b2 = must(applyMoveLocal(b1, new Uint8Array([1, c7("b0"), c7("c0")])));
  assert.equal(b2.pstate[c7("b0")], MOVED | ATTACKED);
  assert.equal(damageOf(b2.pstate[c7("c0")]), 3);
  assert.equal(remainingHp(b2.cells[c7("c0")], b2.pstate[c7("c0")]), 1);

  // Move Warg a1 -> c1 (a1->a2->b2->c1 is 3 steps) and finish off Ghost at c0.
  const b3 = must(applyMoveLocal(b2, new Uint8Array([0, c7("a1"), c7("c1")])));
  const b4 = must(applyMoveLocal(b3, new Uint8Array([1, c7("c1"), c7("c0")])));
  assert.equal(b4.cells[c7("c0")], 0, "Ghost killed at 4 cumulative damage");
  assert.equal(b4.money[1], 2, "Ghost rebate is 0");

  // Kill with rebate: Serpent (3 dmg) kills Skeleton (def 2, rebate 2).
  const rb0 = mk(7, [["b0", 0, R], ["b1", 1, K]], { money: [0, 1] });
  const rb1 = must(applyMoveLocal(rb0, new Uint8Array([1, c7("b0"), c7("b1")])));
  assert.equal(rb1.cells[c7("b1")], 0);
  assert.equal(rb1.money[1], 3, "Skeleton pays 2 rebate to owner");

  // Necromancer unsummon: non-persistent bounces to reinforcements; persistent takes 1 dmg.
  const u0 = mk(7, [
    ["b1", 0, NEC],
    ["b2", 1, R], // non-persistent serpent
    ["c1", 1, K], // persistent skeleton (def 2)
  ]);
  const u1 = must(applyMoveLocal(u0, new Uint8Array([1, c7("b1"), c7("b2")])));
  assert.equal(u1.cells[c7("b2")], 0, "serpent unsummoned off board");
  assert.equal(u1.reinforcements[1][BUYABLE.indexOf(R)], 1, "bounced to blue reinforcements");
  assert.equal(u1.money[1], 0, "unsummon pays no rebate");
  const u2 = must(applyMoveLocal(u0, new Uint8Array([1, c7("b1"), c7("c1")])));
  assert.equal(u2.cells[c7("c1")], encodeCell(1, K), "persistent skeleton survives unsummon");
  assert.equal(damageOf(u2.pstate[c7("c1")]), 1, "persistent takes 1 dmg from unsummon");

  // Killing enemy necromancer sets winner and blocks further moves.
  const k0 = mk(7, [["b1", 0, K], ["b2", 1, NEC, 3 << 3]]); // 4 HP left, skeleton deals 5
  const k1 = must(applyMoveLocal(k0, new Uint8Array([1, c7("b1"), c7("b2")])));
  assert.equal(k1.cells[c7("b2")], 0);
  assert.equal(k1.winner, 1, "Yellow wins on necromancer kill");
  assert.equal(applyMoveLocal(k1, new Uint8Array([4])), null, "no moves after terminal");

  // 2-unit and 3-unit Cycle.
  const cy0 = mk(7, [["a0", 0, Z], ["b0", 0, NEC], ["a1", 0, W]]);
  const cy1 = must(applyMoveLocal(cy0, new Uint8Array([5, c7("a0"), c7("b0"), c7("a1")])));
  assert.equal(cy1.cells[c7("b0")], encodeCell(0, Z));
  assert.equal(cy1.cells[c7("a1")], encodeCell(0, NEC));
  assert.equal(cy1.cells[c7("a0")], encodeCell(0, W));
  assert.equal(cy1.pstate[c7("b0")], MOVED);
  assert.equal(cy1.pstate[c7("a1")], MOVED);
  assert.equal(cy1.pstate[c7("a0")], MOVED);
  // Duplicate cell or already-moved piece in cycle is rejected.
  assert.equal(applyMoveLocal(cy0, new Uint8Array([5, c7("a0"), c7("a0")])), null);
  assert.equal(applyMoveLocal(cy1, new Uint8Array([5, c7("a0"), c7("b0")])), null);
});

test("applyMoveLocal: Buy, Spawn, EndPhase (phase flip + end turn income/adjudication) and 10x10", () => {
  const c10 = (s: string) => getBoardSpec(10).parseCell(s)!;
  const s0 = mk(10, [["c2", 0, NEC], ["h7", 1, NEC]], { money: [6, 3], turn: 2, phase: PHASE_ATTACK, ply: 5 });
  // Buy is legal in attack phase when affordable; Spawn stays illegal in attack phase.
  const s0Bought = must(applyMoveLocal(s0, new Uint8Array([2, Z])));
  assert.equal(s0Bought.phase, PHASE_ATTACK);
  assert.equal(s0Bought.money[0], 4);
  assert.equal(s0Bought.reinforcements[0][BUYABLE.indexOf(Z)], 1);
  assert.equal(netWorth(s0Bought, 0), netWorth(s0, 0), "buying leaves net worth unchanged");
  assert.equal(applyMoveLocal(s0Bought, new Uint8Array([3, Z, c10("c3")])), null, "Spawn illegal in PHASE_ATTACK");
  // EndPhase attack -> spawn on turn >= 1.
  const s1 = must(applyMoveLocal(s0, new Uint8Array([4])));
  assert.equal(s1.phase, PHASE_SPAWN);
  assert.equal(s1.side, 0);
  // Buy Zombie ($2), then Spawn at c3 (next to c2 necromancer).
  const s2 = must(applyMoveLocal(s1, new Uint8Array([2, Z])));
  assert.equal(s2.money[0], 4);
  assert.equal(s2.reinforcements[0][BUYABLE.indexOf(Z)], 1);
  const s3 = must(applyMoveLocal(s2, new Uint8Array([3, Z, c10("c3")])));
  assert.equal(s3.cells[c10("c3")], encodeCell(0, Z));
  assert.equal(s3.pstate[c10("c3")], EXHAUSTED);
  assert.equal(s3.reinforcements[0][BUYABLE.indexOf(Z)], 0);
  // Spawn chaining from newly spawned exhausted zombie at c3 -> c4 is illegal.
  const s3b = must(applyMoveLocal(s3, new Uint8Array([2, Z])));
  assert.equal(applyMoveLocal(s3b, new Uint8Array([3, Z, c10("c4")])), null);
  // EndPhase closes spawn phase -> clears pstate, pays BASE_INCOME (3), advances turn & flips side.
  const s4 = must(applyMoveLocal(s3, new Uint8Array([4])));
  assert.equal(s4.side, 1);
  assert.equal(s4.phase, PHASE_ATTACK);
  assert.equal(s4.turn, 3);
  assert.equal(s4.pstate[c10("c3")], 0, "pstate cleared at end of turn");
  assert.equal(s4.money[0], 7, "4 remaining + 3 base income");
  assert.equal(encodeBoard(s4).length, STATE_BYTES_10);
});

test("initialBoard / initialStandardMapBoard / generateRandomMap: starting +1 Zombie reinforcement & balanced nwHist", () => {
  const expectedReinf = [
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
  ];
  const checkOpening = (b: DecodedBoard, label: string) => {
    assert.deepEqual(b.reinforcements, expectedReinf, `${label}: both sides start with +1 Zombie`);
    const nw0 = netWorth(b, 0);
    const nw1 = netWorth(b, 1);
    assert.equal(nw0, b.money[0] + 14, `${label}: yellow net worth includes 6 board zombies + 1 reinf zombie`);
    assert.equal(nw1, b.money[1] + 14, `${label}: blue net worth includes 6 board zombies + 1 reinf zombie`);
    const diff = nw0 - nw1;
    assert.equal(diff, b.money[0] - b.money[1], `${label}: starting net worth diff equals money diff`);
    assert.deepEqual(b.nwHist, [diff, diff, diff, diff, diff, diff], `${label}: balanced nwHist`);
    const sum = summarizeBoard(b);
    assert.equal(sum.sides[0].reinfValue, 2, `${label}: yellow starting reinfValue`);
    assert.equal(sum.sides[1].reinfValue, 2, `${label}: blue starting reinfValue`);
    assert.equal(sum.netWorthDiff, diff, `${label}: summary netWorthDiff matches nwHist`);
    const rt = decodeBoard(encodeBoard(b));
    assert.deepEqual(rt.reinforcements, expectedReinf, `${label}: wire round-trip reinforcements`);
    assert.deepEqual(rt.nwHist, b.nwHist, `${label}: wire round-trip nwHist`);
  };

  for (const n of [7, 10] as const) {
    checkOpening(initialBoard(n), `initialBoard(${n}) default bid`);
    checkOpening(initialBoard(n, { bid: 0 }), `initialBoard(${n}) bid=0`);
    checkOpening(initialBoard(n, { bid: 5 }), `initialBoard(${n}) bid=5`);
    checkOpening(initialBoard(n, { bid: -4 }), `initialBoard(${n}) bid=-4`);
  }

  for (const preset of STANDARD_MAPS_10) {
    checkOpening(initialStandardMapBoard(10, preset.id), `initialStandardMapBoard(${preset.id})`);
  }
  checkOpening(initialStandardMapBoard(10, "midnight_lake", { bid: -3 }), "initialStandardMapBoard(midnight_lake, bid=-3)");

  for (const n of [7, 10] as const) {
    const spec = getBoardSpec(n);
    const { graveyardMask, waterMask } = generateRandomMap(spec, true, mulberry32(1234 + n));
    checkOpening(initialBoard(spec, { graveyardMask, waterMask }), `generateRandomMap(${n}) + initialBoard`);
    checkOpening(initialRandomMapBoard(n, { withWater: true, rng: mulberry32(5678 + n) }), `initialRandomMapBoard(${n}, water)`);
    checkOpening(initialRandomMapBoard(n, { withWater: false, rng: mulberry32(9012 + n), bid: -2 }), `initialRandomMapBoard(${n}, noWater, bid=-2)`);
  }
});

test("applyMoveLocal: Buy legal in PHASE_ATTACK, PHASE_SPAWN, and Turn 0; Spawn locked on Turn 0 and PHASE_ATTACK", () => {
  // Turn 0 default bid ($0 for Yellow): Buy rejected (unaffordable), Spawn rejected even with starting +1 Zombie.
  const t0Default = initialBoard(10);
  const ySpawns0 = spawnCells(t0Default, 0, Z);
  assert.ok(ySpawns0.length > 0);
  assert.equal(applyMoveLocal(t0Default, new Uint8Array([2, Z])), null, "unaffordable Buy rejected on Turn 0");
  assert.equal(applyMoveLocal(t0Default, new Uint8Array([3, Z, ySpawns0[0]])), null, "Spawn rejected on Turn 0 PHASE_ATTACK");
  // Even on a synthetic Turn 0 PHASE_SPAWN board, Spawn stays locked.
  const t0SynthSpawn: DecodedBoard = { ...t0Default, phase: PHASE_SPAWN };
  assert.equal(applyMoveLocal(t0SynthSpawn, new Uint8Array([3, Z, ySpawns0[0]])), null, "Spawn rejected on Turn 0 even in PHASE_SPAWN");

  // Turn 0 negative bid ($4 for Yellow): Buy legal in PHASE_ATTACK on Turn 0, Spawn still locked.
  const t0Bid = initialBoard(10, { bid: -4 });
  assert.equal(t0Bid.turn, 0);
  assert.equal(t0Bid.phase, PHASE_ATTACK);
  assert.equal(t0Bid.money[0], 4);
  const bought1 = must(applyMoveLocal(t0Bid, new Uint8Array([2, Z])));
  assert.equal(bought1.turn, 0);
  assert.equal(bought1.phase, PHASE_ATTACK);
  assert.equal(bought1.money[0], 2);
  assert.equal(bought1.reinforcements[0][BUYABLE.indexOf(Z)], 2, "starting 1 + bought 1");
  assert.equal(netWorth(bought1, 0), netWorth(t0Bid, 0));
  assert.equal(applyMoveLocal(bought1, new Uint8Array([2, W])), null, "Warg ($3) unaffordable with $2");
  assert.equal(applyMoveLocal(bought1, new Uint8Array([2, NEC])), null, "Necromancer is not buyable");
  assert.equal(applyMoveLocal(bought1, new Uint8Array([3, Z, ySpawns0[0]])), null, "Spawn still locked on Turn 0 after Buy");

  const bought2 = must(applyMoveLocal(bought1, new Uint8Array([2, Z])));
  assert.equal(bought2.money[0], 0);
  assert.equal(bought2.reinforcements[0][BUYABLE.indexOf(Z)], 3);

  // EndPhase on Turn 0 skips PHASE_SPAWN and hands off to Blue on Turn 1.
  const t1Blue = must(applyMoveLocal(bought2, new Uint8Array([4])));
  assert.equal(t1Blue.turn, 1);
  assert.equal(t1Blue.side, 1);
  assert.equal(t1Blue.phase, PHASE_ATTACK);
  assert.equal(t1Blue.money[0], 3, "Yellow receives base income at end of Turn 0");
  assert.equal(t1Blue.reinforcements[0][BUYABLE.indexOf(Z)], 3, "Yellow keeps starting + Turn 0 bought zombies");
  assert.equal(t1Blue.reinforcements[1][BUYABLE.indexOf(Z)], 1, "Blue has starting +1 zombie");

  // Turn 1 Blue: Spawn rejected in PHASE_ATTACK; after EndPhase -> PHASE_SPAWN, Blue spawns starting +1 Zombie for free.
  const bSpawns1 = spawnCells(t1Blue, 1, Z);
  assert.ok(bSpawns1.length > 0);
  assert.equal(applyMoveLocal(t1Blue, new Uint8Array([3, Z, bSpawns1[0]])), null, "Blue cannot spawn in PHASE_ATTACK");
  const t1BlueSpawn = must(applyMoveLocal(t1Blue, new Uint8Array([4])));
  assert.equal(t1BlueSpawn.phase, PHASE_SPAWN);
  assert.equal(t1BlueSpawn.side, 1);
  const t1BluePlaced = must(applyMoveLocal(t1BlueSpawn, new Uint8Array([3, Z, bSpawns1[0]])));
  assert.equal(t1BluePlaced.reinforcements[1][BUYABLE.indexOf(Z)], 0, "starting zombie reinforcement consumed");
  assert.equal(t1BluePlaced.cells[bSpawns1[0]], encodeCell(1, Z));
  assert.equal(t1BluePlaced.pstate[bSpawns1[0]], EXHAUSTED);

  // Turn 2: Buy works in BOTH PHASE_ATTACK and PHASE_SPAWN, Spawn only in PHASE_SPAWN.
  const t2 = mk(10, [["c2", 0, NEC], ["h7", 1, NEC]], { money: [6, 0], turn: 2, phase: PHASE_ATTACK });
  const c10 = (s: string) => getBoardSpec(10).parseCell(s)!;
  const t2AtkBuy = must(applyMoveLocal(t2, new Uint8Array([2, K]))); // Skeleton $4 in PHASE_ATTACK
  assert.equal(t2AtkBuy.money[0], 2);
  assert.equal(t2AtkBuy.reinforcements[0][BUYABLE.indexOf(K)], 1);
  assert.equal(t2AtkBuy.phase, PHASE_ATTACK);
  assert.equal(applyMoveLocal(t2AtkBuy, new Uint8Array([3, K, c10("c3")])), null, "Spawn rejected in PHASE_ATTACK");
  const t2SpawnPhase = must(applyMoveLocal(t2AtkBuy, new Uint8Array([4])));
  assert.equal(t2SpawnPhase.phase, PHASE_SPAWN);
  const t2SpawnBuy = must(applyMoveLocal(t2SpawnPhase, new Uint8Array([2, Z]))); // Zombie $2 in PHASE_SPAWN
  assert.equal(t2SpawnBuy.money[0], 0);
  assert.equal(t2SpawnBuy.reinforcements[0][BUYABLE.indexOf(Z)], 1);
  const t2Spawned = must(applyMoveLocal(t2SpawnBuy, new Uint8Array([3, K, c10("c3")])));
  assert.equal(t2Spawned.cells[c10("c3")], encodeCell(0, K));
  assert.equal(t2Spawned.reinforcements[0][BUYABLE.indexOf(K)], 0);
});

test("replayMovesLocal + removeUnitActionFromTurn: instant right-click takeback with dependencies & rapid multi-undo", () => {
  // Unit A (a0) moves a0->b0; Unit B (a1) moves into vacated a0 (depends on A!); Unit C (d0) moves d0->d1.
  const start = mk(7, [
    ["a0", 0, Z],
    ["a1", 0, W],
    ["d0", 0, R],
    ["f6", 1, NEC],
  ], { turn: 2, ply: 20 });

  const mA = new Uint8Array([0, c7("a0"), c7("b0")]);
  const mB = new Uint8Array([0, c7("a1"), c7("a0")]);
  const mC = new Uint8Array([0, c7("d0"), c7("d1")]);

  const full = replayMovesLocal(start, [mA, mB, mC]);
  assert.equal(full.steps.length, 3);
  assert.equal(full.board.cells[c7("b0")], encodeCell(0, Z));
  assert.equal(full.board.cells[c7("a0")], encodeCell(0, W));
  assert.equal(full.board.cells[c7("d1")], encodeCell(0, R));

  // Right-click Unit A at b0: mA removed, mB becomes illegal (a0 occupied by A) and is skipped, mC survives!
  const r1 = must(removeUnitActionFromTurn([mA, mB, mC], c7("b0")));
  assert.equal(r1.removedIndex, 0);
  const afterUndoA = replayMovesLocal(start, r1.keep);
  assert.equal(afterUndoA.steps.length, 1, "mB skipped, mC kept");
  assert.equal(afterUndoA.board.cells[c7("a0")], encodeCell(0, Z), "A back at a0");
  assert.equal(afterUndoA.board.pstate[c7("a0")], 0, "A fresh again");
  assert.equal(afterUndoA.board.cells[c7("a1")], encodeCell(0, W), "B back at a1");
  assert.equal(afterUndoA.board.cells[c7("d1")], encodeCell(0, R), "C stayed at d1");
  assert.equal(afterUndoA.board.ply, 21);

  // Rapid second right-click on Unit C at d1: returns exactly to start!
  const r2 = must(removeUnitActionFromTurn(afterUndoA.steps.map((s) => s.move), c7("d1")));
  const afterUndoC = replayMovesLocal(start, r2.keep);
  assert.equal(afterUndoC.steps.length, 0);
  assert.deepEqual(encodeBoard(afterUndoC.board), encodeBoard(start));

  // removeUnitActionFromTurn also matches Spawn(unit, at) in explicit spawn phase.
  const sp = new Uint8Array([3, Z, c7("b1")]);
  const rSp = must(removeUnitActionFromTurn([new Uint8Array([2, Z]), sp], c7("b1")));
  assert.equal(rSp.removedIndex, 1);
  assert.equal(rSp.keep.length, 1);
});

// ── randomized maps & v2 wire format ────────────────────────────────────────

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test("v2 wire format: legacy (133B/235B) decode -> v2 (165B/267B) round-trip + high-bit u128 masks", () => {
  for (const n of [7, 10] as const) {
    const spec = getBoardSpec(n);
    const full = initialBoard(spec);
    const v2 = encodeBoard(full);
    assert.equal(v2.length, spec.stateBytes);
    // Strip the 32B map suffix to build an authentic legacy payload.
    const legacy = v2.slice(0, spec.legacyStateBytes);
    assert.equal(legacy.length, n === 7 ? STATE_BYTES_7_LEGACY : STATE_BYTES_10_LEGACY);
    const fromLegacy = decodeBoard(legacy);
    assert.equal(fromLegacy.n, n);
    assert.equal(fromLegacy.graveyardMask, spec.defaultGraveyardMask);
    assert.equal(fromLegacy.waterMask, 0n);
    assert.deepEqual([...fromLegacy.graveyardCells], [...spec.defaultGraveyardCells]);
    assert.deepEqual(Array.from(fromLegacy.cells), Array.from(full.cells));
    // Re-encoding upgrades to v2 and round-trips identically.
    const upgraded = encodeBoard(fromLegacy);
    assert.equal(upgraded.length, spec.stateBytes);
    assert.deepEqual(Array.from(upgraded), Array.from(v2));
  }

  // Test 32-bit sign boundary & all 4 u32 words (cells 0, 31, 32, 63, 64, 99 on 10x10).
  const highCells = [0, 31, 32, 63, 64, 99];
  const highMask = maskFromCells(highCells);
  const custom = mk(10, [["a0", 0, NEC], ["j9", 1, NEC]], { graveyardMask: highMask });
  assert.equal(custom.graveyardMask, highMask);
  assert.deepEqual([...boardGraveyardCells(custom)], highCells);
  for (const c of highCells) assert.equal(isGraveyard(custom, c), true);
  assert.equal(isGraveyard(custom, 30), false);
  const roundTripped = decodeBoard(encodeBoard(custom));
  assert.equal(roundTripped.graveyardMask, highMask);
  assert.deepEqual([...roundTripped.graveyardCells], highCells);
});

test("v2 wire format: water !== 0n accepted (Step 2 forward-compat), invalid masks rejected", () => {
  const spec10 = getBoardSpec(10);
  const gy = maskFromCells([0, 2, 4, 6, 8, 91, 93, 95, 97, 99]);
  // Put water on cells 31 & 64, and place flying units (Skeleton & Ghost) ON those water cells!
  const water = maskFromCells([31, 64]);
  const b = mk(
    10,
    [
      ["c2", 0, NEC],
      ["h7", 1, NEC],
      [spec10.cellName(31), 0, K],
      [spec10.cellName(64), 1, G],
    ],
    { graveyardMask: gy, waterMask: water },
  );
  assert.equal(b.waterMask, water);
  assert.deepEqual([...boardWaterCells(b)], [31, 64]);
  assert.equal(isWater(b, 31), true);
  assert.equal(isWater(b, 64), true);
  assert.equal(isWater(b, 30), false);

  // Overlapping graveyards & water must be rejected.
  const baseV2 = encodeBoard(b);
  const overlap = baseV2.slice();
  const dvOverlap = new DataView(overlap.buffer);
  // Set bit 0 in water (which is already in gy).
  dvOverlap.setUint32(spec10.offsets.water, dvOverlap.getUint32(spec10.offsets.water, true) | 1, true);
  assert.throws(() => decodeBoard(overlap), /overlap/);

  // Out-of-bounds graveyard bit (bit 100 on 10x10 = word 3 bit 4).
  const oobGy = baseV2.slice();
  const dvOobGy = new DataView(oobGy.buffer);
  dvOobGy.setUint32(spec10.offsets.graveyards + 12, (1 << 4) >>> 0, true);
  assert.throws(() => decodeBoard(oobGy), /graveyard mask has out-of-bounds/);

  // Out-of-bounds water bit (bit 49 on 7x7 = word 1 bit 17).
  const spec7 = getBoardSpec(7);
  const v2_7 = encodeBoard(initialBoard(spec7));
  const oobWater7 = v2_7.slice();
  const dvOobW7 = new DataView(oobWater7.buffer);
  dvOobW7.setUint32(spec7.offsets.water + 4, (1 << 17) >>> 0, true);
  assert.throws(() => decodeBoard(oobWater7), /water mask has out-of-bounds/);
});

test("isValidStateHex accepts v1 (266/470), v2 (330/534), v3 (334/538) & v4 (342/546) hex and rejects invalid", () => {
  const b7 = encodeBoard(initialBoard(7));
  const b10 = encodeBoard(initialBoard(10));
  const hex7Legacy = bytesToHex(b7.slice(0, STATE_BYTES_7_LEGACY));
  const hex7V2 = bytesToHex(b7.slice(0, STATE_BYTES_7_V2));
  const hex7V3 = bytesToHex(b7.slice(0, STATE_BYTES_7_V3));
  const hex7V4 = bytesToHex(b7);
  const hex10Legacy = bytesToHex(b10.slice(0, STATE_BYTES_10_LEGACY));
  const hex10V2 = bytesToHex(b10.slice(0, STATE_BYTES_10_V2));
  const hex10V3 = bytesToHex(b10.slice(0, STATE_BYTES_10_V3));
  const hex10V4 = bytesToHex(b10);

  assert.equal(hex7Legacy.length, 266);
  assert.equal(hex7V2.length, 330);
  assert.equal(hex7V3.length, 334);
  assert.equal(hex7V4.length, 342);
  assert.equal(hex10Legacy.length, 470);
  assert.equal(hex10V2.length, 534);
  assert.equal(hex10V3.length, 538);
  assert.equal(hex10V4.length, 546);

  assert.equal(isValidStateHex(hex7Legacy), true);
  assert.equal(isValidStateHex(hex7V2), true);
  assert.equal(isValidStateHex(hex7V3), true);
  assert.equal(isValidStateHex(hex7V4), true);
  assert.equal(isValidStateHex(hex10Legacy), true);
  assert.equal(isValidStateHex(hex10V2), true);
  assert.equal(isValidStateHex(hex10V3), true);
  assert.equal(isValidStateHex(hex10V4), true);
  assert.equal(isValidStateHex(hex10V4.toUpperCase()), true);

  // Non-zero water & turnCap=0/40/50 are accepted.
  const bWater = mk(10, [["c2", 0, NEC], ["h7", 1, NEC]], { waterMask: maskFromCells([50, 49]), turnCap: 0 });
  assert.equal(isValidStateHex(bytesToHex(encodeBoard(bWater))), true);

  // Reject malformed strings, bad lengths, whitespace, invalid payload bytes, overlapping masks.
  assert.equal(isValidStateHex(""), false);
  assert.equal(isValidStateHex("deadbeef"), false);
  assert.equal(isValidStateHex(`${hex7V3} `), false);
  assert.equal(isValidStateHex(hex7V3.slice(0, -1)), false);
  assert.equal(isValidStateHex(hex7V3.slice(0, -2)), false); // 332 chars = 166 bytes (neither v2 nor v3)
  assert.equal(isValidStateHex("z".repeat(334)), false);
  const badCell = b7.slice();
  badCell[0] = 99;
  assert.equal(isValidStateHex(bytesToHex(badCell)), false);
});

test("STANDARD_MAPS_10: all 10 official 10x10 maps pass structural, symmetry, reachability, and wire round-trip invariants", () => {
  const spec = getBoardSpec(10);
  const spawnHexes = new Set<number>([
    spec.necroStart[0],
    ...spec.neighbors[spec.necroStart[0]],
    spec.necroStart[1],
    ...spec.neighbors[spec.necroStart[1]],
  ]);
  assert.equal(STANDARD_MAPS_10.length, 10);
  const expectedWaterCounts = new Map<string, number>([
    ["midnight_lake", 13],
    ["eternal_battlefield", 14],
    ["forbidden_isle", 42],
    ["mega_puddles", 22],
    ["blackened_shores", 18],
    ["river_styx", 14],
    ["sorcerers_lair", 17],
    ["chaos_diamond", 16],
    ["apocalypse", 12],
    ["treacherous_pathways", 7],
  ]);

  const ids = new Set<string>();
  let rotMaps = 0;
  let reflMaps = 0;

  for (const preset of STANDARD_MAPS_10) {
    assert.ok(!ids.has(preset.id), `duplicate standard map id ${preset.id}`);
    ids.add(preset.id);
    assert.equal(preset.graveyardMask & ~spec.fullMask, 0n, `${preset.id}: graveyard OOB bits`);
    assert.equal(preset.waterMask & ~spec.fullMask, 0n, `${preset.id}: water OOB bits`);
    assert.equal(preset.graveyardMask & preset.waterMask, 0n, `${preset.id}: gy & water overlap`);

    const gy = cellsFromMask(preset.graveyardMask, spec.cells);
    const wt = cellsFromMask(preset.waterMask, spec.cells);
    const gySet = new Set(gy);
    const wtSet = new Set(wt);

    assert.equal(gy.length, 10, `${preset.id}: expected 10 graveyards`);
    assert.equal(wt.length, expectedWaterCounts.get(preset.id), `${preset.id}: water count mismatch`);

    for (const w of wt) {
      assert.ok(!spawnHexes.has(w), `${preset.id}: water on spawn hex ${spec.cellName(w)}`);
    }
    // Pairwise graveyard separation (hexDist >= 2) and exact 4 home (d_necro <= 2) + 6 midfield (d_necro >= 3).
    let homeCount = 0;
    for (const g of gy) {
      for (const nb of spec.neighbors[g]) {
        assert.ok(!gySet.has(nb), `${preset.id}: adjacent graveyards ${spec.cellName(g)} and ${spec.cellName(nb)}`);
      }
      const dMin = Math.min(spec.hexDist(g, spec.necroStart[0]), spec.hexDist(g, spec.necroStart[1]));
      if (dMin <= 2) homeCount++;
    }
    assert.equal(homeCount, 4, `${preset.id}: expected 4 home graveyards (d_necro <= 2), got ${homeCount}`);

    // Exact rotational (180°) or reflectional (necro-axis) symmetry on both graveyards and water.
    const isRotSym =
      gy.every((g) => gySet.has(spec.rotCell(g))) && wt.every((w) => wtSet.has(spec.rotCell(w)));
    const isReflSym =
      gy.every((g) => gySet.has(spec.reflectNecro(g))) && wt.every((w) => wtSet.has(spec.reflectNecro(w)));
    assert.ok(isRotSym || isReflSym, `${preset.id}: neither rotational nor reflectional symmetry`);
    if (isRotSym) rotMaps++;
    if (isReflSym) reflMaps++;

    // All graveyards reachable from both necromancers over !water.
    for (const start of spec.necroStart) {
      const seen = new Set<number>([start]);
      const stack = [start];
      while (stack.length > 0) {
        const cur = stack.pop()!;
        for (const nb of spec.neighbors[cur]) {
          if (wtSet.has(nb) || seen.has(nb)) continue;
          seen.add(nb);
          stack.push(nb);
        }
      }
      for (const g of gy) {
        assert.ok(seen.has(g), `${preset.id}: graveyard ${spec.cellName(g)} unreachable from ${spec.cellName(start)}`);
      }
    }

    // Round-trip through initialStandardMapBoard -> encodeBoard -> decodeBoard (including gy_on_spawn maps!).
    const board = initialStandardMapBoard(spec, preset.id);
    assert.equal(board.graveyardMask, preset.graveyardMask);
    assert.equal(board.waterMask, preset.waterMask);
    assert.equal(board.turn, 0);
    assert.deepEqual(board.money, [0, 3]);
    const bytes = encodeBoard(board);
    assert.equal(bytes.length, STATE_BYTES_10);
    const rt = decodeBoard(bytes);
    assert.equal(rt.graveyardMask, preset.graveyardMask);
    assert.equal(rt.waterMask, preset.waterMask);
    assert.deepEqual(Array.from(rt.cells), Array.from(board.cells));
    assert.equal(findStandardMapPreset(rt.graveyardMask, rt.waterMask)?.id, preset.id);
  }

  assert.equal(rotMaps, 5, "exact 5 rotationally symmetric standard maps");
  assert.equal(reflMaps, 5, "exact 5 reflectionally symmetric standard maps");

  // Forbidden Isle (b2, i7) and River Styx (d2, g7) start with symmetric zombies standing on graveyards.
  const isle = initialStandardMapBoard(10, "forbidden_isle");
  assert.equal(isle.isGraveyard[spec.parseCell("b2")!], true);
  assert.equal(isle.isGraveyard[spec.parseCell("i7")!], true);
  assert.equal(graveyardsHeld(isle, 0), 1);
  assert.equal(graveyardsHeld(isle, 1), 1);

  const styx = initialStandardMapBoard(10, "river_styx");
  assert.equal(styx.isGraveyard[spec.parseCell("d2")!], true);
  assert.equal(styx.isGraveyard[spec.parseCell("g7")!], true);
  assert.equal(graveyardsHeld(styx, 0), 1);
  assert.equal(graveyardsHeld(styx, 1), 1);

  // Lookup & error cases.
  assert.equal(findStandardMapPreset(spec.defaultGraveyardMask, 0n), null);
  assert.throws(() => initialStandardMapBoard(7, "midnight_lake"), /10×10/);
  assert.throws(() => initialStandardMapBoard(10, "nonexistent_map"), /unknown standard map/);
});

test("generateRandomMap invariants across 200 seeds on 7x7 and 10x10 (+ non-pathological clustered water)", () => {
  const landComponents = (spec: ReturnType<typeof getBoardSpec>, blocked: Set<number>): number[] => {
    const seen = new Set<number>();
    const sizes: number[] = [];
    for (let i = 0; i < spec.cells; i++) {
      if (blocked.has(i) || seen.has(i)) continue;
      let count = 0;
      const stack = [i];
      seen.add(i);
      while (stack.length > 0) {
        const cur = stack.pop()!;
        count++;
        for (const nb of spec.neighbors[cur]) {
          if (blocked.has(nb) || seen.has(nb)) continue;
          seen.add(nb);
          stack.push(nb);
        }
      }
      sizes.push(count);
    }
    return sizes;
  };

  const landBfsDist = (spec: ReturnType<typeof getBoardSpec>, start: number, goal: number, wtSet: Set<number>): number => {
    const dist = new Int16Array(spec.cells).fill(-1);
    const q = [start];
    dist[start] = 0;
    for (let head = 0; head < q.length; head++) {
      const cur = q[head];
      if (cur === goal) return dist[cur];
      for (const nb of spec.neighbors[cur]) {
        if (wtSet.has(nb) || dist[nb] !== -1) continue;
        dist[nb] = dist[cur] + 1;
        q.push(nb);
      }
    }
    return Infinity;
  };

  for (const n of [7, 10] as const) {
    const spec = getBoardSpec(n);
    const spawnHexes = new Set<number>([
      spec.necroStart[0],
      ...spec.neighbors[spec.necroStart[0]],
      spec.necroStart[1],
      ...spec.neighbors[spec.necroStart[1]],
    ]);
    const nearSpawnHexes = new Set<number>();
    for (const s of spawnHexes) {
      for (const nb of spec.neighbors[s]) {
        if (!spawnHexes.has(nb)) nearSpawnHexes.add(nb);
      }
    }
    const expectedCount = n === 7 ? 6 : 10;
    const expectedNear = n === 7 ? 2 : 4;
    const expectedMidfield = expectedCount - expectedNear;
    const seenMasks = new Set<bigint>();
    let rotCount = 0;
    let reflCount = 0;

    for (let seed = 1; seed <= 200; seed++) {
      const rng = mulberry32(seed * 2654435761);
      const m = generateRandomMap(spec, false, rng);
      assert.equal(m.waterMask, 0n);
      assert.equal(m.graveyardMask & ~spec.fullMask, 0n);
      const gy = cellsFromMask(m.graveyardMask, spec.cells);
      assert.equal(gy.length, expectedCount);
      seenMasks.add(m.graveyardMask);

      if (m.symmetry === "rotational") rotCount++;
      else reflCount++;
      const sym = m.symmetry === "rotational" ? spec.rotCell : spec.reflectNecro;
      const gySet = new Set(gy);
      let nearCount = 0;
      for (const g of gy) {
        assert.ok(!spawnHexes.has(g), `seed ${seed}: graveyard on spawn hex ${spec.cellName(g)}`);
        assert.ok(gySet.has(sym(g)), `seed ${seed}: asymmetry at ${spec.cellName(g)}`);
        for (const nb of spec.neighbors[g]) {
          assert.ok(!gySet.has(nb), `seed ${seed}: adjacent graveyards ${spec.cellName(g)} and ${spec.cellName(nb)}`);
        }
        if (nearSpawnHexes.has(g)) nearCount++;
      }
      assert.equal(nearCount, expectedNear, `seed ${seed}: expected exact ${expectedNear} home graveyards`);
      assert.equal(gy.length - nearCount, expectedMidfield, `seed ${seed}: expected exact ${expectedMidfield} midfield graveyards`);
    }

    assert.ok(rotCount >= 60 && reflCount >= 60, `expected ~50/50 symmetry split on ${n}x${n}, got ${rotCount}/${reflCount}`);
    assert.ok(seenMasks.size > 100, `expected diverse maps on ${n}x${n}, got ${seenMasks.size} unique`);
  }

  // Upgraded clustered water generator & anti-pathology checks on 7x7 and 10x10 (200 seeds each).
  for (const n of [7, 10] as const) {
    const spec = getBoardSpec(n);
    const spawns = new Set<number>([
      spec.necroStart[0],
      ...spec.neighbors[spec.necroStart[0]],
      spec.necroStart[1],
      ...spec.neighbors[spec.necroStart[1]],
    ]);
    const nearSpawnHexes = new Set<number>();
    for (const s of spawns) {
      for (const nb of spec.neighbors[s]) {
        if (!spawns.has(nb)) nearSpawnHexes.add(nb);
      }
    }
    const expectedNear = n === 7 ? 2 : 4;
    const minW = n === 7 ? 4 : 10;
    const maxW = n === 7 ? 10 : 22;
    const maxNecroDist = spec.hexDist(spec.necroStart[0], spec.necroStart[1]) + 2;

    let totalWaterDeg = 0;
    let totalWaterCells = 0;
    let mapsWithBlobGe3 = 0;

    for (let seed = 1; seed <= 200; seed++) {
      const m = generateRandomMap(spec, true, mulberry32(seed * 1013904223 + n));
      const wt = cellsFromMask(m.waterMask, spec.cells);
      const gy = cellsFromMask(m.graveyardMask, spec.cells);
      assert.ok(wt.length >= minW && wt.length <= maxW, `${n}x${n} seed ${seed}: water count ${wt.length} outside ${minW}..=${maxW}`);
      assert.equal(m.graveyardMask & m.waterMask, 0n);

      const sym = m.symmetry === "rotational" ? spec.rotCell : spec.reflectNecro;
      const wtSet = new Set(wt);
      const gySet = new Set(gy);
      let nearCount = 0;
      for (const g of gy) {
        assert.ok(!spawns.has(g), `${n}x${n} seed ${seed}: graveyard on spawn hex ${spec.cellName(g)}`);
        assert.ok(gySet.has(sym(g)), `${n}x${n} seed ${seed}: asymmetric graveyard at ${spec.cellName(g)}`);
        if (nearSpawnHexes.has(g)) nearCount++;
      }
      assert.equal(nearCount, expectedNear, `${n}x${n} seed ${seed}: expected exact ${expectedNear} home graveyards`);

      for (const w of wt) {
        assert.ok(!spawns.has(w), `${n}x${n} seed ${seed}: water on spawn hex ${spec.cellName(w)}`);
        assert.ok(wtSet.has(sym(w)), `${n}x${n} seed ${seed}: asymmetric water at ${spec.cellName(w)}`);
        for (const nb of spec.neighbors[w]) {
          if (wtSet.has(nb)) totalWaterDeg++;
        }
      }
      totalWaterCells += wt.length;

      // Water cluster size stats.
      const seenW = new Set<number>();
      let maxBlob = 0;
      for (const w of wt) {
        if (seenW.has(w)) continue;
        let sz = 0;
        const st = [w];
        seenW.add(w);
        while (st.length > 0) {
          const cur = st.pop()!;
          sz++;
          for (const nb of spec.neighbors[cur]) {
            if (wtSet.has(nb) && !seenW.has(nb)) {
              seenW.add(nb);
              st.push(nb);
            }
          }
        }
        if (sz > maxBlob) maxBlob = sz;
      }
      if (maxBlob >= 3) mapsWithBlobGe3++;

      // Anti-pathology 1: single connected land component (all non-water cells reachable).
      const comps = landComponents(spec, wtSet);
      assert.deepEqual(comps, [spec.cells - wt.length], `${n}x${n} seed ${seed}: disconnected land components ${comps.join(",")}`);

      // Anti-pathology 2: Necro-to-Necro land BFS distance <= hexDist + 2.
      const necroDist = landBfsDist(spec, spec.necroStart[0], spec.necroStart[1], wtSet);
      assert.ok(necroDist <= maxNecroDist, `${n}x${n} seed ${seed}: necro land dist ${necroDist} > ${maxNecroDist}`);

      // Anti-pathology 3: zero non-trivial 1-hex bottlenecks (removing any land cell leaves at most 1 component of size >= 2).
      for (let u = 0; u < spec.cells; u++) {
        if (wtSet.has(u)) continue;
        wtSet.add(u);
        const splitComps = landComponents(spec, wtSet);
        wtSet.delete(u);
        const bigComps = splitComps.filter((sz) => sz >= 2).length;
        assert.ok(
          bigComps <= 1,
          `${n}x${n} seed ${seed}: 1-hex bottleneck at ${spec.cellName(u)} splits land into [${splitComps.join(",")}]`,
        );
      }

      // Round-trip through initialBoard -> encodeBoard -> decodeBoard.
      const b = initialBoard(spec, { graveyardMask: m.graveyardMask, waterMask: m.waterMask });
      const rt = decodeBoard(encodeBoard(b));
      assert.equal(rt.graveyardMask, m.graveyardMask);
      assert.equal(rt.waterMask, m.waterMask);
    }

    // Realistic water clustering check (far above the old scattered 0.34 mean water degree).
    const meanWaterDeg = totalWaterDeg / totalWaterCells;
    if (n === 10) {
      assert.ok(meanWaterDeg >= 1.1 && meanWaterDeg <= 2.4, `10x10 mean water degree ${meanWaterDeg.toFixed(2)} out of realistic clustered range`);
      assert.ok(mapsWithBlobGe3 >= 140, `10x10 expected >=140/200 maps with water blob >= 3, got ${mapsWithBlobGe3}`);
    } else {
      assert.ok(meanWaterDeg >= 0.7, `7x7 mean water degree ${meanWaterDeg.toFixed(2)} too scattered`);
    }
  }

  // initialRandomMapBoard defaults withWater = true and accepts withWater = false (both boolean and opts).
  const rb = initialRandomMapBoard(10, { rng: mulberry32(42) });
  assert.equal(rb.turn, 0);
  assert.deepEqual(rb.money, [0, 3]);
  assert.equal(rb.graveyardCells.length, 10);
  assert.ok(rb.waterCells.length >= 10 && rb.waterCells.length <= 22, "default random map includes clustered water (10..=22)");
  assert.equal(encodeBoard(rb).length, STATE_BYTES_10);

  const rbNoWater = initialRandomMapBoard(10, { withWater: false, rng: mulberry32(42) });
  assert.equal(rbNoWater.waterMask, 0n);
  const rbBoolNoWater = initialRandomMapBoard(7, false);
  assert.equal(rbBoolNoWater.waterMask, 0n);
});

test("applyMoveLocal, diffPositions, and parseTurnBreakdown use dynamic graveyards & preserve water", () => {
  const must = <T,>(x: T | null): T => {
    assert.ok(x !== null);
    return x!;
  };
  // Custom 7x7 graveyards on a0, c0, e0, g0, a6, g6 (none are default 7x7 graveyards!).
  const customGy = maskFromCells([c7("a0"), c7("c0"), c7("e0"), c7("g0"), c7("a6"), c7("g6")]);
  const customWater = maskFromCells([c7("d3")]);
  // Yellow holds 2 custom graveyards (a0, c0); Blue holds 4 custom graveyards (e0, g0, a6, g6) = GRAVEYARDS_TO_WIN!
  // Also place a Yellow unit on default graveyard b4 to verify static graveyards are NOT counted.
  const s0 = mk(
    7,
    [
      ["a0", 0, NEC],
      ["c0", 0, Z],
      ["b4", 0, Z],
      ["e0", 1, NEC],
      ["g0", 1, Z],
      ["a6", 1, Z],
      ["g6", 1, Z],
    ],
    {
      money: [1, 0],
      side: 0,
      phase: 1,
      turn: 2,
      ply: 10,
      graveyardMask: customGy,
      waterMask: customWater,
    },
  );
  // EndPhase closes Yellow's turn -> Yellow gets BASE_INCOME(3) + 2 dynamic graveyards = +5 (NOT +3 for b4!),
  // and Blue wins via holding 4 dynamic graveyards!
  const s1 = must(applyMoveLocal(s0, new Uint8Array([4])));
  assert.equal(s1.graveyardMask, customGy);
  assert.equal(s1.waterMask, customWater);
  assert.equal(s1.money[0], 1 + 3 + 2, "income uses dynamic graveyards (2), ignoring static b4");
  assert.equal(s1.winner, 2, "Blue wins via 4 dynamic graveyards");

  // diffPositions tracks custom graveyard flips and rejects mismatched maps.
  const dPrev = mk(7, [["a1", 0, Z], ["f6", 1, NEC]], { graveyardMask: customGy, waterMask: customWater });
  const dNext = mk(7, [["a0", 0, Z, MOVED], ["f6", 1, NEC]], { graveyardMask: customGy, waterMask: customWater });
  const diff = must(diffPositions(dPrev, dNext));
  assert.deepEqual([...diff.graveyardFlipped], [[c7("a0"), { prev: null, next: 0 }]]);
  assert.deepEqual(diff.graveyardDelta, [1, 0]);
  const diffMismatch = diffPositions(dPrev, mk(7, [["a0", 0, Z, MOVED], ["f6", 1, NEC]]));
  assert.equal(diffMismatch, null, "diffPositions returns null across different graveyard maps");

  // parseTurnBreakdown marks claimsGraveyard & onGraveyard from board.isGraveyard.
  const bd = parseTurnBreakdown("Za1→a0  +Z  Z@c0", dPrev);
  assert.equal(bd.nonCombatMoves[0]?.claimsGraveyard, true, "a0 is a custom graveyard");
  assert.equal(bd.spawns[0]?.onGraveyard, true, "c0 is a custom graveyard");
  const bdDefault = parseTurnBreakdown("Za1→a0  +Z  Z@c0", mk(7, [["a1", 0, Z], ["f6", 1, NEC]]));
  assert.equal(bdDefault.nonCombatMoves[0]?.claimsGraveyard, false, "a0 is NOT a default graveyard");
  assert.equal(bdDefault.spawns[0]?.onGraveyard, false, "c0 is NOT a default graveyard");
});

test("sameBoardIgnoringPly ignores ply at PLY_OFFSET and distinguishes graveyards/water", () => {
  const b1 = initialBoard(10);
  const b2 = { ...b1, ply: 42 };
  const hex1 = bytesToHex(encodeBoard(b1));
  const hex2 = bytesToHex(encodeBoard(b2));
  const hex1Legacy = bytesToHex(encodeBoard(b1).slice(0, STATE_BYTES_10_LEGACY));

  assert.equal(sameBoardIgnoringPly(hex1, hex2), true, "same v2 board with different ply");
  assert.equal(sameBoardIgnoringPly(hex1Legacy, hex2), true, "legacy default-map matches v2 default-map with different ply");

  const diffGy = initialRandomMapBoard(10, { rng: mulberry32(7) });
  assert.ok(diffGy.graveyardMask !== b1.graveyardMask);
  assert.equal(sameBoardIgnoringPly(hex1, bytesToHex(encodeBoard(diffGy))), false, "different graveyards must not match");

  const withWater = initialBoard(10, { waterMask: maskFromCells([50, 49]) });
  assert.equal(sameBoardIgnoringPly(hex1, bytesToHex(encodeBoard(withWater))), false, "different water must not match");

  const diffWinner = { ...b1, winner: 1 };
  assert.equal(sameBoardIgnoringPly(hex1, bytesToHex(encodeBoard(diffWinner))), false, "different winner must not match");

  assert.equal(sameBoardIgnoringPly("nothex", hex1), false);
});

// ── Step 2: water legality tests ────────────────────────────────────────────

test("decodeBoard: rejects non-flying units on water while accepting flyers (K, G)", () => {
  const spec7 = getBoardSpec(7);
  const water = maskFromCells([c7("d3")]);

  // Flyers (Skeleton K and Ghost G) for both sides are accepted on water.
  for (const side of [0, 1]) {
    for (const flyer of [K, G]) {
      const okBoard = mk(7, [["a0", 0, NEC], ["g6", 1, NEC], ["d3", side, flyer]], { waterMask: water });
      assert.equal(okBoard.cells[c7("d3")], encodeCell(side, flyer));
      assert.equal(isWater(okBoard, c7("d3")), true);
    }
  }

  // Ground units (Necromancer, Zombie, Serpent, Warg) on water must be rejected by decodeBoard / isValidStateHex.
  const baseBytes = encodeBoard(mk(7, [["a0", 0, NEC], ["g6", 1, NEC]], { waterMask: water }));
  for (const side of [0, 1]) {
    for (const ground of [NEC, Z, R, W]) {
      const bad = baseBytes.slice();
      bad[c7("d3")] = encodeCell(side, ground);
      assert.throws(() => decodeBoard(bad), /non-flying .* cannot stand on water at d3/);
      assert.equal(tryDecodeBoard(bad), null);
      assert.equal(isValidStateHex(bytesToHex(bad)), false);
    }
    // Sanity check: placing K or G into the same raw buffer decodes cleanly.
    for (const flyer of [K, G]) {
      const good = baseBytes.slice();
      good[c7("d3")] = encodeCell(side, flyer);
      const dec = decodeBoard(good);
      assert.equal(dec.cells[c7("d3")], encodeCell(side, flyer));
      assert.equal(spec7.cellName(c7("d3")), "d3");
    }
  }
});

test("water movement & shortestMovePath: ground units blocked/detour, flyers traverse & land", () => {
  // Single water hex at b0: Warg (speed 3) detours a0 -> a1 -> b1 -> c0 (3 steps), Serpent (speed 2) cannot reach c0.
  const w1 = maskFromCells([c7("b0")]);
  const warg = mk(7, [["a0", 0, W]], { waterMask: w1 });
  assert.ok(!moveTargets(warg, c7("a0")).includes(c7("b0")), "ground unit cannot land on water");
  assert.ok(moveTargets(warg, c7("a0")).includes(c7("c0")), "warg detours around water in 3 steps");
  assert.equal(shortestMovePath(warg, c7("a0"), c7("b0")), null, "cannot path onto water");
  assert.deepEqual(shortestMovePath(warg, c7("a0"), c7("c0")), [c7("a0"), c7("a1"), c7("b1"), c7("c0")]);
  assert.equal(applyMoveLocal(warg, new Uint8Array([0, c7("a0"), c7("b0")])), null, "applyMoveLocal rejects ground move onto water");
  const movedWarg = must(applyMoveLocal(warg, new Uint8Array([0, c7("a0"), c7("c0")])));
  assert.equal(movedWarg.cells[c7("c0")], encodeCell(0, W));

  const serp = mk(7, [["a0", 0, R]], { waterMask: w1 });
  assert.ok(!moveTargets(serp, c7("a0")).includes(c7("b0")));
  assert.ok(!moveTargets(serp, c7("a0")).includes(c7("c0")), "serpent speed 2 cannot make 3-step detour around b0 water");
  assert.equal(shortestMovePath(serp, c7("a0"), c7("c0")), null);
  assert.equal(applyMoveLocal(serp, new Uint8Array([0, c7("a0"), c7("c0")])), null);

  // Full water moat at b0, a1 boxes in every ground unit at a0 (N, Z, R, W).
  const moat = maskFromCells([c7("b0"), c7("a1")]);
  for (const ground of [NEC, Z, R, W]) {
    const boxed = mk(7, [["a0", 0, ground]], { waterMask: moat });
    assert.deepEqual(moveTargets(boxed, c7("a0")), [], `ground unit ${UNITS[ground].name} boxed by water`);
  }

  // Flyers (K, G) move onto water normally.
  for (const flyer of [K, G]) {
    const fl = mk(7, [["a0", 0, flyer]], { waterMask: moat });
    assert.deepEqual(moveTargets(fl, c7("a0")), sorted([c7("b0"), c7("a1")]));
    assert.deepEqual(shortestMovePath(fl, c7("a0"), c7("b0")), [c7("a0"), c7("b0")]);
    const after = must(applyMoveLocal(fl, new Uint8Array([0, c7("a0"), c7("b0")])));
    assert.equal(after.cells[c7("b0")], encodeCell(0, flyer));
  }

  // Flying unit with speed 2 traverses across water to land on land or water.
  const g = UNITS[G];
  const origSpeed = g.speed;
  g.speed = 2;
  try {
    const fl2 = mk(7, [["a0", 0, G]], { waterMask: moat });
    assert.ok(moveTargets(fl2, c7("a0")).includes(c7("c0")), "flyer crosses water moat");
    assert.deepEqual(shortestMovePath(fl2, c7("a0"), c7("c0")), [c7("a0"), c7("b0"), c7("c0")]);
  } finally {
    g.speed = origSpeed;
  }
});

test("water cyclic swaps: ground cannot swap onto flyer-on-water; flyers can swap; water blocks ground swap bridge", () => {
  const wB0 = maskFromCells([c7("b0")]);

  // Ground unit (Z, N, R, W) at a0 cannot swap with friendly flyer (K/G) on water at b0.
  for (const ground of [NEC, Z, R, W]) {
    for (const flyer of [K, G]) {
      const b = mk(7, [["a0", 0, ground], ["b0", 0, flyer]], { waterMask: wB0 });
      assert.ok(!ringTargets(b, c7("a0")).includes(c7("b0")), `${UNITS[ground].name} cannot ring-target water`);
      assert.ok(ringTargets(b, c7("b0")).includes(c7("a0")), "flyer on water can reach land friend");
      assert.equal(canSwapUnits(b, c7("a0"), c7("b0")), false);
      assert.equal(canSwapUnits(b, c7("b0"), c7("a0")), false);
      assert.equal(applyMoveLocal(b, new Uint8Array([5, c7("a0"), c7("b0")])), null);
    }
  }

  // Two flyers (K on land, G on water) CAN swap!
  const ff = mk(7, [["a0", 0, K], ["b0", 0, G]], { waterMask: wB0 });
  assert.equal(canSwapUnits(ff, c7("a0"), c7("b0")), true);
  const swapped = must(applyMoveLocal(ff, new Uint8Array([5, c7("a0"), c7("b0")])));
  assert.equal(swapped.cells[c7("a0")], encodeCell(0, G));
  assert.equal(swapped.cells[c7("b0")], encodeCell(0, K));

  // Water at b0 blocks Serpent (speed 2) at c0 from swapping with Warg (speed 3) at a0,
  // whereas two Wargs CAN detour around b0 water in 3 steps to swap.
  const wr = mk(7, [["a0", 0, W], ["c0", 0, R]], { waterMask: wB0 });
  assert.equal(canSwapUnits(wr, c7("a0"), c7("c0")), false);
  const ww = mk(7, [["a0", 0, W], ["c0", 0, W]], { waterMask: wB0 });
  assert.equal(canSwapUnits(ww, c7("a0"), c7("c0")), true);
});

test("water combat: attacks ignore water (ground attacks flyer-on-water, flyer-on-water attacks land/water)", () => {
  const water = maskFromCells([c7("b0"), c7("c0")]);
  // Yellow Zombie & Serpent on land adjacent to Blue Skeleton on water at b0; Blue Ghost on water at c0.
  const b = mk(
    7,
    [
      ["a0", 0, R], // Serpent (dmg 3) on land, adjacent to b0 water
      ["a1", 0, NEC], // Necromancer (unsummon) on land, adjacent to b0 water
      ["b0", 1, K], // Skeleton (def 2, persistent) on water
      ["c0", 1, G], // Ghost on water
    ],
    { waterMask: water, money: [0, 0] },
  );

  // Ground Serpent can immediately attack enemy Skeleton on water.
  assert.deepEqual(attackTargets(b, c7("a0")), [c7("b0")]);
  assert.ok(threatCells(b, c7("a0")).includes(c7("b0")));
  assert.ok(attackersOfCell(b, c7("b0"), 0).lethal);
  const afterKill = must(applyMoveLocal(b, new Uint8Array([1, c7("a0"), c7("b0")])));
  assert.equal(afterKill.cells[c7("b0")], 0, "ground Serpent kills Skeleton on water");
  assert.equal(afterKill.money[1], 2, "rebate paid normally");

  // Necromancer unsummon against persistent Skeleton on water deals 1 damage.
  const afterUnsum = must(applyMoveLocal(b, new Uint8Array([1, c7("a1"), c7("b0")])));
  assert.equal(damageOf(afterUnsum.pstate[c7("b0")]), 1);

  // Flyer on water (Blue Skeleton at b0) can attack ground Serpent at a0 on land.
  const blueTurn = mk(7, [["a0", 0, R], ["b0", 1, K], ["c0", 0, G]], { side: 1, waterMask: water });
  assert.deepEqual(attackTargets(blueTurn, c7("b0")), sorted([c7("a0"), c7("c0")]));
  const hitLand = must(applyMoveLocal(blueTurn, new Uint8Array([1, c7("b0"), c7("a0")])));
  assert.equal(hitLand.cells[c7("a0")], 0, "flyer on water kills ground unit on land");
  const hitWater = must(applyMoveLocal(blueTurn, new Uint8Array([1, c7("b0"), c7("c0")])));
  assert.equal(hitWater.cells[c7("c0")], 0, "flyer on water kills enemy flyer on water");

  // Move-then-attack: ground Warg moves along land to attack enemy flyer on water, but cannot cross water moat.
  const approach = mk(7, [["a0", 0, W], ["c0", 1, K]], { waterMask: maskFromCells([c7("c0")]) });
  assert.deepEqual(futureAttackTargets(approach, c7("a0")), [c7("c0")]);
  assert.equal(minimalMovementAttackOrigin(approach, c7("a0"), c7("c0")), c7("b0"));

  const blocked = mk(7, [["a0", 0, W], ["c0", 1, K]], { waterMask: maskFromCells([c7("b0"), c7("a1"), c7("c0")]) });
  assert.deepEqual(futureAttackTargets(blocked, c7("a0")), []);
  assert.equal(minimalMovementAttackOrigin(blocked, c7("a0"), c7("c0")), null);
});

test("water spawning: flyer-only on water in spawnCells, applyMoveLocal, and applyStagedSpawns", () => {
  // Yellow Necromancer at a0 (neighbors b0, a1). Make b0 water and a1 land.
  const water = maskFromCells([c7("b0")]);
  const b = mk(7, [["a0", 0, NEC], ["g6", 1, NEC]], {
    phase: 1,
    turn: 2,
    money: [10, 0],
    reinforcements: [[1, 1, 1, 1, 1], [0, 0, 0, 0, 0]],
    waterMask: water,
  });

  // Unfiltered spawnCells returns both land and water empty neighbors.
  assert.deepEqual(spawnCells(b, 0), sorted([c7("b0"), c7("a1")]));
  // Ground units (Z, R, W) can spawn only on land a1.
  for (const ground of [Z, R, W]) {
    assert.deepEqual(spawnCells(b, 0, ground), [c7("a1")], `${UNITS[ground].name} excluded from water spawn`);
    assert.equal(applyMoveLocal(b, new Uint8Array([3, ground, c7("b0")])), null, `cannot spawn ${UNITS[ground].name} on water`);
    const onLand = must(applyMoveLocal(b, new Uint8Array([3, ground, c7("a1")])));
    assert.equal(onLand.cells[c7("a1")], encodeCell(0, ground));
  }
  // Flyers (K, G) can spawn on BOTH water b0 and land a1.
  for (const flyer of [K, G]) {
    assert.deepEqual(spawnCells(b, 0, flyer), sorted([c7("b0"), c7("a1")]), `${UNITS[flyer].name} can spawn on water`);
    const onWater = must(applyMoveLocal(b, new Uint8Array([3, flyer, c7("b0")])));
    assert.equal(onWater.cells[c7("b0")], encodeCell(0, flyer));
    assert.equal(onWater.pstate[c7("b0")], EXHAUSTED);
  }

  // applyStagedSpawns enforces flyer-only spawning on water.
  const atkPhase = mk(7, [["a0", 0, NEC], ["g6", 1, NEC]], {
    phase: 0,
    turn: 2,
    money: [10, 0],
    waterMask: water,
  });
  const stagedGround = applyStagedSpawns(atkPhase, [
    { kind: "buy", unit: Z },
    { kind: "spawn", unit: Z, cell: c7("b0") },
  ]);
  assert.deepEqual(stagedGround.droppedCells, [c7("b0")], "ground staged spawn on water is dropped");
  assert.equal(stagedGround.board.cells[c7("b0")], 0);
  assert.equal(stagedGround.board.reinforcements[0][BUYABLE.indexOf(Z)], 1, "zombie stays in reinforcements");

  const stagedFlyer = applyStagedSpawns(atkPhase, [
    { kind: "buy", unit: K },
    { kind: "spawn", unit: K, cell: c7("b0") },
  ]);
  assert.deepEqual(stagedFlyer.droppedCells, []);
  assert.equal(stagedFlyer.board.cells[c7("b0")], encodeCell(0, K));
  assert.ok(stagedFlyer.stagedCells.has(c7("b0")));
});

test("unitCouldAttack with water: ground blocked by water wall, ignores unit blockers, flyers unimpeded", () => {
  // Water moat at b0, a1 isolates a0 from c0 (hexDist = 2 <= R speed 2 + range 1 = 3).
  const moat = maskFromCells([c7("b0"), c7("a1")]);
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, R], ["c0", 1, Z]], { waterMask: moat }), c7("a0")), false, "serpent blocked by water moat");
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, W], ["c0", 1, Z]], { waterMask: moat }), c7("a0")), false, "warg blocked by water moat");

  // Ground unit on land CAN still attack an enemy flyer directly on adjacent water (attacks ignore water).
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, R], ["b0", 1, K]], { waterMask: moat }), c7("a0")), true);
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, Z], ["b0", 1, G]], { waterMask: moat }), c7("a0")), true, "lumbering ground attacks adjacent flyer on water");
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, Z], ["c0", 1, G]], { waterMask: maskFromCells([c7("c0")]) }), c7("a0")), false, "lumbering cannot move first");

  // Single water hex at b0: Serpent (speed 2) reaches b1 (a0->a1->b1, 2 steps) which is adjacent to c0, NOT d0!
  // Without water, hexDist(a0, d0) = 3 <= 2 + 1 would be true; with water at b0, Serpent cannot reach d0, while Warg (speed 3) CAN via a0->a1->b1->c0!
  const wB0 = maskFromCells([c7("b0")]);
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, R], ["c0", 1, Z]], { waterMask: wB0 }), c7("a0")), true, "serpent detours to b1 to reach c0");
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, R], ["d0", 1, Z]], { waterMask: wB0 }), c7("a0")), false, "serpent detour too short for d0");
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, W], ["d0", 1, Z]], { waterMask: wB0 }), c7("a0")), true, "warg detours a0->a1->b1->c0 to reach d0");

  // Ground unit still ignores UNIT blockers (optimistic like steps::could_attack), even when water exists elsewhere on the map.
  const farWater = maskFromCells([c7("g6")]);
  assert.equal(
    unitCouldAttack(mk(7, [["a0", 0, R], ["b0", 1, Z], ["a1", 1, Z], ["d0", 1, Z]], { waterMask: farWater }), c7("a0")),
    true,
    "unit blockers still ignored optimistically",
  );
  // Enemy unit on land at b1 does NOT block Serpent from optimistically passing through b1 to reach c0 (only water blocks).
  assert.equal(
    unitCouldAttack(mk(7, [["a0", 0, R], ["a1", 1, Z], ["d0", 1, Z]], { waterMask: wB0 }), c7("a0")),
    true,
    "adjacent enemy at a1 reachable",
  );
  // Only enemy is at c0, with friendly/enemy units on a1 and b1 (land) + water on b0: optimistic BFS passes through land units to reach c0!
  assert.equal(
    unitCouldAttack(mk(7, [["a0", 0, R], ["a1", 0, Z], ["b1", 0, Z], ["c0", 1, Z]], { waterMask: wB0 }), c7("a0")),
    true,
  );

  // Flyers (K, G) are unimpeded by water walls!
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, K], ["c0", 1, Z]], { waterMask: moat }), c7("a0")), true, "skeleton crosses water moat");
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, G], ["c0", 1, Z]], { waterMask: moat }), c7("a0")), true, "ghost crosses water moat");
  assert.equal(unitCouldAttack(mk(7, [["a0", 0, K], ["d0", 1, Z]], { waterMask: moat }), c7("a0")), false, "beyond speed 1 + range 1");
});

// ── v3 wire format & selectable turnCap tests ───────────────────────────────

test("v3 wire format: v1 (133/235), v2 (165/267), v3 (167/269) decode/encode round-trips + turnCap u16 LE", () => {
  for (const n of [7, 10] as const) {
    const spec = getBoardSpec(n);
    const defaultBoard = initialBoard(spec);
    assert.equal(defaultBoard.turnCap, MAX_TURNS);
    const v3Bytes = encodeBoard(defaultBoard);
    assert.equal(v3Bytes.length, n === 7 ? STATE_BYTES_7 : STATE_BYTES_10);

    // v1 (legacy) decodes to default map & turnCap = 30, upgrades cleanly to v3.
    const v1Bytes = v3Bytes.slice(0, spec.legacyStateBytes);
    assert.equal(v1Bytes.length, n === 7 ? STATE_BYTES_7_LEGACY : STATE_BYTES_10_LEGACY);
    const fromV1 = decodeBoard(v1Bytes);
    assert.equal(fromV1.turnCap, MAX_TURNS);
    assert.equal(fromV1.graveyardMask, spec.defaultGraveyardMask);
    assert.equal(fromV1.waterMask, 0n);
    assert.deepEqual(Array.from(encodeBoard(fromV1)), Array.from(v3Bytes));

    // v2 (map suffix without turnCap) decodes to turnCap = 30 and preserves custom water/graveyards.
    const customWater = maskFromCells([n === 7 ? 24 : 50]);
    const customBoard = initialBoard(spec, { waterMask: customWater, turnCap: 40 });
    const customV3 = encodeBoard(customBoard);
    const customV2 = customV3.slice(0, spec.v2StateBytes);
    assert.equal(customV2.length, n === 7 ? STATE_BYTES_7_V2 : STATE_BYTES_10_V2);
    const fromV2 = decodeBoard(customV2);
    assert.equal(fromV2.turnCap, MAX_TURNS);
    assert.equal(fromV2.waterMask, customWater);

    // v3 preserves arbitrary u16 LE turnCap values (0, 30, 40, 50, 60, 1000, 65535).
    for (const cap of [0, 1, 30, 40, 50, 60, 300, 65535]) {
      const b = initialBoard(spec, { turnCap: cap });
      const raw = encodeBoard(b);
      assert.equal(raw.length, spec.stateBytes);
      assert.equal(raw[spec.offsets.turnCap], cap & 0xff, `low byte for cap=${cap}`);
      assert.equal(raw[spec.offsets.turnCap + 1], (cap >> 8) & 0xff, `high byte for cap=${cap}`);
      const rt = decodeBoard(raw);
      assert.equal(rt.turnCap, cap);
      assert.equal(isValidStateHex(bytesToHex(raw)), true);
    }
  }

  // initialStandardMapBoard and initialRandomMapBoard forward turnCap.
  const std0 = initialStandardMapBoard(10, "midnight_lake", { turnCap: 0 });
  assert.equal(std0.turnCap, 0);
  assert.equal(decodeBoard(encodeBoard(std0)).turnCap, 0);
  const std50 = initialStandardMapBoard(10, "river_styx", { turnCap: 50 });
  assert.equal(std50.turnCap, 50);

  const rnd0 = initialRandomMapBoard(10, { withWater: true, rng: mulberry32(123), turnCap: 0 });
  assert.equal(rnd0.turnCap, 0);
  assert.equal(decodeBoard(encodeBoard(rnd0)).turnCap, 0);
  const rnd40 = initialRandomMapBoard(7, { withWater: true, rng: mulberry32(456), turnCap: 40 });
  assert.equal(rnd40.turnCap, 40);
});

test("sameBoardIgnoringPly distinguishes turnCap while matching v1/v2 against v3 default 30", () => {
  const b30 = initialBoard(10, { turnCap: 30 });
  const b30Ply = { ...b30, ply: 99 };
  const b0 = initialBoard(10, { turnCap: 0 });
  const b40 = initialBoard(10, { turnCap: 40 });
  const b50 = initialBoard(10, { turnCap: 50 });

  const hex30 = bytesToHex(encodeBoard(b30));
  const hex30Ply = bytesToHex(encodeBoard(b30Ply));
  const hexV1 = bytesToHex(encodeBoard(b30).slice(0, STATE_BYTES_10_LEGACY));
  const hexV2 = bytesToHex(encodeBoard(b30).slice(0, STATE_BYTES_10_V2));
  const hex0 = bytesToHex(encodeBoard(b0));
  const hex40 = bytesToHex(encodeBoard(b40));
  const hex50 = bytesToHex(encodeBoard(b50));

  assert.equal(sameBoardIgnoringPly(hex30, hex30Ply), true);
  assert.equal(sameBoardIgnoringPly(hexV1, hex30Ply), true, "v1 default matches v3 turnCap=30");
  assert.equal(sameBoardIgnoringPly(hexV2, hex30Ply), true, "v2 default matches v3 turnCap=30");
  assert.equal(sameBoardIgnoringPly(hex0, bytesToHex(encodeBoard({ ...b0, ply: 77 }))), true, "turnCap=0 ignores ply");

  assert.equal(sameBoardIgnoringPly(hex30, hex0), false, "30 vs 0 must differ");
  assert.equal(sameBoardIgnoringPly(hex30, hex40), false, "30 vs 40 must differ");
  assert.equal(sameBoardIgnoringPly(hex0, hex40), false, "0 vs 40 must differ");
  assert.equal(sameBoardIgnoringPly(hex40, hex50), false, "40 vs 50 must differ");
  assert.equal(sameBoardIgnoringPly(hexV2, hex0), false, "v2 (30) vs v3 (0) must differ");
});

test("summarizeBoard.turnsLeft respects turnCap (null when 0, turnCap - turn when > 0)", () => {
  const uncapped = initialBoard(10, { turnCap: 0 });
  assert.equal(summarizeBoard(uncapped).turnsLeft, null);
  const uncappedLate = { ...uncapped, turn: 55 };
  assert.equal(summarizeBoard(uncappedLate).turnsLeft, null);

  const cap40 = initialBoard(10, { turnCap: 40 });
  assert.equal(summarizeBoard(cap40).turnsLeft, 40);
  assert.equal(summarizeBoard({ ...cap40, turn: 29 }).turnsLeft, 11);
  assert.equal(summarizeBoard({ ...cap40, turn: 40 }).turnsLeft, 0);
  assert.equal(summarizeBoard({ ...cap40, turn: 45 }).turnsLeft, 0);
});

test("applyMoveLocal: turnCap=0 never adjudicates past Turn 30 and Turn 50; turnCap=40 adjudicates at Turn 40 (not 30)", () => {
  const endPhase = new Uint8Array([4]);
  const advanceFullTurn = (b: DecodedBoard): DecodedBoard => {
    if (b.turn === 0) {
      // Turn 0 has no spawn phase: single EndPhase ends the turn.
      return must(applyMoveLocal(b, endPhase));
    }
    // Attack phase -> Spawn phase -> next turn.
    const mid = must(applyMoveLocal(b, endPhase));
    assert.equal(mid.phase, PHASE_SPAWN);
    return must(applyMoveLocal(mid, endPhase));
  };

  // No turn cap (turnCap = 0): advance all the way through Turn 55 with winner === 0!
  let b0 = initialBoard(10, { turnCap: 0 });
  for (let t = 0; t < 55; t++) {
    b0 = advanceFullTurn(b0);
    assert.equal(b0.turn, t + 1);
    assert.equal(b0.winner, 0, `turnCap=0 must not adjudicate at turn ${b0.turn}`);
  }
  assert.equal(b0.turn, 55);
  assert.equal(b0.winner, 0);
  assert.equal(summarizeBoard(b0).turnsLeft, null);

  // Capped at Turn 40: still in progress at Turn 30 and Turn 39, adjudicates cleanly at Turn 40!
  let b40 = initialBoard(10, { turnCap: 40 });
  for (let t = 0; t < 39; t++) {
    b40 = advanceFullTurn(b40);
    assert.equal(b40.turn, t + 1);
    assert.equal(b40.winner, 0, `turnCap=40 must not adjudicate early at turn ${b40.turn}`);
  }
  assert.equal(b40.turn, 39);
  assert.equal(summarizeBoard(b40).turnsLeft, 1);
  b40 = advanceFullTurn(b40);
  assert.equal(b40.turn, 40);
  assert.ok(b40.winner !== 0, "turnCap=40 must adjudicate at turn 40");
  // Blue starts with $3 handicap and both sides only collect passive base income, so Blue leads on net worth.
  assert.equal(b40.winner, 2);
  assert.equal(summarizeBoard(b40).turnsLeft, 0);
  // Once adjudicated, further moves are illegal.
  assert.equal(applyMoveLocal(b40, endPhase), null);
});

// ── starting gold / bid mode helpers ────────────────────────────────────────

test("starting gold constants, clampBid, and formatBidLabel", () => {
  assert.equal(BID_MIN, -5);
  assert.equal(BID_MAX, 10);
  assert.equal(DEFAULT_BID, START_MONEY_SECOND);
  assert.equal(DEFAULT_BID, 3);

  assert.equal(clampBid(-10), -5);
  assert.equal(clampBid(-5), -5);
  assert.equal(clampBid(0), 0);
  assert.equal(Object.is(clampBid(-0), 0), true);
  assert.equal(clampBid(3.5), 3.5);
  assert.equal(clampBid(10), 10);
  assert.equal(clampBid(25), 10);
  assert.equal(clampBid(Number.NaN), 3);
  assert.equal(clampBid(Number.POSITIVE_INFINITY), 3);
  assert.equal(clampBid(8, -2, 6), 6);
  assert.equal(clampBid(-4, -2, 6), -2);

  assert.equal(formatBidLabel(0), "$0 / $0");
  assert.equal(formatBidLabel(-0), "$0 / $0");
  assert.equal(formatBidLabel(3), "B +$3");
  assert.equal(formatBidLabel(10), "B +$10");
  assert.equal(formatBidLabel(-2), "Y +$2");
  assert.equal(formatBidLabel(-5), "Y +$5");
  assert.equal(formatBidLabel(3.5), "B +$3.5");
  assert.equal(formatBidLabel(-1.5), "Y +$1.5");
  assert.equal(formatBidLabel(3.42), "B +$3.42");
  assert.equal(formatBidLabel(-2.75), "Y +$2.75");
  assert.equal(formatBidLabel(3.4000001), "B +$3.4");
});

test("withStartingBid sets money, re-primes nwHist, preserves custom map/water/turnCap=0, and round-trips", () => {
  for (const n of [7, 10] as const) {
    const base =
      n === 10
        ? initialStandardMapBoard(10, "midnight_lake", { bid: 3, turnCap: 0 })
        : initialRandomMapBoard(7, { withWater: true, rng: mulberry32(99), bid: 3, turnCap: 0 });

    for (const bid of [-5, -1, 0, 3, 10]) {
      const next = withStartingBid(base, bid);
      const expectedMoney: [number, number] = bid >= 0 ? [0, bid] : [-bid, 0];
      assert.deepEqual(next.money, expectedMoney, `n=${n} bid=${bid} money`);
      const expectedDiff = netWorth(next, 0) - netWorth(next, 1);
      assert.equal(expectedDiff, bid === 0 ? 0 : -bid, `n=${n} bid=${bid} symmetric netWorthDiff`);
      assert.deepEqual(
        next.nwHist,
        [expectedDiff, expectedDiff, expectedDiff, expectedDiff, expectedDiff, expectedDiff],
        `n=${n} bid=${bid} primed nwHist`,
      );
      assert.equal(next.graveyardMask, base.graveyardMask);
      assert.equal(next.waterMask, base.waterMask);
      assert.equal(next.turnCap, 0);
      // Wire round-trip preserves everything identically.
      const rt = decodeBoard(encodeBoard(next));
      assert.deepEqual(rt.money, expectedMoney);
      assert.deepEqual(rt.nwHist, next.nwHist);
      assert.equal(rt.graveyardMask, base.graveyardMask);
      assert.equal(rt.waterMask, base.waterMask);
      assert.equal(rt.turnCap, 0);
    }
    // Input board must never be mutated.
    assert.deepEqual(base.money, [0, 3]);
    assert.deepEqual(base.nwHist, [-3, -3, -3, -3, -3, -3]);
  }

  // Asymmetric board: nwHist is primed from full netWorth(0) - netWorth(1), not just money diff.
  const asym = mk(7, [["a0", 0, W], ["g6", 1, Z]], { money: [0, 0], turnCap: 40 });
  // Yellow has Warg (cost 3), Blue has Zombie (cost 2) -> boardValue diff = +1.
  const bidPos = withStartingBid(asym, 4); // money [0, 4] -> netWorth diff = 3 - (2 + 4) = -3
  assert.deepEqual(bidPos.money, [0, 4]);
  assert.deepEqual(bidPos.nwHist, [-3, -3, -3, -3, -3, -3]);
  const bidNeg = withStartingBid(asym, -2); // money [2, 0] -> netWorth diff = (3 + 2) - 2 = +3
  assert.deepEqual(bidNeg.money, [2, 0]);
  assert.deepEqual(bidNeg.nwHist, [3, 3, 3, 3, 3, 3]);
  assert.equal(bidNeg.turnCap, 40);
});

test("effectiveGoldMode and eligibility across all seat combinations and bidAvail states", () => {
  const combos: Array<{
    name: string;
    ctx: { bidAvail: boolean; humanCount: number; netCount: number };
    even: boolean;
    auction: boolean;
  }> = [
    { name: "offline HvNet", ctx: { bidAvail: false, humanCount: 1, netCount: 1 }, even: false, auction: false },
    { name: "offline NetVsNet", ctx: { bidAvail: false, humanCount: 0, netCount: 2 }, even: false, auction: false },
    { name: "HvH", ctx: { bidAvail: true, humanCount: 2, netCount: 0 }, even: false, auction: false },
    { name: "HvSolver", ctx: { bidAvail: true, humanCount: 1, netCount: 0 }, even: false, auction: false },
    { name: "SolverVsSolver", ctx: { bidAvail: true, humanCount: 0, netCount: 0 }, even: false, auction: false },
    { name: "HvNet", ctx: { bidAvail: true, humanCount: 1, netCount: 1 }, even: true, auction: true },
    { name: "SolverVsNet", ctx: { bidAvail: true, humanCount: 0, netCount: 1 }, even: true, auction: false },
    { name: "NetVsNet", ctx: { bidAvail: true, humanCount: 0, netCount: 2 }, even: true, auction: true },
  ];

  for (const c of combos) {
    assert.equal(isGoldModeEligible("fixed", c.ctx), true, `${c.name}: fixed always eligible`);
    assert.equal(effectiveGoldMode("fixed", c.ctx), "fixed", `${c.name}: fixed stays fixed`);
    assert.equal(goldModeDisabledReason("fixed", c.ctx), null, `${c.name}: fixed no disabled reason`);

    assert.equal(isGoldModeEligible("even", c.ctx), c.even, `${c.name}: even eligibility`);
    assert.equal(effectiveGoldMode("even", c.ctx), c.even ? "even" : "fixed", `${c.name}: even effective`);
    assert.equal(goldModeDisabledReason("even", c.ctx) === null, c.even, `${c.name}: even reason`);

    assert.equal(isGoldModeEligible("auction", c.ctx), c.auction, `${c.name}: auction eligibility`);
    assert.equal(effectiveGoldMode("auction", c.ctx), c.auction ? "auction" : "fixed", `${c.name}: auction effective`);
    assert.equal(goldModeDisabledReason("auction", c.ctx) === null, c.auction, `${c.name}: auction reason`);
  }
});

test("openingGoldFromBidResponse and formatOpeningGold across fixed, even, HvE auction, and EvE auction", () => {
  // Fixed positive & negative
  assert.equal(formatOpeningGold({ mode: "fixed", bid: 3 }).text, "Start: B +$3");
  assert.equal(formatOpeningGold({ mode: "fixed", bid: -2 }).text, "Start: Y +$2");
  assert.equal(formatOpeningGold({ mode: "fixed", bid: 0 }).text, "Start: $0 / $0");

  // Even (auto)
  const evenResp: LatBidResponse = {
    board_n: 10,
    bid_min: -5,
    bid_max: 10,
    target: 0.5,
    raw_bid: 3.42,
    even_bid: 3,
    clamped: null,
    yellow_wp_at_even: 0.53,
    approx_horizon: true,
    ms: 14,
    curve: [],
    state: bytesToHex(encodeBoard(initialBoard(10, { bid: 3, turnCap: 0 }))),
    money: [0, 3],
    auction: null,
  };
  const evenInfo = openingGoldFromBidResponse(evenResp);
  const evenFmt = formatOpeningGold(evenInfo);
  assert.equal(evenFmt.text, "Even bid: B +$3 (net +3.42 · Y 53%)");
  assert.equal(evenFmt.approxHorizon, true);
  assert.ok(evenFmt.title.includes("~30t horizon"));

  // HvE Auction (human wins Yellow)
  const hveResp: LatBidResponse = {
    ...evenResp,
    approx_horizon: false,
    money: [0, 4],
    auction: {
      mode: "auction",
      human_bid: 4,
      engine_bid: 3.42,
      mean: 3.71,
      settled_bid: 4,
      human_side: "yellow",
      engine_side: "blue",
      tie_broken: false,
    },
  };
  const hveFmt = formatOpeningGold(openingGoldFromBidResponse(hveResp));
  assert.equal(hveFmt.text, "Auction: You B +$4 · Net B +$3.42 (avg 3.71) → B +$4 · You play Yellow");
  assert.equal(hveFmt.approxHorizon, false);

  // HvE Auction (tie-break, human plays Blue, approxHorizon)
  const hveTieFmt = formatOpeningGold(
    openingGoldFromBidResponse({
      ...hveResp,
      approx_horizon: true,
      auction: {
        mode: "auction",
        human_bid: 3.5,
        engine_bid: 3.5,
        mean: 3.5,
        settled_bid: 3,
        human_side: "blue",
        engine_side: "yellow",
        tie_broken: true,
      },
    }),
  );
  assert.equal(hveTieFmt.text, "Auction: You B +$3.5 · Net B +$3.5 (avg 3.5) → B +$3 · You play Blue · tie-break");
  assert.equal(hveTieFmt.approxHorizon, true);
  assert.ok(hveTieFmt.title.includes("~30t horizon"));

  // EvE Auction (single loaded net: engine_a_bid === engine_b_bid)
  const eveSingleFmt = formatOpeningGold(
    openingGoldFromBidResponse({
      ...evenResp,
      auction: {
        mode: "eve_auction",
        engine_a_bid: 3.42,
        engine_b_bid: 3.42,
        mean: 3.42,
        settled_bid: 3,
        yellow_engine: "b",
        blue_engine: "a",
        tie_broken: true,
      },
    }),
  );
  assert.equal(eveSingleFmt.text, "EvE Bid: Net +3.42 (single net · random side/round) → B +$3");

  // EvE Auction (two distinct nets)
  const eveDualFmt = formatOpeningGold(
    openingGoldFromBidResponse({
      ...evenResp,
      auction: {
        mode: "eve_auction",
        engine_a_bid: 4.1,
        engine_b_bid: 2.9,
        mean: 3.5,
        settled_bid: 4,
        yellow_engine: "a",
        blue_engine: "b",
        tie_broken: false,
      },
    }),
  );
  assert.equal(eveDualFmt.text, "EvE Bid: A B +$4.1 · B B +$2.9 (avg 3.5) → B +$4 · Y=A");
});

// ── corner reinforcements geometry ──────────────────────────────────────────

/** Exact point-to-segment Euclidean distance. */
function pointToSegDist(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  const t = len2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2)) : 0;
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

/** Exact segment-to-segment intersection test (handles proper + touching intersections). */
function segsIntersect(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  dx: number,
  dy: number,
): boolean {
  const cross = (px: number, py: number, qx: number, qy: number, rx: number, ry: number) =>
    (qx - px) * (ry - py) - (qy - py) * (rx - px);
  const onSeg = (px: number, py: number, qx: number, qy: number, rx: number, ry: number) =>
    Math.min(px, rx) - 1e-9 <= qx &&
    qx <= Math.max(px, rx) + 1e-9 &&
    Math.min(py, ry) - 1e-9 <= qy &&
    qy <= Math.max(py, ry) + 1e-9;
  const d1 = cross(cx, cy, dx, dy, ax, ay);
  const d2 = cross(cx, cy, dx, dy, bx, by);
  const d3 = cross(ax, ay, bx, by, cx, cy);
  const d4 = cross(ax, ay, bx, by, dx, dy);
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
  if (Math.abs(d1) < 1e-9 && onSeg(cx, cy, ax, ay, dx, dy)) return true;
  if (Math.abs(d2) < 1e-9 && onSeg(cx, cy, bx, by, dx, dy)) return true;
  if (Math.abs(d3) < 1e-9 && onSeg(ax, ay, cx, cy, bx, by)) return true;
  if (Math.abs(d4) < 1e-9 && onSeg(ax, ay, dx, dy, bx, by)) return true;
  return false;
}

/** Exact Euclidean distance between two convex polygons (0 if overlapping/touching). */
function polyToPolyDist(a: readonly [number, number][], b: readonly [number, number][]): number {
  const pointInConvex = (pt: readonly [number, number], poly: readonly [number, number][]) => {
    let pos = 0;
    let neg = 0;
    for (let i = 0; i < poly.length; i++) {
      const [x1, y1] = poly[i];
      const [x2, y2] = poly[(i + 1) % poly.length];
      const c = (x2 - x1) * (pt[1] - y1) - (y2 - y1) * (pt[0] - x1);
      if (c > 1e-9) pos++;
      else if (c < -1e-9) neg++;
      if (pos > 0 && neg > 0) return false;
    }
    return true;
  };
  for (const pt of a) if (pointInConvex(pt, b)) return 0;
  for (const pt of b) if (pointInConvex(pt, a)) return 0;
  let best = Infinity;
  for (let i = 0; i < a.length; i++) {
    const [ax, ay] = a[i];
    const [bx, by] = a[(i + 1) % a.length];
    for (let j = 0; j < b.length; j++) {
      const [cx, cy] = b[j];
      const [dx, dy] = b[(j + 1) % b.length];
      if (segsIntersect(ax, ay, bx, by, cx, cy, dx, dy)) return 0;
      best = Math.min(
        best,
        pointToSegDist(ax, ay, cx, cy, dx, dy),
        pointToSegDist(bx, by, cx, cy, dx, dy),
        pointToSegDist(cx, cy, ax, ay, bx, by),
        pointToSegDist(dx, dy, ax, ay, bx, by),
      );
    }
  }
  return best;
}

test("corner reinforcements layout: zero hex overlap, viewBox bounds, and side mapping for 7x7 & 10x10", () => {
  const fullCounts: readonly [readonly number[], readonly number[]] = [
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1],
  ];

  for (const n of [7, 10] as const) {
    const spec = getBoardSpec(n);
    const baseHexPts: [number, number][] = spec.hexPoints.split(" ").map((pair) => {
      const [x, y] = pair.split(",").map(Number);
      return [x, y];
    });
    assert.equal(baseHexPts.length, 6);

    for (const flipped of [false, true]) {
      const layout = computeCornerReinforcementsLayout(spec, flipped, fullCounts);
      const { metrics, corners } = layout;
      const [tl, br] = corners;

      // Side assignment: TL = Blue (normal) / Yellow (flipped); BR = Yellow (normal) / Blue (flipped).
      assert.equal(tl.corner, "tl");
      assert.equal(br.corner, "br");
      assert.equal(tl.side, flipped ? 0 : 1);
      assert.equal(br.side, flipped ? 1 : 0);

      // 3 + 2 triangle packing across all 5 buyable unit types.
      for (const group of corners) {
        assert.equal(group.chips.length, 5);
        assert.equal(group.chips.filter((c) => c.row === 0).length, 3);
        assert.equal(group.chips.filter((c) => c.row === 1).length, 2);
      }

      // Build all n^2 hex polygons in rendered SVG coordinates.
      const hexPolys: [number, number][][] = [];
      for (let i = 0; i < spec.cells; i++) {
        const hx = flipped ? spec.svgW - spec.px(i) : spec.px(i);
        const hy = flipped ? spec.svgH - spec.py(i) : spec.py(i);
        hexPolys.push(baseHexPts.map(([dx, dy]) => [hx + dx, hy + dy]));
      }

      // Verify every chip stays strictly inside viewBox (with pad margin), never overlaps another chip,
      // and maintains positive geometric clearance against every hex polygon.
      const allChips = [...tl.chips, ...br.chips];
      let worstClearance = Infinity;
      for (let a = 0; a < allChips.length; a++) {
        const c = allChips[a];
        assert.ok(c.x >= metrics.pad - 1e-6, `n=${n} flipped=${flipped} chip left >= pad`);
        assert.ok(c.x + c.width <= spec.svgW - metrics.pad + 1e-6, `n=${n} flipped=${flipped} chip right <= svgW - pad`);
        assert.ok(c.y >= metrics.pad - 1e-6, `n=${n} flipped=${flipped} chip top >= pad`);
        assert.ok(c.y + c.height <= spec.svgH - metrics.pad + 1e-6, `n=${n} flipped=${flipped} chip bottom <= svgH - pad`);

        for (let b = a + 1; b < allChips.length; b++) {
          const o = allChips[b];
          const separated =
            c.x + c.width <= o.x + 1e-6 ||
            o.x + o.width <= c.x + 1e-6 ||
            c.y + c.height <= o.y + 1e-6 ||
            o.y + o.height <= c.y + 1e-6;
          assert.ok(separated, `n=${n} chips ${a} and ${b} must not overlap`);
        }

        const rectPoly: [number, number][] = [
          [c.x, c.y],
          [c.x + c.width, c.y],
          [c.x + c.width, c.y + c.height],
          [c.x, c.y + c.height],
        ];
        for (const hexPoly of hexPolys) {
          const dist = polyToPolyDist(rectPoly, hexPoly);
          if (dist < worstClearance) worstClearance = dist;
        }
      }

      const expectedMinClearance = n === 7 ? 11.0 : 18.0;
      assert.ok(
        worstClearance >= expectedMinClearance,
        `n=${n} flipped=${flipped}: expected clearance >= ${expectedMinClearance}, got ${worstClearance.toFixed(2)}`,
      );

      // Verify headers also stay inside viewBox and clear of every hex polygon (conservative 120 / 160 SVG unit header span).
      const hdrSpan = n === 7 ? 120 : 165;
      for (const group of corners) {
        const { header } = group;
        const hx0 = header.anchor === "start" ? header.x : header.x - hdrSpan;
        const hx1 = header.anchor === "start" ? header.x + hdrSpan : header.x;
        assert.ok(header.y >= metrics.pad - 1e-6 && header.y + header.height <= spec.svgH - metrics.pad + 1e-6);
        const hdrPoly: [number, number][] = [
          [hx0, header.y],
          [hx1, header.y],
          [hx1, header.y + header.height],
          [hx0, header.y + header.height],
        ];
        for (const hexPoly of hexPolys) {
          const dist = polyToPolyDist(hdrPoly, hexPoly);
          assert.ok(dist > 10, `n=${n} ${group.corner} header must clear hexes (got ${dist.toFixed(2)})`);
        }
      }
    }

    // Verify partial counts (0..4 items) keep BR right-aligned and skip zero-count units.
    const partial = computeCornerReinforcementsLayout(spec, false, [
      [0, 2, 0, 1, 0], // Yellow (BR): Skeleton ×2, Warg ×1
      [0, 0, 0, 0, 0], // Blue (TL): empty
    ]);
    assert.equal(partial.corners[0].chips.length, 0);
    assert.equal(partial.corners[1].chips.length, 2);
    assert.deepEqual(
      partial.corners[1].chips.map((c) => [c.unit, c.count]),
      [
        [K, 2],
        [W, 1],
      ],
    );
    const lastBr = partial.corners[1].chips[1];
    assert.ok(
      Math.abs(lastBr.x + lastBr.width - (spec.svgW - partial.metrics.pad)) < 1e-6,
      `n=${n} BR partial row flush right`,
    );
  }
});

// ── seamless successive-selection cyclic moves ───────────────────────────────

test("advanceCycleChain & cycleClosers: 2-cycle, 3-cycle, asymmetric speed, and suffix cycles", () => {
  assert.equal(MAX_CYCLE_LEN, 16);
  assert.equal(MAX_CYCLE_LEN, MAX_CYCLE);

  // Triangle of adjacent Zombies: d3, d4, e3 (pairwise adjacent on hex grid) plus X at c3 (adjacent to d3 only among them).
  // Neighbors of d3(3,3) on 7x7: c3(2,3), c4(2,4), d4(3,4), e3(4,3), e2(4,2), d2(3,2).
  // Neighbors of d4(3,4): c4, c5, d5, e4, e3, d3.
  // Neighbors of e3(4,3): d3, d4, e4, f3, f2, e2.
  const d = mk(7, [
    ["c3", 0, Z], // X: adjacent to d3, NOT to d4 or e3
    ["d3", 0, Z], // A
    ["d4", 0, Z], // B
    ["e3", 0, Z], // C
    ["a0", 0, Z], // U: far away, unreachable from A/B/C
  ]);
  const X = c7("c3");
  const A = c7("d3");
  const B = c7("d4");
  const C = c7("e3");
  const U = c7("a0");

  // Empty & 1-unit chain have zero closers.
  assert.equal(cycleClosers(d, []).size, 0);
  const s1 = advanceCycleChain(d, [], A);
  assert.deepEqual(s1, { kind: "select", selected: A, chain: [A] });
  assert.equal(cycleClosers(d, [A]).size, 0);

  // 2-cycle: A -> B -> A executes [A, B].
  const s2 = advanceCycleChain(d, [A], B);
  assert.deepEqual(s2, { kind: "select", selected: B, chain: [A, B] });
  assert.deepEqual([...cycleClosers(d, [A, B]).entries()], [[A, [A, B]]]);
  assert.deepEqual(advanceCycleChain(d, [A, B], A), { kind: "execute", cycle: [A, B] });

  // 3-cycle: A -> B -> C -> A executes [A, B, C] (and both A and B are valid closers from C!).
  const s3 = advanceCycleChain(d, [A, B], C);
  assert.deepEqual(s3, { kind: "select", selected: C, chain: [A, B, C] });
  assert.deepEqual(
    [...cycleClosers(d, [A, B, C]).entries()],
    [
      [A, [A, B, C]],
      [B, [B, C]],
    ],
  );
  assert.deepEqual(advanceCycleChain(d, [A, B, C], A), { kind: "execute", cycle: [A, B, C] });
  assert.deepEqual(advanceCycleChain(d, [A, B, C], B), { kind: "execute", cycle: [B, C] });

  // Abandoned-prefix suffix cycle: X -> A -> B -> A executes [A, B], NOT [X, A, B].
  assert.deepEqual(advanceCycleChain(d, [], X), { kind: "select", selected: X, chain: [X] });
  assert.deepEqual(advanceCycleChain(d, [X], A), { kind: "select", selected: A, chain: [X, A] });
  assert.deepEqual(advanceCycleChain(d, [X, A], B), { kind: "select", selected: B, chain: [X, A, B] });
  assert.deepEqual(
    [...cycleClosers(d, [X, A, B]).entries()],
    [[A, [A, B]]],
    "X is not reachable from B, so only A is a closer with suffix cycle [A, B]",
  );
  assert.deepEqual(advanceCycleChain(d, [X, A, B], A), { kind: "execute", cycle: [A, B] });
  // Clicking unreachable X from [X, A, B] resets cleanly to fresh [X].
  assert.deepEqual(advanceCycleChain(d, [X, A, B], X), { kind: "select", selected: X, chain: [X] });

  // Non-reachable hop resets chain to [U].
  assert.deepEqual(advanceCycleChain(d, [A, B], U), { kind: "select", selected: U, chain: [U] });

  // Re-clicking currently selected unit clears (both 1-unit and multi-unit chains).
  assert.deepEqual(advanceCycleChain(d, [A], A), { kind: "clear" });
  assert.deepEqual(advanceCycleChain(d, [A, B], B), { kind: "clear" });

  // Asymmetric speed 3-cycle: Warg(speed 3) at a0 -> Zombie(speed 1) at c0 (dist 2, cannot return directly) -> Zombie at b0 (dist 1) -> a0 (dist 1).
  const asym = mk(7, [
    ["a0", 0, W],
    ["c0", 0, Z],
    ["b0", 0, Z],
  ]);
  const a0 = c7("a0");
  const c0 = c7("c0");
  const b0 = c7("b0");
  assert.deepEqual(advanceCycleChain(asym, [a0], c0), { kind: "select", selected: c0, chain: [a0, c0] });
  assert.equal(cycleClosers(asym, [a0, c0]).size, 0, "Zombie at c0 cannot reach Warg at a0 directly");
  assert.deepEqual(advanceCycleChain(asym, [a0, c0], a0), { kind: "select", selected: a0, chain: [a0] }, "cannot close illegal 2-cycle; resets to a0");
  assert.deepEqual(advanceCycleChain(asym, [a0, c0], b0), { kind: "select", selected: b0, chain: [a0, c0, b0] });
  assert.deepEqual([...cycleClosers(asym, [a0, c0, b0]).entries()], [
    [a0, [a0, c0, b0]],
    [c0, [c0, b0]],
  ]);
  assert.deepEqual(advanceCycleChain(asym, [a0, c0, b0], a0), { kind: "execute", cycle: [a0, c0, b0] });
});

test("advanceCycleChain & cycleClosers: spent units, speed 0, non-attack phase, and MAX_CYCLE_LEN boundary", () => {
  const d = mk(7, [
    ["d3", 0, W], // fresh movable
    ["d4", 0, R, MOVED], // moved serpent: can still attack, cannot move
    ["e3", 0, Z, MOVED], // moved lumbering zombie: cannot move or attack, can still exile
    ["c3", 0, K, ATTACKED], // attacked: cannot move or attack, can still exile
    ["c4", 0, Z, EXHAUSTED], // exhausted: cannot move or attack, can still exile
    ["a1", 0, NEC, MOVED | ATTACKED], // spent necromancer: cannot move, attack, or exile
    ["e2", 1, Z], // enemy
  ]);
  const fresh = c7("d3");
  const movedSerp = c7("d4");
  const movedZom = c7("e3");
  const attackedSkel = c7("c3");
  const exhaustedZom = c7("c4");
  const spentNecro = c7("a1");
  const enemy = c7("e2");
  const empty = c7("a0");

  // Spent friendly units cannot extend a chain; exilable minions select with empty chain (CRITICAL-8).
  assert.deepEqual(advanceCycleChain(d, [fresh], movedSerp), { kind: "select", selected: movedSerp, chain: [] });
  assert.deepEqual(advanceCycleChain(d, [fresh], movedZom), { kind: "select", selected: movedZom, chain: [] });
  assert.deepEqual(advanceCycleChain(d, [fresh], attackedSkel), { kind: "select", selected: attackedSkel, chain: [] });
  assert.deepEqual(advanceCycleChain(d, [fresh], exhaustedZom), { kind: "select", selected: exhaustedZom, chain: [] });
  assert.deepEqual(advanceCycleChain(d, [fresh], spentNecro), { kind: "clear" });
  assert.deepEqual(advanceCycleChain(d, [fresh], enemy), { kind: "clear" });
  assert.deepEqual(advanceCycleChain(d, [fresh], empty), { kind: "clear" });
  assert.deepEqual(advanceCycleChain(d, [fresh], -1), { kind: "clear" });
  assert.deepEqual(advanceCycleChain(d, [fresh], 99), { kind: "clear" });

  // Speed-0 unit selects with empty chain if it can still attack.
  const zDef = UNITS[Z];
  const origSpeed = zDef.speed;
  zDef.speed = 0;
  try {
    const zBoard = mk(7, [["d3", 0, Z]]);
    assert.deepEqual(advanceCycleChain(zBoard, [], c7("d3")), { kind: "select", selected: c7("d3"), chain: [] });
  } finally {
    zDef.speed = origSpeed;
  }

  // Spawn phase clears everything and reports zero closers.
  const spawnPhase = mk(7, [["d3", 0, Z], ["d4", 0, Z]], { phase: PHASE_SPAWN });
  assert.deepEqual(advanceCycleChain(spawnPhase, [c7("d3")], c7("d4")), { kind: "clear" });
  assert.equal(cycleClosers(spawnPhase, [c7("d3"), c7("d4")]).size, 0);

  // MAX_CYCLE_LEN (16) boundary test on a 10x10 board:
  // Place 17 Wargs (speed 3) in a tight 5x4 cluster around the center so every unit reaches its neighbors & ring wraps cleanly.
  const s10 = getBoardSpec(10);
  const ring17Coords: [number, number][] = [
    // 16-cell perimeter + 17th extra cell
    [2, 2], [3, 2], [4, 2], [5, 2], [6, 2],
    [6, 3], [6, 4], [6, 5],
    [5, 5], [4, 5], [3, 5], [2, 5],
    [2, 4], [2, 3], [3, 3], [3, 4],
    [4, 3],
  ];
  const bigPieces: [string, number, number][] = ring17Coords.map(([x, y]) => [s10.cellName(s10.cellIdx(x, y)), 0, W]);
  const big = mk(10, bigPieces);
  const cells17 = ring17Coords.map(([x, y]) => s10.cellIdx(x, y));

  // Build chain up to MAX_CYCLE_LEN (16) via successive clicks.
  let chain: number[] = [];
  for (let k = 0; k < MAX_CYCLE_LEN; k++) {
    const step = advanceCycleChain(big, chain, cells17[k]);
    assert.equal(step.kind, "select");
    if (step.kind !== "select") throw new Error("expected select");
    chain = step.chain;
  }
  assert.equal(chain.length, MAX_CYCLE_LEN);
  assert.equal(chain[0], cells17[0]);
  // Verify the 16th unit (3,4) reaches the 1st unit (2,2) within Warg speed 3 (hexDist((3,4),(2,2)) = max(1,2,3) = 3).
  assert.ok(cycleClosers(big, chain).has(cells17[0]), "16-cycle closer is legal at MAX_CYCLE_LEN");
  assert.deepEqual(advanceCycleChain(big, chain, cells17[0]), { kind: "execute", cycle: cells17.slice(0, MAX_CYCLE_LEN) });

  // Clicking a 17th distinct unit keeps chain bounded to the last MAX_CYCLE_LEN (16) cells, dropping cells17[0].
  const step17 = advanceCycleChain(big, chain, cells17[16]);
  assert.equal(step17.kind, "select");
  if (step17.kind !== "select") throw new Error("expected select");
  assert.equal(step17.chain.length, MAX_CYCLE_LEN);
  assert.deepEqual(step17.chain, cells17.slice(1, 17));

  // Even if a synthetic 17-element chain is passed directly, a 17-cycle is never offered or executed.
  const closers17 = cycleClosers(big, cells17);
  assert.equal(closers17.has(cells17[0]), false, "cycle > MAX_CYCLE_LEN is never a valid closer");
  const over = advanceCycleChain(big, cells17, cells17[0]);
  assert.equal(over.kind, "select", "clicking 17-cycle start does not execute illegal cycle > MAX_CYCLE_LEN");
  if (over.kind === "select") assert.deepEqual(over.chain, [cells17[0]]);
});

// ── multi-point play, v4 wire format, board resets & Resign ──────────────────

test("v4 wire format: v1/v2/v3/v4 decode/encode round-trips, validation, and sameBoardIgnoringPly", () => {
  for (const n of [7, 10] as BoardSize[]) {
    const spec = getBoardSpec(n);
    const o = spec.offsets;
    const init = initialBoard(spec, { pointsToWin: 3, turnCap: 0 });
    assert.deepEqual(init.scores, [0, 0]);
    assert.equal(init.pointsToWin, 3);
    assert.equal(init.spawnLocked, true);
    assert.equal(init.postResetSameTurn, false);
    assert.equal(isMatchStart(init), true);

    const v4Bytes = encodeBoard(init);
    assert.equal(v4Bytes.length, n === 7 ? STATE_BYTES_7 : STATE_BYTES_10);
    assert.equal(v4Bytes[o.scores], 0);
    assert.equal(v4Bytes[o.scores + 1], 0);
    assert.equal(v4Bytes[o.pointsToWin], 3);
    assert.equal(v4Bytes[o.flags], FLAG_SPAWN_LOCKED);

    // Round-trip non-default v4 suffix fields.
    const rich = decodeBoard(
      encodeBoard({
        ...init,
        turn: 7,
        scores: [2, 1],
        pointsToWin: 3,
        spawnLocked: true,
        postResetSameTurn: true,
      }),
    );
    assert.deepEqual(rich.scores, [2, 1]);
    assert.equal(rich.pointsToWin, 3);
    assert.equal(rich.spawnLocked, true);
    assert.equal(rich.postResetSameTurn, true);
    assert.equal(isMatchStart(rich), false);
    const richRaw = encodeBoard(rich);
    assert.equal(richRaw[o.scores], 2);
    assert.equal(richRaw[o.scores + 1], 1);
    assert.equal(richRaw[o.pointsToWin], 3);
    assert.equal(richRaw[o.flags], FLAG_SPAWN_LOCKED | FLAG_POST_RESET_SAME_TURN);

    // v1, v2, v3 decode cleanly to default multi-point fields (spawnLocked = turn === 0).
    const t0Default = initialBoard(spec, { turnCap: MAX_TURNS, pointsToWin: 1 });
    const t0Bytes = encodeBoard(t0Default);
    for (const [label, len] of [
      ["v1", o.legacyTotal],
      ["v2", o.v2Total],
      ["v3", o.v3Total],
    ] as const) {
      const dec = decodeBoard(t0Bytes.slice(0, len));
      assert.deepEqual(dec.scores, [0, 0], `${label} scores`);
      assert.equal(dec.pointsToWin, 1, `${label} pointsToWin`);
      assert.equal(dec.spawnLocked, true, `${label} turn 0 spawnLocked`);
      assert.equal(dec.postResetSameTurn, false, `${label} postResetSameTurn`);
      assert.equal(encodeBoard(dec).length, o.total, `${label} upgrades to v4`);
      assert.equal(
        sameBoardIgnoringPly(bytesToHex(t0Bytes.slice(0, len)), bytesToHex(t0Bytes)),
        true,
        `${label} matches equivalent v4 ignoring ply`,
      );
    }

    // v3 at turn > 0 decodes spawnLocked === false.
    const t5Bytes = encodeBoard({ ...t0Default, turn: 5, spawnLocked: false });
    const fromV3Turn5 = decodeBoard(t5Bytes.slice(0, o.v3Total));
    assert.equal(fromV3Turn5.spawnLocked, false);
    assert.equal(fromV3Turn5.postResetSameTurn, false);

    // Reject invalid v4 suffix bytes.
    const badPtw = v4Bytes.slice();
    badPtw[o.pointsToWin] = 0;
    assert.throws(() => decodeBoard(badPtw), /points_to_win/);

    const badScore0 = v4Bytes.slice();
    badScore0[o.scores] = 4;
    assert.throws(() => decodeBoard(badScore0), /invalid scores/);

    const badScore1 = v4Bytes.slice();
    badScore1[o.scores + 1] = 4;
    assert.throws(() => decodeBoard(badScore1), /invalid scores/);

    const badFlags = v4Bytes.slice();
    badFlags[o.flags] = 0x04;
    assert.throws(() => decodeBoard(badFlags), /flags/);

    const badFlagsHigh = v4Bytes.slice();
    badFlagsHigh[o.flags] = 0x80;
    assert.throws(() => decodeBoard(badFlagsHigh), /flags/);

    // sameBoardIgnoringPly distinguishes scores, pointsToWin, spawnLocked, postResetSameTurn.
    const baseHex = bytesToHex(encodeBoard(rich));
    assert.equal(sameBoardIgnoringPly(baseHex, bytesToHex(encodeBoard({ ...rich, ply: 999 }))), true);
    assert.equal(sameBoardIgnoringPly(baseHex, bytesToHex(encodeBoard({ ...rich, scores: [1, 1] }))), false);
    assert.equal(sameBoardIgnoringPly(baseHex, bytesToHex(encodeBoard({ ...rich, pointsToWin: 2, scores: [2, 1] }))), false);
    assert.equal(sameBoardIgnoringPly(baseHex, bytesToHex(encodeBoard({ ...rich, spawnLocked: false }))), false);
    assert.equal(sameBoardIgnoringPly(baseHex, bytesToHex(encodeBoard({ ...rich, postResetSameTurn: false }))), false);
  }

  // initialStandardMapBoard and initialRandomMapBoard forward pointsToWin.
  const stdMp = initialStandardMapBoard(10, "midnight_lake", { turnCap: 0, pointsToWin: 2 });
  assert.equal(stdMp.pointsToWin, 2);
  assert.equal(stdMp.turnCap, 0);
  const rndMp = initialRandomMapBoard(10, { withWater: true, rng: mulberry32(77), turnCap: 0, pointsToWin: 3 });
  assert.equal(rndMp.pointsToWin, 3);
  assert.equal(rndMp.turnCap, 0);
});

test("Resign move ([6]): encode/decode, income + reset + match-end semantics, and Phase-B block", () => {
  const resign = encodeResignMove();
  assert.deepEqual(Array.from(resign), [MOVE_RESIGN_TAG]);
  assert.equal(bytesToHex(resign), "06");
  assert.equal(moveLabel(resign), "resign");

  // 7x7 multi-point (to 2): Yellow holds 2 graveyards on turn 4 with $5 gold and custom water.
  const spec7 = getBoardSpec(7);
  const gy0 = spec7.cellName(spec7.defaultGraveyardCells[0]);
  const gy1 = spec7.cellName(spec7.defaultGraveyardCells[1]);
  const waterMask = maskFromCells([spec7.cellIdx(3, 3)]);
  const bAttack = mk(
    7,
    [
      ["b1", 0, NEC],
      ["f5", 1, NEC],
      [gy0, 0, Z],
      [gy1, 0, K],
      ["d2", 1, G],
    ],
    {
      money: [5, 8],
      reinforcements: [
        [2, 1, 0, 0, 1],
        [0, 0, 2, 1, 0],
      ],
      side: 0,
      phase: PHASE_ATTACK,
      turn: 4,
      ply: 20,
      turnCap: 0,
      scores: [0, 0],
      pointsToWin: 2,
      spawnLocked: false,
      postResetSameTurn: false,
      waterMask,
    },
  );
  assert.equal(canResignBoard(bAttack), true);

  // Resigning in PHASE_ATTACK collects BASE_INCOME + 2 GY = +5 gold, awards Blue 1 pt, resets with opener = Blue.
  const afterResign = applyMoveLocal(bAttack, resign);
  assert.ok(afterResign);
  if (!afterResign) throw new Error("expected afterResign");
  assert.equal(afterResign.winner, 0);
  assert.deepEqual(afterResign.scores, [0, 1]);
  assert.equal(afterResign.pointsToWin, 2);
  assert.equal(afterResign.money[0], 5 + BASE_INCOME + 2, "resigner collects base + graveyard income");
  assert.equal(afterResign.money[1], 8, "opponent gold preserved");
  assert.equal(afterResign.side, 1, "opener is opponent (Blue)");
  assert.equal(afterResign.phase, PHASE_ATTACK);
  assert.equal(afterResign.turn, 5);
  assert.equal(afterResign.ply, 21);
  assert.equal(afterResign.spawnLocked, true, "opener after reset is spawn-locked");
  assert.equal(afterResign.postResetSameTurn, false);
  assert.equal(afterResign.waterMask, waterMask, "map water preserved across reset");
  assert.equal(afterResign.graveyardMask, spec7.defaultGraveyardMask, "map graveyards preserved");
  assert.deepEqual(afterResign.reinforcements, [[...START_REINFORCEMENTS], [...START_REINFORCEMENTS]]);
  // Board wiped back to Necromancers + starting Zombies.
  assert.equal(afterResign.cells[spec7.necroStart[0]], encodeCell(0, NEC));
  assert.equal(afterResign.cells[spec7.necroStart[1]], encodeCell(1, NEC));
  assert.equal(afterResign.cells[spec7.cellIdx(3, 2)], 0, "old Gargoyle wiped");

  // Resigning is ALSO legal in PHASE_SPAWN, and on match point preserves the final board!
  const bSpawnMatchPt = mk(
    7,
    [
      ["a0", 0, NEC],
      ["g6", 1, NEC],
      [gy0, 0, G],
    ],
    {
      money: [4, 6],
      side: 0,
      phase: PHASE_SPAWN,
      turn: 9,
      ply: 40,
      scores: [0, 1],
      pointsToWin: 2,
      spawnLocked: false,
      postResetSameTurn: false,
    },
  );
  const matchEnd = applyMoveLocal(bSpawnMatchPt, resign);
  assert.ok(matchEnd);
  if (!matchEnd) throw new Error("expected matchEnd");
  assert.equal(matchEnd.winner, 2, "Blue wins match on match-point resign");
  assert.deepEqual(matchEnd.scores, [0, 2]);
  assert.equal(matchEnd.money[0], 4 + BASE_INCOME + 1);
  assert.equal(matchEnd.turn, 10);
  assert.equal(matchEnd.ply, 41);
  // Final board is PRESERVED (not wiped to NECRO_START)!
  assert.equal(matchEnd.cells[c7("a0")], encodeCell(0, NEC));
  assert.equal(matchEnd.cells[c7("g6")], encodeCell(1, NEC));
  assert.equal(matchEnd.cells[c7(gy0)], encodeCell(0, G));

  // Illegal resigns: wrong length, already terminal, or during postResetSameTurn.
  assert.equal(applyMoveLocal(bAttack, new Uint8Array([MOVE_RESIGN_TAG, 0])), null);
  assert.equal(applyMoveLocal(matchEnd, resign), null);
  const inPhaseB = resetBoardLocal(bAttack, 0, true);
  assert.equal(canResignBoard(inPhaseB), false);
  assert.equal(applyMoveLocal(inPhaseB, resign), null, "Resign blocked during Phase B (postResetSameTurn)");
});

test("mid-turn Necro-kill reset: Phase A -> Phase B (spawnLocked, postResetSameTurn, turn unchanged) vs match-point kill", () => {
  const spec7 = getBoardSpec(7);
  // Yellow Gargoyle at e5 attacks Blue Necromancer at f5 (damage 1 vs 1 remaining HP).
  const preKill = mk(
    7,
    [
      ["b1", 0, NEC],
      ["e5", 0, G],
      ["f5", 1, NEC, 6 << 3], // 7 HP - 6 damage = 1 HP left
    ],
    {
      money: [7, 9],
      reinforcements: [
        [3, 0, 1, 0, 0],
        [0, 2, 0, 0, 0],
      ],
      side: 0,
      phase: PHASE_ATTACK,
      turn: 6,
      ply: 30,
      turnCap: 0,
      scores: [0, 0],
      pointsToWin: 2,
      spawnLocked: false,
      postResetSameTurn: false,
    },
  );

  const phaseB = applyMoveLocal(preKill, new Uint8Array([1, c7("e5"), c7("f5")]));
  assert.ok(phaseB);
  if (!phaseB) throw new Error("expected phaseB");
  assert.equal(phaseB.winner, 0, "match continues on 1-0 (to 2)");
  assert.deepEqual(phaseB.scores, [1, 0]);
  assert.equal(phaseB.side, 0, "same side continues in Phase B");
  assert.equal(phaseB.phase, PHASE_ATTACK);
  assert.equal(phaseB.turn, 6, "turn does NOT increment on mid-turn reset");
  assert.equal(phaseB.ply, 31, "ply increments normally");
  assert.equal(phaseB.spawnLocked, true, "Phase B opener is spawn-locked");
  assert.equal(phaseB.postResetSameTurn, true, "Phase B sets postResetSameTurn");
  assert.deepEqual(phaseB.money, [7, 9], "gold carries over across reset");
  assert.deepEqual(phaseB.reinforcements, [[...START_REINFORCEMENTS], [...START_REINFORCEMENTS]]);
  assert.equal(phaseB.cells[spec7.necroStart[0]], encodeCell(0, NEC));
  assert.equal(phaseB.cells[spec7.necroStart[1]], encodeCell(1, NEC));

  // Resign is blocked in Phase B; Buy is allowed; EndPhase skips PHASE_SPAWN and ends the turn directly!
  assert.equal(applyMoveLocal(phaseB, encodeResignMove()), null, "Resign blocked in Phase B");
  const bought = applyMoveLocal(phaseB, new Uint8Array([2, Z]));
  assert.ok(bought);
  if (!bought) throw new Error("expected bought");
  assert.equal(bought.money[0], 5);
  assert.equal(bought.reinforcements[0][0], 2);
  const afterPhaseB = applyMoveLocal(bought, new Uint8Array([4]));
  assert.ok(afterPhaseB);
  if (!afterPhaseB) throw new Error("expected afterPhaseB");
  assert.equal(afterPhaseB.side, 1, "turn passes to Blue");
  assert.equal(afterPhaseB.phase, PHASE_ATTACK);
  assert.equal(afterPhaseB.turn, 7, "turn increments on EndPhase ending Phase B");
  assert.equal(afterPhaseB.spawnLocked, false, "spawnLocked clears for Blue");
  assert.equal(afterPhaseB.postResetSameTurn, false, "postResetSameTurn clears");
  assert.equal(afterPhaseB.money[0], 5 + BASE_INCOME, "fresh-board income collected at end of Phase B");

  // Match-point Necro kill (scores [1, 0], to 2): sets winner = 1 and PRESERVES final board!
  const matchPtKill = applyMoveLocal({ ...preKill, scores: [1, 0] }, new Uint8Array([1, c7("e5"), c7("f5")]));
  assert.ok(matchPtKill);
  if (!matchPtKill) throw new Error("expected matchPtKill");
  assert.equal(matchPtKill.winner, 1);
  assert.deepEqual(matchPtKill.scores, [2, 0]);
  assert.equal(matchPtKill.cells[c7("f5")], 0, "killed Necromancer removed");
  assert.equal(matchPtKill.cells[c7("e5")], encodeCell(0, G), "final board preserved (killer Gargoyle still at e5)");
  assert.equal(matchPtKill.postResetSameTurn, false);
});

test("graveyard win reset: awards point to opponent, resets with opener = opponent (NO double-flip!), and preserves board on match point", () => {
  const spec10 = getBoardSpec(10);
  // Blue (side 1) holds 8 graveyards while Yellow (side 0) ends turn (holding 1 graveyard).
  const pieces: [string, number, number][] = [
    ["a0", 0, NEC],
    ["j9", 1, NEC],
    [spec10.cellName(spec10.defaultGraveyardCells[9]), 0, Z],
  ];
  for (let i = 0; i < 8; i++) {
    pieces.push([spec10.cellName(spec10.defaultGraveyardCells[i]), 1, Z]);
  }
  const b = mk(10, pieces, {
    money: [2, 11],
    side: 0,
    phase: PHASE_SPAWN,
    turn: 10,
    ply: 50,
    turnCap: 0,
    scores: [0, 0],
    pointsToWin: 2,
    spawnLocked: false,
  });

  const next = applyMoveLocal(b, new Uint8Array([4]));
  assert.ok(next);
  if (!next) throw new Error("expected next");
  assert.equal(next.winner, 0);
  assert.deepEqual(next.scores, [0, 1]);
  assert.equal(next.money[0], 2 + BASE_INCOME + 1, "ending side collects income before GY reset");
  assert.equal(next.money[1], 11);
  assert.equal(next.side, 1, "opener MUST be Blue (NO double-flip back to Yellow!)");
  assert.equal(next.phase, PHASE_ATTACK);
  assert.equal(next.turn, 11);
  assert.equal(next.spawnLocked, true, "Blue opens fresh board spawn-locked");
  assert.equal(next.postResetSameTurn, false);
  assert.equal(next.cells[spec10.necroStart[0]], encodeCell(0, NEC));
  assert.equal(next.cells[spec10.necroStart[1]], encodeCell(1, NEC));
  assert.equal(next.cells[spec10.cellIdx(0, 0)], 0, "old board wiped");

  // Match-point 8-GY win (scores [0, 1], to 2): sets winner = 2 and preserves final board!
  const matchEnd = applyMoveLocal({ ...b, scores: [0, 1] }, new Uint8Array([4]));
  assert.ok(matchEnd);
  if (!matchEnd) throw new Error("expected matchEnd");
  assert.equal(matchEnd.winner, 2);
  assert.deepEqual(matchEnd.scores, [0, 2]);
  assert.equal(matchEnd.side, 1);
  assert.equal(matchEnd.cells[spec10.cellIdx(0, 0)], encodeCell(0, NEC), "final board preserved on match-point GY win");
});

test("adjudicateLocal: compares scores first, falls back to nwHist tiebreak only on equal scores", () => {
  const b = mk(7, [["b1", 0, NEC], ["f5", 1, NEC]], {
    money: [0, 50],
    nwHist: [-50, -50, -50, -50, -50, -50],
    scores: [1, 0],
    pointsToWin: 2,
    side: 1,
    phase: PHASE_SPAWN,
    turn: 29,
    turnCap: 30,
    spawnLocked: false,
  });
  // Yellow leads 1–0 in points despite trailing by $50 in net worth -> Yellow wins adjudication!
  assert.equal(adjudicateLocal(b), 1);
  const capEnd = applyMoveLocal(b, new Uint8Array([4]));
  assert.ok(capEnd);
  if (!capEnd) throw new Error("expected capEnd");
  assert.equal(capEnd.turn, 30);
  assert.equal(capEnd.winner, 1, "higher board score beats higher net worth at turn cap");

  // Tied scores 1–1 -> falls back to nwHist (Blue leads by net worth -> Blue wins).
  assert.equal(adjudicateLocal({ ...b, scores: [1, 1] }), 2);
  // Tied scores and tied net worth -> draw (3).
  assert.equal(adjudicateLocal({ ...b, scores: [1, 1], nwHist: [0, 0, 0, 0, 0, 0] }), 3);
});

test("spawnLocked replaces turn === 0 across applyMoveLocal and applyStagedSpawns", () => {
  // Turn 5 with spawnLocked = true (post-reset opener): cannot spawn or enter PHASE_SPAWN, CAN buy.
  const lockedT5 = mk(10, [["c2", 0, NEC], ["h7", 1, NEC]], {
    money: [5, 5],
    reinforcements: [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
    side: 0,
    phase: PHASE_ATTACK,
    turn: 5,
    spawnLocked: true,
  });
  const legalHex = spawnCells(lockedT5, 0)[0];
  assert.ok(legalHex !== undefined);
  const staged = applyStagedSpawns(lockedT5, [
    { kind: "buy", unit: Z },
    { kind: "spawn", unit: Z, cell: legalHex },
  ]);
  assert.equal(staged.applied.length, 1, "buy allowed while spawnLocked");
  assert.equal(staged.applied[0].kind, "buy");
  assert.deepEqual(staged.droppedCells, [legalHex], "spawn dropped while spawnLocked even at turn 5");

  // EndPhase on spawnLocked turn 5 ends the turn directly without entering PHASE_SPAWN.
  const ended = applyMoveLocal(lockedT5, new Uint8Array([4]));
  assert.ok(ended);
  if (!ended) throw new Error("expected ended");
  assert.equal(ended.side, 1);
  assert.equal(ended.phase, PHASE_ATTACK);
  assert.equal(ended.turn, 6);
  assert.equal(ended.spawnLocked, false);

  // Direct Spawn in PHASE_SPAWN while spawnLocked === true is rejected even at turn 5.
  assert.equal(applyMoveLocal({ ...lockedT5, phase: PHASE_SPAWN }, new Uint8Array([3, Z, legalHex])), null);
});

test("history.isBoundary splits on rising postResetSameTurn and Resign", () => {
  const preKill = mk(
    7,
    [
      ["b1", 0, NEC],
      ["e5", 0, G],
      ["f5", 1, NEC, 6 << 3],
    ],
    { side: 0, phase: PHASE_ATTACK, turn: 4, scores: [0, 0], pointsToWin: 2, spawnLocked: false },
  );
  const afterKill = applyMoveLocal(preKill, new Uint8Array([1, c7("e5"), c7("f5")]))!;
  assert.equal(afterKill.postResetSameTurn, true);
  const phaseBMove = applyMoveLocal(afterKill, new Uint8Array([0, c7("b2"), c7("b3")]))!;
  const afterPhaseB = applyMoveLocal(phaseBMove, new Uint8Array([4]))!;
  const afterResign = applyMoveLocal(afterPhaseB, encodeResignMove())!;

  const info = (st: GameState) => {
    const d = decodeBoard(st.payload);
    return { turn: d.turn, side: d.side, postResetSameTurn: d.postResetSameTurn };
  };
  const gsLive = (b: DecodedBoard) => ({ payload: encodeBoard(b), outcome: 1 }) as unknown as GameState;

  let h = newHistory(gsLive(preKill));
  h = push(h, new Uint8Array([1, c7("e5"), c7("f5")]), gsLive(afterKill)); // id 1: rising postResetSameTurn
  h = push(h, new Uint8Array([0, c7("b2"), c7("b3")]), gsLive(phaseBMove)); // id 2: mid-Phase B
  h = push(h, new Uint8Array([4]), gsLive(afterPhaseB)); // id 3: turn ends -> side 1
  h = push(h, encodeResignMove(), gsLive(afterResign)); // id 4: resign

  assert.equal(isBoundary(h, 0, info), true, "root is boundary");
  assert.equal(isBoundary(h, 1, info), true, "rising postResetSameTurn creates boundary between Phase A and Phase B");
  assert.equal(isBoundary(h, 2, info), false, "mid-Phase B move is not a boundary");
  assert.equal(isBoundary(h, 3, info), true, "end of Phase B is a boundary");
  assert.equal(isBoundary(h, 4, info), true, "Resign move is a boundary");

  // Also verify fallback when TurnInfo omits postResetSameTurn.
  const minimalInfo = (st: GameState) => {
    const d = decodeBoard(st.payload);
    return { turn: d.turn, side: d.side };
  };
  assert.equal(isBoundary(h, 1, minimalInfo), true, "fallback detects rising postResetSameTurn from payload");
  assert.equal(isBoundary(h, 2, minimalInfo), false, "fallback keeps mid-Phase B inside same block");
});

// ── standalone exile_unit (Sacrifice) ───────────────────────────────────────

test("exile_unit: canExilePiece rules across phases, readiness, flags, and Necromancer", () => {
  const b = mk(
    7,
    [
      ["b1", 0, NEC],
      ["b2", 0, Z],
      ["c2", 0, W, MOVED | ATTACKED],
      ["d2", 0, R, EXHAUSTED],
      ["e2", 1, Z],
    ],
    { side: 0, phase: PHASE_ATTACK, spawnLocked: true, postResetSameTurn: true },
  );
  assert.equal(canExilePiece(b, c7("b1")), false, "friendly Necromancer cannot be exiled");
  assert.equal(canExilePiece(b, c7("e2")), false, "enemy minion cannot be exiled");
  assert.equal(canExilePiece(b, c7("a0")), false, "empty cell cannot be exiled");
  assert.equal(canExilePiece(b, -1), false, "negative cell rejected");
  assert.equal(canExilePiece(b, 49), false, "out-of-bounds cell rejected");

  assert.equal(canExilePiece(b, c7("b2")), true, "fresh friendly minion exilable despite spawnLocked & postResetSameTurn");
  assert.equal(canExilePiece(b, c7("c2")), true, "MOVED|ATTACKED friendly minion exilable");
  assert.equal(canExilePiece(b, c7("d2")), true, "EXHAUSTED friendly minion exilable");

  // Also valid in PHASE_SPAWN regardless of flags.
  const spawnPhase = { ...b, phase: PHASE_SPAWN, spawnLocked: false, postResetSameTurn: false };
  assert.equal(canExilePiece(spawnPhase, c7("b2")), true, "fresh minion exilable in PHASE_SPAWN");
  assert.equal(canExilePiece(spawnPhase, c7("d2")), true, "exhausted spawned minion exilable in PHASE_SPAWN");
  assert.equal(canExilePiece(spawnPhase, c7("b1")), false, "Necromancer still forbidden in PHASE_SPAWN");

  // Terminal board rejects exile.
  assert.equal(canExilePiece({ ...b, winner: 1 }, c7("b2")), false, "terminal board forbids exile");
});

test("exile_unit: encodeExileMove, applyMoveLocal ($0 rebate, relay), and removeUnitActionFromTurn", () => {
  const m = encodeExileMove(c7("c2"));
  assert.deepEqual(Array.from(m), [MOVE_EXILE_TAG, c7("c2")]);
  assert.equal(MOVE_EXILE_TAG, 7);

  // Relay setup: Yellow W at b2, Yellow W at c1, enemy K (2 hp) at d2; c2 is the shared attack hex.
  const start = mk(
    7,
    [
      ["a0", 0, NEC],
      ["b2", 0, W],
      ["c1", 0, W],
      ["d2", 1, K],
      ["f6", 1, NEC],
    ],
    { side: 0, phase: PHASE_ATTACK, money: [5, 3], reinforcements: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]] },
  );
  // Reject bad length, Necro, enemy, empty.
  assert.equal(applyMoveLocal(start, new Uint8Array([7])), null);
  assert.equal(applyMoveLocal(start, new Uint8Array([7, c7("a0")])), null);
  assert.equal(applyMoveLocal(start, new Uint8Array([7, c7("d2")])), null);
  assert.equal(applyMoveLocal(start, new Uint8Array([7, c7("c2")])), null);

  // Move b2 -> c2, attack c2 x d2, exile c2 ($0 rebate), move c1 -> c2, attack c2 x d2 (kills 2-hp enemy K).
  const nwBefore = netWorth(start, 0);
  const s1 = applyMoveLocal(start, new Uint8Array([0, c7("b2"), c7("c2")]))!;
  const s2 = applyMoveLocal(s1, new Uint8Array([1, c7("c2"), c7("d2")]))!;
  const s3 = applyMoveLocal(s2, encodeExileMove(c7("c2")))!;
  assert.equal(s3.cells[c7("c2")], 0, "exiled hex vacated");
  assert.equal(s3.pstate[c7("c2")], 0, "exiled pstate cleared");
  assert.equal(s3.ply, s2.ply + 1, "ply incremented");
  assert.deepEqual(s3.money, [5, 3], "$0 rebate on exile");
  assert.deepEqual(s3.reinforcements[0], [0, 0, 0, 0, 0], "exiled unit not returned to reinforcements");
  assert.equal(netWorth(s3, 0), nwBefore - UNITS[W].cost, "net worth drops by exiled unit cost");

  const s4 = applyMoveLocal(s3, new Uint8Array([0, c7("c1"), c7("c2")]))!;
  const s5 = applyMoveLocal(s4, new Uint8Array([1, c7("c2"), c7("d2")]))!;
  assert.equal(s5.cells[c7("d2")], 0, "second unit in relay finished 2-hp enemy K from vacated hex");

  // Also works in PHASE_SPAWN.
  const sp = applyMoveLocal({ ...start, phase: PHASE_SPAWN }, encodeExileMove(c7("b2")))!;
  assert.equal(sp.cells[c7("b2")], 0);

  // removeUnitActionFromTurn handles [7, at] in reverse order.
  const turnMoves = [
    new Uint8Array([0, c7("b2"), c7("c2")]),
    new Uint8Array([1, c7("c2"), c7("d2")]),
    encodeExileMove(c7("c2")),
  ];
  const r1 = removeUnitActionFromTurn(turnMoves, c7("c2"))!;
  assert.equal(r1.removedIndex, 2, "removes Exile(c2) before Attack/Move at c2");
  assert.equal(r1.keep.length, 2);

  // After relay onto c2, removing c2 first undoes the relay move, then removing c2 again undoes Exile(c2).
  const relayMoves = [...turnMoves, new Uint8Array([0, c7("c1"), c7("c2")])];
  const r2 = removeUnitActionFromTurn(relayMoves, c7("c2"))!;
  assert.equal(r2.removedIndex, 3);
  const r3 = removeUnitActionFromTurn(r2.keep, c7("c2"))!;
  assert.equal(r3.removedIndex, 2);
});

test("exile_unit: advanceCycleChain selects spent friendly minion (CRITICAL-8)", () => {
  const b = mk(
    7,
    [
      ["a0", 0, NEC, MOVED | ATTACKED],
      ["b1", 0, Z],
      ["c2", 0, Z, MOVED | ATTACKED],
      ["d2", 0, W, EXHAUSTED],
      ["e2", 0, R, MOVED], // lumbering moved -> cannot move or attack, but CAN exile
    ],
    { side: 0, phase: PHASE_ATTACK },
  );
  // Spent friendly minions return select with empty chain instead of clear.
  assert.deepEqual(advanceCycleChain(b, [], c7("c2")), { kind: "select", selected: c7("c2"), chain: [] });
  assert.deepEqual(advanceCycleChain(b, [], c7("d2")), { kind: "select", selected: c7("d2"), chain: [] });
  assert.deepEqual(advanceCycleChain(b, [], c7("e2")), { kind: "select", selected: c7("e2"), chain: [] });
  // Clicking spent minion from an active cycle chain also switches selection to it.
  assert.deepEqual(advanceCycleChain(b, [c7("b1")], c7("c2")), { kind: "select", selected: c7("c2"), chain: [] });
  // Spent friendly Necromancer cannot be exiled -> still clears.
  assert.deepEqual(advanceCycleChain(b, [], c7("a0")), { kind: "clear" });
});

test("exile_unit: moveLabel, parseActions, marksOf, parseTurnBreakdown", () => {
  assert.equal(moveLabel(encodeExileMove(c7("c0")), undefined, 7), "✕c0");
  assert.equal(moveLabel(encodeExileMove(getBoardSpec(10).parseCell("j9")!), undefined, 10), "✕j9");
  assert.equal(BOARD_COLORS.exile, "#fb923c");

  // All label forms parse cleanly.
  assert.deepEqual(parseActions(["exile c0", "exile zombie d1", "exile W e2", "✕a1 ×Rb2"]), [
    { kind: "exile", cell: c7("c0"), unit: null },
    { kind: "exile", cell: c7("d1"), unit: "Z" },
    { kind: "exile", cell: c7("e2"), unit: "W" },
    { kind: "exile", cell: c7("a1"), unit: null },
    { kind: "exile", cell: c7("b2"), unit: "R" },
  ]);
  assert.deepEqual(varCellOf("exile zombie c0"), { cell: "c0", idx: c7("c0") });
  assert.deepEqual(varCellOf("✕Zc0"), { cell: "c0", idx: c7("c0") });

  // parseTurnBreakdown populates exiles, clears simulated cells/dmg, and marks non-pass.
  const relayBoard = mk(7, [["a1", 0, W], ["b0", 0, W], ["b1", 0, NEC], ["c1", 1, K]], { side: 0 });
  const bd = parseTurnBreakdown("Wa1→b2  b2✕c1  ✕b2  Wb0→b2  b2✕c1", relayBoard);
  assert.equal(bd.isPass, false);
  assert.deepEqual(bd.exiles, [{ cell: c7("b2"), cellName: "b2", unit: "W" }]);
  assert.equal(bd.fates.length, 1);
  assert.equal(bd.fates[0].kind, "kill");
  assert.equal(bd.fates[0].totalDamage, 2);
  assert.equal(bd.projectedGoldDelta.spent, 0);

  // Bare exile is not a pass.
  const bare = parseTurnBreakdown("✕a1", relayBoard);
  assert.equal(bare.isPass, false);
  assert.deepEqual(bare.exiles, [{ cell: c7("a1"), cellName: "a1", unit: "W" }]);
});

test("exile_unit: diffPositions same-unit-type relay & exile+buy same unit (CRITICAL-9)", () => {
  // CRITICAL-9a: same-unit-type relay `a → m`, `✕m`, `b0 → m`.
  // Without origin tracking in marksOf, `[a, m]` matches `next.cells[m]` first and mislabels `b0` as exiled.
  const prevRelay = mk(7, [["a0", 0, NEC], ["b2", 0, Z], ["c1", 0, Z], ["d2", 1, Z], ["f6", 1, NEC]], { side: 0 });
  const nextRelay = mk(7, [["a0", 0, NEC], ["c2", 0, Z, MOVED | ATTACKED], ["f6", 1, NEC]], { side: 0, money: [0, 1] });
  const relayMarks = marksOf(["b2–c2", "c2×d2", "✕c2", "c1–c2", "c2×d2"]);
  assert.deepEqual(relayMarks.moves, [[c7("c1"), c7("c2")]], "exiled unit's move [b2, c2] removed from marks.moves");
  assert.deepEqual(relayMarks.exiles, [c7("b2")], "marks.exiles records original pre-turn cell b2");

  const dRelay = diffPositions(prevRelay, nextRelay, relayMarks)!;
  assert.deepEqual([...dRelay.movedFrom], [[c7("c1"), c7("c2")]], "survivor c1 moved to c2");
  assert.deepEqual([...dRelay.exiled], [[c7("b2"), { side: 0, unit: Z }]], "original unit b2 marked exiled");
  assert.deepEqual([...dRelay.killed], [[c7("d2"), { side: 1, unit: Z }]], "enemy d2 marked killed");
  assert.equal(dRelay.unsummoned.size, 0);

  // CRITICAL-9b: exiling friendly Z AND buying an unspawned Z reinforcement must classify as exiled, NEVER unsummoned.
  const prevBuy = mk(7, [["a0", 0, NEC], ["b1", 0, Z], ["f6", 1, NEC]], {
    side: 0,
    money: [4, 0],
    reinforcements: [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
  });
  const nextBuy = mk(7, [["a0", 0, NEC], ["f6", 1, NEC]], {
    side: 0,
    money: [2, 0],
    reinforcements: [[1, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
  });
  for (const m of [undefined, marksOf("✕Zb1  +Z")]) {
    const dBuy = diffPositions(prevBuy, nextBuy, m)!;
    assert.deepEqual([...dBuy.exiled], [[c7("b1"), { side: 0, unit: Z }]], m ? "with marks: exiled" : "without marks: exiled");
    assert.equal(dBuy.unsummoned.size, 0, "must NOT mislabel exiled friendly unit as unsummoned when buying same type");
    assert.equal(dBuy.killed.size, 0, "must NOT mislabel exiled friendly unit as killed");
  }

  // Completed single turn (turn + 1, side flipped): vanished friendly minion still classifies as exiled, Necro never does.
  const nextCompleted = mk(7, [["a0", 0, NEC], ["f6", 1, NEC]], {
    side: 1,
    turn: prevBuy.turn + 1,
    money: [2, 0],
    reinforcements: [[1, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
  });
  const dDone = diffPositions(prevBuy, nextCompleted)!;
  assert.deepEqual([...dDone.exiled], [[c7("b1"), { side: 0, unit: Z }]]);
  assert.equal(dDone.unsummoned.size, 0);
  assert.equal(dDone.killed.size, 0);

  // Multi-turn diff (turn + 2): vanished friendly unit killed by opponent MUST classify as killed, NOT exiled.
  const prevMulti = mk(7, [["a0", 0, NEC], ["d3", 0, K], ["f6", 1, NEC]], { side: 0, turn: 2 });
  const nextMulti = mk(7, [["a0", 0, NEC], ["f6", 1, NEC]], { side: 0, turn: 4 });
  const dMulti = diffPositions(prevMulti, nextMulti)!;
  assert.equal(dMulti.exiled.size, 0, "multi-turn diff must not mislabel opponent-killed friendly unit as exiled");
  assert.deepEqual([...dMulti.killed], [[c7("d3"), { side: 0, unit: K }]]);

  // Score-changing reset diff: vanished friendly Necromancer & minions must NOT classify as exiled.
  const prevReset = mk(7, [["a0", 0, NEC], ["d3", 0, K], ["f6", 1, NEC]], {
    side: 0,
    turn: 2,
    scores: [0, 0],
    pointsToWin: 2,
  });
  const nextReset = mk(7, [["f6", 1, NEC]], { side: 1, turn: 3, scores: [0, 1], pointsToWin: 2 });
  const dReset = diffPositions(prevReset, nextReset)!;
  assert.equal(dReset.exiled.size, 0, "score-changing reset must not label vanished Necromancer/minions as exiled");
  assert.deepEqual([...dReset.killed].sort((x, y) => x[0] - y[0]), [
    [c7("a0"), { side: 0, unit: NEC }],
    [c7("d3"), { side: 0, unit: K }],
  ]);
});

// ── Full-46 Spell Era tests ──────────────────────────────────────────────────

test("full-46 spell catalog, wave masks, 9 necromancers, and runtime hydration", () => {
  assert.equal(DEFAULT_SPELL_CATALOG.length, NUM_SPELLS);
  assert.equal(NUM_SPELLS, 46);
  for (let i = 0; i < NUM_SPELLS; i++) {
    assert.equal(DEFAULT_SPELL_CATALOG[i].id, i);
    assert.ok(spellMetaById(i)?.name.length);
    assert.equal(spellMetaByName(DEFAULT_SPELL_CATALOG[i].name)?.id, i);
  }
  assert.equal(waveFromActiveMask(0n), 0);
  assert.equal(waveFromActiveMask(WAVE1_SPELL_MASK), 1);
  assert.equal(waveFromActiveMask(spellMaskForWave(3)), 3);
  assert.equal(waveFromActiveMask(WAVE6_SPELL_MASK), 6);
  assert.equal(NECRO_CATALOG_WAVE3.length, 9);
  assert.ok(NECRO_CATALOG_WAVE3.some((n) => n.name === "mana" && n.def.infMana));
  assert.ok(NECRO_CATALOG_WAVE3.some((n) => n.name === "terrain" && (n.def.terrainSpawn?.length ?? 0) === 4));

  // Runtime hydration from /latapi/spells/catalog overrides description cleanly and resets on null.
  setRuntimeSpellCatalog([{ id: 27, name: "shield", display_name: "Shield!", description: "Hydrated shield" }]);
  assert.equal(getSpellCatalog()[27].label, "Shield!");
  assert.equal(getSpellCatalog()[27].description, "Hydrated shield");
  setRuntimeSpellCatalog(null);
  assert.equal(getSpellCatalog()[27].label, "Shield");
});

const c10 = (name: string): number => {
  const i = getBoardSpec(10).parseCell(name);
  if (i === null) throw new Error(`bad 10x10 cell ${name}`);
  return i;
};

test("v8 spell state round-trip: extended units, terrains, blockades, durations, dmgHi, and offer", () => {
  const base = initialBoard(10);
  const spec = base.spec;
  const cells = new Uint8Array(base.cells);
  // Place extended Wave-3+ unit (slot4 = unit index 6) for Yellow at e4, Blue at f5.
  cells[c10("e4")] = encodeCell(0, 6);
  cells[c10("f5")] = encodeCell(1, 7);
  assert.equal(pieceSide(cells[c10("e4")]), 0);
  assert.equal(pieceUnit(cells[c10("e4")]), 6);
  assert.equal(pieceSide(cells[c10("f5")]), 1);
  assert.equal(pieceUnit(cells[c10("f5")]), 7);

  // Build 192B raw roster (slots 0..23 -> units 2..25): occupy slot 4 (unit 6) with Ward+Flurry, slot 5 (unit 7) with Flood terrain_spawn.
  const rawRoster = new Uint8Array(24 * 8);
  // Classic slots 0..3 (K, R, W, G) + custom slots 4 & 5.
  rawRoster.set([5, 2, 1, 1, 4, 2, 0x40 | 0x04 | 0x08, 0], 0 * 8);
  rawRoster.set([3, 1, 2, 1, 4, 2, 0x40, 0], 1 * 8);
  rawRoster.set([1, 1, 3, 1, 3, 1, 0x40, 0], 2 * 8);
  rawRoster.set([1, 4, 1, 1, 3, 0, 0x40 | 0x04 | 0x08, 0], 3 * 8);
  // slot 4 (unit 6): atk 4, def 5, spd 2, rng 1, cost 5, reb 2, occupied, flurry|ward
  rawRoster.set([4, 5, 2, 1, 5, 2, 0x40, 0x01 | 0x04], 4 * 8);
  // slot 5 (unit 7): atk 2, def 3, spd 1, rng 2, cost 4, reb 1, occupied|flying, terrain_flood
  rawRoster.set([2, 3, 1, 2, 4, 1, 0x40 | 0x04, 0x40], 5 * 8);

  // 20B necros: Yellow = Mana necro (def 10, inf_mana), Blue = Terrain necro (def 10, 4 terrains).
  const rawNecros = new Uint8Array(20);
  rawNecros.set([0, 10, 1, 1, 0, 0, 0x01 | 0x08 | 0x10 | 0x20 | 0x40, 0x08, 2, 0], 0);
  rawNecros.set([0, 10, 1, 1, 0, 0, 0x01 | 0x08 | 0x10 | 0x20 | 0x40, 0xf0, 2, 0], 10);

  const durE4: UnitDur = {
    defShift: 1, // Shield x1 (2x def, +1 ward)
    wardBonus: 1,
    defAdd: 3, // Protection +3
    atkVal: 0,
    flags: DUR_PERSISTENT,
    banners: BANNER_TAUNT | BANNER_UNDYING | 2, // 2 Absorb stacks + Taunt + Undying
  };
  const durF5: UnitDur = {
    defShift: 0,
    wardBonus: 0,
    defAdd: 0,
    atkVal: 1,
    flags: DUR_WING_CLIP | DUR_SHACKLE | DUR_LUMBERING | (2 << DUR_DOOM_SHIFT),
    banners: 0,
  };
  const unitDurs = new Map<number, UnitDur>([
    [c10("e4"), durE4],
    [c10("f5"), durF5],
  ]);
  const dmgHi = new Map<number, number>([[c10("e4"), 9]]);
  const terrains: [number, number, number, number] = [c10("d4"), NO_CELL, c10("g4"), NO_CELL];
  const terrainAt = new Array(spec.cells).fill(null);
  terrainAt[c10("d4")] = 0; // Firestorm
  terrainAt[c10("g4")] = 2; // Flood
  const blockades = new Map<number, 0 | 1>([[c10("e5"), 0]]);

  const deckCounts = new Uint8Array(NUM_SPELLS);
  deckCounts[0] = 8;
  deckCounts[27] = 7;
  const hand0 = new Uint8Array(NUM_SPELLS);
  hand0[27] = 2; // 2x Shield
  hand0[11] = 1; // 1x WildCard
  const hand1 = new Uint8Array(NUM_SPELLS);
  hand1[19] = 1; // 1x Terraform
  const pubSpent = new Uint8Array(NUM_SPELLS);
  pubSpent[44] = 1; // ManaWell

  const board: DecodedBoard = {
    ...base,
    cells,
    phase: PHASE_SPAWN,
    reinforcements: [new Array(25).fill(0), new Array(25).fill(0)],
    wireVersion: 8,
    rawRosterBytes: rawRoster,
    rawNecroBytes: rawNecros,
    avail: [0b1111_1110, 0b1111_1110],
    advNecroSel: true,
    necrosUsed: [0x01, 0x02],
    necroPickPending: [false, false],
    spellsEnabled: true,
    spells: {
      spellWireVersion: SPELL_WIRE_VERSION_V2,
      offerMode: true,
      activeMask: WAVE6_SPELL_MASK,
      spellsWave: 6,
      deckSeed: 0x1234_5678_9abc_def0n,
      mana: -2,
      manaDebt: 2,
      infMana: true,
      manaDrains: [1, 0],
      pubPassedCnt: [0, 0],
      offered: [27, 44],
      deckCounts,
      hands: [hand0, hand1],
      pubSpent,
      passed: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
      unitDurs,
      dmgHi,
      terrains,
      terrainAt,
      terrainNecroJustPicked: [false, true],
      blockades,
    },
  };

  const wire = encodeBoard(board);
  assert.ok(wire.length > STATE_BYTES_10_V7);
  assert.equal(detectBoardSize(STATE_BYTES_7_V5), 7);
  assert.equal(detectBoardSize(STATE_BYTES_7_V6), 7);
  assert.equal(detectBoardSize(STATE_BYTES_7_V7), 7);
  assert.equal(detectBoardSize(STATE_BYTES_10_V5), 10);
  assert.equal(detectBoardSize(STATE_BYTES_10_V6), 10);
  assert.equal(detectBoardSize(STATE_BYTES_10_V7), 10);

  const dec = decodeBoard(wire);
  assert.equal(dec.n, 10);
  assert.equal(dec.wireVersion, 8);
  assert.equal(dec.phase, PHASE_SPAWN);
  // Wave 43 removed PHASE_SETTLE (phase == 2): reject legacy phase=2 bytes cleanly.
  const badPhaseWire = wire.slice();
  badPhaseWire[getBoardSpec(10).offsets.phase] = 2;
  assert.throws(() => decodeBoard(badPhaseWire), /bad phase byte 2/);
  assert.equal(dec.spellsEnabled, true);
  assert.equal(dec.necros?.[0].name, "mana");
  assert.equal(dec.necros?.[1].name, "terrain");
  assert.equal(unitDefFor(dec, 0, 6).ward, 1);
  assert.equal(unitDefFor(dec, 0, 6).flurry, true);
  assert.deepEqual(unitDefFor(dec, 1, 7).terrainSpawn, [2]);
  assert.equal(dec.spells?.spellsWave, 6);
  assert.equal(dec.spells?.mana, -2);
  assert.equal(dec.spells?.manaDebt, 2);
  assert.equal(dec.spells?.infMana, true);
  assert.deepEqual(dec.spells?.offered, [27, 44]);
  assert.equal(dec.spells?.terrainAt[c10("d4")], 0);
  assert.equal(dec.spells?.terrainAt[c10("g4")], 2);
  assert.equal(dec.spells?.blockades.get(c10("e5")), 0);
  assert.equal(dec.spells?.terrainNecroJustPicked[1], true);

  // Effective stats & duration badges: unit 6 base def 5 -> Shield (x2 = 10) + Protection (+3 = 13), dmgHi = 9 -> 4 HP left.
  const effE4 = effectiveUnitStatsAt(dec, c10("e4"))!;
  assert.equal(effE4.defense, 13);
  assert.equal(effectiveDefense(5, durE4), 13);
  assert.equal(effE4.ward, 2);
  assert.equal(remainingHpAt(dec, c10("e4")), 4);
  const badgesE4 = durationBadgesOf(dec.spells?.unitDurs.get(c10("e4")));
  assert.ok(badgesE4.some((b) => b.key === "shield"));
  assert.ok(badgesE4.some((b) => b.key === "protection"));
  assert.ok(badgesE4.some((b) => b.key === "persistent"));
  assert.ok(badgesE4.some((b) => b.key === "absorb" && b.short === "AB2"));
  assert.ok(badgesE4.some((b) => b.key === "taunt"));
  assert.ok(badgesE4.some((b) => b.key === "undying"));

  const effF5 = effectiveUnitStatsAt(dec, c10("f5"))!;
  assert.equal(effF5.flying, false, "WingClip strips flying");
  assert.equal(effF5.range, 1, "Shackle clamps range 2 -> 1");
  assert.equal(effF5.lumbering, true, "Lumbering duration applies");
  const badgesF5 = durationBadgesOf(dec.spells?.unitDurs.get(c10("f5")));
  assert.ok(badgesF5.some((b) => b.key === "impending_doom" && b.short === "DM2"));
  assert.ok(badgesF5.some((b) => b.key === "wing_clip"));
  assert.ok(badgesF5.some((b) => b.key === "shackle"));

  // UnitDur encode/decode exact round-trip.
  assert.deepEqual(decodeUnitDurBytes(encodeUnitDurBytes(durE4)), durE4);

  // Terrain entry predicates & blockade movement blocking.
  assert.equal(terrainAllowsEffective(0, effE4), true, "Firestorm allows def >= 4");
  assert.equal(terrainAllowsEffective(2, effF5), false, "Flood blocks wing-clipped unit");
  const decAttackPhase: DecodedBoard = { ...dec, phase: PHASE_ATTACK };
  assert.ok(!moveTargets(decAttackPhase, c10("e4")).includes(c10("e5")), "Blockade blocks move onto e5");
  assert.ok(sameBoardIgnoringPly(bytesToHex(wire), bytesToHex(encodeBoard(dec))));
});

test("spell move encoders & history moveLabel (tags 8..15)", () => {
  assert.equal(moveLabel(encodeAttackSplitMove(c10("c2"), c10("c3"), 2), undefined, 10), "c2×c3(2)");
  assert.equal(moveLabel(encodePickNecroMove(6), undefined, 10), "pick mana");
  assert.equal(moveLabel(encodePickNecroMove(7), undefined, 10), "pick terrain");
  assert.equal(moveLabel(encodeCastSpellMove(44, NO_CELL), undefined, 10), "✦mana_well");
  assert.equal(moveLabel(encodeCastSpellMove(27, c10("e4")), undefined, 10), "✦shield@e4");
  assert.equal(moveLabel(encodeDiscardSpellMove(0), undefined, 10), "−✦fester");
  assert.equal(moveLabel(encodePickSpellMove(1), undefined, 10), "pick_spell 1");
  assert.equal(moveLabel(encodeCastSpell2Move(20, c10("d3"), c10("d4")), undefined, 10), "✦reposition@d3→d4");
  assert.equal(
    moveLabel(encodeCastSpell2Move(11, c10("f5"), WILD_CARD_MODE_DAMAGE), undefined, 10),
    "✦wild_card@f5→damage",
  );
  assert.equal(
    moveLabel(encodeCastSpell2Move(11, c10("f5"), WILD_CARD_MODE_UNSUMMON), undefined, 10),
    "✦wild_card@f5→unsummon",
  );
  assert.equal(moveLabel(encodeSpawnTerrainMove(c10("c2"), 0, c10("d3")), undefined, 10), "⛰firestorm@c2→d3");
  assert.equal(moveLabel(encodeCastSpell3Move(19, c10("c2"), c10("d3"), 3), undefined, 10), "✦terraform@c2→d3(whirlwind)");
});

test("turnLabels: parseActions, marksOf, parseTurnBreakdown for Full-46 spells", () => {
  const label =
    "cast mana_well  cast shield@c3  cast2 wild_card@f5->damage  cast2 reposition@c3->d3  cast3 terraform@c2->e4(2)  terrain firestorm@c2->d4  discard fester  pick_spell 0  pick terrain";
  const acts = parseActions(label, 10);
  assert.equal(acts.length, 9);
  const marks = marksOf(label, 10);
  assert.equal(marks.spellTargets.length, 2); // shield@c3 + wild_card@f5->damage
  assert.equal(marks.spellTargets[0].cell, c10("c3"));
  assert.equal(marks.spellTargets[1].cell, c10("f5"));
  assert.equal(marks.spellArrows.length, 2); // reposition + terraform
  assert.equal(marks.terrainPlacements.length, 1);
  assert.equal(marks.terrainPlacements[0].terrain, "firestorm");
  assert.deepEqual(marks.discards, ["fester"]);
  assert.deepEqual(marks.spellPicks, [0]);
  assert.deepEqual(marks.necroPicks, ["terrain"]);

  const bd = parseTurnBreakdown(label, undefined, 10);
  assert.equal(bd.isPass, false);
  assert.equal(bd.spells.length, 5);
  assert.equal(bd.spells[2].mode, "damage");
  assert.equal(bd.spells[4].terrain, "flood");
  assert.equal(bd.terrainSpawns.length, 1);
  assert.equal(bd.discards.length, 1);
  assert.equal(bd.spellPicks.length, 1);
  assert.deepEqual(bd.necroPicks, ["terrain"]);
});

test("diffPositions tracks terrains, blockades, durations, mana, and spent spells", () => {
  const base = initialBoard(10);
  const mkSpells = (overrides: Partial<NonNullable<DecodedBoard["spells"]>>): NonNullable<DecodedBoard["spells"]> => ({
    spellWireVersion: SPELL_WIRE_VERSION_V2,
    offerMode: true,
    activeMask: WAVE6_SPELL_MASK,
    spellsWave: 6,
    deckSeed: 1n,
    mana: 3,
    manaDebt: 0,
    infMana: false,
    manaDrains: [0, 0],
    pubPassedCnt: [0, 0],
    offered: null,
    deckCounts: new Uint8Array(NUM_SPELLS),
    hands: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
    pubSpent: new Uint8Array(NUM_SPELLS),
    passed: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
    unitDurs: new Map(),
    dmgHi: new Map(),
    terrains: [NO_CELL, NO_CELL, NO_CELL, NO_CELL],
    terrainAt: new Array(100).fill(null),
    terrainNecroJustPicked: [false, false],
    blockades: new Map(),
    ...overrides,
  });

  const prev: DecodedBoard = { ...base, spellsEnabled: true, spells: mkSpells({ mana: 3 }) };
  const nextSpent = new Uint8Array(NUM_SPELLS);
  nextSpent[15] = 1; // Firestorm
  nextSpent[43] = 1; // Blockade
  const nextTerrainAt = new Array(100).fill(null);
  nextTerrainAt[c10("e4")] = 0;
  const next: DecodedBoard = {
    ...base,
    spellsEnabled: true,
    spells: mkSpells({
      mana: 1,
      pubSpent: nextSpent,
      terrains: [c10("e4"), NO_CELL, NO_CELL, NO_CELL],
      terrainAt: nextTerrainAt,
      blockades: new Map([[c10("f4"), 0]]),
      unitDurs: new Map([[c10("c2"), { defShift: 1, wardBonus: 1, defAdd: 0, atkVal: 0, flags: 0, banners: 0 }]]),
    }),
  };

  const diff = diffPositions(prev, next)!;
  assert.equal(diff.manaDelta, -2);
  assert.deepEqual(diff.terrainsChanged, [{ kind: 0, prev: null, next: c10("e4") }]);
  assert.equal(diff.blockadesAdded.get(c10("f4")), 0);
  assert.equal(diff.blockadesRemoved.size, 0);
  assert.deepEqual(diff.durationsChanged, [c10("c2")]);
  assert.deepEqual(diff.spellsSpent, [
    { id: 15, count: 1 },
    { id: 43, count: 1 },
  ]);
});

test("SpellPanel interactive targeting: single-hex, 2-hex, WildCard modes, Terraform, and native spawn_terrain", () => {
  const spec = getBoardSpec(10);
  const legal: LegalMoveItem[] = [
    { type: "cast_spell", spell: "shield", spell_id: 27, target: "c3", target_xy: [2, 3], label: "cast shield@c3", mv_hex: "0a1b20" },
    { type: "cast_spell2", spell: "reposition", spell_id: 20, target: "c3", target_xy: [2, 3], target2: "d3", target2_xy: [3, 3], label: "cast2 reposition@c3->d3", mv_hex: "0d142021" },
    { type: "cast_spell2", spell: "wild_card", spell_id: 11, target: "f5", target_xy: [5, 5], target2: "e5", target2_xy: [4, 5], mode: null, label: "cast2 wild_card@f5->e5", mv_hex: "0d0b3736" },
    { type: "cast_spell2", spell: "wild_card", spell_id: 11, target: "f5", target_xy: [5, 5], target2: "damage", target2_xy: null, mode: "damage", label: "cast2 wild_card@f5->damage", mv_hex: "0d0b37fe" },
    { type: "cast_spell2", spell: "wild_card", spell_id: 11, target: "f5", target_xy: [5, 5], target2: "unsummon", target2_xy: null, mode: "unsummon", label: "cast2 wild_card@f5->unsummon", mv_hex: "0d0b37fd" },
    { type: "cast_spell3", spell: "terraform", spell_id: 19, target: "c2", target_xy: [2, 2], target2: "d3", target2_xy: [3, 3], arg: 0, terrain: "firestorm", label: "cast3 terraform@c2->d3(0)", mv_hex: "0f13162100" },
    { type: "cast_spell3", spell: "terraform", spell_id: 19, target: "c2", target_xy: [2, 2], target2: "d3", target2_xy: [3, 3], arg: 2, terrain: "flood", label: "cast3 terraform@c2->d3(2)", mv_hex: "0f13162102" },
    { type: "spawn_terrain", unit: "c2", unit_xy: [2, 2], terrain: "firestorm", terrain_id: 0, dst: "d2", dst_xy: [3, 2], label: "terrain firestorm@c2->d2", mv_hex: "0e160017" },
  ];

  // 1. Single-target Shield -> executes immediately on target click.
  const shieldSel = { kind: "spell" as const, spellId: 27, spellName: "shield", target1: null, target2: null };
  assert.deepEqual([...computeSpellTargeting(shieldSel, legal, spec).targetCells], [c10("c3")]);
  const rShield = resolveSpellCellClick(shieldSel, c10("c3"), legal, spec);
  assert.equal(rShield.kind, "execute");
  if (rShield.kind === "execute") assert.equal(rShield.move.mv_hex, "0a1b20");

  // 2. WildCard -> click enemy f5 -> offers displacement hex e5 + damage/unsummon buttons!
  const wcSel = { kind: "spell" as const, spellId: 11, spellName: "wild_card", target1: null, target2: null };
  const rWc1 = resolveSpellCellClick(wcSel, c10("f5"), legal, spec);
  assert.equal(rWc1.kind, "advance");
  if (rWc1.kind === "advance") {
    const view = computeSpellTargeting(rWc1.next, legal, spec);
    assert.deepEqual([...view.targetCells], [c10("e5")]);
    assert.equal(view.modeChoices.length, 2);
    assert.ok(view.modeChoices.some((m) => m.move.mode === "damage"));
    assert.ok(view.modeChoices.some((m) => m.move.mode === "unsummon"));
    const rWc2 = resolveSpellCellClick(rWc1.next, c10("e5"), legal, spec);
    assert.equal(rWc2.kind, "execute");
    if (rWc2.kind === "execute") assert.equal(rWc2.move.mv_hex, "0d0b3736");
  }

  // 3. Terraform -> click anchor c2 -> click dst d3 -> offers Firestorm & Flood terrain choices!
  const tfSel = { kind: "spell" as const, spellId: 19, spellName: "terraform", target1: null, target2: null };
  const rTf1 = resolveSpellCellClick(tfSel, c10("c2"), legal, spec);
  assert.equal(rTf1.kind, "advance");
  if (rTf1.kind === "advance") {
    const rTf2 = resolveSpellCellClick(rTf1.next, c10("d3"), legal, spec);
    assert.equal(rTf2.kind, "advance");
    if (rTf2.kind === "advance") {
      const view = computeSpellTargeting(rTf2.next, legal, spec);
      assert.equal(view.modeChoices.length, 2);
      assert.ok(view.modeChoices[0].label.includes(TERRAINS[0].name));
      assert.ok(view.modeChoices[1].label.includes(TERRAINS[2].name));
    }
  }

  // 4. Native spawn_terrain -> single legal destination executes directly on anchor click.
  const stSel = { kind: "spawn_terrain" as const, terrainId: 0 as const, unitCell: null };
  const rSt = resolveSpellCellClick(stSel, c10("c2"), legal, spec);
  assert.equal(rSt.kind, "execute");
  if (rSt.kind === "execute") assert.equal(rSt.move.mv_hex, "0e160017");
});

test("arb24 units (u >= 6): applyStagedSpawns & applyMoveLocal buy/spawn/attack without cell corruption", () => {
  const base = initialBoard(10);
  const cells = new Uint8Array(base.cells);
  cells.fill(0);
  const pstate = new Uint8Array(base.pstate.length);
  // Yellow Necromancer at c2, Blue enemy at e2 (within range 2 of d2).
  cells[c10("c2")] = encodeCell(0, 0);
  cells[c10("e2")] = encodeCell(1, 2); // Blue Skeleton (def 4)

  // Raw roster [atk, def, spd, rng, cost, reb, flags, flags2]:
  // slot 0 -> unit 2 (def=4), slot 4 -> unit 6 (atk=2, def=3, spd=2, rng=2, cost=3, reb=2, occupied).
  const rawRoster = new Uint8Array(24 * 8);
  rawRoster.set([2, 4, 1, 1, 5, 2, 0x40, 0], 0 * 8); // unit 2 (def=4)
  rawRoster.set([2, 3, 2, 2, 3, 2, 0x40, 0], 4 * 8); // unit 6 (atk=2, cost=3)
  const b: DecodedBoard = {
    ...base,
    wireVersion: 5,
    cells,
    pstate,
    money: [10, 10],
    reinforcements: [new Array(25).fill(0), new Array(25).fill(0)],
    avail: [0b0111_1110, 0b0111_1110],
    rawRosterBytes: rawRoster,
    roster: decodeBoard(
      encodeBoard({
        ...base,
        wireVersion: 5,
        cells,
        pstate,
        money: [10, 10],
        reinforcements: [new Array(25).fill(0), new Array(25).fill(0)],
        avail: [0b0111_1110, 0b0111_1110],
        rawRosterBytes: rawRoster,
        spawnLocked: false,
      }),
    ).roster,
    side: 0,
    phase: PHASE_ATTACK,
    turn: 2,
    spawnLocked: false,
  };

  // Stage Buy(6) + Spawn(6, d2): must deduct cost=3, use slot 5, and encodeCell(0, 6) cleanly (NEVER 7 = Blue Necro!).
  const staged = applyStagedSpawns(b, [
    { kind: "buy", unit: 6 },
    { kind: "spawn", unit: 6, cell: c10("d2") },
  ]);
  assert.equal(staged.applied.length, 2);
  assert.equal(staged.board.money[0], 7);
  assert.equal(staged.board.reinforcements[0][5], 0);
  assert.equal(pieceSide(staged.board.cells[c10("d2")]), 0);
  assert.equal(pieceUnit(staged.board.cells[c10("d2")]), 6);
  assert.equal(staged.board.cells[c10("d2")], encodeCell(0, 6));

  // applyMoveLocal: Buy(6) -> EndPhase -> Spawn(6, d2), then fresh Attack(d2 -> e2) with u=6.
  const afterBuy = applyMoveLocal(b, new Uint8Array([2, 6]))!;
  assert.ok(afterBuy);
  assert.equal(afterBuy.money[0], 7);
  assert.equal(afterBuy.reinforcements[0][5], 1);
  const inSpawn = applyMoveLocal(afterBuy, new Uint8Array([4]))!;
  assert.equal(inSpawn.phase, PHASE_SPAWN);
  const afterSpawn = applyMoveLocal(inSpawn, new Uint8Array([3, 6, c10("d2")]))!;
  assert.ok(afterSpawn);
  assert.equal(pieceSide(afterSpawn.cells[c10("d2")]), 0);
  assert.equal(pieceUnit(afterSpawn.cells[c10("d2")]), 6);

  // Ready the arb24 unit on d2 and attack Blue Skeleton at e2 (distance 1 <= range 2, dmg 2).
  const readyBoard: DecodedBoard = { ...afterSpawn, phase: PHASE_ATTACK, pstate: new Uint8Array(afterSpawn.pstate.length) };
  const afterAtk = applyMoveLocal(readyBoard, new Uint8Array([1, c10("d2"), c10("e2")]))!;
  assert.ok(afterAtk);
  assert.equal(damageOf(afterAtk.pstate[c10("e2")]), 2);
});

test("Sticky and Taunt banners: speed=0, Necro exemption, Earthquake+Sticky spawn block, and forced Taunt targeting", () => {
  const base = initialBoard(10);
  const cells = new Uint8Array(base.cells);
  cells.fill(0);
  const pstate = new Uint8Array(base.pstate.length);
  // Yellow Warg (speed 3, range 1) at d4, Yellow Necromancer (speed 1, range 1) at d5,
  // Blue Sticky+Taunt Skeleton at e4 (adjacent to both d4 & d5!),
  // Blue regular Zombie at c4 (adjacent to d4) and d6 (adjacent to d5).
  cells[c10("d4")] = encodeCell(0, W);
  cells[c10("d5")] = encodeCell(0, NEC);
  cells[c10("e4")] = encodeCell(1, K);
  cells[c10("c4")] = encodeCell(1, Z);
  cells[c10("d6")] = encodeCell(1, Z);

  const terrainAt: (0 | 1 | 2 | 3 | null)[] = new Array(100).fill(null);
  terrainAt[c10("e5")] = 1; // Earthquake adjacent to Yellow Necro (d5) and Blue Sticky (e4)!

  const d: DecodedBoard = {
    ...base,
    wireVersion: 8,
    cells,
    pstate,
    side: 0,
    phase: PHASE_ATTACK,
    turn: 2,
    spawnLocked: false,
    spellsEnabled: true,
    spells: {
      spellWireVersion: SPELL_WIRE_VERSION_V2,
      offerMode: true,
      activeMask: WAVE6_SPELL_MASK,
      spellsWave: 6,
      deckSeed: 1n,
      mana: 3,
      manaDebt: 0,
      infMana: false,
      manaDrains: [0, 0],
      pubPassedCnt: [0, 0],
      offered: null,
      deckCounts: new Uint8Array(NUM_SPELLS),
      hands: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
      pubSpent: new Uint8Array(NUM_SPELLS),
      passed: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
      unitDurs: new Map([
        [c10("e4"), { defShift: 0, wardBonus: 0, defAdd: 0, atkVal: 0, flags: 0, banners: BANNER_STICKY | BANNER_TAUNT }],
      ]),
      dmgHi: new Map(),
      terrains: [NO_CELL, c10("e5"), NO_CELL, NO_CELL],
      terrainAt,
      terrainNecroJustPicked: [false, false],
      blockades: new Map(),
    },
  };

  // Sticky: Warg at d4 is adjacent to Sticky enemy at e4 -> speed = 0, cannot move!
  assert.equal(hasAdjacentEnemySticky(d, c10("d4"), 0), true);
  assert.equal(effectiveUnitStatsAt(d, c10("d4"))?.speed, 0);
  assert.deepEqual(moveTargets(d, c10("d4")), []);
  assert.equal(shortestMovePath(d, c10("d4"), c10("d3")), null);

  // Sticky exemption: Necromancer at d5 is adjacent to Sticky enemy at e4, yet keeps speed 1 and CAN move!
  assert.equal(hasAdjacentEnemySticky(d, c10("d5"), 0), true);
  assert.equal(effectiveUnitStatsAt(d, c10("d5"))?.speed, 1);
  assert.ok(moveTargets(d, c10("d5")).length > 0);

  // Earthquake + Sticky spawn block: Warg (base speed 3 >= 2) normally allowed on Earthquake,
  // but e5 is adjacent to enemy Sticky (e4), so Warg speed becomes 0 there -> blocked from spawning on e5!
  const wargSpawns = spawnCells(d, 0, W);
  assert.equal(wargSpawns.includes(c10("e5")), false);

  // Taunt: Warg at d4 is adjacent to both c4 (normal) and e4 (Taunt) -> MUST attack e4 only!
  assert.equal(tauntAllows(d, c10("d4"), c10("e4")), true);
  assert.equal(tauntAllows(d, c10("d4"), c10("c4")), false);
  assert.deepEqual(attackTargets(d, c10("d4")), [c10("e4")]);

  // Taunt exemption: Necromancer at d5 is adjacent to e4 (Taunt) and d6 (normal) -> may attack BOTH!
  assert.equal(tauntAllows(d, c10("d5"), c10("e4")), true);
  assert.equal(tauntAllows(d, c10("d5"), c10("d6")), true);
  const necroTargets = attackTargets(d, c10("d5"));
  assert.ok(necroTargets.includes(c10("e4")));
  assert.ok(necroTargets.includes(c10("d6")));
});

test("Wave 43: turnLabels parses pick_spell <name> & <digit> and SpellPanel autoPickIdx targeting", () => {
  // Single-action label formatted by lattice_ui.rs (`pick_spell <spell_name>`)
  const singleActs = parseActions("pick_spell shield", 10);
  assert.deepEqual(singleActs, [{ kind: "pickSpell", idx: -1, spell: "shield" }]);

  // Multi-action turn label with Move #0 `pick_spell <spell_name>`
  const turnLabel = "pick_spell shield  cast shield@c3  c2–d3";
  const multiActs = parseActions(turnLabel, 10);
  assert.equal(multiActs.length, 3);
  assert.deepEqual(multiActs[0], { kind: "pickSpell", idx: -1, spell: "shield" });
  const marks = marksOf(turnLabel, 10);
  assert.equal(marks.spellPicks.length, 1);
  assert.equal(marks.spellTargets.length, 1);
  assert.equal(marks.spellTargets[0].cell, c10("c3"));

  // Numeric + parenthesized spell name still works in both standalone and multi-action forms
  assert.deepEqual(parseActions("pick_spell 1 (mana_well)", 10), [{ kind: "pickSpell", idx: 1, spell: "mana_well" }]);
  assert.deepEqual(parseActions("pick_spell 0 (fester)  discard fester", 10), [
    { kind: "pickSpell", idx: 0, spell: "fester" },
    { kind: "discardSpell", spell: "fester" },
  ]);

  // parseTurnBreakdown resolves `idx` from board.spells.offered when available
  const base = initialBoard(10);
  const boardWithOffer: DecodedBoard = {
    ...base,
    wireVersion: 8,
    spellsEnabled: true,
    spells: {
      spellWireVersion: SPELL_WIRE_VERSION_V2,
      offerMode: true,
      activeMask: WAVE6_SPELL_MASK,
      spellsWave: 6,
      deckSeed: 1n,
      mana: 1,
      manaDebt: 0,
      infMana: false,
      manaDrains: [0, 0],
      pubPassedCnt: [0, 0],
      offered: [44, 27], // 0=mana_well, 1=shield
      deckCounts: new Uint8Array(NUM_SPELLS),
      hands: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
      pubSpent: new Uint8Array(NUM_SPELLS),
      passed: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
      unitDurs: new Map(),
      dmgHi: new Map(),
      terrains: [NO_CELL, NO_CELL, NO_CELL, NO_CELL],
      terrainAt: new Array(100).fill(null),
      terrainNecroJustPicked: [false, false],
      blockades: new Map(),
    },
  };
  const bd = parseTurnBreakdown(turnLabel, boardWithOffer, 10);
  assert.deepEqual(bd.spellPicks, [{ idx: 1, spell: "shield" }]);

  // Auto-pick targeting uses post-pick preview moves when autoPickIdx is set, leaving hand moves untouched
  const spec = getBoardSpec(10);
  const handMoves: LegalMoveItem[] = [
    { type: "cast_spell", label: "cast fester@e4", mv_hex: "0a002c", spell: "fester", spell_id: 0, target: "e4" },
  ];
  const previewMovesIdx1: LegalMoveItem[] = [
    { type: "cast_spell", label: "cast shield@c3", mv_hex: "0a1b20", spell: "shield", spell_id: 27, target: "c3" },
  ];
  const offerSel = { kind: "spell" as const, spellId: 27, spellName: "shield", target1: null, target2: null, autoPickIdx: 1 as const };
  const handSel = { kind: "spell" as const, spellId: 0, spellName: "fester", target1: null, target2: null };
  const resolvedOfferMoves = legalMovesForSelection(offerSel, handMoves, { 1: previewMovesIdx1 });
  assert.equal(resolvedOfferMoves, previewMovesIdx1);
  assert.equal(legalMovesForSelection(handSel, handMoves, { 1: previewMovesIdx1 }), handMoves);

  const tv = computeSpellTargeting(offerSel, resolvedOfferMoves, spec);
  assert.ok(tv.prompt.startsWith("Pick & Cast "));
  assert.equal(tv.targetCells.has(c10("c3")), true);
  assert.equal(tv.targetCells.has(c10("e4")), false);

  const clickRes = resolveSpellCellClick(offerSel, c10("c3"), resolvedOfferMoves, spec);
  assert.equal(clickRes.kind, "execute");
  if (clickRes.kind === "execute") {
    assert.equal(clickRes.move.mv_hex, "0a1b20");
  }
});

test("Generaling helpers: Quick Game seat-color randomization & color assignment modes", () => {
  const pair = ["human", "net"] as const;
  assert.deepEqual(randomizeSeatColors(pair, () => 0.25), { seats: ["net", "human"], swapped: true });
  assert.deepEqual(randomizeSeatColors(pair, () => 0.75), { seats: ["human", "net"], swapped: false });
  assert.deepEqual(applyColorAssignment(pair, "keep", () => 0.1), { seats: ["human", "net"], swapped: false });
  assert.deepEqual(applyColorAssignment(pair, "swap", () => 0.9), { seats: ["net", "human"], swapped: true });
  assert.deepEqual(applyColorAssignment(["net", "solver"], "random", () => 0.49), {
    seats: ["solver", "net"],
    swapped: true,
  });
});

test("Generaling helpers: 22-slot match_json contract, slot statuses, special techs & board_mvs normalization", () => {
  const slots: TechSlotJson[] = Array.from({ length: 22 }, (_, idx) => {
    const isSpecial = idx >= 19;
    const special = idx === 19 ? "copycat" : idx === 20 ? "metamagic" : idx === 21 ? "thaumaturgy" : null;
    return {
      idx,
      pile: idx % 2 === 0 ? "top" : "bottom",
      kind: isSpecial ? "special" : "unit",
      unit_id: isSpecial ? null : (idx % 5) + 1,
      special,
      name: special ?? `unit_${idx}`,
      ch: special ? special[0].toUpperCase() : "S",
      cost: isSpecial ? 0 : 3,
      credits: [0, 0],
      avail: [idx === 0 || idx === 1, idx === 0 || idx === 1],
      teched: [idx === 0, idx === 1],
      pending_unlock: [idx === 2, false],
      can_tech: idx === 1,
      is_march_next: [idx === 3, idx === 2],
    };
  });
  const techline: TechlineJson = {
    len: 22,
    march_frontier: [3, 2],
    avail_this_turn: [2, 2],
    teched: [1, 2],
    special_owned: [0, 0],
    special_used_this_turn: 0,
    thaumaturgy_active: [false, false],
    free_credit_left: true,
    extra_credits_bought: 0,
    completions_this_turn: 0,
    credits_left: 1,
    must_complete_count: 0,
    extra_credit_cost: 5,
    discounted_credit_cost: 4,
    completion_refund: 1,
    slots,
    legal_moves: [
      { key: "march", kind: "march", label: "March #3 unit_3" },
      { key: "tech:1", kind: "tech", idx: 1, label: "Tech #1 unit_1 (+$1)", refund: 1 },
      { key: "buy_extra_credit", kind: "buy_extra_credit", cost: 5, discounted: false, draws_spell: true, label: "Buy Extra Credit ($5, +1 offer)" },
      { key: "end_generaling", kind: "end_generaling", label: "End Generaling" },
    ],
  };
  const match: MatchJson = {
    num_boards: 1,
    side: 0,
    turn: 0,
    turn_cap: 120,
    phase: "generaling",
    winner: 0,
    terminal: false,
    money: [0, 3],
    scores: [0, 0],
    points_to_win: 1,
    r_doom_board: [0],
    r_doom_total: 0,
    m_eff_rem: 0,
    alloc_budget: 0,
    thaumaturgy_penalty: 0,
    necro_pick_pending: [false, false],
    techline,
    spell_pool: {
      active_mask: "0x3fffffffffff",
      deck_remaining: [52, 54],
      pub_spent_count: [0, 0],
      pub_passed_count: [0, 0],
      offer_row: [],
    },
  };

  assert.equal(match.techline.slots.length, 22);
  assert.equal(countTechedSlots(match.techline, 0), 1);
  assert.equal(countTechedSlots(match.techline, 1), 1);
  assert.equal(countAvailSlots(match.techline, 0), 2);
  assert.equal(slotStatusForSide(slots[0], 0), "teched");
  assert.equal(slotStatusForSide(slots[1], 0), "avail");
  assert.equal(slotStatusForSide(slots[2], 0), "pending");
  assert.equal(slotStatusForSide(slots[3], 0), "march_next");
  assert.equal(slotStatusForSide(slots[10], 0), "locked");
  assert.equal(isGeneralingActive(match), true);
  assert.equal(isBoardPlayActive(match), false);
  assert.equal(needsNecroPick(match), false);

  const boardPhaseMatch: MatchJson = { ...match, phase: "board_play" };
  assert.equal(isGeneralingActive(boardPhaseMatch), false);
  assert.equal(isBoardPlayActive(boardPhaseMatch), true);

  const necroPickMatch: MatchJson = { ...boardPhaseMatch, necro_pick_pending: [true, false] };
  assert.equal(needsNecroPick(necroPickMatch), true);
  assert.equal(isGeneralingActive(necroPickMatch), true);

  assert.equal(specialTechMeta("copycat")?.short, "COPY");
  assert.equal(specialTechMeta("metamagic")?.short, "META");
  assert.equal(specialTechMeta("thaumaturgy")?.short, "THAU");
  assert.deepEqual(normalizeBoardMvs("000102, 010203 ,"), ["000102", "010203"]);
  assert.deepEqual(normalizeBoardMvs(["000102", "04"]), ["000102", "04"]);
  assert.deepEqual(normalizeBoardMvs(null), []);
  assert.equal(stage1MoveLabel({ Tech: 4 }), "Tech(4)");
  assert.equal(stage1MoveLabel("march", "March #0 Skeleton"), "March #0 Skeleton");
});

test("Generaling MoveList token classification, turnLabels filtering, NewGameConfig & history metadata", () => {
  assert.equal(formatGeneralingMoveToken("march"), "⚙March");
  assert.equal(formatGeneralingMoveToken("tech:2"), "⚙Tech #2");
  assert.equal(formatGeneralingMoveToken("buy_extra_credit", "Buy Extra Credit ($5)"), "⚙Buy Extra Credit ($5)");
  assert.equal(isGeneralingToken("⚙March #0 Skeleton"), true);
  assert.equal(isGeneralingToken("buy_extra_credit"), true);
  assert.equal(isGeneralingToken("activate_thaumaturgy"), true);
  assert.equal(isGeneralingToken("Zc2→d3"), false);

  assert.equal(classifyToken("⚙March #0 Skeleton").bucket, "generaling");
  assert.equal(classifyToken("⚙March #0 Skeleton").text, "March #0 Skeleton");
  assert.equal(classifyToken("tech:4").bucket, "generaling");
  assert.equal(classifyToken("activate_metamagic").bucket, "generaling");
  assert.equal(classifyToken("✦shield@c2").bucket, "spells");
  assert.equal(classifyToken("c2×d3").bucket, "combat");

  const combined = formatGeneralingSummaryLabel(null, ["March #0 Skeleton", "Tech #1 Serpent", "end_generaling"], "Zc2→d3  +S");
  assert.equal(combined, "⚙March #0 Skeleton  ⚙Tech #1 Serpent  Zc2→d3  +S");
  const parsed = parseActions(combined, 10);
  assert.deepEqual(parsed, [
    { kind: "move", from: c10("c2"), to: c10("d3"), unit: "Z" },
    { kind: "buy", unit: "S" },
  ]);

  const defCfg = defaultNewGameConfig({ canGeneraling: true, bidAvail: true });
  assert.equal(defCfg.generaling, true);
  assert.equal(defCfg.colorMode, "random");
  assert.equal(defCfg.mapChoice, "random_water");
  assert.equal(defCfg.spellsWave, 6);
  assert.equal(defCfg.turnCap, 120);
  assert.equal(defCfg.goldMode, "even");
  const san = sanitizeNewGameConfig({ spellsWave: 999, colorMode: "swap", turnCap: 60 }, defCfg);
  assert.equal(san.spellsWave, 6);
  assert.equal(san.colorMode, "swap");
  assert.equal(san.turnCap, 60);
  assert.equal(
    summarizeActiveSettings({ generaling: true, spellsWave: 6, pointsToWin: 2, turnCap: 120, goldLabel: "Even" }),
    "Gen · W6 · 2pt · 120t · Even",
  );

  // History preserves HNodeMeta (`matchState`, `boardMvs`, `isGenStep`) and formats gen steps cleanly.
  const b0 = initialBoard(10);
  const st0 = { payload: encodeBoard(b0), outcome: 1, ply: 0, toMove: 1 } as never;
  const h0 = newHistory(st0, { matchState: "m1:root", boardMvs: [], genLabels: [] });
  assert.equal(h0.nodes.get(h0.root)?.matchState, "m1:root");
  const h1 = push(h0, new TextEncoder().encode("gen:march"), st0, "move", "⚙March #0 Skeleton", {
    matchState: "m1:after_march",
    boardMvs: [],
    genLabels: ["⚙March #0 Skeleton"],
    isGenStep: true,
  });
  const n1 = h1.nodes.get(h1.current)!;
  assert.equal(n1.matchState, "m1:after_march");
  assert.equal(n1.isGenStep, true);
  assert.equal(moveLabel(n1.move, n1, 10), "⚙March #0 Skeleton");
});

test("v8 SPELL_WIRE_VERSION_V3: PerTeamDeck, 1..4-card offers, perTeamSide1 round-trip & multi-card pick_spell", () => {
  const base = initialBoard(10);
  const makeV3Board = (offered: number[] | null, withSide1: boolean): DecodedBoard => {
    const deck0 = new Uint8Array(NUM_SPELLS);
    deck0[0] = 2;
    deck0[27] = 3;
    const spent0 = new Uint8Array(NUM_SPELLS);
    spent0[11] = 1;
    const deck1 = new Uint8Array(NUM_SPELLS);
    deck1[44] = 2;
    const spent1 = new Uint8Array(NUM_SPELLS);
    spent1[0] = 1;
    return {
      ...base,
      wireVersion: 8,
      spellsEnabled: true,
      spells: {
        spellWireVersion: SPELL_WIRE_VERSION_V3,
        offerMode: true,
        deckMode: "per_team",
        activeMask: WAVE6_SPELL_MASK,
        spellsWave: 6,
        deckSeed: 0x123456789abcdef0n,
        mana: 2,
        manaDebt: 0,
        infMana: false,
        manaDrains: [0, 1],
        pubPassedCnt: [1, 2],
        offered,
        deckCounts: deck0,
        hands: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
        pubSpent: spent0,
        passed: [new Uint8Array(NUM_SPELLS), new Uint8Array(NUM_SPELLS)],
        perTeamSide1: withSide1 ? { deckCounts: deck1, pubSpent: spent1 } : null,
        unitDurs: new Map(),
        dmgHi: new Map(),
        terrains: [NO_CELL, NO_CELL, NO_CELL, NO_CELL],
        terrainAt: new Array(100).fill(null),
        terrainNecroJustPicked: [false, false],
        blockades: new Map(),
      },
    };
  };

  // 1. 2-card offer + PerTeamDeck + perTeamSide1
  const b2 = makeV3Board([27, 44], true);
  const bytes2 = encodeBoard(b2);
  const hex2 = bytesToHex(bytes2);
  assert.equal(isValidStateHex(hex2), true);
  const dec2 = decodeBoard(bytes2);
  assert.equal(dec2.wireVersion, 8);
  assert.equal(dec2.spells?.spellWireVersion, SPELL_WIRE_VERSION_V3);
  assert.equal(dec2.spells?.deckMode, "per_team");
  assert.deepEqual(dec2.spells?.offered, [27, 44]);
  assert.equal(dec2.spells?.perTeamSide1?.deckCounts[44], 2);
  assert.equal(dec2.spells?.perTeamSide1?.pubSpent[0], 1);
  assert.equal(sameBoardIgnoringPly(hex2, bytesToHex(encodeBoard(dec2))), true);

  // 2. 4-card offer (after BuyExtraCredit) + perTeamSide1
  const b4 = makeV3Board([0, 27, 44, 11], true);
  const bytes4 = encodeBoard(b4);
  const hex4 = bytesToHex(bytes4);
  assert.equal(isValidStateHex(hex4), true);
  const dec4 = decodeBoard(bytes4);
  assert.equal(dec4.spells?.spellWireVersion, SPELL_WIRE_VERSION_V3);
  assert.deepEqual(dec4.spells?.offered, [0, 27, 44, 11]);
  assert.equal(sameBoardIgnoringPly(hex2, hex4), false);

  // parseTurnBreakdown resolves spell index 3 (`wild_card` = id 11) in a 4-card offer row!
  const bd4 = parseTurnBreakdown("pick_spell wild_card", dec4, 10);
  assert.deepEqual(bd4.spellPicks, [{ idx: 3, spell: "wild_card" }]);

  // 3. 1-card offer ([27, 0xFE]) and null offer ([0xFF, 0xFF]) without perTeamSide1
  const b1 = makeV3Board([27], false);
  const dec1 = decodeBoard(encodeBoard(b1));
  assert.deepEqual(dec1.spells?.offered, [27]);
  assert.equal(dec1.spells?.perTeamSide1 ?? null, null);

  const b0 = makeV3Board(null, false);
  const dec0 = decodeBoard(encodeBoard(b0));
  assert.equal(dec0.spells?.offered, null);
  assert.equal(dec0.spells?.deckMode, "per_team");
});

test("computeHexZigzagLayout tiles 22 slots + Zombie starter as an exact isometric flat-top honeycomb", () => {
  const lay = computeHexZigzagLayout(22, [1], 30, 4);
  assert.equal(lay.starterCenters.length, 1);
  assert.equal(lay.slotCenters.length, 22);
  const dist = (a: { cx: number; cy: number }, b: { cx: number; cy: number }) =>
    Math.hypot(a.cx - b.cx, a.cy - b.cy);
  const expected = Math.sqrt(3) * 30 + 4;
  // Vertical neighbor (#0 -> #2), diagonal neighbor (#0 -> #1), and starter Zombie -> #0 & #1 are all equidistant!
  assert.ok(Math.abs(dist(lay.slotCenters[0], lay.slotCenters[2]) - expected) < 1e-6);
  assert.ok(Math.abs(dist(lay.slotCenters[0], lay.slotCenters[1]) - expected) < 1e-6);
  assert.ok(Math.abs(dist(lay.starterCenters[0], lay.slotCenters[0]) - expected) < 1e-6);
  assert.ok(Math.abs(dist(lay.starterCenters[0], lay.slotCenters[1]) - expected) < 1e-6);
  // Even slots sit left, odd slots sit right, monotonically descending in y
  for (let i = 0; i < 22; i++) {
    assert.equal(lay.slotCenters[i].cx, lay.col0X + (i % 2) * lay.stepX);
    if (i > 0) assert.ok(lay.slotCenters[i].cy > lay.slotCenters[i - 1].cy);
  }
});
