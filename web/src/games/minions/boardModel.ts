/** The Minions board model: wire decoding, geometry and a rules mirror, for
 *  either board size, chosen at runtime from the payload length.
 *
 * Everything here is pure (no React, no RPC) and keyed on `BoardSize`, so a
 * 7×7 and a 10×10 position can be shown side by side. Must match
 * crates/games/minions/src/{map.rs, game.rs, units.rs}:
 *
 *   - cells `i = y*n + x`, `x` = file `a..`, `y` = row `0..` (`map::cell_name`);
 *   - neighbour offsets `W(-1,0) NW(-1,+1) NE(0,+1) E(+1,0) SE(+1,-1) SW(0,-1)`;
 *   - state bytes: cells, pstate, money (2×u16 LE), reinforcements (2×5),
 *     nw_hist (6×i16 LE), side, phase, turn (u16 LE), ply (u32 LE), winner,
 *     plus v2 map suffix graveyards (u128 LE) + water (u128 LE), plus v3
 *     turn_cap (u16 LE, 0 = no cap), plus v4 multi-point suffix scores (2×u8)
 *     + points_to_win (u8) + flags (u8) (`Minions::encode_state`), 171 bytes
 *     (167 v3, 165 v2, 133 legacy) for 7×7 and 273 (269 v3, 267 v2, 235
 *     legacy) for 10×10;
 *   - `cells[i]`: 0 empty, else `1 + unit + 6*side`; `pstate[i]`: bit0 moved,
 *     bit1 attacked, bit2 exhausted, bits3..5 damage taken this turn.
 */

import type { GameState } from "../../gen/playground/game/game_pb";
import { BUYABLE, UNITS, type UnitDef } from "./units";

// ── constants ───────────────────────────────────────────────────────────────

export type BoardSize = 7 | 10;
export const BOARD_SIZES: readonly BoardSize[] = [7, 10];

/** game::MAX_TURNS. */
export const MAX_TURNS = 30;
/** game::ADJ_WINDOW: net-worth balances kept in the state. */
export const ADJ_WINDOW = 6;
/** game::BASE_INCOME: income per turn before graveyards. */
export const BASE_INCOME = 3;
/** game::START_MONEY_SECOND: default second-player gold handicap. */
export const START_MONEY_SECOND = 3;
/** Minimum configurable opening bid (negative = Yellow starts with |bid| gold). */
export const BID_MIN = -5;
/** Maximum configurable opening bid (positive = Blue starts with bid gold). */
export const BID_MAX = 10;
/** Default opening bid (matches game::START_MONEY_SECOND = 3). */
export const DEFAULT_BID = START_MONEY_SECOND;
/** units::NUM_UNITS. */
export const NUM_UNITS = 6;
/** game::MAX_CYCLE. */
export const MAX_CYCLE = 16;
/** Maximum legal cyclic move length (alias of `MAX_CYCLE`, matching Rust `game::MAX_CYCLE`). */
export const MAX_CYCLE_LEN = MAX_CYCLE;
/** Largest valid cell byte (`2 * NUM_UNITS`). */
export const MAX_CELL_BYTE = 2 * NUM_UNITS;
/** game::PHASE_ATTACK / PHASE_SPAWN. */
export const PHASE_ATTACK = 0;
export const PHASE_SPAWN = 1;
/** Size of each bitboard mask in the v2 wire suffix (u128 LE). */
export const MAP_MASK_BYTES = 16;
/** Total v2 wire suffix length: graveyards (16B) + water (16B). */
export const MAP_SUFFIX_BYTES = 2 * MAP_MASK_BYTES;
/** Size of the v3 turn_cap suffix (u16 LE; 0 = unlimited / no turn cap). */
export const TURN_CAP_BYTES = 2;
/** Size of the v4 multi-point suffix: scores[2] + pointsToWin + flags. */
export const MP_SUFFIX_BYTES = 4;
/** v4 flags bitmask: active side cannot spawn on this board opener turn. */
export const FLAG_SPAWN_LOCKED = 0x01;
/** v4 flags bitmask: same turn continues on fresh board after a mid-turn Necromancer kill. */
export const FLAG_POST_RESET_SAME_TURN = 0x02;
const FLAG_VALID_MASK = FLAG_SPAWN_LOCKED | FLAG_POST_RESET_SAME_TURN;
/** Default board points required to win a match (single-board mode). */
export const DEFAULT_POINTS_TO_WIN = 1;
/** Starting reinforcements per side on Turn 0 and after any board reset (`+1 Zombie`). */
export const START_REINFORCEMENTS: readonly number[] = [1, 0, 0, 0, 0];
/** Wire payload for `MinionsMove::Resign` (`[6]`, hex `"06"`). */
export const MOVE_RESIGN_TAG = 6;
/** Wire payload tag for `MinionsMove::Exile` (`[7, at]`, 2 bytes). */
export const MOVE_EXILE_TAG = 7;

/** Encode a `Resign` move (`[6]`, 1 byte). */
export function encodeResignMove(): Uint8Array {
  return new Uint8Array([MOVE_RESIGN_TAG]);
}

/** Encode an `Exile` move (`[7, at]`, 2 bytes). */
export function encodeExileMove(at: number): Uint8Array {
  return new Uint8Array([MOVE_EXILE_TAG, at]);
}

/** Legacy (v1) wire size (no map suffix; standard map & default turnCap=30 implied). */
export function legacyStateBytes(n: number): number {
  return 2 * n * n + 4 + 2 * BUYABLE.length + 2 * ADJ_WINDOW + 1 + 1 + 2 + 4 + 1;
}
/** v2 wire size (with map suffix, before v3 turnCap suffix; default turnCap=30 implied). */
export function v2StateBytes(n: number): number {
  return legacyStateBytes(n) + MAP_SUFFIX_BYTES;
}
/** v3 wire size (with map + turnCap suffix, before v4 multi-point suffix). */
export function v3StateBytes(n: number): number {
  return v2StateBytes(n) + TURN_CAP_BYTES;
}
/** Current (v4) wire size of an encoded state for an `n`×`n` board (game::STATE_BYTES). */
export function stateBytes(n: number): number {
  return v3StateBytes(n) + MP_SUFFIX_BYTES;
}
export const STATE_BYTES_7_LEGACY = 133;
export const STATE_BYTES_7_V2 = 165;
export const STATE_BYTES_7_V3 = 167;
export const STATE_BYTES_7 = 171;
export const STATE_BYTES_10_LEGACY = 235;
export const STATE_BYTES_10_V2 = 267;
export const STATE_BYTES_10_V3 = 269;
export const STATE_BYTES_10 = 273;

/** Byte offsets of each field of an encoded state. */
export interface StateOffsets {
  cells: number;
  pstate: number;
  money: number;
  reinf: number;
  nwHist: number;
  side: number;
  phase: number;
  turn: number;
  ply: number;
  winner: number;
  graveyards: number;
  water: number;
  turnCap: number;
  scores: number;
  pointsToWin: number;
  flags: number;
  legacyTotal: number;
  v2Total: number;
  v3Total: number;
  total: number;
}

export function stateOffsets(n: BoardSize): StateOffsets {
  const cells = n * n;
  const money = 2 * cells;
  const reinf = money + 4;
  const nwHist = reinf + 2 * BUYABLE.length;
  const side = nwHist + 2 * ADJ_WINDOW;
  const legacyTotal = side + 9;
  const v2Total = legacyTotal + MAP_SUFFIX_BYTES;
  const v3Total = v2Total + TURN_CAP_BYTES;
  return {
    cells: 0,
    pstate: cells,
    money,
    reinf,
    nwHist,
    side,
    phase: side + 1,
    turn: side + 2,
    ply: side + 4,
    winner: side + 8,
    graveyards: legacyTotal,
    water: legacyTotal + MAP_MASK_BYTES,
    turnCap: v2Total,
    scores: v3Total,
    pointsToWin: v3Total + 2,
    flags: v3Total + 3,
    legacyTotal,
    v2Total,
    v3Total,
    total: v3Total + MP_SUFFIX_BYTES,
  };
}

// ── hex ─────────────────────────────────────────────────────────────────────

/** Hex string to bytes. Whitespace is ignored; anything else that is not an
 *  even run of hex digits throws. */
export function hexToBytes(hex: string): Uint8Array {
  const s = hex.replace(/\s+/g, "");
  if (s.length % 2 !== 0) throw new Error(`hexToBytes: odd number of hex digits (${s.length})`);
  const bad = /[^0-9a-fA-F]/.exec(s);
  if (bad) throw new Error(`hexToBytes: invalid hex character ${JSON.stringify(bad[0])} at offset ${bad.index}`);
  const out = new Uint8Array(s.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(s.substr(2 * i, 2), 16);
  return out;
}

export function bytesToHex(bytes: Uint8Array): string {
  let s = "";
  for (const b of bytes) s += b.toString(16).padStart(2, "0");
  return s;
}

/** Board size from an encoded state's length (v1 legacy, v2, v3, or v4), or null for any other length. */
export function detectBoardSize(byteLen: number): BoardSize | null {
  if (
    byteLen === STATE_BYTES_7 ||
    byteLen === STATE_BYTES_7_V3 ||
    byteLen === STATE_BYTES_7_V2 ||
    byteLen === STATE_BYTES_7_LEGACY
  ) {
    return 7;
  }
  if (
    byteLen === STATE_BYTES_10 ||
    byteLen === STATE_BYTES_10_V3 ||
    byteLen === STATE_BYTES_10_V2 ||
    byteLen === STATE_BYTES_10_LEGACY
  ) {
    return 10;
  }
  return null;
}

/** Bitmask (u128 BigInt) helpers for dynamic graveyard / water masks. */
export function maskFromCells(cells: Iterable<number>): bigint {
  let mask = 0n;
  for (const c of cells) mask |= 1n << BigInt(c);
  return mask;
}

export function cellsFromMask(mask: bigint, numCells: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < numCells; i++) {
    if (((mask >> BigInt(i)) & 1n) !== 0n) out.push(i);
  }
  return out;
}

function maskToBoolArray(mask: bigint, numCells: number): boolean[] {
  const out = new Array<boolean>(numCells).fill(false);
  for (let i = 0; i < numCells; i++) {
    if (((mask >> BigInt(i)) & 1n) !== 0n) out[i] = true;
  }
  return out;
}

function readU128LE(dv: DataView, offset: number): bigint {
  const w0 = BigInt(dv.getUint32(offset, true));
  const w1 = BigInt(dv.getUint32(offset + 4, true));
  const w2 = BigInt(dv.getUint32(offset + 8, true));
  const w3 = BigInt(dv.getUint32(offset + 12, true));
  return w0 | (w1 << 32n) | (w2 << 64n) | (w3 << 96n);
}

function writeU128LE(dv: DataView, offset: number, mask: bigint): void {
  const m32 = 0xffffffffn;
  dv.setUint32(offset, Number(mask & m32), true);
  dv.setUint32(offset + 4, Number((mask >> 32n) & m32), true);
  dv.setUint32(offset + 8, Number((mask >> 64n) & m32), true);
  dv.setUint32(offset + 12, Number((mask >> 96n) & m32), true);
}

// ── board spec ──────────────────────────────────────────────────────────────

/** map::GRAVEYARD_XY per size (standard default map). */
const DEFAULT_GRAVEYARD_XY: Record<BoardSize, [number, number][]> = {
  7: [[1, 4], [5, 2], [4, 1], [2, 5], [0, 3], [6, 3]],
  10: [[4, 4], [5, 5], [2, 6], [7, 3], [6, 2], [3, 7], [0, 4], [9, 5], [4, 0], [5, 9]],
};
/** map::GRAVEYARDS_TO_WIN per size. */
const GRAVEYARDS_TO_WIN: Record<BoardSize, number> = { 7: 4, 10: 8 };
/** map::NECRO_START per size, as (x, y). */
const NECRO_START_XY: Record<BoardSize, [[number, number], [number, number]]> = {
  7: [[1, 1], [5, 5]],
  10: [[2, 2], [7, 7]],
};
const DIRS: [number, number][] = [[-1, 0], [-1, 1], [0, 1], [1, 0], [1, -1], [0, -1]];
const FILES = "abcdefghij";

/** Hex radius of the SVG layout (Board.tsx). */
export const HEX_R = 21;
/** Flat-to-flat height of one hex. */
export const HEX_H = Math.sqrt(3) * HEX_R;
/** SVG padding. */
export const HEX_PAD = 10;
/** Flat-top hexagon corners around (0, 0), for `<polygon points>`. */
export const HEX_POINTS = Array.from({ length: 6 }, (_, k) => {
  const a = (Math.PI / 180) * 60 * k;
  return `${(HEX_R * Math.cos(a)).toFixed(2)},${(HEX_R * Math.sin(a)).toFixed(2)}`;
}).join(" ");

export interface BoardSpec {
  n: BoardSize;
  /** n*n. */
  cells: number;
  /** Valid-cell bitmask: `(1n << BigInt(cells)) - 1n`. */
  fullMask: bigint;
  /** Encoded v4 state length (171 for 7×7, 273 for 10×10). */
  stateBytes: number;
  /** v3 encoded state length (167 for 7×7, 269 for 10×10). */
  v3StateBytes: number;
  /** v2 encoded state length (165 for 7×7, 267 for 10×10). */
  v2StateBytes: number;
  /** Legacy (v1) encoded state length (133 for 7×7, 235 for 10×10). */
  legacyStateBytes: number;
  offsets: StateOffsets;
  /** Standard-map graveyard coordinates (fallback only; live boards use `d.isGraveyard`). */
  defaultGraveyardXy: readonly [number, number][];
  /** Standard-map graveyard cell indices in ascending cell order. */
  defaultGraveyardCells: readonly number[];
  /** Standard-map graveyard bitmask. */
  defaultGraveyardMask: bigint;
  /** Standard-map graveyard lookup (fallback only; live boards use `d.isGraveyard`). */
  defaultIsGraveyard: readonly boolean[];
  graveyardsToWin: number;
  /** In-bounds neighbours of each cell, in DIRS order (rim cells have fewer). */
  neighbors: number[][];
  /** Necromancer start cells, [yellow, blue]. */
  necroStart: [number, number];
  cellX(i: number): number;
  cellY(i: number): number;
  /** (x, y) to index; -1 when off the board. */
  cellIdx(x: number, y: number): number;
  /** 180° rotational symmetry: `(x, y) -> (n-1-x, n-1-y)` = `cells - 1 - i`. */
  rotCell(i: number): number;
  /** Necromancer-axis reflection: `(x, y) -> (n-1-y, n-1-x)`. */
  reflectNecro(i: number): number;
  /** 0-based engine name (`map::cell_name`): `a0`, ..., `g6` / `j9`. `??` off the board. */
  cellName(i: number): string;
  /** Inverse of `cellName`; null when malformed or off this board. */
  parseCell(s: string): number | null;
  hexDist(a: number, b: number): number;
  // SVG projection (flat-top, +x up-right, +y straight up), as in Board.tsx.
  R: number;
  hexH: number;
  pad: number;
  /** Half-height steps spanned by the rhombus: (n-1)/2 + (n-1). */
  vSpan: number;
  svgW: number;
  svgH: number;
  hexPoints: string;
  px(i: number): number;
  py(i: number): number;
}

const SPECS = new Map<BoardSize, BoardSpec>();

function buildSpec(n: BoardSize): BoardSpec {
  const cells = n * n;
  const fullMask = (1n << BigInt(cells)) - 1n;
  const cellX = (i: number) => i % n;
  const cellY = (i: number) => Math.floor(i / n);
  const inBounds = (x: number, y: number) => x >= 0 && x < n && y >= 0 && y < n;
  const cellIdx = (x: number, y: number) => (inBounds(x, y) ? y * n + x : -1);
  const rotCell = (i: number) => cells - 1 - i;
  const reflectNecro = (i: number) => (n - 1 - cellX(i)) * n + (n - 1 - cellY(i));
  const hexDist = (a: number, b: number) => {
    const dx = cellX(a) - cellX(b);
    const dy = cellY(a) - cellY(b);
    return Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dx + dy));
  };
  const neighbors = Array.from({ length: cells }, (_, i) => {
    const out: number[] = [];
    for (const [dx, dy] of DIRS) {
      const x = cellX(i) + dx;
      const y = cellY(i) + dy;
      if (inBounds(x, y)) out.push(y * n + x);
    }
    return out;
  });
  const defaultGraveyardXy = DEFAULT_GRAVEYARD_XY[n];
  const defaultGraveyardMask = maskFromCells(defaultGraveyardXy.map(([x, y]) => y * n + x));
  const defaultGraveyardCells = cellsFromMask(defaultGraveyardMask, cells);
  const defaultIsGraveyard = maskToBoolArray(defaultGraveyardMask, cells);
  const [s0, s1] = NECRO_START_XY[n];
  const vSpan = (n - 1) / 2 + (n - 1);
  const names = Array.from({ length: cells }, (_, i) => `${FILES[cellX(i)]}${cellY(i)}`);
  return {
    n,
    cells,
    fullMask,
    stateBytes: stateBytes(n),
    v3StateBytes: v3StateBytes(n),
    v2StateBytes: v2StateBytes(n),
    legacyStateBytes: legacyStateBytes(n),
    offsets: stateOffsets(n),
    defaultGraveyardXy,
    defaultGraveyardCells,
    defaultGraveyardMask,
    defaultIsGraveyard,
    graveyardsToWin: GRAVEYARDS_TO_WIN[n],
    neighbors,
    necroStart: [s0[1] * n + s0[0], s1[1] * n + s1[0]],
    cellX,
    cellY,
    cellIdx,
    rotCell,
    reflectNecro,
    cellName: (i) => (Number.isInteger(i) && i >= 0 && i < cells ? names[i] : "??"),
    parseCell: (s) => {
      const m = /^([a-j])(\d)$/.exec(s.trim());
      if (!m) return null;
      const x = m[1].charCodeAt(0) - 97;
      const y = Number(m[2]);
      return inBounds(x, y) ? y * n + x : null;
    },
    hexDist,
    R: HEX_R,
    hexH: HEX_H,
    pad: HEX_PAD,
    vSpan,
    svgW: HEX_PAD * 2 + 2 * HEX_R + 1.5 * HEX_R * (n - 1),
    svgH: HEX_PAD * 2 + HEX_H * (vSpan + 1),
    hexPoints: HEX_POINTS,
    px: (i) => HEX_PAD + HEX_R + 1.5 * HEX_R * cellX(i),
    py: (i) => HEX_PAD + HEX_H / 2 + HEX_H * (vSpan - (cellX(i) / 2 + cellY(i))),
  };
}

/** The (memoized) geometry and constants of an `n`×`n` board. */
export function getBoardSpec(n: BoardSize): BoardSpec {
  let s = SPECS.get(n);
  if (!s) {
    if (n !== 7 && n !== 10) throw new Error(`getBoardSpec: unsupported board size ${String(n)}`);
    s = buildSpec(n);
    SPECS.set(n, s);
  }
  return s;
}

// ── decoding ────────────────────────────────────────────────────────────────

export interface DecodedBoard {
  n: BoardSize;
  spec: BoardSpec;
  cells: Uint8Array;
  pstate: Uint8Array;
  money: [number, number];
  /** Per side, indexed by reinforcement slot (= BUYABLE index: Z, K, R, W, G). */
  reinforcements: [number[], number[]];
  /** Net worth yellow minus blue at the end of each of the last ADJ_WINDOW turns, oldest first. */
  nwHist: number[];
  side: number;
  phase: number;
  turn: number;
  ply: number;
  /** 0 in progress, 1 yellow won, 2 blue won, 3 draw. */
  winner: number;
  /** Turn adjudication cap (`0` = No turn cap / unlimited; `> 0` = adjudicate when `winner === 0 && turn >= turnCap`; default `MAX_TURNS = 30`). */
  turnCap: number;
  /** Board points scored by `[yellow, blue]`. */
  scores: [number, number];
  /** Board points required to win the match (`>= 1`, default `1`). */
  pointsToWin: number;
  /** True when the active side cannot spawn on this turn (Turn 0 or fresh post-reset board opener). */
  spawnLocked: boolean;
  /** True during Phase B of a mid-turn Necromancer-kill reset (same turn continues on fresh board; Resign blocked). */
  postResetSameTurn: boolean;
  /** Bitmask (u128) of graveyards on this board. */
  graveyardMask: bigint;
  /** Bitmask (u128) of water hexes on this board (Step 2 forward-compat; 0n in Step 1). */
  waterMask: bigint;
  /** Per-cell graveyard lookup (derived from `graveyardMask`). */
  isGraveyard: readonly boolean[];
  /** Graveyard cell indices in ascending order (derived from `graveyardMask`). */
  graveyardCells: readonly number[];
  /** Per-cell water lookup (derived from `waterMask`). */
  isWater: readonly boolean[];
  /** Water cell indices in ascending order (derived from `waterMask`). */
  waterCells: readonly number[];
}

export function isGraveyard(d: DecodedBoard, cell: number): boolean {
  return !!d.isGraveyard[cell];
}

export function boardGraveyardCells(d: DecodedBoard): readonly number[] {
  return d.graveyardCells;
}

export function isWater(d: DecodedBoard, cell: number): boolean {
  return !!d.isWater[cell];
}

export function boardWaterCells(d: DecodedBoard): readonly number[] {
  return d.waterCells;
}

/** Decode an encoded state (bytes or hex, v1 legacy, v2, v3, or v4). Throws a
 *  descriptive Error on malformed payloads, out-of-bounds map masks,
 *  graveyard/water overlap, invalid v4 score/flag bytes, or non-flying units
 *  standing on water hexes (flyers K, G may occupy water). */
export function decodeBoard(input: Uint8Array | string): DecodedBoard {
  const p = typeof input === "string" ? hexToBytes(input) : input;
  const n = detectBoardSize(p.length);
  if (n === null) {
    throw new Error(
      `minions state: expected ${STATE_BYTES_7_LEGACY}/${STATE_BYTES_7_V2}/${STATE_BYTES_7_V3}/${STATE_BYTES_7} (7×7) or ${STATE_BYTES_10_LEGACY}/${STATE_BYTES_10_V2}/${STATE_BYTES_10_V3}/${STATE_BYTES_10} (10×10) bytes, got ${p.length}`,
    );
  }
  const spec = getBoardSpec(n);
  const o = spec.offsets;
  const dv = new DataView(p.buffer, p.byteOffset, p.byteLength);
  const cells = p.slice(0, spec.cells);
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] > MAX_CELL_BYTE) {
      throw new Error(`minions state: bad cell byte ${cells[i]} at ${spec.cellName(i)} (max ${MAX_CELL_BYTE})`);
    }
  }
  const side = p[o.side];
  const phase = p[o.phase];
  const turn = dv.getUint16(o.turn, true);
  const winner = p[o.winner];
  if (side > 1) throw new Error(`minions state: bad side byte ${side}`);
  if (phase > PHASE_SPAWN) throw new Error(`minions state: bad phase byte ${phase}`);
  if (winner > 3) throw new Error(`minions state: bad winner byte ${winner}`);

  let graveyardMask: bigint;
  let waterMask: bigint;
  let isGy: readonly boolean[];
  let gyCells: readonly number[];
  let isWt: readonly boolean[];
  let wtCells: readonly number[];
  let turnCap: number;
  let scores: [number, number] = [0, 0];
  let pointsToWin = DEFAULT_POINTS_TO_WIN;
  let spawnLocked = turn === 0;
  let postResetSameTurn = false;
  if (p.length === o.legacyTotal) {
    graveyardMask = spec.defaultGraveyardMask;
    waterMask = 0n;
    isGy = spec.defaultIsGraveyard;
    gyCells = spec.defaultGraveyardCells;
    isWt = maskToBoolArray(0n, spec.cells);
    wtCells = [];
    turnCap = MAX_TURNS;
  } else {
    graveyardMask = readU128LE(dv, o.graveyards);
    waterMask = readU128LE(dv, o.water);
    if ((graveyardMask & ~spec.fullMask) !== 0n) {
      throw new Error("minions state: graveyard mask has out-of-bounds bits set");
    }
    if ((waterMask & ~spec.fullMask) !== 0n) {
      throw new Error("minions state: water mask has out-of-bounds bits set");
    }
    if ((graveyardMask & waterMask) !== 0n) {
      throw new Error("minions state: graveyard and water masks overlap");
    }
    if (graveyardMask === spec.defaultGraveyardMask) {
      isGy = spec.defaultIsGraveyard;
      gyCells = spec.defaultGraveyardCells;
    } else {
      isGy = maskToBoolArray(graveyardMask, spec.cells);
      gyCells = cellsFromMask(graveyardMask, spec.cells);
    }
    isWt = maskToBoolArray(waterMask, spec.cells);
    wtCells = waterMask === 0n ? [] : cellsFromMask(waterMask, spec.cells);
    if (waterMask !== 0n) {
      for (const i of wtCells) {
        const c = cells[i];
        if (c !== 0 && !UNITS[pieceUnit(c)].flying) {
          throw new Error(
            `minions state: non-flying ${UNITS[pieceUnit(c)].name} cannot stand on water at ${spec.cellName(i)}`,
          );
        }
      }
    }
    turnCap = p.length >= o.v3Total ? dv.getUint16(o.turnCap, true) : MAX_TURNS;
    if (p.length === o.total) {
      const s0 = p[o.scores];
      const s1 = p[o.scores + 1];
      const ptw = p[o.pointsToWin];
      const flags = p[o.flags];
      if (ptw < 1) {
        throw new Error(`minions state: invalid points_to_win ${ptw} (must be >= 1)`);
      }
      if (s0 > ptw || s1 > ptw) {
        throw new Error(`minions state: invalid scores [${s0}, ${s1}] for points_to_win ${ptw}`);
      }
      if ((flags & ~FLAG_VALID_MASK) !== 0) {
        throw new Error(`minions state: invalid v4 flags byte 0x${flags.toString(16)}`);
      }
      scores = [s0, s1];
      pointsToWin = ptw;
      spawnLocked = (flags & FLAG_SPAWN_LOCKED) !== 0;
      postResetSameTurn = (flags & FLAG_POST_RESET_SAME_TURN) !== 0;
    }
  }

  const k = BUYABLE.length;
  const nwHist: number[] = [];
  for (let j = 0; j < ADJ_WINDOW; j++) nwHist.push(dv.getInt16(o.nwHist + 2 * j, true));
  return {
    n,
    spec,
    cells,
    pstate: p.slice(o.pstate, o.pstate + spec.cells),
    money: [dv.getUint16(o.money, true), dv.getUint16(o.money + 2, true)],
    reinforcements: [Array.from(p.subarray(o.reinf, o.reinf + k)), Array.from(p.subarray(o.reinf + k, o.reinf + 2 * k))],
    nwHist,
    side,
    phase,
    turn,
    ply: dv.getUint32(o.ply, true),
    winner,
    turnCap,
    scores,
    pointsToWin,
    spawnLocked,
    postResetSameTurn,
    graveyardMask,
    waterMask,
    isGraveyard: isGy,
    graveyardCells: gyCells,
    isWater: isWt,
    waterCells: wtCells,
  };
}

/** `decodeBoard`, or null for a missing or invalid payload. */
export function tryDecodeBoard(input: Uint8Array | string | null | undefined): DecodedBoard | null {
  if (input == null) return null;
  try {
    return decodeBoard(input);
  } catch {
    return null;
  }
}

/** True when `raw` is a clean hex string representing a valid v1, v2, v3, or v4 Minions state. */
export function isValidStateHex(raw: string): boolean {
  if (!raw || !/^[0-9a-fA-F]+$/.test(raw)) return false;
  return tryDecodeBoard(raw) !== null;
}

/** Compare two encoded state hex strings (v1, v2, v3, or v4) ignoring only the
 *  4-byte `ply` field, while requiring matching board size, pieces, scalars,
 *  turnCap, multi-point scores/flags, graveyards, and water. Returns false if
 *  either string is not a valid state. */
export function sameBoardIgnoringPly(aHex: string, bHex: string): boolean {
  const a = tryDecodeBoard(aHex);
  const b = tryDecodeBoard(bHex);
  if (!a || !b || a.n !== b.n) return false;
  if (
    a.side !== b.side ||
    a.phase !== b.phase ||
    a.turn !== b.turn ||
    a.winner !== b.winner ||
    a.turnCap !== b.turnCap ||
    a.scores[0] !== b.scores[0] ||
    a.scores[1] !== b.scores[1] ||
    a.pointsToWin !== b.pointsToWin ||
    a.spawnLocked !== b.spawnLocked ||
    a.postResetSameTurn !== b.postResetSameTurn ||
    a.money[0] !== b.money[0] ||
    a.money[1] !== b.money[1] ||
    a.graveyardMask !== b.graveyardMask ||
    a.waterMask !== b.waterMask
  ) {
    return false;
  }
  for (let i = 0; i < a.spec.cells; i++) {
    if (a.cells[i] !== b.cells[i] || a.pstate[i] !== b.pstate[i]) return false;
  }
  for (let s = 0; s < 2; s++) {
    for (let k = 0; k < BUYABLE.length; k++) {
      if (a.reinforcements[s][k] !== b.reinforcements[s][k]) return false;
    }
  }
  for (let j = 0; j < ADJ_WINDOW; j++) {
    if (a.nwHist[j] !== b.nwHist[j]) return false;
  }
  return true;
}

/** Encode back to the v4 wire format (`171B` for 7×7, `273B` for 10×10). */
export function encodeBoard(d: DecodedBoard): Uint8Array {
  const o = d.spec.offsets;
  const p = new Uint8Array(o.total);
  const dv = new DataView(p.buffer);
  p.set(d.cells, 0);
  p.set(d.pstate, o.pstate);
  dv.setUint16(o.money, d.money[0], true);
  dv.setUint16(o.money + 2, d.money[1], true);
  p.set(d.reinforcements[0], o.reinf);
  p.set(d.reinforcements[1], o.reinf + BUYABLE.length);
  for (let j = 0; j < ADJ_WINDOW; j++) dv.setInt16(o.nwHist + 2 * j, d.nwHist[j] ?? 0, true);
  p[o.side] = d.side;
  p[o.phase] = d.phase;
  dv.setUint16(o.turn, d.turn, true);
  dv.setUint32(o.ply, d.ply, true);
  p[o.winner] = d.winner;
  writeU128LE(dv, o.graveyards, d.graveyardMask);
  writeU128LE(dv, o.water, d.waterMask);
  const turnCap = Math.max(0, Math.min(65535, Math.trunc(d.turnCap ?? MAX_TURNS)));
  dv.setUint16(o.turnCap, turnCap, true);
  const ptw = Math.max(1, Math.min(255, Math.trunc(d.pointsToWin ?? DEFAULT_POINTS_TO_WIN)));
  const s0 = Math.max(0, Math.min(ptw, Math.trunc(d.scores?.[0] ?? 0)));
  const s1 = Math.max(0, Math.min(ptw, Math.trunc(d.scores?.[1] ?? 0)));
  const spawnLocked = d.spawnLocked ?? d.turn === 0;
  const postResetSameTurn = d.postResetSameTurn ?? false;
  p[o.scores] = s0;
  p[o.scores + 1] = s1;
  p[o.pointsToWin] = ptw;
  p[o.flags] = (spawnLocked ? FLAG_SPAWN_LOCKED : 0) | (postResetSameTurn ? FLAG_POST_RESET_SAME_TURN : 0);
  return p;
}

const GS_CACHE = new WeakMap<GameState, DecodedBoard>();

/** `decodeBoard(st.payload)`, cached per GameState object. Throws like `decodeBoard`. */
export function decodeGameState(st: GameState): DecodedBoard {
  let d = GS_CACHE.get(st);
  if (!d) {
    d = decodeBoard(st.payload);
    GS_CACHE.set(st, d);
  }
  return d;
}

// ── pieces ──────────────────────────────────────────────────────────────────

export const MOVED = 1;
export const ATTACKED = 2;
export const EXHAUSTED = 4;

/** Owner of a non-zero cell byte. */
export const pieceSide = (c: number) => Math.floor((c - 1) / NUM_UNITS);
/** Unit index of a non-zero cell byte. */
export const pieceUnit = (c: number) => (c - 1) % NUM_UNITS;
/** Cell byte for `side`'s `unit` (game::encode_cell). */
export const encodeCell = (side: number, unit: number) => 1 + unit + NUM_UNITS * side;
export const hasMoved = (p: number) => (p & MOVED) !== 0;
export const hasAttacked = (p: number) => (p & ATTACKED) !== 0;
export const isExhausted = (p: number) => (p & EXHAUSTED) !== 0;
export const damageOf = (p: number) => (p >> 3) & 7;
/** Defense left on the piece `c` with state `p` (0 for an empty cell). */
export function remainingHp(c: number, p: number): number {
  if (c === 0) return 0;
  return UNITS[pieceUnit(c)].defense - damageOf(p);
}

/** The unit def on cell `i`, or null when empty. */
export function unitAt(d: DecodedBoard, i: number): UnitDef | null {
  const c = d.cells[i];
  return c ? UNITS[pieceUnit(c)] : null;
}

/** game::can_move_piece: not moved, attacked or exhausted. */
export function canMovePiece(d: DecodedBoard, i: number): boolean {
  return d.cells[i] !== 0 && (d.pstate[i] & (MOVED | ATTACKED | EXHAUSTED)) === 0;
}

/** game::can_attack_piece: not attacked or exhausted, and not a lumbering unit that moved. */
export function canAttackPiece(d: DecodedBoard, i: number): boolean {
  const c = d.cells[i];
  if (c === 0) return false;
  const p = d.pstate[i];
  if (isExhausted(p) || hasAttacked(p)) return false;
  return !(UNITS[pieceUnit(c)].lumbering && hasMoved(p));
}

/** game::can_exile_piece: non-terminal board and friendly non-Necromancer minion.
 *  Valid in both `PHASE_ATTACK` and `PHASE_SPAWN`, regardless of readiness flags,
 *  `spawnLocked`, or `postResetSameTurn`. */
export function canExilePiece(d: DecodedBoard, cell: number): boolean {
  if (d.winner !== 0 || !Number.isInteger(cell) || cell < 0 || cell >= d.spec.cells) return false;
  const c = d.cells[cell];
  if (c === 0 || pieceSide(c) !== d.side) return false;
  return !UNITS[pieceUnit(c)].necromancer;
}

export function graveyardsHeld(d: DecodedBoard, side: number): number {
  let k = 0;
  for (const g of d.graveyardCells) if (d.cells[g] !== 0 && pieceSide(d.cells[g]) === side) k++;
  return k;
}

/** game::net_worth: gold plus every owned unit at cost, on the board and in reinforcements. */
export function netWorth(d: DecodedBoard, side: number): number {
  return d.money[side] + boardValue(d, side) + reinfValue(d, side);
}

function boardValue(d: DecodedBoard, side: number): number {
  let t = 0;
  for (const c of d.cells) if (c !== 0 && pieceSide(c) === side) t += UNITS[pieceUnit(c)].cost;
  return t;
}

function reinfValue(d: DecodedBoard, side: number): number {
  return d.reinforcements[side].reduce((t, k, slot) => t + k * UNITS[BUYABLE[slot]].cost, 0);
}

// ── tactics ─────────────────────────────────────────────────────────────────

export interface TacticOpts {
  /** Treat the unit as fresh (not moved / attacked / exhausted): for enemy,
   *  historical or replayed units whose turn state does not apply. */
  ignoreSpent?: boolean;
}

/** Cells reached by the unit on `from` within its speed through empty or
 *  friendly non-water cells (anything, if flying), excluding `from`
 *  (bitboard::reachable with game.rs's pass mask). */
function reach(d: DecodedBoard, from: number): number[] {
  const c = d.cells[from];
  if (c === 0) return [];
  const side = pieceSide(c);
  const u = UNITS[pieceUnit(c)];
  const seen = new Uint8Array(d.spec.cells);
  seen[from] = 1;
  let frontier = [from];
  const out: number[] = [];
  for (let step = 0; step < u.speed && frontier.length; step++) {
    const next: number[] = [];
    for (const cur of frontier) {
      for (const nb of d.spec.neighbors[cur]) {
        if (seen[nb]) continue;
        if (!u.flying && d.isWater[nb]) continue;
        const occ = d.cells[nb];
        if (occ !== 0 && !u.flying && pieceSide(occ) !== side) continue;
        seen[nb] = 1;
        out.push(nb);
        next.push(nb);
      }
    }
    frontier = next;
  }
  return out;
}

/** Empty cells the unit on `from` may move to (enemies block unless flying).
 *  Empty when it may not move, unless `ignoreSpent`. Lowest cell first. */
export function moveTargets(d: DecodedBoard, from: number, opts?: TacticOpts): number[] {
  if (d.cells[from] === 0) return [];
  if (!opts?.ignoreSpent && !canMovePiece(d, from)) return [];
  return reach(d, from).filter((i) => d.cells[i] === 0).sort((a, b) => a - b);
}

/** Friendly pieces free to move that the piece on `from` reaches within its
 *  speed: the next steps of a cyclic move (game::cycle_edges). */
export function ringTargets(d: DecodedBoard, from: number, opts?: TacticOpts): number[] {
  const c = d.cells[from];
  if (c === 0) return [];
  if (!opts?.ignoreSpent && !canMovePiece(d, from)) return [];
  const side = pieceSide(c);
  return reach(d, from)
    .filter((i) => d.cells[i] !== 0 && pieceSide(d.cells[i]) === side && canMovePiece(d, i))
    .sort((a, b) => a - b);
}

/** Enemy cells the unit on `from` may attack right now (game::attack_targets). */
export function attackTargets(d: DecodedBoard, from: number, opts?: TacticOpts): number[] {
  const c = d.cells[from];
  if (c === 0) return [];
  if (!opts?.ignoreSpent && !canAttackPiece(d, from)) return [];
  const side = pieceSide(c);
  const range = UNITS[pieceUnit(c)].range;
  const out: number[] = [];
  for (let i = 0; i < d.spec.cells; i++) {
    const t = d.cells[i];
    if (t !== 0 && pieceSide(t) !== side && d.spec.hexDist(from, i) <= range) out.push(i);
  }
  return out;
}

/** BFS shortest legal hex-by-hex path `[from, ..., to]` respecting unit speed,
 *  water passability, friendly passability, flying enemy passability, and an
 *  empty destination. Returns `null` when `from` cannot legally move to `to`. */
export function shortestMovePath(d: DecodedBoard, from: number, to: number, opts?: TacticOpts): number[] | null {
  const nCells = d.spec.cells;
  if (from < 0 || from >= nCells || to < 0 || to >= nCells || from === to) return null;
  const c = d.cells[from];
  if (c === 0 || d.cells[to] !== 0) return null;
  if (!opts?.ignoreSpent && !canMovePiece(d, from)) return null;
  const side = pieceSide(c);
  const u = UNITS[pieceUnit(c)];
  if (u.speed <= 0) return null;
  if (!u.flying && d.isWater[to]) return null;
  const seen = new Uint8Array(nCells);
  const parent = new Int32Array(nCells).fill(-1);
  seen[from] = 1;
  let frontier = [from];
  for (let step = 1; step <= u.speed && frontier.length > 0; step++) {
    const next: number[] = [];
    for (const cur of frontier) {
      for (const nb of d.spec.neighbors[cur]) {
        if (seen[nb]) continue;
        if (!u.flying && d.isWater[nb]) continue;
        const occ = d.cells[nb];
        if (occ !== 0 && !u.flying && pieceSide(occ) !== side) continue;
        seen[nb] = 1;
        parent[nb] = cur;
        if (nb === to) {
          const path: number[] = [];
          for (let k = to; k !== -1; k = parent[k]) path.push(k);
          path.reverse();
          return path;
        }
        next.push(nb);
      }
    }
    frontier = next;
  }
  return null;
}

/** For a non-lumbering movable unit at `from`, finds the minimum-step reachable
 *  empty destination cell `m` (`moveTargets(d, from)`) from which `target` is
 *  within attack range (`1 <= hexDist(m, target) <= def.range`). Ties at the
 *  same step count break by lowest cell index. Returns `null` if unreachable. */
export function minimalMovementAttackOrigin(
  d: DecodedBoard,
  from: number,
  target: number,
  opts?: TacticOpts,
): number | null {
  const nCells = d.spec.cells;
  if (from < 0 || from >= nCells || target < 0 || target >= nCells || from === target) return null;
  const c = d.cells[from];
  if (c === 0) return null;
  const u = UNITS[pieceUnit(c)];
  if (u.lumbering || u.range <= 0 || u.speed <= 0) return null;
  if (!opts?.ignoreSpent && (!canMovePiece(d, from) || !canAttackPiece(d, from))) return null;
  const side = pieceSide(c);
  const tgt = d.cells[target];
  if (tgt !== 0 && pieceSide(tgt) === side) return null;
  const seen = new Uint8Array(nCells);
  seen[from] = 1;
  let frontier = [from];
  for (let step = 1; step <= u.speed && frontier.length > 0; step++) {
    const next: number[] = [];
    let best = -1;
    for (const cur of frontier) {
      for (const nb of d.spec.neighbors[cur]) {
        if (seen[nb]) continue;
        if (!u.flying && d.isWater[nb]) continue;
        const occ = d.cells[nb];
        if (occ !== 0 && !u.flying && pieceSide(occ) !== side) continue;
        seen[nb] = 1;
        next.push(nb);
        if (occ === 0) {
          const dist = d.spec.hexDist(nb, target);
          if (dist >= 1 && dist <= u.range && (best === -1 || nb < best)) {
            best = nb;
          }
        }
      }
    }
    if (best !== -1) return best;
    frontier = next;
  }
  return null;
}

/** Enemy cells NOT in immediate `attackTargets(d, from)` that ARE attackable
 *  after moving (i.e. `minimalMovementAttackOrigin(d, from, t) !== null`).
 *  Lowest cell index first. */
export function futureAttackTargets(d: DecodedBoard, from: number, opts?: TacticOpts): number[] {
  const nCells = d.spec.cells;
  if (from < 0 || from >= nCells) return [];
  const c = d.cells[from];
  if (c === 0) return [];
  const u = UNITS[pieceUnit(c)];
  if (u.lumbering || u.range <= 0 || u.speed <= 0) return [];
  if (!opts?.ignoreSpent && (!canMovePiece(d, from) || !canAttackPiece(d, from))) return [];
  const side = pieceSide(c);
  const immediate = new Set(attackTargets(d, from, opts));
  const destinations = moveTargets(d, from, opts);
  if (destinations.length === 0) return [];
  const out: number[] = [];
  for (let i = 0; i < nCells; i++) {
    const t = d.cells[i];
    if (t === 0 || pieceSide(t) === side || immediate.has(i)) continue;
    for (const m of destinations) {
      const dist = d.spec.hexDist(m, i);
      if (dist >= 1 && dist <= u.range) {
        out.push(i);
        break;
      }
    }
  }
  return out;
}

/** True when `a !== b`, both hold friendly movable units (`canMovePiece`), and
 *  `b` is in `ringTargets(d, a)` AND `a` is in `ringTargets(d, b)` — i.e. a
 *  valid 2-unit `Cycle([5, a, b])` swap. */
export function canSwapUnits(d: DecodedBoard, a: number, b: number): boolean {
  const nCells = d.spec.cells;
  if (a === b || a < 0 || b < 0 || a >= nCells || b >= nCells) return false;
  if (!canMovePiece(d, a) || !canMovePiece(d, b)) return false;
  if (pieceSide(d.cells[a]) !== pieceSide(d.cells[b])) return false;
  return ringTargets(d, a).includes(b) && ringTargets(d, b).includes(a);
}

/** Result of clicking a friendly unit while building a successive-selection cycle chain. */
export type CycleChainStep =
  | { kind: "execute"; cycle: number[] }
  | { kind: "select"; selected: number; chain: number[] }
  | { kind: "clear" };

/** Verify that `cycle` is a legal `MinionsMove::Cycle` (matching Rust `game::cycle_ok`):
 *  attack phase, `2..=MAX_CYCLE_LEN` distinct friendly movable cells, and each
 *  consecutive hop (including `last -> first`) in `ringTargets`. */
function isLegalCycle(d: DecodedBoard, cycle: readonly number[]): boolean {
  if (d.phase !== PHASE_ATTACK) return false;
  const len = cycle.length;
  if (len < 2 || len > MAX_CYCLE_LEN) return false;
  const nCells = d.spec.cells;
  const seen = new Set<number>();
  for (let k = 0; k < len; k++) {
    const cur = cycle[k];
    if (!Number.isInteger(cur) || cur < 0 || cur >= nCells || seen.has(cur)) return false;
    seen.add(cur);
    const byte = d.cells[cur];
    if (byte === 0 || pieceSide(byte) !== d.side || !canMovePiece(d, cur)) return false;
    const next = cycle[(k + 1) % len];
    if (!ringTargets(d, cur).includes(next)) return false;
  }
  return true;
}

/** Pure state machine for seamless successive-selection cyclic moves.
 *  Clicking friendly movable units in reachable order builds `chain` (`[A]`, `[A, B]`, ...).
 *  Clicking an earlier unit `c` already in `chain` that `chain[last]` can reach executes
 *  the closed suffix cycle `chain.slice(idx)` (`A -> B -> A` or `X -> A -> B -> A` -> `[A, B]`).
 *  Re-clicking `chain[last]` deselects (`"clear"`). Clicking an unreachable friendly unit
 *  starts a fresh selection (`[clicked]` if movable, `[]` if attack-only or spent exilable
 *  minion, `"clear"` if non-exilable spent Necromancer). */
export function advanceCycleChain(
  d: DecodedBoard,
  chain: readonly number[],
  clicked: number,
): CycleChainStep {
  if (d.phase !== PHASE_ATTACK) return { kind: "clear" };
  const nCells = d.spec.cells;
  if (!Number.isInteger(clicked) || clicked < 0 || clicked >= nCells) return { kind: "clear" };
  const c = d.cells[clicked];
  if (c === 0 || pieceSide(c) !== d.side) return { kind: "clear" };

  if (chain.length > 0 && clicked === chain[chain.length - 1]) {
    return { kind: "clear" };
  }

  if (chain.length > 0) {
    const last = chain[chain.length - 1];
    if (
      Number.isInteger(last) &&
      last >= 0 &&
      last < nCells &&
      d.cells[last] !== 0 &&
      pieceSide(d.cells[last]) === d.side &&
      ringTargets(d, last).includes(clicked)
    ) {
      const idx = chain.indexOf(clicked);
      if (idx >= 0) {
        const cycle = chain.slice(idx);
        if (isLegalCycle(d, cycle)) {
          return { kind: "execute", cycle };
        }
      } else {
        const next = [...chain, clicked].slice(-MAX_CYCLE_LEN);
        return { kind: "select", selected: clicked, chain: next };
      }
    }
  }

  if (canMovePiece(d, clicked) && UNITS[pieceUnit(c)].speed > 0) {
    return { kind: "select", selected: clicked, chain: [clicked] };
  }
  if (canAttackPiece(d, clicked)) {
    return { kind: "select", selected: clicked, chain: [] };
  }
  if (canExilePiece(d, clicked)) {
    return { kind: "select", selected: clicked, chain: [] };
  }
  return { kind: "clear" };
}

/** Map each closeable cell `c = chain[idx]` (`0 <= idx <= chain.length - 2`) reachable
 *  from `chain[last]` to the exact legal cycle `chain.slice(idx)` clicking `c` would execute.
 *  Always empty when `chain.length < 2` or outside `PHASE_ATTACK`. */
export function cycleClosers(d: DecodedBoard, chain: readonly number[]): Map<number, number[]> {
  const out = new Map<number, number[]>();
  if (d.phase !== PHASE_ATTACK || chain.length < 2) return out;
  const nCells = d.spec.cells;
  const last = chain[chain.length - 1];
  if (!Number.isInteger(last) || last < 0 || last >= nCells) return out;
  const lastByte = d.cells[last];
  if (lastByte === 0 || pieceSide(lastByte) !== d.side) return out;
  const lastTargets = new Set(ringTargets(d, last));
  if (lastTargets.size === 0) return out;
  const startIdx = Math.max(0, chain.length - MAX_CYCLE_LEN);
  for (let idx = startIdx; idx <= chain.length - 2; idx++) {
    const target = chain[idx];
    if (!lastTargets.has(target) || out.has(target)) continue;
    const cycle = chain.slice(idx);
    if (isLegalCycle(d, cycle)) {
      out.set(target, cycle);
    }
  }
  return out;
}

/** Every cell (empty or enemy-held, never friendly) the unit on `from` could
 *  strike this turn: from `from` itself, or, if it may still move and is not
 *  lumbering, from any cell it may move to first (enemies block the walk
 *  unless flying). Empty if it may not attack, unless `ignoreSpent`. */
export function threatCells(d: DecodedBoard, from: number, opts?: TacticOpts): number[] {
  const c = d.cells[from];
  if (c === 0) return [];
  const fresh = !!opts?.ignoreSpent;
  if (!fresh && !canAttackPiece(d, from)) return [];
  const side = pieceSide(c);
  const u = UNITS[pieceUnit(c)];
  if (u.range <= 0) return [];
  const origins = [from];
  if (!u.lumbering && (fresh || canMovePiece(d, from))) origins.push(...moveTargets(d, from, opts));
  const hit = new Uint8Array(d.spec.cells);
  for (const o of origins) {
    for (let i = 0; i < d.spec.cells; i++) {
      if (hit[i] || i === from) continue;
      const dist = d.spec.hexDist(o, i);
      if (dist < 1 || dist > u.range) continue;
      const t = d.cells[i];
      if (t !== 0 && pieceSide(t) === side) continue;
      hit[i] = 1;
    }
  }
  const out: number[] = [];
  for (let i = 0; i < d.spec.cells; i++) if (hit[i]) out.push(i);
  return out;
}

/** Empty cells next to one of `side`'s spawners that did not itself spawn
 *  this turn (game::spawn_bb: no spawn chaining). When `unit` is provided and
 *  is non-flying, water hexes are excluded (flyers K, G may spawn on water). */
export function spawnCells(d: DecodedBoard, side: number, unit?: number | null): number[] {
  const allowWater = unit == null || !!UNITS[unit]?.flying;
  const seen = new Uint8Array(d.spec.cells);
  for (let i = 0; i < d.spec.cells; i++) {
    const c = d.cells[i];
    if (c === 0 || pieceSide(c) !== side || !UNITS[pieceUnit(c)].spawn || isExhausted(d.pstate[i])) continue;
    for (const nb of d.spec.neighbors[i]) {
      if (d.cells[nb] === 0 && (allowWater || !d.isWater[nb])) seen[nb] = 1;
    }
  }
  const out: number[] = [];
  for (let i = 0; i < d.spec.cells; i++) if (seen[i]) out.push(i);
  return out;
}

/** steps::could_attack: whether the unit on `from` could attack some enemy
 *  this turn, optimistically -- ignoring unit blockers, but respecting water
 *  terrain for non-flying units (attacks themselves ignore water). */
export function unitCouldAttack(d: DecodedBoard, from: number, opts?: TacticOpts): boolean {
  const c = d.cells[from];
  if (c === 0) return false;
  const fresh = !!opts?.ignoreSpent;
  if (!fresh && !canAttackPiece(d, from)) return false;
  const u = UNITS[pieceUnit(c)];
  if (u.range === 0) return false;
  const side = pieceSide(c);
  const canMoveFirst = !u.lumbering && (fresh || canMovePiece(d, from)) && u.speed > 0;
  if (!canMoveFirst || u.flying || d.waterMask === 0n) {
    const r = canMoveFirst ? u.speed + u.range : u.range;
    for (let i = 0; i < d.spec.cells; i++) {
      const t = d.cells[i];
      if (t !== 0 && pieceSide(t) !== side && d.spec.hexDist(from, i) <= r) return true;
    }
    return false;
  }
  // Non-flying unit on a map with water: BFS over non-water hexes up to `u.speed`
  // (optimistically ignoring unit blockers), then check attack range (ignoring water).
  const seen = new Uint8Array(d.spec.cells);
  seen[from] = 1;
  const origins = [from];
  let frontier = [from];
  for (let step = 0; step < u.speed && frontier.length > 0; step++) {
    const next: number[] = [];
    for (const cur of frontier) {
      for (const nb of d.spec.neighbors[cur]) {
        if (seen[nb] || d.isWater[nb]) continue;
        seen[nb] = 1;
        origins.push(nb);
        next.push(nb);
      }
    }
    frontier = next;
  }
  for (let i = 0; i < d.spec.cells; i++) {
    const t = d.cells[i];
    if (t === 0 || pieceSide(t) === side) continue;
    for (const o of origins) {
      if (d.spec.hexDist(o, i) <= u.range) return true;
    }
  }
  return false;
}

export interface CellAttacker {
  cell: number;
  unit: number;
  /** Damage this attacker would deal the target (1 for an unsummon on a persistent unit). */
  damage: number;
  /** True when the attack would unsummon (bounce) a non-persistent target outright. */
  unsummon: boolean;
}

export interface CellAttackers {
  attackers: CellAttacker[];
  totalDamage: number;
  hasUnsummon: boolean;
  /** The target (if any) leaves the board when every attacker strikes it. */
  lethal: boolean;
}

/** Every `attackerSide` unit that could strike `targetCell` this turn (see
 *  `threatCells`), and what they would do to the unit standing there. */
export function attackersOfCell(
  d: DecodedBoard,
  targetCell: number,
  attackerSide: number,
  opts?: TacticOpts,
): CellAttackers {
  const t = d.cells[targetCell];
  const target = t ? UNITS[pieceUnit(t)] : null;
  const attackers: CellAttacker[] = [];
  if (!(t !== 0 && pieceSide(t) === attackerSide)) {
    for (let i = 0; i < d.spec.cells; i++) {
      const c = d.cells[i];
      if (c === 0 || i === targetCell || pieceSide(c) !== attackerSide) continue;
      if (!threatCells(d, i, opts).includes(targetCell)) continue;
      const u = UNITS[pieceUnit(c)];
      let damage = u.damage;
      let unsummon = false;
      if (u.attack === "unsummon") {
        if (target?.persistent) damage = 1;
        else [damage, unsummon] = [0, true];
      }
      attackers.push({ cell: i, unit: pieceUnit(c), damage, unsummon });
    }
  }
  const totalDamage = attackers.reduce((s, a) => s + a.damage, 0);
  const hasUnsummon = attackers.some((a) => a.unsummon);
  const lethal = t !== 0 && attackers.length > 0 && (hasUnsummon || totalDamage >= remainingHp(t, d.pstate[targetCell]));
  return { attackers, totalDamage, hasUnsummon, lethal };
}

// ── summary ─────────────────────────────────────────────────────────────────

export interface SideSummary {
  money: number;
  /** Income at the end of this side's turn: BASE_INCOME + graveyards held. */
  income: number;
  graveyards: number;
  graveyardCells: number[];
  /** Units on the board at cost. */
  boardValue: number;
  /** Reinforcements at cost. */
  reinfValue: number;
  /** money + boardValue + reinfValue (game::net_worth). */
  netWorth: number;
  /** Units on the board, necromancer included. */
  unitCount: number;
  necroCell: number | null;
  necroHp: number;
  necroMaxHp: number;
  /** The opponent's units that could strike this side's necromancer this turn. */
  necroThreats: CellAttackers | null;
}

export interface BoardSummary {
  /** [yellow, blue]. */
  sides: [SideSummary, SideSummary];
  /** netWorth yellow minus blue (what the cap is adjudicated on). */
  netWorthDiff: number;
  /** Turns remaining before adjudication, or `null` when `turnCap === 0` (no turn cap). */
  turnsLeft: number | null;
}

function summarizeSide(d: DecodedBoard, side: number): SideSummary {
  const graveyardCells = d.graveyardCells.filter((g) => d.cells[g] !== 0 && pieceSide(d.cells[g]) === side);
  let unitCount = 0;
  let necroCell: number | null = null;
  for (let i = 0; i < d.spec.cells; i++) {
    const c = d.cells[i];
    if (c === 0 || pieceSide(c) !== side) continue;
    unitCount++;
    if (UNITS[pieceUnit(c)].necromancer) necroCell = i;
  }
  const bv = boardValue(d, side);
  const rv = reinfValue(d, side);
  const necroMaxHp = UNITS[0].defense;
  return {
    money: d.money[side],
    income: BASE_INCOME + graveyardCells.length,
    graveyards: graveyardCells.length,
    graveyardCells,
    boardValue: bv,
    reinfValue: rv,
    netWorth: d.money[side] + bv + rv,
    unitCount,
    necroCell,
    necroHp: necroCell === null ? 0 : remainingHp(d.cells[necroCell], d.pstate[necroCell]),
    necroMaxHp,
    necroThreats: necroCell === null ? null : attackersOfCell(d, necroCell, 1 - side),
  };
}

export function summarizeBoard(d: DecodedBoard): BoardSummary {
  const sides: [SideSummary, SideSummary] = [summarizeSide(d, 0), summarizeSide(d, 1)];
  const turnsLeft = d.turnCap === 0 ? null : Math.max(0, d.turnCap - d.turn);
  return { sides, netWorthDiff: sides[0].netWorth - sides[1].netWorth, turnsLeft };
}

// ── commit-space staged spawn preview ───────────────────────────────────────

export type StagedSpawnOp =
  | { kind: "buy"; unit: number }
  | { kind: "spawn"; unit: number; cell: number };

export interface StagedPreview {
  /** Board showing what the turn will look like if ended immediately with the staged spawns. */
  board: DecodedBoard;
  /** Valid staged operations in order (any spawn invalidated by later moves is dropped back to reinforcements). */
  applied: StagedSpawnOp[];
  /** Cells currently holding a staged spawn unit. */
  stagedCells: Set<number>;
  /** Cells whose staged spawn became invalid (e.g. occupied or spawner moved away). */
  droppedCells: number[];
}

/** Apply staged `buy` / `spawn` ops on top of an attack-phase board without
 *  mutating it. `buy` is legal on every turn (including spawn-locked openers
 *  when the mover has gold), while `spawn` requires `!base.spawnLocked` (since
 *  turn 0 and post-reset opener turns have no spawn phase). Any staged spawn
 *  that is not legal against the current post-attack board is cleanly dropped
 *  back into reinforcements. */
export function applyStagedSpawns(base: DecodedBoard, ops: readonly StagedSpawnOp[]): StagedPreview {
  const stagedCells = new Set<number>();
  const droppedCells: number[] = [];
  if (ops.length === 0 || base.winner !== 0) {
    return { board: base, applied: [], stagedCells, droppedCells };
  }
  const cells = new Uint8Array(base.cells);
  const pstate = new Uint8Array(base.pstate);
  const money: [number, number] = [base.money[0], base.money[1]];
  const reinforcements: [number[], number[]] = [[...base.reinforcements[0]], [...base.reinforcements[1]]];
  const board: DecodedBoard = {
    ...base,
    cells,
    pstate,
    money,
    reinforcements,
  };
  const me = base.side;
  const applied: StagedSpawnOp[] = [];
  for (const op of ops) {
    const slot = BUYABLE.indexOf(op.unit);
    if (slot < 0) continue;
    if (op.kind === "buy") {
      const cost = UNITS[op.unit].cost;
      if (money[me] >= cost) {
        money[me] -= cost;
        reinforcements[me][slot] = (reinforcements[me][slot] ?? 0) + 1;
        applied.push(op);
      }
    } else {
      const held = reinforcements[me][slot] ?? 0;
      const legal =
        !base.spawnLocked &&
        held > 0 &&
        op.cell >= 0 &&
        op.cell < base.spec.cells &&
        cells[op.cell] === 0 &&
        spawnCells(board, me, op.unit).includes(op.cell);
      if (legal) {
        reinforcements[me][slot] = held - 1;
        cells[op.cell] = 1 + op.unit + NUM_UNITS * me;
        // Bit 2 = EXHAUSTED (newly spawned units cannot spawn-chain or move/attack).
        pstate[op.cell] = 4;
        stagedCells.add(op.cell);
        applied.push(op);
      } else {
        droppedCells.push(op.cell);
      }
    }
  }
  return { board, applied, stagedCells, droppedCells };
}

/** Find and remove the most recent action performed by (or spawning) the unit
 *  currently sitting at `targetCell` within the current turn's move payloads.
 *  Returns the remaining move payloads (in order) and the removed index, or
 *  `null` if no action in `turnMoves` corresponds to `targetCell`. */
export function removeUnitActionFromTurn(
  turnMoves: readonly Uint8Array[],
  targetCell: number,
): { keep: Uint8Array[]; removedIndex: number } | null {
  for (let i = turnMoves.length - 1; i >= 0; i--) {
    const m = turnMoves[i];
    if (m.length === 0) continue;
    const tag = m[0];
    // Attack(from, target): unit at `from` attacked without moving.
    if (tag === 1 && m.length >= 3 && m[1] === targetCell) {
      return { keep: [...turnMoves.slice(0, i), ...turnMoves.slice(i + 1)], removedIndex: i };
    }
    // Move(from, to): unit moved into `to`.
    if (tag === 0 && m.length >= 3 && m[2] === targetCell) {
      return { keep: [...turnMoves.slice(0, i), ...turnMoves.slice(i + 1)], removedIndex: i };
    }
    // Spawn(unit, at): unit spawned onto `at` (explicit spawn phase).
    if (tag === 3 && m.length >= 3 && m[2] === targetCell) {
      return { keep: [...turnMoves.slice(0, i), ...turnMoves.slice(i + 1)], removedIndex: i };
    }
    // Cycle(c0, c1, ..., ck-1): every listed cell rotated simultaneously.
    if (tag === 5 && m.length >= 3) {
      for (let k = 1; k < m.length; k++) {
        if (m[k] === targetCell) {
          return { keep: [...turnMoves.slice(0, i), ...turnMoves.slice(i + 1)], removedIndex: i };
        }
      }
    }
    // Exile(at): friendly minion was exiled from `at`.
    if (tag === MOVE_EXILE_TAG && m.length >= 2 && m[1] === targetCell) {
      return { keep: [...turnMoves.slice(0, i), ...turnMoves.slice(i + 1)], removedIndex: i };
    }
  }
  return null;
}

// ── local rules applier (mirrors game.rs Minions::is_legal + apply) ─────────

function cloneBoard(b: DecodedBoard): DecodedBoard {
  return {
    ...b,
    cells: new Uint8Array(b.cells),
    pstate: new Uint8Array(b.pstate),
    money: [b.money[0], b.money[1]],
    reinforcements: [[...b.reinforcements[0]], [...b.reinforcements[1]]],
    nwHist: [...b.nwHist],
    scores: [b.scores[0], b.scores[1]],
  };
}

/** Wipe `cells` back to both Necromancers + starting Zombies, clear `pstate`,
 *  reset `reinforcements` to `[+1 Zombie, +1 Zombie]`, preserve `money`,
 *  `graveyards`, `water`, `turnCap`, `scores`, and `pointsToWin`, and set
 *  `side = opener`, `phase = PHASE_ATTACK`, `spawnLocked = true`,
 *  `postResetSameTurn = sameTurn`. Returns a fresh board without mutating `state`. */
export function resetBoardLocal(state: DecodedBoard, opener: number, sameTurn: boolean): DecodedBoard {
  const next = cloneBoard(state);
  next.cells.fill(0);
  next.pstate.fill(0);
  for (let s = 0; s < 2; s++) {
    const necro = next.spec.necroStart[s];
    next.cells[necro] = encodeCell(s, 0);
    for (const z of next.spec.neighbors[necro]) {
      next.cells[z] = encodeCell(s, 1);
    }
  }
  next.reinforcements = [[...START_REINFORCEMENTS], [...START_REINFORCEMENTS]];
  next.side = opener;
  next.phase = PHASE_ATTACK;
  next.spawnLocked = true;
  next.postResetSameTurn = sameTurn;
  return next;
}

/** Turn-cap adjudication (mirrors `MinionsState::adjudicate`): compares
 *  `scores[0]` vs `scores[1]` first, falling back to the latest `nwHist`
 *  net-worth balance only when scores are tied. Returns `1` (Yellow),
 *  `2` (Blue), or `3` (Draw). */
export function adjudicateLocal(state: DecodedBoard): number {
  if (state.scores[0] > state.scores[1]) return 1;
  if (state.scores[1] > state.scores[0]) return 2;
  const last = state.nwHist[state.nwHist.length - 1] ?? 0;
  return last > 0 ? 1 : last < 0 ? 2 : 3;
}

/** True when `d` is at the untouched start of the match (Turn 0, 0–0 score, not mid-turn post-reset). */
export function isMatchStart(d: DecodedBoard): boolean {
  return d.turn === 0 && d.scores[0] === 0 && d.scores[1] === 0 && !d.postResetSameTurn;
}

/** True when `MinionsMove::Resign` (`[6]`) is legal on `d`. */
export function canResignBoard(d: DecodedBoard): boolean {
  return d.winner === 0 && !d.postResetSameTurn;
}

/** Apply a single wire-encoded `MinionsMove` payload to `board` without
 *  mutating it, mirroring `Minions::is_legal` + `Minions::apply` in
 *  `crates/games/minions/src/game.rs`. Returns `null` if the move is illegal
 *  in `board`. */
export function applyMoveLocal(board: DecodedBoard, payload: Uint8Array): DecodedBoard | null {
  if (board.winner !== 0 || payload.length === 0) return null;
  const nCells = board.spec.cells;
  const side = board.side;
  const tag = payload[0];

  if (tag === 0) {
    // Move(from, to)
    if (payload.length !== 3 || board.phase !== PHASE_ATTACK) return null;
    const from = payload[1];
    const to = payload[2];
    if (from >= nCells || to >= nCells) return null;
    const c = board.cells[from];
    if (c === 0 || pieceSide(c) !== side || !canMovePiece(board, from)) return null;
    if (!moveTargets(board, from).includes(to)) return null;
    const next = cloneBoard(board);
    next.cells[to] = next.cells[from];
    next.pstate[to] = next.pstate[from] | MOVED;
    next.cells[from] = 0;
    next.pstate[from] = 0;
    next.ply = (next.ply + 1) >>> 0;
    return next;
  }

  if (tag === 1) {
    // Attack(from, to)
    if (payload.length !== 3 || board.phase !== PHASE_ATTACK) return null;
    const from = payload[1];
    const to = payload[2];
    if (from >= nCells || to >= nCells) return null;
    const att = board.cells[from];
    const def = board.cells[to];
    if (att === 0 || def === 0 || pieceSide(att) !== side || pieceSide(def) === side) return null;
    if (!canAttackPiece(board, from)) return null;
    const attUnit = UNITS[pieceUnit(att)];
    if (board.spec.hexDist(from, to) > attUnit.range) return null;
    let next = cloneBoard(board);
    next.pstate[from] |= ATTACKED;
    const defSide = pieceSide(def);
    const defUnitIdx = pieceUnit(def);
    const defUnit = UNITS[defUnitIdx];
    const bounce = attUnit.attack === "unsummon" && !defUnit.persistent;
    const dmg = attUnit.attack === "unsummon" ? (defUnit.persistent ? 1 : 0) : attUnit.damage;
    const total = damageOf(next.pstate[to]) + dmg;
    if (!bounce && total < defUnit.defense) {
      next.pstate[to] = (next.pstate[to] & ~(0b111 << 3)) | ((total & 0b111) << 3);
    } else {
      next.cells[to] = 0;
      next.pstate[to] = 0;
      if (bounce) {
        const slot = BUYABLE.indexOf(defUnitIdx);
        if (slot >= 0) next.reinforcements[defSide][slot] = Math.min(255, (next.reinforcements[defSide][slot] ?? 0) + 1);
      } else if (defUnit.necromancer) {
        next.scores[side] = Math.min(255, next.scores[side] + 1);
        if (next.scores[side] >= next.pointsToWin) {
          next.winner = side + 1;
        } else {
          next = resetBoardLocal(next, side, true);
        }
      } else {
        next.money[defSide] = Math.min(65535, next.money[defSide] + defUnit.rebate);
      }
    }
    next.ply = (next.ply + 1) >>> 0;
    return next;
  }

  if (tag === 2) {
    // Buy(unit) — legal on every turn and in either phase.
    if (payload.length !== 2) return null;
    const u = payload[1];
    const slot = BUYABLE.indexOf(u);
    if (slot < 0) return null;
    const cost = UNITS[u].cost;
    if (board.money[side] < cost) return null;
    const next = cloneBoard(board);
    next.money[side] -= cost;
    next.reinforcements[side][slot] = Math.min(255, (next.reinforcements[side][slot] ?? 0) + 1);
    next.ply = (next.ply + 1) >>> 0;
    return next;
  }

  if (tag === 3) {
    // Spawn(unit, at) — requires PHASE_SPAWN and !spawnLocked.
    if (payload.length !== 3 || board.phase !== PHASE_SPAWN || board.spawnLocked) return null;
    const u = payload[1];
    const at = payload[2];
    const slot = BUYABLE.indexOf(u);
    if (slot < 0 || at >= nCells) return null;
    if ((board.reinforcements[side][slot] ?? 0) <= 0 || board.cells[at] !== 0) return null;
    if (!spawnCells(board, side, u).includes(at)) return null;
    const next = cloneBoard(board);
    next.reinforcements[side][slot] -= 1;
    next.cells[at] = encodeCell(side, u);
    next.pstate[at] = EXHAUSTED;
    next.ply = (next.ply + 1) >>> 0;
    return next;
  }

  if (tag === 4) {
    // EndPhase
    if (payload.length !== 1) return null;
    let next = cloneBoard(board);
    if (next.phase === PHASE_ATTACK && !next.spawnLocked) {
      next.phase = PHASE_SPAWN;
    } else {
      const opp = 1 - side;
      next.pstate.fill(0);
      next.spawnLocked = false;
      next.postResetSameTurn = false;
      next.money[side] = Math.min(65535, next.money[side] + graveyardsHeld(next, side) + BASE_INCOME);
      if (next.winner === 0 && graveyardsHeld(next, opp) >= next.spec.graveyardsToWin) {
        next.scores[opp] = Math.min(255, next.scores[opp] + 1);
        if (next.scores[opp] >= next.pointsToWin) {
          next.winner = opp + 1;
        } else {
          next = resetBoardLocal(next, opp, false);
        }
      }
      const diff = Math.max(-32768, Math.min(32767, netWorth(next, 0) - netWorth(next, 1)));
      next.nwHist = [...next.nwHist.slice(1), diff];
      next.turn += 1;
      if (next.winner === 0 && next.turnCap > 0 && next.turn >= next.turnCap) {
        next.winner = adjudicateLocal(next);
      }
      next.side = opp;
      next.phase = PHASE_ATTACK;
    }
    next.ply = (next.ply + 1) >>> 0;
    return next;
  }

  if (tag === 5) {
    // Cycle(c0, c1, ..., ck-1)
    const k = payload.length - 1;
    if (board.phase !== PHASE_ATTACK || k < 2 || k > MAX_CYCLE) return null;
    const seen = new Set<number>();
    for (let j = 0; j < k; j++) {
      const c = payload[1 + j];
      const to = payload[1 + ((j + 1) % k)];
      if (c >= nCells || seen.has(c)) return null;
      seen.add(c);
      const cell = board.cells[c];
      if (cell === 0 || pieceSide(cell) !== side || !canMovePiece(board, c)) return null;
      if (!reach(board, c).includes(to)) return null;
    }
    const next = cloneBoard(board);
    const origCells = new Uint8Array(k);
    const origPstate = new Uint8Array(k);
    for (let j = 0; j < k; j++) {
      const c = payload[1 + j];
      origCells[j] = board.cells[c];
      origPstate[j] = board.pstate[c];
    }
    for (let j = 0; j < k; j++) {
      const to = payload[1 + ((j + 1) % k)];
      next.cells[to] = origCells[j];
      next.pstate[to] = origPstate[j] | MOVED;
    }
    next.ply = (next.ply + 1) >>> 0;
    return next;
  }

  if (tag === MOVE_RESIGN_TAG) {
    // Resign board: legal in either phase whenever winner === 0 && !postResetSameTurn.
    if (payload.length !== 1 || board.postResetSameTurn) return null;
    const opp = 1 - side;
    let next = cloneBoard(board);
    next.money[side] = Math.min(65535, next.money[side] + graveyardsHeld(next, side) + BASE_INCOME);
    next.pstate.fill(0);
    next.spawnLocked = false;
    next.postResetSameTurn = false;
    next.scores[opp] = Math.min(255, next.scores[opp] + 1);
    next.turn += 1;
    next.ply = (next.ply + 1) >>> 0;
    if (next.scores[opp] >= next.pointsToWin) {
      next.winner = opp + 1;
    } else {
      next = resetBoardLocal(next, opp, false);
    }
    const diff = Math.max(-32768, Math.min(32767, netWorth(next, 0) - netWorth(next, 1)));
    next.nwHist = [...next.nwHist.slice(1), diff];
    if (next.winner === 0 && next.turnCap > 0 && next.turn >= next.turnCap) {
      next.winner = adjudicateLocal(next);
    }
    next.side = opp;
    next.phase = PHASE_ATTACK;
    return next;
  }

  if (tag === MOVE_EXILE_TAG) {
    // Exile(at): legal in either phase for any friendly non-Necromancer minion ($0 rebate).
    if (payload.length !== 2) return null;
    const at = payload[1];
    if (!canExilePiece(board, at)) return null;
    const next = cloneBoard(board);
    next.cells[at] = 0;
    next.pstate[at] = 0;
    next.ply = (next.ply + 1) >>> 0;
    return next;
  }

  return null;
}

/** Replay a sequence of move payloads on `start`, skipping any move that is no
 *  longer legal (for instance, a downstream move that depended on an undone
 *  unit's action). Pure and synchronous (< 0.1ms for a typical turn). */
export function replayMovesLocal(
  start: DecodedBoard,
  moves: readonly Uint8Array[],
): { board: DecodedBoard; steps: { move: Uint8Array; board: DecodedBoard }[] } {
  let cur = start;
  const steps: { move: Uint8Array; board: DecodedBoard }[] = [];
  for (const move of moves) {
    const next = applyMoveLocal(cur, move);
    if (!next) continue;
    cur = next;
    steps.push({ move, board: cur });
  }
  return { board: cur, steps };
}

// ── standard 10×10 maps (ported from minions/BoardMaps.scala) ───────────────

export interface StandardMapPreset {
  id: string;
  name: string;
  graveyardMask: bigint;
  waterMask: bigint;
}

/** The 10 official 10×10 Minions standard maps (6 basic + 4 advanced, with
 *  special spell/teleporter/elemental tiles normalized to ground), matching
 *  `crates/games/minions/src/map.rs::STANDARD_MAPS`. */
export const STANDARD_MAPS_10: readonly StandardMapPreset[] = [
  {
    id: "midnight_lake",
    name: "Midnight Lake",
    graveyardMask: 0x1020800042000000240080102n,
    waterMask: 0x08000002008c0711800000018n,
  },
  {
    id: "eternal_battlefield",
    name: "Eternal Battlefield",
    graveyardMask: 0x0002204200010024000010208n,
    waterMask: 0xc62100800100c040000000403n,
  },
  {
    id: "forbidden_isle",
    name: "Forbidden Isle",
    graveyardMask: 0x0002440000109080000224000n,
    waterMask: 0xfff0980601886118060190fffn,
  },
  {
    id: "mega_puddles",
    name: "MegaPuddles",
    graveyardMask: 0x0010400041080108200020800n,
    waterMask: 0x9242004a08410821052004249n,
  },
  {
    id: "blackened_shores",
    name: "Blackened Shores",
    graveyardMask: 0x0800880002000418800000044n,
    waterMask: 0x7702001411064020040100400n,
  },
  {
    id: "river_styx",
    name: "River Styx",
    graveyardMask: 0x0090010000029400000800900n,
    waterMask: 0x0c020000043108c2000004030n,
  },
  {
    id: "sorcerers_lair",
    name: "Sorcerer's Lair",
    graveyardMask: 0x2100008400002040010120020n,
    waterMask: 0x4860204000211010001088702n,
  },
  {
    id: "chaos_diamond",
    name: "Chaos Diamond",
    graveyardMask: 0x0092000000089100000004900n,
    waterMask: 0x1000180e44000002270180008n,
  },
  {
    id: "apocalypse",
    name: "Apocalypse",
    graveyardMask: 0x2080008000026400001000104n,
    waterMask: 0x00200802003108c0040100400n,
  },
  {
    id: "treacherous_pathways",
    name: "Treacherous Pathways",
    graveyardMask: 0x08a0100000200010021000082n,
    waterMask: 0x0400004010034000008000000n,
  },
];

/** Return the matching 10×10 standard map preset for `(graveyardMask, waterMask)`, or null. */
export function findStandardMapPreset(graveyardMask: bigint, waterMask: bigint): StandardMapPreset | null {
  for (const preset of STANDARD_MAPS_10) {
    if (preset.graveyardMask === graveyardMask && preset.waterMask === waterMask) return preset;
  }
  return null;
}

// ── random map generation (mirrors Rust map::generate_random_map) ───────────

export type MapSymmetry = "rotational" | "reflectional";

export interface GeneratedMap {
  graveyardMask: bigint;
  waterMask: bigint;
  symmetry: MapSymmetry;
}

function shuffleInPlace<T>(arr: T[], rng: () => number): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

/** Generate a non-pathological symmetric random Minions map mirroring Rust
 *  `map::generate_random_map`:
 *  - 50/50 rotational (180°) vs reflectional (necromancer-axis) symmetry;
 *  - Fixed spawns excluded (14 hexes: both necromancers + their 6 zombies);
 *  - Exact 4 home (`near_spawn`) + 6 midfield graveyards on 10×10 (2 + 4 on
 *    7×7), pairwise separated (`hexDist >= 2`);
 *  - Clustered water (`W ∈ 10..=22` on 10×10, `4..=10` on 7×7; 85% clustered
 *    blob growth of 2–4 hexes per half-blob + 15% scattered symmetric fill);
 *  - Anti-pathology checks: single connected land component,
 *    `landBfsDist(necro0, necro1) <= hexDist + 2`, and zero non-trivial 1-hex
 *    bottlenecks (removing any land cell cannot split off a component of size
 *    `>= 2`). */
export function generateRandomMap(
  specOrN: BoardSpec | BoardSize,
  withWater = true,
  rng: () => number = Math.random,
): GeneratedMap {
  const spec = typeof specOrN === "number" ? getBoardSpec(specOrN) : specOrN;
  const cells = spec.cells;
  const gyCount = spec.defaultGraveyardCells.length;
  const nearTarget = spec.n === 7 ? 2 : 4;
  const minWater = spec.n === 7 ? 4 : 10;
  const maxWater = spec.n === 7 ? 10 : 22;
  const maxNecroLandDist = spec.hexDist(spec.necroStart[0], spec.necroStart[1]) + 2;

  const spawnYellow = [spec.necroStart[0], ...spec.neighbors[spec.necroStart[0]]];
  const spawnBlue = [spec.necroStart[1], ...spec.neighbors[spec.necroStart[1]]];
  const spawnHexes = new Set<number>([...spawnYellow, ...spawnBlue]);

  // Keep multiplicity (18 entries on 10×10: 6 shared neighbors with weight 2, 6 corner neighbors with weight 1).
  const yellowNearSpawn: number[] = [];
  for (const s of spawnYellow) {
    for (const nb of spec.neighbors[s]) {
      if (!spawnHexes.has(nb)) yellowNearSpawn.push(nb);
    }
  }
  // All near-spawn hexes for both sides (`dilate(spawnHexes) \ spawnHexes`).
  const nearSpawnSet = new Set<number>();
  for (const s of spawnHexes) {
    for (const nb of spec.neighbors[s]) {
      if (!spawnHexes.has(nb)) nearSpawnSet.add(nb);
    }
  }
  const midfieldForbidden = new Set<number>([...spawnHexes, ...nearSpawnSet]);

  const pairAllowed = (
    pair: number[],
    target: Set<number>,
    forbidden: Set<number>,
    separated: boolean,
  ): boolean => {
    for (const h of pair) {
      if (forbidden.has(h) || target.has(h)) return false;
    }
    if (!separated) return true;
    if (pair.length === 2 && spec.hexDist(pair[0], pair[1]) <= 1) return false;
    for (const h of pair) {
      for (const other of target) {
        if (spec.hexDist(h, other) <= 1) return false;
      }
    }
    return true;
  };

  const symmetricAdd = (
    target: Set<number>,
    h: number,
    sym: (i: number) => number,
    forbidden: Set<number>,
    separated: boolean,
  ): boolean => {
    const partner = sym(h);
    const pair = partner === h ? [h] : [h, partner];
    if (!pairAllowed(pair, target, forbidden, separated)) return false;
    for (const c of pair) target.add(c);
    return true;
  };

  const fillSymmetric = (
    target: Set<number>,
    count: number,
    sym: (i: number) => number,
    forbidden: Set<number>,
    separated: boolean,
  ): void => {
    const candidates = Array.from({ length: cells }, (_, i) => i);
    shuffleInPlace(candidates, rng);
    for (const h of candidates) {
      if (target.size >= count) break;
      const partner = sym(h);
      const pair = partner === h ? [h] : [h, partner];
      const added = (target.has(h) ? 0 : 1) + (partner !== h && !target.has(partner) ? 1 : 0);
      if (target.size + added > count) continue;
      if (!pairAllowed(pair, target, forbidden, separated)) continue;
      for (const c of pair) target.add(c);
    }
  };

  const fillClusteredWater = (
    target: Set<number>,
    count: number,
    sym: (i: number) => number,
    forbidden: Set<number>,
  ): void => {
    const addPairIfFits = (h: number): number[] | null => {
      const partner = sym(h);
      const pair = partner === h ? [h] : [h, partner];
      if (target.size + pair.length > count) return null;
      if (!pairAllowed(pair, target, forbidden, false)) return null;
      for (const c of pair) target.add(c);
      return pair;
    };

    const seedPool = Array.from({ length: cells }, (_, i) => i);
    shuffleInPlace(seedPool, rng);
    let seedIdx = 0;

    while (target.size < count) {
      let seedPair: number[] | null = null;
      while (seedIdx < seedPool.length) {
        seedPair = addPairIfFits(seedPool[seedIdx++]);
        if (seedPair) break;
      }
      if (!seedPair) break;

      // Grow blob 2..=4 total symmetric pairs (seed + 1..=3 frontier steps).
      const blobHalf = [seedPair[0]];
      const extraSteps = 1 + Math.floor(rng() * 3);
      for (let step = 0; step < extraSteps && target.size < count; step++) {
        const frontier: number[] = [];
        const seenFront = new Set<number>();
        for (const b of blobHalf) {
          for (const nb of spec.neighbors[b]) {
            if (seenFront.has(nb) || target.has(nb) || forbidden.has(nb)) continue;
            const partner = sym(nb);
            const added = partner === nb ? 1 : 2;
            if (target.size + added > count) continue;
            if (target.has(partner) || forbidden.has(partner)) continue;
            seenFront.add(nb);
            frontier.push(nb);
          }
        }
        if (frontier.length === 0) break;
        const pick = frontier[Math.floor(rng() * frontier.length)];
        if (!addPairIfFits(pick)) break;
        blobHalf.push(pick);
      }
    }

    if (target.size < count) {
      fillSymmetric(target, count, sym, forbidden, false);
    }
  };

  // Scratch buffers for zero-allocation land connectivity, BFS distance & bottleneck checks.
  const isWaterBuf = new Uint8Array(cells);
  const distBuf = new Int16Array(cells);
  const seenStamp = new Uint32Array(cells);
  const bfsQueue = new Int32Array(cells);
  let stamp = 0;

  const landReachAndDist = (start: number, goal: number): { reachable: number; dist: number } => {
    if (isWaterBuf[start]) return { reachable: 0, dist: Infinity };
    distBuf.fill(-1);
    let head = 0;
    let tail = 0;
    distBuf[start] = 0;
    bfsQueue[tail++] = start;
    while (head < tail) {
      const cur = bfsQueue[head++];
      const nextDist = distBuf[cur] + 1;
      for (const nb of spec.neighbors[cur]) {
        if (isWaterBuf[nb] || distBuf[nb] !== -1) continue;
        distBuf[nb] = nextDist;
        bfsQueue[tail++] = nb;
      }
    }
    return { reachable: tail, dist: distBuf[goal] === -1 ? Infinity : distBuf[goal] };
  };

  /** True when removing some single land cell splits the remaining land into
   *  >= 2 components of size >= 2 (a non-trivial 1-hex bottleneck). */
  const hasNonTrivialBottleneck = (landCount: number): boolean => {
    if (landCount <= 4) return false;
    for (let u = 0; u < cells; u++) {
      if (isWaterBuf[u]) continue;
      let deg = 0;
      for (const nb of spec.neighbors[u]) {
        if (!isWaterBuf[nb]) deg++;
      }
      if (deg < 2) continue;

      stamp++;
      if (stamp === 0xffffffff) {
        seenStamp.fill(0);
        stamp = 1;
      }
      seenStamp[u] = stamp;

      let bigComps = 0;
      let checkedFirst = false;
      for (const startNb of spec.neighbors[u]) {
        if (isWaterBuf[startNb] || seenStamp[startNb] === stamp) continue;
        let head = 0;
        let tail = 0;
        seenStamp[startNb] = stamp;
        bfsQueue[tail++] = startNb;
        while (head < tail) {
          const cur = bfsQueue[head++];
          for (const nb of spec.neighbors[cur]) {
            if (isWaterBuf[nb] || seenStamp[nb] === stamp) continue;
            seenStamp[nb] = stamp;
            bfsQueue[tail++] = nb;
          }
        }
        if (!checkedFirst && tail === landCount - 1) break;
        checkedFirst = true;
        if (tail >= 2) {
          bigComps++;
          if (bigComps >= 2) return true;
        }
      }
    }
    return false;
  };

  const isValid = (graveyards: Set<number>, water: Set<number>, sym: (i: number) => number): boolean => {
    if (graveyards.size !== gyCount) return false;
    let nearCount = 0;
    for (const g of graveyards) {
      if (spawnHexes.has(g) || water.has(g) || !graveyards.has(sym(g))) return false;
      for (const nb of spec.neighbors[g]) {
        if (graveyards.has(nb)) return false;
      }
      if (nearSpawnSet.has(g)) nearCount++;
    }
    if (nearCount !== nearTarget) return false;

    if (withWater) {
      if (water.size < minWater || water.size > maxWater) return false;
      for (const w of water) {
        if (spawnHexes.has(w) || graveyards.has(w) || !water.has(sym(w))) return false;
      }
      isWaterBuf.fill(0);
      for (const w of water) isWaterBuf[w] = 1;
      const landCount = cells - water.size;
      const { reachable, dist } = landReachAndDist(spec.necroStart[0], spec.necroStart[1]);
      if (reachable !== landCount) return false;
      if (dist > maxNecroLandDist) return false;
      if (hasNonTrivialBottleneck(landCount)) return false;
    }
    return true;
  };

  for (let attempt = 0; attempt < 200; attempt++) {
    const symmetry: MapSymmetry = rng() < 0.5 ? "rotational" : "reflectional";
    const sym = symmetry === "rotational" ? spec.rotCell : spec.reflectNecro;
    const graveyards = new Set<number>();

    const nearCandidates = yellowNearSpawn.slice();
    shuffleInPlace(nearCandidates, rng);
    for (const h of nearCandidates) {
      if (graveyards.size >= nearTarget) break;
      symmetricAdd(graveyards, h, sym, spawnHexes, true);
    }
    if (graveyards.size !== nearTarget) continue;

    fillSymmetric(graveyards, gyCount, sym, midfieldForbidden, true);
    if (graveyards.size !== gyCount) continue;

    const water = new Set<number>();
    if (withWater) {
      let waterCount = minWater + Math.floor(rng() * (maxWater - minWater + 1));
      if (symmetry === "rotational" && waterCount % 2 === 1) {
        waterCount += rng() < 0.5 ? -1 : 1;
      }
      const forbiddenWater = new Set<number>([...spawnHexes, ...graveyards]);
      if (rng() < 0.85) {
        fillClusteredWater(water, waterCount, sym, forbiddenWater);
      } else {
        fillSymmetric(water, waterCount, sym, forbiddenWater, false);
      }
    }

    if (isValid(graveyards, water, sym)) {
      return {
        graveyardMask: maskFromCells(graveyards),
        waterMask: maskFromCells(water),
        symmetry,
      };
    }
  }
  throw new Error(`generateRandomMap: failed to generate valid ${spec.n}×${spec.n} map after 200 attempts`);
}

/** Opening Minions position (matching `MinionsState::default` / `with_bid`),
 *  optionally carrying a custom graveyard/water mask, starting-money bid,
 *  turn cap (`0` = unlimited, default `MAX_TURNS = 30`), and points-to-win
 *  (`>= 1`, default `1`). */
export function initialBoard(
  specOrN: BoardSpec | BoardSize,
  opts?: { graveyardMask?: bigint; waterMask?: bigint; bid?: number; turnCap?: number; pointsToWin?: number },
): DecodedBoard {
  const spec = typeof specOrN === "number" ? getBoardSpec(specOrN) : specOrN;
  const cells = new Uint8Array(spec.cells);
  const pstate = new Uint8Array(spec.cells);
  for (let side = 0; side < 2; side++) {
    const necro = spec.necroStart[side];
    cells[necro] = encodeCell(side, 0);
    for (const z of spec.neighbors[necro]) {
      cells[z] = encodeCell(side, 1);
    }
  }
  const bid = opts?.bid ?? START_MONEY_SECOND;
  const turnCap = Math.max(0, Math.min(65535, Math.trunc(opts?.turnCap ?? MAX_TURNS)));
  const pointsToWin = Math.max(1, Math.min(255, Math.trunc(opts?.pointsToWin ?? DEFAULT_POINTS_TO_WIN)));
  const money: [number, number] = bid >= 0 ? [0, bid] : [-bid, 0];
  const diff = Math.max(-32768, Math.min(32767, money[0] - money[1]));
  const graveyardMask = opts?.graveyardMask ?? spec.defaultGraveyardMask;
  const waterMask = opts?.waterMask ?? 0n;
  const isGy =
    graveyardMask === spec.defaultGraveyardMask
      ? spec.defaultIsGraveyard
      : maskToBoolArray(graveyardMask, spec.cells);
  const gyCells =
    graveyardMask === spec.defaultGraveyardMask
      ? spec.defaultGraveyardCells
      : cellsFromMask(graveyardMask, spec.cells);
  const isWt = maskToBoolArray(waterMask, spec.cells);
  const wtCells = waterMask === 0n ? [] : cellsFromMask(waterMask, spec.cells);
  return {
    n: spec.n,
    spec,
    cells,
    pstate,
    money,
    reinforcements: [[...START_REINFORCEMENTS], [...START_REINFORCEMENTS]],
    nwHist: new Array<number>(ADJ_WINDOW).fill(diff),
    side: 0,
    phase: PHASE_ATTACK,
    turn: 0,
    ply: 0,
    winner: 0,
    turnCap,
    scores: [0, 0],
    pointsToWin,
    spawnLocked: true,
    postResetSameTurn: false,
    graveyardMask,
    waterMask,
    isGraveyard: isGy,
    graveyardCells: gyCells,
    isWater: isWt,
    waterCells: wtCells,
  };
}

/** Opening Minions position on one of the 10 standard 10×10 maps, validated
 *  through `encodeBoard`/`decodeBoard`. */
export function initialStandardMapBoard(
  specOrN: BoardSpec | BoardSize,
  mapId: string,
  opts?: { bid?: number; turnCap?: number; pointsToWin?: number },
): DecodedBoard {
  const spec = typeof specOrN === "number" ? getBoardSpec(specOrN) : specOrN;
  if (spec.n !== 10) {
    throw new Error(`initialStandardMapBoard: standard maps require a 10×10 board, got ${spec.n}×${spec.n}`);
  }
  const preset = STANDARD_MAPS_10.find((m) => m.id === mapId);
  if (!preset) {
    throw new Error(`initialStandardMapBoard: unknown standard map id ${JSON.stringify(mapId)}`);
  }
  const board = initialBoard(spec, {
    graveyardMask: preset.graveyardMask,
    waterMask: preset.waterMask,
    bid: opts?.bid,
    turnCap: opts?.turnCap,
    pointsToWin: opts?.pointsToWin,
  });
  return decodeBoard(encodeBoard(board));
}

/** Opening Minions position on a freshly generated symmetric random map
 *  (with water enabled by default, matching Rust `map::generate_random_map`). */
export function initialRandomMapBoard(
  specOrN: BoardSpec | BoardSize,
  opts?: boolean | { withWater?: boolean; rng?: () => number; bid?: number; turnCap?: number; pointsToWin?: number },
): DecodedBoard {
  const spec = typeof specOrN === "number" ? getBoardSpec(specOrN) : specOrN;
  const withWater = typeof opts === "boolean" ? opts : (opts?.withWater ?? true);
  const rng = typeof opts === "object" ? opts.rng : undefined;
  const bid = typeof opts === "object" ? opts.bid : undefined;
  const turnCap = typeof opts === "object" ? opts.turnCap : undefined;
  const pointsToWin = typeof opts === "object" ? opts.pointsToWin : undefined;
  const { graveyardMask, waterMask } = generateRandomMap(spec, withWater, rng);
  return initialBoard(spec, { graveyardMask, waterMask, bid, turnCap, pointsToWin });
}

// ── starting gold / bid modes ───────────────────────────────────────────────

/** Clamp a numeric bid into `[min, max]` (default `[BID_MIN, BID_MAX]`),
 *  falling back to `DEFAULT_BID` (clamped) when non-finite and normalizing `-0` to `0`. */
export function clampBid(bid: number, min = BID_MIN, max = BID_MAX): number {
  const lo = Math.min(min, max);
  const hi = Math.max(min, max);
  if (!Number.isFinite(bid)) return Math.max(lo, Math.min(hi, DEFAULT_BID));
  const clamped = Math.max(lo, Math.min(hi, bid));
  return clamped === 0 ? 0 : clamped;
}

function fmtBidMagnitude(n: number): string {
  const abs = Math.abs(n);
  if (Math.abs(abs - Math.round(abs)) < 1e-6) return String(Math.round(abs));
  return abs.toFixed(2).replace(/\.?0+$/, "");
}

function fmtSignedBid(bid: number): string {
  if (!Number.isFinite(bid) || Math.abs(bid) < 1e-6) return "0";
  return `${bid > 0 ? "+" : "-"}${fmtBidMagnitude(bid)}`;
}

/** Human-readable label for a starting-gold bid (`> 0` = Blue gold, `< 0` = Yellow gold,
 *  `0` = even `$0 / $0`). Supports integer, `.5`, and continuous 2-decimal bids cleanly. */
export function formatBidLabel(bid: number): string {
  if (!Number.isFinite(bid) || Math.abs(bid) < 1e-6) return "$0 / $0";
  const mag = fmtBidMagnitude(bid);
  return bid > 0 ? `B +$${mag}` : `Y +$${mag}`;
}

/** Return a copy of `d` with starting gold set to `bid` (`money = [0, bid]` when `bid >= 0`,
 *  `[-bid, 0]` when `bid < 0`) and `nwHist` re-primed from `netWorth(next, 0) - netWorth(next, 1)`
 *  (matching Rust `MinionsState::with_starting_bid` + `prime_nw_hist`). */
export function withStartingBid(d: DecodedBoard, bid: number): DecodedBoard {
  const b = Number.isFinite(bid) ? Math.max(-65535, Math.min(65535, Math.round(bid))) : DEFAULT_BID;
  const next = cloneBoard(d);
  next.money = b >= 0 ? [0, b] : [-b, 0];
  const diff = Math.max(-32768, Math.min(32767, netWorth(next, 0) - netWorth(next, 1)));
  next.nwHist = new Array<number>(ADJ_WINDOW).fill(diff);
  return next;
}

export type GoldMode = "fixed" | "even" | "auction";

export interface GoldModeContext {
  /** True when the lattice HTTP server is reachable and reports `can_bid: true`. */
  bidAvail: boolean;
  /** Number of human seats (0, 1, or 2). */
  humanCount: number;
  /** Number of Trained net seats (0, 1, or 2). */
  netCount: number;
}

/** True when `mode` can be used under the current engine & seat setup. */
export function isGoldModeEligible(mode: GoldMode, ctx: GoldModeContext): boolean {
  if (mode === "fixed") return true;
  if (!ctx.bidAvail) return false;
  if (mode === "even") return ctx.netCount >= 1;
  return (ctx.humanCount === 1 && ctx.netCount === 1) || ctx.netCount === 2;
}

/** Resolve a selected/persisted gold mode to an eligible mode, falling back to `"fixed"`. */
export function effectiveGoldMode(selected: GoldMode, ctx: GoldModeContext): GoldMode {
  return isGoldModeEligible(selected, ctx) ? selected : "fixed";
}

/** Explanatory tooltip when a gold mode is disabled, or `null` when eligible. */
export function goldModeDisabledReason(mode: GoldMode, ctx: GoldModeContext): string | null {
  if (isGoldModeEligible(mode, ctx)) return null;
  if (!ctx.bidAvail) return "Requires the trained lattice net server (/latapi/bid)";
  if (mode === "even") return "Requires at least one Trained net seat";
  return "Requires Human vs Trained net or Trained net vs Trained net";
}

export interface LatBidCurvePoint {
  bid: number;
  yellow_wp: number;
}

export interface LatBidAuctionHvE {
  mode: "auction";
  human_bid: number;
  engine_bid: number;
  mean: number;
  settled_bid: number;
  human_side: "yellow" | "blue";
  engine_side: "yellow" | "blue";
  tie_broken: boolean;
}

export interface LatBidAuctionEvE {
  mode: "eve_auction";
  engine_a_bid: number;
  engine_b_bid: number;
  mean: number;
  settled_bid: number;
  yellow_engine: "a" | "b";
  blue_engine: "a" | "b";
  tie_broken: boolean;
}

/** Wire response from `GET /latapi/bid`. */
export interface LatBidResponse {
  board_n: number;
  bid_min: number;
  bid_max: number;
  target: number;
  raw_bid: number;
  even_bid: number;
  clamped: string | null;
  yellow_wp_at_even: number;
  approx_horizon: boolean;
  ms: number;
  curve: LatBidCurvePoint[];
  state: string;
  money: [number, number];
  auction: null | LatBidAuctionHvE | LatBidAuctionEvE;
}

export type OpeningGoldInfo =
  | { mode: "fixed"; bid: number }
  | {
      mode: "even";
      settledBid: number;
      rawBid: number;
      yellowWpAtEven: number;
      target?: number;
      clamped?: string | null;
      approxHorizon?: boolean;
    }
  | {
      mode: "auction";
      humanBid: number;
      engineBid: number;
      mean: number;
      settledBid: number;
      humanSide: 0 | 1;
      tieBroken: boolean;
      approxHorizon?: boolean;
    }
  | {
      mode: "eve_auction";
      engineABid: number;
      engineBBid: number;
      mean: number;
      settledBid: number;
      yellowEngine: "a" | "b";
      blueEngine: "a" | "b";
      tieBroken: boolean;
      approxHorizon?: boolean;
    };

/** Convert a `GET /latapi/bid` response into UI `OpeningGoldInfo`. */
export function openingGoldFromBidResponse(res: LatBidResponse): OpeningGoldInfo {
  if (res.auction && res.auction.mode === "auction") {
    return {
      mode: "auction",
      humanBid: res.auction.human_bid,
      engineBid: res.auction.engine_bid,
      mean: res.auction.mean,
      settledBid: res.auction.settled_bid,
      humanSide: res.auction.human_side === "yellow" ? 0 : 1,
      tieBroken: res.auction.tie_broken,
      approxHorizon: res.approx_horizon,
    };
  }
  if (res.auction && res.auction.mode === "eve_auction") {
    return {
      mode: "eve_auction",
      engineABid: res.auction.engine_a_bid,
      engineBBid: res.auction.engine_b_bid,
      mean: res.auction.mean,
      settledBid: res.auction.settled_bid,
      yellowEngine: res.auction.yellow_engine,
      blueEngine: res.auction.blue_engine,
      tieBroken: res.auction.tie_broken,
      approxHorizon: res.approx_horizon,
    };
  }
  return {
    mode: "even",
    settledBid: res.even_bid,
    rawBid: res.raw_bid,
    yellowWpAtEven: res.yellow_wp_at_even,
    target: res.target,
    clamped: res.clamped,
    approxHorizon: res.approx_horizon,
  };
}

export interface FormattedOpeningGold {
  /** Compact full summary for the Turn Card strip and MoveList opening chip. */
  text: string;
  /** Tooltip / extended explanation (including `~30t horizon` note when applicable). */
  title: string;
  /** True when the net's ~30-turn value-head horizon approximated a >30t / ∞ game. */
  approxHorizon: boolean;
}

const APPROX_HORIZON_NOTE =
  "~30t horizon: net value head sees at most 30 turns left, so bids for >30t or ∞ games are approximate.";

function fmtAvgNum(n: number): string {
  if (!Number.isFinite(n) || Math.abs(n) < 1e-6) return "0";
  const sign = n < 0 ? "-" : "";
  return `${sign}${fmtBidMagnitude(n)}`;
}

/** Format an `OpeningGoldInfo` record for display in the Turn Card strip and MoveList chip. */
export function formatOpeningGold(info: OpeningGoldInfo): FormattedOpeningGold {
  if (info.mode === "fixed") {
    const label = formatBidLabel(info.bid);
    return {
      text: `Start: ${label}`,
      title: `Fixed starting gold: ${label}`,
      approxHorizon: false,
    };
  }
  if (info.mode === "even") {
    const label = formatBidLabel(info.settledBid);
    const wpPct = Math.round(info.yellowWpAtEven * 100);
    const text = `Even bid: ${label} (net ${fmtSignedBid(info.rawBid)} · Y ${wpPct}%)`;
    const notes: string[] = [text];
    if (info.clamped) notes.push(`clamped at ${info.clamped}`);
    if (info.approxHorizon) notes.push(APPROX_HORIZON_NOTE);
    return {
      text,
      title: notes.join(" — "),
      approxHorizon: !!info.approxHorizon,
    };
  }
  if (info.mode === "auction") {
    const sideStr = info.humanSide === 0 ? "Yellow" : "Blue";
    const tieStr = info.tieBroken ? " · tie-break" : "";
    const text = `Auction: You ${formatBidLabel(info.humanBid)} · Net ${formatBidLabel(info.engineBid)} (avg ${fmtAvgNum(info.mean)}) → ${formatBidLabel(info.settledBid)} · You play ${sideStr}${tieStr}`;
    const notes: string[] = [text];
    if (info.approxHorizon) notes.push(APPROX_HORIZON_NOTE);
    return {
      text,
      title: notes.join(" — "),
      approxHorizon: !!info.approxHorizon,
    };
  }
  const singleNet = Math.abs(info.engineABid - info.engineBBid) <= 1e-6;
  const text = singleNet
    ? `EvE Bid: Net ${fmtSignedBid(info.engineABid)} (single net · random side/round) → ${formatBidLabel(info.settledBid)}`
    : `EvE Bid: A ${formatBidLabel(info.engineABid)} · B ${formatBidLabel(info.engineBBid)} (avg ${fmtAvgNum(info.mean)}) → ${formatBidLabel(info.settledBid)} · Y=${info.yellowEngine.toUpperCase()}${info.tieBroken ? " · tie-break" : ""}`;
  const notes: string[] = [text];
  if (info.approxHorizon) notes.push(APPROX_HORIZON_NOTE);
  return {
    text,
    title: notes.join(" — "),
    approxHorizon: !!info.approxHorizon,
  };
}
