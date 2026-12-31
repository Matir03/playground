/**
 * Live Minions on a 7×7 or 10×10 hex board, detected at runtime from the
 * payload length (`boardModel.ts`). Each seat is a human, the engine's greedy
 * mover or the trained net; the Rust engine owns the rules and validates every
 * move, so everything computed here is highlighting and inspection only.
 *
 * Wire formats: `boardModel.ts` (state) and `history.ts` `moveLabel` (moves:
 * `[0,from,to]` move, `[1,from,to]` attack, `[2,unit]` buy, `[3,unit,at]`
 * spawn, `[4]` end phase, `[5,c0,c1,...]` cyclic move).
 *
 * A *turn* is a sequence of moves, not one move: attack phase (walk and strike
 * with each piece), then spawn phase (buy units, place them next to a
 * spawner), then "End turn". The engine seat is therefore asked for a move once
 * per ply, not once per turn.
 *
 * Every request is tied to the record node it was made from: replies are
 * recorded under that node with `H.pushAt` (never under whatever happens to be
 * current when they land), analysis replies are dropped once the board has
 * moved on (`navGen`), and leaving the board aborts the engine's search.
 */

import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
  type MutableRefObject,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { create } from "@bufbuild/protobuf";
import type { Client } from "@connectrpc/connect";
import { ConnectError } from "@connectrpc/connect";
import {
  GameId,
  type GameHandle,
  type GameState,
  GameStateSchema,
  type Move,
  MoveSchema,
  Outcome,
  Player,
} from "../../gen/playground/game/game_pb";
import {
  type EngineService,
  EnginePlayer,
  NewGameRequestSchema,
  ApplyMoveRequestSchema,
  RequestMoveRequestSchema,
  SearchBudgetSchema,
  AnalyzeRequestSchema,
  ApplyTurnRequestSchema,
  type AnalyzeResponse,
  SessionRequestSchema,
  type SessionRequest,
  type SessionResponse,
  ForceVisitSchema,
  AddChildSchema,
} from "../../gen/playground/engine/engine_pb";
import { useShortcuts } from "../../lib/shortcuts";
import { getUrlParam } from "../../lib/urlState";
import * as H from "./history";
import { BUYABLE, FALLBACK_UNIT_NAMES, NUM_UNITS_EXT, SIDE_FILL, UNITS } from "./units";
import { type LiveTurnDraft, MoveList } from "./MoveList";
import { LatticePanel } from "./LatticePanel";
import { DEFAULT_N } from "./size";
import {
  type BoardSpec,
  type DecodedBoard,
  type GoldMode,
  type LatBidResponse,
  type OpeningGoldInfo,
  type StagedSpawnOp,
  BASE_INCOME,
  BID_MAX,
  BID_MIN,
  DEFAULT_BID,
  DEFAULT_POINTS_TO_WIN,
  MOVE_EXILE_TAG,
  PHASE_ATTACK,
  PHASE_SPAWN,
  advanceCycleChain,
  applyStagedSpawns,
  attackTargets,
  buyableUnitsFor,
  bytesToHex,
  canAttackPiece,
  canExilePiece,
  canMovePiece,
  canResignBoard,
  canSwapUnits,
  clampBid,
  cycleClosers,
  decodeBoard,
  decodeGameState,
  effectiveGoldMode,
  encodeBoard,
  encodeCell,
  encodeDiscardSpellMove,
  encodeExileMove,
  encodePickSpellMove,
  encodeResignMove,
  formatBidLabel,
  formatOpeningGold,
  futureAttackTargets,
  getBoardSpec,
  graveyardsHeld,
  hasAttacked,
  hasMoved,
  hexToBytes,
  initialBoard,
  initialRandomMapBoard,
  initialStandardMapBoard,
  isExhausted,
  isMatchStart,
  isValidStateHex,
  minimalMovementAttackOrigin,
  moveTargets,
  netWorth,
  openingGoldFromBidResponse,
  pieceSide,
  pieceUnit,
  removeUnitActionFromTurn,
  replayMovesLocal,
  ringTargets,
  shortestMovePath,
  spawnCells,
  summarizeBoard,
  tryDecodeBoard,
  unitAt,
  unitDefFor,
  withStartingBid,
} from "./boardModel";
import { diffPositions, type PositionDiff } from "./diff";
import {
  type GenBidResponse,
  type GenBoardApplyResponse,
  type GenMoveResponse,
  type GenNewResponse,
  type GenPlanResponse,
  type LatConfigResponse,
  type MatchJson,
  type NewGameConfig,
  type Stage1StepSummary,
  applyColorAssignment,
  defaultNewGameConfig,
  formatGeneralingMoveToken,
  formatGeneralingSummaryLabel,
  isGeneralingActive,
  loadNewGameConfig,
  needsNecroPick,
  normalizeBoardMvs,
  postLatApi,
  randomizeSeatColors,
  saveNewGameConfig,
  summarizeActiveSettings,
} from "./generaling";
import { NewGameModal } from "./NewGameModal";
import { TechlinePanel } from "./TechlinePanel";
import {
  type LegalMoveItem,
  type LegalMovesResponse,
  MAX_SPELLS_WAVE,
  type NewGameApiResponse,
  type SpellCatalogResponse,
  type SpellStateJson,
  TERRAINS,
  setRuntimeSpellCatalog,
  spellMetaById,
} from "./spells";
import {
  type OfferPreviewMoves,
  type PickedOfferInfo,
  SpellPanel,
  type SpellCastSelection,
  computeSpellTargeting,
  legalMovesForSelection,
  resolveSpellCellClick,
} from "./SpellPanel";
import { marksOf } from "./turnLabels";
import { BOARD_COLORS, HexBoard, Piece, UnitIcon } from "./TurnBoard";
import { EconomyHud, EvalBar, ShortcutHelpButton, UnitInspectorCard } from "./InspectorHud";
import {
  AnalysisTree,
  KernelMatrix,
  displayOrder,
  lineKeys,
  nodeAt,
  sameTurn,
  type SortKey,
} from "./Analysis";
import { SearchConfigPanel } from "./SearchConfig";
import {
  DEFAULT_GRACE_SECS,
  DEFAULT_TC,
  TC_LIMITS,
  TimeControlBar,
  clampSetting,
  sanitizeTC,
  unlockAudio,
  type ClockView,
  type SideTC,
} from "./TimeControl";

// ── compatibility exports ────────────────────────────────────────────────────
//
// Other views still import these from here; new code should use `./units`,
// `./TurnBoard` and `getBoardSpec(d.n)` instead.

export { SIDE_FILL, Piece };
/** Width of the default-size board's SVG (LatticePanel sizes a column with it). */
export const SVG_W = getBoardSpec(DEFAULT_N).svgW;

// ── decoding ─────────────────────────────────────────────────────────────────

/** The decoded position of a state (cached per object), or null when its
 *  payload is not a valid 7×7 / 10×10 state. */
function safeDecode(st: GameState | null | undefined): DecodedBoard | null {
  if (!st) return null;
  try {
    return decodeGameState(st);
  } catch {
    return null;
  }
}

function gameStateFromDecoded(decoded: DecodedBoard, payload: Uint8Array = encodeBoard(decoded)): GameState {
  const outcome =
    decoded.winner === 1
      ? Outcome.FIRST_WINS
      : decoded.winner === 2
        ? Outcome.SECOND_WINS
        : decoded.winner === 3
          ? Outcome.DRAW
          : Outcome.IN_PROGRESS;
  return create(GameStateSchema, {
    gameId: GameId.MINIONS,
    payload,
    toMove: decoded.side === 0 ? Player.FIRST : Player.SECOND,
    outcome,
    ply: decoded.ply,
  });
}

export function gameStateFromHex(hex: string): GameState | null {
  try {
    const payload = hexToBytes(hex);
    return gameStateFromDecoded(decodeBoard(payload), payload);
  } catch {
    return null;
  }
}

/** Whose turn a position is in, which is what the record's turn boundaries
 *  are made of. Module level, so every render shares one function; decoding
 *  is cached per GameState. */
const turnInfo: H.TurnInfo = (st) => {
  const d = safeDecode(st);
  return d ? { turn: d.turn, side: d.side, postResetSameTurn: d.postResetSameTurn } : { turn: 0, side: 0 };
};

const errText = (e: unknown) => (e instanceof ConnectError || e instanceof Error ? e.message : String(e));

/** A record line of opaque turn encodings as a map key. */
const lineKey = (line: Uint8Array[]) => line.map((t) => Array.from(t).join(",")).join("|");

/** A callback with a stable identity that always runs the latest `fn`. */
function useStableCallback<A extends unknown[], R>(fn: (...a: A) => R): (...a: A) => R {
  const ref = useRef(fn);
  ref.current = fn;
  return useCallback((...a: A) => ref.current(...a), []);
}

// ── presentation ─────────────────────────────────────────────────────────────

type Seat = "human" | "solver" | "net";
const SEAT_LABELS: Record<Seat, string> = {
  human: "Human",
  solver: "Greedy",
  net: "Net",
};
// The net is a *turn*-level policy, so it goes through EXTERNAL (the engine
// drives it in-process from local weights) rather than NN, which is the model
// server's per-move interface and cannot express a whole-turn action.
const SEAT_PLAYER: Record<"solver" | "net", EnginePlayer> = {
  solver: EnginePlayer.SOLVER,
  net: EnginePlayer.EXTERNAL,
};

const SIDE_LABEL = ["Yellow (first)", "Blue (second)"] as const;
const SIDE_INK = ["#4a3506", "#ffffff"] as const;
/** Side colours as text on the dark analysis surface (>= 4.5:1). */
const SIDE_TEXT_DARK = ["#facc15", "#60a5fa"] as const;

const POINTS_TO_WIN_STORAGE_KEY = "minions.pointsToWin.v1";
const POINTS_TO_WIN_OPTIONS: readonly { value: number; label: string }[] = [
  { value: 1, label: "1 pt" },
  { value: 2, label: "2 pts" },
  { value: 3, label: "3 pts" },
];
const VALID_POINTS_TO_WIN = new Set(POINTS_TO_WIN_OPTIONS.map((o) => o.value));

const TURN_CAP_STORAGE_KEY = "minions.turnCap.v1";
const TURN_CAP_OPTIONS: readonly { value: number; label: string }[] = [
  { value: 0, label: "∞" },
  { value: 30, label: "30t" },
  { value: 40, label: "40t" },
  { value: 50, label: "50t" },
  { value: 60, label: "60t" },
];
const VALID_TURN_CAPS = new Set(TURN_CAP_OPTIONS.map((o) => o.value));

const GOLD_MODE_STORAGE_KEY = "minions.goldMode.v1";
const FIXED_BID_STORAGE_KEY = "minions.fixedBid.v1";
const HUMAN_BID_STORAGE_KEY = "minions.humanBid.v1";
const VALID_GOLD_MODES = new Set<GoldMode>(["fixed", "even", "auction"]);

interface BidConfig {
  canBid: boolean;
  bidMin: number;
  bidMax: number;
  bidTarget: number;
}

interface AuctionSnapshot {
  hist: H.History | null;
  handle: GameHandle | null;
  handleAt: number | null;
  firstSeat: Seat;
  secondSeat: Seat;
  openingGold: OpeningGoldInfo | null;
}

interface PendingAuction {
  /** Turn-0 state hex (`money = [0, 0]`) of the previewed map awaiting human bid. */
  baseHex: string;
  /** Optional Generaling `MatchState` token (`m1:...`) when auctioning a Generaling match. */
  matchState?: string | null;
  /** Optional Generaling `MatchJson` preview while awaiting the human bid. */
  matchJson?: MatchJson | null;
  /** Snapshot of the game before entering sealed-bid mode, restored on Cancel. */
  snapshot: AuctionSnapshot | null;
  /** True while `/latapi/bid` or `/latapi/gen_bid` is in flight after Submit. */
  submitting: boolean;
}

interface NewGameOpts {
  defaultTurnCap?: number;
  defaultPointsToWin?: number;
  defaultBid?: number;
  openingGold?: OpeningGoldInfo | null;
}

function fixedOpeningFromDecoded(d: DecodedBoard | null): OpeningGoldInfo | null {
  if (!d || !isMatchStart(d) || d.ply !== 0) return null;
  if (d.money[0] > 0 && d.money[1] > 0) return null;
  return { mode: "fixed", bid: d.money[1] - d.money[0] };
}

/** Which of the endings this was, read back off the final position. */
function endReason(d: DecodedBoard, o: Outcome): string {
  const mpSuffix = d.pointsToWin > 1 ? ` (${d.scores[0]}–${d.scores[1]}, first to ${d.pointsToWin})` : "";
  if (o === Outcome.DRAW) {
    return d.turnCap > 0
      ? `turn ${d.turn}/${d.turnCap} cap reached with ${d.pointsToWin > 1 ? `score ${d.scores[0]}–${d.scores[1]} and ` : ""}net worth level at $${netWorth(d, 0)}`
      : `draw at turn ${d.turn} with net worth level at $${netWorth(d, 0)}`;
  }
  const loser = o === Outcome.FIRST_WINS ? 1 : 0;
  const winner = 1 - loser;
  const necroAlive = d.cells.some((c) => c !== 0 && pieceSide(c) === loser && !!unitDefFor(d, loser, pieceUnit(c)).necromancer);
  if (!necroAlive) return `${SIDE_LABEL[loser]}'s necromancer was destroyed${mpSuffix}`;
  const held = graveyardsHeld(d, winner);
  // A graveyard win is decided at the end of the loser's turn, so the winner is
  // to move; anything else at the turn cap was adjudicated on score/net worth.
  if (d.side === winner && held >= d.spec.graveyardsToWin) {
    return `${SIDE_LABEL[winner]} held ${held} of the ${d.graveyardCells.length} graveyards at the end of ${SIDE_LABEL[loser]}'s turn${mpSuffix}`;
  }
  if (d.scores[winner] >= d.pointsToWin && (d.turnCap === 0 || d.turn < d.turnCap)) {
    return `${SIDE_LABEL[loser]} resigned the board${mpSuffix}`;
  }
  if (d.pointsToWin > 1 && d.scores[winner] !== d.scores[loser]) {
    return d.turnCap > 0
      ? `turn ${d.turn}/${d.turnCap} cap reached — ${SIDE_LABEL[winner]} ahead on board points (${d.scores[0]}–${d.scores[1]})`
      : `turn ${d.turn} — ${SIDE_LABEL[winner]} ahead on board points (${d.scores[0]}–${d.scores[1]})`;
  }
  return d.turnCap > 0
    ? `turn ${d.turn}/${d.turnCap} cap reached — ${SIDE_LABEL[winner]} ahead on net worth, $${netWorth(d, winner)} to $${netWorth(d, loser)}${mpSuffix}`
    : `turn ${d.turn} — ${SIDE_LABEL[winner]} ahead on net worth, $${netWorth(d, winner)} to $${netWorth(d, loser)}${mpSuffix}`;
}

function outcomeLabel(o: Outcome, d?: DecodedBoard | null): string {
  const isMp = !!d && d.pointsToWin > 1;
  switch (o) {
    case Outcome.FIRST_WINS:
      return isMp ? `Yellow wins match (${d.scores[0]}–${d.scores[1]})` : "Yellow takes the board";
    case Outcome.SECOND_WINS:
      return isMp ? `Blue wins match (${d.scores[0]}–${d.scores[1]})` : "Blue takes the board";
    case Outcome.DRAW:
      return d && d.turnCap > 0
        ? `Draw — level on net worth at turn ${d.turnCap} cap`
        : "Draw — level on net worth";
    default:
      return "";
  }
}

/** A turn being played out on the board to add to the analysis tree. Its moves
 *  go to a scratch game started from `start`, never to the real one. */
interface Compose {
  /** Monotonic session token identifying this compose session across lazy handle recreations. */
  id: number;
  /** Scratch server handle sitting at `state`, or null when rewound locally (synced on next RPC). */
  handle: GameHandle | null;
  start: GameState;
  state: GameState;
  moves: Uint8Array[];
  /** The line to the node the turn is added under; empty = the root. */
  at: Uint8Array[];
  atLabels: string[];
}

interface Walk {
  line: Uint8Array[];
  labels: string[];
  at: AnalyzeResponse;
}

/** The per-turn clock of a timed match. Lives in a ref: it ticks outside React. */
interface ClockState {
  key: string | null;
  side: number | null;
  timed: boolean;
  used: number;
  since: number | null;
  /** Standalone clock pause toggled in `ClockPanel`. */
  paused: boolean;
  /** The human's turn was already ended for running out of time. */
  expired: boolean;
}
const freshClock = (): ClockState => ({ key: null, side: null, timed: false, used: 0, since: null, paused: false, expired: false });

/** Lightweight external store for hex hover, pin & shop hover state so
 *  `BoardView` (Col 1) and `LiveUnitInspector` (Col 2) stay synchronized
 *  without re-rendering `MinionsBoard`, `MoveList`, `ClockPanel`, or `LatticePanel`. */
interface InspectSnap {
  hovered: number | null;
  pinned: number | null;
  shopUnit: number | null;
  shopSide: number | null;
}

class InspectStore {
  private snap: InspectSnap = { hovered: null, pinned: null, shopUnit: null, shopSide: null };
  private listeners = new Set<() => void>();

  subscribe = (cb: () => void) => {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  };

  getSnapshot = () => this.snap;

  private emit(next: InspectSnap) {
    if (
      next.hovered === this.snap.hovered &&
      next.pinned === this.snap.pinned &&
      next.shopUnit === this.snap.shopUnit &&
      next.shopSide === this.snap.shopSide
    ) {
      return;
    }
    this.snap = next;
    for (const cb of this.listeners) cb();
  }

  setHovered = (hovered: number | null) => {
    if (hovered !== null) {
      this.emit({ ...this.snap, hovered, shopUnit: null, shopSide: null });
      return;
    }
    if (hovered === this.snap.hovered) return;
    this.emit({ ...this.snap, hovered });
  };

  setPinned = (pinned: number | null) => {
    if (pinned === this.snap.pinned) return;
    this.emit({ ...this.snap, pinned });
  };

  setShopUnit = (shopUnit: number | null, shopSide?: number) => {
    const nextSide = shopUnit === null ? null : (shopSide ?? null);
    if (shopUnit === this.snap.shopUnit && nextSide === this.snap.shopSide) return;
    this.emit({ ...this.snap, shopUnit, shopSide: nextSide });
  };

  togglePin = (cell: number) => {
    this.emit({ ...this.snap, pinned: this.snap.pinned === cell ? null : cell });
  };

  reset = () => {
    this.emit({ hovered: null, pinned: null, shopUnit: null, shopSide: null });
  };
}

// ── tactical path / move-and-attack / drag helpers ───────────────────────────

/** Map each enemy cell reachable ONLY via move-then-attack (not immediately
 *  attackable from `from`) to its minimal-step empty move destination `m`. */
function computeFutureAttackMap(d: DecodedBoard, from: number): Map<number, number> {
  const out = new Map<number, number>();
  for (const target of futureAttackTargets(d, from)) {
    const origin = minimalMovementAttackOrigin(d, from, target);
    if (origin !== null) out.set(target, origin);
  }
  return out;
}

/** Nearest legal hex to SVG point `(svgX, svgY)` within `maxDist` (inward snap). */
function nearestLegalHex(
  svgX: number,
  svgY: number,
  legalCells: Iterable<number>,
  spec: BoardSpec,
  flipped: boolean,
  maxDist = spec.R * 1.5,
): number | null {
  let best: number | null = null;
  let bestDist = maxDist;
  for (const cell of legalCells) {
    const hx = flipped ? spec.svgW - spec.px(cell) : spec.px(cell);
    const hy = flipped ? spec.svgH - spec.py(cell) : spec.py(cell);
    const dist = Math.hypot(hx - svgX, hy - svgY);
    if (dist <= bestDist) {
      bestDist = dist;
      best = cell;
    }
  }
  return best;
}

type RedoItem =
  | { kind: "engine"; payload: Uint8Array }
  | { kind: "staged"; op: StagedSpawnOp }
  | { kind: "gen"; moveKey: string };

type ActiveDrag =
  | {
      kind: "piece";
      from: number;
      cellByte: number;
      pstate: number;
      clientX: number;
      clientY: number;
      svgX: number;
      svgY: number;
      inBoard: boolean;
      snapCell: number | null;
      moveSet: Set<number>;
      attackSet: Set<number>;
      futureAttackMap: Map<number, number>;
      swapSet: Set<number>;
    }
  | {
      kind: "shop";
      unit: number;
      side: number;
      needsBuy: boolean;
      clientX: number;
      clientY: number;
      svgX: number;
      svgY: number;
      inBoard: boolean;
      snapCell: number | null;
      spawnSet: Set<number>;
    };

/** Lightweight external store for active drag state so 60fps pointer moves only
 *  re-render the SVG drag overlay & floating badge, never the full workspace. */
class DragStore {
  private snap: ActiveDrag | null = null;
  private listeners = new Set<() => void>();

  subscribe = (cb: () => void) => {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  };

  getSnapshot = () => this.snap;

  set = (next: ActiveDrag | null) => {
    if (next === null && this.snap === null) return;
    this.snap = next;
    for (const cb of this.listeners) cb();
  };
}

const DRAG_THRESHOLD_PX = 6;

// Crisp inline SVG transport icons (avoids Linux Chromium Unicode tofu for ⏮/⏭/⏸).
const ICON_STYLE: CSSProperties = { display: "block", width: 12, height: 12, flex: "0 0 auto" };
const IconSkipStart = () => (
  <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden style={ICON_STYLE}>
    <rect x="1.5" y="2" width="1.6" height="8" rx="0.4" />
    <polygon points="10.5,2 4.2,6 10.5,10" />
  </svg>
);
const IconStepBack = () => (
  <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden style={ICON_STYLE}>
    <polygon points="9,2 3,6 9,10" />
  </svg>
);
const IconStepFwd = () => (
  <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden style={ICON_STYLE}>
    <polygon points="3,2 9,6 3,10" />
  </svg>
);
const IconSkipEnd = () => (
  <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden style={ICON_STYLE}>
    <polygon points="1.5,2 7.8,6 1.5,10" />
    <rect x="8.9" y="2" width="1.6" height="8" rx="0.4" />
  </svg>
);
const IconPause = () => (
  <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden style={ICON_STYLE}>
    <rect x="2.2" y="2" width="2.6" height="8" rx="0.6" />
    <rect x="7.2" y="2" width="2.6" height="8" rx="0.6" />
  </svg>
);
const IconPlay = () => (
  <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden style={ICON_STYLE}>
    <polygon points="3,1.8 10.2,6 3,10.2" />
  </svg>
);

// ── MinionsBoard ─────────────────────────────────────────────────────────────

export interface MinionsTopBarProps {
  onBack: () => void;
  onHelp: () => void;
  statusBadge?: ReactNode;
}

function overlayMapOnDecodedBoard(
  base: DecodedBoard,
  mapId: string,
): DecodedBoard {
  const spec = base.spec;
  const mapped =
    mapId === "random"
      ? initialRandomMapBoard(spec, { withWater: true, turnCap: base.turnCap, pointsToWin: base.pointsToWin })
      : mapId === "default"
        ? initialBoard(spec, { turnCap: base.turnCap, pointsToWin: base.pointsToWin })
        : initialStandardMapBoard(spec, mapId, { turnCap: base.turnCap, pointsToWin: base.pointsToWin });
  return {
    ...base,
    graveyardMask: mapped.graveyardMask,
    waterMask: mapped.waterMask,
    isGraveyard: mapped.isGraveyard,
    graveyardCells: mapped.graveyardCells,
    isWater: mapped.isWater,
    waterCells: mapped.waterCells,
  };
}

export function MinionsBoard({
  client,
  topBar,
}: {
  client: Client<typeof EngineService>;
  topBar?: MinionsTopBarProps;
}) {
  // ── record & server handle ────────────────────────────────────────────────
  //
  // Every move that reaches the server is recorded in `hist`, whoever played
  // it. The tree owns the positions (the position on the board is always the
  // current node's); `handle` is just whichever one the server happens to be
  // sitting on, tracked by `handleAt` so a sync can be skipped when it would
  // be a no-op. The server has no rewind, so moving to an earlier node means
  // replaying from a fresh game -- `ensureAt` does that, and only when a
  // position is actually used rather than merely looked at.
  const [hist, setHistState] = useState<H.History | null>(null);
  const histRef = useRef<H.History | null>(null);
  /** Replace the record. Kept in a ref too, so async code reads (and builds
   *  on) the latest record rather than the one its closure captured. */
  const commitHist = useCallback((next: H.History | null) => {
    histRef.current = next;
    setHistState(next);
  }, []);
  const curNode = hist ? H.node(hist, hist.current) : undefined;
  const state = curNode?.state ?? null;
  const curMatchState = curNode?.matchState ?? null;
  const curMatchJson = curNode?.matchJson ?? null;
  const curBoardMvs = curNode?.boardMvs ?? [];
  const isGeneralingMatch = Boolean(curMatchState && curMatchJson);
  const inGeneralingPhase = isGeneralingMatch && isGeneralingActive(curMatchJson);
  const inPickNecroPhase = isGeneralingMatch && needsNecroPick(curMatchJson);
  const isBoardBlockedByGen = (mj: MatchJson | null | undefined): boolean =>
    Boolean(mj && !mj.terminal && (needsNecroPick(mj) || mj.phase === "between_color" || mj.phase === "spell_reveal"));
  const genExtraCreditOf = (mj: MatchJson | null | undefined, board: DecodedBoard): number => {
    if (!mj) return 0;
    if (typeof mj.spendable_budget === "number") return Math.max(0, mj.spendable_budget - board.money[board.side]);
    return Math.max(0, mj.payable_capacity ?? 0);
  };
  const boardBlockedByGen = isGeneralingMatch && isBoardBlockedByGen(curMatchJson);

  const [handle, setHandleState] = useState<GameHandle | null>(null);
  const handleRef = useRef<GameHandle | null>(null);
  const setHandle = useCallback((h: GameHandle | null) => {
    handleRef.current = h;
    setHandleState(h);
  }, []);
  const handleAt = useRef<number | null>(null);

  const [firstSeat, setFirstSeat] = useState<Seat>("human");
  const [secondSeat, setSecondSeat] = useState<Seat>("solver");
  const seatsRef = useRef<[Seat, Seat]>([firstSeat, secondSeat]);
  seatsRef.current = [firstSeat, secondSeat];
  const seatOf = (st: GameState): Seat => (st.toMove === Player.FIRST ? seatsRef.current[0] : seatsRef.current[1]);

  const [thinking, setThinking] = useState(false);
  /** Bot eval carried across turns so the delta a move caused stays readable.
   *  Keyed by *game turn*, not ply (the seat answers many plies per turn), and
   *  stored as mover win probability in `[0, 1]` (converted from gRPC `bestValue` in `[-1, 1]`). */
  const [evalState, setEvalState] = useState<{
    cur: { turn: number; side: 0 | 1; value: number };
    prev: { turn: number; side: 0 | 1; value: number } | null;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusyState] = useState(false);
  const busyRef = useRef(false);
  const setBusy = useCallback((v: boolean) => {
    busyRef.current = v;
    setBusyState(v);
  }, []);
  const [syncing, setSyncing] = useState(false);

  // ── analysis ──────────────────────────────────────────────────────────────
  //
  // Looking without playing. `session` is the search on the record's current
  // position; `walk` is the variation being viewed, which never touches the
  // game — the engine applies it to a copy and the board renders what comes
  // back.
  const [selectedPointsToWin, setSelectedPointsToWin] = useState<number>(() => {
    try {
      const raw = localStorage.getItem(POINTS_TO_WIN_STORAGE_KEY);
      if (raw !== null) {
        const parsed = Number(raw);
        if (Number.isInteger(parsed) && VALID_POINTS_TO_WIN.has(parsed)) return parsed;
      }
    } catch {
      /* ignore storage errors */
    }
    return DEFAULT_POINTS_TO_WIN;
  });
  const selectedPointsToWinRef = useRef(selectedPointsToWin);
  selectedPointsToWinRef.current = selectedPointsToWin;
  const persistSelectedPointsToWin = useCallback((ptw: number) => {
    setSelectedPointsToWin(ptw);
    selectedPointsToWinRef.current = ptw;
    try {
      localStorage.setItem(POINTS_TO_WIN_STORAGE_KEY, String(ptw));
    } catch {
      /* ignore storage errors */
    }
  }, []);

  const [selectedTurnCap, setSelectedTurnCap] = useState<number>(() => {
    try {
      const raw = localStorage.getItem(TURN_CAP_STORAGE_KEY);
      if (raw !== null) {
        const parsed = Number(raw);
        if (Number.isInteger(parsed) && VALID_TURN_CAPS.has(parsed)) return parsed;
      }
    } catch {
      /* ignore storage errors */
    }
    return 0;
  });
  const selectedTurnCapRef = useRef(selectedTurnCap);
  selectedTurnCapRef.current = selectedTurnCap;
  const persistSelectedTurnCap = useCallback((cap: number) => {
    setSelectedTurnCap(cap);
    selectedTurnCapRef.current = cap;
    try {
      localStorage.setItem(TURN_CAP_STORAGE_KEY, String(cap));
    } catch {
      /* ignore storage errors */
    }
  }, []);

  // ── starting gold / engine bid modes ──────────────────────────────────────
  const [goldMode, setGoldMode] = useState<GoldMode>(() => {
    try {
      const raw = localStorage.getItem(GOLD_MODE_STORAGE_KEY);
      if (raw && VALID_GOLD_MODES.has(raw as GoldMode)) return raw as GoldMode;
    } catch {
      /* ignore storage errors */
    }
    return "fixed";
  });
  const persistGoldMode = useCallback((mode: GoldMode) => {
    setGoldMode(mode);
    try {
      localStorage.setItem(GOLD_MODE_STORAGE_KEY, mode);
    } catch {
      /* ignore storage errors */
    }
  }, []);

  const [fixedBid, setFixedBid] = useState<number>(() => {
    try {
      const raw = localStorage.getItem(FIXED_BID_STORAGE_KEY);
      if (raw !== null) {
        const parsed = Number(raw);
        if (Number.isFinite(parsed)) return Math.round(clampBid(parsed));
      }
    } catch {
      /* ignore storage errors */
    }
    return DEFAULT_BID;
  });
  const fixedBidRef = useRef(fixedBid);
  fixedBidRef.current = fixedBid;
  const persistFixedBid = useCallback((bid: number) => {
    const clamped = Math.round(clampBid(bid));
    setFixedBid(clamped);
    fixedBidRef.current = clamped;
    try {
      localStorage.setItem(FIXED_BID_STORAGE_KEY, String(clamped));
    } catch {
      /* ignore storage errors */
    }
  }, []);

  const [humanBid, setHumanBid] = useState<number>(() => {
    try {
      const raw = localStorage.getItem(HUMAN_BID_STORAGE_KEY);
      if (raw !== null) {
        const parsed = Number(raw);
        if (Number.isFinite(parsed)) return clampBid(parsed);
      }
    } catch {
      /* ignore storage errors */
    }
    return DEFAULT_BID;
  });
  const [humanBidInput, setHumanBidInput] = useState<string>(() => String(humanBid));
  const persistHumanBid = useCallback((bid: number, min = BID_MIN, max = BID_MAX) => {
    const clamped = clampBid(bid, min, max);
    setHumanBid(clamped);
    setHumanBidInput(String(clamped));
    try {
      localStorage.setItem(HUMAN_BID_STORAGE_KEY, String(clamped));
    } catch {
      /* ignore storage errors */
    }
  }, []);

  const [bidConfig, setBidConfig] = useState<BidConfig>({
    canBid: false,
    bidMin: BID_MIN,
    bidMax: BID_MAX,
    bidTarget: 0.5,
  });
  const [openingGold, setOpeningGoldState] = useState<OpeningGoldInfo | null>(null);
  const openingGoldRef = useRef<OpeningGoldInfo | null>(null);
  const setOpeningGold = useCallback((next: OpeningGoldInfo | null) => {
    openingGoldRef.current = next;
    setOpeningGoldState(next);
  }, []);
  const [pendingAuction, setPendingAuctionState] = useState<PendingAuction | null>(null);
  const pendingAuctionRef = useRef<PendingAuction | null>(null);
  const setPendingAuction = useCallback(
    (next: PendingAuction | null | ((prev: PendingAuction | null) => PendingAuction | null)) => {
      const resolved = typeof next === "function" ? next(pendingAuctionRef.current) : next;
      pendingAuctionRef.current = resolved;
      setPendingAuctionState(resolved);
    },
    [],
  );
  const [biddingBusy, setBiddingBusy] = useState(false);
  const bidAbortRef = useRef<AbortController | null>(null);
  const abortBid = useCallback(() => {
    bidAbortRef.current?.abort();
    bidAbortRef.current = null;
  }, []);

  const [analysisOn, setAnalysisOn] = useState(false);
  // Optional deep-link params from the Minions UI (`/playground` -> `?view=play&game=minions&search=ID&state=HEX`).
  const deepLinkSearchId = useMemo(() => {
    const raw = getUrlParam("search");
    if (!raw) return null;
    const parsed = Number(raw);
    return Number.isInteger(parsed) && parsed > 0 ? parsed : null;
  }, []);
  const deepLinkStateHex = useMemo(() => {
    const raw = getUrlParam("state")?.trim() ?? "";
    return isValidStateHex(raw) ? raw : null;
  }, []);
  // The lattice player's searches (engine started with --lattice-net): hidden by
  // default (toggle via the toolbar `Lattice` button), unless deep-linked via `?search=`.
  const [latticeAvail, setLatticeAvail] = useState(false);
  const [latticeHidden, setLatticeHidden] = useState(() => deepLinkSearchId === null);
  const [genServerCfg, setGenServerCfg] = useState<{ canGeneraling: boolean; defaultGeneraling: boolean }>({
    canGeneraling: false,
    defaultGeneraling: false,
  });
  const [newGameModalOpen, setNewGameModalOpen] = useState(false);
  const [newGameCfg, setNewGameCfg] = useState<NewGameConfig>(() => loadNewGameConfig(defaultNewGameConfig()));
  const [doomRebateRequired, setDoomRebateRequired] = useState(0);
  const [lastRevealToast, setLastRevealToast] = useState<{ cards: string[]; seq: number } | null>(null);
  const [lastGenPlanMeta, setLastGenPlanMeta] = useState<{
    searchId: number | null;
    stage1Steps: Stage1StepSummary[] | null;
  }>({ searchId: null, stage1Steps: null });
  // Full-46 Spells Era state (synced with /latapi/spells/catalog, /latapi/config, /latapi/legal, /latapi/new).
  const [spellsWave, setSpellsWave] = useState<number>(() => {
    try {
      const raw = window.localStorage.getItem("minions.spellsWave.v1");
      const n = raw != null ? Number(raw) : NaN;
      return Number.isInteger(n) && n >= 0 && n <= MAX_SPELLS_WAVE ? n : MAX_SPELLS_WAVE;
    } catch {
      return MAX_SPELLS_WAVE;
    }
  });
  const [spellsDetK, setSpellsDetK] = useState<number>(() => {
    try {
      const raw = window.localStorage.getItem("minions.spellsDetK.v1");
      const n = raw != null ? Number(raw) : NaN;
      return Number.isInteger(n) && n >= 1 && n <= 64 ? n : 1;
    } catch {
      return 1;
    }
  });
  const [spellReveal, setSpellReveal] = useState(false);
  const [spellSelection, setSpellSelection] = useState<SpellCastSelection | null>(null);
  const [spellLegalMoves, setSpellLegalMoves] = useState<LegalMoveItem[]>([]);
  const [spellStateJson, setSpellStateJson] = useState<SpellStateJson | null>(null);
  useEffect(() => {
    const ac = new AbortController();
    fetch("/latapi/last", { signal: ac.signal })
      .then((r) => setLatticeAvail(r.ok))
      .catch(() => {
        if (!ac.signal.aborted) setLatticeAvail(false);
      });
    fetch("/latapi/spells/catalog", { cache: "no-store", signal: ac.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((cat: SpellCatalogResponse | null) => {
        if (!ac.signal.aborted && cat?.spells?.length) {
          setRuntimeSpellCatalog(cat.spells);
        }
      })
      .catch(() => {});
    fetch("/latapi/config", { cache: "no-store", signal: ac.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((cfg: LatConfigResponse | null) => {
        if (ac.signal.aborted || !cfg) return;
        const canBid = cfg.can_bid === true;
        const rawMin = typeof cfg.bid_min === "number" && Number.isFinite(cfg.bid_min) ? Math.trunc(cfg.bid_min) : BID_MIN;
        const rawMax = typeof cfg.bid_max === "number" && Number.isFinite(cfg.bid_max) ? Math.trunc(cfg.bid_max) : BID_MAX;
        const bidMin = rawMin <= rawMax ? rawMin : BID_MIN;
        const bidMax = rawMin <= rawMax ? rawMax : BID_MAX;
        const bidTarget = typeof cfg.bid_target === "number" && Number.isFinite(cfg.bid_target) ? cfg.bid_target : 0.5;
        setBidConfig({ canBid, bidMin, bidMax, bidTarget });
        const canGeneraling =
          cfg.can_generaling === true ||
          cfg.default_generaling === true ||
          cfg.net?.has_gen_core === true ||
          cfg.greedy_techline === true;
        const defaultGeneraling = cfg.default_generaling === true || canGeneraling;
        setGenServerCfg({ canGeneraling, defaultGeneraling });
        if (typeof cfg.spells_wave === "number" && Number.isInteger(cfg.spells_wave) && cfg.spells_wave >= 0 && cfg.spells_wave <= MAX_SPELLS_WAVE) {
          setSpellsWave(cfg.spells_wave);
        }
        if (typeof cfg.spells_det_k === "number" && Number.isInteger(cfg.spells_det_k) && cfg.spells_det_k >= 1 && cfg.spells_det_k <= 64) {
          setSpellsDetK(cfg.spells_det_k);
        }
      })
      .catch(() => {
        if (!ac.signal.aborted) {
          setBidConfig({ canBid: false, bidMin: BID_MIN, bidMax: BID_MAX, bidTarget: 0.5 });
          setGenServerCfg({ canGeneraling: false, defaultGeneraling: false });
        }
      });
    return () => ac.abort();
  }, []);
  const latticeOn = latticeAvail && !latticeHidden;
  const bidAvail = latticeAvail && bidConfig.canBid;
  // Which of self-play's two searches to analyse with; both run under the
  // engine's search config (the panel in the analysis view).
  const [fast, setFast] = useState(false);
  // The search is a session the engine keeps, so it can be stepped a few
  // simulations at a time, steered down lines, and given turns by hand; every
  // request hands back the whole tree, which replaces the one shown.
  const [session, setSessionState] = useState<{ id: bigint; res: AnalyzeResponse } | null>(null);
  const sessionRef = useRef(session);
  const setSession = useCallback((s: { id: bigint; res: AnalyzeResponse } | null) => {
    sessionRef.current = s;
    setSessionState(s);
  }, []);
  const analysis = session?.res ?? null;
  /** What the engine said about the last session request, when anything. */
  const [note, setNote] = useState<string | null>(null);
  const [compose, setComposeState] = useState<Compose | null>(null);
  const composeRef = useRef<Compose | null>(null);
  const composeSeq = useRef(0);
  const setCompose = useCallback((next: Compose | null | ((prev: Compose | null) => Compose | null)) => {
    const resolved = typeof next === "function" ? next(composeRef.current) : next;
    composeRef.current = resolved;
    setComposeState(resolved);
  }, []);
  const [analysingCount, setAnalysingCount] = useState(0);
  const analysing = analysingCount > 0;
  const [walk, setWalk] = useState<Walk | null>(null);
  /** Bumped (and the controller aborted) whenever the walked line changes or
   *  is put away, so a superseded `showLine` reply never lands. */
  const walkGen = useRef(0);
  const walkAbort = useRef(new AbortController());
  const bumpWalk = useCallback(() => {
    walkGen.current++;
    walkAbort.current.abort();
    walkAbort.current = new AbortController();
  }, []);
  const clearWalk = useCallback(() => {
    bumpWalk();
    setWalk(null);
  }, [bumpWalk]);
  /** Positions of walked lines, so a variation's last turn can be broken down
   *  against the position it was played from. Reset with the session. */
  const walkCache = useRef(new Map<string, GameState>());
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [sort, setSort] = useState<SortKey>("visits");
  const [treeFilter, setTreeFilter] = useState("");
  const [overlay, setOverlay] = useState<"none" | "hex0" | "hex1">("none");
  /** One session request at a time: a second would race the first and the
   *  older tree could land last and overwrite the newer one. */
  const sessionBusy = useRef(false);

  /** Attack phase: the selected piece. Spawn staging: the unit picked to place. */
  const [selected, setSelected] = useState<number | null>(null);
  /** Successive-selection cycle chain (`[]`, `[A]`, `[A, B, ...]`, always synced with `selected`). */
  const [cycleChain, setCycleChain] = useState<number[]>([]);
  const [spawnUnit, setSpawnUnit] = useState<number | null>(null);
  /** Commit-space spawn-phase actions staged while the engine stays in attack phase.
   *  Applied automatically after attack moves when `End turn` commits the turn. */
  const [stagedSpawns, setStagedSpawnsState] = useState<StagedSpawnOp[]>([]);
  const stagedSpawnsRef = useRef<StagedSpawnOp[]>([]);
  const setStagedSpawns = useCallback(
    (next: StagedSpawnOp[] | ((prev: StagedSpawnOp[]) => StagedSpawnOp[])) => {
      const resolved = typeof next === "function" ? next(stagedSpawnsRef.current) : next;
      stagedSpawnsRef.current = resolved;
      setStagedSpawnsState(resolved);
    },
    [],
  );
  const undoKindsRef = useRef<Array<"engine" | "staged">>([]);
  const setUndoKinds = useCallback(
    (next: Array<"engine" | "staged"> | ((prev: Array<"engine" | "staged">) => Array<"engine" | "staged">)) => {
      undoKindsRef.current = typeof next === "function" ? next(undoKindsRef.current) : next;
    },
    [],
  );
  const [redoStack, setRedoStack] = useState<RedoItem[]>([]);

  // Board overlays & perspective.
  const [showCoords, setShowCoords] = useState(false);
  const [showDiff, setShowDiff] = useState(true);
  const [showThreats, setShowThreats] = useState(false);
  const [showSpawns, setShowSpawns] = useState(false);
  const [showStats, setShowStats] = useState(false);
  const [flipped, setFlipped] = useState(false);
  const toggleFlip = useCallback(() => setFlipped((v) => !v), []);
  useEffect(() => {
    setFlipped(firstSeat !== "human" && secondSeat === "human");
  }, [firstSeat, secondSeat]);

  const boardSvgRef = useRef<SVGSVGElement | null>(null);
  const workspaceRef = useRef<HTMLDivElement | null>(null);
  const colBoardRef = useRef<HTMLDivElement | null>(null);
  const colTurnRef = useRef<HTMLDivElement | null>(null);
  const [paneWidths, setPaneWidths] = useState<{ board: number | null; turn: number | null }>(() => {
    try {
      const raw = localStorage.getItem("minions.paneWidths.v1");
      if (raw) {
        const p = JSON.parse(raw) as { board?: unknown; turn?: unknown };
        return {
          board: typeof p.board === "number" && Number.isFinite(p.board) ? p.board : null,
          turn: typeof p.turn === "number" && Number.isFinite(p.turn) ? p.turn : null,
        };
      }
    } catch {
      /* ignore storage errors */
    }
    return { board: null, turn: null };
  });
  const [resizingPane, setResizingPane] = useState<"board" | "turn" | null>(null);
  const paneWidthsRef = useRef(paneWidths);
  paneWidthsRef.current = paneWidths;
  const persistPaneWidths = useCallback((next: { board: number | null; turn: number | null }) => {
    try {
      localStorage.setItem("minions.paneWidths.v1", JSON.stringify(next));
    } catch {
      /* ignore storage errors */
    }
  }, []);
  const startPaneResize = useCallback(
    (which: "board" | "turn", hasThird: boolean, e: ReactPointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const targetEl = which === "board" ? colBoardRef.current : colTurnRef.current;
      const wsEl = workspaceRef.current;
      if (!targetEl || !wsEl) return;
      const startX = e.clientX;
      const startW = targetEl.getBoundingClientRect().width;
      const wsW = wsEl.getBoundingClientRect().width;
      const boardCur = colBoardRef.current?.getBoundingClientRect().width ?? 420;
      const turnCur = colTurnRef.current?.getBoundingClientRect().width ?? 320;
      setResizingPane(which);
      const handleEl = e.currentTarget;
      handleEl.setPointerCapture?.(e.pointerId);
      const onMove = (ev: PointerEvent) => {
        const dx = ev.clientX - startX;
        if (which === "board") {
          const reserve = hasThird ? Math.max(240, turnCur) + 284 : 312;
          const maxW = Math.max(320, Math.min(920, wsW - reserve));
          const w = Math.round(Math.max(260, Math.min(maxW, startW + dx)));
          setPaneWidths((prev) => ({ ...prev, board: w }));
        } else {
          const reserve = boardCur + 284;
          const maxW = Math.max(280, Math.min(680, wsW - reserve));
          const w = Math.round(Math.max(230, Math.min(maxW, startW + dx)));
          setPaneWidths((prev) => ({ ...prev, turn: w }));
        }
      };
      const onUp = () => {
        setResizingPane(null);
        persistPaneWidths(paneWidthsRef.current);
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onUp);
      };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
    },
    [persistPaneWidths],
  );
  const resetPaneWidth = useCallback(
    (which: "board" | "turn") => {
      setPaneWidths((prev) => {
        const next = { ...prev, [which]: null };
        persistPaneWidths(next);
        return next;
      });
    },
    [persistPaneWidths],
  );
  const dragStore = useMemo(() => new DragStore(), []);
  const suppressClickRef = useRef(false);
  const dragCleanupRef = useRef<(() => void) | null>(null);
  useEffect(() => () => dragCleanupRef.current?.(), []);

  /** Suspends the engine seat without leaving analysis or losing the record.
   *  An in-flight search is aborted too, or "pause" would only take effect
   *  after the move it was meant to stop. */
  const [paused, setPaused] = useState(false);
  const engineAbort = useRef<AbortController | null>(null);
  const engineTurnRef = useRef<string | null>(null);
  /** Bumped to make the engine seat search again after the server diverged. */
  const [engineKick, setEngineKick] = useState(0);

  // ── request lifetimes ─────────────────────────────────────────────────────

  const unmounted = useRef(false);
  /** Bumped whenever the position on the board changes (navigation, a move
   *  landing, a new game): analysis replies started before are discarded. */
  const navGen = useRef(0);
  /** Aborted with every `navGen` bump, so superseded analysis requests stop. */
  const viewAbort = useRef(new AbortController());
  const gameSeq = useRef(0);
  const invalidateView = useCallback(() => {
    navGen.current++;
    viewAbort.current.abort();
    viewAbort.current = new AbortController();
  }, []);
  /** Count one analysis request in flight; returns its end. */
  const beginAnalysis = useCallback(() => {
    setAnalysingCount((n) => n + 1);
    let done = false;
    return () => {
      if (done || unmounted.current) return;
      done = true;
      setAnalysingCount((n) => Math.max(0, n - 1));
    };
  }, []);
  const dropAnalysis = useCallback(() => {
    setSession(null);
    clearWalk();
    setExpanded(new Set());
    walkCache.current = new Map();
  }, [setSession, clearWalk]);

  // ── timed match ───────────────────────────────────────────────────────────
  //
  // A fixed time per turn for each side. The turn on the clock is the one
  // whose number is on the board at the tip; each side's first turn is
  // untimed (the net plays it at the warm-up visit count). The clock lives in
  // a ref and only `ClockPanel` re-renders as it ticks.
  const [tcOn, setTcOn] = useState(false);
  const [tc, setTcState] = useState<[SideTC, SideTC]>([DEFAULT_TC, DEFAULT_TC]);
  const setTc = useCallback((t: [SideTC, SideTC]) => setTcState([sanitizeTC(t[0]), sanitizeTC(t[1])]), []);
  const [warmup, setWarmupState] = useState(800);
  const setWarmup = useCallback((v: number) => setWarmupState(clampSetting(v, TC_LIMITS.warmup, 800)), []);
  const [clockResetSeq, setClockResetSeq] = useState(0);
  const clock = useRef<ClockState>(freshClock());
  const netCfgKey = useRef<string | null>(null);
  const savedCfg = useRef<{ n1: number; secs: number; inflight: number } | null>(null);
  const tcRef = useRef({ on: tcOn, tc, warmup });
  tcRef.current = { on: tcOn, tc, warmup };
  const resetClock = useCallback(() => {
    clock.current = freshClock();
    netCfgKey.current = null;
    setClockResetSeq((n) => n + 1);
  }, []);
  const restoreCfg = useCallback(() => {
    const b = savedCfg.current;
    if (!b || ![b.n1, b.secs, b.inflight].every((v) => typeof v === "number" && Number.isFinite(v))) return Promise.resolve();
    return fetch(`/latapi/config?n1=${b.n1}&secs=${b.secs}&inflight=${b.inflight}`).then(
      () => undefined,
      () => undefined,
    );
  }, []);
  /** On: remember the panel's search budget (each net turn then sets its
   *  own); off: put it back. */
  const toggleTc = useCallback(
    async (on: boolean) => {
      if (on) {
        resetClock();
        setTcOn(true);
        const cfg = await fetch("/latapi/config")
          .then((r) => (r.ok ? r.json() : null))
          .catch(() => null);
        if (tcRef.current.on) savedCfg.current = cfg;
      } else {
        setTcOn(false);
        await restoreCfg();
      }
    },
    [resetClock, restoreCfg],
  );

  useEffect(() => {
    unmounted.current = false;
    viewAbort.current = new AbortController();
    return () => {
      // Leaving the board: stop the engine's search (a net seat may otherwise
      // keep searching for up to half an hour) and every analysis request,
      // and give the lattice engine its own budget back.
      unmounted.current = true;
      engineAbort.current?.abort();
      bidAbortRef.current?.abort();
      viewAbort.current.abort();
      if (tcRef.current.on) void restoreCfg();
    };
  }, [restoreCfg]);

  // ── game lifecycle & navigation ───────────────────────────────────────────

  const clearSelection = useCallback(() => {
    setSelected(null);
    setCycleChain([]);
    setSpellSelection(null);
  }, []);

  const newGame = useCallback(async (initialHex?: string | null, opts?: NewGameOpts) => {
    abortBid();
    setBiddingBusy(false);
    setPendingAuction(null);
    engineAbort.current?.abort();
    engineTurnRef.current = null;
    invalidateView();
    const seq = ++gameSeq.current;
    clock.current.paused = false;
    setClockResetSeq((n) => n + 1);
    setError(null);
    setBusy(true);
    setEvalState(null);
    clearSelection();
    setSpawnUnit(null);
    setRedoStack([]);
    setCompose(null);
    setNote(null);
    setDoomRebateRequired(0);
    setLastRevealToast(null);
    setLastGenPlanMeta({ searchId: null, stage1Steps: null });
    dropAnalysis();
    const initialState = initialHex ? gameStateFromHex(initialHex) : null;
    try {
      const req = initialState
        ? create(NewGameRequestSchema, { gameId: GameId.MINIONS, initialState })
        : create(NewGameRequestSchema, { gameId: GameId.MINIONS });
      let h = await client.newGame(req);
      let st = await client.getState(h);
      if (unmounted.current || seq !== gameSeq.current) return;
      // On bare initial boot (no explicit `initialHex`), discover the server's
      // board size from `st`, then stamp saved `defaultTurnCap`, `defaultPointsToWin`,
      // and `defaultBid` if needed.
      let stampFellBack = false;
      if (
        !initialState &&
        (opts?.defaultTurnCap !== undefined || opts?.defaultPointsToWin !== undefined || opts?.defaultBid !== undefined)
      ) {
        const decoded = safeDecode(st);
        if (decoded) {
          let desired = opts.defaultBid !== undefined ? withStartingBid(decoded, opts.defaultBid) : decoded;
          if (opts.defaultTurnCap !== undefined) {
            desired = { ...desired, turnCap: opts.defaultTurnCap };
          }
          if (opts.defaultPointsToWin !== undefined) {
            desired = { ...desired, pointsToWin: opts.defaultPointsToWin };
          }
          const changed =
            desired.turnCap !== decoded.turnCap ||
            desired.pointsToWin !== decoded.pointsToWin ||
            desired.money[0] !== decoded.money[0] ||
            desired.money[1] !== decoded.money[1];
          if (changed) {
            const stamped = gameStateFromDecoded(desired);
            try {
              const h2 = await client.newGame(
                create(NewGameRequestSchema, { gameId: GameId.MINIONS, initialState: stamped }),
              );
              const st2 = await client.getState(h2);
              if (unmounted.current || seq !== gameSeq.current) return;
              h = h2;
              st = st2;
            } catch {
              // Fall back to server's default state if connected to an older pre-v3 server.
              stampFellBack = true;
            }
          }
        }
      }
      setHandle(h);
      handleAt.current = 0;
      setOpeningGold(
        !stampFellBack && opts?.openingGold !== undefined
          ? opts.openingGold
          : fixedOpeningFromDecoded(safeDecode(st)),
      );
      commitHist(H.newHistory(st));
      invalidateView();
    } catch (e) {
      if (unmounted.current || seq !== gameSeq.current) return;
      if (initialState) {
        setHandle(null);
        handleAt.current = null;
        setOpeningGold(
          opts?.openingGold !== undefined
            ? opts.openingGold
            : fixedOpeningFromDecoded(safeDecode(initialState)),
        );
        commitHist(H.newHistory(initialState));
        invalidateView();
      } else {
        setError(errText(e));
      }
    } finally {
      setBusy(false);
    }
  }, [abortBid, clearSelection, client, commitHist, dropAnalysis, invalidateView, setBusy, setHandle, setOpeningGold, setPendingAuction]);

  useEffect(() => {
    if (deepLinkStateHex) {
      void newGame(deepLinkStateHex);
      return;
    }
    const ac = new AbortController();
    const bootClassic = () => {
      if (ac.signal.aborted) return;
      const bid = Math.round(clampBid(fixedBidRef.current, BID_MIN, BID_MAX));
      const rnd = withStartingBid(
        initialRandomMapBoard(getBoardSpec(DEFAULT_N), {
          withWater: true,
          turnCap: selectedTurnCapRef.current,
          pointsToWin: selectedPointsToWinRef.current,
        }),
        bid,
      );
      void newGame(bytesToHex(encodeBoard(rnd)), {
        openingGold: { mode: "fixed", bid },
      });
    };
    fetch("/latapi/config", { cache: "no-store", signal: ac.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then(async (cfg: LatConfigResponse | null) => {
        if (ac.signal.aborted) return;
        if (!cfg) {
          bootClassic();
          return;
        }
        // Auto-start a fully randomized Generaling game only when the server advertises generaling capability
        // (so non-generaling 7×7 or classic/spells servers preserve their default boot behavior).
        const serverCanGeneraling = cfg.can_generaling === true || cfg.default_generaling === true;
        if (serverCanGeneraling) {
          try {
            const genRes = await postLatApi<GenNewResponse>(
              "/new",
              {
                generaling: 1,
                quick: 1,
                spells_wave: MAX_SPELLS_WAVE,
                random_maps: 1,
                water_maps: 1,
                adv_necro_sel: 1,
                even_bid: cfg.can_bid ? 1 : 0,
                points_to_win: 1,
                turn_cap: 120,
                reveal: 0,
              },
              ac.signal,
            );
            if (ac.signal.aborted) return;
            if (genRes?.match_state && genRes?.match_json && genRes?.state) {
              const rootSt = gameStateFromHex(genRes.state);
              if (rootSt) {
                ++gameSeq.current;
                setHandle(null);
                handleAt.current = null;
                setError(null);
                setEvalState(null);
                setDoomRebateRequired(0);
                setLastRevealToast(null);
                setLastGenPlanMeta({ searchId: null, stage1Steps: null });
                const openInfo: OpeningGoldInfo | null = genRes.bid_info
                  ? openingGoldFromBidResponse(genRes.bid_info)
                  : fixedOpeningFromDecoded(safeDecode(rootSt));
                setOpeningGold(openInfo);
                commitHist(
                  H.newHistory(rootSt, {
                    matchState: genRes.match_state,
                    matchJson: genRes.match_json,
                    boardMvs: [],
                    genLabels: [],
                  }),
                );
                if (Array.isArray(genRes.board_legal_moves)) setSpellLegalMoves(genRes.board_legal_moves);
                if (genRes.state_json?.spells) setSpellStateJson(genRes.state_json.spells);
                invalidateView();
                return;
              }
            }
          } catch {
            if (ac.signal.aborted) return;
          }
        }

        const wave =
          typeof cfg.spells_wave === "number" && Number.isInteger(cfg.spells_wave) && cfg.spells_wave > 0 && cfg.spells_wave <= MAX_SPELLS_WAVE
            ? cfg.spells_wave
            : 0;
        if (wave <= 0) {
          bootClassic();
          return;
        }
        const rawMin = typeof cfg.bid_min === "number" && Number.isFinite(cfg.bid_min) ? Math.trunc(cfg.bid_min) : BID_MIN;
        const rawMax = typeof cfg.bid_max === "number" && Number.isFinite(cfg.bid_max) ? Math.trunc(cfg.bid_max) : BID_MAX;
        const bidMin = rawMin <= rawMax ? rawMin : BID_MIN;
        const bidMax = rawMin <= rawMax ? rawMax : BID_MAX;
        const bid = Math.round(clampBid(fixedBidRef.current, bidMin, bidMax));
        const ptw = selectedPointsToWinRef.current;
        const q = new URLSearchParams({
          spells_wave: String(wave),
          bid: String(bid),
          points_to_win: String(ptw),
          turn_cap: String(selectedTurnCapRef.current),
          adv_necro_sel: ptw > 1 ? "1" : "0",
          reveal: "0",
        });
        const r = await fetch(`/latapi/new?${q.toString()}`, { cache: "no-store", signal: ac.signal });
        const data = (await r.json()) as NewGameApiResponse & { error?: string };
        if (ac.signal.aborted) return;
        if (r.ok && data.state) {
          const decoded = tryDecodeBoard(data.state);
          const hex = decoded ? bytesToHex(encodeBoard(overlayMapOnDecodedBoard(decoded, "random"))) : data.state;
          void newGame(hex, { openingGold: { mode: "fixed", bid } });
        } else {
          bootClassic();
        }
      })
      .catch(() => {
        bootClassic();
      });
    return () => ac.abort();
  }, [newGame, deepLinkStateHex, commitHist, invalidateView, setHandle, setOpeningGold]);

  /** Move the board to a recorded position.
   *
   * Purely local: the state came back from the server when the move was played
   * and is kept verbatim, so browsing never waits on a round trip. The handle
   * is left where it was and re-synced only if the position gets used. A turn
   * being composed is never silently thrown away: navigation is refused with a
   * note until it is finished or cancelled. */
  const goto = useCallback(
    (id: number) => {
      const h = histRef.current;
      if (!h) return;
      const c = composeRef.current;
      if (c && c.moves.length > 0) {
        setNote("Finish or cancel the turn being added before leaving this position (cancel is next to it).");
        return;
      }
      // Whole turns are the only places to stop; anything else snaps back to
      // the start of the turn it sits in.
      const to = H.isStop(h, id, turnInfo) ? id : H.turnStart(h, id, turnInfo);
      if (!H.node(h, to)) return;
      setCompose(null);
      if (to === h.current) {
        clearWalk();
        return;
      }
      commitHist({ ...h, current: to });
      invalidateView();
      dropAnalysis();
      clearSelection();
      setSpawnUnit(null);
      setRedoStack([]);
    },
    [clearSelection, clearWalk, commitHist, dropAnalysis, invalidateView],
  );
  const goPrev = useCallback(() => {
    const h = histRef.current;
    const to = h ? H.prevId(h, h.current, turnInfo) : null;
    if (to !== null) goto(to);
  }, [goto]);
  const goNext = useCallback(() => {
    const h = histRef.current;
    const to = h ? H.nextId(h, h.current, turnInfo) : null;
    if (to !== null) goto(to);
  }, [goto]);
  const goStart = useCallback(() => {
    const h = histRef.current;
    if (h) goto(h.root);
  }, [goto]);
  const goEnd = useCallback(() => {
    const h = histRef.current;
    if (h) goto(H.tipOf(h, h.current));
  }, [goto]);

  const atTip = !!hist && hist.current === H.tipOf(hist, hist.current);
  const canBack = !!hist && H.prevId(hist, hist.current, turnInfo) !== null;
  const canFwd = !!hist && H.nextId(hist, hist.current, turnInfo) !== null;
  /** Analysis, and committing a turn from it, start only from a whole turn. A
   *  tip partway through a turn is where the game is, but no search or net is
   *  ever asked about a half-played turn. */
  const canAnalyse =
    !!hist &&
    !pendingAuction &&
    !biddingBusy &&
    (isGeneralingMatch ? curBoardMvs.length === 0 : H.isBoundary(hist, hist.current, turnInfo));

  /** Bring the server to `id` in a single O(1) `newGame({ initialState })` RPC.
   *
   * `Minions::decode_state` restores every field of `MinionsState` losslessly
   * (cells, pstate, money, reinforcements, nw_hist, side, phase, turn, ply,
   * winner), and `EngineServer` stores only those encoded bytes per handle, so
   * seeding a fresh handle directly from `node(id).state` is byte-for-byte
   * identical to replaying from turn 0 while avoiding O(total_plies) serial RPCs.
   * Concurrent calls share one sync: the same target joins the sync in flight,
   * a different one waits for it. */
  const syncRef = useRef<{ game: number; id: number; p: Promise<GameHandle | null> } | null>(null);
  const ensureAt = useCallback(
    async (id: number): Promise<GameHandle | null> => {
      // Record node ids restart with every game: a sync is only joined, and
      // its handle only kept, within the game that asked for it.
      const gseq = gameSeq.current;
      for (;;) {
        const inflight = syncRef.current;
        if (!inflight) break;
        if (inflight.game === gseq && inflight.id === id) return inflight.p;
        await inflight.p.catch(() => null);
        if (gseq !== gameSeq.current) return null;
      }
      if (gseq !== gameSeq.current) return null;
      const h0 = handleRef.current;
      if (h0 && handleAt.current === id) return h0;
      const record = histRef.current;
      const targetState = record ? H.node(record, id)?.state : undefined;
      if (!targetState) return null;
      const p = (async () => {
        setSyncing(true);
        try {
          const h = await client.newGame(
            create(NewGameRequestSchema, { gameId: GameId.MINIONS, initialState: targetState }),
          );
          if (unmounted.current || gseq !== gameSeq.current) return null;
          setHandle(h);
          handleAt.current = id;
          return h;
        } catch (e) {
          if (!unmounted.current && gseq === gameSeq.current) setError(`could not sync the engine to this position: ${errText(e)}`);
          return null;
        } finally {
          if (!unmounted.current) setSyncing(false);
        }
      })();
      syncRef.current = { game: gseq, id, p };
      try {
        return await p;
      } finally {
        if (syncRef.current?.p === p) syncRef.current = null;
      }
    },
    [client, setHandle],
  );

  /** Record `move`, played from node `parentId`, with the server's reply.
   *
   * The board follows the new node only when nothing navigated since the
   * request was made (`gen`); otherwise the move is still recorded where it
   * belongs and the view stays put. A parent that no longer exists (dropped
   * while the request was in flight) records nothing and forgets where the
   * handle is, so the next use replays. `via` is the handle the move was
   * applied on: `handleAt` only follows it if it is still the live handle (a
   * concurrent replay to another node may have replaced it). */
  const record = useCallback(
    (
      parentId: number,
      move: Uint8Array,
      next: GameState,
      gen: number,
      via: GameHandle,
      kind: "move" | "turn" = "move",
      label?: string,
    ): { id: number; followed: boolean } | null => {
      const live = handleRef.current === via;
      const h = histRef.current;
      if (!h || !h.nodes.has(parentId)) {
        if (live) handleAt.current = null;
        return null;
      }
      const after = H.pushAt(h, parentId, move, next, kind, label);
      const id = after.current;
      if (live) handleAt.current = id;
      const followed = gen === navGen.current;
      commitHist(followed ? after : { ...after, current: h.current });
      if (followed) {
        invalidateView();
        dropAnalysis();
      }
      return { id, followed };
    },
    [commitHist, dropAnalysis, invalidateView],
  );

  /** Whether a reply for game `gseq`, applied on `via`, arrived after a new
   *  game started: it must not be recorded (node ids restart per game), and
   *  `via`, if still live, is no longer where the record says. */
  const staleGame = useCallback((gseq: number, via: GameHandle | null): boolean => {
    if (gseq === gameSeq.current) return false;
    if (via && handleRef.current === via) handleAt.current = null;
    return true;
  }, []);

  const applyGenMove = useCallback(
    async (moveKey: string) => {
      const h0 = histRef.current;
      if (!h0 || busyRef.current) return;
      const node0 = H.node(h0, h0.current);
      if (!node0?.matchState || !node0.matchJson) return;
      const parentId = h0.current;
      const gen = navGen.current;
      const gseq = gameSeq.current;
      setError(null);
      setBusy(true);
      setRedoStack([]);
      try {
        const curBMs = node0.boardMvs ?? [];
        const res = await postLatApi<GenMoveResponse>("/gen_move", {
          match_state: node0.matchState,
          move: moveKey,
          ...(curBMs.length > 0 ? { board_mvs: curBMs.join(",") } : {}),
          reveal: spellReveal ? 1 : 0,
        });
        if (unmounted.current || gseq !== gameSeq.current) return;
        const nextSt = gameStateFromHex(res.state);
        if (!nextSt) throw new Error("Generaling server returned an invalid board state");
        const hCur = histRef.current;
        if (!hCur || !hCur.nodes.has(parentId)) return;
        const stepLabel = formatGeneralingMoveToken(res.step_result?.move || moveKey, res.step_result?.label);
        const prevGenLabels = node0.genLabels ?? [];
        const moveBytes = new TextEncoder().encode(`gen:${moveKey}`);
        const nextBMs = res.board_mvs !== undefined ? normalizeBoardMvs(res.board_mvs) : curBMs;
        const after = H.pushAt(hCur, parentId, moveBytes, nextSt, "move", stepLabel, {
          matchState: res.match_state,
          matchJson: res.match_json,
          boardMvs: nextBMs,
          genLabels: [...prevGenLabels, stepLabel],
          isGenStep: true,
        });
        const followed = gen === navGen.current;
        commitHist(followed ? after : { ...after, current: hCur.current });
        if (followed) {
          invalidateView();
          dropAnalysis();
          clearSelection();
          setSpawnUnit(null);
          setDoomRebateRequired(res.match_json.debt_now ?? 0);
          if (res.step_result?.revealed_cards && res.step_result.revealed_cards.length > 0) {
            setLastRevealToast({ cards: res.step_result.revealed_cards, seq: Date.now() });
          }
          if (Array.isArray(res.board_legal_moves)) {
            setSpellLegalMoves(res.board_legal_moves);
          }
          if (res.state_json?.spells !== undefined) {
            setSpellStateJson(res.state_json.spells);
          }
        }
        setUndoKinds((prev) => [...prev, "engine"]);
      } catch (e) {
        if (!unmounted.current && gseq === gameSeq.current) setError(errText(e));
      } finally {
        setBusy(false);
      }
    },
    [clearSelection, commitHist, dropAnalysis, invalidateView, setBusy, setUndoKinds, spellReveal],
  );

  const sendMoveSeq = useCallback(
    async (payloads: Uint8Array[], opts?: { keepRedo?: boolean; recordUndo?: boolean }) => {
      if (payloads.length === 0) return;
      if (!opts?.keepRedo) setRedoStack([]);
      if (composeRef.current) {
        const c0 = composeRef.current;
        if (!c0 || busyRef.current) return;
        setError(null);
        setBusy(true);
        try {
          const h =
            c0.handle ??
            (await client.newGame(create(NewGameRequestSchema, { gameId: GameId.MINIONS, initialState: c0.state })));
          if (unmounted.current || composeRef.current?.id !== c0.id) return;
          let cur = c0.state;
          const added: Uint8Array[] = [];
          for (const payload of payloads) {
            cur = await client.applyMove(
              create(ApplyMoveRequestSchema, {
                handle: h,
                move: create(MoveSchema, { gameId: GameId.MINIONS, payload }),
              }),
            );
            if (unmounted.current || composeRef.current?.id !== c0.id) return;
            added.push(payload);
          }
          setCompose((prev) => (prev && prev.id === c0.id ? { ...prev, handle: h, state: cur, moves: [...prev.moves, ...added] } : prev));
          clearSelection();
        } catch (err) {
          if (!unmounted.current) setError(errText(err));
        } finally {
          setBusy(false);
        }
        return;
      }
      const h0 = histRef.current;
      if (!h0 || busyRef.current) return;
      let parentId = h0.current;
      let gen = navGen.current;
      const gseq = gameSeq.current;
      const startNode = H.node(h0, parentId);

      // Generaling mode BoardPlay: route moves through stateless POST /latapi/gen_board_apply.
      if (startNode?.matchState && startNode.matchJson) {
        setError(null);
        setBusy(true);
        let appliedCount = 0;
        let curMS = startNode.matchState;
        let curMJ = startNode.matchJson;
        let curBMs = startNode.boardMvs ?? [];
        const curGenLabels = startNode.genLabels ?? [];
        try {
          for (const payload of payloads) {
            const res = await postLatApi<GenBoardApplyResponse>("/gen_board_apply", {
              match_state: curMS,
              board_mvs: curBMs.join(","),
              mv: bytesToHex(payload),
              reveal: spellReveal ? 1 : 0,
            });
            if (unmounted.current || gseq !== gameSeq.current) return;
            const nextSt = gameStateFromHex(res.state);
            if (!nextSt) throw new Error("Generaling board apply returned an invalid state");
            const hCur = histRef.current;
            if (!hCur || !hCur.nodes.has(parentId)) return;
            if (res.turn_ended) {
              const after = H.pushAt(hCur, parentId, payload, nextSt, "move", undefined, {
                matchState: res.match_state,
                matchJson: res.match_json,
                boardMvs: [],
                genLabels: [],
              });
              const followed = gen === navGen.current;
              commitHist(followed ? after : { ...after, current: hCur.current });
              appliedCount++;
              parentId = after.current;
              if (followed) {
                invalidateView();
                dropAnalysis();
                gen = navGen.current;
                clearSelection();
                setSpawnUnit(null);
                setDoomRebateRequired(0);
                setLastRevealToast(null);
                if (Array.isArray(res.board_legal_moves)) setSpellLegalMoves(res.board_legal_moves);
                if (res.state_json?.spells !== undefined) setSpellStateJson(res.state_json.spells);
              }
              break;
            } else {
              const nextBMs = normalizeBoardMvs(res.board_mvs);
              const nextMJ = res.match_json ?? curMJ;
              const after = H.pushAt(hCur, parentId, payload, nextSt, "move", undefined, {
                matchState: res.match_state,
                matchJson: nextMJ,
                boardMvs: nextBMs,
                genLabels: curGenLabels,
              });
              const followed = gen === navGen.current;
              commitHist(followed ? after : { ...after, current: hCur.current });
              appliedCount++;
              parentId = after.current;
              curMS = res.match_state;
              curMJ = nextMJ;
              curBMs = nextBMs;
              if (followed) {
                invalidateView();
                dropAnalysis();
                gen = navGen.current;
                clearSelection();
                setDoomRebateRequired(res.doom_rebate_required ?? 0);
                if (Array.isArray(res.legal_moves)) setSpellLegalMoves(res.legal_moves);
                if (res.state_json?.spells !== undefined) setSpellStateJson(res.state_json.spells);
              }
            }
          }
        } catch (e) {
          if (!unmounted.current && gseq === gameSeq.current) setError(errText(e));
        } finally {
          if (appliedCount > 0 && opts?.recordUndo !== false) {
            setUndoKinds((prev) => [...prev, ...Array<"engine">(appliedCount).fill("engine")]);
          }
          setBusy(false);
        }
        return;
      }

      setError(null);
      setBusy(true);
      let appliedCount = 0;
      try {
        const h = await ensureAt(parentId);
        if (!h || staleGame(gseq, null)) return;
        for (const payload of payloads) {
          const next = await client.applyMove(
            create(ApplyMoveRequestSchema, {
              handle: h,
              move: create(MoveSchema, { gameId: GameId.MINIONS, payload }),
            }),
          );
          if (unmounted.current || staleGame(gseq, h)) return;
          const r = record(parentId, payload, next, gen, h);
          if (!r) return;
          appliedCount++;
          parentId = r.id;
          if (r.followed) {
            gen = navGen.current;
            clearSelection();
          }
        }
      } catch (e) {
        if (!unmounted.current) setError(errText(e));
      } finally {
        if (appliedCount > 0 && opts?.recordUndo !== false) {
          setUndoKinds((prev) => [...prev, ...Array<"engine">(appliedCount).fill("engine")]);
        }
        setBusy(false);
      }
    },
    [clearSelection, client, commitHist, dropAnalysis, ensureAt, invalidateView, record, setBusy, setUndoKinds, spellReveal, staleGame],
  );

  const sendMove = useCallback(
    async (payload: Uint8Array) => {
      await sendMoveSeq([payload]);
    },
    [sendMoveSeq],
  );

  // ── engine seat ───────────────────────────────────────────────────────────
  //
  // The engine seat answers one *action* at a time, so this fires once per ply
  // until the turn passes back. It plays only at the tip of the line being
  // viewed, never in analysis mode or while paused, and always from the record
  // node it started on: the handle is synced there first (it may have been
  // moved by an analysis replay), and the reply is recorded under it.
  useEffect(() => {
    if (!hist || !state) return;
    if (analysisOn || paused || busy || pendingAuction || pendingAuctionRef.current || biddingBusy) return;
    if (hist.current !== H.tipOf(hist, hist.current)) return;
    const nodeNow = H.node(hist, hist.current);
    const isGen = Boolean(nodeNow?.matchState && nodeNow?.matchJson);
    if (isGen) {
      if (nodeNow!.matchJson!.terminal || state.outcome !== Outcome.IN_PROGRESS) return;
    } else if (state.outcome !== Outcome.IN_PROGRESS) {
      return;
    }
    const moverSide = isGen ? (nodeNow!.matchJson!.side === 1 ? 1 : 0) : state.toMove === Player.FIRST ? 0 : 1;
    const mover = seatsRef.current[moverSide];
    if (mover === "human") return;

    const parentId = hist.current;
    const seats = `${firstSeat}/${secondSeat}`;
    const tag = `${parentId}:${seats}`;
    if (engineTurnRef.current === tag) return;
    engineTurnRef.current = tag;
    const gen = navGen.current;
    const gseq = gameSeq.current;
    const moved = () => {
      const h = histRef.current;
      return (
        unmounted.current ||
        !!pendingAuctionRef.current ||
        !h ||
        h.current !== parentId ||
        `${seatsRef.current[0]}/${seatsRef.current[1]}` !== seats
      );
    };
    const fromPly = state.ply;
    const { turn, side } = isGen ? { turn: nodeNow!.matchJson!.turn, side: moverSide } : turnInfo(state);

    // ── Generaling AI turn via POST /latapi/gen_plan ────────────────────────
    if (isGen && nodeNow?.matchState) {
      const matchTok = nodeNow.matchState;
      void (async () => {
        setThinking(true);
        setError(null);
        engineAbort.current?.abort();
        const ac = new AbortController();
        engineAbort.current = ac;
        try {
          await new Promise((r) => setTimeout(r, 60));
          if (ac.signal.aborted || moved()) return;
          const body: Record<string, unknown> = {
            match_state: matchTok,
            reveal: spellReveal ? 1 : 0,
          };
          if (mover === "solver") {
            body.greedy_techline = 1;
          }
          if (tcRef.current.on && mover === "net") {
            const t = sanitizeTC(tcRef.current.tc[side]);
            const c = clock.current;
            if (turn < 2) {
              body.n1 = clampSetting(tcRef.current.warmup, TC_LIMITS.warmup, 800);
              body.secs = 0;
            } else if (t.mode === "visits") {
              body.n1 = t.visits;
              body.secs = 0;
            } else {
              const used = c.used + (c.since !== null ? Date.now() - c.since : 0);
              body.secs = Number(Math.max(0.2, t.secs - used / 1000).toFixed(2));
            }
            body.inflight = t.inflight;
          }
          const res = await postLatApi<GenPlanResponse>("/gen_plan", body, ac.signal);
          if (ac.signal.aborted || unmounted.current || gseq !== gameSeq.current) return;
          if (moved()) {
            if (engineTurnRef.current === tag) engineTurnRef.current = null;
            return;
          }
          const postSt = gameStateFromHex(res.post_board);
          if (!postSt) throw new Error("Generaling AI returned an invalid post_board state");
          const rawV = res.stage2_board_v ?? res.stage1_gen_v;
          if (typeof rawV === "number" && Number.isFinite(rawV)) {
            const value = Math.max(0, Math.min(1, rawV));
            const evalSide: 0 | 1 = side === 1 ? 1 : 0;
            setEvalState((st) => {
              const nextCur = { turn, side: evalSide, value };
              if (!st) return { cur: nextCur, prev: null };
              if (st.cur.turn !== turn || st.cur.side !== evalSide) return { cur: nextCur, prev: st.cur };
              return { cur: nextCur, prev: st.prev };
            });
          }
          const label = formatGeneralingSummaryLabel(res.pick_necro, res.generaling_moves, res.board_label);
          const hCur = histRef.current;
          if (!hCur || !hCur.nodes.has(parentId)) return;
          const after = H.pushAt(
            hCur,
            parentId,
            new TextEncoder().encode(`gen_turn:${res.id}:${turn}:${side}`),
            postSt,
            "turn",
            label,
            {
              matchState: res.post_match_state,
              matchJson: res.post_match_json,
              boardMvs: [],
              genLabels: [],
            },
          );
          const followed = gen === navGen.current;
          commitHist(followed ? after : { ...after, current: hCur.current });
          if (followed) {
            invalidateView();
            dropAnalysis();
            setDoomRebateRequired(0);
            setLastRevealToast(null);
            if (res.post_state_json?.spells !== undefined) {
              setSpellStateJson(res.post_state_json.spells);
            }
          }
          setLastGenPlanMeta({
            searchId: res.id > 0 ? res.id : null,
            stage1Steps: Array.isArray(res.stage1_steps) ? res.stage1_steps : null,
          });
        } catch (e) {
          if (!ac.signal.aborted && !unmounted.current && gseq === gameSeq.current) {
            setError(`Generaling AI error: ${errText(e)}`);
          }
        } finally {
          if (engineAbort.current === ac) {
            engineAbort.current = null;
            if (!unmounted.current) setThinking(false);
          }
        }
      })();
      return;
    }

    void (async () => {
      setThinking(true);
      setError(null);
      engineAbort.current?.abort();
      const ac = new AbortController();
      engineAbort.current = ac;
      try {
        await new Promise((r) => setTimeout(r, 60));
        if (ac.signal.aborted || moved()) return;
        const handle = await ensureAt(parentId);
        if (!handle || ac.signal.aborted || moved() || staleGame(gseq, null)) return;
        // Timed match: the net's budget for this turn, set once at its start
        // (the seat searches at the turn's first action and queues the rest).
        if (tcRef.current.on && mover === "net") {
          const key = String(turn);
          if (netCfgKey.current !== key) {
            netCfgKey.current = key;
            const t = sanitizeTC(tcRef.current.tc[side]);
            const c = clock.current;
            let q: string;
            if (turn < 2) q = `n1=${clampSetting(tcRef.current.warmup, TC_LIMITS.warmup, 800)}&secs=0`;
            else if (t.mode === "visits") q = `n1=${t.visits}&secs=0`;
            else {
              const used = c.used + (c.since !== null ? Date.now() - c.since : 0);
              q = `secs=${Math.max(0.2, t.secs - used / 1000).toFixed(2)}`;
            }
            await fetch(`/latapi/config?${q}&inflight=${t.inflight}`, { signal: ac.signal }).catch(() => null);
          }
        }
        for (let attempt = 0; attempt < 3; attempt++) {
          let chosen: Move | undefined;
          let applying = false;
          try {
            try {
              for await (const prog of client.requestMove(
                create(RequestMoveRequestSchema, {
                  handle,
                  player: SEAT_PLAYER[mover],
                  budget: create(SearchBudgetSchema, { maxMillis: mover === "net" ? 20000 : 1000 }),
                }),
                // The lattice seat searches a fixed visit count, however long
                // that takes (minutes at large counts): only a hung engine
                // should time out.
                { signal: AbortSignal.any([ac.signal, AbortSignal.timeout(mover === "net" ? 1800000 : 30000)]) },
              )) {
                if (prog.kind.case === "stats") {
                  // Engine SearchStats.bestValue is signed in [-1, 1] from the mover's POV;
                  // convert to mover win probability in [0, 1] for EvalBar.
                  const raw = prog.kind.value.bestValue;
                  const value = Number.isFinite(raw) ? Math.max(0, Math.min(1, (raw + 1) / 2)) : 0.5;
                  const evalSide: 0 | 1 = side === 1 ? 1 : 0;
                  setEvalState((st) => {
                    const nextCur = { turn, side: evalSide, value };
                    if (!st) return { cur: nextCur, prev: null };
                    if (st.cur.turn !== turn || st.cur.side !== evalSide) {
                      return { cur: nextCur, prev: st.cur };
                    }
                    return { cur: nextCur, prev: st.prev };
                  });
                } else if (prog.kind.case === "chosen") chosen = prog.kind.value;
              }
            } catch (streamErr) {
              if (!chosen) throw streamErr;
            }
            if (ac.signal.aborted) return;
            if (moved()) {
              // The game moved on under the search: drop its move, and let the
              // seat search again if it is to move.
              if (engineTurnRef.current === tag) engineTurnRef.current = null;
              return;
            }
            if (!chosen) throw new Error("engine returned no move");
            applying = true;
            const next = await client.applyMove(create(ApplyMoveRequestSchema, { handle, move: chosen }), {
              signal: AbortSignal.any([ac.signal, AbortSignal.timeout(30000)]),
            });
            if (unmounted.current || staleGame(gseq, handle)) return;
            record(parentId, chosen.payload, next, gen, handle);
            return;
          } catch (e) {
            if (ac.signal.aborted || moved() || staleGame(gseq, handle)) {
              // An abandoned ApplyMove may still have landed: the handle's
              // position is unknown, so the next use replays.
              if (applying && handleRef.current === handle) handleAt.current = null;
              return;
            }
            const cur = await client.getState(handle, { signal: AbortSignal.timeout(8000) }).catch(() => null);
            if (cur && cur.ply > fromPly) {
              if (chosen && cur.ply === fromPly + 1) {
                // The move landed and only the reply was lost: record it, so
                // the record and the server agree.
                if (!staleGame(gseq, handle)) record(parentId, chosen.payload, cur, gen, handle);
              } else {
                // The server moved on in a way the record cannot account for:
                // forget where the handle is (the next use replays the record)
                // and let the seat search again.
                if (handleRef.current === handle) handleAt.current = null;
                if (engineTurnRef.current === tag) engineTurnRef.current = null;
                setEngineKick((k) => k + 1);
              }
              return;
            }
            if (attempt === 2) setError(errText(e));
          }
        }
      } finally {
        if (engineAbort.current === ac) {
          engineAbort.current = null;
          if (!unmounted.current) setThinking(false);
        }
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
    // `analysisOn` and `pendingAuction` belong here: leaving analysis or
    // settling a sealed-bid auction must let the seat resume on the position
    // the game is actually in.
  }, [hist, state, firstSeat, secondSeat, client, analysisOn, paused, busy, pendingAuction, biddingBusy, engineKick, ensureAt, record, staleGame]);

  // ── clock bookkeeping ─────────────────────────────────────────────────────

  const tipLive = !!state && state.outcome === Outcome.IN_PROGRESS && atTip;
  const stateTurn = state ? turnInfo(state) : null;
  // A new turn number puts that turn on the clock.
  useEffect(() => {
    if (!tcOn || !state || !tipLive || pendingAuction || biddingBusy) return;
    const { turn, side } = turnInfo(state);
    const key = String(turn);
    const c = clock.current;
    const seat = side === 0 ? firstSeat : secondSeat;
    const timed = turn >= 2 && !(seat === "net" && tc[side].mode === "visits");
    if (c.key === key) {
      // Same turn, but the time control or the seats changed under it.
      c.timed = timed;
      return;
    }
    c.key = key;
    c.side = side;
    c.used = 0;
    c.since = null;
    c.expired = false;
    c.timed = timed;
  }, [tcOn, state, tipLive, pendingAuction, biddingBusy, tc, firstSeat, secondSeat]);
  // A new budget applies from the net's next turn start: let it be set again.
  useEffect(() => {
    netCfgKey.current = null;
  }, [tc, warmup]);
  // The clock runs only while the game is being played at its tip (and not paused, bidding, or in analysis).
  const clockRunning = tcOn && !paused && !analysisOn && !pendingAuction && !biddingBusy && tipLive;
  useEffect(() => {
    const c = clock.current;
    const active = clockRunning && !c.paused;
    if (active && c.since === null) c.since = Date.now();
    if (!active && c.since !== null) {
      c.used += Date.now() - c.since;
      c.since = null;
    }
  }, [clockRunning, state]);

  /** A human out of time: end the turn as it stands (end phase until the side
   *  to move changes). Reads the latest record, waits out a move in flight,
   *  and reports a failure instead of dropping it. */
  const endTurnAt = useStableCallback(async (expiredKey: string | null): Promise<void> => {
    if (unmounted.current) return;
    if (busyRef.current) {
      // Retry for the same expired turn only: never the next one.
      setTimeout(() => void endTurnAt(expiredKey), 250);
      return;
    }
    const h0 = histRef.current;
    const node0 = h0 ? H.node(h0, h0.current) : undefined;
    const st = node0?.state;
    if (!h0 || !node0 || !st || st.outcome !== Outcome.IN_PROGRESS) return;
    if (h0.current !== H.tipOf(h0, h0.current) || seatOf(st) !== "human") return;
    if (!tcRef.current.on || expiredKey === null || String(turnInfo(st).turn) !== expiredKey) return;
    if (clock.current.key !== expiredKey) return;
    const side0 = turnInfo(st).side;
    let parentId = h0.current;
    let gen = navGen.current;
    const gseq = gameSeq.current;
    setBusy(true);
    clearSelection();
    setSpawnUnit(null);
    try {
      // Generaling mode timeout: end Generaling (if active) then end BoardPlay via `/gen_board_apply`.
      if (node0.matchState && node0.matchJson) {
        let msTok = node0.matchState;
        let mj = node0.matchJson;
        let bMvs = node0.boardMvs ?? [];
        let genLabelsAcc = node0.genLabels ?? [];
        let curSt = st;
        // Resolve Stage-0 PickNecro first if pending (otherwise `/gen_move` rejects `end_generaling`).
        if (needsNecroPick(mj)) {
          const necroKey = mj.pick_necro_moves?.[0]?.key ?? "pick_necro:0";
          const pickRes = await postLatApi<GenMoveResponse>("/gen_move", {
            match_state: msTok,
            move: necroKey,
            reveal: spellReveal ? 1 : 0,
          });
          if (unmounted.current || gseq !== gameSeq.current) return;
          msTok = pickRes.match_state;
          mj = pickRes.match_json;
          const pickSt = gameStateFromHex(pickRes.state);
          if (pickSt) {
            curSt = pickSt;
            const pickLabel = formatGeneralingMoveToken(pickRes.step_result?.move || necroKey, pickRes.step_result?.label);
            genLabelsAcc = [...genLabelsAcc, pickLabel];
            const hCur = histRef.current;
            if (hCur && hCur.nodes.has(parentId)) {
              const after = H.pushAt(hCur, parentId, new TextEncoder().encode(`gen:${necroKey}`), pickSt, "move", pickLabel, {
                matchState: msTok,
                matchJson: mj,
                boardMvs: [],
                genLabels: genLabelsAcc,
                isGenStep: true,
              });
              commitHist(after);
              parentId = after.current;
              invalidateView();
              gen = navGen.current;
            }
          }
        }
        if (!needsNecroPick(mj) && mj.phase === "generaling") {
          const endGen = await postLatApi<GenMoveResponse>("/gen_move", {
            match_state: msTok,
            move: "end_generaling",
            reveal: spellReveal ? 1 : 0,
          });
          if (unmounted.current || gseq !== gameSeq.current) return;
          msTok = endGen.match_state;
          mj = endGen.match_json;
          const nextSt = gameStateFromHex(endGen.state);
          if (nextSt) {
            curSt = nextSt;
            genLabelsAcc = [...genLabelsAcc, "⚙End Gen"];
            const hCur = histRef.current;
            if (hCur && hCur.nodes.has(parentId)) {
              const after = H.pushAt(hCur, parentId, new TextEncoder().encode("gen:end_generaling"), nextSt, "move", "⚙End Gen", {
                matchState: msTok,
                matchJson: mj,
                boardMvs: [],
                genLabels: genLabelsAcc,
                isGenStep: true,
              });
              commitHist(after);
              parentId = after.current;
              invalidateView();
              gen = navGen.current;
            }
          }
        }
        const dec = safeDecode(curSt);
        const needOfferPick = Boolean(
          dec?.spellsEnabled &&
            dec.spells?.offered &&
            dec.spells.offered.length >= 2 &&
            dec.spells.offered.some((id) => id !== dec.spells!.offered![0]),
        );
        const seq: Uint8Array[] = [];
        if (dec && dec.phase === PHASE_ATTACK && !dec.spawnLocked) seq.push(new Uint8Array([4]));
        if (needOfferPick) seq.push(new Uint8Array([12, 0]));
        seq.push(new Uint8Array([4]));
        setStagedSpawns([]);
        setUndoKinds([]);
        setRedoStack([]);
        const res = await postLatApi<GenBoardApplyResponse>("/gen_board_apply", {
          match_state: msTok,
          board_mvs: bMvs.join(","),
          mvs: seq.map(bytesToHex).join(","),
          reveal: spellReveal ? 1 : 0,
        });
        if (unmounted.current || gseq !== gameSeq.current) return;
        const postSt = gameStateFromHex(res.state);
        const hCur = histRef.current;
        if (postSt && hCur && hCur.nodes.has(parentId)) {
          const after = H.pushAt(
            hCur,
            parentId,
            seq[seq.length - 1],
            postSt,
            "move",
            undefined,
            res.turn_ended
              ? { matchState: res.match_state, matchJson: res.match_json, boardMvs: [], genLabels: [] }
              : { matchState: res.match_state, matchJson: mj, boardMvs: normalizeBoardMvs(res.board_mvs), genLabels: [] },
          );
          commitHist(after);
          invalidateView();
          dropAnalysis();
        }
        return;
      }
      const h = await ensureAt(parentId);
      if (!h || staleGame(gseq, null)) return;
      let cur = st;
      // Commit any valid staged buy/spawn ops before closing out the turn.
      const stagedPayloads = ((): Uint8Array[] => {
        const dec = safeDecode(st);
        if (!dec || dec.phase !== PHASE_ATTACK) return [];
        return applyStagedSpawns(dec, stagedSpawnsRef.current).applied.map((op) =>
          op.kind === "buy" ? new Uint8Array([2, op.unit]) : new Uint8Array([3, op.unit, op.cell]),
        );
      })();
      setStagedSpawns([]);
      setUndoKinds([]);
      setRedoStack([]);
      const seq: Uint8Array[] = [];
      if (cur.outcome === Outcome.IN_PROGRESS && turnInfo(cur).side === side0) {
        const dec = safeDecode(cur);
        const autoOffer = autoOfferPayloadsForEndTurn(dec, null);
        if (dec && dec.phase === PHASE_ATTACK) {
          if (!dec.spawnLocked) {
            seq.push(new Uint8Array([4]), ...stagedPayloads, ...autoOffer, new Uint8Array([4]));
          } else {
            seq.push(...stagedPayloads, ...autoOffer, new Uint8Array([4]));
          }
        } else {
          if (dec && dec.phase === PHASE_SPAWN) {
            seq.push(...autoOffer);
          }
          seq.push(new Uint8Array([4]));
        }
      }
      for (const payload of seq) {
        if (cur.outcome !== Outcome.IN_PROGRESS || turnInfo(cur).side !== side0) break;
        const next = await client.applyMove(
          create(ApplyMoveRequestSchema, { handle: h, move: create(MoveSchema, { gameId: GameId.MINIONS, payload }) }),
        );
        if (unmounted.current || staleGame(gseq, h)) return;
        const r = record(parentId, payload, next, gen, h);
        if (!r) return;
        parentId = r.id;
        if (r.followed) gen = navGen.current;
        cur = next;
      }
    } catch (e) {
      if (!unmounted.current && gseq === gameSeq.current) setError(`could not end the turn on time: ${errText(e)}`);
    } finally {
      setBusy(false);
    }
  });
  /** The clock ran out: end the turn that was on it when it did. */
  const endTurnNow = useStableCallback(() => void endTurnAt(clock.current.key));

  // ── the position on the board ─────────────────────────────────────────────
  //
  // The board shows the turn being composed, else the variation being walked,
  // else the game. Rendering the walked position rather than overlaying arrows
  // on the real one is the point of analysis mode: you see the position the
  // numbers describe.
  const shownState = compose?.state ?? walk?.at.state ?? state;
  const baseD = useMemo(() => safeDecode(shownState), [shownState]);

  const inProgress = curMatchJson
    ? !curMatchJson.terminal && state?.outcome === Outcome.IN_PROGRESS
    : state?.outcome === Outcome.IN_PROGRESS;
  const activeSeatNow = curMatchJson
    ? seatsRef.current[curMatchJson.side === 1 ? 1 : 0]
    : state
      ? seatOf(state)
      : "human";
  const humanTurn = !!state && inProgress && !pendingAuction && !biddingBusy && activeSeatNow === "human" && !busy && !thinking;
  /** Whether the position on the board is still being played. */
  const boardLive = compose ? compose.state.outcome === Outcome.IN_PROGRESS : inProgress;
  /** Implicit-phase commit-space staging is active while the human (or compose)
   *  is in attack phase: buys stage on any turn (including turn 0 when Yellow
   *  has gold from a negative bid), spawns stage on turn >= 1, and all staged
   *  ops commit atomically on `End turn`. Guarded off during Stage-1 Generaling. */
  const implicitPhase =
    !!baseD &&
    boardLive &&
    baseD.winner === 0 &&
    baseD.phase === PHASE_ATTACK &&
    !boardBlockedByGen &&
    (compose ? true : !walk && !pendingAuction && !biddingBusy && !!state && activeSeatNow === "human");

  const [confirmResign, setConfirmResign] = useState(false);

  const stageKey = compose
    ? `c:${compose.start.ply}`
    : walk
      ? `w:${walk.line.length}`
      : baseD
        ? `${gameSeq.current}:${baseD.turn}:${baseD.side}:${baseD.scores[0]}:${baseD.scores[1]}:${baseD.postResetSameTurn ? 1 : 0}:${hist?.root ?? 0}`
        : "";
  useEffect(() => {
    setStagedSpawns([]);
    setUndoKinds([]);
    setRedoStack([]);
    setSpawnUnit(null);
    setConfirmResign(false);
    clearSelection();
    dragCleanupRef.current?.();
  }, [clearSelection, stageKey]);

  const genExtraCredit = useMemo(() => {
    if (!isGeneralingMatch || !curMatchJson || !baseD) return 0;
    const spend = curMatchJson.spendable_budget;
    if (typeof spend === "number") return Math.max(0, spend - baseD.money[baseD.side]);
    return Math.max(0, curMatchJson.payable_capacity ?? 0);
  }, [isGeneralingMatch, curMatchJson, baseD]);

  const stagedPreview = useMemo(
    () =>
      baseD && implicitPhase
        ? applyStagedSpawns(baseD, stagedSpawns, genExtraCredit)
        : { board: baseD, applied: [] as StagedSpawnOp[], stagedCells: new Set<number>(), droppedCells: [] as number[] },
    [baseD, implicitPhase, stagedSpawns, genExtraCredit],
  );
  const stagedBuySpend = useMemo(() => {
    if (!baseD || !implicitPhase) return 0;
    let total = 0;
    for (const op of stagedPreview.applied) {
      if (op.kind === "buy") total += unitDefFor(baseD, baseD.side, op.unit).cost;
    }
    return total;
  }, [baseD, implicitPhase, stagedPreview.applied]);
  const liveCashNow = useMemo(() => {
    if (!baseD) return 0;
    const baseCash =
      isGeneralingMatch && typeof curMatchJson?.cash_now === "number"
        ? curMatchJson.cash_now
        : baseD.money[baseD.side];
    return baseCash - stagedBuySpend;
  }, [baseD, isGeneralingMatch, curMatchJson, stagedBuySpend]);
  const liveDebtNow = Math.max(0, -liveCashNow);
  const livePayableCapacity = isGeneralingMatch ? Math.max(0, curMatchJson?.payable_capacity ?? 0) : 0;
  const liveSpendable = isGeneralingMatch
    ? Math.max(0, liveCashNow + livePayableCapacity)
    : (stagedPreview.board?.money[stagedPreview.board.side] ?? 0);
  // Prune any staged spawn that was invalidated by a subsequent attack-phase move.
  useEffect(() => {
    if (implicitPhase && stagedPreview.droppedCells.length > 0) {
      setStagedSpawns(stagedPreview.applied);
    }
  }, [implicitPhase, stagedPreview.droppedCells.length, stagedPreview.applied]);

  const d = stagedPreview.board;
  const summary = useMemo(() => (d ? summarizeBoard(d) : null), [d]);
  const necroLethal = useMemo<[boolean, boolean]>(
    () => [!!summary?.sides[0].necroThreats?.lethal, !!summary?.sides[1].necroThreats?.lethal],
    [summary],
  );

  /** Aux for whatever position is on the board; none for a turn being composed,
   *  which no net has seen. */
  const aux = compose ? undefined : (walk?.at ?? analysis)?.aux;
  /** The session's node for the position on the board, when it has one. */
  const shownNode = analysis ? nodeAt(analysis.nodes, walk?.line ?? []) : undefined;
  const nodeInfo = shownNode === undefined ? undefined : analysis?.nodes[shownNode];
  /** The value head here, before any search. */
  const netValue = nodeInfo?.priorValue ?? walk?.at.value;
  /** The search's value here: at the root, what the search reports; down a
   *  line, the node's mean. */
  const searchValue = walk ? (nodeInfo && nodeInfo.totalVisits > 0 ? nodeInfo.value : undefined) : analysis?.value;
  /** Turns can be added only where the tree has an evaluated node. */
  const canAddHere = !!nodeInfo && nodeInfo.priorValue !== undefined && !nodeInfo.terminal;

  // ── analysis requests ─────────────────────────────────────────────────────

  /** Put a variation on the board: the position after `line`, and what the
   *  nets say about it. Never searches -- the tree comes from the session. */
  const showLine = useCallback(
    async (line: Uint8Array[], labels: string[]) => {
      const h0 = histRef.current;
      if (!h0 || !H.isBoundary(h0, h0.current, turnInfo)) return;
      if (line.length === 0) {
        clearWalk();
        return;
      }
      bumpWalk();
      const wgen = walkGen.current;
      const wsignal = walkAbort.current.signal;
      const gen = navGen.current;
      const signal = viewAbort.current.signal;
      const at = h0.current;
      const current = () => !unmounted.current && gen === navGen.current && wgen === walkGen.current;
      const end = beginAnalysis();
      setError(null);
      try {
        // `line` walks forward from the handle, which is where the session is rooted.
        const h = await ensureAt(at);
        if (!h || !current()) return;
        const res = await client.analyze(create(AnalyzeRequestSchema, { handle: h, line, evalOnly: true, fast }), {
          signal: AbortSignal.any([signal, wsignal, AbortSignal.timeout(120000)]),
        });
        if (!current()) return;
        if (res.state) walkCache.current.set(lineKey(line), res.state);
        setWalk({ line, labels, at: res });
      } catch (err) {
        if (current()) setError(errText(err));
      } finally {
        end();
      }
    },
    [beginAnalysis, bumpWalk, clearWalk, client, ensureAt, fast],
  );

  /** Start a session on the position the record is at. `simulations` 0 runs
   *  the configured budget; 1 only expands the root, for running by hand. */
  const startSession = useCallback(
    async (simulations: number) => {
      const h0 = histRef.current;
      if (!h0 || !H.isBoundary(h0, h0.current, turnInfo)) return;
      const gen = navGen.current;
      const signal = viewAbort.current.signal;
      const at = h0.current;
      const end = beginAnalysis();
      setError(null);
      setNote(null);
      setCompose(null);
      try {
        const h = await ensureAt(at);
        if (!h || gen !== navGen.current) return;
        const res = await client.session(
          // No budget, candidate count or kernel of its own: the engine's
          // search config decides all of them.
          create(SessionRequestSchema, { handle: h, fast, op: { case: "simulations", value: simulations } }),
          { signal: AbortSignal.any([signal, AbortSignal.timeout(300000)]) },
        );
        if (unmounted.current || gen !== navGen.current) return;
        walkCache.current = new Map();
        setSession(res.analysis ? { id: res.session, res: res.analysis } : null);
        clearWalk();
        setExpanded(new Set());
      } catch (err) {
        if (!unmounted.current && gen === navGen.current) setError(errText(err));
      } finally {
        end();
      }
    },
    [beginAnalysis, clearWalk, client, ensureAt, fast, setSession],
  );

  /** One request to the running session; refused while another is in flight. */
  const sessionOp = useCallback(
    async (op: SessionRequest["op"]): Promise<SessionResponse | null> => {
      const s = sessionRef.current;
      if (!s) return null;
      if (sessionBusy.current) {
        setNote("The search is still answering the previous request.");
        return null;
      }
      sessionBusy.current = true;
      const gen = navGen.current;
      const signal = viewAbort.current.signal;
      const end = beginAnalysis();
      setError(null);
      try {
        const res = await client.session(create(SessionRequestSchema, { session: s.id, op }), {
          signal: AbortSignal.any([signal, AbortSignal.timeout(300000)]),
        });
        if (unmounted.current || gen !== navGen.current || sessionRef.current?.id !== s.id) return null;
        if (res.analysis) setSession({ id: res.session, res: res.analysis });
        setNote(res.note || null);
        return res;
      } catch (err) {
        if (!unmounted.current && gen === navGen.current) setError(errText(err));
        return null;
      } finally {
        sessionBusy.current = false;
        end();
      }
    },
    [beginAnalysis, client, setSession],
  );

  const step = (n: number) => void sessionOp({ case: "simulations", value: n });
  const forceVisit = useCallback(
    (line: Uint8Array[]) => void sessionOp({ case: "force", value: create(ForceVisitSchema, { line }) }),
    [sessionOp],
  );

  /** Start playing a turn on the board, to add under the node on the board. */
  const startCompose = useCallback(async () => {
    const start = walk?.at.state ?? analysis?.state;
    if (!sessionRef.current || !start || busyRef.current) return;
    const gen = navGen.current;
    const wgen = walkGen.current;
    const sid = sessionRef.current.id;
    setError(null);
    setNote(null);
    setBusy(true);
    try {
      // A scratch game from the position on the board: the engine checks each
      // action as it is played, and the real game never sees them.
      const h = await client.newGame(create(NewGameRequestSchema, { gameId: GameId.MINIONS, initialState: start }));
      const st = await client.getState(h);
      // The board (or the session) moved on while the scratch game started.
      if (unmounted.current || gen !== navGen.current || wgen !== walkGen.current || sessionRef.current?.id !== sid) return;
      setCompose({ id: ++composeSeq.current, handle: h, start: st, state: st, moves: [], at: walk?.line ?? [], atLabels: walk?.labels ?? [] });
      clearSelection();
      setSpawnUnit(null);
    } catch (err) {
      if (!unmounted.current) setError(errText(err));
    } finally {
      setBusy(false);
    }
  }, [clearSelection, client, analysis, walk, setBusy, setCompose]);

  const composeMove = sendMove;

  /** Take back the composed turn's last action instantaneously via local replay;
   *  the scratch server handle is invalidated (`handle: null`) and lazily
   *  recreated in 1 RPC on the next move or turn commit. */
  const composeUndo = useCallback(() => {
    const c = composeRef.current;
    if (!c || c.moves.length === 0 || busyRef.current) return;
    const startBoard = safeDecode(c.start);
    if (!startBoard) return;
    const undone = c.moves[c.moves.length - 1];
    const moves = c.moves.slice(0, -1);
    const replayed = replayMovesLocal(startBoard, moves);
    const nextState = replayed.steps.length === 0 ? c.start : gameStateFromDecoded(replayed.board);
    setError(null);
    if (undone) setRedoStack((prev) => [...prev, { kind: "engine", payload: undone }]);
    setCompose((cur) =>
      cur && cur.id === c.id
        ? { ...cur, handle: null, state: nextState, moves: replayed.steps.map((s) => s.move) }
        : cur,
    );
    clearSelection();
  }, [clearSelection, setCompose]);

  // A composed turn goes into the tree the moment it ends -- the side to move
  // changes, or the game does -- and the board then shows where it leads, with
  // the tree opened down to it.
  useEffect(() => {
    if (!compose || compose.moves.length === 0) return;
    const ended =
      turnInfo(compose.state).side !== turnInfo(compose.start).side || compose.state.outcome !== Outcome.IN_PROGRESS;
    if (!ended) return;
    const c = compose;
    setCompose(null);
    void (async () => {
      const res = await sessionOp({ case: "add", value: create(AddChildSchema, { at: c.at, moves: c.moves }) });
      const added = res?.added;
      const nodes = res?.analysis?.nodes;
      if (!added || !nodes) return;
      const parent = nodeAt(nodes, c.at);
      const edge = parent === undefined ? undefined : nodes[parent].edges.find((e) => sameTurn(e.turn, added));
      setExpanded((prev) => new Set([...prev, ...lineKeys(nodes, c.at)]));
      void showLine([...c.at, added], [...c.atLabels, edge?.label || "pass"]);
    })();
  }, [compose, sessionOp, showLine]);

  /** Play a root candidate for real, then let the new position become the
   *  root. Recorded as a `turn` node: committing from the analyser off an
   *  earlier position is exactly how a variation gets made, and the replay
   *  has to know this one needs ApplyTurn rather than ApplyMove. */
  const commitTurn = useCallback(
    async (turn: Uint8Array, label?: string) => {
      const h0 = histRef.current;
      if (!h0 || !H.isBoundary(h0, h0.current, turnInfo)) return;
      const parentId = h0.current;
      const gen = navGen.current;
      const gseq = gameSeq.current;
      const end = beginAnalysis();
      setError(null);
      try {
        const h = await ensureAt(parentId);
        if (!h || staleGame(gseq, null)) return;
        const next = await client.applyTurn(create(ApplyTurnRequestSchema, { handle: h, turn }), {
          signal: AbortSignal.timeout(30000),
        });
        if (unmounted.current || staleGame(gseq, h)) return;
        if (record(parentId, turn, next, gen, h, "turn", label)?.followed) {
          clearSelection();
          setSpawnUnit(null);
        }
      } catch (err) {
        if (!unmounted.current) setError(errText(err));
      } finally {
        end();
      }
    },
    [beginAnalysis, clearSelection, client, ensureAt, record, staleGame],
  );

  // ── playing on the board ──────────────────────────────────────────────────

  /** Board clicks play: into the composed turn while composing, and into the
   *  game on a human's turn -- but not while a variation is on the board, which
   *  is not the position the game is in. */
  const canAct = (compose ? boardLive && !busy : humanTurn && !walk && !boardBlockedByGen) && !!d && !!baseD;
  const canActGeneraling = humanTurn && !walk && inGeneralingPhase && !!curMatchState && !!curMatchJson;
  const act = (payload: Uint8Array) => void (compose ? composeMove(payload) : sendMove(payload));
  const opToBytes = (op: StagedSpawnOp): Uint8Array =>
    op.kind === "buy" ? new Uint8Array([2, op.unit]) : new Uint8Array([3, op.unit, op.cell]);

  /** Take back the last action of the turn being played -- never past the
   *  turn's start, so only before "end turn" hands it over. */
  const engineCanUndo =
    !!hist &&
    !!curNode &&
    curNode.parent !== null &&
    curNode.kind === "move" &&
    atTip &&
    !busy &&
    !compose &&
    !H.isBoundary(hist, hist.current, turnInfo) &&
    state != null &&
    activeSeatNow === "human";
  const hasStagedUndo = implicitPhase && !busy && !compose && stagedPreview.applied.length > 0;
  const canUndo = engineCanUndo || hasStagedUndo;
  const undo = useCallback(() => {
    if (busyRef.current || composeRef.current) return;
    const h = histRef.current;
    const node = h ? H.node(h, h.current) : undefined;
    const st = node?.state ?? null;
    const liveAtTip = !!h && h.current === H.tipOf(h, h.current);
    const nodeSeat = node?.matchJson
      ? seatsRef.current[node.matchJson.side === 1 ? 1 : 0]
      : st
        ? seatOf(st)
        : "human";
    const liveEngineCanUndo =
      !!h &&
      !!node &&
      node.parent !== null &&
      node.kind === "move" &&
      liveAtTip &&
      !H.isBoundary(h, h.current, turnInfo) &&
      st != null &&
      nodeSeat === "human";
    const liveBaseD = safeDecode(st);
    const liveBlockedByGen = isBoardBlockedByGen(node?.matchJson);
    const liveImplicit =
      !!liveBaseD &&
      st?.outcome === Outcome.IN_PROGRESS &&
      liveBaseD.winner === 0 &&
      liveBaseD.phase === PHASE_ATTACK &&
      !liveBlockedByGen &&
      !walk &&
      nodeSeat === "human";
    const ops = stagedSpawnsRef.current;
    const liveHasStagedUndo =
      liveImplicit &&
      ops.length > 0 &&
      applyStagedSpawns(liveBaseD, ops, genExtraCreditOf(node?.matchJson, liveBaseD)).applied.length > 0;
    if (!liveEngineCanUndo && !liveHasStagedUndo) return;
    const kinds = undoKindsRef.current;
    const lastKind = kinds[kinds.length - 1];
    if (liveHasStagedUndo && (lastKind === "staged" || !liveEngineCanUndo)) {
      const lastOp = ops[ops.length - 1];
      if (lastOp) setRedoStack((prev) => [...prev, { kind: "staged", op: lastOp }]);
      setStagedSpawns((prev) => prev.slice(0, -1));
      setUndoKinds((prev) => prev.slice(0, -1));
      clearSelection();
      return;
    }
    if (!h || !liveEngineCanUndo || !node || node.parent === null) return;
    if (node.isGenStep && node.move) {
      const decoded = new TextDecoder().decode(node.move);
      const moveKey = decoded.startsWith("gen:") ? decoded.slice(4) : decoded;
      if (moveKey) setRedoStack((prev) => [...prev, { kind: "gen", moveKey }]);
    } else if (node.move) {
      setRedoStack((prev) => [...prev, { kind: "engine", payload: node.move! }]);
    }
    const after = H.drop(h, node.id);
    if (handleAt.current !== null && !after.nodes.has(handleAt.current)) handleAt.current = null;
    commitHist(after);
    invalidateView();
    setDoomRebateRequired(0);
    setUndoKinds((prev) => (prev.length > 0 ? prev.slice(0, -1) : prev));
    clearSelection();
    setSpawnUnit(null);
  }, [walk, clearSelection, commitHist, invalidateView, setStagedSpawns, setUndoKinds]);

  const canRedo =
    !busy &&
    redoStack.length > 0 &&
    (compose
      ? boardLive
      : !!hist && atTip && !walk && !!state && inProgress && activeSeatNow === "human");
  const redo = useCallback(() => {
    if (!canRedo) return;
    const item = redoStack[redoStack.length - 1];
    if (!item) return;
    setRedoStack((prev) => prev.slice(0, -1));
    if (item.kind === "staged") {
      if (!implicitPhase) return;
      setStagedSpawns((prev) => [...prev, item.op]);
      setUndoKinds((prev) => [...prev, "staged"]);
      clearSelection();
      return;
    }
    if (item.kind === "gen") {
      void applyGenMove(item.moveKey);
      return;
    }
    void sendMoveSeq([item.payload], { keepRedo: true });
  }, [canRedo, clearSelection, redoStack, implicitPhase, applyGenMove, sendMoveSeq]);

  /** Reset only the current turn back to its start (never touches previous turns). */
  const turnStartId = hist ? H.turnStart(hist, hist.current, turnInfo) : null;
  const hasTurnEngineMoves =
    !compose &&
    !!hist &&
    turnStartId !== null &&
    turnStartId !== hist.current &&
    atTip &&
    !walk &&
    !!state &&
    state.outcome === Outcome.IN_PROGRESS &&
    seatOf(state) === "human";
  const hasTurnStagedOps = implicitPhase && stagedPreview.applied.length > 0;
  const canResetTurn = !busy && (compose ? compose.moves.length > 0 || hasTurnStagedOps : hasTurnEngineMoves || hasTurnStagedOps);
  const resetTurn = useCallback(() => {
    if (!canResetTurn) return;
    setStagedSpawns([]);
    setUndoKinds([]);
    setRedoStack([]);
    clearSelection();
    setSpawnUnit(null);
    if (composeRef.current) {
      const c0 = composeRef.current;
      if (c0.moves.length === 0) return;
      setError(null);
      setCompose((cur) => (cur && cur.id === c0.id ? { ...cur, handle: null, state: c0.start, moves: [] } : cur));
      return;
    }
    const h = histRef.current;
    if (!h) return;
    const startId = H.turnStart(h, h.current, turnInfo);
    if (startId === h.current) return;
    let id = h.current;
    let child: number | null = null;
    while (id !== startId) {
      const n = H.node(h, id);
      if (!n || n.parent === null) return;
      child = id;
      id = n.parent;
    }
    if (child === null) return;
    const after = H.drop(h, child);
    if (handleAt.current !== null && !after.nodes.has(handleAt.current)) handleAt.current = null;
    commitHist(after);
    invalidateView();
    dropAnalysis();
  }, [canResetTurn, clearSelection, commitHist, dropAnalysis, invalidateView, setCompose, setStagedSpawns, setUndoKinds]);

  /** Take back whole turns: to the start of the human's turn being played,
   *  or (at a turn's start) of their previous turn, dropping the engine's
   *  reply. A search in flight is abandoned; the server re-syncs by replay on
   *  the next move. */
  const takeBackTarget = (() => {
    if (!hist || !curNode || compose || !atTip) return null;
    let id: number | null = curNode.parent;
    while (id !== null) {
      const n = H.node(hist, id);
      if (!n) return null;
      if (H.isBoundary(hist, id, turnInfo) && seatOf(n.state) === "human") return id;
      id = n.parent;
    }
    return null;
  })();
  const takeBack = useCallback(() => {
    const h = histRef.current;
    if (!h || takeBackTarget === null || !H.node(h, takeBackTarget)) return;
    // The child of the target on the path to the current node.
    let id = h.current;
    let child: number | null = null;
    while (id !== takeBackTarget) {
      const n = H.node(h, id);
      if (!n || n.parent === null) return;
      child = id;
      id = n.parent;
    }
    if (child === null) return;
    engineAbort.current?.abort();
    engineTurnRef.current = null;
    netCfgKey.current = null;
    const after = H.drop(h, child);
    if (handleAt.current !== null && !after.nodes.has(handleAt.current)) handleAt.current = null;
    commitHist(after);
    invalidateView();
    dropAnalysis();
    setStagedSpawns([]);
    setUndoKinds([]);
    setRedoStack([]);
    clearSelection();
    setSpawnUnit(null);
  }, [takeBackTarget, clearSelection, commitHist, invalidateView, dropAnalysis]);

  const onPromote = useCallback(
    (id: number) => {
      const h = histRef.current;
      if (h) commitHist(H.promote(h, id));
    },
    [commitHist],
  );
  const onDrop = useCallback(
    (id: number) => {
      const h = histRef.current;
      if (!h) return;
      const dropped = H.drop(h, id);
      // Dropping a variation can leave `current` on its branch point, which
      // may sit partway through a turn.
      const after = {
        ...dropped,
        current: H.isStop(dropped, dropped.current, turnInfo) ? dropped.current : H.turnStart(dropped, dropped.current, turnInfo),
      };
      // The handle may have been sitting inside the subtree just removed;
      // forget it so the next use resyncs.
      if (handleAt.current !== null && !after.nodes.has(handleAt.current)) handleAt.current = null;
      if (after.current !== h.current) {
        invalidateView();
        dropAnalysis();
      }
      commitHist(after);
    },
    [commitHist, dropAnalysis, invalidateView],
  );

  // Highlights for the current selection.
  // Movement/attacks/cycles run on `baseD` (attack-phase state) so staged
  // spawns never block attack-phase moves; spawn hexes run on `d` (preview).
  const moveSet = useMemo(
    () =>
      new Set(baseD && selected != null && baseD.phase === PHASE_ATTACK && canMovePiece(baseD, selected) ? moveTargets(baseD, selected) : []),
    [baseD, selected],
  );
  const attackSet = useMemo(
    () => new Set(baseD && selected != null && baseD.phase === PHASE_ATTACK ? attackTargets(baseD, selected) : []),
    [baseD, selected],
  );
  const futureAttackMap = useMemo(
    () =>
      baseD && selected != null && baseD.phase === PHASE_ATTACK
        ? computeFutureAttackMap(baseD, selected)
        : new Map<number, number>(),
    [baseD, selected],
  );
  const stagedBuyCounts = useMemo(() => {
    const counts = new Map<number, number>();
    if (!implicitPhase) return counts;
    for (const op of stagedPreview.applied) {
      if (op.kind === "buy") counts.set(op.unit, (counts.get(op.unit) ?? 0) + 1);
    }
    return counts;
  }, [implicitPhase, stagedPreview.applied]);
  const slotOf = (u: number) => (u >= 1 && u < NUM_UNITS_EXT ? u - 1 : -1);
  const activeBuyableUnits = useMemo(() => (d ? buyableUnitsFor(d, d.side) : BUYABLE), [d]);
  const spawnHeld = d && spawnUnit != null ? (d.reinforcements[d.side][slotOf(spawnUnit)] ?? 0) : 0;
  const canPlaceSpawn = !!d && !!baseD && (implicitPhase || baseD.phase === PHASE_SPAWN) && !d.spawnLocked;
  const spellGrantSpawnCells = useMemo(() => {
    const byUnit = new Map<number, number[]>();
    if (!baseD?.spellsEnabled || baseD.phase !== PHASE_SPAWN || spellLegalMoves.length === 0) return byUnit;
    for (const m of spellLegalMoves) {
      if (m.type !== "spawn" || !m.mv_hex) continue;
      try {
        const b = hexToBytes(m.mv_hex);
        if (b.length === 3 && b[0] === 3) {
          let arr = byUnit.get(b[1]);
          if (!arr) {
            arr = [];
            byUnit.set(b[1], arr);
          }
          arr.push(b[2]);
        }
      } catch {
        // ignore malformed mv_hex
      }
    }
    return byUnit;
  }, [baseD, spellLegalMoves]);
  const spawnSet = useMemo(() => {
    if (!d || !canPlaceSpawn || spawnUnit == null || spawnHeld <= 0) return new Set<number>();
    const out = new Set(spawnCells(d, d.side, spawnUnit));
    const extra = spellGrantSpawnCells.get(spawnUnit);
    if (extra) for (const cell of extra) out.add(cell);
    return out;
  }, [d, canPlaceSpawn, spawnUnit, spawnHeld, spellGrantSpawnCells]);
  /** Build auto-pick (+ prioritized discard when paying mana debt) payloads for unpicked spells on End Turn. */
  const autoOfferPayloadsForEndTurn = (dec: DecodedBoard | null, spJson: SpellStateJson | null): Uint8Array[] => {
    if (!dec?.spellsEnabled) return [];
    const offerIds: number[] =
      spJson?.spell_offer && spJson.spell_offer.length > 0
        ? spJson.spell_offer.map((o) => o.id)
        : dec.spells?.offered && dec.spells.offered.length > 0
          ? [...dec.spells.offered]
          : [];
    if (offerIds.length === 0) return [];
    const debt = spJson?.mana_debt ?? dec.spells?.manaDebt ?? 0;
    if (debt > 0) {
      // Prioritize discarding an unpicked spell to pay mana debt before touching cards in hand.
      const discardableIdxs = offerIds
        .map((id, idx) => ({ id, idx }))
        .filter(({ id }) => !spellMetaById(id)?.cantrip);
      if (discardableIdxs.length > 0) {
        const chosen = discardableIdxs[Math.floor(Math.random() * discardableIdxs.length)];
        return [encodePickSpellMove(chosen.idx), encodeDiscardSpellMove(chosen.id)];
      }
    }
    const pickIdx = Math.floor(Math.random() * offerIds.length);
    return [encodePickSpellMove(pickIdx)];
  };

  // Fetch authoritative spell legal actions & spell state JSON whenever a spell/necro-pick board is shown
  // (skipped only when board is blocked by PickNecro / between_color / spell_reveal).
  const [offerPreviewMoves, setOfferPreviewMoves] = useState<OfferPreviewMoves>({});
  const shownHex = useMemo(() => (shownState ? bytesToHex(shownState.payload) : null), [shownState]);
  const needsSpellApi = Boolean(!boardBlockedByGen && baseD && (baseD.spellsEnabled || baseD.necroPickPending?.some(Boolean)));
  useEffect(() => {
    setOfferPreviewMoves({});
    if (!needsSpellApi || !shownHex || !latticeAvail) {
      setSpellLegalMoves([]);
      setSpellStateJson(null);
      return;
    }
    const ac = new AbortController();
    fetch(`/latapi/legal?state=${encodeURIComponent(shownHex)}&include_state=1&reveal=${spellReveal ? "1" : "0"}`, {
      cache: "no-store",
      signal: ac.signal,
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((res: LegalMovesResponse | null) => {
        if (ac.signal.aborted || !res) return;
        const moves = Array.isArray(res.moves) ? res.moves : [];
        setSpellLegalMoves(moves);
        setSpellStateJson(res.state_json?.spells ?? null);
        // Prefetch post-pick legal moves for each distinct offered spell so direct cast/discard
        // from the offer panel uses exact backend legality and cancels cleanly on Esc.
        const picks: LegalMoveItem[] = [];
        const seenIdx = new Set<number>();
        for (const m of moves) {
          if (m.type === "pick_spell" && typeof m.idx === "number" && Number.isInteger(m.idx) && m.idx >= 0 && !seenIdx.has(m.idx)) {
            seenIdx.add(m.idx);
            picks.push(m);
          }
        }
        if (picks.length === 0) return;
        void Promise.all(
          picks.map(async (pk) => {
            try {
              const appR = await fetch(
                `/latapi/apply?state=${encodeURIComponent(shownHex)}&mv=${encodeURIComponent(pk.mv_hex)}`,
                { cache: "no-store", signal: ac.signal },
              );
              if (!appR.ok) return null;
              const appJson = (await appR.json()) as { state?: string } | null;
              if (!appJson?.state || ac.signal.aborted) return null;
              const legR = await fetch(`/latapi/legal?state=${encodeURIComponent(appJson.state)}`, {
                cache: "no-store",
                signal: ac.signal,
              });
              if (!legR.ok) return null;
              const legJson = (await legR.json()) as LegalMovesResponse | null;
              if (!legJson || !Array.isArray(legJson.moves)) return null;
              return [pk.idx as number, legJson.moves] as const;
            } catch {
              return null;
            }
          }),
        ).then((pairs) => {
          if (ac.signal.aborted) return;
          const next: OfferPreviewMoves = {};
          for (const pair of pairs) {
            if (pair) next[pair[0]] = pair[1];
          }
          setOfferPreviewMoves(next);
        });
      })
      .catch(() => {
        if (!ac.signal.aborted) {
          setSpellLegalMoves([]);
          setOfferPreviewMoves({});
        }
      });
    return () => ac.abort();
  }, [needsSpellApi, shownHex, latticeAvail, spellReveal]);

  const activeSpellLegalMoves = useMemo(
    () => legalMovesForSelection(spellSelection, spellLegalMoves, offerPreviewMoves),
    [spellSelection, spellLegalMoves, offerPreviewMoves],
  );

  const spellTargeting = useMemo(
    () => (baseD ? computeSpellTargeting(spellSelection, activeSpellLegalMoves, baseD.spec) : null),
    [baseD, spellSelection, activeSpellLegalMoves],
  );

  const executeSpellMove = useStableCallback((move: LegalMoveItem) => {
    if (!canAct || !move.mv_hex) return;
    try {
      const bytes = hexToBytes(move.mv_hex);
      clearSelection();
      setSpawnUnit(null);
      act(bytes);
    } catch (e) {
      setError(`Spell action decode failed: ${errText(e)}`);
    }
  });

  const executeSpellMoveSeq = useStableCallback((moves: readonly LegalMoveItem[]) => {
    if (!canAct || moves.length === 0) return;
    try {
      const payloads = moves.map((m) => hexToBytes(m.mv_hex));
      clearSelection();
      setSpawnUnit(null);
      void sendMoveSeq(payloads);
    } catch (e) {
      setError(`Spell action decode failed: ${errText(e)}`);
    }
  });

  // Clear picked unit when the last copy of it has been placed.
  useEffect(() => {
    if (spawnUnit != null && spawnHeld === 0) setSpawnUnit(null);
  }, [spawnUnit, spawnHeld]);

  /** Closeable earlier units in the active cycle chain, mapped to the exact cycle clicking them executes. */
  const cycleCloserMap = useMemo(() => {
    if (!baseD || !canAct || baseD.phase !== PHASE_ATTACK || cycleChain.length < 2) return new Map<number, number[]>();
    return cycleClosers(baseD, cycleChain);
  }, [baseD, canAct, cycleChain]);
  useEffect(() => {
    // A position change (a move played, undone, or browsed) clears selection & cycle chain.
    clearSelection();
  }, [shownState, clearSelection]);

  /** A board click. True when it played or selected something; false leaves
   *  the click to the inspector (which pins the hex). */
  const onCell = useStableCallback((i: number): boolean => {
    if (suppressClickRef.current) return true;
    if (!canAct || !d || !baseD) return false;
    // Active interactive spell / native terrain target-selection takes top priority.
    if (spellSelection) {
      const res = resolveSpellCellClick(spellSelection, i, activeSpellLegalMoves, baseD.spec);
      if (res.kind === "execute") {
        if (spellSelection.kind === "spell" && spellSelection.autoPickIdx != null) {
          const pickMv =
            spellLegalMoves.find((m) => m.type === "pick_spell" && m.idx === spellSelection.autoPickIdx) ??
            spellLegalMoves.find((m) => m.type === "pick_spell") ?? {
              type: "pick_spell",
              label: `pick_spell ${spellSelection.autoPickIdx}`,
              mv_hex: bytesToHex(encodePickSpellMove(spellSelection.autoPickIdx)),
              idx: spellSelection.autoPickIdx,
            };
          executeSpellMoveSeq([pickMv, res.move]);
        } else {
          executeSpellMove(res.move);
        }
        return true;
      }
      if (res.kind === "advance") {
        setSpellSelection(res.next);
        return true;
      }
      setSpellSelection(null);
      return false;
    }
    // Staged or live spawn placement takes priority when a reinforcement unit is picked.
    if (spawnUnit != null && spawnSet.has(i)) {
      if (implicitPhase) {
        setRedoStack([]);
        setStagedSpawns((prev) => [...prev, { kind: "spawn", unit: spawnUnit, cell: i }]);
        setUndoKinds((prev) => [...prev, "staged"]);
        clearSelection();
      } else {
        act(new Uint8Array([3, spawnUnit, i]));
      }
      return true;
    }
    if (baseD.phase === PHASE_ATTACK) {
      if (selected != null && moveSet.has(i)) {
        act(new Uint8Array([0, selected, i]));
        clearSelection();
        return true;
      }
      if (selected != null && attackSet.has(i)) {
        act(new Uint8Array([1, selected, i]));
        clearSelection();
        return true;
      }
      // One-gesture move-and-attack onto an amber future-attack enemy.
      if (selected != null && futureAttackMap.has(i)) {
        const origin = futureAttackMap.get(i)!;
        clearSelection();
        void sendMoveSeq([new Uint8Array([0, selected, origin]), new Uint8Array([1, origin, i])]);
        return true;
      }
      // Clicking a staged spawn hex (when not moving/attacking onto it) returns it to reinforcements.
      if (implicitPhase && stagedPreview.stagedCells.has(i)) {
        setRedoStack([]);
        setStagedSpawns((prev) => {
          const idx = prev.findIndex((op) => op.kind === "spawn" && op.cell === i);
          return idx < 0 ? prev : [...prev.slice(0, idx), ...prev.slice(idx + 1)];
        });
        clearSelection();
        return true;
      }
      const c = baseD.cells[i];
      if (c !== 0 && pieceSide(c) === baseD.side) {
        if (selected === i) {
          clearSelection();
          return true;
        }
        const res = advanceCycleChain(baseD, cycleChain, i);
        if (res.kind === "execute") {
          act(new Uint8Array([5, ...res.cycle]));
          clearSelection();
          return true;
        }
        if (res.kind === "select") {
          setSpawnUnit(null);
          setSelected(res.selected);
          setCycleChain(res.chain);
          return true;
        }
        clearSelection();
        setSpawnUnit(null);
        return false;
      }
      clearSelection();
      setSpawnUnit(null);
      return false;
    }
    if (spawnUnit === null) {
      const c = baseD.cells[i];
      if (c !== 0 && pieceSide(c) === baseD.side && canExilePiece(baseD, i)) {
        if (selected === i) {
          clearSelection();
        } else {
          setSelected(i);
          setCycleChain([]);
        }
        return true;
      }
      clearSelection();
      return false;
    }
    return false;
  });

  const canExileSelected = canAct && !!baseD && selected != null && canExilePiece(baseD, selected);
  const selectedExileUnit = canExileSelected && baseD && selected != null ? unitAt(baseD, selected) : null;
  const exileSelected = useStableCallback(() => {
    if (!canAct || !baseD || selected == null || !canExilePiece(baseD, selected)) return;
    const at = selected;
    clearSelection();
    act(encodeExileMove(at));
  });

  /** End the whole turn: when not spawn-locked transitions attack -> spawn,
   *  commits all valid staged buy/spawn ops in order, and ends the spawn phase
   *  atomically; on spawn-locked opener turns commits any staged buys before
   *  ending the turn directly. */
  const endPhase = useStableCallback(async () => {
    if (!canAct || !baseD) return;
    setConfirmResign(false);
    const autoOfferEnd = autoOfferPayloadsForEndTurn(baseD, spellStateJson);
    if (compose) {
      const c0 = composeRef.current;
      if (!c0 || busyRef.current) return;
      const seq: Uint8Array[] =
        baseD.phase === PHASE_ATTACK
          ? !baseD.spawnLocked
            ? baseD.spellsEnabled
              ? [new Uint8Array([4]), ...stagedPreview.applied.map(opToBytes)]
              : [new Uint8Array([4]), ...stagedPreview.applied.map(opToBytes), new Uint8Array([4])]
            : [...stagedPreview.applied.map(opToBytes), ...autoOfferEnd, new Uint8Array([4])]
          : [...autoOfferEnd, new Uint8Array([4])];
      setStagedSpawns([]);
      setUndoKinds([]);
      setRedoStack([]);
      setSpawnUnit(null);
      clearSelection();
      setError(null);
      setBusy(true);
      try {
        const h =
          c0.handle ??
          (await client.newGame(create(NewGameRequestSchema, { gameId: GameId.MINIONS, initialState: c0.state })));
        if (unmounted.current || composeRef.current?.id !== c0.id) return;
        let cur = c0.state;
        const added: Uint8Array[] = [];
        for (const payload of seq) {
          cur = await client.applyMove(
            create(ApplyMoveRequestSchema, {
              handle: h,
              move: create(MoveSchema, { gameId: GameId.MINIONS, payload }),
            }),
          );
          if (unmounted.current || composeRef.current?.id !== c0.id) return;
          added.push(payload);
          const curInfo = turnInfo(cur);
          if (
            cur.outcome !== Outcome.IN_PROGRESS ||
            curInfo.side !== baseD.side ||
            (!baseD.postResetSameTurn && !!curInfo.postResetSameTurn)
          ) {
            break;
          }
        }
        if (unmounted.current) return;
        setCompose((prev) => (prev && prev.id === c0.id ? { ...prev, handle: h, state: cur, moves: [...prev.moves, ...added] } : prev));
      } catch (err) {
        if (!unmounted.current) setError(errText(err));
      } finally {
        setBusy(false);
      }
      return;
    }
    if (baseD.phase !== PHASE_ATTACK) {
      setStagedSpawns([]);
      setRedoStack([]);
      setSpawnUnit(null);
      clearSelection();
      void sendMoveSeq([...autoOfferEnd, new Uint8Array([4])], { recordUndo: false });
      return;
    }
    const h0 = histRef.current;
    if (!h0 || busyRef.current) return;
    let parentId = h0.current;
    let gen = navGen.current;
    const gseq = gameSeq.current;
    const startNode = H.node(h0, parentId);
    const seq: Uint8Array[] =
      !baseD.spawnLocked
        ? baseD.spellsEnabled
          ? [new Uint8Array([4]), ...stagedPreview.applied.map(opToBytes)]
          : [new Uint8Array([4]), ...stagedPreview.applied.map(opToBytes), new Uint8Array([4])]
        : [...stagedPreview.applied.map(opToBytes), ...autoOfferEnd, new Uint8Array([4])];

    // Generaling mode BoardPlay: commit atomically via POST /latapi/gen_board_apply.
    // On HTTP 400 (e.g. uncollected doom rebate), preserve staged spawns and show the error toast.
    if (startNode?.matchState && startNode.matchJson) {
      setError(null);
      setBusy(true);
      try {
        const res = await postLatApi<GenBoardApplyResponse>("/gen_board_apply", {
          match_state: startNode.matchState,
          board_mvs: (startNode.boardMvs ?? []).join(","),
          mvs: seq.map(bytesToHex).join(","),
          reveal: spellReveal ? 1 : 0,
        });
        if (unmounted.current || gseq !== gameSeq.current) return;
        const nextSt = gameStateFromHex(res.state);
        if (!nextSt) throw new Error("Generaling board apply returned an invalid state");
        const hCur = histRef.current;
        if (!hCur || !hCur.nodes.has(parentId)) return;
        setStagedSpawns([]);
        setRedoStack([]);
        setSpawnUnit(null);
        clearSelection();
        if (res.turn_ended) {
          setUndoKinds([]);
          const after = H.pushAt(hCur, parentId, seq[seq.length - 1], nextSt, "move", undefined, {
            matchState: res.match_state,
            matchJson: res.match_json,
            boardMvs: [],
            genLabels: [],
          });
          const followed = gen === navGen.current;
          commitHist(followed ? after : { ...after, current: hCur.current });
          if (followed) {
            invalidateView();
            dropAnalysis();
            setDoomRebateRequired(0);
            setLastRevealToast(null);
            if (Array.isArray(res.board_legal_moves)) setSpellLegalMoves(res.board_legal_moves);
            if (res.state_json?.spells !== undefined) setSpellStateJson(res.state_json.spells);
          }
        } else {
          setUndoKinds((prev) => [...prev, "engine"]);
          const nextBMs = normalizeBoardMvs(res.board_mvs);
          const after = H.pushAt(hCur, parentId, seq[seq.length - 1], nextSt, "move", undefined, {
            matchState: res.match_state,
            matchJson: startNode.matchJson,
            boardMvs: nextBMs,
            genLabels: startNode.genLabels ?? [],
          });
          const followed = gen === navGen.current;
          commitHist(followed ? after : { ...after, current: hCur.current });
          if (followed) {
            invalidateView();
            dropAnalysis();
            setDoomRebateRequired(res.doom_rebate_required ?? 0);
            if (Array.isArray(res.legal_moves)) setSpellLegalMoves(res.legal_moves);
            if (res.state_json?.spells !== undefined) setSpellStateJson(res.state_json.spells);
          }
        }
      } catch (e) {
        if (!unmounted.current && gseq === gameSeq.current) setError(errText(e));
      } finally {
        setBusy(false);
      }
      return;
    }

    setStagedSpawns([]);
    setUndoKinds([]);
    setRedoStack([]);
    setSpawnUnit(null);
    clearSelection();
    setError(null);
    setBusy(true);
    try {
      const h = await ensureAt(parentId);
      if (!h || staleGame(gseq, null)) return;
      let cur = h0.nodes.get(parentId)?.state;
      for (const payload of seq) {
        const next = await client.applyMove(
          create(ApplyMoveRequestSchema, {
            handle: h,
            move: create(MoveSchema, { gameId: GameId.MINIONS, payload }),
          }),
        );
        if (unmounted.current || staleGame(gseq, h)) return;
        const r = record(parentId, payload, next, gen, h);
        if (!r) return;
        parentId = r.id;
        if (r.followed) gen = navGen.current;
        cur = next;
        const curInfo = turnInfo(cur);
        if (
          cur.outcome !== Outcome.IN_PROGRESS ||
          curInfo.side !== baseD.side ||
          (!baseD.postResetSameTurn && !!curInfo.postResetSameTurn)
        ) {
          break;
        }
      }
    } catch (e) {
      if (!unmounted.current) setError(errText(e));
    } finally {
      setBusy(false);
    }
  });

  /** Resign the current board: commits any valid staged buys/spawns first (so
   *  newly spawned units count toward graveyard income), then dispatches
   *  `Resign` (`[6]`) which collects income, awards 1 point to the opponent,
   *  and resets the board (or ends the match). */
  const resignBoard = useStableCallback(async () => {
    if (!canAct || compose || !baseD || !canResignBoard(baseD)) return;
    const h0 = histRef.current;
    if (!h0 || busyRef.current) return;
    setConfirmResign(false);
    let parentId = h0.current;
    let gen = navGen.current;
    const gseq = gameSeq.current;
    const startNode = H.node(h0, parentId);
    const staged = baseD.phase === PHASE_ATTACK ? stagedPreview.applied.map(opToBytes) : [];
    const seq: Uint8Array[] =
      staged.length > 0 && baseD.phase === PHASE_ATTACK
        ? !baseD.spawnLocked
          ? [new Uint8Array([4]), ...staged, encodeResignMove()]
          : [...staged, encodeResignMove()]
        : [encodeResignMove()];

    if (startNode?.matchState && startNode.matchJson) {
      setError(null);
      setBusy(true);
      try {
        const res = await postLatApi<GenBoardApplyResponse>("/gen_board_apply", {
          match_state: startNode.matchState,
          board_mvs: (startNode.boardMvs ?? []).join(","),
          mvs: seq.map(bytesToHex).join(","),
          reveal: spellReveal ? 1 : 0,
        });
        if (unmounted.current || gseq !== gameSeq.current) return;
        const nextSt = gameStateFromHex(res.state);
        if (!nextSt) throw new Error("Generaling resign returned an invalid state");
        const hCur = histRef.current;
        if (!hCur || !hCur.nodes.has(parentId)) return;
        setStagedSpawns([]);
        setUndoKinds([]);
        setRedoStack([]);
        setSpawnUnit(null);
        clearSelection();
        const after = H.pushAt(
          hCur,
          parentId,
          encodeResignMove(),
          nextSt,
          "move",
          undefined,
          res.turn_ended
            ? { matchState: res.match_state, matchJson: res.match_json, boardMvs: [], genLabels: [] }
            : {
                matchState: res.match_state,
                matchJson: startNode.matchJson,
                boardMvs: normalizeBoardMvs(res.board_mvs),
                genLabels: startNode.genLabels ?? [],
              },
        );
        const followed = gen === navGen.current;
        commitHist(followed ? after : { ...after, current: hCur.current });
        if (followed) {
          invalidateView();
          dropAnalysis();
          setDoomRebateRequired(0);
          setLastRevealToast(null);
        }
      } catch (e) {
        if (!unmounted.current && gseq === gameSeq.current) setError(errText(e));
      } finally {
        setBusy(false);
      }
      return;
    }

    setStagedSpawns([]);
    setUndoKinds([]);
    setRedoStack([]);
    setSpawnUnit(null);
    clearSelection();
    setError(null);
    setBusy(true);
    try {
      const h = await ensureAt(parentId);
      if (!h || staleGame(gseq, null)) return;
      for (const payload of seq) {
        const next = await client.applyMove(
          create(ApplyMoveRequestSchema, {
            handle: h,
            move: create(MoveSchema, { gameId: GameId.MINIONS, payload }),
          }),
        );
        if (unmounted.current || staleGame(gseq, h)) return;
        const r = record(parentId, payload, next, gen, h);
        if (!r) return;
        parentId = r.id;
        if (r.followed) gen = navGen.current;
        if (next.outcome !== Outcome.IN_PROGRESS || turnInfo(next).side !== baseD.side) break;
      }
    } catch (e) {
      if (!unmounted.current) setError(errText(e));
    } finally {
      setBusy(false);
    }
  });

  const buy = (u: number) => {
    if (suppressClickRef.current) return;
    if (!canAct || !d || !baseD) return;
    if (liveSpendable < unitDefFor(d, d.side, u).cost) return;
    if (implicitPhase) {
      setRedoStack([]);
      setStagedSpawns((prev) => [...prev, { kind: "buy", unit: u }]);
      setUndoKinds((prev) => [...prev, "staged"]);
      clearSelection();
      if (!d.spawnLocked) setSpawnUnit(u);
      return;
    }
    act(new Uint8Array([2, u]));
  };

  /** Right-click a Buy & spawn button to unstage the latest staged `buy` of
   *  that unit (and any dependent staged spawn if reinforcements would go < 0). */
  const unbuy = useCallback(
    (u: number) => {
      if (!canAct || !implicitPhase || !baseD) return;
      const ops = stagedSpawnsRef.current;
      let buyIdx = -1;
      for (let k = ops.length - 1; k >= 0; k--) {
        if (ops[k].kind === "buy" && ops[k].unit === u) {
          buyIdx = k;
          break;
        }
      }
      if (buyIdx < 0) return;
      const nextOps = [...ops.slice(0, buyIdx), ...ops.slice(buyIdx + 1)];
      const slot = slotOf(u);
      const baseHeld = slot >= 0 ? (baseD.reinforcements[baseD.side][slot] ?? 0) : 0;
      let buys = 0;
      let spawns = 0;
      for (const op of nextOps) {
        if (op.unit !== u) continue;
        if (op.kind === "buy") buys++;
        else spawns++;
      }
      if (baseHeld + buys < spawns) {
        for (let k = nextOps.length - 1; k >= 0; k--) {
          if (nextOps[k].kind === "spawn" && nextOps[k].unit === u) {
            nextOps.splice(k, 1);
            break;
          }
        }
      }
      const validated = applyStagedSpawns(baseD, nextOps).applied;
      const removedCount = ops.length - validated.length;
      setStagedSpawns(validated);
      setRedoStack([]);
      if (removedCount > 0) {
        setUndoKinds((prev) => {
          const next = [...prev];
          let left = removedCount;
          for (let k = next.length - 1; k >= 0 && left > 0; k--) {
            if (next[k] === "staged") {
              next.splice(k, 1);
              left--;
            }
          }
          return next;
        });
      }
    },
    [canAct, implicitPhase, baseD],
  );

  /** Click an active-side corner reinforcement chip to toggle spawn selection. */
  const selectSpawnUnit = useStableCallback((u: number) => {
    if (suppressClickRef.current || !canAct || !canPlaceSpawn || !d) return;
    if ((d.reinforcements[d.side][slotOf(u)] ?? 0) <= 0) return;
    clearSelection();
    setSpawnUnit((cur) => (cur === u ? null : u));
  });

  const pointerDownReinforcement = useStableCallback((u: number, e: ReactPointerEvent<SVGGElement>) => {
    beginShopDrag(u, false, e);
  });

  const contextMenuReinforcement = useStableCallback((u: number, e: ReactMouseEvent<SVGGElement>) => {
    if (!canAct || !implicitPhase || (stagedBuyCounts.get(u) ?? 0) <= 0) return;
    e.preventDefault();
    unbuy(u);
  });

  // ── pointer drag-and-drop (pieces, move+attack, 2-ally swaps, buy/spawn) ──

  const clientToBoardSvg = useCallback((clientX: number, clientY: number, spec: BoardSpec) => {
    const el = boardSvgRef.current;
    if (!el) return { svgX: 0, svgY: 0, inBoard: false };
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return { svgX: 0, svgY: 0, inBoard: false };
    const svgX = ((clientX - rect.left) / rect.width) * spec.svgW;
    const svgY = ((clientY - rect.top) / rect.height) * spec.svgH;
    const margin = spec.R * 1.5;
    const inBoard = svgX >= -margin && svgX <= spec.svgW + margin && svgY >= -margin && svgY <= spec.svgH + margin;
    return { svgX, svgY, inBoard };
  }, []);

  const beginPieceDrag = useStableCallback((from: number, e: ReactPointerEvent) => {
    if (e.button !== 0 || e.altKey || !canAct || !baseD || baseD.phase !== PHASE_ATTACK) return;
    const cellByte = baseD.cells[from];
    if (cellByte === 0 || pieceSide(cellByte) !== baseD.side) return;
    if (!canMovePiece(baseD, from) && !canAttackPiece(baseD, from)) return;
    const dMoveSet = new Set(canMovePiece(baseD, from) ? moveTargets(baseD, from) : []);
    const dAttackSet = new Set(attackTargets(baseD, from));
    const dFutureMap = computeFutureAttackMap(baseD, from);
    const dSwapSet = new Set(ringTargets(baseD, from).filter((b) => canSwapUnits(baseD, from, b)));
    const allLegal: number[] = [...dMoveSet, ...dAttackSet, ...dFutureMap.keys(), ...dSwapSet];
    if (allLegal.length === 0) return;

    dragCleanupRef.current?.();
    const spec = baseD.spec;
    const pstate = baseD.pstate[from];
    const startX = e.clientX;
    const startY = e.clientY;
    const pointerId = e.pointerId;
    const curFlipped = flipped;
    let activated = false;

    const makeSnap = (cxClient: number, cyClient: number): ActiveDrag => {
      const { svgX, svgY, inBoard } = clientToBoardSvg(cxClient, cyClient, spec);
      const snapCell = inBoard ? nearestLegalHex(svgX, svgY, allLegal, spec, curFlipped) : null;
      return {
        kind: "piece",
        from,
        cellByte,
        pstate,
        clientX: cxClient,
        clientY: cyClient,
        svgX,
        svgY,
        inBoard,
        snapCell,
        moveSet: dMoveSet,
        attackSet: dAttackSet,
        futureAttackMap: dFutureMap,
        swapSet: dSwapSet,
      };
    };

    const cleanup = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onCancel);
      dragCleanupRef.current = null;
      dragStore.set(null);
    };

    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      if (!activated) {
        if (Math.hypot(ev.clientX - startX, ev.clientY - startY) <= DRAG_THRESHOLD_PX) return;
        activated = true;
        suppressClickRef.current = true;
        setSpawnUnit(null);
        clearSelection();
      }
      dragStore.set(makeSnap(ev.clientX, ev.clientY));
    };

    const onUp = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      const wasActive = activated;
      const finalDrag = wasActive ? makeSnap(ev.clientX, ev.clientY) : null;
      cleanup();
      if (!wasActive || !finalDrag || finalDrag.kind !== "piece") return;
      window.setTimeout(() => {
        suppressClickRef.current = false;
      }, 60);
      const target = finalDrag.snapCell;
      if (target === null) return;
      if (finalDrag.moveSet.has(target)) {
        void sendMoveSeq([new Uint8Array([0, from, target])]);
      } else if (finalDrag.attackSet.has(target)) {
        void sendMoveSeq([new Uint8Array([1, from, target])]);
      } else if (finalDrag.futureAttackMap.has(target)) {
        const origin = finalDrag.futureAttackMap.get(target)!;
        void sendMoveSeq([new Uint8Array([0, from, origin]), new Uint8Array([1, origin, target])]);
      } else if (finalDrag.swapSet.has(target)) {
        void sendMoveSeq([new Uint8Array([5, from, target])]);
      }
    };

    const onCancel = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      const wasActive = activated;
      cleanup();
      if (wasActive) {
        window.setTimeout(() => {
          suppressClickRef.current = false;
        }, 60);
      }
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onCancel);
    dragCleanupRef.current = cleanup;
  });

  const beginShopDrag = useStableCallback((unit: number, needsBuy: boolean, e: ReactPointerEvent) => {
    if (e.button !== 0 || !canAct || !canPlaceSpawn || !d || !baseD) return;
    if (needsBuy && liveSpendable < unitDefFor(d, d.side, unit).cost) return;
    if (!needsBuy && (d.reinforcements[d.side][slotOf(unit)] ?? 0) <= 0) return;
    const legalSpawn = new Set(spawnCells(d, d.side, unit));
    const extraSpellSpawns = spellGrantSpawnCells.get(unit);
    if (extraSpellSpawns) for (const cell of extraSpellSpawns) legalSpawn.add(cell);
    if (legalSpawn.size === 0) return;

    dragCleanupRef.current?.();
    const spec = d.spec;
    const side = d.side;
    const startX = e.clientX;
    const startY = e.clientY;
    const pointerId = e.pointerId;
    const curFlipped = flipped;
    const isImplicit = implicitPhase;
    let activated = false;

    const makeSnap = (cxClient: number, cyClient: number): ActiveDrag => {
      const { svgX, svgY, inBoard } = clientToBoardSvg(cxClient, cyClient, spec);
      const snapCell = inBoard ? nearestLegalHex(svgX, svgY, legalSpawn, spec, curFlipped) : null;
      return {
        kind: "shop",
        unit,
        side,
        needsBuy,
        clientX: cxClient,
        clientY: cyClient,
        svgX,
        svgY,
        inBoard,
        snapCell,
        spawnSet: legalSpawn,
      };
    };

    const cleanup = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onCancel);
      dragCleanupRef.current = null;
      dragStore.set(null);
    };

    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      if (!activated) {
        if (Math.hypot(ev.clientX - startX, ev.clientY - startY) <= DRAG_THRESHOLD_PX) return;
        activated = true;
        suppressClickRef.current = true;
        clearSelection();
      }
      dragStore.set(makeSnap(ev.clientX, ev.clientY));
    };

    const onUp = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      const wasActive = activated;
      const finalDrag = wasActive ? makeSnap(ev.clientX, ev.clientY) : null;
      cleanup();
      if (!wasActive || !finalDrag || finalDrag.kind !== "shop") return;
      window.setTimeout(() => {
        suppressClickRef.current = false;
      }, 60);
      const target = finalDrag.snapCell;
      if (target === null) return;
      if (isImplicit) {
        setRedoStack([]);
        if (needsBuy) {
          setStagedSpawns((prev) => [...prev, { kind: "buy", unit }, { kind: "spawn", unit, cell: target }]);
          setUndoKinds((prev) => [...prev, "staged", "staged"]);
        } else {
          setStagedSpawns((prev) => [...prev, { kind: "spawn", unit, cell: target }]);
          setUndoKinds((prev) => [...prev, "staged"]);
        }
        clearSelection();
      } else {
        if (needsBuy) {
          void sendMoveSeq([new Uint8Array([2, unit]), new Uint8Array([3, unit, target])]);
        } else {
          void sendMoveSeq([new Uint8Array([3, unit, target])]);
        }
      }
    };

    const onCancel = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      const wasActive = activated;
      cleanup();
      if (wasActive) {
        window.setTimeout(() => {
          suppressClickRef.current = false;
        }, 60);
      }
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onCancel);
    dragCleanupRef.current = cleanup;
  });

  /** Right-click a specific acted friendly unit (or staged spawn) to undo its
   *  most recent action this turn without undoing other units' moves. Runs
   *  synchronously in <1ms using local rules replay (zero blocking RPCs; the
   *  server handle syncs lazily in 1 `newGame({ initialState })` RPC on the
   *  next server action) and reads live refs so rapid consecutive right-clicks
   *  never race or drop. Returns true when an undo was handled (suppressing
   *  inspector pin). */
  const resolveExileUndoCell = (moves: readonly Uint8Array[], cells: Uint8Array, cell: number): number | null => {
    for (let k = moves.length - 1; k >= 0; k--) {
      const m = moves[k];
      if (m.length >= 2 && m[0] === MOVE_EXILE_TAG && m[1] === cell) return cell;
    }
    // Also support right-clicking the pre-turn origin hex where a ghost
    // `✕ exiled` diff marker is drawn after a move-then-exile (`a → m`, `✕m`).
    let pos = cell;
    for (const m of moves) {
      if (m.length === 0) continue;
      const tag = m[0];
      if (tag === 0 && m.length >= 3 && m[1] === pos) {
        pos = m[2];
      } else if (tag === 5 && m.length >= 3) {
        const len = m.length - 1;
        for (let j = 0; j < len; j++) {
          if (m[1 + j] === pos) {
            pos = m[1 + ((j + 1) % len)];
            break;
          }
        }
      } else if (tag === MOVE_EXILE_TAG && m.length >= 2 && m[1] === pos) {
        return cells[pos] === 0 ? pos : null;
      }
    }
    return null;
  };

  /** Detect if the player already picked from the Pick Zone earlier this turn,
   *  enabling partial spell-choice undo and direct switching to another offered spell. */
  const pickedOfferThisTurn = useMemo<PickedOfferInfo | null>(() => {
    if (compose || walk || !hist || !baseD?.spellsEnabled) return null;
    if (hist.current !== H.tipOf(hist, hist.current)) return null;
    const hasActiveOffer =
      (spellStateJson?.offer_pending && (spellStateJson.spell_offer?.length ?? 0) > 0) ||
      (baseD.spells?.offered != null && baseD.spells.offered.length > 0);
    if (hasActiveOffer) return null;
    const startId = H.turnStart(hist, hist.current, turnInfo);
    if (startId === hist.current) return null;
    const path = H.path(hist, hist.current);
    const startIdx = path.findIndex((n) => n.id === startId);
    if (startIdx < 0 || startIdx >= path.length - 1) return null;
    for (let k = path.length - 1; k > startIdx; k--) {
      const n = path[k];
      if (!n.isGenStep && n.move && n.move.length >= 2 && n.move[0] === 12 && n.parent !== null) {
        const parentBoard = safeDecode(H.node(hist, n.parent)?.state);
        const offered = parentBoard?.spells?.offered;
        if (offered && offered.length > 0) {
          return {
            offer: offered.map((id) => ({ id, name: spellMetaById(id)?.name ?? `spell_${id}` })),
            pickedIdx: n.move[1],
          };
        }
        break;
      }
    }
    return null;
  }, [compose, walk, hist, baseD, spellStateJson]);

  /** Partial spell-choice undo (`newIdx = null`) or direct switch (`newIdx >= 0`) from this turn's Pick Zone.
   *  Rewinds only the `PickSpell` decision and replays subsequent independent board/generaling steps. */
  const undoOrSwitchOfferPick = useStableCallback(async (newIdx: number | null, directCast = false) => {
    if (busyRef.current || composeRef.current || pendingAuctionRef.current) return;
    const h0 = histRef.current;
    if (!h0 || walk || thinking) return;
    if (h0.current !== H.tipOf(h0, h0.current)) return;
    const startId = H.turnStart(h0, h0.current, turnInfo);
    if (startId === h0.current) return;
    const path = H.path(h0, h0.current);
    const startIdx = path.findIndex((n) => n.id === startId);
    if (startIdx < 0 || startIdx >= path.length - 1) return;
    let pickPathIdx = -1;
    for (let k = path.length - 1; k > startIdx; k--) {
      const n = path[k];
      if (!n.isGenStep && n.move && n.move.length >= 2 && n.move[0] === 12 && n.parent !== null) {
        pickPathIdx = k;
        break;
      }
    }
    if (pickPathIdx < 0) return;
    const pickNode = path[pickPathIdx];
    const parentBoard = safeDecode(H.node(h0, pickNode.parent!)?.state);
    const offeredIds = parentBoard?.spells?.offered ?? [];
    const oldPickedSpellId = offeredIds[pickNode.move![1]];
    const newPickedSpellId = newIdx != null ? offeredIds[newIdx] : undefined;
    const rawSuffix = path
      .slice(pickPathIdx + 1)
      .filter((n): n is H.HNode & { move: Uint8Array } => n.move !== null)
      .filter((n) => {
        // Drop any cast/discard of the old picked spell if we're unpicking or switching away from it.
        if (n.isGenStep || oldPickedSpellId == null || oldPickedSpellId === newPickedSpellId) return true;
        const tag = n.move[0];
        if ((tag === 9 || tag === 10 || tag === 11 || tag === 14) && n.move.length >= 2 && n.move[1] === oldPickedSpellId) {
          return false;
        }
        return true;
      });
    const droppedCount = path.length - pickPathIdx;
    const curHist = H.drop(h0, pickNode.id);
    if (handleAt.current !== null && !curHist.nodes.has(handleAt.current)) handleAt.current = null;
    commitHist(curHist);
    invalidateView();
    dropAnalysis();
    setDoomRebateRequired(H.node(curHist, curHist.current)?.matchJson?.debt_now ?? 0);
    setUndoKinds((prev) => {
      const next = [...prev];
      let left = droppedCount;
      for (let k = next.length - 1; k >= 0 && left > 0; k--) {
        if (next[k] === "engine") {
          next.splice(k, 1);
          left--;
        }
      }
      return next;
    });
    setRedoStack([]);
    clearSelection();
    setError(null);

    const replaySteps: Array<{ isGenStep: boolean; move: Uint8Array }> = [];
    if (newIdx != null) {
      replaySteps.push({ isGenStep: false, move: encodePickSpellMove(newIdx) });
    }
    for (const s of rawSuffix) {
      replaySteps.push({ isGenStep: !!s.isGenStep, move: s.move });
    }
    for (const step of replaySteps) {
      try {
        if (step.isGenStep) {
          const decoded = new TextDecoder().decode(step.move);
          const moveKey = decoded.startsWith("gen:") ? decoded.slice(4) : decoded;
          if (moveKey) await applyGenMove(moveKey);
        } else {
          await sendMoveSeq([step.move], { keepRedo: false, recordUndo: true });
        }
      } catch {
        // Ignore downstream dependent steps that are no longer legal after switching spell pick.
      }
    }
    if (directCast && newPickedSpellId != null) {
      const meta = spellMetaById(newPickedSpellId);
      const spellName = meta?.name ?? `spell_${newPickedSpellId}`;
      const latestHex = (() => {
        const hNow = histRef.current;
        const stNow = hNow ? H.node(hNow, hNow.current)?.state : null;
        return stNow ? bytesToHex(stNow.payload) : null;
      })();
      if (latestHex) {
        try {
          const legR = await fetch(`/latapi/legal?state=${encodeURIComponent(latestHex)}`, { cache: "no-store" });
          if (legR.ok) {
            const legJson = (await legR.json()) as LegalMovesResponse;
            const castMvs = (legJson.moves ?? []).filter(
              (m) =>
                (m.type === "cast_spell" || m.type === "cast_spell2" || m.type === "cast_spell3") &&
                (m.spell_id === newPickedSpellId || m.spell === spellName),
            );
            if (castMvs.length === 1 && castMvs[0].type === "cast_spell" && castMvs[0].target == null && castMvs[0].target_xy == null) {
              executeSpellMove(castMvs[0]);
            } else if (castMvs.length > 0) {
              setSpellLegalMoves(legJson.moves ?? []);
              setSpellSelection({ kind: "spell", spellId: newPickedSpellId, spellName, target1: null, target2: null });
            }
          }
        } catch {
          // Switching still succeeded even if direct-cast preview fetch failed.
        }
      }
    }
  });

  const replayInterleavedGenSuffix = useStableCallback(
    async (steps: ReadonlyArray<{ isGenStep: boolean; move: Uint8Array }>) => {
      for (const step of steps) {
        if (step.isGenStep) {
          const decoded = new TextDecoder().decode(step.move);
          const moveKey = decoded.startsWith("gen:") ? decoded.slice(4) : decoded;
          if (moveKey) await applyGenMove(moveKey);
        } else {
          await sendMoveSeq([step.move], { keepRedo: false, recordUndo: true });
        }
      }
    },
  );

  const undoUnitAt = useStableCallback((i: number): boolean => {
    if (busyRef.current || pendingAuctionRef.current) return false;
    const c0 = composeRef.current;
    const h0 = histRef.current;
    let liveState: GameState | null = null;
    let liveMatchJson: MatchJson | null = null;
    if (c0) {
      if (c0.state.outcome !== Outcome.IN_PROGRESS) return false;
      liveState = c0.state;
    } else {
      if (!h0 || walk || thinking) return false;
      if (h0.current !== H.tipOf(h0, h0.current)) return false;
      const curN = H.node(h0, h0.current);
      const st = curN?.state ?? null;
      liveMatchJson = curN?.matchJson ?? null;
      const curSeat = liveMatchJson
        ? seatsRef.current[liveMatchJson.side === 1 ? 1 : 0]
        : st
          ? seatOf(st)
          : "human";
      if (!st || st.outcome !== Outcome.IN_PROGRESS || curSeat !== "human") return false;
      if (isBoardBlockedByGen(liveMatchJson)) return false;
      liveState = st;
    }
    const liveBaseD = safeDecode(liveState);
    if (!liveBaseD || liveBaseD.winner !== 0) return false;
    const liveImplicit = liveBaseD.phase === PHASE_ATTACK;

    // 1. Staged spawn on this hex: unstage cleanly back into reinforcements.
    if (
      liveImplicit &&
      stagedSpawnsRef.current.length > 0 &&
      applyStagedSpawns(liveBaseD, stagedSpawnsRef.current, genExtraCreditOf(liveMatchJson, liveBaseD)).stagedCells.has(i)
    ) {
      setRedoStack([]);
      setStagedSpawns((prev) => {
        const idx = prev.findIndex((op) => op.kind === "spawn" && op.cell === i);
        return idx < 0 ? prev : [...prev.slice(0, idx), ...prev.slice(idx + 1)];
      });
      setUndoKinds((prev) => {
        const next = [...prev];
        for (let k = next.length - 1; k >= 0; k--) {
          if (next[k] === "staged") {
            next.splice(k, 1);
            break;
          }
        }
        return next;
      });
      clearSelection();
      return true;
    }

    // 2. Acted (or spawned) friendly unit on liveBaseD, or an empty hex with an
    //    exile (`[7, i]`) in the current turn: rewind locally without its latest action.
    const c = liveBaseD.cells[i];
    if (c !== 0) {
      if (pieceSide(c) !== liveBaseD.side) return false;
      const p = liveBaseD.pstate[i];
      if (!hasMoved(p) && !hasAttacked(p) && !isExhausted(p)) return false;
    }
    const resolveUndoTarget = (moves: readonly Uint8Array[]): number | null => {
      if (c !== 0) return i;
      return resolveExileUndoCell(moves, liveBaseD.cells, i);
    };

    if (c0) {
      const target = resolveUndoTarget(c0.moves);
      if (target === null) return false;
      const res = removeUnitActionFromTurn(c0.moves, target);
      if (!res) return false;
      const hasSpellOrExt = !!liveBaseD.spellsEnabled || c0.moves.some((m) => (m[0] ?? 0) >= 8);
      if (hasSpellOrExt && res.keep.length > 0) return false;
      const startBoard = safeDecode(c0.start);
      if (!startBoard) return false;
      const replayed = res.keep.length === 0 ? { board: startBoard, steps: [] } : replayMovesLocal(startBoard, res.keep);
      const nextState = replayed.steps.length === 0 ? c0.start : gameStateFromDecoded(replayed.board);
      setRedoStack([]);
      clearSelection();
      setError(null);
      setCompose((cur) =>
        cur && cur.id === c0.id
          ? { ...cur, handle: null, state: nextState, moves: replayed.steps.map((s) => s.move) }
          : cur,
      );
      return true;
    }

    if (!h0) return false;
    const nodeNow = H.node(h0, h0.current);
    if (isBoardBlockedByGen(nodeNow?.matchJson)) return false;
    const startId = H.turnStart(h0, h0.current, turnInfo);
    if (startId === h0.current) return false;
    const path = H.path(h0, h0.current);
    const startIdx = path.findIndex((n) => n.id === startId);
    if (startIdx < 0 || startIdx >= path.length - 1) return false;
    const turnEntries = path
      .slice(startIdx + 1)
      .filter((n): n is H.HNode & { move: Uint8Array } => n.move !== null && !n.isGenStep);
    if (turnEntries.length === 0) return false;
    const turnMoves = turnEntries.map((n) => n.move);
    const target = resolveUndoTarget(turnMoves);
    if (target === null) return false;
    const res = removeUnitActionFromTurn(turnMoves, target);
    if (!res) return false;

    // Keep the unchanged prefix of this turn intact in `hist` (including any
    // Generaling steps before the undone board move); drop from the removed
    // action onward and replay only the suffix locally in <0.1ms (or via
    // engine RPC / `/gen_board_apply` + `/gen_move` when spells, generaling,
    // or tag>=8 moves are active).
    const dropNode = turnEntries[res.removedIndex];
    const dropId = dropNode.id;
    const dropPathIdx = path.findIndex((n) => n.id === dropId);
    if (dropPathIdx < 0) return false;
    const prefixEndId = dropNode.parent ?? startId;
    const prefixBoard = safeDecode(H.node(h0, prefixEndId)?.state);
    if (!prefixBoard) return false;
    const rawSuffixNodes = path
      .slice(dropPathIdx + 1)
      .filter((n): n is H.HNode & { move: Uint8Array } => n.move !== null);
    const suffixHasGenSteps = rawSuffixNodes.some((n) => !!n.isGenStep);
    const suffixMoves = rawSuffixNodes.filter((n) => !n.isGenStep).map((n) => n.move);
    const isGenMatchNow = Boolean(nodeNow?.matchState);
    const hasSpellOrExt = isGenMatchNow || !!liveBaseD.spellsEnabled || turnMoves.some((m) => (m[0] ?? 0) >= 8);

    let curHist = H.drop(h0, dropId);
    let parentId = prefixEndId;
    let keptSuffix = 0;
    const replayViaRpc = rawSuffixNodes.length > 0 && (hasSpellOrExt || suffixHasGenSteps);
    if (suffixMoves.length > 0 && !replayViaRpc) {
      const replayed = replayMovesLocal(prefixBoard, suffixMoves);
      for (const step of replayed.steps) {
        curHist = H.pushAt(curHist, parentId, step.move, gameStateFromDecoded(step.board));
        parentId = curHist.current;
      }
      keptSuffix = replayed.steps.length;
    }
    const removedEngineCount = rawSuffixNodes.length + 1 - keptSuffix;

    if (handleAt.current !== null && !curHist.nodes.has(handleAt.current)) handleAt.current = null;
    commitHist(curHist);
    invalidateView();
    dropAnalysis();
    setDoomRebateRequired(H.node(curHist, curHist.current)?.matchJson?.debt_now ?? 0);
    if (removedEngineCount > 0) {
      setUndoKinds((prev) => {
        const next = [...prev];
        let left = removedEngineCount;
        for (let k = next.length - 1; k >= 0 && left > 0; k--) {
          if (next[k] === "engine") {
            next.splice(k, 1);
            left--;
          }
        }
        return next;
      });
    }
    setRedoStack([]);
    clearSelection();
    setError(null);
    if (replayViaRpc) {
      if (suffixHasGenSteps) {
        void replayInterleavedGenSuffix(rawSuffixNodes.map((n) => ({ isGenStep: !!n.isGenStep, move: n.move })));
      } else {
        void sendMoveSeq(suffixMoves, { keepRedo: false, recordUndo: true });
      }
    }
    return true;
  });
  /** Stop the engine seat's search in flight and forget it was started, so
   *  the seat searches afresh once it may play again. */
  const stopEngine = useCallback(() => {
    engineAbort.current?.abort();
    engineTurnRef.current = null;
  }, []);
  const togglePause = useCallback(() => {
    setPaused((v) => {
      if (!v) stopEngine();
      return !v;
    });
  }, [stopEngine]);
  /** Analysis suspends the engine seat; a search already running would land
   *  its move under the analysis and throw it away, so it is stopped too. */
  const enterAnalysis = useCallback(() => {
    stopEngine();
    setAnalysisOn(true);
  }, [stopEngine]);

  // ── diff & turn breakdown ─────────────────────────────────────────────────
  //
  // What the board is compared against: the turn being composed against its
  // start; a walked variation against the analysis root (the breakdown is of
  // its last turn, against the position that turn was played from); the
  // record against the start of the turn that led here.
  const diffCtx = useMemo(() => {
    if (!showDiff || !d) return null;
    const notEnd = (m: Uint8Array | null) => !(m && m[0] === 4);
    const stagedLabels = implicitPhase
      ? stagedPreview.applied.map((op) => H.moveLabel(opToBytes(op), undefined, d.n))
      : [];
    if (compose) {
      const prev = safeDecode(compose.start);
      const labels = [...compose.moves.filter(notEnd).map((m) => H.moveLabel(m, undefined, d.n)), ...stagedLabels];
      return { prev, board: prev, labels, exact: true, done: false, title: "Turn being added" };
    }
    if (walk && analysis) {
      const k = walk.line.length;
      const parent = k === 1 ? analysis.state : walkCache.current.get(lineKey(walk.line.slice(0, -1)));
      return {
        prev: safeDecode(analysis.state),
        board: safeDecode(parent),
        labels: walk.labels.slice(-1),
        exact: k === 1,
        done: false,
        title: k === 1 ? "Candidate turn" : `Variation, turn ${k} (diff from the analysis root)`,
      };
    }
    if (!hist) return null;
    // When staged spawns exist at a turn boundary, diff against the current turn start (baseD).
    if (stagedLabels.length > 0 && H.isBoundary(hist, hist.current, turnInfo)) {
      return { prev: baseD, board: baseD, labels: stagedLabels, exact: true, done: false, title: "This turn so far" };
    }
    const from = H.prevId(hist, hist.current, turnInfo);
    const fromNode = from === null ? undefined : H.node(hist, from);
    if (!fromNode) return null;
    const path = H.path(hist, hist.current);
    const steps = path.slice(path.findIndex((n) => n.id === fromNode.id) + 1);
    const labels = [
      ...steps.filter((n) => n.kind === "turn" || notEnd(n.move)).map((n) => H.moveLabel(n.move, n, d.n)),
      ...stagedLabels,
    ];
    const prev = safeDecode(fromNode.state);
    const done = H.isBoundary(hist, hist.current, turnInfo) && stagedLabels.length === 0;
    return { prev, board: prev, labels, exact: true, done, title: done ? "Last turn" : "This turn so far" };
    // walkCache is a ref read alongside `walk`, which changes with it.
  }, [showDiff, d, baseD, compose, walk, analysis, hist, implicitPhase, stagedPreview.applied]);
  const diff: PositionDiff | null = useMemo(() => {
    if (!diffCtx?.prev || !d) return null;
    if (d.winner === 0 && (diffCtx.prev.scores[0] !== d.scores[0] || diffCtx.prev.scores[1] !== d.scores[1])) {
      return null;
    }
    return diffPositions(diffCtx.prev, d, diffCtx.exact && diffCtx.labels.length ? marksOf(diffCtx.labels, d.n) : undefined);
  }, [diffCtx, d]);

  const undoableExileCells: ReadonlySet<number> = useMemo(() => {
    const out = new Set<number>();
    if (!canAct || !baseD || baseD.winner !== 0 || walk || !diff || diff.exiled.size === 0 || diffCtx?.done) {
      return out;
    }
    let turnMoves: readonly Uint8Array[] = [];
    if (compose) {
      turnMoves = compose.moves;
    } else if (hist && hist.current === H.tipOf(hist, hist.current)) {
      const startId = H.turnStart(hist, hist.current, turnInfo);
      if (startId !== hist.current) {
        const path = H.path(hist, hist.current);
        const startIdx = path.findIndex((n) => n.id === startId);
        if (startIdx >= 0 && startIdx < path.length - 1) {
          turnMoves = path
            .slice(startIdx + 1)
            .filter((n): n is H.HNode & { move: Uint8Array } => n.move !== null && !n.isGenStep)
            .map((n) => n.move);
        }
      }
    }
    if (turnMoves.length === 0) return out;
    for (const cell of diff.exiled.keys()) {
      if (baseD.cells[cell] === 0 && resolveExileUndoCell(turnMoves, baseD.cells, cell) !== null) {
        out.add(cell);
      }
    }
    return out;
  }, [canAct, baseD, walk, diff, diffCtx?.done, compose, hist]);

  /** Active in-progress turn (committed attack-phase moves + staged buys/spawns)
   *  docked at the bottom of the Record so it is always fully visible. */
  const liveTurn: LiveTurnDraft | null = useMemo(() => {
    if (!d) return null;
    const notEnd = (m: Uint8Array | null) => !(m && m[0] === 4);
    const stagedLabels = implicitPhase
      ? stagedPreview.applied.map((op) => H.moveLabel(opToBytes(op), undefined, d.n))
      : [];
    if (compose) {
      const parts = [...compose.moves.filter(notEnd).map((m) => H.moveLabel(m, undefined, d.n)), ...stagedLabels];
      return parts.length ? { turn: d.turn, side: d.side, parts, active: true } : null;
    }
    if (!hist) return null;
    if (!H.isBoundary(hist, hist.current, turnInfo)) {
      const from = H.prevId(hist, hist.current, turnInfo);
      const fromNode = from === null ? undefined : H.node(hist, from);
      const path = H.path(hist, hist.current);
      const startIdx = fromNode ? path.findIndex((n) => n.id === fromNode.id) + 1 : 1;
      const steps = path.slice(startIdx);
      const parts = [
        ...steps
          .filter((n) => {
            if (n.kind === "turn") return true;
            if (n.isGenStep) {
              const lbl = (n.label ?? "").trim().toLowerCase();
              return lbl !== "⚙end gen" && lbl !== "⚙end generaling" && lbl !== "end_generaling";
            }
            return notEnd(n.move);
          })
          .map((n) => H.moveLabel(n.move, n, d.n)),
        ...stagedLabels,
      ];
      return parts.length
        ? { turn: d.turn, side: d.side, parts, histNodeId: hist.current, active: true }
        : null;
    }
    if (stagedLabels.length > 0) {
      return { turn: d.turn, side: d.side, parts: stagedLabels, active: true };
    }
    return null;
  }, [d, compose, hist, implicitPhase, stagedPreview.applied]);

  /** The aux head's hex-control channel as an overlay. The head's channels are
   *  [mover, opponent], not [yellow, blue], so which channel a colour wants
   *  depends on whose turn it is in the position being shown. */
  const control = useMemo(() => {
    if (overlay === "none" || !aux || !d) return null;
    const side = overlay === "hex0" ? 0 : 1;
    return { values: side === d.side ? aux.hexControlMover : aux.hexControlOpponent, rgb: side === 0 ? "234,179,8" : "59,130,246" };
  }, [overlay, aux, d]);

  // ── keyboard ──────────────────────────────────────────────────────────────

  const engineSeated = firstSeat !== "human" || secondSeat !== "human";
  useShortcuts([
    { key: "ArrowLeft", description: "Back one turn", group: "Live Play", when: !!hist, handler: goPrev },
    { key: "ArrowRight", description: "Forward one turn", group: "Live Play", when: !!hist, handler: goNext },
    { key: "Home", description: "Start of the game", group: "Live Play", when: !!hist, handler: goStart },
    { key: "End", description: "End of this line", group: "Live Play", when: !!hist, handler: goEnd },
    {
      key: "z",
      ctrlOrMeta: true,
      description: compose ? "Undo the last action of the turn being added" : "Undo the last action of this turn",
      group: "Live Play",
      when: compose ? compose.moves.length > 0 && !busy : canUndo,
      handler: () => (compose ? void composeUndo() : undo()),
    },
    {
      key: "z",
      ctrlOrMeta: true,
      shift: true,
      description: "Redo the last undone action of this turn",
      group: "Live Play",
      when: canRedo,
      handler: redo,
    },
    {
      key: "y",
      ctrlOrMeta: true,
      description: "Redo the last undone action of this turn",
      group: "Live Play",
      when: canRedo,
      handler: redo,
    },
    { key: "d", description: "Toggle the turn diff overlay", group: "Live Play", handler: () => setShowDiff((v) => !v) },
    { key: "g", description: "Toggle coordinates", group: "Live Play", handler: () => setShowCoords((v) => !v) },
    { key: "t", description: "Toggle enemy threats", group: "Live Play", handler: () => setShowThreats((v) => !v) },
    { key: "s", description: "Toggle spawn zones", group: "Live Play", handler: () => setShowSpawns((v) => !v) },
    { key: "i", description: "Toggle on-unit stats overlay", group: "Live Play", handler: () => setShowStats((v) => !v) },
    {
      key: "x",
      description: "Exile the selected friendly minion ($0 rebate)",
      group: "Live Play",
      when: canExileSelected,
      handler: exileSelected,
    },
    {
      key: "Escape",
      description: spellSelection
        ? "Cancel spell targeting"
        : cycleChain.length >= 2
          ? "Clear selection and cycle chain"
          : "Clear the selection",
      group: "Live Play",
      when:
        spellSelection !== null ||
        selected !== null ||
        cycleChain.length > 0 ||
        spawnUnit !== null ||
        (!!compose && compose.moves.length === 0),
      handler: () => {
        if (spellSelection !== null || selected !== null || cycleChain.length > 0 || spawnUnit !== null) {
          clearSelection();
          setSpawnUnit(null);
        } else setCompose(null);
      },
    },
    {
      key: "Space",
      description: paused ? "Resume the engine seats" : "Pause the engine seats",
      group: "Live Play",
      when: engineSeated,
      handler: togglePause,
    },
  ]);

  // ── stable props for memoized children ────────────────────────────────────

  const onToggleTree = useCallback(
    (k: string) =>
      setExpanded((prev) => {
        const next = new Set(prev);
        if (next.has(k)) next.delete(k);
        else next.add(k);
        return next;
      }),
    [],
  );
  const onPlayTree = useCallback((line: Uint8Array[], labels: string[]) => void showLine(line, labels), [showLine]);
  const onCommitTree = useCallback((turn: Uint8Array, label?: string) => void commitTurn(turn, label), [commitTurn]);
  const setTcOnStable = useCallback((v: boolean) => void toggleTc(v), [toggleTc]);
  const seatsTuple = useMemo<[Seat, Seat]>(() => [firstSeat, secondSeat], [firstSeat, secondSeat]);

  const startBidEndpointGame = useCallback(
    async (baseBoard: DecodedBoard, bidMode: "even" | "eve_auction") => {
      abortBid();
      stopEngine();
      setPendingAuction(null);
      const seq = ++gameSeq.current;
      const ac = new AbortController();
      bidAbortRef.current = ac;
      setBiddingBusy(true);
      setError(null);
      const baseHex = bytesToHex(encodeBoard(withStartingBid(baseBoard, 0)));
      try {
        const resp = await fetch(
          `/latapi/bid?state=${encodeURIComponent(baseHex)}&mode=${encodeURIComponent(bidMode)}`,
          { cache: "no-store", signal: ac.signal },
        );
        const data = (await resp.json().catch(() => null)) as (LatBidResponse & { error?: string }) | null;
        if (unmounted.current || ac.signal.aborted || seq !== gameSeq.current) return;
        if (!resp.ok || !data) {
          throw new Error(data?.error || `Bid request failed (HTTP ${resp.status})`);
        }
        if (!isValidStateHex(data.state)) {
          throw new Error("Bid server returned an invalid state");
        }
        if (bidAbortRef.current === ac) bidAbortRef.current = null;
        setBiddingBusy(false);
        if (tcRef.current.on) resetClock();
        void newGame(data.state, { openingGold: openingGoldFromBidResponse(data) });
      } catch (e) {
        if (bidAbortRef.current === ac) bidAbortRef.current = null;
        if (unmounted.current || ac.signal.aborted || seq !== gameSeq.current) return;
        setBiddingBusy(false);
        setError(`Could not compute opening bid: ${errText(e)}`);
      }
    },
    [abortBid, newGame, resetClock, setPendingAuction, stopEngine],
  );

  const startMapWithGold = useCallback(
    (baseBoard: DecodedBoard) => {
      const modeNow = effectiveGoldMode(goldMode, {
        bidAvail,
        humanCount: (seatsRef.current[0] === "human" ? 1 : 0) + (seatsRef.current[1] === "human" ? 1 : 0),
        netCount: (seatsRef.current[0] === "net" ? 1 : 0) + (seatsRef.current[1] === "net" ? 1 : 0),
      });
      if (modeNow === "fixed") {
        if (tcRef.current.on) resetClock();
        const bid = Math.round(clampBid(fixedBidRef.current, bidConfig.bidMin, bidConfig.bidMax));
        const board = withStartingBid(baseBoard, bid);
        void newGame(bytesToHex(encodeBoard(board)), { openingGold: { mode: "fixed", bid } });
        return;
      }
      if (modeNow === "even") {
        void startBidEndpointGame(baseBoard, "even");
        return;
      }
      const hCount = (seatsRef.current[0] === "human" ? 1 : 0) + (seatsRef.current[1] === "human" ? 1 : 0);
      const nCount = (seatsRef.current[0] === "net" ? 1 : 0) + (seatsRef.current[1] === "net" ? 1 : 0);
      if (nCount === 2) {
        void startBidEndpointGame(baseBoard, "eve_auction");
        return;
      }
      if (hCount === 1 && nCount === 1) {
        // HvNet sealed-bid UX: show the generated Turn-0 map ($0/$0) immediately
        // while keeping engine auto-play, human board input, and match clock paused.
        abortBid();
        stopEngine();
        setBiddingBusy(false);
        const existing = pendingAuctionRef.current;
        const snapshot: AuctionSnapshot | null = existing
          ? existing.snapshot
          : {
              hist: histRef.current,
              handle: handleRef.current,
              handleAt: handleAt.current,
              firstSeat: seatsRef.current[0],
              secondSeat: seatsRef.current[1],
              openingGold: openingGoldRef.current,
            };
        ++gameSeq.current;
        invalidateView();
        setError(null);
        setEvalState(null);
        clearSelection();
        setSpawnUnit(null);
        setStagedSpawns([]);
        setUndoKinds([]);
        setRedoStack([]);
        setCompose(null);
        setNote(null);
        dropAnalysis();
        const previewBoard = withStartingBid(baseBoard, 0);
        const baseHex = bytesToHex(encodeBoard(previewBoard));
        const previewState = gameStateFromDecoded(previewBoard);
        setPendingAuction({ baseHex, snapshot, submitting: false });
        setHandle(null);
        handleAt.current = null;
        setOpeningGold(null);
        setHumanBidInput(String(clampBid(humanBid, bidConfig.bidMin, bidConfig.bidMax)));
        commitHist(H.newHistory(previewState));
        return;
      }
      // Defensive fallback to Fixed.
      if (tcRef.current.on) resetClock();
      const bid = Math.round(clampBid(fixedBidRef.current, bidConfig.bidMin, bidConfig.bidMax));
      void newGame(bytesToHex(encodeBoard(withStartingBid(baseBoard, bid))), {
        openingGold: { mode: "fixed", bid },
      });
    },
    [
      abortBid,
      bidAvail,
      bidConfig.bidMax,
      bidConfig.bidMin,
      commitHist,
      dropAnalysis,
      goldMode,
      humanBid,
      invalidateView,
      clearSelection,
      newGame,
      resetClock,
      setCompose,
      setHandle,
      setOpeningGold,
      setPendingAuction,
      setStagedSpawns,
      setUndoKinds,
      startBidEndpointGame,
      stopEngine,
    ],
  );

  const cancelPendingAuction = useCallback(() => {
    abortBid();
    const pa = pendingAuctionRef.current;
    if (!pa) return;
    ++gameSeq.current;
    setBiddingBusy(false);
    setPendingAuction(null);
    setError(null);
    if (pa.snapshot && pa.snapshot.hist) {
      const snap = pa.snapshot;
      seatsRef.current = [snap.firstSeat, snap.secondSeat];
      setFirstSeat(snap.firstSeat);
      setSecondSeat(snap.secondSeat);
      setHandle(snap.handle);
      handleAt.current = snap.handleAt;
      setOpeningGold(snap.openingGold);
      commitHist(snap.hist);
      invalidateView();
      dropAnalysis();
      return;
    }
    const previewD = tryDecodeBoard(pa.baseHex);
    if (previewD) {
      const bid = Math.round(clampBid(fixedBidRef.current, bidConfig.bidMin, bidConfig.bidMax));
      void newGame(bytesToHex(encodeBoard(withStartingBid(previewD, bid))), {
        openingGold: { mode: "fixed", bid },
      });
    }
  }, [
    abortBid,
    bidConfig.bidMax,
    bidConfig.bidMin,
    commitHist,
    dropAnalysis,
    invalidateView,
    newGame,
    setHandle,
    setOpeningGold,
    setPendingAuction,
  ]);

  const submitAuctionBid = useCallback(async () => {
    const pa = pendingAuctionRef.current;
    if (!pa || pa.submitting) return;
    const parsed = Number(humanBidInput.trim());
    if (!Number.isFinite(parsed) || parsed < bidConfig.bidMin || parsed > bidConfig.bidMax) {
      setError(`Bid must be between ${bidConfig.bidMin} and ${bidConfig.bidMax}.`);
      return;
    }
    persistHumanBid(parsed, bidConfig.bidMin, bidConfig.bidMax);
    abortBid();
    const seq = ++gameSeq.current;
    const ac = new AbortController();
    bidAbortRef.current = ac;
    setPendingAuction((prev) => (prev ? { ...prev, submitting: true } : prev));
    setError(null);
    try {
      // Generaling auction settlement via POST /latapi/gen_bid.
      if (pa.matchState) {
        const data = await postLatApi<GenBidResponse>(
          "/gen_bid",
          {
            match_state: pa.matchState,
            mode: "auction",
            human_bid: parsed,
          },
          ac.signal,
        );
        if (unmounted.current || ac.signal.aborted || seq !== gameSeq.current) return;
        if (!isValidStateHex(data.state) || !data.match_state || !data.match_json || !data.auction || data.auction.mode !== "auction") {
          throw new Error("Bid server returned an invalid Generaling auction result");
        }
        if (bidAbortRef.current === ac) bidAbortRef.current = null;
        const humanSide: 0 | 1 = data.auction.human_side === "yellow" ? 0 : 1;
        const nextFirst: Seat = humanSide === 0 ? "human" : "net";
        const nextSecond: Seat = humanSide === 0 ? "net" : "human";
        const info = openingGoldFromBidResponse(data);
        const rootSt = gameStateFromHex(data.state);
        if (!rootSt) throw new Error("Bid server returned an unreadable board state");
        setPendingAuction(null);
        seatsRef.current = [nextFirst, nextSecond];
        setFirstSeat(nextFirst);
        setSecondSeat(nextSecond);
        if (tcRef.current.on) resetClock();
        setHandle(null);
        handleAt.current = null;
        setOpeningGold(info);
        setDoomRebateRequired(0);
        setLastRevealToast(null);
        setLastGenPlanMeta({ searchId: null, stage1Steps: null });
        commitHist(
          H.newHistory(rootSt, {
            matchState: data.match_state,
            matchJson: data.match_json,
            boardMvs: [],
            genLabels: [],
          }),
        );
        invalidateView();
        dropAnalysis();
        return;
      }

      const resp = await fetch(
        `/latapi/bid?state=${encodeURIComponent(pa.baseHex)}&mode=auction&human_bid=${encodeURIComponent(String(parsed))}`,
        { cache: "no-store", signal: ac.signal },
      );
      const data = (await resp.json().catch(() => null)) as (LatBidResponse & { error?: string }) | null;
      if (unmounted.current || ac.signal.aborted || seq !== gameSeq.current) return;
      if (!resp.ok || !data) {
        throw new Error(data?.error || `Auction bid failed (HTTP ${resp.status})`);
      }
      if (!isValidStateHex(data.state) || !data.auction || data.auction.mode !== "auction") {
        throw new Error("Bid server returned an invalid auction result");
      }
      if (bidAbortRef.current === ac) bidAbortRef.current = null;
      const humanSide: 0 | 1 = data.auction.human_side === "yellow" ? 0 : 1;
      const nextFirst: Seat = humanSide === 0 ? "human" : "net";
      const nextSecond: Seat = humanSide === 0 ? "net" : "human";
      const info = openingGoldFromBidResponse(data);
      setPendingAuction(null);
      seatsRef.current = [nextFirst, nextSecond];
      setFirstSeat(nextFirst);
      setSecondSeat(nextSecond);
      if (tcRef.current.on) resetClock();
      void newGame(data.state, { openingGold: info });
    } catch (e) {
      if (bidAbortRef.current === ac) bidAbortRef.current = null;
      if (unmounted.current || ac.signal.aborted || seq !== gameSeq.current) return;
      setPendingAuction((prev) => (prev ? { ...prev, submitting: false } : prev));
      setError(`Could not settle auction bid: ${errText(e)}`);
    }
  }, [
    abortBid,
    bidConfig.bidMax,
    bidConfig.bidMin,
    commitHist,
    dropAnalysis,
    humanBidInput,
    invalidateView,
    newGame,
    persistHumanBid,
    resetClock,
    setHandle,
    setOpeningGold,
    setPendingAuction,
  ]);

  const changeSeat = (which: 0 | 1, v: Seat) => {
    stopEngine();
    const nextFirst: Seat = which === 0 ? v : seatsRef.current[0];
    const nextSecond: Seat = which === 1 ? v : seatsRef.current[1];
    seatsRef.current = [nextFirst, nextSecond];
    (which === 0 ? setFirstSeat : setSecondSeat)(v);
    // If a sealed-bid auction is open and the seats are no longer HvNet,
    // clear pendingAuction and stamp fixedBid onto the previewed map.
    const pa = pendingAuctionRef.current;
    if (pa) {
      const nextHumanCount = (nextFirst === "human" ? 1 : 0) + (nextSecond === "human" ? 1 : 0);
      const nextNetCount = (nextFirst === "net" ? 1 : 0) + (nextSecond === "net" ? 1 : 0);
      if (!(nextHumanCount === 1 && nextNetCount === 1)) {
        abortBid();
        setPendingAuction(null);
        if (pa.matchState && pa.matchJson) {
          void startGeneralingGame({
            quick: false,
            mapChoice: newGameCfg.mapChoice,
            spellsWave: newGameCfg.spellsWave,
            pointsToWin: newGameCfg.pointsToWin,
            turnCap: newGameCfg.turnCap,
            advNecroSel: newGameCfg.advNecroSel,
            goldMode: "fixed",
            fixedBid: fixedBidRef.current,
            seatsNow: [nextFirst, nextSecond],
          });
          return;
        }
        const previewD = tryDecodeBoard(pa.baseHex);
        if (previewD) {
          const bid = Math.round(clampBid(fixedBidRef.current, bidConfig.bidMin, bidConfig.bidMax));
          if (tcOn) resetClock();
          void newGame(bytesToHex(encodeBoard(withStartingBid(previewD, bid))), {
            openingGold: { mode: "fixed", bid },
          });
        }
      }
    }
  };

  const startGeneralingGame = useCallback(
    async (opts: {
      quick?: boolean;
      mapChoice: string;
      spellsWave: number;
      pointsToWin: number;
      turnCap: number;
      advNecroSel: boolean;
      goldMode: GoldMode;
      fixedBid: number;
      seed?: string;
      seatsNow: [Seat, Seat];
    }) => {
      abortBid();
      stopEngine();
      setPendingAuction(null);
      const seq = ++gameSeq.current;
      const ac = new AbortController();
      bidAbortRef.current = ac;
      const hCount = (opts.seatsNow[0] === "human" ? 1 : 0) + (opts.seatsNow[1] === "human" ? 1 : 0);
      const nCount = (opts.seatsNow[0] === "net" ? 1 : 0) + (opts.seatsNow[1] === "net" ? 1 : 0);
      const wantAuction = opts.goldMode === "auction" && bidAvail && ((hCount === 1 && nCount === 1) || nCount === 2);
      const wantEven = !wantAuction && opts.goldMode === "even" && bidAvail;

      setBiddingBusy(wantEven || (wantAuction && nCount === 2));
      setBusy(true);
      setError(null);
      setEvalState(null);
      clearSelection();
      setSpawnUnit(null);
      setStagedSpawns([]);
      setUndoKinds([]);
      setRedoStack([]);
      setCompose(null);
      setNote(null);
      setDoomRebateRequired(0);
      setLastRevealToast(null);
      setLastGenPlanMeta({ searchId: null, stage1Steps: null });
      dropAnalysis();

      const body: Record<string, unknown> = {
        generaling: 1,
        quick: opts.quick ? 1 : 0,
        spells_wave: opts.spellsWave,
        points_to_win: opts.pointsToWin,
        turn_cap: opts.turnCap,
        adv_necro_sel: opts.advNecroSel ? 1 : 0,
        even_bid: wantEven ? 1 : 0,
        reveal: spellReveal ? 1 : 0,
      };
      if (opts.mapChoice === "random_water") {
        body.map = "random";
        body.random_maps = 1;
        body.water_maps = 1;
      } else if (opts.mapChoice === "random_no_water") {
        body.map = "random";
        body.random_maps = 1;
        body.water_maps = 0;
      } else {
        body.map = opts.mapChoice;
        body.random_maps = 0;
        body.water_maps = 0;
      }
      if (!wantEven && !wantAuction) {
        body.bid = Math.round(clampBid(opts.fixedBid, bidConfig.bidMin, bidConfig.bidMax));
      } else if (wantAuction) {
        body.bid = 0;
      }
      if (opts.seed && opts.seed.trim() !== "") {
        const parsedSeed = Number(opts.seed.trim());
        if (Number.isFinite(parsedSeed) && parsedSeed >= 0) body.seed = Math.trunc(parsedSeed);
      }

      try {
        const data = await postLatApi<GenNewResponse>("/new", body, ac.signal);
        if (unmounted.current || ac.signal.aborted || seq !== gameSeq.current) return;
        if (!data.match_state || !data.match_json || !data.state) {
          throw new Error("Server did not return a Generaling match_state");
        }
        const rootSt = gameStateFromHex(data.state);
        if (!rootSt) throw new Error("Server returned an unreadable board state");

        if (wantAuction && hCount === 1 && nCount === 1) {
          if (bidAbortRef.current === ac) bidAbortRef.current = null;
          const snapshot: AuctionSnapshot = {
            hist: histRef.current,
            handle: handleRef.current,
            handleAt: handleAt.current,
            firstSeat: opts.seatsNow[0],
            secondSeat: opts.seatsNow[1],
            openingGold: openingGoldRef.current,
          };
          setHandle(null);
          handleAt.current = null;
          setOpeningGold(null);
          setHumanBidInput(String(clampBid(humanBid, bidConfig.bidMin, bidConfig.bidMax)));
          setPendingAuction({
            baseHex: data.state,
            matchState: data.match_state,
            matchJson: data.match_json,
            snapshot,
            submitting: false,
          });
          commitHist(
            H.newHistory(rootSt, {
              matchState: data.match_state,
              matchJson: data.match_json,
              boardMvs: [],
              genLabels: [],
            }),
          );
          invalidateView();
          return;
        }

        if (wantAuction && nCount === 2) {
          const bidData = await postLatApi<GenBidResponse>(
            "/gen_bid",
            { match_state: data.match_state, mode: "eve_auction" },
            ac.signal,
          );
          if (unmounted.current || ac.signal.aborted || seq !== gameSeq.current) return;
          const bidSt = gameStateFromHex(bidData.state);
          if (!bidSt || !bidData.match_state || !bidData.match_json) {
            throw new Error("Invalid EvE Generaling auction result");
          }
          if (bidAbortRef.current === ac) bidAbortRef.current = null;
          if (tcRef.current.on) resetClock();
          setHandle(null);
          handleAt.current = null;
          setOpeningGold(openingGoldFromBidResponse(bidData));
          commitHist(
            H.newHistory(bidSt, {
              matchState: bidData.match_state,
              matchJson: bidData.match_json,
              boardMvs: [],
              genLabels: [],
            }),
          );
          invalidateView();
          return;
        }

        if (bidAbortRef.current === ac) bidAbortRef.current = null;
        if (tcRef.current.on) resetClock();
        setHandle(null);
        handleAt.current = null;
        const openInfo: OpeningGoldInfo | null = data.bid_info
          ? openingGoldFromBidResponse(data.bid_info)
          : { mode: "fixed", bid: Math.round(clampBid(opts.fixedBid, bidConfig.bidMin, bidConfig.bidMax)) };
        setOpeningGold(openInfo);
        commitHist(
          H.newHistory(rootSt, {
            matchState: data.match_state,
            matchJson: data.match_json,
            boardMvs: [],
            genLabels: [],
          }),
        );
        if (Array.isArray(data.board_legal_moves)) setSpellLegalMoves(data.board_legal_moves);
        if (data.state_json?.spells !== undefined) setSpellStateJson(data.state_json.spells);
        invalidateView();
      } catch (e) {
        if (bidAbortRef.current === ac) bidAbortRef.current = null;
        if (!unmounted.current && !ac.signal.aborted && seq === gameSeq.current) {
          setError(`Failed to start Generaling game: ${errText(e)}`);
        }
      } finally {
        if (!unmounted.current && seq === gameSeq.current) {
          setBiddingBusy(false);
          setBusy(false);
        }
      }
    },
    [
      abortBid,
      bidAvail,
      bidConfig.bidMax,
      bidConfig.bidMin,
      clearSelection,
      commitHist,
      dropAnalysis,
      humanBid,
      invalidateView,
      resetClock,
      setBusy,
      setCompose,
      setHandle,
      setOpeningGold,
      setPendingAuction,
      setStagedSpawns,
      setUndoKinds,
      spellReveal,
      stopEngine,
    ],
  );

  const startSpellGame = async (opts?: {
    roster?: string;
    wave?: number;
    map?: string;
    pointsToWin?: number;
    turnCap?: number;
    advNecroSel?: boolean;
    bid?: number;
    seed?: string;
  }) => {
    const bid = Math.round(clampBid(opts?.bid ?? fixedBidRef.current, bidConfig.bidMin, bidConfig.bidMax));
    const wave = opts?.wave ?? spellsWave;
    const mapChoice = opts?.map ?? "random_water";
    const ptw = opts?.pointsToWin ?? selectedPointsToWin;
    const cap = opts?.turnCap ?? selectedTurnCap;
    const advNecro = opts?.advNecroSel ?? ptw > 1;
    const q = new URLSearchParams({
      generaling: "0",
      spells_wave: String(wave),
      bid: String(bid),
      points_to_win: String(ptw),
      turn_cap: String(cap),
      adv_necro_sel: advNecro ? "1" : "0",
      reveal: spellReveal ? "1" : "0",
    });
    if (opts?.roster) q.set("roster", opts.roster);
    if (opts?.seed && opts.seed.trim() !== "") q.set("seed", opts.seed.trim());
    try {
      const r = await fetch(`/latapi/new?${q.toString()}`, { cache: "no-store" });
      const data = (await r.json()) as NewGameApiResponse & { error?: string };
      if (!r.ok || !data.state) throw new Error(data.error ?? `HTTP ${r.status}`);
      if (tcOn) resetClock();
      const decoded = tryDecodeBoard(data.state);
      let hex = data.state;
      if (decoded) {
        const mapped =
          mapChoice === "random_no_water"
            ? (() => {
                const m = initialRandomMapBoard(decoded.spec, { withWater: false, turnCap: decoded.turnCap, pointsToWin: decoded.pointsToWin });
                return {
                  ...decoded,
                  graveyardMask: m.graveyardMask,
                  waterMask: m.waterMask,
                  isGraveyard: m.isGraveyard,
                  graveyardCells: m.graveyardCells,
                  isWater: m.isWater,
                  waterCells: m.waterCells,
                };
              })()
            : overlayMapOnDecodedBoard(decoded, mapChoice === "random_water" ? "random" : mapChoice);
        hex = bytesToHex(encodeBoard(mapped));
      }
      void newGame(hex, { openingGold: { mode: "fixed", bid } });
    } catch (e) {
      setError(`Failed to start spell game: ${errText(e)}`);
    }
  };

  /** 1-click Quick Game: randomizes EVERYTHING (Generaling 22-slot techline, random water map,
   *  Wave-6 spells, adv necro selection, even-bid) AND 50/50 randomly assigns Yellow vs Blue
   *  between the two currently selected players! */
  const startQuickGame = useCallback(
    (overrideSeats?: [Seat, Seat]) => {
      stopEngine();
      const { seats: nextSeats } = randomizeSeatColors(overrideSeats ?? seatsRef.current);
      seatsRef.current = nextSeats;
      setFirstSeat(nextSeats[0]);
      setSecondSeat(nextSeats[1]);
      if (latticeAvail) {
        void startGeneralingGame({
          quick: true,
          mapChoice: "random_water",
          spellsWave: MAX_SPELLS_WAVE,
          pointsToWin: 1,
          turnCap: 120,
          advNecroSel: true,
          goldMode: bidAvail ? "even" : "fixed",
          fixedBid: DEFAULT_BID,
          seatsNow: nextSeats,
        });
        return;
      }
      const n = d?.n ?? DEFAULT_N;
      startMapWithGold(
        initialRandomMapBoard(getBoardSpec(n), {
          withWater: true,
          turnCap: selectedTurnCap,
          pointsToWin: selectedPointsToWin,
        }),
      );
    },
    [bidAvail, d?.n, latticeAvail, selectedPointsToWin, selectedTurnCap, startGeneralingGame, startMapWithGold, stopEngine],
  );

  /** Start a customized game from `NewGameModal`. */
  const startCustomGame = useCallback(
    (cfg: NewGameConfig, modalSeats: [Seat, Seat]) => {
      stopEngine();
      setNewGameCfg(cfg);
      saveNewGameConfig(cfg);
      persistSelectedPointsToWin(cfg.pointsToWin);
      persistSelectedTurnCap(cfg.turnCap);
      persistGoldMode(cfg.goldMode);
      persistFixedBid(cfg.fixedBid);
      setSpellsWave(cfg.spellsWave);
      setSpellsDetK(cfg.spellsDetK);
      try {
        window.localStorage.setItem("minions.spellsWave.v1", String(cfg.spellsWave));
        window.localStorage.setItem("minions.spellsDetK.v1", String(cfg.spellsDetK));
      } catch {}
      if (latticeAvail) {
        void fetch(`/latapi/config?spells_wave=${cfg.spellsWave}&spells_det_k=${cfg.spellsDetK}`).catch(() => {});
      }

      const { seats: nextSeats } = applyColorAssignment(modalSeats, cfg.colorMode);
      seatsRef.current = nextSeats;
      setFirstSeat(nextSeats[0]);
      setSecondSeat(nextSeats[1]);

      if (cfg.generaling && latticeAvail) {
        void startGeneralingGame({
          quick: false,
          mapChoice: cfg.mapChoice,
          spellsWave: cfg.spellsWave,
          pointsToWin: cfg.pointsToWin,
          turnCap: cfg.turnCap,
          advNecroSel: cfg.advNecroSel,
          goldMode: cfg.goldMode,
          fixedBid: cfg.fixedBid,
          seed: cfg.seed,
          seatsNow: nextSeats,
        });
        return;
      }

      if (cfg.spellsWave > 0 && latticeAvail) {
        void startSpellGame({
          roster: cfg.classicRoster,
          wave: cfg.spellsWave,
          map: cfg.mapChoice,
          pointsToWin: cfg.pointsToWin,
          turnCap: cfg.turnCap,
          advNecroSel: cfg.advNecroSel,
          bid: cfg.fixedBid,
          seed: cfg.seed,
        });
        return;
      }

      const spec = getBoardSpec(cfg.mapChoice === "random_water" || cfg.mapChoice === "random_no_water" ? (d?.n ?? DEFAULT_N) : 10);
      const baseBoard =
        cfg.mapChoice === "random_water"
          ? initialRandomMapBoard(spec, { withWater: true, turnCap: cfg.turnCap, pointsToWin: cfg.pointsToWin })
          : cfg.mapChoice === "random_no_water"
            ? initialRandomMapBoard(spec, { withWater: false, turnCap: cfg.turnCap, pointsToWin: cfg.pointsToWin })
            : cfg.mapChoice === "default"
              ? initialBoard(spec, { turnCap: cfg.turnCap, pointsToWin: cfg.pointsToWin })
              : initialStandardMapBoard(getBoardSpec(10), cfg.mapChoice, { turnCap: cfg.turnCap, pointsToWin: cfg.pointsToWin });
      startMapWithGold(baseBoard);
    },
    [
      d?.n,
      latticeAvail,
      persistFixedBid,
      persistGoldMode,
      persistSelectedPointsToWin,
      persistSelectedTurnCap,
      startGeneralingGame,
      startMapWithGold,
      stopEngine,
    ],
  );

  const formattedOpeningGold = useMemo(
    () => (openingGold && !pendingAuction ? formatOpeningGold(openingGold) : null),
    [openingGold, pendingAuction],
  );
  const openingChip = useMemo(
    () => (formattedOpeningGold ? { text: formattedOpeningGold.text, title: formattedOpeningGold.title } : null),
    [formattedOpeningGold],
  );
  const controlsLocked = busy || biddingBusy || !!pendingAuction?.submitting;

  const activeSettingsSummary = useMemo(
    () =>
      summarizeActiveSettings({
        generaling: isGeneralingMatch,
        spellsWave: d?.spellsEnabled ? (d.spells?.spellsWave ?? spellsWave) : 0,
        pointsToWin: curMatchJson?.points_to_win ?? d?.pointsToWin ?? selectedPointsToWin,
        turnCap: curMatchJson?.turn_cap ?? d?.turnCap ?? selectedTurnCap,
        goldLabel: openingGold
          ? openingGold.mode === "even"
            ? "Even"
            : openingGold.mode === "auction" || openingGold.mode === "eve_auction"
              ? "Bid"
              : formatBidLabel(openingGold.bid)
          : null,
      }),
    [isGeneralingMatch, d, spellsWave, curMatchJson, selectedPointsToWin, selectedTurnCap, openingGold],
  );
  const modalConfig = useMemo<NewGameConfig>(
    () => ({
      ...newGameCfg,
      spellsDetK,
    }),
    [newGameCfg, spellsDetK],
  );

  const me = d?.side ?? 0;
  const isEnteringSpawnPhase = !!baseD && baseD.spellsEnabled && baseD.phase === PHASE_ATTACK && !baseD.spawnLocked;
  const liveEndTurnBlocker = useMemo(() => {
    if (!isGeneralingMatch || !curMatchJson || isEnteringSpawnPhase) return null;
    if (curMatchJson.end_turn_blocker) return curMatchJson.end_turn_blocker;
    const remDoom = curMatchJson.remaining_doom_rebate ?? 0;
    if (liveDebtNow > remDoom) {
      return `Pay $${liveDebtNow} turn debt (complete tech or unstage buys) before ending turn`;
    }
    return null;
  }, [isGeneralingMatch, curMatchJson, isEnteringSpawnPhase, liveDebtNow]);
  const endLabel =
    d == null
      ? "End"
      : inPickNecroPhase
        ? "Pick Necromancer"
        : isEnteringSpawnPhase
          ? "Spawn & Spells →"
          : liveEndTurnBlocker
            ? liveDebtNow > (curMatchJson?.remaining_doom_rebate ?? 0)
              ? `Pay $${liveDebtNow} debt`
              : "Spend tech credit"
            : "End turn";
  const hasRightCol = latticeOn || analysisOn;
  const inspectStore = useMemo(() => new InspectStore(), []);
  useEffect(() => {
    inspectStore.reset();
  }, [d?.n, inspectStore]);

  const pill = (on: boolean) => ({ "aria-pressed": on, className: on ? "btn--active" : undefined });
  const kbdHint = (k: string) => (
    <span className="kbd" style={{ marginLeft: 3, fontSize: "0.6rem", padding: "0 0.22rem" }}>
      {k}
    </span>
  );

  return (
    <section>
      {/* ── slim unified single-row top bar ─────────────────────────────── */}
      <div className="minions-toolbar">
        <div className="minions-toolbar-group">
          {topBar && (
            <button
              type="button"
              className="btn btn--sm"
              onClick={topBar.onBack}
              title="Back to menu"
              aria-label="Back to menu"
            >
              ←
            </button>
          )}
          {(state == null || d == null || !inProgress) && (
            <span style={{ fontSize: "0.78rem", color: "var(--text-muted)", whiteSpace: "nowrap" }}>
              {state == null ? "Loading…" : d == null ? "Unreadable" : outcomeLabel(state.outcome, d)}
            </span>
          )}
          <button
            type="button"
            className="settings-chip"
            onClick={() => setNewGameModalOpen(true)}
            title="Current match rules — click to customize in New Game setup"
          >
            {activeSettingsSummary}
          </button>
          {thinking && <span className="badge badge--accent">thinking…</span>}
          {biddingBusy && <span className="badge badge--accent">pricing…</span>}
          {pendingAuction && <span className="badge badge--warn">bid…</span>}
          {syncing && <span className="badge badge--muted">syncing…</span>}
          {paused && <span className="badge badge--warn">paused</span>}
          {evalState != null && (
            <EvalBar
              value={evalState.cur.value}
              prevValue={
                evalState.prev
                  ? evalState.prev.side === evalState.cur.side
                    ? evalState.prev.value
                    : 1 - evalState.prev.value
                  : undefined
              }
              side={evalState.cur.side}
            />
          )}
        </div>
        <div className="minions-toolbar-group">
          <SeatPicker side={0} label={SIDE_LABEL[0]} seat={firstSeat} onChange={(v) => changeSeat(0, v)} />
          <SeatPicker side={1} label={SIDE_LABEL[1]} seat={secondSeat} onChange={(v) => changeSeat(1, v)} />
          <button
            type="button"
            className="btn btn--sm btn--primary"
            onClick={() => startQuickGame()}
            disabled={controlsLocked}
            title="1-click instant game: randomizes map+water, 22-slot Generaling techline, Wave-6 spells, even-bid, and 50/50 Yellow/Blue colors between the two selected players"
          >
            ⚡ Quick Game
          </button>
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => setNewGameModalOpen(true)}
            disabled={controlsLocked}
            title="Open customizable New Game setup menu"
          >
            New Game…
          </button>
          {/* Pause is not analysis: the seats and the record stay as they are,
              and an in-flight search is cut off rather than allowed to land the
              move it was already committed to. */}
          <button
            type="button"
            className={`btn btn--sm${paused ? " btn--active" : ""}`}
            onClick={togglePause}
            title={paused ? "Resume engine seats (Space)" : "Pause engine seats (Space)"}
          >
            {paused ? (
              <>
                <IconPlay /> Resume
              </>
            ) : (
              <>
                <IconPause /> Pause
              </>
            )}
          </button>
          {/* Analysis is a *view*, so leaving it drops the variation and puts
              the real game back on the board. */}
          <button
            type="button"
            className={`btn btn--sm${analysisOn ? " btn--active" : ""}`}
            onClick={() => {
              if (analysisOn) {
                if (compose && compose.moves.length > 0) {
                  setNote("Finish or cancel the turn being added before leaving analysis.");
                  return;
                }
                setCompose(null);
                setNote(null);
                invalidateView();
                dropAnalysis();
                setAnalysisOn(false);
              } else enterAnalysis();
            }}
            title={analysisOn ? "Exit analysis view" : "Run the net on this position without playing it"}
          >
            Analysis
          </button>
          {latticeAvail && (
            <button
              type="button"
              className={`btn btn--sm${latticeOn ? " btn--active" : ""}`}
              onClick={() => setLatticeHidden((v) => !v)}
              title="Toggle lattice tier-1 / tier-2 search inspector"
            >
              Lattice
            </button>
          )}
          <label
            className={`clock-toolbar-toggle${tcOn ? " clock-toolbar-toggle--on" : ""}`}
            title="Timed match: fixed time per turn for each side (first turn untimed)"
          >
            <input
              type="checkbox"
              checked={tcOn}
              onChange={(e) => {
                if (e.target.checked) unlockAudio();
                setTcOnStable(e.target.checked);
              }}
            />
            <span>Clock</span>
          </label>
          {topBar && <ShortcutHelpButton onClick={topBar.onHelp} />}
        </div>
      </div>

      {state != null && d != null && !inProgress && (
        <div
          role="status"
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "1rem",
            margin: "0 0 0.65rem",
            padding: "0.55rem 0.9rem",
            borderRadius: "var(--radius-md)",
            boxShadow: "var(--shadow-sm)",
            background: state.outcome === Outcome.DRAW ? "#4a4f57" : SIDE_FILL[state.outcome === Outcome.FIRST_WINS ? 0 : 1],
            color: state.outcome === Outcome.FIRST_WINS ? SIDE_INK[0] : "#fff",
          }}
        >
          <div>
            <div style={{ fontSize: "1.02rem", fontWeight: 700 }}>Game over — {outcomeLabel(state.outcome, d)}</div>
            <div style={{ fontSize: "0.84rem", opacity: 0.9 }}>{endReason(d, state.outcome)}</div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn--sm btn--primary"
              onClick={() => startQuickGame()}
              disabled={controlsLocked}
              title="Start an instant fully randomized Generaling match with 50/50 color swap"
            >
              ⚡ Quick Game
            </button>
            <button
              type="button"
              className="btn btn--sm"
              onClick={() => setNewGameModalOpen(true)}
              disabled={controlsLocked}
              title="Open customizable New Game setup menu"
            >
              New Game…
            </button>
          </div>
        </div>
      )}

      {shownState != null && d == null && (
        <div className="error-banner" role="alert" style={{ marginBottom: "0.65rem" }}>
          <span aria-hidden>⚠</span>
          <span>
            <strong>Cannot draw this position.</strong> The engine sent a {shownState.payload.length}-byte state; expected
            133/165/167 (7×7) or 235/267/269 (10×10). Is the engine built for a different board size?
          </span>
        </div>
      )}

      {error && (
        <div className="error-banner" role="alert" style={{ marginBottom: "0.65rem" }}>
          <span aria-hidden>⚠</span>
          <span style={{ flex: 1 }}>{error}</span>
          <button type="button" className="btn btn--sm btn--subtle" onClick={() => setError(null)} aria-label="dismiss">
            ✕
          </button>
        </div>
      )}

      {d && (
        <div
          ref={workspaceRef}
          className={`${hasRightCol ? "minions-workspace minions-workspace--3col" : "minions-workspace minions-workspace--2col"}${
            isGeneralingMatch && curMatchJson ? " minions-workspace--gen" : ""
          }${paneWidths.board !== null ? " minions-workspace--custom-board" : ""}${
            resizingPane ? " minions-workspace--resizing" : ""
          }`}
          style={
            {
              "--board-ar": `${d.spec.svgW / d.spec.svgH}`,
              ...(paneWidths.board !== null ? { "--pane-board-w": `${paneWidths.board}px` } : {}),
              ...(paneWidths.turn !== null ? { "--pane-turn-w": `${paneWidths.turn}px` } : {}),
            } as CSSProperties
          }
        >
          {/* ── Col 1: Board ─────────────────────────────────────────────── */}
          <div ref={colBoardRef} className="minions-col-board">
            <div className="minions-board-controls">
              {boardLive && (
                <div className="turn-card-actions" role="group" aria-label="turn controls">
                  <button
                    type="button"
                    className="btn btn--sm btn--primary"
                    onClick={() => void endPhase()}
                    disabled={!canAct || !!liveEndTurnBlocker}
                    title={
                      liveEndTurnBlocker
                        ? liveEndTurnBlocker
                        : baseD?.spellsEnabled && baseD.phase === PHASE_ATTACK && !baseD.spawnLocked
                          ? "Enter Spawn & Spells phase (commit staged buys/spawns, cast post-spawn spells)"
                          : (spellStateJson?.mana_debt ?? baseD?.spells?.manaDebt ?? 0) > 0
                            ? `End turn and settle ${spellStateJson?.mana_debt ?? baseD?.spells?.manaDebt ?? 0}M mana debt (prioritizing any unpicked spells, then random hand cards)`
                            : spellStateJson?.offer_pending || (baseD?.spells?.offered?.length ?? 0) > 0
                              ? "End turn (any unpicked spell offer will be picked randomly)"
                              : undefined
                    }
                  >
                    {endLabel}
                  </button>
                  <button
                    type="button"
                    className="btn btn--sm btn--exile"
                    onClick={exileSelected}
                    disabled={!canExileSelected}
                    title={
                      selectedExileUnit
                        ? `Exile selected ${selectedExileUnit.name} immediately ($0 rebate, Ctrl+Z to undo) (X)`
                        : "Select a friendly minion to exile it immediately ($0 rebate) (X)"
                    }
                  >
                    {selectedExileUnit ? `✕ Exile ${selectedExileUnit.name} (X)` : "✕ Exile (X)"}
                  </button>
                  {!compose && (
                    <button
                      type="button"
                      className="btn btn--sm"
                      onClick={undo}
                      disabled={!canUndo}
                      title="take back the last action of this turn (Ctrl+Z)"
                    >
                      ↶ undo
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn--sm"
                    onClick={redo}
                    disabled={!canRedo}
                    title="redo the last undone action of this turn (Ctrl+Y / Ctrl+Shift+Z)"
                  >
                    ↷ redo
                  </button>
                  <button
                    type="button"
                    className="btn btn--sm"
                    onClick={resetTurn}
                    disabled={!canResetTurn}
                    title="reset all moves and staged spawns in this turn back to turn start"
                  >
                    ↺ reset
                  </button>
                  {!compose && hist && (
                    <button
                      type="button"
                      className="btn btn--sm"
                      onClick={takeBack}
                      disabled={takeBackTarget === null}
                      title="take back to the start of your turn (or your previous turn, with the engine's reply)"
                    >
                      ⟲ back turn
                    </button>
                  )}
                  {!compose && d.pointsToWin > 1 && (
                    <button
                      type="button"
                      className={`btn btn--sm btn--resign${confirmResign ? " btn--active" : ""}`}
                      onClick={() => setConfirmResign((v) => !v)}
                      disabled={!canAct || !canResignBoard(d)}
                      title={
                        d.postResetSameTurn
                          ? "Cannot resign immediately after a mid-turn board reset"
                          : "Resign this board (collect current graveyard income, award 1 point to opponent, and reset)"
                      }
                    >
                      ⚑ Resign board
                    </button>
                  )}
                </div>
              )}
              <span className="pill-toggle" role="group" aria-label="board overlays">
                <button type="button" {...pill(showCoords)} onClick={() => setShowCoords((v) => !v)} title="cell names (g)">
                  Coords{kbdHint("g")}
                </button>
                <button type="button" {...pill(showDiff)} onClick={() => setShowDiff((v) => !v)} title="what changed this turn (d)">
                  Diff{kbdHint("d")}
                </button>
                <button
                  type="button"
                  {...pill(showStats)}
                  onClick={() => setShowStats((v) => !v)}
                  title="overlay physical-token stats (cost/rebate, speed, spawn, attack/defense) on units (i)"
                >
                  Stats{kbdHint("i")}
                </button>
                <button
                  type="button"
                  {...pill(flipped)}
                  onClick={() => setFlipped((v) => !v)}
                  title="flip board 180° keeping pieces upright (f)"
                >
                  Flip{kbdHint("f")}
                </button>
              </span>
            </div>

            <BoardView
              d={d}
              baseD={baseD ?? d}
              diff={diff}
              diffDone={diffCtx?.done ?? false}
              undoableExileCells={undoableExileCells}
              moveSet={moveSet}
              attackSet={attackSet}
              futureAttackMap={futureAttackMap}
              spawnSet={spawnSet}
              spellTargetSet={spellTargeting?.targetCells}
              spellSelectedCells={spellTargeting?.pickedCells}
              stagedCells={stagedPreview.stagedCells}
              cycleChain={cycleChain}
              cycleClosers={cycleCloserMap}
              selected={selected}
              onCell={onCell}
              onRightClickCell={undoUnitAt}
              onPointerDownCell={beginPieceDrag}
              spawnUnit={spawnUnit}
              canSpawnReinforcements={canAct && canPlaceSpawn && d.winner === 0}
              stagedBuyCounts={stagedBuyCounts}
              onClickReinforcement={selectSpawnUnit}
              onPointerDownReinforcement={pointerDownReinforcement}
              onContextMenuReinforcement={contextMenuReinforcement}
              coords={showCoords}
              threats={showThreats}
              spawns={showSpawns}
              showStats={showStats}
              flipped={flipped}
              necroLethal={necroLethal}
              ambientSide={boardLive && d.winner === 0 ? d.side : null}
              control={control}
              gameOver={!boardLive && state != null && !walk && !compose ? outcomeLabel(state.outcome, d) : null}
              inspectStore={inspectStore}
              dragStore={dragStore}
              svgRef={boardSvgRef}
            />
          </div>

          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize board and turn panel"
            title="Drag to resize board pane (double-click to reset)"
            className={`pane-resizer pane-resizer--board${resizingPane === "board" ? " pane-resizer--active" : ""}`}
            onPointerDown={(e) => startPaneResize("board", hasRightCol, e)}
            onDoubleClick={() => resetPaneWidth("board")}
          />

          {/* ── Col 2: Game Components (Sealed Bid, Economy, Spells, Unit Inspector, Unit Shop) ─ */}
          <div ref={colTurnRef} className="minions-col-turn minions-col-game">
            {pendingAuction && (
              <SealedBidCard
                bidInput={humanBidInput}
                bidMin={bidConfig.bidMin}
                bidMax={bidConfig.bidMax}
                submitting={pendingAuction.submitting}
                onChangeBid={setHumanBidInput}
                onSubmit={() => void submitAuctionBid()}
                onCancel={cancelPendingAuction}
              />
            )}
            {summary && <EconomyHud board={d} diff={diff} summary={summary} stacked />}
            {(d.spellsEnabled || d.necroPickPending?.some(Boolean)) && (
              <SpellPanel
                board={d}
                spellJson={spellStateJson}
                legalMoves={spellLegalMoves}
                canAct={canAct && !walk}
                busy={busy}
                selection={spellSelection}
                onSelect={(next) => {
                  if (next) {
                    setSelected(null);
                    setCycleChain([]);
                    setSpawnUnit(null);
                  }
                  setSpellSelection(next);
                }}
                onExecuteMove={executeSpellMove}
                onExecuteMoveSeq={executeSpellMoveSeq}
                offerPreviewMoves={offerPreviewMoves}
                pickedOffer={pickedOfferThisTurn}
                onUndoOrSwitchOfferPick={(idx, directCast) => void undoOrSwitchOfferPick(idx, directCast)}
                reveal={spellReveal}
                onToggleReveal={() => setSpellReveal((v) => !v)}
                generalingAddSpell={
                  isGeneralingMatch && curMatchJson
                    ? (() => {
                        const tl = curMatchJson.techline;
                        const extraMove = tl.legal_moves.find((m) => m.kind === "buy_extra_credit") ?? null;
                        const costDisplay = extraMove?.cost ?? tl.extra_credit_cost;
                        const canInteractGenNow =
                          canActGeneraling &&
                          !busy &&
                          !curMatchJson.terminal &&
                          curMatchJson.phase === "generaling" &&
                          !inPickNecroPhase;
                        const stagedPayable =
                          extraMove !== null &&
                          liveCashNow - costDisplay + livePayableCapacity + (extraMove.discounted ? 0 : 1) >= 0 &&
                          (stagedBuySpend === 0 || liveSpendable >= costDisplay);
                        return {
                          move: extraMove,
                          costDisplay,
                          canBuy: canInteractGenNow && stagedPayable,
                          inGeneraling: inGeneralingPhase,
                          onBuy: () => {
                            if (extraMove && canInteractGenNow && stagedPayable) {
                              void applyGenMove(extraMove.key);
                            }
                          },
                          decks: curMatchJson.spell_pool?.deck_remaining ?? null,
                          lastRevealToast,
                          onDismissRevealToast: () => setLastRevealToast(null),
                        };
                      })()
                    : null
                }
              />
            )}
            <LiveUnitInspector d={d} selected={selected} inspectStore={inspectStore} />
            <div
              className={`panel-card turn-card${
                boardLive && d.winner === 0 ? (d.side === 0 ? " turn-card--yellow" : " turn-card--blue") : ""
              }`}
            >
              <div className="turn-card-header">
                <div style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
                  <span className="seat-dot" style={{ background: SIDE_FILL[d.side] }} aria-hidden />
                  <strong style={{ fontSize: "0.88rem" }}>
                    {!boardLive ? "Game over" : `${d.side === 0 ? "Yellow" : "Blue"} turn`}
                  </strong>
                </div>
                <span
                  className="badge badge--muted"
                  title={
                    d.turnCap === 0
                      ? `Turn ${d.turn} (no turn cap)`
                      : `Turn ${d.turn} of ${d.turnCap}`
                  }
                >
                  {d.turnCap === 0 ? `Turn ${d.turn} · ∞` : `Turn ${d.turn}/${d.turnCap}`} · ${d.money[me]}
                </span>
              </div>

              {boardLive && confirmResign && !compose && d.pointsToWin > 1 && canResignBoard(d) && (() => {
                const resignIncome = BASE_INCOME + graveyardsHeld(d, me);
                const oppName = d.side === 0 ? "Blue" : "Yellow";
                const endsMatch = d.scores[1 - me] + 1 >= d.pointsToWin;
                return (
                  <div className="resign-confirm-bar" role="alert">
                    <span>
                      Resign board? Collect <strong>+${resignIncome}</strong> ({BASE_INCOME} + {graveyardsHeld(d, me)} GY)
                      {" → "}
                      {endsMatch
                        ? `${oppName} wins the match (${d.scores[1 - me] + 1}/${d.pointsToWin})`
                        : `+1 pt to ${oppName} & reset board`}
                      .
                    </span>
                    <span className="resign-confirm-actions">
                      <button
                        type="button"
                        className="btn btn--sm btn--danger"
                        disabled={!canAct}
                        onClick={() => void resignBoard()}
                      >
                        Confirm resign
                      </button>
                      <button
                        type="button"
                        className="btn btn--sm"
                        onClick={() => setConfirmResign(false)}
                      >
                        Cancel
                      </button>
                    </span>
                  </div>
                );
              })()}

              {boardLive && d.pointsToWin > 1 && (
                <div
                  className={`mp-scoreboard-pill mp-scoreboard-pill--card${d.postResetSameTurn ? " mp-scoreboard-pill--reset" : ""}`}
                  title={
                    d.postResetSameTurn
                      ? `Match score: Yellow ${d.scores[0]} – ${d.scores[1]} Blue (first to ${d.pointsToWin}). Mid-turn Necromancer kill reset — ${d.side === 0 ? "Yellow" : "Blue"} continues as opener.`
                      : `Match score: Yellow ${d.scores[0]} – ${d.scores[1]} Blue (first to ${d.pointsToWin})`
                  }
                >
                  <span className="mp-scoreboard-side">
                    <span className="seat-dot" style={{ background: SIDE_FILL[0] }} aria-hidden />
                    <strong>Y {d.scores[0]}</strong>
                  </span>
                  <span className="mp-scoreboard-sep">–</span>
                  <span className="mp-scoreboard-side">
                    <strong>{d.scores[1]} B</strong>
                    <span className="seat-dot" style={{ background: SIDE_FILL[1] }} aria-hidden />
                  </span>
                  <span className="mp-scoreboard-target">(to {d.pointsToWin})</span>
                  {d.postResetSameTurn && (
                    <span className="mp-scoreboard-reset-cue">↺ same turn</span>
                  )}
                </div>
              )}

              {boardLive && d.winner === 0 && (d.postResetSameTurn || (d.spawnLocked && d.turn > 0 && d.scores[0] + d.scores[1] > 0)) && (
                <div className="mp-reset-notice">
                  {d.postResetSameTurn
                    ? `Board reset after Necromancer kill — ${d.side === 0 ? "Yellow" : "Blue"} continues this turn as spawn-locked opener.`
                    : `Fresh board reset — ${d.side === 0 ? "Yellow" : "Blue"} opens without spawning.`}
                </div>
              )}

              {boardLive && cycleChain.length >= 2 && cycleCloserMap.size > 0 && (() => {
                const firstCycle = cycleCloserMap.values().next().value!;
                const verb = firstCycle.length === 2 && cycleCloserMap.size === 1 ? "swap" : "cycle";
                return (
                  <div className="turn-card-ring">
                    Cycle ready: click gold unit to {verb} · Esc clears
                    <div style={{ marginTop: 2, fontFamily: "var(--font-mono)", color: "#ffd166" }}>
                      {firstCycle.map((c) => d.spec.cellName(c)).join(" → ")} → {d.spec.cellName(firstCycle[0])}
                    </div>
                  </div>
                );
              })()}

              {boardLive && !isGeneralingMatch && (
                <div className="turn-card-shop">
                  <div className="turn-card-shop-header">
                    <span style={{ fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>Shop</span>
                    {d.spawnLocked && stagedPreview.applied.length > 0 ? (
                      <span
                        style={{ color: "var(--ok)" }}
                        title={
                          d.postResetSameTurn
                            ? "Spawning is locked on post-reset opener turns · right-click a shop token or staged reinforcement to unbuy"
                            : "Spawning is locked on opener turns · right-click a shop token or staged reinforcement to unbuy"
                        }
                      >
                        no spawn (opener) · {stagedPreview.applied.length} staged
                      </span>
                    ) : d.spawnLocked ? (
                      <span
                        title={
                          d.postResetSameTurn
                            ? "Board reset: spawning is unavailable on this opener continuation (buying is allowed whenever you have gold)"
                            : "Spawning is unavailable on opener turns (buying is allowed whenever you have gold)"
                        }
                      >
                        no spawn (opener)
                      </span>
                    ) : stagedPreview.applied.length > 0 ? (
                      <span style={{ color: "var(--ok)" }} title="Right-click a shop token or staged reinforcement to unbuy">
                        {stagedPreview.applied.length} staged
                      </span>
                    ) : null}
                  </div>
                  <div className="shop-token-grid">
                    {activeBuyableUnits.map((u) => {
                      const def = unitDefFor(d, me, u);
                      const held = d.reinforcements[me][slotOf(u)] ?? 0;
                      const affordable = d.money[me] >= def.cost;
                      const stagedBuys = stagedBuyCounts.get(u) ?? 0;
                      const canRightClickUnbuy = canAct && implicitPhase && stagedBuys > 0;
                      const buyClickable = canAct && affordable;
                      return (
                        <div
                          key={u}
                          className="shop-token-cell"
                          onMouseEnter={() => inspectStore.setShopUnit(u, me)}
                          onMouseLeave={() => inspectStore.setShopUnit(null)}
                        >
                          <button
                            type="button"
                            data-buy-unit={u}
                            className={`shop-token-btn${!buyClickable ? " shop-token--unaffordable" : ""}${!buyClickable && canRightClickUnbuy ? " shop-token--unbuyable" : ""}${stagedBuys > 0 ? " shop-token--staged" : ""}`}
                            onClick={() => {
                              if (buyClickable) buy(u);
                            }}
                            onPointerDown={(e) => {
                              if (buyClickable) beginShopDrag(u, true, e);
                            }}
                            onContextMenu={(e) => {
                              if (!canRightClickUnbuy) return;
                              e.preventDefault();
                              unbuy(u);
                            }}
                            disabled={!buyClickable && !canRightClickUnbuy}
                            aria-disabled={!buyClickable ? true : undefined}
                            title={
                              d.spawnLocked
                                ? `Buy ${def.name} into reinforcements for $${def.cost} (spawning locked on opener turn)${held > 0 ? ` · ${held} held` : ""}${canRightClickUnbuy ? ` · right-click to unbuy (${stagedBuys} staged)` : ""}`
                                : `Buy ${def.name} for $${def.cost} (or drag onto a spawn hex)${held > 0 ? ` · ${held} held` : ""}${canRightClickUnbuy ? ` · right-click to unbuy (${stagedBuys} staged)` : ""}`
                            }
                          >
                            <span className="shop-token-visual">
                              <span className={`shop-token-cost${affordable ? " shop-token-cost--ok" : ""}`}>
                                ${def.cost}
                              </span>
                              {stagedBuys > 0 && (
                                <span
                                  className="shop-staged-pill shop-token-staged"
                                  title={`${stagedBuys} bought this turn (right-click to unbuy)`}
                                >
                                  +{stagedBuys}
                                </span>
                              )}
                              <svg viewBox="-19.5 -17 39 34" className="shop-token-svg" aria-hidden>
                                <Piece cell={encodeCell(me, u)} def={def} pstate={0} showStats r={21} />
                              </svg>
                              {held > 0 && (
                                <span className="shop-token-held" aria-label={`${held} in reinforcements`}>
                                  ×{held}
                                </span>
                              )}
                            </span>
                            <span className="shop-token-name">{def.name}</span>
                          </button>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* ── Middle Column (Generaling Mode): 2-Col Hex Techline, Folded Shop & Add Spells ── */}
          {isGeneralingMatch && curMatchJson && (
            <div className="minions-col-gen">
              <TechlinePanel
                matchJson={curMatchJson}
                board={d}
                canAct={canActGeneraling}
                canActBoard={canAct && boardLive && d.winner === 0}
                boardLive={boardLive}
                busy={busy}
                showStats={showStats}
                implicitPhase={implicitPhase}
                activeBuyableUnits={activeBuyableUnits}
                stagedBuyCounts={stagedBuyCounts}
                stagedCount={stagedPreview.applied.length}
                liveCashNow={liveCashNow}
                liveDebtNow={liveDebtNow}
                liveSpendable={liveSpendable}
                payableCapacity={livePayableCapacity}
                doomRebateRequired={doomRebateRequired}
                onGenMove={(moveKey) => void applyGenMove(moveKey)}
                onBuyUnit={buy}
                onUnbuyUnit={unbuy}
                onDragBuyUnit={(u, e) => beginShopDrag(u, true, e)}
                onHoverUnit={(unitId, side) => inspectStore.setShopUnit(unitId, side)}
              />
            </div>
          )}

          {/* ── Optional Inspector: Unified Lattice Search & Analysis ─────── */}
          {hasRightCol && (
            <>
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize game panel and lattice inspector"
                title="Drag to resize game and lattice inspector panes (double-click to reset)"
                className={`pane-resizer pane-resizer--turn${resizingPane === "turn" ? " pane-resizer--active" : ""}`}
                onPointerDown={(e) => startPaneResize("turn", true, e)}
                onDoubleClick={() => resetPaneWidth("turn")}
              />
              <div className="minions-col-right">
              {latticeOn || (analysisOn && isGeneralingMatch && latticeAvail) ? (
                /* Keyed: analysis and play are separate panels (switching remounts, so
                   play follows the net's moves again). */
                analysisOn ? (
                  <LatticePanel
                    key="analysis"
                    state={canAnalyse && !compose ? shownState : null}
                    matchState={canAnalyse && !compose ? curMatchState : null}
                    matchJson={canAnalyse && !compose ? curMatchJson : null}
                    auto
                    showStats={showStats}
                    flipped={flipped}
                  />
                ) : (
                  <LatticePanel
                    key="play"
                    state={state}
                    matchState={curMatchState}
                    matchJson={curMatchJson}
                    externalSearchId={lastGenPlanMeta.searchId}
                    externalStage1Steps={lastGenPlanMeta.stage1Steps}
                    initialSearchId={deepLinkSearchId}
                    initialStateHex={deepLinkStateHex}
                    showStats={showStats}
                    flipped={flipped}
                  />
                )
              ) : (
                analysisOn && (
                  <AnalysisPanel>
                    <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap", marginBottom: "0.5rem" }}>
                      <button
                        type="button"
                        className="btn btn--sm btn--primary"
                        onClick={() => void startSession(0)}
                        disabled={analysing || !handle || !canAnalyse || !!compose}
                        title="search this position with the configured budget"
                      >
                        {analysing ? "analysing…" : analysis ? "re-analyse" : "analyse"}
                      </button>
                      <button
                        type="button"
                        className="btn btn--sm"
                        onClick={() => void startSession(1)}
                        disabled={analysing || !handle || !canAnalyse || !!compose}
                        title="start a search that has only expanded the root, to run by hand"
                      >
                        from 1 sim
                      </button>
                      {session && (
                        <span className="pill-toggle" title="run more simulations of this search">
                          {[1, 10, 100].map((n) => (
                            <button type="button" key={n} onClick={() => step(n)} disabled={analysing || !!compose}>
                              +{n}
                            </button>
                          ))}
                        </span>
                      )}
                      {session && (
                        <button
                          type="button"
                          className="btn btn--sm"
                          onClick={() => void startCompose()}
                          disabled={analysing || busy || !!compose || !canAddHere}
                          title={
                            canAddHere
                              ? "play a turn on the board and add it to this position's candidates"
                              : "this position has no evaluated node in the tree: force a visit through its turn first (+1 on its row)"
                          }
                        >
                          add a turn here
                        </button>
                      )}
                      {!canAnalyse && (
                        <span className="badge badge--warn" style={{ whiteSpace: "normal" }}>
                          partway through a turn — finish it, or step back (◀), to analyse
                        </span>
                      )}
                    </div>
                    <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", flexWrap: "wrap", marginBottom: "0.5rem", color: "var(--text-dark-muted)" }}>
                      <label title="Self-play searches a turn with its full search at full_search_prob and with its fast one otherwise. Both run under the search config below.">
                        search{" "}
                        <select value={fast ? "fast" : "full"} onChange={(e) => setFast(e.target.value === "fast")}>
                          <option value="full">full</option>
                          <option value="fast">fast</option>
                        </select>
                      </label>
                      <label>
                        sort{" "}
                        <select value={sort} onChange={(e) => setSort(e.target.value as SortKey)}>
                          <option value="visits">visits</option>
                          <option value="prior">prior</option>
                          <option value="value">value</option>
                        </select>
                      </label>
                      <label>
                        overlay{" "}
                        <select value={overlay} onChange={(e) => setOverlay(e.target.value as "none" | "hex0" | "hex1")}>
                          <option value="none">none</option>
                          <option value="hex0">yellow control</option>
                          <option value="hex1">blue control</option>
                        </select>
                      </label>
                      <label>
                        filter{" "}
                        <input
                          type="search"
                          value={treeFilter}
                          onChange={(e) => setTreeFilter(e.target.value)}
                          placeholder="turn label…"
                          style={{ width: "9rem" }}
                        />
                      </label>
                    </div>
                    <SearchConfigPanel client={client} />

                    {compose && (
                      <div
                        style={{
                          border: "1px solid rgba(34,197,94,0.45)",
                          background: "rgba(34,197,94,0.08)",
                          borderRadius: "var(--radius-sm)",
                          padding: "0.45rem 0.6rem",
                          marginBottom: "0.55rem",
                          display: "flex",
                          gap: "0.5rem",
                          alignItems: "center",
                          flexWrap: "wrap",
                        }}
                      >
                        <span style={{ flex: "1 1 16rem" }}>
                          Adding a turn under{" "}
                          <strong style={{ color: SIDE_TEXT_DARK[0] }}>
                            {compose.atLabels.length > 0 ? compose.atLabels[compose.atLabels.length - 1] : "the root"}
                          </strong>
                          : play it on the board. It goes into the tree when the turn ends.{" "}
                          <span style={{ color: "var(--text-dark-muted)" }}>
                            {compose.moves.length} action{compose.moves.length === 1 ? "" : "s"} so far
                          </span>
                        </span>
                        <button type="button" className="btn btn--sm" onClick={() => void composeUndo()} disabled={busy || compose.moves.length === 0} title="Ctrl+Z">
                          undo
                        </button>
                        <button type="button" className="btn btn--sm btn--danger" onClick={() => setCompose(null)} disabled={busy}>
                          cancel
                        </button>
                      </div>
                    )}
                    {note && (
                      <div className="badge badge--warn" style={{ whiteSpace: "normal", marginBottom: "0.55rem", display: "flex" }}>
                        {note}
                      </div>
                    )}

                    {/* The position on the board, and what the nets say about it.
                        The value is always from *that* position's side to move, so
                        it flips sign down a variation — labelling the side avoids
                        reading a sign flip as a swing. */}
                    {(analysis || walk) && (
                      <div style={{ marginBottom: "0.55rem", display: "flex", gap: "0.9rem", flexWrap: "wrap", fontVariantNumeric: "tabular-nums" }}>
                        {!compose && (netValue !== undefined || searchValue !== undefined) && (
                          <span>
                            <span title="the value head at this position, before any search">
                              net <strong style={{ color: SIDE_TEXT_DARK[d.side] }}>{netValue?.toFixed(3) ?? "—"}</strong>
                            </span>
                            <span style={{ color: "var(--text-dark-muted)" }}> · </span>
                            <span
                              title={
                                walk
                                  ? "the search's mean value over this node's visits"
                                  : "the search's value of the root: its candidates' values weighted by the visits PUCT chose"
                              }
                            >
                              search <strong style={{ color: SIDE_TEXT_DARK[d.side] }}>{searchValue?.toFixed(3) ?? "—"}</strong>
                            </span>{" "}
                            <span style={{ color: "var(--text-dark-muted)" }}>for {SIDE_LABEL[d.side]}</span>
                          </span>
                        )}
                        {aux && (
                          <span
                            style={{ color: "var(--text-dark-muted)" }}
                            title="predicted terminal score in points, from the side to move: net-worth differential plus 10 per turn the game ends before the cap. Unlike value, this keeps discriminating once a win is already certain."
                          >
                            score{" "}
                            <strong style={{ color: aux.score >= 0 ? "#86efac" : "#fca5a5" }}>
                              {aux.score >= 0 ? "+" : ""}
                              {aux.score.toFixed(0)}
                            </strong>
                          </span>
                        )}
                        {aux && (
                          <span style={{ color: "var(--text-dark-muted)" }} title="trajectory-balance log-partition estimate">
                            log Z <strong style={{ color: "var(--text-dark)" }}>{aux.logZ.toFixed(2)}</strong>
                          </span>
                        )}
                        {analysis && analysis.nodes.length > 0 && (
                          <span style={{ color: "var(--text-dark-muted)" }}>
                            {analysis.nodes.length} nodes · root {analysis.nodes[0].totalVisits} visits
                          </span>
                        )}
                      </div>
                    )}

                    {/* Necromancer risk over the aux head's horizon: one bar per
                        side-turn ahead. Hazard, not survival (a tall bar is a
                        necromancer in trouble); the channels are [mover, opponent]. */}
                    {aux && aux.necroHazardMover.length > 0 && (
                      <div style={{ marginBottom: "0.6rem" }}>
                        <div style={{ color: "var(--text-dark-muted)", fontSize: "0.7rem", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                          necromancer risk <span style={{ textTransform: "none", fontWeight: 400 }}>(taller = more likely dead by then)</span>
                        </div>
                        {[0, 1].map((side) => {
                          const curve = side === d.side ? aux.necroHazardMover : aux.necroHazardOpponent;
                          return (
                            <div key={side} style={{ display: "flex", alignItems: "flex-end", gap: 2, height: 26, marginTop: 2 }}>
                              <span style={{ color: SIDE_TEXT_DARK[side], fontSize: "0.72rem", width: "3rem" }}>{side === 0 ? "Yellow" : "Blue"}</span>
                              {curve.map((p, i) => (
                                <div
                                  key={i}
                                  title={`dead within +${i + 1} side-turns: ${(p * 100).toFixed(0)}%`}
                                  style={{ width: 10, height: `${Math.max(2, p * 24)}px`, background: SIDE_FILL[side], opacity: 0.35 + 0.65 * p }}
                                />
                              ))}
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {/* Breadcrumb of the variation being viewed. Clicking a step
                        truncates to it, so backing out of a line is one click. */}
                    {walk && (
                      <div style={{ marginBottom: "0.5rem", fontSize: "0.8rem", fontFamily: "var(--font-mono)" }}>
                        <button
                          type="button"
                          onClick={clearWalk}
                          style={{ background: "none", border: "none", padding: 0, cursor: "pointer", color: "#93c5fd", marginRight: "0.3rem" }}
                        >
                          root
                        </button>
                        {walk.labels.map((l, i) => (
                          <span key={i}>
                            <span style={{ color: "var(--text-dark-muted)" }}>→</span>{" "}
                            <button
                              type="button"
                              onClick={() => void showLine(walk.line.slice(0, i + 1), walk.labels.slice(0, i + 1))}
                              style={{
                                background: "none",
                                border: "none",
                                padding: 0,
                                cursor: "pointer",
                                font: "inherit",
                                color: i === walk.labels.length - 1 ? SIDE_TEXT_DARK[0] : "#93c5fd",
                                marginRight: "0.3rem",
                              }}
                              title={l}
                            >
                              {l.length > 22 ? `${l.slice(0, 22)}…` : l}
                            </button>
                          </span>
                        ))}
                      </div>
                    )}

                    {analysis &&
                      analysis.nodes.length > 0 &&
                      (analysis.nodes[0].kernel.length > 0 ? (
                        <KernelMatrix node={analysis.nodes[0]} order={displayOrder(analysis.nodes[0], sort)} max={24} />
                      ) : (
                        <div style={{ color: "var(--text-dark-muted)", fontSize: "0.74rem", marginBottom: "0.5rem" }}>
                          kernel off (kernel_sigma = 0) — candidates are scored independently, as in self-play. Raise
                          kernel_sigma in the search config to pool statistics across similar turns and see the influence
                          matrix.
                        </div>
                      ))}

                    {analysis && analysis.nodes.length > 0 ? (
                      <AnalysisTree
                        nodes={analysis.nodes}
                        chosen={analysis.chosen}
                        sort={sort}
                        expanded={expanded}
                        onToggle={onToggleTree}
                        onPlay={onPlayTree}
                        onForce={session && !compose && !analysing ? forceVisit : undefined}
                        shown={walk?.line}
                        onCommit={onCommitTree}
                        maxDepth={64}
                        filter={treeFilter}
                      />
                    ) : (
                      <div style={{ color: "var(--text-dark-muted)" }}>
                        {analysing ? "running the search…" : "press analyse to search this position"}
                      </div>
                    )}
                  </AnalysisPanel>
                )
              )}
              </div>
            </>
          )}

          {/* ── Right-aligned Meta Panel: Clock, Opening Gold & Record + Mini-board ─ */}
          <div className="minions-col-meta">
            <ClockPanel
              on={tcOn}
              setOn={setTcOnStable}
              tc={tc}
              setTc={setTc}
              warmup={warmup}
              setWarmup={setWarmup}
              seats={seatsTuple}
              clock={clock}
              running={clockRunning}
              turn={stateTurn?.turn ?? 0}
              resetSeq={clockResetSeq}
              onExpire={endTurnNow}
            />
            {formattedOpeningGold && (
              <div className="opening-gold-strip" title={formattedOpeningGold.title}>
                <span className="opening-gold-strip-text">{formattedOpeningGold.text}</span>
                {formattedOpeningGold.approxHorizon && (
                  <span
                    className="opening-gold-horizon"
                    title="~30t horizon: net value head sees at most 30 turns left, so bids for >30t or ∞ games are approximate."
                  >
                    ~30t
                  </span>
                )}
              </div>
            )}
            {hist && (
              <div className="panel-card record-card">
                <div className="record-card-header">
                  <div style={{ display: "inline-flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                    <strong style={{ fontSize: "0.86rem" }}>Record</strong>
                    {(syncing || !atTip) && (
                      <span
                        style={{ fontSize: "0.71rem", color: !atTip ? "#c4b5fd" : "var(--text-muted)", whiteSpace: "nowrap" }}
                        title={
                          !atTip
                            ? "Playing or committing from here starts a variation. Engine seats wait until you return to the end of a line."
                            : undefined
                        }
                      >
                        {syncing ? "syncing…" : "history"}
                      </span>
                    )}
                  </div>
                  <div style={{ display: "inline-flex", alignItems: "center", gap: 5, flex: "0 0 auto" }}>
                    <span className="pill-toggle record-nav-pill" title="move through the record">
                      <button type="button" onClick={goStart} disabled={!canBack} title="start (Home)" aria-label="start">
                        <IconSkipStart />
                      </button>
                      <button type="button" onClick={goPrev} disabled={!canBack} title="back one turn (←)" aria-label="back one turn">
                        <IconStepBack />
                      </button>
                      <button type="button" onClick={goNext} disabled={!canFwd} title="forward one turn (→)" aria-label="forward one turn">
                        <IconStepFwd />
                      </button>
                      <button type="button" onClick={goEnd} disabled={!canFwd} title="end of this line (End)" aria-label="end of this line">
                        <IconSkipEnd />
                      </button>
                    </span>
                    <button
                      type="button"
                      className="btn btn--sm"
                      style={{ padding: "0.14rem 0.44rem", fontSize: "0.73rem" }}
                      onClick={() => {
                        enterAnalysis();
                        void startSession(0);
                      }}
                      disabled={analysing || syncing || !canAnalyse}
                      title={canAnalyse ? "search this position, wherever it sits in the record" : "finish the turn first: analysis starts from whole turns"}
                    >
                      {analysing ? "analysing…" : "analyse"}
                    </button>
                  </div>
                </div>
                <MoveList
                  hist={hist}
                  info={turnInfo}
                  onGoto={goto}
                  onPromote={onPromote}
                  onDrop={onDrop}
                  sideFill={SIDE_FILL}
                  openingChip={openingChip}
                  liveTurn={liveTurn}
                  embedded
                  fill
                  showMiniBoard
                  flipped={flipped}
                  showStats={showStats}
                />
              </div>
            )}
          </div>
          <FlipShortcut key={latticeOn ? "flip-lat" : "flip-base"} onFlip={toggleFlip} />
        </div>
      )}
      <ShopDragGhost dragStore={dragStore} board={d} />
      <NewGameModal
        open={newGameModalOpen}
        onClose={() => setNewGameModalOpen(false)}
        config={modalConfig}
        yellowSeat={firstSeat}
        blueSeat={secondSeat}
        latticeAvail={latticeAvail}
        canGeneraling={genServerCfg.canGeneraling || genServerCfg.defaultGeneraling}
        bidAvail={bidAvail}
        bidMin={bidConfig.bidMin}
        bidMax={bidConfig.bidMax}
        busy={controlsLocked}
        onStartGame={startCustomGame}
        onQuickGame={startQuickGame}
      />
    </section>
  );
}

/** Registers `f` after `LatticePanel` so flipping the live board always takes priority. */
function FlipShortcut({ onFlip }: { onFlip: () => void }) {
  useShortcuts([{ key: "f", description: "Flip board perspective", group: "Live Play", handler: onFlip }]);
  return null;
}

/** The dark, high-contrast surface the live analysis sits on. */
function AnalysisPanel({ children }: { children: ReactNode }) {
  return (
    <div className="panel-dark" style={{ fontSize: "0.85rem", minWidth: 0 }}>
      {children}
    </div>
  );
}

// ── ClockPanel ───────────────────────────────────────────────────────────────

/** The timed-match bar. Owns the 200 ms tick, so the clock faces re-render
 *  five times a second without re-rendering the board, the record or the
 *  analysis tree. Also ends a human's turn when their time runs out. */
const ClockPanel = memo(function ClockPanel(p: {
  on: boolean;
  setOn: (v: boolean) => void;
  tc: [SideTC, SideTC];
  setTc: (t: [SideTC, SideTC]) => void;
  warmup: number;
  setWarmup: (v: number) => void;
  seats: [Seat, Seat];
  clock: MutableRefObject<ClockState>;
  running: boolean;
  /** Turn number of the position at the tip. */
  turn: number;
  /** Incremented on new game / clock reset to clear standalone clock pause. */
  resetSeq: number;
  onExpire: () => void;
}) {
  const [, setTick] = useState(0);
  const [clockPaused, setClockPaused] = useState(false);
  const live = useRef(p);
  live.current = p;

  useEffect(() => {
    setClockPaused(false);
    const c = live.current.clock.current;
    if (c.paused) {
      c.paused = false;
      if (live.current.running && c.since === null) c.since = Date.now();
    }
  }, [p.on, p.resetSeq]);

  const onToggleClockPause = useCallback(() => {
    const c = live.current.clock.current;
    const next = !c.paused;
    c.paused = next;
    if (next) {
      if (c.since !== null) {
        c.used += Date.now() - c.since;
        c.since = null;
      }
    } else if (live.current.running && c.since === null) {
      c.since = Date.now();
    }
    setClockPaused(next);
  }, []);

  const onAddTime = useCallback((side: 0 | 1, secs: number) => {
    const { clock, tc, setTc } = live.current;
    const c = clock.current;
    if (c.side === side && c.timed) {
      c.used -= secs * 1000;
      c.expired = false;
      setTick((x) => (x + 1) % 1_000_000);
    } else {
      const next: [SideTC, SideTC] = [tc[0], tc[1]];
      next[side] = { ...tc[side], secs: tc[side].secs + secs };
      setTc(next);
    }
  }, []);

  useEffect(() => {
    if (!p.on) return;
    const graceMs = DEFAULT_GRACE_SECS * 1000;
    const id = setInterval(() => {
      const { clock, tc, seats, onExpire } = live.current;
      const c = clock.current;
      if (!c.paused && c.side !== null && c.timed && !c.expired && c.since !== null) {
        const left = tc[c.side].secs * 1000 - c.used - (Date.now() - c.since);
        if (left <= -graceMs && seats[c.side] === "human") {
          c.expired = true;
          onExpire();
        }
      }
      if (!c.paused) setTick((x) => (x + 1) % 1_000_000);
    }, 200);
    return () => clearInterval(id);
  }, [p.on]);

  const c = p.clock.current;
  const left: [number, number] = [p.tc[0].secs * 1000, p.tc[1].secs * 1000];
  if (p.on && c.side !== null && c.timed) left[c.side] -= c.used + (!c.paused && c.since !== null ? Date.now() - c.since : 0);
  const visits = (s: number) => p.seats[s] === "net" && p.tc[s].mode === "visits";
  const timed = (s: number) => p.on && (c.side === s ? c.timed : p.turn + 1 >= 2 && !visits(s));
  const view: ClockView = { left, running: p.on && p.running ? c.side : null, timed: [timed(0), timed(1)] };
  return (
    <TimeControlBar
      on={p.on}
      setOn={p.setOn}
      tc={p.tc}
      setTc={p.setTc}
      warmup={p.warmup}
      setWarmup={p.setWarmup}
      netSide={[p.seats[0] === "net", p.seats[1] === "net"]}
      names={SIDE_LABEL}
      view={view}
      clockPaused={clockPaused}
      onToggleClockPause={onToggleClockPause}
      onAddTime={onAddTime}
      graceSecs={DEFAULT_GRACE_SECS}
    />
  );
});

// ── BoardView ────────────────────────────────────────────────────────────────

const TRAIL = BOARD_COLORS.move;
const SPAWN = BOARD_COLORS.spawn;
const ATTACK_NOW = BOARD_COLORS.attack;
const ATTACK_FUTURE = BOARD_COLORS.attackFuture;
const SWAP_COLOR = BOARD_COLORS.swap;

const DRAG_GHOST_FILTER = (
  <filter id="drag-ghost-shadow" x="-40%" y="-40%" width="180%" height="180%">
    <feDropShadow dx="0" dy="2" stdDeviation="2.5" floodColor="#000" floodOpacity="0.55" />
  </filter>
);

interface BoardViewProps {
  d: DecodedBoard;
  /** Pre-staged attack-phase board (for BFS path previews without staged spawns). */
  baseD: DecodedBoard;
  /** What changed since the comparison position (drawn when given). */
  diff: PositionDiff | null;
  diffDone: boolean;
  /** Empty hexes with an exiled ghost that right-clicking can currently undo. */
  undoableExileCells: ReadonlySet<number>;
  moveSet: Set<number>;
  attackSet: Set<number>;
  /** Move-then-attack enemy cells mapped to minimal-step move origin cell. */
  futureAttackMap: Map<number, number>;
  spawnSet: Set<number>;
  spellTargetSet?: ReadonlySet<number>;
  spellSelectedCells?: readonly number[];
  stagedCells: Set<number>;
  cycleChain: readonly number[];
  cycleClosers: ReadonlyMap<number, readonly number[]>;
  selected: number | null;
  /** A click that may play; false hands it to the inspector. Stable identity. */
  onCell: (i: number) => boolean;
  /** Right-click on a hex: true when it undid a unit's action; false falls back to pinning. */
  onRightClickCell: (i: number) => boolean;
  /** Pointer-down on a hex to start a drag gesture (>6px threshold). */
  onPointerDownCell: (i: number, e: ReactPointerEvent) => void;
  /** Currently selected reinforcement unit to spawn (emerald ring on board corner chip). */
  spawnUnit: number | null;
  /** Whether active-side corner reinforcements can be clicked/dragged to spawn. */
  canSpawnReinforcements: boolean;
  /** Staged buy counts per unit for the active side. */
  stagedBuyCounts: ReadonlyMap<number, number>;
  /** Click an active-side corner reinforcement chip to toggle spawn selection. */
  onClickReinforcement: (u: number) => void;
  /** Pointer-down on an active-side corner reinforcement chip to drag-spawn. */
  onPointerDownReinforcement: (u: number, e: ReactPointerEvent<SVGGElement>) => void;
  /** Right-click a staged active-side corner reinforcement chip to unbuy. */
  onContextMenuReinforcement: (u: number, e: ReactMouseEvent<SVGGElement>) => void;
  coords: boolean;
  threats: boolean;
  spawns: boolean;
  showStats: boolean;
  /** Rotate board 180° while keeping pieces, icons, text, and stats upright. */
  flipped: boolean;
  /** Whether each side's necromancer is currently under lethal threat (`[yellow, blue]`). */
  necroLethal?: [boolean, boolean];
  /** Active side to move (0 yellow, 1 blue) for subtle ambient board tint. */
  ambientSide: number | null;
  /** Aux hex-control channel to tint, 0..1 per cell. */
  control: { values: number[]; rgb: string } | null;
  /** Drawn over the board when the game is over. */
  gameOver: string | null;
  /** External hover/pin/shop store shared with `LiveUnitInspector`. */
  inspectStore: InspectStore;
  /** External active drag store for 60fps SVG ghost & path preview. */
  dragStore: DragStore;
  /** Ref to the board `<svg>` for pointer-to-SVG coordinate projection. */
  svgRef: MutableRefObject<SVGSVGElement | null>;
}

/** The live board SVG, built on the shared `HexBoard` component so live play
 *  and Lattice / Explorer previews share identical hexes, pieces, and arrows.
 *  Hover / pin state lives in `inspectStore`, so inspecting re-renders only
 *  `BoardView` and `LiveUnitInspector`, never `MinionsBoard`, the record or
 *  the analysis tree.
 *
 *  Any hex can be inspected at any time (enemy units, empty hexes, during the
 *  engine's turn, in history or in a variation): hover inspects; a click that
 *  does not play (or right-click / Alt+click) pins; Esc unpins. */
const BoardView = memo(function BoardView(p: BoardViewProps) {
  const { d, baseD, onCell, onRightClickCell, onPointerDownCell, inspectStore, dragStore, svgRef, flipped } = p;
  const spec = d.spec;
  const { hovered, pinned } = useSyncExternalStore(inspectStore.subscribe, inspectStore.getSnapshot);
  useShortcuts([
    {
      key: "Escape",
      description: "Unpin the inspected hex",
      group: "Live Play",
      when: pinned !== null,
      handler: () => inspectStore.setPinned(null),
    },
  ]);
  const inspected = pinned ?? hovered ?? p.selected;
  const cx = useCallback((i: number) => (flipped ? spec.svgW - spec.px(i) : spec.px(i)), [flipped, spec]);
  const cy = useCallback((i: number) => (flipped ? spec.svgH - spec.py(i) : spec.py(i)), [flipped, spec]);

  const togglePin = useCallback((i: number) => inspectStore.togglePin(i), [inspectStore]);
  const handleHoverCell = useCallback((i: number | null) => inspectStore.setHovered(i), [inspectStore]);
  const handleHoverReinforcement = useCallback(
    (info: { unit: number; side: number } | null) => inspectStore.setShopUnit(info?.unit ?? null, info?.side),
    [inspectStore],
  );
  const click = useCallback(
    (i: number, e: ReactMouseEvent) => {
      if (e.altKey) togglePin(i);
      else if (!onCell(i)) togglePin(i);
    },
    [onCell, togglePin],
  );
  const contextMenu = useCallback(
    (i: number, e: ReactMouseEvent) => {
      e.preventDefault();
      if (!onRightClickCell(i)) togglePin(i);
    },
    [onRightClickCell, togglePin],
  );

  // Selection-mode hover preview: gold closing-loop preview when hovering a
  // closeable cycle target, or BFS path preview when hovering a move or
  // move-then-attack enemy. When no unit is selected, `undefined` delegates to
  // `HexBoard`'s shared two-tone unit hover preview.
  const customPreview = useMemo<ReactNode | undefined>(() => {
    if (p.selected === null) return undefined;
    if (hovered === null || hovered === p.selected) return null;
    const hoverCycle = p.cycleClosers.get(hovered);
    if (hoverCycle && hoverCycle.length >= 2) {
      const bend = hoverCycle.length === 2 ? 7.5 : 0;
      return (
        <g pointerEvents="none">
          {hoverCycle.map((cell) => (
            <polygon
              key={`chl-${cell}`}
              transform={`translate(${cx(cell)},${cy(cell)})`}
              points={spec.hexPoints}
              fill="rgba(255,209,102,0.14)"
              stroke="#ffd166"
              strokeWidth={2.8}
            />
          ))}
          {hoverCycle.map((a, idx) => {
            const b = hoverCycle[(idx + 1) % hoverCycle.length];
            const x1 = cx(a);
            const y1 = cy(a);
            const x2 = cx(b);
            const y2 = cy(b);
            const dx = x2 - x1;
            const dy = y2 - y1;
            const len = Math.hypot(dx, dy) || 1;
            const ux = dx / len;
            const uy = dy / len;
            const nx = -uy;
            const ny = ux;
            const sx = x1 + ux * 8;
            const sy = y1 + uy * 8;
            const ex = x2 - ux * 10;
            const ey = y2 - uy * 10;
            const cpx = (sx + ex) / 2 + nx * bend;
            const cpy = (sy + ey) / 2 + ny * bend;
            const tdx = ex - cpx;
            const tdy = ey - cpy;
            const tlen = Math.hypot(tdx, tdy) || 1;
            const tx = tdx / tlen;
            const ty = tdy / tlen;
            const bx = ex - tx * 6.5;
            const by = ey - ty * 6.5;
            const headPts = `${ex.toFixed(1)},${ey.toFixed(1)} ${(bx - ty * 3.2).toFixed(1)},${(by + tx * 3.2).toFixed(1)} ${(bx + ty * 3.2).toFixed(1)},${(by - tx * 3.2).toFixed(1)}`;
            return (
              <g key={`cha-${idx}-${a}-${b}`}>
                <path
                  d={`M ${sx.toFixed(1)},${sy.toFixed(1)} Q ${cpx.toFixed(1)},${cpy.toFixed(1)} ${ex.toFixed(1)},${ey.toFixed(1)}`}
                  fill="none"
                  stroke="#ffd166"
                  strokeWidth={2.6}
                  strokeLinecap="round"
                  opacity={0.96}
                />
                <polygon points={headPts} fill="#ffd166" opacity={0.98} />
              </g>
            );
          })}
        </g>
      );
    }
    if (p.futureAttackMap.has(hovered)) {
      const origin = p.futureAttackMap.get(hovered)!;
      const path = shortestMovePath(baseD, p.selected, origin);
      return (
        <g pointerEvents="none">
          {path && path.length >= 2 && (
            <polyline
              points={path.map((c) => `${cx(c).toFixed(1)},${cy(c).toFixed(1)}`).join(" ")}
              fill="none"
              stroke={ATTACK_FUTURE}
              strokeWidth={2.6}
              strokeDasharray="4.5 3"
              strokeLinecap="round"
              strokeLinejoin="round"
              opacity={0.92}
            />
          )}
          <circle cx={cx(origin)} cy={cy(origin)} r={5.5} fill={ATTACK_FUTURE} opacity={0.9} />
          <line
            x1={cx(origin)}
            y1={cy(origin)}
            x2={cx(hovered)}
            y2={cy(hovered)}
            stroke={ATTACK_NOW}
            strokeWidth={2.6}
            strokeDasharray="4 2.5"
            opacity={0.95}
          />
        </g>
      );
    }
    if (p.moveSet.has(hovered)) {
      const path = shortestMovePath(baseD, p.selected, hovered);
      if (path && path.length >= 2) {
        return (
          <g pointerEvents="none">
            <polyline
              points={path.map((c) => `${cx(c).toFixed(1)},${cy(c).toFixed(1)}`).join(" ")}
              fill="none"
              stroke="#4ade80"
              strokeWidth={2.4}
              strokeDasharray="4.5 3"
              strokeLinecap="round"
              strokeLinejoin="round"
              opacity={0.85}
            />
          </g>
        );
      }
    }
    return null;
  }, [baseD, hovered, p.selected, p.cycleClosers, p.futureAttackMap, p.moveSet, spec.hexPoints, cx, cy]);

  const cellTitle = useCallback(
    (i: number) => {
      const c = d.cells[i];
      const pstate = d.pstate[i];
      const what = c ? `${pieceSide(c) === 0 ? "Yellow" : "Blue"} ${unitDefFor(d, pieceSide(c), pieceUnit(c)).name}` : "empty";
      const exiledRef = c === 0 && !p.diffDone ? p.diff?.exiled.get(i) : undefined;
      const actState =
        c === 0
          ? exiledRef
            ? ` · Exiled ${unitDefFor(d, exiledRef.side, exiledRef.unit).name} ($0 rebate${p.undoableExileCells.has(i) ? " · right-click to undo" : ""})`
            : ""
          : p.stagedCells.has(i)
            ? " · staged spawn (right-click to return)"
            : isExhausted(pstate)
              ? " · exhausted (spawned)"
              : hasAttacked(pstate)
                ? " · attacked (right-click to undo)"
                : hasMoved(pstate)
                  ? " · moved (right-click to undo)"
                  : "";
      const futureOrigin = p.selected !== null ? p.futureAttackMap.get(i) : undefined;
      const futureHint = futureOrigin !== undefined ? ` · click to move via ${spec.cellName(futureOrigin)} & attack` : "";
      const closerCycle = p.cycleClosers.get(i);
      const cycleHint = closerCycle
        ? ` · click to ${closerCycle.length === 2 ? "swap" : "cycle"} (${closerCycle.map((cell) => spec.cellName(cell)).join(" → ")} → ${spec.cellName(closerCycle[0])})`
        : "";
      const terr = d.spells?.terrainAt[i] ?? null;
      const terrHint = terr !== null ? ` · ${TERRAINS[terr].name} (${TERRAINS[terr].rule})` : "";
      const blkOwner = d.spells?.blockades.get(i);
      const blkHint = blkOwner !== undefined ? ` · Blockade (${blkOwner === 0 ? "Yellow" : "Blue"})` : "";
      return `${spec.cellName(i)} · ${what}${actState}${futureHint}${cycleHint}${d.isGraveyard[i] ? " · graveyard" : ""}${d.isWater[i] ? " · water (flyers only)" : ""}${terrHint}${blkHint}`;
    },
    [d, p.diff, p.diffDone, p.undoableExileCells, p.stagedCells, p.selected, p.futureAttackMap, p.cycleClosers, spec],
  );

  const dragOverlay = useMemo(
    () => <BoardDragLayer baseD={baseD} spec={spec} flipped={flipped} dragStore={dragStore} />,
    [baseD, spec, flipped, dragStore],
  );

  return (
    <HexBoard
      board={d}
      variant="live"
      flipped={flipped}
      showStats={p.showStats}
      coords={p.coords}
      ambientSide={p.ambientSide}
      necroLethal={p.necroLethal}
      threatSide={p.threats && d.winner === 0 ? 1 - d.side : null}
      showSpawns={p.spawns}
      control={p.control}
      diff={p.diff}
      diffDone={p.diffDone}
      inspected={inspected}
      pinned={pinned !== null}
      customPreview={customPreview}
      selected={p.selected}
      moveSet={p.moveSet}
      attackSet={p.attackSet}
      futureAttackMap={p.futureAttackMap}
      spawnSet={p.spawnSet}
      spellTargetSet={p.spellTargetSet}
      spellSelectedCells={p.spellSelectedCells}
      cycleChain={p.cycleChain}
      cycleClosers={p.cycleClosers}
      extraDefs={DRAG_GHOST_FILTER}
      extraOverlay={dragOverlay}
      gameOver={p.gameOver}
      cellTitle={cellTitle}
      onHoverCell={handleHoverCell}
      onClickCell={click}
      onPointerDownCell={onPointerDownCell}
      onContextMenuCell={contextMenu}
      svgRef={svgRef}
      showReinforcements
      spawnUnit={p.spawnUnit}
      canSpawnReinforcements={p.canSpawnReinforcements}
      stagedBuyCounts={p.stagedBuyCounts}
      onClickReinforcement={p.onClickReinforcement}
      onPointerDownReinforcement={p.onPointerDownReinforcement}
      onContextMenuReinforcement={p.onContextMenuReinforcement}
      onHoverReinforcement={handleHoverReinforcement}
    />
  );
});

/** 60fps SVG drag overlay subscribed only to `DragStore` (legal target rings,
 *  dashed BFS path preview, swap indicator, and floating piece ghost). */
const BoardDragLayer = memo(function BoardDragLayer({
  baseD,
  spec,
  flipped,
  dragStore,
}: {
  baseD: DecodedBoard;
  spec: BoardSpec;
  flipped: boolean;
  dragStore: DragStore;
}) {
  const drag = useSyncExternalStore(dragStore.subscribe, dragStore.getSnapshot);
  if (!drag) return null;
  const cx = (i: number) => (flipped ? spec.svgW - spec.px(i) : spec.px(i));
  const cy = (i: number) => (flipped ? spec.svgH - spec.py(i) : spec.py(i));
  const at = (i: number) => `translate(${cx(i)},${cy(i)})`;

  if (drag.kind === "shop") {
    const ghostCell = encodeCell(drag.side, drag.unit);
    const gx = drag.snapCell !== null ? cx(drag.snapCell) : drag.svgX;
    const gy = drag.snapCell !== null ? cy(drag.snapCell) : drag.svgY;
    return (
      <g pointerEvents="none" className="board-drag-layer">
        {[...drag.spawnSet].map((cell) => {
          const isSnap = drag.snapCell === cell;
          return (
            <g key={`ds${cell}`} transform={at(cell)}>
              <polygon
                points={spec.hexPoints}
                fill={isSnap ? "rgba(74,222,128,0.34)" : "rgba(74,222,128,0.16)"}
                stroke={isSnap ? "#4ade80" : SPAWN}
                strokeWidth={isSnap ? 2.8 : 1.6}
              />
              {!isSnap && <circle r={4.5} fill="rgba(150,230,170,0.95)" />}
            </g>
          );
        })}
        {drag.inBoard && (
          <g transform={`translate(${gx.toFixed(1)},${gy.toFixed(1)}) scale(1.06)`} opacity={0.9} filter="url(#drag-ghost-shadow)">
            <Piece cell={ghostCell} pstate={0} grave={false} showStats={false} def={unitDefFor(baseD, drag.side, drag.unit)} />
          </g>
        )}
      </g>
    );
  }

  // Piece drag: highlights + BFS path + ghost.
  const snap = drag.snapCell;
  const snapIsMove = snap !== null && drag.moveSet.has(snap);
  const snapIsAttack = snap !== null && drag.attackSet.has(snap);
  const snapIsFuture = snap !== null && drag.futureAttackMap.has(snap);
  const snapIsSwap = snap !== null && drag.swapSet.has(snap);
  const futureOrigin = snapIsFuture && snap !== null ? drag.futureAttackMap.get(snap)! : null;
  const movePath =
    snapIsMove && snap !== null
      ? shortestMovePath(baseD, drag.from, snap)
      : snapIsFuture && futureOrigin !== null
        ? shortestMovePath(baseD, drag.from, futureOrigin)
        : snapIsSwap && snap !== null
          ? (() => {
              const cells = baseD.cells.slice();
              cells[snap] = 0;
              return shortestMovePath({ ...baseD, cells }, drag.from, snap);
            })()
          : null;

  return (
    <g pointerEvents="none" className="board-drag-layer">
      {/* Dim lifted origin hex */}
      <polygon transform={at(drag.from)} points={spec.hexPoints} fill="rgba(17,21,27,0.52)" stroke="#f4f4f4" strokeWidth={2} />
      {/* Legal move hexes */}
      {[...drag.moveSet].map((cell) => {
        const isSnap = snap === cell;
        return (
          <g key={`dm${cell}`} transform={at(cell)}>
            {isSnap && <polygon points={spec.hexPoints} fill="rgba(74,222,128,0.22)" stroke="#4ade80" strokeWidth={2.5} />}
            <circle r={isSnap ? 6 : 4.5} fill="rgba(120,220,140,0.92)" />
          </g>
        );
      })}
      {/* Immediate attack enemies (crimson) */}
      {[...drag.attackSet].map((cell) => {
        const isSnap = snap === cell;
        return (
          <polygon
            key={`da${cell}`}
            transform={at(cell)}
            points={spec.hexPoints}
            fill={isSnap ? "rgba(239,107,85,0.34)" : "rgba(239,107,85,0.16)"}
            stroke={ATTACK_NOW}
            strokeWidth={isSnap ? 3 : 2.2}
          />
        );
      })}
      {/* Move-then-attack enemies (amber) */}
      {[...drag.futureAttackMap.keys()].map((cell) => {
        const isSnap = snap === cell;
        return (
          <polygon
            key={`df${cell}`}
            transform={at(cell)}
            points={spec.hexPoints}
            fill={isSnap ? "rgba(245,158,11,0.32)" : "rgba(245,158,11,0.14)"}
            stroke={ATTACK_FUTURE}
            strokeWidth={isSnap ? 3 : 2}
            strokeDasharray={isSnap ? undefined : "4 2.5"}
          />
        );
      })}
      {/* Swappable friendly allies (violet) */}
      {[...drag.swapSet].map((cell) => {
        const isSnap = snap === cell;
        return (
          <g key={`dw${cell}`} transform={at(cell)}>
            <polygon
              points={spec.hexPoints}
              fill={isSnap ? "rgba(192,132,252,0.28)" : "rgba(192,132,252,0.10)"}
              stroke={SWAP_COLOR}
              strokeWidth={isSnap ? 3 : 1.8}
              strokeDasharray={isSnap ? undefined : "3 2.5"}
            />
            <text x={12} y={-10} textAnchor="middle" fontSize={10} fontWeight={700} fill={SWAP_COLOR}>
              ⇄
            </text>
          </g>
        );
      })}
      {/* Live dashed hex-by-hex BFS path preview */}
      {movePath && movePath.length >= 2 && (
        <polyline
          points={movePath.map((c) => `${cx(c).toFixed(1)},${cy(c).toFixed(1)}`).join(" ")}
          fill="none"
          stroke={snapIsSwap ? SWAP_COLOR : snapIsFuture ? ATTACK_FUTURE : TRAIL}
          strokeWidth={3}
          strokeDasharray="5 3.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          opacity={0.95}
        />
      )}
      {/* Waypoint + final strike line for move-then-attack */}
      {snapIsFuture && futureOrigin !== null && snap !== null && (
        <>
          <circle cx={cx(futureOrigin)} cy={cy(futureOrigin)} r={6} fill={ATTACK_FUTURE} opacity={0.92} />
          <line
            x1={cx(futureOrigin)}
            y1={cy(futureOrigin)}
            x2={cx(snap)}
            y2={cy(snap)}
            stroke={ATTACK_NOW}
            strokeWidth={3}
            strokeDasharray="4 2.5"
            strokeLinecap="round"
          />
        </>
      )}
      {/* Direct strike line for immediate attack */}
      {snapIsAttack && snap !== null && (
        <line
          x1={cx(drag.from)}
          y1={cy(drag.from)}
          x2={cx(snap)}
          y2={cy(snap)}
          stroke={ATTACK_NOW}
          strokeWidth={3}
          strokeDasharray="4 2.5"
          strokeLinecap="round"
        />
      )}
      {/* Floating piece ghost following cursor */}
      <g transform={`translate(${drag.svgX.toFixed(1)},${drag.svgY.toFixed(1)}) scale(1.08)`} opacity={0.92} filter="url(#drag-ghost-shadow)">
        <Piece
          cell={drag.cellByte}
          pstate={drag.pstate}
          grave={false}
          showStats={false}
          def={unitDefFor(baseD, pieceSide(drag.cellByte), pieceUnit(drag.cellByte))}
        />
      </g>
    </g>
  );
});

/** Fixed floating cursor pill while dragging a Buy & spawn button toward the board. */
const ShopDragGhost = memo(function ShopDragGhost({
  dragStore,
  board,
}: {
  dragStore: DragStore;
  board: DecodedBoard | null;
}) {
  const drag = useSyncExternalStore(dragStore.subscribe, dragStore.getSnapshot);
  if (!drag || drag.kind !== "shop" || drag.inBoard) return null;
  const resolvedDef = board ? unitDefFor(board, drag.side, drag.unit) : UNITS[drag.unit];
  const labelName = resolvedDef?.name ?? FALLBACK_UNIT_NAMES[drag.unit] ?? `unit ${drag.unit}`;
  const cost = resolvedDef?.cost ?? 0;
  return (
    <div
      className="shop-drag-ghost"
      style={{ transform: `translate(${Math.round(drag.clientX + 12)}px, ${Math.round(drag.clientY - 14)}px)` }}
    >
      <UnitIcon unit={drag.unit} def={resolvedDef} color={SIDE_FILL[drag.side]} size={16} />
      <span>{labelName}</span>
      {drag.needsBuy && <span className="shop-drag-ghost-cost">${cost}</span>}
    </div>
  );
});

/** Fixed-height hex / unit inspector slot in Col 2 (directly below EconomyHud),
 *  subscribed to `InspectStore` so hovering hexes or shop rows never shifts layout
 *  or re-renders `MinionsBoard` / `LatticePanel`. Clean & empty when idle. */
const LiveUnitInspector = memo(function LiveUnitInspector({
  d,
  selected,
  inspectStore,
}: {
  d: DecodedBoard;
  selected: number | null;
  inspectStore: InspectStore;
}) {
  const { hovered, pinned, shopUnit, shopSide } = useSyncExternalStore(inspectStore.subscribe, inspectStore.getSnapshot);
  const inspected = pinned ?? hovered ?? selected;
  return (
    <UnitInspectorCard
      board={d}
      cell={shopUnit != null ? null : inspected}
      templateUnit={shopUnit != null ? { unit: shopUnit, side: shopSide ?? d.side } : null}
      pinned={shopUnit == null && pinned !== null}
      onUnpin={() => inspectStore.setPinned(null)}
      className="unit-inspector--live"
      compact
      hint=""
    />
  );
});

function SealedBidCard({
  bidInput,
  bidMin,
  bidMax,
  submitting,
  onChangeBid,
  onSubmit,
  onCancel,
}: {
  bidInput: string;
  bidMin: number;
  bidMax: number;
  submitting: boolean;
  onChangeBid: (v: string) => void;
  onSubmit: () => void;
  onCancel: () => void;
}) {
  const parsed = Number(bidInput.trim());
  const valid = bidInput.trim() !== "" && Number.isFinite(parsed) && parsed >= bidMin && parsed <= bidMax;
  return (
    <form
      className="panel-card sealed-bid-card"
      onSubmit={(e) => {
        e.preventDefault();
        if (valid && !submitting) onSubmit();
      }}
    >
      <div className="sealed-bid-header">
        <strong style={{ fontSize: "0.86rem" }}>Sealed Bid</strong>
        <span className="badge badge--warn">inspect map, then bid</span>
      </div>
      <div className="sealed-bid-rule">
        Bid Blue&apos;s starting gold. Higher bidder plays Yellow at the average bid.
      </div>
      <div className="sealed-bid-controls">
        <input
          type="number"
          className="sealed-bid-input"
          min={bidMin}
          max={bidMax}
          step={0.5}
          value={bidInput}
          disabled={submitting}
          aria-label="Your sealed bid"
          autoFocus
          onChange={(e) => onChangeBid(e.target.value)}
        />
        <span className={`sealed-bid-preview${valid ? "" : " sealed-bid-preview--invalid"}`}>
          {valid ? formatBidLabel(parsed) : `${bidMin}..+${bidMax}`}
        </span>
        <button type="submit" className="btn btn--sm btn--primary" disabled={!valid || submitting}>
          {submitting ? "Settling…" : "Submit bid"}
        </button>
        <button type="button" className="btn btn--sm" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </form>
  );
}

function SeatPicker({ side, label, seat, onChange }: { side: 0 | 1; label: string; seat: Seat; onChange: (s: Seat) => void }) {
  return (
    <label className="seat-picker" title={`${label} seat`}>
      <span className="seat-dot" style={{ background: SIDE_FILL[side] }} aria-hidden />
      <select
        value={seat}
        onChange={(e) => {
          onChange(e.target.value as Seat);
          e.currentTarget.blur();
        }}
        aria-label={`${label} seat`}
      >
        {(Object.keys(SEAT_LABELS) as Seat[]).map((s) => (
          <option key={s} value={s}>
            {SEAT_LABELS[s]}
          </option>
        ))}
      </select>
    </label>
  );
}
