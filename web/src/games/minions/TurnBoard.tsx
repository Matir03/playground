/** A position with a turn drawn on it: moves as arrows, attacks as dashed red
 * arrows, spawns as green rings, plus (optionally) what changed since a
 * previous position, an enemy threat overlay, a per-cell heatmap, and a hover
 * / click hex inspector. Shared by the training-data explorer, the lattice
 * panel, recordings and trees, so a turn reads the same everywhere.
 *
 * Self-contained: the board size (7×7 or 10×10) is read off the payload at
 * runtime through `boardModel.ts`, and nothing is imported from `Board.tsx`.
 * Labels are parsed by `turnLabels.ts` (every format the engine prints).
 */

import {
  memo,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
  type MutableRefObject,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { useShortcuts } from "../../lib/shortcuts";
import {
  type BoardSize,
  type BoardSpec,
  type DecodedBoard,
  HEX_R,
  canAttackPiece,
  damageOn,
  decodeBoard,
  effectiveUnitStatsAt,
  encodeCell,
  getBoardSpec,
  hasAttacked,
  hasMoved,
  isExhausted,
  moveTargets,
  pieceSide,
  pieceUnit,
  remainingHpAt,
  spawnCells,
  summarizeBoard,
  threatCells,
  unitDefFor,
} from "./boardModel";
import { diffPositions, type PositionDiff } from "./diff";
import { EconomyHud, UnitInspectorCard, VariantBadge } from "./InspectorHud";
import { TERRAINS, type TerrainId, type UnitDur, durationBadgesOf } from "./spells";
import { marksOf, type Marks } from "./turnLabels";
import { HexStatsOverlay, UnitGlyph, roundedHexPath } from "./unitArt";
import { SIDE_FILL, SIDE_NAME, UNITS, type UnitDef } from "./units";

/** Backwards compatibility: `marksOf` / `Marks` used to live here. */
export { marksOf, type Marks } from "./turnLabels";

/** The engine's cell name (`map::cell_name`, 0-based: `a0`..`g6` / `j9`). */
export const cellName = (i: number, n: BoardSize = 7): string => getBoardSpec(n).cellName(i);

// ── shared board palette (single source of truth for live & preview boards) ──

export const BOARD_COLORS = {
  bg: "#20242b",
  cellFill: "#333942",
  cellStroke: "#161a20",
  graveFill: "#4a4438",
  graveRing: "#c8b06a",
  graveGlyph: "#9a8f74",
  waterFill: "#14354c",
  waterRing: "#38bdf8",
  waterGlyph: "#60b6e8",
  waterSpawnFill: "#1a5659",
  spawnFill: "#2f5c3a",
  /** Movement arrows & diff trails (unified cyan across live & preview boards). */
  move: "#22d3ee",
  trail: "#22d3ee",
  /** Immediate attack arrows & threat outlines (unified crimson-coral). */
  attack: "#ef6b55",
  /** Move-then-attack reachability (amber). */
  attackFuture: "#f59e0b",
  /** Killed markers & lethal necromancer pulse. */
  kill: "#ef4444",
  /** Spawn highlights & empty-cell planned spawn markers. */
  spawn: "#7CFC9A",
  /** Unsummoned markers. */
  unsummon: "#c58bff",
  /** Exiled friendly minion markers (amber-orange, distinct from crimson kill & violet unsummon). */
  exile: "#fb923c",
  /** Swappable friendly ally highlights. */
  swap: "#c084fc",
  /** Highlighted candidate label (e.g. hovered Tier-2 commitment): gold. */
  hl: "#ffcc33",
  selectedStroke: "#f4f4f4",
  hoverStroke: "#e6ebf2",
  pinStroke: "#93c5fd",
  coordText: "#aab2bf",
} as const;

const SIDE_INK = ["#4a3506", "#ffffff"] as const;
const GRAVE_RING = BOARD_COLORS.graveRing;

type HeadKind = "move" | "attack" | "hl" | "trail" | "cycle";
const HEAD_COLOR: Record<HeadKind, string> = {
  move: BOARD_COLORS.move,
  attack: BOARD_COLORS.attack,
  hl: BOARD_COLORS.hl,
  trail: BOARD_COLORS.trail,
  cycle: BOARD_COLORS.swap,
};
type HeadIds = Record<HeadKind, string>;

// ── Unit Icons (physical-token-inspired SVGs) ───────────────────────────────

/** Crisp vector icon for any Minions unit (classic 0..5 + Wave-3+ arb24 slots). */
export function UnitIcon({ unit, def, color, size = 16 }: { unit: number; def?: UnitDef | null; color: string; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="-12 -12 24 24"
      aria-hidden
      style={{ display: "inline-block", verticalAlign: "middle", flex: "0 0 auto" }}
    >
      <UnitGlyph unit={unit} def={def} color={color} cutout="#181c24" scale={1} />
    </svg>
  );
}

// ── Piece ───────────────────────────────────────────────────────────────────

export interface PieceProps {
  /** Cell byte (`1 + unit + 6*side` or extended `0x80` tagged), non-zero. */
  cell: number;
  /** pstate byte (moved / attacked / exhausted bits, damage). */
  pstate: number;
  /** Optional unit definition (v5+ variable roster or specialized necromancer). */
  def?: UnitDef | null;
  /** Active EOT duration record on this cell (Shield, Protection, ImpendingDoom, etc.). */
  dur?: UnitDur | null;
  /** Exact damage override (`dmgHi` in v8). */
  dmgOverride?: number;
  /** Effective attack string override when modified by spells. */
  effAttack?: string;
  /** Effective defense override when modified by spells. */
  effDefense?: number;
  /** Standing on a graveyard: draws the upper-left † medallion. */
  grave?: boolean;
  /** Spawned on the compared turn (post-turn reminder when `exhausted` was cleared at turn end). */
  spawned?: boolean;
  /** Overlay physical-token-style stats (cost/rebate, speed+type, spawn, atk+def) on the hex. */
  showStats?: boolean;
  /** Necromancer is under lethal threat: draws an always-visible pulsing red `!` check warning badge. */
  lethal?: boolean;
  /** Hex radius it is drawn in (defaults to the board's). */
  r?: number;
}

export const Piece = memo(function Piece({
  cell,
  pstate,
  def: givenDef,
  dur,
  dmgOverride,
  effAttack,
  effDefense,
  grave = false,
  spawned = false,
  showStats = false,
  lethal = false,
  r = HEX_R,
}: PieceProps) {
  const clipId = useId();
  const side = pieceSide(cell);
  const unit = pieceUnit(cell);
  const def = givenDef ?? UNITS[unit];
  if (!def || side > 1) return null;
  const dmg = dmgOverride ?? ((pstate >> 3) & 7);
  const exhausted = isExhausted(pstate);
  const attacked = !exhausted && hasAttacked(pstate);
  const movedOnly = !exhausted && !attacked && hasMoved(pstate);
  const spawnReminder = !exhausted && !attacked && !movedOnly && spawned;
  const lumberDone = movedOnly && def.lumbering;
  const opacity = exhausted ? 0.54 : attacked ? 0.62 : lumberDone ? 0.76 : movedOnly ? 0.94 : 1;

  const tileR = Math.max(8, r - 2.6);
  const s = tileR / 18.4;
  const tilePath = roundedHexPath(tileR, 1.8 * s);
  const outerPath = roundedHexPath(tileR + 1.6 * s, 2.2 * s);

  const ringStroke =
    exhausted || spawnReminder
      ? "#34d399"
      : attacked
        ? "#f87171"
        : movedOnly
          ? "#38bdf8"
          : "rgba(15,20,28,0.45)";
  const ringWidth = exhausted || spawnReminder || attacked || movedOnly ? 1.9 * s : 0.9 * s;
  const ringDash = exhausted || spawnReminder ? "2.2 2.2" : attacked ? "3.6 2" : movedOnly ? "4.8 2.2" : undefined;

  const tileFill = SIDE_FILL[side];
  const glyphInk = SIDE_INK[side];
  const glyphScale = (showStats ? (unit === 0 ? 0.80 : 0.84) : unit === 0 ? 0.98 : 1.04) * s;
  const glyphY = (showStats ? (def.cost > 0 ? 0.0 : -1.2) : unit === 0 ? 0.8 : 0) * s;
  const showLethal = !!def.necromancer && lethal;
  const hasStateRing = exhausted || spawnReminder || attacked || movedOnly;
  const durBadges = dur ? durationBadgesOf(dur) : [];
  const totalWard = (def.ward ?? 0) + (dur?.wardBonus ?? 0);
  const hasDoom = durBadges.some((b) => b.tone === "doom");

  return (
    <g style={{ pointerEvents: "none" }}>
      <defs>
        <clipPath id={clipId}>
          <path d={tilePath} />
        </clipPath>
      </defs>
      {/* Dim only the token interior when spent/exhausted so status border and corner badges stay razor-sharp */}
      <g opacity={opacity}>
        <path
          d={tilePath}
          fill={tileFill}
          stroke={hasStateRing ? "none" : ringStroke}
          strokeWidth={hasStateRing ? 0 : ringWidth}
          strokeLinejoin="round"
        />
        <g clipPath={`url(#${clipId})`}>
          <UnitGlyph unit={unit} def={def} color={glyphInk} cutout={tileFill} scale={glyphScale} y={glyphY} />
          {showStats && <HexStatsOverlay def={def} tileR={tileR} effAttack={effAttack} effDefense={effDefense} />}
        </g>
      </g>

      {/* Crisp full-contrast action-status hex border (moved = cyan dashed, attacked = red dashed, spawned = emerald dotted) */}
      {hasStateRing && (
        <path
          d={tilePath}
          fill="none"
          stroke={ringStroke}
          strokeWidth={ringWidth}
          strokeDasharray={ringDash}
          strokeLinejoin="round"
        />
      )}

      {/* Subtle doom rim when targeted by Impending Doom */}
      {hasDoom && !showLethal && (
        <path d={outerPath} fill="none" stroke="#ef4444" strokeWidth={1.6 * s} strokeDasharray="3 2" opacity={0.9} />
      )}

      {/* Pulsing red outer check rim (rendered behind corner medallions so it never slices across †, -dmg, or status pips) */}
      {showLethal && (
        <path d={outerPath} fill="none" stroke="#ef4444" strokeWidth={2.0 * s}>
          <animate attributeName="opacity" values="0.95;0.18;0.95" dur="1.15s" repeatCount="indefinite" />
        </path>
      )}

      {/* State corner pip on upper-right sloped edge */}
      {movedOnly && (
        <circle cx={10.6 * s} cy={-9.8 * s} r={2.9 * s} fill="#38bdf8" stroke="#151921" strokeWidth={0.95 * s} />
      )}
      {attacked && (
        <circle cx={10.6 * s} cy={-9.8 * s} r={2.9 * s} fill="#f87171" stroke="#151921" strokeWidth={0.95 * s} />
      )}
      {(exhausted || spawnReminder) && (
        <g transform={`translate(${10.4 * s},${-9.6 * s})`}>
          <circle r={3.7 * s} fill="#10b981" stroke="#151921" strokeWidth={0.95 * s} />
          <text textAnchor="middle" dy="0.35em" fontSize={6.8 * s} fontWeight={800} fill="#0b1218">
            +
          </text>
        </g>
      )}

      {/* Native/bonus Ward pip on top-center when unit has Ward >= 1 (and not obscured by stats top band) */}
      {totalWard > 0 && r >= 14 && (
        <g transform={`translate(0,${-14.2 * s})`}>
          <rect
            x={-6.4 * s}
            y={-3.1 * s}
            width={12.8 * s}
            height={6.2 * s}
            rx={2.5 * s}
            fill="#1e3a5f"
            stroke="#60a5fa"
            strokeWidth={0.75 * s}
          />
          <text textAnchor="middle" dy="0.35em" fontSize={4.6 * s} fontWeight={800} fill="#bae6fd">
            W{totalWard}
          </text>
        </g>
      )}

      {/* Compact EOT duration & banner badges along bottom-left edge (up to 2 pills + overflow) */}
      {durBadges.length > 0 && r >= 14 && (
        <g transform={`translate(${-9.4 * s},${9.6 * s})`}>
          {durBadges.slice(0, 2).map((b, idx) => (
            <g key={b.key} transform={`translate(${(idx * 10.2) * s},0)`}>
              <rect
                x={-4.8 * s}
                y={-3.2 * s}
                width={9.6 * s}
                height={6.4 * s}
                rx={2.2 * s}
                fill="#111827"
                stroke={b.color}
                strokeWidth={0.85 * s}
              />
              <text textAnchor="middle" dy="0.36em" fontSize={4.0 * s} fontWeight={800} fill={b.color}>
                {b.short}
              </text>
            </g>
          ))}
          {durBadges.length > 2 && (
            <g transform={`translate(${19.2 * s},0)`}>
              <circle r={2.8 * s} fill="#111827" stroke="#e2e8f0" strokeWidth={0.7 * s} />
              <text textAnchor="middle" dy="0.36em" fontSize={3.8 * s} fontWeight={800} fill="#f8fafc">
                +{durBadges.length - 2}
              </text>
            </g>
          )}
        </g>
      )}

      {/* Damage badge on lower-right sloped edge */}
      {dmg > 0 && (
        <g transform={`translate(${(showStats ? 10.4 : 10.0) * s},${(showStats ? 9.5 : 9.2) * s})`}>
          <circle r={(showStats ? 3.8 : 4.5) * s} fill="#c0392b" stroke="#151921" strokeWidth={0.85 * s} />
          <text textAnchor="middle" dy="0.35em" fontSize={(dmg >= 10 ? 4.8 : showStats ? 5.6 : 6.5) * s} fontWeight={800} fill="#fff">
            -{dmg}
          </text>
        </g>
      )}

      {/* Orthogonal graveyard marker */}
      {grave && (
        <g transform={`translate(${-10.2 * s},${(showLethal ? 9.6 : -9.5) * s})`}>
          <circle r={3.9 * s} fill="#242019" stroke={GRAVE_RING} strokeWidth={1.0 * s} />
          <text textAnchor="middle" dy="0.36em" fontSize={6.6 * s} fontWeight={800} fill={GRAVE_RING}>
            †
          </text>
        </g>
      )}

      {/* Always-visible pulsing red '!' check warning badge on a Necromancer in lethal danger */}
      {showLethal && (
        <g transform={`translate(${-9.6 * s},${-9.0 * s})`}>
          <circle r={4.6 * s} fill="#ef4444" opacity={0.65}>
            <animate attributeName="r" values={`${4.5 * s};${6.8 * s};${4.5 * s}`} dur="1.15s" repeatCount="indefinite" />
            <animate attributeName="opacity" values="0.7;0;0.7" dur="1.15s" repeatCount="indefinite" />
          </circle>
          <circle r={4.6 * s} fill="#dc2626" stroke="#11151b" strokeWidth={1.05 * s}>
            <animate attributeName="fill" values="#dc2626;#ef4444;#dc2626" dur="1.15s" repeatCount="indefinite" />
          </circle>
          <text textAnchor="middle" dy="0.36em" fontSize={7.4 * s} fontWeight={900} fill="#ffffff">
            !
          </text>
        </g>
      )}
    </g>
  );
});

// ── layers ──────────────────────────────────────────────────────────────────

function BoardArrow({
  x1,
  y1,
  x2,
  y2,
  color,
  head,
  dash,
  width = 2.2,
  opacity = 0.95,
}: {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  color: string;
  head: string;
  dash?: string;
  width?: number;
  opacity?: number;
}) {
  const len = Math.hypot(x2 - x1, y2 - y1) || 1;
  const k = (len - 9) / len;
  return (
    <line
      x1={x1}
      y1={y1}
      x2={x1 + (x2 - x1) * k}
      y2={y1 + (y2 - y1) * k}
      stroke={color}
      strokeWidth={width}
      strokeDasharray={dash}
      markerEnd={`url(#${head})`}
      opacity={opacity}
    />
  );
}

function MarksLayer({
  spec,
  cells,
  m,
  hl,
  heads,
  cx,
  cy,
}: {
  spec: BoardSpec;
  cells: Uint8Array;
  m: Marks;
  hl?: boolean;
  heads: HeadIds;
  cx: (i: number) => number;
  cy: (i: number) => number;
}) {
  const c = (x: string) => (hl ? BOARD_COLORS.hl : x);
  const at = (i: number) => `translate(${cx(i)},${cy(i)})`;
  return (
    <g pointerEvents="none">
      {m.moves.map(([a, b], k) => (
        <BoardArrow
          key={`m${k}`}
          x1={cx(a)}
          y1={cy(a)}
          x2={cx(b)}
          y2={cy(b)}
          color={c(BOARD_COLORS.move)}
          head={hl ? heads.hl : heads.move}
          dash="4 3"
          width={hl ? 2.6 : 2.2}
        />
      ))}
      {m.attacks.map(([a, b], k) => (
        <BoardArrow
          key={`a${k}`}
          x1={cx(a)}
          y1={cy(a)}
          x2={cx(b)}
          y2={cy(b)}
          color={c(BOARD_COLORS.attack)}
          head={hl ? heads.hl : heads.attack}
          dash="4 2.5"
          width={hl ? 2.8 : 2.5}
        />
      ))}
      {/* Planned spawns: draw hex-aligned indicator ONLY on empty hexes (never collide over an occupied piece). */}
      {m.spawns
        .filter(([i]) => cells[i] === 0)
        .map(([i, u], k) => (
          <g key={`s${k}`} transform={at(i)}>
            <polygon
              points={spec.hexPoints}
              transform="scale(0.84)"
              fill={hl ? "rgba(255,204,51,0.16)" : "rgba(124,252,154,0.14)"}
              stroke={c(BOARD_COLORS.spawn)}
              strokeWidth={2.2}
            />
            <text textAnchor="middle" dy="0.35em" fontSize={10.5} fontWeight={700} fill={c(BOARD_COLORS.spawn)}>
              +{u}
            </text>
          </g>
        ))}
      {m.holds.map((i, k) => (
        <polygon
          key={`h${k}`}
          transform={`${at(i)} scale(0.92)`}
          points={spec.hexPoints}
          fill="none"
          stroke={c(BOARD_COLORS.move)}
          strokeWidth={1.6}
          strokeDasharray="3 2"
        />
      ))}
      {/* Kills: draw center X only on empty hexes; on occupied hexes only highlight hex rim when `hl` is active. */}
      {m.kills.map((i, k) =>
        cells[i] === 0 ? (
          <g key={`k${k}`} transform={at(i)} stroke={c(BOARD_COLORS.kill)} strokeLinecap="round" opacity={0.95}>
            <circle r={12} fill="none" strokeWidth={1.8} />
            <line x1={-6} y1={-6} x2={6} y2={6} strokeWidth={2.6} />
            <line x1={-6} y1={6} x2={6} y2={-6} strokeWidth={2.6} />
          </g>
        ) : hl ? (
          <polygon
            key={`k${k}`}
            transform={at(i)}
            points={spec.hexPoints}
            fill="none"
            stroke={BOARD_COLORS.hl}
            strokeWidth={2.5}
          />
        ) : null,
      )}
      {/* Unsummons: draw dashed circle only on empty hexes; on occupied hexes only highlight hex rim when `hl` is active. */}
      {m.unsummons.map((i, k) =>
        cells[i] === 0 ? (
          <circle
            key={`u${k}`}
            transform={at(i)}
            r={12}
            fill="none"
            stroke={c(BOARD_COLORS.unsummon)}
            strokeWidth={2}
            strokeDasharray="4 2.5"
          />
        ) : hl ? (
          <polygon
            key={`u${k}`}
            transform={at(i)}
            points={spec.hexPoints}
            fill="none"
            stroke={BOARD_COLORS.hl}
            strokeWidth={2.5}
            strokeDasharray="4 2.5"
          />
        ) : null,
      )}
      {/* Exiles: dashed hex ring + ✕ on empty hexes; dashed rim on occupied hexes when `hl` is active. */}
      {m.exiles.map((i, k) =>
        cells[i] === 0 ? (
          <g key={`x${k}`} transform={at(i)} opacity={0.95}>
            <polygon
              points={spec.hexPoints}
              transform="scale(0.84)"
              fill={hl ? "rgba(255,204,51,0.12)" : "rgba(251,146,60,0.12)"}
              stroke={c(BOARD_COLORS.exile)}
              strokeWidth={2}
              strokeDasharray="4 2.5"
            />
            <text textAnchor="middle" dy="0.35em" fontSize={12} fontWeight={700} fill={c(BOARD_COLORS.exile)}>
              ✕
            </text>
          </g>
        ) : hl ? (
          <polygon
            key={`x${k}`}
            transform={at(i)}
            points={spec.hexPoints}
            fill="none"
            stroke={BOARD_COLORS.hl}
            strokeWidth={2.5}
            strokeDasharray="4 2.5"
          />
        ) : null,
      )}
      {m.spares.map((i, k) => (
        <polygon
          key={`p${k}`}
          transform={`${at(i)} scale(0.92)`}
          points={spec.hexPoints}
          fill="none"
          stroke={c("#9aa0a6")}
          strokeWidth={1.3}
          strokeDasharray="1.5 3"
        />
      ))}
      {m.noSpawns
        .filter((i) => cells[i] === 0)
        .map((i, k) => (
          <text key={`n${k}`} transform={at(i)} textAnchor="middle" dy="0.35em" fontSize={14} fill={c("#9aa0a6")}>
            ∅
          </text>
        ))}
      {m.spellArrows?.map((sa, k) => (
        <BoardArrow
          key={`sa${k}`}
          x1={cx(sa.from)}
          y1={cy(sa.from)}
          x2={cx(sa.to)}
          y2={cy(sa.to)}
          color={c("#c084fc")}
          head={hl ? heads.hl : heads.cycle}
          dash="3 2.5"
          width={hl ? 2.6 : 2.1}
        />
      ))}
      {m.terrainPlacements?.map((tp, k) => (
        <BoardArrow
          key={`tp${k}`}
          x1={cx(tp.from)}
          y1={cy(tp.from)}
          x2={cx(tp.to)}
          y2={cy(tp.to)}
          color={c("#2dd4bf")}
          head={hl ? heads.hl : heads.move}
          dash="2.5 2.5"
          width={hl ? 2.5 : 2.0}
        />
      ))}
      {m.spellTargets?.map((st, k) => (
        <polygon
          key={`st${k}`}
          transform={`${at(st.cell)} scale(0.9)`}
          points={spec.hexPoints}
          fill={hl ? "rgba(255,204,51,0.14)" : "rgba(192,132,252,0.14)"}
          stroke={c("#c084fc")}
          strokeWidth={1.9}
          strokeDasharray="3.5 2"
        />
      ))}
    </g>
  );
}

/** Shared diff overlay used by both the live board and preview boards.
 *  Keeps overlays orthogonal to Piece's own status rim, † graveyard badge,
 *  + spawn badge (handled via `<Piece spawned />`), and -dmg badge:
 *   - movement trails show where pieces walked in unified cyan (`BOARD_COLORS.move`);
 *   - killed/unsummoned markers only show on still-empty cells (never on occupied
 *     hexes, and omitted when `diffDone` is set on a completed live turn). */
function DiffLayer({
  board,
  spec,
  cells,
  diff,
  diffDone = false,
  marks,
  heads,
  cx,
  cy,
}: {
  board?: DecodedBoard;
  spec: BoardSpec;
  cells: Uint8Array;
  diff: PositionDiff;
  diffDone?: boolean;
  marks?: Marks | null;
  heads: HeadIds;
  cx: (i: number) => number;
  cy: (i: number) => number;
}) {
  const at = (i: number) => `translate(${cx(i)},${cy(i)})`;
  const labelled = new Set((marks?.moves ?? []).map(([a, b]) => `${a}-${b}`));
  return (
    <g pointerEvents="none">
      {[...diff.movedFrom.entries()]
        .filter(([a, b]) => !labelled.has(`${a}-${b}`))
        .map(([a, b]) => (
          <BoardArrow
            key={`t${a}`}
            x1={cx(a)}
            y1={cy(a)}
            x2={cx(b)}
            y2={cy(b)}
            color={BOARD_COLORS.trail}
            head={heads.trail}
            dash="4 3"
            width={2.2}
          />
        ))}
      {!diffDone &&
        [...diff.killed.keys()]
          .filter((i) => cells[i] === 0)
          .map((i) => (
            <g key={`k${i}`} transform={at(i)} stroke={BOARD_COLORS.kill} strokeLinecap="round" opacity={0.95}>
              <circle r={12} fill="none" strokeWidth={1.8} />
              <line x1={-6} y1={-6} x2={6} y2={6} strokeWidth={2.6} />
              <line x1={-6} y1={6} x2={6} y2={-6} strokeWidth={2.6} />
            </g>
          ))}
      {!diffDone &&
        [...diff.unsummoned.keys()]
          .filter((i) => cells[i] === 0)
          .map((i) => (
            <circle
              key={`u${i}`}
              transform={at(i)}
              r={12}
              fill="none"
              stroke={BOARD_COLORS.unsummon}
              strokeWidth={2}
              strokeDasharray="4 2.5"
            />
          ))}
      {!diffDone &&
        [...diff.exiled.entries()]
          .filter(([i]) => cells[i] === 0)
          .map(([i, p]) => {
            const unitName = board ? unitDefFor(board, p.side, p.unit).name : (UNITS[p.unit]?.name ?? `Unit ${p.unit}`);
            return (
              <g key={`x${i}`} transform={at(i)} opacity={0.92}>
                <title>{`Exiled ${unitName} ($0 rebate)`}</title>
                <polygon
                  points={spec.hexPoints}
                  transform="scale(0.84)"
                  fill="rgba(251,146,60,0.10)"
                  stroke={BOARD_COLORS.exile}
                  strokeWidth={1.9}
                  strokeDasharray="4 2.5"
                />
                <text textAnchor="middle" y={-2.5} fontSize={11} fontWeight={700} fill={BOARD_COLORS.exile}>
                  ✕
                </text>
                <text textAnchor="middle" y={8.5} fontSize={6.5} fontWeight={600} fill={BOARD_COLORS.exile} opacity={0.92}>
                  exiled
                </text>
              </g>
            );
          })}
    </g>
  );
}

// ── helpers ─────────────────────────────────────────────────────────────────

export type TurnBoardPos = string | Uint8Array | DecodedBoard;

const isDecoded = (p: TurnBoardPos): p is DecodedBoard => typeof p === "object" && !(p instanceof Uint8Array);

function decodePos(p: TurnBoardPos | null | undefined): { board: DecodedBoard | null; error: string | null } {
  if (p == null) return { board: null, error: null };
  if (isDecoded(p)) return { board: p, error: null };
  try {
    return { board: decodeBoard(p), error: null };
  } catch (e) {
    return { board: null, error: e instanceof Error ? e.message : String(e) };
  }
}

const labelKey = (l?: string | string[]) => (typeof l === "string" ? l : (l ?? []).join("\u0001"));

function hexTooltip(d: DecodedBoard, i: number, diff?: PositionDiff | null, diffDone?: boolean): string {
  const parts = [d.spec.cellName(i)];
  const c = d.cells[i];
  if (c) {
    const eff = effectiveUnitStatsAt(d, i);
    const u = eff?.base ?? unitDefFor(d, pieceSide(c), pieceUnit(c));
    const maxHp = eff?.defense ?? u.defense;
    parts.push(`${SIDE_NAME[pieceSide(c)]} ${u.name} (${remainingHpAt(d, i)}/${maxHp} hp)`);
    if (eff?.dur) {
      const badges = durationBadgesOf(eff.dur);
      if (badges.length > 0) parts.push(`[${badges.map((b) => b.label).join(", ")}]`);
    }
  } else {
    parts.push("empty");
    const ex = !diffDone ? diff?.exiled.get(i) : undefined;
    if (ex) parts.push(`Exiled ${unitDefFor(d, ex.side, ex.unit).name} ($0 rebate)`);
  }
  if (d.isGraveyard[i]) parts.push("graveyard");
  if (d.isWater[i]) parts.push("water (flyers only)");
  const terr = d.spells?.terrainAt[i] ?? null;
  if (terr !== null) {
    const tInfo = TERRAINS[terr];
    parts.push(`${tInfo.name} (${tInfo.rule})`);
  }
  const blkOwner = d.spells?.blockades.get(i);
  if (blkOwner !== undefined) {
    parts.push(`Blockade (${SIDE_NAME[blkOwner]})`);
  }
  return parts.join(" · ");
}

const heatFill = (v: number) => {
  const t = Math.max(0, Math.min(1, v));
  return `hsla(${(1 - t) * 210 + t * 20}, 90%, 55%, ${0.12 + 0.5 * t})`;
};

// ── On-board corner reinforcements layout ───────────────────────────────────

export interface CornerReinfMetrics {
  pad: number;
  hdrH: number;
  hdrGap: number;
  itemW: number;
  itemH: number;
  gapX: number;
  gapY: number;
  tokenR: number;
  rx: number;
  countFont: number;
  countX: number;
  hdrFont: number;
  dotR: number;
}

export interface CornerReinfChipLayout {
  unit: number;
  slot: number;
  count: number;
  row: 0 | 1;
  col: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CornerReinfGroupLayout {
  corner: "tl" | "br";
  side: 0 | 1;
  header: {
    x: number;
    y: number;
    height: number;
    midY: number;
    dotX: number;
    textX: number;
    anchor: "start" | "end";
  };
  emptyPos: {
    x: number;
    y: number;
    anchor: "start" | "end";
  };
  chips: CornerReinfChipLayout[];
}

export interface CornerReinforcementsLayout {
  metrics: CornerReinfMetrics;
  corners: [CornerReinfGroupLayout, CornerReinfGroupLayout];
}

/** Board-size-scaled chip & header metrics for the two empty triangular corners
 *  of the tilted hex board (zero overlap against all hex polygons on both 7×7 and 10×10). */
export function cornerReinforcementMetrics(n: BoardSize): CornerReinfMetrics {
  if (n === 10) {
    return {
      pad: 8,
      hdrH: 13,
      hdrGap: 4,
      itemW: 58,
      itemH: 32,
      gapX: 5,
      gapY: 5,
      tokenR: 16.5,
      rx: 7,
      countFont: 11.5,
      countX: 33.5,
      hdrFont: 8.5,
      dotR: 3.0,
    };
  }
  return {
    pad: 6,
    hdrH: 10,
    hdrGap: 3,
    itemW: 41,
    itemH: 22,
    gapX: 3.5,
    gapY: 3.5,
    tokenR: 12.2,
    rx: 5,
    countFont: 8.5,
    countX: 24.5,
    hdrFont: 7.0,
    dotR: 2.5,
  };
}

/** Pure 3 + 2 right-triangle packing layout for both sides' corner reinforcements.
 *  TL renders Blue (normal) / Yellow (flipped); BR renders Yellow (normal) / Blue (flipped). */
export function computeCornerReinforcementsLayout(
  spec: BoardSpec,
  flipped: boolean,
  reinforcements: readonly [readonly number[], readonly number[]],
): CornerReinforcementsLayout {
  const m = cornerReinforcementMetrics(spec.n);
  const { pad, hdrH, hdrGap, itemW, itemH, gapX, gapY } = m;
  const xRight = spec.svgW - pad;

  const buildCorner = (corner: "tl" | "br"): CornerReinfGroupLayout => {
    const side: 0 | 1 = corner === "tl" ? (flipped ? 0 : 1) : flipped ? 1 : 0;
    const counts = reinforcements[side];
    const present: { unit: number; slot: number; count: number }[] = [];
    for (let slot = 0; slot < counts.length; slot++) {
      const count = counts[slot] ?? 0;
      if (count > 0) present.push({ unit: slot + 1, slot, count });
    }

    const row0Items = present.slice(0, 3);
    const row1Items = present.slice(3, 5);
    const chips: CornerReinfChipLayout[] = [];

    if (corner === "tl") {
      const hdrY = pad;
      const midY = hdrY + hdrH / 2;
      const row0Y = pad + hdrH + hdrGap;
      const row1Y = row0Y + itemH + gapY;

      row0Items.forEach((it, col) => {
        chips.push({
          unit: it.unit,
          slot: it.slot,
          count: it.count,
          row: 0,
          col,
          x: pad + col * (itemW + gapX),
          y: row0Y,
          width: itemW,
          height: itemH,
        });
      });
      row1Items.forEach((it, col) => {
        chips.push({
          unit: it.unit,
          slot: it.slot,
          count: it.count,
          row: 1,
          col,
          x: pad + col * (itemW + gapX),
          y: row1Y,
          width: itemW,
          height: itemH,
        });
      });

      return {
        corner,
        side,
        header: {
          x: pad,
          y: hdrY,
          height: hdrH,
          midY,
          dotX: pad + 3.2,
          textX: pad + 8,
          anchor: "start",
        },
        emptyPos: {
          x: pad,
          y: row0Y + itemH / 2,
          anchor: "start",
        },
        chips,
      };
    }

    // Bottom-right ("br"): right-aligned L→R, header fixed along bottom edge.
    const hdrY = spec.svgH - pad - hdrH;
    const midY = hdrY + hdrH / 2;
    const row0Y = hdrY - hdrGap - itemH;
    const row1Y = row0Y - gapY - itemH;

    const placeRightAligned = (items: typeof present, row: 0 | 1, y: number) => {
      if (items.length === 0) return;
      const rowW = items.length * itemW + (items.length - 1) * gapX;
      const startX = xRight - rowW;
      items.forEach((it, col) => {
        chips.push({
          unit: it.unit,
          slot: it.slot,
          count: it.count,
          row,
          col,
          x: startX + col * (itemW + gapX),
          y,
          width: itemW,
          height: itemH,
        });
      });
    };

    placeRightAligned(row0Items, 0, row0Y);
    placeRightAligned(row1Items, 1, row1Y);

    return {
      corner,
      side,
      header: {
        x: xRight,
        y: hdrY,
        height: hdrH,
        midY,
        dotX: xRight - 3.2,
        textX: xRight - 8,
        anchor: "end",
      },
      emptyPos: {
        x: xRight,
        y: row0Y + itemH / 2,
        anchor: "end",
      },
      chips,
    };
  };

  return {
    metrics: m,
    corners: [buildCorner("tl"), buildCorner("br")],
  };
}

// ── HexBoard (unified board SVG shared by live BoardView & TurnBoard) ───────

export interface HexBoardProps {
  board: DecodedBoard;
  /** `"live"` uses `.minions-board-svg` viewport sizing; `"preview"` fills its container width. */
  variant?: "live" | "preview";
  /** Rotate board 180° while keeping pieces, icons, text, and stats upright. */
  flipped?: boolean;
  /** Overlay physical-token stats on pieces. */
  showStats?: boolean;
  /** Cell coordinates on every hex. */
  coords?: boolean;
  /** Active side to move (0 yellow, 1 blue) for subtle ambient board border glow. */
  ambientSide?: number | null;
  /** Whether each side's necromancer faces lethal threat (`[yellow, blue]`). */
  necroLethal?: [boolean, boolean];
  /** Show enemy threat overlay for this attacking side (0 or 1), or null when off. */
  threatSide?: number | null;
  /** Show spawnable cells for the side to move. */
  showSpawns?: boolean;
  /** Optional per-cell heatmap values in 0..1 (TurnBoard aux). */
  aux?: number[];
  /** Optional aux hex-control tint (`rgb` like `"234,179,8"`). */
  control?: { values: number[]; rgb: string } | null;
  /** Position diff arrows & empty-cell kill/unsummon markers. */
  diff?: PositionDiff | null;
  /** Suppress empty-cell kill/unsummon markers after turn completion (live board). */
  diffDone?: boolean;
  /** Parsed turn / commitment marks. */
  marks?: Marks | null;
  /** Parsed highlighted candidate marks drawn on top in gold. */
  hlMarks?: Marks | null;
  /** Currently inspected cell (hovered / pinned / selected) for outline & unit preview. */
  inspected?: number | null;
  /** Whether `inspected` is pinned (blue outline) vs hovered (light outline). */
  pinned?: boolean;
  /** Render the default two-tone threat + move preview for `inspected` (ignored if `customPreview` is set). */
  showUnitPreview?: boolean;
  /** Optional custom preview layer (e.g. live board BFS path preview while a unit is selected). */
  customPreview?: ReactNode;
  /** Live-play interactive selection & action sets (omitted in read-only preview boards). */
  selected?: number | null;
  moveSet?: Set<number>;
  attackSet?: Set<number>;
  futureAttackMap?: Map<number, number>;
  spawnSet?: Set<number>;
  /** Legal target hexes for an active interactive spell cast. */
  spellTargetSet?: ReadonlySet<number>;
  /** Already-picked anchor/first-target cells during multi-target spell casting. */
  spellSelectedCells?: readonly number[];
  /** Active successive-selection cycle chain (`length >= 2` shows subtle chain visuals). */
  cycleChain?: readonly number[];
  /** Closeable earlier chain cells mapped to the exact cycle clicking them executes. */
  cycleClosers?: ReadonlyMap<number, readonly number[]>;
  /** Extra SVG `<defs>` (e.g. drag ghost drop-shadow filter). */
  extraDefs?: ReactNode;
  /** Extra SVG overlay layer drawn after diff/marks (e.g. drag ghost layer). */
  extraOverlay?: ReactNode;
  /** Game-over scrim text drawn over the board. */
  gameOver?: string | null;
  /** Enable pointer hover/click/context interactions on hexes (default true). */
  interactive?: boolean;
  /** Custom hex `<title>` tooltip builder. */
  cellTitle?: (i: number) => string;
  onHoverCell?: (i: number | null) => void;
  onClickCell?: (i: number, e: ReactMouseEvent<SVGPolygonElement>) => void;
  onPointerDownCell?: (i: number, e: ReactPointerEvent<SVGPolygonElement>) => void;
  onContextMenuCell?: (i: number, e: ReactMouseEvent<SVGPolygonElement>) => void;
  /** Optional ref to the root `<svg>` (for pointer-to-SVG projection during drag). */
  svgRef?: MutableRefObject<SVGSVGElement | null>;
  /** Render each side's reinforcements as `<unit-token> ×n` chips in the two empty corners (default true). */
  showReinforcements?: boolean;
  /** Currently selected reinforcement unit to spawn (illuminates emerald ring on active side's chip). */
  spawnUnit?: number | null;
  /** Whether active-side reinforcement chips can be clicked/dragged to spawn. */
  canSpawnReinforcements?: boolean;
  /** Staged buy counts per unit for the active side (shows `+k` badge and enables right-click unbuy). */
  stagedBuyCounts?: ReadonlyMap<number, number>;
  /** Click on an active-side reinforcement chip (toggles spawn selection). */
  onClickReinforcement?: (u: number) => void;
  /** Pointer-down on an active-side reinforcement chip (starts drag-to-spawn). */
  onPointerDownReinforcement?: (u: number, e: ReactPointerEvent<SVGGElement>) => void;
  /** Right-click on a staged active-side reinforcement chip (unbuys staged purchase). */
  onContextMenuReinforcement?: (u: number, e: ReactMouseEvent<SVGGElement>) => void;
  /** Hover over any corner reinforcement chip (null on leave). */
  onHoverReinforcement?: (info: { unit: number; side: number } | null) => void;
}

/** Single shared Minions hex board SVG used by both the live game board
 *  (`Board.tsx`) and preview boards (`TurnBoard` / `LatticePanel` / `Explorer`
 *  / `Trees` / `Recordings`). Guarantees identical hex palette, graveyard
 *  styling, piece tokens, movement/attack/spawn arrows, diff trails, and
 *  two-tone hover threat previews everywhere. */
export const HexBoard = memo(function HexBoard(p: HexBoardProps) {
  const {
    board: d,
    variant = "preview",
    flipped = false,
    showStats = false,
    coords = false,
    ambientSide = null,
    necroLethal,
    threatSide = null,
    showSpawns = false,
    aux,
    control = null,
    diff = null,
    diffDone = false,
    marks = null,
    hlMarks = null,
    inspected = null,
    pinned = false,
    showUnitPreview = true,
    customPreview,
    selected = null,
    moveSet,
    attackSet,
    futureAttackMap,
    spawnSet,
    spellTargetSet,
    spellSelectedCells,
    cycleChain,
    cycleClosers,
    extraDefs,
    extraOverlay,
    gameOver = null,
    interactive = true,
    cellTitle,
    onHoverCell,
    onClickCell,
    onPointerDownCell,
    onContextMenuCell,
    svgRef,
    showReinforcements = true,
    spawnUnit = null,
    canSpawnReinforcements = false,
    stagedBuyCounts,
    onClickReinforcement,
    onPointerDownReinforcement,
    onContextMenuReinforcement,
    onHoverReinforcement,
  } = p;

  const spec = d.spec;
  const uid = useId().replace(/:/g, "");
  const heads: HeadIds = useMemo(
    () => ({
      move: `${uid}-head-move`,
      attack: `${uid}-head-attack`,
      hl: `${uid}-head-hl`,
      trail: `${uid}-head-trail`,
      cycle: `${uid}-head-cycle`,
    }),
    [uid],
  );

  const cx = useCallback((i: number) => (flipped ? spec.svgW - spec.px(i) : spec.px(i)), [flipped, spec]);
  const cy = useCallback((i: number) => (flipped ? spec.svgH - spec.py(i) : spec.py(i)), [flipped, spec]);
  const at = useCallback((i: number) => `translate(${cx(i)},${cy(i)})`, [cx, cy]);
  const cells = useMemo(() => Array.from({ length: spec.cells }, (_, i) => i), [spec]);

  // Base layer: hexes, graveyards, heatmaps/control, threat/spawn zones, pieces, and live action markers.
  // Memoized independently of `inspected` so hovering hexes never re-renders the whole board.
  const base = useMemo(() => {
    const threatHit = new Uint8Array(spec.cells);
    let necroThreatened: number | null = null;
    if (threatSide !== null) {
      for (let i = 0; i < spec.cells; i++) {
        const c = d.cells[i];
        if (c === 0 || pieceSide(c) !== threatSide) continue;
        for (const t of threatCells(d, i, { ignoreSpent: true })) threatHit[t] = 1;
      }
      const victimSide = 1 - threatSide;
      for (let i = 0; i < spec.cells; i++) {
        const c = d.cells[i];
        if (c !== 0 && pieceSide(c) === victimSide && unitDefFor(d, victimSide, pieceUnit(c)).necromancer && threatHit[i]) {
          necroThreatened = i;
        }
      }
    }
    const spawnZone = new Set(showSpawns && d.winner === 0 ? spawnCells(d, d.side) : []);
    return (
      <>
        {/* Layer 1: Hex tiles & cell-level highlights (rendered strictly below all pieces so neighboring hexes never clip piece corner badges) */}
        <g pointerEvents="none">
          {cells.map((i) => {
            const c = d.cells[i];
            const grave = d.isGraveyard[i];
            const water = d.isWater[i];
            const terr: TerrainId | null = d.spells?.terrainAt[i] ?? null;
            const tInfo = terr !== null ? TERRAINS[terr] : null;
            const blkOwner = d.spells?.blockades.get(i);
            const isSpellTarget = spellTargetSet?.has(i) ?? false;
            const isSpellPicked = spellSelectedCells?.includes(i) ?? false;
            const isSpawn = spawnSet?.has(i) ?? false;
            const isSel = selected === i;
            const isAttack = attackSet?.has(i) ?? false;
            const isFutureAttack = !isAttack && (futureAttackMap?.has(i) ?? false);
            const isMove = moveSet?.has(i) ?? false;
            const cv = control?.values[i];
            const av = aux?.[i];
            const baseFill = isSpawn
              ? water
                ? BOARD_COLORS.waterSpawnFill
                : BOARD_COLORS.spawnFill
              : grave
                ? BOARD_COLORS.graveFill
                : water
                  ? BOARD_COLORS.waterFill
                  : BOARD_COLORS.cellFill;
            return (
              <g key={`h${i}`} transform={at(i)}>
                <polygon
                  points={spec.hexPoints}
                  fill={baseFill}
                  stroke={
                    isSpellPicked
                      ? "#fbbf24"
                      : isSpellTarget
                        ? "#c084fc"
                        : isSel
                          ? BOARD_COLORS.selectedStroke
                          : isAttack
                            ? BOARD_COLORS.attack
                            : isFutureAttack
                              ? BOARD_COLORS.attackFuture
                              : BOARD_COLORS.cellStroke
                  }
                  strokeWidth={isSpellPicked || isSpellTarget || isSel || isAttack || isFutureAttack ? 2.5 : 1}
                />
                {tInfo && (
                  <>
                    <polygon
                      points={spec.hexPoints}
                      transform="scale(0.92)"
                      fill={tInfo.fill}
                      stroke={tInfo.color}
                      strokeWidth={1.6}
                      strokeOpacity={0.85}
                    />
                    {c === 0 && !isMove && !isSpawn && (
                      <g>
                        <text
                          textAnchor="middle"
                          y={-2}
                          dy="0.35em"
                          fontSize={11}
                          fill={tInfo.color}
                          fontWeight={800}
                        >
                          {tInfo.glyph}
                        </text>
                        <text
                          textAnchor="middle"
                          y={8.8}
                          fontSize={5.4}
                          fontWeight={700}
                          fill={tInfo.color}
                          opacity={0.92}
                        >
                          {tInfo.short}
                        </text>
                      </g>
                    )}
                  </>
                )}
                {blkOwner !== undefined && (
                  <>
                    <polygon
                      points={spec.hexPoints}
                      transform="scale(0.86)"
                      fill="rgba(15, 23, 42, 0.52)"
                      stroke={SIDE_FILL[blkOwner]}
                      strokeWidth={2.2}
                      strokeDasharray="4 2"
                    />
                    {c === 0 && !isMove && !isSpawn && (
                      <g>
                        <circle r={6.5} fill="none" stroke={SIDE_FILL[blkOwner]} strokeWidth={1.6} />
                        <line x1={-4.6} y1={-4.6} x2={4.6} y2={4.6} stroke={SIDE_FILL[blkOwner]} strokeWidth={1.7} />
                      </g>
                    )}
                  </>
                )}
                {isSpellTarget && (
                  <polygon
                    points={spec.hexPoints}
                    transform="scale(0.9)"
                    fill="rgba(192, 132, 252, 0.22)"
                    stroke="#d8b4fe"
                    strokeWidth={1.5}
                  />
                )}
                {isSpellPicked && (
                  <polygon
                    points={spec.hexPoints}
                    transform="scale(0.92)"
                    fill="rgba(251, 191, 36, 0.2)"
                    stroke="#fbbf24"
                    strokeWidth={2}
                  />
                )}
                {isAttack && (
                  <polygon points={spec.hexPoints} transform="scale(0.92)" fill="rgba(239,107,85,0.18)" stroke="none" />
                )}
                {isFutureAttack && (
                  <polygon
                    points={spec.hexPoints}
                    transform="scale(0.9)"
                    fill="rgba(245,158,11,0.16)"
                    stroke={BOARD_COLORS.attackFuture}
                    strokeWidth={1.3}
                    strokeDasharray="3.5 2.5"
                  />
                )}
                {grave && c === 0 && (
                  <polygon points={spec.hexPoints} transform="scale(0.8)" fill="none" stroke={BOARD_COLORS.graveRing} strokeWidth={1.5} />
                )}
                {water && (
                  <polygon
                    points={spec.hexPoints}
                    transform={c === 0 ? "scale(0.82)" : "scale(0.93)"}
                    fill="none"
                    stroke={BOARD_COLORS.waterRing}
                    strokeOpacity={c === 0 ? 0.45 : 0.68}
                    strokeWidth={c === 0 ? 1.25 : 1.5}
                  />
                )}
                {av != null && Number.isFinite(av) && av > 0 && (
                  <polygon points={spec.hexPoints} transform="scale(0.92)" fill={heatFill(av)} />
                )}
                {cv !== undefined && control && (
                  <polygon points={spec.hexPoints} fill={`rgba(${control.rgb},${(cv * 0.72).toFixed(3)})`} />
                )}
                {threatHit[i] === 1 && (
                  <polygon
                    points={spec.hexPoints}
                    transform="scale(0.86)"
                    fill={threatSide === 0 ? "rgba(234,179,8,0.16)" : "rgba(59,130,246,0.2)"}
                    stroke={BOARD_COLORS.attack}
                    strokeOpacity={0.55}
                    strokeWidth={1}
                    strokeDasharray="3 2"
                  />
                )}
                {spawnZone.has(i) && (
                  <polygon
                    points={spec.hexPoints}
                    transform="scale(0.72)"
                    fill="none"
                    stroke={SIDE_FILL[d.side]}
                    strokeWidth={2}
                    strokeDasharray="4 3"
                  />
                )}
                {grave && c === 0 && !isMove && !isSpawn && (
                  <text textAnchor="middle" dy="0.35em" fontSize={15} fill={BOARD_COLORS.graveGlyph}>
                    †
                  </text>
                )}
                {water && c === 0 && !isMove && !isSpawn && (
                  <g
                    fill="none"
                    stroke={BOARD_COLORS.waterGlyph}
                    strokeWidth={1.55}
                    strokeLinecap="round"
                    opacity={0.74}
                  >
                    <path d="M -8.5,-2.8 Q -4.25,-6.2 0,-2.8 T 8.5,-2.8" />
                    <path d="M -7.5,3.2 Q -3.75,-0.2 0,3.2 T 7.5,3.2" />
                  </g>
                )}
                {isMove && <circle r={5} fill="rgba(120,220,140,0.9)" />}
                {isSpawn && <circle r={5} fill="rgba(150,230,170,0.95)" />}
              </g>
            );
          })}
        </g>

        {/* Layer 2: Pieces (rendered above all hex polygons so corner badges are never clipped by neighboring hexes) */}
        <g pointerEvents="none">
          {cells.map((i) => {
            const c = d.cells[i];
            if (c === 0) return null;
            const eff = effectiveUnitStatsAt(d, i);
            const terr = d.spells?.terrainAt[i] ?? null;
            const tInfo = terr !== null ? TERRAINS[terr] : null;
            return (
              <g key={`p${i}`} transform={at(i)}>
                <Piece
                  cell={c}
                  pstate={d.pstate[i]}
                  def={eff?.base}
                  dur={eff?.dur}
                  dmgOverride={damageOn(d, i)}
                  effAttack={eff?.attackLabel}
                  effDefense={eff?.defense}
                  grave={d.isGraveyard[i]}
                  spawned={!!diff?.spawned.has(i)}
                  showStats={showStats}
                  lethal={d.winner === 0 && pieceUnit(c) === 0 && (necroLethal?.[pieceSide(c)] ?? false)}
                />
                {tInfo && (
                  <g transform="translate(-10.2, 10.0)">
                    <circle r={4.0} fill={tInfo.badgeBg} stroke={tInfo.color} strokeWidth={0.9} />
                    <text textAnchor="middle" dy="0.36em" fontSize={5.5} fill={tInfo.color}>
                      {tInfo.glyph}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
        </g>

        {/* Layer 3: Over-piece cycle-chain indicators (only when >= 2 units chained) & threat-toggle necromancer ring */}
        {cycleChain && cycleChain.length >= 2 && (
          <g pointerEvents="none">
            {cycleChain.slice(0, -1).map((fromCell, idx) => {
              const toCell = cycleChain[idx + 1];
              return (
                <BoardArrow
                  key={`ca-${idx}-${fromCell}-${toCell}`}
                  x1={cx(fromCell)}
                  y1={cy(fromCell)}
                  x2={cx(toCell)}
                  y2={cy(toCell)}
                  color={BOARD_COLORS.swap}
                  head={heads.cycle}
                  dash="3.5 2.5"
                  width={2}
                  opacity={0.82}
                />
              );
            })}
            {cycleChain.map((cell, idx) => {
              const isCloser = cycleClosers?.has(cell) ?? false;
              const isLast = idx === cycleChain.length - 1;
              return (
                <g key={`cc-${idx}-${cell}`} transform={at(cell)}>
                  {isCloser ? (
                    <>
                      <polygon points={spec.hexPoints} fill="none" stroke="#ffd166" strokeWidth={2.8} />
                      <g transform="translate(11.2,-10.2)">
                        <circle r={5.3} fill="#ffd166" stroke="#151921" strokeWidth={1.05} />
                        <path
                          d="M -2.3,-0.6 A 2.5 2.5 0 0 1 2.1,-1.3 M 2.3,0.6 A 2.5 2.5 0 0 1 -2.1,1.3"
                          fill="none"
                          stroke="#1a1608"
                          strokeWidth={1.15}
                          strokeLinecap="round"
                        />
                        <polygon points="2.7,-2.4 2.8,-0.2 0.9,-1.0" fill="#1a1608" />
                        <polygon points="-2.7,2.4 -2.8,0.2 -0.9,1.0" fill="#1a1608" />
                      </g>
                    </>
                  ) : (
                    <>
                      {!isLast && (
                        <polygon
                          points={spec.hexPoints}
                          fill="none"
                          stroke={BOARD_COLORS.swap}
                          strokeWidth={1.8}
                          strokeOpacity={0.78}
                          strokeDasharray="3.5 2.5"
                        />
                      )}
                      <g transform="translate(11.2,-10.2)">
                        <circle r={4.2} fill="#c084fc" stroke="#151921" strokeWidth={0.95} />
                        <text textAnchor="middle" dy="0.36em" fontSize={6.2} fontWeight={800} fill="#141122">
                          {idx + 1}
                        </text>
                      </g>
                    </>
                  )}
                </g>
              );
            })}
          </g>
        )}
        {necroThreatened !== null && (
          <g transform={at(necroThreatened)} pointerEvents="none">
            <circle r={16} fill="none" stroke={BOARD_COLORS.kill} strokeWidth={2.5}>
              <animate attributeName="r" values="15;19;15" dur="1.2s" repeatCount="indefinite" />
              <animate attributeName="opacity" values="1;0.35;1" dur="1.2s" repeatCount="indefinite" />
            </circle>
          </g>
        )}
      </>
    );
  }, [
    d,
    spec,
    cells,
    at,
    diff,
    spawnSet,
    selected,
    attackSet,
    futureAttackMap,
    moveSet,
    spellTargetSet,
    spellSelectedCells,
    cycleChain,
    cycleClosers,
    cx,
    cy,
    heads.cycle,
    control,
    aux,
    threatSide,
    showSpawns,
    showStats,
    necroLethal,
  ]);

  // Unified two-tone unit hover preview (crimson = immediate attack, amber = move-then-attack,
  // side-coloured dots = reachable move hexes).
  const unitPreview = useMemo(() => {
    if (customPreview !== undefined || !showUnitPreview || inspected === null) return null;
    const c = d.cells[inspected];
    if (c === 0) return null;
    const fresh = d.winner !== 0 || pieceSide(c) !== d.side;
    const eff = effectiveUnitStatsAt(d, inspected);
    const u = eff?.base ?? unitDefFor(d, pieceSide(c), pieceUnit(c));
    const effRange = eff?.range ?? u.range;
    const threat = threatCells(d, inspected, { ignoreSpent: fresh });
    const moves = moveTargets(d, inspected, { ignoreSpent: fresh });
    const side = pieceSide(c);
    const canImm = (fresh || canAttackPiece(d, inspected)) && effRange > 0;
    const immSet = new Set<number>();
    if (canImm) {
      for (const i of threat) {
        if (spec.hexDist(inspected, i) <= effRange) immSet.add(i);
      }
    }
    return (
      <g pointerEvents="none">
        {threat.map((i) => {
          const isImm = immSet.has(i);
          const occupied = d.cells[i] !== 0;
          const stroke = isImm ? BOARD_COLORS.attack : BOARD_COLORS.attackFuture;
          const fill = isImm
            ? occupied
              ? "rgba(239,107,85,0.34)"
              : "rgba(239,107,85,0.13)"
            : occupied
              ? "rgba(245,158,11,0.30)"
              : "rgba(245,158,11,0.11)";
          return (
            <polygon
              key={`pt${i}`}
              transform={`${at(i)} scale(0.9)`}
              points={spec.hexPoints}
              fill={fill}
              stroke={stroke}
              strokeOpacity={isImm ? 0.78 : 0.65}
              strokeWidth={occupied ? 2 : 0.9}
              strokeDasharray={isImm ? undefined : "3 2"}
            />
          );
        })}
        {moves.map((i) => (
          <circle key={`pm${i}`} transform={at(i)} r={4} fill={SIDE_FILL[side]} opacity={0.75} />
        ))}
      </g>
    );
  }, [customPreview, showUnitPreview, inspected, d, spec, at]);

  const diffLayer = useMemo(
    () =>
      diff ? (
        <DiffLayer board={d} spec={spec} cells={d.cells} diff={diff} diffDone={diffDone} marks={marks} heads={heads} cx={cx} cy={cy} />
      ) : null,
    [d, spec, diff, diffDone, marks, heads, cx, cy],
  );

  const marksLayer = useMemo(
    () => (marks ? <MarksLayer spec={spec} cells={d.cells} m={marks} heads={heads} cx={cx} cy={cy} /> : null),
    [spec, d.cells, marks, heads, cx, cy],
  );

  const hlLayer = useMemo(
    () => (hlMarks ? <MarksLayer spec={spec} cells={d.cells} m={hlMarks} hl heads={heads} cx={cx} cy={cy} /> : null),
    [spec, d.cells, hlMarks, heads, cx, cy],
  );

  // Corner reinforcements layer rendered in the two empty triangles of the tilted hex board
  // (after hlLayer and strictly before extraOverlay & gameOver so drag ghosts float cleanly above).
  const reinforcementsLayer = useMemo(() => {
    if (!showReinforcements) return null;
    const isLive = variant === "live";
    const isSpawnLocked = d.spawnLocked;
    const layout = computeCornerReinforcementsLayout(spec, flipped, d.reinforcements);
    const { metrics, corners } = layout;
    const badgeH = d.n === 10 ? 11.5 : 8.5;
    const badgeFont = d.n === 10 ? 8.0 : 6.0;

    return (
      <g className="board-reinforcements-layer" pointerEvents={gameOver ? "none" : undefined}>
        {corners.map((group) => {
          const { corner, side, header, emptyPos, chips } = group;
          const isEmpty = chips.length === 0;
          if (!isLive && isEmpty) return null;
          const isActiveSide = d.winner === 0 && side === d.side;
          const headerText = `${SIDE_NAME[side]} · Reinforcements${isLive && isActiveSide && isSpawnLocked ? " · opener" : ""}`;
          const headerOpacity = isEmpty ? 0.48 : isActiveSide ? 0.92 : 0.72;

          return (
            <g key={`reinf-${corner}`} data-reinf-corner={corner} data-reinf-group-side={side}>
              <g pointerEvents="none" opacity={headerOpacity}>
                <circle
                  cx={header.dotX}
                  cy={header.midY}
                  r={metrics.dotR}
                  fill={SIDE_FILL[side]}
                  stroke="#0f141c"
                  strokeWidth={0.75}
                />
                <text
                  x={header.textX}
                  y={header.midY}
                  dy="0.35em"
                  textAnchor={header.anchor}
                  fontSize={metrics.hdrFont}
                  fontWeight={700}
                  fill={isActiveSide ? "#e5e7eb" : "#94a3b8"}
                  letterSpacing="0.03em"
                >
                  {headerText}
                </text>
              </g>
              {isEmpty ? (
                <text
                  x={emptyPos.x}
                  y={emptyPos.y}
                  dy="0.35em"
                  textAnchor={emptyPos.anchor}
                  fontSize={metrics.countFont}
                  fill="#94a3b8"
                  opacity={0.38}
                  pointerEvents="none"
                >
                  none
                </text>
              ) : (
                chips.map((chip) => {
                  const u = chip.unit;
                  const held = chip.count;
                  const def = unitDefFor(d, side, u);
                  const stagedBuys = isActiveSide ? (stagedBuyCounts?.get(u) ?? 0) : 0;
                  const canSpawnChip = isLive && isActiveSide && canSpawnReinforcements && held > 0;
                  const canUnbuyChip = isLive && isActiveSide && stagedBuys > 0 && !!onContextMenuReinforcement;
                  const isSelected = isLive && isActiveSide && spawnUnit === u;

                  const chipFill = isSelected
                    ? "rgba(124,252,154,0.18)"
                    : canSpawnChip
                      ? "rgba(22,27,36,0.92)"
                      : isLive && isActiveSide && isSpawnLocked
                        ? "rgba(22,27,36,0.82)"
                        : "rgba(22,27,36,0.78)";
                  const chipStroke = isSelected
                    ? BOARD_COLORS.spawn
                    : canSpawnChip
                      ? side === 0
                        ? "rgba(234,179,8,0.62)"
                        : "rgba(59,130,246,0.68)"
                      : isLive && isActiveSide && isSpawnLocked
                        ? side === 0
                          ? "rgba(234,179,8,0.34)"
                          : "rgba(59,130,246,0.38)"
                        : "rgba(148,163,184,0.32)";
                  const chipStrokeWidth = isSelected ? 2 : canSpawnChip ? 1.15 : 0.9;
                  const chipOpacity = isSelected || canSpawnChip ? 1 : isLive && isActiveSide && isSpawnLocked ? 0.72 : 0.82;
                  const cursor =
                    isSelected || canSpawnChip
                      ? "grab"
                      : isLive && isActiveSide && isSpawnLocked
                        ? canUnbuyChip
                          ? "context-menu"
                          : "default"
                        : interactive && onHoverReinforcement
                          ? "help"
                          : "default";

                  const titleText = canSpawnChip
                    ? `${SIDE_NAME[side]} ${def.name} ×${held} — click to select or drag onto a green spawn hex${canUnbuyChip ? ` · right-click to unbuy (${stagedBuys} staged)` : ""}`
                    : canUnbuyChip
                      ? `${SIDE_NAME[side]} ${def.name} ×${held} — right-click to unbuy (${stagedBuys} staged)`
                      : isLive && isActiveSide && isSpawnLocked
                        ? `${SIDE_NAME[side]} ${def.name} ×${held} (spawning locked on opener turn)`
                        : `${SIDE_NAME[side]} ${def.name} ×${held} in reinforcements`;

                  const stagedLabel = stagedBuys > 0 ? `+${stagedBuys}` : "";
                  const badgeW =
                    stagedBuys > 0
                      ? Math.max(d.n === 10 ? 16 : 12, stagedLabel.length * (d.n === 10 ? 5.6 : 4.2) + (d.n === 10 ? 5 : 4))
                      : 0;

                  return (
                    <g
                      key={`rc-${side}-${u}`}
                      transform={`translate(${chip.x.toFixed(1)},${chip.y.toFixed(1)})`}
                      opacity={chipOpacity}
                      data-reinf-side={side}
                      data-reinf-unit={u}
                      data-spawn-unit={isActiveSide ? u : undefined}
                      role={isLive && isActiveSide ? "button" : undefined}
                      aria-pressed={isLive && isActiveSide ? isSelected : undefined}
                      aria-label={`${SIDE_NAME[side]} ${def.name} ×${held}`}
                      style={{ cursor, userSelect: "none" }}
                      onMouseEnter={
                        interactive
                          ? () => {
                              onHoverCell?.(null);
                              onHoverReinforcement?.({ unit: u, side });
                            }
                          : undefined
                      }
                      onMouseLeave={
                        interactive && onHoverReinforcement ? () => onHoverReinforcement(null) : undefined
                      }
                      onPointerDown={
                        canSpawnChip && onPointerDownReinforcement
                          ? (e) => onPointerDownReinforcement(u, e)
                          : undefined
                      }
                      onClick={canSpawnChip && onClickReinforcement ? () => onClickReinforcement(u) : undefined}
                      onContextMenu={
                        canUnbuyChip && onContextMenuReinforcement
                          ? (e) => {
                              e.preventDefault();
                              onContextMenuReinforcement(u, e);
                            }
                          : undefined
                      }
                    >
                      <title>{titleText}</title>
                      <rect
                        width={chip.width}
                        height={chip.height}
                        rx={metrics.rx}
                        fill={chipFill}
                        stroke={chipStroke}
                        strokeWidth={chipStrokeWidth}
                      />
                      <g transform={`translate(${metrics.tokenR},${chip.height / 2})`} pointerEvents="none">
                        <Piece cell={encodeCell(side, u)} def={def} pstate={0} showStats={false} r={metrics.tokenR} />
                      </g>
                      <text
                        x={metrics.countX}
                        y={chip.height / 2}
                        dy="0.35em"
                        textAnchor="start"
                        fontSize={metrics.countFont}
                        fontWeight={700}
                        fill="#f1f5f9"
                        style={{ fontVariantNumeric: "tabular-nums" }}
                        pointerEvents="none"
                      >
                        ×{held}
                      </text>
                      {stagedBuys > 0 && (
                        <g
                          transform={`translate(${(chip.width - badgeW + 1).toFixed(1)},${(d.n === 10 ? -3.0 : -2.5).toFixed(1)})`}
                          pointerEvents="none"
                        >
                          <rect
                            width={badgeW}
                            height={badgeH}
                            rx={badgeH / 2}
                            fill="#064e3b"
                            stroke="#4ade80"
                            strokeWidth={0.8}
                          />
                          <text
                            x={badgeW / 2}
                            y={badgeH / 2}
                            dy="0.35em"
                            textAnchor="middle"
                            fontSize={badgeFont}
                            fontWeight={800}
                            fill="#86efac"
                            style={{ fontVariantNumeric: "tabular-nums" }}
                          >
                            {stagedLabel}
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })
              )}
            </g>
          );
        })}
      </g>
    );
  }, [
    showReinforcements,
    variant,
    d,
    spec,
    flipped,
    gameOver,
    stagedBuyCounts,
    canSpawnReinforcements,
    spawnUnit,
    interactive,
    onHoverCell,
    onHoverReinforcement,
    onPointerDownReinforcement,
    onClickReinforcement,
    onContextMenuReinforcement,
  ]);

  // Transparent top hit layer so hovering/clicking over pieces or arrows never flickers.
  const hit = useMemo(
    () => (
      <g>
        {cells.map((i) => (
          <polygon
            key={i}
            data-cell={i}
            data-coord={spec.cellName(i)}
            transform={at(i)}
            points={spec.hexPoints}
            fill="transparent"
            style={interactive ? { cursor: "pointer" } : undefined}
            onMouseEnter={interactive && onHoverCell ? () => onHoverCell(i) : undefined}
            onPointerDown={interactive && onPointerDownCell ? (e) => onPointerDownCell(i, e) : undefined}
            onClick={interactive && onClickCell ? (e) => onClickCell(i, e) : undefined}
            onContextMenu={interactive && onContextMenuCell ? (e) => onContextMenuCell(i, e) : undefined}
          >
            <title>{cellTitle ? cellTitle(i) : hexTooltip(d, i, diff, diffDone)}</title>
          </polygon>
        ))}
      </g>
    ),
    [cells, d, diff, diffDone, spec, at, interactive, cellTitle, onHoverCell, onPointerDownCell, onClickCell, onContextMenuCell],
  );

  const tintClass =
    ambientSide === 0 ? " minions-board-svg--yellow" : ambientSide === 1 ? " minions-board-svg--blue" : "";

  const svgClassName = variant === "live" ? `minions-board-svg${tintClass}` : tintClass.trim() || undefined;
  const svgStyle: CSSProperties =
    variant === "live"
      ? ({
          "--board-ar": `${spec.svgW / spec.svgH}`,
          aspectRatio: `${spec.svgW} / ${spec.svgH}`,
        } as CSSProperties)
      : {
          display: "block",
          width: "100%",
          maxWidth: "100%",
          height: "auto",
          background: BOARD_COLORS.bg,
          borderRadius: "var(--radius-md)",
          borderWidth: 1.5,
          borderStyle: "solid",
          borderColor: ambientSide === null ? "var(--border)" : undefined,
          aspectRatio: `${spec.svgW} / ${spec.svgH}`,
          userSelect: "none",
          transition: "border-color 180ms ease, box-shadow 180ms ease",
        };

  return (
    <svg
      ref={svgRef}
      className={svgClassName}
      data-flipped={flipped ? "true" : "false"}
      data-side={d.side}
      viewBox={`0 0 ${spec.svgW.toFixed(1)} ${spec.svgH.toFixed(1)}`}
      role="img"
      aria-label={`${d.n}×${d.n} Minions position, turn ${d.turn}, ${d.side === 0 ? "yellow" : "blue"} to move${flipped ? ", flipped" : ""}`}
      style={svgStyle}
      onMouseLeave={
        interactive && (onHoverCell || onHoverReinforcement)
          ? () => {
              onHoverCell?.(null);
              onHoverReinforcement?.(null);
            }
          : undefined
      }
    >
      <defs>
        {(Object.keys(HEAD_COLOR) as HeadKind[]).map((k) => (
          <marker key={k} id={heads[k]} viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill={HEAD_COLOR[k]} />
          </marker>
        ))}
        {extraDefs}
      </defs>
      {base}
      {customPreview !== undefined ? customPreview : unitPreview}
      {diffLayer}
      {marksLayer}
      {hlLayer}
      {reinforcementsLayer}
      {extraOverlay}
      {inspected !== null && (
        <polygon
          transform={at(inspected)}
          points={spec.hexPoints}
          fill="none"
          stroke={pinned ? BOARD_COLORS.pinStroke : BOARD_COLORS.hoverStroke}
          strokeWidth={2}
          pointerEvents="none"
        />
      )}
      {coords && (
        <g pointerEvents="none">
          {cells.map((i) => (
            <text key={`c${i}`} transform={at(i)} textAnchor="middle" y={-11} fontSize={8} fill={BOARD_COLORS.coordText}>
              {spec.cellName(i)}
            </text>
          ))}
        </g>
      )}
      {gameOver && (
        <g pointerEvents="none">
          <rect x={0} y={0} width={spec.svgW} height={spec.svgH} fill="rgba(16,18,22,0.6)" rx={8} />
          <text x={spec.svgW / 2} y={spec.svgH / 2 - 6} textAnchor="middle" fontSize={20} fontWeight={700} fill="#fff">
            Game over
          </text>
          <text x={spec.svgW / 2} y={spec.svgH / 2 + 20} textAnchor="middle" fontSize={15} fill="#e6e9ee">
            {gameOver}
          </text>
        </g>
      )}
      {hit}
    </svg>
  );
});

// ── TurnBoard ───────────────────────────────────────────────────────────────

export interface TurnBoardProps {
  /** The position: a `GameState.payload` hex, its bytes, or a decoded board. */
  pos: TurnBoardPos;
  /** The position before `pos`: draws what changed (and the HUD's `+Δ`s). */
  prevPos?: TurnBoardPos | null;
  /** Draw the diff from `prevPos` (default true when `prevPos` is given). */
  showDiff?: boolean;
  /** Turn / commitment labels drawn on the board. */
  label?: string | string[];
  /** Labels drawn on top in gold (say, a hovered candidate). */
  hl?: string | string[];
  /** Optional per-cell heatmap values in 0..1. */
  aux?: number[];
  /** Cell names on every hex (default false). */
  coords?: boolean;
  /** Overlay physical-token stats on units (default false; toggleable in controls). */
  showStats?: boolean;
  /** Rotate board 180° keeping pieces and text upright (default false). */
  flipped?: boolean;
  title?: string;
  /** Largest rendered width in px (default 340); the SVG scales to fit. */
  maxWidth?: number;
  /** No HUD and no toggles, unless asked for. */
  compact?: boolean;
  /** Hover previews moves and threats, click pins a hex (default true). */
  interactive?: boolean;
  /** Do not render the inline inspector card. */
  hideInspector?: boolean;
  /** Economy HUD below the board (default `!compact`). */
  showHud?: boolean;
  /** Coords / Diff / Threats / Stats toggles (default `!compact`). */
  showControls?: boolean;
  /** Show corner reinforcements on the board (default `!compact`). */
  showReinforcements?: boolean;
  /** Called with the hovered or pinned cell (null when none). */
  onInspectCell?: (cell: number | null) => void;
}

/** Position `pos` with `label` drawn on it, `hl` on top in gold, and the
 *  changes from `prevPos`. Renders through the shared `HexBoard` component so
 *  it matches the live board's hex styling, pieces, and arrow palette. */
export const TurnBoard = memo(function TurnBoard(props: TurnBoardProps) {
  const {
    pos,
    prevPos = null,
    label,
    hl,
    aux,
    coords: coordsProp = false,
    showStats: showStatsProp = false,
    flipped = false,
    title,
    maxWidth = 340,
    compact = false,
    interactive = true,
    hideInspector = false,
    onInspectCell,
  } = props;
  const showHud = props.showHud ?? !compact;
  const showControls = props.showControls ?? !compact;
  const showReinforcements = props.showReinforcements ?? !compact;

  const { board: d, error } = useMemo(() => decodePos(pos), [pos]);
  const prev = useMemo(() => decodePos(prevPos).board, [prevPos]);
  const n = d?.n ?? null;

  const lk = labelKey(label);
  const hk = labelKey(hl);
  // Keyed on the joined labels, so a fresh array with the same labels is free.
  const marks = useMemo(() => (n && lk ? marksOf(label, n) : null), [lk, n]); // eslint-disable-line react-hooks/exhaustive-deps
  const hlMarks = useMemo(() => (n && hk ? marksOf(hl, n) : null), [hk, n]); // eslint-disable-line react-hooks/exhaustive-deps

  const [coordsOn, setCoordsOn] = useState(coordsProp);
  useEffect(() => setCoordsOn(coordsProp), [coordsProp]);
  const [diffOn, setDiffOn] = useState(props.showDiff ?? true);
  useEffect(() => setDiffOn(props.showDiff ?? true), [props.showDiff]);
  const [statsOn, setStatsOn] = useState(showStatsProp);
  useEffect(() => setStatsOn(showStatsProp), [showStatsProp]);
  /** Attacking side of the threat overlay, or null when off. */
  const [threatSide, setThreatSide] = useState<number | null>(null);

  const diff = useMemo(
    () => (diffOn && prev && d ? diffPositions(prev, d, marks ?? undefined) : null),
    [diffOn, prev, d, marks],
  );
  const summary = useMemo(() => (d ? summarizeBoard(d) : null), [d]);
  const necroLethal = useMemo<[boolean, boolean]>(
    () => [!!summary?.sides[0].necroThreats?.lethal, !!summary?.sides[1].necroThreats?.lethal],
    [summary],
  );

  const [hovered, setHovered] = useState<number | null>(null);
  const [pinned, setPinned] = useState<number | null>(null);
  const [hoveredReinf, setHoveredReinf] = useState<{ unit: number; side: number } | null>(null);
  // A new board size invalidates any cell index we hold.
  useEffect(() => {
    setHovered(null);
    setPinned(null);
    setHoveredReinf(null);
  }, [n]);
  const active = interactive && d ? pinned ?? hovered : null;

  const onInspectRef = useRef(onInspectCell);
  onInspectRef.current = onInspectCell;
  useEffect(() => {
    onInspectRef.current?.(active);
  }, [active]);

  useShortcuts([
    {
      key: "Escape",
      description: "Unpin the inspected hex",
      group: "Board",
      when: interactive && pinned !== null,
      handler: () => setPinned(null),
    },
  ]);

  const clickCell = useCallback((i: number) => setPinned((p) => (p === i ? null : i)), []);

  if (!d) {
    return (
      <div style={{ width: maxWidth, maxWidth: "100%" }}>
        {title && <div style={{ fontSize: 12, color: "var(--text-muted)", marginBottom: 2 }}>{title}</div>}
        <div className="error-banner" role="alert">
          <span aria-hidden>⚠</span>
          <span>
            <strong>Cannot draw this position.</strong>
            <br />
            <span style={{ fontSize: "0.8rem" }}>{error ?? "No position given."}</span>
          </span>
        </div>
      </div>
    );
  }

  const hasPrev = prev !== null && prev.n === d.n;
  const pill = (on: boolean) => ({ "aria-pressed": on, className: on ? "btn--active" : undefined });

  return (
    <div style={{ width: maxWidth, maxWidth: "100%", display: "flex", flexDirection: "column", gap: 6 }}>
      {(title || showControls) && (
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
            {title && (
              <span style={{ fontSize: 12, color: "var(--text-muted)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                {title}
              </span>
            )}
            {showControls && <VariantBadge boardN={d.n} />}
          </div>
          {showControls && (
            <div className="pill-toggle" style={{ padding: 2 }}>
              <button type="button" {...pill(coordsOn)} style={{ padding: "0.1rem 0.45rem", fontSize: "0.72rem" }} onClick={() => setCoordsOn((v) => !v)}>
                Coords
              </button>
              {hasPrev && (
                <button type="button" {...pill(diffOn)} style={{ padding: "0.1rem 0.45rem", fontSize: "0.72rem" }} onClick={() => setDiffOn((v) => !v)}>
                  Diff
                </button>
              )}
              <button
                type="button"
                {...pill(threatSide !== null)}
                style={{ padding: "0.1rem 0.45rem", fontSize: "0.72rem" }}
                title="Cells the enemy (the side not to move) could strike this turn"
                onClick={() => setThreatSide((t) => (t === null ? 1 - d.side : null))}
              >
                Threats
              </button>
              {threatSide !== null && (
                <button
                  type="button"
                  style={{ padding: "0.1rem 0.42rem", fontSize: "0.72rem", display: "inline-flex", alignItems: "center", gap: 3 }}
                  title="Switch which side's threats are shown"
                  onClick={() => setThreatSide((t) => (t === null ? null : 1 - t))}
                >
                  <span style={{ width: 7, height: 7, borderRadius: "50%", background: SIDE_FILL[threatSide] }} />
                  {SIDE_NAME[threatSide]}
                </button>
              )}
              <button
                type="button"
                {...pill(statsOn)}
                style={{ padding: "0.1rem 0.45rem", fontSize: "0.72rem" }}
                title="Overlay physical-token stats on units"
                onClick={() => setStatsOn((v) => !v)}
              >
                Stats
              </button>
            </div>
          )}
        </div>
      )}

      <HexBoard
        board={d}
        variant="preview"
        flipped={flipped}
        showStats={statsOn}
        coords={coordsOn}
        ambientSide={d.winner === 0 ? d.side : null}
        necroLethal={necroLethal}
        threatSide={threatSide}
        aux={aux}
        diff={diff}
        marks={marks}
        hlMarks={hlMarks}
        inspected={active}
        pinned={pinned !== null}
        interactive={interactive}
        showReinforcements={showReinforcements}
        onHoverCell={interactive ? setHovered : undefined}
        onClickCell={interactive ? clickCell : undefined}
        onHoverReinforcement={interactive ? setHoveredReinf : undefined}
      />

      {showHud && summary ? (
        <EconomyHud board={d} diff={diff} summary={summary} compact={maxWidth < 420} />
      ) : (
        <div style={{ fontSize: 12, color: "var(--text-muted)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
          {d.n}×{d.n} · turn {d.turn} · {d.side === 0 ? "yellow" : "blue"} to move · ${d.money[0]} / ${d.money[1]}
          {d.winner ? ` · ${["", "yellow wins", "blue wins", "draw"][d.winner]}` : ""}
        </div>
      )}

      {interactive && !hideInspector && (active !== null || hoveredReinf !== null) && (
        <UnitInspectorCard
          board={d}
          cell={hoveredReinf !== null ? null : active}
          templateUnit={hoveredReinf}
          pinned={hoveredReinf === null && pinned !== null}
          onUnpin={() => setPinned(null)}
        />
      )}
    </div>
  );
});
