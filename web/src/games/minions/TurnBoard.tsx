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

import { memo, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { useShortcuts } from "../../lib/shortcuts";
import {
  type BoardSize,
  type BoardSpec,
  type DecodedBoard,
  HEX_R,
  damageOf,
  decodeBoard,
  getBoardSpec,
  hasAttacked,
  hasMoved,
  isExhausted,
  moveTargets,
  pieceSide,
  pieceUnit,
  remainingHp,
  summarizeBoard,
  threatCells,
} from "./boardModel";
import { diffPositions, type PositionDiff } from "./diff";
import { EconomyHud, UnitInspectorCard, VariantBadge } from "./InspectorHud";
import { marksOf, type Marks } from "./turnLabels";
import { SIDE_FILL, SIDE_NAME, UNITS } from "./units";

/** Backwards compatibility: `marksOf` / `Marks` used to live here. */
export { marksOf, type Marks } from "./turnLabels";

/** The engine's cell name (`map::cell_name`, 0-based: `a0`..`g6` / `j9`). */
export const cellName = (i: number, n: BoardSize = 7): string => getBoardSpec(n).cellName(i);

// ── colours ─────────────────────────────────────────────────────────────────

const MOVE = "#f5f5f5";
const ATTACK = "#ff5a5a";
const SPAWN = "#7CFC9A";
const UNSUMMON = "#c58bff";
const KILL = "#dc143c";
const TRAIL = "#22d3ee";
const DAMAGE = "#fb923c";
const FLIP = "#fde047";
/** The highlighted label (a hovered candidate): every mark in one colour. */
const HL = "#ffcc33";
const SIDE_INK = ["#4a3506", "#ffffff"] as const;
const BG = "#20242b";
const CELL_FILL = "#2c313a";
const GRAVE_FILL = "#4a4438";
const GRAVE_RING = "#c8b06a";

type HeadKind = "move" | "attack" | "hl" | "trail";
const HEAD_COLOR: Record<HeadKind, string> = { move: MOVE, attack: ATTACK, hl: HL, trail: TRAIL };
type HeadIds = Record<HeadKind, string>;

// ── Unit Icons (chess-style silhouettes) ────────────────────────────────────

/** Crisp chess-piece-style vector silhouette for each of the 6 Minions units,
 *  drawn on a centered -10..10 coordinate box (usable inside hexes & buttons). */
export function UnitIcon({ unit, color, size = 16 }: { unit: number; color: string; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="-10 -10 20 20"
      aria-hidden
      style={{ display: "inline-block", verticalAlign: "middle", flex: "0 0 auto" }}
    >
      <UnitGlyph unit={unit} color={color} scale={1} />
    </svg>
  );
}

function UnitGlyph({ unit, color, scale = 1, y = 0 }: { unit: number; color: string; scale?: number; y?: number }) {
  const tf = y !== 0 || scale !== 1 ? `translate(0,${y}) scale(${scale})` : undefined;
  switch (unit) {
    case 0: // Necromancer — crowned hooded lich (King silhouette)
      return (
        <g transform={tf} fill={color}>
          {/* 3-point crown */}
          <path d="M-5.2 -3.6 L-6.2 -7.6 L-2.4 -5.4 L0 -8.8 L2.4 -5.4 L6.2 -7.6 L5.2 -3.6 Z" />
          {/* Hooded head & robe base */}
          <path d="M-4.6 -2.6 C-5.4 0.4 -6.6 3.8 -7.2 7.4 L7.2 7.4 C6.6 3.8 5.4 0.4 4.6 -2.6 Z" />
          {/* Eye slits cutout feel */}
          <circle cx={-1.9} cy={0.2} r={1.05} fill="#181d25" opacity={0.85} />
          <circle cx={1.9} cy={0.2} r={1.05} fill="#181d25" opacity={0.85} />
          <rect x={-7.8} y={6.6} width={15.6} height={1.8} rx={0.9} />
        </g>
      );
    case 1: // Zombie — sturdy shambling pawn silhouette
      return (
        <g transform={tf} fill={color}>
          <circle cx={0} cy={-4.6} r={3.2} />
          <path d="M-3.4 -1.2 C-4.8 0.2 -5.2 2.4 -4.6 5.2 L-6.6 7.8 L6.6 7.8 L4.6 5.2 C5.2 2.4 4.8 0.2 3.4 -1.2 Z" />
          <rect x={-7.2} y={6.6} width={14.4} height={1.8} rx={0.9} />
        </g>
      );
    case 2: // Skeleton — winged striker (spread wings + bone spear crest)
      return (
        <g transform={tf} fill={color}>
          {/* Left & right bat/bone wings */}
          <path d="M-1.5 -1.5 C-4.5 -5.8 -8.6 -6.6 -9.2 -2.6 C-7.4 -2.2 -6.2 -0.6 -6.8 1.6 C-4.8 0.6 -3.2 1.2 -2 2.8 Z" />
          <path d="M1.5 -1.5 C4.5 -5.8 8.6 -6.6 9.2 -2.6 C7.4 -2.2 6.2 -0.6 6.8 1.6 C4.8 0.6 3.2 1.2 2 2.8 Z" />
          {/* Center skull & torso */}
          <circle cx={0} cy={-4.2} r={2.8} />
          <path d="M-2.2 -1.2 L2.2 -1.2 L3.4 7.6 L-3.4 7.6 Z" />
          <circle cx={-1} cy={-4.4} r={0.75} fill="#181d25" opacity={0.85} />
          <circle cx={1} cy={-4.4} r={0.75} fill="#181d25" opacity={0.85} />
        </g>
      );
    case 3: // Serpent — coiled striking cobra
      return (
        <g transform={tf} fill={color}>
          <path d="M2.2 -7.8 C5.8 -7.8 7.2 -4.8 5.2 -2.4 C3.4 -0.4 -1.6 -0.8 -2.8 1.2 C-3.8 2.8 -1.4 4.2 2.2 4.2 C5.2 4.2 6.8 5.4 6.6 7.4 L-6.8 7.4 C-7.2 4.2 -4.8 2.4 -1.4 2.2 C-5.4 1.6 -6.8 -1.4 -4.6 -4.0 C-2.6 -6.2 0.2 -5.0 1.6 -5.8 C0.4 -6.8 0.8 -7.8 2.2 -7.8 Z" />
          <circle cx={3.6} cy={-5.4} r={0.85} fill="#181d25" opacity={0.85} />
        </g>
      );
    case 4: // Warg — fierce wolf/hound head (Knight silhouette)
      return (
        <g transform={tf} fill={color}>
          <path d="M-5.8 7.6 L-4.8 -1.8 L-6.4 -7.8 L-2.2 -4.8 L1.2 -7.6 L2.4 -3.8 L7.6 -1.2 L6.8 1.8 L2.6 2.0 L4.6 7.6 Z" />
          <circle cx={1.4} cy={-1.8} r={0.95} fill="#181d25" opacity={0.85} />
          <rect x={-6.8} y={6.6} width={13.2} height={1.7} rx={0.85} />
        </g>
      );
    case 5: // Ghost — floating spectral wraith with scalloped hem
      return (
        <g transform={tf} fill={color}>
          <path d="M0 -8.2 C4.6 -8.2 6.8 -4.8 6.8 -0.4 L6.8 7.4 L4.2 5.2 L1.8 7.6 L0 5.4 L-1.8 7.6 L-4.2 5.2 L-6.8 7.4 L-6.8 -0.4 C-6.8 -4.8 -4.6 -8.2 0 -8.2 Z" />
          <circle cx={-2.2} cy={-2.0} r={1.25} fill="#181d25" opacity={0.88} />
          <circle cx={2.2} cy={-2.0} r={1.25} fill="#181d25" opacity={0.88} />
        </g>
      );
    default:
      return null;
  }
}

// ── Piece ───────────────────────────────────────────────────────────────────

export interface PieceProps {
  /** Cell byte (`1 + unit + 6*side`), non-zero. */
  cell: number;
  /** pstate byte (moved / attacked / exhausted bits, damage). */
  pstate: number;
  /** Standing on a graveyard: draws the gold ring. */
  grave?: boolean;
  /** Overlay compact speed + attack/defense stats directly on the hex. */
  showStats?: boolean;
  /** Necromancer is under lethal threat: draws an always-visible pulsing red `!` check warning badge. */
  lethal?: boolean;
  /** Hex radius it is drawn in (defaults to the board's). */
  r?: number;
}

/** One unit, drawn around (0, 0): side-coloured disc, chess-style unit icon,
 *  4 distinct action states (fresh, moved, attacked, exhausted/spawned),
 *  optional on-unit stats overlay, damage badge & pips when damaged, a gold
 *  ring when holding a graveyard, and a pulsing `!` warning badge when a
 *  necromancer faces lethal threat. */
export const Piece = memo(function Piece({
  cell,
  pstate,
  grave = false,
  showStats = false,
  lethal = false,
  r = HEX_R,
}: PieceProps) {
  const side = pieceSide(cell);
  const unit = pieceUnit(cell);
  const def = UNITS[unit];
  if (!def || side > 1) return null;
  const dmg = damageOf(pstate);
  const hp = remainingHp(cell, pstate);
  const exhausted = isExhausted(pstate);
  const attacked = !exhausted && hasAttacked(pstate);
  const movedOnly = !exhausted && !attacked && hasMoved(pstate);
  const lumberDone = movedOnly && def.lumbering;
  const opacity = exhausted ? 0.52 : attacked ? 0.58 : lumberDone ? 0.74 : movedOnly ? 0.94 : 1;
  const rad = r - 8;
  const pipR = def.defense > 4 ? 1.15 : 1.5;
  const pipGap = def.defense > 4 ? 3 : 4.2;
  const pipW = (def.defense - 1) * pipGap;
  const ringStroke = exhausted
    ? "#34d399"
    : attacked
      ? "#f87171"
      : movedOnly
        ? "#38bdf8"
        : def.necromancer
          ? "#fff"
          : "rgba(0,0,0,0.35)";
  const ringWidth = exhausted || attacked || movedOnly ? 2.1 : def.necromancer ? 2.5 : 1;
  const ringDash = exhausted ? "2 2.2" : attacked ? "3.5 2" : movedOnly ? "4.5 2.2" : undefined;
  const glyphScale = showStats ? 0.72 : dmg > 0 && def.defense > 1 ? 0.86 : 0.98;
  const glyphY = showStats ? -2.8 : dmg > 0 && def.defense > 1 ? -1.8 : 0;
  const atkStr = def.attack === "unsummon" ? "*" : String(def.damage);
  const defVal = dmg > 0 ? hp : def.defense;
  const showLethal = !!def.necromancer && lethal;
  return (
    <g style={{ pointerEvents: "none" }}>
      <g opacity={opacity}>
        {grave && <circle r={rad + 3} fill="none" stroke={GRAVE_RING} strokeWidth={1.6} opacity={0.9} />}
        <circle
          r={rad}
          fill={SIDE_FILL[side]}
          stroke={ringStroke}
          strokeWidth={ringWidth}
          strokeDasharray={ringDash}
        />
        {def.necromancer && (exhausted || attacked || movedOnly) && (
          <circle r={rad - 2.4} fill="none" stroke="#fff" strokeWidth={1.3} opacity={0.85} />
        )}
        <UnitGlyph unit={unit} color={SIDE_INK[side]} scale={glyphScale} y={glyphY} />
        {!showStats &&
          dmg > 0 &&
          def.defense > 1 &&
          Array.from({ length: def.defense }, (_, k) => (
            <circle
              key={k}
              cx={-pipW / 2 + k * pipGap}
              cy={rad - 3.2}
              r={pipR}
              fill={k < hp ? SIDE_INK[side] : "none"}
              stroke={k < hp ? "none" : "#c0392b"}
              strokeWidth={0.8}
            />
          ))}
        {grave && (
          <text x={0} y={-rad - 2.5} textAnchor="middle" fontSize={7} fill={GRAVE_RING}>
            ♛
          </text>
        )}
        {/* State corner pip: cyan = moved, red = attacked, emerald '+' = newly spawned (exhausted) */}
        {movedOnly && (
          <circle cx={rad - 1.5} cy={-rad + 1.5} r={3.2} fill="#38bdf8" stroke="#151921" strokeWidth={1} />
        )}
        {attacked && (
          <circle cx={rad - 1.5} cy={-rad + 1.5} r={3.2} fill="#f87171" stroke="#151921" strokeWidth={1} />
        )}
        {exhausted && (
          <g transform={`translate(${rad - 1.5},${-rad + 1.5})`}>
            <circle r={4.2} fill="#10b981" stroke="#151921" strokeWidth={1} />
            <text textAnchor="middle" dy="0.35em" fontSize={7.5} fontWeight={800} fill="#0b1218">
              +
            </text>
          </g>
        )}
        {dmg > 0 && (
          <>
            <circle cx={r - 10} cy={r - 11} r={6} fill="#c0392b" />
            <text x={r - 10} y={r - 11} textAnchor="middle" dy="0.35em" fontSize={8} fontWeight={700} fill="#fff">
              {dmg}
            </text>
          </>
        )}
        {/* Optional on-unit stats overlay: speed top-left + atk/def pill bottom */}
        {showStats && (
          <g>
            <text
              x={-rad + 1}
              y={showLethal ? -1.5 : -rad + 3.5}
              textAnchor="start"
              fontSize={6.5}
              fontWeight={800}
              fill="#7dd3fc"
              stroke="#11151b"
              strokeWidth={2}
              paintOrder="stroke"
            >
              s{def.speed}
            </text>
            <rect
              x={-11.5}
              y={rad - 9.5}
              width={23}
              height={9.5}
              rx={3}
              fill="rgba(14,18,24,0.9)"
              stroke="rgba(255,255,255,0.18)"
              strokeWidth={0.7}
            />
            <text x={0} y={rad - 4.7} textAnchor="middle" dy="0.34em" fontSize={6.8} fontWeight={800}>
              <tspan fill="#fda4af">{atkStr}</tspan>
              <tspan fill="#64748b">/</tspan>
              <tspan fill={dmg > 0 ? "#fbbf24" : "#86efac"}>{defVal}</tspan>
            </text>
          </g>
        )}
      </g>
      {/* Always-visible pulsing red '!' check warning badge on a Necromancer in lethal danger */}
      {showLethal && (
        <g>
          <circle r={rad + 1.8} fill="none" stroke="#ef4444" strokeWidth={2}>
            <animate attributeName="r" values={`${rad + 1.2};${rad + 4.4};${rad + 1.2}`} dur="1.15s" repeatCount="indefinite" />
            <animate attributeName="opacity" values="0.95;0.2;0.95" dur="1.15s" repeatCount="indefinite" />
          </circle>
          <g transform={`translate(${-rad + 1.5},${-rad + 1.5})`}>
            <circle r={5.4} fill="#ef4444" opacity={0.65}>
              <animate attributeName="r" values="5.2;8.6;5.2" dur="1.15s" repeatCount="indefinite" />
              <animate attributeName="opacity" values="0.7;0;0.7" dur="1.15s" repeatCount="indefinite" />
            </circle>
            <circle r={5.4} fill="#dc2626" stroke="#11151b" strokeWidth={1.2}>
              <animate attributeName="fill" values="#dc2626;#ef4444;#dc2626" dur="1.15s" repeatCount="indefinite" />
            </circle>
            <text textAnchor="middle" dy="0.36em" fontSize={8.5} fontWeight={900} fill="#ffffff">
              !
            </text>
          </g>
        </g>
      )}
    </g>
  );
});

// ── layers ──────────────────────────────────────────────────────────────────

function Arrow({ spec, from, to, color, head, dash, width = 3 }: { spec: BoardSpec; from: number; to: number; color: string; head: string; dash?: string; width?: number }) {
  const [x1, y1, x2, y2] = [spec.px(from), spec.py(from), spec.px(to), spec.py(to)];
  const d = Math.hypot(x2 - x1, y2 - y1) || 1;
  const k = (d - 9) / d;
  return (
    <line
      x1={x1} y1={y1} x2={x1 + (x2 - x1) * k} y2={y1 + (y2 - y1) * k}
      stroke={color} strokeWidth={width} strokeDasharray={dash}
      markerEnd={`url(#${head})`} opacity={0.9}
    />
  );
}

function MarksLayer({ spec, m, hl, heads }: { spec: BoardSpec; m: Marks; hl?: boolean; heads: HeadIds }) {
  const c = (x: string) => (hl ? HL : x);
  const at = (i: number) => `translate(${spec.px(i)},${spec.py(i)})`;
  return (
    <g pointerEvents="none">
      {m.moves.map(([a, b], k) => (
        <Arrow key={`m${k}`} spec={spec} from={a} to={b} color={c(MOVE)} head={hl ? heads.hl : heads.move} />
      ))}
      {m.attacks.map(([a, b], k) => (
        <Arrow key={`a${k}`} spec={spec} from={a} to={b} color={c(ATTACK)} head={hl ? heads.hl : heads.attack} dash="5 3" />
      ))}
      {m.spawns.map(([i, u], k) => (
        <g key={`s${k}`} transform={at(i)}>
          <circle r={13} fill="none" stroke={c(SPAWN)} strokeWidth={2.5} />
          <text textAnchor="middle" y={22} fontSize={9} fill={c(SPAWN)}>+{u}</text>
        </g>
      ))}
      {m.holds.map((i, k) => (
        <circle key={`h${k}`} transform={at(i)} r={14} fill="none" stroke={c(MOVE)} strokeWidth={1.5} strokeDasharray="2 2" />
      ))}
      {m.kills.map((i, k) => (
        <g key={`k${k}`} transform={at(i)} stroke={c(ATTACK)} strokeWidth={3} strokeLinecap="round" opacity={0.9}>
          <line x1={-9} y1={-9} x2={9} y2={9} />
          <line x1={-9} y1={9} x2={9} y2={-9} />
        </g>
      ))}
      {m.unsummons.map((i, k) => (
        <g key={`u${k}`} transform={at(i)}>
          <circle r={13} fill="none" stroke={c(UNSUMMON)} strokeWidth={2.5} strokeDasharray="4 2" />
          <text textAnchor="middle" y={22} fontSize={8} fill={c(UNSUMMON)}>unsummon</text>
        </g>
      ))}
      {m.spares.map((i, k) => (
        <circle key={`p${k}`} transform={at(i)} r={14} fill="none" stroke={c("#9aa0a6")} strokeWidth={1.2} strokeDasharray="1 3" />
      ))}
      {m.noSpawns.map((i, k) => (
        <text key={`n${k}`} transform={at(i)} textAnchor="middle" dy="0.35em" fontSize={14} fill={c("#9aa0a6")}>∅</text>
      ))}
    </g>
  );
}

function DiffLayer({ spec, diff, marks, heads }: { spec: BoardSpec; diff: PositionDiff; marks: Marks | null; heads: HeadIds }) {
  const at = (i: number) => `translate(${spec.px(i)},${spec.py(i)})`;
  const labelled = new Set((marks?.moves ?? []).map(([a, b]) => `${a}-${b}`));
  return (
    <g pointerEvents="none">
      {[...diff.graveyardFlipped.entries()].map(([g, f]) => (
        <polygon
          key={`g${g}`}
          transform={`${at(g)} scale(0.93)`}
          points={spec.hexPoints}
          fill="none"
          stroke={f.next === null ? FLIP : SIDE_FILL[f.next]}
          strokeWidth={3}
        >
          <title>{`${spec.cellName(g)}: graveyard ${f.prev === null ? "unclaimed" : SIDE_NAME[f.prev]} → ${f.next === null ? "unclaimed" : SIDE_NAME[f.next]}`}</title>
        </polygon>
      ))}
      {[...diff.movedFrom.entries()]
        .filter(([a, b]) => !labelled.has(`${a}-${b}`))
        .map(([a, b]) => (
          <Arrow key={`t${a}`} spec={spec} from={a} to={b} color={TRAIL} head={heads.trail} dash="4 3" width={2.2} />
        ))}
      {[...diff.killed.keys()].map((i) => (
        <g key={`k${i}`} transform={at(i)} stroke={KILL} strokeLinecap="round" opacity={0.95}>
          <circle r={14} fill="none" strokeWidth={2} />
          <line x1={-7} y1={-7} x2={7} y2={7} strokeWidth={3} />
          <line x1={-7} y1={7} x2={7} y2={-7} strokeWidth={3} />
        </g>
      ))}
      {[...diff.unsummoned.keys()].map((i) => (
        <circle key={`u${i}`} transform={at(i)} r={14} fill="none" stroke={UNSUMMON} strokeWidth={2.2} strokeDasharray="4 2.5" />
      ))}
      {[...diff.spawned.keys()].map((i) => (
        <g key={`s${i}`} transform={at(i)}>
          <circle r={15} fill="none" stroke={SPAWN} strokeWidth={2} />
          <text x={-12} y={-9} textAnchor="middle" fontSize={11} fontWeight={700} fill={SPAWN}>+</text>
        </g>
      ))}
      {[...diff.damaged.entries()].map(([i, d]) => (
        <g key={`d${i}`} transform={at(i)}>
          <rect x={-HEX_R + 2} y={-HEX_R + 6} width={14} height={10} rx={3} fill={DAMAGE} />
          <text x={-HEX_R + 9} y={-HEX_R + 11} textAnchor="middle" dy="0.35em" fontSize={7.5} fontWeight={700} fill="#1b1f26">
            −{d.next - d.prev}
          </text>
        </g>
      ))}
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

/** Steps (1..speed) at which the unit on `from` first reaches each of its move targets. */
function moveLayers(d: DecodedBoard, from: number): Map<number, number> {
  const out = new Map<number, number>();
  const c = d.cells[from];
  if (c === 0) return out;
  const targets = new Set(moveTargets(d, from, { ignoreSpent: true }));
  const side = pieceSide(c);
  const u = UNITS[pieceUnit(c)];
  const seen = new Uint8Array(d.spec.cells);
  seen[from] = 1;
  let frontier = [from];
  for (let step = 1; step <= u.speed && frontier.length; step++) {
    const next: number[] = [];
    for (const cur of frontier) {
      for (const nb of d.spec.neighbors[cur]) {
        if (seen[nb]) continue;
        const occ = d.cells[nb];
        if (occ !== 0 && !u.flying && pieceSide(occ) !== side) continue;
        seen[nb] = 1;
        next.push(nb);
        if (targets.has(nb)) out.set(nb, step);
      }
    }
    frontier = next;
  }
  return out;
}

function hexTooltip(d: DecodedBoard, i: number): string {
  const parts = [d.spec.cellName(i)];
  const c = d.cells[i];
  if (c) {
    const u = UNITS[pieceUnit(c)];
    parts.push(`${SIDE_NAME[pieceSide(c)]} ${u.name} (${remainingHp(c, d.pstate[i])}/${u.defense} hp)`);
  } else {
    parts.push("empty");
  }
  if (d.spec.isGraveyard[i]) parts.push("graveyard");
  return parts.join(" · ");
}

const heatFill = (v: number) => {
  const t = Math.max(0, Math.min(1, v));
  return `hsla(${(1 - t) * 210 + t * 20}, 90%, 55%, ${0.12 + 0.5 * t})`;
};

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
  /** Coords / Diff / Threats toggles (default `!compact`). */
  showControls?: boolean;
  /** Called with the hovered or pinned cell (null when none). */
  onInspectCell?: (cell: number | null) => void;
}

/** Position `pos` with `label` drawn on it, `hl` on top in gold, and the
 *  changes from `prevPos`. Works for 7×7 and 10×10; renders an error card
 *  for an invalid payload instead of throwing. */
export const TurnBoard = memo(function TurnBoard(props: TurnBoardProps) {
  const {
    pos,
    prevPos = null,
    label,
    hl,
    aux,
    coords: coordsProp = false,
    title,
    maxWidth = 340,
    compact = false,
    interactive = true,
    hideInspector = false,
    onInspectCell,
  } = props;
  const showHud = props.showHud ?? !compact;
  const showControls = props.showControls ?? !compact;

  const uid = useId().replace(/:/g, "");
  const heads: HeadIds = useMemo(
    () => ({ move: `${uid}-head-move`, attack: `${uid}-head-attack`, hl: `${uid}-head-hl`, trail: `${uid}-head-trail` }),
    [uid],
  );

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
  /** Attacking side of the threat overlay, or null when off. */
  const [threatSide, setThreatSide] = useState<number | null>(null);

  const diff = useMemo(
    () => (diffOn && prev && d ? diffPositions(prev, d, marks ?? undefined) : null),
    [diffOn, prev, d, marks],
  );
  const summary = useMemo(() => (d ? summarizeBoard(d) : null), [d]);

  const [hovered, setHovered] = useState<number | null>(null);
  const [pinned, setPinned] = useState<number | null>(null);
  // A new board size invalidates any cell index we hold.
  useEffect(() => {
    setHovered(null);
    setPinned(null);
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

  const hover = useMemo(() => {
    if (!d || active === null || d.cells[active] === 0) return null;
    return {
      layers: moveLayers(d, active),
      threats: new Set(threatCells(d, active, { ignoreSpent: true })),
      side: pieceSide(d.cells[active]),
    };
  }, [d, active]);

  const threatOverlay = useMemo(() => {
    if (!d || threatSide === null) return null;
    const hit = new Uint8Array(d.spec.cells);
    for (let i = 0; i < d.spec.cells; i++) {
      const c = d.cells[i];
      if (c === 0 || pieceSide(c) !== threatSide) continue;
      for (const t of threatCells(d, i, { ignoreSpent: true })) hit[t] = 1;
    }
    const necro = summary?.sides[1 - threatSide].necroCell ?? null;
    return { hit, necro: necro !== null && hit[necro] ? necro : null };
  }, [d, threatSide, summary]);

  const clickCell = useCallback(
    (i: number) => setPinned((p) => (p === i ? null : i)),
    [],
  );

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

  const spec = d.spec;
  const at = (i: number) => `translate(${spec.px(i)},${spec.py(i)})`;
  const cells = Array.from({ length: spec.cells }, (_, i) => i);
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
              <button type="button" {...pill(coordsOn)} style={{ padding: "0.1rem 0.5rem", fontSize: "0.72rem" }} onClick={() => setCoordsOn((v) => !v)}>
                Coords
              </button>
              {hasPrev && (
                <button type="button" {...pill(diffOn)} style={{ padding: "0.1rem 0.5rem", fontSize: "0.72rem" }} onClick={() => setDiffOn((v) => !v)}>
                  Diff
                </button>
              )}
              <button
                type="button"
                {...pill(threatSide !== null)}
                style={{ padding: "0.1rem 0.5rem", fontSize: "0.72rem" }}
                title="Cells the enemy (the side not to move) could strike this turn"
                onClick={() => setThreatSide((t) => (t === null ? 1 - d.side : null))}
              >
                Threats
              </button>
              {threatSide !== null && (
                <button
                  type="button"
                  style={{ padding: "0.1rem 0.45rem", fontSize: "0.72rem", display: "inline-flex", alignItems: "center", gap: 3 }}
                  title="Switch which side's threats are shown"
                  onClick={() => setThreatSide((t) => (t === null ? null : 1 - t))}
                >
                  <span style={{ width: 7, height: 7, borderRadius: "50%", background: SIDE_FILL[threatSide] }} />
                  {SIDE_NAME[threatSide]}
                </button>
              )}
            </div>
          )}
        </div>
      )}
      <svg
        viewBox={`0 0 ${spec.svgW.toFixed(1)} ${spec.svgH.toFixed(1)}`}
        width="100%"
        style={{ display: "block", background: BG, borderRadius: 8, aspectRatio: `${spec.svgW} / ${spec.svgH}`, height: "auto" }}
        role="img"
        aria-label={`${d.n}×${d.n} Minions position, turn ${d.turn}`}
        onMouseLeave={interactive ? () => setHovered(null) : undefined}
      >
        <defs>
          {(Object.keys(HEAD_COLOR) as HeadKind[]).map((k) => (
            <marker key={k} id={heads[k]} viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill={HEAD_COLOR[k]} />
            </marker>
          ))}
        </defs>

        {/* Hexes: the only layer that takes the pointer. */}
        {cells.map((i) => {
          const grave = spec.isGraveyard[i];
          return (
            <g
              key={i}
              transform={at(i)}
              onMouseEnter={interactive ? () => setHovered(i) : undefined}
              onClick={interactive ? () => clickCell(i) : undefined}
              style={interactive ? { cursor: "pointer" } : undefined}
            >
              <title>{hexTooltip(d, i)}</title>
              <polygon
                points={spec.hexPoints}
                fill={grave ? GRAVE_FILL : CELL_FILL}
                stroke={i === active ? "#e6ebf2" : "#454b55"}
                strokeWidth={i === active ? 2 : 1}
              />
              {grave && <polygon points={spec.hexPoints} transform="scale(0.8)" fill="none" stroke={GRAVE_RING} strokeWidth={1.5} pointerEvents="none" />}
              {grave && d.cells[i] === 0 && (
                <text textAnchor="middle" dy="0.35em" fontSize={15} fill="#9a8f74" pointerEvents="none">†</text>
              )}
            </g>
          );
        })}

        <g pointerEvents="none">
          {aux &&
            cells.map((i) =>
              aux[i] != null && Number.isFinite(aux[i]) && aux[i] > 0 ? (
                <polygon key={`x${i}`} transform={`${at(i)} scale(0.92)`} points={spec.hexPoints} fill={heatFill(aux[i])} />
              ) : null,
            )}
          {threatOverlay &&
            cells.map((i) =>
              threatOverlay.hit[i] ? (
                <polygon
                  key={`th${i}`}
                  transform={`${at(i)} scale(0.86)`}
                  points={spec.hexPoints}
                  fill={threatSide === 0 ? "rgba(234,179,8,0.16)" : "rgba(59,130,246,0.18)"}
                  stroke={ATTACK}
                  strokeOpacity={0.45}
                  strokeWidth={1}
                  strokeDasharray="3 2"
                />
              ) : null,
            )}
          {hover &&
            cells.map((i) =>
              hover.threats.has(i) ? (
                <polygon
                  key={`ht${i}`}
                  transform={`${at(i)} scale(0.9)`}
                  points={spec.hexPoints}
                  fill={d.cells[i] !== 0 ? "rgba(255,90,90,0.32)" : "rgba(255,90,90,0.12)"}
                  stroke={ATTACK}
                  strokeOpacity={0.6}
                  strokeWidth={d.cells[i] !== 0 ? 2 : 0.8}
                />
              ) : null,
            )}
          {hover &&
            [...hover.layers.entries()].map(([i, step]) => (
              <g key={`hm${i}`} transform={at(i)}>
                <circle r={5} fill={SIDE_FILL[hover.side]} opacity={0.85 - 0.18 * (step - 1)} />
                {step > 1 && (
                  <text y={13} textAnchor="middle" fontSize={7} fill="#cbd5e1">{step}</text>
                )}
              </g>
            ))}
        </g>

        {cells.map((i) => {
          if (d.cells[i] === 0) return null;
          const isLethal =
            d.winner === 0 &&
            ((summary?.sides[0].necroCell === i && !!summary.sides[0].necroThreats?.lethal) ||
              (summary?.sides[1].necroCell === i && !!summary.sides[1].necroThreats?.lethal));
          return (
            <g key={`p${i}`} transform={at(i)}>
              <Piece cell={d.cells[i]} pstate={d.pstate[i]} grave={spec.isGraveyard[i]} lethal={isLethal} />
            </g>
          );
        })}

        {threatOverlay?.necro != null && (
          <g transform={at(threatOverlay.necro)} pointerEvents="none">
            <circle r={16} fill="none" stroke={KILL} strokeWidth={2.5}>
              <animate attributeName="r" values="15;19;15" dur="1.2s" repeatCount="indefinite" />
              <animate attributeName="opacity" values="1;0.35;1" dur="1.2s" repeatCount="indefinite" />
            </circle>
          </g>
        )}

        {diff && <DiffLayer spec={spec} diff={diff} marks={marks} heads={heads} />}
        {marks && <MarksLayer spec={spec} m={marks} heads={heads} />}
        {hlMarks && <MarksLayer spec={spec} m={hlMarks} hl heads={heads} />}

        {coordsOn && (
          <g pointerEvents="none">
            {cells.map((i) => (
              <text key={`c${i}`} transform={at(i)} textAnchor="middle" y={-11} fontSize={8} fill="#8a909a">
                {spec.cellName(i)}
              </text>
            ))}
          </g>
        )}
      </svg>

      {showHud && summary ? (
        <EconomyHud board={d} diff={diff} summary={summary} compact={maxWidth < 420} />
      ) : (
        <div style={{ fontSize: 12, color: "var(--text-muted)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
          {d.n}×{d.n} · turn {d.turn} · {d.side === 0 ? "yellow" : "blue"} to move · ${d.money[0]} / ${d.money[1]}
          {d.winner ? ` · ${["", "yellow wins", "blue wins", "draw"][d.winner]}` : ""}
        </div>
      )}

      {interactive && !hideInspector && active !== null && (
        <UnitInspectorCard board={d} cell={active} pinned={pinned !== null} onUnpin={() => setPinned(null)} />
      )}
    </div>
  );
});
