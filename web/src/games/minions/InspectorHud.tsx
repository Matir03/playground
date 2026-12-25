/** Shared Minions inspection widgets: the error boundary, the board variant
 *  badge, the economy HUD, the hex / unit inspector, the turn breakdown and
 *  the keyboard shortcut help modal.
 *
 *  Everything here reads a `DecodedBoard` (either size) through the pure
 *  helpers in `boardModel.ts` / `turnLabels.ts`, so the same card works for
 *  the live board, a lattice candidate, a recording or a tree node.
 */

import {
  Component,
  Fragment,
  useEffect,
  useMemo,
  useState,
  type CSSProperties,
  type ErrorInfo,
  type ReactNode,
} from "react";
import { useRegisteredShortcuts, type RegisteredShortcut } from "../../lib/shortcuts";
import {
  type BoardSize,
  type BoardSummary,
  type DecodedBoard,
  ADJ_WINDOW,
  PHASE_ATTACK,
  attackersOfCell,
  canAttackPiece,
  canMovePiece,
  damageOn,
  effectiveUnitStatsAt,
  getBoardSpec,
  hasAttacked,
  hasMoved,
  isExhausted,
  necroSpecFor,
  pieceSide,
  pieceUnit,
  remainingHpAt,
  spawnCells,
  summarizeBoard,
  unitCouldAttack,
  unitDefFor,
} from "./boardModel";
import type { PositionDiff } from "./diff";
import { TERRAINS, durationBadgesOf, formatSpellName } from "./spells";
import { UnitIcon } from "./TurnBoard";
import { parseTurnBreakdown, type TurnNonCombatMove } from "./turnLabels";
import { FALLBACK_UNIT_CHARS, FALLBACK_UNIT_NAMES, SIDE_FILL, SIDE_NAME, UNITS, UNIT_BY_CH, formatUnitAttack, type UnitDef } from "./units";

// ── small shared bits ───────────────────────────────────────────────────────

const ROW: CSSProperties = { display: "flex", alignItems: "center", flexWrap: "wrap", gap: "0.35rem" };
const MUTED: CSSProperties = { opacity: 0.68, fontSize: "0.78em" };
const SECTION_TITLE: CSSProperties = {
  fontSize: "0.7rem",
  fontWeight: 700,
  letterSpacing: "0.06em",
  textTransform: "uppercase",
  opacity: 0.6,
};

const capitalize = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const signed = (v: number) => (v > 0 ? `+${v}` : `${v}`);

function SideDot({ side, size = 9 }: { side: number; size?: number }) {
  return (
    <span
      aria-hidden
      style={{
        display: "inline-block",
        width: size,
        height: size,
        borderRadius: "50%",
        background: SIDE_FILL[side] ?? "#888",
        boxShadow: "0 0 0 1px rgba(0,0,0,0.25)",
        flex: "0 0 auto",
      }}
    />
  );
}

function Delta({ v, suffix = "" }: { v: number | undefined; suffix?: string }) {
  if (!v) return null;
  return (
    <span style={{ fontSize: "0.78em", fontWeight: 600, color: v > 0 ? "var(--ok)" : "var(--danger)" }}>
      {signed(v)}
      {suffix}
    </span>
  );
}

// ── ErrorBoundary ───────────────────────────────────────────────────────────

export interface ErrorBoundaryProps {
  children?: ReactNode;
  /** Heading of the fallback banner. */
  title?: string;
  /** Called after the boundary clears its error (the Reset button). */
  onReset?: () => void;
  /** Shows a Back button in the fallback (say, back to the menu). */
  onBack?: () => void;
  backLabel?: string;
  /** Any change of this value clears a caught error (say, the current route). */
  resetKey?: unknown;
}

interface ErrorBoundaryState {
  error: Error | null;
}

/** Catches render errors below it and shows a friendly `.error-banner` with
 *  Reset (re-render the children) and, when `onBack` is given, Back. */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: unknown): ErrorBoundaryState {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("ErrorBoundary caught:", error, info.componentStack);
  }

  componentDidUpdate(prev: ErrorBoundaryProps): void {
    if (this.state.error && !Object.is(prev.resetKey, this.props.resetKey)) this.setState({ error: null });
  }

  private reset = () => {
    this.setState({ error: null });
    this.props.onReset?.();
  };

  private back = () => {
    this.setState({ error: null });
    this.props.onBack?.();
  };

  render(): ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div className="error-banner" role="alert" style={{ flexDirection: "column", gap: "0.5rem" }}>
        <strong>{this.props.title ?? "Something went wrong rendering this view."}</strong>
        <code style={{ whiteSpace: "pre-wrap", wordBreak: "break-word", fontSize: "0.8rem" }}>
          {error.message || String(error)}
        </code>
        <div style={ROW}>
          <button type="button" className="btn btn--sm" onClick={this.reset}>
            Reset
          </button>
          {this.props.onBack && (
            <button type="button" className="btn btn--sm btn--subtle" onClick={this.back}>
              ← {this.props.backLabel ?? "Back"}
            </button>
          )}
        </div>
      </div>
    );
  }
}

// ── VariantBadge ────────────────────────────────────────────────────────────

export interface VariantBadgeProps {
  /** Board size (7 or 10); anything else shows `?×?`. */
  boardN?: number | null;
  /** `live`, `lattice`, `steps`, `classic`, `recording`, `tree`, ... */
  mode?: string | null;
  /** Optional extra tag (say, a generation or a checkpoint name). */
  extra?: ReactNode;
  title?: string;
}

/** A compact pill: `7×7 · live` (`.badge--7`) or `10×10 · tree` (`.badge--10`), plus an optional extra tag. */
export function VariantBadge({ boardN, mode, extra, title }: VariantBadgeProps) {
  const known = boardN === 7 || boardN === 10;
  const size = known ? `${boardN}×${boardN}` : "?×?";
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem" }} title={title}>
      <span className={`variant-badge ${known ? `badge--${boardN}` : "badge--muted"}`}>
        {size}
        {mode && <span style={{ opacity: 0.75, fontWeight: 500 }}>· {mode}</span>}
      </span>
      {extra != null && extra !== false && <span className="badge badge--muted">{extra}</span>}
    </span>
  );
}

// ── EconomyHud ──────────────────────────────────────────────────────────────

/** Mini SVG sparkline of the net-worth balance history (yellow minus blue, oldest first). */
export function NetWorthSparkline({ values, width = 64, height = 20 }: { values: number[]; width?: number; height?: number }) {
  if (values.length === 0) return null;
  const maxAbs = Math.max(1, ...values.map((v) => Math.abs(v)));
  const pad = 2;
  const x = (k: number) => pad + (values.length === 1 ? (width - 2 * pad) / 2 : (k * (width - 2 * pad)) / (values.length - 1));
  const y = (v: number) => height / 2 - (v / maxAbs) * (height / 2 - pad);
  const last = values[values.length - 1];
  const color = last > 0 ? SIDE_FILL[0] : last < 0 ? SIDE_FILL[1] : "#9aa4b2";
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={{ display: "block", flex: "0 0 auto" }}>
      <title>{`Net-worth balance, last ${values.length} turns (yellow − blue): ${values.map(signed).join(", ")}`}</title>
      <line x1={0} x2={width} y1={height / 2} y2={height / 2} stroke="currentColor" strokeOpacity={0.25} strokeDasharray="2 2" />
      <polyline
        points={values.map((v, k) => `${x(k).toFixed(1)},${y(v).toFixed(1)}`).join(" ")}
        fill="none"
        stroke={color}
        strokeWidth={1.6}
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle cx={x(values.length - 1)} cy={y(last)} r={2.2} fill={color} />
    </svg>
  );
}

export interface EconomyHudProps {
  board: DecodedBoard;
  /** Swings since the previous position, shown as `+Δ`s. */
  diff?: PositionDiff | null;
  /** One line per side, without reinforcements or the sparkline. */
  compact?: boolean;
  /** Vertical stacked layout for embedding cleanly inside the side panel. */
  stacked?: boolean;
  /** A precomputed `summarizeBoard(board)`, to skip recomputing it. */
  summary?: BoardSummary;
}

/** Yellow vs Blue strip: gold, income, graveyards, necromancer health and
 *  threat, reinforcements, net-worth balance and turns left. */
export function EconomyHud({ board, diff, compact = false, stacked = false, summary: given }: EconomyHudProps) {
  const summary = useMemo(() => given ?? summarizeBoard(board), [given, board]);
  const toWin = board.spec.graveyardsToWin;
  const nwd = summary.netWorthDiff;
  const leader = nwd > 0 ? 0 : nwd < 0 ? 1 : null;
  const over = board.winner !== 0;

  const sideBox = (s: 0 | 1) => {
    const ss = summary.sides[s];
    const toMove = !over && board.side === s;
    const held = ss.graveyards;
    const gyClass = held >= toWin ? "badge--ok" : held === toWin - 1 ? "badge--warn" : "badge--muted";
    const threats = ss.necroThreats;
    const threatBadge =
      ss.necroCell === null ? (
        <span className="badge badge--danger">no necromancer</span>
      ) : threats?.lethal ? (
        <span className="badge badge--danger" title={`${threats.attackers.length} attacker(s), ${threats.totalDamage} damage${threats.hasUnsummon ? " + unsummon" : ""}`}>
          LETHAL
        </span>
      ) : threats && threats.attackers.length > 0 ? (
        <span className="badge badge--warn" title={`${threats.totalDamage} damage from ${threats.attackers.length} attacker(s)`}>
          threat ×{threats.attackers.length}
        </span>
      ) : null;
    const reinf = board.reinforcements[s];
    const necroSpec = board.necros?.[s];
    const sp = board.spells;
    const handCount = sp ? sp.hands[s].reduce((a, b) => a + b, 0) : 0;
    const drain = sp ? sp.manaDrains[s] : 0;
    return (
      <div
        className="hud-side"
        data-side={s === 0 ? "yellow" : "blue"}
        style={{
          flexWrap: "wrap",
          boxShadow: toMove ? `0 0 0 2px ${SIDE_FILL[s]}55` : undefined,
          rowGap: "0.25rem",
        }}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", fontWeight: 700 }}>
          <SideDot side={s} />
          {SIDE_NAME[s]}
          {toMove && <span title="to move" style={{ fontSize: "0.7em", opacity: 0.7 }}>▶</span>}
        </span>
        {necroSpec && necroSpec.name !== "basic" && (
          <span className="badge badge--accent" title={necroSpec.label} style={{ fontSize: "0.68rem" }}>
            {necroSpec.name}
          </span>
        )}
        <span title="Gold">
          ${ss.money} <Delta v={diff?.moneyDelta[s]} />
        </span>
        <span title="Income at the end of this side's turn" style={MUTED}>
          +{ss.income}/t
        </span>
        <span className={`badge ${gyClass}`} title={`Graveyards held / needed to win (${held >= toWin ? "winning" : `${toWin - held} more`})`}>
          † {held}/{toWin}
          {diff?.graveyardDelta[s] ? <Delta v={diff.graveyardDelta[s]} /> : null}
        </span>
        {sp && (
          <span
            className="badge"
            style={{ background: "rgba(139,92,246,0.18)", color: "#c4b5fd", border: "1px solid rgba(139,92,246,0.35)" }}
            title={
              toMove
                ? `Active mana: ${sp.infMana ? "∞" : sp.mana}${sp.manaDebt > 0 ? ` (debt ${sp.manaDebt})` : ""} · ${handCount} spell(s) in hand`
                : `${handCount} spell(s) in hand${drain > 0 ? ` · ${drain} mana drained next turn` : ""}`
            }
          >
            ✦{handCount}
            {toMove && (
              <>
                {" · "}
                {sp.infMana ? "∞M" : `${sp.mana}M`}
                {sp.manaDebt > 0 ? ` (−${sp.manaDebt})` : ""}
              </>
            )}
            {drain > 0 && ` ↓${drain}`}
          </span>
        )}
        {threatBadge}
        {!compact && (
          <span title="Net worth (gold + units + reinforcements at cost)" style={MUTED}>
            nw {ss.netWorth} <Delta v={diff?.netWorthDelta[s]} />
          </span>
        )}
        {!compact &&
          reinf.map((cnt, slot) => {
            if (!cnt) return null;
            const u = slot + 1;
            const uDef = unitDefFor(board, s, u);
            return (
              <span
                key={u}
                className="badge badge--muted"
                title={`${cnt} ${uDef.name}${cnt > 1 ? "s" : ""} in reinforcements`}
                style={{ fontFamily: "var(--font-mono)", padding: "0.05rem 0.4rem" }}
              >
                {uDef.ch}×{cnt}
                {diff?.reinfDelta[s][slot] ? <Delta v={diff.reinfDelta[s][slot]} /> : null}
              </span>
            );
          })}
      </div>
    );
  };

  const showScoreboard = board.pointsToWin > 1;
  const scoreboardPill = showScoreboard ? (
    <div
      className={`mp-scoreboard-pill${board.postResetSameTurn ? " mp-scoreboard-pill--reset" : ""}`}
      title={
        board.postResetSameTurn
          ? `Match score: Yellow ${board.scores[0]} – ${board.scores[1]} Blue (first to ${board.pointsToWin}). Board just reset mid-turn — ${SIDE_NAME[board.side]} continues as opener.`
          : `Match score: Yellow ${board.scores[0]} – ${board.scores[1]} Blue (first to ${board.pointsToWin})`
      }
    >
      <span className="mp-scoreboard-side">
        <SideDot side={0} size={7} />
        <span>Y {board.scores[0]}</span>
      </span>
      <span className="mp-scoreboard-sep">–</span>
      <span className="mp-scoreboard-side">
        <span>{board.scores[1]} B</span>
        <SideDot side={1} size={7} />
      </span>
      <span className="mp-scoreboard-target">(to {board.pointsToWin})</span>
      {board.postResetSameTurn && (
        <span className="mp-scoreboard-reset-cue" title="Board reset mid-turn; same turn continues without spawning">
          ↺ reset
        </span>
      )}
    </div>
  ) : null;

  const balanceRow = (
    <div
      className={stacked ? "hud-balance-row" : undefined}
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: stacked ? "space-between" : undefined,
        gap: "0.45rem",
        fontSize: stacked ? "0.78rem" : "0.82rem",
        width: stacked ? "100%" : undefined,
      }}
    >
      <span
        title={
          board.turnCap === 0
            ? "Net worth, yellow minus blue (no turn cap)"
            : board.pointsToWin > 1
              ? `Net worth, yellow minus blue (tiebreak at turn ${board.turnCap} cap if match points are equal)`
              : `Net worth, yellow minus blue (what the turn ${board.turnCap} cap is decided on)`
        }
        style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem" }}
      >
        {leader !== null && <SideDot side={leader} size={7} />}
        <strong>NW {signed(nwd)}</strong>
      </span>
      {!compact && <NetWorthSparkline values={board.nwHist.slice(-ADJ_WINDOW)} width={stacked ? 72 : 64} height={stacked ? 18 : 20} />}
      {over ? (
        <span className={`badge ${board.winner === 3 ? "badge--muted" : "badge--ok"}`}>
          {board.winner === 3 ? "draw" : `${SIDE_NAME[board.winner - 1]} wins`}
        </span>
      ) : summary.turnsLeft === null ? (
        <span title={`Turn ${board.turn}; no turn cap (play to necromancer kill or graveyard win)`} style={MUTED}>
          Turn {board.turn} · ∞
        </span>
      ) : (
        <span title={`Turn ${board.turn}/${board.turnCap}; ${summary.turnsLeft} turn(s) before the cap`} style={MUTED}>
          T{board.turn}/{board.turnCap} · {summary.turnsLeft} left
        </span>
      )}
    </div>
  );

  return (
    <div
      className={`hud-strip${stacked ? " hud-strip--stacked" : ""}`}
      style={compact ? { padding: "0.4rem 0.55rem", gap: "0.4rem 0.6rem" } : undefined}
    >
      {stacked && scoreboardPill}
      {sideBox(0)}
      {stacked ? (
        <>
          {sideBox(1)}
          {balanceRow}
        </>
      ) : (
        <>
          {scoreboardPill}
          {balanceRow}
          {sideBox(1)}
        </>
      )}
    </div>
  );
}

// ── EvalBar ─────────────────────────────────────────────────────────────────

export interface EvalBarProps {
  /** Win probability in `[0, 1]` from `side`'s (the mover's) perspective. */
  value: number;
  /** Optional previous turn's win probability in `[0, 1]` from the same side's perspective. */
  prevValue?: number;
  /** Side that `value` (and `prevValue`) is measured for (`0` = Yellow, `1` = Blue). */
  side: 0 | 1;
}

const clamp01 = (v: number) => (Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0.5);

/** Compact dark-mode Yellow / Blue win-probability bar converting mover-POV
 *  `value` in `[0, 1]` to Yellow% / Blue% plus an optional delta indicator. */
export function EvalBar({ value, prevValue, side }: EvalBarProps) {
  const v = clamp01(value);
  const yellowProb = side === 0 ? v : 1 - v;
  const blueProb = 1 - yellowProb;
  const yellowPct = Math.round(yellowProb * 100);
  const bluePct = 100 - yellowPct;
  const hasPrev = prevValue !== undefined && Number.isFinite(prevValue);
  const prevClamped = hasPrev ? clamp01(prevValue) : null;
  const delta = prevClamped !== null ? v - prevClamped : null;
  const deltaPct = delta !== null ? delta * 100 : null;
  const deltaColor =
    delta !== null
      ? delta > 0.005
        ? "var(--ok)"
        : delta < -0.005
          ? "var(--danger)"
          : "var(--text-muted)"
      : undefined;
  const title =
    `Win probability — Yellow ${(yellowProb * 100).toFixed(1)}% · Blue ${(blueProb * 100).toFixed(1)}%` +
    ` (${SIDE_NAME[side]} POV: ${(v * 100).toFixed(1)}%` +
    (prevClamped !== null ? `, prev ${(prevClamped * 100).toFixed(1)}%` : "") +
    ")";

  return (
    <span
      role="meter"
      aria-label="Win probability"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={yellowPct}
      title={title}
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: "0.38rem",
        fontSize: "0.76rem",
        fontVariantNumeric: "tabular-nums",
        padding: "0.14rem 0.45rem",
        borderRadius: "var(--radius-sm)",
        background: "var(--surface-dark)",
        border: "1px solid var(--border)",
        lineHeight: 1.2,
      }}
    >
      <span
        style={{
          color: "#facc15",
          fontWeight: yellowPct >= bluePct ? 700 : 500,
          minWidth: "2.25em",
          textAlign: "right",
        }}
      >
        {yellowPct}%
      </span>
      <span
        aria-hidden
        style={{
          position: "relative",
          display: "inline-flex",
          width: 108,
          height: 9,
          borderRadius: 999,
          overflow: "hidden",
          background: "var(--surface-dark-2)",
          boxShadow: "inset 0 0 0 1px rgba(255,255,255,0.08)",
          flex: "0 0 auto",
        }}
      >
        <span
          style={{
            width: `${(yellowProb * 100).toFixed(1)}%`,
            background: "linear-gradient(90deg, #ca8a04, #eab308)",
            transition: "width 220ms ease",
          }}
        />
        <span
          style={{
            flex: 1,
            background: "linear-gradient(90deg, #2563eb, #3b82f6)",
          }}
        />
        <span
          style={{
            position: "absolute",
            left: "50%",
            top: 0,
            bottom: 0,
            width: 1,
            background: "rgba(17,21,27,0.8)",
            transform: "translateX(-0.5px)",
          }}
        />
      </span>
      <span
        style={{
          color: "#60a5fa",
          fontWeight: bluePct > yellowPct ? 700 : 500,
          minWidth: "2.25em",
        }}
      >
        {bluePct}%
      </span>
      {deltaPct !== null && (
        <span
          style={{
            color: deltaColor,
            fontWeight: 600,
            fontSize: "0.72rem",
          }}
          title={`${SIDE_NAME[side]} POV change vs previous eval`}
        >
          {Math.abs(deltaPct) < 0.5
            ? "±0%"
            : `${deltaPct > 0 ? "+" : "\u2212"}${Math.round(Math.abs(deltaPct))}%`}
        </span>
      )}
    </span>
  );
}

// ── UnitInspectorCard ───────────────────────────────────────────────────────

type KeywordKey =
  | "necromancer"
  | "flying"
  | "lumbering"
  | "persistent"
  | "spawn"
  | "flurry"
  | "blink"
  | "ward"
  | "infMana"
  | "terrainSpawn";

const KEYWORD_KEYS: readonly KeywordKey[] = [
  "necromancer",
  "flying",
  "lumbering",
  "persistent",
  "spawn",
  "flurry",
  "blink",
  "ward",
  "infMana",
  "terrainSpawn",
];

const KEYWORD_GLOSSARY: Record<KeywordKey, { title: string; rule: string }> = {
  necromancer: {
    title: "Necromancer",
    rule: "Leader unit — losing your Necromancer loses the board immediately. Basic & most advanced Necromancers attack with Unsummon.",
  },
  flying: {
    title: "Flying",
    rule: "Moves freely through enemy units and over water/Flood; may land on, stand on, or spawn onto water hexes.",
  },
  lumbering: {
    title: "Lumbering",
    rule: "Cannot both move and attack in the same turn — moving forfeits this unit's attack for that turn.",
  },
  persistent: {
    title: "Persistent",
    rule: "Immune to Unsummon — takes 1 damage per * instead of bouncing back to reinforcements. May enter Whirlwind.",
  },
  spawn: {
    title: "Spawn",
    rule: "Friendly reinforcements may spawn on adjacent empty hexes during the spawn phase (newly spawned units are exhausted and cannot spawn-chain).",
  },
  flurry: {
    title: "Flurry",
    rule: "May split numeric damage (or multiple * stars) across multiple attacks and targets in the same turn.",
  },
  blink: {
    title: "Blink",
    rule: "Exiling this non-exhausted minion returns it to your reinforcements instead of losing it.",
  },
  ward: {
    title: "Ward",
    rule: "Opponent must pay +1 extra mana per Ward stack to target this unit with spells.",
  },
  infMana: {
    title: "Infinite Mana",
    rule: "Mana Necromancer: never runs out of mana for casting spells.",
  },
  terrainSpawn: {
    title: "Terrain Spawn",
    rule: "May natively place its associated elemental terrain on an empty hex without spending a spell card or mana.",
  },
};

function keywordsOfUnitDef(def: UnitDef): KeywordKey[] {
  return KEYWORD_KEYS.filter((k) => {
    if (k === "ward") return (def.ward ?? 0) > 0;
    if (k === "terrainSpawn") return (def.terrainSpawn?.length ?? 0) > 0;
    return !!def[k];
  });
}

function KeywordBadges({ keywords }: { keywords: readonly KeywordKey[] }) {
  const [open, setOpen] = useState<KeywordKey | null>(null);
  const active = open && keywords.includes(open) ? open : null;
  if (keywords.length === 0) return null;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.3rem" }}>
      <div style={ROW}>
        {keywords.map((k) => {
          const isOpen = active === k;
          const info = KEYWORD_GLOSSARY[k];
          return (
            <button
              key={k}
              type="button"
              className="badge badge--accent"
              aria-expanded={isOpen}
              aria-pressed={isOpen}
              title={`${info.title}: ${info.rule} (click to ${isOpen ? "hide" : "show"} details)`}
              onClick={() => setOpen((cur) => (cur === k ? null : k))}
              style={{
                cursor: "pointer",
                border: isOpen ? "1px solid var(--accent)" : "1px solid transparent",
                boxShadow: isOpen ? "0 0 0 1px var(--accent)" : undefined,
                display: "inline-flex",
                alignItems: "center",
                gap: "0.22rem",
              }}
            >
              <span>{k}</span>
              <span aria-hidden style={{ fontSize: "0.7em", opacity: 0.75 }}>
                {isOpen ? "▴" : "▾"}
              </span>
            </button>
          );
        })}
      </div>
      {active && (
        <div
          role="note"
          style={{
            padding: "0.38rem 0.55rem",
            borderRadius: "var(--radius-sm)",
            background: "var(--surface-subtle)",
            border: "1px solid var(--border)",
            borderLeft: "3px solid var(--accent)",
            fontSize: "0.76rem",
            lineHeight: 1.38,
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "space-between",
            gap: "0.5rem",
          }}
        >
          <span>
            <strong style={{ color: "var(--text)" }}>{KEYWORD_GLOSSARY[active].title}:</strong>{" "}
            <span style={{ color: "var(--text-muted)" }}>{KEYWORD_GLOSSARY[active].rule}</span>
          </span>
          <button
            type="button"
            onClick={() => setOpen(null)}
            aria-label="Close keyword description"
            style={{
              background: "none",
              border: "none",
              padding: "0 0.15rem",
              cursor: "pointer",
              color: "var(--text-muted)",
              fontSize: "0.75rem",
              lineHeight: 1,
              flex: "0 0 auto",
            }}
          >
            ✕
          </button>
        </div>
      )}
    </div>
  );
}

function CompactKeywordPills({ keywords }: { keywords: readonly KeywordKey[] }) {
  if (keywords.length === 0) return null;
  return (
    <div className="unit-inspector-keywords--compact">
      {keywords.map((k) => {
        const info = KEYWORD_GLOSSARY[k];
        return (
          <span
            key={k}
            className="unit-inspector-kw-pill"
            title={`${info.title}: ${info.rule}`}
          >
            {k}
          </span>
        );
      })}
    </div>
  );
}

export interface UnitInspectorCardProps {
  board: DecodedBoard;
  /** The inspected cell; null shows `templateUnit` preview (if given) or an idle box. */
  cell: number | null;
  /** Optional buyable/roster unit preview shown when `cell === null`. */
  templateUnit?: { unit: number; side: number } | null;
  pinned?: boolean;
  onUnpin?: () => void;
  /** Custom idle hint shown when no hex is inspected (`""` renders a clean empty container). */
  hint?: string;
  /** Compact fixed-height hover layout: shows only header, stats, and keywords. */
  compact?: boolean;
  className?: string;
  style?: CSSProperties;
}

function HpPips({ hp, max }: { hp: number; max: number }) {
  return (
    <span style={{ display: "inline-flex", gap: 2, marginLeft: 4 }} aria-hidden>
      {Array.from({ length: max }, (_, k) => (
        <span
          key={k}
          style={{
            width: 6,
            height: 6,
            borderRadius: 2,
            background: k < hp ? "var(--ok)" : "transparent",
            border: `1px solid ${k < hp ? "var(--ok)" : "var(--danger)"}`,
          }}
        />
      ))}
    </span>
  );
}

function Stat({ k, children }: { k: string; children: ReactNode }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", minWidth: 0 }}>
      <span style={{ ...SECTION_TITLE, fontSize: "0.64rem" }}>{k}</span>
      <span style={{ fontWeight: 600 }}>{children}</span>
    </div>
  );
}

/** A threat list: who could strike `cell` this turn (enemy units treated as fresh). */
function ThreatSummary({ board, cell, attackerSide }: { board: DecodedBoard; cell: number; attackerSide: number }) {
  const atk = useMemo(() => attackersOfCell(board, cell, attackerSide, { ignoreSpent: true }), [board, cell, attackerSide]);
  const c = board.cells[cell];
  if (atk.attackers.length === 0) {
    return (
      <div style={{ ...ROW, ...MUTED }}>
        <SideDot side={attackerSide} size={7} /> no {SIDE_NAME[attackerSide].toLowerCase()} unit can reach this hex
      </div>
    );
  }
  const hp = c ? remainingHpAt(board, cell) : 0;
  const dmg = c ? damageOn(board, cell) : 0;
  const def = c ? (effectiveUnitStatsAt(board, cell)?.defense ?? unitDefFor(board, pieceSide(c), pieceUnit(c)).defense) : 0;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.25rem" }}>
      <div style={ROW}>
        <SideDot side={attackerSide} size={7} />
        <span>
          {atk.attackers.length} {SIDE_NAME[attackerSide].toLowerCase()} attacker{atk.attackers.length > 1 ? "s" : ""}
          {c !== 0 && (
            <>
              {" "}
              · {atk.totalDamage} dmg{atk.hasUnsummon ? " + unsummon" : ""} vs {dmg > 0 ? `${hp} hp` : `${def} def`}
            </>
          )}
        </span>
        {atk.lethal && <span className="badge badge--danger">LETHAL</span>}
      </div>
      <div style={ROW}>
        {atk.attackers.map((a) => {
          const aDef = unitDefFor(board, attackerSide, a.unit);
          return (
            <span key={a.cell} className="breakdown-chip" title={`${capitalize(aDef.name)} on ${board.spec.cellName(a.cell)}`}>
              {aDef.ch}@{board.spec.cellName(a.cell)}
              {c !== 0 && <span style={{ opacity: 0.75 }}>{a.unsummon ? "unsummon" : `−${a.damage}`}</span>}
            </span>
          );
        })}
      </div>
    </div>
  );
}

function CompactUnitStats({
  def,
  hp,
  effDefense,
  effAttack,
  effSpeed,
  effRange,
  showDamage,
}: {
  def: UnitDef;
  hp?: number;
  effDefense?: number;
  effAttack?: string;
  effSpeed?: number;
  effRange?: number;
  showDamage?: boolean;
}) {
  const maxDef = effDefense ?? def.defense;
  const atkStr = effAttack ?? formatUnitAttack(def);
  const spd = effSpeed ?? def.speed;
  const rng = effRange ?? def.range;
  return (
    <div className="unit-inspector-stats--compact">
      <div
        className="unit-inspector-stat"
        title={showDamage ? `HP: ${hp} remaining / ${maxDef} max defense` : `Defense: ${maxDef}`}
      >
        <span className="unit-inspector-stat-k">{showDamage ? "HP" : "DEF"}</span>
        <span className="unit-inspector-stat-v" style={showDamage ? { color: "var(--warn)" } : undefined}>
          {showDamage ? `${hp}/${maxDef}` : maxDef}
        </span>
      </div>
      <div
        className="unit-inspector-stat"
        title={
          def.attack === "unsummon"
            ? "Unsummon: kills non-persistent units outright (back to reinforcements), 1 damage per * vs persistent"
            : `Attack damage: ${atkStr}`
        }
      >
        <span className="unit-inspector-stat-k">ATK</span>
        <span
          className={`unit-inspector-stat-v${def.attack === "unsummon" ? " unit-inspector-stat-v--word" : ""}`}
        >
          {atkStr === "*" ? "unsummon" : atkStr}
        </span>
      </div>
      <div className="unit-inspector-stat" title={`Speed: ${spd} hex${spd === 1 ? "" : "es"}/turn`}>
        <span className="unit-inspector-stat-k">SPD</span>
        <span className="unit-inspector-stat-v">{spd}</span>
      </div>
      <div className="unit-inspector-stat" title={`Attack range: ${rng}`}>
        <span className="unit-inspector-stat-k">RNG</span>
        <span className="unit-inspector-stat-v">{rng}</span>
      </div>
      <div className="unit-inspector-stat" title={def.necromancer ? "Leader (not buyable)" : `Cost: $${def.cost}`}>
        <span className="unit-inspector-stat-k">COST</span>
        <span className="unit-inspector-stat-v">{def.necromancer ? "—" : `$${def.cost}`}</span>
      </div>
      <div className="unit-inspector-stat" title={def.necromancer ? "Leader (no rebate)" : `Rebate when killed: $${def.rebate}`}>
        <span className="unit-inspector-stat-k">REBATE</span>
        <span className="unit-inspector-stat-v">{def.necromancer ? "—" : `$${def.rebate}`}</span>
      </div>
    </div>
  );
}

/** Rich inspector for any hex: empty, friendly or enemy, on any position, plus
 *  an optional unit-template preview (e.g. hovering a Buy & spawn button). */
export function UnitInspectorCard({
  board,
  cell,
  templateUnit = null,
  pinned = false,
  onUnpin,
  hint,
  compact = false,
  className,
  style,
}: UnitInspectorCardProps) {
  const rootClass = className ? `unit-inspector ${className}` : "unit-inspector";
  if (cell === null || cell < 0 || cell >= board.spec.cells) {
    if (cell === null && templateUnit) {
      const side = templateUnit.side === 1 ? 1 : 0;
      const def = unitDefFor(board, side, templateUnit.unit);
      if (def) {
        const keywords = keywordsOfUnitDef(def);
        if (compact) {
          return (
            <div className={rootClass} style={style}>
              <div className="unit-inspector-header--compact">
                <div className="unit-inspector-title">
                  <UnitIcon unit={templateUnit.unit} def={def} color={SIDE_FILL[side]} size={15} />
                  <span style={{ fontWeight: 700 }}>
                    {SIDE_NAME[side]} {def.name}
                  </span>
                </div>
                <span className="unit-inspector-tag">
                  {def.necromancer ? "leader" : `buy $${def.cost}`}
                </span>
              </div>
              <CompactUnitStats def={def} />
              <CompactKeywordPills keywords={keywords} />
            </div>
          );
        }
        return (
          <div className={rootClass} style={style}>
            <div style={{ ...ROW, justifyContent: "space-between" }}>
              <div style={ROW}>
                <UnitIcon unit={templateUnit.unit} def={def} color={SIDE_FILL[side]} size={18} />
                <span style={{ fontWeight: 700 }}>
                  {SIDE_NAME[side]} {def.name}
                </span>
                <span className="badge badge--muted" style={{ fontFamily: "var(--font-mono)" }}>
                  {def.ch}
                </span>
              </div>
              <span className="badge badge--accent">
                {def.necromancer ? "leader" : `buy $${def.cost}`}
              </span>
            </div>
            <div className="unit-inspector-stats">
              <Stat k="Defense">{def.defense}</Stat>
              <Stat k="Attack">
                {def.attack === "unsummon" ? (
                  <span title="Unsummon: kills non-persistent units outright (back to reinforcements), 1 damage per * vs persistent">
                    {formatUnitAttack(def)}
                  </span>
                ) : (
                  def.damage
                )}
              </Stat>
              <Stat k="Speed">{def.speed}</Stat>
              <Stat k="Range">{def.range}</Stat>
              <Stat k="Cost / Rebate">{def.necromancer ? "—" : `$${def.cost} / $${def.rebate}`}</Stat>
            </div>
            <KeywordBadges keywords={keywords} />
          </div>
        );
      }
    }
    if (hint === "") {
      return <div className={`${rootClass} unit-inspector--idle`} style={style} aria-label="Unit inspector" />;
    }
    return (
      <div className={rootClass} style={{ ...style, ...MUTED, fontSize: "0.78rem", padding: "0.55rem 0.75rem" }}>
        {hint ?? "Hover a hex to inspect it; click to pin."}
      </div>
    );
  }
  const spec = board.spec;
  const c = board.cells[cell];
  const p = board.pstate[cell];
  const grave = board.isGraveyard[cell];
  const water = board.isWater[cell];
  const terr = board.spells?.terrainAt[cell] ?? null;
  const tInfo = terr !== null ? TERRAINS[terr] : null;
  const blkOwner = board.spells?.blockades.get(cell);
  const eff = c ? effectiveUnitStatsAt(board, cell) : null;
  const def = eff?.base ?? (c ? unitDefFor(board, pieceSide(c), pieceUnit(c)) : null);
  const side = c ? pieceSide(c) : null;
  const durBadges = durationBadgesOf(eff?.dur);

  if (compact) {
    const compactHeader = (
      <div className="unit-inspector-header--compact">
        <div className="unit-inspector-title">
          <span className="unit-inspector-cell">{spec.cellName(cell)}</span>
          {def && side !== null ? (
            <span className="unit-inspector-name">
              <SideDot side={side} size={8} />
              {SIDE_NAME[side]} {def.name}
            </span>
          ) : (
            <span className="unit-inspector-name" style={{ fontWeight: 600, opacity: 0.78 }}>
              {tInfo ? tInfo.name : blkOwner !== undefined ? "Blockade" : water ? "Water hex" : grave ? "Graveyard" : "Empty hex"}
            </span>
          )}
          {grave && (
            <span className="unit-inspector-terrain unit-inspector-terrain--grave" title="Graveyard: +1 income/turn while held">
              †
            </span>
          )}
          {water && (
            <span className="unit-inspector-terrain unit-inspector-terrain--water" title="Water: flyers only">
              ≈
            </span>
          )}
          {tInfo && (
            <span
              className="badge"
              style={{ background: tInfo.badgeBg, color: tInfo.color, border: `1px solid ${tInfo.color}`, fontSize: "0.66rem", padding: "0 0.3rem" }}
              title={`${tInfo.name}: ${tInfo.rule}`}
            >
              {tInfo.glyph} {tInfo.short}
            </span>
          )}
          {blkOwner !== undefined && (
            <span
              className="badge"
              style={{ border: `1px solid ${SIDE_FILL[blkOwner]}`, color: SIDE_FILL[blkOwner], fontSize: "0.66rem", padding: "0 0.3rem" }}
              title={`Blockade (${SIDE_NAME[blkOwner]}): impassable until caster's next turn`}
            >
              ⊘ Blk
            </span>
          )}
        </div>
        {pinned && (
          <span className="unit-inspector-pin">
            <span title="Pinned (click hex or press Esc to unpin)">📌</span>
            {onUnpin && (
              <button type="button" className="unit-inspector-unpin" onClick={onUnpin} title="Unpin (Esc)" aria-label="Unpin">
                ✕
              </button>
            )}
          </span>
        )}
      </div>
    );

    if (!def || side === null) {
      return (
        <div className={rootClass} style={style}>
          {compactHeader}
          <div style={{ ...MUTED, fontSize: "0.74rem", lineHeight: 1.35 }}>
            {tInfo
              ? `${tInfo.name}: ${tInfo.rule}`
              : blkOwner !== undefined
                ? `Blockade (${SIDE_NAME[blkOwner]}): blocks movement onto this hex.`
                : water
                  ? "Flyers only · attacks ignore water."
                  : grave
                    ? "Unclaimed graveyard · +1 income/turn while held."
                    : "Empty land hex."}
          </div>
        </div>
      );
    }

    const hp = remainingHpAt(board, cell);
    const dmg = damageOn(board, cell);
    const keywords = keywordsOfUnitDef(def);
    const isMover = board.winner === 0 && side === board.side;
    const showEnemyDamage = !isMover && dmg > 0;

    return (
      <div className={rootClass} style={style}>
        {compactHeader}
        <CompactUnitStats
          def={def}
          hp={hp}
          effDefense={eff?.defense}
          effAttack={eff?.attackLabel}
          effSpeed={eff?.speed}
          effRange={eff?.range}
          showDamage={showEnemyDamage}
        />
        <CompactKeywordPills keywords={keywords} />
        {durBadges.length > 0 && (
          <div style={{ ...ROW, gap: "0.25rem", marginTop: "0.15rem" }}>
            {durBadges.map((b) => (
              <span
                key={b.key}
                className="badge"
                title={b.detail}
                style={{ fontSize: "0.66rem", padding: "0.02rem 0.35rem", border: `1px solid ${b.color}`, color: b.color }}
              >
                {b.label}
              </span>
            ))}
          </div>
        )}
      </div>
    );
  }

  const header = (
    <div style={{ ...ROW, justifyContent: "space-between" }}>
      <div style={ROW}>
        <span className="variant-badge" style={{ fontWeight: 700 }}>
          {spec.cellName(cell)}
        </span>
        {grave && (
          <span className="badge badge--warn" title="Graveyard: +1 income while held; hold enough to win">
            † graveyard
          </span>
        )}
        {water && (
          <span
            className="badge badge--water"
            title="Water terrain: only flying units may enter, traverse, stand on, or spawn here. Attacks ignore water."
          >
            ≈ Water (flyers only)
          </span>
        )}
        {tInfo && (
          <span
            className="badge"
            style={{ background: tInfo.badgeBg, color: tInfo.color, border: `1px solid ${tInfo.color}` }}
            title={tInfo.rule}
          >
            {tInfo.glyph} {tInfo.name}
          </span>
        )}
        {blkOwner !== undefined && (
          <span
            className="badge"
            style={{ border: `1px solid ${SIDE_FILL[blkOwner]}`, color: SIDE_FILL[blkOwner] }}
            title={`Blockade (${SIDE_NAME[blkOwner]}): blocks entry until caster's next turn`}
          >
            ⊘ Blockade ({SIDE_NAME[blkOwner]})
          </span>
        )}
        {def && side !== null ? (
          <span style={{ ...ROW, fontWeight: 700 }}>
            <SideDot side={side} />
            {SIDE_NAME[side]} {def.name}
          </span>
        ) : (
          <span style={{ fontWeight: 600, opacity: 0.75 }}>{tInfo ? tInfo.name : water ? "Water hex" : "Empty hex"}</span>
        )}
      </div>
      {pinned && (
        <span style={ROW}>
          <span className="badge badge--accent" title="Pinned: click the hex again or press Esc to unpin">
            📌 pinned
          </span>
          {onUnpin && (
            <button type="button" className="btn btn--sm btn--subtle" onClick={onUnpin} title="Unpin (Esc)">
              ✕
            </button>
          )}
        </span>
      )}
    </div>
  );

  if (!def || side === null) {
    const spawnBy = [0, 1].filter((s) => spawnCells(board, s).includes(cell));
    return (
      <div className={rootClass} style={style}>
        {header}
        {grave && <div style={MUTED}>Unclaimed graveyard: move or spawn a unit here to take it.</div>}
        {water && (
          <div style={MUTED}>
            Water (flyers only): only flying units can traverse, land on, or spawn here; attacks ignore water.
          </div>
        )}
        {tInfo && <div style={MUTED}>{tInfo.name}: {tInfo.rule}</div>}
        {blkOwner !== undefined && (
          <div style={MUTED}>Blockade placed by {SIDE_NAME[blkOwner]}: impassable until their next turn.</div>
        )}
        {spawnBy.length > 0 && (
          <div style={ROW}>
            {spawnBy.map((s) => (
              <span key={s} className="badge badge--ok">
                <SideDot side={s} size={7} /> {SIDE_NAME[s]} {water ? "can spawn flyers here" : "can spawn here"}
              </span>
            ))}
          </div>
        )}
        <div style={SECTION_TITLE}>Threats</div>
        <ThreatSummary board={board} cell={cell} attackerSide={0} />
        <ThreatSummary board={board} cell={cell} attackerSide={1} />
      </div>
    );
  }

  const hp = remainingHpAt(board, cell);
  const dmg = damageOn(board, cell);
  const maxDef = eff?.defense ?? def.defense;
  const keywords = keywordsOfUnitDef(def);
  const isMover = board.winner === 0 && side === board.side;
  const attackPhase = board.phase === PHASE_ATTACK;

  const status: ReactNode[] = [];
  if (board.winner !== 0) {
    status.push(<span key="over" className="badge badge--muted">game over</span>);
  } else if (isMover) {
    if (isExhausted(p)) status.push(<span key="ex" className="badge badge--muted">exhausted (spawned this turn)</span>);
    if (!attackPhase) status.push(<span key="sp" className="badge badge--muted">spawn phase</span>);
    if (attackPhase && !isExhausted(p)) {
      status.push(
        canMovePiece(board, cell) ? (
          <span key="mv" className="badge badge--ok">can move</span>
        ) : (
          <span key="mv" className="badge badge--muted">{hasMoved(p) ? "moved" : "can't move"}</span>
        ),
      );
      status.push(
        canAttackPiece(board, cell) ? (
          <span key="at" className="badge badge--ok">can attack</span>
        ) : (
          <span key="at" className="badge badge--muted">
            {hasAttacked(p) ? "attacked" : (eff?.lumbering ?? def.lumbering) && hasMoved(p) ? "lumbering: moved, no attack" : "can't attack"}
          </span>
        ),
      );
    }
  }
  const couldAttack = unitCouldAttack(board, cell, { ignoreSpent: !isMover });
  if (couldAttack) {
    status.push(
      <span key="ca" className="badge badge--warn" title="An enemy is within reach (speed + range over passable terrain, ignoring unit blockers)">
        enemy in reach
      </span>,
    );
  }

  const showEnemyDamage = !isMover && dmg > 0;
  const necroInfo = def.necromancer ? necroSpecFor(board, side) : null;

  return (
    <div className={rootClass} style={style}>
      {header}
      <div className="unit-inspector-stats">
        {showEnemyDamage ? (
          <Stat k="HP">
            <span style={{ color: "var(--warn)" }}>
              {hp}/{maxDef}
            </span>
            {maxDef <= 8 && <HpPips hp={hp} max={maxDef} />}
          </Stat>
        ) : (
          <Stat k="Defense">
            {maxDef}
            {maxDef !== def.defense && <span style={MUTED}> (base {def.defense})</span>}
          </Stat>
        )}
        <Stat k="Attack">
          {eff ? eff.attackLabel : formatUnitAttack(def)}
        </Stat>
        <Stat k="Speed">
          {eff ? eff.speed : def.speed}
        </Stat>
        <Stat k="Range">
          {eff ? eff.range : def.range}
        </Stat>
        <Stat k="Cost / Rebate">
          {def.necromancer
            ? necroInfo
              ? `$${necroInfo.baseIncome}/t${necroInfo.extraZombies > 0 ? ` +${necroInfo.extraZombies}Z` : ""}`
              : "—"
            : `$${def.cost} / $${def.rebate}`}
        </Stat>
      </div>
      <KeywordBadges keywords={keywords} />
      {durBadges.length > 0 && (
        <div style={ROW}>
          {durBadges.map((b) => (
            <span
              key={b.key}
              className="badge"
              title={b.detail}
              style={{ border: `1px solid ${b.color}`, color: b.color }}
            >
              {b.label}
            </span>
          ))}
        </div>
      )}
      {status.length > 0 && <div style={ROW}>{status}</div>}
      <div style={SECTION_TITLE}>Threatened by</div>
      <ThreatSummary board={board} cell={cell} attackerSide={1 - side} />
    </div>
  );
}

// ── TurnBreakdownCard ───────────────────────────────────────────────────────

export interface TurnBreakdownCardProps {
  /** The turn's labels (complete turn, commitments, record notation, ...). */
  labels?: string | string[];
  /** The position the labels start from: makes fates, letters and claims exact. */
  board?: DecodedBoard | null;
  /** The resulting swings, when the position after the turn is known. */
  diff?: PositionDiff | null;
  title?: ReactNode;
  compact?: boolean;
  /** Render flat without an outer card border/shadow (for embedding inside a parent card). */
  embedded?: boolean;
  /** Board size when `board` is not given (cell names, 10×10 labels). */
  boardN?: BoardSize;
}

const FATE_ICON = { kill: "✕", unsummon: "↩", spare: "○", damage: "−" } as const;
const FATE_COLOR = { kill: "var(--danger)", unsummon: "var(--unsummon)", spare: "var(--text-muted)", damage: "var(--warn)" } as const;

/** A structured breakdown of one turn: fates, combat moves, other moves,
 *  spawns and buys, the gold it costs, and (with `diff`) the swings. */
export function TurnBreakdownCard({ labels, board, diff, title, compact = false, embedded = false, boardN }: TurnBreakdownCardProps) {
  const key = typeof labels === "string" ? labels : (labels ?? []).join("\u0001");
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const bd = useMemo(() => parseTurnBreakdown(labels, board ?? undefined, boardN), [key, board, boardN]);
  const spec = board?.spec ?? getBoardSpec(boardN ?? 7);
  const mover = board ? board.side : null;
  const oppName = mover !== null ? SIDE_NAME[1 - mover].toLowerCase() : "opponent";
  const hasLabels = typeof labels === "string" ? labels.trim() !== "" : (labels ?? []).length > 0;

  const unitChip = (ch: string) => <strong>{ch}</strong>;
  const cyclesSeen = new Set<string>();
  const nonCombat: ReactNode[] = [];
  bd.nonCombatMoves.forEach((m: TurnNonCombatMove, k) => {
    if (m.kind === "cycle" && m.cycle) {
      const ck = m.cycle.join(",");
      if (cyclesSeen.has(ck)) return;
      cyclesSeen.add(ck);
      const names = m.cycle.map((c) => spec.cellName(c));
      const claims = bd.nonCombatMoves.some((x) => x.kind === "cycle" && x.cycle?.join(",") === ck && x.claimsGraveyard);
      nonCombat.push(
        <span key={`c${k}`} className="breakdown-chip" title="Cyclic move: every unit steps to the next cell of the ring">
          ⟳ ({names.join(" ")})
          {claims && <span className="badge badge--warn" style={{ padding: "0 0.3rem" }}>† claim</span>}
        </span>,
      );
      return;
    }
    nonCombat.push(
      <span key={`m${k}`} className="breakdown-chip" title={m.kind === "hold" ? "Stays put" : `${m.fromName} to ${m.toName}`}>
        {m.kind === "hold" ? (
          <>
            hold {unitChip(m.unit)} {m.fromName}
          </>
        ) : (
          <>
            {unitChip(m.unit)} {m.fromName}→{m.toName}
          </>
        )}
        {m.claimsGraveyard && (
          <span className="badge badge--warn" style={{ padding: "0 0.3rem" }} title="Ends on a graveyard the mover did not hold">
            † claim
          </span>
        )}
      </span>,
    );
  });

  const unmatchedBuys = (() => {
    const left = bd.buys.map((b) => b.unit);
    for (const s of bd.spawns) {
      if (!s.bought) continue;
      const j = left.indexOf(s.unit);
      if (j >= 0) left.splice(j, 1);
    }
    return left;
  })();

  const section = (name: string, items: ReactNode[], empty?: string) =>
    items.length === 0 && (compact || !empty) ? null : (
      <div className="breakdown-section">
        <div style={SECTION_TITLE}>{name}</div>
        <div style={ROW}>{items.length ? items : <span style={MUTED}>{empty}</span>}</div>
      </div>
    );

  const fates = bd.fates.map((f) => {
    const u =
      f.targetUnit !== null
        ? board
          ? unitDefFor(board, 1 - board.side, f.targetUnit)
          : (UNITS[f.targetUnit] ?? {
              ch: FALLBACK_UNIT_CHARS[f.targetUnit] ?? "?",
              name: FALLBACK_UNIT_NAMES[f.targetUnit] ?? `Unit ${f.targetUnit}`,
            })
        : null;
    const from = f.attackers.map((a) => spec.cellName(a));
    return (
      <span
        key={`f${f.target}`}
        className="breakdown-chip"
        title={from.length ? `attacked from ${from.join(", ")}` : undefined}
        style={{ borderLeft: `3px solid ${FATE_COLOR[f.kind]}` }}
      >
        <span style={{ color: FATE_COLOR[f.kind], fontWeight: 700 }}>{FATE_ICON[f.kind]}</span>
        {u ? unitChip(u.ch) : null} {f.targetName}
        <span style={{ opacity: 0.8 }}>
          {f.kind === "damage" ? `${f.totalDamage} dmg` : f.kind}
          {f.kind === "kill" && f.totalDamage > 0 ? ` (${f.totalDamage} dmg)` : ""}
        </span>
        {f.kind === "kill" && f.rebate > 0 && (
          <span className="badge badge--muted" style={{ padding: "0 0.3rem" }} title={`Rebate paid to ${oppName}`}>
            +${f.rebate} rebate
          </span>
        )}
        {!compact && from.length > 0 && <span style={{ opacity: 0.6 }}>← {from.join(" ")}</span>}
      </span>
    );
  });

  const combat = bd.combatMoves.map((m, k) => (
    <span key={`cm${k}`} className="breakdown-chip">
      {unitChip(m.unit)} {m.fromName}→{m.toName}
      {m.claimsGraveyard && (
        <span className="badge badge--warn" style={{ padding: "0 0.3rem" }}>
          † claim
        </span>
      )}
    </span>
  ));

  const exiles = bd.exiles.map((x, k) => (
    <span
      key={`x${k}`}
      className="breakdown-chip"
      title={`Exiled ${UNIT_BY_CH[x.unit]?.def.name ?? "unit"} ($0 rebate)`}
      style={{ borderLeft: "3px solid var(--exile, #fb923c)" }}
    >
      <span style={{ color: "var(--exile, #fb923c)", fontWeight: 700 }}>✕</span>
      {unitChip(x.unit)} {x.cellName}
      <span style={{ opacity: 0.75 }}>exile ($0)</span>
    </span>
  ));

  const spawns: ReactNode[] = [
    ...bd.spawns.map((s, k) => (
      <span
        key={`s${k}`}
        className="breakdown-chip"
        title={s.bought ? `Bought this turn for $${s.cost}` : "Deployed from reinforcements already held (free)"}
        style={{ borderLeft: "3px solid var(--ok)" }}
      >
        +{unitChip(s.unit)} @{s.cellName}
        {s.onGraveyard && <span title="On a graveyard">†</span>}
        <span style={{ opacity: 0.75 }}>{s.bought ? `$${s.cost}` : "reinf"}</span>
      </span>
    )),
    ...unmatchedBuys.map((u, k) => (
      <span key={`b${k}`} className="breakdown-chip" title="Bought into reinforcements">
        buy {unitChip(u)} <span style={{ opacity: 0.75 }}>${UNIT_BY_CH[u]?.def.cost ?? "?"}</span>
      </span>
    )),
    ...bd.noSpawns.map((c) => (
      <span key={`n${c}`} className="breakdown-chip" style={{ opacity: 0.7 }}>
        ∅ no spawn {spec.cellName(c)}
      </span>
    )),
  ];

  const spellsChips: ReactNode[] = [
    ...bd.spells.map((sp, k) => (
      <span
        key={`sp${k}`}
        className="breakdown-chip"
        style={{ borderLeft: "3px solid #a78bfa" }}
      >
        <strong style={{ color: "#c4b5fd" }}>✦ {sp.label}</strong>
        {sp.targetName && (
          <span>
            @{sp.targetName}
            {sp.target2Name ? `→${sp.target2Name}` : sp.mode ? `→${sp.mode}` : ""}
            {sp.terrain ? ` (${sp.terrain})` : ""}
          </span>
        )}
      </span>
    )),
    ...bd.terrainSpawns.map((ts, k) => (
      <span
        key={`ts${k}`}
        className="breakdown-chip"
        style={{ borderLeft: "3px solid #2dd4bf" }}
      >
        <strong style={{ color: "#5eead4" }}>⛰ {ts.terrain}</strong> {ts.unitName}→{ts.dstName}
      </span>
    )),
    ...bd.discards.map((dc, k) => (
      <span
        key={`dc${k}`}
        className="breakdown-chip"
        style={{ borderLeft: "3px solid #f472b6" }}
      >
        −✦ {dc.label} (+1M)
      </span>
    )),
    ...bd.spellPicks.map((pk, k) => (
      <span
        key={`pk${k}`}
        className="breakdown-chip"
        style={{ borderLeft: "3px solid #facc15" }}
      >
        {pk.idx >= 0
          ? `pick offer #${pk.idx + 1}${pk.spell ? ` (${formatSpellName(pk.spell)})` : ""}`
          : `pick ${pk.spell ? formatSpellName(pk.spell) : "offer"}`}
      </span>
    )),
    ...bd.necroPicks.map((np, k) => (
      <span
        key={`np${k}`}
        className="breakdown-chip"
        style={{ borderLeft: "3px solid #fbbf24" }}
      >
        pick necro <strong>{np}</strong>
      </span>
    )),
  ];

  const g = bd.projectedGoldDelta;
  const gold =
    g.spent || g.rebates ? (
      <div style={{ ...ROW, fontSize: "0.82rem" }}>
        <span>
          gold <strong style={{ color: g.net < 0 ? "var(--danger)" : undefined }}>{signed(g.net)}</strong>
        </span>
        {g.spent > 0 && <span style={MUTED}>spent ${g.spent}</span>}
        {g.rebates > 0 && <span style={MUTED}>rebates +${g.rebates} to {oppName}</span>}
        <span style={MUTED}>(before income)</span>
      </div>
    ) : null;

  const diffRow = diff ? (
    <div className="breakdown-section">
      <div style={SECTION_TITLE}>Result</div>
      {([0, 1] as const).map((s) => (
        <div key={s} style={{ ...ROW, fontSize: "0.82rem" }}>
          <SideDot side={s} size={7} />
          <span>
            gold <Delta v={diff.moneyDelta[s]} />
            {!diff.moneyDelta[s] && <span style={MUTED}>±0</span>}
          </span>
          <span>
            nw <Delta v={diff.netWorthDelta[s]} />
            {!diff.netWorthDelta[s] && <span style={MUTED}>±0</span>}
          </span>
          {diff.graveyardDelta[s] !== 0 && (
            <span>
              † <Delta v={diff.graveyardDelta[s]} />
            </span>
          )}
        </div>
      ))}
      {!compact &&
      (diff.killed.size ||
        diff.unsummoned.size ||
        diff.exiled.size ||
        diff.spawned.size ||
        diff.movedFrom.size ||
        diff.terrainsChanged.length ||
        diff.blockadesAdded.size ||
        diff.blockadesRemoved.size ||
        diff.durationsChanged.length) ? (
        <div style={{ ...ROW, ...MUTED }}>
          {diff.movedFrom.size > 0 && <span>{diff.movedFrom.size} moved</span>}
          {diff.killed.size > 0 && <span>{diff.killed.size} killed</span>}
          {diff.unsummoned.size > 0 && <span>{diff.unsummoned.size} unsummoned</span>}
          {diff.exiled.size > 0 && <span>{diff.exiled.size} exiled</span>}
          {diff.spawned.size > 0 && <span>{diff.spawned.size} spawned</span>}
          {diff.graveyardFlipped.size > 0 && <span>{diff.graveyardFlipped.size} graveyard(s) flipped</span>}
          {diff.terrainsChanged.length > 0 && <span>{diff.terrainsChanged.length} terrain(s) changed</span>}
          {diff.blockadesAdded.size > 0 && <span>+{diff.blockadesAdded.size} blockade</span>}
          {diff.blockadesRemoved.size > 0 && <span>−{diff.blockadesRemoved.size} blockade</span>}
          {diff.durationsChanged.length > 0 && <span>{diff.durationsChanged.length} duration(s)</span>}
        </div>
      ) : null}
    </div>
  ) : null;

  return (
    <div
      className={embedded ? "turn-card-divider" : "breakdown-panel"}
      style={
        embedded
          ? { display: "flex", flexDirection: "column", gap: "0.4rem" }
          : compact
            ? { padding: "0.55rem 0.7rem", gap: "0.45rem" }
            : undefined
      }
    >
      {(title || mover !== null) && (
        <div style={{ ...ROW, justifyContent: "space-between" }}>
          {title ? <strong style={{ fontSize: "0.9rem" }}>{title}</strong> : <span />}
          {mover !== null && (
            <span style={{ ...ROW, ...MUTED }}>
              <SideDot side={mover} size={7} /> {SIDE_NAME[mover]} · turn {board!.turn}
            </span>
          )}
        </div>
      )}
      {!hasLabels ? (
        <div style={MUTED}>No turn to break down.</div>
      ) : bd.isPass && bd.fates.length === 0 && bd.nonCombatMoves.length === 0 && bd.exiles.length === 0 && spellsChips.length === 0 ? (
        <div style={ROW}>
          <span className="badge badge--muted">pass</span>
          {spawns.length > 0 && spawns}
        </div>
      ) : (
        <>
          {section("Spells & picks", spellsChips)}
          {section("Fates", fates)}
          {section("Combat moves", combat)}
          {section("Non-combat moves", nonCombat)}
          {section("Exiles", exiles)}
          {section("Spawns & buys", spawns, "no spawn")}
          {gold}
        </>
      )}
      {diffRow}
    </div>
  );
}

// ── Help & shortcut modal ───────────────────────────────────────────────────

export interface ShortcutHelpModalProps {
  open: boolean;
  onClose: () => void;
}

const HOW_TO_USE_SECTIONS: ReadonlyArray<{
  title: string;
  items: ReadonlyArray<{ label: string; detail: string }>;
}> = [
  {
    title: "Starting games & Generaling",
    items: [
      {
        label: "Quick Game & New Game…",
        detail:
          "Click Quick Game for an instant fully-randomized Generaling match (random water map, 22-slot shuffled techline, Wave-6 spells, even-bid, and 50/50 random Yellow/Blue colors between the two selected seats). Click New Game… to customize mode, players, map, spells wave, turn cap, points to win, opening bid, or seed.",
      },
      {
        label: "Techline & Generaling phase",
        detail:
          "At the start of each turn in Generaling mode, use the 22-slot Techline bar above the board to March your frontier, Tech available units or special techs (Copycat, Metamagic, Thaumaturgy), Buy Extra Credit (+1 revealed spell offer), or click End Generaling → to enter Board Play. Hover any unit slot to inspect its stats.",
      },
    ],
  },
  {
    title: "Playing a turn",
    items: [
      {
        label: "Move & attack",
        detail:
          "Drag any friendly unit onto a green dot (move), red hex (attack), or amber hex (move-then-attack), or click the unit then its target.",
      },
      {
        label: "Swap & cyclic moves",
        detail:
          "Drag a unit onto a friendly unit (violet highlight) for a 2-unit swap, or click friendly units in cycle order and click the first unit again (A → B → A or A → B → C → A, highlighted in gold) to execute a cyclic move (Esc clears).",
      },
      {
        label: "Buy & spawn",
        detail:
          "Click a shop token to buy into reinforcements, or drag it onto a green spawn hex to buy and place in one gesture. Click or drag a reinforcement chip in the board corners to spawn held units. Purchases and spawns stage until End turn.",
      },
      {
        label: "Quick undo",
        detail:
          "Right-click any unit that moved, attacked, or spawned this turn to undo its action. Right-click a shop token or staged corner reinforcement to unbuy a staged purchase. Ctrl/⌘+Z and Ctrl/⌘+Y undo/redo sequentially.",
      },
    ],
  },
  {
    title: "Inspecting units & overlays",
    items: [
      {
        label: "Hover to inspect",
        detail:
          "Hover any board hex, shop token, or board corner reinforcement to inspect unit stats, keywords, threats, and spawn zones in the middle panel without shifting the layout.",
      },
      {
        label: "Alt+click to pin",
        detail:
          "Alt+click any hex (or click an empty/enemy hex) to pin the inspector so you can click keyword badges for rules. Press Esc or ✕ to unpin.",
      },
      {
        label: "Board overlays",
        detail:
          "Use the toggles above the board (or keys G Coords, D Diff, T Threats, S Spawns, I Stats, F Flip) to inspect coordinates, turn diffs, threats, spawn zones, and on-unit stat bands.",
      },
    ],
  },
  {
    title: "Clocks, record & layout",
    items: [
      {
        label: "Clocks & settings",
        detail:
          "Clocks stay visible in the middle panel (∞ when untimed). Click Settings inside the clock card to enable timed matches, set seconds or net visits, or pick a preset.",
      },
      {
        label: "Record & variations",
        detail:
          "Click any turn in Record (or press ← / → / Home / End) to browse history. Playing from an earlier turn branches a variation; engine seats wait until you return to the end of a line.",
      },
      {
        label: "Resize panes",
        detail:
          "Drag the vertical dividers between panes to adjust widths; double-click a divider to reset it.",
      },
    ],
  },
];

/** Tabbed "How to use" + registered keyboard shortcuts modal; closed by Esc or backdrop click. */
export function ShortcutHelpModal({ open, onClose }: ShortcutHelpModalProps) {
  const [tab, setTab] = useState<"howto" | "shortcuts">("howto");
  const registered = useRegisteredShortcuts();
  const groups = useMemo(() => {
    const m = new Map<string, RegisteredShortcut[]>();
    const seen = new Set<string>();
    for (const s of registered) {
      const k = `${s.group}\0${s.label}\0${s.description}`;
      if (seen.has(k)) continue;
      seen.add(k);
      const list = m.get(s.group) ?? [];
      list.push(s);
      m.set(s.group, list);
    }
    return [...m.entries()];
  }, [registered]);

  useEffect(() => {
    if (!open) return;
    // Capture phase, so this Esc wins over any board's Esc binding.
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal-card modal-card--help" role="dialog" aria-modal="true" aria-label="Help and keyboard shortcuts">
        <div style={{ ...ROW, justifyContent: "space-between", marginBottom: "0.75rem" }}>
          <div style={{ ...ROW, gap: "0.65rem" }}>
            <strong style={{ fontSize: "1.05rem" }}>Help</strong>
            <span className="pill-toggle" role="tablist" aria-label="Help sections">
              <button
                type="button"
                role="tab"
                aria-selected={tab === "howto"}
                className={tab === "howto" ? "btn--active" : undefined}
                onClick={() => setTab("howto")}
              >
                How to use
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === "shortcuts"}
                className={tab === "shortcuts" ? "btn--active" : undefined}
                onClick={() => setTab("shortcuts")}
              >
                Shortcuts
              </button>
            </span>
          </div>
          <button type="button" className="btn btn--sm btn--subtle" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </div>

        {tab === "howto" ? (
          <div className="help-guide">
            {HOW_TO_USE_SECTIONS.map((sec) => (
              <div key={sec.title} className="help-section">
                <div style={{ ...SECTION_TITLE, marginBottom: "0.35rem" }}>{sec.title}</div>
                <div className="help-list">
                  {sec.items.map((item) => (
                    <div key={item.label} className="help-item">
                      <span className="help-item-label">{item.label}</span>
                      <span className="help-item-detail">{item.detail}</span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        ) : groups.length === 0 ? (
          <div className="empty-state">No shortcuts on this screen.</div>
        ) : (
          groups.map(([group, items]) => (
            <Fragment key={group}>
              <div style={{ ...SECTION_TITLE, margin: "0.75rem 0 0.35rem" }}>{group}</div>
              <div style={{ display: "grid", gridTemplateColumns: "auto 1fr", gap: "0.35rem 0.85rem", alignItems: "center" }}>
                {items.map((s) => (
                  <Fragment key={`${s.key}-${s.label}-${s.description}`}>
                    <span>
                      <span className="kbd">{s.label}</span>
                    </span>
                    <span style={{ fontSize: "0.88rem" }}>{s.description}</span>
                  </Fragment>
                ))}
              </div>
            </Fragment>
          ))
        )}

        <div style={{ ...MUTED, marginTop: "0.95rem" }}>
          Press <span className="kbd">?</span> any time to toggle Help, <span className="kbd">Esc</span> to close.
        </div>
      </div>
    </div>
  );
}

/** The subtle `? Help` top-bar button. */
export function ShortcutHelpButton({ onClick }: { onClick: () => void }) {
  return (
    <button type="button" className="btn btn--sm btn--subtle" onClick={onClick} title="How to use & keyboard shortcuts (?)">
      <span className="kbd">?</span> Help
    </button>
  );
}
