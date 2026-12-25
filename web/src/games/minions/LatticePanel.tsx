/** The lattice player's searches: tier 1 (MCTS over complete turns) and
 * tier 2 (the lattice of partial commitments searched inside each turn).
 *
 * Served by the engine's lattice seat (`minions-engine serve --lattice-net
 * <dir>`, JSON on `--lattice-http`, proxied by Vite under `/latapi`; see
 * crates/games/minions/src/lattice_ui.rs). The engine keeps its last few
 * searches whole, so any node of either tier can be opened after the move.
 *
 * Follow mode shows each search the net seat makes as it plays; "analyse"
 * searches the position on the board without playing it. Values are win
 * probabilities for the mover of the node shown.
 */

import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
} from "react";
import { type GameState } from "../../gen/playground/game/game_pb";
import { useShortcuts } from "../../lib/shortcuts";
import {
  type BoardSize,
  type DecodedBoard,
  bytesToHex,
  pieceSide,
  pieceUnit,
  sameBoardIgnoringPly,
  tryDecodeBoard,
  unitCouldAttack,
  unitDefFor,
} from "./boardModel";
import { diffPositions } from "./diff";
import {
  type GenPlanResponse,
  type MatchJson,
  type Stage1StepSummary,
  isGeneralingActive,
  postLatApi,
  stage1MoveLabel,
} from "./generaling";
import { ErrorBoundary, TurnBreakdownCard } from "./InspectorHud";
import type { NetCapabilities, SpellStateJson } from "./spells";
import { TurnBoard } from "./TurnBoard";
import { marksOf, varCellOf } from "./turnLabels";
import { SIDE_FILL, SIDE_NAME, UNITS } from "./units";

// ── the API (lattice_ui.rs) ──────────────────────────────────────────────────

type T1Origin = "lat" | "reuse" | "mut" | "burst" | "front" | "reset_lethal" | "resign";

interface T1SearchStats {
  widen_mutant: number;
  widen_reused: number;
  core_pool_burst: number;
  core_pool_promoted: number;
  core_pool_parked: number;
  max_depth: number;
  lat_descents: number;
}

interface Summary {
  id: number;
  board_n?: BoardSize;
  n1: number;
  ms: number;
  turn: number;
  side: number;
  board: string;
  kill: string | null;
  root: number | null;
  chosen: number | null;
  /** Tier-1 visits backed up (the slider's range). */
  visits?: number;
  /** The parameters it searched with. */
  params?: Params;
  t1_nodes: number;
  lattice_nodes: number;
  scores?: [number, number];
  points_to_win?: number;
  spawn_locked?: boolean;
  post_reset_same_turn?: boolean;
  spells_enabled?: boolean;
  spells_wave?: number;
  spells_det_k?: number;
  stage1_steps?: Stage1StepSummary[] | null;
  stage1_gen_v?: number | null;
  stats?: T1SearchStats | null;
  /** A saved deep search re-run (`/deep`): its position, and how its root compares with the saved tree. */
  deep?: {
    i: number;
    check: {
      match?: boolean;
      nodes?: number;
      saved_nodes?: number;
      root_turns?: number;
      saved_root_turns?: number;
      error?: string;
    };
  } | null;
}

/** One saved deep search (`/deep/list`). */
interface DeepRow {
  i: number;
  turn: number;
  children: number | null;
  pick_n: number | null;
  pick_q?: number | null;
  root_q: number | null;
  secs?: number | null;
}

type Disc = {
  found?: number;
  found_visit?: number;
  found_at?: number;
  last_at?: number;
};

interface T1Child extends Disc {
  t: number;
  label: string;
  n: number;
  /** The value the search backs up and selects by (power mean under bp=p); `mean`: the plain mean of its returns. */
  q: number | null;
  mean?: number | null;
  prior: number | null;
  sv: number | null;
  terminal: boolean;
  expanded: boolean;
  origin?: T1Origin;
  same_side?: boolean;
  board: string;
}

interface T1LatticeStats {
  nodes: number;
  expansions: number;
  sinks: number;
  descents: number;
  taken?: number;
  dead?: number;
}

interface T1Node {
  t: number;
  board_n?: BoardSize;
  n: number;
  /** Can be `null` when `n === 0` under `?k=K`. */
  q: number | null;
  mean?: number | null;
  side: number;
  turn: number;
  board: string;
  terminal: number | null;
  chosen: number | null;
  scores?: [number, number];
  points_to_win?: number;
  spawn_locked?: boolean;
  post_reset_same_turn?: boolean;
  spells_enabled?: boolean;
  spells_wave?: number;
  spells?: SpellStateJson | null;
  lattice: T1LatticeStats | null;
  stats?: T1SearchStats | null;
  children: T1Child[];
}

interface T1CurveChild {
  t: number;
  label: string;
  total_n: number;
  final_q: number | null;
  n: number[];
  q: (number | null)[];
}

interface T1Curves {
  t: number;
  total_visits: number;
  xs: number[];
  node_q: (number | null)[];
  children: T1CurveChild[];
}

interface LatKid {
  k: number;
  var: number;
  cell: string | null;
  spell?: string | null;
  spell_id?: number | null;
  label: string;
  prior: number | null;
  v: number | null;
  n: number;
  q: number | null;
  sn: number;
  sq: number | null;
  /** True when all completions under this choice have been taken into Tier 1. */
  taken?: boolean;
  /** True ONLY when genuinely refuted (`!taken`). */
  dead: boolean;
  child: number | null;
}

interface LatNode {
  node: number;
  kind: "inner" | "sink" | "dead";
  taken?: boolean;
  stage: string;
  spell_phase?: "s0_alt_card" | "s1_well" | "s2_debt" | "s3_offer" | "done" | null;
  spells_enabled?: boolean;
  spells_wave?: number;
  expanded: boolean;
  decided: number;
  n: number | null;
  q: number | null;
  sn: number | null;
  sq: number | null;
  own_v?: number | null;
  value: number | null;
  energy?: number | null;
  ret_n?: number | null;
  board: string;
  kids: LatKid[];
}

/** Human-readable display label & accent color for all classic + Full-46 + Generaling T2/S1 stages. */
const LATTICE_STAGE_META: Record<string, { label: string; color: string; bg: string; desc: string }> = {
  generaling: { label: "Generaling", color: "#fbbf24", bg: "rgba(251,191,36,0.20)", desc: "Stage-1 Techline, march, credits & special-tech search" },
  pick_necro: { label: "Pick Necro", color: "#fde68a", bg: "rgba(250,204,21,0.18)", desc: "Choose unused advanced Necromancer on board reset" },
  fates: { label: "Fates", color: "#fca5a5", bg: "rgba(239,68,68,0.18)", desc: "Enemy combat fates (kill / unsummon / spare)" },
  moves: { label: "Moves", color: "#7dd3fc", bg: "rgba(56,189,248,0.18)", desc: "Combat & movement commitments" },
  combat_spells: { label: "Combat Spells", color: "#fdba74", bg: "rgba(249,115,22,0.20)", desc: "Pre-PCB combat spells, Cat 2a displacements & terrain ops" },
  post_combat_board: { label: "Post-Combat Board", color: "#6ee7b7", bg: "rgba(16,185,129,0.20)", desc: "Wave 2+ unified friendly positioning, spawns & buys" },
  spawns: { label: "Spawns", color: "#86efac", bg: "rgba(34,197,94,0.18)", desc: "Reinforcement spawns & buys" },
  end_durations: { label: "End Durations", color: "#c4b5fd", bg: "rgba(139,92,246,0.22)", desc: "EOT buffs, debuffs, banners, terrains & Blockade" },
  card_settlement: { label: "Card Settlement", color: "#f0abfc", bg: "rgba(217,70,239,0.20)", desc: "S0_ALT_CARD, ManaWell, debt settlement & deferred 1-of-2 offer resolution" },
  complete: { label: "Complete", color: "#86efac", bg: "rgba(34,197,94,0.16)", desc: "Complete turn sink" },
};

const SPELL_PHASE_LABEL: Record<string, string> = {
  s0_alt_card: "S0_ALT_CARD",
  s1_well: "S1_WELL",
  s2_debt: "S2_DEBT",
  s3_offer: "S3_OFFER (Deferred)",
  done: "DONE",
};

/** The tier-1 search's parameters (tier1.rs `T1Params`). */
interface Params {
  c_puct: number;
  pw_c: number;
  pw_alpha: number;
  c2: number;
  retries: number;
  widen_budget: number;
  value_prior_tau: number;
  energy_prior: boolean;
  energy_temp: number;
  quick: boolean;
  random_order: boolean;
}

interface ConfigResp {
  board_n?: BoardSize;
  n1: number;
  secs: number;
  inflight: number;
  spells_wave?: number;
  max_spells_wave?: number;
  spells_det_k?: number;
  net?: NetCapabilities | null;
  params?: Params;
  defaults?: Params;
  stats?: T1SearchStats | null;
}

interface LastResp {
  id: number;
  board_n?: BoardSize;
}

interface Live {
  id: number;
  board_n?: BoardSize;
  running: boolean;
  visits: number;
  n1: number;
  ms: number;
  turn: number;
  side: number;
  q: number | null;
  turns: number;
  t1_nodes: number;
  stats?: T1SearchStats | null;
  children: ({
    t: number;
    label: string;
    n: number;
    q: number | null;
    prior: number | null;
    origin?: T1Origin;
    same_side?: boolean;
  } & Disc)[];
  /** Newest first: each visit's turns from the root, and its value for the root's mover. */
  recent: { path: string[]; value: number }[];
  secs: number;
  inflight: number;
}

/** The panel's editors, one per parameter: label, hint and input step. */
const PARAM_FIELDS: { k: keyof Params; label: string; title: string; step?: number }[] = [
  {
    k: "pw_c",
    label: "widen c",
    title: "tier-1 progressive widening: a node may have ceil(c * N^alpha) turns after N visits (the cycle: 16)",
    step: 1,
  },
  { k: "pw_alpha", label: "widen α", title: "tier-1 widening exponent (the cycle: 0.5)", step: 0.05 },
  { k: "c_puct", label: "c_puct", title: "tier-1 PUCT exploration constant", step: 0.1 },
  { k: "c2", label: "tier-2 c", title: "tier-2 PUCT exploration constant (inside each turn's lattice)", step: 0.1 },
  {
    k: "value_prior_tau",
    label: "value prior τ",
    title:
      "tier-1 priors = softmax(each turn's static value / tau); 0 = the lattice paths' priors (the cycle: 100, i.e. nearly uniform)",
    step: 10,
  },
  {
    k: "retries",
    label: "retries",
    title: "tier-2 descents in a row ending on known turns before a node stops widening",
    step: 1,
  },
  {
    k: "widen_budget",
    label: "widen budget",
    title: "expansions one widening may request before it is abandoned",
    step: 100,
  },
  { k: "energy_temp", label: "energy temp", title: "temperature of the energy prior (only with 'energy prior')", step: 0.1 },
  {
    k: "energy_prior",
    label: "energy prior",
    title: "tier-1 priors from the net's energies (overridden by a value prior τ > 0)",
  },
  { k: "quick", label: "quick tier 2", title: "quick tier-2 descents (Lattice::quick)" },
  { k: "random_order", label: "random order", title: "tier-2 lattices over a random variable order (an ablation)" },
];

const paramQuery = (p: Params | null) =>
  p ? PARAM_FIELDS.map(({ k }) => `&${k}=${typeof p[k] === "boolean" ? (p[k] ? 1 : 0) : p[k]}`).join("") : "";

function isAbortError(e: unknown): boolean {
  if (!e || typeof e !== "object") return false;
  return (e as { name?: string }).name === "AbortError";
}

function validBoardN(v: unknown): BoardSize | null {
  return v === 7 || v === 10 ? v : null;
}

async function api<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(`/latapi${path}`, signal ? { signal } : undefined);
  const j = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok) throw new Error((j as { error?: string }).error ?? `HTTP ${r.status}`);
  return j as T;
}

/** Genuinely refuted kid (`dead && !taken`). `taken` kids are exhausted into Tier 1, NOT refuted. */
const isRefutedKid = (k: LatKid): boolean => Boolean(k.dead && !k.taken);

// ── formatting & small shared widgets ────────────────────────────────────────

const pct = (v: number | null | undefined) =>
  v == null || !Number.isFinite(v) ? "–" : `${(100 * v).toFixed(1)}%`;

const val = (v: number | null | undefined) =>
  v == null || !Number.isFinite(v) ? "–" : v.toFixed(3);

const fmtVisits = (v: number | null | undefined) => {
  if (v == null || !Number.isFinite(v)) return "–";
  return Number.isInteger(v) || Math.abs(v - Math.round(v)) < 0.05
    ? Math.round(v).toLocaleString()
    : v.toFixed(1);
};

/** A value cell in [0, 1], hued from red (0) through amber to green (1). */
function Val({
  v,
  title,
  dark = true,
}: {
  v: number | null | undefined;
  title?: string;
  dark?: boolean;
}) {
  if (v == null || !Number.isFinite(v)) {
    return <span style={{ opacity: 0.45, fontVariantNumeric: "tabular-nums" }}>–</span>;
  }
  const t = Math.max(0, Math.min(1, v));
  // Stretch 0.30..0.70 over the full 0..120 hue range so near-even shifts read clearly.
  const h = 120 * Math.max(0, Math.min(1, (t - 0.3) / 0.4));
  const color = dark ? `hsl(${h.toFixed(0)}, 82%, 66%)` : `hsl(${h.toFixed(0)}, 72%, 34%)`;
  return (
    <span style={{ color, fontVariantNumeric: "tabular-nums", fontWeight: 600 }} title={title}>
      {val(v)}
    </span>
  );
}

/** Signed search surprise `Q − sv` (or metric delta), colored when meaningful. */
function SignedDelta({
  v,
  digits = 3,
  title,
}: {
  v: number | null | undefined;
  digits?: number;
  title?: string;
}) {
  if (v == null || !Number.isFinite(v)) {
    return <span style={{ opacity: 0.45, fontVariantNumeric: "tabular-nums" }}>–</span>;
  }
  const sign = v > 0 ? "+" : "";
  const color =
    v >= 0.05
      ? "#4ade80"
      : v <= -0.05
        ? "#f87171"
        : v >= 0.015
          ? "#86efac"
          : v <= -0.015
            ? "#fca5a5"
            : "var(--text-dark-muted)";
  return (
    <span
      style={{
        color,
        fontVariantNumeric: "tabular-nums",
        fontWeight: Math.abs(v) >= 0.05 ? 700 : 500,
      }}
      title={title}
    >
      {sign}
      {v.toFixed(digits)}
    </span>
  );
}

const FOUND_TITLE =
  "#k @v: the k-th turn this node's tier-1 search found (in order of discovery), during its v-th visit (1-based; completed visits)";
const LATEST_TITLE =
  "the latest of this node's visits that went through this turn (1-based; within the first k visits when the slider is set)";

function Found({ c }: { c: Disc }) {
  return c.found != null ? (
    <span style={{ fontSize: "0.75rem", fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>
      #{c.found} <span style={{ opacity: 0.6 }}>@{c.found_at ?? c.found_visit ?? "?"}</span>
    </span>
  ) : (
    <span style={{ opacity: 0.45 }}>–</span>
  );
}

function Latest({ c }: { c: Disc }) {
  return c.last_at != null ? (
    <span style={{ fontSize: "0.75rem", fontVariantNumeric: "tabular-nums" }}>{c.last_at}</span>
  ) : (
    <span style={{ opacity: 0.45 }}>–</span>
  );
}

interface ShareScale {
  v: (n: number) => number;
  p: (p: number | null | undefined) => number;
}

/** Visits and prior as shares of their group (each summing to 1), on one
 *  scale -- the largest share of either is a full bar -- so the blue and gold
 *  bars compare directly. */
function shareScale(ns: number[], priors: (number | null | undefined)[]): ShareScale {
  let sn = 0;
  for (let i = 0; i < ns.length; i++) sn += ns[i];
  if (sn <= 0) sn = 1;
  let sp = 0;
  for (let i = 0; i < priors.length; i++) sp += priors[i] ?? 0;
  if (sp <= 0) sp = 1;
  let top = 1e-9;
  for (let i = 0; i < ns.length; i++) {
    const sv = ns[i] / sn;
    if (sv > top) top = sv;
  }
  for (let i = 0; i < priors.length; i++) {
    const pr = (priors[i] ?? 0) / sp;
    if (pr > top) top = pr;
  }
  return {
    v: (n: number) => n / sn / top,
    p: (p: number | null | undefined) => (p ?? 0) / sp / top,
  };
}

/** A horizontal bar for a share in [0, 1], with an optional ghost share drawn underneath (prior under visits). */
function Bar({
  share,
  ghost,
  color = "#60a5fa",
  width = 64,
  dark = true,
}: {
  share: number;
  ghost?: number | null;
  color?: string;
  width?: number;
  dark?: boolean;
}) {
  const s = Number.isFinite(share) ? Math.max(0, Math.min(1, share)) : 0;
  const g = ghost != null && Number.isFinite(ghost) ? Math.max(0, Math.min(1, ghost)) : null;
  return (
    <span
      style={{
        position: "relative",
        display: "inline-block",
        width,
        height: 10,
        background: dark ? "#2b3342" : "#e6e8ec",
        borderRadius: 3,
        verticalAlign: "middle",
        flex: "0 0 auto",
      }}
    >
      {g != null && (
        <span
          style={{
            position: "absolute",
            left: 0,
            top: 0,
            height: 10,
            width: `${g * 100}%`,
            background: dark ? "#d4a94e" : "#c9b37a",
            borderRadius: 3,
            opacity: dark ? 0.55 : 0.8,
          }}
        />
      )}
      <span
        style={{
          position: "absolute",
          left: 0,
          top: 2.5,
          height: 5,
          width: `${s * 100}%`,
          background: color,
          borderRadius: 2,
        }}
      />
    </span>
  );
}

function SideDot({ side, size = 8 }: { side: number; size?: number }) {
  return (
    <span
      aria-hidden
      style={{
        display: "inline-block",
        width: size,
        height: size,
        borderRadius: "50%",
        background: SIDE_FILL[side] ?? "#888",
        boxShadow: "0 0 0 1px rgba(0,0,0,0.35)",
        flex: "0 0 auto",
      }}
    />
  );
}

const TAKEN_BADGE_STYLE: CSSProperties = {
  background: "rgba(99, 102, 241, 0.22)",
  borderColor: "rgba(129, 140, 248, 0.5)",
  color: "#c7d2fe",
  padding: "0.05rem 0.42rem",
  fontSize: "0.68rem",
};

const REFUTED_PILL_STYLE: CSSProperties = {
  padding: "0.05rem 0.42rem",
  fontSize: "0.68rem",
};

const ORIGIN_META: Record<
  Exclude<T1Origin, "lat">,
  { tag: string; title: string; style: CSSProperties }
> = {
  mut: {
    tag: "[M]",
    title: "Mutant widening turn",
    style: {
      background: "rgba(192, 132, 252, 0.2)",
      borderColor: "rgba(192, 132, 252, 0.5)",
      color: "#e9d5ff",
      padding: "0 0.28rem",
      fontSize: "0.64rem",
      fontFamily: "var(--font-mono)",
    },
  },
  burst: {
    tag: "[B]",
    title: "CorePool followup burst turn",
    style: {
      background: "rgba(251, 146, 60, 0.2)",
      borderColor: "rgba(251, 146, 60, 0.5)",
      color: "#fed7aa",
      padding: "0 0.28rem",
      fontSize: "0.64rem",
      fontFamily: "var(--font-mono)",
    },
  },
  reuse: {
    tag: "[R]",
    title: "Prefix-reuse widening turn",
    style: {
      background: "rgba(56, 189, 248, 0.2)",
      borderColor: "rgba(56, 189, 248, 0.5)",
      color: "#bae6fd",
      padding: "0 0.28rem",
      fontSize: "0.64rem",
      fontFamily: "var(--font-mono)",
    },
  },
  front: {
    tag: "[F]",
    title: "Frontier widening turn",
    style: {
      background: "rgba(45, 212, 191, 0.2)",
      borderColor: "rgba(45, 212, 191, 0.5)",
      color: "#99f6e4",
      padding: "0 0.28rem",
      fontSize: "0.64rem",
      fontFamily: "var(--font-mono)",
    },
  },
  reset_lethal: {
    tag: "[K]",
    title: "Necro-kill board reset (same turn continues)",
    style: {
      background: "rgba(34, 197, 94, 0.22)",
      borderColor: "rgba(74, 222, 128, 0.55)",
      color: "#bbf7d0",
      padding: "0 0.28rem",
      fontSize: "0.64rem",
      fontFamily: "var(--font-mono)",
    },
  },
  resign: {
    tag: "[X]",
    title: "Resign board (collect income, then reset)",
    style: {
      background: "rgba(244, 63, 94, 0.22)",
      borderColor: "rgba(251, 113, 133, 0.55)",
      color: "#fecdd3",
      padding: "0 0.28rem",
      fontSize: "0.64rem",
      fontFamily: "var(--font-mono)",
    },
  },
};

function OriginBadge({ origin }: { origin?: T1Origin }) {
  if (!origin || origin === "lat") return null;
  const meta = ORIGIN_META[origin];
  if (!meta) return null;
  return (
    <span className="badge" style={meta.style} title={meta.title}>
      {meta.tag}
    </span>
  );
}

const NUM_TD: CSSProperties = {
  textAlign: "right",
  fontVariantNumeric: "tabular-nums",
  whiteSpace: "nowrap",
};

const NUM_TH: CSSProperties = {
  textAlign: "right",
  whiteSpace: "nowrap",
};

const CRUMB_BTN: CSSProperties = {
  background: "none",
  border: "none",
  padding: "0 2px",
  color: "#93c5fd",
  cursor: "pointer",
  font: "inherit",
  textDecoration: "underline",
  textUnderlineOffset: 2,
};

function Crumbs({
  items,
  onPick,
  onHover,
}: {
  items: string[];
  onPick: (i: number) => void;
  onHover?: (i: number | null) => void;
}) {
  if (items.length === 0) return null;
  return (
    <div style={{ fontSize: "0.78rem", lineHeight: 1.5, display: "flex", flexWrap: "wrap", alignItems: "center", gap: 2 }}>
      {items.map((s, i) => (
        <span
          key={i}
          onMouseEnter={onHover ? () => onHover(i) : undefined}
          onMouseLeave={onHover ? () => onHover(null) : undefined}
          style={{ display: "inline-flex", alignItems: "center", gap: 2 }}
        >
          {i > 0 && <span style={{ opacity: 0.45 }}>›</span>}
          {i === items.length - 1 ? (
            <strong style={{ color: "var(--text-dark)" }}>{s}</strong>
          ) : (
            <button type="button" style={CRUMB_BTN} onClick={() => onPick(i)}>
              {s}
            </button>
          )}
        </span>
      ))}
    </div>
  );
}

// ── Refuted-Favorite helper ──────────────────────────────────────────────────

interface RefutedFavInfo {
  /** Child IDs (`c.t`) tied at `maxN` whose `q` trails an `n >= 15` sibling by `>= 0.20`. */
  ids: Set<number>;
  /** Gap per refuted-favorite child ID (`bestQualifiedQ - c.q`). */
  gaps: Map<number, number>;
  /** Largest gap among refuted favorites, for header badge. */
  maxGap: number;
  bestSiblingLabel: string;
  bestSiblingQ: number;
}

function computeRefutedFavorites(children: T1Child[]): RefutedFavInfo | null {
  if (children.length < 2) return null;
  let maxN = 0;
  let bestQualifiedQ = -Infinity;
  let bestSiblingLabel = "";
  for (const c of children) {
    if (c.n > maxN) maxN = c.n;
    if (c.n >= 15 && c.q != null && Number.isFinite(c.q) && c.q > bestQualifiedQ) {
      bestQualifiedQ = c.q;
      bestSiblingLabel = c.label;
    }
  }
  if (maxN <= 0 || !Number.isFinite(bestQualifiedQ)) return null;
  const ids = new Set<number>();
  const gaps = new Map<number, number>();
  let maxGap = 0;
  for (const c of children) {
    if (c.n === maxN && c.q != null && Number.isFinite(c.q)) {
      const gap = bestQualifiedQ - c.q;
      if (gap >= 0.2 - 1e-9) {
        ids.add(c.t);
        gaps.set(c.t, gap);
        if (gap > maxGap) maxGap = gap;
      }
    }
  }
  if (ids.size === 0) return null;
  return { ids, gaps, maxGap, bestSiblingLabel, bestSiblingQ: bestQualifiedQ };
}

// ── Unit filter helper for Tier-1 search box ─────────────────────────────────

const UNIT_SEARCH_TOKENS: [string, string][] = UNITS.map((u) => [u.name.toLowerCase(), u.ch]);

function matchesTurnFilter(c: T1Child, rawQuery: string): boolean {
  const q = rawQuery.trim().toLowerCase();
  if (!q) return true;
  const terms = q.split(/\s+/).filter(Boolean);
  const labelLower = c.label.toLowerCase();
  return terms.every((term) => {
    if (labelLower.includes(term)) return true;
    // Allow typing full unit names like "warg" or "skeleton" to match "W" or "K" tokens in compact labels.
    for (const [uName, uCh] of UNIT_SEARCH_TOKENS) {
      if (uName.startsWith(term) && term.length >= 3 && c.label.includes(uCh)) {
        return true;
      }
    }
    if (term === "leaf" && !c.expanded) return true;
    if (term === "expanded" && c.expanded) return true;
    if ((term === "term" || term === "mate" || term === "win") && c.terminal) return true;
    if (c.origin && (term === c.origin || (term === "mutant" && c.origin === "mut"))) return true;
    if ((term === "reset" || term === "lethal") && c.origin === "reset_lethal") return true;
    if (term === "same_side" && c.same_side) return true;
    return false;
  });
}

// ── LiveSearch (sequential setTimeout + exponential backoff + visibility) ───

const LiveSearch = memo(function LiveSearch({
  onBoardN,
}: {
  onBoardN: (n: BoardSize) => void;
}) {
  const [live, setLive] = useState<Live | null>(null);
  const onBoardNRef = useRef(onBoardN);
  onBoardNRef.current = onBoardN;

  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let currentAbort: AbortController | null = null;
    let failCount = 0;

    const clearTimer = () => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
    };

    const schedule = (ms: number) => {
      clearTimer();
      if (!stopped && (typeof document === "undefined" || !document.hidden)) {
        timer = setTimeout(() => void tick(), ms);
      }
    };

    const tick = async () => {
      if (stopped) return;
      if (typeof document !== "undefined" && document.hidden) return;
      const ac = new AbortController();
      currentAbort = ac;
      try {
        const l = await api<Live | null>("/live", ac.signal);
        if (stopped || ac.signal.aborted) return;
        failCount = 0;
        const bn = validBoardN(l?.board_n);
        if (bn) onBoardNRef.current(bn);
        setLive(l);
        // Poll briskly while a search is actively running; relax slightly when idle.
        schedule(l?.running ? 320 : 950);
      } catch (e) {
        if (stopped || isAbortError(e)) return;
        failCount += 1;
        setLive(null);
        // Exponential backoff: 1s -> 2s -> 4s -> 8s -> 15s cap when `--lattice-net` is down.
        const backoff = Math.min(15000, 1000 * Math.pow(2, Math.min(failCount - 1, 4)));
        schedule(backoff);
      } finally {
        if (currentAbort === ac) currentAbort = null;
      }
    };

    const onVisibility = () => {
      if (stopped) return;
      if (document.hidden) {
        clearTimer();
        currentAbort?.abort();
      } else {
        failCount = 0;
        schedule(0);
      }
    };

    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibility);
    }
    schedule(0);

    return () => {
      stopped = true;
      clearTimer();
      currentAbort?.abort();
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibility);
      }
    };
  }, []);

  if (!live || !live.running) return null;

  const sc = shareScale(
    live.children.map((c) => c.n),
    live.children.map((c) => c.prior),
  );
  const progress =
    live.secs > 0 ? live.ms / 1000 / live.secs : live.visits / Math.max(1, live.n1);

  return (
    <div
      className="panel-dark"
      style={{
        marginBottom: "0.85rem",
        padding: "0.7rem 0.9rem",
        borderColor: "rgba(99, 102, 241, 0.55)",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "0.5rem", marginBottom: 6, fontSize: "0.82rem" }}>
        <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "0.45rem" }}>
          <span className="badge badge--accent">● Live search</span>
          <span>
            turn <strong>{live.turn}</strong>
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 4, color: SIDE_FILL[live.side], fontWeight: 700 }}>
            <SideDot side={live.side} />
            {SIDE_NAME[live.side]} to move
          </span>
          <span>·</span>
          <span style={{ fontVariantNumeric: "tabular-nums" }}>
            {live.secs > 0
              ? `${live.visits.toLocaleString()} visits`
              : `${live.visits.toLocaleString()} / ${live.n1.toLocaleString()} visits`}
          </span>
          <span>·</span>
          <span style={{ fontVariantNumeric: "tabular-nums" }}>
            {(live.ms / 1000).toFixed(1)}
            {live.secs > 0 ? ` / ${live.secs}` : ""}s
          </span>
          <span>·</span>
          <span>{live.inflight} in flight</span>
          <span>·</span>
          <span>
            Q <Val dark v={live.q} />
          </span>
          <span>·</span>
          <span>
            {live.turns} turns, {live.t1_nodes.toLocaleString()} T1 nodes
          </span>
          {live.stats && (
            <>
              <span>·</span>
              <span
                style={{ fontVariantNumeric: "tabular-nums", color: "var(--text-dark-muted)" }}
                title={`Mutant ${live.stats.widen_mutant}, reuse ${live.stats.widen_reused}, burst ${live.stats.core_pool_burst} (promoted ${live.stats.core_pool_promoted}, parked ${live.stats.core_pool_parked}), descents ${live.stats.lat_descents}, depth ${live.stats.max_depth}`}
              >
                mut {live.stats.widen_mutant} / burst {live.stats.core_pool_burst} / desc{" "}
                {live.stats.lat_descents} / d{live.stats.max_depth}
              </span>
            </>
          )}
        </div>
        <Bar dark share={progress} width={180} color="#818cf8" />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: "0.75rem", marginTop: 6 }}>
        <div style={{ maxHeight: 220, overflowY: "auto" }}>
          <table className="data-table data-table--compact data-table--sticky">
            <thead>
              <tr>
                <th>Turn</th>
                <th style={NUM_TH}>Visits</th>
                <th style={NUM_TH} title="Search value for mover">Q</th>
                <th style={NUM_TH} title={FOUND_TITLE}>Found</th>
                <th style={NUM_TH} title={LATEST_TITLE}>Last</th>
              </tr>
            </thead>
            <tbody>
              {live.children.slice(0, 12).map((c) => (
                <tr key={c.t}>
                  <td className="mono" style={{ fontSize: "0.75rem", maxWidth: 230, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={c.label}>
                    <OriginBadge origin={c.origin} />
                    {c.origin && c.origin !== "lat" ? " " : ""}
                    {c.label}
                  </td>
                  <td style={NUM_TD}>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                      <Bar dark share={sc.v(c.n)} ghost={sc.p(c.prior)} width={56} />
                      <span>{c.n}</span>
                    </span>
                  </td>
                  <td style={NUM_TD}>
                    <Val dark v={c.q} />
                  </td>
                  <td style={NUM_TD}>
                    <Found c={c} />
                  </td>
                  <td style={NUM_TD}>
                    <Latest c={c} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{ fontSize: "0.76rem", maxHeight: 220, overflowY: "auto" }}>
          <div style={{ fontWeight: 600, color: "var(--text-dark-muted)", marginBottom: 4, textTransform: "uppercase", letterSpacing: "0.05em", fontSize: "0.68rem" }}>
            Latest visits (newest first)
          </div>
          {live.recent.slice(0, 10).map((r, i) => (
            <div key={i} style={{ marginBottom: 3, opacity: Math.max(0.35, 1 - i * 0.065), lineHeight: 1.35 }}>
              <Val dark v={r.value} />{" "}
              {r.path.map((p, d) => (
                <span key={d} className="mono" style={{ fontSize: "0.73rem" }}>
                  {d > 0 && <span style={{ opacity: 0.45 }}> › </span>}
                  <span
                    style={{
                      color: d % 2 === 0 ? SIDE_FILL[live.side] : SIDE_FILL[1 - live.side],
                      fontWeight: d === r.path.length - 1 ? 600 : 400,
                    }}
                  >
                    {p.length > 44 ? `${p.slice(0, 44)}…` : p}
                  </span>
                </span>
              ))}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
});

// ── Tier-1 Convergence Curves Chart ──────────────────────────────────────────

const CURVE_COLORS = [
  "#60a5fa", // blue
  "#fbbf24", // amber
  "#34d399", // emerald
  "#f472b6", // pink
  "#a78bfa", // violet
  "#fb923c", // orange
];

interface T1CurvesChartProps {
  curves: T1Curves;
  chosenT: number | null;
  /** Current scrubber visit count for this node (1..curves.total_visits). */
  scrubVisits: number;
  /** Whether scrubbing directly on the chart updates the root `k` slider. */
  canScrub: boolean;
  onScrubVisits?: (v: number | null) => void;
  pinnedCurveT: number | null;
  onTogglePinCurve: (t: number) => void;
  onHoverCurveChild: (t: number | null) => void;
}

const T1CurvesChart = memo(function T1CurvesChart({
  curves,
  chosenT,
  scrubVisits,
  canScrub,
  onScrubVisits,
  pinnedCurveT,
  onTogglePinCurve,
  onHoverCurveChild,
}: T1CurvesChartProps) {
  const [open, setOpen] = useState(true);
  const [mode, setMode] = useState<"q" | "share">("q");
  const [localHoverT, setLocalHoverT] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const draggingRef = useRef(false);

  // Pick top 5 children by total_n, plus `chosenT` if present and not already included (max 6).
  const series = useMemo(() => {
    const sorted = [...curves.children].sort((a, b) => b.total_n - a.total_n);
    const picked = sorted.slice(0, 5);
    if (chosenT != null && !picked.some((c) => c.t === chosenT)) {
      const ch = sorted.find((c) => c.t === chosenT);
      if (ch) picked.push(ch);
    } else if (sorted.length > 5) {
      picked.push(sorted[5]);
    }
    return picked;
  }, [curves.children, chosenT]);

  const xs = curves.xs;
  const maxX = Math.max(2, curves.total_visits, xs[xs.length - 1] ?? 2);
  const minX = Math.min(1, xs[0] ?? 1);

  const W = 460;
  const H = 124;
  const PAD_L = 36;
  const PAD_R = 10;
  const PAD_T = 10;
  const PAD_B = 18;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const xPx = useCallback(
    (v: number) => {
      const clamped = Math.max(minX, Math.min(maxX, v));
      return PAD_L + ((clamped - minX) / Math.max(1, maxX - minX)) * plotW;
    },
    [minX, maxX, plotW],
  );

  // Compute Y bounds depending on mode ("q" vs "share").
  const yDomain = useMemo(() => {
    if (mode === "q") {
      let lo = Infinity;
      let hi = -Infinity;
      for (const v of curves.node_q) {
        if (v != null && Number.isFinite(v)) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      for (const c of series) {
        for (const v of c.q) {
          if (v != null && Number.isFinite(v)) {
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
        }
      }
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { min: 0, max: 1, ticks: [0, 0.5, 1] };
      const mid = 0.5 * (lo + hi);
      const half = Math.max(0.14, 0.5 * (hi - lo) + 0.04);
      let y0 = Math.max(0, Math.floor((mid - half) * 20) / 20);
      let y1 = Math.min(1, Math.ceil((mid + half) * 20) / 20);
      if (y1 - y0 < 0.2) {
        y0 = Math.max(0, y0 - 0.1);
        y1 = Math.min(1, y1 + 0.1);
      }
      const ticks = [y0, Number((0.5 * (y0 + y1)).toFixed(2)), y1];
      if (y0 < 0.5 && y1 > 0.5 && !ticks.some((t) => Math.abs(t - 0.5) < 0.03)) {
        ticks.push(0.5);
        ticks.sort((a, b) => a - b);
      }
      return { min: y0, max: y1, ticks };
    } else {
      let maxShare = 20;
      for (let i = 0; i < xs.length; i++) {
        let sumN = 0;
        for (const ch of curves.children) sumN += ch.n[i] ?? 0;
        const denom = Math.max(1, xs[i] - 1, sumN);
        for (const c of series) {
          const sh = xs[i] > 1 || sumN > 0 ? (100 * (c.n[i] ?? 0)) / denom : 0;
          if (sh > maxShare) maxShare = sh;
        }
      }
      const y1 = Math.min(100, Math.max(25, Math.ceil(maxShare / 10) * 10));
      return { min: 0, max: y1, ticks: [0, Math.round(y1 / 2), y1] };
    }
  }, [mode, curves.node_q, curves.children, series, xs]);

  const yPx = useCallback(
    (v: number) => {
      const span = Math.max(1e-6, yDomain.max - yDomain.min);
      const norm = (v - yDomain.min) / span;
      return PAD_T + (1 - Math.max(0, Math.min(1, norm))) * plotH;
    },
    [yDomain, plotH],
  );

  const scrubFromClientX = useCallback(
    (clientX: number) => {
      if (!canScrub || !onScrubVisits || !svgRef.current) return;
      const rect = svgRef.current.getBoundingClientRect();
      if (rect.width <= 0) return;
      const svgX = ((clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (svgX - PAD_L) / plotW));
      const v = Math.round(minX + frac * (maxX - minX));
      onScrubVisits(v >= maxX ? null : Math.max(1, v));
    },
    [canScrub, onScrubVisits, minX, maxX, plotW],
  );

  useEffect(() => {
    const onUp = () => {
      draggingRef.current = false;
    };
    window.addEventListener("pointerup", onUp);
    return () => window.removeEventListener("pointerup", onUp);
  }, []);

  const activeHighlightT = localHoverT ?? pinnedCurveT;

  const hoverItem = (t: number | null) => {
    setLocalHoverT(t);
    onHoverCurveChild(t);
  };

  if (xs.length < 2 || series.length === 0) return null;

  const nodePath =
    mode === "q"
      ? xs
          .map((x, i) => {
            const v = curves.node_q[i];
            return v != null && Number.isFinite(v) ? `${xPx(x).toFixed(1)},${yPx(v).toFixed(1)}` : null;
          })
          .filter((p): p is string => p !== null)
          .join(" ")
      : "";

  const scrubX = xPx(scrubVisits);

  return (
    <div
      style={{
        background: "#141820",
        border: "1px solid var(--border-dark)",
        borderRadius: "var(--radius-sm)",
        padding: "0.45rem 0.6rem",
        marginBottom: "0.55rem",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
        <button
          type="button"
          className="btn btn--sm btn--subtle"
          style={{ padding: "0.1rem 0.35rem", fontSize: "0.75rem", fontWeight: 600, color: "var(--text-dark)" }}
          onClick={() => setOpen((o) => !o)}
        >
          Convergence curves {open ? "▴" : "▾"}
        </button>
        {open && (
          <div className="pill-toggle" style={{ padding: 2 }}>
            <button
              type="button"
              aria-pressed={mode === "q"}
              className={mode === "q" ? "btn--active" : undefined}
              style={{ padding: "0.1rem 0.5rem", fontSize: "0.7rem" }}
              onClick={() => setMode("q")}
            >
              Q value
            </button>
            <button
              type="button"
              aria-pressed={mode === "share"}
              className={mode === "share" ? "btn--active" : undefined}
              style={{ padding: "0.1rem 0.5rem", fontSize: "0.7rem" }}
              onClick={() => setMode("share")}
            >
              Visit share %
            </button>
          </div>
        )}
      </div>

      {open && (
        <>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${W} ${H}`}
            width="100%"
            style={{
              display: "block",
              marginTop: 4,
              cursor: canScrub ? "ew-resize" : "default",
              userSelect: "none",
              touchAction: "none",
            }}
            onPointerDown={(e) => {
              if (!canScrub) return;
              draggingRef.current = true;
              scrubFromClientX(e.clientX);
            }}
            onPointerMove={(e) => {
              if (draggingRef.current) scrubFromClientX(e.clientX);
            }}
          >
            {/* Gridlines & Y labels */}
            {yDomain.ticks.map((tk) => {
              const y = yPx(tk);
              const isEven = mode === "q" && Math.abs(tk - 0.5) < 1e-6;
              return (
                <g key={tk}>
                  <line
                    x1={PAD_L}
                    x2={W - PAD_R}
                    y1={y}
                    y2={y}
                    stroke={isEven ? "rgba(255,255,255,0.24)" : "rgba(255,255,255,0.09)"}
                    strokeDasharray={isEven ? "3 3" : undefined}
                  />
                  <text
                    x={PAD_L - 4}
                    y={y}
                    textAnchor="end"
                    dy="0.32em"
                    fontSize={9}
                    fill="#8b95a5"
                    style={{ fontVariantNumeric: "tabular-nums" }}
                  >
                    {mode === "q" ? tk.toFixed(2) : `${tk}%`}
                  </text>
                </g>
              );
            })}

            {/* X axis baseline & endpoints */}
            <line x1={PAD_L} x2={W - PAD_R} y1={H - PAD_B} y2={H - PAD_B} stroke="rgba(255,255,255,0.16)" />
            <text x={PAD_L} y={H - 5} textAnchor="start" fontSize={8.5} fill="#8b95a5">
              1
            </text>
            <text x={PAD_L + plotW / 2} y={H - 5} textAnchor="middle" fontSize={8.5} fill="#8b95a5">
              {Math.round((minX + maxX) / 2).toLocaleString()} visits
            </text>
            <text x={W - PAD_R} y={H - 5} textAnchor="end" fontSize={8.5} fill="#8b95a5">
              {maxX.toLocaleString()}
            </text>

            {/* Child curves */}
            {series.map((c, idx) => {
              const color = CURVE_COLORS[idx % CURVE_COLORS.length];
              const pts: { x: number; y: number }[] = [];
              for (let i = 0; i < xs.length; i++) {
                if (mode === "q") {
                  const qv = c.q[i];
                  if (qv != null && Number.isFinite(qv)) {
                    pts.push({ x: xPx(xs[i]), y: yPx(qv) });
                  }
                } else {
                  const cn = c.n[i] ?? 0;
                  if (cn > 0 || (pts.length > 0 && xs[i] > 1)) {
                    let sumN = 0;
                    for (const ch of curves.children) sumN += ch.n[i] ?? 0;
                    const denom = Math.max(1, xs[i] - 1, sumN);
                    pts.push({ x: xPx(xs[i]), y: yPx((100 * cn) / denom) });
                  }
                }
              }
              if (pts.length === 0) return null;
              const hi = activeHighlightT === c.t;
              const dimmed = activeHighlightT !== null && !hi;
              const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
              const first = pts[0];
              const last = pts[pts.length - 1];
              return (
                <g
                  key={c.t}
                  opacity={dimmed ? 0.22 : 0.95}
                  onMouseEnter={() => hoverItem(c.t)}
                  onMouseLeave={() => hoverItem(null)}
                  onClick={(e) => {
                    e.stopPropagation();
                    onTogglePinCurve(c.t);
                  }}
                  style={{ cursor: "pointer" }}
                >
                  <title>{`${c.label} — ${c.total_n} visits, final Q ${val(c.final_q)}`}</title>
                  {pts.length >= 2 && (
                    <polyline
                      points={poly}
                      fill="none"
                      stroke={color}
                      strokeWidth={hi ? 2.7 : c.t === chosenT ? 2.1 : 1.5}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                    />
                  )}
                  <circle cx={first.x} cy={first.y} r={hi ? 2.8 : 1.8} fill={color} />
                  <circle cx={last.x} cy={last.y} r={hi ? 3.2 : 2.3} fill={color} />
                </g>
              );
            })}

            {/* Node Q dashed white curve */}
            {mode === "q" && nodePath && (
              <polyline
                points={nodePath}
                fill="none"
                stroke="#f8fafc"
                strokeWidth={1.5}
                strokeDasharray="4 3"
                opacity={activeHighlightT !== null ? 0.45 : 0.9}
                pointerEvents="none"
              />
            )}

            {/* Vertical scrubber line synchronized with slider k */}
            <line
              x1={scrubX}
              x2={scrubX}
              y1={PAD_T - 2}
              y2={H - PAD_B}
              stroke="#fbbf24"
              strokeWidth={1.3}
              strokeDasharray={scrubVisits < maxX ? undefined : "2 3"}
              opacity={scrubVisits < maxX ? 0.95 : 0.45}
              pointerEvents="none"
            />
            {scrubVisits < maxX && (
              <circle cx={scrubX} cy={PAD_T} r={3} fill="#fbbf24" pointerEvents="none" />
            )}
          </svg>

          {/* Interactive color-coded legend */}
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 6px", marginTop: 4, fontSize: "0.7rem" }}>
            {mode === "q" && (
              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  padding: "1px 5px",
                  borderRadius: 4,
                  background: "rgba(255,255,255,0.05)",
                  color: "#e2e8f0",
                }}
                title="Node backed-up / running value"
              >
                <span style={{ width: 12, borderTop: "2px dashed #f8fafc" }} />
                node Q
              </span>
            )}
            {series.map((c, idx) => {
              const color = CURVE_COLORS[idx % CURVE_COLORS.length];
              const hi = activeHighlightT === c.t;
              const isPinned = pinnedCurveT === c.t;
              const short = c.label.length > 20 ? `${c.label.slice(0, 20)}…` : c.label;
              return (
                <button
                  key={c.t}
                  type="button"
                  onMouseEnter={() => hoverItem(c.t)}
                  onMouseLeave={() => hoverItem(null)}
                  onClick={() => onTogglePinCurve(c.t)}
                  title={`${c.label} (${c.total_n} visits, final Q ${val(c.final_q)}) — click to pin`}
                  className="mono"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 4,
                    padding: "1px 6px",
                    borderRadius: 4,
                    border: `1px solid ${hi || isPinned ? color : "rgba(255,255,255,0.12)"}`,
                    background: hi || isPinned ? "rgba(255,255,255,0.11)" : "rgba(255,255,255,0.03)",
                    color: "#e6ebf2",
                    fontSize: "0.69rem",
                    cursor: "pointer",
                  }}
                >
                  <span style={{ width: 7, height: 7, borderRadius: "50%", background: color, flex: "0 0 auto" }} />
                  {c.t === chosenT && <span title="Played">★</span>}
                  <span>{short}</span>
                  <span style={{ opacity: 0.65 }}>({c.total_n})</span>
                </button>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
});

// ── Tier-1 Section (memoized to prevent hover jank) ──────────────────────────

type T1SortKey = "visits" | "q" | "mean" | "sv" | "surprise" | "prior" | "found" | "last_at";

const ROWS = 60;

interface T1PathStep {
  t: number;
  label: string;
  full?: string;
  from?: string;
  postBoard?: string;
}

interface T1SectionProps {
  t1: T1Node;
  t1Path: T1PathStep[];
  summaryVisits: number;
  sliderK: number | null;
  curves: T1Curves | null;
  pinnedChildT: number | null;
  comparedTs: number[];
  onChangeK: (k: number | null) => void;
  onPickCrumb: (idx: number) => void;
  onHoverCrumb: (idx: number | null) => void;
  onHoverChild: (child: T1Child | null) => void;
  onTogglePinChild: (t: number) => void;
  onOpenChild: (child: T1Child) => void;
  onToggleCompare: (t: number) => void;
  onClearCompare: () => void;
  onHoverCurveChild: (t: number | null) => void;
}

const T1Section = memo(function T1Section({
  t1,
  t1Path,
  summaryVisits,
  sliderK,
  curves,
  pinnedChildT,
  comparedTs,
  onChangeK,
  onPickCrumb,
  onHoverCrumb,
  onHoverChild,
  onTogglePinChild,
  onOpenChild,
  onToggleCompare,
  onClearCompare,
  onHoverCurveChild,
}: T1SectionProps) {
  const [sortKey, setSortKey] = useState<T1SortKey>("visits");
  const [sortDir, setSortDir] = useState<"desc" | "asc">("desc");
  const [filter, setFilter] = useState("");
  const [allRows, setAllRows] = useState(false);
  const [showAllCols, setShowAllCols] = useState(false);

  const toggleSort = (k: T1SortKey) => {
    if (sortKey === k) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortKey(k);
      // "found" naturally reads earliest-discovered first on first click; all others largest first.
      setSortDir(k === "found" ? "asc" : "desc");
    }
  };

  const t1Sc = useMemo(
    () =>
      shareScale(
        t1.children.map((c) => c.n),
        t1.children.map((c) => c.prior),
      ),
    [t1.children],
  );

  const refutedFav = useMemo(() => computeRefutedFavorites(t1.children), [t1.children]);

  const filteredAndSorted = useMemo(() => {
    const base = filter.trim() ? t1.children.filter((c) => matchesTurnFilter(c, filter)) : t1.children.slice();
    const metricOf = (c: T1Child): number | null => {
      switch (sortKey) {
        case "visits":
          return c.n;
        case "q":
          return c.q;
        case "mean":
          return c.mean ?? c.q;
        case "sv":
          return c.sv;
        case "surprise":
          return c.q != null && c.sv != null ? c.q - c.sv : null;
        case "prior":
          return c.prior;
        case "found":
          return c.found_at ?? c.found_visit ?? c.found ?? null;
        case "last_at":
          return c.last_at ?? null;
      }
    };
    const mul = sortDir === "desc" ? -1 : 1;
    base.sort((a, b) => {
      const va = metricOf(a);
      const vb = metricOf(b);
      const aNull = va == null || !Number.isFinite(va);
      const bNull = vb == null || !Number.isFinite(vb);
      if (aNull && bNull) return b.n - a.n;
      if (aNull) return 1;
      if (bNull) return -1;
      if (va !== vb) return (va - vb) * mul;
      return b.n - a.n;
    });
    return base;
  }, [t1.children, filter, sortKey, sortDir]);

  const visibleRows = allRows ? filteredAndSorted : filteredAndSorted.slice(0, ROWS);
  const comparedSet = useMemo(() => new Set(comparedTs), [comparedTs]);

  const sortArrow = (k: T1SortKey) =>
    sortKey === k ? (sortDir === "desc" ? " ▾" : " ▴") : "";

  const thBtnStyle: CSSProperties = {
    background: "none",
    border: "none",
    padding: 0,
    font: "inherit",
    color: "inherit",
    cursor: "pointer",
    fontWeight: 600,
    whiteSpace: "nowrap",
  };

  // Synchronized scrubber visit count for `T1CurvesChart`.
  const atRoot = t1.t === 0;
  const scrubVisits = curves
    ? atRoot
      ? Math.min(curves.total_visits, sliderK ?? curves.total_visits)
      : sliderK == null
        ? curves.total_visits
        : Math.min(curves.total_visits, Math.max(1, t1.n))
    : 1;

  return (
    <div
      className={`panel-dark lat-t1-card${showAllCols ? " lat-t1-all-cols" : ""}`}
      style={{ minWidth: 0, display: "flex", flexDirection: "column", gap: "0.4rem", padding: "0.65rem 0.72rem" }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.4rem", flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
          <strong style={{ fontSize: "0.92rem" }}>Tier 1 — Complete Turns</strong>
          <span className="badge badge--muted">{t1.n.toLocaleString()} visits</span>
          <span className="badge badge--muted" title="Node search value for mover">
            Q <Val dark v={t1.q} />
          </span>
          {(t1.points_to_win ?? 1) > 1 && t1.scores && (
            <span
              className="badge badge--accent"
              title={`Match score: Yellow ${t1.scores[0]} – ${t1.scores[1]} Blue (first to ${t1.points_to_win})`}
              style={{ fontVariantNumeric: "tabular-nums" }}
            >
              Y {t1.scores[0]}–{t1.scores[1]} B (to {t1.points_to_win})
            </span>
          )}
          {t1.post_reset_same_turn && (
            <span
              className="badge badge--ok"
              title="Mid-turn post-reset continuation (same side continues as opener)"
            >
              ↺ post-reset
            </span>
          )}
          {t1.spawn_locked && (
            <span
              className="badge badge--muted"
              title="Spawning is locked on this opener turn"
            >
              no spawn
            </span>
          )}
          {t1.mean != null && t1.q != null && Math.abs(t1.mean - t1.q) >= 0.005 && (
            <span className="badge badge--muted" title="Plain mean of returns (vs power-mean Q)">
              mean <Val dark v={t1.mean} />
            </span>
          )}
          {t1.stats && (
            <span
              className="badge badge--muted"
              style={{ fontVariantNumeric: "tabular-nums" }}
              title={`Search summary: ${t1.stats.widen_mutant} mutant, ${t1.stats.widen_reused} reuse, ${t1.stats.core_pool_burst} burst (${t1.stats.core_pool_promoted} promoted / ${t1.stats.core_pool_parked} parked), ${t1.stats.lat_descents} root lattice descents, max depth ${t1.stats.max_depth}`}
            >
              mut {t1.stats.widen_mutant} / burst {t1.stats.core_pool_burst} / desc{" "}
              {t1.stats.lat_descents} / d{t1.stats.max_depth}
            </span>
          )}
          {refutedFav && (
            <span
              className="badge badge--danger"
              title={`Most-visited turn trails "${refutedFav.bestSiblingLabel}" (Q ${refutedFav.bestSiblingQ.toFixed(3)}) by ${refutedFav.maxGap.toFixed(3)}`}
            >
              ⚠ refuted fav (−{refutedFav.maxGap.toFixed(2)})
            </span>
          )}
        </div>
        <span style={{ fontSize: "0.74rem", color: "var(--text-dark-muted)" }}>
          {t1.children.length} turns
        </span>
      </div>

      <Crumbs items={t1Path.map((p) => p.label)} onPick={onPickCrumb} onHover={onHoverCrumb} />

      {/* First-k-visits slider */}
      {summaryVisits > 1 && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            flexWrap: "wrap",
            fontSize: "0.76rem",
            color: "var(--text-dark-muted)",
            background: "var(--surface-dark-2)",
            padding: "0.3rem 0.55rem",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border-dark)",
          }}
          title="Inspect the Tier-1 tree as it stood after the search's first k root visits"
        >
          <span style={{ fontWeight: 600, color: "var(--text-dark)" }}>First k:</span>
          <button
            type="button"
            className="btn btn--sm"
            style={{ padding: "0.08rem 0.38rem", fontSize: "0.72rem" }}
            disabled={(sliderK ?? summaryVisits) <= 1}
            onClick={() => {
              const cur = sliderK ?? summaryVisits;
              onChangeK(Math.max(1, cur - 1));
            }}
            title="Step 1 visit back"
          >
            −
          </button>
          <input
            type="range"
            min={1}
            max={summaryVisits}
            value={sliderK ?? summaryVisits}
            onChange={(e) => {
              const v = Number(e.target.value);
              onChangeK(v >= summaryVisits ? null : v);
            }}
            style={{ flex: "1 1 120px", minWidth: 90, accentColor: "#60a5fa" }}
          />
          <button
            type="button"
            className="btn btn--sm"
            style={{ padding: "0.08rem 0.38rem", fontSize: "0.72rem" }}
            disabled={sliderK == null}
            onClick={() => {
              if (sliderK == null) return;
              const next = sliderK + 1;
              onChangeK(next >= summaryVisits ? null : next);
            }}
            title="Step 1 visit forward"
          >
            +
          </button>
          <span style={{ fontVariantNumeric: "tabular-nums", minWidth: 88, textAlign: "right", color: "var(--text-dark)" }}>
            {(sliderK ?? summaryVisits).toLocaleString()} / {summaryVisits.toLocaleString()}
          </span>
          {sliderK != null && (
            <button
              type="button"
              className="btn btn--sm btn--active"
              style={{ padding: "0.08rem 0.42rem", fontSize: "0.7rem" }}
              onClick={() => onChangeK(null)}
            >
              All
            </button>
          )}
        </div>
      )}

      {/* Convergence Curves Chart */}
      {curves && curves.xs.length >= 2 && curves.children.length > 0 && (
        <T1CurvesChart
          curves={curves}
          chosenT={t1.chosen}
          scrubVisits={scrubVisits}
          canScrub={atRoot && summaryVisits > 1}
          onScrubVisits={onChangeK}
          pinnedCurveT={pinnedChildT}
          onTogglePinCurve={onTogglePinChild}
          onHoverCurveChild={onHoverCurveChild}
        />
      )}

      {/* Filter & Compare Toolbar */}
      <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
        <div style={{ position: "relative", flex: "1 1 180px", display: "flex", alignItems: "center" }}>
          <input
            type="search"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter turn, cell (d3), unit (K, warg)…"
            style={{ width: "100%", fontSize: "0.76rem", paddingRight: filter ? 24 : 8 }}
            aria-label="Filter Tier-1 turns"
          />
          {filter && (
            <button
              type="button"
              onClick={() => setFilter("")}
              style={{
                position: "absolute",
                right: 4,
                background: "none",
                border: "none",
                cursor: "pointer",
                opacity: 0.7,
                fontSize: "0.75rem",
              }}
              title="Clear filter"
            >
              ✕
            </button>
          )}
        </div>
        {filter.trim() !== "" && (
          <span style={{ fontSize: "0.72rem", color: "var(--text-dark-muted)", fontVariantNumeric: "tabular-nums" }}>
            {filteredAndSorted.length}/{t1.children.length}
          </span>
        )}
        <button
          type="button"
          className={showAllCols ? "btn btn--sm btn--active lat-t1-cols-toggle" : "btn btn--sm lat-t1-cols-toggle"}
          style={{ padding: "0.16rem 0.44rem", fontSize: "0.7rem" }}
          onClick={() => setShowAllCols((v) => !v)}
          title="Toggle Mean, Found, and Last columns"
        >
          {showAllCols ? "Compact cols" : "+3 cols"}
        </button>
        {comparedTs.length > 0 && (
          <button
            type="button"
            className="btn btn--sm btn--active"
            style={{ padding: "0.18rem 0.48rem", fontSize: "0.72rem" }}
            onClick={onClearCompare}
            title="Clear pinned comparison turns (Esc)"
          >
            ⇄ Compare ({comparedTs.length}/2) ✕
          </button>
        )}
      </div>

      {/* Tier-1 Turns Table */}
      <div
        style={{
          maxHeight: "clamp(190px, calc(100vh - 495px), 440px)",
          overflow: "auto",
          border: "1px solid var(--border-dark)",
          borderRadius: "var(--radius-sm)",
        }}
      >
        <table className="data-table data-table--compact data-table--sticky">
          <thead>
            <tr>
              <th style={{ width: 22, padding: "0.24rem 0.28rem" }} title="Pin up to 2 turns for side-by-side comparison">
                ⇄
              </th>
              <th>Turn</th>
              <th style={NUM_TH} title="Visit share (blue) over prior (gold)">
                <button type="button" style={thBtnStyle} onClick={() => toggleSort("visits")}>
                  Visits{sortArrow("visits")}
                </button>
              </th>
              <th style={NUM_TH} title="Tier-1 prior probability">
                <button type="button" style={thBtnStyle} onClick={() => toggleSort("prior")}>
                  P{sortArrow("prior")}
                </button>
              </th>
              <th
                style={NUM_TH}
                title="Backed-up search value (power mean under bp=p; plain mean under k snapshot)"
              >
                <button type="button" style={thBtnStyle} onClick={() => toggleSort("q")}>
                  Q{sortArrow("q")}
                </button>
              </th>
              <th className="lat-col-extra" style={NUM_TH} title="Plain mean of backed-up returns through this turn">
                <button type="button" style={thBtnStyle} onClick={() => toggleSort("mean")}>
                  Mean{sortArrow("mean")}
                </button>
              </th>
              <th style={NUM_TH} title="Static value from the net on the position after this turn (no search)">
                <button type="button" style={thBtnStyle} onClick={() => toggleSort("sv")}>
                  sv{sortArrow("sv")}
                </button>
              </th>
              <th style={NUM_TH} title="Search surprise: Q − sv (positive = search liked better than static eval; negative = search refuted static eval)">
                <button type="button" style={thBtnStyle} onClick={() => toggleSort("surprise")}>
                  Q−sv{sortArrow("surprise")}
                </button>
              </th>
              <th className="lat-col-extra" style={NUM_TH} title={FOUND_TITLE}>
                <button type="button" style={thBtnStyle} onClick={() => toggleSort("found")}>
                  Found{sortArrow("found")}
                </button>
              </th>
              <th className="lat-col-extra" style={NUM_TH} title={LATEST_TITLE}>
                <button type="button" style={thBtnStyle} onClick={() => toggleSort("last_at")}>
                  Last{sortArrow("last_at")}
                </button>
              </th>
              <th style={{ width: 42 }} />
            </tr>
          </thead>
          <tbody>
            {visibleRows.length === 0 ? (
              <tr>
                <td colSpan={11} style={{ textAlign: "center", padding: "1.1rem", color: "var(--text-dark-muted)" }}>
                  No turns match <code>{filter}</code>.
                </td>
              </tr>
            ) : (
              visibleRows.map((c) => {
                const chosen = t1.chosen === c.t;
                const isPinned = pinnedChildT === c.t;
                const isCompared = comparedSet.has(c.t);
                const rfGap = refutedFav?.gaps.get(c.t);
                const surprise = c.q != null && c.sv != null ? c.q - c.sv : null;
                return (
                  <tr
                    key={c.t}
                    className={isPinned ? "is-selected" : undefined}
                    onMouseEnter={() => onHoverChild(c)}
                    onMouseLeave={() => onHoverChild(null)}
                    onClick={() => onTogglePinChild(c.t)}
                    style={{
                      cursor: "pointer",
                      background:
                        !isPinned && chosen
                          ? "rgba(234, 179, 8, 0.11)"
                          : !isPinned && rfGap != null
                            ? "rgba(239, 68, 68, 0.09)"
                            : undefined,
                    }}
                  >
                    <td
                      style={{ padding: "0.22rem 0.28rem", textAlign: "center" }}
                      onClick={(e: ReactMouseEvent) => {
                        e.stopPropagation();
                        onToggleCompare(c.t);
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={isCompared}
                        onChange={() => {}}
                        aria-label={`Compare turn ${c.label}`}
                        title="Pin turn for side-by-side comparison (max 2)"
                        style={{ cursor: "pointer", accentColor: "#60a5fa", margin: 0 }}
                      />
                    </td>
                    <td style={{ whiteSpace: "normal", minWidth: 100, maxWidth: 210 }} title={c.label}>
                      <div style={{ display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap" }}>
                        {isPinned && (
                          <span title="Pinned on board" style={{ fontSize: "0.7rem" }}>
                            📌
                          </span>
                        )}
                        {chosen && (
                          <span className="badge badge--warn" style={{ padding: "0 0.35rem", fontSize: "0.66rem" }} title="Played / chosen turn">
                            ★ played
                          </span>
                        )}
                        <OriginBadge origin={c.origin} />
                        {rfGap != null && (
                          <span
                            className="badge badge--danger"
                            style={REFUTED_PILL_STYLE}
                            title={`Refuted favorite: most-visited turn trails an n ≥ 15 sibling by ${rfGap.toFixed(3)}`}
                          >
                            refuted −{rfGap.toFixed(2)}
                          </span>
                        )}
                        <span className="mono" style={{ fontSize: "0.73rem", wordBreak: "break-word" }}>
                          {c.label}
                        </span>
                        {c.same_side && (
                          <span
                            className="badge badge--ok"
                            style={{ padding: "0 0.35rem", fontSize: "0.64rem" }}
                            title="Same side continues on the fresh reset board"
                          >
                            ↺ same turn
                          </span>
                        )}
                        {c.terminal && (
                          <span className="badge badge--ok" style={{ padding: "0 0.35rem", fontSize: "0.66rem" }}>
                            ends game
                          </span>
                        )}
                      </div>
                    </td>
                    <td style={NUM_TD}>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        <Bar dark share={t1Sc.v(c.n)} ghost={t1Sc.p(c.prior)} width={26} />
                        <span>{c.n}</span>
                      </span>
                    </td>
                    <td style={{ ...NUM_TD, fontSize: "0.73rem", color: "var(--text-dark-muted)" }}>
                      {pct(c.prior)}
                    </td>
                    <td style={NUM_TD}>
                      <Val dark v={c.q} />
                    </td>
                    <td className="lat-col-extra" style={NUM_TD}>
                      <Val dark v={c.mean ?? null} />
                    </td>
                    <td style={NUM_TD}>
                      <Val dark v={c.sv} />
                    </td>
                    <td style={NUM_TD}>
                      <SignedDelta v={surprise} />
                    </td>
                    <td className="lat-col-extra" style={NUM_TD}>
                      <Found c={c} />
                    </td>
                    <td className="lat-col-extra" style={NUM_TD}>
                      <Latest c={c} />
                    </td>
                    <td style={{ padding: "0.2rem 0.28rem", textAlign: "right" }}>
                      {c.expanded ? (
                        <button
                          type="button"
                          className="btn btn--sm"
                          style={{ padding: "0.1rem 0.42rem", fontSize: "0.7rem" }}
                          onClick={(e) => {
                            e.stopPropagation();
                            onOpenChild(c);
                          }}
                          title={
                            c.same_side
                              ? "Drill into the post-reset continuation and that position's Tier-2 lattice"
                              : "Drill into the opponent's replies and that position's Tier-2 lattice"
                          }
                        >
                          open ▸
                        </button>
                      ) : (
                        <span
                          style={{ fontSize: "0.68rem", color: "var(--text-dark-muted)", opacity: 0.7 }}
                          title="Leaf turn (not expanded in Tier 1) — click row to inspect resulting board & diff"
                        >
                          leaf
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {filteredAndSorted.length > ROWS && (
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "0.75rem" }}>
          <button type="button" className="btn btn--sm" onClick={() => setAllRows((v) => !v)}>
            {allRows ? `Show top ${ROWS}` : `Show all ${filteredAndSorted.length} turns`}
          </button>
          <span style={{ color: "var(--text-dark-muted)" }}>
            Click any row (including leaf turns) to pin its resulting board & diff.
          </span>
        </div>
      )}
    </div>
  );
});

// ── Pin-2-Turns Side-by-Side Comparison Panel ────────────────────────────────

interface ComparePanelProps {
  childrenList: T1Child[];
  totalVisits: number;
  startBoard: DecodedBoard | null;
  chosenT: number | null;
  onHoverChild: (c: T1Child | null) => void;
  onPinBoardChild: (t: number) => void;
  onOpenChild: (c: T1Child) => void;
  onSwap: () => void;
  onRemove: (t: number) => void;
  onClear: () => void;
}

const ComparePanel = memo(function ComparePanel({
  childrenList,
  totalVisits,
  startBoard,
  chosenT,
  onHoverChild,
  onPinBoardChild,
  onOpenChild,
  onSwap,
  onRemove,
  onClear,
}: ComparePanelProps) {
  if (childrenList.length === 0) return null;
  const [a, b] = childrenList;

  const delta = (va: number | null | undefined, vb: number | null | undefined) =>
    va != null && vb != null && Number.isFinite(va) && Number.isFinite(vb) ? va - vb : null;

  return (
    <div className="panel-dark" style={{ marginTop: "0.9rem", padding: "0.8rem 0.95rem", display: "flex", flexDirection: "column", gap: "0.65rem" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.5rem", flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <strong style={{ fontSize: "0.92rem" }}>⇄ Turn Comparison ({childrenList.length}/2 pinned)</strong>
          {childrenList.length === 1 && (
            <span style={{ fontSize: "0.76rem", color: "var(--text-dark-muted)" }}>
              Check a second turn in the Tier-1 table to see metric deltas (A − B).
            </span>
          )}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {childrenList.length === 2 && (
            <button type="button" className="btn btn--sm" onClick={onSwap} title="Swap Turn A and Turn B">
              Swap A ⇄ B
            </button>
          )}
          <button type="button" className="btn btn--sm btn--subtle" onClick={onClear}>
            ✕ Clear (Esc)
          </button>
        </div>
      </div>

      {/* Metric deltas strip when 2 turns are pinned */}
      {a && b && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "0.45rem 1.1rem",
            alignItems: "center",
            padding: "0.45rem 0.7rem",
            borderRadius: "var(--radius-sm)",
            background: "#141820",
            border: "1px solid var(--border-dark)",
            fontSize: "0.78rem",
            fontVariantNumeric: "tabular-nums",
          }}
        >
          <span className="badge badge--accent">A − B deltas</span>
          <span>
            ΔVisits:{" "}
            <strong>
              {a.n - b.n >= 0 ? `+${a.n - b.n}` : a.n - b.n}
            </strong>{" "}
            <span style={{ color: "var(--text-dark-muted)" }}>
              ({pct(a.n / Math.max(1, totalVisits))} vs {pct(b.n / Math.max(1, totalVisits))})
            </span>
          </span>
          <span>
            ΔQ: <SignedDelta v={delta(a.q, b.q)} />
          </span>
          <span>
            ΔMean: <SignedDelta v={delta(a.mean ?? a.q, b.mean ?? b.q)} />
          </span>
          <span>
            Δsv: <SignedDelta v={delta(a.sv, b.sv)} />
          </span>
          <span>
            Δ(Q−sv):{" "}
            <SignedDelta
              v={delta(
                a.q != null && a.sv != null ? a.q - a.sv : null,
                b.q != null && b.sv != null ? b.q - b.sv : null,
              )}
            />
          </span>
          <span>
            ΔPrior:{" "}
            <SignedDelta
              v={a.prior != null && b.prior != null ? (a.prior - b.prior) * 100 : null}
              digits={1}
            />
            {a.prior != null && b.prior != null ? " pp" : ""}
          </span>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: "0.85rem" }}>
        {childrenList.map((c, idx) => {
          const postBoard = tryDecodeBoard(c.board);
          const diff =
            startBoard && postBoard
              ? diffPositions(startBoard, postBoard, marksOf(c.label, startBoard.n))
              : null;
          const surprise = c.q != null && c.sv != null ? c.q - c.sv : null;
          return (
            <div
              key={c.t}
              onMouseEnter={() => onHoverChild(c)}
              onMouseLeave={() => onHoverChild(null)}
              style={{
                display: "flex",
                flexDirection: "column",
                gap: "0.45rem",
                padding: "0.6rem 0.7rem",
                background: "#141820",
                border: "1px solid var(--border-dark)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap", fontSize: "0.77rem" }}>
                  <span className="badge badge--accent">{idx === 0 ? "Turn A" : "Turn B"}</span>
                  {c.t === chosenT && <span className="badge badge--warn">★ played</span>}
                  <span>
                    <strong>{c.n}</strong> visits ({pct(c.n / Math.max(1, totalVisits))})
                  </span>
                  <span>
                    P <strong>{pct(c.prior)}</strong>
                  </span>
                  <span>
                    Q <Val dark v={c.q} />
                  </span>
                  <span>
                    sv <Val dark v={c.sv} />
                  </span>
                  <span>
                    Q−sv <SignedDelta v={surprise} />
                  </span>
                  <span>
                    <Found c={c} />
                  </span>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  <button
                    type="button"
                    className="btn btn--sm"
                    style={{ padding: "0.1rem 0.42rem", fontSize: "0.7rem" }}
                    onClick={() => onPinBoardChild(c.t)}
                  >
                    📌 Board
                  </button>
                  {c.expanded && (
                    <button
                      type="button"
                      className="btn btn--sm"
                      style={{ padding: "0.1rem 0.42rem", fontSize: "0.7rem" }}
                      onClick={() => onOpenChild(c)}
                    >
                      open ▸
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn--sm btn--subtle"
                    style={{ padding: "0.1rem 0.35rem", fontSize: "0.7rem" }}
                    onClick={() => onRemove(c.t)}
                    title="Unpin from comparison"
                  >
                    ✕
                  </button>
                </div>
              </div>
              <TurnBreakdownCard
                labels={c.label}
                board={startBoard}
                diff={diff}
                compact
                title={
                  <span className="mono" style={{ fontSize: "0.75rem", fontWeight: 600 }}>
                    {c.label}
                  </span>
                }
              />
            </div>
          );
        })}
      </div>
    </div>
  );
});

// ── Tier-2 Lattice Variable Group & Section (memoized) ───────────────────────

type T2SortKey = "stage" | "q_spread" | "entropy" | "visits";

interface T2Filters {
  hideSpare: boolean;
  hideNoSpawn: boolean;
  hideRefuted: boolean;
  hideTaken: boolean;
}

interface T2GroupData {
  v: number;
  orderIdx: number;
  cell: string;
  cellIdx: number | null;
  unitBadge: { side: number; ch: string; name: string } | null;
  isCombat: boolean;
  isForced: boolean;
  totalVisits: number;
  totalSinkVisits: number;
  qSpread: number;
  entropy: number;
  sc: ShareScale;
  ks: LatKid[];
}

interface T2VarTableProps {
  group: T2GroupData;
  visibleKids: LatKid[];
  onHoverKid: (label: string | null) => void;
  onDrillKid: (kid: LatKid) => void;
}

const T2VarTable = memo(function T2VarTable({
  group,
  visibleKids,
  onHoverKid,
  onDrillKid,
}: T2VarTableProps) {
  const hiddenCount = group.ks.length - visibleKids.length;
  return (
    <div
      style={{
        border: "1px solid var(--border-dark)",
        borderRadius: "var(--radius-sm)",
        overflow: "hidden",
        marginBottom: 8,
        background: "#161a22",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 6,
          flexWrap: "wrap",
          padding: "0.28rem 0.5rem",
          background: "var(--surface-dark-2)",
          borderBottom: "1px solid var(--border-dark)",
          fontSize: "0.74rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
          <span className="variant-badge" style={{ padding: "0.04rem 0.42rem", fontWeight: 700 }}>
            {group.cell}
          </span>
          {group.unitBadge && (
            <span style={{ display: "inline-flex", alignItems: "center", gap: 4, fontWeight: 600 }}>
              <SideDot side={group.unitBadge.side} size={7} />
              <span>
                {group.unitBadge.ch} ({group.unitBadge.name})
              </span>
            </span>
          )}
          {group.isCombat && (
            <span
              className="badge badge--warn"
              style={{ padding: "0.04rem 0.42rem", fontSize: "0.67rem" }}
              title="combat_split: this friendly unit can reach and strike an enemy this turn (decided before non-combat moves)"
            >
              ⚔ combat
            </span>
          )}
          {hiddenCount > 0 && (
            <span style={{ color: "var(--text-dark-muted)", fontSize: "0.68rem" }}>
              (+{hiddenCount} filtered)
            </span>
          )}
        </div>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            color: "var(--text-dark-muted)",
            fontSize: "0.7rem",
            fontVariantNumeric: "tabular-nums",
          }}
        >
          <span title="Total Tier-2 visits across choices in this variable">
            n={fmtVisits(group.totalVisits)}
          </span>
          <span title="Value spread (max − min Q/v across live choices)">
            ΔQ={group.qSpread.toFixed(3)}
          </span>
          <span title="Policy prior Shannon entropy (bits)">
            H={group.entropy.toFixed(2)}b
          </span>
        </div>
      </div>

      <div style={{ overflowX: "auto" }}>
      <table className="data-table data-table--compact">
        <thead>
          <tr>
            <th>Commitment</th>
            <th style={NUM_TH} title="Visit share in this variable (blue) over prior (gold) + numeric prior P">
              P / share
            </th>
            <th style={NUM_TH} title="Tier-2 visits through this commitment">
              n
            </th>
            <th style={NUM_TH} title="Tier-2 search value backed up through this commitment">
              Q
            </th>
            <th style={NUM_TH} title="Net's own value estimate of the partial turn with this commitment added (kid.v)">
              v
            </th>
            <th style={NUM_TH} title="Tier-1 complete-turn visits passing through this commitment (turn_marginals)">
              sn
            </th>
            <th style={NUM_TH} title="Visit-weighted mean value of Tier-1 complete turns through this commitment">
              sq
            </th>
          </tr>
        </thead>
        <tbody>
          {visibleKids.map((k) => {
            const taken = Boolean(k.taken);
            const refuted = isRefutedKid(k);
            // `taken` kids ARE clickable to drill in when `child != null`; only genuinely `refuted` kids are unclickable!
            const canDrill = k.child != null && !refuted;
            return (
              <tr
                key={k.k}
                onMouseEnter={() => onHoverKid(k.label)}
                onMouseLeave={() => onHoverKid(null)}
                onClick={() => {
                  if (canDrill) onDrillKid(k);
                }}
                style={{
                  opacity: refuted ? 0.52 : 1,
                  cursor: canDrill ? "pointer" : refuted ? "not-allowed" : "default",
                  background: taken ? "rgba(99, 102, 241, 0.06)" : undefined,
                }}
                title={
                  canDrill
                    ? taken
                      ? "Taken into Tier 1 — click to inspect subtree"
                      : "Click to drill into this commitment"
                    : refuted
                      ? "Refuted: cannot complete to any legal turn"
                      : "Child node was never expanded"
                }
              >
                <td style={{ whiteSpace: "normal", minWidth: 92 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap" }}>
                    <span className="mono" style={{ width: 10, display: "inline-block", color: canDrill ? "#93c5fd" : "transparent" }}>
                      ▸
                    </span>
                    <span
                      className="mono"
                      style={{
                        fontSize: "0.73rem",
                        textDecoration: refuted ? "line-through" : undefined,
                        color: refuted ? "#fca5a5" : "var(--text-dark)",
                      }}
                    >
                      {k.label}
                    </span>
                    {taken && (
                      <span
                        className="badge"
                        style={TAKEN_BADGE_STYLE}
                        title="Exhausted in Tier 2 because all complete turns below were taken into Tier 1 (still inspectable!)"
                      >
                        taken
                      </span>
                    )}
                    {refuted && (
                      <span
                        className="badge badge--danger"
                        style={REFUTED_PILL_STYLE}
                        title="Genuinely refuted (dead): no legal completion exists"
                      >
                        refuted
                      </span>
                    )}
                  </div>
                </td>
                <td style={NUM_TD}>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <Bar
                      dark
                      share={group.sc.v(k.n)}
                      ghost={group.sc.p(k.prior)}
                      color={taken ? "#818cf8" : "#60a5fa"}
                      width={30}
                    />
                    <span style={{ fontSize: "0.72rem", minWidth: 34 }}>{pct(k.prior)}</span>
                  </span>
                </td>
                <td style={NUM_TD}>{fmtVisits(k.n)}</td>
                <td style={NUM_TD}>
                  <Val dark v={k.q} />
                </td>
                <td style={NUM_TD}>
                  <Val dark v={k.v} />
                </td>
                <td style={{ ...NUM_TD, color: k.sn > 0 ? "var(--text-dark)" : "var(--text-dark-muted)" }}>
                  {fmtVisits(k.sn)}
                </td>
                <td style={NUM_TD}>
                  <Val dark v={k.sq} />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      </div>
    </div>
  );
});

interface T2SectionProps {
  t1Lattice: T1LatticeStats | null;
  t1Decoded: DecodedBoard | null;
  lat: LatNode | null;
  latPath: { node: number; label: string }[];
  skippingForced: boolean;
  onPickLatCrumb: (idx: number) => void;
  onDrillKid: (kid: LatKid) => void;
  onHoverKid: (label: string | null) => void;
  onSkipForced: () => void;
}

const T2Section = memo(function T2Section({
  t1Lattice,
  t1Decoded,
  lat,
  latPath,
  skippingForced,
  onPickLatCrumb,
  onDrillKid,
  onHoverKid,
  onSkipForced,
}: T2SectionProps) {
  const [sortBy, setSortBy] = useState<T2SortKey>("visits");
  const [filters, setFilters] = useState<T2Filters>({
    hideSpare: false,
    hideNoSpawn: false,
    hideRefuted: false,
    hideTaken: false,
  });

  // Precompute all variable groups & `shareScale` ONCE per `lat` / `t1Decoded` change (eliminates O(K^2)).
  const groups = useMemo<T2GroupData[]>(() => {
    if (!lat || !lat.kids.length) return [];
    const byVar = new Map<number, { orderIdx: number; ks: LatKid[] }>();
    for (const k of lat.kids) {
      let entry = byVar.get(k.var);
      if (!entry) {
        entry = { orderIdx: byVar.size, ks: [] };
        byVar.set(k.var, entry);
      }
      entry.ks.push(k);
    }

    const out: T2GroupData[] = [];
    for (const [v, { orderIdx, ks }] of byVar.entries()) {
      const sortedKs = ks.slice().sort((a, b) => {
        const ar = isRefutedKid(a) ? 1 : 0;
        const br = isRefutedKid(b) ? 1 : 0;
        if (ar !== br) return ar - br;
        return b.n - a.n || b.sn - a.sn || (b.prior ?? 0) - (a.prior ?? 0);
      });

      const sc = shareScale(
        sortedKs.map((x) => x.n),
        sortedKs.map((x) => x.prior),
      );
      const totalVisits = sortedKs.reduce((s, x) => s + x.n, 0);
      const totalSinkVisits = sortedKs.reduce((s, x) => s + x.sn, 0);

      // `taken` kids ARE real choices when classifying forced vs open variables and computing spread/entropy!
      const liveChoices = sortedKs.filter((x) => !isRefutedKid(x));
      const isForced = liveChoices.length <= 1;

      const vals: number[] = [];
      for (const x of liveChoices) {
        const valCandidate = x.q ?? x.sq ?? x.v;
        if (valCandidate != null && Number.isFinite(valCandidate)) vals.push(valCandidate);
      }
      const qSpread = vals.length >= 2 ? Math.max(...vals) - Math.min(...vals) : 0;

      let entropy = 0;
      if (liveChoices.length >= 2) {
        let sumP = 0;
        for (const x of liveChoices) sumP += Math.max(0, x.prior ?? 0);
        if (sumP > 1e-12) {
          for (const x of liveChoices) {
            const p = Math.max(0, x.prior ?? 0) / sumP;
            if (p > 1e-12) entropy -= p * Math.log2(p);
          }
        }
      }

      const cell = sortedKs[0]?.cell ?? sortedKs[0]?.spell ?? (lat.stage === "card_settlement" ? "cards" : "global");
      const cellIdx = t1Decoded
        ? (t1Decoded.spec.parseCell(cell) ?? varCellOf(sortedKs[0]?.label ?? "", t1Decoded.n)?.idx ?? null)
        : null;

      let unitBadge: T2GroupData["unitBadge"] = null;
      let isCombat = false;
      if (t1Decoded && cellIdx !== null && cellIdx >= 0 && cellIdx < t1Decoded.spec.cells) {
        const cByte = t1Decoded.cells[cellIdx];
        if (cByte !== 0) {
          const uSide = pieceSide(cByte);
          const uDef = unitDefFor(t1Decoded, uSide, pieceUnit(cByte));
          unitBadge = { side: uSide, ch: uDef.ch, name: uDef.name };
          const isFriendlyMoveVar =
            uSide === t1Decoded.side &&
            sortedKs.some(
              (k) =>
                k.label.startsWith("move ") ||
                k.label.startsWith("hold ") ||
                k.label.startsWith("cycle"),
            );
          if (isFriendlyMoveVar) {
            isCombat = unitCouldAttack(t1Decoded, cellIdx);
          }
        }
      }

      out.push({
        v,
        orderIdx,
        cell,
        cellIdx,
        unitBadge,
        isCombat,
        isForced,
        totalVisits,
        totalSinkVisits,
        qSpread,
        entropy,
        sc,
        ks: sortedKs,
      });
    }
    return out;
  }, [lat, t1Decoded]);

  const sortedOpenGroups = useMemo(() => {
    const open = groups.filter((g) => !g.isForced);
    open.sort((a, b) => {
      switch (sortBy) {
        case "stage":
          return a.orderIdx - b.orderIdx || (a.cellIdx ?? 999) - (b.cellIdx ?? 999);
        case "q_spread":
          return b.qSpread - a.qSpread || b.totalVisits - a.totalVisits;
        case "entropy":
          return b.entropy - a.entropy || b.totalVisits - a.totalVisits;
        case "visits":
          return b.totalVisits - a.totalVisits || b.totalSinkVisits - a.totalSinkVisits || a.orderIdx - b.orderIdx;
      }
    });
    return open;
  }, [groups, sortBy]);

  const forcedGroups = useMemo(() => groups.filter((g) => g.isForced), [groups]);

  const filterKid = useCallback(
    (k: LatKid): boolean => {
      if (filters.hideSpare && k.label.startsWith("spare ")) return false;
      if (filters.hideNoSpawn && k.label.startsWith("no spawn")) return false;
      if (filters.hideRefuted && isRefutedKid(k)) return false;
      if (filters.hideTaken && k.taken) return false;
      return true;
    },
    [filters],
  );

  const visibleOpenGroups = useMemo(
    () =>
      sortedOpenGroups
        .map((g) => ({ group: g, visibleKids: g.ks.filter(filterKid) }))
        .filter((x) => x.visibleKids.length > 0),
    [sortedOpenGroups, filterKid],
  );

  const canSkipForced = Boolean(
    lat?.expanded &&
      sortedOpenGroups.length === 0 &&
      forcedGroups.some((g) => g.ks.some((k) => !isRefutedKid(k) && k.child != null)),
  );

  const toggleFilter = (key: keyof T2Filters) =>
    setFilters((f) => ({ ...f, [key]: !f[key] }));

  return (
    <div
      className="panel-dark"
      style={{ minWidth: 0, display: "flex", flexDirection: "column", gap: "0.4rem", padding: "0.65rem 0.72rem" }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.4rem", flexWrap: "wrap" }}>
        <strong style={{ fontSize: "0.92rem" }}>Tier 2 — Turn Lattice</strong>
        {t1Lattice && (
          <div style={{ display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap" }}>
            <span className="badge badge--muted" title="Total Tier-2 lattice nodes">{t1Lattice.nodes.toLocaleString()} nodes</span>
            <span className="badge badge--muted" title="Neural net expansions in this lattice">{t1Lattice.expansions.toLocaleString()} exp</span>
            <span className="badge badge--muted" title="Tier-2 search descents">{t1Lattice.descents.toLocaleString()} desc</span>
            <span className="badge badge--ok" title="Complete legal turns (sinks) discovered">{t1Lattice.sinks} sinks</span>
            {t1Lattice.taken != null && t1Lattice.taken > 0 && (
              <span className="badge" style={TAKEN_BADGE_STYLE} title="Sinks / subtrees taken into Tier 1">
                taken {t1Lattice.taken}
              </span>
            )}
            {t1Lattice.dead != null && t1Lattice.dead > 0 && (
              <span className="badge badge--danger" style={REFUTED_PILL_STYLE} title="Genuinely refuted dead nodes">
                refuted {t1Lattice.dead}
              </span>
            )}
          </div>
        )}
      </div>

      {!t1Lattice && (
        <div className="empty-state" style={{ padding: "1.4rem 1rem" }}>
          This Tier-1 node was never searched at Tier 2.
        </div>
      )}

      {t1Lattice && (
        <>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
            <Crumbs items={latPath.map((p) => p.label)} onPick={onPickLatCrumb} />
            {latPath.length > 1 && (
              <button
                type="button"
                className="btn btn--sm btn--subtle"
                style={{ padding: "0.08rem 0.4rem", fontSize: "0.72rem" }}
                onClick={() => onPickLatCrumb(0)}
              >
                ↺ Root
              </button>
            )}
          </div>

          {/* Current Lattice Node Header Card */}
          {lat && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.4rem 0.65rem",
                flexWrap: "wrap",
                padding: "0.4rem 0.6rem",
                background: "var(--surface-dark-2)",
                border: "1px solid var(--border-dark)",
                borderRadius: "var(--radius-sm)",
                fontSize: "0.77rem",
                fontVariantNumeric: "tabular-nums",
              }}
            >
              <span className="variant-badge" style={{ padding: "0.05rem 0.4rem" }}>
                node #{lat.node}
              </span>
              <span
                className="badge"
                style={{
                  textTransform: "uppercase",
                  fontSize: "0.66rem",
                  background: LATTICE_STAGE_META[lat.stage]?.bg ?? "rgba(99,102,241,0.2)",
                  color: LATTICE_STAGE_META[lat.stage]?.color ?? "#a5b4fc",
                  border: `1px solid ${LATTICE_STAGE_META[lat.stage]?.color ?? "#818cf8"}55`,
                }}
                title={LATTICE_STAGE_META[lat.stage]?.desc ?? lat.stage}
              >
                {LATTICE_STAGE_META[lat.stage]?.label ?? lat.stage}
              </span>
              {lat.spell_phase && (
                <span
                  className="badge"
                  style={{
                    fontSize: "0.65rem",
                    background: "rgba(217,70,239,0.18)",
                    color: "#f0abfc",
                    border: "1px solid rgba(217,70,239,0.45)",
                    fontFamily: "var(--font-mono)",
                  }}
                  title={`CardSettlement sub-phase: ${lat.spell_phase}`}
                >
                  {SPELL_PHASE_LABEL[lat.spell_phase] ?? lat.spell_phase}
                </span>
              )}
              {lat.taken && (
                <span
                  className="badge"
                  style={TAKEN_BADGE_STYLE}
                  title="All complete turns under this node have been taken into Tier 1 (preserved for inspection)"
                >
                  taken
                </span>
              )}

              {lat.kind === "sink" ? (
                <>
                  <span className="badge badge--ok">complete turn (sink)</span>
                  <span title="Static net value of this completed turn">
                    value <Val dark v={lat.value} />
                  </span>
                  {lat.own_v != null && (
                    <span title="Node own_v estimate">
                      own_v <Val dark v={lat.own_v} />
                    </span>
                  )}
                  {lat.energy != null && (
                    <span className="badge badge--muted" title="Energy head score for this sink">
                      energy {lat.energy.toFixed(3)}
                    </span>
                  )}
                  {lat.ret_n != null && (
                    <span className="badge badge--muted" title="Tier-2 returns reaching this sink">
                      ret_n {lat.ret_n}
                    </span>
                  )}
                  {lat.sn != null && lat.sn > 0 && (
                    <span title="Tier-1 visits & value through this sink">
                      T1: {fmtVisits(lat.sn)} (<Val dark v={lat.sq} />)
                    </span>
                  )}
                </>
              ) : lat.kind === "dead" ? (
                <span className="badge badge--danger">
                  refuted / dead — cannot complete to any legal turn
                </span>
              ) : !lat.expanded ? (
                <>
                  <span className="badge badge--muted">unexpanded (never visited)</span>
                  <span style={{ color: "var(--text-dark-muted)" }}>{lat.decided} decided</span>
                  {lat.sn != null && lat.sn > 0 && (
                    <span>
                      T1 turns: {fmtVisits(lat.sn)} (<Val dark v={lat.sq} />)
                    </span>
                  )}
                </>
              ) : (
                <>
                  <span style={{ color: "var(--text-dark-muted)" }}>{lat.decided} decided</span>
                  <span title="Tier-2 visits at this lattice node">
                    visits <strong>{fmtVisits(lat.n)}</strong>
                  </span>
                  <span title="Tier-2 backed-up Q value">
                    Q <Val dark v={lat.q} />
                  </span>
                  {lat.own_v != null && (
                    <span title="Net's own partial-turn value at this node">
                      own_v <Val dark v={lat.own_v} />
                    </span>
                  )}
                  <span title="Tier-1 complete-turn visits & visit-weighted mean below this node">
                    T1 turns <strong>{fmtVisits(lat.sn)}</strong> (<Val dark v={lat.sq} />)
                  </span>
                </>
              )}
            </div>
          )}

          {/* Tier-2 Sort & Filter Controls */}
          {lat?.expanded && lat.kids.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
                <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap", fontSize: "0.73rem" }}>
                  <span style={{ color: "var(--text-dark-muted)" }}>Sort vars:</span>
                  <div className="pill-toggle" style={{ padding: 2 }}>
                    {(
                      [
                        ["stage", "stage/cell"],
                        ["q_spread", "Q spread"],
                        ["entropy", "entropy"],
                        ["visits", "visits"],
                      ] as [T2SortKey, string][]
                    ).map(([k, label]) => (
                      <button
                        key={k}
                        type="button"
                        aria-pressed={sortBy === k}
                        className={sortBy === k ? "btn--active" : undefined}
                        style={{ padding: "0.1rem 0.45rem", fontSize: "0.69rem" }}
                        onClick={() => setSortBy(k)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
                <button
                  type="button"
                  className={canSkipForced ? "btn btn--sm btn--active" : "btn btn--sm"}
                  style={{ padding: "0.14rem 0.48rem", fontSize: "0.71rem" }}
                  disabled={!canSkipForced || skippingForced}
                  onClick={onSkipForced}
                  title="Follow single-choice variables down to the next multi-choice decision (shortcut: f)"
                >
                  {skippingForced ? "Skipping…" : "Skip forced ▸ (f)"}
                </button>
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap", fontSize: "0.72rem" }}>
                <span style={{ color: "var(--text-dark-muted)", marginRight: 2 }}>Hide:</span>
                {(
                  [
                    ["hideSpare", "spare"],
                    ["hideNoSpawn", "no-spawn"],
                    ["hideRefuted", "refuted"],
                    ["hideTaken", "taken"],
                  ] as [keyof T2Filters, string][]
                ).map(([fk, label]) => (
                  <button
                    key={fk}
                    type="button"
                    aria-pressed={filters[fk]}
                    className={filters[fk] ? "btn btn--sm btn--active" : "btn btn--sm"}
                    style={{ padding: "0.08rem 0.42rem", fontSize: "0.69rem", borderRadius: 999 }}
                    onClick={() => toggleFilter(fk)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Forced single-choice variables strip */}
          {lat?.expanded && forcedGroups.length > 0 && (
            <div
              style={{
                fontSize: "0.75rem",
                color: "var(--text-dark-muted)",
                padding: "0.35rem 0.55rem",
                background: "#141820",
                border: "1px solid var(--border-dark)",
                borderRadius: "var(--radius-sm)",
                lineHeight: 1.5,
              }}
            >
              <strong style={{ color: "var(--text-dark)" }}>Forced ({forcedGroups.length}):</strong>{" "}
              {forcedGroups
                .filter((g) => {
                  const k = g.ks.find((x) => !isRefutedKid(x)) ?? g.ks[0];
                  return k ? filterKid(k) : false;
                })
                .map((g, i) => {
                  const k = g.ks.find((x) => !isRefutedKid(x)) ?? g.ks[0];
                  const canGo = k && k.child != null && !isRefutedKid(k);
                  return (
                    <span
                      key={g.v}
                      onMouseEnter={() => k && onHoverKid(k.label)}
                      onMouseLeave={() => onHoverKid(null)}
                    >
                      {i > 0 && ", "}
                      {g.isCombat && (
                        <span title="combat_split unit" style={{ color: "#fbbf24", marginRight: 2 }}>
                          ⚔
                        </span>
                      )}
                      {canGo ? (
                        <button
                          type="button"
                          style={CRUMB_BTN}
                          className="mono"
                          onClick={() => onDrillKid(k)}
                        >
                          {k.label}
                        </button>
                      ) : (
                        <span className="mono">{k?.label}</span>
                      )}
                      {k?.taken && (
                        <span className="badge" style={{ ...TAKEN_BADGE_STYLE, marginLeft: 3 }}>
                          taken
                        </span>
                      )}
                    </span>
                  );
                })}
            </div>
          )}

          {/* Scrollable Variable Group Tables */}
          {lat?.expanded && (
            <div style={{ maxHeight: "clamp(210px, calc(100vh - 375px), 520px)", overflowY: "auto", paddingRight: 2 }}>
              {sortedOpenGroups.length > 0 && visibleOpenGroups.length === 0 ? (
                <div className="empty-state" style={{ padding: "1.2rem 0.8rem" }}>
                  All {sortedOpenGroups.length} variable group(s) are hidden by active filters.
                </div>
              ) : (
                visibleOpenGroups.map(({ group, visibleKids }) => (
                  <T2VarTable
                    key={group.v}
                    group={group}
                    visibleKids={visibleKids}
                    onHoverKid={onHoverKid}
                    onDrillKid={onDrillKid}
                  />
                ))
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
});

// ── Responsive Grid Scoped CSS ───────────────────────────────────────────────

const LATTICE_GRID_CSS = `
.lattice-panel {
  margin-top: 0;
  padding: 0.65rem 0.78rem;
  container-type: inline-size;
  container-name: lattice;
  min-width: 0;
}
@media (min-width: 1320px) {
  .minions-col-right > .lattice-panel {
    max-height: calc(100vh - 114px);
    overflow-y: auto;
  }
}
@media (min-width: 1320px) and (max-width: 1399px) {
  .minions-col-right > .lattice-panel {
    max-height: calc(100vh - 140px);
  }
}
.lat-inspector-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.42fr) minmax(205px, clamp(205px, 22cqi, 300px)) minmax(0, 0.96fr);
  gap: 0.6rem;
  align-items: start;
}
.lat-inspector-grid .data-table--compact th,
.lat-inspector-grid .data-table--compact td {
  padding: 0.22rem 0.28rem;
  font-size: 0.75rem;
}
.lat-inspector-grid .data-table--compact th {
  font-size: 0.7rem;
}
.lat-t1-card {
  container-type: inline-size;
  container-name: lat-t1;
}
@container lat-t1 (max-width: 590px) {
  .lat-t1-card:not(.lat-t1-all-cols) .lat-col-extra {
    display: none;
  }
}
@container lat-t1 (min-width: 591px) {
  .lat-t1-cols-toggle {
    display: none;
  }
}
@container lattice (max-width: 919px) {
  .lat-inspector-grid {
    grid-template-columns: minmax(0, 1.25fr) minmax(215px, clamp(215px, 35cqi, 300px));
  }
  .lat-inspector-grid > .lat-col-t2 {
    grid-column: 1 / -1;
  }
}
@container lattice (max-width: 599px) {
  .lat-inspector-grid {
    grid-template-columns: minmax(0, 1fr);
  }
  .lat-inspector-grid > .lat-col-t2 {
    grid-column: auto;
  }
}
`;

// ── Main LatticePanel Component ──────────────────────────────────────────────

export interface LatticePanelProps {
  /** Current position on the board (`state` is canonical in `Board.tsx`; `board` is accepted as an alias). */
  state?: GameState | null;
  board?: GameState | null;
  /** Stateless Generaling `MatchState` token (`m1:...`) when playing in Generaling mode. */
  matchState?: string | null;
  /** Canonical Generaling `MatchJson` for the current position. */
  matchJson?: MatchJson | null;
  /** Optional latest Stage-1 steps pushed directly from a Generaling AI turn (`/gen_plan`). */
  externalStage1Steps?: Stage1StepSummary[] | null;
  /** Optional search id pushed from `/gen_plan` so `LatticePanel` refreshes immediately. */
  externalSearchId?: number | null;
  /** Analysis mode: search `state` automatically whenever it changes, instead of following the net's moves. */
  auto?: boolean;
  /** Optional deep-linked search ID from `?search=<id>` (falls back to `initialStateHex` if evicted). */
  initialSearchId?: number | null;
  /** Optional deep-linked state hex from `?state=<hex>`. */
  initialStateHex?: string | null;
  /** Sync physical-token stats overlay with the live board (user can still toggle locally in TurnBoard). */
  showStats?: boolean;
  /** Sync 180° board orientation with the live board. */
  flipped?: boolean;
  /** Optional commit callback preserved for caller compatibility. */
  onCommit?: (turn: Uint8Array, label: string) => void;
}

type HoverPreview =
  | { kind: "t1Child"; child: T1Child }
  | { kind: "t1Crumb"; step: T1PathStep }
  | { kind: "t2Kid"; label: string };

type LatStep = { node: number; label: string };
const EMPTY_LAT_STEPS: LatStep[] = [];

/** Memoized: the host board re-renders five times a second while a clock runs, and the panel need not follow. */
export const LatticePanel = memo(function LatticePanel(props: LatticePanelProps) {
  return (
    <ErrorBoundary title="Something went wrong inside the Lattice Inspector.">
      <LatticePanelInner {...props} />
    </ErrorBoundary>
  );
});

function LatticePanelInner({
  state: stateProp,
  board: boardAlias,
  matchState = null,
  matchJson = null,
  externalStage1Steps = null,
  externalSearchId = null,
  auto = false,
  initialSearchId = null,
  initialStateHex = null,
  showStats = false,
  flipped = false,
}: LatticePanelProps) {
  const activeState = stateProp ?? boardAlias ?? null;

  const hasDeepLink = Boolean(initialSearchId || initialStateHex);
  const [follow, setFollow] = useState(!auto && !hasDeepLink);
  const [coords, setCoords] = useState(false);
  const [n1, setN1] = useState(400);
  const [mode, setMode] = useState<"visits" | "time">("visits");
  const [secs, setSecs] = useState(10);
  const [inflight, setInflight] = useState(32);
  const [cfgLoaded, setCfgLoaded] = useState(false);
  const [params, setParams] = useState<Params | null>(null);
  const [defaults, setDefaults] = useState<Params | null>(null);
  const [showParams, setShowParams] = useState(false);
  const [netCaps, setNetCaps] = useState<NetCapabilities | null>(null);
  const [cfgSpellsWave, setCfgSpellsWave] = useState<number>(0);
  const [cfgSpellsDetK, setCfgSpellsDetK] = useState<number>(1);

  /** Runtime board size reported by `/latapi` (`7` or `10`). */
  const [serverBoardN, setServerBoardN] = useState<BoardSize | null>(null);
  const handleServerBoardN = useCallback((bn: BoardSize) => {
    setServerBoardN((prev) => (prev === bn ? prev : bn));
  }, []);

  const liveDecoded = useMemo(() => tryDecodeBoard(activeState?.payload), [activeState]);
  const liveHex = useMemo(
    () => (activeState ? bytesToHex(activeState.payload) : null),
    [activeState],
  );
  const liveBoardN: BoardSize | null = liveDecoded?.n ?? null;

  // Read initial `/config` once (with AbortController).
  const skipNextConfigPushRef = useRef(false);
  useEffect(() => {
    const ac = new AbortController();
    api<ConfigResp>("/config", ac.signal)
      .then((c) => {
        if (ac.signal.aborted) return;
        const bn = validBoardN(c.board_n);
        if (bn) handleServerBoardN(bn);
        skipNextConfigPushRef.current = true;
        setN1(c.n1);
        setInflight(c.inflight);
        if (c.secs > 0) {
          setSecs(c.secs);
          setMode("time");
        }
        setParams(c.params ?? null);
        setDefaults(c.defaults ?? null);
        setNetCaps(c.net ?? null);
        if (typeof c.spells_wave === "number") setCfgSpellsWave(c.spells_wave);
        if (typeof c.spells_det_k === "number") setCfgSpellsDetK(c.spells_det_k);
        setCfgLoaded(true);
      })
      .catch(() => {});
    return () => ac.abort();
  }, [handleServerBoardN]);

  // Push debounced budget / parameter edits back to `/config` only when edited by the user.
  useEffect(() => {
    if (!cfgLoaded) return;
    if (skipNextConfigPushRef.current) {
      skipNextConfigPushRef.current = false;
      return;
    }
    const ac = new AbortController();
    const h = setTimeout(() => {
      void api<ConfigResp>(
        `/config?n1=${n1}&secs=${mode === "time" ? secs : 0}&inflight=${inflight}${paramQuery(params)}`,
        ac.signal,
      )
        .then((c) => {
          const bn = validBoardN(c.board_n);
          if (bn) handleServerBoardN(bn);
        })
        .catch(() => {});
    }, 300);
    return () => {
      clearTimeout(h);
      ac.abort();
    };
  }, [cfgLoaded, n1, secs, mode, inflight, params, handleServerBoardN]);

  const resetParams = useCallback(() => {
    if (!defaults) return;
    skipNextConfigPushRef.current = true;
    setParams(defaults);
    void api<ConfigResp>("/config?reset=1").catch(() => {});
  }, [defaults]);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [localStage1Steps, setLocalStage1Steps] = useState<Stage1StepSummary[] | null>(null);
  const [localStage1Meta, setLocalStage1Meta] = useState<{ genV: number | null; ms: number; stage1Only: boolean } | null>(null);
  const [t1Path, setT1Path] = useState<T1PathStep[]>([]);
  /** Immediate slider value (`null` = all visits). */
  const [sliderK, setSliderK] = useState<number | null>(null);
  const [t1, setT1] = useState<T1Node | null>(null);
  const [curves, setCurves] = useState<T1Curves | null>(null);
  const [latPathState, setLatPathState] = useState<{ key: string; steps: LatStep[] }>({
    key: "",
    steps: EMPTY_LAT_STEPS,
  });
  const [latState, setLatState] = useState<{ key: string; node: LatNode } | null>(null);
  const latOf = useRef<string | null>(null);
  const [skippingForced, setSkippingForced] = useState(false);

  // Interactive selection / comparison / hover state.
  const [hoverPreview, setHoverPreview] = useState<HoverPreview | null>(null);
  const [pinnedChildT, setPinnedChildT] = useState<number | null>(null);
  const [comparedTs, setComparedTs] = useState<number[]>([]);

  /** Generation counter + AbortController guarding `skipForced()` against mid-loop switches. */
  const latGenRef = useRef(0);
  const skipAbortRef = useRef<AbortController | null>(null);
  const cancelSkipForced = useCallback(() => {
    latGenRef.current += 1;
    skipAbortRef.current?.abort();
    skipAbortRef.current = null;
    setSkippingForced(false);
  }, []);

  /** Track last seen seat search `{ id, board, turn }` to detect engine restarts cleanly. */
  const seenRef = useRef<{ id: number; board: string | null; turn: number | null }>({
    id: 0,
    board: null,
    turn: null,
  });
  const openAbortRef = useRef<AbortController | null>(null);

  const applySummary = useCallback(
    (s: Summary, rootLabel: string) => {
      cancelSkipForced();
      const bn = validBoardN(s.board_n);
      if (bn) handleServerBoardN(bn);
      seenRef.current = { id: s.id, board: s.board, turn: s.turn };
      latOf.current = null;
      setSummary(s);
      setLocalStage1Steps(s.stage1_steps ?? null);
      setLocalStage1Meta(null);
      setT1Path(s.root == null ? [] : [{ t: 0, label: rootLabel }]);
      setLatPathState({ key: "", steps: EMPTY_LAT_STEPS });
      setLatState(null);
      setSliderK(null);
      setHoverPreview(null);
      setPinnedChildT(null);
      setComparedTs([]);
    },
    [cancelSkipForced, handleServerBoardN],
  );

  const openSearch = useCallback(
    async (id: number, signal?: AbortSignal) => {
      setError(null);
      try {
        const s = await api<Summary>(`/search?id=${id}`, signal);
        if (signal?.aborted) return;
        applySummary(s, `turn ${s.turn}`);
      } catch (e) {
        if (!isAbortError(e)) setError(e instanceof Error ? e.message : String(e));
      }
    },
    [applySummary],
  );

  // One-shot deep-link hydration (`?search=<id>&state=<hex>` from Minions UI).
  // Falls back cleanly to `/analyze?state=<hex>` if the search ID was evicted or belongs to a different board.
  const deepLinkLoadedRef = useRef(false);
  useEffect(() => {
    if (deepLinkLoadedRef.current || (!initialSearchId && !initialStateHex)) return;
    deepLinkLoadedRef.current = true;
    let completed = false;
    const ac = new AbortController();
    openAbortRef.current?.abort();
    openAbortRef.current = ac;
    setBusy(true);
    setError(null);
    (async () => {
      try {
        if (initialSearchId) {
          try {
            const s = await api<Summary>(`/search?id=${initialSearchId}`, ac.signal);
            if (ac.signal.aborted) return;
            if (initialStateHex && s.board && !sameBoardIgnoringPly(s.board, initialStateHex)) {
              throw new Error("cached search id belongs to a different position");
            }
            completed = true;
            applySummary(s, `search #${s.id}, turn ${s.turn}`);
            return;
          } catch (e) {
            if (isAbortError(e) || !initialStateHex) throw e;
          }
        }
        if (initialStateHex) {
          const s = await api<Summary>(
            `/analyze?state=${encodeURIComponent(initialStateHex)}`,
            ac.signal,
          );
          if (ac.signal.aborted) return;
          completed = true;
          applySummary(s, `linked turn ${s.turn}`);
        }
      } catch (e) {
        if (!isAbortError(e)) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (openAbortRef.current === ac) {
          openAbortRef.current = null;
          setBusy(false);
        }
      }
    })();
    return () => {
      ac.abort();
      if (!completed) deepLinkLoadedRef.current = false;
    };
  }, [initialSearchId, initialStateHex, applySummary]);

  // Follow the net seat with clean sequential setTimeout + exponential backoff + engine restart detection.
  const liveHexRef = useRef<string | null>(liveHex);
  liveHexRef.current = liveHex;

  useEffect(() => {
    if (!follow) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let pollAbort: AbortController | null = null;
    let failCount = 0;
    let verifiedAtHex: string | null = null;

    const clearTimer = () => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
    };

    const schedule = (ms: number) => {
      clearTimer();
      if (!stopped && (typeof document === "undefined" || !document.hidden)) {
        timer = setTimeout(() => void tick(), ms);
      }
    };

    const tick = async () => {
      if (stopped || (typeof document !== "undefined" && document.hidden)) return;
      const ac = new AbortController();
      pollAbort = ac;
      try {
        const last = await api<LastResp>("/last", ac.signal);
        if (stopped || ac.signal.aborted) return;
        failCount = 0;
        const bn = validBoardN(last.board_n);
        if (bn) handleServerBoardN(bn);

        const prevSeen = seenRef.current;
        if (last.id === 0) {
          // Engine restarted and has not run a search yet: reset `seen` so search #1 will open!
          if (prevSeen.id !== 0) {
            seenRef.current = { id: 0, board: null, turn: null };
          }
        } else if (last.id !== prevSeen.id) {
          // Covers both normal progression (`last.id > prevSeen.id`) and restart (`last.id < prevSeen.id`).
          verifiedAtHex = liveHexRef.current;
          await openSearch(last.id, ac.signal);
        } else if (liveHexRef.current !== verifiedAtHex) {
          // Guard same-id engine restart (e.g. `id === 1` before and after a restart): verify `board` & `turn`.
          verifiedAtHex = liveHexRef.current;
          const s = await api<Summary>(`/search?id=${last.id}`, ac.signal);
          if (!stopped && !ac.signal.aborted) {
            if (s.board !== prevSeen.board || s.turn !== prevSeen.turn) {
              applySummary(s, `turn ${s.turn}`);
            }
          }
        }
        schedule(1500);
      } catch (e) {
        if (stopped || isAbortError(e)) return;
        failCount += 1;
        const backoff = Math.min(15000, 2000 * Math.pow(2, Math.min(failCount - 1, 3)));
        schedule(backoff);
      } finally {
        if (pollAbort === ac) pollAbort = null;
      }
    };

    const onVisibility = () => {
      if (stopped) return;
      if (document.hidden) {
        clearTimer();
        pollAbort?.abort();
      } else {
        failCount = 0;
        schedule(0);
      }
    };

    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibility);
    }
    schedule(0);

    return () => {
      stopped = true;
      clearTimer();
      pollAbort?.abort();
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibility);
      }
    };
  }, [follow, handleServerBoardN, openSearch, applySummary]);

  /** Following the net's moves (not in analysis), a manual search pauses following until the game moves on. */
  const [analysedAt, setAnalysedAt] = useState<string | null>(null);

  // Saved deep searches (`/deep/list`).
  const [deepRows, setDeepRows] = useState<DeepRow[] | null>(null);
  const [deepI, setDeepI] = useState<number | null>(null);
  useEffect(() => {
    const ac = new AbortController();
    api<{ positions: DeepRow[] }>("/deep/list", ac.signal)
      .then((d) => {
        if (ac.signal.aborted) return;
        setDeepRows(d.positions);
        if (d.positions.length) setDeepI(d.positions[0].i);
      })
      .catch(() => {
        if (!ac.signal.aborted) setDeepRows(null);
      });
    return () => ac.abort();
  }, []);

  const openDeep = useCallback(async () => {
    if (deepI == null) return;
    openAbortRef.current?.abort();
    const ac = new AbortController();
    openAbortRef.current = ac;
    setBusy(true);
    setError(null);
    setFollow(false);
    try {
      const s = await api<Summary>(`/deep?i=${deepI}`, ac.signal);
      if (ac.signal.aborted) return;
      applySummary(s, `deep #${deepI}, turn ${s.turn}`);
    } catch (e) {
      if (!isAbortError(e)) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (openAbortRef.current === ac) {
        openAbortRef.current = null;
        setBusy(false);
      }
    }
  }, [deepI, applySummary]);

  const hasVariantMismatch =
    serverBoardN !== null && liveBoardN !== null && serverBoardN !== liveBoardN;

  // Sync immediately when a Generaling AI turn (`/gen_plan`) reports a new search id / Stage-1 steps.
  useEffect(() => {
    if (!follow || !externalSearchId || externalSearchId <= 0) return;
    if (seenRef.current.id === externalSearchId) {
      if (externalStage1Steps && externalStage1Steps.length > 0) {
        setLocalStage1Steps(externalStage1Steps);
      }
      return;
    }
    const ac = new AbortController();
    void openSearch(externalSearchId, ac.signal).then(() => {
      if (!ac.signal.aborted && externalStage1Steps && externalStage1Steps.length > 0) {
        setLocalStage1Steps((prev) => (prev && prev.length > 0 ? prev : externalStage1Steps));
      }
    });
    return () => ac.abort();
  }, [follow, externalSearchId, externalStage1Steps, openSearch]);

  const analyse = useCallback(async () => {
    if (!activeState || !liveHex) return;
    if (hasVariantMismatch) {
      setError(
        `Board size mismatch: lattice server is ${serverBoardN}×${serverBoardN}, while the live board is ${liveBoardN}×${liveBoardN}.`,
      );
      return;
    }
    openAbortRef.current?.abort();
    const ac = new AbortController();
    openAbortRef.current = ac;
    setBusy(true);
    setError(null);
    setFollow(false);
    const keyNow = matchState ?? liveHex;
    if (!auto) setAnalysedAt(keyNow);
    try {
      if (matchState) {
        const stage1Only = isGeneralingActive(matchJson);
        const res = await postLatApi<GenPlanResponse>(
          "/gen_analyze",
          {
            match_state: matchState,
            n1,
            secs: mode === "time" ? secs : 0,
            inflight,
            stage1_only: stage1Only ? 1 : 0,
            reveal: 0,
          },
          ac.signal,
        );
        if (ac.signal.aborted) return;
        const steps = Array.isArray(res.stage1_steps) ? res.stage1_steps : [];
        if (res.id > 0) {
          const s = await api<Summary>(`/search?id=${res.id}`, ac.signal);
          if (ac.signal.aborted) return;
          applySummary(
            {
              ...s,
              stage1_steps: s.stage1_steps && s.stage1_steps.length > 0 ? s.stage1_steps : steps,
              stage1_gen_v: s.stage1_gen_v ?? res.stage1_gen_v,
            },
            `turn ${s.turn}`,
          );
          setLocalStage1Steps(steps.length > 0 ? steps : (s.stage1_steps ?? null));
          setLocalStage1Meta({ genV: res.stage1_gen_v, ms: res.stage1_ms ?? res.ms, stage1Only });
        } else {
          setSummary(null);
          setT1Path([]);
          setLocalStage1Steps(steps);
          setLocalStage1Meta({ genV: res.stage1_gen_v, ms: res.stage1_ms ?? res.ms, stage1Only });
        }
        return;
      }
      const s = await api<Summary>(
        `/analyze?n1=${n1}&secs=${mode === "time" ? secs : 0}&inflight=${inflight}${paramQuery(params)}&state=${liveHex}`,
        ac.signal,
      );
      if (ac.signal.aborted) return;
      applySummary(s, `turn ${s.turn}`);
    } catch (e) {
      if (!isAbortError(e)) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (openAbortRef.current === ac) {
        openAbortRef.current = null;
        setBusy(false);
      }
    }
  }, [
    activeState,
    liveHex,
    matchState,
    matchJson,
    hasVariantMismatch,
    serverBoardN,
    liveBoardN,
    auto,
    n1,
    mode,
    secs,
    inflight,
    params,
    applySummary,
  ]);

  useEffect(() => {
    return () => {
      openAbortRef.current?.abort();
      skipAbortRef.current?.abort();
    };
  }, []);

  // Resume following once a move is played on the live board after a manual analysis.
  const livePosKey = matchState ?? liveHex;
  useEffect(() => {
    if (auto || follow || !livePosKey || analysedAt == null) return;
    if (livePosKey !== analysedAt) {
      setAnalysedAt(null);
      setFollow(true);
    }
  }, [auto, follow, livePosKey, analysedAt]);

  // Auto-analysis mode: search each new position placed on the board once.
  const [autoDone, setAutoDone] = useState<string | null>(null);
  useEffect(() => {
    if (!auto || !livePosKey || busy || hasVariantMismatch) return;
    if (livePosKey === autoDone) return;
    setAutoDone(livePosKey);
    void analyse();
  }, [auto, livePosKey, busy, hasVariantMismatch, autoDone, analyse]);

  // Current Tier-1 node ID from `t1Path`.
  const t1Id = t1Path.length ? t1Path[t1Path.length - 1].t : null;
  const searchId = summary?.id ?? null;
  const activeT1Key = searchId != null && t1Id != null ? `${searchId}/${t1Id}` : "";
  const activeT1KeyRef = useRef(activeT1Key);
  activeT1KeyRef.current = activeT1Key;
  const latPath =
    activeT1Key !== "" && latPathState.key === activeT1Key ? latPathState.steps : EMPTY_LAT_STEPS;
  const latId = latPath.length ? latPath[latPath.length - 1].node : null;
  const activeLatKey = activeT1Key !== "" && latId != null ? `${activeT1Key}/${latId}` : "";
  const lat = latState && latState.key === activeLatKey ? latState.node : null;

  // Fetch `/t1` with AbortController + light slider debounce (0ms on node/search switch, 35ms on slider drag).
  const prevT1TargetRef = useRef<string>("");

  useEffect(() => {
    if (searchId == null || t1Id == null) {
      latOf.current = null;
      prevT1TargetRef.current = "";
      setT1(null);
      return;
    }
    const targetKey = `${searchId}/${t1Id}`;
    const isNodeSwitch = prevT1TargetRef.current !== targetKey;
    prevT1TargetRef.current = targetKey;

    const ac = new AbortController();
    const delayMs = isNodeSwitch ? 0 : 35;

    const timer = setTimeout(() => {
      api<T1Node>(`/t1?id=${searchId}&t=${t1Id}${sliderK != null ? `&k=${sliderK}` : ""}`, ac.signal)
        .then((n) => {
          if (ac.signal.aborted) return;
          const bn = validBoardN(n.board_n);
          if (bn) handleServerBoardN(bn);
          setT1(n);
          if (latOf.current !== targetKey) {
            latOf.current = targetKey;
            cancelSkipForced();
            setLatPathState({
              key: targetKey,
              steps: n.lattice ? [{ node: 0, label: "no commitments" }] : EMPTY_LAT_STEPS,
            });
          }
        })
        .catch((e) => {
          if (!isAbortError(e)) setError(e instanceof Error ? e.message : String(e));
        });
    }, delayMs);

    return () => {
      clearTimeout(timer);
      ac.abort();
    };
  }, [searchId, t1Id, sliderK, handleServerBoardN, cancelSkipForced]);

  // Fetch `/t1/curves` once per `(searchId, t1Id)` (independent of `sliderK`, gracefully hidden if unavailable).
  useEffect(() => {
    if (searchId == null || t1Id == null) {
      setCurves(null);
      return;
    }
    const ac = new AbortController();
    api<T1Curves>(`/t1/curves?id=${searchId}&t=${t1Id}`, ac.signal)
      .then((c) => {
        if (!ac.signal.aborted) setCurves(c);
      })
      .catch(() => {
        if (!ac.signal.aborted) setCurves(null);
      });
    return () => ac.abort();
  }, [searchId, t1Id]);

  // Fetch `/lat` with AbortController only when `latPath` belongs to `${searchId}/${t1Id}`.
  useEffect(() => {
    if (searchId == null || t1Id == null || latId == null) {
      setLatState(null);
      return;
    }
    const reqKey = `${searchId}/${t1Id}/${latId}`;
    const ac = new AbortController();
    api<LatNode>(`/lat?id=${searchId}&t=${t1Id}&node=${latId}`, ac.signal)
      .then((n) => {
        if (!ac.signal.aborted) setLatState({ key: reqKey, node: n });
      })
      .catch((e) => {
        if (!isAbortError(e)) setError(e instanceof Error ? e.message : String(e));
      });
    return () => ac.abort();
  }, [searchId, t1Id, latId]);

  // Guarded `skipForced` using `latGenRef` + `AbortController`; treats `taken` kids as real choices!
  const latPathRef = useRef(latPath);
  latPathRef.current = latPath;

  const skipForced = useCallback(async () => {
    if (searchId == null || t1Id == null || !latPathRef.current.length) return;
    const ownerKey = `${searchId}/${t1Id}`;
    skipAbortRef.current?.abort();
    const gen = ++latGenRef.current;
    const ac = new AbortController();
    skipAbortRef.current = ac;
    setSkippingForced(true);

    let path = [...latPathRef.current];
    try {
      for (let guard = 0; guard < 64; guard++) {
        const curNodeId = path[path.length - 1].node;
        const n = await api<LatNode>(`/lat?id=${searchId}&t=${t1Id}&node=${curNodeId}`, ac.signal);
        if (latGenRef.current !== gen || ac.signal.aborted) return;
        if (!n.expanded) break;

        // Only genuinely refuted (`dead && !taken`) kids are excluded; `taken` kids count as real choices!
        const byVar = new Map<number, LatKid[]>();
        for (const k of n.kids) {
          if (!isRefutedKid(k)) {
            const list = byVar.get(k.var);
            if (list) list.push(k);
            else byVar.set(k.var, [k]);
          }
        }
        if ([...byVar.values()].some((ks) => ks.length > 1)) break;
        const next = [...byVar.values()]
          .map((ks) => ks[0])
          .find((k) => k != null && k.child != null && !isRefutedKid(k));
        if (!next || next.child == null) break;
        path = [...path, { node: next.child, label: next.label }];
      }
      if (latGenRef.current === gen && !ac.signal.aborted && activeT1KeyRef.current === ownerKey) {
        setLatPathState({ key: ownerKey, steps: path });
      }
    } catch (e) {
      if (!isAbortError(e) && latGenRef.current === gen) {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (skipAbortRef.current === ac) {
        skipAbortRef.current = null;
        setSkippingForced(false);
      }
    }
  }, [searchId, t1Id]);

  // Stable callbacks for memoized subtrees (`T1Section`, `T2Section`, `ComparePanel`, `T1CurvesChart`).
  const t1Ref = useRef(t1);
  t1Ref.current = t1;
  const t1PathRef = useRef(t1Path);
  t1PathRef.current = t1Path;

  const handlePickT1Crumb = useCallback(
    (idx: number) => {
      cancelSkipForced();
      setHoverPreview(null);
      setPinnedChildT(null);
      setComparedTs([]);
      setT1Path((prev) => prev.slice(0, idx + 1));
    },
    [cancelSkipForced],
  );

  const handleHoverT1Crumb = useCallback((idx: number | null) => {
    if (idx == null) {
      setHoverPreview((cur) => (cur?.kind === "t1Crumb" ? null : cur));
      return;
    }
    const step = t1PathRef.current[idx];
    if (step?.from && step.full) {
      setHoverPreview({ kind: "t1Crumb", step });
    } else {
      setHoverPreview((cur) => (cur?.kind === "t1Crumb" ? null : cur));
    }
  }, []);

  const handleHoverT1Child = useCallback((child: T1Child | null) => {
    if (child) {
      setHoverPreview({ kind: "t1Child", child });
    } else {
      setHoverPreview((cur) => (cur?.kind === "t1Child" ? null : cur));
    }
  }, []);

  const handleTogglePinChild = useCallback((t: number) => {
    setPinnedChildT((prev) => (prev === t ? null : t));
  }, []);

  const handleOpenT1Child = useCallback(
    (c: T1Child) => {
      const curT1 = t1Ref.current;
      if (!curT1) return;
      cancelSkipForced();
      setHoverPreview(null);
      setPinnedChildT(null);
      setComparedTs([]);
      setT1Path((prev) => [
        ...prev,
        {
          t: c.t,
          label: c.label.length > 36 ? `${c.label.slice(0, 36)}…` : c.label,
          full: c.label,
          from: curT1.board,
          postBoard: c.board,
        },
      ]);
    },
    [cancelSkipForced],
  );

  const handleToggleCompare = useCallback((t: number) => {
    setComparedTs((prev) => {
      if (prev.includes(t)) return prev.filter((x) => x !== t);
      if (prev.length >= 2) return [prev[1], t];
      return [...prev, t];
    });
  }, []);

  const handleSwapCompare = useCallback(() => {
    setComparedTs((prev) => (prev.length === 2 ? [prev[1], prev[0]] : prev));
  }, []);

  const handleClearCompare = useCallback(() => setComparedTs([]), []);

  const handleHoverCurveChild = useCallback((t: number | null) => {
    if (t == null) {
      setHoverPreview((cur) => (cur?.kind === "t1Child" ? null : cur));
      return;
    }
    const c = t1Ref.current?.children.find((x) => x.t === t) ?? null;
    if (c) setHoverPreview({ kind: "t1Child", child: c });
  }, []);

  const handlePickLatCrumb = useCallback(
    (idx: number) => {
      cancelSkipForced();
      setHoverPreview(null);
      setPinnedChildT(null);
      setLatPathState((prev) =>
        prev.key === activeT1KeyRef.current ? { key: prev.key, steps: prev.steps.slice(0, idx + 1) } : prev,
      );
    },
    [cancelSkipForced],
  );

  const suppressT2HoverUntilRef = useRef(0);

  const handleDrillLatKid = useCallback(
    (kid: LatKid) => {
      if (kid.child == null || isRefutedKid(kid)) return;
      cancelSkipForced();
      suppressT2HoverUntilRef.current = performance.now() + 450;
      setHoverPreview(null);
      setPinnedChildT(null);
      setLatPathState((prev) =>
        prev.key === activeT1KeyRef.current
          ? { key: prev.key, steps: [...prev.steps, { node: kid.child!, label: kid.label }] }
          : prev,
      );
    },
    [cancelSkipForced],
  );

  const handleHoverLatKid = useCallback((label: string | null) => {
    if (label) {
      if (performance.now() < suppressT2HoverUntilRef.current) return;
      setHoverPreview({ kind: "t2Kid", label });
    } else {
      setHoverPreview((cur) => (cur?.kind === "t2Kid" ? null : cur));
    }
  }, []);

  const handleSkipForced = useCallback(() => {
    suppressT2HoverUntilRef.current = performance.now() + 450;
    setHoverPreview(null);
    setPinnedChildT(null);
    void skipForced();
  }, [skipForced]);

  // Keyboard shortcuts (`f` skip forced, `Esc` clear pinned preview/compare).
  // Note: `when` intentionally avoids transient `hoverPreview` so hovering rows never triggers ShortcutProvider updates.
  const hasPinnedOrCompared = pinnedChildT !== null || comparedTs.length > 0;

  useShortcuts([
    {
      key: "f",
      description: "Skip forced Tier-2 commitments to next decision",
      group: "Lattice",
      when: Boolean(summary && t1?.lattice && lat?.expanded),
      handler: () => {
        void skipForced();
      },
    },
    {
      key: "Escape",
      description: "Clear pinned board preview and turn comparison",
      group: "Lattice",
      when: hasPinnedOrCompared,
      handler: () => {
        setHoverPreview(null);
        setPinnedChildT(null);
        setComparedTs([]);
      },
    },
  ]);

  // Decoded boards & derived board display view.
  const t1Decoded = useMemo(() => tryDecodeBoard(t1?.board), [t1?.board]);
  const summaryDecoded = useMemo(() => tryDecodeBoard(summary?.board), [summary?.board]);
  const commits = useMemo(() => latPath.slice(1).map((p) => p.label), [latPath]);

  const activePinnedChild = useMemo(() => {
    if (pinnedChildT == null || !t1) return null;
    return t1.children.find((c) => c.t === pinnedChildT) ?? null;
  }, [t1, pinnedChildT]);

  const comparedChildren = useMemo(() => {
    if (!t1 || comparedTs.length === 0) return [];
    return comparedTs
      .map((id) => t1.children.find((c) => c.t === id))
      .filter((c): c is T1Child => c != null);
  }, [t1, comparedTs]);

  /** Compute what `TurnBoard` + `TurnBreakdownCard` should display right now. */
  const boardView = useMemo(() => {
    if (!t1) {
      if (!summary) return null;
      return {
        pos: summary.board,
        prevPos: null as string | null,
        label: summary.kill ? [summary.kill] : undefined,
        hl: undefined as string | undefined,
        badge: summary.kill ? "Immediate necromancer kill" : "Searched position",
        caption: summary.kill ?? `Turn ${summary.turn}`,
        isPinned: false,
        breakdownLabels: summary.kill ? [summary.kill] : null,
        breakdownBase: summaryDecoded,
        breakdownDiff: null,
      };
    }

    // 1. Hovered preview takes immediate visual priority without mutating pinned state.
    if (hoverPreview?.kind === "t1Child") {
      const c = hoverPreview.child;
      const postDec = tryDecodeBoard(c.board);
      const isBoardReset =
        c.origin === "reset_lethal" ||
        c.origin === "resign" ||
        (!!t1Decoded &&
          !!postDec &&
          postDec.winner === 0 &&
          (t1Decoded.scores[0] !== postDec.scores[0] || t1Decoded.scores[1] !== postDec.scores[1]));
      const diff =
        t1Decoded && postDec && !isBoardReset
          ? diffPositions(t1Decoded, postDec, marksOf(c.label, t1Decoded.n))
          : null;
      const badge =
        c.origin === "reset_lethal"
          ? "Necro-kill board reset preview (same turn)"
          : c.origin === "resign"
            ? "Resign board preview"
            : c.expanded
              ? "Tier-1 turn preview (post-turn diff)"
              : "Tier-1 leaf turn preview (post-turn diff)";
      return {
        pos: c.board,
        prevPos: isBoardReset ? null : t1.board,
        label: isBoardReset ? undefined : c.label,
        hl: undefined,
        badge,
        caption: c.label,
        isPinned: pinnedChildT === c.t,
        breakdownLabels: isBoardReset ? null : c.label,
        breakdownBase: isBoardReset ? null : t1Decoded,
        breakdownDiff: diff,
      };
    }

    if (hoverPreview?.kind === "t1Crumb") {
      const step = hoverPreview.step;
      const pos = step.postBoard ?? t1.board;
      const prevPos = step.from ?? null;
      const fromDec = tryDecodeBoard(prevPos);
      const postDec = tryDecodeBoard(pos);
      const diff =
        fromDec && postDec && step.full
          ? diffPositions(fromDec, postDec, marksOf(step.full, fromDec.n))
          : null;
      return {
        pos,
        prevPos,
        label: step.full,
        hl: undefined,
        badge: "Breadcrumb turn",
        caption: step.full ?? step.label,
        isPinned: false,
        breakdownLabels: step.full ?? null,
        breakdownBase: fromDec,
        breakdownDiff: diff,
      };
    }

    if (hoverPreview?.kind === "t2Kid") {
      const pos = commits.length > 0 && lat ? lat.board : t1.board;
      const prevPos = commits.length > 0 ? t1.board : (t1Path[t1Path.length - 1]?.from ?? null);
      const allCommits = [...commits, hoverPreview.label];
      const latDec = tryDecodeBoard(pos);
      const diff =
        commits.length > 0 && t1Decoded && latDec
          ? diffPositions(t1Decoded, latDec, marksOf(commits, t1Decoded.n))
          : null;
      return {
        pos,
        prevPos,
        label: commits.length > 0 ? commits : undefined,
        hl: hoverPreview.label,
        badge: "Tier-2 commitment preview",
        caption: allCommits.join(" · "),
        isPinned: false,
        breakdownLabels: allCommits,
        breakdownBase: t1Decoded,
        breakdownDiff: diff,
      };
    }

    // 2. Pinned Tier-1 child (leaf or expanded).
    if (activePinnedChild) {
      const c = activePinnedChild;
      const postDec = tryDecodeBoard(c.board);
      const isBoardReset =
        c.origin === "reset_lethal" ||
        c.origin === "resign" ||
        (!!t1Decoded &&
          !!postDec &&
          postDec.winner === 0 &&
          (t1Decoded.scores[0] !== postDec.scores[0] || t1Decoded.scores[1] !== postDec.scores[1]));
      const diff =
        t1Decoded && postDec && !isBoardReset
          ? diffPositions(t1Decoded, postDec, marksOf(c.label, t1Decoded.n))
          : null;
      const badge =
        c.origin === "reset_lethal"
          ? "📌 Necro-kill reset (same turn)"
          : c.origin === "resign"
            ? "📌 Resign board"
            : c.expanded
              ? "📌 Pinned Tier-1 turn"
              : "📌 Pinned leaf turn";
      return {
        pos: c.board,
        prevPos: isBoardReset ? null : t1.board,
        label: isBoardReset ? undefined : c.label,
        hl: undefined,
        badge,
        caption: c.label,
        isPinned: true,
        breakdownLabels: isBoardReset ? null : c.label,
        breakdownBase: isBoardReset ? null : t1Decoded,
        breakdownDiff: diff,
      };
    }

    // 3. Drilled into Tier-2 commitments (`commits.length > 0`).
    if (commits.length > 0) {
      const pos = lat ? lat.board : t1.board;
      const latDec = tryDecodeBoard(pos);
      const diff =
        t1Decoded && latDec
          ? diffPositions(t1Decoded, latDec, marksOf(commits, t1Decoded.n))
          : null;
      return {
        pos,
        prevPos: t1.board,
        label: commits,
        hl: undefined,
        badge: `Tier-2 projected position (${commits.length} commitment${commits.length > 1 ? "s" : ""})`,
        caption: commits.join(" · "),
        isPinned: false,
        breakdownLabels: commits,
        breakdownBase: t1Decoded,
        breakdownDiff: diff,
      };
    }

    // 4. Default Tier-1 node start board (with diff from parent turn if drilled down `t1Path`).
    const step = t1Path[t1Path.length - 1];
    const prevPos = step?.from ?? null;
    const fromDec = tryDecodeBoard(prevPos);
    const stepReset =
      !!fromDec &&
      !!t1Decoded &&
      t1Decoded.winner === 0 &&
      (fromDec.scores[0] !== t1Decoded.scores[0] || fromDec.scores[1] !== t1Decoded.scores[1]);
    const diff =
      fromDec && t1Decoded && step?.full && !stepReset
        ? diffPositions(fromDec, t1Decoded, marksOf(step.full, fromDec.n))
        : null;
    return {
      pos: t1.board,
      prevPos: stepReset ? null : prevPos,
      label: stepReset ? undefined : step?.full,
      hl: undefined,
      badge: t1.post_reset_same_turn ? `Turn ${t1.turn} post-reset` : `Turn ${t1.turn} start`,
      caption: step?.full ? `After ${step.full}` : `${SIDE_NAME[t1.side]} to move`,
      isPinned: false,
      breakdownLabels: stepReset ? null : (step?.full ?? null),
      breakdownBase: stepReset ? null : fromDec,
      breakdownDiff: diff,
    };
  }, [
    t1,
    summary,
    summaryDecoded,
    hoverPreview,
    t1Decoded,
    pinnedChildT,
    activePinnedChild,
    commits,
    lat,
    t1Path,
  ]);

  const effectiveBoardN: BoardSize | null =
    t1Decoded?.n ??
    validBoardN(t1?.board_n) ??
    summaryDecoded?.n ??
    validBoardN(summary?.board_n) ??
    serverBoardN ??
    liveBoardN;

  const boardColWidth = effectiveBoardN === 10 ? 310 : 290;

  return (
    <section className="panel-card lattice-panel">
      <style>{LATTICE_GRID_CSS}</style>

      {/* Top Toolbar */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "0.4rem 0.65rem",
          flexWrap: "wrap",
          marginBottom: "0.5rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", flexWrap: "wrap" }}>
          <strong style={{ fontSize: "1.02rem" }}>Lattice Inspector</strong>
          {netCaps && (
            <span
              className="badge"
              style={{
                background: netCaps.full46_capable ? "rgba(139,92,246,0.2)" : "rgba(148,163,184,0.15)",
                color: netCaps.full46_capable ? "#c4b5fd" : "var(--text-muted)",
                border: `1px solid ${netCaps.full46_capable ? "rgba(139,92,246,0.45)" : "var(--border)"}`,
                fontSize: "0.68rem",
                fontFamily: "var(--font-mono)",
              }}
              title={`Net: ${netCaps.dir} · lv=${netCaps.lv_slots} d=${netCaps.d_unit} s=${netCaps.n_scalars} dur21=${netCaps.dur21} flags8=${netCaps.flags8}`}
            >
              {netCaps.full46_capable ? "✦ Full-46" : netCaps.spells_capable ? "✦ Spells" : "Classic"} · k{netCaps.lv_slots}/d{netCaps.d_unit}
              {cfgSpellsWave > 0 ? ` · W${cfgSpellsWave}` : ""}
              {cfgSpellsDetK > 1 ? ` · K${cfgSpellsDetK}` : ""}
            </span>
          )}
          {hasVariantMismatch && (
            <span className="badge badge--danger" title="Server /latapi variant differs from live board">
              ⚠ server {serverBoardN}×{serverBoardN} ≠ board {liveBoardN}×{liveBoardN}
            </span>
          )}
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 5,
              fontSize: "0.82rem",
              cursor: "pointer",
              userSelect: "none",
            }}
          >
            <input
              type="checkbox"
              checked={follow}
              onChange={(e) => setFollow(e.target.checked)}
            />
            Follow net moves
          </label>
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 5,
              fontSize: "0.82rem",
              cursor: "pointer",
              userSelect: "none",
            }}
          >
            <input
              type="checkbox"
              checked={coords}
              onChange={(e) => setCoords(e.target.checked)}
            />
            Coords
          </label>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap", fontSize: "0.82rem" }}>
          <span
            style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
            title="Budget used by both the net seat's moves and manual analyses"
          >
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "visits" | "time")}
              style={{ padding: "0.24rem 0.45rem", borderRadius: "var(--radius-sm)", border: "1px solid var(--border)" }}
            >
              <option value="visits">visits</option>
              <option value="time">seconds</option>
            </select>
            {mode === "visits" ? (
              <input
                type="number"
                value={n1}
                min={10}
                step={100}
                onChange={(e) => setN1(Math.max(1, Number(e.target.value) || 1))}
                style={{ width: 76, padding: "0.24rem 0.4rem", borderRadius: "var(--radius-sm)", border: "1px solid var(--border)" }}
              />
            ) : (
              <input
                type="number"
                value={secs}
                min={0.5}
                step={1}
                onChange={(e) => setSecs(Math.max(0.1, Number(e.target.value) || 0.5))}
                style={{ width: 64, padding: "0.24rem 0.4rem", borderRadius: "var(--radius-sm)", border: "1px solid var(--border)" }}
              />
            )}
          </span>
          <label
            style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
            title="Tier-1 visits searched concurrently (1 = strictly serial)"
          >
            <span style={{ color: "var(--text-muted)" }}>in flight</span>
            <input
              type="number"
              value={inflight}
              min={1}
              max={256}
              onChange={(e) => setInflight(Math.min(256, Math.max(1, Number(e.target.value) || 1)))}
              style={{ width: 54, padding: "0.24rem 0.4rem", borderRadius: "var(--radius-sm)", border: "1px solid var(--border)" }}
            />
          </label>
          <button
            type="button"
            className="btn btn--sm btn--primary"
            onClick={() => void analyse()}
            disabled={busy || !activeState || hasVariantMismatch}
          >
            {busy ? "Searching…" : "Search position"}
          </button>
          {params && (
            <button
              type="button"
              className={showParams ? "btn btn--sm btn--active" : "btn btn--sm"}
              onClick={() => setShowParams((s) => !s)}
              title="Tier-1 / Tier-2 search hyperparameters"
            >
              Params {showParams ? "▴" : "▾"}
            </button>
          )}
        </div>
      </div>

      {/* Runtime 7×7 vs 10×10 Variant Mismatch Banner */}
      {hasVariantMismatch && (
        <div className="error-banner" role="alert" style={{ marginBottom: "0.75rem" }}>
          <span aria-hidden>⚠</span>
          <div>
            <strong>Board variant mismatch detected.</strong> The lattice server (<code>/latapi</code>) is serving{" "}
            <strong>
              {serverBoardN}×{serverBoardN}
            </strong>{" "}
            Minions, whereas the current board position is{" "}
            <strong>
              {liveBoardN}×{liveBoardN}
            </strong>
            . Restart the engine with the matching variant to search this position.
          </div>
        </div>
      )}

      {/* Saved 32k Deep Trees Selector */}
      {deepRows && deepRows.length > 0 && (
        <div
          style={{
            display: "flex",
            gap: "0.5rem",
            alignItems: "center",
            flexWrap: "wrap",
            fontSize: "0.8rem",
            marginBottom: "0.65rem",
            padding: "0.4rem 0.65rem",
            background: "var(--surface-subtle)",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border)",
          }}
        >
          <strong>Deep trees (32k visits):</strong>
          <select
            value={deepI ?? ""}
            onChange={(e) => setDeepI(Number(e.target.value))}
            style={{ padding: "0.2rem 0.45rem", borderRadius: "var(--radius-sm)", border: "1px solid var(--border)" }}
          >
            {deepRows.map((r) => (
              <option key={r.i} value={r.i}>
                #{r.i} · turn {r.turn}
                {r.children != null ? ` · ${r.children} root turns` : ""}
                {r.root_q != null ? ` · Q ${r.root_q.toFixed(3)}` : ""}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => void openDeep()}
            disabled={busy || deepI == null}
            title="Re-run this position's 32k-visit search with the saved run's net, settings and salt"
          >
            {busy ? "Searching…" : "Open deep tree"}
          </button>
        </div>
      )}

      {/* Collapsible Search Params Editor */}
      {showParams && params && (
        <div
          className="panel-dark"
          style={{
            display: "flex",
            gap: "0.45rem 0.9rem",
            flexWrap: "wrap",
            alignItems: "center",
            fontSize: "0.78rem",
            marginBottom: "0.75rem",
            padding: "0.6rem 0.8rem",
          }}
        >
          {PARAM_FIELDS.map(({ k, label, title, step }) => {
            const v = params[k];
            const changed = defaults != null && defaults[k] !== v;
            return (
              <label
                key={k}
                title={title}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 5,
                  whiteSpace: "nowrap",
                  fontWeight: changed ? 700 : 400,
                  color: changed ? "#93c5fd" : "var(--text-dark)",
                }}
              >
                {label}
                {typeof v === "boolean" ? (
                  <input
                    type="checkbox"
                    checked={v}
                    onChange={(e) => setParams({ ...params, [k]: e.target.checked })}
                  />
                ) : (
                  <input
                    type="number"
                    value={v}
                    step={step}
                    min={0}
                    onChange={(e) => {
                      const x = Number(e.target.value);
                      if (Number.isFinite(x)) setParams({ ...params, [k]: x });
                    }}
                    style={{ width: 64 }}
                  />
                )}
              </label>
            );
          })}
          {defaults && (
            <button
              type="button"
              className="btn btn--sm"
              onClick={resetParams}
              title="Reset to the server's command-line parameters"
            >
              Reset defaults
            </button>
          )}
          <span style={{ color: "var(--text-dark-muted)", fontSize: "0.74rem" }}>
            widening: ceil({params.pw_c}·N^{params.pw_alpha}) turns after N visits (e.g.{" "}
            {Math.ceil(params.pw_c * Math.pow(n1, params.pw_alpha))} at {n1})
          </span>
        </div>
      )}

      {/* Live Search Progress Panel */}
      <LiveSearch onBoardN={handleServerBoardN} />

      {/* Error Banner */}
      {error && (
        <div className="error-banner" role="alert" style={{ marginBottom: "0.75rem", justifyContent: "space-between", alignItems: "center" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <span aria-hidden>⚠</span>
            <span>{error}</span>
          </div>
          <button type="button" className="btn btn--sm btn--subtle" onClick={() => setError(null)}>
            ✕
          </button>
        </div>
      )}

      {/* Summary Metadata Strip */}
      {summary && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "0.45rem 0.75rem",
            flexWrap: "wrap",
            marginBottom: "0.75rem",
            padding: "0.42rem 0.65rem",
            background: "var(--surface-subtle)",
            border: "1px solid var(--border)",
            borderRadius: "var(--radius-sm)",
            fontSize: "0.8rem",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
            <span className="badge badge--accent">Search #{summary.id}</span>
            <span>
              turn <strong>{summary.turn}</strong>
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 4, fontWeight: 700 }}>
              <SideDot side={summary.side} />
              {SIDE_NAME[summary.side]} to move
            </span>
            <span>·</span>
            <span style={{ fontVariantNumeric: "tabular-nums" }}>
              n1 <strong>{summary.n1.toLocaleString()}</strong> ({(summary.ms / 1000).toFixed(2)}s)
            </span>
            <span>·</span>
            <span style={{ fontVariantNumeric: "tabular-nums" }}>
              {summary.t1_nodes.toLocaleString()} T1 nodes · {summary.lattice_nodes.toLocaleString()} T2 nodes
            </span>
            {summary.params && (
              <span style={{ color: "var(--text-muted)" }}>
                · widen {summary.params.pw_c}·N^{summary.params.pw_alpha}
              </span>
            )}
            {summary.deep && (
              <>
                <span>·</span>
                {summary.deep.check.error ? (
                  <span className="badge badge--muted" title={summary.deep.check.error}>
                    deep #{summary.deep.i}: no saved tree
                  </span>
                ) : summary.deep.check.match ? (
                  <span className="badge badge--ok">
                    deep #{summary.deep.i}: exact match with saved tree
                  </span>
                ) : (
                  <span
                    className="badge badge--warn"
                    title="fp16 batching differences under concurrent visits in flight"
                  >
                    deep #{summary.deep.i}: fresh run ({summary.deep.check.root_turns} vs{" "}
                    {summary.deep.check.saved_root_turns} saved turns)
                  </span>
                )}
              </>
            )}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.74rem", color: "var(--text-muted)" }}>
            <span>
              <span className="kbd">f</span> skip forced
            </span>
            <span>
              <span className="kbd">Esc</span> clear preview
            </span>
          </div>
        </div>
      )}

      {/* Stage-1 Generaling Search Steps (above Stage-2 Board Search) */}
      {(() => {
        const steps =
          (summary?.stage1_steps && summary.stage1_steps.length > 0 ? summary.stage1_steps : null) ??
          (localStage1Steps && localStage1Steps.length > 0 ? localStage1Steps : null) ??
          (follow && externalStage1Steps && externalStage1Steps.length > 0 ? externalStage1Steps : null);
        if (!steps || steps.length === 0) return null;
        const genMeta = LATTICE_STAGE_META.generaling;
        return (
          <div className="stage1-panel">
            <div className="stage1-header">
              <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
                <span
                  className="badge"
                  style={{ background: genMeta.bg, color: genMeta.color, border: "1px solid rgba(251,191,36,0.4)" }}
                >
                  ⚙ Stage-1 Generaling
                </span>
                <span style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                  {steps.length} decision{steps.length === 1 ? "" : "s"}
                </span>
                {localStage1Meta?.stage1Only && (
                  <span className="badge badge--muted">Stage-1 only</span>
                )}
              </div>
              {(localStage1Meta?.genV != null || summary?.stage1_gen_v != null) && (
                <span style={{ fontSize: "0.76rem", fontVariantNumeric: "tabular-nums", color: "var(--text-muted)" }}>
                  V(G1){" "}
                  <strong style={{ color: "#fbbf24" }}>
                    {((localStage1Meta?.genV ?? summary?.stage1_gen_v ?? 0) * 100).toFixed(1)}%
                  </strong>
                  {localStage1Meta?.ms != null && ` · ${(localStage1Meta.ms / 1000).toFixed(2)}s`}
                </span>
              )}
            </div>
            <div className="stage1-steps">
              {steps.map((step, sIdx) => {
                const chosenText = stage1MoveLabel(step.chosen, step.chosen_label);
                return (
                  <div key={sIdx} className="stage1-step-card">
                    <div className="stage1-step-head">
                      <span>
                        <strong>#{sIdx + 1}</strong>{" "}
                        <span className="stage1-chosen-label">{chosenText}</span>
                      </span>
                      <span className="stage1-step-stats">
                        N={step.root_n} · Q={(step.root_q * 100).toFixed(1)}% · V={(step.root_v_g1 * 100).toFixed(1)}%
                      </span>
                    </div>
                    {step.revealed_cards && step.revealed_cards.length > 0 && (
                      <div className="stage1-revealed">
                        ✦ Revealed spell{step.revealed_cards.length > 1 ? "s" : ""}:{" "}
                        <strong>{step.revealed_cards.join(", ")}</strong>
                      </div>
                    )}
                    {step.candidates && step.candidates.length > 0 && (
                      <table className="stage1-cand-table">
                        <thead>
                          <tr>
                            <th>Move</th>
                            <th className="num">N</th>
                            <th className="num">Q</th>
                            <th className="num">Prior</th>
                            <th />
                          </tr>
                        </thead>
                        <tbody>
                          {step.candidates.map((c, cIdx) => (
                            <tr key={cIdx} className={c.chosen ? "stage1-cand-row--chosen" : undefined}>
                              <td>{stage1MoveLabel(c.mv, c.label)}</td>
                              <td className="num">{c.n}</td>
                              <td className="num">{(c.q * 100).toFixed(1)}%</td>
                              <td className="num">{(c.prior * 100).toFixed(1)}%</td>
                              <td className="stage1-cand-mark">
                                {c.chosen && <span className="badge badge--ok">chosen</span>}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        );
      })()}

      {/* Empty State */}
      {!summary && !(localStage1Steps && localStage1Steps.length > 0) && !error && (
        <div className="empty-state">
          <strong>No lattice search loaded yet.</strong>
          <span>
            Start the engine with <code>serve --lattice-net &lt;dir&gt;</code> and let the net move, or click{" "}
            <strong>Search position</strong> above.
          </span>
        </div>
      )}

      {/* Immediate Necromancer Kill View (no MCTS needed) */}
      {summary?.kill && !t1 && boardView && (
        <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", alignItems: "flex-start" }}>
          <TurnBoard
            pos={boardView.pos}
            label={boardView.label}
            coords={coords}
            showStats={showStats}
            flipped={flipped}
            maxWidth={boardColWidth}
            title="Immediate necromancer kill"
          />
          <div style={{ flex: "1 1 320px", display: "flex", flexDirection: "column", gap: "0.6rem" }}>
            <div className="panel-dark" style={{ padding: "0.75rem 0.9rem" }}>
              <span className="badge badge--ok" style={{ marginBottom: 6 }}>
                ☠ Immediate lethal turn
              </span>
              <div style={{ fontSize: "0.88rem" }}>
                No search required: {SIDE_NAME[summary.side]} kills the enemy necromancer outright —{" "}
                <code style={{ color: "#86efac" }}>{summary.kill}</code>.
              </div>
            </div>
            <TurnBreakdownCard
              labels={summary.kill}
              board={summaryDecoded}
              compact
              title="Lethal turn breakdown"
            />
          </div>
        </div>
      )}

      {/* Main 3-Column Tier-1 + Board + Tier-2 Inspector */}
      {summary && t1 && boardView && (
        <>
          <div
            className="lat-inspector-grid"
            style={{ "--lat-board-w": `${boardColWidth}px` } as CSSProperties}
          >
            {/* Column 1: Tier 1 */}
            <T1Section
              t1={t1}
              t1Path={t1Path}
              summaryVisits={summary.visits ?? t1.n}
              sliderK={sliderK}
              curves={curves}
              pinnedChildT={pinnedChildT}
              comparedTs={comparedTs}
              onChangeK={setSliderK}
              onPickCrumb={handlePickT1Crumb}
              onHoverCrumb={handleHoverT1Crumb}
              onHoverChild={handleHoverT1Child}
              onTogglePinChild={handleTogglePinChild}
              onOpenChild={handleOpenT1Child}
              onToggleCompare={handleToggleCompare}
              onClearCompare={handleClearCompare}
              onHoverCurveChild={handleHoverCurveChild}
            />

            {/* Column 2: Sticky Board + Diff + HUD + Unit Inspector + Breakdown */}
            <div
              className="sticky-col"
              style={{
                display: "flex",
                flexDirection: "column",
                gap: "0.55rem",
                width: "100%",
                maxWidth: boardColWidth,
                margin: "0 auto",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                  minHeight: 24,
                }}
              >
                <span className={boardView.isPinned ? "badge badge--accent" : "badge badge--muted"}>
                  {boardView.badge}
                </span>
                {pinnedChildT !== null && (
                  <button
                    type="button"
                    className="btn btn--sm btn--subtle"
                    style={{ padding: "0.08rem 0.42rem", fontSize: "0.72rem" }}
                    onClick={() => setPinnedChildT(null)}
                    title="Unpin preview (Esc)"
                  >
                    Unpin ✕
                  </button>
                )}
              </div>

              <TurnBoard
                pos={boardView.pos}
                prevPos={boardView.prevPos}
                label={boardView.label}
                hl={boardView.hl}
                coords={coords}
                showStats={showStats}
                flipped={flipped}
                maxWidth={boardColWidth}
                interactive
                showHud
                showControls
              />

              {/* Fixed-line-clamp caption so hovering rows never shifts horizontal geometry */}
              <div
                className="mono"
                style={{
                  fontSize: "0.74rem",
                  color: "var(--text-muted)",
                  minHeight: "2.6em",
                  maxHeight: "3.9em",
                  lineHeight: "1.3em",
                  overflow: "hidden",
                  display: "-webkit-box",
                  WebkitLineClamp: 3,
                  WebkitBoxOrient: "vertical",
                  padding: "0 2px",
                }}
                title={boardView.caption}
              >
                {boardView.caption}
              </div>

              {boardView.breakdownLabels && (
                <TurnBreakdownCard
                  labels={boardView.breakdownLabels}
                  board={boardView.breakdownBase}
                  diff={boardView.breakdownDiff}
                  compact
                  title="Turn / Commitments Breakdown"
                />
              )}
            </div>

            {/* Column 3: Tier 2 */}
            <div className="lat-col-t2" style={{ minWidth: 0 }}>
              <T2Section
                t1Lattice={t1.lattice}
                t1Decoded={t1Decoded}
                lat={lat}
                latPath={latPath}
                skippingForced={skippingForced}
                onPickLatCrumb={handlePickLatCrumb}
                onDrillKid={handleDrillLatKid}
                onHoverKid={handleHoverLatKid}
                onSkipForced={handleSkipForced}
              />
            </div>
          </div>

          {/* Pin-2-Turns Side-by-Side Comparison Card */}
          <ComparePanel
            childrenList={comparedChildren}
            totalVisits={t1.n}
            startBoard={t1Decoded}
            chosenT={t1.chosen}
            onHoverChild={handleHoverT1Child}
            onPinBoardChild={handleTogglePinChild}
            onOpenChild={handleOpenT1Child}
            onSwap={handleSwapCompare}
            onRemove={handleToggleCompare}
            onClear={handleClearCompare}
          />
        </>
      )}
    </section>
  );
}
