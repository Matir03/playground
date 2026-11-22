// Analysis panel: the search tree the net built, as something you can read and
// walk.
//
// The tree arrives flattened — `nodes[0]` is the root and every edge's `child`
// indexes back into the same list — so rendering is a recursive walk over
// indices rather than a nested structure. That shape is deliberate on the wire:
// a tree with 800 nodes nests deeply, and a flat list keeps the encoding cheap
// and lets the panel expand lazily without holding the whole subtree in memory.

import { createContext, memo, useContext, useMemo, useRef, type ReactNode } from "react";
import type { AnalyzeNode, AnalyzeEdge } from "../../gen/playground/engine/engine_pb";

/** What the `prior` column holds: the energy head's prior by default; a view
 *  without a policy (the step trees) can show something else there. */
export interface PriorColumn {
  header: string;
  title: string;
}
const DEFAULT_PRIOR_COLUMN: PriorColumn = { header: "prior", title: "prior probability from the energy head" };
const PriorColumnContext = createContext<PriorColumn>(DEFAULT_PRIOR_COLUMN);

/** How a row is ranked. Visits is what the search believed; prior is what the
 *  net proposed before searching, and the disagreement between them is usually
 *  the interesting part. */
export type SortKey = "visits" | "prior" | "value";

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

/** Colour a value from the mover's perspective: green good, red bad. */
function valueColor(v: number): string {
  const t = Math.max(-1, Math.min(1, v));
  return t >= 0
    ? `rgb(${Math.round(120 - 40 * t)},${Math.round(168 + 40 * t)},${Math.round(120 - 20 * t)})`
    : `rgb(${Math.round(220 - 32 * t)},${Math.round(148 + 32 * t)},${Math.round(148 + 32 * t)})`;
}

/** Visits PUCT chose. `visits` counts every visit, including the ones a floor
 *  forced; those buy a value estimate and are excluded from the policy target,
 *  so they are shown in their own column rather than folded in here. */
const chosenVisits = (e: AnalyzeEdge) => e.visits - e.forced;

/** One column template for the header and every row, so they cannot drift:
 *  expand, visits, forced, draws, prior, energy, net, search, surprise, turn,
 *  force, play. */
const COLUMNS = "1.1rem 3rem 2.8rem 2.8rem 3.9rem 3.6rem 3.6rem 3.6rem 3.1rem minmax(6rem, 1fr) 1.6rem 1.3rem";

export const sameTurn = (a: Uint8Array, b: Uint8Array) =>
  a.length === b.length && a.every((v, j) => v === b[j]);

function sameLine(a: Uint8Array[], b: Uint8Array[]): boolean {
  return a.length === b.length && a.every((x, i) => sameTurn(x, b[i]));
}

/** An edge's key in the `expanded` set. By child node, not by position in the
 *  node's list: a widen or a hand-added turn re-sorts a node's candidates, and
 *  a positional key would then open a different row. Each child node has one
 *  parent edge, so this is as unique as the position was. */
const expandKey = (e: AnalyzeEdge, nodeIdx: number, ei: number) =>
  e.child !== undefined ? `c${e.child}` : `${nodeIdx}:${ei}`;

/** The node `line` (turn encodings from the root) reaches, or undefined when a
 *  turn on it has no node yet. */
export function nodeAt(nodes: AnalyzeNode[], line: Uint8Array[]): number | undefined {
  if (!nodes[0]) return undefined;
  let cur = 0;
  for (const t of line) {
    const e = nodes[cur].edges.find((x) => sameTurn(x.turn, t));
    if (e?.child === undefined) return undefined;
    cur = e.child;
  }
  return cur;
}

/** The `expanded` keys that open every edge along `line`. */
export function lineKeys(nodes: AnalyzeNode[], line: Uint8Array[]): string[] {
  const out: string[] = [];
  let cur = 0;
  for (const t of line) {
    const ei = nodes[cur]?.edges.findIndex((x) => sameTurn(x.turn, t)) ?? -1;
    const e = ei >= 0 ? nodes[cur].edges[ei] : undefined;
    if (e?.child === undefined) break;
    out.push(expandKey(e, cur, ei));
    cur = e.child;
  }
  return out;
}

/** An edge paired with its index in `node.edges`, so ranking never has to
 *  search for it again (`indexOf` per row made a node's render O(E²)). */
type Ranked = [edge: AnalyzeEdge, ei: number];

function sortEdges(edges: AnalyzeEdge[], key: SortKey): Ranked[] {
  const e: Ranked[] = edges.map((x, i) => [x, i]);
  if (key === "visits")
    e.sort(([a], [b]) => chosenVisits(b) - chosenVisits(a) || b.forced - a.forced || b.prior - a.prior);
  else if (key === "prior") e.sort(([a], [b]) => b.prior - a.prior);
  else
    e.sort(([a], [b]) => {
      // Unvisited edges have no value and sink to the bottom rather than
      // sorting as if they were 0 — an unsearched move is not a drawn one.
      const av = a.value ?? -Infinity;
      const bv = b.value ?? -Infinity;
      return bv - av || b.visits - a.visits;
    });
  return e;
}

/** Edge indices of `node` in the order the tree renders them, so a side panel
 *  can label its axes with the same ranks the reader is looking at. */
export function displayOrder(node: AnalyzeNode, key: SortKey): number[] {
  return sortEdges(node.edges, key).map(([, ei]) => ei);
}

/** The key of edge `ei` of node `nodeIdx` in `AnalysisTree`'s `deadEdges`. */
export const edgeKey = (nodeIdx: number, ei: number) => `${nodeIdx}:${ei}`;

/** Search surprise: how far the search's mean moved from the value head's
 *  view of the same position (`Q − priorValue`), or undefined when either is
 *  missing. Large positive: the search found the turn better than the net
 *  thought; large negative: it was refuted. */
export function surpriseOf(e: AnalyzeEdge): number | undefined {
  return e.value === undefined || e.priorValue === undefined ? undefined : e.value - e.priorValue;
}

// Colours for the dark surface every tree sits on (`.panel-dark`, the
// recordings / trees panels): all at >= 4.5:1 against #1b1f26.
const FG = "#e6ebf2";
const DIM = "#7d8899";
const PRIOR = "#a8cbe8";
const ENERGY = "#c9b0ee";
const FORCED = "#b9a8f2";
const OK = "#86efac";
const WARN = "#fcd34d";
const GOLD = "#f0b93a";

/** Hover and focus styling for the rows (inline styles cannot express :hover). */
const ROW_CSS = `
.an-row { transition: outline-color 120ms ease, filter 120ms ease; outline: 1px solid transparent; outline-offset: -1px; }
.an-row:hover { outline-color: rgba(147,197,253,0.55); filter: brightness(1.18); }
.an-row:focus-visible { outline: 2px solid #60a5fa; }
.an-act { border-radius: 4px; }
.an-act:hover { background: rgba(255,255,255,0.1); }
`;

/** What a row does when clicked. The tree hands every row the same stable
 *  object (its contents updated each render), so a memoized row re-renders
 *  only when what it shows changes, not whenever the parent re-creates a
 *  closure. */
interface RowActions {
  toggle: (key: string) => void;
  play: (key: string) => void;
  commit: (key: string) => void;
  force: (key: string) => void;
}

interface EdgeRowProps {
  edge: AnalyzeEdge;
  /** The row's expand key; also how it names itself to `actions`. */
  rowKey: string;
  /** The node's top energy. Energies are only identified up to a per-state
   *  additive constant (the loss is a softmax over the candidate set, which is
   *  shift-invariant), so the absolute level is arbitrary and not worth
   *  showing. Subtracting the best candidate's energy turns the column into
   *  `log(p / p_best)` — nats of evidence against the leader, 0 for the leader
   *  itself. */
  energyRef: number;
  /** Visits PUCT chose over the node's edges, computed once per node. */
  chosenTotal: number;
  depth: number;
  chosen: boolean;
  expanded: boolean;
  /** Absent below the root: only a root candidate is legal in the real game. */
  canCommit: boolean;
  /** Force one simulation through this edge. Absent without a session. */
  canForce: boolean;
  path: string;
  /** This row's line is the one on the board. */
  onBoard: boolean;
  /** Pruned / dead in the search (shown dimmed). */
  dead: boolean;
  actions: RowActions;
}

const EdgeRow = memo(function EdgeRow({
  edge,
  rowKey,
  energyRef,
  chosenTotal,
  depth,
  chosen,
  expanded,
  canCommit,
  canForce,
  path,
  onBoard,
  dead,
  actions,
}: EdgeRowProps) {
  const priorColumn = useContext(PriorColumnContext);
  // The bar is the share of the visits PUCT chose, which is the policy
  // target's shape; forced visits would flatten it toward the floor.
  const share = chosenTotal > 0 ? chosenVisits(edge) / chosenTotal : 0;
  const hasChild = edge.child !== undefined;
  const surprise = surpriseOf(edge);
  const sharePct = `${(share * 100).toFixed(1)}%`;
  return (
    // The whole row shows its line on the board, not just the label: clicking
    // through the tree anywhere should move the board with it.
    <div
      className="an-row"
      role="row"
      aria-selected={onBoard || undefined}
      onClick={() => actions.play(rowKey)}
      style={{
        display: "grid",
        gridTemplateColumns: COLUMNS,
        gap: "0.35rem",
        alignItems: "center",
        cursor: "pointer",
        boxShadow: onBoard ? `inset 0 0 0 1px ${GOLD}` : undefined,
        padding: "0.14rem 0.25rem",
        paddingLeft: `${0.25 + depth * 0.85}rem`,
        fontSize: "0.78rem",
        fontVariantNumeric: "tabular-nums",
        color: FG,
        opacity: dead ? 0.45 : 1,
        textDecoration: dead ? "line-through" : undefined,
        borderLeft: chosen ? `2px solid ${GOLD}` : "2px solid transparent",
        background: `linear-gradient(to right, rgba(96,165,250,0.2) 0%, rgba(96,165,250,0.2) ${sharePct}, transparent ${sharePct})`,
      }}
    >
      <span
        className={hasChild ? "an-act" : undefined}
        onClick={
          hasChild
            ? (e) => {
                // Opening a line also shows it: exploring the tree and looking
                // at the board are one action. Stopped here so the row's own
                // handler does not show it a second time.
                e.stopPropagation();
                actions.toggle(rowKey);
                actions.play(rowKey);
              }
            : undefined
        }
        title={hasChild ? (expanded ? "collapse" : "expand, and show this line on the board") : "not expanded by the search"}
        style={{ cursor: hasChild ? "pointer" : "default", color: hasChild ? FG : DIM, userSelect: "none", textAlign: "center" }}
      >
        {hasChild ? (expanded ? "▾" : "▸") : "·"}
      </span>

      <span title={`visits PUCT chose — forced visits excluded; ${sharePct} of this node's chosen visits`}>
        {chosenVisits(edge)}
      </span>

      {/* Visits a floor demanded rather than PUCT choosing. Worth its own
          column: an edge whose visits are all forced was never preferred. */}
      <span
        title={edge.forced > 0 ? `${edge.forced} visits forced by an exploration floor` : "no forced visits"}
        style={{ color: edge.forced > 0 ? FORCED : DIM }}
      >
        {edge.forced > 0 ? edge.forced : "·"}
      </span>

      {/* Sampler draws that landed on this turn. A node draws its `draws`
          setting's worth of proposals; repeats show here, and the shortfall
          they leave is filled with random playouts, which are no draw at all. */}
      <span
        title={
          edge.manual
            ? "added by hand: played on the board in this session"
            : edge.draws === 0
              ? "a fill: a random playout added because the node's draws left it short of candidates"
              : `${edge.draws} sampler draw${edge.draws === 1 ? "" : "s"} produced this turn`
        }
        style={{
          color: edge.manual ? OK : edge.draws > 1 ? WARN : edge.draws === 0 ? FORCED : DIM,
        }}
      >
        {edge.manual ? "user" : edge.draws === 0 ? "fill" : edge.draws}
      </span>

      <span title={priorColumn.title} style={{ color: PRIOR }}>
        {pct(edge.prior)}
      </span>

      <span
        title={`energy f(s,a) relative to this node's best candidate, in nats: log(p/p_best). Raw f = ${edge.energy.toFixed(3)}`}
        style={{ color: ENERGY }}
      >
        {Number.isFinite(edge.energy) ? (edge.energy - energyRef).toFixed(2) : "−∞"}
      </span>

      {/* Two values, both from the side to move at this node: what the value
          head says about where the turn leads, before any search below it,
          and what the search makes of it after all its visits. */}
      <span
        title={
          edge.priorValue === undefined
            ? "not evaluated yet"
            : "net: the value head at the position this turn leads to, before any search below it"
        }
        style={{ color: edge.priorValue === undefined ? DIM : valueColor(edge.priorValue) }}
      >
        {edge.priorValue === undefined ? "—" : edge.priorValue.toFixed(3)}
      </span>

      <span
        title={
          edge.value === undefined
            ? "never visited"
            : `search: mean value over this edge's ${edge.visits} visit${edge.visits === 1 ? "" : "s"}`
        }
        style={{ color: edge.value === undefined ? DIM : valueColor(edge.value) }}
      >
        {edge.value === undefined ? "—" : edge.value.toFixed(3)}
      </span>

      {/* Search surprise: Q − net. Where the search disagrees with the value
          head is usually the interesting part of a tree. */}
      <span
        title={
          surprise === undefined
            ? "search surprise (Q − net): needs both a net value and a visit"
            : `search surprise: Q ${edge.value!.toFixed(3)} − net ${edge.priorValue!.toFixed(3)} = ${surprise >= 0 ? "+" : "−"}${Math.abs(surprise).toFixed(3)}` +
              (surprise >= 0 ? "\nthe search found this turn better than the net expected" : "\nthe search found this turn worse than the net expected")
        }
        style={{
          color: surprise === undefined || Math.abs(surprise) < 0.005 ? DIM : surprise > 0 ? OK : "#fca5a5",
          fontWeight: surprise !== undefined && Math.abs(surprise) >= 0.15 ? 700 : 400,
        }}
      >
        {surprise === undefined || Math.abs(surprise) < 0.005 ? "·" : `${surprise > 0 ? "+" : "−"}${Math.abs(surprise).toFixed(2)}`}
      </span>

      <span
        title={`${path}\n\nclick the row to show this line on the board`}
        style={{
          color: onBoard || chosen ? GOLD : FG,
          fontWeight: onBoard ? 600 : 400,
          whiteSpace: "nowrap",
          overflow: "hidden",
          textOverflow: "ellipsis",
          fontFamily: "var(--font-mono)",
        }}
      >
        {edge.explore && (
          // Injected by forced exploration rather than proposed by the sampler.
          <span style={{ color: OK, marginRight: "0.25rem" }} title="explore candidate">
            ⚑
          </span>
        )}
        {edge.label || "pass"}
      </span>

      {canForce ? (
        <span
          className="an-act"
          onClick={(e) => {
            e.stopPropagation();
            actions.force(rowKey);
          }}
          title="force one simulation through this turn, PUCT below it; counted as a forced visit"
          style={{ cursor: "pointer", color: FORCED, userSelect: "none", textAlign: "center" }}
        >
          +1
        </span>
      ) : (
        <span />
      )}

      {/* Commit the turn to the real game and re-root the analysis here.
          Only offered at the root: a deeper turn is legal in the variation but
          not in the position the game is actually in, so playing it would need
          every turn above it played first — which is what walking the line and
          playing from there already does, one step at a time. */}
      {canCommit ? (
        <span
          className="an-act"
          onClick={(e) => {
            e.stopPropagation();
            actions.commit(rowKey);
          }}
          title="play this turn on the board and re-analyse from there"
          style={{ cursor: "pointer", color: OK, userSelect: "none", textAlign: "center" }}
        >
          ▶
        </span>
      ) : (
        <span />
      )}
    </div>
  );
});

export interface AnalysisTreeProps {
  nodes: AnalyzeNode[];
  chosen?: number;
  sort: SortKey;
  /** Keys from `expandKey`: by child node, so they survive a node's
   *  candidates being re-sorted. */
  expanded: Set<string>;
  onToggle: (key: string) => void;
  /** The sequence of turn encodings from the root down to the clicked edge. */
  onPlay: (line: Uint8Array[], labels: string[]) => void;
  /** Commit a root candidate to the real game. Absent when the tree is a
   *  record of a search that already happened — a recorded game has no move to
   *  make, and a no-op here would leave a live-looking button that does
   *  nothing. */
  onCommit?: (turn: Uint8Array, label?: string) => void;
  /** Force one simulation down the line to an edge. Absent without a session. */
  onForce?: (line: Uint8Array[]) => void;
  maxDepth: number;
  /** The line currently on the board, so its row can be marked. */
  shown?: Uint8Array[];
  priorColumn?: PriorColumn;
  /** Case-insensitive substring filter on turn labels. A row is kept when it
   *  matches or leads (through opened rows) to one that does. */
  filter?: string;
  /** Edges pruned / dead in the search, by `edgeKey(nodeIdx, ei)`. */
  deadEdges?: Set<string>;
  /** Hide dead edges (and everything under them) instead of dimming them. */
  hideDead?: boolean;
}

function AnalysisTreeImpl({
  nodes,
  chosen,
  sort,
  expanded,
  onToggle,
  onPlay,
  onCommit,
  onForce,
  maxDepth,
  shown,
  priorColumn = DEFAULT_PRIOR_COLUMN,
  filter,
  deadEdges,
  hideDead = false,
}: AnalysisTreeProps) {
  // Per-row data the clicks need, rebuilt each render; read through a ref by
  // the stable `actions` object so memoized rows never hold stale lines.
  const linesRef = useRef(new Map<string, { line: Uint8Array[]; labels: string[]; turn: Uint8Array; label: string }>());
  const cbRef = useRef({ onToggle, onPlay, onCommit, onForce });
  cbRef.current = { onToggle, onPlay, onCommit, onForce };
  const actions = useMemo<RowActions>(
    () => ({
      toggle: (k) => cbRef.current.onToggle(k),
      play: (k) => {
        const r = linesRef.current.get(k);
        if (r) cbRef.current.onPlay(r.line, r.labels);
      },
      commit: (k) => {
        const r = linesRef.current.get(k);
        if (r) cbRef.current.onCommit?.(r.turn, r.label);
      },
      force: (k) => {
        const r = linesRef.current.get(k);
        if (r) cbRef.current.onForce?.(r.line);
      },
    }),
    [],
  );

  if (nodes.length === 0) return null;

  const needle = filter?.trim().toLowerCase() ?? "";
  const lines = new Map<string, { line: Uint8Array[]; labels: string[]; turn: Uint8Array; label: string }>();
  let hiddenDead = 0;

  const walk = (nodeIdx: number, depth: number, line: Uint8Array[], labels: string[]): ReactNode[] => {
    if (depth > maxDepth) return [];
    const node = nodes[nodeIdx];
    if (!node) return [];
    const out: ReactNode[] = [];
    // Every candidate the node holds, visited or not: a node whose visits all
    // went to one child looks like a node with one child otherwise.
    const listed = sortEdges(node.edges, sort);
    // Per node, not per tree: each node's candidate set has its own arbitrary
    // offset, so a shift shared across depths would compare incomparable scales.
    let energyRef = -Infinity;
    let chosenTotal = 0;
    for (const e of node.edges) {
      if (Number.isFinite(e.energy) && e.energy > energyRef) energyRef = e.energy;
      chosenTotal += chosenVisits(e);
    }
    for (const [edge, ei] of listed) {
      const dead = !!deadEdges?.has(edgeKey(nodeIdx, ei));
      if (dead && hideDead) {
        hiddenDead++;
        continue;
      }
      const key = expandKey(edge, nodeIdx, ei);
      const isOpen = expanded.has(key);
      const label = edge.label || "pass";
      const nextLine = [...line, edge.turn];
      const nextLabels = [...labels, label];
      const below = isOpen && edge.child !== undefined ? walk(edge.child, depth + 1, nextLine, nextLabels) : [];
      if (needle && !label.toLowerCase().includes(needle) && below.length === 0) continue;
      lines.set(key, { line: nextLine, labels: nextLabels, turn: edge.turn, label });
      out.push(
        <EdgeRow
          key={key}
          rowKey={key}
          edge={edge}
          energyRef={energyRef}
          chosenTotal={chosenTotal}
          depth={depth}
          chosen={depth === 0 && chosen !== undefined && ei === chosen}
          expanded={isOpen}
          canCommit={depth === 0 && !!onCommit}
          canForce={!!onForce}
          path={nextLabels.join("  →  ")}
          onBoard={!!shown && sameLine(nextLine, shown)}
          dead={dead}
          actions={actions}
        />,
      );
      out.push(...below);
    }
    return out;
  };

  const rows = walk(0, 0, [], []);
  linesRef.current = lines;

  return (
    <PriorColumnContext.Provider value={priorColumn}>
      <div role="table" aria-label="search tree" style={{ color: FG }}>
        <style>{ROW_CSS}</style>
        <div
          role="row"
          style={{
            display: "grid",
            gridTemplateColumns: COLUMNS,
            gap: "0.35rem",
            padding: "0.2rem 0.25rem",
            fontSize: "0.68rem",
            fontWeight: 600,
            color: "var(--text-dark-muted, #9aa4b2)",
            textTransform: "uppercase",
            letterSpacing: "0.04em",
            borderBottom: "1px solid var(--border-dark, #323946)",
          }}
        >
          <span />
          <span title="visits PUCT chose">visits</span>
          <span title="visits an exploration floor forced">forced</span>
          <span title="sampler draws that produced this turn">draws</span>
          <span title={priorColumn.title}>{priorColumn.header}</span>
          <span>energy</span>
          <span title="the value head where the turn leads, before any search below it">net</span>
          <span title="the search's mean value over the turn's visits">search</span>
          <span title="search surprise: Q − net (how far the search moved from the value head)">Δ</span>
          <span>turn</span>
          <span title="force one simulation through the turn">force</span>
          <span title="play a root turn on the board">play</span>
        </div>
        <div style={{ maxHeight: "26rem", overflowY: "auto" }}>{rows}</div>
        {rows.length === 0 && (
          <div style={{ padding: "0.5rem", color: "var(--text-dark-muted, #9aa4b2)", fontSize: "0.8rem" }}>
            {needle ? `No turn matches “${filter}”.` : "No visited candidates — raise the simulation budget."}
          </div>
        )}
        {hiddenDead > 0 && (
          <div style={{ padding: "0.25rem 0.5rem", color: "var(--text-dark-muted, #9aa4b2)", fontSize: "0.72rem" }}>
            {hiddenDead} dead edge{hiddenDead === 1 ? "" : "s"} hidden
          </div>
        )}
      </div>
    </PriorColumnContext.Provider>
  );
}

/** The search tree as rows. Memoized: the live board re-renders on hover and
 *  on every clock tick, and the tree only changes with its own props. */
export const AnalysisTree = memo(AnalysisTreeImpl);

/** The KR-PUCT influence matrix for one node.
 *
 * Row `i` is what candidate `i` sees when selection scores it: `Q̂(i)` and
 * `N̂(i)` are sums over the whole set weighted by this row, so a row that is
 * bright away from the diagonal is a candidate being judged largely on its
 * neighbours' evidence rather than its own. The diagonal is 1 by construction
 * and carries no information — it is drawn only so the axes are readable.
 *
 * Empty when `kernel_sigma = 0`, which is the search self-play and eval run;
 * there the matrix is the identity and every candidate is scored alone.
 */
export function KernelMatrix({
  node,
  order,
  max = 24,
}: {
  node: AnalyzeNode;
  /** Edge indices in display order, so the axes match the tree above. */
  order: number[];
  /** Largest number of candidates drawn (default 24): k² cells get slow and unreadable. */
  max?: number;
}) {
  const k = node.edges.length;
  if (node.kernel.length !== k * k || k === 0) return null;

  // A 40x40 grid of 8px cells is unreadable and slow; the tail of the
  // candidate list is also the part with the least influence on anything.
  const idx = order.slice(0, Math.max(1, Number.isFinite(max) ? max : 24));
  const clipped = order.length - idx.length;
  const cell = idx.length > 16 ? 13 : 17;

  // Off-diagonal mass per row: how much of this candidate's score is borrowed.
  // This is the number the matrix exists to communicate, so state it directly
  // rather than leaving it to be eyeballed off the colours.
  const borrowed = idx.map((i) => {
    let s = 0;
    for (let j = 0; j < k; j++) if (j !== i) s += node.kernel[i * k + j];
    return s;
  });
  const worst = borrowed.reduce((m, x) => Math.max(m, x), 0);

  return (
    <div style={{ marginBottom: "0.5rem" }}>
      <div
        style={{
          color: "var(--text-dark-muted, #9aa4b2)",
          fontSize: "0.7rem",
          fontWeight: 600,
          textTransform: "uppercase",
          letterSpacing: "0.04em",
          marginBottom: "0.25rem",
        }}
      >
        kernel influence
        <span style={{ textTransform: "none", letterSpacing: 0, fontWeight: 400 }}>
          {" "}— row i borrows column j; max off-diagonal {worst.toFixed(2)}
        </span>
      </div>
      <div style={{ display: "flex", gap: "0.4rem", alignItems: "flex-start", overflowX: "auto" }}>
        <div style={{ display: "grid", gridTemplateColumns: `repeat(${idx.length}, ${cell}px)` }}>
          {idx.map((i, ri) =>
            idx.map((j, ci) => {
              const w = node.kernel[i * k + j];
              const diag = ri === ci;
              return (
                <div
                  key={`${ri}:${ci}`}
                  title={`row ${ri} (${node.edges[i].label || "pass"})\ncol ${ci} (${node.edges[j].label || "pass"})\nweight ${w.toFixed(3)}`}
                  style={{
                    width: cell,
                    height: cell,
                    background: diag
                      ? "rgba(224,167,44,0.45)"
                      : `rgba(90,170,220,${(w * 0.95).toFixed(3)})`,
                    outline: "1px solid #2b313c",
                    outlineOffset: -1,
                  }}
                />
              );
            }),
          )}
        </div>
        {/* Per-row borrowed mass, as a bar beside its row. */}
        <div style={{ display: "grid", gridTemplateRows: `repeat(${idx.length}, ${cell}px)` }}>
          {borrowed.map((b, ri) => (
            <div key={ri} style={{ display: "flex", alignItems: "center", height: cell }}>
              <div
                style={{
                  width: `${worst > 0 ? (b / worst) * 42 : 0}px`,
                  height: cell - 5,
                  background: "rgba(138,127,176,0.8)",
                }}
              />
            </div>
          ))}
        </div>
      </div>
      {clipped > 0 && (
        <div style={{ color: "var(--text-dark-muted, #9aa4b2)", fontSize: "0.7rem", marginTop: "0.2rem" }}>
          showing the top {idx.length} of {order.length} candidates
        </div>
      )}
    </div>
  );
}
