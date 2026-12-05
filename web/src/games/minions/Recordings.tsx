/** Replay viewer for matches recorded by `eval-match --record-file`.
 *
 * Deliberately engine-free. The recording carries the same `GameState.payload`
 * bytes `boardModel.ts` decodes at runtime (7×7 or 10×10), rendered through
 * the shared `TurnBoard`, `EconomyHud`, `TurnBreakdownCard` and `AnalysisTree`.
 *
 * Produce a recording with:
 *   minions-engine eval-match --a <dir> --b <dir> --games 80 \
 *     --record-file web/public/recordings/<name>.json
 * then add it to web/public/recordings/index.json.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { create } from "@bufbuild/protobuf";
import {
  GameId,
  GameStateSchema,
  Outcome,
  type GameState,
} from "../../gen/playground/game/game_pb";
import {
  AnalyzeEdgeSchema,
  AnalyzeNodeSchema,
  type AnalyzeNode,
} from "../../gen/playground/engine/engine_pb";
import { useShortcuts } from "../../lib/shortcuts";
import { getUrlParam, setUrlParams } from "../../lib/urlState";
import { hexToBytes, tryDecodeBoard, type DecodedBoard } from "./boardModel";
import { diffPositions } from "./diff";
import { TurnBreakdownCard, VariantBadge } from "./InspectorHud";
import { TurnBoard } from "./TurnBoard";
import { marksOf } from "./turnLabels";
import { SIDE_FILL, SIDE_NAME } from "./units";
import { AnalysisTree, type SortKey } from "./Analysis";
import { MoveList } from "./MoveList";
import * as H from "./history";

// ── the on-disk record (crates/games/minions/src/eval.rs) ────────────────────

/** One root candidate, as `--record-search` wrote it. */
interface RootEdge {
  label: string;
  visits: number;
  forced: number;
  draws: number;
  explore: boolean;
  prior: number;
  energy: number;
  value: number | null;
  prior_value: number | null;
  /** The turn actually played. */
  chosen: boolean;
}

interface RootSearch {
  /** Which seat searched, "a" or "b" — the two may use different settings. */
  mover: string;
  total_visits: number;
  /** The search's value for the position, from the mover's seat (in [-1, 1]). */
  value: number | null;
  /** The value head alone, before any search. */
  nn_value: number | null;
  /** Top candidates by visits, truncated by `TOP_K` in eval.rs. */
  edges: RootEdge[];
}

interface GameRecord {
  game: number;
  bid: number;
  a_first: boolean;
  turns: number;
  /** From A's seat. */
  result: "a" | "b" | "draw";
  /** Index 0 is the opening; each later entry is the position after one turn. */
  states: string[];
  /** Present only with `--record-search`. Index `k` is the search run *at*
   *  `states[k]`, which chose the turn leading to `states[k + 1]`. */
  search?: RootSearch[];
}

interface MatchRecord {
  games: number;
  a_wins: number;
  b_wins: number;
  draws: number;
  a_score: number;
  a_label: string;
  b_label: string;
  records: GameRecord[];
}

interface IndexEntry {
  file: string;
  label: string;
  note?: string;
}

// ── helpers ──────────────────────────────────────────────────────────────────

const isAbortError = (e: unknown): boolean =>
  (e instanceof DOMException && e.name === "AbortError") ||
  (e instanceof Error && e.name === "AbortError");

const fmtVal = (v: number | null | undefined, d = 3) =>
  v == null || !Number.isFinite(v) ? "—" : v.toFixed(d);

function readInitialInt(key: string): number | null {
  const raw = getUrlParam(key);
  if (raw === null || raw === "") return null;
  const n = Number(raw);
  return Number.isInteger(n) && n >= 0 ? n : null;
}

/** The proto outcome for a finished game, from A's seat plus who moved first. */
function terminalOutcome(r: GameRecord): Outcome {
  if (r.result === "draw") return Outcome.DRAW;
  const aWon = r.result === "a";
  return aWon === r.a_first ? Outcome.FIRST_WINS : Outcome.SECOND_WINS;
}

function mkState(hex: string, outcome: Outcome): GameState {
  return create(GameStateSchema, {
    gameId: GameId.MINIONS,
    payload: hexToBytes(hex),
    outcome,
  });
}

/** Whose turn a position is, read off the payload at runtime (7×7 or 10×10). */
const turnInfo: H.TurnInfo = (st) => {
  const d = tryDecodeBoard(st.payload);
  return d ? { turn: d.turn, side: d.side, postResetSameTurn: d.postResetSameTurn } : { turn: 0, side: 0 };
};

interface BuiltGame {
  hist: H.History;
  /** History node id -> state index in `game.states`. */
  stateOf: Map<number, number>;
  /** State index -> History node id. */
  nodeOfState: number[];
  /** Decoded board per state index. */
  decoded: (DecodedBoard | null)[];
}

/** Build History synchronously (called in useMemo to avoid 1-render flicker). */
function buildHistory(r: GameRecord): BuiltGame | null {
  if (!r.states || r.states.length === 0) return null;
  const last = r.states.length - 1;
  const states = r.states.map((hx, k) =>
    mkState(hx, k === last ? terminalOutcome(r) : Outcome.IN_PROGRESS),
  );
  const decoded = states.map((s) => tryDecodeBoard(s.payload));
  let h = H.newHistory(states[0]);
  const stateOf = new Map<number, number>([[h.root, 0]]);
  const nodeOfState: number[] = [h.root];
  for (let k = 1; k < states.length; k++) {
    const mv = new Uint8Array([k & 0xff, (k >> 8) & 0xff]);
    // Label with the turn played *from* (states[k - 1]), matching MoveList's left column!
    const fromTurn = decoded[k - 1]?.turn ?? k - 1;
    const chosenLabel = r.search?.[k - 1]?.edges.find((e) => e.chosen)?.label;
    const chipLabel = chosenLabel ? `turn ${fromTurn} · ${chosenLabel}` : `turn ${fromTurn}`;
    h = H.push(h, mv, states[k], "turn", chipLabel);
    stateOf.set(h.current, k);
    nodeOfState.push(h.current);
  }
  return { hist: { ...h, current: h.root }, stateOf, nodeOfState, decoded };
}

// ── eval trajectory sparkline ────────────────────────────────────────────────

function EvalTrajectory({
  search,
  decoded,
  currentIdx,
  onSelect,
}: {
  search: RootSearch[];
  decoded: (DecodedBoard | null)[];
  currentIdx: number;
  onSelect: (k: number) => void;
}) {
  const points = useMemo(() => {
    const out: { k: number; turn: number; side: number; yv: number; raw: number; mover: string }[] = [];
    for (let k = 0; k < search.length; k++) {
      const rs = search[k];
      const d = decoded[k];
      if (!rs || rs.value == null || !Number.isFinite(rs.value) || !d) continue;
      // Convert mover's [-1, 1] evaluation to Yellow's POV (+1 = Yellow, -1 = Blue).
      const yv = Math.max(-1, Math.min(1, d.side === 0 ? rs.value : -rs.value));
      out.push({ k, turn: d.turn, side: d.side, yv, raw: rs.value, mover: rs.mover.toUpperCase() });
    }
    return out;
  }, [search, decoded]);

  if (points.length === 0) return null;

  const width = 520;
  const height = 74;
  const padX = 12;
  const padY = 10;
  const maxK = Math.max(1, search.length - 1);
  const xOf = (k: number) => padX + (k / maxK) * (width - 2 * padX);
  const yOf = (yv: number) => height / 2 - yv * (height / 2 - padY);
  const midY = height / 2;

  const polyPts = points.map((p) => `${xOf(p.k).toFixed(1)},${yOf(p.yv).toFixed(1)}`).join(" ");
  const clampedCur = Math.max(0, Math.min(search.length - 1, currentIdx));
  const curPoint = points.find((p) => p.k === currentIdx);

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const frac = Math.max(0, Math.min(1, (relX - padX) / Math.max(1, width - 2 * padX)));
    const targetK = Math.round(frac * maxK);
    onSelect(targetK);
  };

  return (
    <div className="panel-card" style={{ padding: "0.55rem 0.75rem" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.5rem",
          marginBottom: 4,
          fontSize: "0.78rem",
        }}
      >
        <strong>Eval trajectory (Yellow POV)</strong>
        <span style={{ color: "var(--text-muted)", fontVariantNumeric: "tabular-nums" }}>
          {curPoint ? (
            <>
              T{curPoint.turn} ({SIDE_NAME[curPoint.side]} / seat {curPoint.mover}):{" "}
              <strong style={{ color: curPoint.yv >= 0 ? SIDE_FILL[0] : SIDE_FILL[1] }}>
                {curPoint.yv >= 0 ? "+" : ""}
                {curPoint.yv.toFixed(3)}
              </strong>
            </>
          ) : (
            "Click curve to jump to any turn"
          )}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        height={height}
        style={{ display: "block", cursor: "pointer", background: "#1b1f26", borderRadius: 6 }}
        onClick={handleClick}
        role="img"
        aria-label="Evaluation trajectory from Yellow's perspective"
      >
        {/* Subtle Yellow / Blue territory shading */}
        <rect x={0} y={0} width={width} height={midY} fill="rgba(234, 179, 8, 0.06)" />
        <rect x={0} y={midY} width={width} height={midY} fill="rgba(59, 130, 246, 0.07)" />
        <line x1={padX} x2={width - padX} y1={midY} y2={midY} stroke="#64748b" strokeWidth={1} strokeDasharray="3 3" />
        <text x={padX + 2} y={padY + 2} fontSize={8} fill={SIDE_FILL[0]} opacity={0.85}>
          +1 Yellow
        </text>
        <text x={padX + 2} y={height - 3} fontSize={8} fill={SIDE_FILL[1]} opacity={0.9}>
          −1 Blue
        </text>

        {/* Active turn vertical cursor */}
        {currentIdx < search.length && (
          <line
            x1={xOf(clampedCur)}
            x2={xOf(clampedCur)}
            y1={2}
            y2={height - 2}
            stroke="#e6ebf2"
            strokeWidth={1.5}
            strokeOpacity={0.7}
          />
        )}

        <polyline
          points={polyPts}
          fill="none"
          stroke="#e6ebf2"
          strokeWidth={1.75}
          strokeLinejoin="round"
          strokeLinecap="round"
        />

        {points.map((p) => {
          const active = p.k === currentIdx;
          const color = p.yv >= 0 ? SIDE_FILL[0] : SIDE_FILL[1];
          return (
            <circle
              key={p.k}
              cx={xOf(p.k)}
              cy={yOf(p.yv)}
              r={active ? 4.2 : 2.3}
              fill={color}
              stroke={active ? "#ffffff" : "#1b1f26"}
              strokeWidth={active ? 1.5 : 0.7}
              onClick={(e) => {
                e.stopPropagation();
                onSelect(p.k);
              }}
            >
              <title>{`State #${p.k} · Turn ${p.turn} (${SIDE_NAME[p.side]}, seat ${p.mover}) · Yellow POV ${p.yv >= 0 ? "+" : ""}${p.yv.toFixed(3)}`}</title>
            </circle>
          );
        })}
      </svg>
    </div>
  );
}

// ── search → AnalysisTree ────────────────────────────────────────────────────

const NO_EXPAND: Set<string> = new Set();

function toAnalysis(rs: RootSearch): { nodes: AnalyzeNode[]; chosen?: number } {
  const edges = rs.edges.map((e, i) =>
    create(AnalyzeEdgeSchema, {
      turn: new Uint8Array([i & 0xff, (i >> 8) & 0xff]),
      prior: e.prior,
      energy: e.energy,
      visits: e.visits,
      value: e.value ?? undefined,
      explore: e.explore,
      forced: e.forced,
      label: e.label,
      draws: e.draws,
      priorValue: e.prior_value ?? undefined,
      manual: false,
    }),
  );
  const node = create(AnalyzeNodeSchema, {
    totalVisits: rs.total_visits,
    value: rs.value ?? 0,
    terminal: false,
    termValue: 0,
    edges,
    kernel: [],
    priorValue: rs.nn_value ?? undefined,
  });
  const chosen = rs.edges.findIndex((e) => e.chosen);
  return { nodes: [node], chosen: chosen < 0 ? undefined : chosen };
}

function SearchPanel({
  rs,
  sort,
  onSort,
  previewLine,
  onPreview,
  onClearPreview,
}: {
  rs: RootSearch;
  sort: SortKey;
  onSort: (k: SortKey) => void;
  previewLine: Uint8Array[] | undefined;
  onPreview: (line: Uint8Array[], labels: string[]) => void;
  onClearPreview: () => void;
}) {
  const { nodes, chosen } = useMemo(() => toAnalysis(rs), [rs]);
  return (
    <div className="panel-dark" style={{ marginTop: "0.75rem", padding: "0.7rem 0.85rem" }}>
      <div
        style={{
          display: "flex",
          gap: "0.85rem",
          alignItems: "center",
          justifyContent: "space-between",
          flexWrap: "wrap",
          marginBottom: "0.45rem",
        }}
      >
        <div style={{ display: "flex", gap: "0.65rem", alignItems: "center", flexWrap: "wrap" }}>
          <strong style={{ fontSize: "0.9rem" }}>Search at this position</strong>
          <span className="badge badge--accent">seat {rs.mover.toUpperCase()}</span>
          <span style={{ fontSize: "0.82rem", color: "var(--text-dark-muted)" }}>
            {rs.total_visits.toLocaleString()} visits · search {fmtVal(rs.value)} · net {fmtVal(rs.nn_value)}
          </span>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
          {previewLine && previewLine.length > 0 && (
            <button type="button" className="btn btn--sm btn--subtle" onClick={onClearPreview}>
              Clear preview (Esc)
            </button>
          )}
          <label style={{ fontSize: "0.8rem", color: "var(--text-dark-muted)", display: "inline-flex", gap: 6, alignItems: "center" }}>
            Sort
            <select value={sort} onChange={(e) => onSort(e.target.value as SortKey)}>
              <option value="visits">visits</option>
              <option value="prior">prior</option>
              <option value="value">value</option>
            </select>
          </label>
        </div>
      </div>
      <div style={{ fontSize: "0.74rem", color: "var(--text-dark-muted)", marginBottom: "0.35rem" }}>
        Click any candidate row to preview its moves and breakdown on the board.
      </div>
      <AnalysisTree
        nodes={nodes}
        chosen={chosen}
        sort={sort}
        expanded={NO_EXPAND}
        onToggle={() => {}}
        onPlay={onPreview}
        shown={previewLine}
        maxDepth={0}
      />
    </div>
  );
}

// ── view ─────────────────────────────────────────────────────────────────────

const SIDE_FILL_MUTABLE: string[] = [...SIDE_FILL];

export function Recordings({ onBack }: { onBack: () => void }) {
  const initFile = useRef<string | null>(getUrlParam("file"));
  const initGame = useRef<number | null>(readInitialInt("game"));
  const initTurn = useRef<number | null>(readInitialInt("turn"));

  const [index, setIndex] = useState<IndexEntry[] | null>(null);
  const [file, setFile] = useState<string | null>(initFile.current);
  const [match, setMatch] = useState<MatchRecord | null>(null);
  const [gameIdx, setGameIdx] = useState<number>(initGame.current ?? 0);
  const [stateIdx, setStateIdx] = useState<number>(initTurn.current ?? 0);
  const [sort, setSort] = useState<SortKey>("visits");
  const [preview, setPreview] = useState<{ line: Uint8Array[]; label: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  const firstFileEffect = useRef(true);

  // 1. Fetch recordings index (with AbortController).
  useEffect(() => {
    const ac = new AbortController();
    setError(null);
    (async () => {
      try {
        const r = await fetch("/recordings/index.json", { signal: ac.signal });
        if (!r.ok) throw new Error(`index.json: ${r.status}`);
        const idx = (await r.json()) as IndexEntry[];
        if (ac.signal.aborted) return;
        setIndex(idx);
        setFile((cur) => {
          if (cur && idx.some((e) => e.file === cur)) return cur;
          return idx[0]?.file ?? null;
        });
      } catch (e) {
        if (!isAbortError(e)) setError((e as Error).message);
      }
    })();
    return () => ac.abort();
  }, [reloadTick]);

  // 2. Fetch selected match file (with AbortController, clears error on retry).
  useEffect(() => {
    if (file == null) return;
    const ac = new AbortController();
    setError(null);
    (async () => {
      try {
        const r = await fetch(`/recordings/${encodeURIComponent(file)}`, { signal: ac.signal });
        if (!r.ok) throw new Error(`${file}: ${r.status}`);
        const m = (await r.json()) as MatchRecord;
        if (ac.signal.aborted) return;
        setMatch(m);
        if (firstFileEffect.current) {
          firstFileEffect.current = false;
          const clampedGame =
            m.records.length > 0 ? Math.max(0, Math.min(m.records.length - 1, initGame.current ?? 0)) : 0;
          setGameIdx(clampedGame);
          const maxSt = Math.max(0, (m.records[clampedGame]?.states.length ?? 1) - 1);
          setStateIdx(Math.max(0, Math.min(maxSt, initTurn.current ?? 0)));
        } else {
          setGameIdx(0);
          setStateIdx(0);
        }
        setPreview(null);
      } catch (e) {
        if (!isAbortError(e)) {
          setMatch(null);
          setError((e as Error).message);
        }
      }
    })();
    return () => ac.abort();
  }, [file, reloadTick]);

  const safeGameIdx = match && match.records.length > 0 ? Math.max(0, Math.min(match.records.length - 1, gameIdx)) : 0;
  const game = match?.records[safeGameIdx] ?? null;

  // Compute history & stateOf synchronously in useMemo (eliminates 1-render flicker!).
  const built = useMemo(() => (game ? buildHistory(game) : null), [game]);
  const maxStateIdx = built ? built.nodeOfState.length - 1 : 0;
  const safeStateIdx = Math.max(0, Math.min(maxStateIdx, stateIdx));

  // Clear preview whenever game or turn changes.
  useEffect(() => {
    setPreview(null);
  }, [game, safeStateIdx]);

  // Sync file, game, turn to URL (replaceState) once the match is loaded so deep-link params never flicker.
  useEffect(() => {
    if (!match) return;
    setUrlParams(
      {
        file: file ?? null,
        game: safeGameIdx,
        turn: safeStateIdx,
      },
      { replace: true },
    );
  }, [file, match, safeGameIdx, safeStateIdx]);

  const histWithCurrent = useMemo(() => {
    if (!built) return null;
    const curId = built.nodeOfState[safeStateIdx] ?? built.hist.root;
    return { ...built.hist, current: curId };
  }, [built, safeStateIdx]);

  const cur = histWithCurrent ? H.node(histWithCurrent, histWithCurrent.current) : undefined;
  const curBoard = built ? built.decoded[safeStateIdx] ?? null : null;
  const prevBoard = built && safeStateIdx > 0 ? built.decoded[safeStateIdx - 1] ?? null : null;
  const nextBoard = built && safeStateIdx + 1 < built.decoded.length ? built.decoded[safeStateIdx + 1] ?? null : null;

  // Search run *at* this position (choosing the turn leading to states[k + 1]).
  const search = game?.search?.[safeStateIdx];
  const prevSearch = safeStateIdx > 0 ? game?.search?.[safeStateIdx - 1] : undefined;
  const chosenEdge = search?.edges.find((e) => e.chosen);
  const prevChosenEdge = prevSearch?.edges.find((e) => e.chosen);

  const stepDiff = useMemo(() => {
    if (!prevBoard || !curBoard) return null;
    const m = prevChosenEdge?.label ? marksOf(prevChosenEdge.label, prevBoard.n) : undefined;
    return diffPositions(prevBoard, curBoard, m);
  }, [prevBoard, curBoard, prevChosenEdge]);

  const outgoingDiff = useMemo(() => {
    if (!curBoard || !nextBoard) return null;
    const m = chosenEdge?.label ? marksOf(chosenEdge.label, curBoard.n) : undefined;
    return diffPositions(curBoard, nextBoard, m);
  }, [curBoard, nextBoard, chosenEdge]);

  const gotoNode = useCallback(
    (id: number) => {
      if (!built) return;
      const k = built.stateOf.get(id);
      if (k !== undefined) setStateIdx(k);
    },
    [built],
  );

  const stepTurn = useCallback(
    (dir: -1 | 1) => {
      if (!built) return;
      setStateIdx((k) => Math.max(0, Math.min(built.nodeOfState.length - 1, k + dir)));
    },
    [built],
  );

  const stepGame = useCallback(
    (dir: -1 | 1) => {
      if (!match || match.records.length === 0) return;
      setGameIdx((g) => Math.max(0, Math.min(match.records.length - 1, g + dir)));
      setStateIdx(0);
    },
    [match],
  );

  const handlePreview = useCallback((line: Uint8Array[], labels: string[]) => {
    const lbl = labels[labels.length - 1] ?? "";
    setPreview((prev) => (prev && prev.label === lbl ? null : { line, label: lbl }));
  }, []);

  // Unified keyboard shortcuts (group "Recordings", guarded by isEditableTarget).
  useShortcuts([
    {
      key: "ArrowLeft",
      description: "Previous turn",
      group: "Recordings",
      when: Boolean(built && built.nodeOfState.length > 0),
      handler: () => stepTurn(-1),
    },
    {
      key: "ArrowRight",
      description: "Next turn",
      group: "Recordings",
      when: Boolean(built && built.nodeOfState.length > 0),
      handler: () => stepTurn(1),
    },
    {
      key: "Home",
      description: "Jump to opening position",
      group: "Recordings",
      when: Boolean(built && built.nodeOfState.length > 0),
      handler: () => setStateIdx(0),
    },
    {
      key: "End",
      description: "Jump to final position",
      group: "Recordings",
      when: Boolean(built && built.nodeOfState.length > 0),
      handler: () => setStateIdx(maxStateIdx),
    },
    {
      key: "[",
      description: "Previous game",
      group: "Recordings",
      when: Boolean(match && match.records.length > 1),
      handler: () => stepGame(-1),
    },
    {
      key: "]",
      description: "Next game",
      group: "Recordings",
      when: Boolean(match && match.records.length > 1),
      handler: () => stepGame(1),
    },
    {
      key: "Escape",
      description: "Clear previewed search candidate",
      group: "Recordings",
      when: preview !== null,
      handler: () => setPreview(null),
    },
  ]);

  const entryNote = index?.find((e) => e.file === file)?.note;

  return (
    <>
      <div className="view-header">
        <div className="view-header-left">
          <button type="button" className="btn btn--sm" onClick={onBack}>
            ← Menu
          </button>
          <h1 style={{ margin: 0, fontSize: "1.45rem" }}>Recorded matches</h1>
          <VariantBadge boardN={curBoard?.n ?? null} mode="recording" />
        </div>
        <div className="view-header-right">
          <button type="button" className="btn btn--sm" onClick={() => setReloadTick((x) => x + 1)}>
            Reload
          </button>
        </div>
      </div>

      {error && (
        <div className="error-banner" role="alert" style={{ marginBottom: "0.75rem" }}>
          <span aria-hidden>⚠</span>
          <span>
            {error}. Record one with <code>eval-match --record-file web/public/recordings/&lt;name&gt;.json</code>,
            then list it in <code>web/public/recordings/index.json</code>.
          </span>
        </div>
      )}

      {index && index.length === 0 && !error && (
        <div className="empty-state">No recorded matches found in <code>/recordings/index.json</code>.</div>
      )}

      {index && index.length > 0 && (
        <div
          className="panel-card"
          style={{
            display: "flex",
            gap: "0.75rem 1.25rem",
            alignItems: "center",
            flexWrap: "wrap",
            padding: "0.65rem 0.9rem",
            marginBottom: "0.85rem",
            fontSize: "0.86rem",
          }}
        >
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span style={{ color: "var(--text-muted)" }}>Match</span>
            <select value={file ?? ""} onChange={(e) => setFile(e.target.value)}>
              {index.map((e) => (
                <option key={e.file} value={e.file}>
                  {e.label}
                </option>
              ))}
            </select>
          </label>
          {match && (
            <span style={{ color: "var(--text-muted)" }}>
              A <strong style={{ color: "var(--text)" }}>{match.a_label}</strong> {match.a_wins} — {match.b_wins}{" "}
              <strong style={{ color: "var(--text)" }}>{match.b_label}</strong> B
              {match.draws > 0 && ` (${match.draws} drawn)`} · A scored <strong>{match.a_score.toFixed(3)}</strong>
            </span>
          )}
          {entryNote && <span style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>{entryNote}</span>}
        </div>
      )}

      {match && game && (
        <>
          <div
            style={{
              display: "flex",
              gap: "0.75rem 1rem",
              alignItems: "center",
              marginBottom: "0.85rem",
              flexWrap: "wrap",
              fontSize: "0.86rem",
            }}
          >
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span style={{ color: "var(--text-muted)" }}>Game</span>
              <select
                value={safeGameIdx}
                onChange={(e) => {
                  setGameIdx(Number(e.target.value));
                  setStateIdx(0);
                }}
              >
                {match.records.map((r, i) => (
                  <option key={r.game} value={i}>
                    #{r.game} — {r.result === "draw" ? "drawn" : `${r.result.toUpperCase()} won`} in {r.turns} turns
                  </option>
                ))}
              </select>
            </label>
            <span className="badge badge--muted">handicap {game.bid}</span>
            <span className="badge badge--muted">{game.a_first ? "A" : "B"} had yellow</span>
            <span style={{ display: "inline-flex", gap: "0.25rem", alignItems: "center" }}>
              <button
                type="button"
                className="btn btn--sm"
                disabled={safeStateIdx <= 0}
                onClick={() => setStateIdx(0)}
                title="Opening (Home)"
              >
                ⟪
              </button>
              <button
                type="button"
                className="btn btn--sm"
                disabled={safeStateIdx <= 0}
                onClick={() => stepTurn(-1)}
                title="Previous turn (←)"
              >
                ←
              </button>
              <span style={{ fontSize: "0.8rem", color: "var(--text-muted)", padding: "0 0.35rem", fontVariantNumeric: "tabular-nums" }}>
                {safeStateIdx} / {maxStateIdx}
              </span>
              <button
                type="button"
                className="btn btn--sm"
                disabled={safeStateIdx >= maxStateIdx}
                onClick={() => stepTurn(1)}
                title="Next turn (→)"
              >
                →
              </button>
              <button
                type="button"
                className="btn btn--sm"
                disabled={safeStateIdx >= maxStateIdx}
                onClick={() => setStateIdx(maxStateIdx)}
                title="Final position (End)"
              >
                ⟫
              </button>
            </span>
            <span style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
              <span className="kbd">←</span>/<span className="kbd">→</span> turn ·{" "}
              <span className="kbd">[</span>/<span className="kbd">]</span> game
            </span>
          </div>

          <div className="minions-grid">
            <div className="sticky-col" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {cur && (
                <TurnBoard
                  pos={curBoard ?? cur.state.payload}
                  prevPos={prevBoard}
                  label={chosenEdge?.label}
                  hl={preview?.label}
                  interactive
                  showHud
                  showControls
                  title={
                    preview
                      ? `Previewing: ${preview.label}`
                      : chosenEdge?.label
                        ? "Position · played turn drawn (diff vs previous)"
                        : safeStateIdx > 0
                          ? "Position (diff vs previous turn)"
                          : "Opening position"
                  }
                  maxWidth={440}
                />
              )}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem", minWidth: 0 }}>
              {game.search && built && (
                <EvalTrajectory
                  search={game.search}
                  decoded={built.decoded}
                  currentIdx={safeStateIdx}
                  onSelect={setStateIdx}
                />
              )}

              {preview && curBoard ? (
                <TurnBreakdownCard
                  labels={preview.label}
                  board={curBoard}
                  title={
                    <span>
                      Previewed candidate:{" "}
                      <span className="mono" style={{ fontSize: "0.78rem", fontWeight: 500 }}>
                        {preview.label}
                      </span>
                    </span>
                  }
                />
              ) : chosenEdge?.label && curBoard ? (
                <TurnBreakdownCard
                  labels={chosenEdge.label}
                  board={curBoard}
                  diff={outgoingDiff}
                  title="Played turn from this position"
                />
              ) : prevChosenEdge?.label && prevBoard ? (
                <TurnBreakdownCard
                  labels={prevChosenEdge.label}
                  board={prevBoard}
                  diff={stepDiff}
                  title="Turn just played"
                />
              ) : stepDiff && curBoard ? (
                <TurnBreakdownCard
                  board={prevBoard}
                  diff={stepDiff}
                  title="Changes from previous position"
                />
              ) : null}

              {histWithCurrent && (
                <div className="panel-card" style={{ padding: "0.6rem 0.75rem" }}>
                  <div style={{ fontSize: "0.78rem", fontWeight: 600, color: "var(--text-muted)", marginBottom: 6 }}>
                    Move list
                  </div>
                  <MoveList
                    hist={histWithCurrent}
                    info={turnInfo}
                    onGoto={gotoNode}
                    onPromote={() => {}}
                    onDrop={() => {}}
                    sideFill={SIDE_FILL_MUTABLE}
                  />
                </div>
              )}
            </div>
          </div>

          {search ? (
            <SearchPanel
              rs={search}
              sort={sort}
              onSort={setSort}
              previewLine={preview?.line}
              onPreview={handlePreview}
              onClearPreview={() => setPreview(null)}
            />
          ) : (
            <div className="empty-state" style={{ marginTop: "0.85rem", padding: "1rem" }}>
              {game.search
                ? "No search recorded for this position — the game ends here."
                : "This recording has no search data. Re-record with --record-search."}
            </div>
          )}
        </>
      )}
    </>
  );
}
