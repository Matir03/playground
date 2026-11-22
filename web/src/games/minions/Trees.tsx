/** Viewer for self-play trees saved by `steps-selfplay --save-trees`
 * (crates/games/minions/src/tree_save.rs).
 *
 * A batch is one shared search tree with several games walking through it;
 * self-play saved the whole tree at every round, as it stood when that round's
 * moves were made. A round's tree has millions of nodes, so they are fetched
 * as rows are opened, from `minions-engine steps-tree-serve` (proxied under
 * `/treeapi`), which replays each node's state for its labels and boards.
 * Nothing is cut off: every expanded node can be opened, at any depth.
 *
 * The first runs (format 1) saved only each move's 300 most visited nodes as
 * static JSON; those are shown as they are, without the server.
 *
 * The rows are the analysis window's own `AnalysisTree`. Clicking one shows
 * the board at the end of its line through `TurnBoard` (runtime 7×7 / 10×10)
 * with a diff overlay against the root position and a structured
 * `TurnBreakdownCard` of the commitments made so far.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { create } from "@bufbuild/protobuf";
import {
  AnalyzeEdgeSchema,
  AnalyzeNodeSchema,
  type AnalyzeNode,
} from "../../gen/playground/engine/engine_pb";
import { useShortcuts } from "../../lib/shortcuts";
import { getUrlParam, setUrlParams } from "../../lib/urlState";
import { tryDecodeBoard } from "./boardModel";
import { diffPositions } from "./diff";
import { TurnBreakdownCard, VariantBadge } from "./InspectorHud";
import { TurnBoard } from "./TurnBoard";
import { marksOf } from "./turnLabels";
import { AnalysisTree, lineKeys, sameTurn, type SortKey } from "./Analysis";

// ── the files ────────────────────────────────────────────────────────────────

interface IndexEntry {
  run: string;
  label: string;
  batches: string[];
  note?: string;
}

/** Format 2 (`tree_save.rs`): the whole tree per round, served node by node. */
interface MetaV2 {
  version: 2;
  games: number;
  rounds: { file: string; nodes: number; games: { game: number; turn: number; from: number; to: number | null }[] }[];
  distinct: number;
  ended: string;
}

/** Format 1: static per-move views. */
interface MetaV1 {
  games: number;
  moves: { games: { game: number; turn: number; to: number | null; view: string }[] }[];
  nodes: number;
  ended: string;
}

/** A format-1 move view. */
interface V1View {
  tree_nodes: number;
  nodes: { p: number; n: number; q: number; pq: number; t: boolean; b: string; e: Edge[] }[];
}

type Meta = MetaV2 | MetaV1;
const isV2 = (m: Meta): m is MetaV2 => (m as MetaV2).version === 2;

/** `[label, visits, value | null, static value, child, played, expandable,
 *  child board, backup weight, dead]`, values for the node's mover. Format 1
 *  has only the first six, with `child` -1 past the view's cut; servers
 *  before 2026-10-02 send neither the weight nor dead children. */
type Edge = [string, number, number | null, number, number, boolean, boolean?, (string | null)?, number?, boolean?];

interface SNode {
  /** The node's id: its index in the round's snapshot (format 2) or in the
   *  view (format 1). */
  i: number;
  n: number;
  q: number;
  pq: number;
  t: boolean;
  /** The server's replay offered exactly the saved children. */
  ok?: boolean;
  b: string;
  e: Edge[];
}

// ── the node store & cached AnalyzeNode conversion ───────────────────────────

/** Loaded nodes by id, plus the local indices `AnalysisTree` sees. Local
 *  indices only ever grow within a round, so the tree's expand keys (`c<local>`)
 *  stay valid as nodes arrive; a node that is not loaded yet shows as a shared
 *  placeholder until it is opened. */
interface Store {
  nodes: Map<number, SNode>;
  order: number[];
  local: Map<number, number>;
}

const emptyStore = (): Store => ({ nodes: new Map(), order: [], local: new Map() });

function expandable(e: Edge): boolean {
  return e[6] ?? e[4] >= 0;
}

function isDeadEdge(e: Edge): boolean {
  return e[9] === true;
}

function addNodes(s: Store, add: SNode[]): Store {
  const nodes = new Map(s.nodes);
  const order = [...s.order];
  const local = new Map(s.local);
  const alloc = (id: number) => {
    if (!local.has(id)) {
      local.set(id, order.length);
      order.push(id);
    }
  };
  for (const n of add) {
    nodes.set(n.i, n);
    alloc(n.i);
  }
  for (const n of add) for (const e of n.e) if (expandable(e)) alloc(e[4]);
  return { nodes, order, local };
}

/** A format-1 view as store nodes (children's boards filled in). */
function fromView(v: V1View): SNode[] {
  return v.nodes.map((n, i) => ({
    i,
    n: n.n,
    q: n.q,
    pq: n.pq,
    t: n.t,
    b: n.b,
    e: n.e.map(
      (e) => [e[0], e[1], e[2], e[3], e[4], e[5], e[4] >= 0, e[4] >= 0 ? v.nodes[e[4]]?.b ?? null : null] as Edge,
    ),
  }));
}

/** An edge's `turn`: its node's local index and its original edge index in `SNode.e`.
 *  There is no engine to send it to; it only has to identify the edge uniquely. */
function edgeId(node: number, edge: number): Uint8Array {
  return new Uint8Array([
    node & 0xff,
    (node >> 8) & 0xff,
    (node >> 16) & 0xff,
    (node >> 24) & 0xff,
    edge & 0xff,
    (edge >> 8) & 0xff,
  ]);
}

function parseEdgeId(t: Uint8Array): [number, number] {
  return [t[0] | (t[1] << 8) | (t[2] << 16) | (t[3] << 24), t[4] | (t[5] << 8)];
}

/** Shared empty placeholder for unloaded child nodes. */
const PLACEHOLDER_NODE: AnalyzeNode = create(AnalyzeNodeSchema, {
  totalVisits: 0,
  terminal: false,
  termValue: 0,
  edges: [],
  kernel: [],
});

interface CachedNodeEntry {
  localIdx: number;
  node: AnalyzeNode;
}

/** Separate WeakMaps for `hideDead = false` and `hideDead = true`, so expanding
 *  a node or toggling dead-edge visibility never re-allocates protobufs for
 *  unchanged `SNode`s! */
const NODE_CACHE_SHOW = new WeakMap<SNode, CachedNodeEntry>();
const NODE_CACHE_HIDE = new WeakMap<SNode, CachedNodeEntry>();

function convertSNode(n: SNode, local: Map<number, number>, hideDead: boolean): AnalyzeNode {
  const localIdx = local.get(n.i);
  if (localIdx === undefined) return PLACEHOLDER_NODE;
  const cache = hideDead ? NODE_CACHE_HIDE : NODE_CACHE_SHOW;
  const hit = cache.get(n);
  if (hit && hit.localIdx === localIdx) return hit.node;

  const live = Math.max(n.e.length, 1);
  const edges = [];
  for (let ei = 0; ei < n.e.length; ei++) {
    const e = n.e[ei];
    const dead = isDeadEdge(e);
    if (hideDead && dead && !e[5]) continue;
    let lbl = e[0];
    if (dead && !lbl.includes("impossible") && !lbl.includes("dead")) {
      lbl = `${lbl}  ✕ dead`;
    }
    if (e[5]) {
      lbl = `${lbl}  ◀ played`;
    }
    edges.push(
      create(AnalyzeEdgeSchema, {
        turn: edgeId(localIdx, ei),
        // No policy (every option is enumerated and evaluated): the column
        // shows the child's share in the parent's backed-up value instead.
        prior: dead ? 0 : e[8] ?? 1 / live,
        energy: 0,
        visits: e[1],
        value: e[2] ?? undefined,
        child: expandable(e) ? local.get(e[4]) : undefined,
        explore: false,
        forced: 0,
        label: lbl,
        // `draws = 0` renders dimmed ("fill") for dead edges when shown.
        draws: dead ? 0 : 1,
        priorValue: e[3],
        manual: false,
      }),
    );
  }

  const node = create(AnalyzeNodeSchema, {
    totalVisits: n.n,
    value: n.q,
    terminal: n.t,
    termValue: n.q,
    priorValue: n.pq,
    kernel: [],
    edges,
  });
  cache.set(n, { localIdx, node });
  return node;
}

function toAnalysisCached(s: Store, hideDead: boolean): AnalyzeNode[] {
  return s.order.map((id) => {
    const n = s.nodes.get(id);
    return n ? convertSNode(n, s.local, hideDead) : PLACEHOLDER_NODE;
  });
}

/** The played line from the root through the loaded nodes, its labels, and
 *  its expand keys (computed directly from `Store` without calling `toAnalysis`). */
function playedLine(s: Store, root: number): { line: Uint8Array[]; labels: string[]; expandKeys: string[] } {
  const line: Uint8Array[] = [];
  const labels: string[] = [];
  const expandKeys: string[] = [];
  let cur = s.nodes.get(root);
  const visited = new Set<number>();
  while (cur && !visited.has(cur.i)) {
    visited.add(cur.i);
    const ei = cur.e.findIndex((e) => e[5]);
    if (ei < 0) break;
    const localIdx = s.local.get(cur.i);
    if (localIdx === undefined) break;
    const edge = cur.e[ei];
    line.push(edgeId(localIdx, ei));
    labels.push(edge[0]);
    if (expandable(edge)) {
      const childLocal = s.local.get(edge[4]);
      if (childLocal !== undefined) expandKeys.push(`c${childLocal}`);
      cur = s.nodes.get(edge[4]);
    } else {
      break;
    }
  }
  return { line, labels, expandKeys };
}

// ── helpers ──────────────────────────────────────────────────────────────────

const isAbortError = (e: unknown): boolean =>
  (e instanceof DOMException && e.name === "AbortError") ||
  (e instanceof Error && e.name === "AbortError");

function readInitialInt(key: string): number | null {
  const raw = getUrlParam(key);
  if (raw === null || raw === "") return null;
  const n = Number(raw);
  return Number.isInteger(n) && n >= 0 ? n : null;
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(url, { signal });
  const body = await r.json().catch(() => null);
  if (!r.ok) {
    const why = body && typeof body === "object" && "error" in body ? String(body.error) : `${r.status}`;
    throw new Error(`${url}: ${why}`);
  }
  return body as T;
}

// ── view ─────────────────────────────────────────────────────────────────────

export function Trees({ onBack }: { onBack: () => void }) {
  const initRun = useRef<string | null>(getUrlParam("run"));
  const initBatch = useRef<string | null>(getUrlParam("batch"));
  const initGame = useRef<number | null>(readInitialInt("game"));
  const initMove = useRef<number | null>(readInitialInt("move"));

  const [index, setIndex] = useState<IndexEntry[] | null>(null);
  const [run, setRun] = useState<string | null>(initRun.current);
  const [batch, setBatch] = useState<string | null>(initBatch.current);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [game, setGame] = useState<number>(initGame.current ?? 0);
  const [move, setMove] = useState<number>(initMove.current ?? 0);
  const [store, setStore] = useState<Store>(emptyStore);
  const [root, setRoot] = useState<number | null>(null);
  const [treeNodes, setTreeNodes] = useState(0);
  const [serverBoardN, setServerBoardN] = useState<number | null>(null);
  const [line, setLine] = useState<Uint8Array[]>([]);
  const [labels, setLabels] = useState<string[]>([]);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [sort, setSort] = useState<SortKey>("visits");
  const [hideDead, setHideDead] = useState(false);
  const [loading, setLoading] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  const prevMetaKeyRef = useRef<string | null>(null);
  // Monotonic round-load generation + in-flight toggle AbortControllers so stale
  // node fetches can never corrupt `store` after a round switch.
  const loadIdRef = useRef(0);
  const toggleControllersRef = useRef<Set<AbortController>>(new Set());

  const abortToggles = useCallback(() => {
    for (const ac of toggleControllersRef.current) ac.abort();
    toggleControllersRef.current.clear();
  }, []);

  useEffect(() => () => abortToggles(), [abortToggles]);

  const entry = index?.find((e) => e.run === run) ?? null;

  // 1. Fetch trees index.
  useEffect(() => {
    const ac = new AbortController();
    setError(null);
    getJson<IndexEntry[]>("/trees/index.json", ac.signal)
      .then((idx) => {
        if (ac.signal.aborted) return;
        setIndex(idx);
        if (idx.length === 0) return;
        const matchedRun = idx.find((x) => x.run === run) ?? idx[0];
        setRun(matchedRun.run);
        setBatch((curBatch) =>
          curBatch && matchedRun.batches.includes(curBatch) ? curBatch : matchedRun.batches[0] ?? null,
        );
      })
      .catch((e) => {
        if (!isAbortError(e)) setError((e as Error).message);
      });
    return () => ac.abort();
  }, [reloadTick]); // eslint-disable-line react-hooks/exhaustive-deps

  // 2. Fetch batch meta.json.
  useEffect(() => {
    if (run == null || batch == null) return;
    const metaKey = `${run}/${batch}`;
    const ac = new AbortController();
    setError(null);
    getJson<Meta>(`/trees/${encodeURIComponent(run)}/${encodeURIComponent(batch)}/meta.json`, ac.signal)
      .then((m) => {
        if (ac.signal.aborted) return;
        setMeta(m);
        if (prevMetaKeyRef.current === null || prevMetaKeyRef.current === metaKey) {
          prevMetaKeyRef.current = metaKey;
          setGame((g) => (m.games > 0 ? Math.max(0, Math.min(m.games - 1, g)) : 0));
        } else {
          prevMetaKeyRef.current = metaKey;
          setGame(0);
          setMove(0);
        }
      })
      .catch((e) => {
        if (!isAbortError(e)) {
          prevMetaKeyRef.current = metaKey;
          setMeta(null);
          setError((e as Error).message);
        }
      });
    return () => ac.abort();
  }, [run, batch, reloadTick]);

  /** This game's moves: the round (format 2) or move (format 1) and its turn. */
  const gameMoves = useMemo(() => {
    if (!meta) return [];
    const out: { round: number; turn: number; view?: string; stuck: boolean }[] = [];
    if (isV2(meta)) {
      meta.rounds.forEach((r, ri) => {
        const g = r.games.find((x) => x.game === game);
        if (g) out.push({ round: ri, turn: g.turn, stuck: g.to == null });
      });
    } else {
      meta.moves.forEach((m, mi) => {
        const g = m.games.find((x) => x.game === game);
        if (g) out.push({ round: mi, turn: g.turn, view: g.view, stuck: g.to == null });
      });
    }
    return out;
  }, [meta, game]);

  const safeMove = gameMoves.length > 0 ? Math.max(0, Math.min(gameMoves.length - 1, move)) : 0;
  const current = gameMoves.length > 0 ? gameMoves[safeMove] : undefined;
  const query =
    current && run && batch
      ? `run=${encodeURIComponent(run)}&batch=${encodeURIComponent(batch)}&round=${current.round}&game=${game}`
      : null;

  // Sync run, batch, game, move to URL via replaceState once meta is loaded so deep-link params never flicker.
  useEffect(() => {
    if (!meta) return;
    setUrlParams(
      {
        run: run ?? null,
        batch: batch ?? null,
        game,
        move: gameMoves.length > 0 ? safeMove : null,
      },
      { replace: true },
    );
  }, [run, batch, meta, game, safeMove, gameMoves.length]);

  // 3. Fetch round's played line (v2) or static view (v1).
  useEffect(() => {
    loadIdRef.current += 1;
    const myLoadId = loadIdRef.current;
    abortToggles();

    if (!current || !meta || run == null || batch == null) {
      setStore(emptyStore());
      setRoot(null);
      setExpanded(new Set());
      setLine([]);
      setLabels([]);
      return;
    }

    const ac = new AbortController();
    (async () => {
      try {
        setError(null);
        setLoading((x) => x + 1);
        let fetchedNodes: SNode[];
        let totalTreeNodes = 0;
        let apiBoardN: number | null = null;
        if (isV2(meta)) {
          const r = await getJson<{ nodes: SNode[]; tree_nodes: number; board_n?: number }>(
            `/treeapi/line?${query}`,
            ac.signal,
          );
          fetchedNodes = Array.isArray(r.nodes) ? r.nodes : [];
          totalTreeNodes = r.tree_nodes ?? 0;
          apiBoardN = r.board_n ?? null;
        } else {
          const v = await getJson<V1View>(
            `/trees/${encodeURIComponent(run)}/${encodeURIComponent(batch)}/${encodeURIComponent(current.view ?? "")}`,
            ac.signal,
          );
          fetchedNodes = fromView(v);
          totalTreeNodes = v.tree_nodes ?? 0;
        }
        if (ac.signal.aborted || loadIdRef.current !== myLoadId) return;

        setTreeNodes(totalTreeNodes);
        setServerBoardN(apiBoardN);
        if (fetchedNodes.length === 0) {
          setStore(emptyStore());
          setRoot(null);
          setExpanded(new Set());
          setLine([]);
          setLabels([]);
          return;
        }

        const s = addNodes(emptyStore(), fetchedNodes);
        const rootId = fetchedNodes[0].i;
        setStore(s);
        setRoot(rootId);
        // Open the played line without running `toAnalysis` a second time.
        const pl = playedLine(s, rootId);
        setExpanded(new Set(pl.expandKeys));
        setLine([]);
        setLabels([]);
      } catch (e) {
        if (!isAbortError(e) && loadIdRef.current === myLoadId) {
          setStore(emptyStore());
          setRoot(null);
          setExpanded(new Set());
          setLine([]);
          setLabels([]);
          setError((e as Error).message);
        }
      } finally {
        setLoading((x) => Math.max(0, x - 1));
      }
    })();

    return () => {
      ac.abort();
      abortToggles();
    };
  }, [query, meta, run, batch, current, abortToggles, reloadTick]);

  // Cached per-SNode AnalyzeNode conversion.
  const nodes = useMemo(() => toAnalysisCached(store, hideDead), [store, hideDead]);

  const deadEdgeCount = useMemo(() => {
    let count = 0;
    for (const n of store.nodes.values()) {
      for (const e of n.e) if (isDeadEdge(e)) count++;
    }
    return count;
  }, [store]);

  /** Open (or close) a row; opening a node not loaded yet fetches it safely
   *  under the current `loadIdRef` and an `AbortController`. */
  const toggle = useCallback(
    (key: string) => {
      const opening = !expanded.has(key);
      setExpanded((prev) => {
        const next = new Set(prev);
        if (next.has(key)) next.delete(key);
        else next.add(key);
        return next;
      });
      if (!opening || !query || !meta || !isV2(meta) || !key.startsWith("c")) return;
      const id = store.order[Number(key.slice(1))];
      if (id === undefined || store.nodes.has(id)) return;

      const myLoadId = loadIdRef.current;
      const ac = new AbortController();
      toggleControllersRef.current.add(ac);
      setError(null);
      setLoading((x) => x + 1);

      getJson<{ nodes: SNode[] }>(`/treeapi/nodes?${query}&idx=${id}`, ac.signal)
        .then((r) => {
          if (ac.signal.aborted || loadIdRef.current !== myLoadId) return;
          if (Array.isArray(r.nodes) && r.nodes.length > 0) {
            setStore((s) => addNodes(s, r.nodes));
          }
        })
        .catch((e) => {
          if (!isAbortError(e) && loadIdRef.current === myLoadId) {
            setError((e as Error).message);
          }
        })
        .finally(() => {
          toggleControllersRef.current.delete(ac);
          setLoading((x) => Math.max(0, x - 1));
        });
    },
    [expanded, query, meta, store],
  );

  const rootNode = root != null ? store.nodes.get(root) : undefined;
  const rootHex = rootNode?.b ?? null;
  const rootBoard = useMemo(() => tryDecodeBoard(rootHex), [rootHex]);

  // The board at the end of the selected line: the last edge's own projected board.
  const shownHex = useMemo(() => {
    if (root == null) return null;
    if (line.length === 0) return rootHex;
    const [li, ei] = parseEdgeId(line[line.length - 1]);
    const id = store.order[li];
    const n = id !== undefined ? store.nodes.get(id) : undefined;
    const e = n?.e[ei];
    return e ? e[7] ?? n?.b ?? null : null;
  }, [store, root, rootHex, line]);

  const shownBoard = useMemo(() => tryDecodeBoard(shownHex), [shownHex]);

  const lineDiff = useMemo(() => {
    if (!rootBoard || !shownBoard || line.length === 0) return null;
    const m = labels.length > 0 ? marksOf(labels, rootBoard.n) : undefined;
    return diffPositions(rootBoard, shownBoard, m);
  }, [rootBoard, shownBoard, line.length, labels]);

  const played = useMemo(
    () => (root != null ? playedLine(store, root) : { line: [], labels: [], expandKeys: [] }),
    [store, root],
  );

  // Compute `chosen` index against the *rendered* root edges (safe even when dead edges are hidden).
  const chosen = useMemo(() => {
    const playedRootTurn = played.line[0];
    const rootAnalyze = nodes[0];
    if (!playedRootTurn || !rootAnalyze) return undefined;
    const idx = rootAnalyze.edges.findIndex((e) => sameTurn(e.turn, playedRootTurn));
    return idx >= 0 ? idx : undefined;
  }, [nodes, played.line]);

  const drift = useMemo(
    () => [...store.nodes.values()].filter((n) => n.ok === false).length,
    [store],
  );
  const v2 = meta != null && isV2(meta);

  const jumpToPlayed = useCallback(() => {
    setLine(played.line);
    setLabels(played.labels);
    setExpanded((prev) => new Set([...prev, ...lineKeys(nodes, played.line)]));
  }, [played, nodes]);

  const resetToRoot = useCallback(() => {
    setLine([]);
    setLabels([]);
  }, []);

  const stepMove = useCallback(
    (delta: -1 | 1) => {
      if (gameMoves.length === 0) return;
      setMove((m) => Math.max(0, Math.min(gameMoves.length - 1, m + delta)));
    },
    [gameMoves.length],
  );

  const stepGame = useCallback(
    (delta: -1 | 1) => {
      if (!meta || meta.games <= 0) return;
      setGame((g) => Math.max(0, Math.min(meta.games - 1, g + delta)));
      setMove(0);
    },
    [meta],
  );

  // Unified keyboard shortcuts (group "Self-play Trees", guarded by isEditableTarget).
  useShortcuts([
    {
      key: "ArrowLeft",
      description: "Previous move",
      group: "Self-play Trees",
      when: gameMoves.length > 0,
      handler: () => stepMove(-1),
    },
    {
      key: "ArrowRight",
      description: "Next move",
      group: "Self-play Trees",
      when: gameMoves.length > 0,
      handler: () => stepMove(1),
    },
    {
      key: "Home",
      description: "First move of game",
      group: "Self-play Trees",
      when: gameMoves.length > 0,
      handler: () => setMove(0),
    },
    {
      key: "End",
      description: "Last move of game",
      group: "Self-play Trees",
      when: gameMoves.length > 0,
      handler: () => setMove(Math.max(0, gameMoves.length - 1)),
    },
    {
      key: "[",
      description: "Previous game in batch",
      group: "Self-play Trees",
      when: Boolean(meta && meta.games > 1),
      handler: () => stepGame(-1),
    },
    {
      key: "]",
      description: "Next game in batch",
      group: "Self-play Trees",
      when: Boolean(meta && meta.games > 1),
      handler: () => stepGame(1),
    },
    {
      key: "r",
      description: "Reset line to root",
      group: "Self-play Trees",
      when: Boolean(rootNode),
      handler: resetToRoot,
    },
    {
      key: "p",
      description: "Jump to played line",
      group: "Self-play Trees",
      when: Boolean(rootNode && played.line.length > 0),
      handler: jumpToPlayed,
    },
  ]);

  return (
    <>
      <div className="view-header">
        <div className="view-header-left">
          <button type="button" className="btn btn--sm" onClick={onBack}>
            ← Menu
          </button>
          <h1 style={{ margin: 0, fontSize: "1.45rem" }}>Self-play trees</h1>
          <VariantBadge
            boardN={rootBoard?.n ?? serverBoardN}
            mode={meta ? (v2 ? "steps tree v2" : "steps tree v1") : "steps tree"}
          />
          {loading > 0 && <span className="badge badge--accent">loading…</span>}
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
            {error}
            {error.includes("/treeapi/") && (
              <>
                {" "}
                — start the tree server:{" "}
                <code>minions-engine steps-tree-serve --dir data/models/minions/steps/trees</code>
              </>
            )}
          </span>
        </div>
      )}

      {index && index.length === 0 && !error && (
        <div className="empty-state">No saved self-play trees found in <code>/trees/index.json</code>.</div>
      )}

      {index && index.length > 0 && (
        <div
          className="panel-card"
          style={{
            display: "flex",
            gap: "0.75rem 1.15rem",
            alignItems: "center",
            flexWrap: "wrap",
            padding: "0.65rem 0.9rem",
            marginBottom: "0.75rem",
            fontSize: "0.86rem",
          }}
        >
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span style={{ color: "var(--text-muted)" }}>Run</span>
            <select
              value={run ?? ""}
              onChange={(e) => {
                const ent = index.find((x) => x.run === e.target.value);
                setRun(e.target.value);
                setBatch(ent?.batches[0] ?? null);
              }}
            >
              {index.map((e) => (
                <option key={e.run} value={e.run}>
                  {e.label}
                </option>
              ))}
            </select>
          </label>
          {entry && entry.batches.length > 1 && (
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span style={{ color: "var(--text-muted)" }}>Tree</span>
              <select value={batch ?? ""} onChange={(e) => setBatch(e.target.value)}>
                {entry.batches.map((b) => (
                  <option key={b} value={b}>
                    {b}
                  </option>
                ))}
              </select>
            </label>
          )}
          {meta && (
            <span style={{ color: "var(--text-muted)", fontSize: "0.82rem" }}>
              {meta.games} games in one tree ·{" "}
              {isV2(meta)
                ? `${meta.rounds.filter((r) => r.games.length > 0).length} rounds · ${meta.distinct.toLocaleString()} distinct nodes`
                : `${meta.moves.length} moves · ${meta.nodes.toLocaleString()} nodes · top 300 per move (v1)`}
              {meta.ended ? ` · ended: ${meta.ended}` : " · still running"}
            </span>
          )}
          {entry?.note && <span style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>{entry.note}</span>}
        </div>
      )}

      {meta && (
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
              value={game}
              onChange={(e) => {
                setGame(Number(e.target.value));
                setMove(0);
              }}
            >
              {Array.from({ length: meta.games }, (_, g) => (
                <option key={g} value={g}>
                  #{g}
                </option>
              ))}
            </select>
          </label>

          <span style={{ display: "inline-flex", gap: "0.25rem", alignItems: "center" }}>
            <button
              type="button"
              className="btn btn--sm"
              disabled={gameMoves.length === 0 || safeMove <= 0}
              onClick={() => setMove(0)}
              title="First move (Home)"
            >
              ⟪
            </button>
            <button
              type="button"
              className="btn btn--sm"
              disabled={gameMoves.length === 0 || safeMove <= 0}
              onClick={() => stepMove(-1)}
              title="Previous move (←)"
            >
              ←
            </button>
            <span style={{ fontSize: "0.82rem", color: "var(--text-muted)", padding: "0 0.35rem", fontVariantNumeric: "tabular-nums" }}>
              move {gameMoves.length > 0 ? safeMove + 1 : 0} / {gameMoves.length}
              {current && <> · turn {current.turn}</>}
            </span>
            <button
              type="button"
              className="btn btn--sm"
              disabled={gameMoves.length === 0 || safeMove >= gameMoves.length - 1}
              onClick={() => stepMove(1)}
              title="Next move (→)"
            >
              →
            </button>
            <button
              type="button"
              className="btn btn--sm"
              disabled={gameMoves.length === 0 || safeMove >= gameMoves.length - 1}
              onClick={() => setMove(Math.max(0, gameMoves.length - 1))}
              title="Last move (End)"
            >
              ⟫
            </button>
          </span>

          {current?.stuck && <span className="badge badge--danger">walk got stuck</span>}

          <span style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
            <span className="kbd">←</span>/<span className="kbd">→</span> move ·{" "}
            <span className="kbd">[</span>/<span className="kbd">]</span> game ·{" "}
            <span className="kbd">R</span> root · <span className="kbd">P</span> played
          </span>
        </div>
      )}

      {meta && !rootNode && loading === 0 && !error && (
        <div className="empty-state">
          {gameMoves.length === 0
            ? "No moves recorded for this game in this batch."
            : "No tree nodes returned for this move."}
        </div>
      )}

      {rootNode && (
        <div className="minions-grid">
          <div className="sticky-col" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {shownHex && (
              <TurnBoard
                pos={shownBoard ?? shownHex}
                prevPos={line.length > 0 ? rootBoard ?? rootHex : null}
                interactive
                showHud
                showControls
                title={
                  line.length === 0
                    ? "Root position (search start)"
                    : `After ${line.length} step${line.length === 1 ? "" : "s"} (diff vs root)`
                }
                maxWidth={420}
              />
            )}

            <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
              <button
                type="button"
                className={`btn btn--sm${line.length === 0 ? " btn--active" : ""}`}
                onClick={resetToRoot}
              >
                Root (R)
              </button>
              <button
                type="button"
                className="btn btn--sm"
                disabled={played.line.length === 0}
                onClick={jumpToPlayed}
              >
                Played line (P)
              </button>
            </div>

            <TurnBreakdownCard
              labels={labels}
              board={rootBoard}
              diff={lineDiff}
              title={labels.length === 0 ? "Root position (no commitments yet)" : "Selected line commitments"}
            />

            {labels.length > 0 && (
              <div
                className="panel-card mono"
                style={{ padding: "0.5rem 0.7rem", fontSize: "0.74rem", color: "var(--text-muted)", maxWidth: 420 }}
              >
                {labels.join(" → ")}
              </div>
            )}
          </div>

          <div className="panel-dark" style={{ minWidth: 0, padding: "0.75rem 0.9rem" }}>
            <div
              style={{
                display: "flex",
                gap: "0.65rem 1rem",
                alignItems: "center",
                justifyContent: "space-between",
                flexWrap: "wrap",
                marginBottom: "0.5rem",
              }}
            >
              <span style={{ fontSize: "0.8rem", color: "var(--text-dark-muted)", fontVariantNumeric: "tabular-nums" }}>
                <strong style={{ color: "var(--text-dark)" }}>{rootNode.n.toLocaleString()}</strong> descents · search{" "}
                <strong style={{ color: "var(--text-dark)" }}>{rootNode.q.toFixed(3)}</strong> · net{" "}
                <strong style={{ color: "var(--text-dark)" }}>{rootNode.pq.toFixed(3)}</strong> ·{" "}
                {treeNodes.toLocaleString()} nodes in shared tree ·{" "}
                {v2 ? `${store.nodes.size.toLocaleString()} loaded` : `${store.nodes.size} saved`}
              </span>

              <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
                {deadEdgeCount > 0 && (
                  <div className="pill-toggle">
                    <button
                      type="button"
                      aria-pressed={!hideDead}
                      className={!hideDead ? "btn--active" : undefined}
                      onClick={() => setHideDead(false)}
                      title="Show dead/impossible edges dimmed"
                    >
                      Dim dead ({deadEdgeCount})
                    </button>
                    <button
                      type="button"
                      aria-pressed={hideDead}
                      className={hideDead ? "btn--active" : undefined}
                      onClick={() => setHideDead(true)}
                      title="Hide dead/impossible edges from the tree"
                    >
                      Hide dead
                    </button>
                  </div>
                )}
                <label style={{ fontSize: "0.8rem", color: "var(--text-dark-muted)", display: "inline-flex", gap: 6, alignItems: "center" }}>
                  Sort
                  <select value={sort} onChange={(e) => setSort(e.target.value as SortKey)}>
                    <option value="visits">visits</option>
                    <option value="value">value</option>
                    <option value="prior">net</option>
                  </select>
                </label>
              </div>
            </div>

            {drift > 0 && (
              <div className="error-banner" role="alert" style={{ marginBottom: "0.5rem", fontSize: "0.8rem" }}>
                <span aria-hidden>⚠</span>
                <span>
                  {drift} loaded node(s) replayed with different options than the saved tree: their labels and boards
                  may be wrong.
                </span>
              </div>
            )}

            <div style={{ maxHeight: "75vh", overflow: "auto" }}>
              <AnalysisTree
                nodes={nodes}
                chosen={chosen}
                sort={sort}
                expanded={expanded}
                onToggle={toggle}
                onPlay={(l, ls) => {
                  setLine(l);
                  setLabels(ls);
                }}
                maxDepth={1024}
                shown={line}
                priorColumn={{
                  header: "weight",
                  title:
                    "the child's share in this node's backed-up value: 1 + descents over the live, unproven siblings' total (p = 2); all of it on the best child of a proven class or under minimax; 0 for impossible options",
                }}
              />
            </div>
          </div>
        </div>
      )}
    </>
  );
}
