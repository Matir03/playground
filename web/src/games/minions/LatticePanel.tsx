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

import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type GameState } from "../../gen/playground/game/game_pb";
import { SIDE_FILL, SVG_W } from "./Board";
import { TurnBoard } from "./TurnBoard";

// ── the API (lattice_ui.rs) ──────────────────────────────────────────────────

interface Summary {
  id: number;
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
  /** A saved deep search re-run (`/deep`): its position, and how its root compares with the saved tree. */
  deep?: { i: number; check: { match?: boolean; root_turns?: number; saved_root_turns?: number; error?: string } } | null;
}

/** One saved deep search (`/deep/list`). */
interface DeepRow {
  i: number;
  turn: number;
  children: number | null;
  pick_n: number | null;
  root_q: number | null;
}

interface T1Child {
  t: number;
  label: string;
  n: number;
  /** The value the search backs up and selects by (power mean under bp=p); `mean`: the plain mean of its returns. */
  q: number | null;
  mean?: number | null;
  prior: number | null;
  /** The found-th turn found under its parent, during the parent's
   *  found_visit-th visit. */
  found?: number;
  found_visit?: number;
  /** Which of the parent's visits (1-based, completed ones) first and last
   *  went through this turn -- within the first k visits when set. */
  found_at?: number;
  last_at?: number;
  sv: number | null;
  terminal: boolean;
  expanded: boolean;
  board: string;
}

interface T1Node {
  t: number;
  n: number;
  q: number;
  side: number;
  turn: number;
  board: string;
  terminal: number | null;
  chosen: number | null;
  lattice: { nodes: number; expansions: number; sinks: number; descents: number } | null;
  children: T1Child[];
}

interface LatKid {
  k: number;
  var: number;
  cell: string;
  label: string;
  prior: number | null;
  v: number | null;
  n: number;
  q: number | null;
  sn: number;
  sq: number | null;
  dead: boolean;
  child: number | null;
}

interface LatNode {
  node: number;
  kind: "inner" | "sink" | "dead";
  stage: string;
  expanded: boolean;
  decided: number;
  n: number | null;
  q: number | null;
  sn: number | null;
  sq: number | null;
  value: number | null;
  board: string;
  kids: LatKid[];
}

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

/** The panel's editors, one per parameter: label, hint and input step. */
const PARAM_FIELDS: { k: keyof Params; label: string; title: string; step?: number }[] = [
  { k: "pw_c", label: "widen c", title: "tier-1 progressive widening: a node may have ceil(c * N^alpha) turns after N visits (the cycle: 16)", step: 1 },
  { k: "pw_alpha", label: "widen α", title: "tier-1 widening exponent (the cycle: 0.5)", step: 0.05 },
  { k: "c_puct", label: "c_puct", title: "tier-1 PUCT exploration constant", step: 0.1 },
  { k: "c2", label: "tier-2 c", title: "tier-2 PUCT exploration constant (inside each turn's lattice)", step: 0.1 },
  { k: "value_prior_tau", label: "value prior τ", title: "tier-1 priors = softmax(each turn's static value / tau); 0 = the lattice paths' priors (the cycle: 100, i.e. nearly uniform)", step: 10 },
  { k: "retries", label: "retries", title: "tier-2 descents in a row ending on known turns before a node stops widening", step: 1 },
  { k: "widen_budget", label: "widen budget", title: "expansions one widening may request before it is abandoned", step: 100 },
  { k: "energy_temp", label: "energy temp", title: "temperature of the energy prior (only with 'energy prior')", step: 0.1 },
  { k: "energy_prior", label: "energy prior", title: "tier-1 priors from the net's energies (overridden by a value prior τ > 0)" },
  { k: "quick", label: "quick tier 2", title: "quick tier-2 descents (Lattice::quick)" },
  { k: "random_order", label: "random order", title: "tier-2 lattices over a random variable order (an ablation)" },
];

const paramQuery = (p: Params | null) =>
  p ? PARAM_FIELDS.map(({ k }) => `&${k}=${typeof p[k] === "boolean" ? (p[k] ? 1 : 0) : p[k]}`).join("") : "";

async function api<T>(path: string): Promise<T> {
  const r = await fetch(`/latapi${path}`);
  const j = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok) throw new Error((j as { error?: string }).error ?? `HTTP ${r.status}`);
  return j as T;
}

const toHex = (b: Uint8Array) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");

// ── bits ─────────────────────────────────────────────────────────────────────

const pct = (v: number | null | undefined) => (v == null ? "–" : `${(100 * v).toFixed(1)}%`);
/** A value: the expected result for the side to move, 0 (loss) to 1 (win). */
const val = (v: number | null | undefined) => (v == null ? "–" : v.toFixed(3));

/** A value cell: the number, hued from red (0) through amber to green (1). */
function Val({ v, title }: { v: number | null | undefined; title?: string }) {
  if (v == null) return <span style={{ color: "#999" }}>–</span>;
  const t = Math.max(0, Math.min(1, v));
  // Most values sit near even; stretch 0.3..0.7 over the full hue range.
  const h = 120 * Math.max(0, Math.min(1, (t - 0.3) / 0.4));
  return (
    <span style={{ color: `hsl(${h}, 70%, 34%)`, fontVariantNumeric: "tabular-nums", fontWeight: 500 }} title={title}>
      {val(v)}
    </span>
  );
}

const FOUND_TITLE =
  "#k @v: the k-th turn this node's tier-1 search found (in order of discovery), during its v-th visit (1-based; the node's creation is its first; completed visits, so in-flight ones are not counted)";
const LATEST_TITLE = "the latest of this node's visits that went through this turn (1-based, as for found; within the first k visits when the slider is set)";

type Disc = { found?: number; found_visit?: number; found_at?: number; last_at?: number };

function Found({ c }: { c: Disc }) {
  return c.found != null ? (
    <span style={{ fontSize: 12 }}>
      #{c.found} <span style={{ color: "#888" }}>@{c.found_at ?? c.found_visit}</span>
    </span>
  ) : (
    <>–</>
  );
}

function Latest({ c }: { c: Disc }) {
  return <span style={{ fontSize: 12, fontVariantNumeric: "tabular-nums" }}>{c.last_at ?? "–"}</span>;
}

/** Visits and prior as shares of their group (each summing to 1), on one
 *  scale -- the largest share of either is a full bar -- so the blue and gold
 *  bars compare directly. */
function shareScale(ns: number[], priors: (number | null | undefined)[]) {
  const sn = ns.reduce((a, b) => a + b, 0) || 1;
  const sp = priors.reduce<number>((a, b) => a + (b ?? 0), 0) || 1;
  const top = Math.max(1e-9, ...ns.map((n) => n / sn), ...priors.map((p) => (p ?? 0) / sp));
  return { v: (n: number) => n / sn / top, p: (p: number | null | undefined) => (p ?? 0) / sp / top };
}

/** A horizontal bar for a share in [0, 1], with an optional second (ghost)
 *  share drawn underneath: prior under visits, say. */
function Bar({ share, ghost, color = "#5b8def", width = 90 }: { share: number; ghost?: number | null; color?: string; width?: number }) {
  return (
    <span style={{ position: "relative", display: "inline-block", width, height: 10, background: "#e6e8ec", borderRadius: 3, verticalAlign: "middle" }}>
      {ghost != null && (
        <span style={{ position: "absolute", left: 0, top: 0, height: 10, width: `${Math.min(1, ghost) * 100}%`, background: "#c9b37a", borderRadius: 3, opacity: 0.8 }} />
      )}
      <span style={{ position: "absolute", left: 0, top: 3, height: 4, width: `${Math.min(1, share) * 100}%`, background: color, borderRadius: 2 }} />
    </span>
  );
}

const th: React.CSSProperties = { textAlign: "left", fontWeight: 600, fontSize: 12, color: "#555", padding: "2px 6px", borderBottom: "1px solid #ddd", whiteSpace: "nowrap" };
const td: React.CSSProperties = { padding: "2px 6px", fontSize: 13, whiteSpace: "nowrap" };
const crumb: React.CSSProperties = { background: "none", border: "none", padding: 0, color: "#2a5db0", cursor: "pointer", font: "inherit" };

function Crumbs({ items, onPick, onHover }: { items: string[]; onPick: (i: number) => void; onHover?: (i: number | null) => void }) {
  return (
    <div style={{ fontSize: 13, margin: "0 0 6px", lineHeight: 1.6 }}>
      {items.map((s, i) => (
        <span key={i} onMouseEnter={() => onHover?.(i)} onMouseLeave={() => onHover?.(null)}>
          {i > 0 && <span style={{ color: "#999" }}> › </span>}
          {i === items.length - 1 ? <strong>{s}</strong> : <button style={crumb} onClick={() => onPick(i)}>{s}</button>}
        </span>
      ))}
    </div>
  );
}

// ── the live view ────────────────────────────────────────────────────────────

interface Live {
  id: number;
  running: boolean;
  visits: number;
  n1: number;
  ms: number;
  turn: number;
  side: number;
  q: number | null;
  turns: number;
  t1_nodes: number;
  children: ({ t: number; label: string; n: number; q: number | null; prior: number | null } & Disc)[];
  /** Newest first: each visit's turns from the root, and its value for the
   *  root's mover. */
  recent: { path: string[]; value: number }[];
  secs: number;
  inflight: number;
}

/** The search in progress (the net's move or an analysis), polled while it
 *  runs: the root's turns as their visits grow, and the latest visits' paths
 *  down the tree, turn by turn. */
function LiveSearch() {
  const [live, setLive] = useState<Live | null>(null);
  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try {
        const l = await api<Live | null>("/live");
        if (!stop) setLive(l);
      } catch {
        // Not serving: nothing to show.
      }
    };
    void tick();
    const h = setInterval(() => void tick(), 300);
    return () => {
      stop = true;
      clearInterval(h);
    };
  }, []);
  if (!live || !live.running) return null;
  return (
    <div style={{ border: "1px solid #c7d2fe", background: "#f5f7ff", borderRadius: 8, padding: "0.5rem 0.75rem", marginBottom: 10 }}>
      <div style={{ fontSize: 13, marginBottom: 6 }}>
        <strong>Searching</strong> turn {live.turn},{" "}
        <span style={{ color: SIDE_FILL[live.side], fontWeight: 600 }}>{live.side === 0 ? "yellow" : "blue"}</span> to move ·{" "}
        {live.secs > 0 ? `${live.visits} visits` : `${live.visits} / ${live.n1} visits`} ·{" "}
        {(live.ms / 1000).toFixed(1)}
        {live.secs > 0 ? ` / ${live.secs}` : ""} s · {live.inflight} in flight · value <Val v={live.q} /> · {live.turns} turns found,{" "}
        {live.t1_nodes} searched
      </div>
      <Bar share={live.secs > 0 ? live.ms / 1000 / live.secs : live.visits / Math.max(1, live.n1)} width={300} color="#6366f1" />
      <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", marginTop: 8 }}>
        <table style={{ borderCollapse: "collapse", fontSize: 12, flex: "1 1 340px" }}>
          <thead>
            <tr>
              <th style={th}>turn</th>
              <th style={th}>visits</th>
              <th style={th} title="search value, 0 = loss .. 1 = win for the side to move">Q</th>
              <th style={th} title={FOUND_TITLE}>found</th>
              <th style={th} title={LATEST_TITLE}>latest</th>
            </tr>
          </thead>
          <tbody>
            {(() => { const sc = shareScale(live.children.map((c) => c.n), live.children.map((c) => c.prior)); return live.children.slice(0, 12).map((c) => (
              <tr key={c.t}>
                <td style={{ ...td, whiteSpace: "normal", maxWidth: 260 }}>{c.label}</td>
                <td style={td}>
                  <Bar share={sc.v(c.n)} ghost={sc.p(c.prior)} width={70} /> {c.n}
                </td>
                <td style={td}>
                  <Val v={c.q} />
                </td>
                <td style={td}>
                  <Found c={c} />
                </td>
                <td style={td}>
                  <Latest c={c} />
                </td>
              </tr>
            )); })()}
          </tbody>
        </table>
        <div style={{ flex: "1 1 300px", fontSize: 12 }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>latest visits (newest first)</div>
          {live.recent.slice(0, 10).map((r, i) => (
            <div key={i} style={{ marginBottom: 3, opacity: 1 - i * 0.06 }}>
              <Val v={r.value} />{" "}
              {r.path.map((p, d) => (
                <span key={d}>
                  {d > 0 && <span style={{ color: "#999" }}> › </span>}
                  <span style={{ color: d % 2 === 0 ? SIDE_FILL[live.side] : SIDE_FILL[1 - live.side], fontWeight: d === r.path.length - 1 ? 600 : 400 }}>
                    {p.length > 48 ? p.slice(0, 48) + "…" : p}
                  </span>
                </span>
              ))}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

// ── the panel ────────────────────────────────────────────────────────────────

/** `auto` (analysis): search `state` whenever it changes, instead of
 *  following the net's moves. */
/** Rows of a node's turns shown before "show all" (a search can find 1000+ turns; rendering them all made every
 *  re-render -- row hovers, the clock -- lag the page). */
const ROWS = 60;

/** Memoized: the board re-renders five times a second while a clock runs, and the panel need not follow. */
export const LatticePanel = memo(LatticePanelInner);

function LatticePanelInner({ state, auto = false }: { state: GameState | null; auto?: boolean }) {
  const [follow, setFollow] = useState(!auto);
  const [allRows, setAllRows] = useState(false);
  const [n1, setN1] = useState(400);
  /** "visits": n1 tier-1 visits; "time": `secs` per move. */
  const [mode, setMode] = useState<"visits" | "time">("visits");
  const [secs, setSecs] = useState(10);
  const [inflight, setInflight] = useState(32);
  const [cfgLoaded, setCfgLoaded] = useState(false);
  /** The seat's search parameters, and the command line's (for reset). */
  const [params, setParams] = useState<Params | null>(null);
  const [defaults, setDefaults] = useState<Params | null>(null);
  const [showParams, setShowParams] = useState(false);
  // The seat's budget and parameters (also the net's moves): read once, then
  // pushed on edit.
  useEffect(() => {
    api<{ n1: number; secs: number; inflight: number; params?: Params; defaults?: Params }>("/config")
      .then((c) => {
        setN1(c.n1);
        setInflight(c.inflight);
        if (c.secs > 0) {
          setSecs(c.secs);
          setMode("time");
        }
        setParams(c.params ?? null);
        setDefaults(c.defaults ?? null);
        setCfgLoaded(true);
      })
      .catch(() => {});
  }, []);
  useEffect(() => {
    if (!cfgLoaded) return;
    const h = setTimeout(() => {
      void api(`/config?n1=${n1}&secs=${mode === "time" ? secs : 0}&inflight=${inflight}${paramQuery(params)}`).catch(() => {});
    }, 300);
    return () => clearTimeout(h);
  }, [cfgLoaded, n1, secs, mode, inflight, params]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  /** Tier-1 nodes from the root to the one shown, with the turn labels that
   *  led to each. */
  const [t1Path, setT1Path] = useState<{ t: number; label: string; full?: string; from?: string }[]>([]);
  /** Show the tier-1 tree as it stood after its first k visits (null: all). */
  const [k, setK] = useState<number | null>(null);
  const [t1, setT1] = useState<T1Node | null>(null);
  /** Lattice nodes (of the shown tier-1 node's turn) from its root. */
  const [latPath, setLatPath] = useState<{ node: number; label: string }[]>([]);
  const [lat, setLat] = useState<LatNode | null>(null);
  /** A board to show instead of the node's: `label` drawn on it, `hl` (the
   *  hovered turn or commitment) on top. */
  const [preview, setPreview] = useState<{ board: string; label?: string[]; hl?: string; caption: string } | null>(null);
  const [seen, setSeen] = useState(0);

  const open = useCallback(async (id: number) => {
    setError(null);
    try {
      const s = await api<Summary>(`/search?id=${id}`);
      setSummary(s);
      setT1Path(s.root == null ? [] : [{ t: 0, label: `turn ${s.turn}` }]);
      setK(null);
      setPreview(null);
    } catch (e) {
      setError(String(e));
    }
  }, []);

  // Follow the net seat: open each new search it makes.
  useEffect(() => {
    if (!follow) return;
    let stop = false;
    const tick = async () => {
      try {
        const { id } = await api<{ id: number }>("/last");
        if (!stop && id > 0 && id !== seen) {
          setSeen(id);
          await open(id);
        }
      } catch {
        // The engine may not be serving the panel; the error shows on demand.
      }
    };
    void tick();
    const h = setInterval(() => void tick(), 2000);
    return () => {
      stop = true;
      clearInterval(h);
    };
  }, [follow, seen, open]);

  /** Following the net's moves (not in analysis), a search of the position
   *  pauses following until the game moves on. */
  const [analysedAt, setAnalysedAt] = useState<string | null>(null);

  /** The saved deep searches (none when the server has no deep run). */
  const [deepRows, setDeepRows] = useState<DeepRow[] | null>(null);
  const [deepI, setDeepI] = useState<number | null>(null);
  useEffect(() => {
    api<{ positions: DeepRow[] }>("/deep/list")
      .then((d) => {
        setDeepRows(d.positions);
        if (d.positions.length) setDeepI(d.positions[0].i);
      })
      .catch(() => setDeepRows(null));
  }, []);
  const openDeep = useCallback(async () => {
    if (deepI == null) return;
    setBusy(true);
    setError(null);
    setFollow(false);
    try {
      const s = await api<Summary>(`/deep?i=${deepI}`);
      setSummary(s);
      setT1Path(s.root == null ? [] : [{ t: 0, label: `deep #${deepI}, turn ${s.turn}` }]);
      setK(null);
      setPreview(null);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }, [deepI]);

  const analyse = useCallback(async () => {
    if (!state) return;
    setBusy(true);
    setError(null);
    setFollow(false);
    if (!auto) setAnalysedAt(toHex(state.payload));
    try {
      const s = await api<Summary>(
        `/analyze?n1=${n1}&secs=${mode === "time" ? secs : 0}&inflight=${inflight}${paramQuery(params)}&state=${toHex(state.payload)}`,
      );
      setSummary(s);
      setT1Path(s.root == null ? [] : [{ t: 0, label: `turn ${s.turn}` }]);
      setK(null);
      setPreview(null);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }, [state, n1, secs, mode, inflight, params, auto]);

  // A move played since that search: follow the net's moves again.
  useEffect(() => {
    if (auto || follow || !state || analysedAt == null) return;
    if (toHex(state.payload) !== analysedAt) {
      setAnalysedAt(null);
      setFollow(true);
    }
  }, [auto, follow, state, analysedAt]);

  // Analysis: search each position put on the board (once per position).
  const [autoDone, setAutoDone] = useState<string | null>(null);
  useEffect(() => {
    if (!auto || !state || busy) return;
    const hex = toHex(state.payload);
    if (hex === autoDone) return;
    setAutoDone(hex);
    void analyse();
  }, [auto, state, busy, autoDone, analyse]);

  // The tier-1 node shown, and its lattice from the root.
  const t1Id = t1Path.length ? t1Path[t1Path.length - 1].t : null;
  /** The node whose lattice path is shown: moving the slider keeps it. */
  const latOf = useRef<string | null>(null);
  useEffect(() => {
    if (!summary || t1Id == null) {
      setT1(null);
      return;
    }
    let live = true;
    api<T1Node>(`/t1?id=${summary.id}&t=${t1Id}${k != null ? `&k=${k}` : ""}`)
      .then((n) => {
        if (!live) return;
        setT1(n);
        const key = `${summary.id}/${t1Id}`;
        if (latOf.current !== key) {
          latOf.current = key;
          setLatPath(n.lattice ? [{ node: 0, label: "no commitments" }] : []);
        }
      })
      .catch((e) => live && setError(String(e)));
    return () => {
      live = false;
    };
  }, [summary, t1Id, k]);

  const latId = latPath.length ? latPath[latPath.length - 1].node : null;
  useEffect(() => {
    if (!summary || t1Id == null || latId == null) {
      setLat(null);
      return;
    }
    let live = true;
    api<LatNode>(`/lat?id=${summary.id}&t=${t1Id}&node=${latId}`)
      .then((n) => live && setLat(n))
      .catch((e) => live && setError(String(e)));
    return () => {
      live = false;
    };
  }, [summary, t1Id, latId]);

  /** Bars are scaled to the largest entry, so the leaders read at a glance. */
  /** Follow forced commitments (variables with one live choice) down from
   *  the node shown, to the first node with a real decision. */
  const skipForced = useCallback(async () => {
    if (!summary || t1Id == null || !latPath.length) return;
    let path = [...latPath];
    try {
      for (let guard = 0; guard < 64; guard++) {
        const n = await api<LatNode>(`/lat?id=${summary.id}&t=${t1Id}&node=${path[path.length - 1].node}`);
        if (!n.expanded) break;
        const byVar = new Map<number, LatKid[]>();
        for (const k of n.kids) if (!k.dead) byVar.set(k.var, [...(byVar.get(k.var) ?? []), k]);
        if ([...byVar.values()].some((ks) => ks.length > 1)) break;
        const next = [...byVar.values()].map((ks) => ks[0]).find((k) => k.child != null);
        if (!next) break;
        path = [...path, { node: next.child!, label: next.label }];
      }
      setLatPath(path);
    } catch (e) {
      setError(String(e));
    }
  }, [summary, t1Id, latPath]);

  const t1Sc = useMemo(() => shareScale(t1 ? t1.children.map((c) => c.n) : [], t1 ? t1.children.map((c) => c.prior) : []), [t1]);

  /** The lattice node's kids, one group per variable (a unit, an enemy or a
   *  spawn cell), each most likely first. */
  const groups = useMemo(() => {
    if (!lat) return [];
    const m = new Map<number, LatKid[]>();
    for (const k of lat.kids) {
      if (!m.has(k.var)) m.set(k.var, []);
      m.get(k.var)!.push(k);
    }
    const out = [...m.entries()].map(([v, ks]) => {
      ks.sort((a, b) => (b.prior ?? 0) - (a.prior ?? 0) || b.n - a.n);
      const n = ks.reduce((a, k) => a + k.n, 0);
      return { v, ks, n };
    });
    out.sort((a, b) => b.n - a.n);
    return out;
  }, [lat]);
  /** Variables with one live choice: nothing to decide, listed on one line. */
  const forced = groups.filter((g) => g.ks.filter((k) => !k.dead).length <= 1);
  const open_ = groups.filter((g) => g.ks.filter((k) => !k.dead).length > 1);

  // The board: the shown node's turn start with the lattice commitments made
  // so far drawn on it (not played out), or a hovered turn or commitment.
  const commits = useMemo(() => latPath.slice(1).map((p) => p.label), [latPath]);
  const shown =
    preview ??
    (t1
      ? { board: t1.board, label: commits, hl: undefined, caption: commits.length ? `turn so far: ${commits.join(", ")}` : "turn start" }
      : summary
        ? { board: summary.board, label: undefined, hl: undefined, caption: "searched position" }
        : null);

  return (
    <section style={{ marginTop: "1rem", border: "1px solid #d8dbe0", borderRadius: 10, padding: "0.75rem 1rem", background: "#fafbfc" }}>
      <div style={{ display: "flex", gap: "1rem", alignItems: "center", flexWrap: "wrap", marginBottom: 8 }}>
        <strong style={{ fontSize: 15 }}>Lattice search</strong>
        <a href="/writeups/minions-lattice.pdf" target="_blank" rel="noreferrer" style={{ fontSize: 13 }} title="how the lattice player, its search and its training work (PDF)">
          writeup (PDF)
        </a>
        <label style={{ fontSize: 13 }}>
          <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> follow the net's moves
        </label>
        <span style={{ fontSize: 13 }} title="the net's moves and this panel's searches both use these">
          <select value={mode} onChange={(e) => setMode(e.target.value as "visits" | "time")} style={{ fontSize: 13 }}>
            <option value="visits">visits</option>
            <option value="time">seconds</option>
          </select>{" "}
          {mode === "visits" ? (
            <input type="number" value={n1} min={10} step={100} onChange={(e) => setN1(Math.max(1, Number(e.target.value)))} style={{ width: 75 }} />
          ) : (
            <input type="number" value={secs} min={0.5} step={1} onChange={(e) => setSecs(Math.max(0.1, Number(e.target.value)))} style={{ width: 60 }} />
          )}{" "}
          in flight{" "}
          <input
            type="number"
            value={inflight}
            min={1}
            max={256}
            onChange={(e) => setInflight(Math.min(256, Math.max(1, Number(e.target.value))))}
            style={{ width: 50 }}
            title="tier-1 visits searched at once: faster, slightly less serial-like (1 = serial)"
          />
        </span>
        <button onClick={() => void analyse()} disabled={busy || !state}>
          {busy ? "searching…" : "search this position"}
        </button>
        {params && (
          <button style={{ fontSize: 12 }} onClick={() => setShowParams(!showParams)} title="the tier-1 / tier-2 search parameters (the net's moves use them too)">
            search params {showParams ? "▴" : "▾"}
          </button>
        )}
        {summary && (
          <span style={{ fontSize: 12, color: "#666" }}>
            search #{summary.id}: turn {summary.turn},{" "}
            <span style={{ color: SIDE_FILL[summary.side], fontWeight: 600 }}>{summary.side === 0 ? "yellow" : "blue"}</span> to move, n1 {summary.n1},{" "}
            {(summary.ms / 1000).toFixed(1)} s, {summary.t1_nodes} turns searched, {summary.lattice_nodes.toLocaleString()} lattice nodes
            {summary.params && <>, widening {summary.params.pw_c}·N^{summary.params.pw_alpha}</>}
            {summary.deep && (
              <>
                {" "}· deep position {summary.deep.i}:{" "}
                {summary.deep.check.error ? (
                  <span title={summary.deep.check.error}>no saved tree to compare</span>
                ) : summary.deep.check.match ? (
                  <span style={{ color: "#2a7a2a" }}>identical to the saved tree</span>
                ) : (
                  <span title="the saved run evaluated rows in other batch shapes (6 searches shared the GPU); fp16 differences change a search with 256 visits in flight">
                    a fresh run, not the saved tree ({summary.deep.check.root_turns} root turns vs {summary.deep.check.saved_root_turns} saved)
                  </span>
                )}
              </>
            )}
          </span>
        )}
      </div>
      {deepRows && deepRows.length > 0 && (
        <div style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12, marginBottom: 8, color: "#444" }}>
          deep trees (32k visits):
          <select value={deepI ?? ""} onChange={(e) => setDeepI(Number(e.target.value))} style={{ fontSize: 12 }}>
            {deepRows.map((r) => (
              <option key={r.i} value={r.i}>
                #{r.i} · turn {r.turn}
                {r.children != null ? ` · ${r.children} root turns` : ""}
                {r.root_q != null ? ` · value ${r.root_q.toFixed(3)}` : ""}
              </option>
            ))}
          </select>
          <button onClick={() => void openDeep()} disabled={busy || deepI == null} title="re-run this position's 32k-visit search with the saved run's net, settings and salt (about a minute; only the latest one is kept)">
            {busy ? "searching…" : "open deep tree"}
          </button>
        </div>
      )}
      {showParams && params && (
        <div style={{ display: "flex", gap: "0.4rem 1rem", flexWrap: "wrap", alignItems: "center", fontSize: 12, margin: "0 0 8px", padding: "6px 8px", background: "#f1f3f6", borderRadius: 6 }}>
          {PARAM_FIELDS.map(({ k, label, title, step }) => {
            const v = params[k];
            const changed = defaults != null && defaults[k] !== v;
            return (
              <label key={k} title={title} style={{ whiteSpace: "nowrap", fontWeight: changed ? 600 : 400 }}>
                {label}{" "}
                {typeof v === "boolean" ? (
                  <input type="checkbox" checked={v} onChange={(e) => setParams({ ...params, [k]: e.target.checked })} />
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
            <button style={{ fontSize: 11 }} onClick={() => setParams(defaults)} title="the server's command-line settings (the cycle's gate settings by default)">
              reset
            </button>
          )}
          <span style={{ color: "#777" }}>
            widening: ceil({params.pw_c}·N^{params.pw_alpha}) turns after N visits, e.g. {Math.ceil(params.pw_c * Math.pow(n1, params.pw_alpha))} at {n1}
          </span>
        </div>
      )}
      <LiveSearch />
      {error && <div style={{ color: "#b03030", fontSize: 13, marginBottom: 6 }}>{error}</div>}
      {!summary && !error && (
        <div style={{ fontSize: 13, color: "#777" }}>
          No search yet. Seat the net (engine started with <code>serve --lattice-net</code>) and let it move, or analyse the position.
        </div>
      )}
      {summary?.kill && (
        <div style={{ fontSize: 13 }}>
          No search: the mover kills the enemy necromancer — <code>{summary.kill}</code>.
        </div>
      )}

      {summary && t1 && (
        <div style={{ display: "grid", gridTemplateColumns: `minmax(320px, 1.1fr) ${Math.ceil(SVG_W)}px minmax(360px, 1.2fr)`, gap: "1rem", alignItems: "start" }}>
          {/* Tier 1 */}
          <div style={{ minWidth: 0 }}>
            <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>Tier 1 — complete turns</div>
            <Crumbs
              items={t1Path.map((p) => p.label)}
              onPick={(i) => setT1Path(t1Path.slice(0, i + 1))}
              onHover={(i) => {
                const p = i == null ? null : t1Path[i];
                setPreview(p?.from && p.full ? { board: p.from, hl: p.full, caption: `${p.full} (on the position it was played from)` } : null);
              }}
            />
            {summary.visits != null && summary.visits > 1 && (
              <div style={{ fontSize: 12, color: "#555", marginBottom: 4, display: "flex", alignItems: "center", gap: 6 }} title="show the tree as it stood after the search's first k visits">
                first
                <input
                  type="range"
                  min={1}
                  max={summary.visits}
                  value={k ?? summary.visits}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setK(v >= summary.visits! ? null : v);
                  }}
                  style={{ width: 200 }}
                />
                <span style={{ fontVariantNumeric: "tabular-nums", minWidth: 80 }}>
                  {k ?? summary.visits} / {summary.visits} visits
                </span>
                {k != null && (
                  <button style={{ fontSize: 11 }} onClick={() => setK(null)}>
                    all
                  </button>
                )}
              </div>
            )}
            <div style={{ fontSize: 12, color: "#555", marginBottom: 4 }}>
              {t1.n} visits, value <Val v={t1.q} /> for the mover
              {t1.lattice && <> · lattice {t1.lattice.nodes.toLocaleString()} nodes, {t1.lattice.sinks} turns found</>}
            </div>
            <div style={{ maxHeight: 460, overflow: "auto" }}>
              <table style={{ borderCollapse: "collapse", width: "100%" }}>
                <thead>
                  <tr>
                    <th style={th}>turn</th>
                    <th style={th} title="visit share (blue) over prior (gold)">visits</th>
                    <th style={th} title="search value as the search backs it up and selects by (the power mean of the replies' values under bp=p, so it follows the opponent's best replies; hover a cell for the plain mean), 0 = loss .. 1 = win for the side choosing it">Q</th>
                    <th style={th} title="the net's own value of the position after this turn (no search), 0 = loss .. 1 = win for the side choosing it">net</th>
                    <th style={th} title={FOUND_TITLE}>found</th>
                    <th style={th} title={LATEST_TITLE}>latest</th>
                    <th style={th}></th>
                  </tr>
                </thead>
                <tbody>
                  {(allRows ? t1.children : t1.children.slice(0, ROWS)).map((c) => {
                    const chosen = t1.chosen === c.t;
                    return (
                      <tr
                        key={c.t}
                        onMouseEnter={() => setPreview({ board: t1.board, hl: c.label, caption: c.label })}
                        onMouseLeave={() => setPreview(null)}
                        style={{ background: chosen ? "#fff4d6" : undefined }}
                      >
                        <td style={{ ...td, whiteSpace: "normal", maxWidth: 260, fontSize: 12 }} title={c.label}>
                          {chosen && <span title="played">★ </span>}
                          {c.label}
                          {c.terminal && <span style={{ color: "#b05" }}> (ends game)</span>}
                        </td>
                        <td style={td}>
                          <Bar share={t1Sc.v(c.n)} ghost={t1Sc.p(c.prior)} /> <span style={{ fontSize: 12 }}>{c.n}</span>
                        </td>
                        <td style={td} title={c.mean != null ? `plain mean of its returns: ${c.mean.toFixed(3)}` : undefined}>
                          <Val v={c.q} />
                        </td>
                        <td style={td}><Val v={c.sv} /></td>
                        <td style={td}><Found c={c} /></td>
                        <td style={td}><Latest c={c} /></td>
                        <td style={td}>
                          {c.expanded && (
                            <button
                              style={{ fontSize: 11 }}
                              onClick={() => {
                                setPreview(null);
                                setT1Path([...t1Path, { t: c.t, label: c.label.length > 40 ? c.label.slice(0, 40) + "…" : c.label, full: c.label, from: t1.board }]);
                              }}
                              title="the opponent's replies and this position's lattice"
                            >
                              open
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {t1.children.length > ROWS && (
                <button style={{ marginTop: 4, fontSize: 12 }} onClick={() => setAllRows(!allRows)}>
                  {allRows ? `show the top ${ROWS}` : `show all ${t1.children.length} turns`}
                </button>
              )}
            </div>
          </div>

          {/* The board */}
          <div style={{ textAlign: "center" }}>
            {shown && <TurnBoard pos={shown.board} label={shown.label} hl={shown.hl} />}
            {/* Fixed size: a hovered turn's caption must not resize the
                columns (that re-wraps the tables under the pointer, which
                leaves the row and flips the board back and forth). */}
            <div
              style={{
                fontSize: 12,
                color: "#555",
                width: Math.ceil(SVG_W),
                height: "4.2em",
                lineHeight: "1.4em",
                margin: "4px auto 0",
                overflow: "hidden",
                display: "-webkit-box",
                WebkitLineClamp: 3,
                WebkitBoxOrient: "vertical",
              }}
              title={shown?.caption}
            >
              {shown?.caption}
            </div>
          </div>

          {/* Tier 2 */}
          <div style={{ minWidth: 0 }}>
            <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>Tier 2 — the lattice of this turn</div>
            {!t1.lattice && <div style={{ fontSize: 13, color: "#777" }}>This position was never searched at tier 2.</div>}
            {t1.lattice && (
              <>
                <Crumbs items={latPath.map((p) => p.label)} onPick={(i) => setLatPath(latPath.slice(0, i + 1))} />
                {lat && (
                  <div style={{ fontSize: 12, color: "#555", marginBottom: 4 }}>
                    {lat.kind === "sink" ? (
                      <>complete turn, net value <Val v={lat.value} /></>
                    ) : lat.kind === "dead" ? (
                      <span style={{ color: "#b03030" }}>dead: cannot be completed to a legal turn</span>
                    ) : !lat.expanded ? (
                      <>{lat.stage}: not expanded (never visited)</>
                    ) : (
                      <>
                        deciding <strong>{lat.stage}</strong> · {lat.decided} decided · {lat.n?.toFixed(0)} visits, Q <Val v={lat.q} />, complete turns below {lat.sn?.toFixed(0)} (mean <Val v={lat.sq} />)
                      </>
                    )}
                  </div>
                )}
                <div style={{ maxHeight: 460, overflow: "auto" }}>
                  {lat?.expanded && forced.length > 0 && (
                    <div style={{ fontSize: 12, color: "#666", margin: "0 0 6px" }}>
                      {open_.length === 0 && (
                        <button style={{ fontSize: 11, marginRight: 6 }} onClick={() => void skipForced()} title="follow the forced commitments to the first real decision">
                          skip forced ▸
                        </button>
                      )}
                      forced:{" "}
                      {forced.map((g, i) => {
                        const k = g.ks.find((x) => !x.dead) ?? g.ks[0];
                        const go = k.child != null && !k.dead;
                        return (
                          <span key={g.v}>
                            {i > 0 && ", "}
                            {go ? (
                              <button style={crumb} onClick={() => setLatPath([...latPath, { node: k.child!, label: k.label }])}>{k.label}</button>
                            ) : (
                              k.label
                            )}
                          </span>
                        );
                      })}
                    </div>
                  )}
                  {lat?.expanded &&
                    open_.map((g) => (
                      <table key={g.v} style={{ borderCollapse: "collapse", width: "100%", marginBottom: 8 }}>
                        <thead>
                          <tr>
                            <th style={th}>{g.ks[0].cell}</th>
                            <th style={th} title="visit share in this variable (blue) over the prior (gold)">prior / visits</th>
                            <th style={th} title="tier-2 search value: the mean of the values backed up through this commitment (the net's partial-turn values included), 0 = loss .. 1 = win for the side to move">Q</th>
                            <th style={th} title="the tier-1 turns through this commitment: their visit-weighted mean value and visits (one hex's options split the node's visits); computed as generation computes tier-1 marginals">turns</th>
                            <th style={th} title="the net's own value of the partial turn with this commitment added (no search)">net</th>
                          </tr>
                        </thead>
                        <tbody>
                          {g.ks.map((k) => (
                            <tr
                              key={k.k}
                              onMouseEnter={() => setPreview({ board: t1.board, label: commits, hl: k.label, caption: [...commits, k.label].join(", ") })}
                              onMouseLeave={() => setPreview(null)}
                              style={{ opacity: k.dead ? 0.45 : 1, cursor: k.child != null && !k.dead ? "pointer" : "default" }}
                              onClick={() => {
                                if (k.child != null && !k.dead) {
                                  setPreview(null);
                                  setLatPath([...latPath, { node: k.child, label: k.label }]);
                                }
                              }}
                              title={k.child != null && !k.dead ? "open this commitment" : k.dead ? "refuted" : "never created"}
                            >
                              <td style={{ ...td, textDecoration: k.dead ? "line-through" : undefined }}>
                                {k.child != null && !k.dead ? "▸ " : "  "}
                                {k.label}
                              </td>
                              <td style={td}>
                                <Bar share={shareScale(g.ks.map((x) => x.n), g.ks.map((x) => x.prior)).v(k.n)} ghost={shareScale(g.ks.map((x) => x.n), g.ks.map((x) => x.prior)).p(k.prior)} width={80} /> <span style={{ fontSize: 11, color: "#666" }}>{pct(k.prior)}</span>
                              </td>
                              <td style={td}><Val v={k.q} /></td>
                              <td style={td}>
                                <Val v={k.sq} /> <span style={{ fontSize: 11, color: "#888" }}>{k.sn > 0 ? `(${k.sn.toFixed(0)})` : ""}</span>
                              </td>
                              <td style={td}><Val v={k.v} /></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    ))}
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
