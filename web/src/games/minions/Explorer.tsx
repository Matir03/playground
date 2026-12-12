/** Training-data explorer for the Minions turn-lattice cycle.
 *
 * Reads the logs the cycle writes (served by `web/explorer-plugin.ts`):
 * - self-play games (`lattice-gen --game-log`): each turn's position, the
 *   tier-1 search (top turns, visits, values, priors), the turn picked from
 *   it, the anchored tier-2 search the played turn was drawn from (the
 *   complete turns it reached, and its record: the commitments made and each
 *   kid's target), and the turn played;
 * - the rooted phase's tier-2 records (a sample);
 * - gate and self-check games (`steps-match --game-log`): both seats'
 *   searches, so a candidate's play can be set against the champion's.
 *
 * Two sources can be compared side by side (e.g. a gate against the one four
 * generations back), and every game replays turn by turn with the played
 * turn, visual diffs, and structured turn breakdowns drawn alongside the board.
 */

import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useShortcuts } from "../../lib/shortcuts";
import { getUrlParam, setUrlParams } from "../../lib/urlState";
import {
  type BoardSize,
  type DecodedBoard,
  pieceSide,
  tryDecodeBoard,
  unitCouldAttack,
} from "./boardModel";
import { diffPositions } from "./diff";
import { TurnBreakdownCard, VariantBadge } from "./InspectorHud";
import { TurnBoard } from "./TurnBoard";
import { marksOf, varCellOf } from "./turnLabels";

// ── the logs ─────────────────────────────────────────────────────────────────

interface Source {
  src: string;
  kind: "selfplay" | "match";
  label: string;
  gen: number | null;
  lineage?: string;
  spells?: boolean;
}

interface CheckpointInfo {
  lineage: string;
  name: string;
  gen: number;
  spells: boolean;
  has_onnx: boolean;
  has_meta: boolean;
}

interface Summary {
  i: number;
  unfinished: boolean;
  /** 0 in progress, 1 first (yellow) wins, 2 second wins, 3 draw. */
  winner: number;
  a?: string;
  b?: string;
  a_first?: boolean;
  pair?: number;
  board_n?: 7 | 10 | null;
  turn_cap?: number;
  spells_enabled?: boolean;
  start_turn: number | null;
  final_turn: number | null;
  n_turns: number;
  kids: number | null;
  visits: number | null;
  top_share: number | null;
  played_top: number | null;
  picked_top: number | null;
  played_q?: number | null;
  refuted_fav?: number;
  fallback: number;
  anchored: number;
  value_dev: number | null;
  a_turns: number;
  shadowed: number;
  agree: number | null;
  regret: number | null;
  outside: number | null;
  vdiff: number | null;
}

/** A root search as the match log writes it (the mover's, or the shadow's). */
interface Search {
  visits?: number;
  kids?: number;
  value?: number;
  secs?: number;
  cands?: Cand[];
  played?: string;
  necro_kill?: boolean;
}

interface Cand {
  label: string;
  n: number;
  q: number | null;
  prior?: number | null;
  picked?: boolean;
  /** The found-th tier-1 turn the root's search found, during its
   *  found_visit-th visit (logs from 2026-10-19 on). */
  found?: number;
  found_visit?: number;
}

const FOUND_TITLE = "#k @v: the k-th turn the root's tier-1 search found (in order of discovery), during its v-th visit";

function Found({ c }: { c: Cand }) {
  return c.found != null ? (
    <>
      #{c.found} <span style={{ color: "var(--text-muted)" }}>@{c.found_visit}</span>
    </>
  ) : (
    <>–</>
  );
}

interface T2Kid {
  /** The variable (cell) this choice decides; older logs lack it. */
  var?: number;
  label: string;
  /** Max record's policy weight: exp((target - the variable's best) / tau). */
  n: number;
  /** Best completion value through this choice (the max record). */
  target: number | null;
  /** Mean record's policy weight and value target. */
  w_mean?: number | null;
  mean: number | null;
  /** Descents of the search that went through this choice. */
  returns: number;
}

interface T2Rec {
  pos: string;
  turn: number;
  side: number;
  commits: string[];
  n: number;
  q: number | null;
  kids: T2Kid[];
}

interface Turn {
  pos: string;
  turn: number;
  side: number;
  mover?: "a" | "b";
  visits?: number;
  kids?: number;
  value?: number;
  secs?: number;
  cands?: Cand[];
  picked?: string;
  picked_n?: number;
  played?: string;
  necro_kill?: boolean;
  /** Featured games: the other net's search of the same position. */
  shadow?: Search | null;
  anchor?: {
    from: "anchor" | "fallback";
    reached: { label: string; n: number; v: number; played: boolean }[];
    n_reached: number;
    record: T2Rec | null;
  };
}

interface Game {
  unfinished?: boolean;
  winner: number;
  final?: string;
  final_turn?: number;
  a?: string;
  b?: string;
  a_first?: boolean;
  pair?: number;
  turns: Turn[];
}

const isAbortError = (e: unknown): boolean =>
  (e instanceof DOMException && e.name === "AbortError") ||
  (e instanceof Error && e.name === "AbortError");

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return (await r.json()) as T;
}

const shortNet = (s?: string) => (s ? s.replace(/^.*\//, "").replace(/^(.*:)?/, "") : "?");
const fmt = (x: number | null | undefined, d = 2) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(d));
const signedFmt = (x: number, d = 3) => `${x >= 0 ? "+" : ""}${x.toFixed(d)}`;
const pct = (x: number | null | undefined) => (x == null || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(0)}%`);
const mean = (xs: (number | null | undefined)[]) => {
  const v = xs.filter((x): x is number => x != null && !Number.isNaN(x));
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
};

/** Whether seat A won a match game. */
const aWon = (g: { winner: number; a_first?: boolean }) =>
  (g.winner === 1 && g.a_first) || (g.winner === 2 && g.a_first === false);
const aLost = (g: { winner: number; a_first?: boolean }) =>
  (g.winner === 2 && g.a_first) || (g.winner === 1 && g.a_first === false);

/** Refuted favorite: the max-visit child has finite Q and trails an n >= 15
 *  sibling by at least 0.20 Q. */
interface RefutedFavorite {
  fav: Cand;
  bestAlt: Cand;
  gap: number;
}

function refutedFavoriteInfo(cands?: Cand[]): RefutedFavorite | null {
  if (!cands || cands.length < 2) return null;
  let fav = cands[0];
  for (const c of cands) {
    if (c.n > fav.n) fav = c;
  }
  if (fav.q == null || !Number.isFinite(fav.q)) return null;
  let bestAlt: Cand | null = null;
  for (const c of cands) {
    if (c === fav || c.n < 15 || c.q == null || !Number.isFinite(c.q)) continue;
    if (c.q - fav.q >= 0.2 && (!bestAlt || c.q > (bestAlt.q ?? -Infinity))) {
      bestAlt = c;
    }
  }
  return bestAlt ? { fav, bestAlt, gap: (bestAlt.q as number) - fav.q } : null;
}

function hasShadowCands(sh: Search | null | undefined): sh is Search & { cands: Cand[] } {
  return Boolean(sh && Array.isArray(sh.cands) && sh.cands.length > 0);
}

// ── aggregate stats ──────────────────────────────────────────────────────────

interface Stat {
  key: string;
  label: string;
  value: (s: Summary[]) => string;
  hint?: string;
}

const done = (s: Summary[]) => s.filter((g) => !g.unfinished);

const STATS: Stat[] = [
  { key: "games", label: "games (finished)", value: (s) => `${s.length} (${done(s).length})` },
  {
    key: "first",
    label: "yellow / blue / draw",
    hint: "who won the finished games, by colour (yellow moves first)",
    value: (s) => {
      const d = done(s);
      const n = Math.max(1, d.length);
      const c = (w: number) => d.filter((g) => g.winner === w).length / n;
      return `${pct(c(1))} / ${pct(c(2))} / ${pct(c(3))}`;
    },
  },
  {
    key: "len",
    label: "final turn (mean)",
    value: (s) => fmt(mean(done(s).map((g) => g.final_turn)), 1),
  },
  {
    key: "early",
    label: "ended before the cap",
    hint: "finished games ended by a necromancer kill or graveyard win before reaching their turn cap",
    value: (s) => {
      const d = done(s);
      return pct(
        d.filter((g) => {
          const cap = g.turn_cap ?? 30;
          return cap === 0 || (g.final_turn ?? cap) < cap;
        }).length / Math.max(1, d.length),
      );
    },
  },
  { key: "start", label: "start turn (mean)", value: (s) => fmt(mean(s.map((g) => g.start_turn)), 1) },
  { key: "kids", label: "root turns per search", value: (s) => fmt(mean(s.map((g) => g.kids)), 1) },
  { key: "visits", label: "root visits", value: (s) => fmt(mean(s.map((g) => g.visits)), 0) },
  {
    key: "top",
    label: "top turn's visit share",
    hint: "how concentrated the root search is",
    value: (s) => pct(mean(s.map((g) => g.top_share))),
  },
  {
    key: "ptop",
    label: "played = most visited",
    value: (s) => pct(mean(s.map((g) => g.played_top))),
  },
  {
    key: "pick",
    label: "picked = most visited",
    hint: "self-play: the noisy pick from root visits, before the anchored search",
    value: (s) => pct(mean(s.map((g) => g.picked_top))),
  },
  {
    key: "played_q",
    label: "played turn Q (mean)",
    hint: "mean search Q of the played turn (compare against root value for bp=inf root-max outliers)",
    value: (s) => fmt(mean(s.map((g) => g.played_q)), 3),
  },
  {
    key: "refuted_fav",
    label: "refuted-favorite turns",
    hint: "turns where the max-visit child trails an n >= 15 sibling by >= 0.20 Q",
    value: (s) => {
      const total = s.reduce((acc, g) => acc + (g.refuted_fav ?? 0), 0);
      const games = s.filter((g) => (g.refuted_fav ?? 0) > 0).length;
      return total > 0 ? `${total} (${games} games)` : "0";
    },
  },
  {
    key: "fb",
    label: "anchor fallbacks",
    hint: "anchored searches that reached no complete turn, so the picked turn was played",
    value: (s) => {
      const a = s.reduce((x, g) => x + g.anchored, 0);
      return a ? `${pct(s.reduce((x, g) => x + g.fallback, 0) / a)} of ${a}` : "–";
    },
  },
  {
    key: "dev",
    label: "|root value − 0.5|",
    hint: "how decided the searched positions look to the net",
    value: (s) => fmt(mean(s.map((g) => g.value_dev)), 3),
  },
  {
    key: "agree",
    label: "played turn = other net's top",
    hint: "featured games: the mover's turn is among the other net's most-visited turns (visit ties count)",
    value: (s) => (s.some((g) => g.shadowed) ? pct(mean(s.filter((g) => g.shadowed).map((g) => g.agree))) : "–"),
  },
  {
    key: "regret",
    label: "other net's regret on the played turn",
    hint: "featured games: the other net's best Q minus its Q of the mover's turn, where it searched that turn (0 = it rates it as good as its own pick)",
    value: (s) => (s.some((g) => g.shadowed) ? fmt(mean(s.filter((g) => g.shadowed).map((g) => g.regret)), 3) : "–"),
  },
  {
    key: "outside",
    label: "played turn outside the other's logged turns",
    hint: "featured games: the other net did not search the mover's turn at the root (--shadow logs all root turns)",
    value: (s) => (s.some((g) => g.shadowed) ? pct(mean(s.filter((g) => g.shadowed).map((g) => g.outside))) : "–"),
  },
  {
    key: "vdiff",
    label: "|value(mover) − value(other)|",
    hint: "featured games: the two nets' root values of the same position, mean absolute gap",
    value: (s) => (s.some((g) => g.shadowed) ? fmt(mean(s.filter((g) => g.shadowed).map((g) => g.vdiff)), 3) : "–"),
  },
  {
    key: "ascore",
    label: "A score (matches)",
    value: (s) => {
      const d = done(s).filter((g) => g.a !== undefined);
      if (!d.length) return "–";
      const w = d.filter(aWon).length;
      const l = d.filter(aLost).length;
      return `${fmt((w + 0.5 * (d.length - w - l)) / d.length, 3)} (${w}-${l})`;
    },
  },
  {
    key: "alen",
    label: "length of A's wins / losses",
    value: (s) => {
      const d = done(s).filter((g) => g.a !== undefined);
      if (!d.length) return "–";
      return `${fmt(mean(d.filter(aWon).map((g) => g.final_turn)), 1)} / ${fmt(mean(d.filter(aLost).map((g) => g.final_turn)), 1)}`;
    },
  },
];

function StatsTable({ cols }: { cols: { id: string; label: string; s: Summary[] }[] }) {
  return (
    <div className="panel-card" style={{ padding: "0.5rem 0.75rem", marginBottom: "0.9rem", overflowX: "auto" }}>
      <table className="data-table data-table--compact" style={{ width: "auto", minWidth: 340 }}>
        <thead>
          <tr>
            <th>Metric</th>
            {cols.map((c) => (
              <th key={c.id} style={{ textAlign: "right" }}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {STATS.map((st) => (
            <tr key={st.key} title={st.hint}>
              <td style={{ color: "var(--text-muted)" }}>{st.label}</td>
              {cols.map((c) => (
                <td key={c.id} style={{ textAlign: "right" }}>
                  {st.value(c.s)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ── tier-1 candidates (sortable, filterable, side-by-side compare) ───────────

type CandSortKey = "n" | "q" | "prior" | "found" | "found_visit";

const numCell: React.CSSProperties = { textAlign: "right", fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" };

function CandTable({
  cands,
  played,
  picked,
  board,
  refuted,
  compareLabels,
  onToggleCompare,
  onClearCompare,
  onHover,
}: {
  cands: Cand[];
  played?: string;
  picked?: string;
  board: DecodedBoard | null;
  refuted: RefutedFavorite | null;
  compareLabels: string[];
  onToggleCompare: (label: string) => void;
  onClearCompare: () => void;
  onHover: (l?: string) => void;
}) {
  const [sortKey, setSortKey] = useState<CandSortKey>("n");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [query, setQuery] = useState("");

  const total = useMemo(() => cands.reduce((a, c) => a + c.n, 0), [cands]);

  const toggleSort = (k: CandSortKey) => {
    if (sortKey === k) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortKey(k);
      setSortDir(k === "found" || k === "found_visit" ? "asc" : "desc");
    }
  };

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q ? cands.filter((c) => c.label.toLowerCase().includes(q)) : [...cands];
    const dir = sortDir === "desc" ? -1 : 1;
    const valOf = (c: Cand): number | null => {
      switch (sortKey) {
        case "n": return c.n;
        case "q": return c.q ?? null;
        case "prior": return c.prior ?? null;
        case "found": return c.found ?? null;
        case "found_visit": return c.found_visit ?? null;
      }
    };
    list.sort((a, b) => {
      const av = valOf(a);
      const bv = valOf(b);
      if (av == null && bv == null) return b.n - a.n;
      if (av == null) return 1;
      if (bv == null) return -1;
      if (av !== bv) return (av - bv) * dir;
      return b.n - a.n;
    });
    return list;
  }, [cands, query, sortKey, sortDir]);

  const arrow = (k: CandSortKey) => (sortKey === k ? (sortDir === "desc" ? " ▾" : " ▴") : "");
  const comparedCands = useMemo(
    () => compareLabels.map((lbl) => cands.find((c) => c.label === lbl)).filter((c): c is Cand => Boolean(c)),
    [compareLabels, cands],
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
      <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter candidates (e.g. Z, @, ✕, c0)…"
          style={{
            flex: "1 1 180px",
            maxWidth: 280,
            padding: "0.22rem 0.5rem",
            fontSize: "0.8rem",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border)",
            background: "var(--surface)",
          }}
        />
        <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
          {filtered.length}/{cands.length} · click 2 rows to compare
        </span>
        {compareLabels.length > 0 && (
          <button type="button" className="btn btn--sm btn--subtle" onClick={onClearCompare}>
            Clear compare ({compareLabels.length}/2)
          </button>
        )}
      </div>

      <div style={{ maxHeight: 360, overflowY: "auto", border: "1px solid var(--border)", borderRadius: "var(--radius-sm)" }}>
        <table className="data-table data-table--compact data-table--sticky">
          <thead>
            <tr>
              <th>turn</th>
              <th style={{ ...numCell, cursor: "pointer" }} onClick={() => toggleSort("n")}>
                visits{arrow("n")}
              </th>
              <th style={{ ...numCell, cursor: "pointer" }} onClick={() => toggleSort("q")}>
                Q{arrow("q")}
              </th>
              <th style={{ ...numCell, cursor: "pointer" }} onClick={() => toggleSort("prior")}>
                prior{arrow("prior")}
              </th>
              <th style={{ ...numCell, cursor: "pointer" }} onClick={() => toggleSort("found")} title={FOUND_TITLE}>
                found{arrow("found")}
              </th>
              <th
                style={{ ...numCell, cursor: "pointer" }}
                onClick={() => toggleSort("found_visit")}
                title="Root visit index on which this turn was discovered"
              >
                @visit{arrow("found_visit")}
              </th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((c, k) => {
              const cmpIdx = compareLabels.indexOf(c.label);
              const isPlayed = c.label === played;
              const isPicked = c.label === picked;
              const isRefFav = refuted?.fav.label === c.label;
              const isRefAlt = refuted?.bestAlt.label === c.label;
              return (
                <tr
                  key={`${c.label}-${k}`}
                  onMouseEnter={() => onHover(c.label)}
                  onMouseLeave={() => onHover(undefined)}
                  onClick={() => onToggleCompare(c.label)}
                  className={cmpIdx >= 0 ? "is-selected" : undefined}
                  style={{
                    cursor: "pointer",
                    background:
                      cmpIdx >= 0
                        ? undefined
                        : isPlayed
                          ? "rgba(22, 163, 74, 0.12)"
                          : isPicked
                            ? "rgba(234, 179, 8, 0.14)"
                            : undefined,
                  }}
                >
                  <td className="mono" style={{ fontSize: "0.75rem" }}>
                    {cmpIdx >= 0 && (
                      <span className="badge badge--accent" style={{ marginRight: 4, padding: "0 0.35rem" }}>
                        {cmpIdx === 0 ? "A" : "B"}
                      </span>
                    )}
                    {c.label}
                    {isPlayed && <strong style={{ color: "var(--ok)" }}> ← played</strong>}
                    {isPicked && !isPlayed && <strong style={{ color: "var(--warn)" }}> ← picked</strong>}
                    {isRefFav && (
                      <span className="badge badge--danger" style={{ marginLeft: 4, padding: "0 0.35rem" }}>
                        refuted fav
                      </span>
                    )}
                    {isRefAlt && (
                      <span className="badge badge--ok" style={{ marginLeft: 4, padding: "0 0.35rem" }}>
                        +{refuted!.gap.toFixed(2)} Q
                      </span>
                    )}
                  </td>
                  <td style={numCell}>
                    {c.n} <span style={{ color: "var(--text-muted)" }}>({pct(c.n / Math.max(1, total))})</span>
                  </td>
                  <td style={numCell}>{fmt(c.q, 3)}</td>
                  <td style={numCell}>{c.prior != null ? pct(c.prior) : "–"}</td>
                  <td style={numCell}>
                    <Found c={c} />
                  </td>
                  <td style={numCell}>{c.found_visit != null ? `@${c.found_visit}` : "–"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {comparedCands.length === 2 && (
        <div
          className="panel-card"
          style={{ padding: "0.65rem 0.8rem", display: "flex", flexDirection: "column", gap: "0.5rem" }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}>
            <strong style={{ fontSize: "0.85rem" }}>Side-by-side candidate comparison</strong>
            <button type="button" className="btn btn--sm btn--subtle" onClick={onClearCompare}>
              ✕ Close
            </button>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: "0.75rem" }}>
            {comparedCands.map((c, idx) => (
              <div
                key={c.label}
                onMouseEnter={() => onHover(c.label)}
                onMouseLeave={() => onHover(undefined)}
                style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}
              >
                <div style={{ display: "flex", gap: "0.4rem", alignItems: "center", flexWrap: "wrap", fontSize: "0.78rem" }}>
                  <span className="badge badge--accent">{idx === 0 ? "A" : "B"}</span>
                  <span>
                    <strong>{c.n}</strong> visits ({pct(c.n / Math.max(1, total))})
                  </span>
                  <span>
                    Q <strong>{fmt(c.q, 3)}</strong>
                  </span>
                  {c.prior != null && <span>prior {pct(c.prior)}</span>}
                  {c.found != null && (
                    <span>
                      <Found c={c} />
                    </span>
                  )}
                </div>
                <TurnBreakdownCard
                  labels={c.label}
                  board={board}
                  compact
                  title={
                    <span className="mono" style={{ fontSize: "0.76rem", fontWeight: 600 }}>
                      {c.label}
                    </span>
                  }
                />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ── tier-2 record view ───────────────────────────────────────────────────────

/** A variable key + hex cell index for a kid, supporting both 7×7 and 10×10
 *  via `varCellOf` (no hardcoded `[a-g]\d`). */
function varOf(k: T2Kid, n: BoardSize): { key: string; cellIdx: number | null } {
  const parsed = varCellOf(k.label, n);
  if (k.var != null) {
    return {
      key: String(k.var),
      cellIdx: parsed?.idx ?? (Number.isInteger(k.var) && k.var >= 0 && k.var < n * n ? k.var : null),
    };
  }
  return parsed ? { key: parsed.cell, cellIdx: parsed.idx } : { key: k.label, cellIdx: null };
}

function T2View({
  rec,
  hideIdle,
  onHover,
}: {
  rec: T2Rec;
  hideIdle: boolean;
  onHover?: (label?: string) => void;
}) {
  const board = useMemo(() => tryDecodeBoard(rec.pos), [rec.pos]);
  const boardN: BoardSize = board?.n ?? 7;
  const idle = (l: string) => l.startsWith("spare ") || l.startsWith("no spawn");
  const commits = hideIdle ? rec.commits.filter((c) => !idle(c)) : rec.commits;

  const { shown, forcedCount, hasMean } = useMemo(() => {
    const groups = new Map<string, { cellIdx: number | null; kids: T2Kid[] }>();
    for (const k of rec.kids) {
      const v = varOf(k, boardN);
      let g = groups.get(v.key);
      if (!g) {
        g = { cellIdx: v.cellIdx, kids: [] };
        groups.set(v.key, g);
      } else if (g.cellIdx === null && v.cellIdx !== null) {
        g.cellIdx = v.cellIdx;
      }
      g.kids.push(k);
    }
    const all = [...groups.values()].map(({ cellIdx, kids: ks }) => {
      const sm = ks.reduce((a, k) => a + (k.w_mean ?? 0), 0);
      const sx = ks.reduce((a, k) => a + k.n, 0);
      const isFriendlyMoveVar =
        board !== null &&
        cellIdx !== null &&
        board.cells[cellIdx] !== 0 &&
        pieceSide(board.cells[cellIdx]) === board.side &&
        ks.some((k) => k.label.startsWith("move ") || k.label.startsWith("hold "));
      const couldAttack = isFriendlyMoveVar && cellIdx !== null ? unitCouldAttack(board, cellIdx) : false;
      const items = ks
        .map((k) => ({ ...k, pm: sm > 0 ? (k.w_mean ?? 0) / sm : null, px: sx > 0 ? k.n / sx : null }))
        .sort((a, b) => (b.mean ?? -1) - (a.mean ?? -1));
      return { items, couldAttack };
    });
    const forced = all.filter((g) => g.items.length === 1);
    const open = all.filter((g) => g.items.length > 1).sort((a, b) => b.items.length - a.items.length);
    return {
      shown: hideIdle ? open : [...open, ...forced],
      forcedCount: forced.length,
      hasMean: rec.kids.some((k) => k.w_mean != null),
    };
  }, [rec.kids, board, boardN, hideIdle]);

  return (
    <div style={{ fontSize: "0.8rem" }}>
      <div style={{ marginBottom: 4 }}>
        <strong>
          commitments so far ({rec.commits.length}
          {hideIdle ? `, ${rec.commits.length - commits.length} idle hidden` : ""}):
        </strong>{" "}
        <span className="mono" style={{ fontSize: "0.75rem" }}>
          {commits.join(" · ") || "none (turn start)"}
        </span>
      </div>
      <div style={{ marginBottom: 6, color: "var(--text-muted)", fontSize: "0.76rem" }}>
        {fmt(rec.n, 0)} descents from this node, each ending at a complete turn. Per choice: the descents through it, the
        best and mean value of the complete turns they reached, and the policy target (per variable, softmax of the
        values at τ 0.02). <strong>The cycle trains on the mean record</strong> (value = mean, policy from the means);
        the best-value column is the old max record.
        {hideIdle && forcedCount > 0 && <> {forcedCount} variables with a single choice hidden.</>}
        {onHover && <> Hover any row to highlight it on the hex board.</>}
      </div>
      <div style={{ maxHeight: 420, overflowY: "auto", border: "1px solid var(--border)", borderRadius: "var(--radius-sm)" }}>
        <table className="data-table data-table--compact data-table--sticky">
          <thead>
            <tr>
              <th>choice</th>
              <th style={numCell} title="descents through this choice">descents</th>
              <th style={numCell} title="mean value of the complete turns reached through it (trained)">mean ✓</th>
              {hasMean && (
                <th style={numCell} title="policy target from the means, within the variable (trained)">
                  policy ✓
                </th>
              )}
              <th style={numCell} title="best complete turn through it (max record, not trained)">best</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((g, gi) =>
              g.items.map((k, i) => (
                <tr
                  key={`${gi}-${i}`}
                  onMouseEnter={onHover ? () => onHover(k.label) : undefined}
                  onMouseLeave={onHover ? () => onHover(undefined) : undefined}
                  style={{
                    borderTop: i === 0 ? "2px solid var(--border)" : undefined,
                    cursor: onHover ? "pointer" : undefined,
                  }}
                >
                  <td className="mono" style={{ fontSize: "0.75rem" }}>
                    {k.label}
                    {i === 0 && g.couldAttack && (
                      <span
                        className="badge badge--warn"
                        style={{ marginLeft: 6, padding: "0 0.35rem" }}
                        title="This friendly unit has an enemy within speed + range (unitCouldAttack)"
                      >
                        ⚔ couldAttack
                      </span>
                    )}
                  </td>
                  <td style={numCell}>{fmt(k.returns, 0)}</td>
                  <td style={numCell}>{fmt(k.mean, 3)}</td>
                  {hasMean && <td style={numCell}>{pct(k.pm)}</td>}
                  <td style={{ ...numCell, color: "var(--text-muted)" }}>{fmt(k.target, 3)}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ── shadow compare ───────────────────────────────────────────────────────────

/** Where `label` sits in a search: rank among the logged turns, visits, Q; null if absent. */
function rankIn(cands: Cand[], visits: number, label?: string) {
  if (!label || cands.length === 0) return null;
  const sorted = [...cands].sort((a, b) => b.n - a.n);
  const i = sorted.findIndex((c) => c.label === label);
  return i < 0 ? null : { rank: i + 1, c: sorted[i], share: sorted[i].n / Math.max(1, visits) };
}

function ShadowCompare({ t, onHover }: { t: Turn; onHover: (l?: string) => void }) {
  const sh = t.shadow;
  if (!hasShadowCands(sh)) return null;
  const mineCands = t.cands ?? [];
  const shCands = sh.cands;
  const mineVisits = t.visits ?? 0;
  const shVisits = sh.visits ?? 0;
  const mineVal = t.value ?? NaN;
  const shVal = sh.value ?? NaN;
  const me = (t.mover ?? "a").toUpperCase();
  const other = me === "A" ? "B" : "A";

  const topOf = (cands: Cand[]) => {
    if (cands.length === 0) return new Set<string>();
    let m = -Infinity;
    for (const c of cands) if (c.n > m) m = c.n;
    return new Set(cands.filter((c) => c.n === m).map((c) => c.label));
  };
  const regret = (cands: Cand[], label?: string) => {
    if (!label) return null;
    const qs = cands.filter((c) => c.q != null && Number.isFinite(c.q));
    const c = qs.find((x) => x.label === label);
    if (!c || qs.length === 0) return null;
    let best = -Infinity;
    for (const x of qs) if ((x.q as number) > best) best = x.q as number;
    return best - (c.q as number);
  };

  const agree = (sh.played != null && sh.played === t.played) || topOf(shCands).has(t.played ?? "");
  const tied = agree && sh.played !== t.played;
  const theirsInMine = rankIn(mineCands, mineVisits, sh.played);
  const mineInTheirs = rankIn(shCands, shVisits, t.played);
  const where = (r: ReturnType<typeof rankIn>, who: string, totalLogged: number) =>
    r
      ? `#${r.rank} for ${who} (${r.c.n} visits, ${pct(r.share)}, Q ${fmt(r.c.q, 3)})`
      : `not among the ${totalLogged} turns ${who} logged`;
  const valGap = Number.isFinite(mineVal) && Number.isFinite(shVal) ? Math.abs(mineVal - shVal) : NaN;

  return (
    <div style={{ marginBottom: 12 }}>
      <div
        style={{
          padding: "0.55rem 0.75rem",
          borderRadius: "var(--radius-sm)",
          fontSize: "0.82rem",
          marginBottom: 8,
          background: agree ? "rgba(22, 163, 74, 0.1)" : "rgba(220, 38, 38, 0.08)",
          border: `1px solid ${agree ? "rgba(22, 163, 74, 0.35)" : "rgba(220, 38, 38, 0.35)"}`,
        }}
      >
        {agree ? (
          <strong>{tied ? "The mover's turn ties for the other net's top." : "Both nets pick the same turn."}</strong>
        ) : (
          <>
            <strong>Disagreement.</strong> {me} played its #1; {other} would play a different turn.
            <div>{other}'s choice is {where(theirsInMine, me, mineCands.length)}.</div>
            <div>{me}'s choice is {where(mineInTheirs, other, shCands.length)}.</div>
            <div>
              {other}'s regret on {me}'s turn: {fmt(regret(shCands, t.played), 3)} · {me}'s regret on {other}'s turn:{" "}
              {fmt(regret(mineCands, sh.played), 3)} (best Q minus the turn's Q; – = not searched by that net)
            </div>
          </>
        )}
        <div>
          root value (for the side to move): {me} {fmt(mineVal, 3)} · {other} {fmt(shVal, 3)}{" "}
          <span style={{ color: Number.isFinite(valGap) && valGap > 0.1 ? "var(--danger)" : "var(--text-muted)" }}>
            (gap {fmt(valGap, 3)})
          </span>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: "0.75rem" }}>
        {[
          { who: `${me} (moved)`, visits: mineVisits, kids: t.kids ?? mineCands.length, cands: mineCands, played: t.played, other: sh.played },
          { who: `${other} (shadow)`, visits: shVisits, kids: sh.kids ?? shCands.length, cands: shCands, played: sh.played, other: t.played },
        ].map((col) => (
          <div key={col.who}>
            <h4 style={{ margin: "4px 0", fontSize: "0.84rem" }}>
              {col.who}: {col.visits} visits over {col.kids} turns
            </h4>
            <div style={{ maxHeight: 320, overflowY: "auto", border: "1px solid var(--border)", borderRadius: "var(--radius-sm)" }}>
              <table className="data-table data-table--compact data-table--sticky">
                <thead>
                  <tr>
                    <th>turn</th>
                    <th style={numCell}>visits</th>
                    <th style={numCell}>Q</th>
                    <th style={numCell} title={FOUND_TITLE}>found</th>
                  </tr>
                </thead>
                <tbody>
                  {[...col.cands]
                    .sort((a, b) => b.n - a.n)
                    .map((c, k) => ({ c, k }))
                    .filter(({ c, k }) => k < 12 || c.label === col.other || c.label === col.played)
                    .map(({ c, k }) => {
                      const chosen = c.label === col.played;
                      const otherPick = c.label === col.other;
                      return (
                        <tr
                          key={`${c.label}-${k}`}
                          onMouseEnter={() => onHover(c.label)}
                          onMouseLeave={() => onHover(undefined)}
                          style={{
                            background:
                              chosen && otherPick
                                ? "rgba(22, 163, 74, 0.14)"
                                : chosen
                                  ? "rgba(37, 99, 235, 0.12)"
                                  : otherPick
                                    ? "rgba(220, 38, 38, 0.1)"
                                    : undefined,
                          }}
                        >
                          <td className="mono" style={{ fontSize: "0.74rem" }}>
                            {k >= 12 && <span style={{ color: "var(--text-muted)" }}>#{k + 1} </span>}
                            {c.label}
                            {chosen && <strong> ← its pick</strong>}
                            {otherPick && !chosen && <strong> ← other's pick</strong>}
                          </td>
                          <td style={numCell}>
                            {c.n} <span style={{ color: "var(--text-muted)" }}>({pct(c.n / Math.max(1, col.visits))})</span>
                          </td>
                          <td style={numCell}>{fmt(c.q, 3)}</td>
                          <td style={numCell}>
                            <Found c={c} />
                          </td>
                        </tr>
                      );
                    })}
                </tbody>
              </table>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── turn detail ──────────────────────────────────────────────────────────────

function TurnDetail({
  t,
  prevPos,
  next,
  coords,
  hideIdle,
  clearSignal,
  onClearableChange,
}: {
  t: Turn;
  prevPos?: string;
  next?: string;
  coords: boolean;
  hideIdle: boolean;
  clearSignal: number;
  onClearableChange: (active: boolean) => void;
}) {
  const [hover, setHover] = useState<string | undefined>(undefined);
  const [t2Hover, setT2Hover] = useState<string | undefined>(undefined);
  const [compareLabels, setCompareLabels] = useState<string[]>([]);

  // Clear hover and candidate comparison whenever the displayed turn changes or Esc is pressed.
  useEffect(() => {
    setHover(undefined);
    setT2Hover(undefined);
    setCompareLabels([]);
  }, [t, clearSignal]);

  const hasClearable = hover !== undefined || t2Hover !== undefined || compareLabels.length > 0;
  useEffect(() => {
    onClearableChange(hasClearable);
  }, [hasClearable, onClearableChange]);
  useEffect(() => () => onClearableChange(false), [onClearableChange]);

  const decodedPos = useMemo(() => tryDecodeBoard(t.pos), [t.pos]);
  const decodedNext = useMemo(() => tryDecodeBoard(next), [next]);
  const afterDiff = useMemo(() => {
    if (!decodedPos || !decodedNext) return null;
    const m = t.played ? marksOf(t.played, decodedPos.n) : undefined;
    return diffPositions(decodedPos, decodedNext, m);
  }, [decodedPos, decodedNext, t.played]);

  const playedCand = useMemo(
    () => (t.played && t.cands ? t.cands.find((c) => c.label === t.played) : undefined),
    [t.played, t.cands],
  );
  const refuted = useMemo(() => refutedFavoriteInfo(t.cands), [t.cands]);
  const rootPlayedGap =
    t.value != null && playedCand?.q != null && Number.isFinite(t.value) && Number.isFinite(playedCand.q)
      ? t.value - playedCand.q
      : null;

  const shadowHasCands = hasShadowCands(t.shadow);
  const isNecroKill = Boolean(t.necro_kill || t.shadow?.necro_kill);

  const toggleCompare = useCallback((lbl: string) => {
    setCompareLabels((prev) => {
      if (prev.includes(lbl)) return prev.filter((x) => x !== lbl);
      if (prev.length < 2) return [...prev, lbl];
      return [prev[1], lbl];
    });
  }, []);
  const clearCompare = useCallback(() => setCompareLabels([]), []);

  const boardLabel = t2Hover ? t.anchor?.record?.commits : hover ?? t.played;
  const boardHl = t2Hover;
  const boardTitle = t2Hover
    ? "Anchored T2 commitments + hovered choice"
    : hover
      ? "Hovered candidate turn"
      : "Turn start · played turn drawn";

  return (
    <div className="minions-grid">
      <div className="sticky-col" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <TurnBoard
          pos={t.pos}
          prevPos={prevPos ?? null}
          label={boardLabel}
          hl={boardHl}
          coords={coords}
          title={boardTitle}
          maxWidth={380}
        />
        {shadowHasCands && t.shadow!.played && t.shadow!.played !== t.played && !hover && !t2Hover && (
          <TurnBoard
            pos={t.pos}
            label={t.shadow!.played}
            coords={coords}
            showHud={false}
            title="The other net's choice"
            maxWidth={380}
          />
        )}
        {next && (
          <TurnBoard
            pos={next}
            prevPos={t.pos}
            coords={coords}
            title="After the turn (diff vs turn start)"
            maxWidth={380}
          />
        )}
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem", minWidth: 0 }}>
        <div className="panel-card" style={{ padding: "0.75rem 0.9rem", display: "flex", flexDirection: "column", gap: "0.45rem" }}>
          <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "0.45rem", fontSize: "0.84rem" }}>
            {t.mover && (
              <span className="badge badge--accent">seat {t.mover.toUpperCase()}</span>
            )}
            {isNecroKill && (
              <span className="badge badge--danger" title="Immediate necromancer kill — search skipped">
                Necro kill
              </span>
            )}
            {refuted && (
              <span
                className="badge badge--danger"
                title={`Max-visit turn (${refuted.fav.n} visits, Q ${fmt(refuted.fav.q, 3)}) trails sibling (${refuted.bestAlt.n} visits, Q ${fmt(refuted.bestAlt.q, 3)}) by ${refuted.gap.toFixed(3)}`}
              >
                Refuted favorite (−{refuted.gap.toFixed(2)} Q)
              </span>
            )}
            {t.visits != null && (
              <span>
                <strong>{t.visits}</strong> visits over <strong>{t.kids ?? t.cands?.length ?? 0}</strong> turns
              </span>
            )}
            {t.value != null && (
              <span>
                root value <strong>{fmt(t.value, 3)}</strong>
              </span>
            )}
            {playedCand?.q != null && (
              <span>
                played Q <strong>{fmt(playedCand.q, 3)}</strong>
              </span>
            )}
            {rootPlayedGap != null && Math.abs(rootPlayedGap) >= 0.15 && (
              <span
                className="badge badge--warn"
                title="Root value diverges from played Q (typical bp=inf root-max outlier)"
              >
                root−played {signedFmt(rootPlayedGap, 2)} (bp=inf)
              </span>
            )}
            {t.secs != null && <span style={{ color: "var(--text-muted)" }}>{fmt(t.secs, 1)} s</span>}
          </div>

          <div style={{ fontSize: "0.8rem" }}>
            <div>
              <strong>played:</strong>{" "}
              <span className="mono" style={{ fontSize: "0.76rem" }}>
                {t.played ?? "–"}
              </span>
            </div>
            {t.picked !== undefined && t.picked !== t.played && (
              <div>
                <strong>picked from root:</strong>{" "}
                <span className="mono" style={{ fontSize: "0.76rem" }}>
                  {t.picked}
                </span>{" "}
                <span style={{ color: "var(--text-muted)" }}>({t.picked_n} visits)</span>
              </div>
            )}
            {t.shadow && !shadowHasCands && (
              <div style={{ marginTop: 4, display: "flex", alignItems: "center", gap: 6 }}>
                <span className="badge badge--muted">
                  shadow: {t.shadow.necro_kill ? "Necro kill (no search)" : "no candidates logged"}
                </span>
                {t.shadow.played && (
                  <span className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                    {t.shadow.played}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        <TurnBreakdownCard
          labels={t.played}
          board={decodedPos}
          diff={afterDiff}
          title="Played turn breakdown"
        />

        {hover && hover !== t.played && (
          <TurnBreakdownCard
            labels={hover}
            board={decodedPos}
            compact
            title={
              <span>
                Hovered candidate:{" "}
                <span className="mono" style={{ fontSize: "0.76rem", fontWeight: 500 }}>
                  {hover}
                </span>
              </span>
            }
          />
        )}

        {shadowHasCands && <ShadowCompare t={t} onHover={setHover} />}

        {!shadowHasCands && t.cands && t.cands.length > 0 && (
          <div>
            <h4 style={{ margin: "4px 0 6px", fontSize: "0.88rem" }}>Tier-1 search: root candidates</h4>
            <CandTable
              cands={t.cands}
              played={t.played}
              picked={t.picked}
              board={decodedPos}
              refuted={refuted}
              compareLabels={compareLabels}
              onToggleCompare={toggleCompare}
              onClearCompare={clearCompare}
              onHover={setHover}
            />
          </div>
        )}

        {t.anchor && (
          <div>
            <h4 style={{ margin: "6px 0 4px", fontSize: "0.88rem" }}>
              Anchored tier-2 search{" "}
              <span style={{ fontWeight: 400, color: "var(--text-muted)", fontSize: "0.8rem" }}>
                (
                {t.anchor.from === "fallback"
                  ? "reached nothing: the picked turn was played"
                  : `${t.anchor.n_reached} complete turns reached`}
                )
              </span>
            </h4>
            {t.anchor.reached.length > 0 && (
              <>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginBottom: 4 }}>
                  The played turn is drawn in proportion to descents (temperature 1, Dirichlet noise). Top 12 by
                  descents shown.
                </div>
                <div style={{ maxHeight: 280, overflowY: "auto", border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", marginBottom: 8 }}>
                  <table className="data-table data-table--compact data-table--sticky">
                    <thead>
                      <tr>
                        <th>complete turn reached</th>
                        <th style={numCell} title="descents that ended at this complete turn">descents</th>
                        <th style={numCell}>value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {t.anchor.reached.map((r, k) => (
                        <tr
                          key={`${r.label}-${k}`}
                          onMouseEnter={() => setHover(r.label)}
                          onMouseLeave={() => setHover(undefined)}
                          style={{ background: r.played ? "rgba(22, 163, 74, 0.12)" : undefined }}
                        >
                          <td className="mono" style={{ fontSize: "0.75rem" }}>
                            {r.label}
                            {r.played && <strong style={{ color: "var(--ok)" }}> ← played</strong>}
                          </td>
                          <td style={numCell}>{r.n}</td>
                          <td style={numCell}>{fmt(r.v, 3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
            {t.anchor.record && (
              <>
                <h4 style={{ margin: "8px 0 4px", fontSize: "0.88rem" }}>Anchored tier-2 record (training target)</h4>
                <T2View rec={t.anchor.record} hideIdle={hideIdle} onHover={setT2Hover} />
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// ── memoized, paginated game list ────────────────────────────────────────────

type GameFilter = "all" | "finished" | "awins" | "alosses" | "early" | "refuted";
const PAGE_SIZE = 100;

interface GameListProps {
  rows: Summary[];
  isMatch: boolean;
  filter: GameFilter;
  onFilter: (f: GameFilter) => void;
  gameIdx: number | null;
  onSelectGame: (i: number) => void;
}

const GameListPanel = memo(function GameListPanel({
  rows,
  isMatch,
  filter,
  onFilter,
  gameIdx,
  onSelectGame,
}: GameListProps) {
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE);

  // Reset pagination when the filtered list identity changes, while keeping a deep-linked game visible.
  useEffect(() => {
    const idxInRows = gameIdx != null ? rows.findIndex((g) => g.i === gameIdx) : -1;
    setVisibleCount(idxInRows >= PAGE_SIZE ? idxInRows + 25 : PAGE_SIZE);
  }, [rows, filter]); // eslint-disable-line react-hooks/exhaustive-deps

  // If keyboard `[` / `]` navigates past visibleCount, expand window to include it.
  useEffect(() => {
    if (gameIdx == null) return;
    const pos = rows.findIndex((g) => g.i === gameIdx);
    if (pos >= visibleCount) {
      setVisibleCount(pos + 25);
    }
  }, [gameIdx, rows, visibleCount]);

  const visible = useMemo(() => rows.slice(0, visibleCount), [rows, visibleCount]);
  const hasMore = visibleCount < rows.length;
  const anyRefuted = useMemo(() => rows.some((g) => (g.refuted_fav ?? 0) > 0), [rows]);

  return (
    <div
      className="panel-card"
      style={{
        flex: "0 0 auto",
        width: isMatch ? 340 : 300,
        maxWidth: "100%",
        padding: 0,
        maxHeight: "80vh",
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
      }}
    >
      <div
        style={{
          padding: "0.5rem 0.65rem",
          borderBottom: "1px solid var(--border)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "0.4rem",
          fontSize: "0.8rem",
        }}
      >
        <select value={filter} onChange={(e) => onFilter(e.target.value as GameFilter)}>
          <option value="all">all games</option>
          <option value="finished">finished</option>
          <option value="early">ended before cap</option>
          <option value="refuted">refuted favorites</option>
          {isMatch && <option value="awins">A won</option>}
          {isMatch && <option value="alosses">A lost</option>}
        </select>
        <span style={{ color: "var(--text-muted)", fontVariantNumeric: "tabular-nums" }}>
          {visible.length < rows.length ? `${visible.length}/${rows.length}` : rows.length}
        </span>
      </div>

      <div style={{ overflowY: "auto", flex: "1 1 auto" }}>
        <table className="data-table data-table--compact data-table--sticky">
          <thead>
            <tr>
              <th>#</th>
              {isMatch && <th>A</th>}
              <th>turns</th>
              <th>result</th>
              <th style={numCell}>kids</th>
              {anyRefuted && <th style={numCell} title="Refuted-favorite turns in this game">RF</th>}
            </tr>
          </thead>
          <tbody>
            {visible.map((g) => (
              <tr
                key={g.i}
                onClick={() => onSelectGame(g.i)}
                className={g.i === gameIdx ? "is-selected" : undefined}
                aria-selected={g.i === gameIdx}
                style={{ cursor: "pointer" }}
              >
                <td className="mono" style={{ whiteSpace: "nowrap" }}>
                  {isMatch ? `${g.pair ?? g.i}${g.a_first ? "a" : "b"}` : g.i}
                  {g.board_n != null && (
                    <span
                      className={`badge badge--${g.board_n}`}
                      style={{ marginLeft: 4, padding: "0 0.3rem", fontSize: "0.66rem" }}
                    >
                      {g.board_n}
                    </span>
                  )}
                </td>
                {isMatch && <td>{g.a_first ? "yellow" : "blue"}</td>}
                <td style={{ whiteSpace: "nowrap" }}>
                  {g.start_turn ?? "–"}–{g.final_turn ?? "…"}
                </td>
                <td style={{ whiteSpace: "nowrap" }}>
                  {g.unfinished
                    ? "unfinished"
                    : isMatch
                      ? aWon(g)
                        ? "A won"
                        : aLost(g)
                          ? "A lost"
                          : "draw"
                      : ["…", "yellow", "blue", "draw"][g.winner] ?? "?"}
                </td>
                <td style={numCell}>{fmt(g.kids, 0)}</td>
                {anyRefuted && (
                  <td style={numCell}>
                    {(g.refuted_fav ?? 0) > 0 ? (
                      <span className="badge badge--danger" style={{ padding: "0 0.35rem", fontSize: "0.68rem" }}>
                        {g.refuted_fav}
                      </span>
                    ) : (
                      <span style={{ color: "var(--text-muted)" }}>·</span>
                    )}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {hasMore && (
        <div
          style={{
            padding: "0.45rem 0.65rem",
            borderTop: "1px solid var(--border)",
            display: "flex",
            gap: "0.4rem",
            justifyContent: "space-between",
          }}
        >
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => setVisibleCount((c) => Math.min(rows.length, c + PAGE_SIZE))}
          >
            Show {Math.min(PAGE_SIZE, rows.length - visibleCount)} more
          </button>
          <button type="button" className="btn btn--sm btn--subtle" onClick={() => setVisibleCount(rows.length)}>
            Show all ({rows.length})
          </button>
        </div>
      )}
    </div>
  );
});

// ── the view ─────────────────────────────────────────────────────────────────

type Tab = "games" | "t2";

function readInitialInt(key: string): number | null {
  const raw = getUrlParam(key);
  if (raw === null || raw === "") return null;
  const n = Number(raw);
  return Number.isInteger(n) && n >= 0 ? n : null;
}

export function Explorer({ onBack }: { onBack: () => void }) {
  const initSrcRef = useRef<string>(getUrlParam("src") ?? "");
  const initCmpRef = useRef<string>(getUrlParam("cmp") ?? "");
  const initGameRef = useRef<number | null>(readInitialInt("game"));
  const initTurnRef = useRef<number | null>(readInitialInt("turn"));
  const initTab: Tab = getUrlParam("tab") === "t2" ? "t2" : "games";

  const [sources, setSources] = useState<Source[] | null>(null);
  const [src, setSrc] = useState<string>(initSrcRef.current);
  const [cmp, setCmp] = useState<string>(initCmpRef.current);
  const [sum, setSum] = useState<Summary[] | null>(null);
  const [cmpSum, setCmpSum] = useState<Summary[] | null>(null);
  const [gameIdx, setGameIdx] = useState<number | null>(initGameRef.current);
  const [game, setGame] = useState<Game | null>(null);
  const [turnIdx, setTurnIdx] = useState<number>(initTurnRef.current ?? 0);
  const [tab, setTab] = useState<Tab>(initTab);
  const [t2, setT2] = useState<T2Rec[] | null>(null);
  const [t2Idx, setT2Idx] = useState(0);
  const [t2TabHover, setT2TabHover] = useState<string | undefined>(undefined);
  const [coords, setCoords] = useState(true);
  const [hideIdle, setHideIdle] = useState(true);
  const [filter, setFilter] = useState<GameFilter>("all");
  const [error, setError] = useState<string | null>(null);
  const [clearSignal, setClearSignal] = useState(0);
  const [detailHasClearable, setDetailHasClearable] = useState(false);
  const [reloadTick, setReloadTick] = useState(0);

  // Track previous active src / game key so switching src/game resets downstream state cleanly,
  // without wiping deep-linked URL state on React.StrictMode's remount pass.
  const prevSrcRef = useRef<string | null>(src || null);
  const prevGameKeyRef = useRef<string | null>(
    src && gameIdx != null ? `${src}/${gameIdx}` : null,
  );

  // 1. Fetch source index & checkpoints (with AbortController, clears error, validates src/cmp after refresh).
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [lineageFilter, setLineageFilter] = useState<string>("all");
  useEffect(() => {
    const ac = new AbortController();
    setError(null);
    getJson<Source[]>("/explorer-data/index", ac.signal)
      .then((s) => {
        if (ac.signal.aborted) return;
        setSources(s);
        setSrc((cur) => {
          if (cur && s.some((x) => x.src === cur)) return cur;
          return s[0]?.src ?? "";
        });
        setCmp((cur) => (cur && s.some((x) => x.src === cur) ? cur : ""));
      })
      .catch((e) => {
        if (!isAbortError(e)) setError(String(e));
      });
    getJson<CheckpointInfo[]>("/explorer-data/checkpoints", ac.signal)
      .then((cps) => {
        if (!ac.signal.aborted && Array.isArray(cps)) setCheckpoints(cps);
      })
      .catch(() => {});
    return () => ac.abort();
  }, [reloadTick]);

  const lineages = useMemo(() => {
    const s = new Set<string>();
    for (const srcItem of sources ?? []) if (srcItem.lineage) s.add(srcItem.lineage);
    for (const cp of checkpoints) if (cp.lineage) s.add(cp.lineage);
    return [...s];
  }, [sources, checkpoints]);

  const visibleSources = useMemo(() => {
    if (!sources) return null;
    if (lineageFilter === "all") return sources;
    return sources.filter((s) => s.lineage === lineageFilter);
  }, [sources, lineageFilter]);

  const visibleSpellCheckpoints = useMemo(
    () =>
      checkpoints.filter(
        (cp) => cp.lineage === "board10_spells" && (lineageFilter === "all" || lineageFilter === "board10_spells"),
      ),
    [checkpoints, lineageFilter],
  );

  // Prevent src === cmp duplicate column keys.
  useEffect(() => {
    if (cmp && cmp === src) setCmp("");
  }, [src, cmp]);

  // 2. Fetch summary for active `src`.
  useEffect(() => {
    if (!src) return;
    const ac = new AbortController();
    setError(null);
    setSum(null);
    setT2(null);
    setT2TabHover(undefined);
    if (prevSrcRef.current !== null && prevSrcRef.current !== src) {
      setT2Idx(0);
      setGame(null);
      setGameIdx(null);
      setTurnIdx(0);
      prevGameKeyRef.current = "";
    }
    prevSrcRef.current = src;
    getJson<Summary[]>(`/explorer-data/${encodeURIComponent(src)}/summary`, ac.signal)
      .then((rows) => {
        if (ac.signal.aborted) return;
        setSum(rows);
        // Validate deep-linked game index against available summaries.
        setGameIdx((cur) => (cur != null && cur >= rows.length ? null : cur));
      })
      .catch((e) => {
        if (!isAbortError(e)) setError(String(e));
      });
    return () => ac.abort();
  }, [src]);

  // 3. Fetch summary for comparison source `cmp`.
  useEffect(() => {
    if (!cmp || cmp === src) {
      setCmpSum(null);
      return;
    }
    const ac = new AbortController();
    setError(null);
    getJson<Summary[]>(`/explorer-data/${encodeURIComponent(cmp)}/summary`, ac.signal)
      .then((rows) => {
        if (!ac.signal.aborted) setCmpSum(rows);
      })
      .catch((e) => {
        if (!isAbortError(e)) setError(String(e));
      });
    return () => ac.abort();
  }, [cmp, src]);

  // 4. Fetch full game when `gameIdx` changes.
  useEffect(() => {
    if (gameIdx == null || !src) {
      setGame(null);
      return;
    }
    const ac = new AbortController();
    setError(null);
    setGame(null);
    const gameKey = `${src}/${gameIdx}`;
    if (prevGameKeyRef.current !== null && prevGameKeyRef.current !== gameKey) {
      setTurnIdx(0);
    }
    prevGameKeyRef.current = gameKey;
    getJson<Game>(`/explorer-data/${encodeURIComponent(src)}/game/${gameIdx}`, ac.signal)
      .then((g) => {
        if (ac.signal.aborted) return;
        setGame(g);
        setTurnIdx((cur) => (g.turns.length > 0 ? Math.max(0, Math.min(g.turns.length - 1, cur)) : 0));
      })
      .catch((e) => {
        if (!isAbortError(e)) setError(String(e));
      });
    return () => ac.abort();
  }, [src, gameIdx]);

  const cur = sources?.find((s) => s.src === src) ?? null;
  const cmpSource = cmp && cmp !== src ? sources?.find((s) => s.src === cmp) ?? null : null;
  const isMatch = cur?.kind === "match";

  // 5. Fetch rooted tier-2 records on demand (works for both `sp*` and `<lineage>:sps*`).
  useEffect(() => {
    if (tab !== "t2" || cur?.kind !== "selfplay" || t2 !== null) return;
    const ac = new AbortController();
    setError(null);
    getJson<T2Rec[]>(`/explorer-data/${encodeURIComponent(src)}/t2`, ac.signal)
      .then((recs) => {
        if (ac.signal.aborted) return;
        setT2(recs);
        setT2Idx(0);
      })
      .catch((e) => {
        if (!isAbortError(e)) setError(String(e));
      });
    return () => ac.abort();
  }, [tab, src, cur?.kind, t2]);

  useEffect(() => {
    if (tab !== "t2" || isMatch) setT2TabHover(undefined);
  }, [tab, isMatch]);

  // Sync URL query params with replaceState.
  useEffect(() => {
    setUrlParams(
      {
        src: src || null,
        cmp: cmp && cmp !== src ? cmp : null,
        game: gameIdx != null ? gameIdx : null,
        turn: gameIdx != null ? turnIdx : null,
        tab: !isMatch && tab === "t2" ? "t2" : null,
      },
      { replace: true },
    );
  }, [src, cmp, gameIdx, turnIdx, tab, isMatch]);

  const rows = useMemo(() => {
    const s = sum ?? [];
    switch (filter) {
      case "finished": return s.filter((g) => !g.unfinished);
      case "awins": return s.filter(aWon);
      case "alosses": return s.filter(aLost);
      case "early":
        return s.filter((g) => {
          if (g.unfinished) return false;
          const cap = g.turn_cap ?? 30;
          return cap === 0 || (g.final_turn ?? cap) < cap;
        });
      case "refuted": return s.filter((g) => (g.refuted_fav ?? 0) > 0);
      default: return s;
    }
  }, [sum, filter]);

  const safeTurnIdx = game && game.turns.length > 0 ? Math.max(0, Math.min(game.turns.length - 1, turnIdx)) : 0;
  const t = game && game.turns.length > 0 ? game.turns[safeTurnIdx] : undefined;
  const prevPos = game && safeTurnIdx > 0 ? game.turns[safeTurnIdx - 1]?.pos : undefined;
  const nextPos = game ? (game.turns[safeTurnIdx + 1]?.pos ?? game.final) : undefined;

  const safeT2Idx = t2 && t2.length > 0 ? Math.max(0, Math.min(t2.length - 1, t2Idx)) : 0;
  const curT2 = t2 && t2.length > 0 ? t2[safeT2Idx] : null;
  const curT2Board = useMemo(() => (curT2 ? tryDecodeBoard(curT2.pos) : null), [curT2]);

  // Runtime board size awareness from summary or decoded payload.
  const sourceBoardN = useMemo(() => {
    const fromSum = sum?.find((g) => g.board_n === 7 || g.board_n === 10)?.board_n;
    if (fromSum) return fromSum;
    const fromTurn = t ? tryDecodeBoard(t.pos)?.n : null;
    if (fromTurn) return fromTurn;
    return curT2Board?.n ?? null;
  }, [sum, t, curT2Board]);

  const stepGame = useCallback(
    (delta: -1 | 1) => {
      if (rows.length === 0) return;
      const curPos = gameIdx != null ? rows.findIndex((g) => g.i === gameIdx) : -1;
      const nextPosIdx =
        curPos < 0 ? 0 : Math.max(0, Math.min(rows.length - 1, curPos + delta));
      setGameIdx(rows[nextPosIdx].i);
    },
    [rows, gameIdx],
  );

  // Unified keyboard shortcuts (automatically guarded by isEditableTarget inside useShortcuts).
  useShortcuts([
    {
      key: "ArrowLeft",
      description: tab === "t2" && !isMatch ? "Previous tier-2 record" : "Previous turn",
      group: "Explorer",
      when: tab === "t2" && !isMatch ? Boolean(t2 && t2.length > 0) : Boolean(game && game.turns.length > 0),
      handler: () => {
        if (tab === "t2" && !isMatch) {
          setT2Idx((i) => Math.max(0, i - 1));
        } else if (game && game.turns.length > 0) {
          setTurnIdx((i) => Math.max(0, Math.min(game.turns.length - 1, i - 1)));
        }
      },
    },
    {
      key: "ArrowRight",
      description: tab === "t2" && !isMatch ? "Next tier-2 record" : "Next turn",
      group: "Explorer",
      when: tab === "t2" && !isMatch ? Boolean(t2 && t2.length > 0) : Boolean(game && game.turns.length > 0),
      handler: () => {
        if (tab === "t2" && !isMatch) {
          if (t2 && t2.length > 0) setT2Idx((i) => Math.max(0, Math.min(t2.length - 1, i + 1)));
        } else if (game && game.turns.length > 0) {
          setTurnIdx((i) => Math.max(0, Math.min(game.turns.length - 1, i + 1)));
        }
      },
    },
    {
      key: "Home",
      description: tab === "t2" && !isMatch ? "First tier-2 record" : "First turn",
      group: "Explorer",
      when: tab === "t2" && !isMatch ? Boolean(t2 && t2.length > 0) : Boolean(game && game.turns.length > 0),
      handler: () => {
        if (tab === "t2" && !isMatch) setT2Idx(0);
        else setTurnIdx(0);
      },
    },
    {
      key: "End",
      description: tab === "t2" && !isMatch ? "Last tier-2 record" : "Last turn",
      group: "Explorer",
      when: tab === "t2" && !isMatch ? Boolean(t2 && t2.length > 0) : Boolean(game && game.turns.length > 0),
      handler: () => {
        if (tab === "t2" && !isMatch) {
          if (t2 && t2.length > 0) setT2Idx(t2.length - 1);
        } else if (game && game.turns.length > 0) {
          setTurnIdx(game.turns.length - 1);
        }
      },
    },
    {
      key: "[",
      description: "Previous game",
      group: "Explorer",
      when: (tab === "games" || isMatch) && rows.length > 0,
      handler: () => stepGame(-1),
    },
    {
      key: "]",
      description: "Next game",
      group: "Explorer",
      when: (tab === "games" || isMatch) && rows.length > 0,
      handler: () => stepGame(1),
    },
    {
      key: "Escape",
      description: "Clear hovered turn / candidate compare",
      group: "Explorer",
      when: detailHasClearable || t2TabHover !== undefined,
      handler: () => {
        setT2TabHover(undefined);
        setClearSignal((n) => n + 1);
      },
    },
  ]);

  const statsCols = useMemo(() => {
    if (!sum) return [];
    const cols: { id: string; label: string; s: Summary[] }[] = [
      { id: src || "primary", label: cur ? cur.label : src, s: sum },
    ];
    if (cmpSum && cmp && cmp !== src && cmpSource) {
      cols.push({ id: cmp, label: cmpSource.label, s: cmpSum });
    }
    return cols;
  }, [sum, cur, src, cmpSum, cmp, cmpSource]);

  return (
    <>
      <div className="view-header">
        <div className="view-header-left">
          <button type="button" className="btn btn--sm" onClick={onBack}>
            ← Menu
          </button>
          <h1 style={{ margin: 0, fontSize: "1.45rem" }}>Minions training-data explorer</h1>
          <VariantBadge boardN={sourceBoardN} mode={cur?.kind ?? "explorer"} />
        </div>
        <div className="view-header-right">
          <button type="button" className="btn btn--sm" onClick={() => setReloadTick((x) => x + 1)}>
            Refresh list
          </button>
        </div>
      </div>

      <p style={{ marginTop: 0, color: "var(--text-muted)", maxWidth: 920, fontSize: "0.9rem" }}>
        Self-play games as the cycle generated them (tier-1 search, picked turn, anchored tier-2 search, played turn,
        tier-2 targets), the rooted phase's tier-2 records, and gate / self-check games with both seats' searches.
      </p>

      {error && (
        <div className="error-banner" role="alert" style={{ marginBottom: "0.75rem" }}>
          <span aria-hidden>⚠</span>
          <span>{error}</span>
        </div>
      )}

      <div
        className="panel-card"
        style={{
          display: "flex",
          gap: "0.85rem 1.15rem",
          alignItems: "center",
          flexWrap: "wrap",
          marginBottom: "0.85rem",
          padding: "0.65rem 0.9rem",
          fontSize: "0.86rem",
        }}
      >
        {lineages.length > 1 && (
          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span style={{ color: "var(--text-muted)" }}>Lineage</span>
            <div className="pill-toggle">
              {["all", ...lineages].map((lin) => (
                <button
                  key={lin}
                  type="button"
                  aria-pressed={lineageFilter === lin}
                  className={lineageFilter === lin ? "btn--active" : undefined}
                  onClick={() => {
                    setLineageFilter(lin);
                    const nextList = lin === "all" ? sources : sources?.filter((s) => s.lineage === lin);
                    if (nextList && nextList.length > 0 && !nextList.some((s) => s.src === src)) {
                      setSrc(nextList[0].src);
                    }
                  }}
                >
                  {lin === "all" ? "All" : lin}
                </button>
              ))}
            </div>
          </div>
        )}
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span style={{ color: "var(--text-muted)" }}>Source</span>
          <select value={src} onChange={(e) => setSrc(e.target.value)}>
            {visibleSources?.map((s) => (
              <option key={s.src} value={s.src}>
                {s.spells ? `✦ ${s.label}` : s.label}
              </option>
            ))}
          </select>
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span style={{ color: "var(--text-muted)" }}>Compare with</span>
          <select value={cmp} onChange={(e) => setCmp(e.target.value)}>
            <option value="">—</option>
            {visibleSources
              ?.filter((s) => s.src !== src)
              .map((s) => (
                <option key={s.src} value={s.src}>
                  {s.spells ? `✦ ${s.label}` : s.label}
                </option>
              ))}
          </select>
        </label>
        {cur?.spells && (
          <span
            className="badge"
            style={{ background: "rgba(139,92,246,0.2)", color: "#c4b5fd", border: "1px solid rgba(139,92,246,0.45)" }}
          >
            ✦ Spells Era
          </span>
        )}
        <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
          <input type="checkbox" checked={coords} onChange={(e) => setCoords(e.target.checked)} /> cell names
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
          <input type="checkbox" checked={hideIdle} onChange={(e) => setHideIdle(e.target.checked)} /> hide spare /
          no-spawn commitments
        </label>
      </div>

      {visibleSpellCheckpoints.length > 0 && (
        <div
          className="panel-card"
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.45rem",
            flexWrap: "wrap",
            padding: "0.45rem 0.75rem",
            marginBottom: "0.75rem",
            fontSize: "0.78rem",
            borderColor: "rgba(139,92,246,0.35)",
          }}
        >
          <strong style={{ color: "#c4b5fd" }}>✦ board10_spells checkpoints:</strong>
          {visibleSpellCheckpoints.slice(0, 12).map((cp) => (
            <span
              key={`${cp.lineage}:${cp.name}`}
              className="badge"
              style={{
                background: "rgba(139,92,246,0.16)",
                color: "#ddd6fe",
                border: "1px solid rgba(139,92,246,0.4)",
                fontFamily: "var(--font-mono)",
              }}
              title={`${cp.lineage}/nets/${cp.name} (onnx=${cp.has_onnx ? "yes" : "no"}, meta=${cp.has_meta ? "yes" : "no"})`}
            >
              {cp.name}
              {cp.has_onnx ? " · onnx" : ""}
            </span>
          ))}
        </div>
      )}

      {sources?.length === 0 && (
        <div className="empty-state" style={{ marginBottom: "1rem" }}>
          <div>No logs yet.</div>
          <div style={{ fontSize: "0.82rem" }}>
            The cycle writes self-play games with <code>lattice-gen --game-log</code> and gate games with{" "}
            <code>steps-match --game-log</code>.
          </div>
        </div>
      )}

      {statsCols.length > 0 && <StatsTable cols={statsCols} />}

      {isMatch && sum?.[0] && (
        <p style={{ fontSize: "0.84rem", marginTop: 0, color: "var(--text-muted)" }}>
          A = <code>{shortNet(sum[0].a)}</code> · B = <code>{shortNet(sum[0].b)}</code>
        </p>
      )}

      {cur?.kind === "selfplay" && (
        <div style={{ marginBottom: "0.75rem" }}>
          <div className="pill-toggle">
            {(["games", "t2"] as Tab[]).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={tab === k}
                className={tab === k ? "btn--active" : undefined}
                onClick={() => setTab(k)}
              >
                {k === "games" ? "Games" : "Rooted tier-2 records"}
              </button>
            ))}
          </div>
        </div>
      )}

      {(tab === "games" || isMatch) && sum && (
        <div style={{ display: "flex", gap: "1.15rem", alignItems: "flex-start", flexWrap: "wrap" }}>
          <GameListPanel
            rows={rows}
            isMatch={isMatch}
            filter={filter}
            onFilter={setFilter}
            gameIdx={gameIdx}
            onSelectGame={setGameIdx}
          />

          <div style={{ flex: "1 1 640px", minWidth: 0 }}>
            {!game && (
              <div className="empty-state">
                {gameIdx == null ? "Pick a game from the list (or press ] to open the first)." : "Loading game…"}
              </div>
            )}
            {game && game.turns.length === 0 && (
              <div className="empty-state">This game has no logged turns.</div>
            )}
            {game && t && (
              <>
                <div
                  className="panel-card"
                  style={{
                    padding: "0.55rem 0.7rem",
                    marginBottom: "0.75rem",
                    display: "flex",
                    gap: 4,
                    flexWrap: "wrap",
                    alignItems: "center",
                  }}
                >
                  {game.turns.map((x, k) => {
                    const disagrees = hasShadowCands(x.shadow) && x.shadow.played !== x.played;
                    const rf = refutedFavoriteInfo(x.cands);
                    const nk = Boolean(x.necro_kill || x.shadow?.necro_kill);
                    const active = k === safeTurnIdx;
                    return (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setTurnIdx(k)}
                        title={[
                          x.played ?? "(no move)",
                          rf ? `Refuted favorite (−${rf.gap.toFixed(2)} Q)` : "",
                          nk ? "Necro kill" : "",
                          disagrees ? "Shadow net disagrees" : "",
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                        style={{
                          minWidth: 36,
                          padding: "2px 6px",
                          fontSize: "0.76rem",
                          borderRadius: 5,
                          cursor: "pointer",
                          border: active
                            ? "2px solid var(--accent)"
                            : rf || disagrees
                              ? "2px solid var(--danger)"
                              : "1px solid var(--border)",
                          background: x.side === 0 ? "#fef3c7" : "#dbeafe",
                          color: "#111827",
                          fontWeight: x.mover === "a" || active ? 700 : 400,
                          position: "relative",
                        }}
                      >
                        {x.turn}
                        {x.anchor?.from === "fallback" ? "*" : ""}
                        {rf ? "!" : ""}
                        {nk ? "☠" : ""}
                      </button>
                    );
                  })}
                  <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginLeft: 4 }}>
                    {isMatch ? "bold = seat A · " : ""}
                    {game.turns.some((x) => hasShadowCands(x.shadow)) ? "red border = disagree · " : ""}
                    ! = refuted fav · <span className="kbd">←</span>/<span className="kbd">→</span> turn ·{" "}
                    <span className="kbd">[</span>/<span className="kbd">]</span> game ·{" "}
                    {game.unfinished
                      ? "unfinished"
                      : `ended turn ${game.final_turn}, ${["", "yellow wins", "blue wins", "draw"][game.winner] ?? "?"}`}
                  </span>
                </div>
                <TurnDetail
                  t={t}
                  prevPos={prevPos}
                  next={nextPos}
                  coords={coords}
                  hideIdle={hideIdle}
                  clearSignal={clearSignal}
                  onClearableChange={setDetailHasClearable}
                />
              </>
            )}
          </div>
        </div>
      )}

      {tab === "t2" && !isMatch && (
        <div>
          {!t2 && <div className="empty-state">Loading rooted tier-2 records…</div>}
          {t2 && t2.length === 0 && (
            <div className="empty-state">No tier-2 records logged for this generation.</div>
          )}
          {t2 && curT2 && (
            <>
              <div
                className="panel-card"
                style={{
                  marginBottom: "0.75rem",
                  padding: "0.55rem 0.85rem",
                  fontSize: "0.84rem",
                  display: "flex",
                  gap: "0.6rem",
                  alignItems: "center",
                  flexWrap: "wrap",
                }}
              >
                <button
                  type="button"
                  className="btn btn--sm"
                  disabled={safeT2Idx <= 0}
                  onClick={() => setT2Idx((i) => Math.max(0, i - 1))}
                >
                  ←
                </button>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  Record
                  <input
                    type="number"
                    min={0}
                    max={t2.length - 1}
                    value={safeT2Idx}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setT2Idx(Number.isFinite(v) ? Math.max(0, Math.min(t2.length - 1, Math.trunc(v))) : 0);
                    }}
                    style={{ width: 78 }}
                  />
                  <span>of {t2.length} (sampled from rooted phase)</span>
                </label>
                <button
                  type="button"
                  className="btn btn--sm"
                  disabled={safeT2Idx >= t2.length - 1}
                  onClick={() => setT2Idx((i) => Math.max(0, Math.min(t2.length - 1, i + 1)))}
                >
                  →
                </button>
              </div>
              <div className="minions-grid">
                <div className="sticky-col" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <TurnBoard
                    pos={curT2.pos}
                    label={curT2.commits}
                    hl={t2TabHover}
                    coords={coords}
                    title={t2TabHover ? "Commitments + hovered choice" : "Turn start · commitments drawn"}
                    maxWidth={380}
                  />
                  <TurnBreakdownCard
                    labels={curT2.commits}
                    board={curT2Board}
                    compact
                    title="Commitments breakdown"
                  />
                </div>
                <div style={{ minWidth: 0 }}>
                  <T2View rec={curT2} hideIdle={hideIdle} onHover={setT2TabHover} />
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </>
  );
}
