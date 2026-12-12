/** Serves the Minions data explorer's logs (`web/src/games/minions/Explorer.tsx`)
 *  and saved self-play trees (`web/src/games/minions/Trees.tsx`) straight from
 *  the training directories, read-only:
 *
 *  Under `/explorer-data`:
 *  - `/index`: the sources: self-play generations (`data/gen*` & `data/gens*`)
 *    and match logs (`explorer/*.jsonl`) across `board10_spells`, `board10`, and
 *    `lattice537` (or `$EXPLORER_ROOT` when explicitly set);
 *  - `/checkpoints`: discovered `nets/gens*` and `nets/gen*` checkpoint dirs;
 *  - `/<src>/summary`: one row per game (setup, result, search stats, board_n, spells_enabled);
 *  - `/<src>/game/<i>`: one game in full;
 *  - `/<src>/t2`: a self-play generation's sampled rooted tier-2 records.
 *
 *  Under `/trees`:
 *  - Read-only static serving from $TREES_ROOT (default:
 *    `../data/models/minions/steps/trees`) with strict path-traversal protection.
 *
 *  Parsed files are LRU-cached (max 64 files) by path and mtime, and summaries
 *  are memoized per (src, files-mtime-sig). */
import fs from "node:fs";
import path from "node:path";
import type { Connect, Plugin } from "vite";

const MODELS_DIR = path.resolve(__dirname, "../data/models/minions");
const EXPLICIT_ROOT = process.env.EXPLORER_ROOT ? path.resolve(process.env.EXPLORER_ROOT) : null;
const TREES_ROOT = process.env.TREES_ROOT ?? path.resolve(__dirname, "../data/models/minions/steps/trees");

const DEFAULT_LINEAGES = ["board10_spells", "board10", "lattice537"] as const;

interface LineageRoot {
  id: string;
  dir: string;
  spellsDefault: boolean;
}

function activeRoots(): LineageRoot[] {
  if (EXPLICIT_ROOT) {
    const id = path.basename(EXPLICIT_ROOT);
    return [{ id, dir: EXPLICIT_ROOT, spellsDefault: /spells/i.test(id) }];
  }
  const out: LineageRoot[] = [];
  for (const id of DEFAULT_LINEAGES) {
    const dir = path.join(MODELS_DIR, id);
    if (fs.existsSync(dir)) {
      out.push({ id, dir, spellsDefault: id === "board10_spells" });
    }
  }
  return out;
}

const CACHE_MAX = 64;
const SUMMARY_CACHE_MAX = 64;
const MAX_T2_RECORDS = 2000;

type Game = Record<string, any>;
const cache = new Map<string, { mtime: number; games: Game[] }>();
const summaryCache = new Map<string, { sig: string; rows: ReturnType<typeof summary>[] }>();

function lruGet<K, V>(map: Map<K, V>, key: K): V | undefined {
  const hit = map.get(key);
  if (hit !== undefined) {
    map.delete(key);
    map.set(key, hit);
  }
  return hit;
}

function lruSet<K, V>(map: Map<K, V>, key: K, value: V, max: number): void {
  map.delete(key);
  map.set(key, value);
  while (map.size > max) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
    else break;
  }
}

function readLines(file: string): Game[] {
  const st = fs.statSync(file);
  const hit = lruGet(cache, file);
  if (hit && hit.mtime === st.mtimeMs) return hit.games;
  const games: Game[] = [];
  for (const line of fs.readFileSync(file, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      games.push(JSON.parse(line));
    } catch {
      // A line still being written.
    }
  }
  lruSet(cache, file, { mtime: st.mtimeMs, games }, CACHE_MAX);
  return games;
}

function workerFileSort(a: string, b: string): number {
  const na = /(\d+)/.exec(a);
  const nb = /(\d+)/.exec(b);
  if (na && nb) {
    const diff = Number(na[1]) - Number(nb[1]);
    if (diff !== 0) return diff;
  }
  return a.localeCompare(b);
}

interface ParsedSource {
  root: LineageRoot;
  kind: "selfplay" | "match";
  genDirName?: string;
  matchName?: string;
}

function parseSource(src: string): ParsedSource | null {
  const roots = activeRoots();
  if (roots.length === 0) return null;
  let root: LineageRoot | undefined;
  let rest = src;
  const colonIdx = src.indexOf(":");
  if (colonIdx > 0) {
    const lineage = src.slice(0, colonIdx);
    rest = src.slice(colonIdx + 1);
    root = roots.find((r) => r.id === lineage);
  } else {
    root = roots.find((r) => r.id === "lattice537") ?? roots[0];
  }
  if (!root) return null;
  const spS = /^sps(\d+)$/.exec(rest);
  if (spS) return { root, kind: "selfplay", genDirName: `gens${spS[1]}` };
  const sp = /^sp(\d+)$/.exec(rest);
  if (sp) return { root, kind: "selfplay", genDirName: `gen${sp[1]}` };
  const mt = /^m([\w.-]+)$/.exec(rest);
  if (mt) return { root, kind: "match", matchName: mt[1] };
  return null;
}

function sourceFiles(src: string): string[] {
  const parsed = parseSource(src);
  if (!parsed) return [];
  if (parsed.kind === "selfplay" && parsed.genDirName) {
    const dir = path.join(parsed.root.dir, "data", parsed.genDirName, "games");
    if (!fs.existsSync(dir)) return [];
    return fs
      .readdirSync(dir)
      .filter((f) => /^w\d+\.jsonl$/.test(f))
      .sort(workerFileSort)
      .map((f) => path.join(dir, f));
  }
  if (parsed.kind === "match" && parsed.matchName) {
    const f = path.join(parsed.root.dir, "explorer", `${parsed.matchName}.jsonl`);
    return fs.existsSync(f) ? [f] : [];
  }
  return [];
}

function filesMtimeSig(files: string[]): string {
  return files
    .map((f) => {
      const st = fs.statSync(f);
      return `${f}:${st.mtimeMs}:${st.size}`;
    })
    .join("|");
}

function gamesOf(src: string): Game[] {
  return sourceFiles(src).flatMap((f) => readLines(f));
}

function summariesOf(src: string): ReturnType<typeof summary>[] {
  const files = sourceFiles(src);
  const sig = filesMtimeSig(files);
  const hit = lruGet(summaryCache, src);
  if (hit && hit.sig === sig) return hit.rows;
  const rows = files.flatMap((f) => readLines(f)).map(summary);
  lruSet(summaryCache, src, { sig, rows }, SUMMARY_CACHE_MAX);
  return rows;
}

function sampledT2Of(src: string): Game[] {
  const parsed = parseSource(src);
  if (!parsed || parsed.kind !== "selfplay" || !parsed.genDirName) return [];
  const dir = path.join(parsed.root.dir, "data", parsed.genDirName, "games");
  if (!fs.existsSync(dir)) return [];
  const files = fs
    .readdirSync(dir)
    .filter((f) => /^t2_w\d+\.jsonl$/.test(f))
    .sort(workerFileSort);
  if (files.length === 0) return [];
  const buckets = files.map((f) => readLines(path.join(dir, f)));
  const out: Game[] = [];
  let idx = 0;
  while (out.length < MAX_T2_RECORDS) {
    let progressed = false;
    for (const bucket of buckets) {
      if (idx < bucket.length) {
        out.push(bucket[idx]);
        progressed = true;
        if (out.length >= MAX_T2_RECORDS) break;
      }
    }
    if (!progressed) break;
    idx++;
  }
  return out;
}

/** A match turn's search, flattened to the self-play turn's shape. */
function norm(t: Game): Game {
  return t.search !== undefined ? { ...t, ...(t.search ?? {}), search: undefined } : t;
}

/** A search's most-visited turns (all of them on a tie). */
function topSet(s: Game): Set<string> {
  const max = Math.max(...s.cands.map((c: Game) => c.n));
  return new Set(s.cands.filter((c: Game) => c.n === max).map((c: Game) => c.label));
}

/** A search's best Q minus its Q of `label` (null if it did not log it). */
function regretOf(s: Game, label: string): number | null {
  const qs = s.cands.filter((c: Game) => c.q != null);
  const c = qs.find((x: Game) => x.label === label);
  if (!c || !qs.length) return null;
  return Math.max(...qs.map((x: Game) => x.q)) - c.q;
}

function hexByte(hex: string, byteOff: number): number {
  return parseInt(hex.slice(byteOff * 2, byteOff * 2 + 2), 16);
}

/** Detect board_n (7 or 10), turn_cap, and spells_enabled from a v1..v8 state hex string. */
function inspectPosHex(posHex: string | undefined): {
  board_n: 7 | 10 | null;
  turn_cap: number;
  spells_enabled: boolean;
} {
  if (!posHex) return { board_n: null, turn_cap: 30, spells_enabled: false };
  const byteLen = Math.floor(posHex.length / 2);
  let board_n: 7 | 10 | null = null;
  let spells_enabled = false;
  if (
    byteLen === 133 ||
    byteLen === 165 ||
    byteLen === 167 ||
    byteLen === 171 ||
    byteLen === 411 ||
    byteLen === 431 ||
    byteLen === 434
  ) {
    board_n = 7;
  } else if (
    byteLen === 235 ||
    byteLen === 267 ||
    byteLen === 269 ||
    byteLen === 273 ||
    byteLen === 513 ||
    byteLen === 533 ||
    byteLen === 536
  ) {
    board_n = 10;
  } else if (byteLen > 536 && (hexByte(posHex, 535) & 0x08) !== 0) {
    board_n = 10;
    spells_enabled = true;
  } else if (byteLen > 434 && (hexByte(posHex, 433) & 0x08) !== 0) {
    board_n = 7;
    spells_enabled = true;
  }

  let turn_cap = 30;
  if (board_n === 7 && byteLen >= 167) {
    const lo = hexByte(posHex, 165);
    const hi = hexByte(posHex, 166);
    if (Number.isFinite(lo) && Number.isFinite(hi)) turn_cap = lo | (hi << 8);
  } else if (board_n === 10 && byteLen >= 269) {
    const lo = hexByte(posHex, 267);
    const hi = hexByte(posHex, 268);
    if (Number.isFinite(lo) && Number.isFinite(hi)) turn_cap = lo | (hi << 8);
  }
  return { board_n, turn_cap, spells_enabled };
}

function summary(g: Game, i: number) {
  const turns: Game[] = (g.turns ?? []).map(norm);
  const sh = turns.filter((t) => t.shadow && t.played && t.shadow.cands?.length);
  const searched = turns.filter((t) => t.cands && t.cands.length > 0);
  const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  const top = (t: Game) => t.cands.reduce((a: Game, b: Game) => (b.n > a.n ? b : a));

  const { board_n, turn_cap, spells_enabled } = inspectPosHex(turns[0]?.pos);

  const playedQs: number[] = [];
  let refutedFav = 0;
  for (const t of searched) {
    if (t.played != null) {
      const playedCand = t.cands.find((c: Game) => c.label === t.played);
      if (playedCand && playedCand.q != null && Number.isFinite(playedCand.q)) {
        playedQs.push(playedCand.q);
      }
    }
    const fav = top(t);
    if (
      fav?.q != null &&
      Number.isFinite(fav.q) &&
      t.cands.some(
        (c: Game) => c !== fav && c.n >= 15 && c.q != null && Number.isFinite(c.q) && c.q - fav.q >= 0.2,
      )
    ) {
      refutedFav++;
    }
  }

  return {
    i,
    unfinished: !!g.unfinished,
    winner: g.winner ?? 0,
    a: g.a,
    b: g.b,
    a_first: g.a_first,
    pair: g.pair,
    board_n,
    turn_cap,
    spells_enabled,
    start_turn: turns[0]?.turn ?? null,
    final_turn: g.final_turn ?? null,
    n_turns: turns.length,
    kids: mean(searched.map((t) => t.kids)),
    visits: mean(searched.map((t) => t.visits)),
    top_share: mean(searched.map((t) => top(t).n / Math.max(1, t.visits))),
    played_top: mean(searched.map((t) => (t.played === top(t).label ? 1 : 0))),
    picked_top: mean(searched.filter((t) => t.picked !== undefined).map((t) => (t.picked === top(t).label ? 1 : 0))),
    played_q: mean(playedQs),
    refuted_fav: refutedFav,
    fallback: turns.filter((t) => t.anchor?.from === "fallback").length,
    anchored: turns.filter((t) => t.anchor).length,
    value_dev: mean(searched.map((t) => Math.abs((t.value ?? 0.5) - 0.5))),
    a_turns: turns.filter((t) => t.mover === "a").length,
    shadowed: sh.length,
    agree: mean(sh.map((t) => (topSet(t.shadow).has(t.played) ? 1 : 0))),
    regret: mean(sh.map((t) => regretOf(t.shadow, t.played)).filter((x): x is number => x != null)),
    outside: mean(sh.map((t) => (t.shadow.cands.some((c: Game) => c.label === t.played) ? 0 : 1))),
    vdiff: mean(
      sh
        .filter((t) => t.value != null && t.shadow.value != null)
        .map((t) => Math.abs(t.value - t.shadow.value)),
    ),
  };
}

function listSources() {
  const roots = activeRoots();
  const multi = roots.length > 1;
  const out: {
    src: string;
    kind: "selfplay" | "match";
    label: string;
    gen: number | null;
    lineage: string;
    spells: boolean;
  }[] = [];

  for (const r of roots) {
    const prefix = multi ? `${r.id}:` : "";
    const tag = multi ? `[${r.id}] ` : "";
    const data = path.join(r.dir, "data");
    if (fs.existsSync(data)) {
      for (const d of fs.readdirSync(data)) {
        const ms = /^gens(\d+)$/.exec(d);
        if (ms && fs.existsSync(path.join(data, d, "games"))) {
          out.push({
            src: `${prefix}sps${ms[1]}`,
            kind: "selfplay",
            label: `${tag}self-play gens${ms[1]}`,
            gen: Number(ms[1]),
            lineage: r.id,
            spells: true,
          });
          continue;
        }
        const m = /^gen(\d+)$/.exec(d);
        if (m && fs.existsSync(path.join(data, d, "games"))) {
          out.push({
            src: `${prefix}sp${m[1]}`,
            kind: "selfplay",
            label: `${tag}self-play gen ${m[1]}`,
            gen: Number(m[1]),
            lineage: r.id,
            spells: r.spellsDefault,
          });
        }
      }
    }
    const ex = path.join(r.dir, "explorer");
    if (fs.existsSync(ex)) {
      for (const f of fs.readdirSync(ex)) {
        const m = /^(.*)\.jsonl$/.exec(f);
        if (!m) continue;
        const g = /gens?(\d+)/i.exec(m[1]) ?? /(\d+)/.exec(m[1]);
        out.push({
          src: `${prefix}m${m[1]}`,
          kind: "match",
          label: `${tag}${m[1]}`,
          gen: g ? Number(g[1]) : null,
          lineage: r.id,
          spells: r.spellsDefault || /gens\d+|spells/i.test(m[1]),
        });
      }
    }
  }
  const lineageRank = (l: string) => (l === "board10_spells" ? 0 : l === "board10" ? 1 : 2);
  out.sort(
    (x, y) =>
      lineageRank(x.lineage) - lineageRank(y.lineage) ||
      (y.gen ?? -1) - (x.gen ?? -1) ||
      x.src.localeCompare(y.src),
  );
  return out;
}

function listCheckpoints() {
  const roots = activeRoots();
  const out: {
    lineage: string;
    name: string;
    gen: number;
    spells: boolean;
    has_onnx: boolean;
    has_meta: boolean;
  }[] = [];
  for (const r of roots) {
    const nets = path.join(r.dir, "nets");
    if (!fs.existsSync(nets)) continue;
    for (const d of fs.readdirSync(nets)) {
      const m = /^gen(s?)(\d+)$/.exec(d);
      if (!m) continue;
      const full = path.join(nets, d);
      try {
        if (!fs.statSync(full).isDirectory()) continue;
      } catch {
        continue;
      }
      const files = fs.readdirSync(full);
      out.push({
        lineage: r.id,
        name: d,
        gen: Number(m[2]),
        spells: m[1] === "s" || r.spellsDefault,
        has_onnx: files.some((f) => f.endsWith(".onnx")),
        has_meta: files.includes("meta.json") || files.includes("spec.json"),
      });
    }
  }
  const lineageRank = (l: string) => (l === "board10_spells" ? 0 : l === "board10" ? 1 : 2);
  out.sort(
    (a, b) =>
      lineageRank(a.lineage) - lineageRank(b.lineage) ||
      b.gen - a.gen ||
      a.name.localeCompare(b.name),
  );
  return out;
}

function attachMiddlewares(middlewares: Connect.Server): void {
  middlewares.use("/explorer-data", (req, res) => {
    const send = (body: unknown, code = 200) => {
      res.statusCode = code;
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify(body));
    };
    try {
      const parts = (req.url ?? "/").split("?")[0].split("/").filter(Boolean).map(decodeURIComponent);
      if (parts[0] === "index") return send(listSources());
      if (parts[0] === "checkpoints") return send(listCheckpoints());
      const [src, what, arg] = parts;
      if (!src || !/^(?:[\w-]+:)?(sps?\d+|m[\w.-]+)$/.test(src)) return send({ error: "bad source" }, 400);
      if (what === "summary") return send(summariesOf(src));
      if (what === "game") {
        const g = gamesOf(src)[Number(arg)];
        if (!g) return send({ error: "no such game" }, 404);
        return send({ ...g, turns: (g.turns ?? []).map(norm) });
      }
      if (what === "t2") {
        return send(sampledT2Of(src));
      }
      send({ error: "unknown request" }, 404);
    } catch (e) {
      send({ error: String(e) }, 500);
    }
  });

  middlewares.use("/trees", (req, res) => {
    const sendJson = (body: unknown, code: number) => {
      res.statusCode = code;
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify(body));
    };

    const method = (req.method ?? "GET").toUpperCase();
    if (method !== "GET" && method !== "HEAD") {
      return sendJson({ error: "method not allowed" }, 405);
    }

    const rawPath = (req.url ?? "/").split("?")[0];
    if (rawPath.includes("\0")) {
      return sendJson({ error: "invalid path" }, 400);
    }

    let decoded: string;
    try {
      decoded = decodeURIComponent(rawPath);
    } catch {
      return sendJson({ error: "malformed path" }, 400);
    }

    if (decoded.includes("\0")) {
      return sendJson({ error: "invalid path" }, 400);
    }

    const rel = decoded.replace(/^\/+/, "");
    if (!rel) {
      return sendJson({ error: "not found" }, 404);
    }

    const resolvedRoot = path.resolve(TREES_ROOT);
    const target = path.resolve(resolvedRoot, rel);
    if (!target.startsWith(resolvedRoot + path.sep)) {
      return sendJson({ error: "forbidden" }, 403);
    }

    let realRoot: string;
    let realTarget: string;
    try {
      realRoot = fs.realpathSync(resolvedRoot);
      realTarget = fs.realpathSync(target);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code === "EACCES" || code === "EPERM") {
        return sendJson({ error: "forbidden" }, 403);
      }
      return sendJson({ error: "not found" }, 404);
    }

    const rootPrefix = realRoot.endsWith(path.sep) ? realRoot : realRoot + path.sep;
    if (realTarget !== realRoot && !realTarget.startsWith(rootPrefix)) {
      return sendJson({ error: "forbidden" }, 403);
    }

    let st: fs.Stats;
    try {
      st = fs.statSync(realTarget);
    } catch {
      return sendJson({ error: "not found" }, 404);
    }

    if (!st.isFile()) {
      return sendJson({ error: "not found" }, 404);
    }

    const contentType = target.toLowerCase().endsWith(".json")
      ? "application/json"
      : "application/octet-stream";
    res.statusCode = 200;
    res.setHeader("Content-Type", contentType);
    res.setHeader("Content-Length", String(st.size));
    res.setHeader("Cache-Control", "no-cache");

    if (method === "HEAD") {
      res.end();
      return;
    }

    const rs = fs.createReadStream(realTarget);
    rs.on("error", () => {
      if (!res.headersSent) {
        res.removeHeader("Content-Length");
        sendJson({ error: "read error" }, 500);
      } else {
        res.end();
      }
    });
    rs.pipe(res);
  });
}

export function explorerData(): Plugin {
  return {
    name: "explorer-data",
    configureServer(server) {
      attachMiddlewares(server.middlewares);
    },
    configurePreviewServer(server) {
      attachMiddlewares(server.middlewares);
    },
  };
}
