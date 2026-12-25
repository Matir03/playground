/** The game record, rendered as a clickable tree of whole turns grouped by
 *  action type, with an interactive mini-board preview alongside it.
 *
 * Grouped by turn rather than by ply. A Minions turn is a sequence of actions —
 * spells, moves, attacks, buys, spawns, and offer picks — so a flat ply list is
 * hard to scan and hides the boundary that matters: whose turn it was and what
 * the whole turn amounted to.
 *
 * Hovering any turn in the record previews that turn (with move/attack diff and
 * spell target/arrow overlays) on the mini-board alongside the list; clicking
 * jumps straight to that position.
 */

import { memo, useLayoutEffect, useMemo, useRef, useState } from "react";
import { tryDecodeBoard } from "./boardModel";
import { isGeneralingToken } from "./generaling";
import { type HNode, type History, type TurnInfo, isBoundary, moveLabel, node, tipOf } from "./history";
import { formatSpellName, spellMetaById } from "./spells";
import { TurnBoard } from "./TurnBoard";

export interface LiveTurnDraft {
  turn: number;
  side: number;
  /** Actions played so far in this turn (attack-phase moves + staged buys/spawns). */
  parts: string[];
  /** Node id inside an in-progress `hist` block that this draft supersedes so it isn't duplicated. */
  histNodeId?: number;
  /** Highlight as the active turn being played. */
  active?: boolean;
}

export interface OpeningChip {
  text: string;
  title?: string;
}

export interface MoveListProps {
  hist: History;
  /** Turn number and side to move for a position; the caller owns decoding. */
  info: TurnInfo;
  onGoto: (id: number) => void;
  onPromote: (id: number) => void;
  onDrop: (id: number) => void;
  sideFill: readonly string[];
  /** Persistent opening-gold / auction summary chip shown at the top of the record. */
  openingChip?: OpeningChip | null;
  /** Active in-progress turn, pinned visibly at the bottom of the record. */
  liveTurn?: LiveTurnDraft | null;
  maxHeight?: number | string;
  /** Render without outer card chrome (when wrapped by a parent card). */
  embedded?: boolean;
  /** Fill the remaining vertical space of a fixed-height flex parent. */
  fill?: boolean;
  /** Show an interactive mini-board preview alongside the turn list. */
  showMiniBoard?: boolean;
  /** Mirror live board flip on the mini-board preview. */
  flipped?: boolean;
  /** Mirror live board stat badges on the mini-board preview. */
  showStats?: boolean;
}

const MAIN_ACCENT = "var(--accent)";
const VAR_ACCENT = "#a78bfa";

export type ActionBucketKey = "generaling" | "spells" | "combat" | "moves" | "shop" | "settle";

export interface DisplayToken {
  raw: string;
  text: string;
  bucket: ActionBucketKey;
  kind?: "cast" | "discard" | "terrain" | "pick" | "exile" | "generaling" | "other";
}

interface ActionGroup {
  key: ActionBucketKey;
  glyph: string;
  label: string;
  tokens: DisplayToken[];
}

const GROUP_META: Record<ActionBucketKey, { glyph: string; label: string; color: string }> = {
  generaling: { glyph: "⚙", label: "Generaling", color: "#fbbf24" },
  spells: { glyph: "✦", label: "Spells", color: "#c4b5fd" },
  moves: { glyph: "→", label: "Moves", color: "#93c5fd" },
  combat: { glyph: "⚔", label: "Combat", color: "#fca5a5" },
  shop: { glyph: "+", label: "Shop & Spawns", color: "#86efac" },
  settle: { glyph: "◆", label: "Settle & Picks", color: "#fde68a" },
};

const BUCKET_ORDER: readonly ActionBucketKey[] = ["generaling", "spells", "moves", "combat", "shop", "settle"];

function prettySpellId(rawId: string): string {
  const slug = rawId.trim().toLowerCase();
  return formatSpellName(slug);
}

/** Resolve raw token text (including generaling, spell names & offered-spell picks from pre-move state)
 *  and classify it into its action-type bucket. */
export function classifyToken(raw: string, prevNode?: HNode | null): DisplayToken {
  const tok = raw.trim();
  // Stage-1 Generaling actions (`⚙March #0 Skeleton`, `⚙Tech #2 Warg`, `march`, `tech:0`, `buy_extra_credit`, etc.)
  if (isGeneralingToken(tok)) {
    const clean = tok.startsWith("⚙") ? tok.slice(1).trim() : tok;
    return { raw: tok, text: clean || tok, bucket: "generaling", kind: "generaling" };
  }
  // Offered spell pick: `pick_spell 0`, `pick_spell 0 (shield)`, or `pick_spell shield` -> `+Shield`
  const pickSpell = /^pick_spell\s+(?:(\d+)(?:\s*\(([a-z_]+)\))?|([a-z_]+))$/i.exec(tok);
  if (pickSpell) {
    const idx = pickSpell[1] !== undefined ? Number(pickSpell[1]) : -1;
    let spName = pickSpell[2]
      ? prettySpellId(pickSpell[2])
      : pickSpell[3]
        ? prettySpellId(pickSpell[3])
        : null;
    if (!spName && idx >= 0 && prevNode) {
      const prevBoard = tryDecodeBoard(prevNode.state.payload);
      const offeredId = prevBoard?.spells?.offered?.[idx];
      if (offeredId !== undefined) {
        spName = spellMetaById(offeredId)?.label ?? formatSpellName(spellMetaById(offeredId)?.name ?? `spell_${offeredId}`);
      }
    }
    return {
      raw: tok,
      text: spName ? `+${spName}` : idx >= 0 ? `pick #${idx + 1}` : "pick",
      bucket: "settle",
      kind: "pick",
    };
  }
  // Voluntary spell discard: `−✦fester` / `discard fester`
  if (tok.startsWith("−✦") || tok.startsWith("-✦")) {
    return { raw: tok, text: `−${prettySpellId(tok.slice(2))}`, bucket: "spells", kind: "discard" };
  }
  if (tok.startsWith("discard ")) {
    return { raw: tok, text: `−${prettySpellId(tok.slice(8))}`, bucket: "spells", kind: "discard" };
  }
  // Native terrain spawn: `⛰firestorm@c2→d3` / `spawn_terrain firestorm c2 d3` / `terrain firestorm@c2→d3`
  if (tok.startsWith("⛰")) {
    const body = tok.slice(1);
    const at = body.indexOf("@");
    const text = at > 0 ? `⛰${prettySpellId(body.slice(0, at))} ${body.slice(at + 1)}` : tok;
    return { raw: tok, text, bucket: "spells", kind: "terrain" };
  }
  if (tok.startsWith("spawn_terrain ") || tok.startsWith("terrain ")) {
    const rest = tok.replace(/^(?:spawn_terrain|terrain)\s+/, "");
    const parts = rest.split(/\s+/);
    const text = parts.length >= 3 ? `⛰${prettySpellId(parts[0])} ${parts[1]}→${parts[2]}` : `⛰${rest}`;
    return { raw: tok, text, bucket: "spells", kind: "terrain" };
  }
  // Cast spell: `✦shield@c2`, `✦reposition@c2→d3`, `✦wild_card@e4→damage`, `✦mana_well`, or `cast ...`
  if (tok.startsWith("✦")) {
    const body = tok.slice(1);
    const at = body.indexOf("@");
    if (at > 0) {
      const sp = prettySpellId(body.slice(0, at));
      const arg = body.slice(at + 1).replace("→damage", " dmg").replace("→unsummon", " uns");
      return { raw: tok, text: `${sp} ${arg}`, bucket: "spells", kind: "cast" };
    }
    return { raw: tok, text: prettySpellId(body), bucket: "spells", kind: "cast" };
  }
  if (/^cast[23]?\s+/.test(tok)) {
    const rest = tok.replace(/^cast[23]?\s+/, "");
    const [spRaw, ...args] = rest.split(/\s+/);
    const sp = prettySpellId(spRaw ?? rest);
    return { raw: tok, text: args.length ? `${sp} ${args.join("→")}` : sp, bucket: "spells", kind: "cast" };
  }
  // Necro pick / resign / pass
  if (tok.startsWith("pick ") || tok.startsWith("pick_necro ")) {
    return { raw: tok, text: tok.replace(/^pick_necro\s+/, "necro "), bucket: "settle", kind: "pick" };
  }
  if (tok === "pass" || tok === "resign" || tok === "…") {
    return { raw: tok, text: tok, bucket: "settle", kind: "other" };
  }
  // Shop buys (`+K`, `buy skeleton`) & spawns (`K@b1`, `spawn skeleton b1`)
  if (tok.startsWith("+") || tok.startsWith("buy ") || /^[A-Z]@[a-j]\d$/i.test(tok) || tok.startsWith("spawn ")) {
    return { raw: tok, text: tok, bucket: "shop", kind: "other" };
  }
  // Combat: attacks (`c2×d3`, `c2✕d3`, `attack ...`) & exiles (`✕c2`, `exile ...`)
  if (tok.includes("×") || tok.includes("✕") || tok.startsWith("attack ") || tok.startsWith("exile ")) {
    return {
      raw: tok,
      text: tok,
      bucket: "combat",
      kind: tok.startsWith("✕") || tok.startsWith("exile ") ? "exile" : "other",
    };
  }
  // Moves (`c2–d3`, `Zc2→d3`, `move ...`) & cycles (`(a0 b0)`)
  if (tok.includes("–") || tok.includes("→") || tok.includes("->") || tok.startsWith("(") || tok.startsWith("move ") || tok.startsWith("cycle ")) {
    return { raw: tok, text: tok, bucket: "moves", kind: "other" };
  }
  return { raw: tok, text: tok, bucket: "settle", kind: "other" };
}

function groupTokens(tokens: DisplayToken[]): ActionGroup[] {
  const map = new Map<ActionBucketKey, DisplayToken[]>();
  for (const t of tokens) {
    const arr = map.get(t.bucket);
    if (arr) arr.push(t);
    else map.set(t.bucket, [t]);
  }
  const groups: ActionGroup[] = [];
  for (const key of BUCKET_ORDER) {
    const arr = map.get(key);
    if (arr && arr.length > 0) {
      groups.push({ key, glyph: GROUP_META[key].glyph, label: GROUP_META[key].label, tokens: arr });
    }
  }
  return groups;
}

function tokenStyleColor(tok: DisplayToken, here: boolean): string | undefined {
  if (here) {
    if (tok.kind === "discard") return "#fbcfe8";
    if (tok.kind === "terrain") return "#99f6e4";
    if (tok.bucket === "generaling") return "#fef3c7";
    if (tok.bucket === "spells") return "#ede9fe";
    return "#fff";
  }
  if (tok.kind === "discard") return "#f9a8d4";
  if (tok.kind === "terrain") return "#5eead4";
  return GROUP_META[tok.bucket].color;
}

interface Block {
  turn: number;
  side: number;
  /** True when this block is Phase B (fresh post-reset board within the same turn). */
  postReset: boolean;
  /** Node immediately preceding this turn (for diff & offered-spell lookup). */
  beforeId: number;
  nodes: HNode[];
  /** Starts partway through a turn: a variation that shares the turn's first
   *  actions with the line it branched from. */
  partial: boolean;
}

/** Walk the line from `startId` (exclusive) and group it into turns. The first
 *  step follows `first` when given, which is how a variation is rendered:
 *  from its branch point, down its own child rather than the main one. */
function blocksFrom(hist: History, startId: number, info: MoveListProps["info"], first?: number): Block[] {
  const out: Block[] = [];
  let cur = node(hist, startId);
  let next = first ?? cur?.children[0];
  while (cur && next !== undefined) {
    const child = node(hist, next);
    if (!child) break;
    const last = out[out.length - 1];
    if (last && !isBoundary(hist, cur.id, info)) last.nodes.push(child);
    else {
      const { turn, side, postResetSameTurn } = info(cur.state);
      out.push({
        turn,
        side,
        postReset: !!postResetSameTurn,
        beforeId: cur.id,
        nodes: [child],
        partial: !isBoundary(hist, cur.id, info),
      });
    }
    cur = child;
    next = cur.children[0];
  }
  return out;
}

/** Collect every block across the entire history tree (indexed by every node id in the block)
 *  so hovering or selecting any turn immediately resolves its pre-turn & post-turn states. */
function indexAllBlocks(hist: History, info: TurnInfo): Map<number, Block> {
  const byNodeId = new Map<number, Block>();
  const walk = (startId: number, first?: number) => {
    const blocks = blocksFrom(hist, startId, info, first);
    for (const b of blocks) {
      for (const n of b.nodes) byNodeId.set(n.id, b);
    }
    for (const b of blocks) {
      for (const n of b.nodes) {
        const parent = n.parent !== null ? node(hist, n.parent) : undefined;
        if (!parent || parent.children.length < 2 || parent.children[0] !== n.id) continue;
        for (const vid of parent.children.slice(1)) {
          walk(parent.id, vid);
        }
      }
    }
  };
  walk(hist.root);
  return byNodeId;
}

/** A turn's classified action tokens, omitting phase ends (`end`). */
function blockTokens(hist: History, b: Block, done: boolean): { tokens: DisplayToken[]; rawLabels: string[] } {
  const tokens: DisplayToken[] = [];
  const rawLabels: string[] = [];
  if (b.partial) tokens.push({ raw: "…", text: "…", bucket: "settle", kind: "other" });
  for (const n of b.nodes) {
    if (n.kind === "move" && !n.isGenStep && n.move?.[0] === 4) continue;
    const prevNode = n.parent !== null ? node(hist, n.parent) : null;
    const s = moveLabel(n.move, n);
    if (n.kind === "turn") {
      rawLabels.push(s);
      for (const part of s.split(/\s{2,}/).filter(Boolean)) {
        tokens.push(classifyToken(part, prevNode));
      }
    } else {
      if (n.isGenStep && (s === "⚙End Gen" || s === "⚙End Generaling" || s.toLowerCase() === "end_generaling")) {
        continue;
      }
      rawLabels.push(s);
      tokens.push(classifyToken(s, prevNode));
    }
  }
  if (tokens.length === 0 && done) {
    tokens.push({ raw: "pass", text: "pass", bucket: "settle", kind: "other" });
  }
  if (!done) {
    tokens.push({ raw: "…", text: "…", bucket: "settle", kind: "other" });
  }
  return { tokens, rawLabels };
}

function Line({
  startId,
  first,
  depth,
  p,
  hoveredId,
  onHover,
}: {
  startId: number;
  first?: number;
  depth: number;
  p: MoveListProps;
  hoveredId: number | null;
  onHover: (id: number | null) => void;
}) {
  const blocks = blocksFrom(p.hist, startId, p.info, first);
  if (!blocks.length) return null;
  const accent = depth > 0 ? VAR_ACCENT : MAIN_ACCENT;
  const hiddenNodeId = p.liveTurn?.histNodeId;

  return (
    <>
      {blocks.map((b) => {
        const end = b.nodes[b.nodes.length - 1];
        const done = isBoundary(p.hist, end.id, p.info);
        if (!done && hiddenNodeId !== undefined && b.nodes.some((n) => n.id === hiddenNodeId)) {
          return null;
        }
        const here = b.nodes.some((n) => n.id === p.hist.current);
        const hovered = hoveredId === end.id;
        const { tokens } = blockTokens(p.hist, b, done);
        const groups = groupTokens(tokens);
        const hasSpells = groups.some((g) => g.key === "spells");
        return (
          <div
            key={`${b.turn}:${b.side}:${b.nodes[0].id}`}
            className={`move-list-row${here ? " move-list-row--here" : ""}${hovered ? " move-list-row--hover" : ""}${hasSpells ? " move-list-row--spell" : ""}`}
          >
            <span
              className="move-list-turn-num"
              title={b.postReset ? `Turn ${b.turn} (post-reset continuation)` : `Turn ${b.turn}`}
            >
              T{b.turn}
              {b.postReset ? "↺" : ""}{" "}
              <span style={{ color: p.sideFill[b.side], fontWeight: 700 }}>●</span>
            </span>
            <button
              type="button"
              data-current={here || undefined}
              aria-current={here ? "step" : undefined}
              onClick={() => p.onGoto(end.id)}
              onMouseEnter={() => onHover(end.id)}
              onFocus={() => onHover(end.id)}
              className="move-list-turn-btn"
              style={{
                background: here ? accent : hovered ? "rgba(96, 165, 250, 0.14)" : undefined,
                borderColor: here ? "transparent" : hovered ? "rgba(96, 165, 250, 0.45)" : undefined,
                color: here ? "#fff" : depth > 0 ? VAR_ACCENT : "var(--text)",
                fontWeight: here ? 600 : 400,
                fontStyle: done ? "normal" : "italic",
              }}
              title={
                done
                  ? "Hover to preview on mini-board · Click to jump to the position after this turn"
                  : "Turn in progress — click to jump to current live position"
              }
            >
              <span className="move-list-turn-groups">
                {groups.map((g) => (
                  <span key={g.key} className={`move-list-group move-list-group--${g.key}`} title={g.label}>
                    <span
                      className="move-list-group-tag"
                      style={{ color: here ? "rgba(255,255,255,0.82)" : GROUP_META[g.key].color }}
                      aria-label={g.label}
                    >
                      {g.glyph}
                    </span>
                    <span className="move-list-group-tokens">
                      {g.tokens.map((tok, i) => (
                        <span
                          key={i}
                          className={tok.bucket === "spells" ? "move-list-tok move-list-tok--spell" : "move-list-tok"}
                          style={{ color: tokenStyleColor(tok, here) }}
                        >
                          {tok.text}
                        </span>
                      ))}
                    </span>
                  </span>
                ))}
              </span>
            </button>
          </div>
        );
      })}
      {blocks.flatMap((b) =>
        b.nodes.flatMap((n) => {
          const parent = node(p.hist, n.parent!);
          if (!parent || parent.children.length < 2 || parent.children[0] !== n.id) return [];
          return parent.children.slice(1).map((vid) => (
            <div
              key={vid}
              style={{
                margin: `2px 0 4px ${10 + depth * 8}px`,
                paddingLeft: 7,
                borderLeft: "2px solid rgba(124,58,237,0.35)",
              }}
            >
              <Line startId={parent.id} first={vid} depth={depth + 1} p={p} hoveredId={hoveredId} onHover={onHover} />
              <div style={{ display: "flex", gap: 4, paddingLeft: "2.5rem" }}>
                <button
                  type="button"
                  onClick={() => p.onPromote(vid)}
                  className="move-list-var-btn"
                  title="make this the main line"
                >
                  ↑main
                </button>
                <button
                  type="button"
                  onClick={() => p.onDrop(vid)}
                  className="move-list-var-btn move-list-var-btn--danger"
                  title="delete this variation"
                >
                  ✕
                </button>
              </div>
            </div>
          ));
        }),
      )}
    </>
  );
}

/** Memoized: the board re-renders on every hover and engine tick, and the
 *  record only changes when `hist` (or a callback) does. */
export const MoveList = memo(function MoveList(props: MoveListProps) {
  const { hist, liveTurn } = props;
  const hasLiveTurn = !!liveTurn && liveTurn.parts.length > 0;
  const empty = (node(hist, hist.root)?.children.length ?? 0) === 0;
  const boxRef = useRef<HTMLDivElement>(null);
  const [hoveredId, setHoveredId] = useState<number | null>(null);

  useLayoutEffect(() => {
    const box = boxRef.current;
    if (!box) return;
    if (hist.current === hist.root) {
      box.scrollTop = 0;
      return;
    }
    if (hasLiveTurn && liveTurn?.active) {
      box.scrollTop = box.scrollHeight;
      return;
    }
    const el = box.querySelector<HTMLElement>('[data-current="true"]');
    if (!el) return;
    const atLineTip = hist.current === tipOf(hist, hist.current);
    const b = box.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    if (atLineTip) {
      const delta = r.bottom - b.bottom + 8;
      if (delta > 0 || r.top < b.top) box.scrollTop += delta;
    } else if (r.top < b.top) {
      box.scrollTop -= b.top - r.top + 8;
    } else if (r.bottom > b.bottom) {
      box.scrollTop += r.bottom - b.bottom + 8;
    }
  }, [hist.current, hist.nodes, hasLiveTurn, liveTurn?.active, liveTurn?.parts.length]);

  const embedded = props.embedded ?? false;
  const fill = props.fill ?? false;
  const showMiniBoard = props.showMiniBoard ?? false;
  const rootBlocks = empty ? [] : blocksFrom(hist, hist.root, props.info);
  const hasVisibleHistory =
    rootBlocks.some((b) => {
      const end = b.nodes[b.nodes.length - 1];
      const done = isBoundary(hist, end.id, props.info);
      return done || liveTurn?.histNodeId === undefined || !b.nodes.some((n) => n.id === liveTurn.histNodeId);
    });

  const blockIndex = useMemo(() => (showMiniBoard ? indexAllBlocks(hist, props.info) : null), [showMiniBoard, hist, props.info]);

  // Resolve the turn shown in the mini-board: hovered turn if hovering, else current turn.
  const preview = useMemo(() => {
    if (!showMiniBoard) return null;
    const targetId = hoveredId !== null && hist.nodes.has(hoveredId) ? hoveredId : hist.current;
    const targetNode = node(hist, targetId) ?? node(hist, hist.root);
    if (!targetNode) return null;
    const blk = targetId === hist.root ? undefined : blockIndex?.get(targetId);
    const endNode = blk ? blk.nodes[blk.nodes.length - 1] : targetNode;
    const beforeNode = blk ? node(hist, blk.beforeId) : undefined;
    const done = blk ? isBoundary(hist, endNode.id, props.info) : true;
    const parsed = blk ? blockTokens(hist, blk, done) : null;
    const spellTokens = parsed ? parsed.tokens.filter((t) => t.bucket === "spells" || t.kind === "pick") : [];
    return {
      id: endNode.id,
      isStart: !blk,
      isHover: hoveredId !== null && hoveredId === endNode.id && hoveredId !== hist.current,
      turn: blk?.turn ?? 0,
      side: blk?.side ?? 0,
      postReset: blk?.postReset ?? false,
      pos: endNode.state.payload,
      prevPos: beforeNode?.state.payload ?? null,
      labels: parsed?.rawLabels ?? [],
      spellTokens,
    };
  }, [showMiniBoard, hoveredId, hist, blockIndex, props.info]);

  const liveGroups = useMemo(() => {
    if (!hasLiveTurn || !liveTurn) return [];
    return groupTokens(liveTurn.parts.map((tok) => classifyToken(tok)));
  }, [hasLiveTurn, liveTurn]);

  const listBody = (
    <div className="move-list-pane">
      {(hasVisibleHistory || !hasLiveTurn || !!props.openingChip) && (
        <div
          ref={boxRef}
          className="move-list-scroll"
          onMouseLeave={() => setHoveredId(null)}
          style={{
            padding: embedded ? "0.28rem 0.36rem" : "0.45rem 0.6rem",
            flex: "1 1 0",
            minHeight: 0,
            overflowY: "auto",
            overflowX: "hidden",
          }}
        >
          {props.openingChip && (
            <div className="move-list-opening" title={props.openingChip.title ?? props.openingChip.text}>
              <span className="move-list-opening-tag">Gold</span>
              <span className="move-list-opening-text">{props.openingChip.text}</span>
            </div>
          )}
          {!empty && (
            <div className={`move-list-row${hist.current === hist.root ? " move-list-row--here" : ""}`}>
              <span className="move-list-turn-num">T0</span>
              <button
                type="button"
                data-current={hist.current === hist.root || undefined}
                onClick={() => props.onGoto(hist.root)}
                onMouseEnter={() => setHoveredId(hist.root)}
                onFocus={() => setHoveredId(hist.root)}
                className="move-list-turn-btn"
                style={{
                  background: hist.current === hist.root ? MAIN_ACCENT : hoveredId === hist.root ? "rgba(96, 165, 250, 0.14)" : undefined,
                  color: hist.current === hist.root ? "#fff" : "var(--text-muted)",
                  fontWeight: hist.current === hist.root ? 600 : 400,
                }}
                title="Jump to initial Turn 0 opening position"
              >
                Start position
              </button>
            </div>
          )}
          {empty && !hasLiveTurn ? (
            <div style={{ color: "var(--text-muted)", fontSize: "0.76rem", padding: "2px 4px" }}>
              No moves yet
            </div>
          ) : (
            <Line startId={hist.root} depth={0} p={props} hoveredId={hoveredId} onHover={setHoveredId} />
          )}
        </div>
      )}
      {hasLiveTurn && liveTurn && (
        <div
          className={`move-list-live-turn${liveTurn.side === 0 ? " move-list-live-turn--yellow" : " move-list-live-turn--blue"}${hasVisibleHistory ? " move-list-live-turn--docked" : ""}`}
          aria-live="polite"
          title={`Turn ${liveTurn.turn} in progress`}
        >
          <span className="move-list-turn-num" style={{ color: "var(--text)", fontWeight: 700 }}>
            T{liveTurn.turn}{" "}
            <span style={{ color: props.sideFill[liveTurn.side], fontWeight: 700 }}>●</span>
          </span>
          <div className="move-list-turn-groups">
            {liveGroups.map((g) => (
              <span key={g.key} className={`move-list-group move-list-group--${g.key}`} title={g.label}>
                <span className="move-list-group-tag" style={{ color: GROUP_META[g.key].color }}>
                  {g.glyph}
                </span>
                <span className="move-list-group-tokens">
                  {g.tokens.map((tok, i) => (
                    <span
                      key={i}
                      className={tok.bucket === "spells" ? "move-list-tok move-list-tok--spell" : "move-list-tok"}
                      style={{ color: tokenStyleColor(tok, false) }}
                    >
                      {tok.text}
                    </span>
                  ))}
                </span>
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );

  return (
    <div
      className={`${fill ? "move-list-container move-list-container--fill" : "move-list-container"}${showMiniBoard ? " move-list-container--split" : ""}`}
      style={{
        border: "1px solid var(--border)",
        borderRadius: embedded ? "var(--radius-sm)" : "var(--radius-md)",
        ...(fill
          ? { flex: "1 1 0", minHeight: 0, ...(props.maxHeight !== undefined ? { maxHeight: props.maxHeight } : null) }
          : { maxHeight: props.maxHeight ?? 300 }),
        background: embedded ? "var(--surface-subtle)" : "var(--surface)",
        color: "var(--text)",
        boxShadow: embedded ? undefined : "var(--shadow-sm)",
      }}
    >
      {listBody}
      {showMiniBoard && preview && (
        <div className="move-list-preview">
          <div className="move-list-preview-header">
            <span className="move-list-preview-title">
              {preview.isStart ? (
                "Start (T0)"
              ) : (
                <>
                  T{preview.turn}
                  {preview.postReset ? "↺" : ""}{" "}
                  <span style={{ color: props.sideFill[preview.side] }}>●</span>{" "}
                  {preview.side === 0 ? "Yellow" : "Blue"}
                </>
              )}
            </span>
            {preview.isHover ? (
              <span className="move-list-preview-badge move-list-preview-badge--hover">preview</span>
            ) : (
              <span className="move-list-preview-badge">current</span>
            )}
          </div>
          <div
            className="move-list-preview-board"
            onClick={() => props.onGoto(preview.id)}
            title="Click mini-board to jump to this turn"
          >
            <TurnBoard
              pos={preview.pos}
              prevPos={preview.prevPos}
              label={preview.labels}
              flipped={props.flipped}
              showStats={props.showStats}
              compact
            />
          </div>
          {preview.spellTokens.length > 0 && (
            <div className="move-list-preview-spells" title="Spells & picks played on this turn">
              {preview.spellTokens.map((tok, i) => (
                <span
                  key={i}
                  className="move-list-preview-spell-chip"
                  style={{ color: tokenStyleColor(tok, false) }}
                >
                  {tok.kind === "pick" ? `◆ ${tok.text}` : tok.kind === "terrain" ? tok.text : `✦ ${tok.text}`}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
});
