/** A position with a turn drawn on it: moves as arrows, attacks as dashed red
 * arrows, spawns as green rings. Shared by the training-data explorer and the
 * lattice panel, so a turn reads the same in both.
 *
 * It reads both label formats the engine prints:
 * - complete turns (`lattice_ui::turn_label`, the logged turns): whitespace-
 *   separated `Zc0→d1`, `d1✕e2`, `+Z`, `Z@b1`;
 * - tier-2 commitments (`StepState::step_label`), one per label: `move zombie
 *   c0d1`, `hold zombie c0`, `kill zombie e2`, `unsummon zombie e2`, `spare
 *   zombie e2`, `Z@b1`, `no spawn b1`. A fate names only its target (who
 *   attacks is decided later), so it is drawn on the target.
 */

import { decode, px, py, HEX_POINTS, SVG_W, SVG_H, Piece, IS_GRAVEYARD } from "./Board";
import { N, CELLS } from "./size";

/** The engine's cell names (`map::cell_name`: file a-g, row 0-6), which the
 *  labels use -- not `history.ts`'s 1-based ones. */
export const cellName = (i: number) => `${String.fromCharCode(97 + (i % N))}${Math.floor(i / N)}`;
const CELL_OF = new Map(Array.from({ length: CELLS }, (_, i) => [cellName(i), i]));

export interface Marks {
  moves: [number, number][];
  attacks: [number, number][];
  spawns: [number, string][];
  /** Tier-2 commitments that name one cell. */
  holds: number[];
  kills: number[];
  unsummons: number[];
  spares: number[];
  noSpawns: number[];
}

const empty = (): Marks => ({ moves: [], attacks: [], spawns: [], holds: [], kills: [], unsummons: [], spares: [], noSpawns: [] });

/** The actions of turn labels and commitment labels (see the module doc). */
export function marksOf(labels?: string | string[]): Marks {
  const m = empty();
  const cell = (s: string) => CELL_OF.get(s);
  for (const label of typeof labels === "string" ? [labels] : labels ?? []) {
    const l = label.trim();
    let x = /^move .+ ([a-g]\d)([a-g]\d)$/.exec(l);
    if (x) {
      const [a, b] = [cell(x[1]), cell(x[2])];
      if (a != null && b != null) m.moves.push([a, b]);
      continue;
    }
    x = /^(hold|kill|unsummon|spare) .+ ([a-g]\d)$/.exec(l);
    if (x) {
      const c = cell(x[2]);
      if (c != null) ({ hold: m.holds, kill: m.kills, unsummon: m.unsummons, spare: m.spares })[x[1] as "hold"].push(c);
      continue;
    }
    x = /^no spawn ([a-g]\d)$/.exec(l);
    if (x) {
      const c = cell(x[1]);
      if (c != null) m.noSpawns.push(c);
      continue;
    }
    for (const tok of l.split(/\s+/)) {
      x = /^[A-Z]([a-g]\d)→([a-g]\d)$/.exec(tok);
      if (x) {
        const [a, b] = [cell(x[1]), cell(x[2])];
        if (a != null && b != null) m.moves.push([a, b]);
        continue;
      }
      x = /^([a-g]\d)✕([a-g]\d)$/.exec(tok);
      if (x) {
        const [a, b] = [cell(x[1]), cell(x[2])];
        if (a != null && b != null) m.attacks.push([a, b]);
        continue;
      }
      x = /^([A-Z])@([a-g]\d)$/.exec(tok);
      if (x) {
        const c = cell(x[2]);
        if (c != null) m.spawns.push([c, x[1]]);
      }
    }
  }
  return m;
}

const MOVE = "#f5f5f5";
const ATTACK = "#ff5a5a";
const SPAWN = "#7CFC9A";
const UNSUMMON = "#c58bff";
/** The highlighted label (a hovered candidate): every mark in one color. */
const HL = "#ffcc33";
const HEADS = [MOVE, ATTACK, HL];

function Arrow({ from, to, color, dash }: { from: number; to: number; color: string; dash?: boolean }) {
  const [x1, y1, x2, y2] = [px(from), py(from), px(to), py(to)];
  const d = Math.hypot(x2 - x1, y2 - y1) || 1;
  const k = (d - 9) / d;
  return (
    <line
      x1={x1} y1={y1} x2={x1 + (x2 - x1) * k} y2={y1 + (y2 - y1) * k}
      stroke={color} strokeWidth={3} strokeDasharray={dash ? "5 3" : undefined}
      markerEnd={`url(#tb-head-${color.slice(1)})`} opacity={0.9}
    />
  );
}

function Layer({ m, hl }: { m: Marks; hl?: boolean }) {
  const c = (x: string) => (hl ? HL : x);
  const at = (i: number) => `translate(${px(i)},${py(i)})`;
  return (
    <g>
      {m.moves.map(([a, b], k) => <Arrow key={`m${k}`} from={a} to={b} color={c(MOVE)} />)}
      {m.attacks.map(([a, b], k) => <Arrow key={`a${k}`} from={a} to={b} color={c(ATTACK)} dash />)}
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

/** Position `pos` (a `GameState.payload` hex) with `label` drawn on it, and
 *  `hl` (say, a hovered candidate) on top in gold. */
export function TurnBoard({ pos, label, hl, coords = false, title }: { pos: string; label?: string | string[]; hl?: string; coords?: boolean; title?: string }) {
  const bytes = new Uint8Array(pos.length / 2);
  for (let i = 0; i < bytes.length; i++) bytes[i] = parseInt(pos.slice(2 * i, 2 * i + 2), 16);
  const d = decode(bytes);
  return (
    <div>
      {title && <div style={{ fontSize: 12, color: "#555", marginBottom: 2 }}>{title}</div>}
      <svg width={SVG_W} height={SVG_H} style={{ background: "#20242b", borderRadius: 8, flex: "0 0 auto" }}>
        <defs>
          {HEADS.map((c) => (
            <marker key={c} id={`tb-head-${c.slice(1)}`} viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill={c} />
            </marker>
          ))}
        </defs>
        {Array.from({ length: d.cells.length }, (_, i) => (
          <g key={i} transform={`translate(${px(i)},${py(i)})`}>
            <polygon points={HEX_POINTS} fill={IS_GRAVEYARD[i] ? "#4a4438" : "#2c313a"} stroke="#454b55" strokeWidth={1} />
            {IS_GRAVEYARD[i] && <polygon points={HEX_POINTS} transform="scale(0.8)" fill="none" stroke="#c8b06a" strokeWidth={1.5} />}
            {IS_GRAVEYARD[i] && d.cells[i] === 0 && (
              <text textAnchor="middle" dy="0.35em" fontSize={15} fill="#9a8f74">†</text>
            )}
            {d.cells[i] !== 0 && <Piece cell={d.cells[i]} pstate={d.pstate[i]} grave={IS_GRAVEYARD[i]} />}
            {coords && (
              <text textAnchor="middle" y={-11} fontSize={8} fill="#8a909a">{cellName(i)}</text>
            )}
          </g>
        ))}
        <Layer m={marksOf(label)} />
        {hl && <Layer m={marksOf(hl)} hl />}
      </svg>
      <div style={{ fontSize: 12, color: "#555", marginTop: 2, width: SVG_W, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
        turn {d.turn} · {d.side === 0 ? "yellow" : "blue"} to move · ${d.money[0]} / ${d.money[1]}
        {d.winner ? ` · ${["", "yellow wins", "blue wins", "draw"][d.winner]}` : ""}
      </div>
    </div>
  );
}
