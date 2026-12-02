/** Timed matches: a fixed time per turn for each side (asymmetric allowed),
 *  each side's first turn untimed (the net's is a warm-up at a fixed visit
 *  count). A human whose time runs out has the turn ended on the spot; the
 *  net searches until its time and then wraps up. A net seat can play a fixed
 *  visit count per turn instead.
 *
 *  Every number here ends up either on a clock (seconds) or in a
 *  `/latapi/config` query (visits, in-flight), so none of them may ever be
 *  0, negative or NaN: an empty box would otherwise expire a human's turn the
 *  moment it starts, or ask the net for `n1=NaN`. Inputs keep the text being
 *  typed and only commit a clamped, finite value. */

import { useEffect, useState, type CSSProperties } from "react";

export interface SideTC {
  /** The net only: "visits" plays a fixed visit count per turn, no clock. */
  mode: "clock" | "visits";
  /** Seconds per turn. */
  secs: number;
  visits: number;
  /** The net's tier-1 visits in flight. */
  inflight: number;
}

export const DEFAULT_TC: SideTC = { mode: "clock", secs: 60, visits: 800, inflight: 32 };

/** Bounds of each setting; `int` ones are rounded. */
export const TC_LIMITS = {
  secs: { min: 1, max: 24 * 3600, int: false },
  visits: { min: 1, max: 10_000_000, int: true },
  inflight: { min: 1, max: 256, int: true },
  warmup: { min: 1, max: 10_000_000, int: true },
} as const;

type Limit = { min: number; max: number; int: boolean };

/** `v` as a finite number within `lim`, or `fallback` when it is not a number. */
export function clampSetting(v: unknown, lim: Limit, fallback: number): number {
  const n = typeof v === "number" ? v : Number(v);
  if (!Number.isFinite(n)) return fallback;
  const r = lim.int ? Math.round(n) : n;
  return Math.min(lim.max, Math.max(lim.min, r));
}

/** A side's settings with every number made safe (for the clock and the config query). */
export function sanitizeTC(t: SideTC): SideTC {
  return {
    mode: t.mode === "visits" ? "visits" : "clock",
    secs: clampSetting(t.secs, TC_LIMITS.secs, DEFAULT_TC.secs),
    visits: clampSetting(t.visits, TC_LIMITS.visits, DEFAULT_TC.visits),
    inflight: clampSetting(t.inflight, TC_LIMITS.inflight, DEFAULT_TC.inflight),
  };
}

export function fmtClock(ms: number): string {
  const s = Math.max(0, Math.ceil((Number.isFinite(ms) ? ms : 0) / 1000));
  const m = Math.floor(s / 60);
  return `${m}:${String(s % 60).padStart(2, "0")}`;
}

const NUM: CSSProperties = { width: 56, fontSize: 13, fontVariantNumeric: "tabular-nums" };

/** A number box that keeps half-typed text, commits only valid clamped values,
 *  and snaps back to the committed value when it loses focus. */
function NumInput({
  value,
  lim,
  onCommit,
  step,
  style,
  title,
}: {
  value: number;
  lim: Limit;
  onCommit: (v: number) => void;
  step?: number;
  style?: CSSProperties;
  title?: string;
}) {
  const [text, setText] = useState(String(value));
  const [focused, setFocused] = useState(false);
  useEffect(() => {
    if (!focused) setText(String(value));
  }, [value, focused]);
  const n = Number(text);
  const invalid = text.trim() === "" || !Number.isFinite(n) || n < lim.min || n > lim.max;
  return (
    <input
      type="number"
      min={lim.min}
      max={lim.max}
      step={step}
      value={text}
      title={title ?? `${lim.min}–${lim.max}`}
      aria-invalid={invalid || undefined}
      style={{ ...NUM, ...style, ...(invalid ? { borderColor: "var(--danger)", outlineColor: "var(--danger)" } : null) }}
      onFocus={() => setFocused(true)}
      onBlur={() => {
        setFocused(false);
        setText(String(value));
      }}
      onChange={(e) => {
        const t = e.target.value;
        setText(t);
        const v = Number(t);
        if (t.trim() !== "" && Number.isFinite(v)) onCommit(clampSetting(v, lim, value));
      }}
    />
  );
}

function SideSettings({ name, isNet, tc, onChange }: { name: string; isNet: boolean; tc: SideTC; onChange: (t: SideTC) => void }) {
  const set = (p: Partial<SideTC>) => onChange(sanitizeTC({ ...tc, ...p }));
  const clock = !isNet || tc.mode === "clock";
  return (
    <span style={{ display: "inline-flex", gap: 6, alignItems: "center", fontSize: 13, flexWrap: "wrap" }}>
      <strong style={{ fontWeight: 600, minWidth: "7.5rem" }}>{name}</strong>
      {isNet && (
        <select value={tc.mode} onChange={(e) => set({ mode: e.target.value as SideTC["mode"] })} style={{ fontSize: 13 }}>
          <option value="clock">clock</option>
          <option value="visits">visits / turn</option>
        </select>
      )}
      {clock ? (
        <>
          <NumInput value={tc.secs} lim={TC_LIMITS.secs} step={5} onCommit={(secs) => set({ secs })} />
          <span style={{ color: "var(--text-muted)" }}>s / turn</span>
        </>
      ) : (
        <>
          <NumInput value={tc.visits} lim={TC_LIMITS.visits} step={100} style={{ width: 80 }} onCommit={(visits) => set({ visits })} />
          <span style={{ color: "var(--text-muted)" }}>visits</span>
        </>
      )}
      {isNet && (
        <label title="tier-1 visits searched at once (1 = serial)" style={{ display: "inline-flex", gap: 4, alignItems: "center", color: "var(--text-muted)" }}>
          · in flight
          <NumInput value={tc.inflight} lim={TC_LIMITS.inflight} onCommit={(inflight) => set({ inflight })} />
        </label>
      )}
    </span>
  );
}

export interface ClockView {
  /** Time left in the side's current turn, or its full turn when not moving. */
  left: [number, number];
  running: number | null;
  /** Whether the side's current (or next) turn runs its clock. */
  timed: [boolean, boolean];
}

export function TimeControlBar(props: {
  on: boolean;
  setOn: (v: boolean) => void;
  tc: [SideTC, SideTC];
  setTc: (t: [SideTC, SideTC]) => void;
  warmup: number;
  setWarmup: (v: number) => void;
  netSide: [boolean, boolean];
  names: readonly string[];
  view: ClockView;
}) {
  const { on, tc, view, netSide } = props;
  const face = (s: number) => {
    const visits = netSide[s] && tc[s].mode === "visits";
    const run = view.running === s;
    const low = run && view.left[s] < 10000 && view.timed[s] && !visits;
    return (
      <span
        key={s}
        style={{
          display: "inline-flex",
          flexDirection: "column",
          alignItems: "center",
          minWidth: 88,
          padding: "2px 8px",
          borderRadius: "var(--radius-sm)",
          border: `2px solid ${low ? "var(--danger)" : run ? "var(--accent)" : "var(--border)"}`,
          background: low ? "rgba(220,38,38,0.1)" : run ? "var(--accent-soft)" : "var(--surface)",
          color: "var(--text)",
          lineHeight: 1.15,
        }}
        title={view.timed[s] || visits ? undefined : "first turn: untimed"}
      >
        <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>{props.names[s]}</span>
        <span style={{ fontSize: 17, fontWeight: 700, fontVariantNumeric: "tabular-nums", color: low ? "var(--danger)" : undefined }}>
          {visits ? `${tc[s].visits} v` : fmtClock(view.left[s])}
        </span>
        {!view.timed[s] && !visits && <span style={{ fontSize: 9.5, color: "var(--text-muted)" }}>first turn untimed</span>}
      </span>
    );
  };
  return (
    <div
      style={
        on
          ? {
              flexBasis: "100%",
              display: "flex",
              gap: "0.55rem 0.85rem",
              alignItems: "center",
              flexWrap: "wrap",
              paddingTop: "0.4rem",
              borderTop: "1px solid var(--border)",
              fontSize: 12.5,
            }
          : { display: "inline-flex", alignItems: "center", fontSize: 12.5 }
      }
    >
      <label
        title="a fixed time per turn for each side; the first turn of each side is untimed"
        style={{ display: "inline-flex", gap: 5, alignItems: "center", cursor: "pointer", userSelect: "none", whiteSpace: "nowrap" }}
      >
        <input type="checkbox" checked={on} onChange={(e) => props.setOn(e.target.checked)} /> timed match
      </label>
      {on && (
        <>
          {face(0)}
          {face(1)}
          <span style={{ display: "inline-flex", flexDirection: "column", gap: 3 }}>
            <SideSettings name={props.names[0]} isNet={netSide[0]} tc={tc[0]} onChange={(t) => props.setTc([t, tc[1]])} />
            <SideSettings name={props.names[1]} isNet={netSide[1]} tc={tc[1]} onChange={(t) => props.setTc([tc[0], t])} />
          </span>
          {(netSide[0] || netSide[1]) && (
            <label title="the net's first turn: a fixed visit count, untimed" style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
              net warm-up turn
              <NumInput
                value={props.warmup}
                lim={TC_LIMITS.warmup}
                step={100}
                style={{ width: 80 }}
                onCommit={(v) => props.setWarmup(clampSetting(v, TC_LIMITS.warmup, 800))}
              />
              visits
            </label>
          )}
        </>
      )}
    </div>
  );
}
