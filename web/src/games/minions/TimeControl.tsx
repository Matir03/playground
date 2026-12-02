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

import { useEffect, useRef, useState, type CSSProperties } from "react";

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
/** Default grace period after 0:00 before a turn expires, in seconds. */
export const DEFAULT_GRACE_SECS = 5;

/** True when `leftMs` is inside the post-0:00 grace window (`-graceSecs*1000 < leftMs <= 0`). */
export function isInGracePeriod(leftMs: number, graceSecs = DEFAULT_GRACE_SECS): boolean {
  if (!Number.isFinite(leftMs) || !Number.isFinite(graceSecs) || graceSecs <= 0) return false;
  return leftMs <= 0 && leftMs > -graceSecs * 1000;
}

/** Milliseconds remaining in the grace period once `leftMs <= 0` (clamped to `[0, graceSecs*1000]`). */
export function graceRemainingMs(leftMs: number, graceSecs = DEFAULT_GRACE_SECS): number {
  const graceMs = Math.max(0, Number.isFinite(graceSecs) ? graceSecs * 1000 : 0);
  if (!Number.isFinite(leftMs) || graceMs === 0) return 0;
  if (leftMs > 0) return graceMs;
  return Math.max(0, graceMs + leftMs);
}

// ── subtle Web Audio API chimes (zero external audio assets) ────────────────

const MUTE_STORAGE_KEY = "playground.minions.clockMuted";

function readPersistedMute(): boolean {
  try {
    return typeof window !== "undefined" && window.localStorage.getItem(MUTE_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

function writePersistedMute(muted: boolean): void {
  try {
    if (typeof window !== "undefined") {
      window.localStorage.setItem(MUTE_STORAGE_KEY, muted ? "1" : "0");
    }
  } catch {
    // Ignore storage quota / privacy mode errors.
  }
}

let sharedAudioCtx: AudioContext | null = null;

function getAudioContext(): AudioContext | null {
  try {
    if (typeof window === "undefined") return null;
    if (sharedAudioCtx) return sharedAudioCtx;
    const Ctor =
      window.AudioContext ??
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return null;
    sharedAudioCtx = new Ctor();
    return sharedAudioCtx;
  } catch {
    return null;
  }
}

function unlockAudio(): void {
  try {
    const ctx = getAudioContext();
    if (ctx && ctx.state === "suspended") {
      void ctx.resume().catch(() => {});
    }
  } catch {
    // Ignore autoplay errors.
  }
}

type ChimeKind = "turnStart" | "warn15" | "tick" | "tickFinal" | "zero";

function scheduleTone(
  ctx: AudioContext,
  freq: number,
  offsetSec: number,
  durationSec: number,
  peakGain: number,
  type: OscillatorType,
): void {
  const now = ctx.currentTime + offsetSec;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, now);
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.linearRampToValueAtTime(peakGain, now + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + durationSec + 0.015);
}

function playChime(kind: ChimeKind): void {
  try {
    const ctx = getAudioContext();
    if (!ctx) return;
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {});
      return;
    }
    if (ctx.state !== "running") return;
    switch (kind) {
      case "turnStart":
        scheduleTone(ctx, 523.25, 0, 0.085, 0.045, "sine"); // C5
        scheduleTone(ctx, 659.25, 0.065, 0.13, 0.05, "sine"); // E5
        break;
      case "warn15":
        scheduleTone(ctx, 587.33, 0, 0.11, 0.05, "triangle"); // D5
        scheduleTone(ctx, 880, 0.085, 0.095, 0.035, "sine"); // A5
        break;
      case "tick":
        scheduleTone(ctx, 880, 0, 0.055, 0.042, "sine"); // A5
        break;
      case "tickFinal":
        scheduleTone(ctx, 987.77, 0, 0.07, 0.052, "sine"); // B5
        break;
      case "zero":
        scheduleTone(ctx, 440, 0, 0.14, 0.065, "triangle"); // A4
        scheduleTone(ctx, 329.63, 0.11, 0.22, 0.06, "triangle"); // E4
        break;
    }
  } catch {
    // Ignore audio errors cleanly.
  }
}

const ICON_SVG: CSSProperties = { display: "block", width: 12, height: 12, flex: "0 0 auto" };

const IconClockPause = () => (
  <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden style={ICON_SVG}>
    <rect x="2.2" y="2" width="2.6" height="8" rx="0.6" />
    <rect x="7.2" y="2" width="2.6" height="8" rx="0.6" />
  </svg>
);

const IconClockPlay = () => (
  <svg viewBox="0 0 12 12" fill="currentColor" aria-hidden style={ICON_SVG}>
    <polygon points="3,1.8 10.2,6 3,10.2" />
  </svg>
);

const IconSoundOn = () => (
  <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden style={ICON_SVG}>
    <path d="M2.5 6.2H5.2L8.8 3.2V12.8L5.2 9.8H2.5Z" fill="currentColor" stroke="none" />
    <path d="M11 5.6C11.9 6.5 11.9 9.5 11 10.4" />
    <path d="M13 3.9C14.8 5.7 14.8 10.3 13 12.1" />
  </svg>
);

const IconSoundOff = () => (
  <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden style={ICON_SVG}>
    <path d="M2.5 6.2H5.2L8.8 3.2V12.8L5.2 9.8H2.5Z" fill="currentColor" stroke="none" />
    <path d="M11 5.5L14.5 10.5M14.5 5.5L11 10.5" />
  </svg>
);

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

export interface TimeControlBarProps {
  on: boolean;
  setOn: (v: boolean) => void;
  tc: [SideTC, SideTC];
  setTc: (t: [SideTC, SideTC]) => void;
  warmup: number;
  setWarmup: (v: number) => void;
  netSide: [boolean, boolean];
  names: readonly string[];
  view: ClockView;
  /** Whether the turn clock itself is paused (independently of engine pause). */
  clockPaused?: boolean;
  /** Toggles standalone clock pause/resume (renders Pause/Resume button when provided). */
  onToggleClockPause?: () => void;
  /** Adds `secs` seconds to `side`'s active/current turn clock (renders `+30s` buttons when provided). */
  onAddTime?: (side: 0 | 1, secs: number) => void;
  /** Grace period in seconds after `0:00` before expiring the turn (default 5). */
  graceSecs?: number;
  /** Optional callback triggered once after the grace period elapses past `0:00`. */
  onExpire?: () => void;
}

const GRACE_PULSE_CSS = `@keyframes minions-tc-grace-pulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(251, 191, 36, 0.55); border-color: #f59e0b; }
  50% { box-shadow: 0 0 0 5px rgba(251, 191, 36, 0); border-color: #fde68a; }
}`;

export function TimeControlBar(props: TimeControlBarProps) {
  const {
    on,
    tc,
    view,
    netSide,
    clockPaused = false,
    onToggleClockPause,
    onAddTime,
    graceSecs: graceSecsProp = DEFAULT_GRACE_SECS,
    onExpire,
  } = props;

  const graceSecs = Number.isFinite(graceSecsProp) ? Math.max(0, graceSecsProp) : DEFAULT_GRACE_SECS;
  const graceMs = graceSecs * 1000;

  const [muted, setMuted] = useState<boolean>(readPersistedMute);
  const toggleMuted = () => {
    setMuted((prev) => {
      const next = !prev;
      writePersistedMute(next);
      if (!next) unlockAudio();
      return next;
    });
  };

  const trackRef = useRef<{
    wasOn: boolean;
    wasPaused: boolean;
    lastRunning: number | null;
    lastSec: number | null;
    zeroPlayed: boolean;
    expiredFired: boolean;
  }>({
    wasOn: false,
    wasPaused: false,
    lastRunning: null,
    lastSec: null,
    zeroPlayed: false,
    expiredFired: false,
  });

  const onExpireRef = useRef(onExpire);
  onExpireRef.current = onExpire;

  useEffect(() => {
    const t = trackRef.current;
    if (!on) {
      t.wasOn = false;
      t.wasPaused = false;
      t.lastRunning = null;
      t.lastSec = null;
      t.zeroPlayed = false;
      t.expiredFired = false;
      return;
    }
    if (clockPaused) {
      t.wasPaused = true;
      return;
    }
    const s = view.running;
    if (s === null) {
      t.wasOn = true;
      t.wasPaused = false;
      t.lastRunning = null;
      t.lastSec = null;
      t.zeroPlayed = false;
      t.expiredFired = false;
      return;
    }
    const isVisits = netSide[s] && tc[s].mode === "visits";
    const isTimed = view.timed[s] && !isVisits;
    const leftMs = view.left[s];
    const sec = Math.ceil(leftMs / 1000);

    if (t.lastRunning !== s) {
      if (t.wasOn && !t.wasPaused && !muted) {
        playChime("turnStart");
      }
      t.lastRunning = s;
      t.lastSec = sec;
      t.zeroPlayed = leftMs <= 0;
      t.expiredFired = false;
      t.wasOn = true;
      t.wasPaused = false;
      return;
    }

    if (t.wasPaused) {
      t.wasPaused = false;
      t.lastSec = sec;
      return;
    }

    if (isTimed) {
      if (t.lastSec !== null && sec > t.lastSec + 2) {
        // Time was extended (e.g. +30s) or reset: re-arm chimes & expiry.
        t.zeroPlayed = leftMs <= 0;
        t.expiredFired = false;
      } else if (t.lastSec !== null && sec < t.lastSec) {
        if (leftMs <= 0 && !t.zeroPlayed) {
          t.zeroPlayed = true;
          if (!muted) playChime("zero");
        } else if (!muted) {
          if (sec === 1) {
            playChime("tickFinal");
          } else if (sec >= 2 && sec <= 5) {
            playChime("tick");
          } else if (t.lastSec > 15 && sec <= 15) {
            playChime("warn15");
          }
        }
      }
      if (onExpireRef.current && !t.expiredFired && leftMs <= -graceMs) {
        t.expiredFired = true;
        onExpireRef.current();
      }
      t.lastSec = sec;
    }
    t.wasOn = true;
  }, [
    on,
    clockPaused,
    muted,
    view.running,
    view.left[0],
    view.left[1],
    view.timed[0],
    view.timed[1],
    netSide[0],
    netSide[1],
    tc[0].mode,
    tc[1].mode,
    graceMs,
  ]);

  const face = (s: 0 | 1) => {
    const visits = netSide[s] && tc[s].mode === "visits";
    const isActive = view.running === s;
    const run = isActive && !clockPaused;
    const isPausedActive = isActive && clockPaused;
    const inGrace = isActive && view.timed[s] && !visits && isInGracePeriod(view.left[s], graceSecs);
    const expired = isActive && view.timed[s] && !visits && view.left[s] <= -graceMs;
    const low = run && !inGrace && !expired && view.left[s] > 0 && view.left[s] < 10000 && view.timed[s] && !visits;
    const graceLeftSec = inGrace ? Math.max(1, Math.ceil(graceRemainingMs(view.left[s], graceSecs) / 1000)) : 0;

    const borderColor = inGrace
      ? "#f59e0b"
      : expired || low
        ? "var(--danger)"
        : isPausedActive
          ? "var(--warn)"
          : run
            ? "var(--accent)"
            : "var(--border)";
    const background = inGrace
      ? "rgba(245, 158, 11, 0.16)"
      : expired || low
        ? "rgba(220,38,38,0.1)"
        : isPausedActive
          ? "rgba(251, 191, 36, 0.08)"
          : run
            ? "var(--accent-soft)"
            : "var(--surface)";
    const timeColor = inGrace ? "var(--warn)" : expired || low ? "var(--danger)" : undefined;

    return (
      <span
        key={s}
        style={{
          display: "inline-flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 2,
          minWidth: 92,
          padding: "3px 8px",
          borderRadius: "var(--radius-sm)",
          border: `2px solid ${borderColor}`,
          background,
          color: "var(--text)",
          lineHeight: 1.15,
          animation: inGrace && run ? "minions-tc-grace-pulse 1s ease-in-out infinite" : undefined,
        }}
        title={
          inGrace
            ? `Grace period: ${graceLeftSec}s left before turn expires`
            : view.timed[s] || visits
              ? undefined
              : "first turn: untimed"
        }
      >
        <span style={{ fontSize: 10.5, color: "var(--text-muted)" }}>{props.names[s]}</span>
        <span style={{ fontSize: 17, fontWeight: 700, fontVariantNumeric: "tabular-nums", color: timeColor }}>
          {visits ? `${tc[s].visits} v` : fmtClock(view.left[s])}
        </span>
        {inGrace && (
          <span
            style={{
              fontSize: 9.5,
              fontWeight: 800,
              letterSpacing: "0.05em",
              padding: "0 5px",
              borderRadius: 999,
              background: "rgba(245, 158, 11, 0.25)",
              color: "#fbbf24",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            GRACE {graceLeftSec}s
          </span>
        )}
        {!inGrace && isPausedActive && (
          <span style={{ fontSize: 9.5, fontWeight: 700, letterSpacing: "0.04em", color: "var(--warn)" }}>
            PAUSED
          </span>
        )}
        {!inGrace && !isPausedActive && !view.timed[s] && !visits && (
          <span style={{ fontSize: 9.5, color: "var(--text-muted)" }}>first turn untimed</span>
        )}
        {onAddTime && !visits && (
          <button
            type="button"
            className="btn btn--sm btn--subtle"
            style={{ padding: "0 0.35rem", fontSize: "0.68rem", lineHeight: 1.35, marginTop: 1 }}
            title={`Add 30 seconds to ${props.names[s]}'s clock`}
            onClick={() => {
              unlockAudio();
              onAddTime(s, 30);
            }}
          >
            +30s
          </button>
        )}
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
      {on && <style>{GRACE_PULSE_CSS}</style>}
      <label
        title="a fixed time per turn for each side; the first turn of each side is untimed"
        style={{ display: "inline-flex", gap: 5, alignItems: "center", cursor: "pointer", userSelect: "none", whiteSpace: "nowrap" }}
      >
        <input
          type="checkbox"
          checked={on}
          onChange={(e) => {
            if (e.target.checked) unlockAudio();
            props.setOn(e.target.checked);
          }}
        />{" "}
        timed match
      </label>
      {on && (
        <>
          {face(0)}
          {face(1)}
          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem", flexWrap: "wrap" }}>
            {onToggleClockPause && (
              <button
                type="button"
                className={`btn btn--sm${clockPaused ? " btn--active" : ""}`}
                aria-pressed={clockPaused}
                title={clockPaused ? "Resume the turn clock" : "Pause the turn clock"}
                style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
                onClick={() => {
                  unlockAudio();
                  onToggleClockPause();
                }}
              >
                {clockPaused ? <IconClockPlay /> : <IconClockPause />}
                <span>{clockPaused ? "Resume" : "Pause"}</span>
              </button>
            )}
            <button
              type="button"
              className="btn btn--sm btn--subtle"
              aria-pressed={!muted}
              aria-label={muted ? "Unmute clock chimes" : "Mute clock chimes"}
              title={
                muted
                  ? "Clock chimes muted — click to enable turn & countdown chimes"
                  : "Clock chimes enabled (turn start, 15s, 5..1s, 0:00) — click to mute"
              }
              style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
              onClick={toggleMuted}
            >
              {muted ? <IconSoundOff /> : <IconSoundOn />}
              <span>{muted ? "Muted" : "Chimes"}</span>
            </button>
          </span>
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
