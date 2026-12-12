/**
 * The engine's search config: the settings analysis and the net seat run
 * with. It starts as self-play's recorded search (`search.json`), and every
 * setting can be changed here and restored.
 *
 * The engine sends the settings as JSON and this panel knows them only by
 * name, so a setting added on the engine side shows up (under "other") without
 * a change here.
 */
import { useEffect, useState } from "react";
import { create } from "@bufbuild/protobuf";
import type { Client } from "@connectrpc/connect";
import { ConnectError } from "@connectrpc/connect";
import {
  type EngineService,
  type SearchConfig,
  GetSearchConfigRequestSchema,
  SetSearchConfigRequestSchema,
} from "../../gen/playground/engine/engine_pb";

type Settings = Record<string, number | boolean | string>;
/** Inputs hold text while being edited, so a half-typed number is not
 *  refused mid-keystroke; it is parsed on apply. */
type Draft = Record<string, string | boolean>;

const GROUPS: { title: string; note?: string; fields: [string, string][] }[] = [
  {
    title: "search",
    fields: [
      ["sims", "Simulations per full search."],
      ["c_puct", "PUCT exploration constant."],
      [
        "forced_visits",
        "Visits guaranteed to each root candidate holding a forced quota. Excluded from PUCT and from the policy target; they buy a value estimate. Quotas total at most half the simulations.",
      ],
      ["forced_extra", "Non-explore root candidates also given a quota, drawn at random."],
      ["k_forced", "KataGo forced-playout constant. 0 = off."],
      ["min_explore_visits", "Visits guaranteed to every explore candidate at the root."],
      [
        "temp_moves",
        "Plies whose turn is picked in proportion to chosen visits rather than the most visited. The seat's move and the analysis 'chosen' row follow it. 0 = always the most visited.",
      ],
      ["kernel_sigma", "KR-PUCT kernel bandwidth. 0 = flat PUCT. Above 0 the influence matrix fills in."],
      [
        "value_backup",
        "How a node's value is aggregated. avg backs up the mean over its subtree; minimax makes a node worth its best child, negated where the side to move flips. Measured at 800 sims on one net: 60-60 over 120 games, i.e. indistinguishable — this is here to experiment with, not a known improvement.",
      ],
    ],
  },
  {
    title: "widening",
    fields: [
      ["pw_chunk", "Candidates generated per widen. 0 = the whole set at once when a node expands."],
      ["pw_alpha", "Interior nodes hold ceil(pw_beta · n^pw_alpha) candidates after n visits."],
      ["pw_beta", "See pw_alpha. ≤ 0 disables widening."],
      [
        "widen_by",
        "What the widening budget is spent on. children: the budget is a target number of candidates, so a widen that returns a duplicate costs nothing and candidates from draws, fills or explore injection count against it. attempts: every widen request spends one whatever it brings, so the rate follows how often the node was asked to grow.",
      ],
      [
        "draw_retries",
        "Sampler draws in a row that may repeat at an interior node before the widen adds a random playout instead. 0 = keep drawing until the node's draws are spent. The root always makes all its draws.",
      ],
    ],
  },
  {
    title: "sampler",
    fields: [
      [
        "candidates",
        "Candidates a node holds (N). If its draws give fewer distinct turns, the rest are random playouts. A new N builds a TensorRT engine on first use (slow once).",
      ],
      [
        "draws",
        "Sampler draws per node (D). The root makes all D whether or not they repeat. Interior nodes draw their share as they widen, ceil(n·D/N) once they have earned n candidates, and fill early after draw_retries repeats in a row.",
      ],
      ["t_steps", "Diffusion rounds per proposal."],
      ["random_fraction", "Share of proposals drawn as random playouts (explore candidates)."],
      ["temperature", "Sampling temperature of the diffusion head."],
      ["use_energy", "Score candidates with the energy head. Off = uniform priors."],
    ],
  },
  {
    title: "spells",
    fields: [
      ["spells_wave", "Active Spell Era wave (0 = off, 1..6 = Wave 1..Full-46)."],
      ["spells_det_k", "PIMC determinization worlds K for spell-era search (1..64)."],
    ],
  },
  {
    title: "self-play only",
    note: "not used by analysis or the seat",
    fields: [["full_search_prob", "Share of self-play turns searched with the full search."]],
  },
];

const INTEGER = new Set([
  "sims",
  "forced_visits",
  "forced_extra",
  "temp_moves",
  "pw_chunk",
  "draw_retries",
  "candidates",
  "draws",
  "t_steps",
  "spells_wave",
  "spells_det_k",
]);

/** Settings that name a mode instead of measuring a quantity. Rendered as a
 *  select: the engine refuses an unknown mode by name, and a free-text box is
 *  how you find that out only on apply. A string setting the engine adds that
 *  is not listed here still round-trips — it just gets a text box. */
const CHOICES: Record<string, string[]> = {
  value_backup: ["avg", "minimax"],
  widen_by: ["children", "attempts"],
};

// Colours for the dark analysis surface (`.panel-dark`): body text, secondary
// text and the "differs from self-play" highlight, all at >= 4.5:1 on it.
const FG = "var(--text-dark)";
const DIM = "var(--text-dark-muted)";
const WARN = "#fcd34d";
const ROOT: React.CSSProperties = { margin: "0.1rem 0 0.6rem", fontSize: "0.8rem", color: FG };

const errorText = (e: unknown) => (e instanceof ConnectError ? e.message : String(e));

function toDraft(s: Settings): Draft {
  return Object.fromEntries(
    Object.entries(s).map(([k, v]) => [k, typeof v === "boolean" ? v : String(v)]),
  );
}

/** The draft as settings, or what is wrong with it. */
function parse(d: Draft, like: Settings): Settings | string {
  const out: Settings = {};
  for (const [k, v] of Object.entries(d)) {
    if (typeof like[k] === "boolean") {
      out[k] = Boolean(v);
      continue;
    }
    // Keyed off what the engine sent, not off CHOICES, so a string setting
    // added engine-side survives a round trip instead of becoming NaN.
    if (typeof like[k] === "string") {
      const s = String(v);
      const choices = CHOICES[k];
      if (choices && !choices.includes(s)) return `${k} must be one of ${choices.join(", ")}`;
      out[k] = s;
      continue;
    }
    const n = Number(v);
    if (String(v).trim() === "" || !Number.isFinite(n)) return `${k} is not a number`;
    if (INTEGER.has(k) && !Number.isInteger(n)) return `${k} must be a whole number`;
    out[k] = n;
  }
  return out;
}

const same = (a: Settings, b: Settings) => Object.keys(a).every((k) => a[k] === b[k]);

export function SearchConfigPanel({ client }: { client: Client<typeof EngineService> }) {
  const [applied, setApplied] = useState<Settings | null>(null);
  const [initial, setInitial] = useState<Settings | null>(null);
  const [draft, setDraft] = useState<Draft>({});
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const take = (res: SearchConfig) => {
    const cur = JSON.parse(res.json) as Settings;
    setApplied(cur);
    setInitial(JSON.parse(res.defaultJson) as Settings);
    setDraft(toDraft(cur));
    setError(null);
  };

  useEffect(() => {
    client
      .getSearchConfig(create(GetSearchConfigRequestSchema, {}))
      .then(take, (e) => setError(errorText(e)));
  }, [client]);

  const send = async (reset: boolean) => {
    if (!applied) return;
    let json = "";
    if (!reset) {
      const s = parse(draft, applied);
      if (typeof s === "string") {
        setError(s);
        return;
      }
      json = JSON.stringify(s);
    }
    setBusy(true);
    try {
      take(await client.setSearchConfig(create(SetSearchConfigRequestSchema, { json, reset })));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  if (!applied || !initial) {
    return error ? (
      <div className="error-banner" role="alert" style={{ fontSize: "0.78rem", marginBottom: "0.5rem", padding: "0.4rem 0.6rem" }}>
        search config: {error}
      </div>
    ) : (
      <div style={{ ...ROOT, color: DIM }}>loading search config…</div>
    );
  }

  const parsed = parse(draft, applied);
  const edited = typeof parsed === "string" || !same(parsed, applied);
  const changed = Object.keys(applied).filter((k) => applied[k] !== initial[k]);
  const known = new Set(GROUPS.flatMap((g) => g.fields.map(([k]) => k)));
  const other = Object.keys(applied).filter((k) => !known.has(k));
  const groups = other.length
    ? [...GROUPS, { title: "other", fields: other.map((k): [string, string] => [k, ""]) }]
    : GROUPS;

  return (
    <div style={ROOT}>
      <div style={{ display: "flex", gap: "0.6rem", alignItems: "center", flexWrap: "wrap" }}>
        <button
          type="button"
          className={`btn btn--sm${open ? " btn--active" : ""}`}
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          {open ? "▾" : "▸"} search config
        </button>
        <span style={{ color: FG, fontVariantNumeric: "tabular-nums" }}>
          {applied.sims} sims · K {applied.candidates} · T {applied.t_steps} · random{" "}
          {applied.random_fraction} · forced {applied.forced_visits} · temp {applied.temp_moves}
        </span>
        <span className={`badge ${changed.length ? "badge--warn" : "badge--ok"}`} style={{ whiteSpace: "normal" }}>
          {changed.length ? `changed from self-play: ${changed.join(", ")}` : "= self-play's"}
        </span>
      </div>
      {open && (
        <div
          style={{
            marginTop: "0.5rem",
            padding: "0.6rem 0.7rem",
            background: "var(--surface-dark-2)",
            border: "1px solid var(--border-dark)",
            borderRadius: "var(--radius-sm)",
          }}
        >
          {groups.map((g) => (
            <div key={g.title} style={{ marginBottom: "0.6rem" }}>
              <div
                style={{
                  color: FG,
                  marginBottom: "0.25rem",
                  fontSize: "0.7rem",
                  fontWeight: 700,
                  letterSpacing: "0.06em",
                  textTransform: "uppercase",
                }}
              >
                {g.title}
                {"note" in g && g.note && (
                  <span style={{ color: DIM, fontWeight: 500, textTransform: "none", letterSpacing: 0 }}> — {g.note}</span>
                )}
              </div>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fill, minmax(12.5rem, 1fr))",
                  gap: "0.3rem 0.9rem",
                }}
              >
                {g.fields
                  .filter(([k]) => k in applied)
                  .map(([k, help]) => {
                    const v = draft[k];
                    const off = applied[k] !== initial[k];
                    return (
                      <label
                        key={k}
                        title={off ? `${help}\nself-play: ${String(initial[k])}` : help}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: "0.35rem",
                          color: off ? WARN : FG,
                          fontFamily: "var(--font-mono)",
                        }}
                      >
                        <span style={{ flex: "1 1 auto", whiteSpace: "nowrap" }}>{k}</span>
                        {off && <span style={{ color: DIM }}>({String(initial[k])})</span>}
                        {typeof v === "boolean" ? (
                          <input
                            type="checkbox"
                            checked={v}
                            onChange={(e) => setDraft({ ...draft, [k]: e.target.checked })}
                          />
                        ) : CHOICES[k] ? (
                          <select
                            value={v ?? ""}
                            onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
                            style={{ font: "inherit", padding: "0.1rem 0.3rem" }}
                          >
                            {CHOICES[k].map((c) => (
                              <option key={c} value={c}>
                                {c}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <input
                            type="text"
                            inputMode="decimal"
                            value={v ?? ""}
                            onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
                            style={{ width: "4.8rem", font: "inherit", padding: "0.1rem 0.35rem", fontVariantNumeric: "tabular-nums" }}
                          />
                        )}
                      </label>
                    );
                  })}
              </div>
            </div>
          ))}
          <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
            <button type="button" className="btn btn--sm btn--primary" disabled={busy || !edited} onClick={() => void send(false)}>
              apply
            </button>
            <button
              type="button"
              className="btn btn--sm"
              disabled={busy || !edited}
              onClick={() => {
                setDraft(toDraft(applied));
                setError(null);
              }}
            >
              discard edits
            </button>
            <button type="button" className="btn btn--sm btn--subtle" disabled={busy || changed.length === 0} onClick={() => void send(true)}>
              reset to self-play
            </button>
            <span style={{ color: DIM }}>
              applies from the next analysis and the net seat's next turn
            </span>
          </div>
        </div>
      )}
      {error && (
        <div className="error-banner" role="alert" style={{ marginTop: "0.4rem", fontSize: "0.78rem", padding: "0.4rem 0.6rem" }}>
          {error}
        </div>
      )}
    </div>
  );
}
