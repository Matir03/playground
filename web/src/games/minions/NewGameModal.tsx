/** Customizable New Game setup modal for Minions (Generaling + Classic + Spells).
 *
 *  Moves all match configuration out of the slim top bar into a dedicated,
 *  structured dialog with randomized Generaling defaults.
 */

import { useEffect, useMemo, useState } from "react";
import {
  type GoldMode,
  type GoldModeContext,
  STANDARD_MAPS_10,
  clampBid,
  formatBidLabel,
  goldModeDisabledReason,
  isGoldModeEligible,
} from "./boardModel";
import {
  type ClassicRosterChoice,
  type ColorAssignmentMode,
  type NewGameConfig,
  defaultNewGameConfig,
} from "./generaling";
import { SIDE_FILL } from "./units";

export type NewGameSeat = "human" | "solver" | "net";

export interface NewGameModalProps {
  open: boolean;
  onClose: () => void;
  config: NewGameConfig;
  yellowSeat: NewGameSeat;
  blueSeat: NewGameSeat;
  latticeAvail: boolean;
  canGeneraling: boolean;
  bidAvail: boolean;
  bidMin: number;
  bidMax: number;
  busy?: boolean;
  onStartGame: (cfg: NewGameConfig, seats: [NewGameSeat, NewGameSeat]) => void;
  onQuickGame: (seats: [NewGameSeat, NewGameSeat]) => void;
}

const SEAT_OPTIONS: readonly { value: NewGameSeat; label: string }[] = [
  { value: "human", label: "Human" },
  { value: "net", label: "Net (Lattice AI)" },
  { value: "solver", label: "Greedy" },
];

const TURN_CAP_CHOICES: readonly { value: number; label: string }[] = [
  { value: 120, label: "120 turns (Generaling)" },
  { value: 0, label: "No cap (∞)" },
  { value: 30, label: "30 turns" },
  { value: 40, label: "40 turns" },
  { value: 50, label: "50 turns" },
  { value: 60, label: "60 turns" },
];

const SPELL_WAVE_CHOICES: readonly { value: number; label: string }[] = [
  { value: 6, label: "Wave 6 (Full-46)" },
  { value: 5, label: "Wave 5 (41)" },
  { value: 4, label: "Wave 4 (35)" },
  { value: 3, label: "Wave 3 (26)" },
  { value: 2, label: "Wave 2 (19)" },
  { value: 1, label: "Wave 1 (12)" },
  { value: 0, label: "No Spells (Off)" },
];

export function NewGameModal({
  open,
  onClose,
  config,
  yellowSeat,
  blueSeat,
  latticeAvail,
  canGeneraling,
  bidAvail,
  bidMin,
  bidMax,
  busy = false,
  onStartGame,
  onQuickGame,
}: NewGameModalProps) {
  const [draft, setDraft] = useState<NewGameConfig>(config);
  const [draftYellow, setDraftYellow] = useState<NewGameSeat>(yellowSeat);
  const [draftBlue, setDraftBlue] = useState<NewGameSeat>(blueSeat);

  useEffect(() => {
    if (!open) return;
    setDraft(config);
    setDraftYellow(yellowSeat);
    setDraftBlue(blueSeat);
  }, [open, config, yellowSeat, blueSeat]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [open, onClose]);

  const goldCtx = useMemo<GoldModeContext>(() => {
    const humanCount = (draftYellow === "human" ? 1 : 0) + (draftBlue === "human" ? 1 : 0);
    const netCount = (draftYellow === "net" ? 1 : 0) + (draftBlue === "net" ? 1 : 0);
    return { bidAvail, humanCount, netCount };
  }, [bidAvail, draftYellow, draftBlue]);

  const evenReason = goldModeDisabledReason("even", goldCtx);
  const auctionReason = goldModeDisabledReason("auction", goldCtx);
  const generalingAllowed = latticeAvail;
  const effectiveGeneraling = generalingAllowed && draft.generaling;
  const effectiveGoldMode: GoldMode = isGoldModeEligible(draft.goldMode, goldCtx) ? draft.goldMode : "fixed";

  if (!open) return null;

  const update = <K extends keyof NewGameConfig>(key: K, value: NewGameConfig[K]) => {
    setDraft((prev) => ({ ...prev, [key]: value }));
  };

  const toggleGeneraling = (on: boolean) => {
    setDraft((prev) => ({
      ...prev,
      generaling: on,
      spellsWave: on && prev.spellsWave === 0 ? 6 : prev.spellsWave,
      turnCap: on ? (prev.turnCap === 0 ? 120 : prev.turnCap) : prev.turnCap === 120 ? 0 : prev.turnCap,
      advNecroSel: on ? true : prev.advNecroSel,
    }));
  };

  const handleResetDefaults = () => {
    setDraft(
      defaultNewGameConfig({
        canGeneraling: latticeAvail && canGeneraling,
        bidAvail,
      }),
    );
  };

  const handleSubmit = () => {
    const finalCfg: NewGameConfig = {
      ...draft,
      generaling: effectiveGeneraling,
      goldMode: effectiveGoldMode,
      fixedBid: Math.round(clampBid(draft.fixedBid, bidMin, bidMax)),
    };
    onStartGame(finalCfg, [draftYellow, draftBlue]);
    onClose();
  };

  const handleQuick = () => {
    onQuickGame([draftYellow, draftBlue]);
    onClose();
  };

  return (
    <div
      className="modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="modal-card new-game-modal"
        role="dialog"
        aria-modal="true"
        aria-label="New Game Setup"
      >
        <div className="new-game-header">
          <div>
            <strong className="new-game-title">New Game Setup</strong>
            <div className="new-game-subtitle">
              Configure Generaling, players, map, spells, match rules, and opening gold.
            </div>
          </div>
          <button
            type="button"
            className="btn btn--sm btn--subtle"
            onClick={onClose}
            aria-label="Close new game setup"
          >
            ✕
          </button>
        </div>

        <div className="new-game-body">
          {/* 1. Mode & Techline */}
          <section className="new-game-section">
            <div className="new-game-section-title">1. Mode &amp; Techline</div>
            <div className="new-game-row">
              <label
                className={`new-game-check${!generalingAllowed ? " new-game-disabled" : ""}`}
                title={
                  generalingAllowed
                    ? "Enable Stage-1 Generaling with full 22-slot randomized techline (march, tech credits, Copycat/Metamagic/Thaumaturgy)"
                    : "Start the lattice engine server (/latapi) to enable Generaling mode"
                }
              >
                <input
                  type="checkbox"
                  checked={effectiveGeneraling}
                  disabled={!generalingAllowed}
                  onChange={(e) => toggleGeneraling(e.target.checked)}
                />
                <span>
                  <strong>Generaling Mode</strong> (22-slot techline)
                </span>
              </label>
              {effectiveGeneraling ? (
                <span className="badge badge--accent" title="19 units (Skeleton & Serpent pinned) + Copycat, Metamagic, Thaumaturgy">
                  ⚙ Full 22-slot Randomized Techline
                </span>
              ) : (
                <label className="new-game-inline-field">
                  <span>Roster</span>
                  <select
                    aria-label="Classic roster"
                    value={draft.classicRoster}
                    onChange={(e) => update("classicRoster", e.target.value as ClassicRosterChoice)}
                  >
                    <option value="classic">Classic (5 units)</option>
                    <option value="ordinary">Ordinary</option>
                    <option value="random">Random Roster</option>
                  </select>
                </label>
              )}
            </div>
            {effectiveGeneraling && !canGeneraling && (
              <div className="new-game-hint">
                Note: no trained <code>gen_core</code> net detected on server — AI will use heuristic/greedy techline fallback.
              </div>
            )}
          </section>

          {/* 2. Players & Colors */}
          <section className="new-game-section">
            <div className="new-game-section-title">2. Players &amp; Colors</div>
            <div className="new-game-grid-2">
              <label className="new-game-field">
                <span className="new-game-field-label">
                  <span className="seat-dot" style={{ background: SIDE_FILL[0] }} aria-hidden />
                  Yellow (First)
                </span>
                <select
                  aria-label="Yellow player"
                  value={draftYellow}
                  onChange={(e) => setDraftYellow(e.target.value as NewGameSeat)}
                >
                  {SEAT_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="new-game-field">
                <span className="new-game-field-label">
                  <span className="seat-dot" style={{ background: SIDE_FILL[1] }} aria-hidden />
                  Blue (Second)
                </span>
                <select
                  aria-label="Blue player"
                  value={draftBlue}
                  onChange={(e) => setDraftBlue(e.target.value as NewGameSeat)}
                >
                  {SEAT_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="new-game-radio-row" role="radiogroup" aria-label="Color assignment">
              {(
                [
                  { value: "random", label: "Randomize colors (50/50)" },
                  { value: "keep", label: "Keep colors" },
                  { value: "swap", label: "Swap colors" },
                ] as const
              ).map((opt) => (
                <label key={opt.value} className="new-game-radio-pill">
                  <input
                    type="radio"
                    name="new-game-color-mode"
                    value={opt.value}
                    checked={draft.colorMode === opt.value}
                    onChange={() => update("colorMode", opt.value as ColorAssignmentMode)}
                  />
                  <span>{opt.label}</span>
                </label>
              ))}
            </div>
          </section>

          {/* 3. Map & Terrain */}
          <section className="new-game-section">
            <div className="new-game-section-title">3. Map &amp; Terrain</div>
            <div className="new-game-row">
              <label className="new-game-field" style={{ flex: 1 }}>
                <span className="new-game-field-label">Map preset</span>
                <select
                  aria-label="Map preset"
                  value={draft.mapChoice}
                  onChange={(e) => update("mapChoice", e.target.value)}
                >
                  <option value="random_water">Random (Water)</option>
                  <option value="random_no_water">Random (No Water)</option>
                  <option value="default">Default (All land)</option>
                  <optgroup label="Standard 10×10 Maps">
                    {STANDARD_MAPS_10.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name}
                      </option>
                    ))}
                  </optgroup>
                </select>
              </label>
            </div>
          </section>

          {/* 4. Spells & Match Rules */}
          <section className="new-game-section">
            <div className="new-game-section-title">4. Spells &amp; Match Rules</div>
            <div className="new-game-grid-2">
              <label className="new-game-field">
                <span className="new-game-field-label">Spells Wave</span>
                <select
                  aria-label="Spells wave"
                  value={draft.spellsWave}
                  disabled={!latticeAvail}
                  onChange={(e) => update("spellsWave", Number(e.target.value))}
                >
                  {SPELL_WAVE_CHOICES.map((w) => (
                    <option key={w.value} value={w.value}>
                      {w.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="new-game-field">
                <span className="new-game-field-label">Determinization (detK)</span>
                <select
                  aria-label="Spells detK"
                  value={draft.spellsDetK}
                  disabled={!latticeAvail || draft.spellsWave === 0}
                  onChange={(e) => update("spellsDetK", Number(e.target.value))}
                >
                  {[1, 2, 4, 8, 16, 32, 64].map((k) => (
                    <option key={k} value={k}>
                      K = {k}
                    </option>
                  ))}
                </select>
              </label>
              <label className="new-game-field">
                <span className="new-game-field-label">Points to Win</span>
                <select
                  aria-label="Points to win"
                  value={draft.pointsToWin}
                  onChange={(e) => update("pointsToWin", Number(e.target.value))}
                >
                  <option value={1}>1 pt (Single board)</option>
                  <option value={2}>2 pts (First to 2)</option>
                  <option value={3}>3 pts (First to 3)</option>
                </select>
              </label>
              <label className="new-game-field">
                <span className="new-game-field-label">Turn Cap</span>
                <select
                  aria-label="Turn cap"
                  value={draft.turnCap}
                  onChange={(e) => update("turnCap", Number(e.target.value))}
                >
                  {TURN_CAP_CHOICES.map((c) => (
                    <option key={c.value} value={c.value}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <label className="new-game-check" style={{ marginTop: "0.4rem" }}>
              <input
                type="checkbox"
                checked={draft.advNecroSel}
                disabled={!latticeAvail}
                onChange={(e) => update("advNecroSel", e.target.checked)}
              />
              <span>Advanced Necromancer Selection (pick Necro on board resets / opening)</span>
            </label>
          </section>

          {/* 5. Opening Gold & Seed */}
          <section className="new-game-section">
            <div className="new-game-section-title">5. Opening Gold &amp; Seed</div>
            <div className="new-game-radio-row" role="radiogroup" aria-label="Opening gold mode">
              <label
                className={`new-game-radio-pill${evenReason ? " new-game-disabled" : ""}`}
                title={evenReason ?? "Engine computes the fairest starting gold handicap"}
              >
                <input
                  type="radio"
                  name="new-game-gold-mode"
                  value="even"
                  checked={effectiveGoldMode === "even"}
                  disabled={evenReason !== null}
                  onChange={() => update("goldMode", "even")}
                />
                <span>Even (auto)</span>
              </label>
              <label className="new-game-radio-pill" title="Choose explicit starting gold handicap">
                <input
                  type="radio"
                  name="new-game-gold-mode"
                  value="fixed"
                  checked={effectiveGoldMode === "fixed"}
                  onChange={() => update("goldMode", "fixed")}
                />
                <span>Fixed</span>
              </label>
              <label
                className={`new-game-radio-pill${auctionReason ? " new-game-disabled" : ""}`}
                title={auctionReason ?? "Inspect map & techline, then submit a sealed bid for Yellow"}
              >
                <input
                  type="radio"
                  name="new-game-gold-mode"
                  value="auction"
                  checked={effectiveGoldMode === "auction"}
                  disabled={auctionReason !== null}
                  onChange={() => update("goldMode", "auction")}
                />
                <span>Sealed-Bid Auction</span>
              </label>
            </div>

            {effectiveGoldMode === "fixed" && (
              <div className="new-game-bid-row">
                <span className="new-game-field-label">Starting gold</span>
                <input
                  type="range"
                  min={bidMin}
                  max={bidMax}
                  step={1}
                  value={clampBid(draft.fixedBid, bidMin, bidMax)}
                  onChange={(e) => update("fixedBid", Number(e.target.value))}
                  aria-label="Fixed opening gold slider"
                />
                <input
                  type="number"
                  min={bidMin}
                  max={bidMax}
                  step={1}
                  value={clampBid(draft.fixedBid, bidMin, bidMax)}
                  onChange={(e) => {
                    const n = Number(e.target.value);
                    if (Number.isFinite(n)) update("fixedBid", Math.round(clampBid(n, bidMin, bidMax)));
                  }}
                  aria-label="Fixed opening gold value"
                  className="new-game-bid-num"
                />
                <span className="badge badge--muted">
                  {formatBidLabel(Math.round(clampBid(draft.fixedBid, bidMin, bidMax)))}
                </span>
              </div>
            )}

            <label className="new-game-field" style={{ marginTop: "0.45rem" }}>
              <span className="new-game-field-label">Optional Seed (blank = random)</span>
              <input
                type="text"
                inputMode="numeric"
                placeholder="e.g. 42"
                value={draft.seed}
                onChange={(e) => update("seed", e.target.value.replace(/[^\d]/g, ""))}
                aria-label="Optional RNG seed"
              />
            </label>
          </section>
        </div>

        <div className="new-game-footer">
          <button
            type="button"
            className="btn btn--sm btn--subtle"
            onClick={handleResetDefaults}
            disabled={busy}
            title="Restore randomized Generaling defaults"
          >
            Reset defaults
          </button>
          <div className="new-game-footer-actions">
            <button type="button" className="btn btn--sm" onClick={onClose}>
              Cancel
            </button>
            <button
              type="button"
              className="btn btn--sm"
              onClick={handleQuick}
              disabled={busy}
              title="1-click fully randomized Generaling match with 50/50 color swap"
            >
              ⚡ Quick Random Game
            </button>
            <button
              type="button"
              className="btn btn--sm btn--primary"
              onClick={handleSubmit}
              disabled={busy}
            >
              Start New Game
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
