/** Full-width horizontal Generaling & 22-slot Techline strip rendered above
 *  `.minions-workspace` during Generaling matches.
 *
 *  - Dynamically renders every slot in `matchJson.techline.slots` (22 slots; never hardcoded!).
 *  - Auto-expands action controls during `Generaling` and `PickNecro`; compacts to a clean
 *    1-row summary bar during `BoardPlay` (toggleable manually anytime).
 *  - Hovering any unit slot populates `LiveUnitInspector` (`onHoverUnit`).
 *  - Clicking any legal `can_tech` slot executes `tech:<idx>`.
 */

import { memo, useEffect, useMemo, useState } from "react";
import { type DecodedBoard, encodeCell, unitDefFor } from "./boardModel";
import {
  type GeneralingLegalMove,
  type MatchJson,
  type TechSlotJson,
  countTechedSlots,
  isGeneralingActive,
  needsNecroPick,
  slotStatusForSide,
  specialTechMeta,
} from "./generaling";
import { Piece } from "./TurnBoard";
import { SIDE_FILL, SIDE_NAME } from "./units";

export interface TechlinePanelProps {
  matchJson: MatchJson;
  board: DecodedBoard;
  canAct: boolean;
  busy: boolean;
  /** Required doom rebate for current mid-turn BoardPlay state (from `/gen_board_apply`). */
  doomRebateRequired?: number;
  /** Toast shown when `buy_extra_credit` reveals spell card(s) into the offer row. */
  lastRevealToast?: { cards: string[]; seq: number } | null;
  onDismissRevealToast?: () => void;
  onGenMove: (moveKey: string) => void;
  onHoverUnit?: (unitId: number | null, side?: number) => void;
}

const PHASE_BADGE: Record<string, { label: string; cls: string }> = {
  pick_necro: { label: "Pick Necro", cls: "techline-phase--warn" },
  generaling: { label: "Generaling", cls: "techline-phase--gen" },
  spell_reveal: { label: "Spell Reveal", cls: "techline-phase--gen" },
  board_play: { label: "Board Play", cls: "techline-phase--board" },
  between_color: { label: "Transition", cls: "techline-phase--muted" },
  terminal: { label: "Match Over", cls: "techline-phase--muted" },
};

function slotMarkerGlyph(status: ReturnType<typeof slotStatusForSide>): { glyph: string; title: string } {
  switch (status) {
    case "teched":
      return { glyph: "✓", title: "Teched (owned)" };
    case "avail":
      return { glyph: "●", title: "Available to tech this turn" };
    case "pending":
      return { glyph: "◷", title: "Unlocks next turn" };
    case "march_next":
      return { glyph: "▸", title: "Next march frontier slot" };
    default:
      return { glyph: "·", title: "Locked" };
  }
}

export const TechlinePanel = memo(function TechlinePanel({
  matchJson,
  board,
  canAct,
  busy,
  doomRebateRequired = 0,
  lastRevealToast = null,
  onDismissRevealToast,
  onGenMove,
  onHoverUnit,
}: TechlinePanelProps) {
  const activeSide: 0 | 1 = matchJson.side === 1 ? 1 : 0;
  const pickNecro = needsNecroPick(matchJson);
  const inGeneraling = isGeneralingActive(matchJson);
  const phaseKey = matchJson.terminal ? "terminal" : pickNecro ? "pick_necro" : matchJson.phase;
  const phaseInfo = PHASE_BADGE[phaseKey] ?? PHASE_BADGE.board_play;

  // Auto-expand during Generaling / PickNecro; compact 1-row bar during BoardPlay (user can override).
  const [manualExpand, setManualExpand] = useState<boolean | null>(null);
  useEffect(() => {
    setManualExpand(null);
  }, [phaseKey, matchJson.turn, matchJson.side]);
  const expanded = manualExpand ?? inGeneraling;

  const tl = matchJson.techline;
  const yellowTeched = useMemo(() => countTechedSlots(tl, 0), [tl]);
  const blueTeched = useMemo(() => countTechedSlots(tl, 1), [tl]);

  const nonSlotLegalMoves = useMemo<GeneralingLegalMove[]>(
    () => tl.legal_moves.filter((m) => m.kind !== "tech"),
    [tl.legal_moves],
  );
  const techableCount = useMemo(
    () => tl.slots.reduce((acc, s) => acc + (s.can_tech ? 1 : 0), 0),
    [tl.slots],
  );

  const canInteractGen = canAct && !busy && !matchJson.terminal && matchJson.phase === "generaling" && !pickNecro;
  const canInteractPickNecro = canAct && !busy && !matchJson.terminal && pickNecro;

  const activeSpecials: string[] = [];
  if (tl.thaumaturgy_active[0]) activeSpecials.push("Y Thaumaturgy (-$2)");
  if (tl.thaumaturgy_active[1]) activeSpecials.push("B Thaumaturgy (-$2)");
  if ((tl.special_used_this_turn & 1) !== 0) activeSpecials.push("Metamagic active");

  const effectiveDoomReq = Math.max(
    doomRebateRequired,
    Math.max(0, (matchJson.r_doom_board[0] ?? 0) - matchJson.m_eff_rem),
  );

  const renderSlot = (slot: TechSlotJson) => {
    const yStatus = slotStatusForSide(slot, 0);
    const bStatus = slotStatusForSide(slot, 1);
    const yMark = slotMarkerGlyph(yStatus);
    const bMark = slotMarkerGlyph(bStatus);
    const clickable = canInteractGen && slot.can_tech;
    const isUnit = slot.kind === "unit" && slot.unit_id != null;
    const def = isUnit ? unitDefFor(board, activeSide, slot.unit_id!) : null;
    const specMeta = slot.kind === "special" ? specialTechMeta(slot.special) : null;
    const activeStatus = slotStatusForSide(slot, activeSide);

    const tooltipLines = [
      `#${slot.idx} ${slot.name} (${slot.pile} pile)${slot.cost > 0 ? ` · $${slot.cost}` : ""}`,
      `Yellow: ${yMark.title}${slot.credits[0] > 0 ? ` (${slot.credits[0]} cr)` : ""}`,
      `Blue: ${bMark.title}${slot.credits[1] > 0 ? ` (${slot.credits[1]} cr)` : ""}`,
      specMeta ? specMeta.desc : null,
      clickable ? `Click to Tech #${slot.idx} ${slot.name}` : null,
    ].filter(Boolean);

    return (
      <button
        key={slot.idx}
        type="button"
        className={[
          "techline-slot",
          `techline-slot--${slot.pile}`,
          `techline-slot--${activeStatus}`,
          slot.kind === "special" ? "techline-slot--special" : "",
          clickable ? "techline-slot--clickable" : "",
          slot.is_march_next[0] ? "techline-slot--march-y" : "",
          slot.is_march_next[1] ? "techline-slot--march-b" : "",
        ]
          .filter(Boolean)
          .join(" ")}
        disabled={!clickable}
        aria-disabled={!clickable ? true : undefined}
        title={tooltipLines.join("\n")}
        onClick={() => {
          if (clickable) onGenMove(`tech:${slot.idx}`);
        }}
        onMouseEnter={() => {
          if (isUnit && slot.unit_id != null) onHoverUnit?.(slot.unit_id, activeSide);
        }}
        onMouseLeave={() => {
          if (isUnit) onHoverUnit?.(null);
        }}
      >
        <div className="techline-slot-top">
          <span className="techline-slot-idx">
            {slot.pile === "top" ? "▲" : "▼"}
            {slot.idx}
          </span>
          <span
            className={`techline-pin techline-pin--y techline-pin--${yStatus}`}
            title={`Yellow: ${yMark.title}`}
          >
            {yMark.glyph}
          </span>
        </div>

        <div className="techline-slot-visual">
          {isUnit && def ? (
            <svg viewBox="-19.5 -17 39 34" className="techline-slot-svg" aria-hidden>
              <Piece cell={encodeCell(activeSide, slot.unit_id!)} def={def} pstate={0} showStats={false} r={20} />
            </svg>
          ) : (
            <span
              className="techline-special-badge"
              style={specMeta ? { borderColor: specMeta.accent, color: specMeta.accent } : undefined}
            >
              <span className="techline-special-glyph">{specMeta?.glyph ?? "★"}</span>
              <span className="techline-special-short">{specMeta?.short ?? slot.ch}</span>
            </span>
          )}
          {slot.cost > 0 && <span className="techline-slot-cost">${slot.cost}</span>}
        </div>

        <div className="techline-slot-name">{slot.name}</div>

        <div className="techline-slot-bottom">
          <span className="techline-credit-pips">
            {slot.credits[0] > 0 && (
              <span className="techline-cr techline-cr--y" title={`Yellow credits on slot: ${slot.credits[0]}`}>
                {slot.credits[0]}
              </span>
            )}
            {slot.credits[1] > 0 && (
              <span className="techline-cr techline-cr--b" title={`Blue credits on slot: ${slot.credits[1]}`}>
                {slot.credits[1]}
              </span>
            )}
          </span>
          <span
            className={`techline-pin techline-pin--b techline-pin--${bStatus}`}
            title={`Blue: ${bMark.title}`}
          >
            {bMark.glyph}
          </span>
        </div>
      </button>
    );
  };

  return (
    <div
      className={`techline-panel${expanded ? " techline-panel--expanded" : " techline-panel--compact"}${
        inGeneraling ? (activeSide === 0 ? " techline-panel--yellow" : " techline-panel--blue") : ""
      }`}
    >
      {/* Compact 1-row summary header (always visible) */}
      <div className="techline-header">
        <div className="techline-header-left">
          <span className={`techline-phase-pill ${phaseInfo.cls}`}>
            <span className="seat-dot" style={{ background: SIDE_FILL[activeSide] }} aria-hidden />
            {SIDE_NAME[activeSide]} · {phaseInfo.label}
          </span>
          <span className="techline-stat" title="Tech credits remaining this Generaling phase">
            Credits <strong>{tl.credits_left}</strong>
            {tl.free_credit_left && <span className="techline-free-tag">free</span>}
          </span>
          <span
            className="techline-stat"
            title={`BoardPlay allocation budget: $${matchJson.alloc_budget} · Effective remaining gold: $${matchJson.m_eff_rem}`}
          >
            Budget <strong>${matchJson.alloc_budget}</strong>
            {matchJson.m_eff_rem !== matchJson.alloc_budget && (
              <span className="techline-stat-sub"> (eff ${matchJson.m_eff_rem})</span>
            )}
          </span>
          {(matchJson.r_doom_total > 0 || effectiveDoomReq > 0) && (
            <span
              className={`techline-stat${effectiveDoomReq > 0 ? " techline-stat--warn" : ""}`}
              title={`Doom rebate on board: $${matchJson.r_doom_total}${effectiveDoomReq > 0 ? ` · Must collect at least $${effectiveDoomReq} rebate before ending turn` : ""}`}
            >
              Doom rebate <strong>${matchJson.r_doom_total}</strong>
              {effectiveDoomReq > 0 ? ` (need $${effectiveDoomReq})` : ""}
            </span>
          )}
          {matchJson.thaumaturgy_penalty > 0 && (
            <span className="techline-stat techline-stat--warn" title="Opponent Thaumaturgy penalty on your EOT income">
              Thaumaturgy −${matchJson.thaumaturgy_penalty}
            </span>
          )}
          {activeSpecials.map((sp) => (
            <span key={sp} className="badge badge--accent">
              {sp}
            </span>
          ))}
          {tl.must_complete_count > 0 && (
            <span
              className="badge badge--warn"
              title="You must complete a pre-credited tech before ending Generaling"
            >
              Must complete: {tl.must_complete_count}
            </span>
          )}
        </div>

        <div className="techline-header-right">
          <span
            className="techline-counts"
            title={`Techline (${tl.len} slots) · Yellow frontier #${tl.march_frontier[0]}, Blue frontier #${tl.march_frontier[1]}`}
          >
            <span className="seat-dot" style={{ background: SIDE_FILL[0] }} aria-hidden />
            <strong>{yellowTeched}</strong>
            <span className="techline-counts-sep">/</span>
            <span className="seat-dot" style={{ background: SIDE_FILL[1] }} aria-hidden />
            <strong>{blueTeched}</strong>
            <span className="techline-counts-of">of {tl.len}</span>
          </span>
          <button
            type="button"
            className="btn btn--sm btn--subtle"
            onClick={() => setManualExpand(!expanded)}
            title={expanded ? "Collapse techline to compact 1-row bar" : "Expand full techline track"}
          >
            {expanded ? "▴ Compact" : `▾ Techline (${tl.len})`}
          </button>
        </div>
      </div>

      {/* Revealed spell card toast from Buy Extra Credit */}
      {lastRevealToast && lastRevealToast.cards.length > 0 && (
        <div className="techline-reveal-toast" role="status">
          <span>
            ✦ <strong>Spell revealed into offer:</strong> {lastRevealToast.cards.join(", ")}
          </span>
          {onDismissRevealToast && (
            <button
              type="button"
              className="btn btn--sm btn--subtle"
              onClick={onDismissRevealToast}
              aria-label="Dismiss revealed spell notice"
            >
              ✕
            </button>
          )}
        </div>
      )}

      {/* Stage 0: PickNecro controls when pending */}
      {pickNecro && (
        <div className="techline-actions techline-actions--necro">
          <span className="techline-actions-label">
            Choose {SIDE_NAME[activeSide]}&apos;s Necromancer:
          </span>
          {(matchJson.pick_necro_moves ?? []).map((pm) => (
            <button
              key={pm.key}
              type="button"
              className="btn btn--sm btn--primary"
              disabled={!canInteractPickNecro}
              onClick={() => onGenMove(pm.key)}
            >
              {pm.label || pm.name}
            </button>
          ))}
        </div>
      )}

      {/* Expanded 22-slot track + Generaling action bar */}
      {expanded && (
        <>
          <div className="techline-track" role="list" aria-label={`${tl.len}-slot Generaling techline`}>
            {tl.slots.map(renderSlot)}
          </div>

          {!pickNecro && matchJson.phase === "generaling" && (
            <div className="techline-actions">
              <div className="techline-action-buttons">
                {nonSlotLegalMoves.map((mv) => {
                  const isEnd = mv.kind === "end_generaling";
                  const isExtra = mv.kind === "buy_extra_credit";
                  const isSpecial = mv.kind === "activate_metamagic" || mv.kind === "activate_thaumaturgy";
                  return (
                    <button
                      key={mv.key}
                      type="button"
                      className={`btn btn--sm${
                        isEnd
                          ? " btn--primary"
                          : isExtra
                            ? " techline-btn--credit"
                            : isSpecial
                              ? " techline-btn--special"
                              : ""
                      }`}
                      disabled={!canInteractGen}
                      onClick={() => onGenMove(mv.key)}
                      title={
                        isExtra && mv.draws_spell
                          ? `${mv.label} — reveals 1 new spell card into the offer row`
                          : mv.label
                      }
                    >
                      {isEnd ? `${mv.label} →` : mv.label}
                    </button>
                  );
                })}
                {canInteractGen && techableCount > 0 && (
                  <span className="techline-tech-hint">
                    Click any highlighted slot ({techableCount}) to Tech
                  </span>
                )}
              </div>

              {matchJson.spell_pool && (
                <div className="techline-pool-strip" title="Shared Generaling Spell Pool">
                  <span className="techline-pool-decks">
                    Decks Y:{matchJson.spell_pool.deck_remaining[0]} · B:{matchJson.spell_pool.deck_remaining[1]}
                  </span>
                  {matchJson.spell_pool.offer_row.length > 0 && (
                    <span className="techline-pool-offers">
                      Offer:{" "}
                      {matchJson.spell_pool.offer_row.map((o) => (
                        <span key={`${o.idx}-${o.id}`} className="techline-offer-chip">
                          ✦{o.display_name || o.name}
                        </span>
                      ))}
                    </span>
                  )}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
});
