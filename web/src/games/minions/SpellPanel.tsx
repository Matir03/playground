/** Interactive Full-46 Spell Panel & Target-Selection State Machine.
 *
 *  Driven directly from the Rust backend's authoritative `/latapi/legal` and
 *  `/latapi/state` JSON contract (with binary V8 `DecodedBoard.spells` fallback
 *  when viewing history or offline replays), so spell legality, target sets,
 *  mana debt, 1-of-2 spell offer picks, discards, WildCard modes, Terraform terrain kinds,
 *  and native `spawn_terrain` actions stay 100% synchronized with `game.rs`.
 */

import { useMemo, useState } from "react";
import {
  type BoardSpec,
  type DecodedBoard,
  PHASE_SPAWN,
} from "./boardModel";
import {
  type LegalMoveItem,
  SPELL_CATEGORY_STYLE,
  type SpellStateJson,
  TERRAINS,
  type TerrainId,
  formatSpellName,
  spellMetaById,
  spellMetaByName,
} from "./spells";
import { type GeneralingLegalMove } from "./generaling";
import { ADV_NECRO_FULL_NAMES, NECRO_CATALOG_WAVE3, SIDE_FILL, SIDE_NAME } from "./units";

// ── Interactive Spell Selection State Machine (pure & testable) ──────────────

export type SpellCastSelection =
  | {
      kind: "spell";
      spellId: number;
      spellName: string;
      /** First selected hex (for 2-target / WildCard / Terraform). */
      target1: number | null;
      /** Second selected hex (for Terraform before choosing terrain kind). */
      target2: number | null;
      /** When casting directly from the spell offer row, auto-prepend `PickSpell(autoPickIdx)` on execution. */
      autoPickIdx?: number;
      /** Offered card slot (`0..7`) highlighted in the offer panel (distinct from `autoPickIdx` for duplicate cards). */
      autoPickSlot?: number;
    }
  | {
      kind: "spawn_terrain";
      terrainId: TerrainId;
      /** Selected unit anchor cell. */
      unitCell: number | null;
    };

/** Post-pick legal moves previewed per offer index (`0..7`) for direct offered-card cast/discard. */
export type OfferPreviewMoves = Partial<Record<number, readonly LegalMoveItem[]>>;

/** Select the authoritative legal move list for `selection` (current state vs post-pick preview). */
export function legalMovesForSelection(
  selection: SpellCastSelection | null,
  legalMoves: readonly LegalMoveItem[],
  offerPreviewMoves?: OfferPreviewMoves,
): readonly LegalMoveItem[] {
  if (selection?.kind === "spell" && selection.autoPickIdx != null) {
    return offerPreviewMoves?.[selection.autoPickIdx] ?? [];
  }
  return legalMoves;
}

export interface SpellTargetingView {
  /** Cells to highlight on the hex board as clickable legal targets right now. */
  targetCells: Set<number>;
  /** Cells already selected in a multi-step cast (rendered in amber/gold). */
  pickedCells: number[];
  /** Non-hex choices to render as action buttons in the prompt bar (e.g. WildCard damage/unsummon, Terraform terrain kinds, Trap single-target). */
  modeChoices: { label: string; detail?: string; move: LegalMoveItem; color?: string }[];
  /** Human-readable step instruction shown in the active-cast banner. */
  prompt: string;
}

function cellOfLegal(spec: BoardSpec, name?: string | null, xy?: [number, number] | null): number | null {
  if (xy && xy.length === 2) {
    const idx = spec.cellIdx(xy[0], xy[1]);
    return idx >= 0 ? idx : null;
  }
  if (name) return spec.parseCell(name);
  return null;
}

function movesForSpell(legalMoves: readonly LegalMoveItem[], spellId: number, spellName: string): LegalMoveItem[] {
  return legalMoves.filter(
    (m) =>
      (m.type === "cast_spell" || m.type === "cast_spell2" || m.type === "cast_spell3") &&
      (m.spell_id === spellId || m.spell === spellName),
  );
}

/** Pure projection from `(selection, legalMoves, spec)` to board highlights + prompt choices. */
export function computeSpellTargeting(
  selection: SpellCastSelection | null,
  legalMoves: readonly LegalMoveItem[],
  spec: BoardSpec,
): SpellTargetingView {
  const empty: SpellTargetingView = { targetCells: new Set(), pickedCells: [], modeChoices: [], prompt: "" };
  if (!selection) return empty;

  if (selection.kind === "spawn_terrain") {
    const tInfo = TERRAINS[selection.terrainId];
    const matching = legalMoves.filter(
      (m) => m.type === "spawn_terrain" && (m.terrain_id === selection.terrainId || m.terrain === tInfo.key),
    );
    if (selection.unitCell === null) {
      const units = new Set<number>();
      for (const m of matching) {
        const u = cellOfLegal(spec, m.unit, m.unit_xy);
        if (u !== null) units.add(u);
      }
      return {
        targetCells: units,
        pickedCells: [],
        modeChoices: [],
        prompt: `${tInfo.glyph} Spawn ${tInfo.name}: select a unit with native terrain_spawn`,
      };
    }
    const dsts = new Set<number>();
    for (const m of matching) {
      const u = cellOfLegal(spec, m.unit, m.unit_xy);
      const dst = cellOfLegal(spec, m.dst, m.dst_xy);
      if (u === selection.unitCell && dst !== null) dsts.add(dst);
    }
    return {
      targetCells: dsts,
      pickedCells: [selection.unitCell],
      modeChoices: [],
      prompt: `${tInfo.glyph} Spawn ${tInfo.name} from ${spec.cellName(selection.unitCell)}: select destination hex`,
    };
  }

  const meta = spellMetaById(selection.spellId) ?? spellMetaByName(selection.spellName);
  const label = meta?.label ?? formatSpellName(selection.spellName);
  const pickPrefix = selection.autoPickIdx != null ? "Pick & " : "";
  const moves = movesForSpell(legalMoves, selection.spellId, selection.spellName);
  if (moves.length === 0) {
    return { targetCells: new Set(), pickedCells: [], modeChoices: [], prompt: `${pickPrefix}${label}: no legal targets` };
  }

  // Step 1: no first target picked yet.
  if (selection.target1 === null) {
    const targetCells = new Set<number>();
    const modeChoices: SpellTargetingView["modeChoices"] = [];
    for (const m of moves) {
      const c1 = cellOfLegal(spec, m.target, m.target_xy);
      if (c1 !== null) {
        targetCells.add(c1);
      } else if (m.type === "cast_spell") {
        modeChoices.push({ label: `${pickPrefix}Cast ${label}`, move: m, color: "#a78bfa" });
      }
    }
    return {
      targetCells,
      pickedCells: [],
      modeChoices,
      prompt: `${pickPrefix}Cast ${label}: ${meta?.targetHint ?? "select target hex"}`,
    };
  }

  const t1 = selection.target1;
  const t1Name = spec.cellName(t1);
  const afterT1 = moves.filter((m) => cellOfLegal(spec, m.target, m.target_xy) === t1);

  // Step 2: first target picked, second target not yet picked.
  if (selection.target2 === null) {
    const targetCells = new Set<number>();
    const modeChoices: SpellTargetingView["modeChoices"] = [];
    for (const m of afterT1) {
      if (m.type === "cast_spell") {
        // e.g. Trap single-target option when Trap also has 2-target moves.
        modeChoices.push({ label: `Cast ${label} on ${t1Name}`, move: m, color: "#c084fc" });
      } else if (m.type === "cast_spell2") {
        if (m.mode === "damage" || m.target2 === "damage") {
          modeChoices.push({ label: "+1 Damage", detail: `Deal 1 damage to ${t1Name}`, move: m, color: "#f87171" });
        } else if (m.mode === "unsummon" || m.target2 === "unsummon") {
          modeChoices.push({ label: "Unsummon (*)", detail: `Unsummon ${t1Name}`, move: m, color: "#c084fc" });
        } else {
          const c2 = cellOfLegal(spec, m.target2, m.target2_xy);
          if (c2 !== null) targetCells.add(c2);
        }
      } else if (m.type === "cast_spell3") {
        const c2 = cellOfLegal(spec, m.target2, m.target2_xy);
        if (c2 !== null) targetCells.add(c2);
      }
    }
    const hint =
      modeChoices.length > 0 && targetCells.size > 0
        ? "click destination hex or choose a mode below"
        : modeChoices.length > 0
          ? "choose a mode below"
          : "click destination / second hex";
    return {
      targetCells,
      pickedCells: [t1],
      modeChoices,
      prompt: `${pickPrefix}${label} @${t1Name}: ${hint}`,
    };
  }

  // Step 3: Terraform (anchor + dst picked -> choose terrain kind 0..3).
  const t2 = selection.target2;
  const t2Name = spec.cellName(t2);
  const afterT2 = afterT1.filter(
    (m) => m.type === "cast_spell3" && cellOfLegal(spec, m.target2, m.target2_xy) === t2,
  );
  const modeChoices: SpellTargetingView["modeChoices"] = afterT2.map((m) => {
    const tid = (m.arg ?? 0) as TerrainId;
    const ti = TERRAINS[tid];
    return {
      label: ti ? `${ti.glyph} ${ti.name}` : String(m.terrain ?? m.arg ?? "?"),
      detail: ti?.rule,
      move: m,
      color: ti?.color ?? "#2dd4bf",
    };
  });
  return {
    targetCells: new Set(),
    pickedCells: [t1, t2],
    modeChoices,
    prompt: `${pickPrefix}${label} @${t1Name}→${t2Name}: choose terrain`,
  };
}

export type SpellCellClickResult =
  | { kind: "execute"; move: LegalMoveItem }
  | { kind: "advance"; next: SpellCastSelection }
  | { kind: "noop" };

/** Pure step transition when the user clicks hex `cell` while `selection` is active. */
export function resolveSpellCellClick(
  selection: SpellCastSelection,
  cell: number,
  legalMoves: readonly LegalMoveItem[],
  spec: BoardSpec,
): SpellCellClickResult {
  if (selection.kind === "spawn_terrain") {
    const tInfo = TERRAINS[selection.terrainId];
    const matching = legalMoves.filter(
      (m) => m.type === "spawn_terrain" && (m.terrain_id === selection.terrainId || m.terrain === tInfo.key),
    );
    if (selection.unitCell === null) {
      const hasUnit = matching.some((m) => cellOfLegal(spec, m.unit, m.unit_xy) === cell);
      if (!hasUnit) return { kind: "noop" };
      const dsts = matching.filter((m) => cellOfLegal(spec, m.unit, m.unit_xy) === cell);
      if (dsts.length === 1) return { kind: "execute", move: dsts[0] };
      return { kind: "advance", next: { ...selection, unitCell: cell } };
    }
    const found = matching.find(
      (m) =>
        cellOfLegal(spec, m.unit, m.unit_xy) === selection.unitCell &&
        cellOfLegal(spec, m.dst, m.dst_xy) === cell,
    );
    return found ? { kind: "execute", move: found } : { kind: "noop" };
  }

  const moves = movesForSpell(legalMoves, selection.spellId, selection.spellName);
  if (selection.target1 === null) {
    const matching = moves.filter((m) => cellOfLegal(spec, m.target, m.target_xy) === cell);
    if (matching.length === 0) return { kind: "noop" };
    if (matching.length === 1 && matching[0].type === "cast_spell") {
      return { kind: "execute", move: matching[0] };
    }
    return { kind: "advance", next: { ...selection, target1: cell, target2: null } };
  }

  const afterT1 = moves.filter((m) => cellOfLegal(spec, m.target, m.target_xy) === selection.target1);
  if (selection.target2 === null) {
    const matching2 = afterT1.filter(
      (m) =>
        (m.type === "cast_spell2" || m.type === "cast_spell3") &&
        m.mode == null &&
        m.target2 !== "damage" &&
        m.target2 !== "unsummon" &&
        cellOfLegal(spec, m.target2, m.target2_xy) === cell,
    );
    if (matching2.length === 0) return { kind: "noop" };
    if (matching2.length === 1 && matching2[0].type === "cast_spell2") {
      return { kind: "execute", move: matching2[0] };
    }
    if (matching2.every((m) => m.type === "cast_spell3")) {
      if (matching2.length === 1) return { kind: "execute", move: matching2[0] };
      return { kind: "advance", next: { ...selection, target2: cell } };
    }
    return { kind: "execute", move: matching2[0] };
  }

  return { kind: "noop" };
}

// ── SpellPanel Component ─────────────────────────────────────────────────────

export interface PickedOfferInfo {
  offer: ReadonlyArray<{ id: number; name: string }>;
  pickedIdx: number;
}

export interface SpellPanelProps {
  board: DecodedBoard;
  /** Authoritative backend `/latapi/state` spell JSON when available; falls back to `board.spells`. */
  spellJson?: SpellStateJson | null;
  /** Legal moves returned by `/latapi/legal` for the active position. */
  legalMoves: readonly LegalMoveItem[];
  /** Post-pick legal moves previewed per offer index (`0 | 1`) for direct cast from Pick Zone. */
  offerPreviewMoves?: OfferPreviewMoves;
  /** When the player already picked a spell from the Pick Zone earlier this turn, enables partial undo / direct switch. */
  pickedOffer?: PickedOfferInfo | null;
  /** Partial spell-choice undo (`newIdx = null`) or direct switch (`newIdx >= 0`, optionally casting right away). */
  onUndoOrSwitchOfferPick?: (newIdx: number | null, directCast?: boolean) => void;
  /** Whether the local user can submit interactive actions right now. */
  canAct: boolean;
  /** Whether an action RPC is currently in flight. */
  busy?: boolean;
  /** Currently active spell target-selection state (owned by parent `Board.tsx`). */
  selection: SpellCastSelection | null;
  onSelect: (next: SpellCastSelection | null) => void;
  /** Execute a backend-validated move (`mv_hex` + display `label`). */
  onExecuteMove: (move: LegalMoveItem) => void;
  /** Execute an atomic sequence of backend-validated moves (e.g. `[PickSpell, cast]`). */
  onExecuteMoveSeq?: (moves: readonly LegalMoveItem[]) => void;
  /** Analysis reveal toggle (`reveal=1` shows opponent hand & remaining deck counts). */
  reveal: boolean;
  onToggleReveal: () => void;
  /** Optional Generaling extra-credit / add-spell controls consolidated into the playing-zone Spells panel. */
  generalingAddSpell?: {
    move: GeneralingLegalMove | null;
    costDisplay: number;
    canBuy: boolean;
    inGeneraling: boolean;
    onBuy: () => void;
    decks?: [number, number] | null;
    lastRevealToast?: { cards: string[]; seq: number } | null;
    onDismissRevealToast?: () => void;
  } | null;
}

export function SpellPanel({
  board,
  spellJson,
  legalMoves,
  offerPreviewMoves,
  pickedOffer = null,
  onUndoOrSwitchOfferPick,
  canAct,
  busy = false,
  selection,
  onSelect,
  onExecuteMove,
  onExecuteMoveSeq,
  reveal,
  onToggleReveal,
  generalingAddSpell = null,
}: SpellPanelProps) {
  const [showDeck, setShowDeck] = useState(false);

  const decodedSp = board.spells ?? null;
  const activeSide = board.side;
  const oppSide = 1 - activeSide;

  // Merge backend SpellStateJson with decoded binary v8 fallback.
  const view = useMemo(() => {
    if (spellJson) {
      return {
        wave: spellJson.spells_wave,
        mana: spellJson.mana,
        manaDebt: spellJson.mana_debt,
        infMana: spellJson.inf_mana,
        manaWellUsed: spellJson.mana_well_used,
        repeatSpell: spellJson.repeat_spell,
        manaDrains: spellJson.mana_drains,
        myHand: spellJson.spell_hand,
        oppHandCount: spellJson.opp_hand_count,
        oppHand: spellJson.opp_spell_hand,
        deckTotal: spellJson.deck_total,
        deckCounts: spellJson.spell_deck_counts,
        discardTotal: spellJson.discard_total,
        discardCounts: spellJson.spell_discard_counts,
        offer: spellJson.spell_offer,
        offerPending: spellJson.offer_pending,
        offerMustPick: spellJson.offer_must_pick,
        terrains: spellJson.terrains,
        blockades: spellJson.blockades,
      };
    }
    if (!decodedSp) return null;
    const myCounts = decodedSp.hands[activeSide];
    const oppCounts = decodedSp.hands[oppSide];
    const myHand: { id: number; name: string; count: number }[] = [];
    const oppHand: { id: number; name: string; count: number }[] = [];
    let oppHandCount = 0;
    let deckTotal = 0;
    let discardTotal = 0;
    for (let id = 0; id < myCounts.length; id++) {
      const m = spellMetaById(id);
      const name = m?.name ?? `spell_${id}`;
      if (myCounts[id] > 0) myHand.push({ id, name, count: myCounts[id] });
      if (oppCounts[id] > 0) {
        oppHandCount += oppCounts[id];
        oppHand.push({ id, name, count: oppCounts[id] });
      }
      deckTotal += decodedSp.deckCounts[id] ?? 0;
      discardTotal += decodedSp.pubSpent[id] ?? 0;
    }
    const offer =
      decodedSp.offered && decodedSp.offered.length > 0
        ? decodedSp.offered.map((oid) => ({
            id: oid,
            name: spellMetaById(oid)?.name ?? `spell_${oid}`,
          }))
        : null;
    const terrains = decodedSp.terrains
      .map((cell, tid) =>
        cell !== 0xff
          ? {
              kind: TERRAINS[tid].key,
              kind_id: tid,
              cell,
              cell_name: board.spec.cellName(cell),
              xy: [board.spec.cellX(cell), board.spec.cellY(cell)] as [number, number],
              owner: null,
            }
          : null,
      )
      .filter((x): x is NonNullable<typeof x> => x !== null);
    const blockades = [...decodedSp.blockades.entries()].map(([cell, owner]) => ({
      cell,
      cell_name: board.spec.cellName(cell),
      xy: [board.spec.cellX(cell), board.spec.cellY(cell)] as [number, number],
      owner,
    }));
    return {
      wave: decodedSp.spellsWave,
      mana: decodedSp.mana,
      manaDebt: decodedSp.manaDebt,
      infMana: decodedSp.infMana,
      manaWellUsed: false,
      repeatSpell: false,
      manaDrains: decodedSp.manaDrains,
      myHand,
      oppHandCount,
      oppHand: reveal ? oppHand : null,
      deckTotal,
      deckCounts: reveal ? Array.from(decodedSp.deckCounts) : null,
      discardTotal,
      discardCounts: Array.from(decodedSp.pubSpent),
      offer,
      offerPending: !!offer && offer.length > 0,
      offerMustPick:
        !!offer &&
        offer.length >= 2 &&
        offer.some((o) => o.id !== offer[0].id) &&
        (board.phase === PHASE_SPAWN || board.spawnLocked),
      terrains,
      blockades,
    };
  }, [spellJson, decodedSp, activeSide, oppSide, board.spec, board.phase, board.spawnLocked, reveal]);

  const activeLegalMoves = useMemo(
    () => legalMovesForSelection(selection, legalMoves, offerPreviewMoves),
    [selection, legalMoves, offerPreviewMoves],
  );
  const targeting = useMemo(
    () => computeSpellTargeting(selection, activeLegalMoves, board.spec),
    [selection, activeLegalMoves, board.spec],
  );

  // Legal move indices by type for quick lookup.
  const necroPicks = useMemo(() => legalMoves.filter((m) => m.type === "pick_necro"), [legalMoves]);
  const offerPicks = useMemo(() => legalMoves.filter((m) => m.type === "pick_spell"), [legalMoves]);
  const legalCastSpellIds = useMemo(() => {
    const s = new Set<number>();
    for (const m of legalMoves) {
      if ((m.type === "cast_spell" || m.type === "cast_spell2" || m.type === "cast_spell3") && m.spell_id != null) {
        s.add(m.spell_id);
      }
    }
    return s;
  }, [legalMoves]);
  const legalDiscardBySpellId = useMemo(() => {
    const map = new Map<number, LegalMoveItem>();
    for (const m of legalMoves) {
      if (m.type === "discard_spell" && m.spell_id != null) map.set(m.spell_id, m);
    }
    return map;
  }, [legalMoves]);
  const legalSpawnTerrainIds = useMemo(() => {
    const s = new Set<TerrainId>();
    for (const m of legalMoves) {
      if (m.type === "spawn_terrain" && m.terrain_id != null && m.terrain_id >= 0 && m.terrain_id < 4) {
        s.add(m.terrain_id as TerrainId);
      }
    }
    return s;
  }, [legalMoves]);

  if (!view && necroPicks.length === 0) return null;

  const runMoveSeq = (moves: readonly LegalMoveItem[]) => {
    if (onExecuteMoveSeq) onExecuteMoveSeq(moves);
    else if (moves.length > 0) onExecuteMove(moves[0]);
  };

  const offerPickMoveFor = (slotIdx: number, canonIdx: number): LegalMoveItem | undefined => {
    if (necroPicks.length > 0) return undefined;
    return (
      offerPicks.find((m) => m.idx === slotIdx) ??
      offerPicks.find((m) => m.idx === canonIdx) ??
      (slotIdx === 0 || canonIdx === 0 ? offerPicks[0] : undefined)
    );
  };

  const handleCardClick = (spellId: number, spellName: string) => {
    if (!canAct || busy) return;
    if (selection?.kind === "spell" && selection.autoPickIdx == null && selection.spellId === spellId) {
      onSelect(null);
      return;
    }
    const matching = movesForSpell(legalMoves, spellId, spellName);
    if (matching.length === 0) return;
    // Instant cast for 0-target global spells (Drain, ManaWell, Repeat).
    if (matching.length === 1 && matching[0].type === "cast_spell" && matching[0].target == null && matching[0].target_xy == null) {
      onSelect(null);
      onExecuteMove(matching[0]);
      return;
    }
    onSelect({ kind: "spell", spellId, spellName, target1: null, target2: null });
  };

  const handleOfferDirectCast = (
    spellId: number,
    spellName: string,
    effectiveIdx: number,
    slotIdx: number,
    pickMove: LegalMoveItem,
    castMoves: readonly LegalMoveItem[],
  ) => {
    if (!canAct || busy || necroPicks.length > 0 || castMoves.length === 0) return;
    if (
      selection?.kind === "spell" &&
      selection.autoPickIdx === effectiveIdx &&
      selection.spellId === spellId &&
      (selection.autoPickSlot == null || selection.autoPickSlot === slotIdx)
    ) {
      onSelect(null);
      return;
    }
    // Instant 2-move auto-pick + cast for 0-target global spells (Drain, ManaWell, Repeat).
    if (
      castMoves.length === 1 &&
      castMoves[0].type === "cast_spell" &&
      castMoves[0].target == null &&
      castMoves[0].target_xy == null
    ) {
      onSelect(null);
      runMoveSeq([pickMove, castMoves[0]]);
      return;
    }
    onSelect({
      kind: "spell",
      spellId,
      spellName,
      target1: null,
      target2: null,
      autoPickIdx: effectiveIdx,
      autoPickSlot: slotIdx,
    });
  };

  const hasPickZone = Boolean(
    (view && view.offerPending && view.offer && view.offer.length > 0) ||
      (pickedOffer && pickedOffer.offer.length > 0),
  );

  return (
    <div
      className="panel-card spell-panel"
      style={{
        display: "flex",
        flexDirection: "column",
        gap: "0.28rem",
        padding: "0.38rem 0.5rem",
        borderColor: "rgba(139, 92, 246, 0.35)",
      }}
    >
      {/* Header: Wave, Mana, Deck/Discard, Opp Hand, Reveal toggle */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.25rem", flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.24rem", flexWrap: "wrap" }}>
          <strong style={{ fontSize: "0.78rem", color: "#c4b5fd" }}>✦ Spells</strong>
          {view && (
            <>
              <span className="badge badge--accent" style={{ fontSize: "0.65rem", padding: "0.04rem 0.34rem" }} title={`Active spell wave (1..6)`}>
                W{view.wave}
              </span>
              <span
                className="badge"
                style={{
                  fontSize: "0.66rem",
                  padding: "0.04rem 0.36rem",
                  background: view.manaDebt > 0 ? "rgba(239,68,68,0.18)" : "rgba(56,189,248,0.18)",
                  color: view.manaDebt > 0 ? "#fca5a5" : "#7dd3fc",
                  border: `1px solid ${view.manaDebt > 0 ? "rgba(239,68,68,0.4)" : "rgba(56,189,248,0.35)"}`,
                  fontWeight: 700,
                }}
                title={
                  view.manaDebt > 0
                    ? `Mana debt (${view.manaDebt}M): right-click hand cards to discard for +1M, or end turn to settle randomly`
                    : "Active player's mana available this turn"
                }
              >
                {view.infMana ? "∞M" : `${view.mana}M`}
                {view.manaDebt > 0 && ` (−${view.manaDebt}M debt)`}
              </span>
              {view.manaWellUsed && (
                <span className="badge badge--warn" style={{ fontSize: "0.64rem", padding: "0.04rem 0.32rem" }} title="Mana Well already used this turn">
                  Well
                </span>
              )}
              {view.repeatSpell && (
                <span className="badge badge--ok" style={{ fontSize: "0.64rem", padding: "0.04rem 0.32rem" }} title="Repeat active this turn">
                  Repeat
                </span>
              )}
              {view.manaDrains[activeSide] > 0 && (
                <span className="badge badge--danger" style={{ fontSize: "0.64rem", padding: "0.04rem 0.32rem" }} title="Mana drained on your next turn">
                  Drain −{view.manaDrains[activeSide]}
                </span>
              )}
            </>
          )}
        </div>
        {view && (
          <div style={{ display: "flex", alignItems: "center", gap: "0.22rem", fontSize: "0.67rem", flexWrap: "wrap" }}>
            <span className="badge badge--muted" style={{ fontSize: "0.64rem", padding: "0.04rem 0.32rem" }} title="Cards remaining in shared spell deck">
              Deck {view.deckTotal}
            </span>
            <span className="badge badge--muted" style={{ fontSize: "0.64rem", padding: "0.04rem 0.32rem" }} title="Publicly spent / discarded spell cards">
              Disc {view.discardTotal}
            </span>
            <span className="badge badge--muted" style={{ fontSize: "0.64rem", padding: "0.04rem 0.32rem" }} title={`${SIDE_NAME[oppSide]}'s spell hand size`}>
              Opp ✦{view.oppHandCount}
            </span>
            <button
              type="button"
              className={`btn btn--sm${reveal ? " btn--active" : " btn--subtle"}`}
              style={{ padding: "0.04rem 0.3rem", fontSize: "0.64rem" }}
              onClick={onToggleReveal}
              title="Toggle analysis reveal (shows opponent's hidden spell hand & deck breakdown)"
            >
              {reveal ? "👁" : "👁"}
            </button>
          </div>
        )}
      </div>

      {/* Advanced Necromancer Pick Prompt (9-necro support incl. mana & terrain) */}
      {necroPicks.length > 0 && (
        <div
          style={{
            padding: "0.45rem 0.55rem",
            borderRadius: "var(--radius-sm)",
            background: "rgba(250, 204, 21, 0.12)",
            border: "1px solid rgba(250, 204, 21, 0.45)",
            display: "flex",
            flexDirection: "column",
            gap: "0.35rem",
          }}
        >
          <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "#fde68a" }}>
            Choose Advanced Necromancer ({SIDE_NAME[activeSide]})
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.3rem" }}>
            {necroPicks.map((m) => {
              const slotName = m.necro ?? (m.slot != null ? ADV_NECRO_FULL_NAMES[m.slot] : null) ?? m.label;
              const spec = NECRO_CATALOG_WAVE3.find((n) => n.name === slotName);
              return (
                <button
                  key={m.mv_hex}
                  type="button"
                  className="btn btn--sm"
                  disabled={!canAct || busy}
                  onClick={() => onExecuteMove(m)}
                  title={
                    spec
                      ? `${spec.label}: Def ${spec.def.defense}, Spd ${spec.def.speed}, Rng ${spec.def.range}, $${spec.baseIncome}/t${spec.extraZombies ? `, +${spec.extraZombies}Z` : ""}${spec.def.infMana ? ", ∞ Mana" : ""}${spec.def.terrainSpawn ? ", 4 Terrains" : ""}`
                      : m.label
                  }
                >
                  <strong>{slotName}</strong>
                  {spec && (
                    <span style={{ opacity: 0.72, fontSize: "0.7rem", marginLeft: 4 }}>
                      {spec.def.infMana
                        ? "∞M"
                        : spec.def.terrainSpawn
                          ? "⛰×4"
                          : spec.extraZombies
                            ? "+1Z"
                            : `D${spec.def.defense}`}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Generaling: Buy Extra Credit & Add Spell into Offer Row (consolidated in Spells panel) */}
      {generalingAddSpell && (
        <div className="techline-spells-box" aria-label="Add spells and extra tech credits">
          <div className="techline-spells-head">
            <span className="techline-spells-title">✦ Add Spell &amp; Tech Credit</span>
            {generalingAddSpell.decks && (
              <span className="techline-pool-decks" title="Remaining cards in Yellow / Blue spell decks">
                Decks Y:{generalingAddSpell.decks[0]} · B:{generalingAddSpell.decks[1]}
              </span>
            )}
          </div>
          <button
            type="button"
            className="btn btn--sm techline-btn--credit techline-add-spell-btn"
            disabled={!generalingAddSpell.canBuy}
            onClick={generalingAddSpell.onBuy}
            title={
              generalingAddSpell.move && generalingAddSpell.canBuy
                ? `${generalingAddSpell.move.label} — adds +1 tech credit and reveals 1 new spell card into the offer row`
                : generalingAddSpell.inGeneraling
                  ? `Need $${generalingAddSpell.costDisplay} spendable budget (and an unpicked spell offer) to add a spell & extra credit`
                  : "Available before ending your turn"
            }
          >
            <span>
              + Buy Spell &amp; Credit (${generalingAddSpell.costDisplay}
              {generalingAddSpell.move?.discounted ? " disc." : ""})
            </span>
            <span className="techline-add-spell-sub">+1 cr · +1 offer</span>
          </button>
          {generalingAddSpell.lastRevealToast && generalingAddSpell.lastRevealToast.cards.length > 0 && (
            <div className="techline-reveal-toast" role="status">
              <span>
                ✦ <strong>Added:</strong> {generalingAddSpell.lastRevealToast.cards.join(", ")}
              </span>
              {generalingAddSpell.onDismissRevealToast && (
                <button
                  type="button"
                  className="btn btn--sm btn--subtle"
                  onClick={generalingAddSpell.onDismissRevealToast}
                  aria-label="Dismiss revealed spell notice"
                >
                  ✕
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {/* Separate Pick Zone (L-click: pick, R-click: cast directly; or undo/switch if picked this turn) */}
      {view && view.offerPending && view.offer && view.offer.length > 0 ? (() => {
        const offerList = view.offer;
        return (
          <div
            style={{
              padding: "0.34rem 0.44rem",
              borderRadius: "var(--radius-sm)",
              background: "rgba(99, 102, 241, 0.12)",
              border: "1px solid rgba(129, 140, 248, 0.46)",
              display: "flex",
              flexDirection: "column",
              gap: "0.26rem",
            }}
            aria-label="Spell Pick Zone"
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.3rem" }}>
              <strong style={{ fontSize: "0.71rem", color: "#c7d2fe", letterSpacing: "0.03em", textTransform: "uppercase" }}>
                Pick Zone ({offerList.length})
              </strong>
              <span style={{ fontSize: "0.61rem", opacity: 0.72 }}>L-click: pick · R-click: cast</span>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "0.24rem" }}>
              {offerList.map((item, slotIdx) => {
                const canonIdx = offerList.findIndex((o) => o.id === item.id);
                const effectiveIdx = canonIdx >= 0 ? canonIdx : slotIdx;
                const meta = spellMetaById(item.id);
                const catStyle = meta ? SPELL_CATEGORY_STYLE[meta.category] : null;
                const pickMove = offerPickMoveFor(slotIdx, effectiveIdx);
                const canPick = canAct && !busy && necroPicks.length === 0 && !!pickMove;
                const previewMoves = offerPreviewMoves?.[slotIdx] ?? offerPreviewMoves?.[effectiveIdx];
                const castMoves = pickMove && previewMoves ? movesForSpell(previewMoves, item.id, item.name) : [];
                const canDirectCast = canPick && castMoves.length > 0;
                const isOfferSelected =
                  selection?.kind === "spell" &&
                  selection.autoPickIdx === effectiveIdx &&
                  selection.spellId === item.id &&
                  (selection.autoPickSlot == null || selection.autoPickSlot === slotIdx);
                const actionHints = [
                  canPick ? "Left-click: pick into hand" : null,
                  canDirectCast ? "Right-click: pick & cast directly" : null,
                ]
                  .filter(Boolean)
                  .join(" · ");
                const cardTitle = meta
                  ? `${meta.label} (${meta.cost}M${meta.cantrip ? ", Cantrip" : ""}${meta.duration ? ", Duration" : ""}${meta.banner ? ", Banner" : ""})\n${meta.targetHint ? `${meta.targetHint}\n` : ""}${meta.description}${actionHints ? `\n\n${actionHints}` : ""}`
                  : `${item.name}${actionHints ? `\n\n${actionHints}` : ""}`;
                return (
                  <button
                    key={`${slotIdx}-${item.id}`}
                    type="button"
                    disabled={!canPick}
                    onClick={() => {
                      if (!pickMove) return;
                      onSelect(null);
                      onExecuteMove(pickMove);
                    }}
                    onContextMenu={(e) => {
                      if (!canDirectCast || !pickMove) return;
                      e.preventDefault();
                      handleOfferDirectCast(item.id, item.name, effectiveIdx, slotIdx, pickMove, castMoves);
                    }}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "0.2rem",
                      padding: "0.24rem 0.36rem",
                      borderRadius: "var(--radius-sm)",
                      background: isOfferSelected ? "rgba(192, 132, 252, 0.24)" : "var(--surface-subtle)",
                      border: `1px solid ${isOfferSelected ? "#c084fc" : "rgba(129, 140, 248, 0.45)"}`,
                      borderLeft: catStyle ? `3px solid ${catStyle.color}` : undefined,
                      color: "inherit",
                      font: "inherit",
                      fontWeight: 700,
                      fontSize: "0.73rem",
                      textAlign: "left",
                      cursor: canPick ? "pointer" : "default",
                      opacity: canPick ? 1 : 0.62,
                    }}
                    title={cardTitle}
                  >
                    <span style={{ flex: "1 1 auto", minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {meta?.label ?? formatSpellName(item.name)}
                    </span>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 2, flex: "0 0 auto" }}>
                      {meta?.cantrip && (
                        <span className="badge badge--ok" style={{ fontSize: "0.58rem", padding: "0 0.2rem" }} title="Cantrip (+1 mana)">
                          C
                        </span>
                      )}
                      <span
                        className="badge"
                        style={{
                          fontSize: "0.61rem",
                          padding: "0 0.24rem",
                          background: (meta?.cost ?? 0) > 0 ? "rgba(56,189,248,0.18)" : "rgba(148,163,184,0.16)",
                          color: (meta?.cost ?? 0) > 0 ? "#7dd3fc" : "var(--text-muted)",
                        }}
                      >
                        {meta ? `${meta.cost}M` : ""}
                      </span>
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        );
      })() : pickedOffer && pickedOffer.offer.length > 0 && onUndoOrSwitchOfferPick ? (
        <div
          style={{
            padding: "0.3rem 0.42rem",
            borderRadius: "var(--radius-sm)",
            background: "rgba(99, 102, 241, 0.08)",
            border: "1px dashed rgba(129, 140, 248, 0.4)",
            display: "flex",
            flexDirection: "column",
            gap: "0.24rem",
          }}
          aria-label="Spell Pick Zone (Picked)"
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.3rem" }}>
            <strong style={{ fontSize: "0.69rem", color: "#a5b4fc", letterSpacing: "0.03em", textTransform: "uppercase" }}>
              Pick Zone · Picked
            </strong>
            <span style={{ fontSize: "0.59rem", opacity: 0.7 }}>L-click: undo/switch · R-click: cast</span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: "0.24rem" }}>
            {pickedOffer.offer.map((item, slotIdx) => {
              const isPicked = slotIdx === pickedOffer.pickedIdx;
              const meta = spellMetaById(item.id);
              const catStyle = meta ? SPELL_CATEGORY_STYLE[meta.category] : null;
              const canSwitch = canAct && !busy;
              return (
                <button
                  key={`${slotIdx}-${item.id}`}
                  type="button"
                  disabled={!canSwitch}
                  onClick={() => {
                    if (!canSwitch) return;
                    onSelect(null);
                    onUndoOrSwitchOfferPick(isPicked ? null : slotIdx, false);
                  }}
                  onContextMenu={(e) => {
                    if (!canSwitch) return;
                    e.preventDefault();
                    onSelect(null);
                    if (isPicked) {
                      onUndoOrSwitchOfferPick(null, false);
                    } else {
                      onUndoOrSwitchOfferPick(slotIdx, true);
                    }
                  }}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "0.2rem",
                    padding: "0.22rem 0.34rem",
                    borderRadius: "var(--radius-sm)",
                    background: isPicked ? "rgba(52, 211, 153, 0.16)" : "rgba(15, 23, 42, 0.25)",
                    border: `1px solid ${isPicked ? "rgba(52, 211, 153, 0.55)" : "rgba(148, 163, 184, 0.32)"}`,
                    borderLeft: catStyle ? `3px solid ${catStyle.color}` : undefined,
                    color: "inherit",
                    font: "inherit",
                    fontWeight: 700,
                    fontSize: "0.72rem",
                    textAlign: "left",
                    cursor: canSwitch ? "pointer" : "default",
                    opacity: isPicked ? 1 : 0.78,
                  }}
                  title={
                    isPicked
                      ? `${meta?.label ?? formatSpellName(item.name)} (picked this turn)\nClick to undo spell pick`
                      : `${meta?.label ?? formatSpellName(item.name)}\nLeft-click: switch pick to this spell · Right-click: switch & cast`
                  }
                >
                  <span style={{ flex: "1 1 auto", minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {isPicked ? "✓ " : ""}
                    {meta?.label ?? formatSpellName(item.name)}
                  </span>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 2, flex: "0 0 auto" }}>
                    {meta?.cantrip && (
                      <span className="badge badge--ok" style={{ fontSize: "0.58rem", padding: "0 0.2rem" }}>
                        C
                      </span>
                    )}
                    <span
                      className="badge"
                      style={{
                        fontSize: "0.61rem",
                        padding: "0 0.24rem",
                        background: (meta?.cost ?? 0) > 0 ? "rgba(56,189,248,0.18)" : "rgba(148,163,184,0.16)",
                        color: (meta?.cost ?? 0) > 0 ? "#7dd3fc" : "var(--text-muted)",
                      }}
                    >
                      {meta ? `${meta.cost}M` : ""}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      ) : null}

      {/* Active Target-Selection Prompt Banner */}
      {selection && (
        <div
          style={{
            padding: "0.42rem 0.55rem",
            borderRadius: "var(--radius-sm)",
            background: "rgba(192, 132, 252, 0.16)",
            border: "1px solid rgba(192, 132, 252, 0.55)",
            display: "flex",
            flexDirection: "column",
            gap: "0.32rem",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.4rem" }}>
            <span style={{ fontSize: "0.76rem", fontWeight: 600, color: "#e9d5ff" }}>{targeting.prompt}</span>
            <button
              type="button"
              className="btn btn--sm btn--subtle"
              style={{ padding: "0.08rem 0.42rem", fontSize: "0.7rem" }}
              onClick={() => onSelect(null)}
            >
              Cancel (Esc)
            </button>
          </div>
          {targeting.modeChoices.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.3rem" }}>
              {targeting.modeChoices.map((mc) => (
                <button
                  key={mc.move.mv_hex}
                  type="button"
                  className="btn btn--sm btn--primary"
                  disabled={!canAct || busy}
                  onClick={() => {
                    const autoPick =
                      selection.kind === "spell" && selection.autoPickIdx != null
                        ? offerPickMoveFor(selection.autoPickSlot ?? selection.autoPickIdx, selection.autoPickIdx)
                        : undefined;
                    onSelect(null);
                    if (autoPick) runMoveSeq([autoPick, mc.move]);
                    else onExecuteMove(mc.move);
                  }}
                  title={mc.detail}
                  style={mc.color ? { borderColor: mc.color } : undefined}
                >
                  {mc.label}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Active Player's Spell Hand (separate from Pick Zone; Left-click = Cast, Right-click = Discard +1M) */}
      {view && (
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "0.22rem",
            paddingTop: hasPickZone ? "0.3rem" : undefined,
            borderTop: hasPickZone ? "1px solid var(--border)" : undefined,
          }}
          aria-label="Spell Hand"
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.3rem" }}>
            <span style={{ fontSize: "0.64rem", fontWeight: 700, letterSpacing: "0.05em", textTransform: "uppercase", opacity: 0.72 }}>
              {SIDE_NAME[activeSide]} Hand ({view.myHand.reduce((s, c) => s + c.count, 0)})
            </span>
            {view.myHand.length > 0 && (
              <span style={{ fontSize: "0.6rem", opacity: 0.62 }}>L-click: cast · R-click: +1M</span>
            )}
          </div>
          {view.myHand.length === 0 ? (
            <div style={{ fontSize: "0.71rem", opacity: 0.6 }}>No spells in hand.</div>
          ) : (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(7.6rem, 1fr))", gap: "0.22rem" }}>
              {view.myHand.map((item) => {
                const meta = spellMetaById(item.id);
                const catStyle = meta ? SPELL_CATEGORY_STYLE[meta.category] : null;
                const canCast = canAct && legalCastSpellIds.has(item.id);
                const discardMv = canAct ? legalDiscardBySpellId.get(item.id) : undefined;
                const canInteract = !busy && (canCast || !!discardMv);
                const isSelected = selection?.kind === "spell" && selection.autoPickIdx == null && selection.spellId === item.id;
                const actionHints = [
                  canCast ? "Left-click: cast" : null,
                  discardMv ? "Right-click: discard for +1M" : null,
                ]
                  .filter(Boolean)
                  .join(" · ");
                return (
                  <div
                    key={item.id}
                    role={canInteract ? "button" : undefined}
                    tabIndex={canInteract ? 0 : undefined}
                    onClick={() => {
                      if (canCast && !busy) handleCardClick(item.id, item.name);
                    }}
                    onContextMenu={(e) => {
                      if (!discardMv || busy) return;
                      e.preventDefault();
                      onSelect(null);
                      onExecuteMove(discardMv);
                    }}
                    onKeyDown={(e) => {
                      if ((e.key === "Enter" || e.key === " ") && canCast && !busy) {
                        e.preventDefault();
                        handleCardClick(item.id, item.name);
                      }
                    }}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "0.2rem",
                      padding: "0.22rem 0.36rem",
                      borderRadius: "var(--radius-sm)",
                      background: isSelected
                        ? "rgba(192, 132, 252, 0.22)"
                        : canCast
                          ? "var(--surface-subtle)"
                          : "rgba(15, 23, 42, 0.25)",
                      border: `1px solid ${
                        isSelected
                          ? "#c084fc"
                          : canCast
                            ? "rgba(167,139,250,0.45)"
                            : discardMv
                              ? "rgba(148,163,184,0.38)"
                              : "var(--border)"
                      }`,
                      borderLeft: catStyle ? `3px solid ${catStyle.color}` : undefined,
                      opacity: canCast || discardMv ? 1 : 0.58,
                      cursor: canCast && !busy ? "pointer" : discardMv && !busy ? "context-menu" : "default",
                      userSelect: "none",
                    }}
                    title={`${meta?.label ?? item.name} (${meta?.cost ?? 0}M${meta?.cantrip ? ", Cantrip" : ""}${meta?.duration ? ", Duration" : ""}${meta?.banner ? ", Banner" : ""})\n${meta?.targetHint ? `${meta.targetHint}\n` : ""}${meta?.description ?? ""}${actionHints ? `\n\n${actionHints}` : ""}`}
                  >
                    <span
                      style={{
                        fontWeight: 700,
                        fontSize: "0.73rem",
                        textAlign: "left",
                        flex: "1 1 auto",
                        minWidth: 0,
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {meta?.label ?? formatSpellName(item.name)}
                      {item.count > 1 && <span style={{ opacity: 0.72, marginLeft: 3 }}>×{item.count}</span>}
                    </span>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 2, flex: "0 0 auto" }}>
                      {meta?.cantrip && (
                        <span className="badge badge--ok" style={{ fontSize: "0.58rem", padding: "0 0.2rem" }} title="Cantrip (+1 mana)">
                          C
                        </span>
                      )}
                      <span
                        className="badge"
                        style={{
                          fontSize: "0.61rem",
                          padding: "0 0.24rem",
                          background: (meta?.cost ?? 0) > 0 ? "rgba(56,189,248,0.18)" : "rgba(148,163,184,0.16)",
                          color: (meta?.cost ?? 0) > 0 ? "#7dd3fc" : "var(--text-muted)",
                        }}
                      >
                        {meta?.cost ?? 0}M
                      </span>
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Native Wave-3+ Terrain Spawn Actions (0M, 0 cards) */}
      {canAct && legalSpawnTerrainIds.size > 0 && (
        <div style={{ display: "flex", alignItems: "center", gap: "0.3rem", flexWrap: "wrap" }}>
          <span style={{ fontSize: "0.68rem", fontWeight: 700, textTransform: "uppercase", opacity: 0.65 }}>
            Native Terrain:
          </span>
          {TERRAINS.filter((t) => legalSpawnTerrainIds.has(t.id)).map((t) => {
            const active = selection?.kind === "spawn_terrain" && selection.terrainId === t.id;
            return (
              <button
                key={t.id}
                type="button"
                className={`btn btn--sm${active ? " btn--active" : ""}`}
                disabled={busy}
                onClick={() => onSelect(active ? null : { kind: "spawn_terrain", terrainId: t.id, unitCell: null })}
                style={{ fontSize: "0.7rem", borderColor: t.color, color: active ? "#fff" : t.color }}
                title={`Place ${t.name} natively (free, no card/mana): ${t.rule}`}
              >
                {t.glyph} {t.short}
              </button>
            );
          })}
        </div>
      )}

      {/* Active Board Terrains & Blockades strip */}
      {view && (view.terrains.length > 0 || view.blockades.length > 0) && (
        <div style={{ display: "flex", alignItems: "center", gap: "0.3rem", flexWrap: "wrap", fontSize: "0.7rem" }}>
          {view.terrains.map((t) => {
            const info = TERRAINS[t.kind_id];
            return (
              <span
                key={`t-${t.kind_id}-${t.cell}`}
                className="badge"
                style={{ background: info?.badgeBg, color: info?.color, border: `1px solid ${info?.color ?? "#888"}` }}
                title={`${info?.name ?? t.kind} at ${t.cell_name}: ${info?.rule ?? ""}`}
              >
                {info?.glyph ?? "⛰"} {info?.short ?? t.kind} @{t.cell_name}
              </span>
            );
          })}
          {view.blockades.map((b) => (
            <span
              key={`b-${b.cell}`}
              className="badge"
              style={{ border: `1px solid ${SIDE_FILL[b.owner]}`, color: SIDE_FILL[b.owner] }}
              title={`Blockade (${SIDE_NAME[b.owner]}) at ${b.cell_name}`}
            >
              ⊘ Blk @{b.cell_name}
            </span>
          ))}
        </div>
      )}

      {/* Revealed Opponent Hand (when reveal=1) & Optional Deck/Discard Inspector */}
      {view && reveal && view.oppHand && (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.2rem", paddingTop: "0.2rem", borderTop: "1px solid var(--border)" }}>
          <div style={{ fontSize: "0.68rem", fontWeight: 700, textTransform: "uppercase", opacity: 0.65 }}>
            {SIDE_NAME[oppSide]} Hand (Revealed · {view.oppHandCount})
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.25rem" }}>
            {view.oppHand.length === 0 ? (
              <span style={{ fontSize: "0.72rem", opacity: 0.6 }}>Empty</span>
            ) : (
              view.oppHand.map((c) => (
                <span key={c.id} className="badge badge--muted" style={{ fontSize: "0.69rem" }}>
                  {formatSpellName(c.name)}
                  {c.count > 1 ? ` ×${c.count}` : ""}
                </span>
              ))
            )}
          </div>
        </div>
      )}

      {view && (view.discardTotal > 0 || (reveal && view.deckCounts)) && (
        <div>
          <button
            type="button"
            className="btn btn--sm btn--subtle"
            style={{ fontSize: "0.68rem", padding: "0.05rem 0.35rem" }}
            onClick={() => setShowDeck((v) => !v)}
          >
            {showDeck ? "▾ Hide" : "▸ Show"} discard{reveal && view.deckCounts ? " & deck" : ""}
          </button>
          {showDeck && (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.25rem", marginTop: "0.3rem", fontSize: "0.69rem" }}>
              {view.discardTotal > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: "0.22rem", alignItems: "center" }}>
                  <span style={{ opacity: 0.65, fontWeight: 700 }}>Spent/Disc:</span>
                  {view.discardCounts.map((cnt, id) =>
                    cnt > 0 ? (
                      <span key={id} className="badge badge--muted" style={{ fontSize: "0.65rem" }}>
                        {spellMetaById(id)?.label ?? id} ×{cnt}
                      </span>
                    ) : null,
                  )}
                </div>
              )}
              {reveal && view.deckCounts && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: "0.22rem", alignItems: "center" }}>
                  <span style={{ opacity: 0.65, fontWeight: 700 }}>Deck ({view.deckTotal}):</span>
                  {view.deckCounts.map((cnt, id) =>
                    cnt > 0 ? (
                      <span key={id} className="badge badge--muted" style={{ fontSize: "0.65rem" }}>
                        {spellMetaById(id)?.label ?? id} ×{cnt}
                      </span>
                    ) : null,
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
