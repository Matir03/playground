/** Middle-column Generaling Techline, Folded Unit Shop, and Add Spells panel.
 *
 *  Rendered inside `.minions-workspace` (between the Game Components column and
 *  the Record / Inspector columns) during Generaling matches:
 *  - Section A (Header & Actions): Phase pill, live Gold / Debt indicator,
 *    Credits, PickNecro picker, and Generaling actions (March, Metamagic,
 *    Thaumaturgy). Human Generaling and Board actions are freely interleavable;
 *    debt reconciliation happens at End Turn while guaranteeing debt is always
 *    payable.
 *  - Section B (2-Column Flat-Top Hexagon-Tiled Zigzag + Folded Shop):
 *    Starter unit(s) (Zombie, always owned by both sides) nestled seamlessly
 *    into the top of the honeycomb above all dynamic `techline.slots` (22 slots).
 *    - 4-state ownership visuals (supports Copycat dual ownership!):
 *      * Neither owns: dark slate hex
 *      * Yellow only: Yellow hex
 *      * Blue only: Blue hex
 *      * Both own (Zombie, Copycat-duplicated unit, shared special): Split
 *        left-Yellow / right-Blue hex!
 *    - Clear TECH vs BUY vs NEXT vs USE action distinction:
 *      * Not owned & `can_tech`: glowing emerald ring + `+TECH` badge -> click to Tech
 *      * Owned & unlocked (`avail[me]`): solid/split hex + `$cost` badge -> click to Buy
 *        (or drag onto spawn hex; right-click to unbuy staged purchase)
 *      * Newly teched this turn (`pending_unlock[me]`): dashed gold ring + `NEXT` badge
 *      * Owned activatable special (`Metamagic`/`Thaumaturgy`): amber ring + `USE` badge
 *  - Section C (Separate Add Spells Area): Dedicated card for buying extra tech
 *    credits that reveal/add spell cards into the shared offer row, plus deck
 *    counts, revealed-spell toast, and active offer chips.
 */

import {
  memo,
  useId,
  useMemo,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { type DecodedBoard, unitDefFor } from "./boardModel";
import {
  type GeneralingLegalMove,
  type MatchJson,
  type TechSlotJson,
  computeHexZigzagLayout,
  countTechedSlots,
  isGeneralingActive,
  needsNecroPick,
  slotStatusForSide,
  specialTechMeta,
} from "./generaling";
import { HexStatsOverlay, SpecialTechGlyph, UnitGlyph, roundedHexPath } from "./unitArt";
import { NUM_UNITS_EXT, SIDE_FILL, SIDE_NAME, type UnitDef } from "./units";

const SIDE_INK = ["#4a3506", "#ffffff"] as const;

export interface TechlinePanelProps {
  matchJson: MatchJson;
  board: DecodedBoard;
  /** Whether the active human can perform Generaling / PickNecro moves right now. */
  canAct: boolean;
  /** Whether BoardPlay shop buys/drags/unbuys are enabled right now (interleavable!). */
  canActBoard: boolean;
  boardLive: boolean;
  busy: boolean;
  showStats?: boolean;
  implicitPhase?: boolean;
  /** Ground-truth buyable units for the active side from `buyableUnitsFor(d, d.side)`. */
  activeBuyableUnits: readonly number[];
  stagedBuyCounts: ReadonlyMap<number, number>;
  stagedCount?: number;
  /** Total gold spent on client-side staged buys not yet sent to backend. */
  stagedBuySpend?: number;
  /** Live signed cash (after generalling, committed buys, doom rebates, and staged buys). */
  liveCashNow: number;
  /** Live temporary debt (`max(0, -liveCashNow)`). */
  liveDebtNow: number;
  /** Remaining spendable budget (`max(0, liveCashNow + payableCapacity)`). */
  liveSpendable: number;
  /** Maximum payable debt capacity (remaining doom rebate + free tech completion refunds). */
  payableCapacity: number;
  /** Required doom rebate for current mid-turn BoardPlay state (from `/gen_board_apply`). */
  doomRebateRequired?: number;
  /** Toast shown when `buy_extra_credit` reveals spell card(s) into the offer row. */
  lastRevealToast?: { cards: string[]; seq: number } | null;
  onDismissRevealToast?: () => void;
  onGenMove: (moveKey: string) => void;
  onBuyUnit: (unit: number) => void;
  onUnbuyUnit: (unit: number) => void;
  onDragBuyUnit: (unit: number, e: ReactPointerEvent) => void;
  onHoverUnit?: (unitId: number | null, side?: number) => void;
}

const PHASE_BADGE: Record<string, { label: string; cls: string }> = {
  pick_necro: { label: "Pick Necro", cls: "techline-phase--warn" },
  generaling: { label: "Tech & Play", cls: "techline-phase--gen" },
  spell_reveal: { label: "Spell Reveal", cls: "techline-phase--gen" },
  board_play: { label: "Board Play", cls: "techline-phase--board" },
  between_color: { label: "Transition", cls: "techline-phase--muted" },
  terminal: { label: "Match Over", cls: "techline-phase--muted" },
};

function slotStatusLabel(status: ReturnType<typeof slotStatusForSide>): string {
  switch (status) {
    case "teched":
      return "Owned (teched)";
    case "avail":
      return "Available to tech";
    case "pending":
      return "Teched (unlocks next turn)";
    case "march_next":
      return "Next march frontier";
    default:
      return "Locked";
  }
}

function slotOf(u: number): number {
  return u >= 1 && u < NUM_UNITS_EXT ? u - 1 : -1;
}

export const TechlinePanel = memo(function TechlinePanel({
  matchJson,
  board,
  canAct,
  canActBoard,
  boardLive,
  busy,
  showStats = false,
  implicitPhase = false,
  activeBuyableUnits,
  stagedBuyCounts,
  stagedCount = 0,
  stagedBuySpend = 0,
  liveCashNow,
  liveDebtNow,
  liveSpendable,
  payableCapacity,
  doomRebateRequired = 0,
  lastRevealToast = null,
  onDismissRevealToast,
  onGenMove,
  onBuyUnit,
  onUnbuyUnit,
  onDragBuyUnit,
  onHoverUnit,
}: TechlinePanelProps) {
  const clipPrefix = useId();
  const activeSide: 0 | 1 = matchJson.side === 1 ? 1 : 0;
  const pickNecro = needsNecroPick(matchJson);
  const inGeneraling = isGeneralingActive(matchJson);
  const canBoardNow = !matchJson.terminal && !pickNecro && (matchJson.phase === "generaling" || matchJson.phase === "board_play");
  const phaseKey = matchJson.terminal ? "terminal" : pickNecro ? "pick_necro" : matchJson.phase;
  const phaseInfo = PHASE_BADGE[phaseKey] ?? PHASE_BADGE.board_play;

  const tl = matchJson.techline;
  const yellowTeched = useMemo(() => countTechedSlots(tl, 0), [tl]);
  const blueTeched = useMemo(() => countTechedSlots(tl, 1), [tl]);

  const buyableSet = useMemo(() => new Set(activeBuyableUnits), [activeBuyableUnits]);

  // Starter/base units (Zombie u=1, plus any buyable unit outside the techline slots).
  const starterUnits = useMemo(() => {
    const slotUnitIds = new Set<number>();
    for (const s of tl.slots) {
      if (s.kind === "unit" && s.unit_id != null) slotUnitIds.add(s.unit_id);
    }
    const extras: number[] = [];
    if (!slotUnitIds.has(1)) extras.push(1);
    for (const u of activeBuyableUnits) {
      if (!slotUnitIds.has(u) && !extras.includes(u)) extras.push(u);
    }
    return extras;
  }, [tl.slots, activeBuyableUnits]);

  const layout = useMemo(
    () => computeHexZigzagLayout(tl.slots.length, starterUnits, 30, 4),
    [tl.slots.length, starterUnits],
  );

  const extraCreditMove = useMemo<GeneralingLegalMove | null>(
    () => tl.legal_moves.find((m) => m.kind === "buy_extra_credit") ?? null,
    [tl.legal_moves],
  );
  const activateSpecialMoveByKind = useMemo(() => {
    const map = new Map<string, GeneralingLegalMove>();
    for (const m of tl.legal_moves) {
      if (m.kind === "activate_metamagic") map.set("metamagic", m);
      if (m.kind === "activate_thaumaturgy") map.set("thaumaturgy", m);
    }
    return map;
  }, [tl.legal_moves]);
  // Omit `end_generaling` (auto-finalized at End Turn!) and `buy_extra_credit` (in dedicated Add Spells box).
  const primaryGenMoves = useMemo<GeneralingLegalMove[]>(
    () =>
      tl.legal_moves.filter(
        (m) => m.kind !== "tech" && m.kind !== "buy_extra_credit" && m.kind !== "end_generaling",
      ),
    [tl.legal_moves],
  );
  const techableCount = useMemo(
    () => tl.slots.reduce((acc, s) => acc + (s.can_tech ? 1 : 0), 0),
    [tl.slots],
  );

  const canInteractGen = canAct && !busy && !matchJson.terminal && matchJson.phase === "generaling" && !pickNecro;
  const canInteractPickNecro = canAct && !busy && !matchJson.terminal && pickNecro;
  const canShopNow = boardLive && canBoardNow && canActBoard && !busy;

  // Client-side guard: ensure staged buys haven't eaten the budget needed for `buy_extra_credit`!
  const extraCostDisplay = extraCreditMove?.cost ?? tl.extra_credit_cost;
  const extraCreditStagedPayable =
    extraCreditMove !== null &&
    liveCashNow - extraCostDisplay + payableCapacity + (extraCreditMove.discounted ? 0 : 1) >= 0 &&
    (stagedBuySpend === 0 || liveSpendable >= extraCostDisplay);

  const activeSpecials: string[] = [];
  if (tl.thaumaturgy_active[0]) activeSpecials.push("Y Thau −$2");
  if (tl.thaumaturgy_active[1]) activeSpecials.push("B Thau −$2");
  if ((tl.special_used_this_turn & 1) !== 0) activeSpecials.push("Metamagic");

  const effectiveDoomReq = Math.max(doomRebateRequired, liveDebtNow);

  const tileR = layout.r - 1.2;
  const s = tileR / 18.4;
  const hexPath = useMemo(() => roundedHexPath(tileR, 2.2 * s), [tileR, s]);
  const outerRingPath = useMemo(() => roundedHexPath(tileR + 2.2, 2.5 * s), [tileR, s]);

  const zigzagPoints = useMemo(
    () => layout.slotCenters.map((c) => `${c.cx.toFixed(1)},${c.cy.toFixed(1)}`).join(" "),
    [layout.slotCenters],
  );

  const renderStatusPip = (
    cx: number,
    cy: number,
    side: 0 | 1,
    status: ReturnType<typeof slotStatusForSide>,
    credits: number,
  ) => {
    if (status === "locked" && credits <= 0) return null;
    const fill = SIDE_FILL[side];
    const ink = SIDE_INK[side];
    if (credits > 0) {
      return (
        <g transform={`translate(${cx},${cy})`} style={{ pointerEvents: "none" }}>
          <circle r={6.1} fill={fill} stroke="#0f141c" strokeWidth={1.3} />
          <text
            textAnchor="middle"
            dy="0.35em"
            fontSize={7.8}
            fontWeight={800}
            fill={ink}
            style={{ fontFamily: "var(--font-mono)" }}
          >
            {credits}
          </text>
        </g>
      );
    }
    if (status === "teched") {
      return (
        <circle
          cx={cx}
          cy={cy}
          r={4.2}
          fill={fill}
          stroke="#0f141c"
          strokeWidth={1.25}
          style={{ pointerEvents: "none" }}
        />
      );
    }
    if (status === "pending" || status === "avail") {
      return (
        <circle
          cx={cx}
          cy={cy}
          r={3.8}
          fill="#151b24"
          stroke={fill}
          strokeWidth={1.7}
          strokeDasharray={status === "pending" ? "2 1.5" : undefined}
          style={{ pointerEvents: "none" }}
        />
      );
    }
    return null;
  };

  /** Renders a split-color (left Yellow / right Blue) flat-top hex for units or
   *  specials owned by BOTH sides (Zombie, Copycat-duplicated units, shared specials). */
  const renderSplitHexInterior = (
    clipBaseId: string,
    drawContent: (ink: string, cutout: string) => JSX.Element,
    strokeColor: string,
    strokeWidth: number,
    overlay?: JSX.Element | null,
  ) => {
    const leftClip = `${clipBaseId}-L`;
    const rightClip = `${clipBaseId}-R`;
    const fullClip = `${clipBaseId}-F`;
    return (
      <>
        <defs>
          <clipPath id={fullClip}>
            <path d={hexPath} />
          </clipPath>
          <clipPath id={leftClip}>
            <rect x={-tileR - 4} y={-tileR - 4} width={tileR + 4} height={(tileR + 4) * 2} />
          </clipPath>
          <clipPath id={rightClip}>
            <rect x={0} y={-tileR - 4} width={tileR + 4} height={(tileR + 4) * 2} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${fullClip})`}>
          {/* Left half: Yellow */}
          <g clipPath={`url(#${leftClip})`}>
            <path d={hexPath} fill={SIDE_FILL[0]} />
            <g style={{ pointerEvents: "none" }}>{drawContent(SIDE_INK[0], SIDE_FILL[0])}</g>
          </g>
          {/* Right half: Blue */}
          <g clipPath={`url(#${rightClip})`}>
            <path d={hexPath} fill={SIDE_FILL[1]} />
            <g style={{ pointerEvents: "none" }}>{drawContent(SIDE_INK[1], SIDE_FILL[1])}</g>
          </g>
          {/* Subtle seam & optional stat overlay */}
          <line x1={0} y1={-tileR} x2={0} y2={tileR} stroke="rgba(15,20,28,0.28)" strokeWidth={0.9} style={{ pointerEvents: "none" }} />
          {overlay && <g style={{ pointerEvents: "none" }}>{overlay}</g>}
        </g>
        <path d={hexPath} fill="none" stroke={strokeColor} strokeWidth={strokeWidth} strokeLinejoin="round" />
      </>
    );
  };

  const renderUnitGlyphNode = (u: number, def: UnitDef, ink: string, cutout: string, glyphScale: number, glyphY: number) => (
    <UnitGlyph unit={u} def={def} color={ink} cutout={cutout} scale={glyphScale} y={glyphY} />
  );

  const renderStarterHex = (unit: number, cx: number, cy: number) => {
    const def = unitDefFor(board, activeSide, unit);
    const held = board.reinforcements[activeSide][slotOf(unit)] ?? 0;
    const stagedBuys = stagedBuyCounts.get(unit) ?? 0;
    const affordable = liveSpendable >= def.cost;
    const isBuyable = buyableSet.has(unit);
    const buyClickable = canShopNow && isBuyable && affordable;
    const canRightClickUnbuy = canShopNow && implicitPhase && stagedBuys > 0;
    const interactive = buyClickable || canRightClickUnbuy;

    const glyphScale = (showStats ? 0.82 : 1.0) * s;
    const glyphY = (showStats ? 0.0 : -0.6) * s;
    const clipBaseId = `${clipPrefix}-starter-${unit}`;
    const dimmed = canBoardNow && isBuyable && !affordable;

    const titleLines = [
      `${def.name} — Starter unit (owned by both sides · $${def.cost})`,
      buyClickable
        ? board.spawnLocked
          ? `BUY ${def.name} into reinforcements for $${def.cost} (spawning locked on opener)`
          : `BUY ${def.name} for $${def.cost} (click or drag onto a spawn hex)`
        : !affordable
          ? `Need $${def.cost} to buy (spendable $${liveSpendable})`
          : "Starter unit",
      held > 0 ? `${held} held in reinforcements` : null,
      canRightClickUnbuy ? `Right-click to unbuy (${stagedBuys} staged)` : null,
    ].filter((line): line is string => Boolean(line));

    const onKeyDown = (e: ReactKeyboardEvent<SVGGElement>) => {
      if ((e.key === "Enter" || e.key === " ") && buyClickable) {
        e.preventDefault();
        onBuyUnit(unit);
      }
    };

    return (
      <g
        key={`starter-${unit}`}
        transform={`translate(${cx.toFixed(2)},${cy.toFixed(2)})`}
        className={[
          "techline-hex-tile",
          buyClickable ? "techline-hex-tile--buyable" : "",
          stagedBuys > 0 ? "techline-hex-tile--staged" : "",
          dimmed ? "techline-hex-tile--dim" : "",
        ]
          .filter(Boolean)
          .join(" ")}
        data-buy-unit={isBuyable ? unit : undefined}
        role={interactive ? "button" : undefined}
        tabIndex={interactive ? 0 : undefined}
        aria-label={titleLines[0]}
        onClick={() => {
          if (buyClickable) onBuyUnit(unit);
        }}
        onPointerDown={(e) => {
          if (buyClickable) onDragBuyUnit(unit, e);
        }}
        onContextMenu={(e: ReactMouseEvent<SVGGElement>) => {
          if (!canRightClickUnbuy) return;
          e.preventDefault();
          onUnbuyUnit(unit);
        }}
        onMouseEnter={() => onHoverUnit?.(unit, activeSide)}
        onMouseLeave={() => onHoverUnit?.(null)}
        onKeyDown={onKeyDown}
      >
        <title>{titleLines.join("\n")}</title>

        {stagedBuys > 0 && (
          <path d={outerRingPath} fill="none" stroke="#34d399" strokeWidth={2.2} strokeLinejoin="round" />
        )}

        <g className="techline-hex-body">
          {renderSplitHexInterior(
            clipBaseId,
            (ink, cut) => renderUnitGlyphNode(unit, def, ink, cut, glyphScale, glyphY),
            buyClickable ? "#e2e8f0" : "rgba(15,20,28,0.65)",
            buyClickable ? 1.55 : 1.1,
            showStats ? <HexStatsOverlay def={def} tileR={tileR} /> : null,
          )}
        </g>

        {/* Top-center $cost pill */}
        {!showStats && def.cost > 0 && (
          <g transform={`translate(0,${(-tileR * 0.72).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-11} y={-5.8} width={22} height={11.6} rx={4} fill="rgba(15,23,42,0.9)" stroke={buyClickable ? "rgba(134,239,172,0.65)" : "rgba(255,255,255,0.16)"} strokeWidth={0.8} />
            <text
              textAnchor="middle"
              dy="0.35em"
              fontSize={8.1}
              fontWeight={800}
              fill={buyClickable ? "#86efac" : "#fde68a"}
              style={{ fontFamily: "var(--font-mono)" }}
            >
              ${def.cost}
            </text>
          </g>
        )}

        {/* Base tag at bottom */}
        {!showStats && (
          <g transform={`translate(0,${(tileR * 0.72).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-14} y={-5} width={28} height={10} rx={3} fill="rgba(15,23,42,0.85)" />
            <text textAnchor="middle" dy="0.35em" fontSize={6.5} fontWeight={700} fill="#cbd5e1" letterSpacing="0.04em">
              BASE
            </text>
          </g>
        )}

        {/* Staged +N pill (bottom-left so top ownership corners stay clear) */}
        {stagedBuys > 0 && (
          <g transform={`translate(${(-tileR * 0.62).toFixed(1)},${(tileR * 0.56).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-9.5} y={-6} width={19} height={12} rx={6} fill="#10b981" stroke="#064e3b" strokeWidth={0.9} />
            <text textAnchor="middle" dy="0.35em" fontSize={7.8} fontWeight={800} fill="#042f2e" style={{ fontFamily: "var(--font-mono)" }}>
              +{stagedBuys}
            </text>
          </g>
        )}

        {/* Held ×N pill (bottom-right) */}
        {held > 0 && (
          <g transform={`translate(${(tileR * 0.62).toFixed(1)},${(tileR * 0.56).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-9.5} y={-6} width={19} height={12} rx={6} fill="#0f172a" stroke="#94a3b8" strokeWidth={0.9} />
            <text textAnchor="middle" dy="0.35em" fontSize={7.6} fontWeight={800} fill="#f8fafc" style={{ fontFamily: "var(--font-mono)" }}>
              ×{held}
            </text>
          </g>
        )}
      </g>
    );
  };

  const renderSlotHex = (slot: TechSlotJson, i: number) => {
    const pos = layout.slotCenters[i];
    if (!pos) return null;
    const { cx, cy } = pos;
    const yStatus = slotStatusForSide(slot, 0);
    const bStatus = slotStatusForSide(slot, 1);
    const activeStatus = slotStatusForSide(slot, activeSide);
    const isUnit = slot.kind === "unit" && slot.unit_id != null;
    const u = isUnit ? slot.unit_id! : -1;
    const rawDef = isUnit ? unitDefFor(board, activeSide, u) : null;
    const def =
      rawDef && slot.name && (rawDef.name.startsWith("slot") || rawDef.name.startsWith("unit"))
        ? { ...rawDef, name: slot.name.toLowerCase() }
        : rawDef;
    const specMeta = slot.kind === "special" ? specialTechMeta(slot.special) : null;
    const specActivateMove = slot.kind === "special" && slot.special ? activateSpecialMoveByKind.get(slot.special) ?? null : null;

    // Ownership across BOTH sides (handles Copycat dual ownership cleanly!).
    const yOwns = slot.teched[0];
    const bOwns = slot.teched[1];
    const bothOwn = yOwns && bOwns;
    const activeOwnsUnlocked = isUnit ? buyableSet.has(u) : slot.teched[activeSide];
    const activePendingUnlock = isUnit && slot.pending_unlock[activeSide];

    // Unambiguous click rule:
    // - If NOT owned by active side and `can_tech`: clicking TECHS this slot!
    // - Else if owned special and activatable: clicking ACTIVATES it!
    // - Else if owned & unlocked unit (`buyableSet.has(u)`): clicking BUYS (or drags to spawn)!
    const canTechNow = canInteractGen && slot.can_tech;
    const canActivateSpecialNow = canInteractGen && !canTechNow && specActivateMove !== null;

    const held = isUnit ? (board.reinforcements[activeSide][slotOf(u)] ?? 0) : 0;
    const stagedBuys = isUnit ? (stagedBuyCounts.get(u) ?? 0) : 0;
    const unitCost = def ? def.cost : slot.cost;
    const affordable = isUnit && liveSpendable >= unitCost;
    const buyClickable = canShopNow && !canTechNow && isUnit && activeOwnsUnlocked && affordable;
    const canRightClickUnbuy = canShopNow && isUnit && implicitPhase && stagedBuys > 0;

    const interactive = canTechNow || canActivateSpecialNow || buyClickable || canRightClickUnbuy;

    // Single-owner / unowned fill & ink (dual-owned uses `renderSplitHexInterior`!).
    let tileFill: string;
    let glyphInk: string;
    if (yOwns && !bOwns) {
      tileFill = SIDE_FILL[0];
      glyphInk = SIDE_INK[0];
    } else if (bOwns && !yOwns) {
      tileFill = SIDE_FILL[1];
      glyphInk = SIDE_INK[1];
    } else if (!isUnit) {
      tileFill = "#252938";
      glyphInk = specMeta?.accent ?? "#c084fc";
    } else if (canTechNow) {
      tileFill = "#1f3430";
      glyphInk = "#d1fae5";
    } else {
      tileFill = "#28303d";
      glyphInk = "#cbd5e1";
    }

    const dimmed =
      !canTechNow &&
      !canActivateSpecialNow &&
      ((isUnit && activeOwnsUnlocked && canBoardNow && !affordable) ||
        (!yOwns && !bOwns && !activePendingUnlock && activeStatus === "locked"));

    const clipId = `${clipPrefix}-slot-${slot.idx}`;
    const showUnitStats = showStats && isUnit && (yOwns || bOwns);
    const glyphScale = (showUnitStats ? 0.82 : 0.98) * s;
    const glyphY = (showUnitStats ? 0.0 : -0.6) * s;

    const tooltipLines = [
      `#${slot.idx} ${slot.name}${unitCost > 0 ? ` · $${unitCost}` : ""}${bothOwn ? " · Owned by BOTH (Copycat)" : ""}`,
      `Yellow: ${slotStatusLabel(yStatus)}${slot.credits[0] > 0 ? ` (${slot.credits[0]} cr)` : ""}`,
      `Blue: ${slotStatusLabel(bStatus)}${slot.credits[1] > 0 ? ` (${slot.credits[1]} cr)` : ""}`,
      specMeta ? specMeta.desc : null,
      canTechNow
        ? `ACTION: Click to TECH #${slot.idx} ${slot.name}${slot.teched[1 - activeSide] ? " (via Copycat)" : ""}`
        : null,
      canActivateSpecialNow && specActivateMove ? `ACTION: Click to ${specActivateMove.label}` : null,
      buyClickable
        ? board.spawnLocked
          ? `ACTION: Click to BUY for $${unitCost} (spawning locked on opener)`
          : `ACTION: Click to BUY for $${unitCost} (or drag onto a spawn hex)`
        : activePendingUnlock
          ? "Teched this turn — unlocks for buying next turn"
          : isUnit && activeOwnsUnlocked && canBoardNow && !affordable
            ? `Need $${unitCost} to buy (spendable $${liveSpendable})`
            : null,
      held > 0 ? `${held} held in reinforcements` : null,
      canRightClickUnbuy ? `Right-click to unbuy (${stagedBuys} staged)` : null,
    ].filter((line): line is string => Boolean(line));

    const handleClick = () => {
      if (canTechNow) {
        onGenMove(`tech:${slot.idx}`);
      } else if (canActivateSpecialNow && specActivateMove) {
        onGenMove(specActivateMove.key);
      } else if (buyClickable) {
        onBuyUnit(u);
      }
    };

    const handleKeyDown = (e: ReactKeyboardEvent<SVGGElement>) => {
      if ((e.key === "Enter" || e.key === " ") && interactive) {
        e.preventDefault();
        handleClick();
      }
    };

    const ringStroke = canTechNow
      ? "#34d399"
      : canActivateSpecialNow
        ? "#fbbf24"
        : stagedBuys > 0
          ? "#34d399"
          : activePendingUnlock
            ? "#facc15"
            : null;

    const hexStroke = canTechNow
      ? "#6ee7b7"
      : buyClickable
        ? "#e2e8f0"
        : slot.kind === "special" && specMeta
          ? specMeta.accent
          : "rgba(15,20,28,0.72)";
    const hexStrokeW = canTechNow || buyClickable ? 1.65 : 1.15;

    const drawSpecialContent = (ink: string, cutout: string) =>
      slot.special ? (
        <SpecialTechGlyph kind={slot.special} color={ink} cutout={cutout} scale={glyphScale} y={glyphY} />
      ) : (
        <g>
          <text x={0} y={-3.5} textAnchor="middle" dy="0.35em" fontSize={13.5} fill={ink}>
            {specMeta?.glyph ?? "★"}
          </text>
          <text
            x={0}
            y={9.5}
            textAnchor="middle"
            dy="0.35em"
            fontSize={7.4}
            fontWeight={800}
            fill={ink}
            letterSpacing="0.04em"
          >
            {specMeta?.short ?? slot.ch}
          </text>
        </g>
      );

    return (
      <g
        key={slot.idx}
        transform={`translate(${cx.toFixed(2)},${cy.toFixed(2)})`}
        className={[
          "techline-hex-tile",
          canTechNow ? "techline-hex-tile--techable" : "",
          canActivateSpecialNow ? "techline-hex-tile--special-act" : "",
          buyClickable ? "techline-hex-tile--buyable" : "",
          stagedBuys > 0 ? "techline-hex-tile--staged" : "",
          dimmed ? "techline-hex-tile--dim" : "",
        ]
          .filter(Boolean)
          .join(" ")}
        data-buy-unit={isUnit && activeOwnsUnlocked ? u : undefined}
        data-tech-slot={slot.idx}
        role={interactive ? "button" : undefined}
        tabIndex={interactive ? 0 : undefined}
        aria-label={tooltipLines[0]}
        onClick={handleClick}
        onPointerDown={(e) => {
          if (buyClickable) onDragBuyUnit(u, e);
        }}
        onContextMenu={(e: ReactMouseEvent<SVGGElement>) => {
          if (!canRightClickUnbuy) return;
          e.preventDefault();
          onUnbuyUnit(u);
        }}
        onMouseEnter={() => {
          if (isUnit) onHoverUnit?.(u, activeSide);
        }}
        onMouseLeave={() => {
          if (isUnit) onHoverUnit?.(null);
        }}
        onKeyDown={handleKeyDown}
      >
        <title>{tooltipLines.join("\n")}</title>

        {/* Action / pending / staged outer ring */}
        {ringStroke && (
          <path
            d={outerRingPath}
            fill="none"
            stroke={ringStroke}
            strokeWidth={canTechNow || canActivateSpecialNow ? 2.6 : 1.9}
            strokeDasharray={activePendingUnlock && !canTechNow ? "4 3" : undefined}
            strokeLinejoin="round"
          />
        )}

        {/* Next-march frontier chevrons on outer edge */}
        {slot.is_march_next[0] && (
          <polygon
            points={`${(-tileR - 7).toFixed(1)},-4.5 ${(-tileR - 1.5).toFixed(1)},0 ${(-tileR - 7).toFixed(1)},4.5`}
            fill="#eab308"
            stroke="#0f141c"
            strokeWidth={0.8}
            style={{ pointerEvents: "none" }}
          />
        )}
        {slot.is_march_next[1] && (
          <polygon
            points={`${(tileR + 7).toFixed(1)},-4.5 ${(tileR + 1.5).toFixed(1)},0 ${(tileR + 7).toFixed(1)},4.5`}
            fill="#3b82f6"
            stroke="#0f141c"
            strokeWidth={0.8}
            style={{ pointerEvents: "none" }}
          />
        )}

        <g className="techline-hex-body">
          {bothOwn ? (
            renderSplitHexInterior(
              clipId,
              (ink, cut) =>
                isUnit && def
                  ? renderUnitGlyphNode(u, def, ink, cut, glyphScale, glyphY)
                  : drawSpecialContent(ink, cut),
              hexStroke,
              hexStrokeW,
              showUnitStats && def ? <HexStatsOverlay def={def} tileR={tileR} /> : null,
            )
          ) : (
            <>
              <defs>
                <clipPath id={clipId}>
                  <path d={hexPath} />
                </clipPath>
              </defs>
              <path d={hexPath} fill={tileFill} stroke={hexStroke} strokeWidth={hexStrokeW} strokeLinejoin="round" />
              <g clipPath={`url(#${clipId})`} style={{ pointerEvents: "none" }}>
                {isUnit && def ? (
                  <>
                    <UnitGlyph unit={u} def={def} color={glyphInk} cutout={tileFill} scale={glyphScale} y={glyphY} />
                    {showUnitStats && <HexStatsOverlay def={def} tileR={tileR} />}
                  </>
                ) : (
                  drawSpecialContent(glyphInk, tileFill)
                )}
              </g>
            </>
          )}
        </g>

        {/* Top-center $cost pill for units (green border/text when BUYABLE now!) */}
        {isUnit && unitCost > 0 && !showUnitStats && (
          <g transform={`translate(0,${(-tileR * 0.72).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect
              x={-10.5}
              y={-5.5}
              width={21}
              height={11}
              rx={3.8}
              fill="rgba(15,23,42,0.9)"
              stroke={buyClickable ? "rgba(134,239,172,0.7)" : "rgba(255,255,255,0.14)"}
              strokeWidth={buyClickable ? 0.9 : 0.7}
            />
            <text
              textAnchor="middle"
              dy="0.35em"
              fontSize={7.8}
              fontWeight={800}
              fill={buyClickable ? "#86efac" : "#fde68a"}
              style={{ fontFamily: "var(--font-mono)" }}
            >
              ${unitCost}
            </text>
          </g>
        )}

        {/* Bottom-center explicit action / status pill: +TECH | USE | NEXT | #idx */}
        {canTechNow ? (
          <g transform={`translate(0,${(tileR * 0.72).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-16.5} y={-5.4} width={33} height={10.8} rx={4} fill="#10b981" stroke="#064e3b" strokeWidth={0.8} />
            <text textAnchor="middle" dy="0.35em" fontSize={6.7} fontWeight={900} fill="#042f2e" letterSpacing="0.03em">
              +TECH
            </text>
          </g>
        ) : canActivateSpecialNow ? (
          <g transform={`translate(0,${(tileR * 0.72).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-14} y={-5.4} width={28} height={10.8} rx={4} fill="#f59e0b" stroke="#78350f" strokeWidth={0.8} />
            <text textAnchor="middle" dy="0.35em" fontSize={6.8} fontWeight={900} fill="#1c1917" letterSpacing="0.03em">
              USE
            </text>
          </g>
        ) : activePendingUnlock ? (
          <g transform={`translate(0,${(tileR * 0.72).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-14.5} y={-5.2} width={29} height={10.4} rx={3.5} fill="rgba(250,204,21,0.9)" stroke="#422006" strokeWidth={0.7} />
            <text textAnchor="middle" dy="0.35em" fontSize={6.5} fontWeight={800} fill="#422006" letterSpacing="0.03em">
              NEXT
            </text>
          </g>
        ) : !showUnitStats ? (
          <g transform={`translate(0,${(tileR * 0.73).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-9.5} y={-4.8} width={19} height={9.6} rx={3} fill="rgba(15,23,42,0.8)" />
            <text
              textAnchor="middle"
              dy="0.35em"
              fontSize={6.8}
              fontWeight={700}
              fill="#94a3b8"
              style={{ fontFamily: "var(--font-mono)" }}
            >
              {slot.idx}
            </text>
          </g>
        ) : null}

        {/* Yellow (top-left shoulder) & Blue (top-right shoulder) ownership / credit pips — NEVER covered! */}
        {renderStatusPip(-tileR * 0.62, -tileR * 0.56, 0, yStatus, slot.credits[0])}
        {renderStatusPip(tileR * 0.62, -tileR * 0.56, 1, bStatus, slot.credits[1])}

        {/* Staged +N pill (bottom-left) */}
        {stagedBuys > 0 && (
          <g transform={`translate(${(-tileR * 0.62).toFixed(1)},${(tileR * 0.56).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-9.5} y={-6} width={19} height={12} rx={6} fill="#10b981" stroke="#064e3b" strokeWidth={0.9} />
            <text textAnchor="middle" dy="0.35em" fontSize={7.8} fontWeight={800} fill="#042f2e" style={{ fontFamily: "var(--font-mono)" }}>
              +{stagedBuys}
            </text>
          </g>
        )}

        {/* Held ×N pill (bottom-right) */}
        {held > 0 && (
          <g transform={`translate(${(tileR * 0.62).toFixed(1)},${(tileR * 0.56).toFixed(1)})`} style={{ pointerEvents: "none" }}>
            <rect x={-9.5} y={-6} width={19} height={12} rx={6} fill="#0f172a" stroke="#94a3b8" strokeWidth={0.9} />
            <text textAnchor="middle" dy="0.35em" fontSize={7.6} fontWeight={800} fill="#f8fafc" style={{ fontFamily: "var(--font-mono)" }}>
              ×{held}
            </text>
          </g>
        )}
      </g>
    );
  };

  return (
    <div
      className={`panel-card techline-panel${
        inGeneraling ? (activeSide === 0 ? " techline-panel--yellow" : " techline-panel--blue") : ""
      }`}
    >
      {/* ── Section A: Header, Live Cash/Debt & Generaling Controls ──────── */}
      <div className="techline-header">
        <div className="techline-header-row">
          <span className={`techline-phase-pill ${phaseInfo.cls}`}>
            <span className="seat-dot" style={{ background: SIDE_FILL[activeSide] }} aria-hidden />
            {SIDE_NAME[activeSide]} · {phaseInfo.label}
          </span>
          <span
            className="techline-counts"
            title={`Techline (${tl.len} slots) · Yellow frontier #${tl.march_frontier[0]}, Blue frontier #${tl.march_frontier[1]}`}
          >
            <span className="seat-dot" style={{ background: SIDE_FILL[0] }} aria-hidden />
            <strong>{yellowTeched}</strong>
            <span className="techline-counts-sep">/</span>
            <span className="seat-dot" style={{ background: SIDE_FILL[1] }} aria-hidden />
            <strong>{blueTeched}</strong>
          </span>
        </div>

        <div className="techline-stats-row">
          <span className="techline-stat" title="Tech credits remaining this turn">
            Cr <strong>{tl.credits_left}</strong>
            {tl.free_credit_left && <span className="techline-free-tag">free</span>}
          </span>
          {liveDebtNow > 0 ? (
            <span
              className="techline-stat techline-stat--warn"
              title={`Temporary turn debt: -$${liveDebtNow}. Reconciled at End Turn (payable capacity: $${payableCapacity} from doom rebates & tech refunds).`}
            >
              Debt <strong>−${liveDebtNow}</strong>
              <span className="techline-stat-sub"> (${payableCapacity} pay)</span>
            </span>
          ) : (
            <span
              className="techline-stat"
              title={`Current cash: $${liveCashNow}${payableCapacity > 0 ? ` · Max spendable incl. doom/tech refund credit: $${liveSpendable}` : ""}`}
            >
              Gold <strong>${liveCashNow}</strong>
              {payableCapacity > 0 && (
                <span className="techline-stat-sub"> (max ${liveSpendable})</span>
              )}
            </span>
          )}
          {(matchJson.r_doom_total > 0 || effectiveDoomReq > 0) && liveDebtNow === 0 && (
            <span
              className="techline-stat"
              title={`Doom rebate on board: $${matchJson.r_doom_total}`}
            >
              Doom <strong>${matchJson.r_doom_total}</strong>
            </span>
          )}
          {matchJson.thaumaturgy_penalty > 0 && (
            <span className="techline-stat techline-stat--warn" title="Opponent Thaumaturgy penalty on your EOT income">
              Thau −${matchJson.thaumaturgy_penalty}
            </span>
          )}
          {activeSpecials.map((sp) => (
            <span key={sp} className="badge badge--accent">
              {sp}
            </span>
          ))}
          {tl.must_complete_count > 0 && (
            <span className="badge badge--warn" title="Complete a pre-credited tech before ending your turn">
              Must complete: {tl.must_complete_count}
            </span>
          )}
        </div>

        {/* Stage 0: PickNecro */}
        {pickNecro && (
          <div className="techline-actions techline-actions--necro">
            <span className="techline-actions-label">Choose {SIDE_NAME[activeSide]}&apos;s Necromancer:</span>
            <div className="techline-action-buttons">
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
          </div>
        )}

        {/* Interleaved Generaling Actions (March, Specials) + Clear Legend */}
        {!pickNecro && canBoardNow && (
          <div className="techline-actions">
            {primaryGenMoves.length > 0 && (
              <div className="techline-action-buttons">
                {primaryGenMoves.map((mv) => {
                  const isSpecial = mv.kind === "activate_metamagic" || mv.kind === "activate_thaumaturgy";
                  return (
                    <button
                      key={mv.key}
                      type="button"
                      className={`btn btn--sm${isSpecial ? " techline-btn--special" : ""}`}
                      disabled={!canInteractGen}
                      onClick={() => onGenMove(mv.key)}
                    >
                      {mv.label}
                    </button>
                  );
                })}
              </div>
            )}
            <div className="techline-shop-bar">
              <span className="techline-hint">
                {canInteractGen && techableCount > 0 ? (
                  <>
                    <strong className="techline-hint--gen">+TECH</strong> unowned · <strong>$</strong> owned = buy
                  </>
                ) : (
                  "Click owned hex to buy / drag to spawn"
                )}
              </span>
              {board.spawnLocked && stagedCount > 0 ? (
                <span className="techline-shop-tag techline-shop-tag--ok">opener · {stagedCount} staged</span>
              ) : board.spawnLocked ? (
                <span className="techline-shop-tag">no spawn</span>
              ) : stagedCount > 0 ? (
                <span className="techline-shop-tag techline-shop-tag--ok" title="Right-click a unit hex to unbuy">
                  {stagedCount} staged
                </span>
              ) : null}
            </div>
          </div>
        )}
      </div>

      {/* ── Section B: 2-Column Hexagon-Tiled Zigzag Techline + Shop ─────── */}
      <div className="techline-hex-stage" role="region" aria-label={`${tl.len}-slot Generaling techline and unit shop`}>
        <svg
          className="techline-hex-svg"
          viewBox={`0 0 ${layout.width.toFixed(1)} ${layout.height.toFixed(1)}`}
          preserveAspectRatio="xMidYMin meet"
        >
          {layout.slotCenters.length > 1 && (
            <polyline
              points={zigzagPoints}
              fill="none"
              stroke="rgba(148, 163, 184, 0.22)"
              strokeWidth={2.4}
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeDasharray="4 4"
            />
          )}

          {layout.starterCenters.map((sc) => renderStarterHex(sc.unit, sc.cx, sc.cy))}
          {tl.slots.map((slot, i) => renderSlotHex(slot, i))}
        </svg>
      </div>

      {/* ── Section C: Separate Add Spells & Extra Credit Area ───────────── */}
      <div className="techline-spells-box" aria-label="Add spells and extra tech credits">
        <div className="techline-spells-head">
          <span className="techline-spells-title">✦ Add Spells</span>
          {matchJson.spell_pool && (
            <span className="techline-pool-decks" title="Remaining cards in Yellow / Blue spell decks">
              Decks Y:{matchJson.spell_pool.deck_remaining[0]} · B:{matchJson.spell_pool.deck_remaining[1]}
            </span>
          )}
        </div>

        <button
          type="button"
          className="btn btn--sm techline-btn--credit techline-add-spell-btn"
          disabled={!canInteractGen || !extraCreditStagedPayable}
          onClick={() => {
            if (extraCreditMove && extraCreditStagedPayable) onGenMove(extraCreditMove.key);
          }}
          title={
            extraCreditMove && extraCreditStagedPayable
              ? `${extraCreditMove.label} — adds +1 tech credit and reveals 1 new spell card into the offer row`
              : inGeneraling
                ? `Need $${extraCostDisplay} spendable budget (and an unpicked spell offer) to add a spell & extra credit`
                : "Available before ending your turn"
          }
        >
          <span>
            + Add Spell &amp; Credit (${extraCostDisplay}
            {extraCreditMove?.discounted ? " disc." : ""})
          </span>
          <span className="techline-add-spell-sub">+1 cr · +1 offer</span>
        </button>

        {lastRevealToast && lastRevealToast.cards.length > 0 && (
          <div className="techline-reveal-toast" role="status">
            <span>
              ✦ <strong>Added:</strong> {lastRevealToast.cards.join(", ")}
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

        {matchJson.spell_pool && matchJson.spell_pool.offer_row.length > 0 && (
          <div className="techline-pool-offers" title="Current team spell offer row">
            {matchJson.spell_pool.offer_row.map((o) => (
              <span key={`${o.idx}-${o.id}`} className="techline-offer-chip">
                ✦ {o.display_name || o.name}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
});
