/** Generaling mode types, stateless `/latapi` JSON helpers, and pure UI helpers.
 *
 *  Matches the backend contract in `crates/games/minions/src/lattice_ui.rs`:
 *  - `POST /latapi/new` (with `generaling=1`, `quick=1`, etc.)
 *  - `POST /latapi/gen_state`
 *  - `POST /latapi/gen_move`
 *  - `POST /latapi/gen_board_apply`
 *  - `POST /latapi/gen_plan`
 *  - `POST /latapi/gen_analyze`
 *  - `POST /latapi/gen_bid`
 *  - `GET/POST /latapi/config`
 */

import { BID_MAX, BID_MIN, DEFAULT_BID, type GoldMode, type LatBidResponse, STANDARD_MAPS_10, clampBid } from "./boardModel";
import { type LegalMoveItem, MAX_SPELLS_WAVE, type NetCapabilities, type StateJson } from "./spells";

// ── Backend Contract Types (§2B / §2C) ───────────────────────────────────────

export type MatchPhase = "generaling" | "spell_reveal" | "board_play" | "between_color";
export type TechSlotKind = "unit" | "special";
export type SpecialTechKind = "copycat" | "metamagic" | "thaumaturgy";

export interface TechSlotJson {
  idx: number;
  pile: "top" | "bottom";
  kind: TechSlotKind;
  unit_id: number | null;
  special: SpecialTechKind | null;
  name: string;
  ch: string;
  cost: number;
  credits: [number, number];
  avail: [boolean, boolean];
  teched: [boolean, boolean];
  pending_unlock: [boolean, boolean];
  can_tech: boolean;
  is_march_next: [boolean, boolean];
}

export type GeneralingMoveKind =
  | "march"
  | "tech"
  | "buy_extra_credit"
  | "activate_metamagic"
  | "activate_thaumaturgy"
  | "end_generaling"
  | "pick_necro";

export interface GeneralingLegalMove {
  key: string;
  kind: GeneralingMoveKind;
  label: string;
  idx?: number;
  slot?: number;
  cost?: number;
  discounted?: boolean;
  draws_spell?: boolean;
  refund?: number;
}

export interface PickNecroMoveJson {
  key: string;
  slot: number;
  name: string;
  label?: string;
}

export interface TechlineJson {
  len: number;
  march_frontier: [number, number];
  avail_this_turn: [number, number];
  teched: [number, number];
  special_owned: [number, number];
  special_used_this_turn: number;
  thaumaturgy_active: [boolean, boolean];
  free_credit_left: boolean;
  extra_credits_bought: number;
  completions_this_turn: number;
  credits_left: number;
  must_complete_count: number;
  extra_credit_cost: number;
  discounted_credit_cost: number;
  completion_refund: number;
  slots: TechSlotJson[];
  legal_moves: GeneralingLegalMove[];
}

export interface SpellPoolOfferItemJson {
  idx: number;
  id: number;
  name: string;
  display_name: string;
  cost: number;
}

export interface SpellPoolJson {
  active_mask: string;
  deck_remaining: [number, number];
  pub_spent_count: [number, number];
  pub_passed_count: [number, number];
  offer_row: SpellPoolOfferItemJson[];
}

export interface MatchJson {
  num_boards: number;
  side: number;
  turn: number;
  turn_cap: number;
  phase: MatchPhase;
  winner: number;
  terminal: boolean;
  money: [number, number];
  scores: [number, number];
  points_to_win: number;
  r_doom_board: number[];
  r_doom_total: number;
  m_eff_rem: number;
  alloc_budget: number;
  cash_now?: number;
  debt_now?: number;
  remaining_doom_rebate?: number;
  gen_refund_avail?: number;
  payable_capacity?: number;
  spendable_budget?: number;
  can_end_turn?: boolean;
  end_turn_blocker?: string | null;
  thaumaturgy_penalty: number;
  necro_pick_pending: [boolean, boolean];
  pick_necro_moves?: PickNecroMoveJson[];
  techline: TechlineJson;
  spell_pool: SpellPoolJson;
}

export interface Stage1CandSummary {
  mv: string | Record<string, unknown>;
  label: string;
  n: number;
  q: number;
  prior: number;
  chosen: boolean;
}

export interface Stage1StepSummary {
  candidates: Stage1CandSummary[];
  chosen: string | Record<string, unknown>;
  chosen_label?: string;
  root_q: number;
  root_v_g1: number;
  root_n: number;
  revealed_cards: string[];
}

export interface GenNewResponse {
  board_n: number;
  seed: number;
  generaling: boolean;
  spells_wave: number;
  match_state: string;
  match_json: MatchJson;
  state: string;
  state_json?: StateJson;
  bid_info?: LatBidResponse | null;
  board_legal_moves?: LegalMoveItem[];
}

export interface GenStateResponse {
  board_n: number;
  match_state: string;
  match_json: MatchJson;
  state: string;
  state_json?: StateJson;
  legal_moves?: LegalMoveItem[];
}

export interface GenStepResult {
  move: string;
  label: string;
  cost_paid: number;
  refund_gained: number;
  used_precredit_discount: boolean;
  completed_slot: number | null;
  revealed_cards: string[];
  ends_generaling: boolean;
}

export interface GenMoveResponse {
  board_n: number;
  match_state: string;
  match_json: MatchJson;
  board_mvs?: string[] | string;
  state: string;
  state_json?: StateJson;
  step_result: GenStepResult;
  board_legal_moves?: LegalMoveItem[];
}

export interface GenBoardTurnDelta {
  buy_spend: number;
  doom_rebate_collected: number;
  adjusted_spend_me: number;
  eot_income_me: number;
  rebate_opp: number;
  d_points_me: number;
  d_points_opp: number;
  offer_pick_slot: number | null;
}

export interface GenBoardApplyMidResponse {
  turn_ended: false;
  match_state: string;
  match_json?: MatchJson;
  board_mvs: string[] | string;
  move_label: string;
  state: string;
  state_json?: StateJson;
  legal_moves: LegalMoveItem[];
  alloc_budget: number;
  doom_rebate_required: number;
}

export interface GenBoardApplyEndResponse {
  turn_ended: true;
  match_state: string;
  match_json: MatchJson;
  move_label: string;
  state: string;
  state_json?: StateJson;
  delta: GenBoardTurnDelta;
  board_legal_moves?: LegalMoveItem[];
}

export type GenBoardApplyResponse = GenBoardApplyMidResponse | GenBoardApplyEndResponse;

export interface GenBoardCandidateSummary {
  label: string;
  n: number;
  q: number | null;
  prior: number | null;
}

export interface GenPlanResponse {
  id: number;
  ms: number;
  stage1_ms: number;
  stage2_ms: number;
  stage1_gen_v: number;
  stage2_board_v: number | null;
  pick_necro: string | null;
  generaling_moves: string[];
  stage1_steps: Stage1StepSummary[];
  board_label: string;
  board_actions: string[] | string[][];
  board_candidates?: GenBoardCandidateSummary[];
  post_match_state: string;
  post_match_json: MatchJson;
  post_board: string;
  post_state_json?: StateJson;
}

export interface GenBidResponse extends LatBidResponse {
  match_state: string;
  match_json: MatchJson;
  state_json?: StateJson;
  money: [number, number];
}

export interface LatConfigResponse {
  board_n?: number;
  can_bid?: boolean;
  bid_min?: number;
  bid_max?: number;
  bid_target?: number;
  spells_wave?: number;
  spells_det_k?: number;
  can_generaling?: boolean;
  default_generaling?: boolean;
  n1_stage1?: number;
  menu_visits?: number;
  generaling?: boolean;
  greedy_techline?: boolean;
  net?: NetCapabilities | null;
}

// ── Stateless POST JSON Transport ────────────────────────────────────────────

export async function postLatApi<T>(
  path: string,
  body: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<T> {
  const url = path.startsWith("/latapi") ? path : `/latapi${path.startsWith("/") ? path : `/${path}`}`;
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
    signal,
  });
  const text = await resp.text();
  let parsed: unknown = null;
  if (text.trim().length > 0) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }
  if (!resp.ok) {
    const errMsg =
      parsed && typeof parsed === "object" && "error" in parsed && typeof (parsed as { error?: unknown }).error === "string"
        ? (parsed as { error: string }).error
        : text.trim() || `HTTP ${resp.status}`;
    throw new Error(errMsg);
  }
  if (parsed === null || typeof parsed !== "object") {
    throw new Error(`Invalid JSON response from ${url}`);
  }
  return parsed as T;
}

// ── Pure Seat & Color Randomization Helpers ──────────────────────────────────

export type ColorAssignmentMode = "random" | "keep" | "swap";

/** 50/50 randomly assigns Yellow (index 0) vs Blue (index 1) between the two selected players. */
export function randomizeSeatColors<T>(
  seats: readonly [T, T],
  rng: () => number = Math.random,
): { seats: [T, T]; swapped: boolean } {
  const swapped = rng() < 0.5;
  return {
    seats: swapped ? [seats[1], seats[0]] : [seats[0], seats[1]],
    swapped,
  };
}

/** Apply `random` / `keep` / `swap` color assignment to the two configured players. */
export function applyColorAssignment<T>(
  seats: readonly [T, T],
  mode: ColorAssignmentMode,
  rng: () => number = Math.random,
): { seats: [T, T]; swapped: boolean } {
  if (mode === "random") return randomizeSeatColors(seats, rng);
  if (mode === "swap") return { seats: [seats[1], seats[0]], swapped: true };
  return { seats: [seats[0], seats[1]], swapped: false };
}

// ── Pure Generaling Move, Slot & Match Helpers ───────────────────────────────

export function normalizeBoardMvs(raw: string | readonly string[] | null | undefined): string[] {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.map((s) => String(s).trim()).filter(Boolean);
  }
  return String(raw)
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

export function needsNecroPick(m: MatchJson | null | undefined): boolean {
  if (!m || m.terminal) return false;
  return Boolean(m.necro_pick_pending?.[m.side]);
}

export function isGeneralingActive(m: MatchJson | null | undefined): boolean {
  if (!m || m.terminal) return false;
  return m.phase === "generaling" || m.phase === "spell_reveal" || needsNecroPick(m);
}

export function isBoardPlayActive(m: MatchJson | null | undefined): boolean {
  if (!m || m.terminal) return false;
  return m.phase === "board_play" && !needsNecroPick(m);
}

export interface SpecialTechMeta {
  title: string;
  short: string;
  glyph: string;
  accent: string;
  desc: string;
}

const SPECIAL_TECH_META: Record<SpecialTechKind, SpecialTechMeta> = {
  copycat: {
    title: "Copycat",
    short: "COPY",
    glyph: "⧉",
    accent: "#38bdf8",
    desc: "Copycat: lets you buy any unit your opponent has teched.",
  },
  metamagic: {
    title: "Metamagic",
    short: "META",
    glyph: "✧",
    accent: "#c084fc",
    desc: "Metamagic: activate during Generaling to gain +1 spell cast/offer advantage this turn.",
  },
  thaumaturgy: {
    title: "Thaumaturgy",
    short: "THAU",
    glyph: "⚡",
    accent: "#f59e0b",
    desc: "Thaumaturgy: activate during Generaling to penalize opponent's EOT income (-$2).",
  },
};

export function specialTechMeta(kind: SpecialTechKind | null | undefined): SpecialTechMeta | null {
  if (!kind) return null;
  return SPECIAL_TECH_META[kind] ?? null;
}

export type SlotSideStatus = "teched" | "avail" | "pending" | "march_next" | "locked";

export function slotStatusForSide(slot: TechSlotJson, side: 0 | 1): SlotSideStatus {
  if (slot.teched[side]) return "teched";
  if (slot.avail[side]) return "avail";
  if (slot.pending_unlock[side]) return "pending";
  if (slot.is_march_next[side]) return "march_next";
  return "locked";
}

export function countTechedSlots(techline: TechlineJson, side: 0 | 1): number {
  let n = 0;
  for (const s of techline.slots) {
    if (s.teched[side]) n++;
  }
  return n;
}

export function countAvailSlots(techline: TechlineJson, side: 0 | 1): number {
  let n = 0;
  for (const s of techline.slots) {
    if (s.avail[side] || s.teched[side]) n++;
  }
  return n;
}

/** Format a Generaling move key + optional label into a concise `MoveList` token prefixed with `⚙`. */
export function formatGeneralingMoveToken(moveKey: string, label?: string | null): string {
  const cleanLabel = label?.trim();
  if (cleanLabel) {
    return cleanLabel.startsWith("⚙") ? cleanLabel : `⚙${cleanLabel}`;
  }
  const k = moveKey.trim().toLowerCase();
  if (k === "march") return "⚙March";
  if (k === "buy_extra_credit") return "⚙+Credit";
  if (k === "activate_metamagic") return "⚙Metamagic";
  if (k === "activate_thaumaturgy") return "⚙Thaumaturgy";
  if (k === "end_generaling") return "⚙End Gen";
  if (k.startsWith("tech:")) return `⚙Tech #${k.slice(5)}`;
  if (k.startsWith("pick_necro:")) return `⚙Necro #${k.slice(11)}`;
  return `⚙${moveKey.trim()}`;
}

/** True when a MoveList / turnLabels token represents a Stage-1 Generaling action. */
export function isGeneralingToken(raw: string): boolean {
  const t = raw.trim();
  if (!t) return false;
  if (t.startsWith("⚙")) return true;
  const low = t.toLowerCase();
  if (
    low === "march" ||
    low.startsWith("march ") ||
    low.startsWith("march#") ||
    low.startsWith("tech ") ||
    low.startsWith("tech:") ||
    low.startsWith("tech #") ||
    low === "buy_extra_credit" ||
    low.startsWith("buy extra credit") ||
    low === "activate_metamagic" ||
    low.startsWith("activate metamagic") ||
    low === "metamagic" ||
    low === "activate_thaumaturgy" ||
    low.startsWith("activate thaumaturgy") ||
    low === "thaumaturgy" ||
    low === "end_generaling" ||
    low === "end generaling"
  ) {
    return true;
  }
  return false;
}

/** Combine Stage-0 `pick_necro`, Stage-1 `generaling_moves`, and Stage-2 `board_label`
 *  into a double-space-separated turn label for `HNode` (`kind: "turn"`) & `MoveList`. */
export function formatGeneralingSummaryLabel(
  pickNecro: string | null | undefined,
  genMoves: readonly string[] | null | undefined,
  boardLabel: string | null | undefined,
): string {
  const parts: string[] = [];
  if (pickNecro && pickNecro.trim()) {
    const p = pickNecro.trim();
    parts.push(p.startsWith("pick ") || p.startsWith("pick_necro ") ? p : `pick ${p}`);
  }
  if (genMoves && genMoves.length > 0) {
    for (const gm of genMoves) {
      const t = gm.trim();
      if (!t || t.toLowerCase() === "end_generaling" || t.toLowerCase() === "end generaling") continue;
      parts.push(formatGeneralingMoveToken(t, t));
    }
  }
  if (boardLabel && boardLabel.trim()) {
    parts.push(boardLabel.trim());
  }
  return parts.join("  ") || "pass";
}

/** Extract a displayable label from a `Stage1StepSummary` or `Stage1CandSummary` `mv` field. */
export function stage1MoveLabel(mv: string | Record<string, unknown>, label?: string): string {
  if (label && label.trim()) return label.trim();
  if (typeof mv === "string") return mv;
  if (mv && typeof mv === "object") {
    const keys = Object.keys(mv);
    if (keys.length === 1) {
      const k = keys[0];
      const v = mv[k];
      return v !== undefined && v !== null ? `${k}(${String(v)})` : k;
    }
  }
  return String(mv);
}

// ── New Game Modal Config & Persistence ──────────────────────────────────────

export type MapChoice = "random_water" | "random_no_water" | "default" | string;
export type ClassicRosterChoice = "classic" | "ordinary" | "random";

export interface NewGameConfig {
  generaling: boolean;
  classicRoster: ClassicRosterChoice;
  colorMode: ColorAssignmentMode;
  mapChoice: MapChoice;
  spellsWave: number;
  spellsDetK: number;
  pointsToWin: number;
  turnCap: number;
  advNecroSel: boolean;
  goldMode: GoldMode;
  fixedBid: number;
  seed: string;
}

export const NEW_GAME_CFG_STORAGE_KEY = "minions.newGameCfg.v1";

export function defaultNewGameConfig(opts?: {
  canGeneraling?: boolean;
  bidAvail?: boolean;
  spellsWave?: number;
  spellsDetK?: number;
}): NewGameConfig {
  const generaling = opts?.canGeneraling ?? true;
  const bidAvail = opts?.bidAvail ?? true;
  return {
    generaling,
    classicRoster: "classic",
    colorMode: "random",
    mapChoice: "random_water",
    spellsWave: opts?.spellsWave ?? MAX_SPELLS_WAVE,
    spellsDetK: opts?.spellsDetK ?? 1,
    pointsToWin: 1,
    turnCap: generaling ? 120 : 0,
    advNecroSel: true,
    goldMode: bidAvail ? "even" : "fixed",
    fixedBid: DEFAULT_BID,
    seed: "",
  };
}

export function sanitizeNewGameConfig(raw: Partial<NewGameConfig> | null | undefined, fallback: NewGameConfig): NewGameConfig {
  if (!raw || typeof raw !== "object") return { ...fallback };
  const colorMode: ColorAssignmentMode =
    raw.colorMode === "random" || raw.colorMode === "keep" || raw.colorMode === "swap"
      ? raw.colorMode
      : fallback.colorMode;
  const classicRoster: ClassicRosterChoice =
    raw.classicRoster === "classic" || raw.classicRoster === "ordinary" || raw.classicRoster === "random"
      ? raw.classicRoster
      : fallback.classicRoster;
  const validStandardIds = new Set(STANDARD_MAPS_10.map((m) => m.id));
  const mapChoice: MapChoice =
    typeof raw.mapChoice === "string" &&
    (raw.mapChoice === "random_water" ||
      raw.mapChoice === "random_no_water" ||
      raw.mapChoice === "default" ||
      validStandardIds.has(raw.mapChoice))
      ? raw.mapChoice
      : fallback.mapChoice;
  const spellsWave =
    typeof raw.spellsWave === "number" && Number.isInteger(raw.spellsWave) && raw.spellsWave >= 0 && raw.spellsWave <= MAX_SPELLS_WAVE
      ? raw.spellsWave
      : fallback.spellsWave;
  const spellsDetK =
    typeof raw.spellsDetK === "number" && Number.isInteger(raw.spellsDetK) && raw.spellsDetK >= 1 && raw.spellsDetK <= 64
      ? raw.spellsDetK
      : fallback.spellsDetK;
  const pointsToWin =
    typeof raw.pointsToWin === "number" && Number.isInteger(raw.pointsToWin) && raw.pointsToWin >= 1 && raw.pointsToWin <= 5
      ? raw.pointsToWin
      : fallback.pointsToWin;
  const turnCap =
    typeof raw.turnCap === "number" && Number.isInteger(raw.turnCap) && raw.turnCap >= 0 && raw.turnCap <= 999
      ? raw.turnCap
      : fallback.turnCap;
  const goldMode: GoldMode =
    raw.goldMode === "fixed" || raw.goldMode === "even" || raw.goldMode === "auction"
      ? raw.goldMode
      : fallback.goldMode;
  const fixedBid =
    typeof raw.fixedBid === "number" && Number.isFinite(raw.fixedBid)
      ? Math.round(clampBid(raw.fixedBid, BID_MIN, BID_MAX))
      : fallback.fixedBid;
  return {
    generaling: typeof raw.generaling === "boolean" ? raw.generaling : fallback.generaling,
    classicRoster,
    colorMode,
    mapChoice,
    spellsWave,
    spellsDetK,
    pointsToWin,
    turnCap,
    advNecroSel: typeof raw.advNecroSel === "boolean" ? raw.advNecroSel : fallback.advNecroSel,
    goldMode,
    fixedBid,
    seed: typeof raw.seed === "string" ? raw.seed : "",
  };
}

export function loadNewGameConfig(fallback: NewGameConfig): NewGameConfig {
  try {
    const raw = localStorage.getItem(NEW_GAME_CFG_STORAGE_KEY);
    if (!raw) return { ...fallback };
    return sanitizeNewGameConfig(JSON.parse(raw) as Partial<NewGameConfig>, fallback);
  } catch {
    return { ...fallback };
  }
}

export function saveNewGameConfig(cfg: NewGameConfig): void {
  try {
    // Don't persist one-off custom seed strings across sessions.
    const { seed: _seed, ...rest } = cfg;
    localStorage.setItem(NEW_GAME_CFG_STORAGE_KEY, JSON.stringify({ ...rest, seed: "" }));
  } catch {
    /* ignore storage errors */
  }
}

/** Compact active-settings summary chip for the slim top bar (e.g. `Gen · W6 · 1pt · Even`). */
export function summarizeActiveSettings(opts: {
  generaling: boolean;
  spellsWave: number;
  pointsToWin: number;
  turnCap: number;
  goldLabel?: string | null;
}): string {
  const parts: string[] = [];
  parts.push(opts.generaling ? "Gen" : "Classic");
  if (opts.spellsWave > 0) parts.push(`W${opts.spellsWave}`);
  if (opts.pointsToWin > 1) parts.push(`${opts.pointsToWin}pt`);
  if (opts.turnCap > 0) parts.push(`${opts.turnCap}t`);
  if (opts.goldLabel) parts.push(opts.goldLabel);
  return parts.join(" · ");
}

export interface HexZigzagLayout {
  r: number;
  gap: number;
  stepX: number;
  stepY: number;
  col0X: number;
  baseY: number;
  width: number;
  height: number;
  starterCenters: Array<{ unit: number; cx: number; cy: number }>;
  slotCenters: Array<{ cx: number; cy: number }>;
}

/** Exact isometric 2-column flat-top hexagon tiling for `numSlots` zigzag entries
 *  (even indices on the left column, odd indices staggered +0.5*stepY on the right),
 *  with `starterUnits` (e.g. Zombie) nestled seamlessly into the top of the honeycomb. */
export function computeHexZigzagLayout(
  numSlots: number,
  starterUnits: readonly number[],
  r = 30,
  gap = 4,
): HexZigzagLayout {
  const sqrt3 = Math.sqrt(3);
  const hexH = sqrt3 * r;
  const stepY = hexH + gap;
  const stepX = stepY * (sqrt3 / 2);
  const padX = 16;
  const padY = 14;
  const col0X = padX + r;

  const extraRowsAbove =
    starterUnits.length === 0 ? 0 : starterUnits.length === 1 ? 0.5 : Math.ceil(starterUnits.length / 2);
  const baseY = padY + hexH / 2 + extraRowsAbove * stepY;

  const starterCenters = starterUnits.map((unit, i) => {
    if (starterUnits.length === 1) {
      return { unit, cx: col0X + stepX, cy: baseY - 0.5 * stepY };
    }
    const rev = starterUnits.length - 1 - i;
    const col = rev % 2 === 0 ? 1 : 0;
    const rowUp = Math.floor(rev / 2);
    const cy = baseY - (col === 1 ? rowUp + 0.5 : rowUp + 1) * stepY;
    return { unit, cx: col0X + col * stepX, cy };
  });

  const slotCenters: Array<{ cx: number; cy: number }> = [];
  for (let i = 0; i < numSlots; i++) {
    const col = i % 2;
    const row = Math.floor(i / 2);
    slotCenters.push({
      cx: col0X + col * stepX,
      cy: baseY + (row + (col === 1 ? 0.5 : 0)) * stepY,
    });
  }

  const allYs = [...starterCenters.map((s) => s.cy), ...slotCenters.map((s) => s.cy)];
  const maxY = allYs.length > 0 ? Math.max(...allYs) : baseY;
  const width = padX * 2 + 2 * r + stepX;
  const height = maxY + hexH / 2 + padY;

  return { r, gap, stepX, stepY, col0X, baseY, width, height, starterCenters, slotCenters };
}
