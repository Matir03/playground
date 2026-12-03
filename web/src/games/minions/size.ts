/**
 * Default board size, chosen at build time (2026-11-13): `VITE_MINIONS_N=10 npm run dev` defaults to the 10×10 board
 * (engine built with the `board10` feature); unset, the 7×7 one.
 *
 * Backwards-compatibility shim: positions now carry their own size (see `boardModel.ts`, which detects it from the
 * payload length), so new code should use `getBoardSpec(d.n)` and per-board `d.graveyardCells`/`d.isGraveyard`
 * rather than module-level constants.
 */
import { type BoardSize, getBoardSpec } from "./boardModel";

const envN = Number(import.meta.env?.VITE_MINIONS_N ?? 7);
export const DEFAULT_N: BoardSize = envN === 10 ? 10 : 7;
export const N: BoardSize = DEFAULT_N;
const SPEC = getBoardSpec(DEFAULT_N);
export const CELLS = SPEC.cells;
/** map::GRAVEYARDS_TO_WIN. */
export const GRAVEYARDS_TO_WIN = SPEC.graveyardsToWin;
