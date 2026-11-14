/**
 * Board size, chosen at build time (2026-11-13): `VITE_MINIONS_N=10 npm run dev` serves the 10×10 board (engine
 * built with the `board10` feature); unset, the 7×7 one. Must match crates/games/minions/src/map.rs.
 */
export const N: number = Number(import.meta.env.VITE_MINIONS_N ?? 7) === 10 ? 10 : 7;
export const CELLS = N * N;
/** map::GRAVEYARD_XY for this size. */
export const GRAVEYARD_XY: [number, number][] =
  N === 10
    ? [[4, 4], [5, 5], [2, 6], [7, 3], [6, 2], [3, 7], [0, 4], [9, 5], [4, 0], [5, 9]]
    : [[1, 4], [5, 2], [4, 1], [2, 5], [0, 3], [6, 3]];
/** map::GRAVEYARDS_TO_WIN. */
export const GRAVEYARDS_TO_WIN = N === 10 ? 8 : 4;
