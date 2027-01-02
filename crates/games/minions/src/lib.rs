//! Simplified Minions: the board fight from Matir03/minions, on one 10×10 hex
//! board, with the first four techline units permanently unlocked and no
//! techline, no generaling, and no board points.
//!
//! [`game`] has the rules and the scope of the simplification, [`units`] the
//! stat block, [`map`] the hex geometry and the ten graveyards, and [`solver`]
//! the greedy stand-in mover the UI plays against until there is a net.
//!
//! [`turn`] is the flat whole-turn action space the learning stack searches over
//! — a [`TurnSpec`] declares where every unit goes, what happens to every enemy
//! and what is spawned where, and [`realize`] compiles that into a legal
//! sequence of [`MinionsMove`]s. [`bitboard`] is the `u128` hex board it uses.
#![recursion_limit = "256"]

// The engine binary's allocator (main.rs) for the lib's tests too, so CPU benches measure what runs.
#[cfg(all(test, feature = "mimalloc"))]
#[global_allocator]
static TEST_GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod arena;
pub mod assign;
pub mod bfs;
pub mod bitboard;
pub mod cdf;
pub mod cgt;
pub mod cheap;
pub mod clock;
pub(crate) mod combine;
pub mod direct_spell_dp;
pub mod eval;
pub mod game;
pub mod genpos;
pub mod latgen;
pub mod lattice;
pub mod legal;
pub mod lattice_ort;
pub mod lattice_ui;
pub mod lview;
pub mod map;
pub mod multiboard;
pub mod net;
pub mod net_seat;
pub mod nnue;
pub mod nnue8;
pub mod ort_net;
pub mod pcb;
pub mod pickbench;
pub mod post_cat3;
pub mod randwiden;
pub mod sampler;
pub mod sat;
pub mod search_config;
pub mod selfplay;
pub mod solver;
pub mod spells;
pub mod steps;
pub mod steps_analysis;
pub mod stepsp;
pub mod sweep;
pub mod t2nnue;
pub mod t2route;
pub mod tally;
pub mod techline;
pub mod terrain_solve;
pub mod tier1;
pub mod tree_save;
pub mod tree_serve;
pub mod turn;
pub mod two_tier;
pub mod units;

pub use game::{Minions, MinionsMove, MinionsState};
pub use turn::{realize, MinionsTurns, Realized, TurnSpec};
pub use units::Unit;
