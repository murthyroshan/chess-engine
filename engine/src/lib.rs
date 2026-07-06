//! YourFish chess engine — Rust port of the pure-Python original (../yourfish.py).
//!
//! Faithful 10x12-mailbox port, validated milestone-by-milestone against the
//! captured oracles in ../oracles/*.json (perft ladders, per-term eval,
//! tactics best-moves). Divergences from the Python engine are deliberate,
//! named fixes: in-search repetition/50-move draws, depth-preferred TT,
//! O(1) zobrist unmake, cached king squares.

pub mod board;
pub mod datagen;
pub mod eval;
pub mod movegen;
pub mod nnue;
pub mod search;
pub mod see;
pub mod tt;
pub mod uci;

/// Engine name/version reported over UCI.
pub const NAME: &str = "YourFish-RS 0.1";
