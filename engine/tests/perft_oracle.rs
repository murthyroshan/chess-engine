//! M1 gate: perft parity against ../../oracles/oracles_perft.json.
//!
//! `cargo test`                         -> shallow ladder (fast, runs in debug;
//!                                         debug_asserts also validate zobrist)
//! `cargo test --release -- --ignored`  -> FULL canonical ladders, all 6
//!                                         positions (startpos d6 = 119M nodes)
//! plus divide parity at each position's python_verified_depth.

use std::collections::HashMap;

use serde::Deserialize;
use yourfish::board::Board;
use yourfish::movegen::{divide, perft};

#[derive(Deserialize)]
struct PerftOracle {
    positions: HashMap<String, PerftPosition>,
}

#[derive(Deserialize)]
struct PerftPosition {
    fen: String,
    canonical: HashMap<String, u64>,
    python_verified_depth: u32,
    divide: HashMap<String, u64>,
}

fn load_oracle() -> PerftOracle {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../oracles/oracles_perft.json");
    let data = std::fs::read_to_string(path).expect("oracles_perft.json must exist");
    serde_json::from_str(&data).expect("valid perft oracle JSON")
}

/// Ladder rungs at or under this node count run in the default (debug) pass.
const SHALLOW_NODE_LIMIT: u64 = 200_000;

fn run_ladder(shallow_only: bool) {
    let oracle = load_oracle();
    let mut names: Vec<&String> = oracle.positions.keys().collect();
    names.sort();
    for name in names {
        let pos = &oracle.positions[name];
        let mut board = Board::from_fen(&pos.fen)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut depths: Vec<u32> = pos.canonical.keys().map(|d| d.parse().unwrap()).collect();
        depths.sort();
        for depth in depths {
            let expected = pos.canonical[&depth.to_string()];
            if shallow_only && expected > SHALLOW_NODE_LIMIT {
                continue;
            }
            let got = perft(&mut board, depth);
            assert_eq!(
                got, expected,
                "PERFT MISMATCH {name} depth {depth}: got {got}, canonical {expected}\n\
                 fen: {}\ndebug with: yourfish divide {depth} \"{}\"",
                pos.fen, pos.fen
            );
            println!("{name} d{depth}: {got} OK");
        }
    }
}

#[test]
fn perft_shallow_matches_canonical() {
    run_ladder(true);
}

#[test]
#[ignore = "full canonical ladders (100M+ nodes) — run with --release -- --ignored"]
fn perft_full_matches_canonical() {
    run_ladder(false);
}

#[test]
#[ignore = "divide parity at python_verified_depth — run with --release -- --ignored"]
fn divide_matches_oracle() {
    let oracle = load_oracle();
    for (name, pos) in &oracle.positions {
        let mut board = Board::from_fen(&pos.fen).unwrap();
        let got: HashMap<String, u64> =
            divide(&mut board, pos.python_verified_depth).into_iter().collect();
        assert_eq!(
            got.len(),
            pos.divide.len(),
            "{name}: root move count differs (got {}, oracle {})",
            got.len(),
            pos.divide.len()
        );
        for (mv, &n) in &pos.divide {
            assert_eq!(
                got.get(mv), Some(&n),
                "{name}: divide mismatch on root move {mv} (oracle {n}, got {:?})",
                got.get(mv)
            );
        }
        println!("{name} divide d{}: {} root moves OK", pos.python_verified_depth, got.len());
    }
}
