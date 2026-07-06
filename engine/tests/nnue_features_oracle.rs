//! M7 gate (part 1): HalfKP feature-index parity against
//! ../../oracles/oracles_nnue_features.json — white/black sorted index sets
//! must match exactly on every position. Pure indexing; no weights needed.

use std::collections::HashMap;

use serde::Deserialize;
use yourfish::board::Board;
use yourfish::nnue::get_active_features;

#[derive(Deserialize)]
struct FeatOracle {
    positions: HashMap<String, FeatPosition>,
}

#[derive(Deserialize)]
struct FeatPosition {
    fen: String,
    white: Vec<usize>,
    black: Vec<usize>,
}

#[test]
fn halfkp_feature_indices_match_oracle() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../oracles/oracles_nnue_features.json");
    let data = std::fs::read_to_string(path).expect("oracles_nnue_features.json must exist");
    let oracle: FeatOracle = serde_json::from_str(&data).expect("valid features oracle JSON");

    let mut names: Vec<&String> = oracle.positions.keys().collect();
    names.sort();
    for name in names {
        let pos = &oracle.positions[name];
        let b = Board::from_fen(&pos.fen).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut white = get_active_features(&b, 1);
        let mut black = get_active_features(&b, -1);
        white.sort_unstable();
        black.sort_unstable();
        assert_eq!(white, pos.white, "{name}: white features");
        assert_eq!(black, pos.black, "{name}: black features");
        println!("{name}: {}/{} features OK", white.len(), black.len());
    }
}
