//! M2 gate: per-term eval parity against ../../oracles/oracles_eval.json.
//! Every term AND the total must match exactly on all 9 positions
//! (captured at contempt=50, white-relative, -50 STM penalty folded in).

use std::collections::HashMap;

use serde::Deserialize;
use yourfish::board::Board;
use yourfish::eval::*;

#[derive(Deserialize)]
struct EvalOracle {
    positions: HashMap<String, EvalPosition>,
}

#[derive(Deserialize)]
struct EvalPosition {
    fen: String,
    evaluate: i32,
    material: i32,
    phase: i32,
    king_safety: i32,
    rooks: i32,
    bishops: i32,
    mobility: i32,
    pawns: i32,
    side: i8,
}

#[test]
fn eval_terms_match_oracle_exactly() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../oracles/oracles_eval.json");
    let data = std::fs::read_to_string(path).expect("oracles_eval.json must exist");
    let oracle: EvalOracle = serde_json::from_str(&data).expect("valid eval oracle JSON");

    let mut names: Vec<&String> = oracle.positions.keys().collect();
    names.sort();
    for name in names {
        let pos = &oracle.positions[name];
        let mut b = Board::from_fen(&pos.fen).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(b.side, pos.side, "{name}: side");

        // material = raw piece-value sum over the mailbox (kings included).
        let material: i32 = (20..100)
            .map(|s| piece_value(b.mailbox[s]))
            .sum();
        assert_eq!(material, pos.material, "{name}: material");

        let (pawns, wf, bf) = analyze_pawns(&b);
        assert_eq!(pawns, pos.pawns, "{name}: pawns");
        assert_eq!(get_game_phase(&b), pos.phase, "{name}: phase");
        assert_eq!(evaluate_king_safety(&b, &wf, &bf), pos.king_safety, "{name}: king_safety");
        assert_eq!(evaluate_rooks(&b, &wf, &bf), pos.rooks, "{name}: rooks");
        assert_eq!(evaluate_bishops(&b), pos.bishops, "{name}: bishops");
        assert_eq!(evaluate_mobility(&mut b), pos.mobility, "{name}: mobility");
        assert_eq!(
            evaluate(&mut b, false, DEFAULT_CONTEMPT),
            pos.evaluate,
            "{name}: total evaluate"
        );
        println!("{name}: evaluate={} all terms OK", pos.evaluate);
    }
}
