//! Chess768 feature-index parity — no external oracle needed. A perspective
//! net's defining property: a position and its color-swapped vertical mirror
//! must produce IDENTICAL feature sets across swapped perspectives. We also
//! spot-check a few known indices and the piece-count invariant. Pure indexing;
//! no weights.

use yourfish::board::Board;
use yourfish::nnue::{get_active_features, HIDDEN, INPUT_SIZE};

/// Color-swap + vertical-flip the board part of a FEN (side to move flipped,
/// castling/ep dropped — we only test piece placement features).
fn mirror_fen(fen: &str) -> String {
    let mut parts = fen.split_whitespace();
    let board = parts.next().unwrap();
    let side = parts.next().unwrap_or("w");
    let mirrored_board: Vec<String> = board
        .split('/')
        .rev()
        .map(|rank| {
            rank.chars()
                .map(|c| {
                    if c.is_ascii_uppercase() {
                        c.to_ascii_lowercase()
                    } else if c.is_ascii_lowercase() {
                        c.to_ascii_uppercase()
                    } else {
                        c
                    }
                })
                .collect()
        })
        .collect();
    let new_side = if side == "w" { "b" } else { "w" };
    format!("{} {} - - 0 1", mirrored_board.join("/"), new_side)
}

fn sorted_feats(fen: &str, persp: i8) -> Vec<usize> {
    let b = Board::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
    let mut f = get_active_features(&b, persp);
    f.sort_unstable();
    f
}

#[test]
fn perspective_mirror_invariance() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 w - - 0 1",
    ];
    for fen in fens {
        let m = mirror_fen(fen);
        // orig white perspective == mirror black perspective, and vice versa.
        assert_eq!(
            sorted_feats(fen, 1),
            sorted_feats(&m, -1),
            "white/black perspective mismatch for {fen} vs mirror {m}"
        );
        assert_eq!(
            sorted_feats(fen, -1),
            sorted_feats(&m, 1),
            "black/white perspective mismatch for {fen}"
        );
        // Every index in range, no feature depends on king square existence.
        for idx in sorted_feats(fen, 1) {
            assert!(idx < INPUT_SIZE, "{fen}: feature {idx} out of range");
        }
        println!("{fen}: {} features per side OK", sorted_feats(fen, 1).len());
    }
}

#[test]
fn startpos_counts_and_known_indices() {
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    assert_eq!(sorted_feats(start, 1).len(), 32, "startpos has 32 pieces");
    assert_eq!(sorted_feats(start, -1).len(), 32);

    // White king on e1 from white's perspective: channel K=5, sq(e1)=4 -> 324.
    let ke1 = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let wf = get_active_features(&ke1, 1);
    assert!(wf.contains(&(5 * 64 + 4)), "white king e1 -> 324 from white persp");
    // The enemy (black) king on e8=60 from white's perspective: channel 11, sq 60.
    assert!(wf.contains(&(11 * 64 + 60)), "black king e8 -> enemy channel from white persp");

    // Sanity that HIDDEN is the compiled width the loader will demand.
    assert_eq!(HIDDEN, 256);
}
