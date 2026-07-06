//! Move generation: pseudo-legal generators per piece, attack detection,
//! make/filter legality, perft/divide. Verbatim port of yourfish.py 236-377.
//! Move ordering within the generated list intentionally matches Python's
//! generation order (square scan 20..100, per-piece dispatch) so downstream
//! search behavior stays comparable.

use crate::board::*;

pub const BISHOP_DIRS: [i32; 4] = [-11, -9, 9, 11];
pub const ROOK_DIRS: [i32; 4] = [-10, -1, 1, 10];
pub const QUEEN_DIRS: [i32; 8] = [-11, -10, -9, -1, 1, 9, 10, 11];
pub const KNIGHT_DIRS: [i32; 8] = [-21, -19, -12, -8, 8, 12, 19, 21];
pub const KING_DIRS: [i32; 8] = [-11, -10, -9, -1, 1, 9, 10, 11];

#[inline(always)]
fn opposite_colors(a: i8, b: i8) -> bool {
    (a > 0) != (b > 0)
}

/// Pseudo-legal moves for the side to move, in Python generation order.
pub fn generate_moves(board: &Board) -> Vec<Move> {
    let mut moves = Vec::with_capacity(64);
    let side = board.side;
    for square in 20..100usize {
        let piece = board.mailbox[square];
        if piece == OFF_BOARD || piece == EMPTY {
            continue;
        }
        if (piece > 0) != (side > 0) {
            continue;
        }
        match piece.abs() {
            p if p == WP => gen_pawn_moves(board, square, piece, &mut moves),
            p if p == WN => gen_step_moves(board, square, piece, &KNIGHT_DIRS, &mut moves),
            p if p == WB => gen_sliding_moves(board, square, piece, &BISHOP_DIRS, &mut moves),
            p if p == WR => gen_sliding_moves(board, square, piece, &ROOK_DIRS, &mut moves),
            p if p == WQ => gen_sliding_moves(board, square, piece, &QUEEN_DIRS, &mut moves),
            _ => gen_king_moves(board, square, piece, &mut moves),
        }
    }
    moves
}

fn gen_pawn_moves(board: &Board, square: usize, piece: i8, moves: &mut Vec<Move>) {
    let mb = &board.mailbox;
    let direction: i32 = if piece == WP { -10 } else { 10 };
    let start_rank = if piece == WP { 2 } else { 7 };
    let promote_rank = if piece == WP { 8 } else { 1 };
    let promos: [i8; 4] = if piece == WP { [WQ, WR, WB, WN] } else { [BQ, BR, BB, BN] };
    let rank = rank_of(square);

    let target = (square as i32 + direction) as usize;
    if mb[target] == EMPTY {
        if rank_of(target) == promote_rank {
            for promo in promos {
                moves.push(Move { promotion: promo, ..Move::new(square, target, piece) });
            }
        } else {
            moves.push(Move::new(square, target, piece));
            if rank == start_rank {
                let t2 = (square as i32 + 2 * direction) as usize;
                if mb[t2] == EMPTY {
                    moves.push(Move::new(square, t2, piece));
                }
            }
        }
    }
    for cap_dir in [direction - 1, direction + 1] {
        let cap_sq = (square as i32 + cap_dir) as usize;
        let dest = mb[cap_sq];
        if dest == OFF_BOARD {
            continue;
        }
        if dest != EMPTY && opposite_colors(dest, piece) {
            if rank_of(cap_sq) == promote_rank {
                for promo in promos {
                    moves.push(Move {
                        captured: dest,
                        promotion: promo,
                        ..Move::new(square, cap_sq, piece)
                    });
                }
            } else {
                moves.push(Move { captured: dest, ..Move::new(square, cap_sq, piece) });
            }
        } else if Some(cap_sq as u8) == board.ep_square {
            moves.push(Move {
                captured: -piece,
                is_en_passant: true,
                ..Move::new(square, cap_sq, piece)
            });
        }
    }
}

/// Knights and (non-castling) king steps share this shape.
fn gen_step_moves(board: &Board, square: usize, piece: i8, dirs: &[i32], moves: &mut Vec<Move>) {
    let mb = &board.mailbox;
    for &d in dirs {
        let target = (square as i32 + d) as usize;
        let dest = mb[target];
        if dest == OFF_BOARD {
            continue;
        }
        if dest == EMPTY {
            moves.push(Move::new(square, target, piece));
        } else if opposite_colors(dest, piece) {
            moves.push(Move { captured: dest, ..Move::new(square, target, piece) });
        }
    }
}

fn gen_sliding_moves(board: &Board, square: usize, piece: i8, dirs: &[i32], moves: &mut Vec<Move>) {
    let mb = &board.mailbox;
    for &d in dirs {
        let mut target = (square as i32 + d) as usize;
        loop {
            let dest = mb[target];
            if dest == OFF_BOARD {
                break;
            }
            if dest == EMPTY {
                moves.push(Move::new(square, target, piece));
                target = (target as i32 + d) as usize;
            } else if opposite_colors(dest, piece) {
                moves.push(Move { captured: dest, ..Move::new(square, target, piece) });
                break;
            } else {
                break;
            }
        }
    }
}

fn gen_king_moves(board: &Board, square: usize, piece: i8, moves: &mut Vec<Move>) {
    gen_step_moves(board, square, piece, &KING_DIRS, moves);
    let mb = &board.mailbox;
    if piece == WK && square == sq(1, 4) {
        if board.castling[0]
            && mb[sq(1, 5)] == EMPTY
            && mb[sq(1, 6)] == EMPTY
            && !is_square_attacked(board, sq(1, 4), -1)
            && !is_square_attacked(board, sq(1, 5), -1)
            && !is_square_attacked(board, sq(1, 6), -1)
        {
            moves.push(Move { is_castling: true, ..Move::new(sq(1, 4), sq(1, 6), piece) });
        }
        if board.castling[1]
            && mb[sq(1, 3)] == EMPTY
            && mb[sq(1, 2)] == EMPTY
            && mb[sq(1, 1)] == EMPTY
            && !is_square_attacked(board, sq(1, 4), -1)
            && !is_square_attacked(board, sq(1, 3), -1)
            && !is_square_attacked(board, sq(1, 2), -1)
        {
            moves.push(Move { is_castling: true, ..Move::new(sq(1, 4), sq(1, 2), piece) });
        }
    } else if piece == BK && square == sq(8, 4) {
        if board.castling[2]
            && mb[sq(8, 5)] == EMPTY
            && mb[sq(8, 6)] == EMPTY
            && !is_square_attacked(board, sq(8, 4), 1)
            && !is_square_attacked(board, sq(8, 5), 1)
            && !is_square_attacked(board, sq(8, 6), 1)
        {
            moves.push(Move { is_castling: true, ..Move::new(sq(8, 4), sq(8, 6), piece) });
        }
        if board.castling[3]
            && mb[sq(8, 3)] == EMPTY
            && mb[sq(8, 2)] == EMPTY
            && mb[sq(8, 1)] == EMPTY
            && !is_square_attacked(board, sq(8, 4), 1)
            && !is_square_attacked(board, sq(8, 3), 1)
            && !is_square_attacked(board, sq(8, 2), 1)
        {
            moves.push(Move { is_castling: true, ..Move::new(sq(8, 4), sq(8, 2), piece) });
        }
    }
}

/// Is `square` attacked by any piece of `by_side`? (port of yourfish.py 333-360)
pub fn is_square_attacked(board: &Board, square: usize, by_side: i8) -> bool {
    let mb = &board.mailbox;
    let sq_i = square as i32;

    let pawn = if by_side == 1 { WP } else { BP };
    let pawn_dirs: [i32; 2] = if by_side == 1 { [9, 11] } else { [-9, -11] };
    for d in pawn_dirs {
        if mb[(sq_i + d) as usize] == pawn {
            return true;
        }
    }
    let knight = if by_side == 1 { WN } else { BN };
    for d in KNIGHT_DIRS {
        if mb[(sq_i + d) as usize] == knight {
            return true;
        }
    }
    let bishop = if by_side == 1 { WB } else { BB };
    let queen = if by_side == 1 { WQ } else { BQ };
    for d in BISHOP_DIRS {
        let mut target = sq_i + d;
        loop {
            let dest = mb[target as usize];
            if dest == bishop || dest == queen {
                return true;
            }
            if dest != EMPTY {
                break;
            }
            target += d;
        }
    }
    let rook = if by_side == 1 { WR } else { BR };
    for d in ROOK_DIRS {
        let mut target = sq_i + d;
        loop {
            let dest = mb[target as usize];
            if dest == rook || dest == queen {
                return true;
            }
            if dest != EMPTY {
                break;
            }
            target += d;
        }
    }
    let king = if by_side == 1 { WK } else { BK };
    for d in KING_DIRS {
        if mb[(sq_i + d) as usize] == king {
            return true;
        }
    }
    false
}

/// Is `color`'s king in check? Uses the cached king square (Python re-scans).
pub fn is_in_check(board: &Board, color: i8) -> bool {
    let ks = board.king_sq[if color == 1 { 0 } else { 1 }] as usize;
    if ks == 0 {
        return false; // no king on the board is not "in check" (Python parity)
    }
    is_square_attacked(board, ks, -color)
}

/// Fully legal moves: pseudo-legal filtered by make/in-check/unmake.
pub fn legal_moves(board: &mut Board) -> Vec<Move> {
    let side = board.side;
    generate_moves(board)
        .into_iter()
        .filter(|&m| {
            let u = board.make_move(m);
            let ok = !is_in_check(board, side);
            board.unmake_move(m, u);
            ok
        })
        .collect()
}

// ------------------------------------------------------------------ perft ---

pub fn perft(board: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let side = board.side;
    let mut nodes = 0;
    for m in generate_moves(board) {
        let u = board.make_move(m);
        if !is_in_check(board, side) {
            nodes += if depth == 1 { 1 } else { perft(board, depth - 1) };
        }
        board.unmake_move(m, u);
    }
    nodes
}

/// Per-root-move node counts at `depth` — the debugging companion to perft,
/// diffable against the oracle's "divide" dict.
pub fn divide(board: &mut Board, depth: u32) -> Vec<(String, u64)> {
    let side = board.side;
    let mut out = Vec::new();
    for m in generate_moves(board) {
        let u = board.make_move(m);
        if !is_in_check(board, side) {
            let n = if depth <= 1 { 1 } else { perft(board, depth - 1) };
            out.push((m.uci(), n));
        }
        board.unmake_move(m, u);
    }
    out
}

// ------------------------------------------------------------------ tests ---

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_has_20_moves() {
        let mut b = Board::startpos();
        assert_eq!(legal_moves(&mut b).len(), 20);
    }

    #[test]
    fn checkmate_has_no_legal_moves() {
        // Fool's mate final position, white to move... actually use back-rank mate:
        let mut b = Board::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1").unwrap();
        // not mate: black has moves
        assert!(!legal_moves(&mut b).is_empty());
        let mut mate = Board::from_fen("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1").unwrap();
        assert!(is_in_check(&mate, -1));
        assert!(legal_moves(&mut mate).is_empty());
    }

    #[test]
    fn en_passant_capture_works() {
        let mut b = Board::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2").unwrap();
        let moves = legal_moves(&mut b);
        let ep: Vec<_> = moves.iter().filter(|m| m.is_en_passant).collect();
        assert_eq!(ep.len(), 1);
        assert_eq!(ep[0].uci(), "e5d6");
        let m = *ep[0];
        let u = b.make_move(m);
        assert_eq!(b.mailbox[sq(5, 3)], EMPTY); // captured pawn removed from d5
        b.unmake_move(m, u);
        assert_eq!(b.mailbox[sq(5, 3)], BP);
    }

    #[test]
    fn promotion_generates_four_pieces() {
        let mut b = Board::from_fen("8/P3k3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let moves = legal_moves(&mut b);
        let promos: Vec<_> = moves.iter().filter(|m| m.promotion != EMPTY).collect();
        assert_eq!(promos.len(), 4);
        let ucis: Vec<String> = promos.iter().map(|m| m.uci()).collect();
        for want in ["a7a8q", "a7a8r", "a7a8b", "a7a8n"] {
            assert!(ucis.contains(&want.to_string()), "missing {want}");
        }
    }

    #[test]
    fn castling_through_check_is_forbidden() {
        // Black rook on f8 attacks f1 -> white cannot castle kingside; queenside ok.
        let mut b = Board::from_fen("5rk1/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        let ucis: Vec<String> = legal_moves(&mut b).iter().map(|m| m.uci()).collect();
        assert!(!ucis.contains(&"e1g1".to_string()));
        assert!(ucis.contains(&"e1c1".to_string()));
    }
}
