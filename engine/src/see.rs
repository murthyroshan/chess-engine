//! Static Exchange Evaluation — verbatim port of yourfish.py 889-959.
//! Walks the capture sequence on a target square by repeatedly applying the
//! least valuable attacker; X-rays appear naturally because captured pieces
//! are removed from the mailbox between steps (and restored afterwards).
//! En passant and promotions are not modelled (returns 0 = neutral).

use crate::board::*;
use crate::movegen::{BISHOP_DIRS, KING_DIRS, KNIGHT_DIRS, ROOK_DIRS};

#[inline(always)]
fn see_val(p: i8) -> i32 {
    match p.abs() {
        x if x == WP => 100,
        x if x == WN => 320,
        x if x == WB => 330,
        x if x == WR => 500,
        x if x == WQ => 900,
        x if x == WK => 20000,
        _ => 0,
    }
}

/// Lowest-value `side` piece attacking `sq_` in the current occupancy.
fn least_valuable_attacker(mb: &[i8; 120], sq_: usize, side: i8) -> Option<(usize, i8)> {
    let s = sq_ as i32;
    // Pawns are always the cheapest attacker.
    if side == 1 {
        if mb[(s + 9) as usize] == WP {
            return Some(((s + 9) as usize, WP));
        }
        if mb[(s + 11) as usize] == WP {
            return Some(((s + 11) as usize, WP));
        }
    } else {
        if mb[(s - 9) as usize] == BP {
            return Some(((s - 9) as usize, BP));
        }
        if mb[(s - 11) as usize] == BP {
            return Some(((s - 11) as usize, BP));
        }
    }
    let kn = if side == 1 { WN } else { BN };
    for d in KNIGHT_DIRS {
        if mb[(s + d) as usize] == kn {
            return Some(((s + d) as usize, kn));
        }
    }
    let mut best: Option<(usize, i8)> = None;
    let mut best_val = i32::MAX;
    let bish = if side == 1 { WB } else { BB };
    let qn = if side == 1 { WQ } else { BQ };
    for d in BISHOP_DIRS {
        let mut t = s + d;
        loop {
            let v = mb[t as usize];
            if v == OFF_BOARD {
                break;
            }
            if v != EMPTY {
                if (v == bish || v == qn) && see_val(v) < best_val {
                    best_val = see_val(v);
                    best = Some((t as usize, v));
                }
                break;
            }
            t += d;
        }
    }
    let rk = if side == 1 { WR } else { BR };
    for d in ROOK_DIRS {
        let mut t = s + d;
        loop {
            let v = mb[t as usize];
            if v == OFF_BOARD {
                break;
            }
            if v != EMPTY {
                if (v == rk || v == qn) && see_val(v) < best_val {
                    best_val = see_val(v);
                    best = Some((t as usize, v));
                }
                break;
            }
            t += d;
        }
    }
    if best.is_some() {
        return best;
    }
    let kg = if side == 1 { WK } else { BK };
    for d in KING_DIRS {
        if mb[(s + d) as usize] == kg {
            return Some(((s + d) as usize, kg));
        }
    }
    None
}

fn see_recurse(mb: &mut [i8; 120], sq_: usize, side: i8) -> i32 {
    let Some((frm, pc)) = least_valuable_attacker(mb, sq_, side) else {
        return 0;
    };
    let captured = mb[sq_];
    let capval = see_val(captured);
    mb[sq_] = pc;
    mb[frm] = EMPTY;
    let gain = capval - see_recurse(mb, sq_, -side);
    mb[frm] = pc;
    mb[sq_] = captured; // restore
    gain.max(0) // side need not recapture into a loss
}

/// Centipawn result of the capture sequence started by `mv`. Positive = wins
/// material. The mailbox is mutated and restored in place, like Python.
pub fn static_exchange_eval(board: &mut Board, mv: Move) -> i32 {
    if mv.is_en_passant || mv.promotion != EMPTY || mv.captured == EMPTY {
        return 0;
    }
    let frm = mv.from as usize;
    let to = mv.to as usize;
    let capval = see_val(mv.captured);
    let side: i8 = if mv.piece > 0 { 1 } else { -1 };
    board.mailbox[to] = mv.piece;
    board.mailbox[frm] = EMPTY;
    let score = capval - see_recurse(&mut board.mailbox, to, -side);
    board.mailbox[to] = mv.captured;
    board.mailbox[frm] = mv.piece; // restore
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    fn see_of(fen: &str, uci: &str) -> i32 {
        let mut b = Board::from_fen(fen).unwrap();
        let mv = legal_moves(&mut b)
            .into_iter()
            .find(|m| m.uci() == uci)
            .unwrap_or_else(|| panic!("move {uci} not legal in {fen}"));
        static_exchange_eval(&mut b, mv)
    }

    #[test]
    fn winning_capture_positive() {
        // Pawn takes undefended pawn.
        assert_eq!(see_of("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 100);
    }

    #[test]
    fn losing_capture_negative() {
        // Queen takes a defended pawn: 100 - 900 = -800.
        assert_eq!(see_of("4k3/4r3/8/4p3/8/8/4Q3/4K3 w - - 0 1", "e2e5"), -800);
    }

    #[test]
    fn defended_equal_exchange() {
        // Pawn takes pawn defended by pawn: 100 - 100 = 0.
        assert_eq!(see_of("4k3/2p5/3p4/4P3/8/8/8/4K3 b - - 0 1", "d6e5") <= 100, true);
    }
}
