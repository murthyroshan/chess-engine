//! NNUE inference — port of yourfish.py 595-698 (HalfKP 40960→256→32→1).
//!
//! Feature indexing parity is gated by ../tests/nnue_features_oracle.rs
//! against oracles_nnue_features.json: idx = king_sq64*640 + piece_sq64*10 +
//! piece_type, squares flipped (s^56) for the black perspective, piece types
//! in ABSOLUTE color (wP..wQ = 0..4, bP..bQ = 5..9), kings excluded.
//!
//! Weights load from a flat little-endian f32 binary (magic "YFNNUE1\n")
//! exported from the trainer's .npy by nnue_export.py — no pickle parsing in
//! Rust. Forward pass mirrors nnue_evaluate: stm-perspective-first concat,
//! clipped-relu 0..127, two affine layers, ×600/127, stm→white-relative flip.
//!
//! QUANTIZED ACCUMULATOR (layer 1): W1/b1 are quantized to i32 at load.
//! QA=4096 keeps the end-to-end error vs the trainer's float forward within
//! 1cp (measured worst 1cp on the E6 net across probe FENs; QA=256 gave 3cp
//! because layer 2's 512-wide fan-in amplifies per-weight rounding), while
//! peak accumulator magnitude stays ~5 orders below i32 range. Integer
//! add/sub commutes exactly, so the incremental accumulator now equals a
//! full rebuild BIT-FOR-BIT — the ±1cp float-drift tolerance this replaced
//! is retired, and the debug parity assert is exact. Layers 2..out stay f32
//! (recomputed whole each eval; nothing accumulates, so nothing drifts).

use crate::board::*;

pub const INPUT_SIZE: usize = 40960;
pub const HIDDEN1: usize = 256;
pub const HIDDEN2: usize = 32;
pub const SCALE: f32 = 600.0 / 127.0;
/// Layer-1 quantization scale: acc_int = round(acc_float * QA).
pub const QA: f32 = 4096.0;

pub const MAGIC: &[u8; 8] = b"YFNNUE1\n";

/// wP,wN,wB,wR,wQ = 0..4; bP,bN,bB,bR,bQ = 5..9; kings have no feature.
#[inline(always)]
fn piece_type_index(p: i8) -> Option<usize> {
    Some(match p {
        WP => 0, WN => 1, WB => 2, WR => 3, WQ => 4,
        BP => 5, BN => 6, BB => 7, BR => 8, BQ => 9,
        _ => return None,
    })
}

#[inline(always)]
fn mailbox_to_64(s: usize) -> usize {
    ((rank_of(s) - 1) * 8 + file_of(s)) as usize
}

#[inline(always)]
fn flip_sq64(s: usize) -> usize {
    s ^ 56
}

/// Active HalfKP feature indices for one perspective (port of
/// get_active_features). Empty if that side has no king.
pub fn get_active_features(board: &Board, perspective: i8) -> Vec<usize> {
    let king_mb = board.king_sq[if perspective == 1 { 0 } else { 1 }] as usize;
    if king_mb == 0 {
        return Vec::new();
    }
    let mut ks = mailbox_to_64(king_mb);
    if perspective == -1 {
        ks = flip_sq64(ks);
    }
    let mut feats = Vec::with_capacity(30);
    for s in 20..100usize {
        let p = board.mailbox[s];
        if p == EMPTY || p == OFF_BOARD {
            continue;
        }
        let Some(pt) = piece_type_index(p) else { continue }; // kings skipped
        let mut ps = mailbox_to_64(s);
        if perspective == -1 {
            ps = flip_sq64(ps);
        }
        feats.push(ks * 640 + ps * 10 + pt);
    }
    feats
}

pub struct NnueWeights {
    pub w1q: Vec<i32>,  // [INPUT_SIZE * HIDDEN1] = round(W1 * QA), row-major
                        // by feature (the float W1 is dropped after quantizing)
    pub b1q: Vec<i32>,  // [HIDDEN1] = round(b1 * QA)
    pub w2t: Vec<f32>,  // W2 TRANSPOSED [HIDDEN2 * HIDDEN1*2]: each output
                        // neuron's weights contiguous -> vectorizable dots
                        // (profiling showed this layer, not accumulation,
                        // dominated eval cost; the float W2 is dropped too)
    pub b2: Vec<f32>,   // [HIDDEN2]
    pub wout: Vec<f32>, // [HIDDEN2]
    pub bout: f32,
}

impl NnueWeights {
    /// Load the flat binary written by nnue_export.py:
    /// magic(8) | dims 4×u32 LE (40960,256,32,1) | W1 | b1 | W2 | b2 | Wout | bout
    /// (all f32 LE, numpy C order).
    pub fn load(path: &str) -> Result<NnueWeights, String> {
        let data = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        if data.len() < 24 || &data[..8] != MAGIC {
            return Err(format!("{path}: not a YFNNUE1 weights file"));
        }
        let dim = |i: usize| -> usize {
            u32::from_le_bytes(data[8 + i * 4..12 + i * 4].try_into().unwrap()) as usize
        };
        if dim(0) != INPUT_SIZE || dim(1) != HIDDEN1 || dim(2) != HIDDEN2 || dim(3) != 1 {
            return Err(format!(
                "{path}: architecture mismatch ({}x{}x{}x{}, expected {INPUT_SIZE}x{HIDDEN1}x{HIDDEN2}x1)",
                dim(0), dim(1), dim(2), dim(3)
            ));
        }
        let mut off = 24usize;
        let mut take = |n: usize| -> Result<Vec<f32>, String> {
            let bytes = n * 4;
            if off + bytes > data.len() {
                return Err(format!("{path}: truncated at offset {off}"));
            }
            let v: Vec<f32> = data[off..off + bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            off += bytes;
            Ok(v)
        };
        let w1 = take(INPUT_SIZE * HIDDEN1)?;
        let b1 = take(HIDDEN1)?;
        let w2 = take(HIDDEN1 * 2 * HIDDEN2)?;
        let b2 = take(HIDDEN2)?;
        let wout = take(HIDDEN2)?;
        let bout = take(1)?[0];
        if off != data.len() {
            return Err(format!("{path}: {} trailing bytes", data.len() - off));
        }
        // Quantize layer 1 once at load (float W1/b1 are not kept).
        let w1q: Vec<i32> = w1.iter().map(|&x| (x * QA).round() as i32).collect();
        let b1q: Vec<i32> = b1.iter().map(|&x| (x * QA).round() as i32).collect();
        // Transpose W2 once at load: w2t[j][i] = w2[i][j].
        let mut w2t = vec![0f32; HIDDEN1 * 2 * HIDDEN2];
        for i in 0..HIDDEN1 * 2 {
            for j in 0..HIDDEN2 {
                w2t[j * (HIDDEN1 * 2) + i] = w2[i * HIDDEN2 + j];
            }
        }
        Ok(NnueWeights { w1q, b1q, w2t, b2, wout, bout })
    }
}

#[inline(always)]
fn crelu(x: f32) -> f32 {
    x.clamp(0.0, 127.0)
}

/// 512-wide dot with 8 independent accumulator lanes. A naive sequential
/// reduction is a 512-link float-add LATENCY CHAIN that LLVM must not
/// reassociate (IEEE) — measured as the true eval bottleneck. Explicit lanes
/// break the chain and map straight onto SSE/AVX with target-cpu=native.
#[inline(always)]
fn dot_lanes(x: &[f32], w: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    for (xc, wc) in x.chunks_exact(8).zip(w.chunks_exact(8)) {
        for k in 0..8 {
            s[k] += xc[k] * wc[k];
        }
    }
    ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]))
}

/// Layers 2..out from prebuilt QUANTIZED perspective accumulators (dequant +
/// clamp fused into the concat fill). Hot path: clamps hoisted out of the
/// matmul (was 16k redundant crelu calls per eval), transposed W2 for
/// contiguous rows, laned dot for actual SIMD.
fn forward_layers(first: &[i32], second: &[i32], w: &NnueWeights) -> f32 {
    const N2: usize = HIDDEN1 * 2;
    let mut xc = [0f32; N2];
    for i in 0..HIDDEN1 {
        xc[i] = crelu(first[i] as f32 / QA);
        xc[HIDDEN1 + i] = crelu(second[i] as f32 / QA);
    }
    let mut out = w.bout;
    for j in 0..HIDDEN2 {
        let row = &w.w2t[j * N2..(j + 1) * N2];
        let acc = w.b2[j] + dot_lanes(&xc, row);
        out += crelu(acc) * w.wout[j];
    }
    out
}

/// White-relative NNUE score (stateless full rebuild — the slow reference
/// path used by batch eval and the debug parity assert). Same integer
/// accumulator arithmetic as the incremental path, so the two are bit-equal.
pub fn nnue_evaluate(board: &Board, w: &NnueWeights) -> i32 {
    let mut white_acc: Vec<i32> = w.b1q.clone();
    let mut black_acc: Vec<i32> = w.b1q.clone();
    for f in get_active_features(board, 1) {
        let row = &w.w1q[f * HIDDEN1..(f + 1) * HIDDEN1];
        for (a, x) in white_acc.iter_mut().zip(row) {
            *a += x;
        }
    }
    for f in get_active_features(board, -1) {
        let row = &w.w1q[f * HIDDEN1..(f + 1) * HIDDEN1];
        for (a, x) in black_acc.iter_mut().zip(row) {
            *a += x;
        }
    }
    let (first, second) = if board.side == 1 { (&white_acc, &black_acc) } else { (&black_acc, &white_acc) };
    let out = forward_layers(first, second, w);
    let cp = (out * SCALE).round() as i32;
    // stm-relative -> white-relative (search multiplies by board.side).
    if board.side == 1 { cp } else { -cp }
}

// ------------------------------------------------------ incremental path ---
// The "Efficiently Updatable" part of NNUE, absent from the Python original
// (whose stateless rebuild-per-eval design we initially ported — measured at
// 9.3x slower than handcrafted, which single-handedly decided every A/B).
// A move changes only 2-4 features per perspective, EXCEPT a king move, which
// re-keys every feature of that king's own perspective (HalfKP) and forces a
// rebuild for that side only.

#[derive(Clone)]
pub struct AccPair {
    pub white: [i32; HIDDEN1],
    pub black: [i32; HIDDEN1],
}

/// Slot-reusing stack: after warmup, a push is two 1KB memcpys + row deltas —
/// zero heap allocation per node (Vec-per-push measured as a major cost).
pub struct AccStack {
    stack: Vec<AccPair>,
    top: usize,
}

fn refresh_side(board: &Board, w: &NnueWeights, perspective: i8, out: &mut [i32; HIDDEN1]) {
    out.copy_from_slice(&w.b1q);
    for f in get_active_features(board, perspective) {
        let row = &w.w1q[f * HIDDEN1..(f + 1) * HIDDEN1];
        for (a, x) in out.iter_mut().zip(row) {
            *a += x;
        }
    }
}

#[inline(always)]
fn feat_index(king64: usize, piece_sq_mb: usize, pt: usize, flip: bool) -> usize {
    let mut ps = mailbox_to_64(piece_sq_mb);
    if flip {
        ps = flip_sq64(ps);
    }
    king64 * 640 + ps * 10 + pt
}

#[inline(always)]
fn add_row(acc: &mut [i32], w: &NnueWeights, idx: usize) {
    let row = &w.w1q[idx * HIDDEN1..(idx + 1) * HIDDEN1];
    for (a, x) in acc.iter_mut().zip(row) {
        *a += x;
    }
}

#[inline(always)]
fn sub_row(acc: &mut [i32], w: &NnueWeights, idx: usize) {
    let row = &w.w1q[idx * HIDDEN1..(idx + 1) * HIDDEN1];
    for (a, x) in acc.iter_mut().zip(row) {
        *a -= x;
    }
}

impl AccStack {
    /// Build the root accumulator pair from the current position.
    pub fn new_root(board: &Board, w: &NnueWeights) -> AccStack {
        let mut pair = AccPair { white: [0; HIDDEN1], black: [0; HIDDEN1] };
        refresh_side(board, w, 1, &mut pair.white);
        refresh_side(board, w, -1, &mut pair.black);
        AccStack { stack: vec![pair], top: 0 }
    }

    pub fn top(&self) -> &AccPair {
        &self.stack[self.top]
    }

    /// Copy the top pair into the next slot (reusing it when it exists) and
    /// advance; returns the new top index. Allocation happens only the first
    /// time each depth is reached.
    fn dup_top(&mut self) -> usize {
        if self.top + 1 == self.stack.len() {
            let c = self.stack[self.top].clone();
            self.stack.push(c);
        } else {
            let (lo, hi) = self.stack.split_at_mut(self.top + 1);
            hi[0].white.copy_from_slice(&lo[self.top].white);
            hi[0].black.copy_from_slice(&lo[self.top].black);
        }
        self.top += 1;
        self.top
    }

    /// Push the accumulator state for the position AFTER `mv` was made on
    /// `board` (i.e. call with the board already advanced). King moves rebuild
    /// only the mover's own perspective; everything else is +/- 2-4 rows.
    pub fn push_update(&mut self, board_after: &Board, mv: Move, w: &NnueWeights) {
        let idx = self.dup_top();
        let pair = &mut self.stack[idx];
        let from = mv.from as usize;
        let to = mv.to as usize;
        let mover_white = mv.piece > 0;

        if mv.piece.abs() == crate::board::WK {
            // The mover's own perspective re-keys entirely (its king square
            // changed); the OTHER perspective sees no king feature (kings are
            // excluded) but may lose a captured piece, and castling moves its
            // rook. Simplest correct handling: rebuild mover side, delta other.
            if mover_white {
                refresh_side(board_after, w, 1, &mut pair.white);
                let bk64 = {
                    let k = board_after.king_sq[1] as usize;
                    if k == 0 { return; } // slot already committed by dup_top
                    flip_sq64(mailbox_to_64(k))
                };
                if mv.is_castling {
                    let (rf, rt) = rook_squares_for_castle(to);
                    sub_row(&mut pair.black, w, feat_index(bk64, rf, 3, true)); // WR pt=3
                    add_row(&mut pair.black, w, feat_index(bk64, rt, 3, true));
                } else if mv.captured != EMPTY {
                    if let Some(pt) = piece_type_index(mv.captured) {
                        sub_row(&mut pair.black, w, feat_index(bk64, to, pt, true));
                    }
                }
            } else {
                refresh_side(board_after, w, -1, &mut pair.black);
                let wk64 = {
                    let k = board_after.king_sq[0] as usize;
                    if k == 0 { return; } // slot already committed by dup_top
                    mailbox_to_64(k)
                };
                if mv.is_castling {
                    let (rf, rt) = rook_squares_for_castle(to);
                    sub_row(&mut pair.white, w, feat_index(wk64, rf, 8, false)); // BR pt=8
                    add_row(&mut pair.white, w, feat_index(wk64, rt, 8, false));
                } else if mv.captured != EMPTY {
                    if let Some(pt) = piece_type_index(mv.captured) {
                        sub_row(&mut pair.white, w, feat_index(wk64, to, pt, false));
                    }
                }
            }
            return;
        }

        // Non-king mover: pure deltas on both perspectives.
        let wk = board_after.king_sq[0] as usize;
        let bk = board_after.king_sq[1] as usize;
        if wk == 0 || bk == 0 {
            // Degenerate (king-less) positions: fall back to full rebuild.
            refresh_side(board_after, w, 1, &mut pair.white);
            refresh_side(board_after, w, -1, &mut pair.black);
            return;
        }
        let wk64 = mailbox_to_64(wk);
        let bk64 = flip_sq64(mailbox_to_64(bk));

        let mover_pt = piece_type_index(mv.piece).expect("non-king mover has a feature type");
        let dest_piece = if mv.promotion != EMPTY { mv.promotion } else { mv.piece };
        let dest_pt = piece_type_index(dest_piece).expect("dest piece has a feature type");

        // mover leaves `from`
        sub_row(&mut pair.white, w, feat_index(wk64, from, mover_pt, false));
        sub_row(&mut pair.black, w, feat_index(bk64, from, mover_pt, true));
        // dest piece (mover or promo) lands on `to`
        add_row(&mut pair.white, w, feat_index(wk64, to, dest_pt, false));
        add_row(&mut pair.black, w, feat_index(bk64, to, dest_pt, true));
        // capture removal (normal: on `to`; en passant: behind `to`)
        if mv.captured != EMPTY {
            let cap_sq = if mv.is_en_passant {
                crate::board::sq(crate::board::rank_of(from), crate::board::file_of(to))
            } else {
                to
            };
            if let Some(cap_pt) = piece_type_index(mv.captured) {
                sub_row(&mut pair.white, w, feat_index(wk64, cap_sq, cap_pt, false));
                sub_row(&mut pair.black, w, feat_index(bk64, cap_sq, cap_pt, true));
            }
        }
    }

    pub fn pop(&mut self) {
        debug_assert!(self.top > 0, "cannot pop the root accumulator");
        self.top -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    /// Deterministic synthetic net: only w1q/b1q matter for accumulator
    /// exactness (layers 2..out are recomputed whole, never accumulated).
    fn test_weights() -> NnueWeights {
        let mut s: u64 = 0x5EED_CAFE;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as i32 % 200) - 100 // small signed ints
        };
        NnueWeights {
            w1q: (0..INPUT_SIZE * HIDDEN1).map(|_| next()).collect(),
            b1q: (0..HIDDEN1).map(|_| next()).collect(),
            w2t: vec![0.0; HIDDEN1 * 2 * HIDDEN2],
            b2: vec![0.0; HIDDEN2],
            wout: vec![0.0; HIDDEN2],
            bout: 0.0,
        }
    }

    fn assert_acc_exact(board: &Board, pair: &AccPair, w: &NnueWeights, ctx: &str) {
        let mut fresh = AccPair { white: [0; HIDDEN1], black: [0; HIDDEN1] };
        refresh_side(board, w, 1, &mut fresh.white);
        refresh_side(board, w, -1, &mut fresh.black);
        assert_eq!(pair.white[..], fresh.white[..], "white acc diverged {ctx}");
        assert_eq!(pair.black[..], fresh.black[..], "black acc diverged {ctx}");
    }

    /// Every legal move (castles, ep, promotions, king captures) must push an
    /// accumulator BIT-EQUAL to a from-scratch rebuild — integers can't drift.
    #[test]
    fn incremental_equals_rebuild_for_every_legal_move() {
        let w = test_weights();
        for fen in [
            // kiwipete: castles both sides, heavy tactics
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            // en passant available
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
            // promotions incl. capture-promotions, both colors
            "1n2k3/P7/8/8/8/8/7p/4K1N1 w - - 0 1",
            "1n2k3/P7/8/8/8/8/7p/4K1N1 b - - 0 1",
        ] {
            let mut b = Board::from_fen(fen).unwrap();
            let mut stack = AccStack::new_root(&b, &w);
            for m in legal_moves(&mut b) {
                let u = b.make_move(m);
                stack.push_update(&b, m, &w);
                assert_acc_exact(&b, stack.top(), &w, &format!("after {} in {fen}", m.uci()));
                stack.pop();
                b.unmake_move(m, u);
            }
        }
    }

    /// A long played line (updates stack up, no pops) must stay exact too.
    #[test]
    fn incremental_stays_exact_down_a_long_line() {
        let w = test_weights();
        let mut b = Board::startpos();
        let mut stack = AccStack::new_root(&b, &w);
        let mut s: u64 = 7;
        for ply in 0..60 {
            let lm = legal_moves(&mut b);
            if lm.is_empty() {
                break;
            }
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let m = lm[(s >> 33) as usize % lm.len()];
            b.make_move(m);
            stack.push_update(&b, m, &w);
            assert_acc_exact(&b, stack.top(), &w, &format!("ply {ply} ({})", m.uci()));
        }
    }
}

/// (rook_from, rook_to) in mailbox coords for a king landing on `king_to`.
fn rook_squares_for_castle(king_to: usize) -> (usize, usize) {
    use crate::board::sq;
    match king_to {
        s if s == sq(1, 6) => (sq(1, 7), sq(1, 5)), // white O-O
        s if s == sq(1, 2) => (sq(1, 0), sq(1, 3)), // white O-O-O
        s if s == sq(8, 6) => (sq(8, 7), sq(8, 5)), // black O-O
        _ => (sq(8, 0), sq(8, 3)),                  // black O-O-O
    }
}

/// Forward pass from a prebuilt accumulator pair (the incremental fast path).
pub fn nnue_evaluate_from_acc(board: &Board, pair: &AccPair, w: &NnueWeights) -> i32 {
    let (first, second) = if board.side == 1 { (&pair.white, &pair.black) } else { (&pair.black, &pair.white) };
    let out = forward_layers(first, second, w);
    let cp = (out * SCALE).round() as i32;
    if board.side == 1 { cp } else { -cp }
}

// Global network, mirroring Python's module-level _nnue_weights.
use std::sync::OnceLock;
static NNUE: OnceLock<NnueWeights> = OnceLock::new();

pub fn load_nnue(path: &str) -> Result<(), String> {
    let w = NnueWeights::load(path)?;
    NNUE.set(w).map_err(|_| "NNUE already loaded".to_string())
}

pub fn nnue_loaded() -> bool {
    NNUE.get().is_some()
}

/// Loaded network, if any (search uses this to drive the accumulator stack).
pub fn nnue_weights() -> Option<&'static NnueWeights> {
    NNUE.get()
}

/// The eval seam: white-relative NNUE score + contempt, or None if no net.
/// SLOW rebuild path — used by batch `eval` and as the parity reference.
pub fn nnue_eval_if_loaded(board: &Board, contempt: i32) -> Option<i32> {
    NNUE.get().map(|w| {
        // Contempt does NOT live in the eval — see eval.rs. This seam used to
        // subtract it whenever BLACK was to move, which is a draw BONUS for
        // White (the draw-seeking bug, +68 Elo when it was removed from the
        // handcrafted eval). It survived here because the NNUE path
        // short-circuits evaluate(), so every net ran with a phantom 50cp
        // side-to-move bias on top of the search's (correct) draw contempt.
        let _ = contempt;
        nnue_evaluate(board, w)
    })
}

/// Incremental eval seam: same result as nnue_eval_if_loaded but from the
/// search-maintained accumulator (debug builds assert the two paths agree).
pub fn nnue_eval_from_acc(board: &Board, pair: &AccPair, contempt: i32) -> Option<i32> {
    NNUE.get().map(|w| {
        let score = nnue_evaluate_from_acc(board, pair, w);
        // Integer accumulator add/sub commutes exactly, so the incremental
        // path must equal a full rebuild BIT-FOR-BIT. Any difference at all
        // is a real delta bug (the old float path tolerated +/-1cp drift).
        #[cfg(debug_assertions)]
        {
            let reference = nnue_evaluate(board, w);
            debug_assert_eq!(
                score,
                reference,
                "incremental accumulator diverged from full rebuild at {}",
                board.to_fen()
            );
        }
        let _ = contempt; // never in the eval — see nnue_eval_if_loaded
        score
    })
}
