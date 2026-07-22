//! NNUE inference — modern perspective net `(768 -> HIDDEN) x2 -> 1`, SCReLU.
//!
//! This replaces the original 2020-era HalfKP `40960->256->32->1` port. That
//! architecture caps out on limited data (the 40960 king*piece*square inputs
//! are enormously data-hungry); every strong open-source engine switched years
//! ago to this simpler, wider perspective net, trained with `bullet`
//! (github.com/jw1912/bullet). We match bullet's canonical layout so a net
//! trained there loads here bit-for-bit.
//!
//! FEATURES — Chess768 (kings INCLUDED, unlike HalfKP):
//!   idx = channel*64 + sq, channel = piece_type(0..5) for friendly pieces or
//!   6+piece_type for enemy pieces, piece_type = |p|-1 (P,N,B,R,Q,K = 0..5).
//!   The black perspective flips squares (sq ^ 56) and swaps friend/enemy.
//!   Because NO feature depends on the king square, a king move is an ordinary
//!   2-feature delta on both perspectives — there is no per-side rebuild.
//!
//! FORWARD (bullet SCReLU, all integer):
//!   acc_p[i] = l0b[i] + sum_{active f} l0w[f][i]          (per perspective p)
//!   x = [screlu(acc_stm), screlu(acc_nstm)]               screlu(v)=clamp(v,0,QA)^2
//!   out = sum_i x[i]*l1w[i]  ; out/=QA ; out += l1b ; cp = out*SCALE/(QA*QB)
//!   cp is side-to-move relative; search wants white-relative, so flip by side.
//!
//! QUANTIZATION comes from the net file header (QA=255, QB=64, SCALE=400 by
//! default), so retuning quantization needs no recompile. Accumulators are i32
//! (a raw sum of ~32 i16 feature weights overflows i16), and the output sum is
//! i64 (QA^2 * QB * 2*HIDDEN terms overflows i32). Integer add/sub commutes
//! exactly, so the incremental accumulator equals a full rebuild BIT-FOR-BIT.

use crate::board::*;

pub const INPUT_SIZE: usize = 768;
/// Hidden width per perspective. Compile-time so accumulators stay fixed-size
/// arrays (no per-node heap); the loader rejects a net whose header disagrees.
/// Bump this and retrain to widen the net.
pub const HIDDEN: usize = 512;

pub const MAGIC: &[u8; 8] = b"YFNNUE2\n";

/// Chess768 feature index for `piece` on mailbox square `s` from `perspective`
/// (1 = white to move down the board, -1 = black, squares flipped).
#[inline(always)]
fn feature_index(perspective: i8, piece: i8, s: usize) -> usize {
    let mut sq = mailbox_to_64(s);
    if perspective == -1 {
        sq ^= 56;
    }
    let pt = (piece.unsigned_abs() as usize) - 1; // P,N,B,R,Q,K = 0..5
    let friendly = (piece > 0) == (perspective == 1);
    let channel = if friendly { pt } else { 6 + pt };
    channel * 64 + sq
}

#[inline(always)]
fn mailbox_to_64(s: usize) -> usize {
    ((rank_of(s) - 1) * 8 + file_of(s)) as usize
}

/// Active Chess768 feature indices for one perspective. Kings are included.
pub fn get_active_features(board: &Board, perspective: i8) -> Vec<usize> {
    let mut feats = Vec::with_capacity(32);
    for s in 20..100usize {
        let p = board.mailbox[s];
        if p == EMPTY || p == OFF_BOARD {
            continue;
        }
        feats.push(feature_index(perspective, p, s));
    }
    feats
}

pub struct NnueWeights {
    pub l0w: Vec<i32>,        // [INPUT_SIZE * HIDDEN] feature-major (row per feature)
    pub l0b: [i32; HIDDEN],   // accumulator bias
    pub l1w: [i32; 2 * HIDDEN], // output weights: [stm block | nstm block]
    pub l1b: i32,             // output bias, quantised x(QA*QB)
    pub qa: i32,
    pub qb: i32,
    pub scale: i32,
}

impl NnueWeights {
    /// Load the self-describing binary written by the bullet exporter:
    /// magic(8) | u32 x5 {input,hidden,qa,qb,scale} LE |
    /// l0w[input*hidden] i16 | l0b[hidden] i16 | l1w[2*hidden] i16 | l1b i32,
    /// all little-endian. i16 weights are promoted to i32 for fast summation.
    pub fn load(path: &str) -> Result<NnueWeights, String> {
        let data = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        if data.len() < 28 || &data[..8] != MAGIC {
            return Err(format!("{path}: not a {} weights file", "YFNNUE2"));
        }
        let u32_at = |i: usize| -> usize {
            u32::from_le_bytes(data[8 + i * 4..12 + i * 4].try_into().unwrap()) as usize
        };
        let (input, hidden, qa, qb, scale) =
            (u32_at(0), u32_at(1), u32_at(2), u32_at(3), u32_at(4));
        if input != INPUT_SIZE || hidden != HIDDEN {
            return Err(format!(
                "{path}: architecture mismatch ({input}x{hidden}, expected {INPUT_SIZE}x{HIDDEN})"
            ));
        }
        let mut off = 28usize;
        let mut take_i16 = |n: usize| -> Result<Vec<i32>, String> {
            let bytes = n * 2;
            if off + bytes > data.len() {
                return Err(format!("{path}: truncated at offset {off}"));
            }
            let v: Vec<i32> = data[off..off + bytes]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes(c.try_into().unwrap()) as i32)
                .collect();
            off += bytes;
            Ok(v)
        };
        let l0w = take_i16(INPUT_SIZE * HIDDEN)?;
        let l0b_v = take_i16(HIDDEN)?;
        let l1w_v = take_i16(2 * HIDDEN)?;
        if off + 4 > data.len() {
            return Err(format!("{path}: truncated before l1b"));
        }
        let l1b = i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        off += 4;
        if off != data.len() {
            return Err(format!("{path}: {} trailing bytes", data.len() - off));
        }
        let mut l0b = [0i32; HIDDEN];
        l0b.copy_from_slice(&l0b_v);
        let mut l1w = [0i32; 2 * HIDDEN];
        l1w.copy_from_slice(&l1w_v);
        Ok(NnueWeights { l0w, l0b, l1w, l1b, qa: qa as i32, qb: qb as i32, scale: scale as i32 })
    }
}

/// Squared clipped ReLU on a quantised activation.
#[inline(always)]
fn screlu(v: i32, qa: i32) -> i64 {
    let c = v.clamp(0, qa) as i64;
    c * c
}

/// Raw i64 dot-product of both SCReLU'd perspectives with the output weights,
/// before the scale/bias tail. Split out so the scalar and AVX2 paths share the
/// tail arithmetic and can be checked against each other.
fn forward_sum_scalar(stm: &[i32; HIDDEN], nstm: &[i32; HIDDEN], w: &NnueWeights) -> i64 {
    let mut out: i64 = 0;
    for i in 0..HIDDEN {
        out += screlu(stm[i], w.qa) * w.l1w[i] as i64;
        out += screlu(nstm[i], w.qa) * w.l1w[HIDDEN + i] as i64;
    }
    out
}

#[inline]
fn forward_sum(stm: &[i32; HIDDEN], nstm: &[i32; HIDDEN], w: &NnueWeights) -> i64 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: only reached after a runtime AVX2 feature check.
        return unsafe { forward_sum_avx2(stm, nstm, w) };
    }
    forward_sum_scalar(stm, nstm, w)
}

/// Output layers from prebuilt perspective accumulators. Returns a
/// SIDE-TO-MOVE-relative centipawn score.
fn forward(stm: &[i32; HIDDEN], nstm: &[i32; HIDDEN], w: &NnueWeights) -> i32 {
    let mut out = forward_sum(stm, nstm, w);
    // The square left an extra factor of QA; strip it, then add the bias which
    // is already in QA*QB units, and rescale to centipawns.
    out /= w.qa as i64;
    out += w.l1b as i64;
    ((out * w.scale as i64) / (w.qa as i64 * w.qb as i64)) as i32
}

// ------------------------------------------------------------------- SIMD ---
// EXPERIMENTAL / under evaluation. The row update and SCReLU output are the eval
// hot path; this hand-writes AVX2 for them (8 i32 lanes/instruction), bit-exact
// with scalar (unit-tested in `avx2_matches_scalar`). `YF_NO_AVX2=1` forces the
// scalar path so the two can be benchmarked head-to-head. HIDDEN is a multiple
// of 8, so no scalar remainder tail is needed.
const _: () = assert!(HIDDEN % 8 == 0, "AVX2 path processes 8 i32 lanes at a time");

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn use_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = no, 1 = yes, u8::MAX = not yet probed. Cached so the inner-loop branch
    // stays trivial (the feature probe + env read happen once).
    static CACHE: AtomicU8 = AtomicU8::new(u8::MAX);
    let c = CACHE.load(Ordering::Relaxed);
    if c != u8::MAX {
        return c == 1;
    }
    let has = std::is_x86_feature_detected!("avx2") && std::env::var_os("YF_NO_AVX2").is_none();
    CACHE.store(has as u8, Ordering::Relaxed);
    has
}

/// AVX2 accumulator row update: `acc[i] += row[i]` (ADD) or `-=` (else), 8 i32
/// lanes at a time. `row` must be exactly HIDDEN long.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_op_avx2<const ADD: bool>(acc: &mut [i32; HIDDEN], row: &[i32]) {
    use std::arch::x86_64::*;
    let a = acc.as_mut_ptr();
    let r = row.as_ptr();
    let mut i = 0;
    while i < HIDDEN {
        let av = _mm256_loadu_si256(a.add(i) as *const __m256i);
        let rv = _mm256_loadu_si256(r.add(i) as *const __m256i);
        let s = if ADD { _mm256_add_epi32(av, rv) } else { _mm256_sub_epi32(av, rv) };
        _mm256_storeu_si256(a.add(i) as *mut __m256i, s);
        i += 8;
    }
}

/// AVX2 SCReLU dot-product, bit-exact with `forward_sum_scalar`. Squares (c<=QA
/// so c^2 fits i32) then widens each c^2 * l1w product to i64 before summing —
/// the sum overflows i32, so i64 accumulation is mandatory for correctness.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_sum_avx2(stm: &[i32; HIDDEN], nstm: &[i32; HIDDEN], w: &NnueWeights) -> i64 {
    use std::arch::x86_64::*;
    let qa = _mm256_set1_epi32(w.qa);
    let zero = _mm256_setzero_si256();
    let mut acc_even = _mm256_setzero_si256(); // 4 x i64
    let mut acc_odd = _mm256_setzero_si256(); // 4 x i64

    // One perspective block. `_mm256_mul_epi32` multiplies the low 32 bits of each
    // 64-bit lane (i32 positions 0,2,4,6) as signed 32x32->64; shifting both
    // operands right 32 brings positions 1,3,5,7 down to be multiplied the same.
    #[inline(always)]
    unsafe fn accum(
        act_p: *const i32,
        w_p: *const i32,
        i: usize,
        qa: std::arch::x86_64::__m256i,
        zero: std::arch::x86_64::__m256i,
        acc_even: &mut std::arch::x86_64::__m256i,
        acc_odd: &mut std::arch::x86_64::__m256i,
    ) {
        use std::arch::x86_64::*;
        let v = _mm256_loadu_si256(act_p.add(i) as *const __m256i);
        let c = _mm256_min_epi32(_mm256_max_epi32(v, zero), qa);
        let sq = _mm256_mullo_epi32(c, c); // c^2, c<=QA=255 so fits i32
        let wv = _mm256_loadu_si256(w_p.add(i) as *const __m256i);
        let pe = _mm256_mul_epi32(sq, wv);
        let po = _mm256_mul_epi32(_mm256_srli_epi64(sq, 32), _mm256_srli_epi64(wv, 32));
        *acc_even = _mm256_add_epi64(*acc_even, pe);
        *acc_odd = _mm256_add_epi64(*acc_odd, po);
    }

    let stm_p = stm.as_ptr();
    let nstm_p = nstm.as_ptr();
    let w_stm = w.l1w.as_ptr();
    let w_nstm = w.l1w.as_ptr().add(HIDDEN);

    let mut i = 0;
    while i < HIDDEN {
        accum(stm_p, w_stm, i, qa, zero, &mut acc_even, &mut acc_odd);
        accum(nstm_p, w_nstm, i, qa, zero, &mut acc_even, &mut acc_odd);
        i += 8;
    }

    let acc = _mm256_add_epi64(acc_even, acc_odd);
    let mut lanes = [0i64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

/// White-relative NNUE score (stateless full rebuild — the reference path used
/// by batch eval and the debug parity assert).
pub fn nnue_evaluate(board: &Board, w: &NnueWeights) -> i32 {
    let mut white = [0i32; HIDDEN];
    let mut black = [0i32; HIDDEN];
    refresh_side(board, w, 1, &mut white);
    refresh_side(board, w, -1, &mut black);
    let (stm, nstm) = if board.side == 1 { (&white, &black) } else { (&black, &white) };
    let cp = forward(stm, nstm, w);
    if board.side == 1 { cp } else { -cp }
}

// ------------------------------------------------------ incremental path ---
// A move changes 2-4 features per perspective. Chess768 has no king-square
// dependence, so — unlike HalfKP — king moves need no rebuild either.

#[derive(Clone)]
pub struct AccPair {
    pub white: [i32; HIDDEN],
    pub black: [i32; HIDDEN],
}

/// Slot-reusing stack: after warmup a push is two memcpys + row deltas, zero
/// heap allocation per node.
pub struct AccStack {
    stack: Vec<AccPair>,
    top: usize,
}

fn refresh_side(board: &Board, w: &NnueWeights, perspective: i8, out: &mut [i32; HIDDEN]) {
    out.copy_from_slice(&w.l0b);
    for f in get_active_features(board, perspective) {
        add_row(out, w, f);
    }
}

#[inline(always)]
fn add_row(acc: &mut [i32; HIDDEN], w: &NnueWeights, idx: usize) {
    let row = &w.l0w[idx * HIDDEN..(idx + 1) * HIDDEN];
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: guarded by a runtime AVX2 check; `row` is exactly HIDDEN long.
        unsafe { row_op_avx2::<true>(acc, row) };
        return;
    }
    add_row_scalar(acc, row);
}

#[inline(always)]
fn add_row_scalar(acc: &mut [i32; HIDDEN], row: &[i32]) {
    for (a, x) in acc.iter_mut().zip(row) {
        *a += x;
    }
}

#[inline(always)]
fn sub_row(acc: &mut [i32; HIDDEN], w: &NnueWeights, idx: usize) {
    let row = &w.l0w[idx * HIDDEN..(idx + 1) * HIDDEN];
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: guarded by a runtime AVX2 check; `row` is exactly HIDDEN long.
        unsafe { row_op_avx2::<false>(acc, row) };
        return;
    }
    sub_row_scalar(acc, row);
}

#[inline(always)]
fn sub_row_scalar(acc: &mut [i32; HIDDEN], row: &[i32]) {
    for (a, x) in acc.iter_mut().zip(row) {
        *a -= x;
    }
}

/// Apply the feature deltas for `mv` to one perspective's accumulator.
fn apply_move_delta(acc: &mut [i32; HIDDEN], w: &NnueWeights, perspective: i8, mv: Move) {
    let from = mv.from as usize;
    let to = mv.to as usize;
    let dest_piece = if mv.promotion != EMPTY { mv.promotion } else { mv.piece };
    // mover leaves `from` as its original piece, lands on `to` as dest piece
    sub_row(acc, w, feature_index(perspective, mv.piece, from));
    add_row(acc, w, feature_index(perspective, dest_piece, to));
    // capture removal (en passant: the pawn is behind `to`)
    if mv.captured != EMPTY {
        let cap_sq = if mv.is_en_passant {
            sq(rank_of(from), file_of(to))
        } else {
            to
        };
        sub_row(acc, w, feature_index(perspective, mv.captured, cap_sq));
    }
    // castling also moves the rook
    if mv.is_castling {
        let (rf, rt) = rook_squares_for_castle(to);
        let rook = if mv.piece > 0 { WR } else { BR };
        sub_row(acc, w, feature_index(perspective, rook, rf));
        add_row(acc, w, feature_index(perspective, rook, rt));
    }
}

impl AccStack {
    /// Build the root accumulator pair from the current position.
    pub fn new_root(board: &Board, w: &NnueWeights) -> AccStack {
        let mut pair = AccPair { white: [0; HIDDEN], black: [0; HIDDEN] };
        refresh_side(board, w, 1, &mut pair.white);
        refresh_side(board, w, -1, &mut pair.black);
        AccStack { stack: vec![pair], top: 0 }
    }

    pub fn top(&self) -> &AccPair {
        &self.stack[self.top]
    }

    /// Copy the top pair into the next slot (reusing it when it exists) and
    /// advance. Allocation happens only the first time each depth is reached.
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

    /// Push the accumulator state for the position AFTER `mv` was made. Call
    /// with the board already advanced (only `mv` is read here, not the board).
    pub fn push_update(&mut self, _board_after: &Board, mv: Move, w: &NnueWeights) {
        let idx = self.dup_top();
        let pair = &mut self.stack[idx];
        apply_move_delta(&mut pair.white, w, 1, mv);
        apply_move_delta(&mut pair.black, w, -1, mv);
    }

    pub fn pop(&mut self) {
        debug_assert!(self.top > 0, "cannot pop the root accumulator");
        self.top -= 1;
    }
}

/// Forward pass from a prebuilt accumulator pair (the incremental fast path).
pub fn nnue_evaluate_from_acc(board: &Board, pair: &AccPair, w: &NnueWeights) -> i32 {
    let (stm, nstm) =
        if board.side == 1 { (&pair.white, &pair.black) } else { (&pair.black, &pair.white) };
    let cp = forward(stm, nstm, w);
    if board.side == 1 { cp } else { -cp }
}

/// (rook_from, rook_to) in mailbox coords for a king landing on `king_to`.
fn rook_squares_for_castle(king_to: usize) -> (usize, usize) {
    match king_to {
        s if s == sq(1, 6) => (sq(1, 7), sq(1, 5)), // white O-O
        s if s == sq(1, 2) => (sq(1, 0), sq(1, 3)), // white O-O-O
        s if s == sq(8, 6) => (sq(8, 7), sq(8, 5)), // black O-O
        _ => (sq(8, 0), sq(8, 3)),                  // black O-O-O
    }
}

// Global network, mirroring the old module-level singleton.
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

/// The eval seam: white-relative NNUE score, or None if no net. SLOW rebuild
/// path — used by batch `eval` and as the parity reference. Contempt lives in
/// the search, never in the eval (removing it from the eval was +68 Elo).
pub fn nnue_eval_if_loaded(board: &Board, contempt: i32) -> Option<i32> {
    NNUE.get().map(|w| {
        let _ = contempt;
        nnue_evaluate(board, w)
    })
}

/// Incremental eval seam: same result as nnue_eval_if_loaded but from the
/// search-maintained accumulator (debug builds assert the two paths agree
/// bit-for-bit — integer accumulators cannot drift).
pub fn nnue_eval_from_acc(board: &Board, pair: &AccPair, contempt: i32) -> Option<i32> {
    NNUE.get().map(|w| {
        let score = nnue_evaluate_from_acc(board, pair, w);
        #[cfg(debug_assertions)]
        {
            let reference = nnue_evaluate(board, w);
            debug_assert_eq!(
                score, reference,
                "incremental accumulator diverged from full rebuild at {}",
                board.to_fen()
            );
        }
        let _ = contempt;
        score
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    /// Deterministic synthetic net: only l0w/l0b matter for accumulator
    /// exactness (the output layer is recomputed whole, never accumulated).
    fn test_weights() -> NnueWeights {
        let mut s: u64 = 0x5EED_CAFE;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as i32 % 200) - 100
        };
        let mut l0b = [0i32; HIDDEN];
        for v in l0b.iter_mut() {
            *v = next();
        }
        let mut l1w = [0i32; 2 * HIDDEN];
        for v in l1w.iter_mut() {
            *v = next();
        }
        NnueWeights {
            l0w: (0..INPUT_SIZE * HIDDEN).map(|_| next()).collect(),
            l0b,
            l1w,
            l1b: 0,
            qa: 255,
            qb: 64,
            scale: 400,
        }
    }

    fn assert_acc_exact(board: &Board, pair: &AccPair, w: &NnueWeights, ctx: &str) {
        let mut fresh = AccPair { white: [0; HIDDEN], black: [0; HIDDEN] };
        refresh_side(board, w, 1, &mut fresh.white);
        refresh_side(board, w, -1, &mut fresh.black);
        assert_eq!(pair.white[..], fresh.white[..], "white acc diverged {ctx}");
        assert_eq!(pair.black[..], fresh.black[..], "black acc diverged {ctx}");
    }

    /// Every legal move (castles, ep, promotions, king captures) must push an
    /// accumulator BIT-EQUAL to a from-scratch rebuild.
    #[test]
    fn incremental_equals_rebuild_for_every_legal_move() {
        let w = test_weights();
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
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

    /// The AVX2 hot paths must be BIT-FOR-BIT identical to scalar across every
    /// edge case: special moves (promotion / en passant / castling) building the
    /// accumulators through the incremental path, boundary activations and
    /// weights, and sparse-to-dense boards. Any divergence fails the assert.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar() {
        use crate::movegen::legal_moves;
        if !std::is_x86_feature_detected!("avx2") {
            eprintln!("AVX2 not available on this CPU — skipping SIMD parity test");
            return;
        }
        let w = test_weights();

        // --- row op: add then sub must round-trip to zero, and match scalar ---
        let row: Vec<i32> = (0..HIDDEN).map(|i| (i as i32 * 37 % 500) - 250).collect();
        let (mut a_sca, mut a_avx) = ([0i32; HIDDEN], [0i32; HIDDEN]);
        add_row_scalar(&mut a_sca, &row);
        unsafe { row_op_avx2::<true>(&mut a_avx, &row) };
        assert_eq!(a_sca, a_avx, "add_row: AVX2 != scalar");
        unsafe { row_op_avx2::<false>(&mut a_avx, &row) };
        assert_eq!(a_avx, [0i32; HIDDEN], "sub_row AVX2 must invert add_row");
        // ...and match on an accumulator that is already non-zero (real search state).
        let mut base: Vec<i32> = (0..HIDDEN).map(|i| (i as i32 * 91 % 4000) - 2000).collect();
        let mut b_sca: [i32; HIDDEN] = base.clone().try_into().unwrap();
        let mut b_avx = b_sca;
        add_row_scalar(&mut b_sca, &row);
        unsafe { row_op_avx2::<true>(&mut b_avx, &row) };
        assert_eq!(b_sca, b_avx, "add_row on non-zero acc: AVX2 != scalar");
        base.clear();

        let cmp_forward = |stm: &[i32; HIDDEN], nstm: &[i32; HIDDEN], w: &NnueWeights, ctx: &str| {
            let s = forward_sum_scalar(stm, nstm, w);
            let v = unsafe { forward_sum_avx2(stm, nstm, w) };
            assert_eq!(s, v, "forward_sum AVX2 != scalar: {ctx}");
        };

        // --- forward over real accumulators reached through EVERY special move ---
        // Positions rich in promotions, en passant, and castling rights.
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // startpos (dense)
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // castling both sides
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",   // en passant available
            "1n2k3/P7/8/8/8/8/7p/4K1N1 w - - 0 1", // promotions imminent (both colors)
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", // sparse endgame
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",       // KvK (minimal, only kings)
        ] {
            let mut b = Board::from_fen(fen).unwrap();
            let mut stack = AccStack::new_root(&b, &w);
            // root
            cmp_forward(&stack.top().white, &stack.top().black, &w, &format!("root {fen}"));
            // and after every legal move (exercises promo/ep/castle deltas)
            for m in legal_moves(&mut b) {
                let u = b.make_move(m);
                stack.push_update(&b, m, &w);
                let (stm, nstm) = if b.side == 1 {
                    (&stack.top().white, &stack.top().black)
                } else {
                    (&stack.top().black, &stack.top().white)
                };
                cmp_forward(stm, nstm, &w, &format!("after {} in {fen}", m.uci()));
                stack.pop();
                b.unmake_move(m, u);
            }
        }

        // --- boundary values: activations below 0, exactly 0, exactly QA, above
        // QA (all clamp), and extreme +/- weights -> forces the i64 widening ---
        let mut ws = test_weights();
        for (i, x) in ws.l1w.iter_mut().enumerate() {
            *x = if i % 2 == 0 { i16::MAX as i32 } else { i16::MIN as i32 };
        }
        let qa = ws.qa;
        let patterns: [&dyn Fn(usize) -> i32; 5] = [
            &|_| 0,           // all zero
            &|_| qa,          // all exactly QA (max activation)
            &|_| qa + 1000,   // above QA (must clamp to QA)
            &|_| -1000,       // below 0 (must clamp to 0)
            &|i| (i as i32 * 271 % (2 * qa)) - qa / 2, // mixed spanning the clamp edges
        ];
        for (pi, pat) in patterns.iter().enumerate() {
            for (qi, qat) in patterns.iter().enumerate() {
                let mut stm = [0i32; HIDDEN];
                let mut nstm = [0i32; HIDDEN];
                for i in 0..HIDDEN {
                    stm[i] = pat(i);
                    nstm[i] = qat(i);
                }
                cmp_forward(&stm, &nstm, &ws, &format!("boundary stm#{pi} nstm#{qi}"));
            }
        }
    }

    /// Feature indexing sanity: a white pawn on e4 and the same position mirrored
    /// (black pawn on e5) must produce the SAME index from each side's own
    /// perspective — the whole point of a side-to-move-relative net.
    #[test]
    fn perspective_symmetry() {
        // white pawn e4 from white's perspective
        let wp_e4 = feature_index(1, WP, sq(4, 4));
        // black pawn e5 from black's perspective (its own friendly pawn, flipped)
        let bp_e5 = feature_index(-1, BP, sq(5, 4));
        assert_eq!(wp_e4, bp_e5, "mirrored friendly pawns must share an index");
        // enemy channel check: white pawn e4 seen from black is an enemy pawn
        let wp_e4_from_black = feature_index(-1, WP, sq(4, 4));
        assert!(wp_e4_from_black >= 6 * 64, "enemy piece must land in channels 6..11");
    }

    /// Loader round-trips a hand-built net file and rejects a mismatched header.
    #[test]
    fn loader_roundtrip_and_reject() {
        let dir = std::env::temp_dir();
        let path = dir.join("yf_nnue_roundtrip_test.bin");
        let p = path.to_str().unwrap();

        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        for v in [INPUT_SIZE as u32, HIDDEN as u32, 255, 64, 400] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        // l0w, l0b, l1w as i16; l1b as i32. Use tiny known values.
        for i in 0..INPUT_SIZE * HIDDEN {
            bytes.extend_from_slice(&(((i % 7) as i16) - 3).to_le_bytes());
        }
        for _ in 0..HIDDEN {
            bytes.extend_from_slice(&1i16.to_le_bytes());
        }
        for _ in 0..2 * HIDDEN {
            bytes.extend_from_slice(&2i16.to_le_bytes());
        }
        bytes.extend_from_slice(&123i32.to_le_bytes());
        std::fs::write(p, &bytes).unwrap();

        let w = NnueWeights::load(p).expect("valid net must load");
        assert_eq!(w.l0b[0], 1);
        assert_eq!(w.l1w[0], 2);
        assert_eq!(w.l1b, 123);
        assert_eq!(w.qa, 255);

        // Truncate the header's hidden size -> must be rejected.
        let mut bad = bytes.clone();
        bad[12..16].copy_from_slice(&((HIDDEN as u32) + 1).to_le_bytes());
        std::fs::write(p, &bad).unwrap();
        assert!(NnueWeights::load(p).is_err(), "mismatched hidden must be rejected");

        let _ = std::fs::remove_file(p);
    }
}
