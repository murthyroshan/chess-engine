//! Search — verbatim port of yourfish.py 962-1094 (quiescence, alphabeta,
//! iterative deepening with aspiration), with the four planned fixes:
//!   1. twofold repetition -> 0 inside the search (Python: none)
//!   2. halfmove_clock >= 100 -> 0 inside the search (Python: game level only)
//!   3. depth-preferred + generation TT with mate-ply adjustment (tt.rs)
//!   4. deterministic root ordering (Python shuffles quiets at the root)
//! Everything else (pruning set, margins, reductions, aspiration reopen
//! logic, fail-hard bounds) matches Python exactly.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::board::*;
use crate::movegen::{generate_moves, is_in_check, legal_moves};
use crate::see::static_exchange_eval;
use crate::tt::*;

pub const MAX_KILLERS_PLY: usize = 64;

// Correction history: a per-(side, pawn-structure) running estimate of how far
// the raw static eval sits from the eventual search score. It sharpens the
// static eval that RFP/futility prune on, buying a little effective depth. The
// table is EMA-updated from resolved (quiet, out-of-check) nodes. 2^14 buckets
// per side, indexed by a Zobrist hash of just the pawns.
const CORR_SIZE: usize = 1 << 14;
const CORR_GRAIN: i32 = 256; // stored value = correction_cp * GRAIN
const CORR_WSCALE: i32 = 256; // EMA denominator (weight = min(depth+1, 16))
const CORR_LIMIT: i32 = 64 * CORR_GRAIN; // clamp correction to +/-64cp

/// `YF_NO_CORR=1` disables correction history (for the A/B: one binary, both
/// arms). Cached so the per-node check is a trivial atomic load.
#[inline(always)]
fn use_corr() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(u8::MAX);
    let c = CACHE.load(Ordering::Relaxed);
    if c != u8::MAX {
        return c == 1;
    }
    let on = std::env::var_os("YF_NO_CORR").is_none();
    CACHE.store(on as u8, Ordering::Relaxed);
    on
}

// Internal iterative reductions. A node with no TT move has never been searched
// (or its entry was overwritten), so we have no idea which move is best and move
// ordering falls back to MVV-LVA/history guesswork. A badly ordered node is
// expensive and its result is unreliable, so rather than pay full depth for it,
// search it one ply shallower — the subtree fills the TT with a best move, and
// the next visit (via re-search or the next iteration of iterative deepening)
// gets proper ordering. Trades a little accuracy at ordering-blind nodes for
// depth everywhere else, which is the right side of the trade on a
// depth-limited engine.
const IIR_MIN_DEPTH: i32 = 4; // below this the subtree is too cheap to be worth it
const IIR_REDUCTION: i32 = 1;

/// `YF_NO_IIR=1` disables internal iterative reductions (for the A/B: one
/// binary, both arms). Cached so the per-node check is a trivial atomic load.
#[inline(always)]
fn use_iir() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(u8::MAX);
    let c = CACHE.load(Ordering::Relaxed);
    if c != u8::MAX {
        return c == 1;
    }
    let on = std::env::var_os("YF_NO_IIR").is_none();
    CACHE.store(on as u8, Ordering::Relaxed);
    on
}

/// `YF_NO_EASY=1` disables the easy-move early exit (see EASY_MIN_DEPTH).
///
/// Added 2026-07-23 to A/B a suspicion the per-move logging raised: both losses
/// that session were played almost entirely at d11-d12 while both wins reached
/// d14-d15, and the game-losing blunder was preceded by three near-instant d12
/// moves (44ms, 622ms, 180ms of a 12s budget). The exit fires when the best
/// move has been stable for 8 plies — but "our search keeps liking this move"
/// is not the same as "this position is simple", so in a slowly-deteriorating
/// position we may be stopping at exactly the depth where more search helps.
/// Untested either way; the switch exists so SPRT can settle it.
#[inline(always)]
fn use_easy() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(u8::MAX);
    let c = CACHE.load(Ordering::Relaxed);
    if c != u8::MAX {
        return c == 1;
    }
    let on = std::env::var_os("YF_NO_EASY").is_none();
    CACHE.store(on as u8, Ordering::Relaxed);
    on
}

/// Zobrist hash of only the pawns — the correction-history bucket key. Pawn
/// structure is stable and correlates strongly with static-eval bias, so it
/// generalizes across the many positions sharing one pawn skeleton.
#[inline]
fn pawn_key(board: &Board) -> u64 {
    let mut k = 0u64;
    for s in 20..100usize {
        let p = board.mailbox[s];
        if p == WP || p == BP {
            k ^= ZOB.pieces[zob_piece_index(p)][s];
        }
    }
    k
}

/// `YF_SOFT_STOP=<percent>` (opt-in, default off): once a completed iteration
/// has used this share of the move's time budget, do not start another.
///
/// An iteration cut off by the deadline is discarded whole -- `best_move` is
/// only updated when a depth finishes -- so time spent in it buys nothing for
/// this move. With the easy-move exit off (YF_NO_EASY) every search ran to its
/// deadline: 2026-12-01, 5+3 vs simpleEval, the last completed depth finished
/// at 41-93% of the budget and the clock fell about 9s a move. Each new depth
/// costs roughly as much as all the earlier ones together, so past about half
/// the budget the next one rarely finishes.
///
/// Opt-in and a percentage rather than a constant so one binary can SPRT both
/// "off vs on" and different thresholds. Unset, zero or >= 100 means off, and
/// fixed-depth searches (no deadline) are never affected.
fn soft_stop_pct() -> Option<u32> {
    use std::sync::OnceLock;
    static PCT: OnceLock<Option<u32>> = OnceLock::new();
    *PCT.get_or_init(|| {
        std::env::var("YF_SOFT_STOP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|p| (1..100).contains(p))
    })
}

/// True when `elapsed` is at least `pct` percent of `budget`.
fn soft_stop_due(elapsed: std::time::Duration, budget: std::time::Duration, pct: u32) -> bool {
    elapsed.as_micros() * 100 >= budget.as_micros() * pct as u128
}

// ------------------------------------------------------------ time control ---

#[derive(Clone)]
pub struct TimeMan {
    pub deadline: Option<Instant>,
    pub stop: Arc<AtomicBool>,
}

impl TimeMan {
    pub fn fixed_ms(ms: u64) -> TimeMan {
        TimeMan {
            deadline: Some(Instant::now() + std::time::Duration::from_millis(ms)),
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn infinite() -> TimeMan {
        TimeMan { deadline: None, stop: Arc::new(AtomicBool::new(false)) }
    }

    #[inline(always)]
    pub fn should_stop(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self.deadline.map_or(false, |d| Instant::now() >= d)
    }
}

// ------------------------------------------------------------ search state ---

pub struct SearchState {
    pub tt: std::sync::Arc<Tt>,
    killers: [[Option<MoveKey>; 2]; MAX_KILLERS_PLY],
    history: Box<[[i32; 120]; 13]>,
    pub nodes: u64,
    /// Root score (side-to-move relative) of the most recent search.
    pub last_score: i32,
    pub contempt: i32,
    /// Zobrist keys of the game history (set by the caller before searching;
    /// must end with the current position) extended by the search path.
    /// Powers the in-search twofold-repetition fix.
    pub reps: Vec<u64>,
    /// Emit UCI `info depth ...` lines per completed iteration.
    pub report: bool,
    /// Incrementally-maintained NNUE accumulators along the search path
    /// (Some only while a net is loaded; rebuilt at each root).
    pub acc: Option<crate::nnue::AccStack>,
    /// Root moves to skip this search (multi-PV via exclusion: the UCI
    /// driver re-searches with previous best moves listed here). Set per
    /// `go`; empty everywhere else.
    pub excluded: Vec<MoveKey>,
    /// Correction history: [side][pawn_key bucket] -> eval bias, EMA-learned.
    corr: Box<[[i32; CORR_SIZE]; 2]>,
}

#[inline(always)]
fn acc_push(state: &mut SearchState, board_after: &Board, m: Move) {
    if let Some(a) = state.acc.as_mut() {
        if let Some(w) = crate::nnue::nnue_weights() {
            a.push_update(board_after, m, w);
        }
    }
}

#[inline(always)]
fn acc_pop(state: &mut SearchState) {
    if let Some(a) = state.acc.as_mut() {
        a.pop();
    }
}

impl SearchState {
    pub fn new(hash_mb: usize) -> SearchState {
        SearchState {
            tt: std::sync::Arc::new(Tt::new(hash_mb)),
            killers: [[None; 2]; MAX_KILLERS_PLY],
            history: Box::new([[0; 120]; 13]),
            nodes: 0,
            last_score: 0,
            contempt: crate::eval::DEFAULT_CONTEMPT,
            reps: Vec::new(),
            report: false,
            acc: None,
            excluded: Vec::new(),
            corr: Box::new([[0; CORR_SIZE]; 2]),
        }
    }

    /// A fresh search state that SHARES an existing table - the Lazy SMP
    /// helpers each get their own killers/history/accumulator but hit the same
    /// transposition table, which is where the parallel speed-up comes from.
    pub fn with_tt(tt: std::sync::Arc<Tt>) -> SearchState {
        SearchState {
            tt,
            killers: [[None; 2]; MAX_KILLERS_PLY],
            history: Box::new([[0; 120]; 13]),
            nodes: 0,
            last_score: 0,
            contempt: crate::eval::DEFAULT_CONTEMPT,
            reps: Vec::new(),
            report: false,
            acc: None,
            excluded: Vec::new(),
            corr: Box::new([[0; CORR_SIZE]; 2]),
        }
    }

    pub fn reset_killers_and_history(&mut self) {
        self.killers = [[None; 2]; MAX_KILLERS_PLY];
        *self.history = [[0; 120]; 13];
        for row in self.corr.iter_mut() {
            row.fill(0);
        }
        self.nodes = 0;
    }

    /// Learned eval correction (centipawns) for this side + pawn structure.
    #[inline(always)]
    fn corr_get(&self, side_idx: usize, pk: u64) -> i32 {
        self.corr[side_idx][(pk as usize) & (CORR_SIZE - 1)] / CORR_GRAIN
    }

    /// EMA-update the correction toward `diff` (search_score - raw_static_eval,
    /// stm-relative cp). Higher depth = more trusted = larger step (capped).
    #[inline(always)]
    fn corr_update(&mut self, side_idx: usize, pk: u64, depth: i32, diff: i32) {
        let entry = &mut self.corr[side_idx][(pk as usize) & (CORR_SIZE - 1)];
        let target = (diff * CORR_GRAIN).clamp(-CORR_LIMIT, CORR_LIMIT);
        let w = (depth + 1).min(16);
        *entry = (*entry * (CORR_WSCALE - w) + target * w) / CORR_WSCALE;
        *entry = (*entry).clamp(-CORR_LIMIT, CORR_LIMIT);
    }

    fn store_killer(&mut self, mk: MoveKey, ply: usize) {
        if ply >= MAX_KILLERS_PLY {
            return;
        }
        if self.killers[ply][0] != Some(mk) {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = Some(mk);
        }
    }

    fn is_killer(&self, mk: MoveKey, ply: usize) -> bool {
        ply < MAX_KILLERS_PLY && self.killers[ply].contains(&Some(mk))
    }

    /// Twofold repetition along game history + search path. `reps` ends with
    /// the current position's key; earlier duplicates within the 50-move
    /// window mean a draw is available by repetition.
    fn is_repetition(&self, key: u64, halfmove_clock: u16) -> bool {
        let len = self.reps.len();
        if len < 2 {
            return false;
        }
        let window = halfmove_clock as usize;
        let stop = len.saturating_sub(1 + window);
        // Own key sits at len-1; scan predecessors newest-first.
        self.reps[stop..len - 1].iter().rev().any(|&k| k == key)
    }
}

// ------------------------------------------------------------ move ordering ---

#[inline(always)]
fn move_key(m: &Move) -> MoveKey {
    (m.from, m.to, m.promotion)
}

#[inline(always)]
fn mvv_lva_value(p: i8) -> i32 {
    match p.abs() {
        x if x == WP => 1,
        x if x == WN => 2,
        x if x == WB => 3,
        x if x == WR => 4,
        x if x == WQ => 5,
        x if x == WK => 6,
        _ => 0,
    }
}

#[inline(always)]
fn mvv_lva(m: &Move) -> i32 {
    mvv_lva_value(m.captured) * 10 - mvv_lva_value(m.piece)
}

/// TT move -> good captures/promotions (MVV-LVA) -> killers -> quiets
/// (history) -> LOSING captures (SEE < 0) dead last.
/// Stable sorts keep generation order on ties, matching Python's sort.
/// MVV-LVA alone ranks QxP(defended) above every quiet move; SEE demotes
/// exchanges that lose material so the search tries real candidates first.
fn order_moves(state: &SearchState, board: &mut Board, moves: Vec<Move>,
               tt_move: Option<MoveKey>, ply: usize) -> Vec<Move> {
    let mut tl = Vec::new();
    let mut cl = Vec::new();
    let mut bl = Vec::new(); // losing captures
    let mut kl = Vec::new();
    let mut ql = Vec::new();
    for m in moves {
        let mk = move_key(&m);
        if tt_move == Some(mk) {
            tl.push(m);
        } else if m.captured != EMPTY || m.promotion != EMPTY {
            // SEE covers plain captures only (EP/promotions report 0 = good).
            if m.captured != EMPTY && m.promotion == EMPTY && !m.is_en_passant
                && static_exchange_eval(board, m) < 0
            {
                bl.push(m);
            } else {
                cl.push(m);
            }
        } else if state.is_killer(mk, ply) {
            kl.push(m);
        } else {
            ql.push(m);
        }
    }
    cl.sort_by_key(|m| -mvv_lva(m));
    bl.sort_by_key(|m| -mvv_lva(m));
    ql.sort_by_key(|m| -state.history[(m.piece + 6) as usize][m.to as usize]);
    // Python shuffles history-less root quiets for variety; we stay
    // deterministic (variety comes from opponents, determinism aids debugging).
    let mut out = tl;
    out.append(&mut cl);
    out.append(&mut kl);
    out.append(&mut ql);
    out.append(&mut bl);
    out
}

// -------------------------------------------------------------- quiescence ---

/// Speculative half of the 2026-07-11 qsearch rework: also try quiet checking
/// moves at the first qsearch ply. The defensive half (proper evasions + mate
/// scores while in check) is always on. Bundled gate was 50.5% @100g/300ms;
/// evasions-only is being gated separately (audit: mate-walks 19 vs missed
/// checks 6).
const QS_QUIET_CHECKS: bool = false;

/// Hard ceiling on quiescence recursion depth (captures + check evasions).
/// The in-check branch below expands EVERY evasion and recurses with no
/// repetition / 50-move guard (unlike alphabeta), so a mutual perpetual-check
/// motif — each side's non-capturing evasion re-checks the other king — would
/// recurse without bound and overflow the stack mid-search (a crash = a lost
/// rated game). The cap is far deeper than any real capture/check sequence, so
/// normal search, bench, and oracle results are unaffected.
const QS_MAX_PLY: i32 = 64;

fn quiescence(state: &mut SearchState, board: &mut Board, mut alpha: i32, beta: i32,
              ply: i32, qply: i32) -> i32 {
    state.nodes += 1;
    let side = board.side;
    let in_check = is_in_check(board, side);

    // Depth-cap fallback: bound the recursion (see QS_MAX_PLY). Return a static
    // eval even when in check — approximate but finite, which beats a crash.
    // stm-relative to match stand_pat/alphabeta's convention.
    if qply >= QS_MAX_PLY {
        let top = state.acc.as_ref().map(|a| a.top());
        return crate::eval::evaluate_acc(board, top, true, state.contempt) * board.side as i32;
    }

    // A check must be answered: no standing pat while in check.
    let mut stand_pat = -INF;
    if !in_check {
        stand_pat = {
            let top = state.acc.as_ref().map(|a| a.top());
            crate::eval::evaluate_acc(board, top, true, state.contempt)
        } * board.side as i32;
        if stand_pat >= beta {
            return beta;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }
    }

    let generated = generate_moves(board);
    let mut quiets: Vec<Move> = Vec::new();
    let mut moves: Vec<Move>;
    if in_check {
        // Every evasion candidate, not just captures — otherwise the search
        // "stands pat" in a lost position and horizon evals of checking
        // tactics are fantasy (the Bxa8/Qd3 collapse, 2026-07-11).
        moves = generated;
        moves.sort_by_key(|m| -mvv_lva(m));
    } else {
        let mut caps: Vec<Move> = Vec::new();
        for m in generated {
            if m.captured != EMPTY || m.promotion != EMPTY {
                caps.push(m);
            } else if qply == 0 {
                quiets.push(m);
            }
        }
        caps.sort_by_key(|m| -mvv_lva(m));
        moves = caps;
    }

    let mut legal_found = false;
    for m in moves {
        let is_noisy = m.captured != EMPTY || m.promotion != EMPTY;
        if !in_check && is_noisy {
            // SEE pruning: skip captures that lose material in the exchange.
            if m.captured != EMPTY && m.promotion == EMPTY && !m.is_en_passant
                && static_exchange_eval(board, m) < 0
            {
                continue;
            }
            // Delta pruning (+200 margin). A capture-promotion gains BOTH the
            // captured piece and the promotion upgrade (~queen minus pawn) —
            // valuing it as the capture alone pruned exactly the desperate
            // gxh8=Q resources (2026-07-11 review finding #2).
            let mut cv = if m.captured != EMPTY {
                crate::eval::piece_value(m.captured).abs()
            } else {
                0
            };
            if m.promotion != EMPTY {
                cv += 800;
            }
            if stand_pat + cv + 200 < alpha {
                continue;
            }
        }
        let u = board.make_move(m);
        if is_in_check(board, side) {
            board.unmake_move(m, u);
            continue;
        }
        legal_found = true;
        acc_push(state, board, m);
        let score = -quiescence(state, board, -beta, -alpha, ply + 1, qply + 1);
        acc_pop(state);
        board.unmake_move(m, u);
        if score >= beta {
            return beta;
        }
        if score > alpha {
            alpha = score;
        }
    }

    // One ply of quiet CHECKS at the horizon, so tactics whose punchline is a
    // check are no longer invisible (Nxd7+ vs Ariels, Bxd3+ vs GeoTsi,
    // 2026-07-11). Tried lazily AFTER captures (no cutoff yet), capped, and
    // skipped when hopelessly below alpha — otherwise check-rich endgames
    // (KRk: every rook slide checks) explode the qsearch tree.
    // QS_QUIET_CHECKS=false leaves only the evasion/mate-score fix above:
    // the 2026-07-11 full-history SF audit found walked-into-mate 19× vs
    // missed-our-check 6×, so the defensive half carries the value.
    if QS_QUIET_CHECKS && !in_check && qply == 0 && stand_pat + 200 >= alpha {
        let mut checks_tried = 0;
        for m in quiets {
            if checks_tried >= 6 {
                break;
            }
            let u = board.make_move(m);
            if is_in_check(board, side) || !is_in_check(board, -side) {
                board.unmake_move(m, u);
                continue;
            }
            checks_tried += 1;
            acc_push(state, board, m);
            let score = -quiescence(state, board, -beta, -alpha, ply + 1, qply + 1);
            acc_pop(state);
            board.unmake_move(m, u);
            if score >= beta {
                return beta;
            }
            if score > alpha {
                alpha = score;
            }
        }
    }

    if in_check && !legal_found {
        return -(INF - ply); // checkmate reached inside quiescence
    }
    alpha
}

// ---------------------------------------------------------------- alphabeta ---

#[allow(clippy::too_many_arguments)]
fn alphabeta(
    state: &mut SearchState,
    board: &mut Board,
    mut depth: i32,
    mut alpha: i32,
    beta: i32,
    ply: i32,
    allow_null: bool,
    tm: &TimeMan,
) -> i32 {
    state.nodes += 1;
    if (state.nodes & 2047) == 0 && tm.should_stop() {
        return 0;
    }

    // Draw detection inside the search (Python has neither).
    //
    // Contempt must be anchored to the ROOT, not to the node. A draw is worth
    // -contempt to the side we are searching for and +contempt to the opponent;
    // the tree is zero-sum, so both colours cannot dislike the same draw. In
    // negamax a node's value is side-to-move-relative, so the root sees
    // (-1)^ply * whatever we return here: a flat -contempt at every ply is
    // correct at even plies and INVERTED at odd ones. With the default
    // contempt of 50 that made the engine score a repetition as +50 and steer
    // into it from any position inside a +/-50cp band around equality — the
    // anti-draw setting was a draw-SEEKING setting, which is the same defect
    // as the eval-side contempt bug (worth +68 Elo when it was fixed there).
    let draw_score = if ply % 2 == 0 { -state.contempt } else { state.contempt };
    if ply > 0 {
        if board.halfmove_clock >= 100 {
            // FIDE 9.6/5.2: checkmate ends the game immediately and takes
            // priority over the 50-move rule. Claiming the draw before
            // generating a move blinded the engine to mate on the 100th
            // halfmove (mate-in-1 with hmc=99 was scored as a draw and missed).
            if is_in_check(board, board.side) && legal_moves(board).is_empty() {
                return -(INF - ply);
            }
            return draw_score;
        }
        if state.is_repetition(board.key, board.halfmove_clock) {
            return draw_score;
        }
    }

    let key = board.key;
    let (tt_score, tt_move) = state.tt.lookup(key, depth, alpha, beta, ply);
    if let Some(s) = tt_score {
        return s;
    }
    if depth <= 0 {
        return quiescence(state, board, alpha, beta, ply, 0);
    }
    let in_check = is_in_check(board, board.side);
    if in_check {
        depth += 1; // check extension (the only extension, as in Python)
    }
    // Internal iterative reductions: no TT move here means move ordering is
    // blind, so don't spend full depth on it. Applied after the check extension
    // so an in-check node keeps the ply the extension just granted it (ordering
    // matters far less in check — the reply set is tiny and forced). The
    // reduced depth deliberately flows into RFP/futility below: this node really
    // is being searched shallower, and their margins should reflect that.
    if use_iir() && !in_check && tt_move.is_none() && depth >= IIR_MIN_DEPTH {
        depth -= IIR_REDUCTION;
    }
    let raw_static_eval = {
        let top = state.acc.as_ref().map(|a| a.top());
        crate::eval::evaluate_acc(board, top, false, state.contempt)
    } * board.side as i32;
    // Correction history sharpens the pruning eval. Only out of check (RFP and
    // futility, its consumers, are already gated on !in_check) and away from
    // mate range, where a learned centipawn bias is meaningless.
    let corr_on = use_corr();
    let side_idx = if board.side == 1 { 0 } else { 1 };
    let corr_pk = if corr_on && !in_check { pawn_key(board) } else { 0 };
    let static_eval = if corr_on && !in_check && raw_static_eval.abs() < MATE_BOUND {
        (raw_static_eval + state.corr_get(side_idx, corr_pk)).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    } else {
        raw_static_eval
    };

    // Reverse futility pruning (static null move): at shallow depth, if the
    // static eval already clears beta by a wide margin, a quiet reply almost
    // certainly holds it — prune. Skipped in check and near mate scores.
    if depth <= 6 && !in_check && beta.abs() < INF - 1000
        && static_eval - 100 * depth >= beta
    {
        return static_eval;
    }

    // Null-move pruning: R=2, needs a non-pawn piece for the side to move.
    if depth >= 3 && allow_null && !in_check {
        let side = board.side;
        let has_piece = (20..100usize).any(|s| {
            let p = board.mailbox[s];
            p != EMPTY && p != OFF_BOARD && (p as i32 * side as i32) > 0 && p.abs() != WP && p.abs() != WK
        });
        if has_piece {
            let (old_ep, old_key) = board.make_null_move();
            let null_score = -alphabeta(state, board, depth - 1 - 2, -beta, -beta + 1, ply + 1, false, tm);
            board.unmake_null_move(old_ep, old_key);
            if tm.should_stop() {
                return 0;
            }
            if null_score >= beta {
                return beta;
            }
        }
    }

    let futility =
        depth <= 2 && !in_check && static_eval + (if depth == 1 { 100 } else { 300 }) < alpha;

    let side = board.side;
    let mut legal_found = false;
    let mut quiet_futility_pruned = false;
    let mut best_move_so_far: Option<MoveKey> = None;
    let mut best_was_quiet = false;
    let original_alpha = alpha;
    let generated = generate_moves(board);
    let ordered = order_moves(state, board, generated, tt_move, ply.min(i32::MAX) as usize);
    let mut moves_searched = 0;

    for m in ordered {
        let is_quiet = m.captured == EMPTY && m.promotion == EMPTY;
        if futility && is_quiet && !in_check {
            quiet_futility_pruned = true;
            continue;
        }
        // SEE pruning: at shallow depth, a capture that loses material by a
        // widening margin is not worth a full subtree — the qsearch already
        // refuses to stand on it. Only once a legal move exists (mate safety).
        if depth <= 3 && !in_check && legal_found
            && m.captured != EMPTY && m.promotion == EMPTY && !m.is_en_passant
            && static_exchange_eval(board, m) < -100 * depth
        {
            continue;
        }
        let u = board.make_move(m);
        if is_in_check(board, side) {
            board.unmake_move(m, u);
            continue;
        }
        legal_found = true;
        moves_searched += 1;
        acc_push(state, board, m);

        // Late move reductions.
        let mut reduction = 0;
        if depth >= 3 && moves_searched >= 4 && is_quiet && !in_check {
            reduction = 1 + if moves_searched >= 8 { 1 } else { 0 };
        }

        state.reps.push(board.key);
        // PVS was A/B'd on this engine (2026-07-15, 400g/200 pairs @150ms on the
        // pentanomial+SPRT harness): 48.0%, Elo -14 [-44,+16], "do not deploy".
        // Good ordering + LMR already capture the gain, so the null-window
        // re-search overhead nets slightly negative. Left as plain reduce-then-
        // verify. (The old -79 reading was the pre-fix harness overstating it.)
        let mut score;
        if reduction > 0 {
            score = -alphabeta(state, board, depth - 1 - reduction, -beta, -alpha, ply + 1, true, tm);
            if score > alpha {
                score = -alphabeta(state, board, depth - 1, -beta, -alpha, ply + 1, true, tm);
            }
        } else {
            score = -alphabeta(state, board, depth - 1, -beta, -alpha, ply + 1, true, tm);
        }
        state.reps.pop();
        acc_pop(state);
        board.unmake_move(m, u);

        if tm.should_stop() {
            return 0;
        }
        if score > alpha {
            alpha = score;
            best_move_so_far = Some(move_key(&m));
            best_was_quiet = is_quiet;
        }
        if alpha >= beta {
            if is_quiet {
                let mk = move_key(&m);
                state.store_killer(mk, ply.min(i32::MAX) as usize);
                state.history[(m.piece + 6) as usize][m.to as usize] += depth * depth;
                // A quiet move held beta: the true score is >= beta, so the raw
                // eval understated the position. Learn that bias.
                if corr_on && !in_check && beta.abs() < MATE_BOUND {
                    state.corr_update(side_idx, corr_pk, depth, beta - raw_static_eval);
                }
            }
            state.tt.store(key, depth, beta, TT_LOWER_BOUND, Some(move_key(&m)), ply);
            return beta;
        }
    }

    if !legal_found {
        // Futility skipped every quiet move and nothing else was legal: that
        // is NOT stalemate — the node is simply far below alpha. Returning the
        // draw score here laundered a fake 0 into parents about to win
        // material (2026-07-11 review finding #1); fail low instead.
        if quiet_futility_pruned && !in_check {
            return alpha;
        }
        // Stalemate is a draw: score it like the other draws (root-anchored).
        return if in_check { -(INF - ply) } else { draw_score };
    }
    // Resolved node with a quiet best move that raised alpha: `alpha` is an
    // exact-ish score for it. Learn the raw eval's error. Fail-low nodes (alpha
    // never raised) give no reliable target, so they are skipped.
    if corr_on && best_move_so_far.is_some() && best_was_quiet && !in_check && alpha.abs() < MATE_BOUND {
        state.corr_update(side_idx, corr_pk, depth, alpha - raw_static_eval);
    }
    let flag = if alpha > original_alpha { TT_EXACT } else { TT_UPPER_BOUND };
    state.tt.store(key, depth, alpha, flag, best_move_so_far, ply);
    alpha
}

// ------------------------------------------------------- iterative deepening ---

/// Walk the PV out of the TT (port of get_pv, yourfish.py 1097-1109).
pub fn get_pv(state: &SearchState, board: &Board, max_len: usize) -> Vec<Move> {
    let mut pv = Vec::new();
    let mut visited = Vec::new();
    let mut b = board.clone();
    for _ in 0..max_len {
        let key = b.key;
        if visited.contains(&key) {
            break;
        }
        visited.push(key);
        let Some(mk) = state.tt.probe_move(key) else { break };
        let Some(matched) = legal_moves(&mut b).into_iter().find(|m| move_key(m) == mk) else {
            break;
        };
        pv.push(matched);
        b.make_move(matched);
    }
    pv
}

/// Iterative deepening with aspiration windows — port of yourfish.py
/// 1047-1094 minus the opening book (dropped; may return behind an option)
/// and minus the root shuffle (deterministic by design).
pub fn iterative_deepening(
    board: &mut Board,
    max_depth: i32,
    tm: &TimeMan,
    state: &mut SearchState,
) -> Option<Move> {
    state.reset_killers_and_history();
    state.tt.new_search();
    // The reps stack must end with the current position for repetition checks.
    if state.reps.last() != Some(&board.key) {
        state.reps.push(board.key);
    }
    let reps_base = state.reps.len();
    // Fresh incremental accumulator for this root (None when no net loaded).
    state.acc = crate::nnue::nnue_weights().map(|w| crate::nnue::AccStack::new_root(board, w));

    let side = board.side;
    let mut best_move: Option<Move> = None;
    let mut prev_score = 0;
    let t0 = Instant::now();

    // Time-management fast path. Only active when a deadline exists, so
    // fixed-depth searches (bench, A/B, tests) stay byte-identical. With a
    // single legal move there is nothing to decide — play it instantly instead
    // of burning the whole movetime (forced recaptures, only-move-out-of-check).
    if tm.deadline.is_some() {
        let only: Vec<Move> = legal_moves(board)
            .into_iter()
            .filter(|m| !state.excluded.iter().any(|&mk| mk == move_key(m)))
            .collect();
        if only.len() == 1 {
            state.reps.truncate(reps_base);
            state.last_score = 0;
            return Some(only[0]);
        }
    }
    // Easy-move detection: once the same best move has held across many
    // deepenings and we are past a deep minimum, we are confident enough to
    // move without spending the rest of the budget. Gates are deliberately
    // conservative — a first (looser) cut regressed ~2% in self-play, so the
    // move must now be the clear best from ~depth 4 through >=12 before we
    // trust it. Below these thresholds the full budget is always used.
    const EASY_MIN_DEPTH: i32 = 12;
    const EASY_STABLE_PLIES: i32 = 8;
    let mut stable_plies = 0;
    let mut last_best_key: Option<MoveKey> = None;

    'depths: for depth in 1..=max_depth {
        if tm.should_stop() {
            break;
        }
        let mut alpha = if depth < 3 { -INF } else { prev_score - 50 };
        let mut beta = if depth < 3 { INF } else { prev_score + 50 };
        loop {
            let orig_a = alpha;
            let orig_b = beta;
            let generated = generate_moves(board);
            let ordered = order_moves(state, board, generated, best_move.map(|m| move_key(&m)), 0);
            let mut depth_best: Option<Move> = None;
            let mut score = -INF;
            for m in ordered {
                if state.excluded.iter().any(|&mk| mk == move_key(&m)) {
                    continue; // multi-PV exclusion (root only)
                }
                let u = board.make_move(m);
                if is_in_check(board, side) {
                    board.unmake_move(m, u);
                    continue;
                }
                acc_push(state, board, m);
                state.reps.push(board.key);
                let val = -alphabeta(state, board, depth - 1, -beta, -alpha, 1, true, tm);
                state.reps.pop();
                acc_pop(state);
                board.unmake_move(m, u);
                // Record the just-completed move BEFORE honoring a timeout so an
                // interrupted depth never leaves us with no move to play.
                if val > score {
                    score = val;
                    depth_best = Some(m);
                }
                if score > alpha {
                    alpha = score;
                }
                if tm.should_stop() {
                    break;
                }
            }
            if tm.should_stop() {
                break 'depths;
            }
            if score <= orig_a && orig_a > -INF {
                alpha = -INF;
                continue; // fail-low: reopen the bottom of the window
            }
            if score >= orig_b && orig_b < INF {
                beta = INF;
                continue; // fail-high: reopen the top
            }
            if let Some(m) = depth_best {
                best_move = Some(m);
                prev_score = score;
            }
            break;
        }
        if state.report {
            let ms = t0.elapsed().as_millis() as u64;
            let nps = if ms > 0 { state.nodes * 1000 / ms } else { 0 };
            let score_str = if prev_score.abs() > MATE_BOUND {
                let mate_plies = INF - prev_score.abs();
                let mate_moves = (mate_plies + 1) / 2;
                format!("mate {}", if prev_score > 0 { mate_moves } else { -mate_moves })
            } else {
                format!("cp {prev_score}")
            };
            let pv: Vec<String> = get_pv(state, board, 8).iter().map(|m| m.uci()).collect();
            println!(
                "info depth {depth} score {score_str} nodes {} nps {nps} time {ms} pv {}",
                state.nodes,
                if pv.is_empty() {
                    best_move.map(|m| m.uci()).unwrap_or_default()
                } else {
                    pv.join(" ")
                }
            );
            // Stdout is block-buffered over a pipe; UCI clients need this now.
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }

        // Easy-move early exit (deadline searches only; never on a decisive
        // score, where an extra ply can find a faster mate or the refutation).
        if use_easy() && tm.deadline.is_some() && prev_score.abs() <= MATE_BOUND {
            let cur_key = best_move.map(|m| move_key(&m));
            if cur_key.is_some() && cur_key == last_best_key {
                stable_plies += 1;
            } else {
                stable_plies = 0;
                last_best_key = cur_key;
            }
            if depth >= EASY_MIN_DEPTH && stable_plies >= EASY_STABLE_PLIES {
                break;
            }
        }

        // Soft stop (opt-in, see soft_stop_pct): this depth is complete and
        // the next one would probably be thrown away by the deadline.
        if let (Some(pct), Some(deadline)) = (soft_stop_pct(), tm.deadline) {
            let budget = deadline.saturating_duration_since(t0);
            if best_move.is_some() && soft_stop_due(t0.elapsed(), budget, pct) {
                break;
            }
        }
    }

    state.reps.truncate(reps_base);
    state.last_score = prev_score;
    if best_move.is_none() {
        // Timeout before depth 1 finished: any legal move beats forfeiting —
        // but never an excluded one (multi-PV pass N must not repeat pass N-1;
        // all-excluded correctly yields None -> "bestmove 0000" -> no more lines).
        best_move = legal_moves(board)
            .into_iter()
            .find(|m| !state.excluded.iter().any(|&mk| mk == move_key(m)));
    }
    best_move
}

/// Python-parity alias.
pub fn search(board: &mut Board, max_depth: i32, tm: &TimeMan, state: &mut SearchState) -> Option<Move> {
    iterative_deepening(board, max_depth, tm, state)
}

/// Lazy SMP: run `threads` searches over ONE shared transposition table.
///
/// The helpers are not coordinated - they simply search the same position with
/// their own killers/history and (deliberately) start a ply deeper, so they
/// race ahead, fill the shared table with useful bounds and moves, and the main
/// thread rides those cutoffs to a deeper iteration in the same wall-clock. The
/// main thread's result is the one played; helpers are stopped and joined.
///
/// `threads <= 1` is byte-identical to the old single-threaded search.
pub fn search_smp(board: &mut Board, max_depth: i32, tm: &TimeMan,
                  state: &mut SearchState, threads: usize) -> Option<Move> {
    if threads <= 1 {
        return iterative_deepening(board, max_depth, tm, state);
    }
    let mut handles = Vec::new();
    for i in 1..threads {
        let tt = std::sync::Arc::clone(&state.tt);
        let mut hb = board.clone();
        let htm = tm.clone();
        let reps = state.reps.clone();
        let contempt = state.contempt;
        let hdepth = (max_depth + (i as i32 & 1)).min(64);
        handles.push(std::thread::spawn(move || {
            let mut hs = SearchState::with_tt(tt);
            hs.reps = reps;
            hs.contempt = contempt;
            hs.report = false;             // only the main thread talks UCI
            let _ = iterative_deepening(&mut hb, hdepth, &htm, &mut hs);
        }));
    }
    let best = iterative_deepening(board, max_depth, tm, state);
    // The main thread decided: stop the helpers and reap them.
    tm.stop.store(true, Ordering::Relaxed);
    for h in handles {
        let _ = h.join();
    }
    best
}

// ---------------------------------------------------------------------- tests ---

#[cfg(test)]
mod tests {
    use super::*;

    fn best(fen: &str, depth: i32) -> (String, i32) {
        let mut b = Board::from_fen(fen).unwrap();
        let mut st = SearchState::new(16);
        let tm = TimeMan::infinite();
        let m = search(&mut b, depth, &tm, &mut st).expect("a move");
        (m.uci(), st.last_score)
    }

    #[test]
    fn finds_mate_in_one() {
        let (mv, score) = best("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 3);
        assert_eq!(mv, "a1a8");
        assert_eq!(score, INF - 1);
    }

    #[test]
    fn takes_the_hanging_queen() {
        let (mv, _) = best("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", 3);
        assert_eq!(mv, "e4d5");
    }

    #[test]
    fn repetition_is_a_draw_not_a_loop() {
        // KQ vs K mop-up: search must terminate and make progress rather than
        // shuffling through repeated positions (draw-score availability).
        let (mv, score) = best("7k/8/8/8/8/1q6/8/K7 b - - 0 1", 6);
        assert!(!mv.is_empty());
        assert!(score > 0, "side with the queen should be winning, got {score}");
    }

    #[test]
    fn excluded_root_moves_are_skipped() {
        // Multi-PV exclusion: pass 2 must return a DIFFERENT move than pass 1,
        // and excluding every legal move must yield None (not a repeat).
        let fen = "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"; // exd5 is clearly best
        let mut b = Board::from_fen(fen).unwrap();
        let mut st = SearchState::new(16);
        let tm = TimeMan::infinite();
        let first = search(&mut b, 3, &tm, &mut st).expect("a move");
        assert_eq!(first.uci(), "e4d5");
        st.excluded = vec![(first.from, first.to, first.promotion)];
        let second = search(&mut b, 3, &tm, &mut st).expect("a second-line move");
        assert_ne!(second.uci(), first.uci(), "excluded move came back");
        st.excluded = crate::movegen::legal_moves(&mut b)
            .iter()
            .map(|m| (m.from, m.to, m.promotion))
            .collect();
        assert!(search(&mut b, 3, &tm, &mut st).is_none(),
                "all-excluded must yield no move");
    }

    #[test]
    fn fifty_move_rule_seen_by_search() {
        // halfmove clock at 99: one quiet move triggers the draw in search.
        let mut b = Board::from_fen("7k/8/8/8/8/8/R7/K7 w - - 99 1").unwrap();
        let mut st = SearchState::new(16);
        let tm = TimeMan::infinite();
        let m = search(&mut b, 4, &tm, &mut st);
        assert!(m.is_some()); // still produces a legal move
    }

    #[test]
    fn single_legal_move_is_instant_under_a_deadline() {
        // King in check with exactly one legal reply (Kg1): a timed search
        // must return it immediately without deepening. A far-future deadline
        // proves the return path is the single-move fast path, not the clock.
        // (The original position here — k7/8/8/8/8/8/8/rR5K w — did NOT match
        // this comment: the pinned b1 rook could still slide along rank 1, so
        // ~10 moves were legal and the test silently timed a full depth-12
        // easy-move search instead. Fixed 2026-07-11.)
        let mut b = Board::from_fen("k6r/8/8/8/8/8/6P1/7K w - - 0 1").unwrap();
        let mut st = SearchState::new(16);
        let tm = TimeMan::fixed_ms(60_000);
        let t0 = Instant::now();
        let m = search(&mut b, 64, &tm, &mut st).expect("the forced move");
        assert_eq!(m.uci(), "h1g1");
        assert!(t0.elapsed().as_millis() < 200, "single legal move should be instant");
    }

    #[test]
    fn soft_stop_due_is_a_share_of_the_budget() {
        use std::time::Duration;
        let budget = Duration::from_millis(1000);
        assert!(!soft_stop_due(Duration::from_millis(499), budget, 50));
        assert!(soft_stop_due(Duration::from_millis(500), budget, 50));
        assert!(soft_stop_due(Duration::from_millis(900), budget, 50));
        assert!(!soft_stop_due(Duration::from_millis(900), budget, 95));
        // A deadline already in the past leaves a zero budget: always due.
        assert!(soft_stop_due(Duration::from_millis(1), Duration::ZERO, 50));
    }

    #[test]
    fn fixed_depth_ignores_the_easy_move_exit() {
        // No deadline -> the easy-move/single-legal fast paths are inert, so
        // fixed-depth results (bench, A/B, oracles) stay byte-identical.
        let (mv, _) = best("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", 3);
        assert_eq!(mv, "e4d5");
    }

    #[test]
    fn quiescence_depth_cap_short_circuits_in_check() {
        // At the qply ceiling the guard must return the static eval instead of
        // expanding evasions — the bound that stops perpetual-check recursion
        // from overflowing the stack. White is in check down the open e-file.
        let mut b = Board::from_fen("4r3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mut st = SearchState::new(16);
        assert!(is_in_check(&b, b.side), "test position must be in check");
        let capped = quiescence(&mut st, &mut b, -INF, INF, 0, QS_MAX_PLY);
        let expected =
            crate::eval::evaluate_acc(&mut b, None, true, st.contempt) * b.side as i32;
        assert_eq!(capped, expected, "cap must short-circuit to the static eval");
        // And it must be a finite, non-mate score (proves no runaway recursion).
        assert!(capped.abs() < MATE_BOUND);
    }
}
