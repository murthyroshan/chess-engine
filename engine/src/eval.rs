//! Handcrafted evaluation — verbatim port of yourfish.py 384-592.
//! Tapered mg/eg blend by phase, plus pawn structure, king safety, rooks,
//! bishop pair, mobility, tempo, and low-material endgame knowledge.
//!
//! Sign convention: white-relative score; the STM contempt (-`contempt` when
//! black to move) is folded in, exactly like Python's hardcoded -50. The
//! oracle values in ../oracles/oracles_eval.json were captured at contempt=50.
//!
//! ⚠ The three blend/scale divisions use div_euclid (floor), NOT Rust's
//! truncating `/` — Python `//` floors and eval scores go negative.

use crate::board::*;
use crate::movegen::{generate_moves, BISHOP_DIRS, KING_DIRS, KNIGHT_DIRS, ROOK_DIRS};
use std::sync::OnceLock;

pub const DEFAULT_CONTEMPT: i32 = 50;

// ------------------------------------------------------- tunable parameters ---
// Every scalar the Texel tuner may adjust, in one struct. `Default` is the
// shipped hand-tuned eval; with no params file loaded the engine is
// bit-identical to the constants it replaced (bench + oracle tests prove it).

#[derive(Clone, Debug)]
pub struct EvalParams {
    // material (pawn fixed at 100 as the cp anchor; king not tunable)
    pub piece_n: i32,
    pub piece_b: i32,
    pub piece_r: i32,
    pub piece_q: i32,
    // pawn structure
    pub doubled: i32,
    pub isolated: i32,
    pub passed: [i32; 9],
    // king safety (pawn shield / open files near king)
    pub shield_pawn: i32,
    pub king_open_file: i32,
    pub king_open_file_extra: i32,
    // king attack (superlinear pressure term)
    pub katt_div: i32,
    pub katt_cap: i32,
    // rooks
    pub rook_open: i32,
    pub rook_open_extra: i32,
    pub rook_seventh: i32,
    // misc
    pub bishop_pair: i32,
    pub mobility: i32,
    pub tempo: i32,
    // NEW terms (default 0 = term off = shipped behavior; enabled via
    // --evalparams for gating, defaults flipped only after a winning A/B)
    pub rook_behind_passer: i32,
    pub passed_blocker_pct: i32,
    pub knight_outpost: i32,
    // per-piece-type PST scale, percent (100 = shipped tables)
    pub pst_pct: [i32; 6], // P N B R Q K
}

impl Default for EvalParams {
    fn default() -> EvalParams {
        EvalParams {
            piece_n: 320, piece_b: 330, piece_r: 500, piece_q: 900,
            doubled: 10, isolated: 15,
            passed: [0, 0, 0, 10, 20, 40, 70, 120, 0],
            shield_pawn: 10, king_open_file: 15, king_open_file_extra: 10,
            katt_div: 3, katt_cap: 44,
            rook_open: 20, rook_open_extra: 15, rook_seventh: 20,
            bishop_pair: 50, mobility: 2, tempo: 15,
            rook_behind_passer: 0, passed_blocker_pct: 0, knight_outpost: 0,
            pst_pct: [100; 6],
        }
    }
}

static PARAMS: OnceLock<EvalParams> = OnceLock::new();

#[inline(always)]
fn params() -> &'static EvalParams {
    PARAMS.get_or_init(EvalParams::default)
}

/// Load tuner parameters from a `name value` per-line file. Must be called
/// before the first evaluation (main does this while parsing argv). Unknown
/// names are FATAL — a typo silently ignored would poison a tuning run.
pub fn load_eval_params(path: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut p = EvalParams::default();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let (name, val) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
        let v: i32 = val.parse().map_err(|_| format!("line {}: bad value {val:?}", ln + 1))?;
        match name {
            "piece_n" => p.piece_n = v,
            "piece_b" => p.piece_b = v,
            "piece_r" => p.piece_r = v,
            "piece_q" => p.piece_q = v,
            "doubled" => p.doubled = v,
            "isolated" => p.isolated = v,
            "passed_3" => p.passed[3] = v,
            "passed_4" => p.passed[4] = v,
            "passed_5" => p.passed[5] = v,
            "passed_6" => p.passed[6] = v,
            "passed_7" => p.passed[7] = v,
            "shield_pawn" => p.shield_pawn = v,
            "king_open_file" => p.king_open_file = v,
            "king_open_file_extra" => p.king_open_file_extra = v,
            "katt_div" => p.katt_div = v.max(1),
            "katt_cap" => p.katt_cap = v,
            "rook_open" => p.rook_open = v,
            "rook_open_extra" => p.rook_open_extra = v,
            "rook_seventh" => p.rook_seventh = v,
            "bishop_pair" => p.bishop_pair = v,
            "mobility" => p.mobility = v,
            "tempo" => p.tempo = v,
            "rook_behind_passer" => p.rook_behind_passer = v,
            "passed_blocker_pct" => p.passed_blocker_pct = v.clamp(0, 100),
            "knight_outpost" => p.knight_outpost = v,
            "pst_pawn_pct" => p.pst_pct[0] = v,
            "pst_knight_pct" => p.pst_pct[1] = v,
            "pst_bishop_pct" => p.pst_pct[2] = v,
            "pst_rook_pct" => p.pst_pct[3] = v,
            "pst_queen_pct" => p.pst_pct[4] = v,
            "pst_king_pct" => p.pst_pct[5] = v,
            _ => return Err(format!("line {}: unknown param {name:?}", ln + 1)),
        }
    }
    PARAMS
        .set(p)
        .map_err(|_| "eval params already initialized (load before first eval)".to_string())
}

#[inline(always)]
pub fn piece_value(p: i8) -> i32 {
    let pr = params();
    match p {
        WP => 100, WN => pr.piece_n, WB => pr.piece_b, WR => pr.piece_r,
        WQ => pr.piece_q, WK => 20000,
        BP => -100, BN => -pr.piece_n, BB => -pr.piece_b, BR => -pr.piece_r,
        BQ => -pr.piece_q, BK => -20000,
        _ => 0,
    }
}

// --------------------------------------------------------------- PSTs ------
// Flat 64-int tables exactly as in Python; visually laid out rank 8 -> rank 1
// for WHITE after _pst_index's flip.

#[rustfmt::skip]
const MG_PAWN: [i32; 64] = [
    0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10,
    5,5,10,25,25,10,5,5, 0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5,
    5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0,
];
#[rustfmt::skip]
const EG_PAWN: [i32; 64] = [
    0,0,0,0,0,0,0,0, 80,80,80,80,80,80,80,80, 50,50,50,50,50,50,50,50,
    30,30,30,30,30,30,30,30, 20,20,20,20,20,20,20,20, 10,10,10,10,10,10,10,10,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
];
#[rustfmt::skip]
const MG_KNIGHT: [i32; 64] = [
    -50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,0,0,0,-20,-40, -30,0,10,15,15,10,0,-30,
    -30,5,15,20,20,15,5,-30, -30,0,15,20,20,15,0,-30, -30,5,10,15,15,10,5,-30,
    -40,-20,0,5,5,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50,
];
const EG_KNIGHT: [i32; 64] = MG_KNIGHT;
#[rustfmt::skip]
const MG_BISHOP: [i32; 64] = [
    -20,-10,-10,-10,-10,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,10,10,5,0,-10,
    -10,5,5,10,10,5,5,-10, -10,0,10,10,10,10,0,-10, -10,10,10,10,10,10,10,-10,
    -10,5,0,0,0,0,5,-10, -20,-10,-10,-10,-10,-10,-10,-20,
];
const EG_BISHOP: [i32; 64] = MG_BISHOP;
#[rustfmt::skip]
const MG_ROOK: [i32; 64] = [
    0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5,
    -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5,
    -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0,
];
const EG_ROOK: [i32; 64] = [0; 64];
#[rustfmt::skip]
const MG_QUEEN: [i32; 64] = [
    -20,-10,-10,-5,-5,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,5,5,5,0,-10,
    -5,0,5,5,5,5,0,-5, 0,0,5,5,5,5,0,-5, -10,5,5,5,5,5,0,-10,
    -10,0,5,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20,
];
const EG_QUEEN: [i32; 64] = MG_QUEEN;
#[rustfmt::skip]
const MG_KING: [i32; 64] = [
    -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20, -10,-20,-20,-20,-20,-20,-20,-10,
    20,20,0,0,0,0,20,20, 20,30,10,0,0,10,30,20,
];
#[rustfmt::skip]
const EG_KING: [i32; 64] = [
    -50,-40,-30,-20,-20,-30,-40,-50, -30,-20,-10,0,0,-10,-20,-30,
    -30,-10,20,30,30,20,-10,-30, -30,-10,30,40,40,30,-10,-30,
    -30,-10,30,40,40,30,-10,-30, -30,-10,20,30,30,20,-10,-30,
    -30,-30,0,0,0,0,-30,-30, -50,-30,-30,-30,-30,-30,-30,-50,
];

#[inline(always)]
fn pst_index(square: usize, color: i8) -> usize {
    let r = rank_of(square) - 1;
    let f = file_of(square);
    if color == 1 { ((7 - r) * 8 + f) as usize } else { (r * 8 + f) as usize }
}

// ------------------------------------------------------------ pawn terms ---

/// Returns (pawn structure score, white per-file counts, black per-file counts).
/// Passed-pawn bonus comes from `params().passed`, indexed by rank 1..=8
/// (white view; black uses 9-rank).
pub fn analyze_pawns(board: &Board) -> (i32, [i32; 8], [i32; 8]) {
    let mb = &board.mailbox;
    let mut score = 0;
    let mut wp: Vec<usize> = Vec::with_capacity(8);
    let mut bp: Vec<usize> = Vec::with_capacity(8);
    let mut wf = [0i32; 8];
    let mut bf = [0i32; 8];
    for s in 20..100usize {
        match mb[s] {
            WP => {
                wp.push(s);
                wf[file_of(s) as usize] += 1;
            }
            BP => {
                bp.push(s);
                bf[file_of(s) as usize] += 1;
            }
            _ => {}
        }
    }
    let pr = params();
    for &s in &wp {
        let f = file_of(s);
        let r = rank_of(s);
        if wf[f as usize] > 1 {
            score -= pr.doubled;
        }
        let iso = !((f > 0 && wf[(f - 1) as usize] > 0) || (f < 7 && wf[(f + 1) as usize] > 0));
        if iso {
            score -= pr.isolated;
        }
        if bp.iter().all(|&b| (file_of(b) - f).abs() > 1 || rank_of(b) <= r) {
            let mut bonus = pr.passed[r as usize];
            // Blockaded passer: an enemy piece on the stop square kills most
            // of a passer's value (it can't advance and ties nothing down).
            if pr.passed_blocker_pct > 0 && r < 8 {
                let occ = mb[sq(r + 1, f)];
                if occ != EMPTY && occ != OFF_BOARD && occ < 0 {
                    bonus = bonus * (100 - pr.passed_blocker_pct) / 100;
                }
            }
            score += bonus;
            // Rook behind its own passer (Tarrasch): the rook pushes the pawn
            // and gains range as it advances. First piece behind must be it.
            if pr.rook_behind_passer > 0 {
                let mut rr = r - 1;
                while rr >= 1 {
                    let q = mb[sq(rr, f)];
                    if q != EMPTY {
                        if q == WR {
                            score += pr.rook_behind_passer;
                        }
                        break;
                    }
                    rr -= 1;
                }
            }
        }
    }
    for &s in &bp {
        let f = file_of(s);
        let r = rank_of(s);
        if bf[f as usize] > 1 {
            score += pr.doubled;
        }
        let iso = !((f > 0 && bf[(f - 1) as usize] > 0) || (f < 7 && bf[(f + 1) as usize] > 0));
        if iso {
            score += pr.isolated;
        }
        if wp.iter().all(|&w| (file_of(w) - f).abs() > 1 || rank_of(w) >= r) {
            let mut bonus = pr.passed[(9 - r) as usize];
            if pr.passed_blocker_pct > 0 && r > 1 {
                let occ = mb[sq(r - 1, f)];
                if occ != EMPTY && occ != OFF_BOARD && occ > 0 {
                    bonus = bonus * (100 - pr.passed_blocker_pct) / 100;
                }
            }
            score -= bonus;
            if pr.rook_behind_passer > 0 {
                let mut rr = r + 1;
                while rr <= 8 {
                    let q = mb[sq(rr, f)];
                    if q != EMPTY {
                        if q == BR {
                            score -= pr.rook_behind_passer;
                        }
                        break;
                    }
                    rr += 1;
                }
            }
        }
    }
    (score, wf, bf)
}

pub fn evaluate_king_safety(board: &Board, wf: &[i32; 8], bf: &[i32; 8]) -> i32 {
    let mb = &board.mailbox;
    let mut score = 0;
    let wk_sq = board.king_sq[0] as usize;
    let bk_sq = board.king_sq[1] as usize;
    let pr = params();
    if wk_sq != 0 {
        let f = file_of(wk_sq);
        let r = rank_of(wk_sq);
        for df in [-1, 0, 1] {
            for dr in [1, 2] {
                if (0..=7).contains(&(f + df))
                    && (1..=8).contains(&(r + dr))
                    && mb[sq(r + dr, f + df)] == WP
                {
                    score += pr.shield_pawn;
                }
            }
            if (0..=7).contains(&(f + df)) && wf[(f + df) as usize] == 0 {
                score -= pr.king_open_file
                    + if bf[(f + df) as usize] == 0 { pr.king_open_file_extra } else { 0 };
            }
        }
    }
    if bk_sq != 0 {
        let f = file_of(bk_sq);
        let r = rank_of(bk_sq);
        for df in [-1, 0, 1] {
            for dr in [-1, -2] {
                if (0..=7).contains(&(f + df))
                    && (1..=8).contains(&(r + dr))
                    && mb[sq(r + dr, f + df)] == BP
                {
                    score -= pr.shield_pawn;
                }
            }
            if (0..=7).contains(&(f + df)) && bf[(f + df) as usize] == 0 {
                score += pr.king_open_file
                    + if wf[(f + df) as usize] == 0 { pr.king_open_file_extra } else { 0 };
            }
        }
    }
    score
}

/// Weighted count of `by_side` pieces attacking a single square, using the same
/// ray/jump geometry as `is_square_attacked` but summing per-attacker weights
/// instead of early-returning. Queen counts once (via whichever ray reaches).
fn square_attack_units(board: &Board, square: usize, by_side: i8) -> i32 {
    let mb = &board.mailbox;
    let sq_i = square as i32;
    let mut units = 0;
    let (pawn, knight, bishop, rook, queen) = if by_side == 1 {
        (WP, WN, WB, WR, WQ)
    } else {
        (BP, BN, BB, BR, BQ)
    };
    let pawn_dirs: [i32; 2] = if by_side == 1 { [9, 11] } else { [-9, -11] };
    for d in pawn_dirs {
        if mb[(sq_i + d) as usize] == pawn {
            units += 1;
        }
    }
    for d in KNIGHT_DIRS {
        if mb[(sq_i + d) as usize] == knight {
            units += 2;
        }
    }
    for d in BISHOP_DIRS {
        let mut t = sq_i + d;
        loop {
            let dest = mb[t as usize];
            if dest == bishop {
                units += 2;
                break;
            }
            if dest == queen {
                units += 4;
                break;
            }
            if dest != EMPTY {
                break;
            }
            t += d;
        }
    }
    for d in ROOK_DIRS {
        let mut t = sq_i + d;
        loop {
            let dest = mb[t as usize];
            if dest == rook {
                units += 3;
                break;
            }
            if dest == queen {
                units += 4;
                break;
            }
            if dest != EMPTY {
                break;
            }
            t += d;
        }
    }
    units
}

/// Weighted attacker pressure by `by_side` on the king's zone (the king square
/// and its 8 neighbours that are on the board).
fn king_zone_pressure(board: &Board, king_sq: usize, by_side: i8) -> i32 {
    let mut units = square_attack_units(board, king_sq, by_side);
    for d in KING_DIRS {
        let z = (king_sq as i32 + d) as usize;
        if board.mailbox[z] != OFF_BOARD {
            units += square_attack_units(board, z, by_side);
        }
    }
    units
}

/// Superlinear map from weighted attacker units to a centipawn danger penalty,
/// capped. A lone piece is cheap; a swarm is disproportionately dangerous — the
/// classic king-safety shape. `katt_div` is the tuning knob.
fn king_danger_cp(units: i32) -> i32 {
    let pr = params();
    let u = units.min(pr.katt_cap);
    u * u / pr.katt_div
}

/// King-attacker term missing from the old pawn-shield-only king safety: enemy
/// pieces bearing on the squares around each king. White-relative (+ = White
/// pressuring Black's king). Middlegame term — blended into `mg` only, like the
/// existing king-safety term. This is what lets the eval smell a mating attack
/// forming (e.g. the ...Qxd4?? into Bg6# loss) instead of grabbing material.
pub fn evaluate_king_attack(board: &Board) -> i32 {
    let wk = board.king_sq[0] as usize;
    let bk = board.king_sq[1] as usize;
    let on_black = if bk != 0 {
        king_danger_cp(king_zone_pressure(board, bk, 1))
    } else {
        0
    };
    let on_white = if wk != 0 {
        king_danger_cp(king_zone_pressure(board, wk, -1))
    } else {
        0
    };
    on_black - on_white
}

pub fn evaluate_rooks(board: &Board, wf: &[i32; 8], bf: &[i32; 8]) -> i32 {
    let mb = &board.mailbox;
    let mut score = 0;
    let pr = params();
    for s in 20..100usize {
        let p = mb[s];
        if p == WR {
            let f = file_of(s) as usize;
            if wf[f] == 0 {
                score += pr.rook_open + if bf[f] == 0 { pr.rook_open_extra } else { 0 };
            }
            if rank_of(s) == 7 {
                score += pr.rook_seventh;
            }
        } else if p == BR {
            let f = file_of(s) as usize;
            if bf[f] == 0 {
                score -= pr.rook_open + if wf[f] == 0 { pr.rook_open_extra } else { 0 };
            }
            if rank_of(s) == 2 {
                score -= pr.rook_seventh;
            }
        }
    }
    score
}

pub fn evaluate_bishops(board: &Board) -> i32 {
    let mut wb = 0;
    let mut bb = 0;
    for s in 20..100usize {
        match board.mailbox[s] {
            WB => wb += 1,
            BB => bb += 1,
            _ => {}
        }
    }
    let pair = params().bishop_pair;
    (if wb >= 2 { pair } else { 0 }) - (if bb >= 2 { pair } else { 0 })
}

/// +2 per pseudo-legal N/B/R/Q move for White, -2 for Black. Temporarily
/// flips side to generate for both colors, exactly like Python.
pub fn evaluate_mobility(board: &mut Board) -> i32 {
    let mob = params().mobility;
    let orig = board.side;
    let mut score = 0;
    board.side = 1;
    for m in generate_moves(board) {
        if matches!(m.piece.abs(), p if p == WN || p == WB || p == WR || p == WQ) {
            score += mob;
        }
    }
    board.side = -1;
    for m in generate_moves(board) {
        if matches!(m.piece.abs(), p if p == WN || p == WB || p == WR || p == WQ) {
            score -= mob;
        }
    }
    board.side = orig;
    score
}

/// Knight outposts (middlegame): a knight on ranks 4-6 (own view), defended
/// by a friendly pawn, on a square no enemy pawn can ever attack (no enemy
/// pawn ahead on an adjacent file). Default weight 0 = term off.
pub fn evaluate_outposts(board: &Board) -> i32 {
    let pr = params();
    if pr.knight_outpost == 0 {
        return 0;
    }
    let mb = &board.mailbox;
    let mut score = 0;
    for s in 20..100usize {
        let p = mb[s];
        if p != WN && p != BN {
            continue;
        }
        let f = file_of(s);
        let r = rank_of(s);
        if p == WN && (4..=6).contains(&r) {
            let defended = (f > 0 && mb[sq(r - 1, f - 1)] == WP)
                || (f < 7 && mb[sq(r - 1, f + 1)] == WP);
            if !defended {
                continue;
            }
            let mut safe = true;
            for rr in (r + 1)..=8 {
                if (f > 0 && mb[sq(rr, f - 1)] == BP) || (f < 7 && mb[sq(rr, f + 1)] == BP) {
                    safe = false;
                    break;
                }
            }
            if safe {
                score += pr.knight_outpost;
            }
        } else if p == BN && (3..=5).contains(&r) {
            let defended = (f > 0 && mb[sq(r + 1, f - 1)] == BP)
                || (f < 7 && mb[sq(r + 1, f + 1)] == BP);
            if !defended {
                continue;
            }
            let mut safe = true;
            for rr in 1..r {
                if (f > 0 && mb[sq(rr, f - 1)] == WP) || (f < 7 && mb[sq(rr, f + 1)] == WP) {
                    safe = false;
                    break;
                }
            }
            if safe {
                score -= pr.knight_outpost;
            }
        }
    }
    score
}

pub fn get_game_phase(board: &Board) -> i32 {
    let mut phase = 0;
    for s in 20..100usize {
        match board.mailbox[s].abs() {
            p if p == WN || p == WB => phase += 1,
            p if p == WR => phase += 2,
            p if p == WQ => phase += 4,
            _ => {}
        }
    }
    phase.min(24)
}

// -------------------------------------------------------- endgame terms ----

/// Drive the losing king toward edges/corners; index (rank-1)*8+file.
#[rustfmt::skip]
const PUSH_TO_EDGE: [i32; 64] = [
    100, 90, 80, 70, 70, 80, 90,100,
     90, 70, 60, 50, 50, 60, 70, 90,
     80, 60, 40, 30, 30, 40, 60, 80,
     70, 50, 30, 20, 20, 30, 50, 70,
     70, 50, 30, 20, 20, 30, 50, 70,
     80, 60, 40, 30, 30, 40, 60, 80,
     90, 70, 60, 50, 50, 60, 70, 90,
    100, 90, 80, 70, 70, 80, 90,100,
];
/// Reward the strong king closing in; index = Chebyshev distance.
const PUSH_CLOSE: [i32; 8] = [0, 90, 70, 50, 35, 20, 10, 0];

/// None -> dead draw (evaluate returns 0).
/// Some((eg_adjust, scale_num, scale_den)) otherwise.
pub fn evaluate_endgame(board: &Board) -> Option<(i32, i32, i32)> {
    let mb = &board.mailbox;
    let (mut wk, mut bk) = (0usize, 0usize);
    let (mut wn, mut wb, mut wr, mut wq, mut wp) = (0, 0, 0, 0, 0);
    let (mut bn, mut bb, mut br, mut bq, mut bp) = (0, 0, 0, 0, 0);
    let (mut wbsq, mut bbsq): (i32, i32) = (-1, -1);
    for s in 20..100usize {
        match mb[s] {
            WK => wk = s,
            BK => bk = s,
            WP => wp += 1,
            WN => wn += 1,
            WB => { wb += 1; wbsq = s as i32; }
            WR => wr += 1,
            WQ => wq += 1,
            BP => bp += 1,
            BN => bn += 1,
            BB => { bb += 1; bbsq = s as i32; }
            BR => br += 1,
            BQ => bq += 1,
            _ => {}
        }
    }
    let w_minor = wn + wb;
    let b_minor = bn + bb;
    let w_major = wr + wq;
    let b_major = br + bq;

    // Insufficient material: dead draws.
    if wp == 0 && bp == 0 && w_major == 0 && b_major == 0 {
        if w_minor <= 1 && b_minor <= 1 {
            return None;
        }
        if (wn == 2 && w_minor == 2 && b_minor == 0) || (bn == 2 && b_minor == 2 && w_minor == 0) {
            return None;
        }
    }

    // Lone-king mate-driving.
    let mopup = |strong_k: usize, weak_k: usize| -> i32 {
        let wf = file_of(weak_k);
        let wr_ = rank_of(weak_k) - 1;
        let sf = file_of(strong_k);
        let sr = rank_of(strong_k) - 1;
        let kd = (sf - wf).abs().max((sr - wr_).abs());
        PUSH_TO_EDGE[(wr_ * 8 + wf) as usize] + PUSH_CLOSE[kd as usize]
    };
    let strong_white = w_major >= 1 || w_minor >= 2;
    let strong_black = b_major >= 1 || b_minor >= 2;
    // The wk/bk != 0 guards protect against king-less positions (malformed
    // FENs over UCI); Python would raise IndexError here.
    if bp == 0 && b_minor == 0 && b_major == 0 && strong_white && wk != 0 && bk != 0 {
        return Some((mopup(wk, bk), 1, 1)); // White mates a bare Black king
    }
    if wp == 0 && w_minor == 0 && w_major == 0 && strong_black && wk != 0 && bk != 0 {
        return Some((-mopup(bk, wk), 1, 1)); // Black mates a bare White king
    }

    // Opposite-coloured bishops: halve the score.
    if wb == 1 && bb == 1 && wn == 0 && bn == 0 && w_major == 0 && b_major == 0
        && wbsq >= 0 && bbsq >= 0
    {
        let light_w = (file_of(wbsq as usize) + rank_of(wbsq as usize)) & 1;
        let light_b = (file_of(bbsq as usize) + rank_of(bbsq as usize)) & 1;
        if light_w != light_b {
            return Some((0, 1, 2));
        }
    }
    Some((0, 1, 1))
}

// ---------------------------------------------------------------- master ---

/// Full evaluation, white-relative, contempt folded in (port of yourfish.py
/// 553-592). If an NNUE net is loaded it takes over entirely, exactly like
/// Python's `if _nnue_weights is not None` short-circuit.
pub fn evaluate(board: &mut Board, quiescence: bool, contempt: i32) -> i32 {
    if let Some(score) = crate::nnue::nnue_eval_if_loaded(board, contempt) {
        return score;
    }
    evaluate_handcrafted(board, quiescence, contempt)
}

/// Search-path evaluation: identical result to `evaluate`, but when an NNUE
/// net is loaded AND the search supplies its incrementally-maintained
/// accumulator, the fast path skips the full rebuild (the 9.3x fix).
pub fn evaluate_acc(
    board: &mut Board,
    acc: Option<&crate::nnue::AccPair>,
    quiescence: bool,
    contempt: i32,
) -> i32 {
    if let Some(pair) = acc {
        if let Some(score) = crate::nnue::nnue_eval_from_acc(board, pair, contempt) {
            return score;
        }
    }
    evaluate(board, quiescence, contempt)
}

/// The handcrafted path (always available; the A/B baseline at M7).
pub fn evaluate_handcrafted(board: &mut Board, quiescence: bool, contempt: i32) -> i32 {
    let (mut mg_mat, mut eg_mat, mut mg_pst, mut eg_pst) = (0, 0, 0, 0);
    for s in 20..100usize {
        let p = board.mailbox[s];
        if p == OFF_BOARD || p == EMPTY {
            continue;
        }
        let color: i32 = if p > 0 { 1 } else { -1 };
        let mat = piece_value(p);
        mg_mat += mat;
        eg_mat += mat;
        let idx = pst_index(s, if p > 0 { 1 } else { -1 });
        let (mg_t, eg_t, pt): (&[i32; 64], &[i32; 64], usize) = match p.abs() {
            x if x == WP => (&MG_PAWN, &EG_PAWN, 0),
            x if x == WN => (&MG_KNIGHT, &EG_KNIGHT, 1),
            x if x == WB => (&MG_BISHOP, &EG_BISHOP, 2),
            x if x == WR => (&MG_ROOK, &EG_ROOK, 3),
            x if x == WQ => (&MG_QUEEN, &EG_QUEEN, 4),
            _ => (&MG_KING, &EG_KING, 5),
        };
        let pct = params().pst_pct[pt];
        mg_pst += mg_t[idx] * color * pct / 100;
        eg_pst += eg_t[idx] * color * pct / 100;
    }
    let (pawn_score, wf, bf) = analyze_pawns(board);
    let ks = evaluate_king_safety(board, &wf, &bf);
    let rooks = evaluate_rooks(board, &wf, &bf);
    let bishops = evaluate_bishops(board);
    let mobility = if quiescence { 0 } else { evaluate_mobility(board) };
    // King-attacker pressure: enemy pieces bearing on the king zone. The old
    // king-safety term saw only the pawn shield, so the eval would grab material
    // while walking into a mating attack (...Qxd4?? into Bg6#). Middlegame term,
    // White-relative — into `mg` only, like king safety.
    let king_attack = evaluate_king_attack(board);
    // Knight outposts: middlegame term like katt (an outpost's value fades as
    // pieces come off). Zero-weight by default.
    let outposts = evaluate_outposts(board);
    let tempo = if board.side == 1 { params().tempo } else { -params().tempo };
    let phase = get_game_phase(board);

    let mg = mg_mat + mg_pst + ks + pawn_score + rooks + bishops + mobility + tempo
        + king_attack + outposts;
    let eg = eg_mat + eg_pst + pawn_score + rooks + bishops + mobility + tempo;
    // Python // is floor division — div_euclid, NOT the truncating `/`.
    let mut score = (mg * phase + eg * (24 - phase)).div_euclid(24);
    if phase <= 6 {
        match evaluate_endgame(board) {
            None => return 0, // dead draw (insufficient material)
            Some((eg_adj, sn, sd)) => {
                score = (score * sn).div_euclid(sd) + (eg_adj * (24 - phase)).div_euclid(24);
            }
        }
    }
    // Contempt no longer lives in the eval. It used to subtract `contempt`
    // whenever BLACK was to move - so a 50cp anti-draw bonus for Black is a
    // 50cp DRAW bonus for White, i.e. the engine was draw-seeking as White.
    // It also made every score wobble +-50cp with leaf parity (exactly the
    // aspiration half-window), forcing pointless re-searches. Draws are now
    // scored -contempt at the draw sites in search.rs, symmetric for both
    // colours (2026-07-11 review finding #3).
    let _ = contempt;
    score
}

// ------------------------------------------------------------------ tests ---

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_division_matches_python() {
        // The trap this module exists to avoid: -7 // 24 == -1 in Python.
        assert_eq!((-7i32).div_euclid(24), -1);
        assert_eq!((-7i32) / 24, 0); // what naive Rust would do
        assert_eq!((-25i32).div_euclid(2), -13); // OCB halving of a negative score
    }

    #[test]
    fn startpos_eval_is_symmetric_plus_tempo() {
        let mut b = Board::startpos();
        // Startpos: everything cancels except tempo (+15), oracle says 15.
        assert_eq!(evaluate(&mut b, false, DEFAULT_CONTEMPT), 15);
    }

    #[test]
    fn dead_draw_is_zero() {
        for fen in [
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",      // K vs K
            "4k3/8/8/8/8/8/8/2B1K3 w - - 0 1",    // KB vs K
            "4k3/8/8/8/8/8/8/1N2K3 b - - 0 1",    // KN vs K, black to move
        ] {
            let mut b = Board::from_fen(fen).unwrap();
            assert_eq!(evaluate(&mut b, false, DEFAULT_CONTEMPT), 0, "{fen}");
        }
    }

    #[test]
    fn mopup_prefers_cornered_king() {
        // KQ vs K: black king on edge should score higher for white than centered.
        let mut center = Board::from_fen("8/8/8/4k3/8/8/4KQ2/8 w - - 0 1").unwrap();
        let mut corner = Board::from_fen("k7/8/8/8/8/8/4KQ2/8 w - - 0 1").unwrap();
        let c = evaluate(&mut center, false, DEFAULT_CONTEMPT);
        let e = evaluate(&mut corner, false, DEFAULT_CONTEMPT);
        assert!(e > c, "corner {e} should beat center {c}");
    }
}
