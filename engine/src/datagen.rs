//! Self-play training-data generation — Rust port of nnue_train.py's
//! `_play_game`/`generate_training_data` (lines 61-183), emitting the exact
//! CSV the Python trainer consumes: header `fen,score,result`, one row per
//! labeled position, score = depth-N search score, SIDE-TO-MOVE relative,
//! clamped to ±2000; result = White-relative game outcome (+1/0/-1) for rows
//! on the played line. Tree-kid rows (lever 1) were never part of the played
//! game, so they get a score-derived pseudo-result instead of the game's.
//!
//! OOD-coverage levers ported as-is:
//!   random_openings  N unlabeled random plies at the start (opening diversity)
//!   explore_eps      probability of playing a random legal move instead of the
//!                    best one AFTER labeling (teaches the net off-policy junk)
//!
//! Deterministic via --seed (SplitMix64 RNG, no external crates). The Python
//! book-position skip is unnecessary here: the Rust engine has no book, so
//! every labeled row carries a real search score by construction.

use std::io::Write as _;

use crate::board::{Board, EMPTY};
use crate::movegen::{is_in_check, legal_moves};
use crate::search::{iterative_deepening, SearchState, TimeMan};

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, p: f64) -> bool {
        let u = ((self.next() >> 11) as f64) / ((1u64 << 53) as f64);
        u < p
    }
}

/// Game-level termination (port of announce_result's cases):
/// Some(+1/-1) checkmate, Some(0) stalemate or 50-move rule; None = game on.
fn terminal_result(board: &mut Board) -> Option<i32> {
    if legal_moves(board).is_empty() {
        return Some(if is_in_check(board, board.side) {
            -(board.side as i32) // side to move is mated
        } else {
            0 // stalemate
        });
    }
    if board.halfmove_clock >= 100 {
        return Some(0);
    }
    None
}

/// Threefold-ish repetition over the game history: without this, shuffle-prone
/// self-play games ran to the 300-ply cap and every row was stamped with the
/// truncation result (NNUE v5 fix, 2026-07-12).
fn is_repetition_draw(keys: &[u64], key: u64, halfmove_clock: u16) -> bool {
    let window = halfmove_clock as usize;
    let start = keys.len().saturating_sub(window);
    keys[start..].iter().filter(|&&k| k == key).count() >= 2
}

const MAX_MOVES: usize = 300;

fn play_game(
    depth: i32,
    random_openings: u32,
    explore_eps: f64,
    hash_mb: usize,
    tree_kids: u32,
    quiet_only: bool,
    rng: &mut Rng,
) -> Vec<(String, i32, f32)> {
    let mut board = Board::startpos();
    // Fresh state per game so games don't cross-contaminate TTs (Python parity).
    let mut state = SearchState::new(hash_mb);
    // NNUE v5 (2026-07-12): labels must be CONTEMPT-FREE. Datagen used the
    // default 50cp contempt, so every black-to-move label carried the
    // anti-draw distortion - and inference then applied contempt AGAIN on
    // top of a net that had already learned it (double-count). One of the
    // four reasons v4 never beat the handcrafted eval.
    state.contempt = 0;

    // Random opening plies (unlabeled) for opening/OOD diversity.
    for _ in 0..random_openings {
        if terminal_result(&mut board).is_some() {
            break;
        }
        let lm = legal_moves(&mut board);
        if lm.is_empty() {
            break;
        }
        board.make_move(lm[rng.below(lm.len())]);
    }

    state.reps = vec![board.key];
    // (fen, score, per-row result): None = the played game's outcome, filled
    // in at the end; Some(r) = a tree-kid pseudo-result fixed at push time.
    let mut positions: Vec<(String, i32, Option<f32>)> = Vec::with_capacity(128);
    let mut result = 0i32;

    let mut decided = false;
    for _ in 0..MAX_MOVES {
        if let Some(r) = terminal_result(&mut board) {
            result = r;
            decided = true;
            break;
        }
        if is_repetition_draw(&state.reps, board.key, board.halfmove_clock) {
            result = 0;
            decided = true;
            break;
        }
        let fen = board.to_fen();
        let in_check_now = is_in_check(&board, board.side);
        let tm = TimeMan::infinite();
        let Some(best) = iterative_deepening(&mut board, depth, &tm, &mut state) else {
            break;
        };
        // Quiet filter (the step every serious NNUE pipeline has): a net used
        // as a STATIC judge must train on positions where the static truth
        // matches the search label. Positions in check, or whose best move is
        // a capture/promotion, have tactics baked into their search score --
        // labeling them teaches "hanging pieces are fine" and the net collapses
        // (the -800/-636 family of failures). quiet_only skips them.
        let is_quiet = !in_check_now && best.captured == EMPTY && best.promotion == EMPTY;
        if !quiet_only || is_quiet {
            // stm-relative SEARCH score, clamped so mate scores don't blow up
            // the regression target (Python parity).
            positions.push((fen, state.last_score.clamp(-2000, 2000), None));
        }

        // Tree labeling (lever 1): also label up to `tree_kids` random OTHER
        // child positions with their own (shallower) search scores. These are
        // exactly the off-PV, search-visited positions the net never sees in
        // plain self-play — the OOD blind spot the -800/-636 nets kept losing to.
        if tree_kids > 0 {
            let lm = legal_moves(&mut board);
            let kid_depth = (depth - 2).max(2);
            for _ in 0..tree_kids {
                if lm.is_empty() {
                    break;
                }
                let km = lm[rng.below(lm.len())];
                let undo = board.make_move(km);
                // Isolate the child search's rep-stack effects completely.
                let save = state.reps.len();
                state.reps.push(board.key);
                let kid_in_check = is_in_check(&board, board.side);
                let tm = TimeMan::infinite();
                let got = iterative_deepening(&mut board, kid_depth, &tm, &mut state);
                state.reps.truncate(save);
                // The quiet filter applies to kid rows too (same poison risk).
                let kid_quiet = got.map_or(false, |m| {
                    !kid_in_check && m.captured == EMPTY && m.promotion == EMPTY
                });
                if got.is_some() && (!quiet_only || kid_quiet) {
                    // last_score is stm-relative for the CHILD position: the
                    // exact label convention the trainer expects for its row.
                    // The kid was never part of the played game, so it must
                    // NOT inherit the game outcome (a hung-queen kid in a won
                    // game would be labeled "winning"). Give it a
                    // score-derived pseudo-result — white-relative, so the
                    // trainer's 0.6*score + 0.4*result*stm_sign*600 target
                    // stays ~= the kid's own search score.
                    let kid_score = state.last_score.clamp(-2000, 2000);
                    let pseudo = (board.side as f32) * (kid_score as f32 / 600.0);
                    positions.push((board.to_fen(), kid_score,
                                    Some(pseudo.clamp(-1.0, 1.0))));
                }
                board.unmake_move(km, undo);
            }
        }

        // OOD perturbation: position already labeled correctly above.
        let mv = if explore_eps > 0.0 && rng.chance(explore_eps) {
            let lm = legal_moves(&mut board);
            if lm.is_empty() { best } else { lm[rng.below(lm.len())] }
        } else {
            best
        };
        board.make_move(mv);
        state.reps.push(board.key);
    }

    if !decided {
        // Hit the 300-ply cap with no terminal result: the game outcome is
        // UNKNOWN, and stamping `0` taught the net that unresolved games are
        // draws (NNUE v5 fix). Drop the rows whose label depends on it.
        return positions
            .into_iter()
            .filter_map(|(f, s, r)| r.map(|rr| (f, s, rr)))
            .collect();
    }
    positions
        .into_iter()
        .map(|(f, s, r)| (f, s, r.unwrap_or(result as f32)))
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub fn datagen(
    games: u32,
    depth: i32,
    output: &str,
    seed: u64,
    random_openings: u32,
    explore_eps: f64,
    append: bool,
    hash_mb: usize,
    tree_kids: u32,
    quiet_only: bool,
) -> std::io::Result<()> {
    let exists = std::fs::metadata(output).map(|m| m.len() > 0).unwrap_or(false);
    let fresh = !(exists && append);
    if exists {
        if append {
            eprintln!(
                "[datagen] WARNING: appending to existing {output} — label \
                 convention (stm-relative) must match"
            );
        } else {
            eprintln!("[datagen] WARNING: overwriting existing {output}");
        }
    }
    let mut f = std::io::BufWriter::new(
        std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(!fresh)
            .truncate(fresh)
            .open(output)?,
    );
    if fresh {
        writeln!(f, "fen,score,result")?;
    }

    println!(
        "[datagen] {games} games at depth {depth} -> {output} (seed {seed}, \
         random_openings {random_openings}, explore_eps {explore_eps}, \
         tree_kids {tree_kids}, quiet_only {quiet_only})"
    );
    let mut rng = Rng::new(seed);
    let t0 = std::time::Instant::now();
    let mut total = 0usize;
    for g in 0..games {
        let gt0 = std::time::Instant::now();
        let rows =
            play_game(depth, random_openings, explore_eps, hash_mb, tree_kids, quiet_only, &mut rng);
        for (fen, score, result) in &rows {
            writeln!(f, "{fen},{score},{result}")?;
        }
        f.flush()?;
        total += rows.len();
        println!(
            "  game {:4}/{games}  pos {:3}  total {total:7}  ({:.1}s)",
            g + 1,
            rows.len(),
            gt0.elapsed().as_secs_f64()
        );
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[datagen] done — {total} positions, {games} games in {dt:.1}s \
         ({:.1} games/min)",
        games as f64 / (dt / 60.0)
    );
    Ok(())
}
