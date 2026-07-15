//! UCI protocol loop — port of yourfish.py 1191-1247 plus the planned extras:
//! `info` lines per iteration (in search.rs), `setoption` for Hash/Contempt,
//! `go infinite`, and a working `stop`. Time allocation matches Python
//! exactly: movetime used directly, else (clock/30 + inc) − 50ms, floor 10ms.
//!
//! Threading model: the main thread owns stdin, the authoritative Board and
//! the game-history keys; each `go` clones them into a search thread that
//! locks the shared SearchState for the whole search (TT stays warm across
//! moves; `ucinewgame` replaces it).

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::board::Board;
use crate::movegen::legal_moves;
use crate::search::{search_smp, SearchState, TimeMan};

fn send(s: &str) {
    println!("{s}");
    let _ = io::stdout().flush();
}

/// Tiny opening book (port of Python's OPENING_BOOK, yourfish.py 1039-1044),
/// keyed by the FEN piece-placement field. Behind `OwnBook` (default FALSE) so
/// A/B matches stay deterministic; the bot enables it for opening variety —
/// a deterministic engine replays identical losses against the same opponent.
const OPENING_BOOK: [(&str, &[&str]); 4] = [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", &["e2e4", "d2d4", "g1f3", "c2c4"]),
    ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR", &["e7e5", "c7c5", "e7e6", "c7c6"]),
    ("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR", &["d7d5", "g8f6", "e7e6"]),
    ("rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R", &["d7d5", "g8f6", "c7c5"]),
];

/// Position key for the file book: the first four FEN fields (placement, side
/// to move, castling, en passant) — the halfmove/fullmove counters never
/// affect the best move, so dropping them lets transpositions share an entry.
fn book_key(board: &mut Board) -> String {
    let fen = board.to_fen();
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

/// Load a file book: one entry per line, `<four-field-fen>|m1 m2 m3`.
/// `#` comments and blank lines are ignored. Returns an empty map (silent
/// fallback to the tiny built-in book) if no path is set or the file is
/// missing/unreadable. Path from YOURFISH_BOOK, else `book.txt` in the cwd.
fn load_book() -> HashMap<String, Vec<String>> {
    let path = std::env::var("YOURFISH_BOOK").unwrap_or_else(|_| "book.txt".into());
    let mut book = HashMap::new();
    let Ok(text) = std::fs::read_to_string(&path) else { return book };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((key, moves)) = line.split_once('|') {
            let mvs: Vec<String> =
                moves.split_whitespace().map(|s| s.to_string()).collect();
            if !mvs.is_empty() {
                book.insert(key.trim().to_string(), mvs);
            }
        }
    }
    book
}

/// A legal book move for the position, or None. Prefers the loaded file book
/// (keyed by four-field FEN); falls back to the tiny built-in placement book
/// only when no file book is present. Randomness comes from the system clock.
fn book_move(board: &mut Board, file_book: &HashMap<String, Vec<String>>) -> Option<String> {
    let moves: Vec<String> = if !file_book.is_empty() {
        file_book.get(&book_key(board)).cloned()?
    } else {
        let fen = board.to_fen();
        let placement = fen.split_whitespace().next()?;
        let (_, m) = OPENING_BOOK.iter().find(|(k, _)| *k == placement)?;
        m.iter().map(|s| s.to_string()).collect()
    };
    let legal: Vec<String> = legal_moves(board)
        .into_iter()
        .map(|m| m.uci())
        .filter(|u| moves.contains(u))
        .collect();
    if legal.is_empty() {
        return None;
    }
    // Nanos alone correlate across similarly-timed process starts; scramble
    // with the pid through a SplitMix64 finalizer for a genuinely varied pick.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut z = nanos ^ ((std::process::id() as u64) << 32);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    Some(legal[(z % legal.len() as u64) as usize].clone())
}

/// "e2e4" / "a7a8q" -> (from, to, promo) MoveKey; None if not move-shaped.
/// Promotion colour comes from the destination rank (8 = white, 1 = black).
fn parse_uci_movekey(s: &str) -> Option<crate::tt::MoveKey> {
    use crate::board::{rank_of, square_from_name, EMPTY, WB, WN, WQ, WR};
    if s.len() < 4 || s.len() > 5 {
        return None;
    }
    let from = square_from_name(&s[0..2])? as u8;
    let to = square_from_name(&s[2..4])? as u8;
    let promo: i8 = if s.len() == 5 {
        let base = match s.as_bytes()[4] {
            b'n' => WN,
            b'b' => WB,
            b'r' => WR,
            b'q' => WQ,
            _ => return None,
        };
        if rank_of(to as usize) == 8 { base } else { -base }
    } else {
        EMPTY
    };
    Some((from, to, promo))
}

pub fn uci_loop() {
    let mut board = Board::startpos();
    let mut history: Vec<u64> = vec![board.key];
    let mut hash_mb: usize = 64;
    // Lazy SMP (2026-07-12): the engine was single-threaded, using one core
    // of the box while the rest idled. Helpers share one lockless TT.
    // 2 by default ON THIS BRANCH so the cloud A/B measures the parallel
    // search (the harness never sends `setoption name Threads`). Master
    // keeps 1 until the A/B says this is worth it.
    let mut threads: usize = 2;
    let mut contempt: i32 = crate::eval::DEFAULT_CONTEMPT;
    let mut own_book = false;
    let file_book = load_book();
    let state = Arc::new(Mutex::new(SearchState::new(hash_mb)));
    let stop = Arc::new(AtomicBool::new(false));
    let mut search_thread: Option<JoinHandle<()>> = None;

    let join_search = |thread: &mut Option<JoinHandle<()>>, stop: &Arc<AtomicBool>| {
        if let Some(h) = thread.take() {
            stop.store(true, Ordering::Relaxed);
            let _ = h.join();
        }
    };

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                send(&format!("id name {}", crate::NAME));
                send("id author YourFish");
                send("option name Hash type spin default 64 min 1 max 512");
                send("option name Threads type spin default 2 min 1 max 8");
                send("option name Contempt type spin default 50 min 0 max 200");
                send("option name OwnBook type check default false");
                send("uciok");
            }
            "isready" => send("readyok"),
            "ucinewgame" => {
                join_search(&mut search_thread, &stop);
                *state.lock().unwrap() = SearchState::new(hash_mb);
            }
            "setoption" => {
                // setoption name <Name> value <N>
                let name = tokens
                    .iter()
                    .position(|&t| t == "name")
                    .and_then(|i| tokens.get(i + 1))
                    .map(|s| s.to_ascii_lowercase());
                let value: Option<i64> = tokens
                    .iter()
                    .position(|&t| t == "value")
                    .and_then(|i| tokens.get(i + 1))
                    .and_then(|s| s.parse().ok());
                let raw_value = tokens
                    .iter()
                    .position(|&t| t == "value")
                    .and_then(|i| tokens.get(i + 1))
                    .map(|s| s.to_ascii_lowercase());
                match (name.as_deref(), value) {
                    (Some("hash"), Some(v)) => {
                        hash_mb = (v.clamp(1, 512)) as usize;
                        join_search(&mut search_thread, &stop);
                        *state.lock().unwrap() = SearchState::new(hash_mb);
                    }
                    (Some("threads"), Some(v)) => {
                        threads = v.clamp(1, 8) as usize;
                        join_search(&mut search_thread, &stop);
                    }
                    (Some("contempt"), Some(v)) => {
                        contempt = v.clamp(0, 200) as i32;
                    }
                    (Some("ownbook"), _) => {
                        own_book = raw_value.as_deref() == Some("true");
                    }
                    _ => {}
                }
            }
            "position" => {
                if tokens.len() < 2 {
                    continue;
                }
                let mut mi = 1;
                if tokens[1] == "startpos" {
                    board = Board::startpos();
                    mi = 2;
                } else if tokens[1] == "fen" {
                    // The FEN is everything between "fen" and an optional
                    // "moves" token — do NOT assume 6 fields. The halfmove and
                    // fullmove counters are optional in a legal FEN; hardcoding
                    // 6 fields (mi = 8) pulled "moves"/the first move into the
                    // FEN string and then silently dropped the whole move list,
                    // leaving the engine on the pre-move position.
                    let fen_end = tokens.iter().position(|t| *t == "moves")
                        .unwrap_or(tokens.len());
                    let fen = tokens[2..fen_end].join(" ");
                    match Board::from_fen(&fen) {
                        Ok(b) => board = b,
                        Err(e) => {
                            send(&format!("info string bad fen: {e}"));
                            continue;
                        }
                    }
                    mi = fen_end;
                }
                history = vec![board.key];
                if tokens.len() > mi && tokens[mi] == "moves" {
                    for ms in &tokens[mi + 1..] {
                        if let Some(m) = legal_moves(&mut board).into_iter().find(|m| m.uci() == *ms) {
                            board.make_move(m);
                            history.push(board.key);
                        }
                    }
                }
            }
            "go" => {
                // A prior search may still be live. Stop and join it rather
                // than dropping this go (Python silently ignored it — a UCI
                // contract violation that leaves the GUI waiting forever):
                // the old thread prints its own bestmove on the way out, then
                // this go runs, so every go gets an answer.
                join_search(&mut search_thread, &stop);
                stop.store(false, Ordering::Relaxed);

                // Book probe first (mirrors Python's iterative_deepening probe).
                if own_book {
                    if let Some(bm) = book_move(&mut board, &file_book) {
                        send(&format!("bestmove {bm}"));
                        continue;
                    }
                }

                let (mut wtime, mut btime, mut winc, mut binc, mut movetime) =
                    (0i64, 0i64, 0i64, 0i64, 0i64);
                let mut depth = 64i32;
                let mut excluded: Vec<crate::tt::MoveKey> = Vec::new();
                let mut i = 1;
                while i < tokens.len() {
                    let val = tokens.get(i + 1).and_then(|s| s.parse::<i64>().ok());
                    match tokens[i] {
                        "wtime" => { wtime = val.unwrap_or(0); i += 2; }
                        "btime" => { btime = val.unwrap_or(0); i += 2; }
                        "winc" => { winc = val.unwrap_or(0); i += 2; }
                        "binc" => { binc = val.unwrap_or(0); i += 2; }
                        "movetime" => { movetime = val.unwrap_or(0); i += 2; }
                        "depth" => { depth = val.unwrap_or(64) as i32; i += 2; }
                        // Extension for multi-PV drivers: root moves to skip
                        // this search (the Python review re-searches with the
                        // previous best moves listed here).
                        "excludemoves" => {
                            i += 1;
                            while i < tokens.len() {
                                let Some(mk) = parse_uci_movekey(tokens[i]) else { break };
                                excluded.push(mk);
                                i += 1;
                            }
                        }
                        _ => i += 1, // includes "infinite": no deadline
                    }
                }
                // Python's exact allocation: movetime direct, else clock/30+inc,
                // then -50ms safety margin with a 10ms floor.
                let tl_ms: Option<u64> = if movetime > 0 {
                    Some(movetime as u64)
                } else if board.side == 1 && wtime > 0 {
                    Some((wtime as f64 / 30.0 + winc as f64) as u64)
                } else if board.side == -1 && btime > 0 {
                    Some((btime as f64 / 30.0 + binc as f64) as u64)
                } else {
                    None
                };
                let tl_ms = tl_ms.map(|ms| ms.saturating_sub(50).max(10));

                let tm = TimeMan {
                    deadline: tl_ms.map(|ms| Instant::now() + Duration::from_millis(ms)),
                    stop: stop.clone(),
                };
                let mut b = board.clone();
                let hist = history.clone();
                let st = state.clone();
                let contempt_now = contempt;
                search_thread = Some(std::thread::spawn(move || {
                    let mut guard = st.lock().unwrap();
                    guard.contempt = contempt_now;
                    guard.report = true;
                    guard.reps = hist;
                    guard.excluded = excluded; // empty unless this go excluded moves
                    let mv = search_smp(&mut b, depth, &tm, &mut guard, threads);
                    match mv {
                        Some(m) => send(&format!("bestmove {}", m.uci())),
                        None => send("bestmove 0000"),
                    }
                }));
            }
            "stop" => join_search(&mut search_thread, &stop),
            "quit" => {
                join_search(&mut search_thread, &stop);
                break;
            }
            _ => {} // unknown commands ignored per UCI convention
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn book_key_is_four_fen_fields() {
        let mut b = Board::startpos();
        assert_eq!(book_key(&mut b),
                   "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -");
    }

    #[test]
    fn file_book_move_is_played_and_legal() {
        let mut b = Board::startpos();
        let key = book_key(&mut b);
        let mut book = HashMap::new();
        // Only e2e4 is offered; the picker must return exactly that legal move.
        book.insert(key, vec!["e2e4".to_string()]);
        assert_eq!(book_move(&mut b, &book).as_deref(), Some("e2e4"));
    }

    #[test]
    fn file_book_rejects_illegal_and_unknown_positions() {
        let mut b = Board::startpos();
        // Entry lists an illegal move -> no legal candidate -> None.
        let mut bad = HashMap::new();
        bad.insert(book_key(&mut b), vec!["e2e5".to_string()]);
        assert_eq!(book_move(&mut b, &bad), None);
        // Non-empty book without this position -> None (no builtin fallback).
        let mut other = HashMap::new();
        other.insert("some other key".to_string(), vec!["e2e4".to_string()]);
        assert_eq!(book_move(&mut b, &other), None);
    }

    #[test]
    fn empty_file_book_falls_back_to_builtin() {
        let mut b = Board::startpos();
        let empty = HashMap::new();
        // Builtin book offers e4/d4/Nf3/c4 from the start position.
        let mv = book_move(&mut b, &empty).expect("builtin book move");
        assert!(["e2e4", "d2d4", "g1f3", "c2c4"].contains(&mv.as_str()));
    }
}
