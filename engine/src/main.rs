//! Binary entry point. Dispatch (grows with milestones):
//!   no args | "uci"          -> UCI loop (M4)
//!   perft <depth> [fen]      -> total node count
//!   divide <depth> [fen]     -> per-root-move node counts (oracle-diffable)
//!   eval/bench/datagen       -> M2/M3/M5

use std::time::Instant;
use yourfish::board::{Board, STARTPOS_FEN};
use yourfish::movegen::{divide, perft};

fn parse_pos(args: &[String], idx: usize) -> (u32, Board) {
    let depth: u32 = args
        .get(idx)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            eprintln!("usage: yourfish {} <depth> [fen]", args[idx - 1]);
            std::process::exit(2);
        });
    let fen = if args.len() > idx + 1 {
        args[idx + 1..].join(" ")
    } else {
        STARTPOS_FEN.to_string()
    };
    let board = Board::from_fen(&fen).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    (depth, board)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // --nnue <path> is honored in every mode. A load failure is FATAL: a
    // caller that asked for a net must never silently get the handcrafted
    // eval (that poisons A/B results and mined training datasets).
    if let Some(i) = args.iter().position(|a| a == "--nnue") {
        if let Some(path) = args.get(i + 1).cloned() {
            if let Err(e) = yourfish::nnue::load_nnue(&path) {
                eprintln!("fatal: NNUE load failed: {e}");
                std::process::exit(2);
            }
            args.drain(i..=i + 1);
        } else {
            eprintln!("fatal: --nnue requires a weights path");
            std::process::exit(2);
        }
    }
    // --evalparams <file> is honored in every mode (Texel tuning: candidate
    // eval constants). Like --nnue, a load failure is FATAL — silently falling
    // back to defaults would poison tuning probes and A/B results.
    if let Some(i) = args.iter().position(|a| a == "--evalparams") {
        if let Some(path) = args.get(i + 1).cloned() {
            if let Err(e) = yourfish::eval::load_eval_params(&path) {
                eprintln!("fatal: eval params load failed: {e}");
                std::process::exit(2);
            }
            args.drain(i..=i + 1);
        } else {
            eprintln!("fatal: --evalparams requires a file path");
            std::process::exit(2);
        }
    }
    // A/B toggles: bridge a CLI flag to the search/nnue cached env switches, so
    // the same binary can supply both arms of a match via --base-args. Set here
    // (single-threaded, before any search) so the one-time cached probe sees it.
    if let Some(i) = args.iter().position(|a| a == "--no-corr") {
        std::env::set_var("YF_NO_CORR", "1");
        args.remove(i);
    }
    if let Some(i) = args.iter().position(|a| a == "--no-avx2") {
        std::env::set_var("YF_NO_AVX2", "1");
        args.remove(i);
    }
    match args.first().map(String::as_str) {
        None | Some("uci") => yourfish::uci::uci_loop(),
        Some("perft") => {
            let (depth, mut board) = parse_pos(&args, 1);
            let t0 = Instant::now();
            let nodes = perft(&mut board, depth);
            let dt = t0.elapsed().as_secs_f64();
            let nps = if dt > 0.0 { (nodes as f64 / dt) as u64 } else { 0 };
            println!("perft({depth}) = {nodes}  ({dt:.3}s, {nps} nps)");
        }
        Some("divide") => {
            let (depth, mut board) = parse_pos(&args, 1);
            let mut total = 0u64;
            for (uci, n) in divide(&mut board, depth) {
                println!("{uci}: {n}");
                total += n;
            }
            println!("total: {total}");
        }
        Some("eval") => {
            // yourfish eval <fen>   -> per-term breakdown
            // yourfish eval -       -> read FENs from stdin, one score per line
            //                          (the batch FEN->score hook for data gen)
            use yourfish::eval::*;
            // yourfish eval components -  -> CSV of the tunable component sub-scores
            //                               per FEN from stdin (Texel-tuning hook).
            //   ks is a middlegame-only term (weighted phase/24); mobility/pawns/
            //   rooks/bishops enter mg and eg identically (full weight). Contempt 0
            //   so the dump is a pure positional read.
            if args.get(1).map(String::as_str) == Some("components") {
                println!("ks,katt,mobility,pawns,rooks,bishops,phase,eval");
                let stdin = std::io::stdin();
                let mut line = String::new();
                loop {
                    line.clear();
                    if std::io::BufRead::read_line(&mut stdin.lock(), &mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    let fen = line.trim();
                    if fen.is_empty() {
                        continue;
                    }
                    if let Ok(mut b) = Board::from_fen(fen) {
                        let (pawns, wf, bf) = analyze_pawns(&b);
                        let ks = evaluate_king_safety(&b, &wf, &bf);
                        let katt = evaluate_king_attack(&b);
                        let rooks = evaluate_rooks(&b, &wf, &bf);
                        let bishops = evaluate_bishops(&b);
                        let phase = get_game_phase(&b);
                        let mob = evaluate_mobility(&mut b);
                        let ev = evaluate(&mut b, false, 0);
                        println!("{ks},{katt},{mob},{pawns},{rooks},{bishops},{phase},{ev}");
                    } else {
                        println!("ERR");
                    }
                }
                return;
            }
            let arg = args[1..].join(" ");
            if arg == "-" {
                let stdin = std::io::stdin();
                let mut line = String::new();
                loop {
                    line.clear();
                    if std::io::BufRead::read_line(&mut stdin.lock(), &mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    let fen = line.trim();
                    if fen.is_empty() {
                        continue;
                    }
                    match Board::from_fen(fen) {
                        Ok(mut b) => println!("{}", evaluate(&mut b, false, DEFAULT_CONTEMPT)),
                        Err(e) => println!("ERR {e}"),
                    }
                }
            } else {
                let mut b = Board::from_fen(&arg).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
                let material: i32 = (20..100).map(|s| piece_value(b.mailbox[s])).sum();
                let (pawns, wf, bf) = analyze_pawns(&b);
                println!("fen:         {}", b.to_fen());
                println!("material:    {material}");
                println!("phase:       {}", get_game_phase(&b));
                println!("pawns:       {pawns}");
                println!("king_safety: {}", evaluate_king_safety(&b, &wf, &bf));
                println!("rooks:       {}", evaluate_rooks(&b, &wf, &bf));
                println!("bishops:     {}", evaluate_bishops(&b));
                println!("mobility:    {}", evaluate_mobility(&mut b));
                println!("evaluate:    {}", evaluate(&mut b, false, DEFAULT_CONTEMPT));
            }
        }
        Some("evalfens") => {
            // yourfish evalfens <file> [--evalparams p]  (flag parsed above)
            // Batch static-eval for the Texel tuner: <file> is either bare FENs
            // (one per line) or the bank CSV (fen,score,result — FENs have no
            // commas, so everything before the first comma is the FEN; a
            // leading "fen,..." header is skipped). Prints one white-relative
            // eval per line, contempt 0, full eval (mobility on). Order is
            // preserved so the tuner can zip against labels.
            use std::io::Write;
            let path = args.get(1).unwrap_or_else(|| {
                eprintln!("usage: yourfish evalfens <fens-or-csv-file>");
                std::process::exit(2);
            });
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("{path}: {e}");
                std::process::exit(2);
            });
            let stdout = std::io::stdout();
            let mut out = std::io::BufWriter::new(stdout.lock());
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with("fen,") {
                    continue;
                }
                let fen = line.split(',').next().unwrap_or(line);
                match Board::from_fen(fen) {
                    Ok(mut b) => {
                        let e = yourfish::eval::evaluate_handcrafted(&mut b, false, 0);
                        writeln!(out, "{e}").unwrap();
                    }
                    Err(_) => writeln!(out, "ERR").unwrap(),
                }
            }
        }
        Some("bench") => {
            // Fixed positions at fixed depth: the search-regression detector.
            // Node counts must stay identical for pure refactors; any search
            // change should explain its diff against these baselines.
            // M3 baseline (bench 6): startpos b1c3/15562, kiwipete d5e6/66706,
            // midgame c3d5/116461, rook_endgame e1d2/14366 = 213095 total.
            use yourfish::search::{search, SearchState, TimeMan};
            let depth: i32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(7);
            let positions = [
                ("startpos", STARTPOS_FEN),
                ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
                ("midgame", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"),
                ("rook_endgame", "8/8/8/4k3/8/8/4P3/4K2R w K - 0 1"),
            ];
            let t0 = Instant::now();
            let mut total_nodes = 0u64;
            for (name, fen) in positions {
                let mut b = Board::from_fen(fen).unwrap();
                let mut st = SearchState::new(64);
                let tm = TimeMan::infinite();
                let mv = search(&mut b, depth, &tm, &mut st);
                println!(
                    "{name:14} depth {depth}: best {} score {} nodes {}",
                    mv.map(|m| m.uci()).unwrap_or_default(),
                    st.last_score,
                    st.nodes
                );
                total_nodes += st.nodes;
            }
            let dt = t0.elapsed().as_secs_f64();
            let nps = if dt > 0.0 { (total_nodes as f64 / dt) as u64 } else { 0 };
            println!("bench: {total_nodes} nodes in {dt:.2}s = {nps} nps");
        }
        Some("datagen") => {
            // yourfish datagen --games N --depth D --out FILE [--seed S]
            //   [--random-openings N] [--explore-eps F] [--append] [--hash MB]
            let mut games = 100u32;
            let mut depth = 6i32;
            let mut out = "training_data_rs.csv".to_string();
            let mut seed = 1u64;
            let mut random_openings = 0u32;
            let mut explore_eps = 0.0f64;
            let mut append = false;
            let mut hash_mb = 32usize;
            let mut tree_kids = 0u32;
            let mut quiet_only = false;
            let mut i = 1;
            while i < args.len() {
                let val = args.get(i + 1);
                match args[i].as_str() {
                    "--quiet-only" => { quiet_only = true; i += 1; }
                    "--tree-kids" => { tree_kids = val.and_then(|s| s.parse().ok()).unwrap_or(0); i += 2; }
                    "--games" => { games = val.and_then(|s| s.parse().ok()).unwrap_or(games); i += 2; }
                    "--depth" => { depth = val.and_then(|s| s.parse().ok()).unwrap_or(depth); i += 2; }
                    "--out" => { out = val.cloned().unwrap_or(out); i += 2; }
                    "--seed" => { seed = val.and_then(|s| s.parse().ok()).unwrap_or(seed); i += 2; }
                    "--random-openings" => { random_openings = val.and_then(|s| s.parse().ok()).unwrap_or(0); i += 2; }
                    "--explore-eps" => { explore_eps = val.and_then(|s| s.parse().ok()).unwrap_or(0.0); i += 2; }
                    "--append" => { append = true; i += 1; }
                    "--hash" => { hash_mb = val.and_then(|s| s.parse().ok()).unwrap_or(hash_mb); i += 2; }
                    _ => i += 1,
                }
            }
            if let Err(e) = yourfish::datagen::datagen(
                games, depth, &out, seed, random_openings, explore_eps, append, hash_mb,
                tree_kids, quiet_only,
            ) {
                eprintln!("datagen failed: {e}");
                std::process::exit(1);
            }
        }
        Some(cmd) => {
            eprintln!("unknown subcommand: {cmd}");
            std::process::exit(2);
        }
    }
}
