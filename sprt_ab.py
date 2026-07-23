"""
sprt_ab.py -- Sequential (SPRT) A/B tester for YourFish.

WHY THIS EXISTS
---------------
The fixed-300-game A/B in ab_harness.py resolves to about +/-34 Elo. Every
modern search refinement is worth +5..+25 Elo, so the instrument cannot see
the things it is being used to test. Three consecutive "neutral" verdicts
(LMP 49.0%, history malus 48.7%, IIR 51.0%) all have intervals wide enough to
hide a genuine +30 Elo gain -- working patches may already have been thrown
away.

Error scales as 1/sqrt(N):

    +/-34 Elo ->    300 games   (what the old harness runs)
    +/-15 Elo ->  ~1,500 games
    +/-10 Elo ->  ~3,500 games
    +/- 5 Elo -> ~14,000 games

Brute-forcing N is not the answer on a 2-core laptop. SPRT is: it evaluates
the log-likelihood ratio after every completed PAIR and stops the moment the
evidence crosses an accept or reject bound, so an obvious regression dies in
~40 games while a genuine borderline gain gets the games it actually needs.

The SPRT math already lived in ab_harness (_sprt, summarize -- pentanomial
pair model, Wald bounds). It was only ever computed once, at the end of a
fixed-length run, which makes it a post-hoc statistic rather than a stopping
rule. This module supplies the three missing pieces: sequential evaluation,
parallelism, and a live-bot safety interlock.

USAGE
-----
    # One-binary A/B via a runtime kill switch (the usual case)
    python sprt_ab.py --a-env YF_NO_IIR= --name-a "no-iir" --name-b "iir"

    # Two different binaries
    python sprt_ab.py --a "engine/target_new/release/yourfish.exe" \
                      --b "engine/target/release/yourfish.exe"

    # Regression test: is the patch worse than -5 Elo?  (elo0=-5, elo1=0)
    python sprt_ab.py --elo0 -5 --elo1 0 ...

DEFAULTS AND WHY
----------------
--elo0 0 --elo1 8   Standard "is this a real gain?" test. H0: no better than
                    the baseline. H1: at least +8 Elo. Narrower bounds need
                    dramatically more games.
--threads 1         The engine defaults to Threads=2 (uci.rs:134) and the old
                    harness never overrode it, so every A/B has been running
                    FOUR engine threads on TWO physical cores. That
                    oversubscription is pure measurement noise. It also makes
                    lazy SMP nondeterministic. Single-threaded arms are the
                    standard for feature A/Bs.
--concurrency 2     Two physical cores. Raise it only on a bigger box.
--movetime 100      Time-based, not fixed-depth: pruning and ordering changes
                    alter the tree, so equal-depth comparisons are invalid.

OPENING DIVERSITY IS A HARD CEILING
-----------------------------------
openings.txt has 400 lines, and one opening is one PAIR (A white, then A
black). At --threads 1 the engines are deterministic, so replaying an opening
reproduces the identical game and contributes ZERO information. The run
therefore refuses to exceed the book size unless --allow-repeats is passed.
For tests needing more than 800 games, generate a larger book first.
"""

import argparse
import atexit
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ab_harness import (          # noqa: E402  (path shim must precede import)
    OPENINGS, START_FEN, UciEngine, _elo, _find_legal, _insufficient_material,
    _play_with_side_depths, _sprt, find_engine_exe,
)
from yourfish import (            # noqa: E402
    Board, announce_result, compute_zobrist, make_move_v2,
)


def _play_clock_game(eng_a, eng_b, opening, a_is_white,
                     initial_ms, inc_ms, max_moves):
    """One game on a REAL CLOCK, so time saved on one move helps later ones.

    Required for anything that trades time between moves. Under `movetime`
    every move gets the same budget regardless, so an engine that returns early
    gains nothing and the change is measured with all of its cost and none of
    its benefit -- a fixed-budget test of the easy-move exit would report
    "removing it is better" as a pure artifact.

    The engine does its own allocation from `go wtime/btime/winc/binc`
    (uci.rs:272-299); we are only the timekeeper. Running out of clock is a
    real loss, exactly as on lichess, so flag-safety is under test too.
    """
    eng_a.new_game()
    eng_b.new_game()
    board = Board()
    board.parse_fen(START_FEN)
    moves, rep = [], {}
    for um in opening:
        mv = _find_legal(board, um)
        if mv is None:
            break
        make_move_v2(board, mv)
        moves.append(um)
        h = compute_zobrist(board)
        rep[h] = rep.get(h, 0) + 1

    wc = bc = float(initial_ms)

    def a_result(white_won):
        return 0.5 if white_won is None else (1.0 if white_won == a_is_white else 0.0)

    while True:
        term = announce_result(board)
        if term:
            if "White wins" in term:
                return a_result(True), "checkmate"
            if "Black wins" in term:
                return a_result(False), "checkmate"
            return 0.5, "draw"
        if _insufficient_material(board):
            return 0.5, "insufficient material"
        h = compute_zobrist(board)
        if rep.get(h, 0) >= 3:
            return 0.5, "threefold"
        if board.fullmove_number > max_moves:
            return 0.5, "move cap"

        white_to_move = (board.side == 1)
        engine = eng_a if (white_to_move == a_is_white) else eng_b
        go = (f"wtime {max(1, int(wc))} btime {max(1, int(bc))} "
              f"winc {inc_ms} binc {inc_ms}")
        # Grace beyond the whole remaining clock: a healthy engine always
        # answers first, so this only catches a wedged process.
        budget = (wc if white_to_move else bc) / 1000.0
        t0 = time.time()
        um = engine.bestmove(moves, timeout=budget + 15.0, go_override=go)
        spent = (time.time() - t0) * 1000.0

        if white_to_move:
            wc -= spent
            if wc <= 0:
                return a_result(False), "white flagged"
            wc += inc_ms
        else:
            bc -= spent
            if bc <= 0:
                return a_result(True), "black flagged"
            bc += inc_ms

        if um is None:
            return (0.0 if engine is eng_a else 1.0), f"{engine.name} forfeit"
        mv = _find_legal(board, um)
        if mv is None:
            return (0.0 if engine is eng_a else 1.0), f"{engine.name} illegal {um}"
        make_move_v2(board, mv)
        moves.append(um)
        h = compute_zobrist(board)
        rep[h] = rep.get(h, 0) + 1

# --------------------------------------------------------------------------
# Worker process: owns one engine pair for its whole lifetime
# --------------------------------------------------------------------------

_ENG_A = None
_ENG_B = None


def _parse_env(items):
    """['YF_NO_IIR=', 'FOO=1'] -> {'YF_NO_IIR': '', 'FOO': '1'}.

    An EMPTY value is meaningful, not a no-op: the engine's kill switches test
    `var_os(..).is_none()`, so setting a variable to "" still counts as SET and
    disables the feature. `--a-env YF_NO_IIR=` is the correct way to build the
    feature-off arm.
    """
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--*-env expects NAME=VALUE (got {it!r})")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def _worker_init(cmd_a, cmd_b, env_a, env_b, hash_mb, threads):
    """Spawn this worker's two engines once and reuse them for every pair.

    Respawning per pair would dominate the cost at short time controls.
    """
    global _ENG_A, _ENG_B
    os.environ["YOURFISH_HASH_MB"] = str(hash_mb)   # read by UciEngine.__init__
    _ENG_A = UciEngine(cmd_a, "A", env=env_a or None)
    _ENG_B = UciEngine(cmd_b, "B", env=env_b or None)
    for eng in (_ENG_A, _ENG_B):
        eng._send(f"setoption name Threads value {threads}")
        eng._send("isready")
        eng._wait("readyok", 15)

    def _bye():
        for e in (_ENG_A, _ENG_B):
            try:
                e.quit()
            except Exception:
                pass
    atexit.register(_bye)


def _worker_pair(task):
    """Play ONE seat-swapped pair: same opening, A as white then A as black.

    Returns (idx, [r_white, r_black], [reason, reason]) with results A-relative.
    A crashed or wedged engine is reported as a forfeit for that game rather
    than being allowed to kill the whole run.
    """
    idx, opening_idx, movetime, max_moves, tc = task
    opening = OPENINGS[opening_idx]
    results, reasons = [], []
    for a_is_white in (True, False):
        try:
            if tc:
                r, why = _play_clock_game(_ENG_A, _ENG_B, opening, a_is_white,
                                          tc[0], tc[1], max_moves)
            else:
                r, why = _play_with_side_depths(
                    _ENG_A, _ENG_B, opening, a_is_white,
                    None, None, movetime, max_moves)
        except Exception as e:                      # noqa: BLE001
            r, why = 0.5, f"error: {type(e).__name__}"
        results.append(r)
        reasons.append(why)
    return idx, results, reasons


# --------------------------------------------------------------------------
# Live-bot interlock
# --------------------------------------------------------------------------

def marathon_running():
    """Number of live marathon processes; -1 if the check itself failed.

    A heavy A/B beside a live game has cost real rated games before: eight gate
    engines on a 3.7GB box exhausted memory, the bot's engine died on spawn and
    the game was played out by the weak fallback. The interlock is built into
    the harness so it cannot be forgotten at the call site.
    """
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "@(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*lichess_marathon*' }).Count"],
            capture_output=True, text=True, timeout=30,
            creationflags=0x08000000 if os.name == "nt" else 0)
        return int((r.stdout or "0").strip() or 0)
    except Exception:                                # noqa: BLE001
        return -1


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run_sprt(cmd_a, cmd_b, env_a, env_b, name_a, name_b, *,
             elo0=0.0, elo1=8.0, alpha=0.05, beta=0.05,
             movetime=100, max_moves=200, concurrency=2, threads=1, tc=None,
             hash_mb=32, max_pairs=None, max_minutes=None, min_pairs=12,
             allow_repeats=False, out_json=None, quiet=False):
    n_open = len(OPENINGS)
    cap = max_pairs if max_pairs is not None else n_open
    if cap > n_open and not allow_repeats:
        print(f"[sprt] capping {cap} -> {n_open} pairs (openings.txt has "
              f"{n_open} lines; repeats add no information at --threads 1). "
              f"Pass --allow-repeats to override.")
        cap = n_open

    print(f"[sprt] A: {name_a}  ({cmd_a})" + (f"  env={env_a}" if env_a else ""))
    print(f"[sprt] B: {name_b}  ({cmd_b})" + (f"  env={env_b}" if env_b else ""))
    print(f"[sprt] H0={elo0:+.0f} H1={elo1:+.0f} Elo  alpha={alpha} beta={beta}")
    tcdesc = (f"clock {tc[0]//1000}+{tc[1]//1000}" if tc else f"movetime={movetime}ms")
    print(f"[sprt] {tcdesc} threads={threads} concurrency={concurrency} "
          f"hash={hash_mb}MB  max {cap} pairs ({2 * cap} games)")
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    print(f"[sprt] bounds: LLR <= {lower:.2f} rejects, LLR >= {upper:.2f} accepts\n")

    t0 = time.time()
    outcomes, pair_sums, reasons_all = [], [], []
    verdict = "continue (inconclusive)"
    llr = 0.0
    stopped_why = "max pairs reached"

    # Pool workers must not pop console windows. When this script is launched
    # detached (no console of its own), every spawned console-subsystem
    # python.exe worker allocates a VISIBLE terminal — two of them, flashing on
    # the user's desktop for the whole run. pythonw.exe is the GUI-subsystem
    # build: same interpreter, no console, ever. The engine subprocesses were
    # already fine (ab_harness spawns them CREATE_NO_WINDOW); this closes the
    # remaining hole. Workers only return values, never print, so losing their
    # stdout costs nothing.
    if os.name == "nt":
        _pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        if os.path.exists(_pyw):
            multiprocessing.set_executable(_pyw)

    ex = ProcessPoolExecutor(
        max_workers=concurrency, initializer=_worker_init,
        initargs=(cmd_a, cmd_b, env_a, env_b, hash_mb, threads))
    broke = None
    try:
        futs = {ex.submit(_worker_pair, (i, i % n_open, movetime, max_moves, tc)): i
                for i in range(cap)}
        done_pairs = 0
        # Stream results one at a time — SPRT must evaluate after EVERY pair so
        # it can stop early; collecting them all first would defeat the point.
        #
        # as_completed() ITSELF raises when a worker process dies (engine crash,
        # OOM): guarding only fut.result() lets a BrokenProcessPool escape and
        # kill the run with no summary and no JSON, discarding every game played
        # so far. A 2026-07-23 run died at pair 32 exactly this way. Break out
        # and report instead — a partial SPRT is still a real measurement.
        _it = as_completed(futs)
        while True:
            try:
                fut = next(_it)
            except StopIteration:
                break
            except BaseException as e:               # noqa: BLE001
                broke = e
                print(f"[sprt] worker pool died: {e!r} — reporting partial run",
                      flush=True)
                break
            try:
                idx, res, why = fut.result()
            except Exception as e:                   # noqa: BLE001
                print(f"[sprt] pair failed: {e!r}", flush=True)
                continue
            done_pairs += 1
            outcomes.extend(res)
            reasons_all.extend(why)
            pair_sums.append(res[0] + res[1])

            llr, lower, upper, verdict = _sprt(pair_sums, elo0, elo1, alpha, beta)
            n = len(outcomes)
            w = sum(1 for r in outcomes if r == 1.0)
            d = sum(1 for r in outcomes if r == 0.5)
            l = sum(1 for r in outcomes if r == 0.0)
            score = (w + 0.5 * d) / n
            if not quiet:
                el = time.time() - t0
                rate = n / el if el > 0 else 0.0
                print(f"  pair {done_pairs:4d}  games {n:5d}  "
                      f"{w}-{l}-{d} ({score * 100:5.1f}%)  "
                      f"Elo {_elo(score):+6.1f}  LLR {llr:+6.2f} "
                      f"[{lower:.2f},{upper:.2f}]  {rate * 60:.0f} g/min",
                      flush=True)

            # min_pairs is a floor on EARLY STOPPING, not on the maths. A
            # handful of pairs can cross a Wald bound on a lucky streak; the
            # cost of a few extra pairs is seconds, the cost of shipping a
            # regression is an evening of confused A/Bs.
            if (verdict.startswith("H1") or verdict.startswith("H0")) \
                    and len(pair_sums) >= min_pairs:
                stopped_why = "SPRT bound crossed"
                break
            if max_minutes and (time.time() - t0) / 60.0 >= max_minutes:
                stopped_why = "time cap reached"
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    if broke is not None:
        stopped_why = f"worker pool died ({type(broke).__name__}) - PARTIAL"

    n = len(outcomes)
    w = sum(1 for r in outcomes if r == 1.0)
    d = sum(1 for r in outcomes if r == 0.5)
    l = sum(1 for r in outcomes if r == 0.0)
    score = (w + 0.5 * d) / n if n else 0.5
    # CI on PAIRS (pentanomial): the within-pair correlation of a seat-swapped
    # opening makes the per-game variance the wrong size.
    if len(pair_sums) >= 2:
        npr = len(pair_sums)
        mp = sum(pair_sums) / npr
        varp = sum((x - mp) ** 2 for x in pair_sums) / (npr - 1)
        se = math.sqrt(max(varp, 0.0) / npr) / 2.0
    else:
        se = 0.0
    margin = 1.96 * se
    elo_lo = _elo(max(0.0, score - margin))
    elo_hi = _elo(min(1.0, score + margin))

    res = {
        "name_a": name_a, "name_b": name_b, "cmd_a": cmd_a, "cmd_b": cmd_b,
        "env_a": env_a, "env_b": env_b,
        "games": n, "pairs": len(pair_sums),
        "wins": w, "losses": l, "draws": d, "score": score,
        "elo": _elo(score), "elo_lo": elo_lo, "elo_hi": elo_hi,
        "llr": llr, "sprt_lower": lower, "sprt_upper": upper,
        "verdict": verdict, "stopped_why": stopped_why,
        "elo0": elo0, "elo1": elo1, "movetime": movetime, "threads": threads,
        "concurrency": concurrency, "tc": tc,
        "minutes": (time.time() - t0) / 60.0,
        # A gain is only shippable if H1 was ACCEPTED. A run that merely ran
        # out of pairs is inconclusive, never a green light.
        "deploy": verdict.startswith("H1"),
    }

    print("\n" + "=" * 66)
    print(f"  A: {name_a}   B: {name_b}")
    print(f"  Games   : {n}  ({len(pair_sums)} pairs)   in {res['minutes']:.1f} min")
    print(f"  A W/L/D : {w} / {l} / {d}   score {score * 100:.1f}%")
    print(f"  Elo     : {res['elo']:+.1f}  [{elo_lo:+.1f}, {elo_hi:+.1f}]  (95% CI, pentanomial)")
    print(f"  SPRT    : LLR {llr:+.2f}  [{lower:.2f}, {upper:.2f}]  "
          f"H0={elo0:+.0f} H1={elo1:+.0f}")
    print(f"  VERDICT : {verdict}   ({stopped_why})")
    print(f"  DEPLOY  : {'YES' if res['deploy'] else 'no'}")
    print("=" * 66 + "\n")

    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[sprt] wrote {out_json}")
    return res


def main():
    default_cmd = find_engine_exe() or "python yourfish.py uci"
    p = argparse.ArgumentParser(
        description="Sequential (SPRT) A/B tester for YourFish",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", default=default_cmd, help="engine A command")
    p.add_argument("--b", default=default_cmd, help="engine B command")
    p.add_argument("--a-env", action="append", default=[],
                   help="NAME=VALUE for A only (repeatable). Empty value still "
                        "counts as SET for the engine kill switches.")
    p.add_argument("--b-env", action="append", default=[], help="NAME=VALUE for B only")
    p.add_argument("--name-a", default="A")
    p.add_argument("--name-b", default="B")
    p.add_argument("--elo0", type=float, default=0.0, help="H0 Elo (default 0)")
    p.add_argument("--elo1", type=float, default=8.0, help="H1 Elo (default 8)")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--movetime", type=int, default=100, help="ms per move (default 100)")
    p.add_argument("--tc", default=None,
                   help="REAL CLOCK as base+inc seconds, e.g. 10+0.1. Required "
                        "for anything that trades time between moves; "
                        "--movetime discards time an engine saves.")
    p.add_argument("--max-moves", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--threads", type=int, default=1, help="engine Threads (default 1)")
    p.add_argument("--hash", type=int, default=32, help="TT MB per engine (default 32)")
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--min-pairs", type=int, default=12,
                   help="never stop early before this many pairs (default 12)")
    p.add_argument("--allow-repeats", action="store_true",
                   help="permit more pairs than openings (repeats add no info)")
    p.add_argument("--allow-live", action="store_true",
                   help="run even while the lichess marathon is live (unsafe)")
    p.add_argument("--json", dest="out_json", default=None)
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    live = marathon_running()
    if live != 0 and not a.allow_live:
        where = "unknown (check failed)" if live < 0 else f"{live} process(es)"
        raise SystemExit(
            f"[sprt] REFUSING TO RUN: lichess marathon is live -- {where}.\n"
            f"       A heavy A/B beside a real game has already cost rated games\n"
            f"       (engines OOM, bot falls back to the weak python engine).\n"
            f"       Pause the bot first, or pass --allow-live if you are sure.")

    tc = None
    if a.tc:
        base, _, incs = a.tc.partition('+')
        tc = (int(float(base) * 1000), int(float(incs or 0) * 1000))

    run_sprt(a.a, a.b, _parse_env(a.a_env), _parse_env(a.b_env),
             a.name_a, a.name_b,
             elo0=a.elo0, elo1=a.elo1, alpha=a.alpha, beta=a.beta,
             movetime=a.movetime, max_moves=a.max_moves, tc=tc,
             concurrency=a.concurrency, threads=a.threads, hash_mb=a.hash,
             max_pairs=a.max_pairs, max_minutes=a.max_minutes,
             min_pairs=a.min_pairs, allow_repeats=a.allow_repeats,
             out_json=a.out_json, quiet=a.quiet)


if __name__ == "__main__":
    main()
