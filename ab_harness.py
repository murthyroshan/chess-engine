"""
ab_harness.py -- Self-play A/B strength tester for YourFish.

Pits two engine commands against each other over many games and reports the
score, an Elo difference with a 95% confidence interval, and the likelihood
that one side is genuinely stronger (LOS). Engines are driven over the UCI
protocol (which YourFish already speaks via `python yourfish.py uci`), so this
can compare ANY two commands — two git revisions, NNUE vs handcrafted, two
depths, etc. — not just an in-process toggle.

Typical uses
------------
  # Sanity check the harness: a deeper engine should beat a shallower one.
  python ab_harness.py --games 10 --depth 4 --b-depth 2

  # Did my change help? Keep a baseline copy, then compare:
  #   git stash  (or copy the old file to yourfish_base.py)
  python ab_harness.py --games 40 --depth 4 \
      --a "python yourfish.py uci" --b "python yourfish_base.py uci"

  # NNUE vs handcrafted:
  python ab_harness.py --games 40 --depth 4 \
      --a "python yourfish.py uci --nnue weights.npy" --b "python yourfish.py uci"

Notes
-----
* Fixed `--depth` is the most reproducible time control for A/B (use
  `--movetime MS` for a wall-clock comparison instead).
* Games start from a rotating set of balanced opening lines and colours are
  swapped every game, so the result is not dominated by one opening or one side.
* A python Board is the referee: it validates every move, applies the standard
  termination rules (mate, stalemate, 50-move, threefold, insufficient
  material) and adjudicates draws past `--max-moves`.
"""

import sys
import os
import math
import time
import queue
import shlex
import argparse
import threading
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from yourfish import (
    Board, legal_moves, make_move_v2, announce_result, compute_zobrist,
    EMPTY, OFF_BOARD, wK, wN, wB,
)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def find_engine_exe():
    """Absolute path to the Rust engine binary, or None if not built.

    Probes both cargo target dirs (target_dev is used while a running exe
    locks target/release) so every consumer agrees on one lookup instead of
    hardcoding one dir each. Override with the YOURFISH_EXE env var.
    """
    env = os.environ.get("YOURFISH_EXE")
    if env:
        return env if os.path.exists(env) else None
    for tdir in ("target", "target_dev"):
        p = os.path.join(_HERE, "engine", tdir, "release", "yourfish.exe")
        if os.path.exists(p):
            return p
    return None

# Balanced opening lines (UCI) for game diversity. Each game starts from one of
# these; colours are swapped every game so both engines play both sides of each.
_BUILTIN_OPENINGS = [
    [],                                                   # 1. start position
    ["e2e4", "e7e5"],                                     # Open Game
    ["e2e4", "c7c5"],                                     # Sicilian
    ["e2e4", "e7e6"],                                     # French
    ["e2e4", "c7c6"],                                     # Caro-Kann
    ["d2d4", "d7d5"],                                     # Queen's Pawn
    ["d2d4", "g8f6"],                                     # Indian
    ["c2c4", "e7e5"],                                     # English
    ["g1f3", "d7d5"],                                     # Reti
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],             # Ruy Lopez
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"],             # Italian
    ["d2d4", "g8f6", "c2c4", "e7e6"],                     # Nimzo/QID complex
    ["d2d4", "d7d5", "c2c4", "c7c6"],                     # Slav
    ["e2e4", "c7c5", "g1f3", "d7d6"],                     # Sicilian, ...d6
]


def load_openings(path=None):
    """Opening lines for match play.

    With only the 14 built-ins, deterministic engines replay the same ~28
    games and A/B confidence intervals silently overstate the sample. A
    generated openings.txt next to this file (one space-separated UCI line
    per opening, '#' comments) replaces them when present.
    """
    if path is None:
        path = os.path.join(_HERE, "openings.txt")
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln.split() for ln in f
                     if ln.strip() and not ln.lstrip().startswith("#")]
        if len(lines) >= len(_BUILTIN_OPENINGS):
            return lines
    except OSError:
        pass
    return _BUILTIN_OPENINGS


OPENINGS = load_openings()


# ===========================================================================
# UCI engine subprocess
# ===========================================================================

class UciEngine:
    """Minimal UCI driver for one engine subprocess."""

    def __init__(self, cmd: str, name: str, env: dict = None):
        # `env`: extra environment variables for THIS engine process only, merged
        # over the parent's. Needed for one-binary A/Bs, where both arms are the
        # same exe and the feature under test is toggled by a runtime kill switch
        # (YF_NO_IIR, YF_NO_CORR, YF_NO_AVX2). Those switches are read once and
        # cached per process, so the value must be set at spawn time. Default
        # None = inherit unchanged, so existing callers are unaffected.
        self.name = name
        self.cmd = cmd
        self.last_info = ""   # final "info ... score ..." line of the last search
        # Bestmove lines still OWED by `go`s we sent but that timed out before
        # answering. Must be flushed (by count) before the next search so a
        # late stale bestmove can't be returned as the next answer. See
        # _flush_pending / bestmove (2026-07 stale-bestmove race).
        self._pending = 0
        if os.name == "nt":
            # posix=False keeps backslashes in Windows paths intact, but leaves
            # surrounding quotes on tokens — strip matched quotes ourselves.
            args = shlex.split(cmd, posix=False)
            args = [a[1:-1] if len(a) >= 2 and a[0] == '"' and a[-1] == '"' else a
                    for a in args]
        else:
            args = shlex.split(cmd)
        # CREATE_NO_WINDOW: when the parent has no console (detached bot,
        # overnight tuners), a console-subsystem engine would otherwise pop
        # a visible terminal per spawn — and a user closing it kills the
        # engine mid-game (2026-07-10 MVvjhTmU death churn).
        self.proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
            cwd=_HERE,
            env=(dict(os.environ, **env) if env else None),
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        self._q: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        try:
            self._send("uci")
            self._wait("uciok", 15)
            # On a RAM-starved box two default-64MB engines can push the machine
            # over the edge (2026-07-15: A/B killed with 344MB free). Let callers
            # cap the TT via YOURFISH_HASH_MB; unset = engine default (unchanged).
            hash_mb = os.environ.get("YOURFISH_HASH_MB")
            if hash_mb:
                self._send(f"setoption name Hash value {int(hash_mb)}")
            self._send("isready")
            self._wait("readyok", 15)
        except Exception:
            # A wedged handshake must not leak a live process: on the
            # RAM-starved bot box each leaked engine deepens the memory
            # pressure that wedged the spawn in the first place (2026-07-11
            # review finding #6 - up to 4 zombies per game).
            try:
                self.proc.kill()
            except Exception:  # noqa: BLE001
                pass
            raise

    def _reader(self):
        try:
            for line in self.proc.stdout:
                self._q.put(line.strip())
        except Exception:
            pass

    def _send(self, s: str):
        if self.proc.poll() is not None:
            raise RuntimeError(f"engine '{self.name}' has exited")
        self.proc.stdin.write(s + "\n")
        self.proc.stdin.flush()

    def _wait(self, token: str, timeout: float):
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if line == token or line.startswith(token):
                return
        raise TimeoutError(f"engine '{self.name}' never sent '{token}'")

    def new_game(self):
        self._send("ucinewgame")
        self._send("isready")
        self._wait("readyok", 15)

    def _flush_pending(self, timeout=6.0):
        """Consume bestmove lines still owed by a previously TIMED-OUT `go`.

        A search that outran the caller's timeout is still running (or has just
        finished) and still owes exactly one `bestmove` per unconsumed `go`.
        Draining the queue by emptiness (the old approach) is a race: a stale
        bestmove arriving just AFTER the drain but before the next search's is
        silently taken as the next answer, and the engine then lags one ply for
        the rest of the game (2026-07 stale-bestmove race). Instead we COUNT:
        send `stop` (the engine joins the running search and prints its
        bestmove promptly; a harmless no-op if it already finished and the line
        is queued) and read until every owed bestmove is consumed. Bounded so a
        genuinely dead engine RAISES (caller respawns) rather than hanging.
        """
        if self._pending <= 0:
            return
        try:
            self._send("stop")
        except Exception:
            self._pending = 0
            raise RuntimeError(f"engine '{self.name}' died before flush")
        end = time.time() + timeout
        while self._pending > 0 and time.time() < end:
            try:
                line = self._q.get(timeout=0.25)
            except queue.Empty:
                if self.proc.poll() is not None:
                    self._pending = 0
                    raise RuntimeError(f"engine '{self.name}' died during flush")
                continue
            if line.startswith("bestmove"):
                self._pending -= 1
        if self._pending > 0:
            self._pending = 0
            raise RuntimeError(f"engine '{self.name}' never flushed a stale search")

    def bestmove(self, moves_uci, depth=None, movetime=None, timeout=120.0,
                 start_fen=None, go_override=None):
        """Send the position (startpos + moves, or `start_fen` + moves) and
        return the engine's bestmove UCI string, or None on timeout/no-move.

        `go_override` supplies the whole `go` argument string, for callers that
        need a real clock ("wtime 300000 btime 300000 winc 3000 binc 3000")
        rather than a fixed per-move budget. Required to A/B anything that
        TRADES TIME BETWEEN MOVES: under `movetime` every move gets the same
        budget no matter what, so time an engine saves is discarded instead of
        reallocated, and a time-management change is measured with all of its
        cost and none of its benefit. Default None keeps the old behaviour.

        Race-safe: any bestmove still owed by an earlier timed-out `go` is
        flushed by COUNT first (see _flush_pending), so a late stale bestmove
        can never be returned as the answer to this position. No-op flush in the
        normal case where every prior go was cleanly answered.
        """
        self._flush_pending()
        # A search that emits no info line (an OPENING BOOK move answers
        # instantly) must not inherit the previous search's stats: last_info is
        # documented as "the final info line of the LAST search", and callers
        # that log depth/nodes per move would otherwise record a book move as a
        # deep search. Clearing here — the moment a new search begins — is what
        # makes that docstring true.
        self.last_info = ""
        pos = ("position startpos" if start_fen is None
               else f"position fen {start_fen}")
        if moves_uci:
            pos += " moves " + " ".join(moves_uci)
        self._send(pos)
        if go_override:
            self._send("go " + go_override)
        else:
            self._send("go " + (f"movetime {movetime}" if movetime
                                else f"depth {depth}"))
        self._pending += 1   # this go now owes exactly one bestmove
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.25)
            except queue.Empty:
                if self.proc.poll() is not None:
                    self._pending = 0
                    return None
                continue
            if line.startswith("info") and " score " in line:
                # Kept for callers that want the final search stats (the
                # lichess bot's !eval chat command); the harness ignores it.
                self.last_info = line
            if line.startswith("bestmove"):
                self._pending -= 1
                parts = line.split()
                return parts[1] if len(parts) > 1 else None
        # Timed out: leave self._pending set so the owed bestmove is flushed by
        # the NEXT call instead of leaking into it as a stale answer.
        return None

    def quit(self):
        try:
            self._send("quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


# ===========================================================================
# Referee helpers
# ===========================================================================

def _find_legal(board, uci):
    for m in legal_moves(board):
        if str(m) == uci:
            return m
    return None


def _insufficient_material(board):
    nonk = []
    for s in range(20, 100):
        p = board.mailbox[s]
        if p == EMPTY or p == OFF_BOARD or abs(p) == abs(wK):
            continue
        nonk.append(abs(p))
    if not nonk:
        return True                                  # K vs K
    if len(nonk) == 1 and nonk[0] in (abs(wN), abs(wB)):
        return True                                  # K + minor vs K
    return False


# ===========================================================================
# Statistics
# ===========================================================================

def _elo(score):
    if score <= 0.0:
        return -800.0
    if score >= 1.0:
        return 800.0
    return -400.0 * math.log10(1.0 / score - 1.0)


def _los(wins, losses):
    n = wins + losses
    if n == 0:
        return 0.5
    return 0.5 * (1.0 + math.erf((wins - losses) / math.sqrt(2.0 * n)))


def _elo_to_score(elo):
    """Logistic Elo model: expected game score in (0,1) for an Elo edge."""
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def _sprt(pair_sums, elo0, elo1, alpha=0.05, beta=0.05):
    """Gaussian-approximation SPRT on pentanomial PAIR scores (fishtest's model).

    Each element of `pair_sums` is the summed A-score of a seat-swapped pair,
    in {0, 0.5, 1.0, 1.5, 2.0}. Testing H0: Elo=elo0 vs H1: Elo=elo1, the
    log-likelihood ratio over N pairs with sample mean m and sample variance
    v of the pair score is  LLR = N*(p1-p0)/v*(m - (p0+p1)/2), where p0,p1 are
    the pair means (2x the per-game score) under each hypothesis. Bounds are
    the Wald thresholds for the given error rates. Returns
    (llr, lower, upper, verdict).
    """
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    n = len(pair_sums)
    if n < 2:
        return 0.0, lower, upper, "continue (need >=2 pairs)"
    p0 = 2.0 * _elo_to_score(elo0)
    p1 = 2.0 * _elo_to_score(elo1)
    m = sum(pair_sums) / n
    var = sum((x - m) ** 2 for x in pair_sums) / (n - 1)
    # Degenerate variance is NOT a tiny number to divide by. Identical pairs
    # (e.g. every game hitting the move cap and drawing) carry no information
    # about Elo at all, and the Gaussian approximation below is undefined.
    # Clamping to 1e-9 and dividing made the LLR explode by 1e9 and cross a
    # bound on FOUR games — sign-dependent, so the same bug could print
    # "H1 accepted, DEPLOY: YES" on a four-game sample. Say "continue" instead:
    # with genuinely always-drawing engines the run correctly reaches its cap
    # and reports inconclusive.
    if var < 1e-6:
        return 0.0, lower, upper, "continue (no variance yet)"
    llr = n * (p1 - p0) / var * (m - 0.5 * (p0 + p1))
    if llr >= upper:
        verdict = "H1 accepted (gainer)"
    elif llr <= lower:
        verdict = "H0 accepted (not a gain)"
    else:
        verdict = "continue (inconclusive)"
    return llr, lower, upper, verdict


def summarize(outcomes, name_a, name_b, elo0=0.0, elo1=5.0):
    """Match statistics for an A-relative per-game result list IN GAME ORDER.

    Consecutive games (2k, 2k+1) are assumed to be the SAME opening played from
    both sides (seat-swap), so they are scored as a pentanomial PAIR. Pair
    scoring removes the strong within-pair correlation that made the old
    trinomial per-game variance mis-sized (a decisive opening yields win-as-
    white + loss-as-black, which the pair nets to a draw); the CI and SPRT are
    computed on pairs. Falls back to the trinomial estimate for <2 pairs.
    """
    n = len(outcomes)
    wins = sum(1 for r in outcomes if r == 1.0)
    draws = sum(1 for r in outcomes if r == 0.5)
    losses = sum(1 for r in outcomes if r == 0.0)
    score = (wins + 0.5 * draws) / n if n else 0.5

    pair_sums = [outcomes[i] + outcomes[i + 1] for i in range(0, n - 1, 2)]
    if len(pair_sums) >= 2:
        npr = len(pair_sums)
        mp = sum(pair_sums) / npr
        varp = sum((x - mp) ** 2 for x in pair_sums) / (npr - 1)
        se = math.sqrt(max(varp, 0.0) / npr) / 2.0  # /2: pair score -> game score
        model = "pentanomial"
    else:
        var = sum((r - score) ** 2 for r in outcomes) / n if n else 0.0
        se = math.sqrt(var / n) if n else 0.0
        model = "trinomial"

    margin = 1.96 * se
    lo, hi = max(0.0, score - margin), min(1.0, score + margin)
    llr, sprt_lo, sprt_hi, verdict = _sprt(pair_sums, elo0, elo1)
    # LOS from the full (paired) distribution, not just decisive games.
    if se > 0.0:
        los = 0.5 * (1.0 + math.erf((score - 0.5) / (math.sqrt(2.0) * se)))
    else:
        los = 1.0 if score > 0.5 else (0.0 if score < 0.5 else 0.5)
    return {
        "n": n, "wins": wins, "draws": draws, "losses": losses,
        "score": score, "score_margin": margin, "se": se, "model": model,
        "n_pairs": len(pair_sums),
        "elo": _elo(score), "elo_lo": _elo(lo), "elo_hi": _elo(hi),
        "los": los, "name_a": name_a, "name_b": name_b,
        "llr": llr, "sprt_lower": sprt_lo, "sprt_upper": sprt_hi,
        "sprt_verdict": verdict, "elo0": elo0, "elo1": elo1,
    }


def print_report(s):
    print("\n" + "=" * 60)
    print(f"  A: {s['name_a']}")
    print(f"  B: {s['name_b']}")
    print("=" * 60)
    print(f"  Games : {s['n']}")
    print(f"  A W/L/D: {s['wins']} / {s['losses']} / {s['draws']}")
    print(f"  Score : {s['score']*100:.1f}%  (+/- {s['score_margin']*100:.1f}%)")
    print(f"  Elo(A-B): {s['elo']:+.0f}  [{s['elo_lo']:+.0f}, {s['elo_hi']:+.0f}]  (95% CI, {s['model']})")
    print(f"  LOS   : {s['los']*100:.1f}%  (chance A is genuinely stronger)")
    print(f"  SPRT  : LLR {s['llr']:+.2f}  [{s['sprt_lower']:.2f}, {s['sprt_upper']:.2f}]  "
          f"H0={s['elo0']:+.0f} H1={s['elo1']:+.0f} Elo -> {s['sprt_verdict']}")
    print("=" * 60 + "\n")


# ===========================================================================
# Match runner
# ===========================================================================

def run_match(cmd_a, cmd_b, games, depth, movetime, max_moves,
              a_depth=None, b_depth=None, verbose=True):
    eng_a = UciEngine(cmd_a, "A")
    eng_b = UciEngine(cmd_b, "B")
    outcomes = []
    try:
        for i in range(games):
            # Seat-swapped pairs: games 2k and 2k+1 replay ONE opening with A
            # on each colour. Advancing the opening every TWO games (not every
            # game) is what makes the pentanomial pairing in summarize() valid
            # and removes the old colour bias (each opening was locked to one
            # colour for A when opening-index parity tracked game parity).
            opening = OPENINGS[(i // 2) % len(OPENINGS)]
            a_is_white = (i % 2 == 0)
            da = a_depth if a_depth is not None else depth
            db = b_depth if b_depth is not None else depth
            # Per-side depth: temporarily route each engine through its own depth.
            res, reason = _play_with_side_depths(
                eng_a, eng_b, opening, a_is_white, da, db, movetime, max_moves)
            outcomes.append(res)
            if verbose:
                w = sum(1 for r in outcomes if r == 1.0)
                d = sum(1 for r in outcomes if r == 0.5)
                l = sum(1 for r in outcomes if r == 0.0)
                tag = "A" if res == 1.0 else ("B" if res == 0.0 else "=")
                print(f"  game {i+1:3d}/{games}  {tag}  "
                      f"(A {w}-{l}-{d})  {reason}")
    finally:
        eng_a.quit()
        eng_b.quit()
    return summarize(outcomes, cmd_a, cmd_b)


def _play_with_side_depths(eng_a, eng_b, opening, a_is_white, da, db, movetime, max_moves):
    """Like play_game but lets A and B search to different depths (so a single
    build can be self-compared at two depths). When da==db this is identical to
    play_game(depth=da)."""
    eng_a.new_game()
    eng_b.new_game()
    board = Board(); board.parse_fen(START_FEN)
    moves = []; rep = {}
    for um in opening:
        mv = _find_legal(board, um)
        if mv is None:
            break
        make_move_v2(board, mv); moves.append(um)
        h = compute_zobrist(board); rep[h] = rep.get(h, 0) + 1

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
        d = da if engine is eng_a else db
        um = engine.bestmove(moves, depth=d, movetime=movetime)
        if um is None:
            return (0.0 if engine is eng_a else 1.0), f"{engine.name} forfeit"
        mv = _find_legal(board, um)
        if mv is None:
            return (0.0 if engine is eng_a else 1.0), f"{engine.name} illegal {um}"
        make_move_v2(board, mv); moves.append(um)
        h = compute_zobrist(board); rep[h] = rep.get(h, 0) + 1


def main():
    p = argparse.ArgumentParser(description="YourFish self-play A/B strength tester")
    default_cmd = f'"{sys.executable}" yourfish.py uci'
    p.add_argument("--a", default=default_cmd, help="engine A command (default: this build)")
    p.add_argument("--b", default=default_cmd, help="engine B command (default: this build)")
    p.add_argument("--games", type=int, default=20, help="number of games (default 20)")
    p.add_argument("--depth", type=int, default=4, help="search depth per move (default 4)")
    p.add_argument("--a-depth", type=int, default=None, help="override A's depth")
    p.add_argument("--b-depth", type=int, default=None, help="override B's depth")
    p.add_argument("--movetime", type=int, default=None, help="ms per move (overrides depth)")
    p.add_argument("--max-moves", type=int, default=200, help="full-move cap before draw")
    p.add_argument("--quiet", action="store_true", help="suppress per-game lines")
    args = p.parse_args()

    if args.movetime:
        tc = f"movetime {args.movetime}ms"
    else:
        da, db = args.a_depth or args.depth, args.b_depth or args.depth
        tc = f"depth {da}" if da == db else f"depth A={da} B={db}"
    print(f"[A/B] {args.games} games, {tc}")
    t0 = time.time()
    s = run_match(args.a, args.b, args.games, args.depth, args.movetime,
                  args.max_moves, args.a_depth, args.b_depth, verbose=not args.quiet)
    print_report(s)
    print(f"[A/B] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
