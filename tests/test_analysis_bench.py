"""Pure-function tests for analysis_bench.py (no Stockfish, no engine search).

Covers the win%% curve fit, eval-error/winner-sign metrics, Stockfish `info`
line parsing, and calibration-pair loading. Run:  python test_analysis_bench.py
"""
# Moved into tests/ (repo reorg 2026-07-10): run from anywhere - the repo
# root is put on sys.path and made the cwd so root-relative imports and
# data paths (oracles/, book.txt, ...) keep working unchanged.
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.join(_ROOT, 'tools')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
_os.chdir(_ROOT)
import os
import tempfile
import analysis_bench as ab

_passed = 0
_failed = 0


def check(name, cond, detail=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}  {detail}")


# --- win_pct shape -----------------------------------------------------------
check("win_pct(0) == 50", abs(ab.win_pct(0, ab.LICHESS_K) - 50.0) < 1e-9)
check("win_pct monotonic", ab.win_pct(300, ab.LICHESS_K) > ab.win_pct(-300, ab.LICHESS_K))
check("win_pct caps at +-1000",
      ab.win_pct(5000, ab.LICHESS_K) == ab.win_pct(1000, ab.LICHESS_K))


# --- fit_k recovers a known constant -----------------------------------------
# Synthesise deterministic (cp, prob) pairs from a TRUE k, then check the fit.
TRUE_K = 0.0022
pairs = []
for cp in range(-900, 950, 25):
    pairs.append((cp, ab.win_pct(cp, TRUE_K) / 100.0))
fitted, loss = ab.fit_k(pairs)
check("fit_k recovers known k", abs(fitted - TRUE_K) < 1e-4,
      f"true {TRUE_K}, fitted {fitted:.6f}")
# With probabilistic targets the minimum log-loss is the distribution entropy,
# not 0 — so verify the fit is a genuine minimum: it must beat a wrong k.
check("fit_k beats a wrong k", loss < ab._log_loss(pairs, TRUE_K * 2),
      f"fitted-loss {loss:.4f} vs wrong-k {ab._log_loss(pairs, TRUE_K*2):.4f}")


# --- eval_error caps both operands -------------------------------------------
check("eval_error basic", ab.eval_error(120, 40) == 80)
check("eval_error caps huge winning evals to 0", ab.eval_error(1665, 1344) == 0,
      f"got {ab.eval_error(1665, 1344)}")
check("eval_error caps mate scores", ab.eval_error(99998, 1200) == 0)


# --- winner_sign deadband ----------------------------------------------------
check("winner_sign positive", ab.winner_sign(200) == 1)
check("winner_sign negative", ab.winner_sign(-200) == -1)
check("winner_sign deadband -> 0", ab.winner_sign(30) == 0)


# --- Stockfish info-line parsing ---------------------------------------------
line_cp = ("info depth 16 seldepth 20 multipv 2 score cp -37 nodes 1234 "
           "pv e2e4 e7e5 g1f3")
parsed = ab._parse_info(line_cp)
check("parse cp: multipv index", parsed[0] == 2, f"got {parsed}")
check("parse cp: score", parsed[1] == -37)
check("parse cp: first move", parsed[2] == "e2e4")

line_mate = "info depth 22 multipv 1 score mate 3 pv d1h5 g6h5 f1c4"
pm = ab._parse_info(line_mate)
check("parse mate: large positive cp", pm[1] > 90000, f"got {pm}")
check("parse mate first move", pm[2] == "d1h5")

check("parse info without pv -> None",
      ab._parse_info("info depth 1 score cp 10 nodes 5") is None)


# --- load_calibration_pairs from a tiny CSV ----------------------------------
tmp = os.path.join(tempfile.gettempdir(), "calib_test.csv")
with open(tmp, "w", newline="") as f:
    f.write("fen,score,result\n")
    f.write("startpos w,300,1\n")     # win
    f.write("x b,-100,0\n")           # draw
    f.write("y w,-500,-1\n")          # loss
    f.write("bad,notanumber,1\n")     # skipped
loaded = ab.load_calibration_pairs(tmp)
check("load_calibration_pairs skips bad rows", len(loaded) == 3, f"got {len(loaded)}")
check("load_calibration_pairs maps result->winprob",
      sorted(t for _, t in loaded) == [0.0, 0.5, 1.0], f"got {loaded}")
os.remove(tmp)


print(f"\n=== Results: {_passed} passed, {_failed} failed ===")
import sys
sys.exit(1 if _failed else 0)
