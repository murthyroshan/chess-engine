"""Tests for the server-side import wiring (Lane B, Step 1).

Exercises /api/import/pgn, /api/import/fen and the pgn_import -> position_history
adapter (load_imported_game), plus one end-to-end check that an imported game's
positions flow through the REAL analysis worker without a schema mismatch.

Analysis is timing-heavy, so the schema-compat check shrinks the per-position
search budget to a fraction of a second (this is a single short search, not an
A/B match). Run:  python test_server_import.py

Set PYTHONIOENCODING=utf-8 on Windows first.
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
import server

# Keep every triggered analysis a quick single search (not a sustained A/B-style
# job): shrink the per-position budget before any import fires the worker.
server.ANALYSIS_MAX_DEPTH = 6
server.ANALYSIS_TIME_LIMIT = 0.3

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


client = server.app.test_client()

SCHOLAR = "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#"

# --- /api/import/pgn : JSON paste ------------------------------------------
r = client.post("/api/import/pgn", json={"pgn": SCHOLAR})
check("pgn import status 200", r.status_code == 200, f"got {r.status_code}")
body = r.get_json()
check("pgn import started", body.get("status") == "started")
check("pgn import move total (7 plies)", body.get("total") == 7,
      f"got {body.get('total')}")
check("pgn import state game_over", body["state"]["game_over"] is True)
check("pgn import board present", len(body["state"]["board"]) == 8)
check("pgn import move history len", len(body["state"]["history"]) == 7,
      f"got {len(body['state']['history'])}")

# --- adapter schema: position_history matches what the analysis worker reads -
ph = server.game["position_history"]
check("adapter drops ply0 (7 entries)", len(ph) == 7, f"got {len(ph)}")
p0 = ph[0]
for key in ("move_number", "side", "move_uci", "move_san",
            "fen_before", "fen_after", "eval_after"):
    check(f"adapter entry has {key!r}", key in p0)
check("adapter side is w/b", ph[0]["side"] == "w" and ph[1]["side"] == "b")
check("adapter move_number is ply", ph[0]["move_number"] == 1 and ph[1]["move_number"] == 2)
check("adapter uci looks like a move", len(ph[0]["move_uci"]) in (4, 5))
check("adapter fen_before not None", ph[0]["fen_before"] is not None)

# --- imported game is reviewable via the existing navigate route -----------
rn = client.post("/api/navigate", json={"move_index": 3})
check("navigate into imported game 200", rn.status_code == 200,
      f"got {rn.status_code}")
check("navigate returns a board", "board" in (rn.get_json() or {}))

# --- /api/import/fen : jump to a single position ---------------------------
FEN = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
rf = client.post("/api/import/fen", json={"fen": FEN})
check("fen import 200", rf.status_code == 200, f"got {rf.status_code}")
fb = rf.get_json()
check("fen import board set", fb["fen"].split()[0] == FEN.split()[0],
      f"got {fb.get('fen')}")
check("fen import legal moves present", bool(fb.get("legal_moves")))
check("fen import state game_over", fb["state"]["game_over"] is True)

# --- error handling --------------------------------------------------------
check("empty pgn -> 400",
      client.post("/api/import/pgn", json={"pgn": "   "}).status_code == 400)
check("no pgn field -> 400",
      client.post("/api/import/pgn", json={}).status_code == 400)
check("illegal pgn -> 400",
      client.post("/api/import/pgn", json={"pgn": "1. e5 e6"}).status_code == 400)
check("bad fen -> 400",
      client.post("/api/import/fen", json={"fen": "not a fen"}).status_code == 400)
check("empty fen -> 400",
      client.post("/api/import/fen", json={"fen": ""}).status_code == 400)

# --- end-to-end: imported positions survive the REAL analysis worker --------
client.post("/api/import/pgn", json={"pgn": "1. e4 e5 2. Nf3 Nc6"})
positions = list(server.game["position_history"])
server._run_analysis_worker(positions)          # synchronous, in-process
with server._analysis_lock:
    st = server._analysis["status"]
    classified = [m.get("classification") for m in server._analysis["moves"]]
check("analysis completes on imported game", st == "complete", f"status={st}")
check("every imported move classified",
      all(c is not None for c in classified), f"got {classified}")
check("analysis best_move populated",
      server._analysis["moves"][0].get("best_move_uci") is not None)

# --- Analysis board: /api/setup + /api/analysis/best_move (Steps 2 & 3) -----
server.INTERACTIVE_MAX_DEPTH = 6
server.INTERACTIVE_TIME_LIMIT = 0.3

# setup from an arbitrary FEN
SET_FEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
rs = client.post("/api/setup", json={"fen": SET_FEN})
check("setup 200", rs.status_code == 200, f"got {rs.status_code}")
sb = rs.get_json()
check("setup returns board", len(sb.get("board", [])) == 8)
check("setup side is black to move", sb.get("side") == -1, f"got {sb.get('side')}")
check("setup legal moves present", bool(sb.get("legal_moves")))

# best move on the setup position (no play)
rb = client.post("/api/analysis/best_move", json={})
check("best_move 200", rb.status_code == 200, f"got {rb.status_code}")
bm = rb.get_json()
check("best_move returns uci", bool(bm.get("best_uci")))
check("best_move returns san", bool(bm.get("best_san")))
check("best_move eval numeric", isinstance(bm.get("eval"), (int, float)))
check("best_move win_pct 0..100", 0 <= bm.get("win_pct", -1) <= 100)
check("best_move did not play", bm.get("played") is False)

# best move with play=True mutates the shared board and returns the new position
rp = client.post("/api/analysis/best_move", json={"play": True})
pm = rp.get_json()
check("best_move play=True played", pm.get("played") is True)
check("best_move play returns move from/to", "from" in (pm.get("move") or {}))
check("best_move play advanced fen", pm.get("fen") != SET_FEN)

# counter loop: user plays via explore_move, then engine replies again
mv = pm["move"]
rc = client.post("/api/review/explore_move",
                 json={"from": mv["from"], "to": mv["to"]})
# (the human counter may be illegal for the arbitrary square the engine used;
#  instead play a guaranteed-legal counter from the returned legal_moves)
legal = pm.get("legal_moves") or {}
if legal:
    frm = next(iter(legal))
    to = legal[frm][0]
    rc = client.post("/api/review/explore_move", json={"from": frm, "to": to})
    cj = rc.get_json()
    check("counter move applied", rc.status_code == 200 and "board" in cj,
          f"got {rc.status_code}")
    rb2 = client.post("/api/analysis/best_move", json={})
    check("engine replies after counter", bool(rb2.get_json().get("best_uci")))

# one-off best_move with inline FEN (no prior setup needed)
ro = client.post("/api/analysis/best_move",
                 json={"fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"})
check("best_move inline fen 200", ro.status_code == 200, f"got {ro.status_code}")
check("best_move inline fen returns move", bool(ro.get_json().get("best_uci")))

# error: best_move on a checkmated/stalemated position reports game_over
rt = client.post("/api/setup", json={"fen": "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"})
rtb = client.post("/api/analysis/best_move", json={}).get_json()
check("best_move detects no legal moves", rtb.get("game_over") is True,
      f"got {rtb}")

# error: setup with bad FEN
check("setup bad fen -> 400",
      client.post("/api/setup", json={"fen": "nonsense"}).status_code == 400)

print(f"\n=== Results: {_passed} passed, {_failed} failed ===")
import sys
sys.exit(1 if _failed else 0)
