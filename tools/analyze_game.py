"""Post-game analysis for the Lichess bot: fetch a finished game, run YourFish's
OWN moves through Stockfish, and report result + standout moves + mistakes +
notes. Appends every game to a running log (game_analysis_log.md) so recurring
issues accumulate for later fixing.

For each of our moves:
  best_cp = SF eval of the position (our POV) at depth D; best = SF's top move
  our_cp  = SF eval after our actual move (our POV)
  loss    = best_cp - our_cp          (cp we threw away; 0 if we matched SF)
Tags: blunder (loss>=250), mistake (loss>=100), inaccuracy (loss>=50);
      key move = we played SF's #1 in a position where it was clearly best
      (gap to 2nd >= gap-cp); "sac" if that key move also gave up >=300 material.

Usage:
  python tools/analyze_game.py --sf <stockfish.exe> --game-id <id> [--our-name yourfishbot]
  python tools/analyze_game.py --sf <sf> --pgn-file game.pgn
"""
import argparse
import io
import os
import sys

import chess
import chess.engine
import chess.pgn
import requests

CLAMP = 2000
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "game_analysis_log.md")
PIECE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
         chess.ROOK: 500, chess.QUEEN: 900}


def clamp(x):
    return max(-CLAMP, min(CLAMP, x))


def our_material(board, color):
    return sum(PIECE[p] * len(board.pieces(p, color)) for p in PIECE)


def fetch_pgn(game_id):
    url = f"https://lichess.org/game/export/{game_id}"
    r = requests.get(url, headers={"Accept": "application/x-chess-pgn"}, timeout=30)
    r.raise_for_status()
    return r.text


def analyze(pgn_text, sf_path, our_name, depth):
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise SystemExit("could not parse PGN")
    h = game.headers
    white, black = h.get("White", "?"), h.get("Black", "?")
    result = h.get("Result", "*")
    our_is_white = our_name.lower() in white.lower()
    our_color = chess.WHITE if our_is_white else chess.BLACK
    opp = black if our_is_white else white
    opp_rating = h.get("BlackElo" if our_is_white else "WhiteElo", "?")

    # our result word
    if result == "1-0":
        outcome = "WIN" if our_is_white else "LOSS"
    elif result == "0-1":
        outcome = "WIN" if not our_is_white else "LOSS"
    elif result == "1/2-1/2":
        outcome = "DRAW"
    else:
        outcome = "UNFINISHED"

    eng = chess.engine.SimpleEngine.popen_uci(sf_path)
    eng.configure({"Threads": 1, "Hash": 32})

    moves = []
    board = game.board()
    ply = 0
    try:
        for node in game.mainline():
            mv = node.move
            ply += 1
            if board.turn != our_color:
                board.push(mv)
                continue
            info = eng.analyse(board, chess.engine.Limit(depth=depth), multipv=2)
            best_move = info[0]["pv"][0]
            best_cp = clamp(info[0]["score"].pov(our_color).score(mate_score=100000))
            gap = (best_cp - clamp(info[1]["score"].pov(our_color).score(mate_score=100000))
                   if len(info) > 1 else 999)
            mat_before = our_material(board, our_color)
            opp_before = our_material(board, not our_color)
            board.push(mv)
            info2 = eng.analyse(board, chess.engine.Limit(depth=depth))
            our_cp = clamp(info2["score"].pov(our_color).score(mate_score=100000))
            mat_after = our_material(board, our_color)
            loss = max(0, best_cp - our_cp)
            moves.append(dict(
                movenum=(ply + 1) // 2, san=node.san() if hasattr(node, "san") else board.san(mv),
                uci=mv.uci(), best=best_move.uci(), loss=loss, our_cp=our_cp,
                best_cp=best_cp, matched=(mv == best_move), gap=gap,
                # "decided": already won/lost before this move, so its cp-loss and
                # only-moves are cosmetic. Trigger on eval OR a large material gap
                # (shallow SF eval understates lost K-vs-KQ/KQN endgames, where the
                # king shuffle reads as "blunders" that don't change the outcome).
                decided=abs(best_cp) >= 800 or abs(mat_before - opp_before) >= 800,
                gave=mat_before - mat_after, fen=node.parent.board().fen(),
            ))
    finally:
        eng.quit()
    return dict(outcome=outcome, result=result, opp=opp, opp_rating=opp_rating,
                our_is_white=our_is_white, moves=moves,
                white=white, black=black)


def report(a, blunder_cp, mistake_cp, inacc_cp, key_gap):
    ms = a["moves"]
    n = len(ms)
    if n == 0:
        return "no moves analysed"
    acpl = sum(m["loss"] for m in ms) / n
    # Only positions where the game was still competitive count as real
    # mistakes / brilliancies — cp-loss in an already-won/lost position is noise.
    live = [m for m in ms if not m["decided"]]
    blunders = [m for m in live if m["loss"] >= blunder_cp]
    mistakes = [m for m in live if mistake_cp <= m["loss"] < blunder_cp]
    inacc = [m for m in live if inacc_cp <= m["loss"] < mistake_cp]
    matched = sum(1 for m in ms if m["matched"])
    # "brilliant/key": matched SF's top in a clearly-best, still-live spot
    key = [m for m in live if m["matched"] and m["gap"] >= key_gap]
    sacs = [m for m in key if m["gave"] >= 300 and m["our_cp"] >= -50]

    L = []
    side = "White" if a["our_is_white"] else "Black"
    L.append(f"### {a['outcome']} vs {a['opp']} ({a['opp_rating']})  —  we were {side}, result {a['result']}")
    L.append(f"- moves analysed: {n} | avg centipawn loss: **{acpl:.0f}** "
             f"| matched SF's top move: {matched}/{n} ({100*matched/n:.0f}%)")
    L.append(f"- blunders(>= {blunder_cp}): {len(blunders)} | mistakes: {len(mistakes)} | inaccuracies: {len(inacc)}")

    if sacs:
        L.append("- **standout / sacrifices (SF's top move, gave material, stayed sound):**")
        for m in sacs[:4]:
            L.append(f"    - move {m['movenum']} {m['san']} (gave {m['gave']}cp material, eval {m['our_cp']:+d})")
    elif key:
        L.append("- **best moves (found SF's only-move in a sharp spot):**")
        for m in sorted(key, key=lambda m: -m["gap"])[:4]:
            L.append(f"    - move {m['movenum']} {m['san']} (only good move, {m['gap']}cp better than the rest)")

    worst = sorted(blunders + mistakes, key=lambda m: -m["loss"])[:6]
    if worst:
        L.append("- **mistakes (cp thrown away vs SF's move):**")
        for m in worst:
            L.append(f"    - move {m['movenum']} {m['san']} lost **{m['loss']}cp** "
                     f"(SF: {m['best']})   `{m['fen']}`")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", required=True)
    ap.add_argument("--game-id")
    ap.add_argument("--pgn-file")
    ap.add_argument("--our-name", default="yourfishbot")
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--blunder-cp", type=int, default=250)
    ap.add_argument("--mistake-cp", type=int, default=100)
    ap.add_argument("--inacc-cp", type=int, default=50)
    ap.add_argument("--key-gap", type=int, default=150)
    a = ap.parse_args()

    if a.pgn_file:
        pgn = open(a.pgn_file, encoding="utf-8").read()
        gid = os.path.basename(a.pgn_file)
    elif a.game_id:
        gid = a.game_id
        pgn = fetch_pgn(a.game_id)
    else:
        raise SystemExit("need --game-id or --pgn-file")

    res = analyze(pgn, a.sf, a.our_name, a.depth)
    text = report(res, a.blunder_cp, a.mistake_cp, a.inacc_cp, a.key_gap)
    header = f"\n## game {gid}\n"
    print(header + text)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(header + text + "\n")


if __name__ == "__main__":
    main()
