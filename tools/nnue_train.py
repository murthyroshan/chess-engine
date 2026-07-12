"""
nnue_train.py -- Self-play data generation and NNUE training for YourFish.

Only additional dependency beyond yourfish.py: numpy.

Usage:
    # Quick test (2 games, depth 2):
    python nnue_train.py --generate --games 2 --depth 2

    # Generate real training data:
    python nnue_train.py --generate --games 200 --depth 4

    # Train from CSV:
    python nnue_train.py --train --data training_data.csv --epochs 5 --batch-size 256

    # Generate then train:
    python nnue_train.py --generate --games 50 --depth 3 --train --epochs 3

    # Generate with OOD coverage (fixes the search-exploits-OOD-positions mates —
    # see memory yourfish-nnue-findings): random openings + perturbation moves.
    python nnue_train.py --generate --games 600 --depth 4 --random-openings 8 \
        --explore-eps 0.05 --seed 1 --train --epochs 12
"""
# Moved into tools/ (repo reorg 2026-07-10): run from anywhere - the repo
# root is put on sys.path and made the cwd so root-relative imports and
# data paths (oracles/, book.txt, ...) keep working unchanged.
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.join(_ROOT, 'tools')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
_os.chdir(_ROOT)

import sys, os, csv, time, random, argparse
from typing import List, Tuple, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import numpy as np
except ImportError:
    print("ERROR: numpy required.  pip install numpy", file=sys.stderr)
    sys.exit(1)

from yourfish import (
    Board, Move, SearchState,
    legal_moves, make_move_v2, unmake_move_v2,
    announce_result, search, iterative_deepening,
    _init_zobrist,
    NNUEWeights, Accumulator,
    get_active_features,
    NNUE_INPUT_SIZE, NNUE_HIDDEN1_SIZE, NNUE_HIDDEN2_SIZE, NNUE_OUTPUT_SIZE,
    NNUE_SCALE, _clipped_relu,
    load_nnue, INF,
    OPENING_BOOK,
    _configure_utf8_stdout,
    is_square_attacked, sq, file_of, rank_of, get_game_phase,
    wP, bP, wK, bK,
)

# ============================================================
# SELF-PLAY DATA GENERATION
# ============================================================

DATA_COLUMNS = ["fen", "score", "result"]


def _play_game(depth: int, max_moves: int = 300,
               random_openings: int = 0, explore_eps: float = 0.0
               ) -> List[Tuple[str, int, int]]:
    """Play one self-play game; return [(fen, eval_cp, result), ...].

    OOD-coverage levers (BOTH default OFF -> byte-identical to plain self-play):
      random_openings  play this many random plies at the START, UNLABELED, to
                       diversify openings and break the on-policy opening funnel.
      explore_eps      during labeled self-play, play a random legal move with
                       this probability instead of the best one, forcing the game
                       through messy / king-exposed positions the pure best-move
                       line never visits. The position is still labeled with the
                       (correct) search score, so the net learns those positions
                       are bad -- the fix for search exploiting the net's OOD
                       blind spots (see memory yourfish-nnue-findings).
    """
    board = Board()
    board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    _init_zobrist(board)

    # Each game gets its own SearchState so games don't cross-contaminate each
    # other's transposition tables during bulk self-play generation.
    state = SearchState()

    # Random opening plies (unlabeled) for opening/OOD diversity.
    for _ in range(random_openings):
        if announce_result(board):
            break
        _lm = legal_moves(board)
        if not _lm:
            break
        make_move_v2(board, random.choice(_lm))

    positions: List[Tuple[str, int]] = []
    result_val: int = 0

    for _ in range(max_moves):
        terminal = announce_result(board)
        if terminal:
            if "Black wins" in terminal or "Black" in terminal:
                result_val = -1
            elif "White wins" in terminal or "White" in terminal:
                result_val = 1
            else:
                result_val = 0
            break

        fen  = board.to_fen()
        side = board.side
        move = iterative_deepening(board, depth, state=state)
        if move is None:
            break
        # Label with the *search* score (depth-N knowledge), not the static eval.
        # state.last_score is already SIDE-TO-MOVE relative (positive = good for
        # the side to move). Keep it stm-relative: the NNUE input concat is
        # stm-perspective-first, so nnue_evaluate() interprets the net output as
        # stm-relative and converts to white-relative at inference. Labeling
        # white-relative here (the old `if side==1 else -...`) pairs a stm-first
        # input with a white-relative target -> contradictory targets for
        # color-mirror positions -> the net collapses toward 0 and blunders.
        # Clamp to a sane centipawn range so mate scores (+/-999999) don't blow up
        # the regression target; +/-2000 preserves every normal eval untouched.
        # BUG-1 fix: skip booked opening plies. iterative_deepening() returns the
        # book move BEFORE it sets state.last_score, so labeling here would use a
        # stale value (0 at game start / the prior ply's score), not a real eval.
        # Book positions carry no search knowledge, so they must not be training
        # targets (matches how the analysis pipeline excludes book moves).
        if fen.split()[0] in OPENING_BOOK:
            make_move_v2(board, move)
            continue
        score = state.last_score
        score = max(-2000, min(2000, score))
        positions.append((fen, score))
        # OOD perturbation: with prob explore_eps play a random legal move
        # instead of the best. The position was labeled above with the correct
        # search score, so this teaches the net that off-policy / king-exposed
        # positions are bad -- the fix for search exploiting OOD blind spots.
        if explore_eps > 0.0 and random.random() < explore_eps:
            _lm = legal_moves(board)
            make_move_v2(board, random.choice(_lm) if _lm else move)
        else:
            make_move_v2(board, move)

    return [(fen, sc, result_val) for (fen, sc) in positions]


def generate_training_data(n_games: int, depth: int,
                            output_file: str = "training_data.csv",
                            random_openings: int = 0, explore_eps: float = 0.0,
                            append: bool = False) -> None:
    print(f"[DataGen] {n_games} games at depth {depth} → {output_file}")
    if random_openings or explore_eps:
        print(f"[DataGen] OOD coverage: random_openings={random_openings}, explore_eps={explore_eps}")
    # BUG-2 fix: never silently append. Appending onto a file that uses a
    # different label convention (e.g. old white-relative rows) mixes conventions
    # and poisons training. Default is a fresh OVERWRITE; --append is explicit and
    # loudly warned, so the caller guarantees the existing file matches.
    exists = os.path.exists(output_file) and os.path.getsize(output_file) > 0
    if exists and append:
        mode = "a"
        print(f"[DataGen] WARNING: APPENDING to existing {output_file} — ensure it "
              f"uses the SAME (stm-relative) label convention or targets will be inconsistent.")
    else:
        mode = "w"
        if exists:
            print(f"[DataGen] WARNING: OVERWRITING existing {output_file} "
                  f"(fresh run; pass --append to add to it instead).")
    total = 0
    t0 = time.time()
    with open(output_file, mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if mode == "w":
            writer.writerow(DATA_COLUMNS)
        for g in range(n_games):
            gt0 = time.time()
            records = _play_game(depth, random_openings=random_openings,
                                 explore_eps=explore_eps)
            writer.writerows(records)
            f.flush()
            total += len(records)
            print(f"  Game {g+1:4d}/{n_games}  pos: {len(records):3d}  total: {total:6d}  ({time.time()-gt0:.1f}s)")
    print(f"[DataGen] Done — {total} positions, {n_games} games ({time.time()-t0:.1f}s)")


# ============================================================
# FEATURE COMPUTATION
# ============================================================

def _fen_to_features(fen: str):
    try:
        board = Board(); board.parse_fen(fen)
        return get_active_features(board, 1), get_active_features(board, -1), board.side
    except Exception:
        return None, None, 0


# ============================================================
# FORWARD PASS (training version — accepts explicit weight tensors)
# ============================================================

def _forward(wf, bf, side, W1, b1, W2, b2, Wout, bout):
    wa = b1.copy(); ba = b1.copy()
    if wf: wa += W1[wf].sum(axis=0)
    if bf: ba += W1[bf].sum(axis=0)
    concat = np.concatenate([wa, ba] if side == 1 else [ba, wa])
    h0 = _clipped_relu(concat)
    h1 = _clipped_relu(h0 @ W2 + b2)
    out_raw = h1 @ Wout + bout
    return wa, ba, concat, h0, h1, out_raw


# ============================================================
# ADAM OPTIMIZER
# ============================================================

class AdamOptimizer:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr; self.beta1 = beta1; self.beta2 = beta2; self.eps = eps
        self.t = 0; self._m: dict = {}; self._v: dict = {}
        self._first_param = None   # batch clock: see step()

    def step(self, name: str, grad: "np.ndarray", param: "np.ndarray") -> "np.ndarray":
        # The step clock must tick once per BATCH, not once per parameter: it
        # used to be bumped on every step() call (6 parameters => 6 ticks per
        # batch), so beta^t decayed 6x too fast and Adam's bias correction was
        # wrong for the whole warm-up (2026-07-11 review). Tick on the first
        # parameter of each batch instead.
        if self._first_param is None:
            self._first_param = name
        if name == self._first_param:
            self.t += 1
        if name not in self._m:
            self._m[name] = np.zeros_like(param)
            self._v[name] = np.zeros_like(param)
        m = self._m[name]; v = self._v[name]
        m[:] = self.beta1 * m + (1 - self.beta1) * grad
        v[:] = self.beta2 * v + (1 - self.beta2) * (grad ** 2)
        m_hat = m / (1 - self.beta1 ** self.t)
        v_hat = v / (1 - self.beta2 ** self.t)
        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ============================================================
# TRAINING LOOP
# ============================================================

# ============================================================
# LEVER-3: king-safety term folded into the training TARGET
# ============================================================
# The OOD failure (memory yourfish-nnue-findings): search walks the king out and
# the net OVERVALUES the exposed-king position (ranks Ke2 +218 vs correct -49).
# Lever (2) data coverage + full convergence did NOT fix it (Step 1: still -759).
# This amplifies the king-danger signal directly in the regression target so the
# net is taught to distrust king-exposed positions. It is near-zero for
# symmetric/safe positions and only bites when a king is genuinely exposed.
def _king_danger(board, king_color: int) -> float:
    """Non-negative danger score for `king_color`'s king (bigger = more exposed):
    king off its back rank + enemy attack pressure on the king ring + open files."""
    mb = board.mailbox
    kp = wK if king_color == 1 else bK
    ks = next((s for s in range(20, 100) if mb[s] == kp), None)
    if ks is None:
        return 0.0
    r, f = rank_of(ks), file_of(ks)
    adv = max(0, r - 1) if king_color == 1 else max(0, 8 - r)  # ranks off home back rank
    enemy = -king_color
    attackers = 0
    for dr in (-1, 0, 1):
        for df in (-1, 0, 1):
            nr, nf = r + dr, f + df
            if 1 <= nr <= 8 and 0 <= nf <= 7 and is_square_attacked(board, sq(nr, nf), enemy):
                attackers += 1
    fp = wP if king_color == 1 else bP
    open_files = 0
    for df in (-1, 0, 1):
        nf = f + df
        if 0 <= nf <= 7 and not any(mb[sq(rr, nf)] == fp for rr in range(1, 9)):
            open_files += 1
    return adv * 25.0 + attackers * 40.0 + open_files * 15.0


def _king_safety_delta_white(fen: str) -> float:
    """White-relative king-safety adjustment for one FEN (+ = Black king more
    exposed = good for White), phase-weighted so it only bites with pieces on."""
    try:
        b = Board(); b.parse_fen(fen)
    except Exception:
        return 0.0
    pf = get_game_phase(b) / 24.0
    return (_king_danger(b, -1) - _king_danger(b, 1)) * pf


def train(data_file="training_data.csv", epochs=10, batch_size=256,
          learning_rate=1e-3, output_weights="weights.npy",
          king_safety_weight: float = 0.0,
          init_weights: Optional[str] = None, epoch_offset: int = 0) -> None:
    print(f"[Train] Loading {data_file}...")
    fens: List[str] = []; scores: List[float] = []; results: List[float] = []
    with open(data_file, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 3 or row[0].strip().lower() == "fen": continue
            try: fens.append(row[0]); scores.append(float(row[1])); results.append(float(row[2]))
            except ValueError: continue

    n = len(fens)
    if n == 0:
        print("[Train] No samples found.", file=sys.stderr); return
    print(f"[Train] {n} samples loaded.")

    # Blended target: 0.6 * search_score + 0.4 * outcome * 600, all STM-RELATIVE.
    # `scores` are now depth-N search scores (see _play_game), stm-relative, a far
    # better teacher than the static eval, so we lean harder on the game outcome to
    # push the net past the pure-imitation ceiling of the handcrafted evaluation.
    # `results` is the White-relative game outcome (+1 White won); flip it to the
    # side-to-move frame per position so the outcome term matches the stm-relative
    # search score (and the stm-first NNUE input ordering nnue_evaluate expects).
    def _stm_sign(fen: str) -> int:
        try: return 1 if fen.split()[1].lower() == "w" else -1
        except Exception: return 1
    targets = np.array(
        [0.6 * scores[i] + 0.4 * (results[i] * _stm_sign(fens[i])) * 600.0 for i in range(n)],
        dtype=np.float32)

    if king_safety_weight > 0.0:
        print(f"[Train] Folding king-safety term into targets (lever 3, weight={king_safety_weight})...")
        kt0 = time.time()
        ks_adj = np.array(
            [king_safety_weight * _stm_sign(fens[i]) * _king_safety_delta_white(fens[i]) for i in range(n)],
            dtype=np.float32)
        targets = np.clip(targets + ks_adj, -2000.0, 2000.0).astype(np.float32)
        nz = int(np.count_nonzero(np.abs(ks_adj) > 1e-3))
        print(f"[Train]   applied to {nz}/{n} positions "
              f"(mean|adj|={float(np.mean(np.abs(ks_adj))):.1f}cp, "
              f"max|adj|={float(np.max(np.abs(ks_adj))):.1f}cp) in {time.time()-kt0:.1f}s")

    print("[Train] Computing features...")
    ft0 = time.time()
    wfl: List = []; bfl: List = []; sides: List[int] = []; valid: List[bool] = []
    for i, fen in enumerate(fens):
        wf, bf, side = _fen_to_features(fen)
        wfl.append(wf); bfl.append(bf); sides.append(side); valid.append(wf is not None)
        if (i+1) % 5000 == 0: print(f"  ...{i+1}/{n}")
    vi = [i for i, v in enumerate(valid) if v]
    print(f"[Train] Features done ({time.time()-ft0:.1f}s). Valid: {len(vi)}/{n}")

    # Free the raw text/label lists (~80MB) now that targets + features are built;
    # they are unused in the epoch loop. Keeps peak RAM down on tight-memory hosts.
    del fens, scores, results
    import gc; gc.collect()

    weights = NNUEWeights(random_init=True)
    if init_weights and os.path.exists(init_weights):
        weights.load_weights(init_weights)
        print(f"[Train] Resumed from {init_weights} (epoch offset {epoch_offset}; "
              f"epochs {epoch_offset+1}..{epoch_offset+epochs} of {epoch_offset+epochs})")
    opt = AdamOptimizer(learning_rate)
    W1=weights.W1; b1=weights.b1; W2=weights.W2; b2=weights.b2; Wout=weights.Wout; bout=weights.bout

    nv = len(vi); nb = (nv + batch_size - 1) // batch_size

    for epoch in range(1, epochs+1):
        et0 = time.time(); random.shuffle(vi); epoch_loss = 0.0; bc = 0
        dW1=np.zeros_like(W1); db1=np.zeros_like(b1)
        dW2=np.zeros_like(W2); db2=np.zeros_like(b2)
        dWout=np.zeros_like(Wout); dbout=np.zeros_like(bout)

        for bs in range(0, nv, batch_size):
            bidx = vi[bs:bs+batch_size]; B = len(bidx)
            dW1[:]=0; db1[:]=0; dW2[:]=0; db2[:]=0; dWout[:]=0; dbout[:]=0
            batch_loss = 0.0

            for i in bidx:
                wf=wfl[i]; bf=bfl[i]; side=sides[i]; t=targets[i]
                wa, ba, concat, h0, h1, out_raw = _forward(wf, bf, side, W1, b1, W2, b2, Wout, bout)
                pred = float(out_raw[0]) * NNUE_SCALE
                error = pred - float(t)
                batch_loss += error ** 2
                d_out = np.array([2.0 * error * NNUE_SCALE / B], dtype=np.float32)
                dWout += np.outer(h1, d_out); dbout += d_out
                d_h1_pre = d_out @ Wout.T
                gate_h1 = ((h0 @ W2 + b2 > 0.0) & (h0 @ W2 + b2 < 127.0)).astype(np.float32)
                d_h1 = d_h1_pre * gate_h1
                dW2 += np.outer(h0, d_h1); db2 += d_h1
                d_h0_pre = d_h1 @ W2.T
                gate_h0 = ((concat > 0.0) & (concat < 127.0)).astype(np.float32)
                d_h0 = d_h0_pre * gate_h0
                if side == 1:
                    d_wa = d_h0[:NNUE_HIDDEN1_SIZE]; d_ba = d_h0[NNUE_HIDDEN1_SIZE:]
                else:
                    d_ba = d_h0[:NNUE_HIDDEN1_SIZE]; d_wa = d_h0[NNUE_HIDDEN1_SIZE:]
                db1 += d_wa + d_ba
                if wf: dW1[wf] += d_wa
                if bf: dW1[bf] += d_ba

            W1=opt.step("W1",dW1,W1); b1=opt.step("b1",db1,b1)
            W2=opt.step("W2",dW2,W2); b2=opt.step("b2",db2,b2)
            Wout=opt.step("Wout",dWout,Wout); bout=opt.step("bout",dbout,bout)
            epoch_loss += batch_loss / B; bc += 1
            if bc % 1000 == 0:
                print(f"  Epoch {epoch}/{epochs}  batch {bc}/{nb}  avg_loss={epoch_loss/bc:.4f}")

        weights.W1=W1; weights.b1=b1; weights.W2=W2; weights.b2=b2; weights.Wout=Wout; weights.bout=bout
        ep = epoch + epoch_offset  # absolute epoch number across resumes
        print(f"Epoch {ep}/{epoch_offset+epochs}  avg_loss={epoch_loss/max(bc,1):.4f}  ({time.time()-et0:.1f}s)")
        weights.save_weights(output_weights.replace(".npy", f"_epoch{ep}.npy"))

    weights.save_weights(output_weights)
    print(f"[Train] Complete. Final weights: {output_weights}")


# ============================================================
# CLI
# ============================================================

def _build_parser():
    p = argparse.ArgumentParser(description="YourFish NNUE — data generation and training",
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--generate", action="store_true", help="Generate self-play training data")
    p.add_argument("--games", type=int, default=50, help="Number of self-play games (default: 50)")
    p.add_argument("--depth", type=int, default=3, help="Search depth for self-play (default: 3)")
    p.add_argument("--random-openings", type=int, default=0,
                   help="Random UNLABELED opening plies/game for OOD/opening diversity (default: 0=off)")
    p.add_argument("--explore-eps", type=float, default=0.0,
                   help="Prob. of a random perturbation move during labeled self-play, for OOD coverage (default: 0.0=off)")
    p.add_argument("--seed", type=int, default=None,
                   help="RNG seed for reproducible self-play data generation (default: none)")
    p.add_argument("--data", default="training_data.csv", help="CSV file path (default: training_data.csv)")
    p.add_argument("--append", action="store_true",
                   help="Append to an existing --data file instead of overwriting (must match label convention)")
    p.add_argument("--train", action="store_true", help="Train NNUE weights from CSV")
    p.add_argument("--epochs", type=int, default=10, help="Training epochs (default: 10)")
    p.add_argument("--batch-size", type=int, default=256, help="Mini-batch size (default: 256)")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (default: 0.001)")
    p.add_argument("--weights", default="weights.npy", help="Output weights file (default: weights.npy)")
    p.add_argument("--king-safety-weight", type=float, default=0.0,
                   help="Lever-3: weight of the king-safety term folded into the training target\n"
                        "(0.0=off; ~1.5 teaches the net to distrust king-exposed positions)")
    p.add_argument("--init-weights", default=None,
                   help="Resume: initialize from these weights instead of random init")
    p.add_argument("--epoch-offset", type=int, default=0,
                   help="Resume: absolute epoch number already completed (snapshot numbering continues from here)")
    return p


def main():
    _configure_utf8_stdout()  # avoid cp1252 UnicodeEncodeError on Windows pipes
    parser = _build_parser(); args = parser.parse_args()
    if not args.generate and not args.train:
        parser.print_help(); sys.exit(0)
    if args.seed is not None:
        random.seed(args.seed)
    if args.generate:
        generate_training_data(n_games=args.games, depth=args.depth, output_file=args.data,
                               random_openings=args.random_openings, explore_eps=args.explore_eps,
                               append=args.append)
    if args.train:
        train(data_file=args.data, epochs=args.epochs, batch_size=args.batch_size,
              learning_rate=args.lr, output_weights=args.weights,
              king_safety_weight=args.king_safety_weight,
              init_weights=args.init_weights, epoch_offset=args.epoch_offset)


if __name__ == "__main__":
    main()