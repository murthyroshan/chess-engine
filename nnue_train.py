"""
nnue_train.py -- Self-play data generation and NNUE training for YourFish.

Only additional dependency beyond yourfish.py: numpy.

Usage:
    # Generate self-play training data (2 games, depth 2 -- quick test):
    python nnue_train.py --generate --games 2 --depth 2

    # Generate more data for real training:
    python nnue_train.py --generate --games 200 --depth 4

    # Train NNUE weights from CSV data:
    python nnue_train.py --train --data training_data.csv --epochs 5 --batch-size 256

    # Generate then immediately train:
    python nnue_train.py --generate --games 50 --depth 3 --train --epochs 3
"""

import sys
import os
import csv
import time
import random
import argparse
from typing import List, Tuple, Optional

# ---------------------------------------------------------------------------
# Ensure we can import from yourfish.py in the same directory
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import numpy as np
except ImportError:
    print("ERROR: numpy is required.  Install it with:  pip install numpy",
          file=sys.stderr)
    sys.exit(1)

# Import everything we need from the engine
from yourfish import (
    Board, Move,
    legal_moves, make_move_v2, unmake_move_v2,
    announce_result, search, iterative_deepening,
    _init_zobrist, evaluate,
    NNUEWeights, Accumulator,
    get_active_features,
    NNUE_INPUT_SIZE, NNUE_HIDDEN1_SIZE, NNUE_HIDDEN2_SIZE, NNUE_OUTPUT_SIZE,
    NNUE_SCALE,
    _clipped_relu,
    load_nnue, init_nnue_for_board,
    INF,
)

# ============================================================
# === SELF-PLAY DATA GENERATION ===
# ============================================================

DATA_COLUMNS = ["fen", "score", "result"]


def _play_game(
    depth: int,
    max_moves: int = 300,
) -> List[Tuple[str, int, int]]:
    """Play one self-play game and return list of (fen, score, result).

    score  : static evaluation from White's perspective (cp) before the move.
    result : +1 = White wins, 0 = draw, -1 = Black wins.
    """
    board = Board()
    board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    _init_zobrist(board)

    positions: List[Tuple[str, int]] = []   # (fen, eval_score)
    result_val: int = 0   # default: draw

    for _ in range(max_moves):
        # Check terminal
        terminal = announce_result(board)
        if terminal:
            if "White wins" in terminal:
                result_val = 1
            elif "Black wins" in terminal:
                result_val = -1
            else:
                result_val = 0
            break

        # Record position FEN and static eval BEFORE the move
        fen = board.to_fen()
        score = evaluate(board)
        positions.append((fen, score))

        # Search for best move
        move = iterative_deepening(board, depth)
        if move is None:
            break

        # Make the move
        make_move_v2(board, move)

    # Assemble records with the game outcome
    records: List[Tuple[str, int, int]] = [
        (fen, sc, result_val) for (fen, sc) in positions
    ]
    return records


def generate_training_data(
    n_games: int,
    depth: int,
    output_file: str = "training_data.csv",
) -> None:
    """Generate self-play training data and save to CSV.

    Args:
        n_games:     Number of games to play.
        depth:       Alpha-beta search depth used for both players.
        output_file: Path to output CSV file.
    """
    print(f"[DataGen] Generating {n_games} self-play games at depth {depth}...")
    print(f"[DataGen] Output: {output_file}")

    # Use 'w' if file does not exist or is empty, so we write the header
    mode = "w" if (not os.path.exists(output_file) or os.path.getsize(output_file) == 0) else "a"
    total_positions = 0
    t0 = time.time()

    with open(output_file, mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if mode == "w":
            writer.writerow(DATA_COLUMNS)

        for game_idx in range(n_games):
            game_t0 = time.time()
            records = _play_game(depth)
            writer.writerows(records)
            f.flush()
            total_positions += len(records)
            dt = time.time() - game_t0
            print(
                f"  Game {game_idx + 1:4d}/{n_games}  "
                f"positions: {len(records):3d}  "
                f"total: {total_positions:6d}  "
                f"({dt:.1f}s)"
            )

    elapsed = time.time() - t0
    print(
        f"[DataGen] Done. {total_positions} positions in {n_games} games "
        f"({elapsed:.1f}s total)"
    )


# ============================================================
# === FEATURE COMPUTATION FOR TRAINING ===
# ============================================================

def _fen_to_features(
    fen: str,
) -> Tuple[Optional[List[int]], Optional[List[int]], int]:
    """Parse a FEN and return (white_feature_indices, black_feature_indices, side).

    Returns (None, None, 0) on error.
    """
    try:
        board = Board()
        board.parse_fen(fen)
        w_feats = get_active_features(board, 1)
        b_feats = get_active_features(board, -1)
        side = board.side   # +1 White, -1 Black
        return w_feats, b_feats, side
    except Exception:
        return None, None, 0


# ============================================================
# === FORWARD PASS (training version -- accepts explicit weights) ===
# ============================================================

def _forward(
    w_feat_indices: List[int],
    b_feat_indices: List[int],
    side: int,
    W1: "np.ndarray",
    b1: "np.ndarray",
    W2: "np.ndarray",
    b2: "np.ndarray",
    Wout: "np.ndarray",
    bout: "np.ndarray",
) -> Tuple[
    "np.ndarray", "np.ndarray", "np.ndarray",
    "np.ndarray", "np.ndarray", "np.ndarray",
]:
    """Forward pass returning all activations for backprop.

    Returns:
        (white_acc, black_acc, concat_in, h0, h1, out_raw)
    """
    # Accumulator (pre-ReLU linear values)
    white_acc = b1.copy()
    black_acc = b1.copy()
    if w_feat_indices:
        white_acc += W1[w_feat_indices].sum(axis=0)
    if b_feat_indices:
        black_acc += W1[b_feat_indices].sum(axis=0)

    # Concatenate: active side first
    if side == 1:
        concat_in = np.concatenate([white_acc, black_acc])
    else:
        concat_in = np.concatenate([black_acc, white_acc])

    h0 = _clipped_relu(concat_in)                   # (512,)
    h1 = _clipped_relu(h0 @ W2 + b2)               # (32,)
    out_raw = h1 @ Wout + bout                       # (1,)

    return white_acc, black_acc, concat_in, h0, h1, out_raw


# ============================================================
# === ADAM OPTIMISER (from scratch) ===
# ============================================================

class AdamOptimizer:
    """Adam optimiser implemented from scratch using numpy.

    Maintains first-moment (m) and second-moment (v) estimates
    for each parameter tensor.  Call step() with the raw gradient
    and receive the Adam-adjusted update.
    """

    def __init__(
        self,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t: int = 0
        # Per-parameter running estimates -- keyed by parameter name
        self._m: dict = {}
        self._v: dict = {}

    def step(
        self,
        name: str,
        grad: "np.ndarray",
        param: "np.ndarray",
    ) -> "np.ndarray":
        """Compute the Adam update and return the updated parameter.

        Args:
            name:  Unique string key identifying this parameter tensor.
            grad:  Gradient of the same shape as param.
            param: Current parameter values (NOT modified in-place).

        Returns:
            Updated parameter array.
        """
        self.t += 1

        if name not in self._m:
            self._m[name] = np.zeros_like(param)
            self._v[name] = np.zeros_like(param)

        m = self._m[name]
        v = self._v[name]

        # Biased first and second moment estimates
        m[:] = self.beta1 * m + (1.0 - self.beta1) * grad
        v[:] = self.beta2 * v + (1.0 - self.beta2) * (grad ** 2)

        # Bias-corrected estimates
        m_hat = m / (1.0 - self.beta1 ** self.t)
        v_hat = v / (1.0 - self.beta2 ** self.t)

        update = self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
        return param - update


# ============================================================
# === TRAINING LOOP ===
# ============================================================

def train(
    data_file: str = "training_data.csv",
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    output_weights: str = "weights.npy",
) -> None:
    """Train NNUE weights on self-play data using manual backprop + Adam.

    Loss = MSE(nnue_output_cp, 0.7 * score + 0.3 * result * 600)

    Blends engine centipawn score (0.7) with game outcome rescaled to
    the same centipawn magnitude (0.3 * +-600 = +-180).

    Args:
        data_file:      Path to CSV file from generate_training_data().
        epochs:         Number of full passes over the dataset.
        batch_size:     Mini-batch size.
        learning_rate:  Adam learning rate.
        output_weights: Where to save trained weights (per epoch + final).
    """
    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print(f"[Train] Loading data from {data_file}...")
    fens: List[str] = []
    scores: List[float] = []
    results: List[float] = []

    with open(data_file, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            if row[0].strip().lower() == "fen":
                continue
            try:
                fens.append(row[0])
                scores.append(float(row[1]))
                results.append(float(row[2]))
            except ValueError:
                continue

    n_samples = len(fens)
    if n_samples == 0:
        print("[Train] No valid samples found.  Exiting.", file=sys.stderr)
        return
    print(f"[Train] {n_samples} samples loaded.")

    # Compute blended targets
    targets = np.array(
        [0.7 * scores[i] + 0.3 * results[i] * 600.0 for i in range(n_samples)],
        dtype=np.float32,
    )

    # ------------------------------------------------------------------
    # Pre-compute features (done once)
    # ------------------------------------------------------------------
    print("[Train] Computing NNUE features for all positions...")
    feat_t0 = time.time()
    w_feats_list: List[Optional[List[int]]] = []
    b_feats_list: List[Optional[List[int]]] = []
    sides: List[int] = []
    valid_mask: List[bool] = []

    for i, fen in enumerate(fens):
        wf, bf, side = _fen_to_features(fen)
        w_feats_list.append(wf)
        b_feats_list.append(bf)
        sides.append(side)
        valid_mask.append(wf is not None)
        if (i + 1) % 5000 == 0:
            print(f"  ...{i + 1}/{n_samples} features computed")

    valid_indices = [i for i, v in enumerate(valid_mask) if v]
    print(
        f"[Train] Feature computation done ({time.time() - feat_t0:.1f}s).  "
        f"Valid: {len(valid_indices)}/{n_samples}"
    )

    # ------------------------------------------------------------------
    # Initialise weights and optimiser
    # ------------------------------------------------------------------
    weights = NNUEWeights(random_init=True)
    opt = AdamOptimizer(learning_rate=learning_rate)

    W1 = weights.W1
    b1 = weights.b1
    W2 = weights.W2
    b2 = weights.b2
    Wout = weights.Wout
    bout = weights.bout

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    n_valid = len(valid_indices)
    n_batches = (n_valid + batch_size - 1) // batch_size

    for epoch in range(1, epochs + 1):
        epoch_t0 = time.time()
        random.shuffle(valid_indices)
        epoch_loss = 0.0
        batch_count = 0

        # Gradient accumulators (zeroed each batch)
        dW1 = np.zeros_like(W1)
        db1 = np.zeros_like(b1)
        dW2 = np.zeros_like(W2)
        db2 = np.zeros_like(b2)
        dWout = np.zeros_like(Wout)
        dbout = np.zeros_like(bout)

        for batch_start in range(0, n_valid, batch_size):
            batch_idx = valid_indices[batch_start: batch_start + batch_size]
            B = len(batch_idx)

            # Zero gradients
            dW1[:] = 0.0
            db1[:] = 0.0
            dW2[:] = 0.0
            db2[:] = 0.0
            dWout[:] = 0.0
            dbout[:] = 0.0

            batch_loss = 0.0

            for i in batch_idx:
                wf = w_feats_list[i]
                bf = b_feats_list[i]
                side = sides[i]
                t = targets[i]

                # ---- Forward pass ----
                white_acc, black_acc, concat_in, h0, h1, out_raw = _forward(
                    wf, bf, side, W1, b1, W2, b2, Wout, bout
                )

                # Network output scaled to centipawns
                pred = float(out_raw[0]) * NNUE_SCALE
                error = pred - float(t)   # residual

                # ---- Loss accumulation (MSE per sample) ----
                batch_loss += error ** 2

                # ---- Backward pass (explicit gradients) ----
                # d(MSE)/d(out_raw[0]) = 2 * error * NNUE_SCALE  (chain rule through scaling)
                # Divide by B for mean gradient over batch
                d_out_raw = np.array(
                    [2.0 * error * NNUE_SCALE / B], dtype=np.float32
                )

                # --- Output layer: out_raw = h1 @ Wout + bout ---
                dWout += np.outer(h1, d_out_raw)           # (32, 1)
                dbout += d_out_raw                          # (1,)
                d_h1_pre_relu = d_out_raw @ Wout.T         # (32,)

                # --- Clipped ReLU gate for h1 ---
                # h1_linear = h0 @ W2 + b2
                h1_linear = h0 @ W2 + b2
                gate_h1 = ((h1_linear > 0.0) & (h1_linear < 127.0)).astype(np.float32)
                d_h1 = d_h1_pre_relu * gate_h1             # (32,)

                # --- Hidden layer 2: h1 = crelu(h0 @ W2 + b2) ---
                dW2 += np.outer(h0, d_h1)                  # (512, 32)
                db2 += d_h1                                 # (32,)
                d_h0_pre_relu = d_h1 @ W2.T                # (512,)

                # --- Clipped ReLU gate for h0 ---
                gate_h0 = ((concat_in > 0.0) & (concat_in < 127.0)).astype(np.float32)
                d_h0 = d_h0_pre_relu * gate_h0             # (512,)

                # --- Accumulator / bias gradients ---
                # Undo the perspective-based concatenation order
                if side == 1:
                    d_white_acc = d_h0[:NNUE_HIDDEN1_SIZE]
                    d_black_acc = d_h0[NNUE_HIDDEN1_SIZE:]
                else:
                    d_black_acc = d_h0[:NNUE_HIDDEN1_SIZE]
                    d_white_acc = d_h0[NNUE_HIDDEN1_SIZE:]

                # b1 receives gradients from both perspectives
                db1 += d_white_acc + d_black_acc

                # W1: each active feature row receives the accumulator gradient
                if wf:
                    dW1[wf] += d_white_acc   # broadcast over active feature rows
                if bf:
                    dW1[bf] += d_black_acc

            # ---- Adam parameter updates ----
            W1 = opt.step("W1", dW1, W1)
            b1 = opt.step("b1", db1, b1)
            W2 = opt.step("W2", dW2, W2)
            b2 = opt.step("b2", db2, b2)
            Wout = opt.step("Wout", dWout, Wout)
            bout = opt.step("bout", dbout, bout)

            epoch_loss += batch_loss / B
            batch_count += 1

            if batch_count % 1000 == 0:
                avg_loss = epoch_loss / batch_count
                print(
                    f"  Epoch {epoch}/{epochs}  "
                    f"batch {batch_count}/{n_batches}  "
                    f"avg_loss={avg_loss:.4f}"
                )

        # Update weight tensors in the NNUEWeights container for the next epoch
        weights.W1 = W1
        weights.b1 = b1
        weights.W2 = W2
        weights.b2 = b2
        weights.Wout = Wout
        weights.bout = bout

        epoch_avg_loss = epoch_loss / max(batch_count, 1)
        epoch_dt = time.time() - epoch_t0
        print(
            f"Epoch {epoch}/{epochs} done  "
            f"avg_loss={epoch_avg_loss:.4f}  "
            f"({epoch_dt:.1f}s)"
        )

        # Save checkpoint after every epoch
        epoch_path = output_weights.replace(".npy", f"_epoch{epoch}.npy")
        weights.save_weights(epoch_path)

    # Final save
    weights.save_weights(output_weights)
    print(f"[Train] Training complete.  Final weights: {output_weights}")


# ============================================================
# === CLI ===
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="YourFish NNUE -- self-play data generation and training",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # --- Generate ---
    p.add_argument(
        "--generate", action="store_true",
        help="Generate self-play training data",
    )
    p.add_argument(
        "--games", type=int, default=50,
        help="Number of self-play games to generate (default: 50)",
    )
    p.add_argument(
        "--depth", type=int, default=3,
        help="Search depth for both players during self-play (default: 3)",
    )
    p.add_argument(
        "--data", default="training_data.csv",
        help="CSV file path for training data (default: training_data.csv)",
    )

    # --- Train ---
    p.add_argument(
        "--train", action="store_true",
        help="Train NNUE weights from a CSV data file",
    )
    p.add_argument(
        "--epochs", type=int, default=10,
        help="Number of training epochs (default: 10)",
    )
    p.add_argument(
        "--batch-size", type=int, default=256,
        help="Mini-batch size (default: 256)",
    )
    p.add_argument(
        "--lr", type=float, default=1e-3,
        help="Adam learning rate (default: 0.001)",
    )
    p.add_argument(
        "--weights", default="weights.npy",
        help="Output weights file (default: weights.npy)",
    )

    return p


def main() -> None:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args()

    if not args.generate and not args.train:
        parser.print_help()
        sys.exit(0)

    if args.generate:
        generate_training_data(
            n_games=args.games,
            depth=args.depth,
            output_file=args.data,
        )

    if args.train:
        train(
            data_file=args.data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            output_weights=args.weights,
        )


if __name__ == "__main__":
    main()
