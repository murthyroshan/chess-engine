"""Upgraded NNUE trainer (E6): WDL-space loss + validation split + best-net keep.

Two fixes over nnue_train.py's trainer (which it reuses for forward/features):

1. WDL-space loss. Raw-cp MSE lets |2000cp| outliers dominate gradients ~100x
   over the small positional differences that decide normal games. Both the
   prediction and the target pass through the logistic win-probability map
   p = sigmoid(cp / K), K = 400/ln(10) (the classic 10^(-cp/400) curve), and
   the loss is MSE in probability space. The net still OUTPUTS centipawns, so
   engine inference is completely unchanged.

2. Validation split + best-checkpoint. 5% of positions are held out; after
   every epoch the val loss decides whether this net is the best so far, and
   the BEST net (not the last) becomes the output. This is the guard that
   would have caught E1's fit-better-play-worse collapse.

Usage:
  python nnue_train2.py --data training_data_quiet.csv --epochs 30
                        --batch-size 256 --lr 1e-3 --weights weights_e6.npy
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
import argparse
import csv
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_train import AdamOptimizer, _fen_to_features, _forward
from yourfish import NNUE_SCALE, NNUE_HIDDEN1_SIZE, NNUEWeights

K_WDL = 400.0 / np.log(10.0)  # ~173.7cp; p = 1/(1+10^(-cp/400))


def _stm_sign(fen: str) -> int:
    """+1 white to move, -1 black (nnue_train keeps this nested; redefined here)."""
    try:
        return 1 if fen.split()[1].lower() == "w" else -1
    except Exception:
        return 1


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x / K_WDL))


def load_rows(path):
    fens, scores, results = [], [], []
    # utf-8-sig: tolerate a BOM (files written by PowerShell/Excel).
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 3 or row[0].strip().lower() == "fen":
                continue
            try:
                # Parse BEFORE appending: a malformed row must skip the WHOLE
                # row, not desync fens from scores (silent label corruption).
                s = float(row[1]); r = float(row[2])
            except ValueError:
                continue
            fens.append(row[0]); scores.append(s); results.append(r)
    return fens, scores, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weights", default="weights_e6.npy")
    ap.add_argument("--val-split", type=float, default=0.05)
    # Chunked runs (GitHub Actions 6h job cap): resume from a checkpoint and
    # stop cleanly on a wall-clock budget; the next run continues.
    ap.add_argument("--init-weights", default=None,
                    help="checkpoint .npy to resume from (default: fresh init)")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop after the epoch that crosses this wall-clock "
                         "budget (0 = no limit)")
    args = ap.parse_args()
    t_start = time.time()

    print(f"[Train2] Loading {args.data}...")
    fens, scores, results = load_rows(args.data)
    n = len(fens)
    if n == 0:
        sys.exit("[Train2] no samples")
    print(f"[Train2] {n} samples")

    # Same blended cp target as the base trainer, then into probability space.
    targets_cp = np.array(
        [0.6 * scores[i] + 0.4 * (results[i] * _stm_sign(fens[i])) * 600.0 for i in range(n)],
        dtype=np.float32)

    print("[Train2] Computing features...")
    t0 = time.time()
    wfl, bfl, sides, valid = [], [], [], []
    for i, fen in enumerate(fens):
        wf, bf, side = _fen_to_features(fen)
        wfl.append(wf); bfl.append(bf); sides.append(side); valid.append(wf is not None)
        if (i + 1) % 20000 == 0:
            print(f"  ...{i+1}/{n}")
    vi = [i for i, v in enumerate(valid) if v]
    print(f"[Train2] features done ({time.time()-t0:.0f}s), valid {len(vi)}/{n}")
    del fens, scores, results
    import gc; gc.collect()

    # Deterministic train/val split.
    rng = random.Random(1234)
    rng.shuffle(vi)
    n_val = max(1, int(len(vi) * args.val_split))
    val_idx = vi[:n_val]
    train_idx = vi[n_val:]
    print(f"[Train2] train {len(train_idx)} / val {len(val_idx)}")

    weights = NNUEWeights(random_init=True)
    if args.init_weights:
        d = np.load(args.init_weights, allow_pickle=True).item()
        weights.W1 = d["W1"].astype(np.float32)
        weights.b1 = d["b1"].astype(np.float32)
        weights.W2 = d["W2"].astype(np.float32)
        weights.b2 = d["b2"].astype(np.float32)
        weights.Wout = d["Wout"].astype(np.float32)
        weights.bout = d["bout"].astype(np.float32)
        print(f"[Train2] resumed from {args.init_weights}")
    opt = AdamOptimizer(args.lr)
    W1, b1 = weights.W1, weights.b1
    W2, b2 = weights.W2, weights.b2
    Wout, bout = weights.Wout, weights.bout

    def evaluate_val():
        """(val prob-space MSE, val cp RMSE)"""
        se_p = 0.0
        se_cp = 0.0
        for i in val_idx:
            _wa, _ba, _c, _h0, h1, out_raw = _forward(
                wfl[i], bfl[i], sides[i], W1, b1, W2, b2, Wout, bout)
            pred = float(out_raw[0]) * NNUE_SCALE
            e_p = float(sigmoid(pred) - sigmoid(targets_cp[i]))
            se_p += e_p * e_p
            d = pred - float(targets_cp[i])
            se_cp += d * d
        m = max(1, len(val_idx))
        return se_p / m, (se_cp / m) ** 0.5

    best_val = float("inf")
    best_saved = False
    bs = args.batch_size
    for epoch in range(1, args.epochs + 1):
        et0 = time.time()
        rng.shuffle(train_idx)
        ep_loss = 0.0
        bc = 0
        dW1 = np.zeros_like(W1); db1 = np.zeros_like(b1)
        dW2 = np.zeros_like(W2); db2 = np.zeros_like(b2)
        dWout = np.zeros_like(Wout); dbout = np.zeros_like(bout)
        for s in range(0, len(train_idx), bs):
            bidx = train_idx[s:s + bs]
            B = len(bidx)
            dW1[:] = 0; db1[:] = 0; dW2[:] = 0; db2[:] = 0; dWout[:] = 0; dbout[:] = 0
            batch_loss = 0.0
            for i in bidx:
                wf, bf, side, t = wfl[i], bfl[i], sides[i], float(targets_cp[i])
                wa, ba, concat, h0, h1, out_raw = _forward(wf, bf, side, W1, b1, W2, b2, Wout, bout)
                pred = float(out_raw[0]) * NNUE_SCALE
                pp = float(sigmoid(pred))
                pt = float(sigmoid(t))
                err_p = pp - pt
                batch_loss += err_p * err_p
                # d(loss)/d(out_raw): 2*err_p * dsigmoid/dcp * dcp/dout_raw
                dsig = pp * (1.0 - pp) / K_WDL
                d_out = np.array([2.0 * err_p * dsig * NNUE_SCALE / B], dtype=np.float32)
                dWout += np.outer(h1, d_out); dbout += d_out
                d_h1_pre = d_out @ Wout.T
                pre_h1 = h0 @ W2 + b2
                gate_h1 = ((pre_h1 > 0.0) & (pre_h1 < 127.0)).astype(np.float32)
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
                if wf:
                    dW1[wf] += d_wa
                if bf:
                    dW1[bf] += d_ba
            W1 = opt.step("W1", dW1, W1); b1 = opt.step("b1", db1, b1)
            W2 = opt.step("W2", dW2, W2); b2 = opt.step("b2", db2, b2)
            Wout = opt.step("Wout", dWout, Wout); bout = opt.step("bout", dbout, bout)
            ep_loss += batch_loss / B
            bc += 1
        val_p, val_cp = evaluate_val()
        marker = ""
        if val_p < best_val:
            best_val = val_p
            weights.W1, weights.b1 = W1, b1
            weights.W2, weights.b2 = W2, b2
            weights.Wout, weights.bout = Wout, bout
            weights.save_weights(args.weights)  # best-so-far IS the output
            best_saved = True
            marker = "  <-- new best (saved)"
        print(f"Epoch {epoch}/{args.epochs}  train_p={ep_loss/max(bc,1):.6f}  "
              f"val_p={val_p:.6f}  val_cpRMSE={val_cp:.0f}  ({time.time()-et0:.0f}s){marker}",
              flush=True)
        if args.max_minutes and (time.time() - t_start) / 60.0 >= args.max_minutes:
            print(f"[Train2] wall-clock budget hit after epoch {epoch} — "
                  f"stopping cleanly (resume with --init-weights)", flush=True)
            break

    if not best_saved:
        weights.save_weights(args.weights)
    print(f"[Train2] Complete. Best-val weights: {args.weights}")


if __name__ == "__main__":
    main()
