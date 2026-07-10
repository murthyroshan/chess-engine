"""Vectorized NNUE trainer (v3): batched numpy math, same recipe as v2.

Replaces nnue_train2's per-sample python loop with batch matrix operations —
the whole forward/backward for a 256-position batch is a handful of numpy
calls, and the sparse W1 gradient is accumulated with a sort+reduceat trick
instead of 256 individual outer products. Same WDL loss, same validation
split + best-checkpoint guard, same CLI (plus the v2 resume/budget flags),
same "Epoch N/M ... val_cpRMSE=X" output format (the Actions pipeline
parses it).

Speed target: 5-10x over v2 — required for Stockfish-teacher datasets
(500k-1M rows) to fit useful epoch counts inside 5h Actions chunks.
"""
import argparse
import csv
import os
import random
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tools"))  # nnue_train lives in tools/
from nnue_train import AdamOptimizer, _fen_to_features
from yourfish import NNUE_SCALE, NNUE_HIDDEN1_SIZE, NNUEWeights

K_WDL = 400.0 / np.log(10.0)
H1 = NNUE_HIDDEN1_SIZE


def _stm_sign(fen: str) -> int:
    try:
        return 1 if fen.split()[1].lower() == "w" else -1
    except Exception:  # noqa: BLE001
        return 1


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x / K_WDL))


def load_rows(path):
    fens, scores, results = [], [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 3 or row[0].strip().lower() == "fen":
                continue
            try:
                s = float(row[1]); r = float(row[2])
            except ValueError:
                continue
            fens.append(row[0]); scores.append(s); results.append(r)
    return fens, scores, results


class Ragged:
    """Concatenated per-sample index lists: cat[off[i]:off[i+1]] = sample i."""

    def __init__(self, lists):
        self.off = np.zeros(len(lists) + 1, dtype=np.int64)
        np.cumsum([len(l) for l in lists], out=self.off[1:])
        self.cat = np.fromiter((x for l in lists for x in l),
                               dtype=np.int64, count=int(self.off[-1]))

    def batch(self, idx):
        """(concat indices, per-sample counts) for the samples in idx."""
        counts = (self.off[idx + 1] - self.off[idx]).astype(np.int64)
        out = np.empty(int(counts.sum()), dtype=np.int64)
        pos = 0
        for i, n in zip(idx, counts):
            out[pos:pos + n] = self.cat[self.off[i]:self.off[i] + n]
            pos += n
        return out, counts


def grouped_sums(idx_cat, rows):
    """(unique indices, per-index summed rows) — sort + reduceat, no dense
    scatter (a dense 40960x256 gradient + dense Adam step per batch was the
    REAL bottleneck of trainer v2, measured, not the per-sample loop)."""
    order = np.argsort(idx_cat, kind="stable")
    si = idx_cat[order]
    sr = rows[order]
    starts = np.flatnonzero(np.r_[True, si[1:] != si[:-1]])
    return si[starts], np.add.reduceat(sr, starts, axis=0)


class LazyAdamRows:
    """Adam applied only to the embedding rows a batch touches (standard
    sparse-embedding practice; untouched rows keep stale moments, which is
    the usual LazyAdam approximation)."""

    def __init__(self, shape, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0

    def step_rows(self, W, rows, grads):
        self.t += 1
        m = self.m[rows]
        v = self.v[rows]
        m = self.b1 * m + (1 - self.b1) * grads
        v = self.b2 * v + (1 - self.b2) * (grads * grads)
        self.m[rows] = m
        self.v[rows] = v
        mh = m / (1 - self.b1 ** self.t)
        vh = v / (1 - self.b2 ** self.t)
        W[rows] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weights", default="weights_v3.npy")
    ap.add_argument("--val-split", type=float, default=0.05)
    ap.add_argument("--init-weights", default=None)
    ap.add_argument("--max-minutes", type=float, default=0)
    args = ap.parse_args()
    t_start = time.time()

    print(f"[Train3] Loading {args.data}...", flush=True)
    fens, scores, results = load_rows(args.data)
    n = len(fens)
    if n == 0:
        sys.exit("[Train3] no samples")
    print(f"[Train3] {n} samples", flush=True)

    targets_cp = np.array(
        [0.6 * scores[i] + 0.4 * (results[i] * _stm_sign(fens[i])) * 600.0
         for i in range(n)], dtype=np.float32)

    print("[Train3] Computing features...", flush=True)
    t0 = time.time()
    wfl, bfl, sides_l, keep = [], [], [], []
    for i, fen in enumerate(fens):
        wf, bf, side = _fen_to_features(fen)
        if wf is None or bf is None or not wf or not bf:
            continue
        keep.append(i); wfl.append(wf); bfl.append(bf); sides_l.append(side)
        if (i + 1) % 50000 == 0:
            print(f"  ...{i+1}/{n}", flush=True)
    targets_cp = targets_cp[np.array(keep, dtype=np.int64)]
    sides = np.array(sides_l, dtype=np.int8)
    W = Ragged(wfl); Bk = Ragged(bfl)
    del fens, scores, results, wfl, bfl, sides_l
    import gc; gc.collect()
    m = len(keep)
    print(f"[Train3] features done ({time.time()-t0:.0f}s), valid {m}/{n}",
          flush=True)

    rng = random.Random(1234)
    vi = list(range(m))
    rng.shuffle(vi)
    n_val = max(1, int(m * args.val_split))
    val_idx = np.array(vi[:n_val], dtype=np.int64)
    train_idx = vi[n_val:]
    print(f"[Train3] train {len(train_idx)} / val {len(val_idx)}", flush=True)

    weights = NNUEWeights(random_init=True)
    if args.init_weights:
        d = np.load(args.init_weights, allow_pickle=True).item()
        for k in ("W1", "b1", "W2", "b2", "Wout", "bout"):
            setattr(weights, k, d[k].astype(np.float32))
        print(f"[Train3] resumed from {args.init_weights}", flush=True)
    opt = AdamOptimizer(args.lr)
    W1, b1 = weights.W1, weights.b1
    W2, b2 = weights.W2, weights.b2
    Wout, bout = weights.Wout, weights.bout
    w1_opt = LazyAdamRows(W1.shape, args.lr)

    def forward(idx):
        """(acc_first_second concat clipped X, pre1, h1, pred_cp, caches)"""
        wc, wcnt = W.batch(idx)
        bc, bcnt = Bk.batch(idx)
        B = len(idx)
        aw = np.repeat(b1[None, :], B, axis=0)
        ab = np.repeat(b1[None, :], B, axis=0)
        if wc.size:
            ws = np.add.reduceat(W1[wc], np.r_[0, np.cumsum(wcnt)[:-1]], axis=0)
            aw += ws
        if bc.size:
            bs = np.add.reduceat(W1[bc], np.r_[0, np.cumsum(bcnt)[:-1]], axis=0)
            ab += bs
        white_stm = (sides[idx] == 1)[:, None]
        first = np.where(white_stm, aw, ab)
        second = np.where(white_stm, ab, aw)
        X = np.clip(np.concatenate([first, second], axis=1), 0.0, 127.0)
        pre1 = X @ W2 + b2
        h1 = np.clip(pre1, 0.0, 127.0)
        out = h1 @ Wout + bout
        pred = out[:, 0] * NNUE_SCALE
        return (wc, wcnt, bc, bcnt, aw, ab, white_stm, X, pre1, h1, pred)

    def evaluate_val():
        se_p = se_cp = 0.0
        for s in range(0, len(val_idx), 2048):
            idx = val_idx[s:s + 2048]
            pred = forward(idx)[-1]
            t = targets_cp[idx]
            e = sigmoid(pred) - sigmoid(t)
            se_p += float((e * e).sum())
            d = pred - t
            se_cp += float((d * d).sum())
        k = max(1, len(val_idx))
        return se_p / k, (se_cp / k) ** 0.5

    best_val = float("inf")
    best_saved = False
    bs = args.batch_size
    for epoch in range(1, args.epochs + 1):
        et0 = time.time()
        rng.shuffle(train_idx)
        ep_loss = 0.0
        bc_n = 0
        for s in range(0, len(train_idx), bs):
            idx = np.array(train_idx[s:s + bs], dtype=np.int64)
            B = len(idx)
            (wc, wcnt, bcat, bcnt, aw, ab, white_stm,
             X, pre1, h1, pred) = forward(idx)
            t = targets_cp[idx]
            p = sigmoid(pred)
            pt = sigmoid(t)
            err = p - pt
            ep_loss += float((err * err).mean())
            bc_n += 1
            d_out = (2.0 * err * p * (1.0 - p) / K_WDL * NNUE_SCALE / B
                     ).astype(np.float32)[:, None]
            dWout = h1.T @ d_out
            dbout = d_out.sum(axis=0)
            d_h1 = (d_out @ Wout.T) * ((pre1 > 0.0) & (pre1 < 127.0))
            dW2 = X.T @ d_h1
            db2 = d_h1.sum(axis=0)
            # gate on the CONCAT pre-activation (aw/ab in stm order pre-clip)
            pre_concat = np.concatenate(
                [np.where(white_stm, aw, ab), np.where(white_stm, ab, aw)],
                axis=1)
            d_h0 = (d_h1 @ W2.T) * ((pre_concat > 0.0) & (pre_concat < 127.0))
            d_first, d_second = d_h0[:, :H1], d_h0[:, H1:]
            d_wacc = np.where(white_stm, d_first, d_second).astype(np.float32)
            d_bacc = np.where(white_stm, d_second, d_first).astype(np.float32)
            db1 = (d_wacc + d_bacc).sum(axis=0)
            all_idx = np.concatenate([wc, bcat])
            all_rows = np.concatenate([np.repeat(d_wacc, wcnt, axis=0),
                                       np.repeat(d_bacc, bcnt, axis=0)])
            uniq, sums = grouped_sums(all_idx, all_rows)
            w1_opt.step_rows(W1, uniq, sums)
            b1 = opt.step("b1", db1, b1)
            W2 = opt.step("W2", dW2, W2); b2 = opt.step("b2", db2, b2)
            Wout = opt.step("Wout", dWout, Wout)
            bout = opt.step("bout", dbout, bout)
        val_p, val_cp = evaluate_val()
        marker = ""
        if val_p < best_val:
            best_val = val_p
            weights.W1, weights.b1 = W1, b1
            weights.W2, weights.b2 = W2, b2
            weights.Wout, weights.bout = Wout, bout
            weights.save_weights(args.weights)
            best_saved = True
            marker = "  <-- new best (saved)"
        print(f"Epoch {epoch}/{args.epochs}  train_p={ep_loss/max(bc_n,1):.6f}  "
              f"val_p={val_p:.6f}  val_cpRMSE={val_cp:.0f}  "
              f"({time.time()-et0:.0f}s){marker}", flush=True)
        if args.max_minutes and (time.time() - t_start) / 60.0 >= args.max_minutes:
            print(f"[Train3] wall-clock budget hit after epoch {epoch} — "
                  f"stopping cleanly (resume with --init-weights)", flush=True)
            break

    if not best_saved:
        weights.save_weights(args.weights)
    print(f"[Train3] Complete. Best-val weights: {args.weights}", flush=True)


if __name__ == "__main__":
    main()
