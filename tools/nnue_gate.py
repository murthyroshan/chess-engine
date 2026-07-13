"""Score an eval by how well it agrees with Stockfish — the cheap NNUE gate.

For five bank versions the only verdict we had on a net was a 16-game cloud A/B
costing ~45 min of runner time, and it always said the same thing (0/16/0)
without saying WHY. This says why in ~30 seconds, on held-out positions:

    corr(net, stockfish)   vs   corr(handcrafted, stockfish)

The handcrafted eval IS the opponent in that A/B, so its correlation on the same
positions is the bar. A net below the bar is a worse evaluator than the thing it
replaces and cannot be expected to win the match — don't spend a runner on it.

Measured 2026-07-13 on 4000 held-out positions (this is why NNUE is shelved):

    handcrafted (THE BAR) .... 0.902
    best net ever, 9M rows ... 0.596
    200k self-play ........... 0.340
    200k lichess elite 2400+ . 0.038   (elite games are too balanced to teach
                                        an eval: only 6% of positions are
                                        beyond +/-300cp, vs 43% in self-play)

Both evals are compared STM-RELATIVE against the bank's stockfish `score` column
(SF UCI cp is stm-relative; `yourfish evalfens` prints white-relative, so it is
flipped here).

Usage:  python tools/nnue_gate.py <bank.csv> <net.npy> [<net2.npy> ...]
        (bank.csv = fen,score,result rows the nets did NOT train on)
"""
import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.join(_ROOT, "tools")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
_os.chdir(_ROOT)

import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from nnue_train import _fen_to_features  # noqa: E402
from yourfish import NNUE_SCALE  # noqa: E402

ENGINE = _os.path.join(_ROOT, "engine", "target", "release", "yourfish.exe")
NOWIN = 0x08000000 if _os.name == "nt" else 0


def stm_sign(fen):
    return 1 if fen.split()[1].lower() == "w" else -1


def load_bank(path):
    fens, sf = [], []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) < 3 or p[0].lower().startswith("fen"):
                continue
            try:
                sf.append(float(p[1]))
            except ValueError:
                continue
            fens.append(p[0])
    return fens, np.array(sf, dtype=np.float64)


def net_evals(npy, fens):
    """Stm-relative cp from the trainer's own forward pass."""
    d = np.load(npy, allow_pickle=True).item()
    W1, b1, W2, b2, Wout, bout = (d[k].astype(np.float32) for k in
                                  ("W1", "b1", "W2", "b2", "Wout", "bout"))
    out = np.zeros(len(fens))
    for i, fen in enumerate(fens):
        wf, bf, side = _fen_to_features(fen)
        if not wf or not bf:
            continue
        aw = b1 + W1[wf].sum(axis=0)
        ab = b1 + W1[bf].sum(axis=0)
        first, second = (aw, ab) if side == 1 else (ab, aw)
        x = np.clip(np.concatenate([first, second]), 0.0, 127.0)
        h1 = np.clip(x @ W2 + b2, 0.0, 127.0)
        out[i] = float((h1 @ Wout + bout)[0]) * NNUE_SCALE
    return out


def hce_evals(fens, tmp="_gate_fens.txt"):
    """Stm-relative cp from the engine's handcrafted eval (evalfens)."""
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(fens) + "\n")
    r = subprocess.run([ENGINE, "evalfens", tmp], capture_output=True,
                       text=True, creationflags=NOWIN)
    white = np.array([float(x) for x in r.stdout.split()], dtype=np.float64)
    if len(white) != len(fens):
        raise SystemExit(f"evalfens returned {len(white)} of {len(fens)} evals")
    _os.remove(tmp)
    return white * np.array([stm_sign(f) for f in fens], dtype=np.float64)


def score(name, pred, sf):
    corr = float(np.corrcoef(pred, sf)[0, 1])
    slope = float((sf @ pred) / (sf @ sf))
    rmse = float(np.sqrt(((pred - sf) ** 2).mean()))
    print(f"  {name:<36} {corr:6.3f}   {slope:6.3f}   {rmse:7.0f}")
    return corr


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    bank, nets = sys.argv[1], sys.argv[2:]
    fens, sf = load_bank(bank)
    print(f"\nheld-out set: {len(fens)} positions ({_os.path.basename(bank)})\n")
    print(f"  {'eval':<36} {'corr':>6}   {'slope':>6}   {'rmse':>7}")
    print(f"  {'-'*36} {'-'*6}   {'-'*6}   {'-'*7}")
    bar = score("handcrafted (THE BAR)", hce_evals(fens), sf)
    results = {n: score(f"nnue: {_os.path.basename(n)}", net_evals(n, fens), sf)
               for n in nets}
    print()
    for n, c in sorted(results.items(), key=lambda kv: -kv[1]):
        v = "BEATS the handcrafted eval" if c > bar else "below the bar — do not A/B"
        print(f"  {_os.path.basename(n):<36} {c:6.3f}  vs  {bar:.3f}   -> {v}")


if __name__ == "__main__":
    main()
