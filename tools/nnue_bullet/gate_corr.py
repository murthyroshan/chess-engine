"""The cheap NNUE gate for the MODERN pipeline: how well does a net agree with
Stockfish, vs how well the handcrafted eval agrees, on held-out positions.

This replaces the old tools/nnue_gate.py (which was wired to the dead HalfKP
Python trainer + .npy nets). Same idea, same bar:

    corr(net, stockfish)   vs   corr(handcrafted, stockfish)

The handcrafted eval is the A/B opponent, so its correlation is the bar to beat
(measured 0.902 on the shelved effort). A net below the bar is a worse evaluator
than what it replaces and won't win a match — don't spend games on it.

Everything is compared WHITE-relative (net via `--nnue ... eval -`, handcrafted
via `evalfens` at contempt 0, SF label from the holdout). Values are clamped to
+/-2000 (the training clamp) so mate scores don't dominate the correlation.

Usage:
  python tools/nnue_bullet/gate_corr.py <holdout.txt> <net.nnue> <engine.exe>
    holdout.txt : lines `FEN | white_cp | wdl` the net did NOT train on
"""
import os
import subprocess
import sys
import tempfile

CLAMP = 2000


def clamp(x):
    return max(-CLAMP, min(CLAMP, x))


def pearson(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return float("nan")
    return cov / (vx * vy) ** 0.5


def run_evals(cmd, stdin_text):
    p = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        print("engine failed:", p.stderr[:400])
        sys.exit(1)
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


def main():
    if len(sys.argv) < 4:
        print("usage: python gate_corr.py <holdout.txt> <net.nnue> <engine.exe>")
        sys.exit(2)
    holdout, net, exe = sys.argv[1], sys.argv[2], sys.argv[3]

    fens, sf = [], []
    with open(holdout, encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 2:
                continue
            try:
                cp = int(parts[1])
            except ValueError:
                continue
            fens.append(parts[0])
            sf.append(clamp(cp))
    if not fens:
        print("no positions parsed from holdout")
        sys.exit(1)

    fen_blob = "\n".join(fens) + "\n"
    # net eval (white-relative); contempt ignored on the nnue path
    net_lines = run_evals([exe, "--nnue", net, "eval", "-"], fen_blob)
    # handcrafted eval at contempt 0 via evalfens (ignores any net)
    tmp = os.path.join(tempfile.gettempdir(), "yf_gate_fens.txt")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(fen_blob)
    hand_lines = run_evals([exe, "evalfens", tmp], "")

    if not (len(net_lines) == len(hand_lines) == len(fens)):
        print(f"length mismatch: fens={len(fens)} net={len(net_lines)} hand={len(hand_lines)}")
        sys.exit(1)

    s, n, h = [], [], []
    for sf_cp, nl, hl in zip(sf, net_lines, hand_lines):
        try:
            nv, hv = int(nl), int(hl)
        except ValueError:
            continue  # ERR line
        s.append(sf_cp)
        n.append(clamp(nv))
        h.append(clamp(hv))

    corr_net = pearson(n, s)
    corr_hand = pearson(h, s)

    # Scale diagnostics — corr is scale-INVARIANT, but the search runs on
    # absolute centipawns, so a wrong scale plays badly at high corr.
    def slope(xs, ys):  # regression ys ~ m*xs (through means)
        n_ = len(xs); mx = sum(xs) / n_; my = sum(ys) / n_
        vx = sum((x - mx) ** 2 for x in xs)
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx if vx else float("nan")
    net_slope = slope(s, n)   # net_cp ~ net_slope * sf_cp
    hand_slope = slope(s, h)
    absratio_net = (sum(abs(v) for v in n) / len(n)) / max(1e-9, sum(abs(v) for v in s) / len(s))
    absratio_hand = (sum(abs(v) for v in h) / len(h)) / max(1e-9, sum(abs(v) for v in s) / len(s))

    print(f"positions scored : {len(s)}")
    print(f"corr(net, SF)        = {corr_net:.3f}")
    print(f"corr(handcrafted,SF) = {corr_hand:.3f}   <- the bar")
    print(f"slope net~SF  = {net_slope:.3f}   (1.0 = matched cp scale)   mean|net|/mean|SF| = {absratio_net:.3f}")
    print(f"slope hand~SF = {hand_slope:.3f}                             mean|hand|/mean|SF| = {absratio_hand:.3f}")
    print()
    if corr_net >= corr_hand:
        print(f"=== net CLEARS the bar by {corr_net - corr_hand:+.3f} — worth a game A/B ===")
    else:
        print(f"=== net is BELOW the bar by {corr_net - corr_hand:+.3f} — weaker evaluator, "
              "don't spend games yet ===")


if __name__ == "__main__":
    main()
