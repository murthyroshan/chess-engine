"""Prove the Rust NNUE loader + Chess768 forward is BIT-EXACT against the Python
reference (yfnnue.py) before we train anything. Generates a random valid net,
evals a batch of FENs both ways, asserts every score matches.

Usage:  python tools/nnue_bullet/crosscheck.py <path-to-yourfish.exe>
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yfnnue

HIDDEN = 256

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
    "8/8/8/4k3/8/8/4P3/4K2R w K - 0 1",
    "8/5k2/8/8/8/8/2K5/8 w - - 0 1",
    "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b - - 4 6",
    "2kr3r/ppp2ppp/2n1b3/2b1p3/4P3/2NP1N2/PPP2PPP/R1B2RK1 w - - 0 1",
    "1n2k3/P7/8/8/8/8/7p/4K1N1 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    "rnbq1rk1/pp2ppbp/3p1np1/2p5/2PP4/2N2NP1/PP2PPBP/R1BQ1RK1 w - - 0 7",
]


def main():
    if len(sys.argv) < 2:
        print("usage: python crosscheck.py <yourfish.exe>")
        sys.exit(2)
    exe = sys.argv[1]
    if not os.path.exists(exe):
        print(f"engine not found: {exe}")
        sys.exit(2)

    net = yfnnue.make_random_net(HIDDEN, seed=0xABCDEF12345)
    tmp = os.path.join(tempfile.gettempdir(), "yf_crosscheck_net.bin")
    yfnnue.write_net(tmp, net["l0w"], net["l0b"], net["l1w"], net["l1b"],
                     hidden=HIDDEN, qa=net["qa"], qb=net["qb"], scale=net["scale"])

    # round-trip the file through the reader (format self-consistency)
    rt = yfnnue.read_net(tmp)
    assert rt["l0w"] == net["l0w"] and rt["l1b"] == net["l1b"], "net file round-trip mismatch"

    py_scores = [yfnnue.forward(net, fen) for fen in FENS]

    proc = subprocess.run(
        [exe, "--nnue", tmp, "eval", "-"],
        input="\n".join(FENS) + "\n",
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        print("engine failed:", proc.stderr)
        sys.exit(1)
    rust_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(rust_lines) != len(FENS):
        print(f"expected {len(FENS)} scores, got {len(rust_lines)}:\n{proc.stdout}")
        sys.exit(1)

    fails = 0
    for fen, py, rs in zip(FENS, py_scores, rust_lines):
        try:
            rs_i = int(rs)
        except ValueError:
            print(f"FAIL parse: {fen} -> {rs!r}")
            fails += 1
            continue
        ok = (py == rs_i)
        mark = "ok " if ok else "MISMATCH"
        print(f"  {mark}  py={py:7d}  rust={rs_i:7d}  {fen}")
        if not ok:
            fails += 1

    print()
    if fails:
        print(f"=== {fails}/{len(FENS)} MISMATCH — Rust and Python forward DISAGREE ===")
        sys.exit(1)
    print(f"=== ALL {len(FENS)} MATCH — loader + Chess768 forward is bit-exact ===")


if __name__ == "__main__":
    main()
