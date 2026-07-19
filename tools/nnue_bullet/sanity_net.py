"""Objective sanity check for a packed YFNNUE2 net — catches a wrong l0 transpose
or l1 ordering WITHOUT needing bullet's inference. Any correctly-wired net (even
lightly trained) must satisfy these qualitative properties; a mis-exported one
fails them hard.

Checks (all evals are white-relative, via `yourfish --nnue NET eval FEN`):
  1. startpos with white to move ~= -(startpos with black to move), both small.
  2. White massively up material -> strongly positive.
  3. Black massively up material -> strongly negative.

Usage:  python sanity_net.py <yourfish.exe> <net.nnue>
"""
import subprocess
import sys


def eval_fen(exe, net, fen):
    out = subprocess.run([exe, "--nnue", net, "eval", fen],
                         capture_output=True, text=True, timeout=60)
    # `eval <fen>` prints a breakdown ending with "evaluate:   <n>"
    for line in out.stdout.splitlines():
        if line.strip().startswith("evaluate:"):
            return int(line.split(":")[1].strip())
    # fall back to `eval -` single-line mode
    out = subprocess.run([exe, "--nnue", net, "eval", "-"],
                         input=fen + "\n", capture_output=True, text=True, timeout=60)
    return int(out.stdout.strip().splitlines()[-1])


def main():
    if len(sys.argv) < 3:
        print("usage: python sanity_net.py <yourfish.exe> <net.nnue>")
        sys.exit(2)
    exe, net = sys.argv[1], sys.argv[2]

    start_w = eval_fen(exe, net, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    start_b = eval_fen(exe, net, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    wq = eval_fen(exe, net, "Q6k/8/8/8/8/8/8/7K w - - 0 1")   # white up a queen
    bq = eval_fen(exe, net, "q6K/8/8/8/8/8/8/7k b - - 0 1")   # black up a queen

    print(f"startpos  white-to-move eval = {start_w:+d}")
    print(f"startpos  black-to-move eval = {start_b:+d}")
    print(f"white up a queen         eval = {wq:+d}")
    print(f"black up a queen         eval = {bq:+d}")

    fails = []
    if abs(start_w + start_b) > 60:
        fails.append(f"startpos not ~antisymmetric ({start_w} vs {start_b})")
    if abs(start_w) > 150:
        fails.append(f"startpos eval too large ({start_w}) — expected near 0")
    # Loose bound: we only need the material advantage to register with the
    # right sign. Well-trained nets vary a lot in absolute material scale
    # (net #0 read +1137/-1596, a flatter SF net read +494/-269), so a tight
    # threshold false-alarms on perfectly-wired nets.
    if wq < 150:
        fails.append(f"white-up-a-queen not clearly positive ({wq})")
    if bq > -150:
        fails.append(f"black-up-a-queen not clearly negative ({bq})")

    print()
    if fails:
        print("=== SANITY FAIL ===")
        for f in fails:
            print("  -", f)
        print("Likely a wrong export layout. Re-run pack_net.py with/without "
              "--transpose-l0, or check l1w [stm|nstm] order.")
        sys.exit(1)
    print("=== SANITY PASS — net is wired correctly; proceed to A/B ===")


if __name__ == "__main__":
    main()
