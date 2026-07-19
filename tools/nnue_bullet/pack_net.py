"""Repack bullet's flat quantised net into YourFish's YFNNUE2 format.

bullet's SavedFormat (see train.rs) writes a flat little-endian i16 blob in the
order: l0w [768*H] | l0b [H] | l1w [2*H] | l1b [1]. We only need to prepend the
28-byte YFNNUE2 header and widen l1b to i32 (yfnnue.write_net does both).

If the post-export verification (COLAB.md) shows mismatched evals, bullet may
write l0w hidden-major instead of feature-major; pass --transpose-l0 to fix it.

Usage:
  python pack_net.py --raw checkpoints/yf768x256-final/quantised.bin \\
                     --hidden 256 --out yf768x256.nnue [--transpose-l0]
"""
import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yfnnue

INPUT = yfnnue.INPUT_SIZE  # 768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="bullet flat quantised i16 blob")
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qa", type=int, default=255)
    ap.add_argument("--qb", type=int, default=64)
    ap.add_argument("--scale", type=int, default=400)
    ap.add_argument("--transpose-l0", action="store_true",
                    help="treat l0w as [hidden][input] and transpose to [input][hidden]")
    args = ap.parse_args()

    h = args.hidden
    with open(args.raw, "rb") as f:
        blob = f.read()

    n_expected = (INPUT * h + h + 2 * h + 1)
    n_have = len(blob) // 2
    if n_have != n_expected:
        print(f"WARNING: expected {n_expected} i16 values ({n_expected*2} bytes), "
              f"got {n_have} ({len(blob)} bytes). Layout/hidden may be wrong.")
    vals = list(struct.unpack_from(f"<{n_have}h", blob, 0))

    off = 0
    l0w = vals[off:off + INPUT * h]; off += INPUT * h
    l0b = vals[off:off + h]; off += h
    l1w = vals[off:off + 2 * h]; off += 2 * h
    l1b = vals[off] if off < len(vals) else 0

    if args.transpose_l0:
        # reinterpret as [hidden][input] row-major, transpose to [input][hidden]
        t = [0] * (INPUT * h)
        for hi in range(h):
            for fi in range(INPUT):
                t[fi * h + hi] = l0w[hi * INPUT + fi]
        l0w = t

    yfnnue.write_net(args.out, l0w, l0b, l1w, l1b,
                     hidden=h, qa=args.qa, qb=args.qb, scale=args.scale)
    print(f"[pack] wrote {args.out}  (hidden={h}, qa={args.qa}, qb={args.qb}, scale={args.scale})")
    print("Next: verify with a few FENs — see COLAB.md 'Verify the export'.")


if __name__ == "__main__":
    main()
