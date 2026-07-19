"""Convert YourFish datagen CSV (`fen,score,result`) into bullet's text training
format: one line per position `FEN | white_score_cp | wdl`.

  - datagen `score` is SIDE-TO-MOVE-relative cp (clamped +/-2000). bullet wants
    WHITE-relative cp, so we flip by the FEN's side to move.
  - datagen `result` is WHITE-relative game outcome as a float (+1 win / 0 draw
    / -1 loss; tree-kid rows carry a continuous pseudo-result). bullet wants a
    white-POV WDL in {1.0, 0.5, 0.0}; we bucket by sign.

bullet's `bulletformat` convert utility then turns this text into the 32-byte
binary that DirectSequentialDataLoader reads (see COLAB.md).

Usage:
  python csv_to_bullet_text.py IN.csv [IN2.csv ...] --out data.txt
"""
import argparse
import sys


def wdl_bucket(result: float) -> str:
    if result > 0.5:
        return "1.0"
    if result < -0.5:
        return "0.0"
    return "0.5"


def convert(in_paths, out_path):
    n_in = n_out = n_bad = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for path in in_paths:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("fen,"):
                        continue
                    n_in += 1
                    # FEN contains no commas; split on the last two commas only.
                    try:
                        fen, score_s, result_s = line.rsplit(",", 2)
                        score = int(float(score_s))
                        result = float(result_s)
                    except ValueError:
                        n_bad += 1
                        continue
                    parts = fen.split()
                    if len(parts) < 2:
                        n_bad += 1
                        continue
                    white_to_move = parts[1] == "w"
                    white_score = score if white_to_move else -score
                    out.write(f"{fen} | {white_score} | {wdl_bucket(result)}\n")
                    n_out += 1
    print(f"[csv->text] read {n_in} rows, wrote {n_out}, skipped {n_bad} -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    convert(args.inputs, args.out)


if __name__ == "__main__":
    main()
