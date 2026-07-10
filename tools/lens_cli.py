"""YourFish Lens CLI — point the engine at any board on your screen.

Two commands, mirroring the two-call library workflow:

  # 1) Once per theme, while the board shows the STARTING position:
  python lens_cli.py calibrate --pick
  # 2) Any position later (bbox is remembered from calibration):
  python lens_cli.py scan --side b --castling KQkq

Region sources (first one given wins):
  --pick             drag a rectangle over the board (tkinter overlay)
  --bbox L,T,W,H     explicit screen coordinates
  --image FILE       read a saved screenshot instead of the live screen
  (scan with none of these reuses the bbox remembered by calibrate)

A profile (--profile NAME, default "default") stores the calibrated
templates in lens_profile_<NAME>.npz and the remembered capture region in
lens_profile_<NAME>.json, so scans need no arguments day-to-day.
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
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lens

INF = 1_000_000  # yourfish mate-score bound (yourfish.py:782)


def pick_region():
    """Fullscreen translucent overlay; drag a rectangle, Esc cancels."""
    import tkinter as tk
    root = tk.Tk()
    root.attributes("-fullscreen", True)
    root.attributes("-alpha", 0.30)
    root.attributes("-topmost", True)
    canvas = tk.Canvas(root, cursor="cross", bg="grey11", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    canvas.create_text(root.winfo_screenwidth() // 2, 40, fill="white",
                       font=("Segoe UI", 16),
                       text="Drag a rectangle around the board  (Esc cancels)")
    sel = {"x0": 0, "y0": 0, "rect": None, "bbox": None}

    def press(e):
        sel["x0"], sel["y0"] = e.x, e.y
        sel["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y,
                                              outline="red", width=3)

    def drag(e):
        if sel["rect"] is not None:
            canvas.coords(sel["rect"], sel["x0"], sel["y0"], e.x, e.y)

    def release(e):
        left, top = min(sel["x0"], e.x), min(sel["y0"], e.y)
        w, h = abs(e.x - sel["x0"]), abs(e.y - sel["y0"])
        sel["bbox"] = (left, top, w, h)
        root.destroy()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    root.bind("<Escape>", lambda e: root.destroy())
    root.mainloop()
    if not sel["bbox"] or sel["bbox"][2] < 20 or sel["bbox"][3] < 20:
        raise SystemExit("[lens] no region selected")
    return sel["bbox"]


def _profile_paths(name):
    return f"lens_profile_{name}.npz", f"lens_profile_{name}.json"


def _parse_bbox(text):
    try:
        parts = [int(v) for v in text.split(",")]
        if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
            raise ValueError
        return tuple(parts)
    except ValueError:
        raise SystemExit(f"[lens] bad --bbox {text!r}; expected L,T,W,H")


def _resolve_capture(args, remembered_bbox=None):
    """-> (cells, bbox_used_or_None). Honors --image / --bbox / --pick /
    the profile's remembered bbox, in that order of explicitness."""
    if args.image:
        from PIL import Image
        img = Image.open(args.image)
        return lens.locate_board(img, assume_board=args.assume_board), None
    if args.bbox:
        bbox = _parse_bbox(args.bbox)
    elif args.pick:
        bbox = pick_region()
    elif remembered_bbox:
        bbox = tuple(remembered_bbox)
    else:
        raise SystemExit("[lens] no capture region: use --pick, --bbox or "
                         "--image (scan can reuse the bbox saved by calibrate)")
    img = lens.capture_region(bbox)
    return lens.locate_board(img, assume_board=args.assume_board), bbox


def cmd_calibrate(args):
    npz, meta = _profile_paths(args.profile)
    cells, bbox = _resolve_capture(args)
    clf = lens.TemplateClassifier().fit_startpos(cells)
    clf.save(npz)
    if bbox:
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"bbox": list(bbox)}, f)
    print(f"[lens] calibrated -> {npz}"
          + (f" (bbox {bbox} remembered in {meta})" if bbox else ""))
    print("[lens] now scan positions with: "
          f"python lens_cli.py scan --profile {args.profile} [--side b] [--flipped]")


def _fmt_score(score_white):
    if abs(score_white) > INF - 10_000:  # mate scores encode distance in plies
        moves = (INF - abs(score_white) + 1) // 2
        return f"#{moves}" if score_white > 0 else f"#-{moves}"
    return f"{score_white / 100.0:+.2f}"


def cmd_scan(args):
    npz, meta = _profile_paths(args.profile)
    if not os.path.exists(npz):
        raise SystemExit(f"[lens] no calibration for profile {args.profile!r} "
                         f"({npz} missing) — run calibrate first")
    remembered = None
    if os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            remembered = json.load(f).get("bbox")
    clf = lens.TemplateClassifier.load(npz)
    cells, _ = _resolve_capture(args, remembered_bbox=remembered)
    cfg = lens.LensConfig(side_to_move=args.side, flipped=args.flipped,
                          castling=args.castling, en_passant=args.ep)
    fen = lens.grid_to_fen(lens.classify_cells(cells, clf), cfg)
    print(f"FEN: {fen}")
    if args.fen_only:
        return
    results = lens.analyze_fen(fen, max_depth=args.depth, time_limit=args.time)
    print(f"[lens] top lines ({args.time:.1f}s, white-relative scores):")
    for i, r in enumerate(results, 1):
        pv = " ".join(str(m) for m in r["pv"])
        print(f"  {i}. {str(r['move']):6s} {_fmt_score(r['score']):>7s}  pv {pv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_capture_args(p):
        p.add_argument("--pick", action="store_true",
                       help="drag a rectangle over the board")
        p.add_argument("--bbox", help="capture region as L,T,W,H (screen px)")
        p.add_argument("--image", help="read a saved screenshot file instead")
        p.add_argument("--assume-board", action="store_true",
                       help="capture IS the board crop; skip detection")
        p.add_argument("--profile", default="default",
                       help="calibration profile name (default: default)")

    pc = sub.add_parser("calibrate",
                        help="learn the theme from a STARTING position")
    add_capture_args(pc)
    pc.set_defaults(fn=cmd_calibrate)

    ps = sub.add_parser("scan", help="read the current position and analyse it")
    add_capture_args(ps)
    ps.add_argument("--side", choices=("w", "b"), default="w",
                    help="side to move (a screenshot can't know; default w)")
    ps.add_argument("--flipped", action="store_true",
                    help="board is shown from Black's side")
    ps.add_argument("--castling", default="-",
                    help="castling rights, e.g. KQkq (default: none)")
    ps.add_argument("--ep", default="-", help="en-passant square (default: none)")
    ps.add_argument("--depth", type=int, default=12, help="analysis max depth")
    ps.add_argument("--time", type=float, default=2.0, help="analysis seconds")
    ps.add_argument("--fen-only", action="store_true",
                    help="print the FEN and skip engine analysis")
    ps.set_defaults(fn=cmd_scan)

    # Used by the web server: tkinter needs its own process (it can't run in
    # a Flask worker thread), so the server shells out to this and reads JSON.
    pp = sub.add_parser("pick", help="drag a rectangle; prints its bbox as JSON")
    pp.set_defaults(fn=lambda a: print(json.dumps({"bbox": list(pick_region())})))

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
