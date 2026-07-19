"""YFNNUE2 net format + reference forward pass — the single source of truth the
Colab exporter and the Rust engine must both agree with.

Format (all little-endian):
    magic  b"YFNNUE2\\n"            (8 bytes)
    u32 x5 input, hidden, qa, qb, scale
    l0w    i16[input*hidden]        feature-major: row `f` is l0w[f*hidden .. ]
    l0b    i16[hidden]
    l1w    i16[2*hidden]            [stm block | nstm block]
    l1b    i32

Architecture: (input=768 -> hidden) x2 -> 1, SCReLU, side-to-move perspective.
The forward pass mirrors engine/src/nnue.rs EXACTLY, including Rust's
truncate-toward-zero integer division (Python's // floors — see `tdiv`).
"""
import struct

MAGIC = b"YFNNUE2\n"
INPUT_SIZE = 768
PIECE_TO_PT = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}


def tdiv(a, b):
    """Integer division truncating toward zero, like Rust's `/` on i64."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def write_net(path, l0w, l0b, l1w, l1b, hidden, qa=255, qb=64, scale=400):
    assert len(l0w) == INPUT_SIZE * hidden
    assert len(l0b) == hidden
    assert len(l1w) == 2 * hidden
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<5I", INPUT_SIZE, hidden, qa, qb, scale))
        f.write(struct.pack(f"<{len(l0w)}h", *[int(x) for x in l0w]))
        f.write(struct.pack(f"<{len(l0b)}h", *[int(x) for x in l0b]))
        f.write(struct.pack(f"<{len(l1w)}h", *[int(x) for x in l1w]))
        f.write(struct.pack("<i", int(l1b)))


def read_net(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == MAGIC, "bad magic"
    input_size, hidden, qa, qb, scale = struct.unpack_from("<5I", data, 8)
    off = 28
    n0 = input_size * hidden
    l0w = list(struct.unpack_from(f"<{n0}h", data, off)); off += n0 * 2
    l0b = list(struct.unpack_from(f"<{hidden}h", data, off)); off += hidden * 2
    l1w = list(struct.unpack_from(f"<{2*hidden}h", data, off)); off += 2 * hidden * 2
    (l1b,) = struct.unpack_from("<i", data, off); off += 4
    assert off == len(data), f"{len(data)-off} trailing bytes"
    return dict(input_size=input_size, hidden=hidden, qa=qa, qb=qb, scale=scale,
                l0w=l0w, l0b=l0b, l1w=l1w, l1b=l1b)


def _piece_squares(board_fen):
    """Yield (is_white, piece_type 0..5, sq64) for each piece. sq64: a1=0..h8=63."""
    row = 0
    for rank_str in board_fen.split("/"):
        rank = 8 - row  # FEN starts at rank 8
        file = 0
        for ch in rank_str:
            if ch.isdigit():
                file += int(ch)
            else:
                sq64 = (rank - 1) * 8 + file
                yield ch.isupper(), PIECE_TO_PT[ch.lower()], sq64
                file += 1
        row += 1


def feature_index(persp_white, is_white, pt, sq64):
    if not persp_white:
        sq64 ^= 56
    friendly = (is_white == persp_white)
    channel = pt if friendly else 6 + pt
    return channel * 64 + sq64


def active_features(fen, persp_white):
    board_fen = fen.split()[0]
    return [feature_index(persp_white, w, pt, sq) for (w, pt, sq) in _piece_squares(board_fen)]


def _screlu(v, qa):
    c = max(0, min(v, qa))
    return c * c


def forward(net, fen):
    """White-relative centipawn score, bit-identical to nnue.rs::nnue_evaluate."""
    h, qa, qb, scale = net["hidden"], net["qa"], net["qb"], net["scale"]
    l0w, l0b, l1w, l1b = net["l0w"], net["l0b"], net["l1w"], net["l1b"]
    white_to_move = fen.split()[1] == "w"

    def build(persp_white):
        acc = list(l0b)
        for f in active_features(fen, persp_white):
            base = f * h
            for i in range(h):
                acc[i] += l0w[base + i]
        return acc

    white_acc = build(True)
    black_acc = build(False)
    stm, nstm = (white_acc, black_acc) if white_to_move else (black_acc, white_acc)

    out = 0
    for i in range(h):
        out += _screlu(stm[i], qa) * l1w[i]
        out += _screlu(nstm[i], qa) * l1w[h + i]
    out = tdiv(out, qa)
    out += l1b
    cp = tdiv(out * scale, qa * qb)
    return cp if white_to_move else -cp


def make_random_net(hidden, seed=0xC0FFEE):
    """Deterministic pseudo-random valid net that exercises negative scores."""
    s = seed & 0xFFFFFFFFFFFFFFFF

    def nxt():
        nonlocal s
        s = (s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return s >> 33

    l0w = [((nxt() % 13) - 6) for _ in range(INPUT_SIZE * hidden)]   # -6..6
    l0b = [((nxt() % 41) - 20) for _ in range(hidden)]               # -20..20
    l1w = [((nxt() % 201) - 100) for _ in range(2 * hidden)]         # -100..100
    l1b = (nxt() % 4001) - 2000
    return dict(input_size=INPUT_SIZE, hidden=hidden, qa=255, qb=64, scale=400,
                l0w=l0w, l0b=l0b, l1w=l1w, l1b=l1b)
