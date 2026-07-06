"""Export NNUE weights from the trainer's pickled-dict .npy to the flat
little-endian f32 binary the Rust engine loads (engine/src/nnue.rs).

Format: magic "YFNNUE1\n" | 4x u32 LE dims (40960,256,32,1)
        | W1 | b1 | W2 | b2 | Wout | bout   (float32 LE, numpy C order)

Usage:  python nnue_export.py weights.npy weights.bin
"""
import struct
import sys

import numpy as np

MAGIC = b"YFNNUE1\n"
DIMS = (40960, 256, 32, 1)
SHAPES = {
    "W1": (40960, 256),
    "b1": (256,),
    "W2": (512, 32),
    "b2": (32,),
    "Wout": (32, 1),
    "bout": (1,),
}


def export(npy_path: str, bin_path: str) -> None:
    data = np.load(npy_path, allow_pickle=True).item()
    with open(bin_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4I", *DIMS))
        for key, shape in SHAPES.items():
            arr = np.ascontiguousarray(data[key], dtype="<f4")
            if arr.shape != shape:
                raise SystemExit(f"{key}: shape {arr.shape}, expected {shape}")
            f.write(arr.tobytes())
    import os
    print(f"[export] {npy_path} -> {bin_path} ({os.path.getsize(bin_path):,} bytes)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    export(sys.argv[1], sys.argv[2])
