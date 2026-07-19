# Training YourFish's NNUE on a free Colab / Kaggle GPU

This box has no NVIDIA GPU, so training happens in the cloud. The plan is two
nets:

* **Net #0 — pipeline validation.** Train on our existing self-play data. Goal:
  prove the whole loop (train → export → load → play) works end-to-end for the
  first time. It will probably be *weaker* than the handcrafted eval — that's
  fine, it's the proof-of-life.
* **Net #1 — competitive.** Train on Stockfish-labeled data (much stronger
  signal). This is the one that should beat the 0.902 handcrafted bar.

Everything the engine needs to load a net is already proven bit-exact
(`crosscheck.py`). What Colab produces is just the weights.

---

## 0. One-time: get a GPU runtime

* **Colab:** Runtime → Change runtime type → **T4 GPU**.
* **Kaggle:** Notebook → Settings → Accelerator → **GPU T4 x2**.

Confirm: `!nvidia-smi` shows a GPU.

## 1. Install Rust + clone bullet (pinned)

```bash
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
import os; os.environ["PATH"] += ":" + os.path.expanduser("~/.cargo/bin")

# PIN a bullet revision. Record whatever you use back into Cargo.toml `rev`.
!git clone https://github.com/jw1912/bullet
%cd bullet
!git log -1 --format="pinned bullet %H"
```

> **API drift guard:** open `bullet/examples/simple.rs` and diff it against our
> `train.rs`. The only intended differences are the four `YF:` edits (hidden
> size 256, `save_format`, `wdl`, data path). If a method name in `train.rs`
> doesn't match the example, copy the example and re-apply those four edits.

## 2. Upload our files

Upload `train.rs`, `Cargo.toml`, `pack_net.py`, `yfnnue.py`, `sanity_net.py`
(and, for net #0, the converted data — see step 3).

## 3. Data

### Net #0 — our self-play data (run the converter locally first)

On the local box:
```bash
python tools/nnue_bullet/csv_to_bullet_text.py \
    training_data_e7.csv training_data_e2.csv training_data_rs.csv \
    training_data_quiet.csv training_data.csv \
    --out yf_selfplay.txt
```
Upload `yf_selfplay.txt` to Colab, then convert text → binary bulletformat with
bullet's own converter (this guarantees the exact 32-byte layout):
```bash
# bulletformat ships a text->bin convert utility; exact invocation is printed by:
!cargo run --release --bin convert -- --help   # inside the bullet/bulletformat tree
# Typical: convert  --input yf_selfplay.txt  --output data/yf.bin  --format text
```

### Net #1 — Stockfish-labeled data (stronger)

Two options, pick one:
* **Label with Stockfish** (we have SF vendored) — `sf_label.py`. It Stockfish-
  self-plays and stamps each quiet sample with the game's TRUE result (the WDL
  the old pipeline never had), emitting bullet text directly. Run it locally
  (bot stopped — one SF instance is memory-safe), then the same text→bin convert.
  On Windows the SF path MUST be absolute:
  ```bash
  python tools/nnue_bullet/sf_label.py \
      --sf "$(pwd -W)/tools/stockfish/stockfish/stockfish-windows-x86-64-avx2.exe" \
      --out data/yf_sf.txt --max-rows 2000000 --max-seconds 36000 \
      --sf-depth 10 --workers 2
  ```
  ~depth-10 SF on this 2-core i3 is the throughput ceiling; run it overnight.
* **Use an open bullet-format dataset** (Stockfish binpacks / Leela data). Point
  `DirectSequentialDataLoader` at it — no local data-gen. Fastest to a strong
  net; costs nothing on this box.

## 4. Train

```bash
%cd /content   # dir holding train.rs + Cargo.toml + data/yf.bin
!cargo run --release
```
Watch the loss fall. 40 superbatches on ~1M positions is minutes on a T4; scale
`end_superbatch` up with more data.

## 5. Export → YFNNUE2

`save_format` in `train.rs` writes a flat quantised i16 blob. Repack it:
```bash
!python pack_net.py --raw checkpoints/yf768x256-final/quantised.bin \
                    --hidden 256 --out yf768x256.nnue
```
(If the sanity check in step 6 fails, re-run with `--transpose-l0`.)

Download `yf768x256.nnue`.

## 6. Verify the export (back on the local box)

```bash
# build a release engine into an isolated target (never touches the live binary)
cd engine && CARGO_TARGET_DIR=target_nnue cargo build --release && cd ..
python tools/nnue_bullet/sanity_net.py \
    engine/target_nnue/release/yourfish.exe  yf768x256.nnue
```
PASS means the net is wired correctly (startpos ~0 and antisymmetric, material
advantages have the right sign). Only then move to the A/B.

## 7. A/B vs the handcrafted eval

Use the existing harness: net build (`--nnue yf768x256.nnue`) vs the handcrafted
build (no `--nnue`). Gate on the corr-vs-Stockfish metric first (30s, cheap),
then a full game A/B if corr clears the 0.902 handcrafted bar.
