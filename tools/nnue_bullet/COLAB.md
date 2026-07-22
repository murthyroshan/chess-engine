# Training YourFish's NNUE on Kaggle (proven runbook)

This box has no NVIDIA GPU, so training happens in the cloud. **Kaggle, not Colab** —
Kaggle mounts huge public datasets read-only next to the GPU (no download), and its
"Save & Run All" produces a *headless* run that survives you closing the laptop.
Colab has neither, and every Colab/interactive attempt here died on disconnect.

Result of this runbook: `yfT80` (Chess768 768->256, trained on the linrock T80
binpack) beat the previous champion by **+203 Elo [+160,+253]** over 300 games and
was deployed 2026-07-21.

---

## RULE 0 — never run interactively

An interactive Kaggle session is tied to your browser. Laptop sleep, a page
refresh, or ~40-60 min of disconnect and Kaggle **reclaims the session**;
`/kaggle/working` is wiped and the run is gone. This killed four attempts,
including one that reached superbatch 291/300.

**Always finish with `Save Version -> "Save & Run All (Commit)"`.** That launches a
separate headless run on Kaggle's servers that finishes regardless of your laptop.

---

## 1. Create the notebook (with the dataset pre-attached)

Open the dataset page and click **"New Notebook"** — the dataset comes attached,
which avoids hunting for "Add Input":

* T80 oct2022 (~68 GB binpack, CC0):
  <https://www.kaggle.com/datasets/linrock/nn-335a9b2d8a80-t80-oct2022-bestmove>
* Other/newer months: <https://www.kaggle.com/linrock/datasets>

Datasets are **mounted**, never downloaded to your machine.

## 2. Set three things BEFORE committing

In the right panel (`Session options`; on a narrow screen zoom out with
`Ctrl -` or the panel is hidden):

* **Accelerator -> GPU T4 x2**
* **Internet -> On**  (needed for rustup + `git clone bullet`)
* **Input -> the T80 dataset** listed under DATASETS

> The notebook's *draft* metadata often shows `accelerator: none`,
> `isInternetEnabled: false`, `dataSources: []` even when the panel is set —
> that's a stale-autosave artifact. The **commit reads the live panel state**, so
> what matters is that these are set in the panel when you hit Save & Run All.
> Verify afterwards on the *version*, not the draft (step 5).

## 3. Three cells

**Cell 1 — Rust + bullet + CUDA env**

```python
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
import os, glob
os.environ["PATH"] += ":" + os.path.expanduser("~/.cargo/bin")
# /usr/local/cuda can be a dangling symlink when the accelerator is off; pick a
# dir that really contains nvcc.
cuda = next((c for c in (["/usr/local/cuda", "/usr/local/cuda-12.8", "/usr/local/cuda-12"]
                          + sorted(glob.glob("/usr/local/cuda-*")))
             if os.path.exists(os.path.join(c, "bin", "nvcc"))), "/usr/local/cuda")
os.environ["CUDA_PATH"] = cuda
# libcuda.so lives with the DRIVER, not the toolkit, and the toolkit's stubs/ dir
# is empty here -> without this the link fails with `unable to find library -lcuda`.
os.environ["RUSTFLAGS"] = "-L/usr/local/nvidia/lib64"
os.environ["LD_LIBRARY_PATH"] = "/usr/local/nvidia/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")
%cd /kaggle/working
!test -d bullet || git clone https://github.com/jw1912/bullet
print("ENV OK | CUDA_PATH:", os.environ["CUDA_PATH"])
```

**Cell 2 — write `Cargo.toml` + `train.rs`** (see `train.rs` in this directory for
the canonical body; the knobs are `HIDDEN`, `net_id`, `end_superbatch`). Key points
baked in:

* `bullet_lib` pinned to `rev = "cebc78a093d92cbc87e56cfef049184c225270b0"` with
  `features = ["cuda"]` — **without the `cuda` feature bullet builds a MockGPU that
  panics at the first gradient step.**
* `.loss_fn(|output, target| output.sigmoid().squared_error(target))` — newer bullet
  *requires* an explicit loss; omitting it panics with "Loss function not specified!".
* `quantise::<i16>(QA)` takes an **i16** multiplier (older code passed `QA as i32`
  and no longer compiles).
* Data comes straight off the mounted binpack — no conversion, no disk:
  `SfBinpackLoader::new(path, 1024, 4, |_| true)`.

**Cell 3 — build + train**

```python
%cd /kaggle/working
!cargo run --release
```

## 4. Commit

**Save Version -> "Save & Run All (Commit)" -> Save.** Do *not* bother running the
cells interactively first; the commit runs them fresh anyway.

## 5. Verify before walking away

Open the **new version** (Version History) and confirm:

* status shows **Running...** (a broken run dies in seconds — e.g. "Cancelled after
  0 seconds")
* Logs reach `Training on Tesla T4` and a `superbatch 1 | ... loss` line
* the version's metadata shows `accelerator: gpu`, `isInternetEnabled: true`,
  `dataSources: [...]`

Then close the laptop. Nothing local can stop it.

**Measured timings** (300 superbatches, batch 16384, 6104 batches/superbatch):

| net | wall clock |
| --- | --- |
| `768 -> 256` | **5 h 44 m** (20644 s) |
| `768 -> 512` | ~8-11 h (loader-bound, so less than 2x) |

Limits: **~12 h per session**, **30 GPU-h/week**, 20 GB output.

## 6. Collect the net

Version -> **Output** -> `checkpoints/<net_id>-final/quantised.bin` -> download.
(`save_rate: 10` also leaves checkpoints every 10 superbatches — a run that dies at
sb 291 still has a usable sb 290 net, *if* the session wasn't reclaimed.)

## 7. Back on the box

```bash
python tools/nnue_bullet/pack_net.py --raw <downloaded>.bin --hidden 256 --out NEW.nnue
# sanity_net needs ABSOLUTE paths on Windows (relative + forward slashes -> WinError 2)
python tools/nnue_bullet/sanity_net.py "<abs>\engine\target\release\yourfish.exe" "<abs>\NEW.nnue"
python net_ab_pipeline.py NEW.nnue      # gate 100g -> full 300g -> deploy iff elo_lo>0
```

`pack_net.py` warns "expected 394754 bytes, got 394816" — **harmless**: this bullet
version writes 62 trailing bytes that `pack_net` ignores by position. The deployed
champion has the identical size.

---

## Variations

**More / newer data.** Attach a different `test80-...binpack` and *remove the old
input* (Cell 2 does `glob(...)[0]`), or select explicitly. Never try to merge
binpacks on Kaggle — each is 40-68 GB and the working disk can't hold the result.
Note we are not data-starved: 300 superbatches already re-passes the existing
billion-plus positions many times, so a wider net usually beats more data.

**Bigger net (HL-512).** Set `const HIDDEN: usize = 512;` and a new `net_id`, and
pack with `--hidden 512`. **The engine must match**: `engine/src/nnue.rs` has
`pub const HIDDEN: usize = 256;` and `load_nnue` hard-rejects a mismatched net
("architecture mismatch (768x512, expected 768x256)"). Build the 512 engine into a
separate `CARGO_TARGET_DIR` so the live binary keeps running, and A/B the whole
system (512 engine + 512 net) against the live one — a wider net costs eval speed,
and this engine is depth-limited, so the honest test is end-to-end.

**Longer runs.** `lr::StepLR { gamma: 0.3, step: 120 }` decays to ~8e-6 by
superbatch 600; if you raise `end_superbatch`, raise `step` with it or the extra
hours learn nothing.
