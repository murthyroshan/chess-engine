# YourFish modern NNUE (bullet) toolkit

Replaces the obsolete 2020-era HalfKP net (`40960->256->32->1`, capped at 0.596
corr-vs-Stockfish on limited data) with the architecture every strong
open-source engine uses today: a **`(768 -> 256) x2 -> 1` side-to-move
perspective net, SCReLU**, trained with [bullet](https://github.com/jw1912/bullet).

## Why this exists

The old net never failed for a code reason — it failed because the HalfKP
architecture is enormously data-hungry and this project has no GPU/data to feed
it. The modern perspective net learns far more from far less data, and bullet is
the trainer Reckless / Viridithas / Carp / Stormphrax all use. We match bullet's
Chess768 feature encoding and quantisation exactly, so a net trained there loads
here bit-for-bit (proven by `crosscheck.py`).

## Pieces

| file | runs where | what it does |
|------|-----------|--------------|
| `yfnnue.py` | anywhere | YFNNUE2 read/write + **reference forward pass** (the contract) |
| `crosscheck.py` | local | proves Rust engine == Python forward, bit-for-bit |
| `csv_to_bullet_text.py` | local | our `fen,score,result` CSV → bullet `FEN \| score \| wdl` text |
| `train.rs` + `Cargo.toml` | **Colab GPU** | the bullet training program |
| `pack_net.py` | Colab/local | bullet's flat quantised blob → loadable `.nnue` |
| `sanity_net.py` | local | objective PASS/FAIL that a packed net is wired right |
| `COLAB.md` | — | the step-by-step runbook |

## The format (YFNNUE2)

Little-endian: `magic "YFNNUE2\n"` · `u32 x5 {input=768, hidden, qa=255, qb=64,
scale=400}` · `l0w i16[768*hidden]` (feature-major) · `l0b i16[hidden]` ·
`l1w i16[2*hidden]` (`[stm | nstm]`) · `l1b i32`. The engine loader
(`engine/src/nnue.rs::NnueWeights::load`) reads exactly this and validates the
header against its compiled `HIDDEN`.

## Status

- [x] Engine rewritten to Chess768 SCReLU; all tests green; incremental
      accumulator bit-exact vs rebuild.
- [x] Python↔Rust forward proven bit-exact (`crosscheck.py`, 15/15).
- [x] CSV→bullet-text converter working on real data.
- [x] CSV→bullet-text converter (`csv_to_bullet_text.py`) working on real data.
- [x] Stockfish labeler with TRUE-outcome WDL (`sf_label.py`) smoke-tested.
- [ ] First Colab training run (net #0 validation, then net #1 on SF data).
- [ ] A/B vs handcrafted eval.

## Run order

See **COLAB.md**. Short version: convert data → train on Colab → `pack_net.py`
→ `sanity_net.py` → A/B.
