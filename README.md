# gengifs

**Tiny text-conditioned generators for pixel-art emoji, sprites, and looping GIFs.**

[![CI](https://github.com/roxxid/gengifs/actions/workflows/ci.yml/badge.svg)](https://github.com/roxxid/gengifs/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)](#status)

A 16M-parameter model that turns a short prompt into a 64×64 emoji or game
sprite — and, on the roadmap, a 4-frame loop that plays as an animated emoji.
Small enough to train on one GPU in a couple of days and to run on the fly.

> **Status: alpha (M1).** A 64px baseline is trained on OpenMoji (120k steps
> on a V100); the pipeline, trainer, sampler and tests work. Text-only
> generation is not usable yet: training dropped class and text together, so
> text-only was out of distribution, and the run memorized training images.
> See [docs/M1.md](docs/M1.md) for the evaluation and next steps, and
> [docs/ROADMAP.md](docs/ROADMAP.md).

## Why

Generating a 64×64 emoji does not need a billion-parameter diffusion model.
At tiny resolutions you can diffuse directly in pixel space — no VAE, no big
text encoder required — which cuts the generator to the 1–100M parameter
range. What exists today, and where this project sits:

| Model | Params | Output | Text-cond? |
|---|---|---|---|
| [pixel-forge](https://github.com/cochranblock/pixel-forge) "Cinder" | 1.09M | 32×32 sprites | no (class/tag) |
| [sprite-gpt](https://huggingface.co/gmmeyer/sprite-gpt) | 29.1M uncond / 61.9M text | 32–64px emoji + sprites | yes (text variant) |
| **gengifs** (this repo) | ~16M generator | 32–64px emoji + sprites | yes |
| [Animator2D](https://huggingface.co/Loacky/Animator2D-v1.0.0) | ~475 MB weights | sprite sheets | yes (alpha quality) |
| [DreamLite2](https://arxiv.org/abs/2612.12225) | 0.39B | 1024px, on-device | yes |

Full survey, links and the loop-generation gap: [docs/RESEARCH.md](docs/RESEARCH.md).

## How it works

- **Pixel-space rectified flow.** The model predicts the velocity
  `v = noise - x0` on `x_t = (1 - t) x0 + t noise`, and sampling integrates the
  ODE from `t=1` to `t=0`. Pixel-space avoids a VAE entirely at 32–64px.
- **Compact ADM-style U-Net** (`src/gengifs/unet.py`) with scale-shift GroupNorm
  conditioning, self-attention at low resolution, and classifier-free guidance.
- **Text conditioning** through pooled CLIP ViT-B/32 (LAION-2B weights,
  safetensors) embeddings added to the timestep/class embedding
  (`--text-model` overrides the encoder). Cross-attention is a planned upgrade.
- **EMA weights**, fp16 autocast, warmup + cosine LR, checkpoint resume.

## Install

```bash
git clone https://github.com/roxxid/gengifs.git
cd gengifs
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

For text encoding (`encode-captions` / `--prompt`), also install `.[text]`.

Run the suite:

```bash
pytest -q
```

## Quickstart

**1. Get data.** OpenMoji is the easiest public source (CC BY-SA 4.0):

```bash
python scripts/fetch_openmoji.py --out data/openmoji
gengifs prepare \
  --source data/openmoji/images \
  --out data/openmoji64.npz --size 64 \
  --captions data/openmoji/captions.json
pip install -e ".[text]"
gengifs encode-captions --data data/openmoji64.npz --out data/openmoji64-text.npz
```

`prepare` also accepts any folder of images, optionally organised into
class subfolders. See `gengifs prepare --help`.

**2. Train.**

```bash
gengifs train --config configs/emoji64.yaml --data data/openmoji64-text.npz
```

Checkpoints go to `runs/emoji64/` (`ckpt_latest.pt` is the EMA model).
The same command works on a laptop CPU for a smoke test with `--steps 2
--base-channels 32 --batch-size 8 --device cpu`.

**3. Sample.**

```bash
gengifs sample --ckpt runs/emoji64/ckpt_latest.pt \
  --prompt "a purple dragon" --num 8 --steps 50 --out sample.png
```

Class-conditional checkpoints use `--class-id N` instead of `--prompt`.

## Repository layout

```
src/gengifs/
  unet.py          compact pixel-space U-Net
  flow.py          rectified-flow targets + Euler ODE sampler
  data.py          .npz packing and in-memory dataset
  encoders.py      optional CLIP text encoder
  train.py         training loop (EMA, CFG, resume, checkpoints)
  sample.py        sampler + grid rendering
  prepare.py       dataset packing CLI
  encode_captions.py  CLIP embedding pass
  cli.py           `gengifs` entry point
configs/           reference training configs
scripts/           dataset fetchers and prompt evaluator
tests/             unit + end-to-end smoke tests
docs/              research notes and roadmap
```

## Data and licensing

- **Code:** [Apache-2.0](LICENSE).
- **Datasets are not included.** `scripts/fetch_openmoji.py` downloads OpenMoji
  (CC BY-SA 4.0); Twemoji is CC-BY 4.0; Kenney packs are CC0; Dungeon Crawl
  Stone Soup tiles are public domain.
- **Model weights inherit the terms of their training data.** OpenMoji's
  share-alike and Twemoji's attribution requirements are worth checking before
  shipping a commercial model trained on them.

## Contributing

Issues and PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Good first
targets are the loop dataset, cross-attention text conditioning, and
step distillation for fast sampling.

## Citation

```bibtex
@misc{gengifs2026,
  title  = {gengifs: tiny text-conditioned emoji and sprite generators},
  author = {gengifs contributors},
  year   = {2026},
  url    = {https://github.com/roxxid/gengifs}
}
```
