# Research notes

Survey of the smallest image generators as of December 2026, focused on
on-the-fly generation of tiny images (32–128px) and animated 2D sprites.

## Why small models are possible

At 32–64px there is no need for a latent VAE. Pixel-space diffusion (or
rectified flow) over the RGB image produces models in the 1–100M parameter
range. Text conditioning then becomes the largest component: a CLIP ViT-B/32
text encoder is roughly the same size as the generator itself.

## Sprite / emoji specialists

| Model | Params | Output | Notes |
|---|---|---|---|
| [pixel-forge](https://github.com/cochranblock/pixel-forge) | 1.09M / 5.83M / 16.9M | 32×32 pixel-art sprites | Class/tag conditioning, pure Rust, CPU/Metal/CUDA/Vulkan/WebGPU. Wasm crate for Cinder. Proof-of-artifacts notes immature quality. |
| [sprite-gpt](https://huggingface.co/gmmeyer/sprite-gpt) | 29.1M / 55.8M / 61.9M | 32×32 and 64×64 emoji + sprites | ADM U-Net, rectified flow, CLIP ViT-B/32 cross-attention for text. Trained on one RTX 5090. Code: [sprite-diffusion](https://github.com/gmmeyer/sprite-diffusion). |
| [Animator2D](https://huggingface.co/Loacky/Animator2D-v1.0.0) | ~475MB weights | text → animated sprite sheet | BERT + convolutional generator. Very early-stage; "mini" repos have no weights. |
| [Codex-Pets sprite-sheet LoRA](https://huggingface.co/irotem98/Codex-Pets-Sprite-Sheet-Generator) | LoRA on a larger edit model | sprite sheets | Built on an image-edit model; not tiny. |

## Small general-purpose text-to-image

| Model | Params | Notes |
|---|---|---|
| [Supra2-IMG](https://huggingface.co/SupraLabs/Supra2-IMG) | 104.1M DiT | 256px, Flan-T5-base encoder, SD-VAE. FID 27.9. |
| [MiniT2I](https://huggingface.co/BiliSakura/MiniT2I-diffusers) | 258M (4-step) | Minimalist pixel-space baseline. |
| [DreamLite](https://arxiv.org/abs/2603.28713) | 0.39B | On-device unified T2I + editing, 4 steps, <1s at 1024px on Xiaomi 14. |
| [DreamLite2](https://arxiv.org/abs/2612.12225) | 0.39B | Hybrid DiT, 4 steps, <3s at 1024px on iPhone 17 Pro. |
| [JuZhou 1.0](https://export.arxiv.org/abs/2606.28421) | 0.387B | Edge-native, 4-step ~1.6s denoising on Snapdragon 8 Elite Gen 5. |
| [Sana 0.6B](https://hanlab.mit.edu/projects/sana) | 0.6B | Linear DiT + 32× autoencoder, <1s 1024px on a 16GB laptop GPU. |
| [Nitro-P](https://rocm.blogs.amd.com/artificial-intelligence/nitro-p/README.html) | 679M main net | VAE-free pixel-space, 1-step distilled, Qwen3-1.7B text encoder. |
| [Tiny-SD](https://huggingface.co/segmind/tiny-sd) | SD1.5 distilled | 512px, BK-SDM-style pruning. |

## The animation gap

There is no small, good text-to-animated-sprite model.

- `sprite-gpt` lists 4-frame walk-cycle sprite sheets as an unstarted stretch
  goal.
- `Animator2D` is the only open text-to-sheet attempt, with early quality.
- Video models (Wan, LTX, AnimateDiff) are ≥1.3B and aimed at full video.

Cheapest ways to get loops today:

1. **Generate a sprite sheet in one pass** — e.g. a 2×2 grid of 64px frames in
   a 128×128 image, conditioned on action/direction. Frame consistency comes
   from training data and layout conditioning, not model size.
2. **Animate one static sprite procedurally** — bob, squash/stretch, blink,
   particles. No extra model, deterministic, and matches emoji-style motion.
3. **Frame-by-frame with shared conditioning/seed** — cheap but flicker-prone
   without a consistency loss.

## Data sources

| Dataset | Size | License |
|---|---|---|
| OpenMoji | ~4.5k, 72×72 | CC BY-SA 4.0 |
| Twemoji | ~4k, 72×72 | CC BY 4.0 |
| Kenney packs | thousands | CC0 |
| Dungeon Crawl Stone Soup tiles | ~6k | Public domain |
| DawnLike | ~5k | CC-BY 4.0 |
| `Loacky/sprite-animation` | ~140 sheets | GPL-3.0 |
| `pawkanarek/spraix_1024` | 560 sheets | GPL-3.0 |

The two animated datasets are small and GPL-3.0, which makes them poor for a
permissively-licensed product model. A better route is procedural animation of
permissively-licensed static sprites.

## Hardware and compute

Reference training runs:

- 61.9M text-conditional 64px model, 120k steps at batch 128 → one RTX 5090.
- 16.9M class-conditional model, 200 epochs → one RTX 3070, ~42 hours.
- 29.1M unconditional 32px model, 60k steps at batch 256 → one RTX 5090.

These are single-GPU jobs, not cluster work.
