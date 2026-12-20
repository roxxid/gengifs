# Roadmap

## M0 — Scaffold (done)

- [x] Package, CLI, dataset packer, model, flow trainer, sampler
- [x] Class and pooled-CLIP text conditioning
- [x] Unit + end-to-end smoke tests and CI
- [x] OpenMoji fetcher
- [x] Smoke-train on GPU and confirm loss decreases (V100, 20 steps, loss 1.95 → 1.28)

## M1 — Static emoji baseline (trained; quality issues)

- [x] Train 64px text-conditioned emoji model on OpenMoji
  (120k steps, batch 64, V100, 9h21m)
- [x] Publish sample grids and an evaluation script
  (see [M1.md](M1.md), `scripts/eval_prompts.py`)
- [ ] Publish weights
- [ ] Add CLIP-score / human-rating evaluation
- [ ] Cross-attention text conditioning (replace pooled embeddings)

## M1.5 — Fix conditioning and text adherence

- [x] Independent class/text dropout in the trainer
  (`--class-dropout`, `--text-dropout`)
- [ ] Retrain with text-only / independent dropout so prompts alone work
- [ ] Reduce memorization: add Twemoji + Kenney, fewer epochs, more augmentation
- [ ] Re-evaluate: the text-only contact sheet should be coherent

## M2 — Loops

- [ ] Build procedural 4-frame datasets from static sprites
  (bob, squash/stretch, wobble, spin, blink, walk)
- [ ] Train a 2×2 sprite-sheet model at 128×128 conditioned on action
- [ ] Measure frame-to-frame consistency and loop quality
- [ ] GIF export

## M3 — On the fly

- [ ] Step distillation (1–4 steps)
- [ ] Export to ONNX / WebGPU
- [ ] Measure latency on server (V100) and in-browser
- [ ] Quantized text encoder or distilled prompt embeddings

## M4 — Quality and release

- [ ] Larger curated dataset with clean licensing
- [ ] Palette quantisation for crisp pixel art
- [ ] Model card, eval report, v1.0 release

## Open questions

- Should animation be a 2×2 sheet, a 1×4 row, or a frame-channel tensor?
- Is pooled text enough at 64px, or does compositionality need cross-attention?
- What is the smallest text encoder that keeps prompt fidelity?
