#!/usr/bin/env python3
"""Sample a checkpoint over a prompt list and build a labelled contact sheet.

Also reports nearest-neighbour MSE against the packed training images, which
makes memorization obvious without a FID pipeline.

Example:
    python scripts/eval_prompts.py --ckpt runs/emoji64-text/ckpt_latest.pt \
        --data data/openmoji64.npz --out docs/samples/m1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from gengifs.encoders import DEFAULT_CLIP_MODEL, ClipTextEncoder
from gengifs.sample import generate, load_model, to_pil

DEFAULT_PROMPTS = [
    "a smiling face",
    "a crying cat",
    "a brown dog",
    "a red heart",
    "a purple dragon",
    "a green alien",
    "a rocket ship",
    "a slice of pizza",
    "a yellow star",
    "a happy ghost",
]


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on prompts.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default="samples")
    parser.add_argument("--prompts", nargs="+", default=None)
    parser.add_argument("--class-ids", nargs="+", type=int, default=None)
    parser.add_argument("--num", type=int, default=4, help="images per prompt")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--upscale", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--text-model", default=None)
    parser.add_argument("--data", default=None, help="training .npz for nearest-neighbour check")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    model, cfg = load_model(args.ckpt, device)
    prompts = args.prompts or DEFAULT_PROMPTS
    if args.class_ids is not None and len(args.class_ids) != len(prompts):
        parser.error("--class-ids must have one value per prompt")

    encoder = ClipTextEncoder(
        args.text_model or cfg.get("text_model") or DEFAULT_CLIP_MODEL,
        device=str(device),
    )
    embeddings = encoder(prompts)

    rows: list[list[Image.Image]] = []
    all_tensors = []
    for pi, prompt in enumerate(prompts):
        text = embeddings[pi : pi + 1].repeat(args.num, 1)
        images = generate(
            model,
            cfg,
            num=args.num,
            class_ids=[args.class_ids[pi]] * args.num if args.class_ids else None,
            text_embeds=text,
            steps=args.steps,
            guidance=args.guidance,
            seed=args.seed + pi,
            device=device,
        )
        all_tensors.append(images)
        rows.append([to_pil(images[j]) for j in range(args.num)])
        print(f"[{pi}] {prompt}", flush=True)

    cell = cfg["image_size"] * args.upscale
    label_w = 240
    font = _font(max(12, cell // 5))
    sheet = Image.new("RGB", (label_w + args.num * cell, len(prompts) * cell), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (prompt, tiles) in enumerate(zip(prompts, rows)):
        y = row * cell
        draw.text((8, y + cell // 2 - 8), prompt, fill="black", font=font)
        for col, img in enumerate(tiles):
            if args.upscale != 1:
                img = img.resize((cell, cell), Image.Resampling.NEAREST)
            sheet.paste(img, (label_w + col * cell, y))
    sheet_path = out / "contact_sheet.png"
    sheet.save(sheet_path)
    print(f"wrote {sheet_path}")

    metrics: dict = {"prompts": prompts, "num": args.num}
    if args.data:
        import numpy as np

        with np.load(args.data, allow_pickle=False) as data:
            train = torch.from_numpy(data["images"].astype("float32") / 255.0)
        train = train.to(device).permute(0, 3, 1, 2).reshape(len(train), -1)
        gen = torch.cat(all_tensors, dim=0).clamp(-1, 1).mul(0.5).add(0.5)
        gen = gen.reshape(gen.shape[0], -1)
        gen_sq = (gen**2).sum(1, keepdim=True)
        train_sq = (train**2).sum(1, keepdim=True).T
        dist = (gen_sq + train_sq - 2 * gen @ train.T).clamp_min(0) / gen.shape[1]
        nearest = dist.min(dim=1).values
        per_prompt = nearest.reshape(len(prompts), args.num).mean(dim=1)
        metrics.update(
            nearest_mse_mean=float(nearest.mean()),
            nearest_mse_median=float(nearest.median()),
            nearest_mse_min=float(nearest.min()),
            nearest_mse_max=float(nearest.max()),
            nearest_mse_per_prompt=[float(x) for x in per_prompt],
        )
        print(
            f"nearest train-image MSE: mean={metrics['nearest_mse_mean']:.4f} "
            f"median={metrics['nearest_mse_median']:.4f} "
            f"min={metrics['nearest_mse_min']:.4f} max={metrics['nearest_mse_max']:.4f}"
        )
        for prompt, value in zip(prompts, per_prompt):
            print(f"  {prompt}: {float(value):.4f}")

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
