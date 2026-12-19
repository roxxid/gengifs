"""Sample images from a trained gengifs checkpoint."""

from __future__ import annotations

import argparse
import math

import torch
from PIL import Image

from .flow import euler_ode
from .unet import UNet


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(ckpt_path: str, device: torch.device) -> tuple[UNet, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = UNet(
        image_size=cfg["image_size"],
        base_channels=cfg["base_channels"],
        channel_mult=tuple(cfg["channel_mult"]),
        num_res_blocks=cfg["num_res_blocks"],
        attention_resolutions=tuple(cfg["attention_resolutions"]),
        num_classes=cfg.get("num_classes", 0),
        text_dim=cfg.get("text_dim", 0),
        time_dim=cfg["time_dim"],
        dropout=cfg.get("dropout", 0.0),
    )
    model.load_state_dict(ckpt.get("ema", ckpt["model"]))
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def generate(
    model: UNet,
    cfg: dict,
    num: int = 8,
    class_ids: list[int] | None = None,
    text_embeds: torch.Tensor | None = None,
    steps: int = 50,
    guidance: float = 3.0,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    device = torch.device(device)
    num_classes = cfg.get("num_classes", 0)
    text_dim = cfg.get("text_dim", 0)
    generator = torch.Generator(device=device).manual_seed(seed)

    y = (
        torch.tensor(class_ids, dtype=torch.long, device=device)
        if class_ids is not None
        else None
    )
    text = text_embeds.to(device) if text_embeds is not None else None
    null_y = (
        torch.full((num,), num_classes, dtype=torch.long, device=device)
        if num_classes > 0
        else None
    )
    null_text = torch.zeros((num, text_dim), device=device) if text_dim > 0 else None

    def model_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cond = model(x, t, y=y, text=text)
        if guidance != 1.0 and (null_y is not None or null_text is not None):
            uncond = model(x, t, y=null_y, text=null_text)
            cond = uncond + guidance * (cond - uncond)
        return cond

    shape = (num, 3, cfg["image_size"], cfg["image_size"])
    return euler_ode(model_fn, shape, steps=steps, device=device, generator=generator)


def to_pil(tensor: torch.Tensor) -> Image.Image:
    img = tensor.detach().cpu().clamp(-1, 1).mul(0.5).add(0.5).mul(255).round().to(torch.uint8)
    return Image.fromarray(img.permute(1, 2, 0).numpy(), mode="RGB")


def make_grid(tensors: torch.Tensor, cols: int | None = None) -> Image.Image:
    imgs = [to_pil(t) for t in tensors]
    if not imgs:
        raise ValueError("no images to save")
    cols = cols or math.ceil(math.sqrt(len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    w, h = imgs[0].size
    grid = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, im in enumerate(imgs):
        grid.paste(im, ((i % cols) * w, (i // cols) * h))
    return grid


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sample a gengifs checkpoint.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="sample.png")
    p.add_argument("--num", type=int, default=8)
    p.add_argument("--class-id", dest="class_ids", type=int, action="append", default=None)
    p.add_argument("--prompt", action="append", default=None)
    p.add_argument(
        "--text-model",
        default=None,
        help="CLIP model id; defaults to the encoder recorded in the checkpoint",
    )
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--device", default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    device = _resolve_device(args.device)
    model, cfg = load_model(args.ckpt, device)

    class_ids = None
    if args.class_ids is not None:
        if cfg.get("num_classes", 0) == 0:
            raise SystemExit("checkpoint was not trained with class conditioning")
        class_ids = args.class_ids
        if len(class_ids) == 1:
            class_ids = class_ids * args.num
        if len(class_ids) != args.num:
            raise SystemExit("number of --class-id values must be 1 or --num")

    text_embeds = None
    if args.prompt is not None:
        if cfg.get("text_dim", 0) == 0:
            raise SystemExit("checkpoint was not trained with text conditioning")
        from .encoders import DEFAULT_CLIP_MODEL, ClipTextEncoder

        encoder = ClipTextEncoder(
            args.text_model or cfg.get("text_model") or DEFAULT_CLIP_MODEL,
            device=str(device),
        )
        prompts = args.prompt
        if len(prompts) == 1:
            prompts = prompts * args.num
        if len(prompts) != args.num:
            raise SystemExit("number of --prompt values must be 1 or --num")
        text_embeds = encoder(prompts)
    elif cfg.get("text_dim", 0) > 0:
        print("warning: text-conditioned checkpoint sampled without --prompt (null condition)")

    images = generate(
        model,
        cfg,
        num=args.num,
        class_ids=class_ids,
        text_embeds=text_embeds,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        device=device,
    )
    make_grid(images, cols=args.cols).save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
