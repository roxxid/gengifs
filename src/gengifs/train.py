"""Train a tiny rectified-flow generator on packed sprite images."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import SpriteDataset
from .flow import flow_targets, sample_timesteps
from .unet import UNet

DEFAULTS: dict = {
    "seed": 0,
    "data": None,
    "out": "runs/emoji",
    "base_channels": 128,
    "channel_mult": [1, 2, 2],
    "num_res_blocks": 2,
    "attention_resolutions": [16],
    "time_dim": 256,
    "dropout": 0.0,
    "batch_size": 128,
    "steps": 120000,
    "lr": 2e-4,
    "warmup_steps": 500,
    "ema_decay": 0.9995,
    "grad_clip": 1.0,
    "cond_dropout": 0.1,
    "class_dropout": None,
    "text_dropout": None,
    "log_every": 100,
    "save_every": 5000,
    "num_workers": 0,
    "hflip": True,
    "amp": True,
    "logit_normal": True,
    "device": "auto",
    "num_classes": None,
    "text_dim": None,
    "resume": None,
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a gengifs model.")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--data", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--base-channels", dest="base_channels", type=int, default=None)
    p.add_argument("--channel-mult", dest="channel_mult", type=int, nargs="+", default=None)
    p.add_argument("--num-res-blocks", dest="num_res_blocks", type=int, default=None)
    p.add_argument(
        "--attention-resolutions", dest="attention_resolutions", type=int, nargs="+", default=None
    )
    p.add_argument("--time-dim", dest="time_dim", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup-steps", dest="warmup_steps", type=int, default=None)
    p.add_argument("--ema-decay", dest="ema_decay", type=float, default=None)
    p.add_argument("--grad-clip", dest="grad_clip", type=float, default=None)
    p.add_argument("--cond-dropout", dest="cond_dropout", type=float, default=None)
    p.add_argument("--class-dropout", dest="class_dropout", type=float, default=None)
    p.add_argument("--text-dropout", dest="text_dropout", type=float, default=None)
    p.add_argument("--log-every", dest="log_every", type=int, default=None)
    p.add_argument("--save-every", dest="save_every", type=int, default=None)
    p.add_argument("--num-workers", dest="num_workers", type=int, default=None)
    p.add_argument("--hflip", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--logit-normal",
        dest="logit_normal",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--num-classes", dest="num_classes", type=int, default=None)
    p.add_argument("--text-dim", dest="text_dim", type=int, default=None)
    p.add_argument("--resume", type=str, default=None)
    return p


def resolve_config(args: argparse.Namespace) -> dict:
    cfg = dict(DEFAULTS)
    if args.config:
        import yaml

        with open(args.config) as f:
            cfg.update(yaml.safe_load(f) or {})
    for key, value in vars(args).items():
        if key == "config" or value is None:
            continue
        cfg[key] = value
    if not cfg.get("data"):
        raise SystemExit("--data is required (or set 'data' in the config)")
    return cfg


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _lr_factor(step: int, total: int, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _save(path: Path, model, ema, optimizer, cfg: dict, step: int) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "step": step,
            "config": cfg,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        tmp,
    )
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    cfg = resolve_config(_build_parser().parse_args(argv))

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    device = resolve_device(cfg["device"])
    out_dir = Path(cfg["out"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = SpriteDataset(cfg["data"], hflip=cfg["hflip"])
    if dataset.images.shape[1] != dataset.images.shape[2]:
        raise SystemExit("images must be square")
    image_size = int(dataset.images.shape[1])
    num_classes = cfg["num_classes"]
    if num_classes is None:
        num_classes = len(dataset.classes)
    text_dim = cfg["text_dim"]
    if text_dim is None:
        text_dim = int(dataset.text.shape[1]) if dataset.text is not None else 0

    cfg["image_size"] = image_size
    cfg["num_classes"] = int(num_classes)
    cfg["text_dim"] = int(text_dim)
    cfg["classes"] = dataset.classes
    if cfg["text_dim"] > 0 and dataset.text_model:
        cfg["text_model"] = dataset.text_model

    class_dropout = (
        cfg["class_dropout"] if cfg["class_dropout"] is not None else cfg["cond_dropout"]
    )
    text_dropout = (
        cfg["text_dropout"] if cfg["text_dropout"] is not None else cfg["cond_dropout"]
    )
    cfg["class_dropout"] = class_dropout
    cfg["text_dropout"] = text_dropout

    model = UNet(
        image_size=image_size,
        base_channels=cfg["base_channels"],
        channel_mult=tuple(cfg["channel_mult"]),
        num_res_blocks=cfg["num_res_blocks"],
        attention_resolutions=tuple(cfg["attention_resolutions"]),
        num_classes=cfg["num_classes"],
        text_dim=cfg["text_dim"],
        time_dim=cfg["time_dim"],
        dropout=cfg["dropout"],
    ).to(device)
    print(f"device={device} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.99))
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    start_step = 0
    if cfg["resume"]:
        ckpt = torch.load(cfg["resume"], map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        print(f"resumed from {cfg['resume']} at step {start_step}", flush=True)

    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    total_steps = int(cfg["steps"])
    drop_last = len(dataset) >= int(cfg["batch_size"])
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        drop_last=drop_last,
        pin_memory=device.type == "cuda",
    )

    def infinite():
        while True:
            for batch in loader:
                yield batch

    batches = infinite()
    started = time.time()

    for step in range(start_step + 1, total_steps + 1):
        factor = _lr_factor(step, total_steps, int(cfg["warmup_steps"]))
        for group in optimizer.param_groups:
            group["lr"] = cfg["lr"] * factor

        batch = next(batches)
        x0 = batch["image"].to(device)
        y = batch["label"].to(device)
        text = batch.get("text")
        if text is not None:
            text = text.to(device)

        if cfg["num_classes"] > 0 and class_dropout > 0:
            drop = torch.rand(x0.shape[0], device=device) < class_dropout
            y = y.masked_fill(drop, cfg["num_classes"])
        if text is not None and text_dropout > 0:
            drop = torch.rand(x0.shape[0], device=device) < text_dropout
            text = text * (~drop).float()[:, None]

        t = sample_timesteps(x0.shape[0], device, logit_normal=cfg["logit_normal"])
        xt, velocity = flow_targets(x0, t)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            pred = model(xt, t, y=y if cfg["num_classes"] > 0 else None, text=text)
            loss = F.mse_loss(pred.float(), velocity.float())

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()

        decay = cfg["ema_decay"]
        with torch.no_grad():
            for ep, p in zip(ema.parameters(), model.parameters()):
                ep.mul_(decay).add_(p, alpha=1.0 - decay)

        if step % cfg["log_every"] == 0 or step == 1:
            elapsed = time.time() - started
            print(
                f"step {step}/{total_steps} loss={loss.item():.4f} "
                f"lr={cfg['lr'] * factor:.2e} elapsed={elapsed:.1f}s",
                flush=True,
            )
        if step % cfg["save_every"] == 0 or step == total_steps:
            _save(out_dir / "ckpt_latest.pt", model, ema, optimizer, cfg, step)
            _save(out_dir / f"ckpt_{step:07d}.pt", model, ema, optimizer, cfg, step)
            print(f"saved {out_dir / 'ckpt_latest.pt'}", flush=True)

    (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
