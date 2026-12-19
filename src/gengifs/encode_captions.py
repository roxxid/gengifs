"""Attach CLIP caption embeddings to a packed dataset (``text_emb`` key)."""

from __future__ import annotations

import argparse

import numpy as np
import torch


def _resolve_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Encode dataset captions with CLIP.")
    p.add_argument("--data", required=True, help="dataset .npz with a 'captions' array")
    p.add_argument("--out", default=None, help="output .npz (default: overwrite input)")
    p.add_argument("--model", default=None, help="CLIP model id (default: laion ViT-B/32)")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    from .encoders import DEFAULT_CLIP_MODEL, ClipTextEncoder

    with np.load(args.data, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if "captions" not in payload:
        raise SystemExit("dataset has no 'captions' array")

    model_name = args.model or DEFAULT_CLIP_MODEL
    encoder = ClipTextEncoder(model_name, device=_resolve_device(args.device))
    emb = encoder([str(c) for c in payload["captions"]]).cpu().numpy().astype(np.float32)
    payload["text_emb"] = emb
    payload["text_model"] = np.array(model_name, dtype=str)

    out = args.out or args.data
    np.savez_compressed(out, **payload)
    print(f"wrote {out} text_emb={emb.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
