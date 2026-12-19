"""Dataset packing and loading for tiny sprite/emoji images."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _iter_images(src: Path) -> list[Path]:
    return sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def _load_rgb(path: Path, size: int, background: tuple[int, int, int]) -> np.ndarray:
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, background + (255,))
        img = Image.alpha_composite(bg, img).convert("RGB")
    else:
        img = img.convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def prepare_images(
    src_dir: str | Path,
    out_path: str | Path,
    size: int = 64,
    background: tuple[int, int, int] = (255, 255, 255),
    label_from: str = "subdirs",
    captions: str | Path | dict[str, str] | None = None,
) -> Path:
    """Pack a folder of images into an ``.npz`` dataset.

    Images are composited onto ``background``, resized to ``size`` and
    stored as ``(N, size, size, 3)`` uint8. With ``label_from="subdirs"`` the
    first path component of each image becomes its class label (sorted
    order). ``captions`` may be a JSON file or dict keyed by relative path,
    filename, or stem.
    """
    src = Path(src_dir).expanduser()
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if label_from not in ("subdirs", "none"):
        raise ValueError("label_from must be 'subdirs' or 'none'")

    files = _iter_images(src)
    if not files:
        raise FileNotFoundError(f"no images found under {src}")

    images = np.stack([_load_rgb(p, size, background) for p in files])

    if label_from == "subdirs":
        raw_labels = [
            p.relative_to(src).parts[0] if len(p.relative_to(src).parts) > 1 else "_root"
            for p in files
        ]
        classes = sorted(set(raw_labels))
        index = {name: i for i, name in enumerate(classes)}
        labels = np.array([index[name] for name in raw_labels], dtype=np.int64)
    else:
        classes = []
        labels = np.zeros(len(files), dtype=np.int64)

    payload: dict[str, np.ndarray] = {"images": images, "labels": labels}
    if classes:
        payload["classes"] = np.array(classes, dtype=str)

    if captions is not None:
        if isinstance(captions, (str, Path)):
            caption_map = json.loads(Path(captions).expanduser().read_text())
        else:
            caption_map = captions
        texts = []
        for p in files:
            rel = str(p.relative_to(src))
            texts.append(
                caption_map.get(rel)
                or caption_map.get(p.name)
                or caption_map.get(p.stem)
                or ""
            )
        payload["captions"] = np.array(texts, dtype=str)

    np.savez_compressed(out, **payload)
    return out


class SpriteDataset(Dataset):
    """In-memory dataset backed by an ``.npz`` written by :func:`prepare_images`."""

    def __init__(self, path: str | Path, hflip: bool = True) -> None:
        with np.load(Path(path).expanduser(), allow_pickle=False) as data:
            if "images" not in data:
                raise ValueError(f"{path} has no 'images' array")
            self.images = data["images"]
            self.labels = (
                data["labels"].astype(np.int64)
                if "labels" in data
                else np.zeros(len(self.images), dtype=np.int64)
            )
            self.text = (
                data["text_emb"].astype(np.float32) if "text_emb" in data else None
            )
            self.classes = (
                [str(c) for c in data["classes"]] if "classes" in data else []
            )
            self.text_model = (
                str(data["text_model"]) if "text_model" in data else None
            )
        self.hflip = hflip

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        img = (
            torch.from_numpy(np.ascontiguousarray(self.images[index]))
            .permute(2, 0, 1)
            .float()
            .div(127.5)
            .sub(1.0)
        )
        if self.hflip and random.random() < 0.5:
            img = torch.flip(img, dims=[2])
        item: dict = {"image": img, "label": int(self.labels[index])}
        if self.text is not None:
            item["text"] = torch.from_numpy(np.ascontiguousarray(self.text[index]))
        return item
