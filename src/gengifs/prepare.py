"""Pack a folder of sprites/emoji into a training-ready .npz file."""

from __future__ import annotations

import argparse

from .data import prepare_images


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pack sprite images into an .npz dataset.")
    p.add_argument("--source", required=True, help="folder containing images")
    p.add_argument("--out", required=True, help="output .npz path")
    p.add_argument("--size", type=int, default=64, help="square output size")
    p.add_argument("--label-from", choices=("subdirs", "none"), default="subdirs")
    p.add_argument("--captions", default=None, help="optional JSON caption map")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out = prepare_images(
        args.source,
        args.out,
        size=args.size,
        label_from=args.label_from,
        captions=args.captions,
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
