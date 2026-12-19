#!/usr/bin/env python3
"""Fetch OpenMoji into a class-per-folder layout gengifs can pack.

OpenMoji (https://openmoji.org) is CC BY-SA 4.0. This script only downloads
it; check the upstream license before redistributing images or trained
weights derived from them.

Example:
    python scripts/fetch_openmoji.py --out data/openmoji
    gengifs prepare --source data/openmoji/images --out data/openmoji64.npz \
        --size 64 --captions data/openmoji/captions.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

REPO = "https://github.com/hfg-gmuend/openmoji.git"


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch OpenMoji images and captions.")
    parser.add_argument("--out", default="data/openmoji", help="output directory")
    parser.add_argument("--size", type=int, default=64, help="advertised square size")
    parser.add_argument("--no-clone", action="store_true", help="reuse existing repo checkout")
    args = parser.parse_args(argv)

    out = Path(args.out).expanduser().resolve()
    repo = out / "repo"
    out.mkdir(parents=True, exist_ok=True)

    if not args.no_clone:
        if repo.exists():
            shutil.rmtree(repo)
        _run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(repo)])
        _run(["git", "-C", str(repo), "sparse-checkout", "set", "color/72x72", "data"])

    meta_path = repo / "data" / "openmoji.json"
    if not meta_path.exists():
        raise SystemExit(f"missing {meta_path}; rerun without --no-clone")
    meta = json.loads(meta_path.read_text())

    images = out / "images"
    captions: dict[str, str] = {}
    copied = 0
    for entry in meta:
        hexcode = entry["hexcode"]
        src = repo / "color" / "72x72" / f"{hexcode}.png"
        if not src.exists():
            continue
        group = entry.get("group") or "misc"
        rel = Path(group) / f"{hexcode}.png"
        dst = images / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        captions[rel.as_posix()] = entry.get("annotation") or entry.get("openmoji_tags") or ""
        copied += 1

    caption_path = out / "captions.json"
    caption_path.write_text(json.dumps(captions, ensure_ascii=False, indent=1))
    print(f"copied {copied} emoji into {images}")
    print(f"captions: {caption_path}")
    command = (
        "gengifs prepare "
        f"--source {images} --out data/openmoji{args.size}.npz "
        f"--size {args.size} --captions {caption_path}"
    )
    print(f"next: {command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
