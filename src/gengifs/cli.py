"""Command line entry point for gengifs."""

from __future__ import annotations

from . import encode_captions, prepare, sample, train

_HELP = """gengifs - tiny text-conditioned emoji and sprite generator

usage: gengifs <command> [options]

commands:
  prepare           pack images into a training .npz dataset
  encode-captions   attach CLIP embeddings to dataset captions
  train             train a rectified-flow model
  sample            generate images from a checkpoint

Run `gengifs <command> --help` for command options.
"""

_COMMANDS = {
    "prepare": prepare.main,
    "encode-captions": encode_captions.main,
    "train": train.main,
    "sample": sample.main,
}


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_HELP)
        return 0
    command, rest = argv[0], argv[1:]
    handler = _COMMANDS.get(command)
    if handler is None:
        print(f"unknown command: {command}\n\n{_HELP}")
        return 1
    return handler(rest)
