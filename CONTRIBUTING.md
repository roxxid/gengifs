# Contributing to gengifs

Thanks for helping make tiny generative models better.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check src tests
```

The test suite runs on CPU in well under a minute — it trains a tiny model for
two steps and samples from it.

## What we value

- **Small, readable code.** The point of this project is that the whole model
  and training loop fit in your head.
- **Reproducible experiments.** Record config, seed, data version, and results.
- **Clean data lineage.** Every dataset addition must document its source and
  license.

## Pull requests

1. Fork and branch from `main`.
2. Keep the change focused; include tests for new behaviour.
3. Run `pytest -q` and `ruff check src tests`.
4. Describe what you changed and why, plus any metrics or sample images.

Good first issues:

- loop/sprite-sheet dataset generator
- cross-attention text conditioning
- step distillation (1–4 step sampling)
- eval script (CLIP score, frame consistency)

## Data and model licensing

Do not commit raw datasets or large checkpoints. When adding a data fetcher,
record the upstream license in the script docstring and in
`docs/RESEARCH.md`. OpenMoji is CC BY-SA 4.0, Twemoji is CC-BY 4.0, Kenney is
CC0, and the small animated sprite datasets on Hugging Face are GPL-3.0.

By contributing, you agree that your code is licensed under Apache-2.0.
