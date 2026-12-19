"""Optional CLIP text encoder for caption embeddings."""

from __future__ import annotations

import torch

#: Default CLIP text encoder. This checkpoint ships safetensors weights, so it
#: loads on older PyTorch builds where ``torch.load`` is restricted.
DEFAULT_CLIP_MODEL = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"


class ClipTextEncoder:
    """Pooled CLIP text embeddings (projection dim, e.g. 512)."""

    def __init__(
        self,
        model_name: str = DEFAULT_CLIP_MODEL,
        device: str = "cpu",
    ) -> None:
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer

        self.model_name = model_name
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.model = CLIPTextModelWithProjection.from_pretrained(model_name)
        self.model.eval().to(device)
        self.device = device
        self.dim = self.model.config.projection_dim

    @torch.no_grad()
    def __call__(self, prompts: list[str], batch_size: int = 64) -> torch.Tensor:
        outputs = []
        for i in range(0, len(prompts), batch_size):
            batch = self.tokenizer(
                prompts[i : i + batch_size],
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            outputs.append(self.model(**batch).text_embeds)
        return torch.cat(outputs, dim=0)
