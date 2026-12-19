"""Small pixel-space U-Net with class and pooled-text conditioning.

The architecture follows the ADM-style U-Net used by pixel-art diffusion
projects, written from scratch here so the whole network stays readable and
small enough to train on a single last-generation GPU.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embeddings for continuous timesteps."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, emb.new_zeros(emb.shape[0], 1)], dim=-1)
    return emb


class ResBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.cond = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, out_ch * 2))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond(cond).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.silu(h)
        if self.dropout > 0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h) + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        self.heads = heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        n = c // self.heads
        q = q.reshape(b, self.heads, n, h * w).transpose(-1, -2)
        k = k.reshape(b, self.heads, n, h * w).transpose(-1, -2)
        v = v.reshape(b, self.heads, n, h * w).transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class _Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class UNet(nn.Module):
    """Pixel-space U-Net predicting the rectified-flow velocity field.

    Conditioning is the sum of a timestep embedding, an optional class
    embedding and an optional pooled text embedding, injected into every
    residual block through scale-shift GroupNorm. Class index
    ``num_classes`` is reserved as the null class for classifier-free
    guidance; a zero text embedding is the null text condition.
    """

    def __init__(
        self,
        image_size: int = 64,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_mult: tuple[int, ...] = (1, 2, 2),
        num_res_blocks: int = 2,
        attention_resolutions: tuple[int, ...] = (16,),
        num_classes: int = 0,
        text_dim: int = 0,
        time_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        n_levels = len(channel_mult)
        if n_levels == 0:
            raise ValueError("channel_mult must not be empty")
        if image_size % (2 ** (n_levels - 1)):
            raise ValueError("image_size must be divisible by 2 ** (len(channel_mult) - 1)")
        if base_channels % 8:
            raise ValueError("base_channels must be a multiple of 8")

        self.image_size = image_size
        self.num_classes = num_classes
        self.time_dim = time_dim
        self.text_dim = text_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.class_embed = (
            nn.Embedding(num_classes + 1, time_dim) if num_classes > 0 else None
        )
        self.text_proj = (
            nn.Linear(text_dim, time_dim, bias=False) if text_dim > 0 else None
        )

        self.stem = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        level_channels: list[int] = []
        level_resolutions: list[int] = []
        self.down_blocks = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downsample = nn.ModuleList()

        channels = base_channels
        resolution = image_size
        for i, mult in enumerate(channel_mult):
            out_ch = base_channels * mult
            level_channels.append(out_ch)
            level_resolutions.append(resolution)

            blocks = []
            in_ch = channels
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(in_ch, out_ch, time_dim, dropout=dropout))
                in_ch = out_ch
            self.down_blocks.append(nn.ModuleList(blocks))
            self.down_attn.append(
                SelfAttention(out_ch) if resolution in attention_resolutions else nn.Identity()
            )
            channels = out_ch
            if i < n_levels - 1:
                self.downsample.append(_Downsample(out_ch))
                resolution //= 2

        self.upsample = nn.ModuleList(
            [_Upsample(level_channels[i + 1]) for i in range(n_levels - 1)]
        )
        up_blocks: list[nn.ModuleList | None] = [None] * n_levels
        up_attn: list[nn.Module | None] = [None] * n_levels
        for i in reversed(range(n_levels)):
            out_ch = level_channels[i]
            if i == n_levels - 1:
                n_blocks = num_res_blocks
                in_channels_per_block = [out_ch] * n_blocks
            else:
                n_blocks = num_res_blocks
                in_channels_per_block = [
                    (level_channels[i + 1] + out_ch) if j == 0 else (2 * out_ch)
                    for j in range(n_blocks)
                ]
            blocks = [
                ResBlock(in_ch, out_ch, time_dim, dropout=dropout)
                for in_ch in in_channels_per_block
            ]
            up_blocks[i] = nn.ModuleList(blocks)
            up_attn[i] = (
                SelfAttention(out_ch)
                if level_resolutions[i] in attention_resolutions
                else nn.Identity()
            )
        self.up_blocks = nn.ModuleList(up_blocks)
        self.up_attn = nn.ModuleList(up_attn)

        self.out = nn.Sequential(
            nn.GroupNorm(8, level_channels[0]),
            nn.SiLU(),
            nn.Conv2d(level_channels[0], out_channels, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
        text: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = x.shape[0]
        t = t.reshape(-1)
        if t.shape[0] == 1 and batch > 1:
            t = t.expand(batch)
        emb = self.time_mlp(timestep_embedding(t * 1000.0, self.time_dim))

        cond = emb
        if self.class_embed is not None:
            if y is None:
                y = torch.full((batch,), self.num_classes, dtype=torch.long, device=x.device)
            cond = cond + self.class_embed(y)
        if self.text_proj is not None:
            if text is None:
                text = x.new_zeros((batch, self.text_dim))
            cond = cond + self.text_proj(text)

        n_levels = len(self.down_blocks)
        skips: list[torch.Tensor] = []
        h = self.stem(x)
        for i in range(n_levels):
            for block in self.down_blocks[i]:
                h = block(h, cond)
                if i < n_levels - 1:
                    skips.append(h)
            h = self.down_attn[i](h)
            if i < n_levels - 1:
                h = self.downsample[i](h)

        for i in reversed(range(n_levels)):
            if i == n_levels - 1:
                for block in self.up_blocks[i]:
                    h = block(h, cond)
            else:
                h = self.upsample[i](h)
                for block in self.up_blocks[i]:
                    h = block(torch.cat([h, skips.pop()], dim=1), cond)
            h = self.up_attn[i](h)

        return self.out(h)
