"""PropFormer: patch temporal encoder + cross-asset encoder + triple-barrier heads (DESIGN 5.4)."""
from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig


def _encoder(d: int, heads: int, ff: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d, nhead=heads, dim_feedforward=ff, dropout=dropout,
        activation="gelu", batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)


class PropFormer(nn.Module):
    def __init__(self, n_features: int, n_assets: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg, self.F, self.A = cfg, n_features, n_assets
        P, S, L, d = cfg.patch_len, cfg.patch_stride, cfg.lookback, cfg.d_model
        if L < P:
            raise ValueError("lookback must be >= patch_len")
        self.N = (L - P) // S + 1
        self.start = L - ((self.N - 1) * S + P)  # drop oldest bars so the last patch ends at t
        self.patch_embed = nn.Linear(P * n_features, d)
        self.pos = nn.Parameter(torch.zeros(1, 1, self.N, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.asset_emb = nn.Embedding(n_assets, d) if cfg.use_asset_embedding else None
        self.drop = nn.Dropout(cfg.dropout)
        self.temporal = _encoder(d, cfg.n_heads, cfg.ff_mult * d, cfg.temporal_layers, cfg.dropout)
        self.pool = nn.Linear(2 * d, d)
        self.cross = _encoder(d, cfg.n_heads, cfg.ff_mult * d, cfg.cross_layers, cfg.dropout)
        self.head_norm = nn.LayerNorm(2 * d)

        def mlp() -> nn.Sequential:
            return nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, 3))

        self.long_head, self.short_head = mlp(), mlp()
        self.long_reg, self.short_reg = nn.Linear(2 * d, 1), nn.Linear(2 * d, 1)

    def forward(self, x: torch.Tensor, asset_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        B, A, L, F = x.shape
        P, S = self.cfg.patch_len, self.cfg.patch_stride
        xp = x[:, :, self.start:].unfold(2, P, S)  # (B, A, N, F, P)
        xp = xp.permute(0, 1, 2, 4, 3).reshape(B, A, self.N, P * F)
        h = self.patch_embed(xp) + self.pos
        if self.asset_emb is not None:
            ae = self.asset_emb(torch.arange(A, device=x.device))
            h = h + ae[None, :, None, :]
        h = self.drop(h).reshape(B * A, self.N, -1)
        h = self.temporal(h)
        h = self.pool(torch.cat([h[:, -1], h.mean(1)], dim=-1)).reshape(B, A, -1)
        c = h + ae[None] if self.asset_emb is not None else h
        pad = ~asset_mask
        pad = pad & ~pad.all(dim=1, keepdim=True)  # all-masked rows: attend everywhere (avoids NaN)
        hx = self.cross(c, src_key_padding_mask=pad)
        z = self.head_norm(torch.cat([h, hx], dim=-1))
        return {
            "long_logits": self.long_head(z), "short_logits": self.short_head(z),
            "long_r": self.long_reg(z).squeeze(-1), "short_r": self.short_reg(z).squeeze(-1),
        }


class LinearBaseline(nn.Module):
    """Linear model on last-bar features and window mean (honest baseline)."""

    def __init__(self, n_features: int, n_assets: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.lin = nn.Linear(2 * n_features, 8)

    def forward(self, x: torch.Tensor, asset_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        o = self.lin(torch.cat([x[:, :, -1], x.mean(2)], dim=-1))
        return {"long_logits": o[..., 0:3], "short_logits": o[..., 3:6], "long_r": o[..., 6], "short_r": o[..., 7]}


def build_model(cfg: ModelConfig, n_features: int, n_assets: int) -> nn.Module:
    cls = LinearBaseline if cfg.kind == "linear" else PropFormer
    return cls(n_features, n_assets, cfg)
