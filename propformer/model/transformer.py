"""PropFormer: patch temporal encoder + cross-asset encoder + triple-barrier heads (DESIGN 5.4)."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..config import ModelConfig
from .forecast import LOGSIG_HI, LOGSIG_LO


def _encoder(d: int, heads: int, ff: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d, nhead=heads, dim_feedforward=ff, dropout=dropout,
        activation="gelu", batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)


class MapReader(nn.Module):
    """Reads the market map: bin tokens -> encoder over price bins -> cross-attention from h_t."""

    def __init__(self, channels: int, bins: int, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.embed = nn.Linear(channels, d)
        self.pos = nn.Parameter(torch.zeros(1, bins, d))  # encodes distance from the current price
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.enc = _encoder(d, cfg.n_heads, cfg.ff_mult * d, cfg.map_layers, cfg.dropout)
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.keep_attn = False
        self.last_attn: torch.Tensor | None = None
        self.last_tokens: torch.Tensor | None = None  # encoded bin tokens (B, A, bins, d) of the last call

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """h (B, A, d) temporal summary, m (B, A, bins, C) -> fused h (B, A, d)."""
        B, A, nb, C = m.shape
        tok = self.embed(torch.nan_to_num(m.float()).reshape(B * A, nb, C)) + self.pos
        tok = self.enc(tok)
        self.last_tokens = tok.reshape(B, A, nb, -1)
        q = h.reshape(B * A, 1, -1)
        hm, w = self.attn(q, tok, tok, need_weights=self.keep_attn, average_attn_weights=True)
        if self.keep_attn and w is not None:
            self.last_attn = w.reshape(B, A, nb).detach()
        hm = hm.reshape(B, A, -1)
        return h + self.fuse(torch.cat([h, hm], dim=-1))


class MapForecastHead(nn.Module):
    """Per price bin: P(price touches the bin) and time-at-price logits, plus below/above overflow slots."""

    def __init__(self, d: int, bins: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.bins = bins
        self.u = nn.Linear(2 * d, d)
        self.pos = nn.Parameter(torch.zeros(1, 1, bins, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg.dropout)
        self.out = nn.Linear(d, 2)
        self.over = nn.Linear(2 * d, 2)

    def forward(self, z: torch.Tensor, tok: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """z (B, A, 2d), tok (B, A, bins, d) or None -> touch (B, A, bins), occ (B, A, bins + 2)."""
        u = self.u(z).unsqueeze(2) + self.pos
        if tok is not None:
            u = u + tok
        o = self.out(self.drop(torch.nn.functional.gelu(self.norm(u))))  # (B, A, bins, 2)
        ov = self.over(z)  # (B, A, 2): below, above
        occ = torch.cat([ov[..., 0:1], o[..., 1], ov[..., 1:2]], dim=-1)
        return o[..., 0], occ


class ReachHead(nn.Module):
    """Parametric forecast: log-normal reach of the next-H-bars high / low (ATR) -> (mu, log sigma) per side."""

    def __init__(self, d: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, 4))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """z (B, A, 2d) -> reach_mu (B, A, 2), reach_logsig (B, A, 2) for [up, dn]."""
        o = self.net(z)
        return o[..., 0:2], o[..., 2:4].clamp(LOGSIG_LO, LOGSIG_HI)


class PropFormer(nn.Module):
    def __init__(self, n_features: int, n_assets: int, cfg: ModelConfig, map_channels: int = 0,
                 map_bins: int = 0, forecast: bool = False, forecast_bins: int = 0,
                 forecast_kind: str = "bins") -> None:
        super().__init__()
        self.map_channels, self.map_bins = int(map_channels), int(map_bins)
        self.forecast_kind = forecast_kind
        self.keep_attn = False
        self.last_map_attn: Optional[torch.Tensor] = None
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
        self.map_reader = MapReader(self.map_channels, self.map_bins, cfg) if self.map_channels > 0 else None
        self.cross = _encoder(d, cfg.n_heads, cfg.ff_mult * d, cfg.cross_layers, cfg.dropout)
        self.head_norm = nn.LayerNorm(2 * d)

        def mlp() -> nn.Sequential:
            return nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, 3))

        fb = int(map_bins or forecast_bins)
        self.forecast_head: Optional[nn.Module] = None
        if forecast and forecast_kind == "reach":
            self.forecast_head = ReachHead(d, cfg)
        elif forecast and fb > 0:
            self.forecast_head = MapForecastHead(d, fb, cfg)
        self.long_head, self.short_head = mlp(), mlp()
        self.long_reg, self.short_reg = nn.Linear(2 * d, 1), nn.Linear(2 * d, 1)

    def forward(self, x: torch.Tensor, asset_mask: torch.Tensor,
                map: Optional[torch.Tensor] = None) -> dict[str, torch.Tensor]:  # noqa: A002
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
        self.last_map_attn = None
        tok = None
        if self.map_reader is not None and map is not None:
            self.map_reader.keep_attn = self.keep_attn
            h = self.map_reader(h, map)
            if self.keep_attn:
                self.last_map_attn = self.map_reader.last_attn
            tok = self.map_reader.last_tokens
        c = h + ae[None] if self.asset_emb is not None else h
        pad = ~asset_mask
        pad = pad & ~pad.all(dim=1, keepdim=True)  # all-masked rows: attend everywhere (avoids NaN)
        hx = self.cross(c, src_key_padding_mask=pad)
        z = self.head_norm(torch.cat([h, hx], dim=-1))
        out = {
            "long_logits": self.long_head(z), "short_logits": self.short_head(z),
            "long_r": self.long_reg(z).squeeze(-1), "short_r": self.short_reg(z).squeeze(-1),
        }
        if self.forecast_head is not None:
            if isinstance(self.forecast_head, ReachHead):
                out["reach_mu"], out["reach_logsig"] = self.forecast_head(z)
            else:
                out["touch_logits"], out["occ_logits"] = self.forecast_head(z, tok)
        return out


class LinearBaseline(nn.Module):
    """Linear model on last-bar features and window mean (honest baseline)."""

    def __init__(self, n_features: int, n_assets: int, cfg: ModelConfig, map_channels: int = 0,
                 map_bins: int = 0, forecast: bool = False, forecast_bins: int = 0,
                 forecast_kind: str = "bins") -> None:
        super().__init__()
        self.map_channels, self.map_bins = 0, 0  # forecast is ignored by the linear baseline
        self.lin = nn.Linear(2 * n_features, 8)

    def forward(self, x: torch.Tensor, asset_mask: torch.Tensor,
                map: Optional[torch.Tensor] = None) -> dict[str, torch.Tensor]:  # noqa: A002
        o = self.lin(torch.cat([x[:, :, -1], x.mean(2)], dim=-1))
        return {"long_logits": o[..., 0:3], "short_logits": o[..., 3:6], "long_r": o[..., 6], "short_r": o[..., 7]}


def build_model(cfg: ModelConfig, n_features: int, n_assets: int, map_channels: int = 0,
                map_bins: int = 0, forecast: bool = False, forecast_bins: int = 0,
                forecast_kind: str = "bins") -> nn.Module:
    cls = LinearBaseline if cfg.kind == "linear" else PropFormer
    return cls(n_features, n_assets, cfg, map_channels, map_bins, forecast, forecast_bins, forecast_kind)
