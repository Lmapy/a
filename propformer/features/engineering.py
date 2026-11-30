"""Causal feature engineering: every feature at bar t uses data <= close of t."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import FeatureConfig
from ..types import MarketPanel

FEATURE_NAMES: list[str] = [
    "r1", "r4", "r24", "r168", "range", "clv", "body", "vol_z", "vol_ratio",
    "vol_regime_z", "trend_dist", "funding_last", "funding_sum72",
    "hod_sin", "hod_cos", "dow_sin", "dow_cos",
]
MIN_FRAC = 0.8  # rolling windows need this fraction of observations
EPS = 1e-12


def _mp(w: int) -> int:
    return max(2, int(MIN_FRAC * w))


def _df(a: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(a)


def compute_atr(panel: MarketPanel, period: int) -> np.ndarray:
    """(T, A) simple rolling mean of true range, known at the close of t."""
    h, l, c = panel.high, panel.low, panel.close
    pc = np.vstack([np.full((1, panel.A), np.nan), c[:-1]])
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    # np.maximum propagates NaN, as required
    return _df(tr).rolling(period, min_periods=period).mean().to_numpy(dtype=np.float64)


def feature_names(cfg: FeatureConfig) -> list[str]:
    """Names of the feature columns build_features(panel, cfg) produces, in order."""
    if getattr(cfg, "structure", False):
        from .structure import structure_feature_names
        return list(FEATURE_NAMES) + structure_feature_names(cfg)
    return list(FEATURE_NAMES)


def build_features(panel: MarketPanel, cfg: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return ``X`` float32 (T, A, F) and ``avail`` bool (T, A)."""
    T, A = panel.T, panel.A
    o, h, l, c, v = panel.open, panel.high, panel.low, panel.close, panel.volume
    with np.errstate(all="ignore"):
        lc = np.log(np.where(c > 0, c, np.nan))
        r1 = np.vstack([np.full((1, A), np.nan), np.diff(lc, axis=0)]) if T else np.zeros((0, A))
        sig = _df(r1).rolling(cfg.vol_window, min_periods=_mp(cfg.vol_window)).std().to_numpy()
        sig = np.where(sig > EPS, sig, np.nan)
        sig24 = _df(r1).rolling(24, min_periods=_mp(24)).std().to_numpy()

        def rk(k: int) -> np.ndarray:
            out = np.full((T, A), np.nan)
            if T > k:
                out[k:] = lc[k:] - lc[:-k]
            return out

        feats: dict[str, np.ndarray] = {}
        feats["r1"] = r1 / sig
        for k in (4, 24, 168):
            feats[f"r{k}"] = rk(k) / (sig * np.sqrt(k))
        feats["range"] = np.log(h / l) / sig
        hl = h - l
        feats["clv"] = np.where(hl > 0, (2 * (c - l) / np.where(hl > 0, hl, 1.0)) - 1, 0.0)
        feats["clv"] = np.where(np.isfinite(c) & np.isfinite(h) & np.isfinite(l), feats["clv"], np.nan)
        feats["body"] = np.log(c / o) / sig
        lv = np.log1p(np.where(v >= 0, v, np.nan))
        lvd = _df(lv)
        mu = lvd.rolling(cfg.long_window, min_periods=_mp(cfg.long_window)).mean().to_numpy()
        sd = lvd.rolling(cfg.long_window, min_periods=_mp(cfg.long_window)).std().to_numpy()
        feats["vol_z"] = np.where(sd > EPS, (lv - mu) / np.where(sd > EPS, sd, 1.0), np.nan)
        feats["vol_ratio"] = np.log(sig24 / sig)
        ls = np.log(sig)
        lsd = _df(ls)
        mu = lsd.rolling(cfg.regime_window, min_periods=_mp(cfg.regime_window)).mean().to_numpy()
        sd = lsd.rolling(cfg.regime_window, min_periods=_mp(cfg.regime_window)).std().to_numpy()
        feats["vol_regime_z"] = np.where(sd > EPS, (ls - mu) / np.where(sd > EPS, sd, 1.0), np.nan)
        ema = _df(c).ewm(span=cfg.ema_span, adjust=False).mean().to_numpy()
        feats["trend_dist"] = (c - ema) / (sig * np.sqrt(cfg.ema_span) * c)

    # funding: last settled non-zero rate (forward-filled, causal) and trailing 72-bar sum
    f = panel.funding
    last = _df(np.where(f != 0.0, f, np.nan)).ffill().fillna(0.0).to_numpy()
    feats["funding_last"] = last * 1e4
    feats["funding_sum72"] = _df(f).rolling(72, min_periods=1).sum().to_numpy() * 1e4

    # calendar features from the bar open time
    idx = panel.index
    hod = (idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0) / 24.0
    dow = (idx.dayofweek.to_numpy() + hod) / 7.0
    for name, arr in (("hod_sin", np.sin(2 * np.pi * hod)), ("hod_cos", np.cos(2 * np.pi * hod)),
                      ("dow_sin", np.sin(2 * np.pi * dow)), ("dow_cos", np.cos(2 * np.pi * dow))):
        feats[name] = np.repeat(arr[:, None], A, axis=1)

    if cfg.structure:
        from .structure import structure_features
        feats.update(structure_features(panel, cfg))
    X = np.stack([np.asarray(feats[n], dtype=np.float64) for n in feature_names(cfg)], axis=-1)
    avail = panel.valid() & np.isfinite(X).all(axis=-1)
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=cfg.clip, neginf=-cfg.clip), -cfg.clip, cfg.clip)
    X[~avail] = 0.0
    return X.astype(np.float32), avail
