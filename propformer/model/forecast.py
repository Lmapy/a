"""Forecast-head helpers shared by training, metrics, importance, predictor and explain.

* parametric "reach" head -> touch probabilities (monotone in |k| by construction)
* validation calibration: shrink the model's touch / occupancy probabilities toward the train climatology,
  p = lam * p_model + (1 - lam) * p_clim, with lam fitted on the validation split.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

REACH_EPS = 0.1
LOGSIG_LO, LOGSIG_HI = math.log(0.05), math.log(3.0)
LAMBDA_GRID = np.round(np.arange(0, 21) / 20.0, 2)  # 0, 0.05, ..., 1
MIN_CALIB_ROWS = 20
_P_MIN = 1e-9


def reach_target(reach: torch.Tensor) -> torch.Tensor:
    return torch.log(reach.clamp_min(0.0) + REACH_EPS)


def reach_touch_prob(mu: torch.Tensor, logsig: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """mu, logsig (..., 2) [up, dn]; offsets (bins,) bin centres in ATR -> P(touch) (..., bins).

    k > 0: P(reach_up >= k) = 1 - Phi((log(k + eps) - mu_up) / sigma_up); k < 0: same with dn and |k|;
    k == 0 (the close itself) is always touched."""
    off = offsets.to(mu.dtype)
    side = (off < 0).long()  # 0 -> up, 1 -> dn
    mu_k = mu[..., side]  # (..., bins)
    sg_k = logsig[..., side].exp()
    z = (torch.log(off.abs() + REACH_EPS) - mu_k) / sg_k
    p = 1.0 - torch.special.ndtr(z)
    return torch.where(off == 0, torch.ones_like(p), p).clamp(0.0, 1.0)


def reach_touch_prob_np(mu: np.ndarray, logsig: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """numpy twin of ``reach_touch_prob`` (erf based, no scipy)."""
    erf = np.vectorize(math.erf, otypes=[float])
    off = np.asarray(offsets, np.float64)
    side = (off < 0).astype(int)
    z = (np.log(np.abs(off) + REACH_EPS) - np.asarray(mu, np.float64)[..., side]) / np.exp(
        np.asarray(logsig, np.float64)[..., side])
    p = 1.0 - 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    return np.where(off == 0, 1.0, p)


def is_reach(out: dict) -> bool:
    return "reach_mu" in out


def has_forecast(out: dict) -> bool:
    return "touch_logits" in out or "reach_mu" in out


def raw_forecast(out: dict, offsets) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Uncalibrated (touch (..., bins), occupancy (..., bins + 2) or None for the reach kind)."""
    if is_reach(out):
        off = torch.as_tensor(np.asarray(offsets), dtype=out["reach_mu"].dtype)
        return reach_touch_prob(out["reach_mu"].float(), out["reach_logsig"].float(), off), None
    return out["touch_logits"].float().sigmoid(), out["occ_logits"].float().softmax(-1)


def shrink(p, lam: float, clim):
    """lam * p + (1 - lam) * clim (numpy or torch ``p``; ``clim`` broadcast on the last axis)."""
    if isinstance(p, torch.Tensor):
        c = torch.as_tensor(np.asarray(clim, np.float32), dtype=p.dtype, device=p.device)
        return lam * p + (1.0 - lam) * c
    return lam * p + (1.0 - lam) * np.asarray(clim, p.dtype)


def forecast_probs(out: dict, offsets, lam_touch: float = 1.0, lam_occ: float = 1.0, clim_touch=None,
                   clim_occ=None) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """THE calibrated forecast: model outputs -> (touch, occ|None) shrunk toward the climatology."""
    touch, occ = raw_forecast(out, offsets)
    if clim_touch is not None and lam_touch != 1.0:
        touch = shrink(touch, float(lam_touch), clim_touch)
    if occ is not None and clim_occ is not None and lam_occ != 1.0:
        occ = shrink(occ, float(lam_occ), clim_occ)
    return touch, occ


def fit_lambda_touch(P: np.ndarray, Y: np.ndarray, clim: np.ndarray) -> float:
    """lam on the grid minimising the Brier score of lam * P + (1 - lam) * clim (all rows x bins)."""
    if len(P) == 0:
        return 1.0
    c = np.asarray(clim, np.float64)[None, :]
    d, e = np.asarray(P, np.float64) - c, np.asarray(Y, np.float64) - c
    sdd, sde = float((d * d).sum()), float((d * e).sum())
    score = LAMBDA_GRID ** 2 * sdd - 2.0 * LAMBDA_GRID * sde  # Brier(lam) - Brier(0), up to 1/N
    return float(LAMBDA_GRID[int(np.argmin(score))])


def fit_lambda_occ(Q: np.ndarray, T: np.ndarray, clim: np.ndarray) -> float:
    """lam on the grid minimising the cross-entropy of lam * Q + (1 - lam) * clim vs targets T (rows x slots)."""
    if len(Q) == 0:
        return 1.0
    Q, T = np.asarray(Q, np.float64), np.asarray(T, np.float64)
    c = np.clip(np.asarray(clim, np.float64), 1e-6, None)
    c = (c / c.sum())[None, :]
    ce = [float((-(T * np.log(np.clip(l * Q + (1 - l) * c, _P_MIN, None))).sum(-1)).mean()) for l in LAMBDA_GRID]
    return float(LAMBDA_GRID[int(np.argmin(ce))])
