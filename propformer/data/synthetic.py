"""Synthetic multi-asset market for pipeline validation and tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..types import MarketPanel
from ..utils import ensure_utc, timeframe_to_timedelta

MOM_BARS = 12
BASE_SIGMA_1H = 0.0035  # per-bar vol at 1h


def _garch_t(rng: np.random.Generator, n: int, k: int, sigma0: np.ndarray, alpha=0.08, beta=0.89):
    """Return (shocks, sigmas) helpers: standardized t(4) draws; variance params per series."""
    eps = rng.standard_t(4, size=(n, k)) / np.sqrt(2.0)
    omega = sigma0 ** 2 * (1.0 - alpha - beta)
    return eps, omega, alpha, beta


def generate_synthetic_panel(
    symbols: list[str],
    timeframe: str = "1h",
    n_bars: int = 20000,
    start: str = "2020-01-01",
    seed: int = 7,
    signal_strength: float = 0.0,
) -> MarketPanel:
    """Reproducible synthetic panel (GARCH vol, market factor, t(4) shocks, funding).

    ``signal_strength`` adds ``strength * sigma_t * z_{t-1}`` to each return, where ``z`` is a
    clipped normalised 12-bar momentum of PAST closes (causal, learnable drift).
    """
    rng = np.random.default_rng(seed)
    A, T = len(symbols), int(n_bars)
    delta = timeframe_to_timedelta(timeframe)
    scale = np.sqrt(delta / pd.Timedelta(hours=1))
    index = pd.date_range(ensure_utc(start), periods=T, freq=delta)

    betas = np.ones(A)
    if A > 1:
        betas[1:] = rng.uniform(0.6, 1.2, size=A - 1)
    sig_m0 = np.array([BASE_SIGMA_1H * scale * 0.8])
    sig_i0 = BASE_SIGMA_1H * scale * rng.uniform(0.6, 1.0, size=A)
    eps_m, om_m, a, b = _garch_t(rng, T, 1, sig_m0)
    eps_i, om_i, _, _ = _garch_t(rng, T, A, sig_i0)

    var_m = sig_m0 ** 2
    var_i = sig_i0 ** 2
    lp = np.zeros((T + 1, A))  # log close, lp[0] = initial level
    lp[0] = np.log(rng.uniform(20, 50000, size=A))
    sig_hist = np.zeros((T, A))
    ret = np.zeros((T, A))
    mkt = np.zeros(T)
    sqm = np.sqrt(MOM_BARS)
    for t in range(T):
        sm = np.sqrt(var_m)
        si = np.sqrt(var_i)
        sig_tot = np.sqrt((betas * sm) ** 2 + si ** 2)
        m_ret = sm[0] * eps_m[t, 0]
        r = betas * m_ret + si * eps_i[t]
        if signal_strength > 0 and t >= MOM_BARS + 1:
            # momentum over closes known at the end of bar t-1 (indices t-1 and t-1-MOM_BARS)
            mom = lp[t] - lp[t - MOM_BARS]
            z = np.clip(mom / (sig_hist[t - 1] * sqm + 1e-12), -3.0, 3.0)
            r = r + signal_strength * sig_tot * z
        ret[t] = r
        mkt[t] = m_ret
        sig_hist[t] = sig_tot
        lp[t + 1] = lp[t] + r
        var_m = om_m + a * (sm[0] * eps_m[t, 0]) ** 2 + b * var_m
        var_i = om_i + a * (si * eps_i[t]) ** 2 + b * var_i

    close = np.exp(lp[1:])
    prev = np.exp(lp[:-1])
    open_ = prev * np.exp(0.05 * sig_hist * rng.standard_normal((T, A)))
    ext = sig_hist * 0.5
    high = np.maximum(open_, close) * np.exp(np.abs(rng.standard_normal((T, A))) * ext)
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.standard_normal((T, A))) * ext)
    hours = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    seasonal = 0.3 * np.sin(2 * np.pi * (hours - 8) / 24.0)[:, None]
    logv = 6.0 + seasonal + 0.5 * np.abs(ret) / np.maximum(sig_hist, 1e-12) + 0.4 * rng.standard_normal((T, A))
    volume = np.exp(logv) * rng.uniform(0.5, 2.0, size=A)

    # funding at 00/08/16 UTC bar opens: ~1e-4 + noise correlated with recent returns
    csum = np.vstack([np.zeros((1, A)), np.cumsum(ret, axis=0)])
    lookback = 8
    idx = np.arange(T)
    recent = csum[idx] - csum[np.maximum(idx - lookback, 0)]  # returns up to bar t-1
    funding = np.zeros((T, A))
    on = (index.hour.to_numpy() % 8 == 0) & (index.minute.to_numpy() == 0)
    fnoise = 1e-4 + 2e-5 * rng.standard_normal((T, A)) + 0.01 * recent
    funding[on] = np.clip(fnoise[on], -3e-3, 3e-3)

    arrays = dict(open=open_, high=high, low=low, close=close, volume=volume)
    n_nan = int(0.1 * T)
    if A > 0 and n_nan:
        for v in arrays.values():
            v[:n_nan, -1] = np.nan
        funding[:n_nan, -1] = 0.0
    return MarketPanel(index=index, symbols=list(symbols), timeframe=timeframe, funding=funding, **arrays)
