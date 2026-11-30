"""Windowed dataset and walk-forward splits (DESIGN 5.3).

Batches are gathered with numpy fancy indexing on a pre-normalised float32
array, so no per-item Python loops are needed on the hot path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import TrainConfig
from ..types import Labels

MIN_WINDOW_FRAC = 0.9  # fraction of the lookback window an asset must be available for


def window_asset_mask(avail: np.ndarray, lookback: int, min_frac: float = MIN_WINDOW_FRAC) -> np.ndarray:
    """(T, A) bool: avail[t] and >= min_frac of window [t-L+1, t] available (False for t < L-1)."""
    T, A = avail.shape
    c = np.zeros((T + 1, A), dtype=np.int64)
    np.cumsum(avail, axis=0, out=c[1:])
    out = np.zeros((T, A), dtype=bool)
    if T >= lookback:
        cnt = c[lookback:] - c[: T - lookback + 1]  # window ending at t = L-1 .. T-1
        out[lookback - 1:] = cnt >= min_frac * lookback
    return out & avail.astype(bool)


class WindowDataset(Dataset):
    """Item for timestamp t: x (A, L, F) = X[t-L+1..t] plus masks and labels."""

    def __init__(
        self,
        X: np.ndarray,
        avail: np.ndarray,
        labels: Optional[Labels],
        t_indices: np.ndarray,
        lookback: int,
        asset_dropout: float = 0.0,
        train: bool = False,
        seed: int = 0,
        maps: Optional[np.ndarray] = None,
        future: Optional[dict] = None,
    ) -> None:
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.L = int(lookback)
        self.maps = None if maps is None else np.asarray(maps)  # (T, A, bins, C), kept in its own dtype
        if self.maps is not None and len(self.maps) != len(self.X):
            raise ValueError("maps and X must have the same number of bars")
        self.future = future  # forecast targets (see features.future_map), each (T, A[, K])
        if future is not None and len(future["ok"]) != len(self.X):
            raise ValueError("future targets and X must have the same number of bars")
        self.labels = labels
        self.asset_dropout = float(asset_dropout)
        self.train = bool(train)
        self.rng = np.random.default_rng(seed)
        T, self.A, self.F = self.X.shape
        self.am = window_asset_mask(np.asarray(avail, dtype=bool), self.L)
        self.lm = self.am & labels.valid.astype(bool) if labels is not None else self.am
        t = np.asarray(t_indices, dtype=np.int64)
        keep = (t >= self.L - 1) & (t < T)
        t = t[keep]
        keep = self.lm[t].any(1) if labels is not None else self.am[t].any(1)
        self.t = t[keep]
        self.fm = None if future is None else self.am & np.asarray(future["ok"], bool)  # (T, A) forecast mask
        self._off = np.arange(-self.L + 1, 1, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.t)

    def get_batch(self, pos: np.ndarray) -> dict[str, torch.Tensor]:
        pos = np.atleast_1d(pos)
        t = self.t[pos]
        B = len(t)
        xw = self.X[t[:, None] + self._off]  # (B, L, A, F)
        x = torch.from_numpy(xw).permute(0, 2, 1, 3)  # (B, A, L, F) view
        am = self.am[t]
        lv = self.lm[t] if self.labels is not None else np.zeros_like(am)
        if self.train and self.asset_dropout > 0:
            r = self.rng.random((B, self.A))
            new = am & (r >= self.asset_dropout)
            empty = ~new.any(1)
            if empty.any():
                pick = np.argmax(np.where(am, r, -1.0), axis=1)
                fb = np.zeros_like(am)
                fb[np.arange(B), pick] = True
                new[empty] = (fb & am)[empty]
            am_eff = new
            lv = lv & am_eff
        else:
            am_eff = am
        out = {
            "x": x,
            "asset_mask": torch.from_numpy(am_eff),
            "label_mask": torch.from_numpy(lv & am_eff),
            "t": torch.from_numpy(t),
        }
        if self.maps is not None:
            out["map"] = torch.from_numpy(np.nan_to_num(self.maps[t].astype(np.float32)))
        if self.future is not None:
            fut = self.future
            fm = self.fm[t] & am_eff
            out["reach_up"] = torch.from_numpy(np.nan_to_num(fut["reach_up"][t]).astype(np.float32))
            out["reach_dn"] = torch.from_numpy(np.nan_to_num(fut["reach_dn"][t]).astype(np.float32))
            out["occ"] = torch.from_numpy(fut["occ"][t].astype(np.float32))
            out["fut_mask"] = torch.from_numpy(fm)
        if self.labels is not None:
            lab = self.labels
            lm = lv & am_eff
            out["y_long"] = torch.from_numpy(np.where(lm, lab.long_cls[t], 0).astype(np.int64))
            out["y_short"] = torch.from_numpy(np.where(lm, lab.short_cls[t], 0).astype(np.int64))
            out["r_long"] = torch.from_numpy(np.where(lm, np.nan_to_num(lab.long_r[t]), 0).astype(np.float32))
            out["r_short"] = torch.from_numpy(np.where(lm, np.nan_to_num(lab.short_r[t]), 0).astype(np.float32))
        else:
            z = np.zeros((B, self.A))
            out["y_long"] = out["y_short"] = torch.from_numpy(z.astype(np.int64))
            out["r_long"] = out["r_short"] = torch.from_numpy(z.astype(np.float32))
        return out

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        b = self.get_batch(np.array([i]))
        return {k: v[0] for k, v in b.items()}

    def iter_batches(
        self, batch_size: int, shuffle: bool = False, drop_last: bool = False
    ) -> Iterator[dict[str, torch.Tensor]]:
        n = len(self)
        order = self.rng.permutation(n) if shuffle else np.arange(n)
        for i in range(0, n, batch_size):
            sel = order[i: i + batch_size]
            if drop_last and len(sel) < batch_size:
                break
            yield self.get_batch(np.sort(sel) if not shuffle else sel)

    def n_batches(self, batch_size: int) -> int:
        return (len(self) + batch_size - 1) // batch_size


@dataclass
class Fold:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def _make_fold(s0: int, pre_end: int, gap: int, val_frac: float, test: np.ndarray) -> Fold:
    n_pre = max(pre_end - s0, 0)
    n_val = max(int(round(val_frac * n_pre)), 1)
    val_start = pre_end - n_val
    tr_end = val_start - gap
    ar = lambda a, b: np.arange(max(a, 0), max(b, 0), dtype=np.int64)  # noqa: E731
    return Fold(ar(s0, tr_end), ar(val_start, pre_end), test.astype(np.int64))


def walk_forward_splits(n_bars: int, bars_per_day: float, cfg: TrainConfig, horizon: int, lookback: int) -> list[Fold]:
    """Expanding-window purged walk-forward folds (train | gap | val | gap | test)."""
    s0 = int(lookback)
    t0 = s0 + int(round(cfg.min_train_days * bars_per_day))
    if t0 >= n_bars - 1:
        raise ValueError(f"not enough data: need > {t0} bars for min_train_days, have {n_bars}")
    gap = int(horizon + cfg.embargo_bars)
    edges = np.linspace(t0, n_bars, cfg.wf_folds + 1).round().astype(int)
    folds = []
    for k in range(cfg.wf_folds):
        ts, te = int(edges[k]), int(edges[k + 1])
        if te <= ts:
            continue
        folds.append(_make_fold(s0, ts - gap, gap, cfg.val_frac, np.arange(ts, te)))
    return folds


def final_split(n_bars: int, bars_per_day: float, cfg: TrainConfig, horizon: int, lookback: int) -> Fold:
    """Train/val split for the final fit (no test)."""
    s0 = int(lookback)
    gap = int(horizon + cfg.embargo_bars)
    return _make_fold(s0, n_bars - horizon, gap, cfg.val_frac, np.zeros(0, dtype=np.int64))
