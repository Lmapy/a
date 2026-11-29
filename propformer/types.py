"""Shared data contracts. Modules exchange data ONLY through these types.

Array conventions: ``T`` = timestamps, ``A`` = assets (symbols, in panel order),
``L`` = lookback, ``F`` = features. Time index = UTC tz-aware bar OPEN times.
A bar ``t`` is fully known at ``index[t] + timeframe`` (its close time).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from .utils import ensure_utc, timeframe_to_timedelta

CLASS_TP, CLASS_SL, CLASS_TIMEOUT = 0, 1, 2
N_CLASSES = 3


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"

    @property
    def sign(self) -> int:
        return 1 if self is Side.LONG else -1

    @property
    def opposite(self) -> "Side":
        return Side.SHORT if self is Side.LONG else Side.LONG


class PhaseStatus(str, Enum):
    ACTIVE = "active"
    PASSED = "passed"
    FAILED = "failed"


# =========================================================================== market data
_FIELDS = ("open", "high", "low", "close", "volume")


@dataclass
class MarketPanel:
    index: pd.DatetimeIndex  # UTC bar open times, regular spacing == timeframe
    symbols: list[str]
    timeframe: str
    open: np.ndarray  # (T, A) float64, NaN where the symbol has no bar
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    funding: np.ndarray  # (T, A) funding rate settled at index[t] (bar open); 0.0 if none

    def __post_init__(self) -> None:
        if self.index.tz is None:
            raise ValueError("MarketPanel.index must be tz-aware UTC")
        shape = (len(self.index), len(self.symbols))
        for name in (*_FIELDS, "funding"):
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if arr.shape != shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
            setattr(self, name, arr)

    # ------------------------------------------------------------------ basics
    @property
    def T(self) -> int:
        return len(self.index)

    @property
    def A(self) -> int:
        return len(self.symbols)

    @property
    def bar_delta(self) -> pd.Timedelta:
        return timeframe_to_timedelta(self.timeframe)

    def valid(self) -> np.ndarray:
        """(T, A) bool — True where a complete bar exists."""
        return np.isfinite(self.close) & np.isfinite(self.open) & np.isfinite(self.high) & np.isfinite(self.low)

    def sym_idx(self, symbol: str) -> int:
        return self.symbols.index(symbol)

    def bar_close_time(self, t: int) -> pd.Timestamp:
        return self.index[t] + self.bar_delta

    # ------------------------------------------------------------------ slicing
    def iloc(self, sl: slice | np.ndarray) -> "MarketPanel":
        return MarketPanel(
            index=self.index[sl], symbols=list(self.symbols), timeframe=self.timeframe,
            **{n: getattr(self, n)[sl] for n in (*_FIELDS, "funding")},
        )

    def slice_time(self, start=None, end=None) -> "MarketPanel":
        """start inclusive, end exclusive (str / Timestamp / None)."""
        lo = 0 if start is None else int(self.index.searchsorted(ensure_utc(start), "left"))
        hi = self.T if end is None else int(self.index.searchsorted(ensure_utc(end), "left"))
        return self.iloc(slice(lo, hi))

    def tail(self, n: int) -> "MarketPanel":
        return self.iloc(slice(max(0, self.T - n), self.T))

    def select(self, symbols: list[str]) -> "MarketPanel":
        cols = [self.sym_idx(s) for s in symbols]
        return MarketPanel(
            index=self.index, symbols=list(symbols), timeframe=self.timeframe,
            **{n: getattr(self, n)[:, cols] for n in (*_FIELDS, "funding")},
        )

    # ------------------------------------------------------------------ conversion
    @classmethod
    def from_frames(
        cls,
        ohlcv: dict[str, pd.DataFrame],
        timeframe: str,
        funding: Optional[dict[str, pd.Series]] = None,
        start=None,
        end=None,
    ) -> "MarketPanel":
        """Build a panel on a regular UTC grid.

        ``ohlcv[sym]``: DataFrame indexed by UTC bar open time with columns
        open/high/low/close/volume. ``funding[sym]``: Series of rates indexed by
        UTC settlement time; each event is floored onto the bar grid (summed if
        several land in one bar). ``start``/``end`` trim the grid (end exclusive).
        """
        if not ohlcv:
            raise ValueError("no OHLCV frames given")
        delta = timeframe_to_timedelta(timeframe)
        symbols = list(ohlcv.keys())
        frames = {}
        for s in symbols:
            df = ohlcv[s].copy()
            df.index = pd.DatetimeIndex(df.index)
            df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
            df = df[~df.index.duplicated(keep="last")].sort_index()
            frames[s] = df
        lo = min(f.index.min() for f in frames.values() if len(f))
        hi = max(f.index.max() for f in frames.values() if len(f))
        if start is not None:
            lo = max(lo, ensure_utc(start))
        lo = lo.floor(delta)
        grid = pd.date_range(lo, hi, freq=delta, tz="UTC")
        if end is not None:
            grid = grid[grid < ensure_utc(end)]
        arrays = {n: np.full((len(grid), len(symbols)), np.nan) for n in _FIELDS}
        fund = np.zeros((len(grid), len(symbols)))
        for j, s in enumerate(symbols):
            re = frames[s].reindex(grid)
            for n in _FIELDS:
                arrays[n][:, j] = re[n].to_numpy(dtype=np.float64) if n in re else np.nan
            if funding and s in funding and funding[s] is not None and len(funding[s]):
                fs = funding[s].copy()
                fs.index = pd.DatetimeIndex(fs.index)
                fs.index = fs.index.tz_localize("UTC") if fs.index.tz is None else fs.index.tz_convert("UTC")
                fs = fs.groupby(fs.index.floor(delta)).sum()
                pos = grid.get_indexer(fs.index)
                ok = pos >= 0
                np.add.at(fund[:, j], pos[ok], fs.to_numpy(dtype=np.float64)[ok])
        return cls(index=grid, symbols=symbols, timeframe=timeframe, funding=fund, **arrays)

    def to_frames(self) -> dict[str, pd.DataFrame]:
        out = {}
        for j, s in enumerate(self.symbols):
            out[s] = pd.DataFrame(
                {n: getattr(self, n)[:, j] for n in (*_FIELDS, "funding")}, index=self.index
            )
        return out


# =========================================================================== labels / predictions
@dataclass
class Labels:
    """Triple-barrier outcomes for a trade decided at the close of bar t and
    entered at the open of bar t+1 (see DESIGN.md §5.2)."""

    long_cls: np.ndarray  # (T, A) int64 in {CLASS_TP, CLASS_SL, CLASS_TIMEOUT}; -1 invalid
    short_cls: np.ndarray
    long_r: np.ndarray  # (T, A) float32 gross realised R; NaN invalid
    short_r: np.ndarray
    atr: np.ndarray  # (T, A) float64 ATR known at close of t (NaN during warm-up)
    valid: np.ndarray  # (T, A) bool


@dataclass
class SymbolPrediction:
    p_long: np.ndarray  # (3,) probs [TP, SL, TIMEOUT] for the long trade structure
    p_short: np.ndarray  # (3,)
    r_long: float  # predicted gross realised R of the long trade
    r_short: float
    touch: Optional[np.ndarray] = None  # (bins,) P(price touches the bin within the horizon); forecast head only
    occ: Optional[np.ndarray] = None  # (bins + 2,) predicted time-at-price [below, bins..., above]


@dataclass
class SymbolBar:
    close: float
    atr: float


@dataclass
class PredictionSet:
    """Model outputs aligned to a time index / symbol list. NaN = no prediction."""

    index: pd.DatetimeIndex
    symbols: list[str]
    p_long: np.ndarray  # (T, A, 3)
    p_short: np.ndarray  # (T, A, 3)
    r_long: np.ndarray  # (T, A)
    r_short: np.ndarray  # (T, A)
    meta: dict = field(default_factory=dict)

    @classmethod
    def empty(cls, index: pd.DatetimeIndex, symbols: list[str]) -> "PredictionSet":
        T, A = len(index), len(symbols)
        nan3 = np.full((T, A, 3), np.nan, dtype=np.float32)
        nan2 = np.full((T, A), np.nan, dtype=np.float32)
        return cls(index, list(symbols), nan3.copy(), nan3.copy(), nan2.copy(), nan2.copy(), {})

    def has(self, t: int, a: int) -> bool:
        return bool(np.isfinite(self.p_long[t, a]).all() and np.isfinite(self.p_short[t, a]).all())

    def at(self, t: int) -> dict[str, SymbolPrediction]:
        out = {}
        for a, s in enumerate(self.symbols):
            if self.has(t, a):
                out[s] = SymbolPrediction(
                    self.p_long[t, a].astype(np.float64), self.p_short[t, a].astype(np.float64),
                    float(np.nan_to_num(self.r_long[t, a])), float(np.nan_to_num(self.r_short[t, a])),
                )
        return out

    def align_to(self, index: pd.DatetimeIndex) -> "PredictionSet":
        out = PredictionSet.empty(index, self.symbols)
        pos = self.index.get_indexer(index)
        ok = pos >= 0
        for name in ("p_long", "p_short", "r_long", "r_short"):
            getattr(out, name)[ok] = getattr(self, name)[pos[ok]]
        out.meta = dict(self.meta)
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            index=self.index.as_unit("ns").asi8, symbols=np.array(self.symbols),
            p_long=self.p_long, p_short=self.p_short, r_long=self.r_long, r_short=self.r_short,
            meta=np.array(json.dumps(self.meta, default=str)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PredictionSet":
        z = np.load(path, allow_pickle=False)
        idx = pd.DatetimeIndex(pd.to_datetime(z["index"], utc=True, unit="ns"))
        return cls(
            idx, [str(s) for s in z["symbols"]], z["p_long"], z["p_short"], z["r_long"], z["r_short"],
            json.loads(str(z["meta"])),
        )


# =========================================================================== trading objects
@dataclass
class TradeIntent:
    ts: pd.Timestamp  # decision time (bar close)
    symbol: str
    side: Side
    ev_r: float  # expected value per trade in R, after costs
    p_tp: float
    p_sl: float
    entry_price: float  # reference price (last close)
    stop_distance: float  # absolute price distance entry -> stop (sl_atr_mult * ATR)
    tp_distance: float  # absolute price distance entry -> take-profit
    atr: float
    cost_r: float = 0.0


@dataclass
class Position:
    symbol: str
    side: Side
    qty: float  # base units, > 0
    entry_price: float
    stop_price: float
    tp_price: Optional[float]
    opened_at: pd.Timestamp
    risk_amount: float  # planned loss at stop excl. fees = |entry - stop| * qty
    entry_fee: float = 0.0
    funding_paid: float = 0.0  # cumulative; positive = paid by us
    bars_held: int = 0
    id: str = ""
    tag: str = "normal"  # "normal" | "micro"

    def unrealized(self, price: float) -> float:
        return self.side.sign * (price - self.entry_price) * self.qty

    def notional(self, price: float) -> float:
        return abs(price) * self.qty

    def worst_case_loss(self, mark: float, slippage_buffer_mult: float, taker_fee: float) -> float:
        """Equity drop from ``mark`` if the stop fills with extra slippage, incl. exit fee (>= 0)."""
        to_stop = max(0.0, self.side.sign * (mark - self.stop_price))
        extra = max(0.0, slippage_buffer_mult - 1.0) * abs(self.entry_price - self.stop_price)
        return (to_stop + extra) * self.qty + taker_fee * abs(self.stop_price) * self.qty

    def to_dict(self) -> dict:
        d = asdict(self)
        d["side"] = self.side.value
        d["opened_at"] = self.opened_at.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        d = dict(d)
        d["side"] = Side(d["side"])
        d["opened_at"] = ensure_utc(d["opened_at"])
        return cls(**d)


@dataclass
class Trade:
    """A closed trade. pnl = gross_pnl - fees - funding."""

    symbol: str
    side: Side
    qty: float
    entry_price: float
    exit_price: float
    opened_at: pd.Timestamp
    closed_at: pd.Timestamp
    gross_pnl: float
    fees: float
    funding: float
    pnl: float
    risk_amount: float
    r_multiple: float  # pnl / risk_amount
    exit_reason: str  # tp | sl | time | flip | guard | target | manual | end | failed
    tag: str = "normal"
    id: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["side"] = self.side.value
        d["opened_at"] = self.opened_at.isoformat()
        d["closed_at"] = self.closed_at.isoformat()
        return d


# =========================================================================== actions
@dataclass
class OpenAction:
    symbol: str
    side: Side
    qty: float
    stop_distance: float  # executors place the stop at fill -/+ stop_distance
    tp_distance: Optional[float]
    stop_price: float  # reference values computed from intent.entry_price
    tp_price: Optional[float]
    risk_amount: float
    intent: Optional[TradeIntent] = None
    tag: str = "normal"


@dataclass
class CloseAction:
    symbol: str
    reason: str


@dataclass
class CloseAllAction:
    reason: str


@dataclass
class HaltAction:
    reason: str
    until: Optional[pd.Timestamp] = None  # None = permanent (needs manual reset)


Action = Union[OpenAction, CloseAction, CloseAllAction, HaltAction]
