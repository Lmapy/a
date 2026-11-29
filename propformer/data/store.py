"""Dispatch layer: download and load a MarketPanel according to ``cfg.data.source``."""
from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..types import MarketPanel
from ..utils import get_logger
from . import binance_vision, ccxt_source
from .synthetic import generate_synthetic_panel

log = get_logger(__name__)


def download(cfg: Config) -> None:
    """Fetch raw history into the parquet cache (no-op for the synthetic source)."""
    d = cfg.data
    if d.source == "synthetic":
        return
    if d.source == "binance_vision":
        binance_vision.download_binance_vision(
            d.symbols, d.timeframe, d.start, d.end, d.data_dir, workers=d.download_workers)
    elif d.source == "ccxt":
        ccxt_source.download_ccxt(d.ccxt_exchange, d.symbols, d.timeframe, d.start, d.end, d.data_dir)
    else:  # pragma: no cover
        raise ValueError(f"unknown data source {d.source!r}")


def load_panel(cfg: Config) -> MarketPanel:
    """Load the panel for ``cfg.data`` trimmed to ``[start, end)``."""
    d = cfg.data
    if d.source == "synthetic":
        return generate_synthetic_panel(
            d.symbols, d.timeframe, d.synthetic_bars, d.start, d.synthetic_seed,
            d.synthetic_signal_strength)
    sub = "binance_vision" if d.source == "binance_vision" else f"ccxt_{d.ccxt_exchange}"
    root = Path(d.data_dir) / sub
    try:
        ohlcv, funding = binance_vision.load_cached_frames(root, d.symbols, d.timeframe)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e}. Run `propformer download` to fetch the data.") from e
    return MarketPanel.from_frames(ohlcv, d.timeframe, funding=funding, start=d.start, end=d.end)
