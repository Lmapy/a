"""Broker abstraction used by the live / paper trader (DESIGN 5.9)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..types import Side


@dataclass
class BrokerPosition:
    symbol: str
    side: Side
    qty: float  # base units
    entry_price: float
    mark_price: float
    unrealized_pnl: float
    stop_price: Optional[float] = None
    tp_price: Optional[float] = None


@dataclass
class OrderResult:
    ok: bool
    symbol: str
    side: Side
    qty: float
    avg_price: float
    order_id: str = ""
    protected: bool = False
    fee: float = 0.0
    message: str = ""
    # exact protective levels that were placed on the exchange (None if unknown / not placed)
    stop_price: Optional[float] = None
    tp_price: Optional[float] = None


class Broker(ABC):
    """Everything the trader needs from an exchange (or a simulation of one)."""

    @abstractmethod
    def setup(self, symbols: list[str], leverage: int, margin_mode: str) -> None:
        """One-off account preparation (margin mode, leverage, markets)."""

    @abstractmethod
    def balance_equity(self) -> tuple[float, float]:
        """(balance, equity) in quote currency; equity = balance + unrealised PnL."""

    @abstractmethod
    def positions(self) -> dict[str, BrokerPosition]:
        """Open positions keyed by internal symbol (e.g. ``BTCUSDT``)."""

    @abstractmethod
    def last_prices(self, symbols: list[str]) -> dict[str, float]:
        ...

    @abstractmethod
    def open_position(self, symbol: str, side: Side, qty: float, stop_distance: float,
                      tp_distance: Optional[float]) -> OrderResult:
        """Market entry, then exchange-side stop / TP relative to the FILL.

        If the stop cannot be confirmed after 3 attempts the position is market-closed
        immediately and ``ok=False`` is returned.
        """

    @abstractmethod
    def close_position(self, symbol: str) -> OrderResult:
        ...

    @abstractmethod
    def close_all(self) -> list[OrderResult]:
        ...

    @abstractmethod
    def ensure_protection(self, symbol: str, side: Side, qty: float, stop_price: float,
                          tp_price: Optional[float]) -> bool:
        """Make sure a stop exists on the exchange (re-place if missing). False => unprotected."""

    @abstractmethod
    def normalize_qty(self, symbol: str, qty: float) -> float:
        """Round DOWN to the lot step; 0.0 when below the exchange minimum."""

    def sync(self) -> None:
        """Poll hook (paper broker processes SL/TP triggers here)."""

    @abstractmethod
    def realized_exit(self, symbol: str, since: pd.Timestamp,
                      side: Optional[Side] = None) -> Optional[tuple[float, float]]:
        """(avg exit price, exit fee) of the position on ``symbol`` closed since ``since``.

        ``side`` is the side of the position that was closed (helps exchanges to pick closing fills)."""
