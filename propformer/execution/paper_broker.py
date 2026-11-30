"""Simulated broker: fills at the last price +- slippage, SL/TP triggered from polled prices."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from ..config import CostConfig
from ..types import Side
from ..utils import atomic_write_json, ensure_utc, get_logger, read_json, to_ccxt_symbol, utc_now
from .broker import Broker, BrokerPosition, OrderResult

log = get_logger(__name__)

FUNDING_HOURS = (0, 8, 16)


def ccxt_price_fn(exchange) -> Callable[[list[str]], dict[str, float]]:
    """price_fn(symbols) -> {symbol: last} from a ccxt exchange's ``fetch_tickers`` (public)."""

    def fn(symbols: list[str]) -> dict[str, float]:
        if not symbols:
            return {}
        cc = {to_ccxt_symbol(s): s for s in symbols}
        out: dict[str, float] = {}
        try:
            tick = exchange.fetch_tickers(list(cc))
        except Exception as e:  # noqa: BLE001
            log.warning("fetch_tickers failed (%s); falling back to per-symbol", type(e).__name__)
            tick = {}
            for c in cc:
                try:
                    tick[c] = exchange.fetch_ticker(c)
                except Exception as e2:  # noqa: BLE001
                    log.warning("fetch_ticker %s failed: %s", c, type(e2).__name__)
        for c, s in cc.items():
            t = tick.get(c)
            px = None if not t else (t.get("last") or t.get("close"))
            if px:
                out[s] = float(px)
        return out

    return fn


class PaperBroker(Broker):
    """Paper account. ``price_fn(symbols) -> {symbol: price}`` supplies market prices.

    Stops/TPs are evaluated in :meth:`sync` against the polled price (intrabar wicks between
    polls are not seen, so paper results are slightly optimistic for stops).
    """

    def __init__(self, costs: CostConfig, initial_balance: float,
                 price_fn: Callable[[list[str]], dict[str, float]],
                 state_path: Optional[str | Path] = None,
                 funding_fn: Optional[Callable[[str], float]] = None,
                 clock: Callable[[], pd.Timestamp] = utc_now,
                 qty_step: float = 1e-4, min_qty: float = 1e-4) -> None:
        self.costs = costs
        self.price_fn = price_fn
        self.funding_fn = funding_fn
        self.clock = clock
        self.state_path = Path(state_path) if state_path else None
        self.qty_step, self.min_qty = qty_step, min_qty
        self.balance = float(initial_balance)
        self._pos: dict[str, dict] = {}
        self._exits: dict[str, list[dict]] = {}
        self._marks: dict[str, float] = {}
        self._last_funding: Optional[str] = None
        self._n = 0
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        if not self.state_path:
            return
        d = read_json(self.state_path, default=None)
        if not d:
            return
        self.balance = float(d["balance"])
        self._pos = d.get("positions", {})
        self._exits = d.get("exits", {})
        self._last_funding = d.get("last_funding")
        self._n = int(d.get("n", 0))

    def _save(self) -> None:
        if self.state_path:
            atomic_write_json(self.state_path, {
                "balance": self.balance, "positions": self._pos, "exits": self._exits,
                "last_funding": self._last_funding, "n": self._n})

    # ------------------------------------------------------------------ helpers
    def _price(self, symbol: str) -> float:
        px = self.price_fn([symbol]).get(symbol)
        if px is None or not math.isfinite(px) or px <= 0:
            raise RuntimeError(f"no price for {symbol}")
        self._marks[symbol] = float(px)
        return float(px)

    def _mark(self, symbol: str, p: dict) -> float:
        return self._marks.get(symbol, p["entry"])

    def _bp(self, symbol: str, p: dict) -> BrokerPosition:
        side = Side(p["side"])
        mark = self._mark(symbol, p)
        return BrokerPosition(symbol, side, p["qty"], p["entry"], mark,
                              side.sign * (mark - p["entry"]) * p["qty"], p["stop"], p["tp"])

    def _book_exit(self, symbol: str, p: dict, price: float, fee: float, reason: str) -> None:
        side = Side(p["side"])
        self.balance += side.sign * (price - p["entry"]) * p["qty"] - fee
        self._exits.setdefault(symbol, []).append(
            {"ts": self.clock().isoformat(), "price": price, "fee": fee, "reason": reason})
        self._exits[symbol] = self._exits[symbol][-20:]
        del self._pos[symbol]

    # ------------------------------------------------------------------ Broker API
    def setup(self, symbols: list[str], leverage: int, margin_mode: str) -> None:
        return None

    def balance_equity(self) -> tuple[float, float]:
        unreal = sum(self._bp(s, p).unrealized_pnl for s, p in self._pos.items())
        return self.balance, self.balance + unreal

    def positions(self) -> dict[str, BrokerPosition]:
        return {s: self._bp(s, p) for s, p in self._pos.items()}

    def last_prices(self, symbols: list[str]) -> dict[str, float]:
        px = self.price_fn(list(symbols))
        self._marks.update({s: float(v) for s, v in px.items()})
        return {s: float(v) for s, v in px.items()}

    def normalize_qty(self, symbol: str, qty: float) -> float:
        q = math.floor(qty / self.qty_step + 1e-9) * self.qty_step
        q = round(q, 10)
        return q if q >= self.min_qty else 0.0

    def open_position(self, symbol: str, side: Side, qty: float, stop_distance: float,
                      tp_distance: Optional[float]) -> OrderResult:
        qty = self.normalize_qty(symbol, qty)
        if qty <= 0:
            return OrderResult(False, symbol, side, 0.0, 0.0, message="qty below minimum")
        if symbol in self._pos:
            return OrderResult(False, symbol, side, 0.0, 0.0, message="position already open")
        try:
            px = self._price(symbol)
        except RuntimeError as e:
            return OrderResult(False, symbol, side, 0.0, 0.0, message=str(e))
        fill = px * (1.0 + side.sign * self.costs.slippage)
        fee = self.costs.taker_fee * fill * qty
        stop = fill - side.sign * stop_distance
        tp = None if tp_distance is None else fill + side.sign * tp_distance
        self.balance -= fee
        self._n += 1
        oid = f"paper-{self._n}"
        self._pos[symbol] = {"side": side.value, "qty": qty, "entry": fill, "stop": stop, "tp": tp,
                             "fee": fee, "opened": self.clock().isoformat(), "id": oid}
        self._save()
        return OrderResult(True, symbol, side, qty, fill, oid, True, fee, "paper fill", stop, tp)

    def close_position(self, symbol: str) -> OrderResult:
        p = self._pos.get(symbol)
        if p is None:
            return OrderResult(False, symbol, Side.LONG, 0.0, 0.0, message="no position")
        side = Side(p["side"])
        px = self._price(symbol)
        fill = px * (1.0 - side.sign * self.costs.slippage)
        fee = self.costs.taker_fee * fill * p["qty"]
        qty = p["qty"]
        self._book_exit(symbol, p, fill, fee, "close")
        self._save()
        return OrderResult(True, symbol, side, qty, fill, f"paper-close-{symbol}", True, fee, "paper close")

    def close_all(self) -> list[OrderResult]:
        return [self.close_position(s) for s in list(self._pos)]

    def ensure_protection(self, symbol: str, side: Side, qty: float, stop_price: float,
                          tp_price: Optional[float]) -> bool:
        p = self._pos.get(symbol)
        if p is None:
            return True  # nothing to protect (the trader's reconciliation handles the book)
        if p["stop"] is None:
            p["stop"] = stop_price
            p["tp"] = tp_price if p["tp"] is None else p["tp"]
            self._save()
        return True

    def realized_exit(self, symbol: str, since: pd.Timestamp,
                      side: Optional[Side] = None) -> Optional[tuple[float, float]]:
        since = ensure_utc(since)
        for e in reversed(self._exits.get(symbol, [])):
            if ensure_utc(e["ts"]) >= since:
                return float(e["price"]), float(e["fee"])
        return None

    def exit_reason(self, symbol: str, since: pd.Timestamp) -> Optional[str]:
        """'sl' / 'tp' / 'close' of the latest exit since ``since`` (paper-only convenience)."""
        since = ensure_utc(since)
        for e in reversed(self._exits.get(symbol, [])):
            if ensure_utc(e["ts"]) >= since:
                return e["reason"]
        return None

    # ------------------------------------------------------------------ polling
    def sync(self) -> None:
        if not self._pos:
            return
        try:
            px = self.price_fn(list(self._pos))
        except Exception as e:  # noqa: BLE001
            log.warning("paper sync: price fetch failed: %s", e)
            return
        changed = False
        for s, v in px.items():
            if v and math.isfinite(v):
                self._marks[s] = float(v)
        changed = self._apply_funding() or changed
        for s in list(self._pos):
            p, v = self._pos[s], self._marks.get(s)
            if v is None:
                continue
            side, c = Side(p["side"]), self.costs
            sign = side.sign
            if p["stop"] is not None and sign * (v - p["stop"]) <= 0:
                base = min(p["stop"], v) if sign > 0 else max(p["stop"], v)
                fill = base * (1.0 - sign * (c.slippage + c.stop_slippage))
                self._book_exit(s, p, fill, c.taker_fee * fill * p["qty"], "sl")
                changed = True
            elif p["tp"] is not None and sign * (v - p["tp"]) >= 0:
                if c.tp_is_maker:
                    fill, fee_rate = p["tp"], c.maker_fee
                else:
                    fill, fee_rate = p["tp"] * (1.0 - sign * c.slippage), c.taker_fee
                self._book_exit(s, p, fill, fee_rate * fill * p["qty"], "tp")
                changed = True
        if changed:
            self._save()

    def _apply_funding(self) -> bool:
        if self.funding_fn is None or not self._pos:
            return False
        now = self.clock()
        settle = now.floor("h")
        while settle.hour not in FUNDING_HOURS:
            settle -= pd.Timedelta(hours=1)
        key = settle.isoformat()
        if self._last_funding is None:
            self._last_funding = key
            return True
        if key == self._last_funding:
            return False
        self._last_funding = key
        for s, p in self._pos.items():
            try:
                rate = float(self.funding_fn(s))
            except Exception as e:  # noqa: BLE001
                log.warning("funding_fn(%s) failed: %s", s, e)
                continue
            self.balance -= Side(p["side"]).sign * p["qty"] * self._mark(s, p) * rate
        return True
