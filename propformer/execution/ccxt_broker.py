"""Live broker on top of ccxt (linear USDT perpetuals, one-way position mode).

Safety rules implemented here:

* every entry is followed by an exchange-side stop; if the stop cannot be CONFIRMED
  (``fetch_positions`` / ``fetch_open_orders``) after ``STOP_ATTEMPTS`` tries the position is
  market-closed at once and the call returns ``ok=False``;
* network errors / rate limits are retried with backoff, nothing else is;
* an entry is never blindly re-sent after a network error (it might have filled) - the
  position is looked up instead.

Order amounts handed to ccxt are in CONTRACTS; everything this class returns is in BASE units
(contracts x contractSize), matching the decision engine.
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional

import ccxt
import pandas as pd

from ..config import Config
from ..data.ccxt_source import make_exchange
from ..types import Side
from ..utils import ensure_utc, from_ccxt_symbol, get_logger, to_ccxt_symbol
from .broker import Broker, BrokerPosition, OrderResult

log = get_logger(__name__)

# Exchanges where stopLoss/takeProfit can be attached to the entry order (ccxt unified params).
ATTACH_SL_EXCHANGES = {"bybit", "okx", "bitget"}
STOP_ATTEMPTS = 3
# extra params needed so fetch_open_orders / cancel_all_orders also see conditional orders
CONDITIONAL_PARAMS = {"bybit": {"stop": True}, "okx": {"stop": True, "ordType": "conditional"}}
_ALREADY_SET = ("not modified", "already", "no need", "not changed", "same", "unchanged")


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v != 0.0 else None


class CcxtBroker(Broker):
    def __init__(self, cfg: Config, exchange=None, sleep: Callable[[float], None] = time.sleep,
                 max_retries: int = 4) -> None:
        self.cfg = cfg
        self.xc = cfg.execution
        self._sleep = sleep
        self.max_retries = max_retries
        if exchange is None:
            from dotenv import find_dotenv, load_dotenv

            load_dotenv(find_dotenv(usecwd=True))
            key = os.environ.get(self.xc.api_key_env)
            secret = os.environ.get(self.xc.api_secret_env)
            pwd = os.environ.get(self.xc.api_password_env)
            if not key or not secret:
                raise RuntimeError(
                    f"API credentials missing: set {self.xc.api_key_env} and {self.xc.api_secret_env} "
                    f"in the environment or a .env file (see .env.example)")
            exchange = make_exchange(self.xc.exchange, key, secret, pwd, self.xc.testnet)
        self.ex = exchange
        self.exid = getattr(exchange, "id", self.xc.exchange)
        self.attach = self.exid in ATTACH_SL_EXCHANGES
        self.symbols: list[str] = []
        self.quote = "USDT"
        self._side: dict[str, Side] = {}  # last known side per symbol (for realized_exit)

    # ------------------------------------------------------------------ plumbing
    def _call(self, fn: Callable, *args, retry_on: tuple = (ccxt.NetworkError, ccxt.RateLimitExceeded),
              **kwargs):
        delay = 0.5
        for attempt in range(self.max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except retry_on as e:
                if attempt >= self.max_retries:
                    raise
                log.warning("%s: %s - retry %d in %.1fs", getattr(fn, "__name__", "call"),
                            type(e).__name__, attempt + 1, delay)
                self._sleep(delay)
                delay = min(delay * 2, 8.0)

    def _market(self, symbol: str) -> dict:
        return self.ex.market(to_ccxt_symbol(symbol))

    def _cs(self, symbol: str) -> float:
        return float(self._market(symbol).get("contractSize") or 1.0)

    def _cond(self) -> dict:
        return dict(CONDITIONAL_PARAMS.get(self.exid, {}))

    def _px(self, symbol: str, price: float) -> float:
        try:
            return float(self.ex.price_to_precision(to_ccxt_symbol(symbol), price))
        except Exception:  # noqa: BLE001
            return float(price)

    # ------------------------------------------------------------------ setup
    def setup(self, symbols: list[str], leverage: int, margin_mode: str) -> None:
        self.symbols = list(symbols)
        if symbols:
            for q in ("USDT", "USDC", "USD"):
                if symbols[0].endswith(q):
                    self.quote = q
                    break
        self._call(self.ex.load_markets)
        for s in symbols:
            cs = to_ccxt_symbol(s)
            for what, fn, args, params in (
                ("margin mode", self.ex.set_margin_mode, (margin_mode, cs), {}),
                ("leverage", self.ex.set_leverage, (leverage, cs),
                 {"marginMode": margin_mode} if self.exid == "okx" else {}),
            ):
                try:
                    self._call(fn, *args, params) if params else self._call(fn, *args)
                except ccxt.BaseError as e:
                    msg = str(e).lower()
                    if any(k in msg for k in _ALREADY_SET):
                        continue
                    log.warning("could not set %s for %s: %s", what, s, str(e)[:200])

    # ------------------------------------------------------------------ account
    def _raw_positions(self, symbols: Optional[list[str]] = None) -> list[dict]:
        syms = symbols if symbols is not None else self.symbols
        arg = [to_ccxt_symbol(s) for s in syms] if syms else None
        rows = self._call(self.ex.fetch_positions, arg) if arg else self._call(self.ex.fetch_positions)
        out = []
        for p in rows or []:
            c = _num(p.get("contracts"))
            if c is None or abs(c) <= 0:
                continue
            out.append(p)
        return out

    def _to_bp(self, p: dict) -> BrokerPosition:
        sym = from_ccxt_symbol(p["symbol"])
        side = Side.LONG if str(p.get("side")).lower() in ("long", "buy") else Side.SHORT
        cs = float(p.get("contractSize") or self._safe_cs(sym))
        qty = abs(float(p["contracts"])) * cs
        entry = float(p.get("entryPrice") or 0.0)
        mark = float(p.get("markPrice") or entry)
        upnl = p.get("unrealizedPnl")
        upnl = float(upnl) if upnl is not None else side.sign * (mark - entry) * qty
        self._side[sym] = side
        info = p.get("info") or {}
        sl = _num(p.get("stopLossPrice")) or _num(info.get("stopLoss"))
        tp = _num(p.get("takeProfitPrice")) or _num(info.get("takeProfit"))
        return BrokerPosition(sym, side, qty, entry, mark, upnl, sl, tp)

    def _safe_cs(self, sym: str) -> float:
        try:
            return self._cs(sym)
        except Exception:  # noqa: BLE001
            return 1.0

    def positions(self) -> dict[str, BrokerPosition]:
        return {bp.symbol: bp for bp in (self._to_bp(p) for p in self._raw_positions())}

    def balance_equity(self) -> tuple[float, float]:
        bal = self._call(self.ex.fetch_balance)
        total = None
        q = bal.get(self.quote)
        if isinstance(q, dict):
            total = q.get("total")
        if total is None:
            total = (bal.get("total") or {}).get(self.quote)
        if total is None:
            raise RuntimeError(f"no {self.quote} balance in fetch_balance response")
        balance = float(total)
        unreal = sum(bp.unrealized_pnl for bp in self.positions().values())
        return balance, balance + unreal

    def last_prices(self, symbols: list[str]) -> dict[str, float]:
        cc = {to_ccxt_symbol(s): s for s in symbols}
        out: dict[str, float] = {}
        try:
            tick = self._call(self.ex.fetch_tickers, list(cc))
        except ccxt.BaseError:
            tick = {}
        for c, s in cc.items():
            t = tick.get(c)
            if t is None:
                try:
                    t = self._call(self.ex.fetch_ticker, c)
                except ccxt.BaseError as e:
                    log.warning("no price for %s: %s", s, type(e).__name__)
                    continue
            px = t.get("last") or t.get("close")
            if px:
                out[s] = float(px)
        return out

    def normalize_qty(self, symbol: str, qty: float) -> float:
        csym = to_ccxt_symbol(symbol)
        try:
            m = self._market(symbol)
            cs = float(m.get("contractSize") or 1.0)
            contracts = qty / cs
            s = float(self.ex.amount_to_precision(csym, contracts))
        except Exception as e:  # noqa: BLE001
            log.warning("normalize_qty(%s, %s) failed: %s", symbol, qty, e)
            return 0.0
        if s > contracts * (1 + 1e-12) or s <= 0:
            return 0.0  # never round UP
        mn = ((m.get("limits") or {}).get("amount") or {}).get("min")
        if mn and s < float(mn) - 1e-12:
            return 0.0
        return s * cs

    # ------------------------------------------------------------------ order parsing
    def _filled(self, order: dict, csym: str, ref_px: float, contracts: float) -> tuple[float, float, float]:
        """(avg_price, filled_contracts, fee)"""
        o = order
        if (not _num(o.get("average")) or o.get("filled") is None) and o.get("id"):
            try:
                o = self._call(self.ex.fetch_order, o["id"], csym) or o
            except ccxt.BaseError:
                o = order
        avg = _num(o.get("average")) or _num(o.get("price")) or ref_px
        filled = _num(o.get("filled")) or contracts
        fee = 0.0
        fees = o.get("fees") or ([o["fee"]] if o.get("fee") else [])
        for f in fees:
            if f and f.get("cost") is not None and f.get("currency") in (None, self.quote):
                fee += abs(float(f["cost"]))
        if fee == 0.0:
            fee = self.cfg.costs.taker_fee * avg * filled * self._safe_cs_c(csym)
        return float(avg), float(filled), float(fee)

    def _safe_cs_c(self, csym: str) -> float:
        try:
            return float(self.ex.market(csym).get("contractSize") or 1.0)
        except Exception:  # noqa: BLE001
            return 1.0

    # ------------------------------------------------------------------ protection
    def _open_orders(self, csym: str) -> list[dict]:
        """Open orders for a symbol, including conditional (stop) orders where they are listed separately."""
        orders: list[dict] = []
        seen = set()
        variants = [{}] + ([self._cond()] if self._cond() else [])
        for params in variants:
            try:
                rows = self._call(self.ex.fetch_open_orders, csym, None, None, params) \
                    if params else self._call(self.ex.fetch_open_orders, csym)
            except ccxt.BaseError as e:
                log.warning("fetch_open_orders(%s) failed: %s", csym, type(e).__name__)
                continue
            for o in rows or []:
                k = o.get("id") or id(o)
                if k not in seen:
                    seen.add(k)
                    orders.append(o)
        return orders

    @staticmethod
    def _classify(o: dict, side: Side, entry: float) -> Optional[str]:
        """'sl' / 'tp' / None for an open order relative to a position of ``side`` at ``entry``."""
        info = o.get("info") or {}
        ro = o.get("reduceOnly")
        if ro is None:
            ro = str(info.get("reduceOnly", "")).lower() in ("true", "1")
        if not ro:
            return None
        if _num(o.get("stopLossPrice")):
            return "sl"
        if _num(o.get("takeProfitPrice")):
            return "tp"
        trig = _num(o.get("triggerPrice")) or _num(o.get("stopPrice"))
        closing = "sell" if side is Side.LONG else "buy"
        if str(o.get("side")).lower() != closing:
            return None
        ref = trig if trig is not None else (_num(o.get("price")) if o.get("type") == "limit" else None)
        if ref is None or not entry:
            return None
        return "sl" if side.sign * (ref - entry) < 0 else "tp"

    def _protection_state(self, symbol: str) -> tuple[bool, bool, Optional[dict]]:
        """(has_stop, has_tp, raw_position)"""
        csym = to_ccxt_symbol(symbol)
        rows = self._raw_positions([symbol])
        pos = rows[0] if rows else None
        if pos is None:
            return False, False, None
        bp = self._to_bp(pos)
        has_sl, has_tp = bp.stop_price is not None, bp.tp_price is not None
        if not (has_sl and has_tp):
            for o in self._open_orders(csym):
                k = self._classify(o, bp.side, bp.entry_price)
                has_sl |= k == "sl"
                has_tp |= k == "tp"
        return has_sl, has_tp, pos

    def _place_protective(self, symbol: str, side: Side, contracts: float, price: float, kind: str) -> None:
        csym = to_ccxt_symbol(symbol)
        closing = "sell" if side is Side.LONG else "buy"
        key = "stopLossPrice" if kind == "sl" else "takeProfitPrice"
        try:
            self._call(self.ex.create_order, csym, "market", closing, contracts, None,
                       {key: self._px(symbol, price), "reduceOnly": True})
        except ccxt.BaseError as e:
            log.error("placing %s for %s failed: %s", kind, symbol, str(e)[:200])

    def _ensure_stop(self, symbol: str, side: Side, contracts: float, stop_price: float) -> bool:
        for attempt in range(STOP_ATTEMPTS):
            try:
                has_sl, _, pos = self._protection_state(symbol)
            except ccxt.BaseError as e:
                log.warning("protection check failed: %s", type(e).__name__)
                has_sl, pos = False, True
            if pos is None:
                return False
            if has_sl:
                return True
            self._place_protective(symbol, side, contracts, stop_price, "sl")
            self._sleep(0.5 * (2 ** attempt))
        try:
            return bool(self._protection_state(symbol)[0])
        except ccxt.BaseError:
            return False

    def ensure_protection(self, symbol: str, side: Side, qty: float, stop_price: float,
                          tp_price: Optional[float]) -> bool:
        try:
            has_sl, has_tp, pos = self._protection_state(symbol)
        except ccxt.BaseError as e:
            log.warning("ensure_protection(%s): check failed (%s)", symbol, type(e).__name__)
            return True  # unknown; do not flatten on a transient data failure
        if pos is None:
            return True
        contracts = abs(float(pos["contracts"]))
        if not has_sl:
            log.error("STOP MISSING on %s - re-placing", symbol)
            if not self._ensure_stop(symbol, side, contracts, stop_price):
                return False
        if tp_price is not None and not has_tp:
            self._place_protective(symbol, side, contracts, tp_price, "tp")
        return True

    # ------------------------------------------------------------------ orders
    def _market_close(self, symbol: str, side: Side, contracts: float) -> dict:
        closing = "sell" if side is Side.LONG else "buy"
        return self._call(self.ex.create_order, to_ccxt_symbol(symbol), "market", closing, contracts, None,
                          {"reduceOnly": True})

    def _cancel_orders(self, symbol: str) -> None:
        csym = to_ccxt_symbol(symbol)
        for params in [{}] + ([self._cond()] if self._cond() else []):
            try:
                if params:
                    self._call(self.ex.cancel_all_orders, csym, params)
                else:
                    self._call(self.ex.cancel_all_orders, csym)
            except ccxt.BaseError as e:
                log.debug("cancel_all_orders(%s,%s): %s", csym, params, type(e).__name__)

    def open_position(self, symbol: str, side: Side, qty: float, stop_distance: float,
                      tp_distance: Optional[float]) -> OrderResult:
        def fail(msg: str, **kw) -> OrderResult:
            return OrderResult(False, symbol, side, kw.get("qty", 0.0), kw.get("px", 0.0), message=msg)

        qty = self.normalize_qty(symbol, qty)
        if qty <= 0:
            return fail("quantity below exchange minimum after rounding")
        csym, cs = to_ccxt_symbol(symbol), self._cs(symbol)
        contracts = qty / cs
        try:
            if self._raw_positions([symbol]):
                return fail("position already open on exchange")
            ref = self.last_prices([symbol]).get(symbol)
        except ccxt.BaseError as e:
            return fail(f"pre-trade check failed: {type(e).__name__}")
        if not ref:
            return fail("no reference price")
        sl_ref = self._px(symbol, ref - side.sign * stop_distance)
        tp_ref = None if tp_distance is None else self._px(symbol, ref + side.sign * tp_distance)
        params: dict[str, Any] = {}
        if self.attach:
            params["stopLoss"] = {"triggerPrice": sl_ref, "type": "market"}
            if tp_ref is not None:
                params["takeProfit"] = {"triggerPrice": tp_ref, "type": "market"}
        order: Optional[dict] = None
        try:
            order = self._call(self.ex.create_order, csym, "market", "buy" if side is Side.LONG else "sell",
                               contracts, None, params, retry_on=(ccxt.RateLimitExceeded,))
        except ccxt.BaseError as e:
            # outcome unknown (timeout etc.) - look at the exchange before deciding
            log.error("entry order error on %s: %s", symbol, str(e)[:200])
            try:
                self._sleep(1.0)
                rows = self._raw_positions([symbol])
            except ccxt.BaseError:
                rows = []
            if not rows:
                return fail(f"entry rejected: {type(e).__name__}: {str(e)[:120]}")
            order = {"average": _num(rows[0].get("entryPrice")), "filled": abs(float(rows[0]["contracts"])),
                     "id": ""}
        avg, filled, fee = self._filled(order, csym, ref, contracts)
        fill_qty = filled * cs
        stop = self._px(symbol, avg - side.sign * stop_distance)
        tp = None if tp_distance is None else self._px(symbol, avg + side.sign * tp_distance)
        # attached levels were computed from the reference price; report what is really on the exchange
        if self.attach:
            stop, tp = sl_ref, tp_ref
        if not self._ensure_stop(symbol, side, filled, stop):
            log.error("STOP NOT CONFIRMED for %s after %d attempts - closing position", symbol, STOP_ATTEMPTS)
            try:
                co = self._market_close(symbol, side, filled)
                self._cancel_orders(symbol)
                cpx, _, cfee = self._filled(co, csym, avg, filled)
                return OrderResult(False, symbol, side, fill_qty, avg, str(order.get("id", "")), False, fee + cfee,
                                   f"stop could not be confirmed; position closed at ~{cpx:g}")
            except ccxt.BaseError as e:
                return OrderResult(False, symbol, side, fill_qty, avg, str(order.get("id", "")), False, fee,
                                   f"CRITICAL: {symbol} {side.value} UNPROTECTED and close failed "
                                   f"({type(e).__name__}); close it manually NOW")
        if tp is not None:
            try:
                _, has_tp, _ = self._protection_state(symbol)
            except ccxt.BaseError:
                has_tp = True
            if not has_tp:
                self._place_protective(symbol, side, filled, tp, "tp")
        self._side[symbol] = side
        return OrderResult(True, symbol, side, fill_qty, avg, str(order.get("id", "")), True, fee, "filled",
                           stop, tp)

    def close_position(self, symbol: str) -> OrderResult:
        csym = to_ccxt_symbol(symbol)
        rows = self._raw_positions([symbol])
        if not rows:
            return OrderResult(False, symbol, Side.LONG, 0.0, 0.0, message="no position on exchange")
        bp = self._to_bp(rows[0])
        contracts = abs(float(rows[0]["contracts"]))
        try:
            order = self._market_close(symbol, bp.side, contracts)
        except ccxt.BaseError as e:
            if not self._raw_positions([symbol]):
                return OrderResult(False, symbol, bp.side, 0.0, 0.0, message="position already closed")
            return OrderResult(False, symbol, bp.side, bp.qty, 0.0,
                               message=f"CRITICAL: close of {symbol} failed: {type(e).__name__}: {str(e)[:120]}")
        self._cancel_orders(symbol)
        avg, filled, fee = self._filled(order, csym, bp.mark_price, contracts)
        return OrderResult(True, symbol, bp.side, filled * self._cs(symbol), avg, str(order.get("id", "")), True,
                           fee, "closed")

    def close_all(self) -> list[OrderResult]:
        res = []
        for s in list(self.positions()):
            res.append(self.close_position(s))
        return res

    # ------------------------------------------------------------------ history
    def realized_exit(self, symbol: str, since: pd.Timestamp,
                      side: Optional[Side] = None) -> Optional[tuple[float, float]]:
        side = side or self._side.get(symbol)
        if side is None:
            return None
        closing = "sell" if side is Side.LONG else "buy"
        since_ms = int(ensure_utc(since).timestamp() * 1000)
        try:
            trades = self._call(self.ex.fetch_my_trades, to_ccxt_symbol(symbol), since_ms, 200)
        except ccxt.BaseError as e:
            log.warning("fetch_my_trades(%s) failed: %s", symbol, type(e).__name__)
            return None
        amt = notional = fee = 0.0
        for t in trades or []:
            if str(t.get("side")).lower() != closing or (t.get("timestamp") or 0) < since_ms:
                continue
            a = float(t.get("amount") or 0.0)
            amt += a
            notional += a * float(t.get("price") or 0.0)
            f = t.get("fee") or {}
            if f.get("cost") is not None and f.get("currency") in (None, self.quote):
                fee += abs(float(f["cost"]))
        if amt <= 0:
            return None
        return notional / amt, fee
