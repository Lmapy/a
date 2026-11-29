"""Execution layer tests: PaperBroker, CcxtBroker (fake exchange), LiveTrader (fakes). No network."""
from __future__ import annotations

import math

import ccxt
import numpy as np
import pandas as pd
import pytest

from propformer.config import Config, CostConfig
from propformer.execution.ccxt_broker import CcxtBroker
from propformer.execution.live import ConfigMismatchError, LiveTrader
from propformer.execution.notify import Notifier
from propformer.execution.paper_broker import PaperBroker
from propformer.execution.state import StateStore, TradeLog
from propformer.types import MarketPanel, PhaseStatus, Side, SymbolPrediction

COSTS = CostConfig(taker_fee=0.001, maker_fee=0.0002, slippage=0.001, stop_slippage=0.002, tp_is_maker=False)


# =========================================================================== PaperBroker
def make_paper(tmp_path=None, balance=10_000.0, prices=None):
    prices = prices if prices is not None else {"BTCUSDT": 100.0}
    path = None if tmp_path is None else tmp_path / "paper.json"
    return PaperBroker(COSTS, balance, lambda syms: {s: prices[s] for s in syms if s in prices}, path), prices


def test_paper_fill_fee_and_levels():
    b, _ = make_paper()
    r = b.open_position("BTCUSDT", Side.LONG, 10.0, 2.0, 4.0)
    assert r.ok and r.protected
    assert r.avg_price == pytest.approx(100.1)  # +0.1 % slippage
    assert r.fee == pytest.approx(0.001 * 100.1 * 10)
    assert r.stop_price == pytest.approx(98.1) and r.tp_price == pytest.approx(104.1)
    bal, eq = b.balance_equity()
    assert bal == pytest.approx(10_000 - r.fee)
    assert eq == pytest.approx(bal + (100.0 - 100.1) * 10)  # marked at last price
    assert b.positions()["BTCUSDT"].stop_price == pytest.approx(98.1)


def test_paper_stop_trigger_and_realized_exit():
    b, px = make_paper()
    r = b.open_position("BTCUSDT", Side.LONG, 10.0, 2.0, 4.0)
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=5)
    px["BTCUSDT"] = 99.0
    b.sync()
    assert "BTCUSDT" in b.positions()  # not through the stop yet
    px["BTCUSDT"] = 97.5
    b.sync()
    assert b.positions() == {}
    fill = 97.5 * (1 - 0.001 - 0.002)  # polled price already beyond the stop: fills at the worse level
    ex_price, ex_fee = b.realized_exit("BTCUSDT", since)
    assert ex_price == pytest.approx(fill) and ex_fee == pytest.approx(0.001 * fill * 10)
    expected = 10_000 - r.fee + (fill - 100.1) * 10 - ex_fee
    assert b.balance_equity()[0] == pytest.approx(expected)
    assert b.exit_reason("BTCUSDT", since) == "sl"


def test_paper_tp_trigger_and_short_side():
    b, px = make_paper()
    b.open_position("BTCUSDT", Side.LONG, 10.0, 2.0, 4.0)
    px["BTCUSDT"] = 105.0
    b.sync()
    assert b.positions() == {}
    assert b.exit_reason("BTCUSDT", pd.Timestamp("2000-01-01", tz="UTC")) == "tp"
    assert b.balance_equity()[0] > 10_000
    # short: stop above, TP below
    px["BTCUSDT"] = 100.0
    r = b.open_position("BTCUSDT", Side.SHORT, 10.0, 2.0, 4.0)
    assert r.avg_price == pytest.approx(99.9) and r.stop_price == pytest.approx(101.9)
    px["BTCUSDT"] = 102.0
    b.sync()
    assert b.positions() == {}
    assert b.exit_reason("BTCUSDT", pd.Timestamp("2000-01-01", tz="UTC")) == "sl"


def test_paper_close_all_persistence_and_qty(tmp_path):
    b, px = make_paper(tmp_path)
    b.open_position("BTCUSDT", Side.LONG, 1.23456789, 2.0, 4.0)
    assert b.positions()["BTCUSDT"].qty == pytest.approx(1.2345)  # rounded down to the step
    b2, _ = make_paper(tmp_path, balance=1.0)  # fresh object, same file -> restored
    assert b2.balance == pytest.approx(b.balance)
    assert b2.positions()["BTCUSDT"].entry_price == pytest.approx(b.positions()["BTCUSDT"].entry_price)
    res = b2.close_all()
    assert len(res) == 1 and res[0].ok and b2.positions() == {}
    b3, _ = make_paper(tmp_path)
    assert b3.positions() == {} and b3.balance == pytest.approx(b2.balance)
    assert b3.normalize_qty("BTCUSDT", 0.00005) == 0.0
    assert b3.normalize_qty("BTCUSDT", 0.12349) == pytest.approx(0.1234)


# =========================================================================== CcxtBroker (fake exchange)
class FakeEx:
    def __init__(self, id="bybit", attach_works=True, stop_visible=True, cs=1.0, step=0.001):
        self.id, self.attach_works, self.stop_visible, self.cs, self.step = id, attach_works, stop_visible, cs, step
        self.price = {"BTC/USDT:USDT": 100.0}
        self.pos = None
        self.orders: list[dict] = []
        self.calls: list[tuple] = []
        self.margin_errors = ["bybit retCode 110026: Cross/isolated margin mode is not modified"]
        self.lev_error = None
        self.net_failures = 0
        self.n = 0

    # --- metadata
    def load_markets(self):
        return {}

    def market(self, sym):
        return {"contractSize": self.cs, "limits": {"amount": {"min": self.step}}}

    def amount_to_precision(self, sym, a):
        return str(math.floor(a / self.step + 1e-9) * self.step)

    def price_to_precision(self, sym, p):
        return str(round(p, 2))

    def set_margin_mode(self, mode, sym, params=None):
        if self.margin_errors:
            raise ccxt.BadRequest(self.margin_errors[0])

    def set_leverage(self, lev, sym, params=None):
        if self.lev_error:
            raise ccxt.BadRequest(self.lev_error)

    # --- data
    def fetch_ticker(self, sym):
        return {"last": self.price[sym]}

    def fetch_tickers(self, syms=None):
        return {s: {"last": self.price[s]} for s in (syms or self.price)}

    def fetch_balance(self):
        if self.net_failures > 0:
            self.net_failures -= 1
            raise ccxt.RequestTimeout("timeout")
        return {"USDT": {"total": 1000.0}, "total": {"USDT": 1000.0}}

    def fetch_positions(self, syms=None):
        if not self.pos:
            return []
        p = dict(self.pos)
        px = self.price["BTC/USDT:USDT"]
        p["markPrice"] = px
        p["unrealizedPnl"] = (1 if p["side"] == "long" else -1) * (px - p["entryPrice"]) * p["contracts"] * self.cs
        return [p]

    def fetch_open_orders(self, sym=None, since=None, limit=None, params=None):
        return list(self.orders)

    def fetch_order(self, oid, sym=None):
        return {"id": oid, "average": self.price["BTC/USDT:USDT"], "filled": 1.0}

    def fetch_my_trades(self, sym, since=None, limit=None):
        return [{"side": "sell", "amount": 2.0, "price": 98.0, "timestamp": int(1e13), "fee": {"cost": 0.1, "currency": "USDT"}},
                {"side": "buy", "amount": 2.0, "price": 100.0, "timestamp": int(1e13), "fee": {"cost": 0.1, "currency": "USDT"}}]

    def cancel_all_orders(self, sym, params=None):
        self.orders = []

    # --- trading
    def create_order(self, sym, type, side, amount, price=None, params=None):
        params = params or {}
        self.calls.append((sym, type, side, amount, dict(params)))
        self.n += 1
        px = self.price[sym]
        if params.get("reduceOnly") and ("stopLossPrice" in params or "takeProfitPrice" in params):
            if self.stop_visible:
                o = {"id": f"o{self.n}", "side": side, "type": "market", "reduceOnly": True}
                o.update({k: params[k] for k in ("stopLossPrice", "takeProfitPrice") if k in params})
                self.orders.append(o)
            return {"id": f"o{self.n}", "average": None, "filled": 0}
        if params.get("reduceOnly"):
            self.pos = None
            return {"id": f"o{self.n}", "average": px, "filled": amount}
        fill = px * 1.0005
        self.pos = {"symbol": sym, "side": "long" if side == "buy" else "short", "contracts": amount,
                    "contractSize": self.cs, "entryPrice": fill}
        if "stopLoss" in params and self.attach_works:
            self.pos["stopLossPrice"] = params["stopLoss"]["triggerPrice"]
            if "takeProfit" in params:
                self.pos["takeProfitPrice"] = params["takeProfit"]["triggerPrice"]
        return {"id": f"o{self.n}", "average": fill, "filled": amount, "fee": {"cost": 0.05, "currency": "USDT"}}


def make_ccxt(**kw):
    sleeps: list[float] = []
    ex = FakeEx(**kw)
    b = CcxtBroker(Config(), exchange=ex, sleep=sleeps.append)
    b.symbols = ["BTCUSDT"]
    return b, ex, sleeps


def stop_orders(ex):
    return [o for o in ex.orders if "stopLossPrice" in o]


def test_ccxt_attached_stop_path():
    b, ex, _ = make_ccxt(id="bybit")
    r = b.open_position("BTCUSDT", Side.LONG, 2.0, 3.0, 6.0)
    assert r.ok and r.protected and r.qty == pytest.approx(2.0)
    entry_calls = [c for c in ex.calls if not c[4].get("reduceOnly")]
    assert len(entry_calls) == 1 and entry_calls[0][4]["stopLoss"]["triggerPrice"] == pytest.approx(97.0)
    assert entry_calls[0][4]["takeProfit"]["triggerPrice"] == pytest.approx(106.0)
    assert len(ex.calls) == 1  # nothing else needed
    assert r.stop_price == pytest.approx(97.0) and r.tp_price == pytest.approx(106.0)
    assert b.positions()["BTCUSDT"].stop_price == pytest.approx(97.0)
    assert b.ensure_protection("BTCUSDT", Side.LONG, 2.0, 97.0, 106.0) is True
    assert len(ex.calls) == 1


def test_ccxt_fallback_reduce_only_orders():
    b, ex, _ = make_ccxt(id="binance")  # no attach support
    r = b.open_position("BTCUSDT", Side.LONG, 2.0, 3.0, 6.0)
    assert r.ok and r.protected
    fill = 100.05
    sl = stop_orders(ex)
    assert len(sl) == 1 and sl[0]["stopLossPrice"] == pytest.approx(round(fill - 3.0, 2)) and sl[0]["side"] == "sell"
    tps = [o for o in ex.orders if "takeProfitPrice" in o]
    assert len(tps) == 1 and tps[0]["takeProfitPrice"] == pytest.approx(round(fill + 6.0, 2))
    stop_calls = [c for c in ex.calls if "stopLossPrice" in c[4]]
    assert stop_calls[0][4]["reduceOnly"] is True


def test_ccxt_attach_ignored_falls_back_to_separate_stop():
    b, ex, _ = make_ccxt(id="bybit", attach_works=False)
    r = b.open_position("BTCUSDT", Side.SHORT, 1.0, 2.0, None)
    assert r.ok and len(stop_orders(ex)) == 1
    assert stop_orders(ex)[0]["side"] == "buy"


def test_ccxt_stop_failure_closes_position():
    b, ex, sleeps = make_ccxt(id="binance", stop_visible=False)
    r = b.open_position("BTCUSDT", Side.LONG, 2.0, 3.0, 6.0)
    assert r.ok is False and r.protected is False
    assert "closed" in r.message
    assert ex.pos is None  # market-closed immediately
    assert sum(1 for c in ex.calls if "stopLossPrice" in c[4]) == 3  # exactly 3 attempts
    assert sleeps  # backoff between attempts


def test_ccxt_ensure_protection_replaces_missing_stop():
    b, ex, _ = make_ccxt(id="binance")
    b.open_position("BTCUSDT", Side.LONG, 2.0, 3.0, None)
    ex.orders.clear()  # somebody cancelled the stop
    assert b.ensure_protection("BTCUSDT", Side.LONG, 2.0, 97.0, None) is True
    assert len(stop_orders(ex)) == 1
    ex.orders.clear()
    ex.stop_visible = False
    assert b.ensure_protection("BTCUSDT", Side.LONG, 2.0, 97.0, None) is False


def test_ccxt_qty_rounding_and_minimums():
    b, ex, _ = make_ccxt(id="binance", cs=0.01, step=0.1)
    assert b.normalize_qty("BTCUSDT", 0.0555) == pytest.approx(0.055)  # 5.55 contracts -> 5.5
    assert b.normalize_qty("BTCUSDT", 0.0004) == 0.0  # below the 0.1 contract minimum
    r = b.open_position("BTCUSDT", Side.LONG, 0.0555, 1.0, None)
    assert r.ok and ex.calls[0][3] == pytest.approx(5.5) and r.qty == pytest.approx(0.055)
    assert b.open_position("BTCUSDT", Side.LONG, 0.0004, 1.0, None).ok is False


def test_ccxt_close_balance_exit_setup_and_retries():
    b, ex, sleeps = make_ccxt(id="bybit")
    b.setup(["BTCUSDT"], 10, "cross")  # "not modified" must be tolerated
    ex.lev_error = "something unexpected"
    b.setup(["BTCUSDT"], 10, "cross")  # unknown errors are logged, not raised
    b.open_position("BTCUSDT", Side.LONG, 2.0, 3.0, 6.0)
    ex.price["BTC/USDT:USDT"] = 101.0
    bal, eq = b.balance_equity()
    assert bal == 1000.0 and eq == pytest.approx(1000.0 + (101.0 - 100.05) * 2)
    ex.net_failures = 2
    assert b.balance_equity()[0] == 1000.0 and len(sleeps) >= 2  # retried on NetworkError
    assert b.realized_exit("BTCUSDT", pd.Timestamp("2020-01-01", tz="UTC"), Side.LONG) == (98.0, 0.1)
    res = b.close_position("BTCUSDT")
    assert res.ok and ex.pos is None
    assert b.close_position("BTCUSDT").ok is False


def test_ccxt_no_retry_on_exchange_errors():
    b, ex, sleeps = make_ccxt()
    calls = []

    def boom():
        calls.append(1)
        raise ccxt.InsufficientFunds("nope")

    with pytest.raises(ccxt.InsufficientFunds):
        b._call(boom)
    assert len(calls) == 1 and not sleeps


# =========================================================================== LiveTrader
T0 = pd.Timestamp("2025-01-06 10:00:30", tz="UTC")  # Monday


class FakePredictor:
    def __init__(self, cfg, symbols):
        self.symbols, self.timeframe, self.label_cfg = symbols, cfg.data.timeframe, cfg.labels
        self.required_history = 100
        self.calls = 0

    def predict_last(self, panel):
        self.calls += 1
        return {"BTCUSDT": SymbolPrediction(np.array([0.7, 0.1, 0.2]), np.array([0.1, 0.7, 0.2]), 1.0, -1.0)}


class Clock:
    now = T0


def fake_panel(now, symbols, prices):
    last_open = now.floor("1h") - pd.Timedelta(hours=1)
    idx = pd.date_range(end=last_open, periods=100, freq="1h", tz="UTC")
    cols = {}
    for n in ("open", "high", "low", "close", "volume"):
        cols[n] = np.zeros((100, len(symbols)))
    for j, s in enumerate(symbols):
        c = prices[s] * (1 + 0.001 * np.sin(np.arange(100)))
        cols["close"][:, j], cols["open"][:, j] = c, c
        cols["high"][:, j], cols["low"][:, j], cols["volume"][:, j] = c * 1.003, c * 0.997, 1000.0
    return MarketPanel(idx, list(symbols), "1h", funding=np.zeros((100, len(symbols))), **cols)


class Rig:
    def __init__(self, tmp_path, signals_only=False, cfg=None, predictor=None):
        self.cfg = cfg or Config.load(None, overrides=[f"execution.state_dir={tmp_path.as_posix()}",
                                                      "data.symbols=[BTCUSDT,ETHUSDT]"])
        self.symbols = ["BTCUSDT", "ETHUSDT"]
        self.prices = {"BTCUSDT": 100.0, "ETHUSDT": 50.0}
        self.tmp, self.signals_only = tmp_path, signals_only
        self.predictor = predictor or FakePredictor(self.cfg, self.symbols)
        self.notifier = Notifier(self.cfg.execution)
        self.make()

    def make(self):
        self.broker = PaperBroker(self.cfg.costs, 100_000.0, lambda syms: {s: self.prices[s] for s in syms},
                                  self.tmp / "broker.json", clock=lambda: Clock.now)
        self.trades = TradeLog(self.tmp / "trades.csv")
        self.store = StateStore(self.tmp / "state.json")
        self.trader = LiveTrader(self.cfg, self.broker, self.predictor,
                                 lambda: fake_panel(Clock.now, self.symbols, self.prices), self.notifier,
                                 self.store, self.trades, clock=lambda: Clock.now,
                                 signals_only=self.signals_only, initial_balance=100_000.0)

    def step(self, now):
        Clock.now = pd.Timestamp(now)
        self.trader.step(Clock.now)

    def texts(self):
        return [t for _, t in self.notifier.history]


def test_live_opens_on_bar_and_records_day(tmp_path):
    rig = Rig(tmp_path)
    rig.step(T0)
    book = rig.trader.book
    assert list(book) == ["BTCUSDT"] and book["BTCUSDT"].side is Side.LONG
    pos = book["BTCUSDT"]
    assert pos.qty > 0 and pos.stop_price < pos.entry_price < pos.tp_price
    assert rig.broker.positions()["BTCUSDT"].qty == pytest.approx(pos.qty)
    assert rig.trader.rules.days_traded == 1
    assert rig.trader.last_bar == pd.Timestamp("2025-01-06 10:00", tz="UTC")
    assert any(t.startswith("OPENED LONG BTCUSDT") for t in rig.texts())
    saved = rig.store.load()
    assert "BTCUSDT" in saved["book"] and saved["last_bar"].startswith("2025-01-06T10:00")
    n_calls = rig.predictor.calls
    rig.step(T0 + pd.Timedelta(seconds=10))  # same bar: no second decision
    assert rig.predictor.calls == n_calls and len(rig.trader.book) == 1


def test_live_waits_for_bar_delay_and_skips_stale_bars(tmp_path):
    rig = Rig(tmp_path)
    rig.step(pd.Timestamp("2025-01-06 10:00:05", tz="UTC"))  # before bar_delay_sec (20 s)
    assert rig.trader.book == {} and rig.trader.last_bar is None
    rig2 = Rig(tmp_path / "b")
    rig2.step(pd.Timestamp("2025-01-06 10:40:00", tz="UTC"))  # started mid-bar: too stale to trade
    assert rig2.trader.book == {} and rig2.trader.last_bar is not None


def test_live_detects_exchange_side_stop_out(tmp_path):
    rig = Rig(tmp_path)
    rig.step(T0)
    pos = rig.trader.book["BTCUSDT"]
    rig.prices["BTCUSDT"] = pos.stop_price - 1.0  # stop gets hit on the "exchange"
    rig.step(T0 + pd.Timedelta(seconds=10))
    assert rig.trader.book == {} and rig.broker.positions() == {}
    df = rig.trades.read()
    assert len(df) == 1 and df.loc[0, "exit_reason"] == "sl" and df.loc[0, "pnl"] < 0
    assert df.loc[0, "r_multiple"] < 0
    assert "BTCUSDT" in rig.trader.engine.cooldown_until  # engine told about the stop-out
    assert any("EXCHANGE EXIT" in t for t in rig.texts())


def test_live_guard_breach_closes_all_and_halts(tmp_path):
    rig = Rig(tmp_path)
    rig.step(T0)
    assert rig.trader.book
    rig.broker.balance -= 3_600.0  # equity now below the internal daily floor (97k)
    rig.step(T0 + pd.Timedelta(seconds=10))
    assert rig.trader.book == {} and rig.broker.positions() == {}
    assert rig.trader.engine.guard.is_halted(Clock.now)
    assert rig.trades.read().loc[0, "exit_reason"] == "guard"
    assert any("HALTED" in t for t in rig.texts())
    # still halted on the next bar: no new entries
    rig.step(T0 + pd.Timedelta(hours=1))
    assert rig.trader.book == {}


def test_live_phase_passed_flattens_and_stops(tmp_path):
    cfg = Config.load(None, overrides=[f"execution.state_dir={tmp_path.as_posix()}", "data.symbols=[BTCUSDT,ETHUSDT]",
                                       "firm.phases=[{name: p1, profit_target_pct: 10.0, min_trading_days: 0}]"])
    rig = Rig(tmp_path, cfg=cfg)
    rig.step(T0)
    assert rig.trader.book
    rig.broker.balance += 12_000.0
    rig.step(T0 + pd.Timedelta(seconds=10))
    assert rig.trader.stopped == "passed" and rig.trader.book == {} and rig.broker.positions() == {}
    assert rig.trader.rules.status is PhaseStatus.PASSED
    assert rig.store.load()["stopped"] == "passed"
    rig.step(T0 + pd.Timedelta(hours=1))  # no more trading
    assert rig.broker.positions() == {}


def test_live_state_survives_restart(tmp_path):
    rig = Rig(tmp_path)
    rig.step(T0)
    before = rig.trader.book["BTCUSDT"]
    days = rig.trader.rules.days_traded
    rig.trader.engine.cooldown_until["ETHUSDT"] = T0 + pd.Timedelta(hours=3)
    rig.trader._persist()
    rig.make()  # brand new LiveTrader + PaperBroker from the same files
    t = rig.trader
    assert t.book["BTCUSDT"].qty == pytest.approx(before.qty)
    assert t.book["BTCUSDT"].stop_price == pytest.approx(before.stop_price)
    assert t.rules.days_traded == days and t.rules.start_ts == rig.trader.rules.start_ts
    assert t.last_bar == pd.Timestamp("2025-01-06 10:00", tz="UTC")
    assert "ETHUSDT" in t.engine.cooldown_until
    calls = rig.predictor.calls
    rig.step(T0 + pd.Timedelta(seconds=30))  # same bar -> nothing new, position still reconciled
    assert rig.predictor.calls == calls and "BTCUSDT" in t.book and len(rig.broker.positions()) == 1


def test_live_refuses_label_mismatch(tmp_path):
    cfg = Config.load(None, overrides=[f"execution.state_dir={tmp_path.as_posix()}", "data.symbols=[BTCUSDT,ETHUSDT]"])
    pred = FakePredictor(cfg, ["BTCUSDT", "ETHUSDT"])
    pred.label_cfg = pred.label_cfg.model_copy(update={"tp_atr_mult": 4.0})
    with pytest.raises(ConfigMismatchError):
        Rig(tmp_path, cfg=cfg, predictor=pred)


def test_live_signals_only_notifies_exact_orders(tmp_path):
    rig = Rig(tmp_path, signals_only=True)
    rig.step(T0)
    sig = [t for t in rig.texts() if t.startswith("SIGNAL - OPEN LONG BTCUSDT")]
    assert len(sig) == 1
    pos = rig.trader.book["BTCUSDT"]
    assert f"qty {pos.qty:g}" in sig[0] and "stop " in sig[0] and "TP " in sig[0]
    assert not any(t.startswith("OPENED") for t in rig.texts())


def test_live_adopts_unknown_position(tmp_path):
    rig = Rig(tmp_path)
    rig.broker.open_position("ETHUSDT", Side.SHORT, 10.0, 2.0, 4.0)  # opened behind the trader's back
    rig.step(T0 - pd.Timedelta(minutes=30))  # (mid-bar: guard tick only)
    assert "ETHUSDT" in rig.trader.book and rig.trader.book["ETHUSDT"].side is Side.SHORT
    assert any("ADOPTED" in t for t in rig.texts())


def test_notifier_dedupes_and_never_raises(monkeypatch):
    import requests

    sent = []
    monkeypatch.setattr(requests, "post", lambda url, **kw: sent.append((url, kw)))
    cfg = Config(execution={"webhook_url": "http://hook.invalid/x"}).execution
    n = Notifier(cfg)
    assert n.send("hello") is True and n.send("hello") is False
    assert len(sent) == 1 and sent[0][1]["json"]["content"] == "hello"

    def explode(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(requests, "post", explode)
    assert n.send("another") is True  # swallowed


def test_state_store_atomic_and_tradelog(tmp_path):
    s = StateStore(tmp_path / "sub" / "s.json")
    assert s.load() == {}
    s.save({"a": 1})
    assert s.load() == {"a": 1} and not list((tmp_path / "sub").glob("*.tmp"))
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(RuntimeError):
        StateStore(tmp_path / "bad.json").load()
