"""LiveTrader: drives the shared decision core against a Broker (live, paper or signals-only)."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from ..config import Config
from ..features.engineering import compute_atr
from ..risk.rules import RuleTracker
from ..strategy.engine import DecisionEngine
from ..types import (CloseAction, CloseAllAction, HaltAction, MarketPanel, OpenAction, PhaseStatus, Position,
                     Side, SymbolBar, Trade)
from ..utils import ensure_utc, floor_to_bar, get_logger, timeframe_to_timedelta, utc_now
from .broker import Broker
from .notify import Notifier
from .state import StateStore, TradeLog

log = get_logger(__name__)

PROTECT_EVERY_SEC = 60.0
PERSIST_HEARTBEAT_SEC = 60.0
DATA_RETRY_SEC = 5.0
STATE_VERSION = 1


class ConfigMismatchError(RuntimeError):
    """The live config disagrees with what the model was trained for."""


def exit_reason_for(reason: str) -> str:
    """Map engine / guard reason strings onto ``Trade.exit_reason`` values."""
    if reason in ("time", "flip", "target", "tp", "sl", "manual", "end", "failed", "guard"):
        return reason
    if reason == "passed":
        return "target"
    if reason.startswith("failed"):
        return "failed"
    return "guard"  # guard_*, rules_failed, halted, weekend, unprotected, shutdown ...


def _fmt(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.6g}"


class LiveTrader:
    def __init__(self, cfg: Config, broker: Broker, predictor, feed: Callable[[], MarketPanel],
                 notifier: Notifier, store: StateStore, trade_log: TradeLog,
                 clock: Callable[[], pd.Timestamp] = utc_now, signals_only: bool = False,
                 initial_balance: Optional[float] = None, mode: str = "live",
                 sleep: Callable[[float], None] = time.sleep,
                 fine_feed: Optional[Callable[[], MarketPanel]] = None) -> None:
        self.cfg, self.broker, self.predictor, self.feed = cfg, broker, predictor, feed
        self.fine_feed = fine_feed
        self.notifier, self.store, self.trade_log, self.clock = notifier, store, trade_log, clock
        self.signals_only, self.mode, self._sleep = signals_only, mode, sleep
        self.xc = cfg.execution
        self._check_model(cfg, predictor)
        self.symbols: list[str] = list(predictor.symbols)
        self.delta = timeframe_to_timedelta(cfg.data.timeframe)
        self.max_lag = pd.Timedelta(seconds=max(300, 5 * self.xc.bar_delay_sec))

        self.engine = DecisionEngine(cfg)
        self.book: dict[str, Position] = {}
        self.last_bar: Optional[pd.Timestamp] = None
        self.stopped: Optional[str] = None
        self.last_atr: dict[str, float] = {}
        self.last: dict = {}
        self._timers: dict[str, pd.Timestamp] = {}
        self._persisted_at: Optional[float] = None
        self._next_bar_try: Optional[pd.Timestamp] = None

        phase = cfg.phase_rules()
        st = store.load()
        if st.get("rules"):
            self.rules = RuleTracker.from_dict(cfg.firm, phase, st["rules"])
            self.engine.load_state_dict(st.get("engine", {}))
            self.book = {s: Position.from_dict(d) for s, d in st.get("book", {}).items()}
            self.last_bar = ensure_utc(st["last_bar"]) if st.get("last_bar") else None
            self.stopped = st.get("stopped")
            self.last_atr = {k: float(v) for k, v in st.get("last_atr", {}).items()}
            self.last = st.get("last", {})
            log.info("resumed state from %s (%d open positions)", store.path, len(self.book))
        else:
            ib = float(initial_balance if initial_balance is not None else cfg.initial_balance)
            self.rules = RuleTracker(cfg.firm, phase, ib, clock())
            self._persist()

    # ------------------------------------------------------------------ checks
    @staticmethod
    def _check_model(cfg: Config, predictor) -> None:
        if predictor.label_cfg != cfg.labels:
            raise ConfigMismatchError(
                "cfg.labels differs from the model's training label config - refusing to trade.\n"
                f"  config: {cfg.labels.model_dump()}\n  model : {predictor.label_cfg.model_dump()}")
        if getattr(predictor, "timeframe", cfg.data.timeframe) != cfg.data.timeframe:
            raise ConfigMismatchError(
                f"timeframe mismatch: config {cfg.data.timeframe} vs model {predictor.timeframe}")

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return {
            "version": STATE_VERSION, "mode": self.mode, "account": self.xc.account_name,
            "rules": self.rules.to_dict(), "engine": self.engine.state_dict(),
            "book": {s: p.to_dict() for s, p in self.book.items()},
            "last_bar": None if self.last_bar is None else self.last_bar.isoformat(),
            "stopped": self.stopped, "last_atr": self.last_atr, "last": self.last,
            "symbols": self.symbols,
        }

    def _persist(self) -> None:
        self.store.save(self.state_dict())
        self._persisted_at = time.monotonic()

    def _persist_if_due(self) -> None:
        if self._persisted_at is None or time.monotonic() - self._persisted_at >= PERSIST_HEARTBEAT_SEC:
            self._persist()

    # ------------------------------------------------------------------ main loop
    def start(self) -> None:
        self.broker.setup(self.symbols, self.xc.leverage, self.xc.margin_mode)
        who = "SIGNALS-ONLY" if self.signals_only else self.mode.upper()
        self.notifier.send(
            f"PropFormer started [{who}] account={self.xc.account_name} firm={self.cfg.firm.name} "
            f"phase={self.rules.phase.name} symbols={len(self.symbols)} tf={self.cfg.data.timeframe}"
            + (f" - STOPPED ({self.stopped})" if self.stopped else ""))

    def run_forever(self) -> None:
        self.start()
        errors = 0
        try:
            while not self.stopped:
                try:
                    self.step(self.clock())
                    errors = 0
                except KeyboardInterrupt:
                    raise
                except Exception as e:  # noqa: BLE001
                    errors += 1
                    log.exception("step failed")
                    lvl = "critical" if errors >= 12 else "error"
                    self.notifier.send(
                        f"step error x{errors}: {type(e).__name__}: {str(e)[:200]}"
                        + (" - exchange-side stops remain active" if errors >= 12 else ""), lvl)
                    self._sleep(min(30.0, 1.0 * errors))
                self._sleep(min(1.0, float(self.xc.guard_interval_sec)))
        except KeyboardInterrupt:
            self.notifier.send("PropFormer stopped by user", "warning")
        finally:
            if self.xc.flatten_on_exit and not self.stopped:
                try:
                    self.flatten(self.clock(), "shutdown")
                except Exception:  # noqa: BLE001
                    log.exception("flatten on exit failed")
            self._persist()
        if self.stopped:
            self.notifier.send(f"trading stopped: {self.stopped}", "warning")

    def _due(self, name: str, now: pd.Timestamp, every: float) -> bool:
        last = self._timers.get(name)
        if last is None or (now - last).total_seconds() >= every:
            self._timers[name] = now
            return True
        return False

    def step(self, now) -> None:
        """One scheduler pass at wall-clock ``now`` (idempotent; call as often as you like)."""
        now = ensure_utc(now)
        if self.stopped:
            return
        if self._due("guard", now, float(self.xc.guard_interval_sec)):
            self._guard_tick(now)
        if self.stopped:
            return
        if self._due("protect", now, PROTECT_EVERY_SEC):
            self._protect(now)
        self._maybe_bar_cycle(now)

    # ------------------------------------------------------------------ guard tick
    def _guard_tick(self, now: pd.Timestamp) -> None:
        self.broker.sync()
        balance, equity = self.broker.balance_equity()
        bpos = {s: p for s, p in self.broker.positions().items() if s in self.symbols}
        self._reconcile(now, bpos)
        status = self.rules.update(now, balance, equity)
        self.last = {"ts": now.isoformat(), "balance": balance, "equity": equity, "n_pos": len(self.book)}
        if status is not PhaseStatus.ACTIVE:
            self._terminal(now, status)
            return
        acts = self.engine.guard.check(now, equity, self.rules)
        if acts:
            self._execute(now, acts)
        self._persist_if_due()

    def _terminal(self, now: pd.Timestamp, status: PhaseStatus) -> None:
        passed = status is PhaseStatus.PASSED
        reason = "passed" if passed else f"failed:{self.rules.fail_reason}"
        self.engine.guard.halt(reason, None)
        self.flatten(now, reason)
        self.stopped = reason
        bal = self.last.get("balance", 0.0)
        self.notifier.send(
            f"PHASE {'PASSED' if passed else 'FAILED'} ({reason}) balance={bal:.2f} "
            f"trading days={self.rules.days_traded}. All positions flattened; trading stopped.",
            "info" if passed else "critical")
        self._persist()

    # ------------------------------------------------------------------ reconciliation
    def _reconcile(self, now: pd.Timestamp, bpos: dict) -> None:
        changed = False
        for sym, pos in list(self.book.items()):
            bp = bpos.get(sym)
            if bp is not None and bp.side is pos.side:
                if abs(bp.qty - pos.qty) > 0.01 * pos.qty:
                    self.notifier.send(f"{sym}: exchange qty {bp.qty:g} != book qty {pos.qty:g}; using exchange", "warning")
                    pos.qty = bp.qty
                    pos.risk_amount = abs(pos.entry_price - pos.stop_price) * pos.qty
                    changed = True
                continue
            # position vanished (stop / TP / liquidation / manual close) -> record the trade
            since = pos.opened_at - pd.Timedelta(seconds=5)
            ex = None
            try:
                ex = self.broker.realized_exit(sym, since, pos.side)
            except Exception as e:  # noqa: BLE001
                log.warning("realized_exit(%s) failed: %s", sym, e)
            if ex is None:
                try:
                    px = self.broker.last_prices([sym]).get(sym, pos.entry_price)
                except Exception:  # noqa: BLE001
                    px = pos.entry_price
                ex = (px, self.cfg.costs.taker_fee * px * pos.qty)
            price, fee = ex
            reason = self._infer_exit(pos, price)
            trade = self._make_trade(pos, price, fee, now, reason, pos.qty)
            self._record_trade(trade, "EXCHANGE EXIT")
            changed = True
        for sym, bp in bpos.items():
            if sym not in self.book:
                changed |= self._adopt(now, bp)
        if changed:
            self._persist()

    @staticmethod
    def _infer_exit(pos: Position, price: float) -> str:
        sd = abs(pos.entry_price - pos.stop_price) or 1e-12
        sign = pos.side.sign
        if sign * (price - pos.stop_price) <= 0.25 * sd:
            return "sl"
        if pos.tp_price is not None and sign * (price - pos.tp_price) >= -0.25 * sd:
            return "tp"
        return "manual"

    def _adopt(self, now: pd.Timestamp, bp) -> bool:
        sym = bp.symbol
        stop, tp = bp.stop_price, bp.tp_price
        if stop is None:
            atr = self.last_atr.get(sym)
            if atr and math.isfinite(atr) and atr > 0:
                stop = bp.entry_price - bp.side.sign * self.cfg.labels.sl_atr_mult * atr
                tp = tp if tp is not None else bp.entry_price + bp.side.sign * self.cfg.labels.tp_atr_mult * atr
                ok = False
                try:
                    ok = self.broker.ensure_protection(sym, bp.side, bp.qty, stop, tp)
                except Exception as e:  # noqa: BLE001
                    log.warning("adopt ensure_protection(%s): %s", sym, e)
                if not ok:
                    stop = None
            if stop is None:
                self.notifier.send(f"UNKNOWN unprotected position {sym} {bp.side.value} {bp.qty:g}: closing it", "critical")
                res = self.broker.close_position(sym)
                if not res.ok:
                    self.notifier.send(f"could not close unknown position {sym}: {res.message}", "critical")
                return False
        pos = Position(sym, bp.side, bp.qty, bp.entry_price, float(stop), tp, now,
                       abs(bp.entry_price - stop) * bp.qty, id="adopted")
        self.book[sym] = pos
        self.notifier.send(f"ADOPTED unknown position {sym} {bp.side.value} qty={bp.qty:g} entry={bp.entry_price:g} "
                           f"stop={stop:g} - not opened by this process", "warning")
        return True

    # ------------------------------------------------------------------ protection
    def _protect(self, now: pd.Timestamp) -> None:
        for sym, pos in list(self.book.items()):
            try:
                ok = self.broker.ensure_protection(sym, pos.side, pos.qty, pos.stop_price, pos.tp_price)
            except Exception as e:  # noqa: BLE001
                log.warning("ensure_protection(%s) error: %s", sym, e)
                continue
            if not ok:
                self.notifier.send(f"{sym}: stop could not be (re)placed - closing position", "critical")
                self._close(now, sym, "unprotected")

    # ------------------------------------------------------------------ bar cycle
    def _maybe_bar_cycle(self, now: pd.Timestamp) -> None:
        bar_close = floor_to_bar(now, self.cfg.data.timeframe)
        if self.last_bar is not None and bar_close <= self.last_bar:
            return
        if now < bar_close + pd.Timedelta(seconds=self.xc.bar_delay_sec):
            return
        if now - bar_close > self.max_lag:
            log.info("bar %s is stale (now %s); waiting for the next bar", bar_close, now)
            self.last_bar = bar_close
            self._persist()
            return
        if self._next_bar_try is not None and now < self._next_bar_try:
            return
        try:
            panel = self.feed()
        except Exception as e:  # noqa: BLE001
            log.warning("feed failed: %s: %s", type(e).__name__, str(e)[:150])
            self._next_bar_try = now + pd.Timedelta(seconds=DATA_RETRY_SEC)
            return
        if panel.T == 0 or panel.index[-1] + self.delta < bar_close:
            log.info("bar %s not available yet (latest %s)", bar_close, panel.index[-1] if panel.T else None)
            self._next_bar_try = now + pd.Timedelta(seconds=DATA_RETRY_SEC)
            return
        self._next_bar_try = None
        try:
            self._bar_cycle(now, bar_close, panel)
        except Exception as e:  # noqa: BLE001
            log.exception("bar cycle failed")
            self.notifier.send(f"bar {bar_close} skipped: {type(e).__name__}: {str(e)[:200]}", "error")
        self.last_bar = bar_close
        self._persist()

    def _bar_cycle(self, now: pd.Timestamp, bar_close: pd.Timestamp, panel: MarketPanel) -> None:
        atr = compute_atr(panel, self.cfg.labels.atr_period)[-1]
        bars: dict[str, SymbolBar] = {}
        for j, s in enumerate(panel.symbols):
            c, a = panel.close[-1, j], atr[j]
            if math.isfinite(c) and math.isfinite(a) and a > 0 and c > 0:
                bars[s] = SymbolBar(float(c), float(a))
                self.last_atr[s] = float(a)
        if getattr(self.predictor, "uses_map", False) and self.fine_feed is not None:
            try:
                fine = self.fine_feed()
            except Exception as e:  # noqa: BLE001
                log.warning("fine feed failed (%s: %s); map falls back to main bars", type(e).__name__, str(e)[:150])
                fine = None
            preds = self.predictor.predict_last(panel, fine)
        else:
            preds = self.predictor.predict_last(panel)
        self._guard_tick(now)  # fresh balance / reconciliation / rules right before deciding
        if self.stopped:
            return
        for p in self.book.values():
            p.bars_held = max(0, int(round((bar_close - floor_to_bar(p.opened_at, self.cfg.data.timeframe)) / self.delta)))
        acts = self.engine.on_bar(bar_close, bars, preds, self.last["balance"], self.last["equity"],
                                  list(self.book.values()), self.rules)
        log.info("bar %s: %d predictions, %d actions", bar_close, len(preds), len(acts))
        self._execute(now, acts)

    # ------------------------------------------------------------------ execution
    def _execute(self, now: pd.Timestamp, actions) -> None:
        for a in actions:
            if isinstance(a, CloseAllAction):
                self.flatten(now, a.reason)
            elif isinstance(a, CloseAction):
                self._close(now, a.symbol, a.reason)
            elif isinstance(a, HaltAction):
                until = "manual reset" if a.until is None else f"until {a.until:%Y-%m-%d %H:%M} UTC"
                self.notifier.send(f"TRADING HALTED: {a.reason} ({until})", "warning")
            elif isinstance(a, OpenAction):
                self._open(now, a)
        self._persist()

    def flatten(self, now: pd.Timestamp, reason: str) -> None:
        for sym in list(self.book):
            self._close(now, sym, reason)
        # anything the broker still holds in our universe (e.g. adoption pending) is closed too
        try:
            for sym in [s for s in self.broker.positions() if s in self.symbols and s not in self.book]:
                res = self.broker.close_position(sym)
                self.notifier.send(f"flatten: closed untracked {sym} ({res.message})", "warning")
        except Exception as e:  # noqa: BLE001
            log.warning("flatten sweep failed: %s", e)

    def _close(self, now: pd.Timestamp, sym: str, reason: str) -> None:
        pos = self.book.get(sym)
        if pos is None:
            return
        if self.signals_only:
            self.notifier.send(f"SIGNAL - CLOSE {pos.side.value.upper()} {sym} qty {pos.qty:g} at market ({reason})")
        res = self.broker.close_position(sym)
        if not res.ok:
            lvl = "critical" if res.message.startswith("CRITICAL") else "warning"
            self.notifier.send(f"close {sym} ({reason}) not executed: {res.message}", lvl)
            return  # the next tick's reconciliation records it if it was already closed
        trade = self._make_trade(pos, res.avg_price, res.fee, now, exit_reason_for(reason), res.qty or pos.qty)
        self._record_trade(trade, f"CLOSED ({reason})")
        self._persist()

    def _open(self, now: pd.Timestamp, a: OpenAction) -> None:
        sym = a.symbol
        if sym in self.book or self.engine.guard.is_halted(now):
            return
        qty = self.broker.normalize_qty(sym, a.qty)
        if qty <= 0:
            log.info("skip %s: qty %g below exchange minimum", sym, a.qty)
            return
        label = a.side.value.upper()
        if self.signals_only:
            self.notifier.send(
                f"SIGNAL - OPEN {label} {sym} MARKET qty {qty:g} | stop {_fmt(a.stop_price)} (dist {a.stop_distance:.6g}) "
                f"| TP {_fmt(a.tp_price)} (dist {_fmt(a.tp_distance)}) | risk {a.risk_amount:.2f}"
                + (f" | EV {a.intent.ev_r:.2f}R" if a.intent else ""))
        res = self.broker.open_position(sym, a.side, qty, a.stop_distance, a.tp_distance)
        if not res.ok:
            lvl = "critical" if res.message.startswith("CRITICAL") else "error"
            self.notifier.send(f"OPEN {label} {sym} failed: {res.message}", lvl)
            return
        sign = a.side.sign
        stop = res.stop_price if res.stop_price is not None else res.avg_price - sign * a.stop_distance
        tp = res.tp_price if res.tp_price is not None else (
            None if a.tp_distance is None else res.avg_price + sign * a.tp_distance)
        pos = Position(sym, a.side, res.qty or qty, res.avg_price, stop, tp, now,
                       a.stop_distance * (res.qty or qty), entry_fee=res.fee, id=res.order_id, tag=a.tag)
        self.book[sym] = pos
        self.rules.record_trade_open(now)
        self.engine.on_position_opened(pos, now)
        self._persist()
        if not self.signals_only:
            self.notifier.send(
                f"OPENED {label} {sym} qty {pos.qty:g} @ {pos.entry_price:.6g} | stop {_fmt(stop)} | TP {_fmt(tp)} "
                f"| risk {pos.risk_amount:.2f}" + (" [micro]" if a.tag == "micro" else ""))

    # ------------------------------------------------------------------ trades
    @staticmethod
    def _make_trade(pos: Position, exit_price: float, exit_fee: float, now: pd.Timestamp, reason: str,
                    qty: float) -> Trade:
        gross = pos.side.sign * (exit_price - pos.entry_price) * qty
        fees = pos.entry_fee + exit_fee
        pnl = gross - fees - pos.funding_paid
        r = pnl / pos.risk_amount if pos.risk_amount > 0 else 0.0
        return Trade(pos.symbol, pos.side, qty, pos.entry_price, exit_price, pos.opened_at, now, gross, fees,
                     pos.funding_paid, pnl, pos.risk_amount, r, reason, pos.tag, pos.id)

    def _record_trade(self, t: Trade, headline: str) -> None:
        self.book.pop(t.symbol, None)
        self.engine.on_trade_closed(t)
        try:
            self.trade_log.append(t)
        except Exception as e:  # noqa: BLE001
            log.error("trade log write failed: %s", e)
        self.notifier.send(
            f"{headline}: {t.side.value.upper()} {t.symbol} qty {t.qty:g} {t.entry_price:.6g} -> {t.exit_price:.6g} "
            f"[{t.exit_reason}] pnl {t.pnl:+.2f} ({t.r_multiple:+.2f}R)",
            "warning" if t.exit_reason == "sl" and headline.startswith("EXCHANGE") else "info")


def state_paths(cfg: Config, mode: str) -> tuple[Path, Path, Path]:
    """(trader state json, trades csv, paper-broker json) for ``mode`` in {live, paper, signals}."""
    d, a = Path(cfg.execution.state_dir), cfg.execution.account_name
    return d / f"{a}_{mode}.json", d / f"{a}_{mode}_trades.csv", d / f"{a}_{mode}_broker.json"
