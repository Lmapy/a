"""Event-driven bar backtester driving the shared DecisionEngine (DESIGN 5.8)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ..config import Config, PhaseRules
from ..features.engineering import compute_atr
from ..risk.rules import RuleTracker
from ..strategy.engine import DecisionEngine
from ..types import (CloseAction, CloseAllAction, MarketPanel, OpenAction, PhaseStatus, Position,
                     PredictionSet, Side, SymbolBar, SymbolPrediction, Trade)
from ..utils import ensure_utc, get_logger

log = get_logger(__name__)

EQUITY_COLS = ["balance", "equity", "equity_low", "equity_high", "n_pos", "floor_daily", "floor_max"]


_OBS_EPS = pd.Timedelta(microseconds=1)

@dataclass
class BacktestResult:
    equity: pd.DataFrame  # index = bar close; EQUITY_COLS
    trades: list[Trade]
    status: PhaseStatus
    fail_reason: Optional[str]
    passed_at: Optional[pd.Timestamp]
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]
    initial_balance: float
    days_traded: int
    rules_state: dict = field(default_factory=dict)
    firm_tz: str = "UTC"
    reset_hour: int = 0
    symbols: list[str] = field(default_factory=list)

    def trades_df(self) -> pd.DataFrame:
        cols = ["symbol", "side", "qty", "entry_price", "exit_price", "opened_at", "closed_at",
                "gross_pnl", "fees", "funding", "pnl", "risk_amount", "r_multiple", "exit_reason", "tag", "id"]
        if not self.trades:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([t.to_dict() for t in self.trades])[cols]

    def summary(self) -> dict:
        from .report import summarize
        return summarize(self)


class Backtester:
    """Simulates fills for the decision core. ``run`` is re-entrant (fresh state each call).

    Conventions: a position that gaps through its stop/TP at the open exits at the open
    (stop gaps with stop slippage; TP gaps with market slippage); intrabar SL is checked
    before TP; a position opened at a bar's open skips the gap check for that bar.
    """

    def __init__(self, cfg: Config, panel: MarketPanel, preds: PredictionSet,
                 phase: Optional[PhaseRules] = None, mode: Optional[str] = None,
                 stop_on_pass: bool = True, stop_on_fail: bool = True) -> None:
        cfg = cfg.model_copy(deep=True)
        if mode is not None:
            cfg.risk.mode = mode  # type: ignore[assignment]
        self.cfg = cfg
        self.panel = panel
        self.mode = cfg.risk.mode
        self.phase = phase if phase is not None else cfg.phase_rules(self.mode)
        self.stop_on_pass, self.stop_on_fail = stop_on_pass, stop_on_fail
        self.delta = panel.bar_delta
        pa = preds.align_to(panel.index)
        ok = np.isfinite(pa.p_long).all(-1) & np.isfinite(pa.p_short).all(-1)
        self._ok = ok
        self._ok_any = ok.any(axis=1)
        self._pl = pa.p_long.astype(np.float64)
        self._ps = pa.p_short.astype(np.float64)
        self._rl = np.nan_to_num(pa.r_long.astype(np.float64))
        self._rs = np.nan_to_num(pa.r_short.astype(np.float64))
        self._atr = compute_atr(panel, cfg.labels.atr_period).tolist()
        self._O, self._H, self._L, self._C = (a.tolist() for a in (panel.open, panel.high, panel.low, panel.close))
        self._F = panel.funding.tolist()

    def pred_range(self) -> Optional[tuple[pd.Timestamp, pd.Timestamp]]:
        """(first, last) bar open time with any prediction, or None."""
        w = np.flatnonzero(self._ok_any)
        if len(w) == 0:
            return None
        return self.panel.index[int(w[0])], self.panel.index[int(w[-1])]

    # ------------------------------------------------------------------
    def run(self, start=None, end=None, initial_balance: Optional[float] = None) -> BacktestResult:
        cfg, panel, firm = self.cfg, self.panel, self.cfg.firm
        costs = cfg.costs
        slip, sslip, taker, maker = costs.slippage, costs.stop_slippage, costs.taker_fee, costs.maker_fee
        syms, A = panel.symbols, panel.A
        sym_index = {s: i for i, s in enumerate(syms)}
        idx, delta = panel.index, self.delta
        lo = 0 if start is None else int(idx.searchsorted(ensure_utc(start), "left"))
        hi = panel.T if end is None else int(idx.searchsorted(ensure_utc(end), "left"))
        if hi <= lo:
            raise ValueError("empty backtest range")
        init = float(initial_balance if initial_balance is not None else cfg.initial_balance)
        rules = RuleTracker(firm, self.phase, init, idx[lo])
        engine = DecisionEngine(cfg)
        O, Hh, L, C, F, ATR = self._O, self._H, self._L, self._C, self._F, self._atr

        balance = init
        positions: dict[str, Position] = {}
        trades: list[Trade] = []
        pending: list = []
        last_close = [float("nan")] * A
        rows: list[tuple] = []
        times: list[pd.Timestamp] = []
        counter = 0
        last_t = hi - 1

        def close_pos(pos: Position, price: float, fee_rate: float, ts, reason: str) -> None:
            nonlocal balance
            gross = pos.side.sign * (price - pos.entry_price) * pos.qty
            fee = fee_rate * abs(price) * pos.qty
            balance += gross - fee
            fees = pos.entry_fee + fee
            pnl = gross - fees - pos.funding_paid
            tr = Trade(pos.symbol, pos.side, pos.qty, pos.entry_price, price, pos.opened_at, ts, gross, fees,
                       pos.funding_paid, pnl, pos.risk_amount,
                       pnl / pos.risk_amount if pos.risk_amount > 0 else 0.0, reason, pos.tag, pos.id)
            trades.append(tr)
            del positions[pos.symbol]
            engine.on_trade_closed(tr)

        def mark(sym: str) -> float:
            v = last_close[sym_index[sym]]
            return v if v == v else positions[sym].entry_price

        def close_out(ts, reason: str) -> None:
            for p in list(positions.values()):
                close_pos(p, mark(p.symbol) * (1.0 - p.side.sign * slip), taker, ts, reason)

        for t in range(lo, hi):
            ts_open = idx[t]
            ts_close = ts_open + delta
            Ot, Ht, Lt, Ct, Ft = O[t], Hh[t], L[t], C[t], F[t]

            # 1. funding at the bar open
            if positions and costs.include_funding:
                for p in positions.values():
                    a = sym_index[p.symbol]
                    rate, op = Ft[a], Ot[a]
                    if rate and op == op:
                        pay = p.side.sign * p.qty * op * rate
                        balance -= pay
                        p.funding_paid += pay

            # 2. execute the previous decision at the open
            if pending:
                carry: list = []
                actions, pending = pending, []
                for act in actions:
                    if isinstance(act, CloseAllAction):
                        for p in list(positions.values()):
                            o = Ot[sym_index[p.symbol]]
                            if o == o:
                                close_pos(p, o * (1.0 - p.side.sign * slip), taker, ts_open, act.reason)
                            else:
                                carry.append(CloseAction(p.symbol, act.reason))
                    elif isinstance(act, CloseAction):
                        p = positions.get(act.symbol)
                        if p is not None:
                            o = Ot[sym_index[p.symbol]]
                            if o == o:
                                close_pos(p, o * (1.0 - p.side.sign * slip), taker, ts_open, act.reason)
                            else:
                                carry.append(act)
                    elif isinstance(act, OpenAction):
                        a = sym_index.get(act.symbol)
                        if a is None or act.symbol in positions or act.qty <= 0 or not (Ot[a] == Ot[a]):
                            continue
                        sign = act.side.sign
                        fill = Ot[a] * (1.0 + sign * slip)
                        stop = fill - sign * act.stop_distance
                        tp = None if act.tp_distance is None else fill + sign * act.tp_distance
                        fee = taker * fill * act.qty
                        balance -= fee
                        counter += 1
                        pos = Position(act.symbol, act.side, act.qty, fill, stop, tp, ts_open,
                                       act.stop_distance * act.qty, entry_fee=fee, id=f"bt{counter}", tag=act.tag)
                        positions[act.symbol] = pos
                        rules.record_trade_open(ts_open)
                        engine.on_position_opened(pos, ts_open)
                    # HaltAction needs no simulation: engine/guard already hold the halt state
                pending = carry

            # 3. intrabar triggers
            for p in list(positions.values()):
                a = sym_index[p.symbol]
                o = Ot[a]
                if not (o == o):
                    continue
                sign = p.side.sign
                if p.opened_at != ts_open:  # gap logic only for positions carried over from earlier bars
                    if sign * (o - p.stop_price) <= 0:
                        close_pos(p, o * (1.0 - sign * (slip + sslip)), taker, ts_open, "sl")
                        continue
                    if p.tp_price is not None and sign * (o - p.tp_price) >= 0:
                        close_pos(p, o * (1.0 - sign * slip), taker, ts_open, "tp")
                        continue
                if (Lt[a] <= p.stop_price) if sign > 0 else (Ht[a] >= p.stop_price):
                    close_pos(p, p.stop_price * (1.0 - sign * (slip + sslip)), taker, ts_close, "sl")
                elif p.tp_price is not None and ((Ht[a] >= p.tp_price) if sign > 0 else (Lt[a] <= p.tp_price)):
                    if costs.tp_is_maker:
                        close_pos(p, p.tp_price, maker, ts_close, "tp")
                    else:
                        close_pos(p, p.tp_price * (1.0 - sign * slip), taker, ts_close, "tp")

            # 4. equity at the close, extremes from bar high/low
            for a in range(A):
                c = Ct[a]
                if c == c:
                    last_close[a] = c
            equity = eq_lo = eq_hi = balance
            for p in positions.values():
                a = sym_index[p.symbol]
                u = p.unrealized(mark(p.symbol))
                equity += u
                if Ct[a] == Ct[a]:
                    adverse, favour = (Lt[a], Ht[a]) if p.side is Side.LONG else (Ht[a], Lt[a])
                    eq_lo += p.unrealized(adverse)
                    eq_hi += p.unrealized(favour)
                else:
                    eq_lo += u
                    eq_hi += u
            eq_lo, eq_hi = min(eq_lo, equity), max(eq_hi, equity)

            # 5. firm rules
            # Observations are stamped 1 us before the bar close: the bar's activity belongs
            # to the firm-day it happened in, and a bar closing exactly at the daily reset
            # leaves its closing equity as the next day's starting reference (as firms do).
            ts_obs = ts_close - _OBS_EPS
            status = rules.update(ts_obs, balance, equity, eq_lo, eq_hi)
            if status is PhaseStatus.FAILED and self.stop_on_fail:
                close_out(ts_close, "failed")
                rows.append((balance, balance, min(balance, eq_lo), max(balance, eq_hi), 0,
                             rules.daily_floor(), rules.max_floor()))
                times.append(ts_close)
                last_t = t
                break

            # 6. decision for the next open
            for p in positions.values():
                p.bars_held += 1
            if t < hi - 1:
                at = ATR[t]
                bars = {syms[a]: SymbolBar(Ct[a], at[a]) for a in range(A) if Ct[a] == Ct[a]}
                preds: dict[str, SymbolPrediction] = {}
                if self._ok_any[t]:
                    for a in np.flatnonzero(self._ok[t]):
                        preds[syms[a]] = SymbolPrediction(self._pl[t, a], self._ps[t, a],
                                                          float(self._rl[t, a]), float(self._rs[t, a]))
                acts = engine.on_bar(ts_obs, bars, preds, balance, equity, list(positions.values()), rules)
                if acts:
                    pending = [*pending, *acts]
            rows.append((balance, equity, eq_lo, eq_hi, len(positions), rules.daily_floor(), rules.max_floor()))
            times.append(ts_close)

            # 7. pass / end of range
            passed = status is PhaseStatus.PASSED and self.stop_on_pass
            if passed or t == hi - 1:
                if positions:
                    close_out(ts_close, "target" if passed else "end")
                    r = rows[-1]
                    rows[-1] = (balance, balance, min(r[2], balance), max(r[3], balance), 0, r[5], r[6])
                last_t = t
                break

        eq_df = pd.DataFrame(rows, index=pd.DatetimeIndex(times), columns=EQUITY_COLS)
        eq_df.index.name = "ts"
        return BacktestResult(
            equity=eq_df, trades=trades, status=rules.status, fail_reason=rules.fail_reason,
            passed_at=None if rules.passed_at is None else rules.passed_at + _OBS_EPS, start=idx[lo], end=idx[last_t] + delta, initial_balance=init,
            days_traded=rules.days_traded, rules_state=rules.to_dict(), firm_tz=firm.timezone,
            reset_hour=firm.reset_hour, symbols=list(syms))
