"""Firm-rule state machine (daily loss, max loss, target, min days, time limit)."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from ..config import FirmRules, PhaseRules
from ..types import PhaseStatus
from ..utils import ensure_utc, firm_day_key


class RuleTracker:
    """Tracks one challenge phase (or funded stage) against the firm's rules.

    The executor calls :meth:`update` once per bar close (and the live guard on
    every tick) *before* the decision engine runs.
    """

    def __init__(self, firm: FirmRules, phase: PhaseRules, initial_balance: float, start_ts) -> None:
        self.firm = firm
        self.phase = phase
        self.initial = float(initial_balance)
        self.start_ts = ensure_utc(start_ts)
        self._status = PhaseStatus.ACTIVE
        self._fail_reason: Optional[str] = None
        self.day_key = self._key(self.start_ts)
        self.start_day_key = self.day_key
        self.day_start_balance = self.initial
        self.day_start_equity = self.initial
        self.hwm = self.initial
        self.last_balance = self.initial
        self.last_equity = self.initial
        self.trading_days: set[str] = set()
        self.passed_at: Optional[pd.Timestamp] = None
        self.failed_at: Optional[pd.Timestamp] = None
        self.last_ts: pd.Timestamp = self.start_ts

    # ------------------------------------------------------------------ helpers
    def _key(self, ts) -> str:
        return firm_day_key(ts, self.firm.timezone, self.firm.reset_hour)

    @property
    def status(self) -> PhaseStatus:
        return self._status

    @property
    def fail_reason(self) -> Optional[str]:
        return self._fail_reason

    @property
    def initial_balance(self) -> float:
        return self.initial

    @property
    def days_traded(self) -> int:
        return len(self.trading_days)

    def calendar_days(self, ts) -> int:
        """Firm-days elapsed since start, inclusive (start day == 1)."""
        d0 = pd.Timestamp(self.start_day_key)
        d1 = pd.Timestamp(self._key(ts))
        return int((d1 - d0).days) + 1

    def record_trade_open(self, ts) -> None:
        self.trading_days.add(self._key(ts))

    # ------------------------------------------------------------------ levels
    def day_reference(self) -> float:
        ref = self.phase.daily_loss_reference
        if ref == "balance":
            return self.day_start_balance
        if ref == "equity":
            return self.day_start_equity
        return max(self.day_start_balance, self.day_start_equity)

    def daily_floor(self) -> float:
        ref = self.day_reference()
        base = self.initial if self.phase.daily_loss_basis == "initial" else ref
        return ref - self.phase.daily_loss_pct / 100.0 * base

    def max_loss_amount(self) -> float:
        base = self.hwm if self.phase.max_loss_basis == "peak" else self.initial
        return base * self.phase.max_loss_pct / 100.0

    def max_floor(self) -> float:
        p = self.phase
        if p.max_loss_type == "static":
            return self.initial - self.initial * p.max_loss_pct / 100.0
        if p.max_loss_basis == "peak":
            fl = self.hwm * (1.0 - p.max_loss_pct / 100.0)
        else:
            fl = self.hwm - self.initial * p.max_loss_pct / 100.0
        if p.trailing_lock_at_initial:
            fl = min(fl, self.initial)
        return fl

    def floor(self) -> float:
        return max(self.daily_floor(), self.max_floor())

    def target_equity(self) -> Optional[float]:
        t = self.phase.profit_target_pct
        return None if t is None else self.initial + self.initial * t / 100.0

    # ------------------------------------------------------------------ update
    def update(self, ts, balance: float, equity: float, equity_low: Optional[float] = None,
               equity_high: Optional[float] = None) -> PhaseStatus:
        if self._status is not PhaseStatus.ACTIVE:
            return self._status
        ts = ensure_utc(ts)
        key = self._key(ts)
        if key != self.day_key:
            self.day_start_balance = self.last_balance
            self.day_start_equity = self.last_equity
            if self.phase.max_loss_type == "trailing_eod":
                self.hwm = max(self.hwm, self.last_equity)
            self.day_key = key
        if self.phase.max_loss_type == "trailing_intraday":
            hi = equity if equity_high is None else max(equity_high, equity)
            self.hwm = max(self.hwm, hi)
        low = equity if equity_low is None else min(equity_low, equity)
        if low <= self.daily_floor():
            self._fail("daily_loss", ts)
        elif low <= self.max_floor():
            self._fail("max_loss", ts)
        elif (self.phase.max_calendar_days is not None
              and self.calendar_days(ts) > self.phase.max_calendar_days):
            self._fail("time_limit", ts)
        else:
            tgt = self.target_equity()
            if (tgt is not None and min(balance, equity) >= tgt
                    and self.days_traded >= self.phase.min_trading_days):
                self._status = PhaseStatus.PASSED
                self.passed_at = ts
        self.last_balance = float(balance)
        self.last_equity = float(equity)
        self.last_ts = ts
        return self._status

    def _fail(self, reason: str, ts) -> None:
        self._status = PhaseStatus.FAILED
        self._fail_reason = reason
        self.failed_at = ts

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        iso = lambda t: None if t is None else t.isoformat()  # noqa: E731
        return {
            "status": self._status.value, "fail_reason": self._fail_reason,
            "initial": self.initial, "start_ts": iso(self.start_ts), "day_key": self.day_key,
            "start_day_key": self.start_day_key,
            "day_start_balance": self.day_start_balance, "day_start_equity": self.day_start_equity,
            "hwm": self.hwm, "last_balance": self.last_balance, "last_equity": self.last_equity,
            "trading_days": sorted(self.trading_days), "passed_at": iso(self.passed_at),
            "failed_at": iso(self.failed_at), "last_ts": iso(self.last_ts),
        }

    @classmethod
    def from_dict(cls, firm: FirmRules, phase: PhaseRules, d: dict) -> "RuleTracker":
        t = cls(firm, phase, d["initial"], d["start_ts"])
        t._status = PhaseStatus(d["status"])
        t._fail_reason = d.get("fail_reason")
        t.day_key = d["day_key"]
        t.start_day_key = d.get("start_day_key", t.start_day_key)
        t.day_start_balance = float(d["day_start_balance"])
        t.day_start_equity = float(d["day_start_equity"])
        t.hwm = float(d["hwm"])
        t.last_balance = float(d["last_balance"])
        t.last_equity = float(d["last_equity"])
        t.trading_days = set(d.get("trading_days", []))
        t.passed_at = ensure_utc(d["passed_at"]) if d.get("passed_at") else None
        t.failed_at = ensure_utc(d["failed_at"]) if d.get("failed_at") else None
        t.last_ts = ensure_utc(d["last_ts"]) if d.get("last_ts") else t.start_ts
        return t
