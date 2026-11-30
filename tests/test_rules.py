import json

import pandas as pd
import pytest

from propformer.config import FirmRules, PhaseRules
from propformer.risk.rules import RuleTracker
from propformer.types import PhaseStatus

T0 = pd.Timestamp("2024-03-04 00:00", tz="UTC")
H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)


def mk(phase_kw=None, firm_kw=None, init=100_000.0, start=T0):
    firm = FirmRules(**(firm_kw or {}))
    phase = PhaseRules(**{"profit_target_pct": 10.0, "daily_loss_pct": 5.0, "max_loss_pct": 10.0,
                          **(phase_kw or {})})
    return RuleTracker(firm, phase, init, start), phase


@pytest.mark.parametrize("basis,ref,exp_floor", [
    ("initial", "balance", 101_000 - 5_000),
    ("initial", "equity", 99_000 - 5_000),
    ("initial", "max_balance_equity", 101_000 - 5_000),
    ("day_start", "balance", 101_000 * 0.95),
    ("day_start", "equity", 99_000 * 0.95),
    ("day_start", "max_balance_equity", 101_000 * 0.95),
])
def test_daily_basis_reference(basis, ref, exp_floor):
    r, _ = mk(dict(daily_loss_basis=basis, daily_loss_reference=ref))
    r.update(T0 + 23 * H, 101_000, 99_000)
    r.update(T0 + 24 * H, 101_000, 99_000)  # rollover: day start = last observation
    assert r.day_start_balance == 101_000 and r.day_start_equity == 99_000
    assert r.daily_floor() == pytest.approx(exp_floor)


def test_daily_floor_breach_and_rollover_uses_last_obs():
    r, _ = mk()
    r.update(T0 + 10 * H, 100_000, 100_000)
    assert r.daily_floor() == 95_000
    r.update(T0 + 23 * H, 103_000, 103_000)
    r.update(T0 + 24 * H, 103_000, 102_000)
    assert r.day_start_balance == 103_000 and r.day_start_equity == 103_000
    assert r.daily_floor() == 98_000  # ref 103k - 5% of INITIAL
    assert r.update(T0 + 25 * H, 103_000, 98_001) == PhaseStatus.ACTIVE
    assert r.update(T0 + 26 * H, 103_000, 98_000) == PhaseStatus.FAILED
    assert r.fail_reason == "daily_loss"
    # terminal
    assert r.update(T0 + 27 * H, 1e6, 1e6) == PhaseStatus.FAILED


def test_static_floor():
    r, _ = mk(dict(max_loss_type="static", daily_loss_pct=50, profit_target_pct=None))
    r.update(T0 + H, 120_000, 120_000)
    assert r.max_floor() == 90_000 and r.max_loss_amount() == 10_000
    assert r.update(T0 + 2 * H, 90_001, 90_001) == PhaseStatus.ACTIVE
    r.update(T0 + 3 * H, 90_000, 90_000)
    assert r.fail_reason == "max_loss"


def test_trailing_intraday_and_lock():
    r, _ = mk(dict(max_loss_type="trailing_intraday", daily_loss_pct=50, profit_target_pct=None))
    assert r.max_floor() == 90_000
    r.update(T0 + H, 104_000, 104_000, equity_high=105_000)
    assert r.hwm == 105_000 and r.max_floor() == 95_000
    r.update(T0 + 2 * H, 120_000, 120_000)
    assert r.max_floor() == 100_000  # locked at initial
    r2, _ = mk(dict(max_loss_type="trailing_intraday", trailing_lock_at_initial=False,
                    daily_loss_pct=50, profit_target_pct=None))
    r2.update(T0 + H, 120_000, 120_000)
    assert r2.max_floor() == 110_000


def test_trailing_eod_moves_only_at_rollover():
    r, _ = mk(dict(max_loss_type="trailing_eod", trailing_lock_at_initial=False, daily_loss_pct=50,
                   profit_target_pct=None))
    r.update(T0 + 5 * H, 108_000, 108_000)
    assert r.max_floor() == 90_000
    r.update(T0 + 23 * H, 108_000, 108_000)
    assert r.max_floor() == 90_000
    r.update(T0 + 24 * H, 108_000, 107_000)
    assert r.hwm == 108_000 and r.max_floor() == 98_000


def test_peak_basis():
    r, _ = mk(dict(max_loss_type="trailing_intraday", max_loss_basis="peak",
                   trailing_lock_at_initial=False, daily_loss_pct=50, profit_target_pct=None))
    r.update(T0 + H, 120_000, 120_000)
    assert r.max_loss_amount() == pytest.approx(12_000)
    assert r.max_floor() == pytest.approx(108_000)
    r.update(T0 + 2 * H, 108_001, 108_001)
    assert r.status == PhaseStatus.ACTIVE
    r.update(T0 + 3 * H, 108_000, 108_000)
    assert r.status == PhaseStatus.FAILED


def test_pass_needs_min_days():
    r, _ = mk(dict(min_trading_days=2))
    assert r.update(T0 + H, 110_500, 110_500) == PhaseStatus.ACTIVE
    r.record_trade_open(T0 + H)
    r.update(T0 + 2 * H, 110_500, 110_500)
    assert r.status == PhaseStatus.ACTIVE and r.days_traded == 1
    r.record_trade_open(T0 + D + H)
    r.record_trade_open(T0 + D + 2 * H)
    assert r.days_traded == 2
    # balance below target (unrealised profit only) -> no pass
    r.update(T0 + D + 3 * H, 100_000, 111_000)
    assert r.status == PhaseStatus.ACTIVE
    r.update(T0 + D + 4 * H, 110_000, 110_000)
    assert r.status == PhaseStatus.PASSED and r.passed_at == T0 + D + 4 * H


def test_time_limit():
    r, _ = mk(dict(max_calendar_days=3))
    r.update(T0 + 2 * D + 23 * H, 100_000, 100_000)
    assert r.calendar_days(T0 + 2 * D + 23 * H) == 3 and r.status == PhaseStatus.ACTIVE
    r.update(T0 + 3 * D, 100_000, 100_000)
    assert r.status == PhaseStatus.FAILED and r.fail_reason == "time_limit"


def test_timezone_rollover_prague_and_reset_hour():
    r, _ = mk(firm_kw=dict(timezone="Europe/Prague", reset_hour=0), start=pd.Timestamp("2024-01-10 12:00", tz="UTC"))
    r.update(pd.Timestamp("2024-01-10 22:00", tz="UTC"), 101_000, 101_000)  # 23:00 Prague
    assert r.day_start_balance == 100_000
    r.update(pd.Timestamp("2024-01-10 23:00", tz="UTC"), 102_000, 102_000)  # 00:00 Prague -> new day
    assert r.day_start_balance == 101_000 and r.day_key == "2024-01-11"
    # summer time: reset at 22:00 UTC
    r2, _ = mk(firm_kw=dict(timezone="Europe/Prague", reset_hour=0), start=pd.Timestamp("2024-07-10 12:00", tz="UTC"))
    r2.update(pd.Timestamp("2024-07-10 21:00", tz="UTC"), 101_000, 101_000)
    r2.update(pd.Timestamp("2024-07-10 22:00", tz="UTC"), 102_000, 102_000)
    assert r2.day_start_balance == 101_000
    # reset_hour 17 UTC
    r3, _ = mk(firm_kw=dict(reset_hour=17), start=pd.Timestamp("2024-01-10 12:00", tz="UTC"))
    r3.update(pd.Timestamp("2024-01-10 16:00", tz="UTC"), 101_000, 101_000)
    assert r3.day_start_balance == 100_000
    r3.update(pd.Timestamp("2024-01-10 17:00", tz="UTC"), 99_000, 99_000)
    assert r3.day_start_balance == 101_000
    r3.record_trade_open(pd.Timestamp("2024-01-10 18:00", tz="UTC"))
    r3.record_trade_open(pd.Timestamp("2024-01-11 16:00", tz="UTC"))
    assert r3.days_traded == 1


def test_breach_via_equity_low():
    r, _ = mk()
    r.update(T0 + H, 100_000, 99_000, equity_low=94_999)
    assert r.status == PhaseStatus.FAILED and r.fail_reason == "daily_loss"
    r2, _ = mk(dict(daily_loss_pct=50))
    r2.update(T0 + H, 100_000, 99_000, equity_low=89_000)
    assert r2.fail_reason == "max_loss"


def test_roundtrip_mid_run():
    firm = FirmRules(timezone="Europe/Prague")
    r, phase = mk(dict(max_loss_type="trailing_eod", min_trading_days=2), firm_kw=dict(timezone="Europe/Prague"))
    r.update(T0 + 5 * H, 101_000, 101_500)
    r.record_trade_open(T0 + 6 * H)
    r.update(T0 + 30 * H, 102_000, 102_500)
    d = json.loads(json.dumps(r.to_dict()))
    r2 = RuleTracker.from_dict(r.firm, phase, d)
    assert r2.to_dict() == r.to_dict()
    for t, b, e in [(T0 + 31 * H, 101_000, 99_000), (T0 + 60 * H, 99_000, 98_000)]:
        r.update(t, b, e)
        r2.update(t, b, e)
    assert r.to_dict() == r2.to_dict()
    assert r2.daily_floor() == r.daily_floor() and r2.max_floor() == r.max_floor()
