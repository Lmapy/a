import json

import numpy as np
import pandas as pd
import pytest

from propformer.config import Config
from propformer.risk.rules import RuleTracker
from propformer.strategy.engine import DecisionEngine
from propformer.types import (CloseAction, CloseAllAction, HaltAction, OpenAction, PhaseStatus, Position,
                              Side, SymbolBar, SymbolPrediction, Trade)

T0 = pd.Timestamp("2024-03-05 10:00", tz="UTC")  # Tuesday
H = pd.Timedelta(hours=1)
I = 100_000.0
UP = SymbolPrediction(np.array([0.6, 0.3, 0.1]), np.array([0.1, 0.8, 0.1]), 0.8, -0.8)
DOWN = SymbolPrediction(np.array([0.1, 0.8, 0.1]), np.array([0.6, 0.3, 0.1]), -0.8, 0.8)
MEH = SymbolPrediction(np.array([0.2, 0.5, 0.3]), np.array([0.2, 0.5, 0.3]), 0.0, 0.0)


def mk(risk=None, firm=None, strategy=None, phase=None):
    ph = {"name": "p1", "profit_target_pct": 10.0, "daily_loss_pct": 5.0, "max_loss_pct": 10.0, **(phase or {})}
    cfg = Config.model_validate({"firm": {"phases": [ph], **(firm or {})}, "risk": risk or {},
                                 "strategy": strategy or {}})
    r = RuleTracker(cfg.firm, cfg.firm.phases[0], I, T0 - H)
    r.update(T0, I, I)
    return cfg, DecisionEngine(cfg), r


def bars(*syms, price=100.0, atr=1.0):
    return {s: SymbolBar(price, atr) for s in syms}


def held(sym="AAA", side=Side.LONG, bars_held=0, tag="normal", qty=10.0):
    sd = 1.5
    return Position(sym, side, qty, 100.0, 100.0 - side.sign * sd, 100.0 + side.sign * 3, T0 - H, qty * sd,
                    bars_held=bars_held, tag=tag)


def opens(acts):
    return [a for a in acts if isinstance(a, OpenAction)]


def test_basic_open_fields():
    cfg, e, r = mk()
    acts = e.on_bar(T0, bars("AAA"), {"AAA": UP}, I, I, [], r)
    assert len(acts) == 1 and isinstance(acts[0], OpenAction)
    a = acts[0]
    assert a.side is Side.LONG and a.stop_distance == pytest.approx(1.5) and a.tp_distance == pytest.approx(3.0)
    assert a.stop_price == pytest.approx(98.5) and a.tp_price == pytest.approx(103.0)
    assert a.risk_amount == pytest.approx(a.qty * 1.5) and a.tag == "normal" and a.intent is not None
    s = e.on_bar(T0, bars("AAA"), {"AAA": DOWN}, I, I, [], r)[0]
    assert s.side is Side.SHORT and s.stop_price == pytest.approx(101.5) and s.tp_price == pytest.approx(97.0)


@pytest.mark.parametrize("kind", ["passed", "failed"])
def test_terminal_status_closes_and_halts_once(kind):
    cfg, e, r = mk(phase={"min_trading_days": 0})
    r.update(T0 + H, 110_000, 110_000) if kind == "passed" else r.update(T0 + H, 80_000, 80_000)
    assert r.status == (PhaseStatus.PASSED if kind == "passed" else PhaseStatus.FAILED)
    acts = e.on_bar(T0 + H, bars("AAA"), {"AAA": UP}, I, I, [held()], r)
    assert isinstance(acts[0], CloseAllAction) and isinstance(acts[1], HaltAction) and acts[1].until is None
    assert len(acts) == 2
    assert e.on_bar(T0 + 2 * H, bars("AAA"), {"AAA": UP}, I, I, [held()], r) == []
    e2 = DecisionEngine(cfg)
    e2.load_state_dict(json.loads(json.dumps(e.state_dict())))
    assert e2.on_bar(T0 + 3 * H, bars("AAA"), {"AAA": UP}, I, I, [], r) == []


def test_guard_halt_then_halted_closes_then_resumes_next_day():
    cfg, e, r = mk()
    acts = e.on_bar(T0, bars("AAA"), {"AAA": UP}, I, 96_900, [held()], r)
    assert isinstance(acts[0], CloseAllAction) and acts[0].reason == "guard_daily"
    nxt = e.on_bar(T0 + H, bars("AAA"), {"AAA": UP}, I, 96_950, [held()], r)
    assert nxt == [CloseAllAction("halted")]
    assert e.on_bar(T0 + 2 * H, bars("AAA"), {"AAA": UP}, I, 96_950, [], r) == []
    day2 = pd.Timestamp("2024-03-06 00:00", tz="UTC")
    r.update(day2 - H, 96_950, 96_950)
    r.update(day2, 96_950, 96_950)
    assert opens(e.on_bar(day2, bars("AAA"), {"AAA": UP}, 96_950, 96_950, [], r))


def test_time_exit_and_flip_exit():
    cfg, e, r = mk()
    h = cfg.labels.horizon_bars
    acts = e.on_bar(T0, bars("AAA"), {"AAA": MEH}, I, I, [held(bars_held=h)], r)
    assert acts == [CloseAction("AAA", "time")]
    assert e.on_bar(T0, bars("AAA"), {"AAA": MEH}, I, I, [held(bars_held=h - 1)], r) == []
    acts = e.on_bar(T0, bars("AAA"), {"AAA": DOWN}, I, I, [held(bars_held=3)], r)
    assert acts == [CloseAction("AAA", "flip")]  # no same-bar re-entry on closing symbol
    cfg2, e2, r2 = mk(strategy={"exit_on_flip": False})
    assert e2.on_bar(T0, bars("AAA"), {"AAA": DOWN}, I, I, [held(bars_held=3)], r2) == []


def test_sl_cooldown():
    cfg, e, r = mk(strategy={"cooldown_bars": 3})
    t = Trade("AAA", Side.LONG, 1, 100, 98.5, T0 - 5 * H, T0, -1.5, 0, 0, -1.5, 1.5, -1.0, "sl")
    e.on_trade_closed(t)
    for k in range(0, 4):
        got = opens(e.on_bar(T0 + k * H, bars("AAA"), {"AAA": UP}, I, I, [], r))
        assert bool(got) == (k > 3), k
    t2 = Trade("BBB", Side.LONG, 1, 100, 103, T0 - 5 * H, T0, 3, 0, 0, 3, 1.5, 2.0, "tp")
    e.on_trade_closed(t2)
    assert opens(e.on_bar(T0 + H, bars("BBB"), {"BBB": UP}, I, I, [], r))


def test_position_count_caps():
    syms = [f"S{i}" for i in range(8)]
    cfg, e, r = mk(risk={"max_positions": 3, "max_same_direction": 2, "base_risk_pct": 0.2, "max_open_risk_pct": 10},
                   strategy={"max_new_trades_per_bar": 5})
    b, p = bars(*syms), {s: UP for s in syms}
    assert len(opens(e.on_bar(T0, b, p, I, I, [], r))) == 2  # same-direction cap
    mixed = {s: (UP if i < 4 else DOWN) for i, s in enumerate(syms)}
    out = opens(e.on_bar(T0, b, mixed, I, I, [], r))
    assert len(out) == 3 and sum(o.side is Side.LONG for o in out) == 2
    assert len(opens(e.on_bar(T0, b, p, I, I, [held("X"), held("Y", Side.SHORT)], r))) == 1
    cfg, e, r = mk(risk={"max_positions": 5, "base_risk_pct": 0.2}, strategy={"max_new_trades_per_bar": 1})
    assert len(opens(e.on_bar(T0, b, p, I, I, [], r))) == 1
    cfg, e, r = mk(risk={"max_positions": 5, "base_risk_pct": 0.2}, strategy={"max_new_trades_per_bar": 5},
                   firm={"max_open_positions": 2})
    assert len(opens(e.on_bar(T0, b, p, I, I, [], r))) == 2


def test_virtual_positions_respect_open_risk_cap():
    syms = [f"S{i}" for i in range(4)]
    cfg, e, r = mk(risk={"max_open_risk_pct": 0.9, "base_risk_pct": 0.5, "max_same_direction": 4},
                   strategy={"max_new_trades_per_bar": 4})
    out = opens(e.on_bar(T0, bars(*syms), {s: UP for s in syms}, I, I, [], r))
    assert sum(o.risk_amount for o in out) <= I * 0.009 + 1e-6 and len(out) == 2


def test_closes_before_opens():
    cfg, e, r = mk()
    acts = e.on_bar(T0, bars("AAA", "BBB"), {"AAA": MEH, "BBB": UP}, I, I, [held("AAA", bars_held=99)], r)
    assert isinstance(acts[0], CloseAction) and isinstance(acts[-1], OpenAction) and len(acts) == 2


def test_target_flatten_and_post_target_micro():
    cfg, e, r = mk(phase={"min_trading_days": 5})
    r.update(T0 + H, 110_000, 110_000)  # balance at target, min days unmet
    assert r.status == PhaseStatus.ACTIVE
    t = T0 + 2 * H
    acts = e.on_bar(t, bars("AAA"), {"AAA": UP}, 110_000, 110_200, [held()], r)
    assert acts == [CloseAllAction("target")]
    syms = ["AAA", "BBB", "CCC"]
    out = e.on_bar(t, bars(*syms), {s: MEH for s in syms}, 110_000, 110_000, [], r)
    assert out == []  # relaxed but no positive EV
    out = e.on_bar(t, bars(*syms), {"AAA": UP, "BBB": UP, "CCC": UP}, 110_000, 110_000, [], r)
    assert len(out) == 1 and out[0].tag == "micro"
    assert out[0].risk_amount == pytest.approx(I * 0.05 / 100, rel=1e-6)
    assert e.on_bar(t + H, bars(*syms), {"AAA": UP}, 110_000, 110_000, [], r) == []  # 1 per firm-day
    nxt = pd.Timestamp("2024-03-06 10:00", tz="UTC")
    r.update(nxt - H, 110_000, 110_000)
    r.update(nxt, 110_000, 110_000)
    assert len(opens(e.on_bar(nxt, bars(*syms), {"AAA": UP}, 110_000, 110_000, [], r))) == 1
    # stop mode
    cfg2, e2, r2 = mk(risk={"post_target_mode": "stop"})
    r2.update(T0 + H, 110_000, 110_000)
    r2._status = PhaseStatus.ACTIVE
    assert e2.on_bar(t, bars("AAA"), {"AAA": UP}, 110_000, 110_000, [], r2) == []


def test_weekend_rule():
    cfg, e, r = mk(firm={"weekend_holding_allowed": False})
    fri_ok = pd.Timestamp("2024-03-08 19:00", tz="UTC")
    fri = pd.Timestamp("2024-03-08 20:00", tz="UTC")
    sun = pd.Timestamp("2024-03-10 21:00", tz="UTC")
    mon = pd.Timestamp("2024-03-10 22:00", tz="UTC")
    for ts in (fri_ok, fri, sun, mon):
        r.update(ts - H, I, I)
        r.update(ts, I, I)
    assert opens(e.on_bar(fri_ok, bars("AAA"), {"AAA": UP}, I, I, [], r))
    assert e.on_bar(fri, bars("AAA"), {"AAA": UP}, I, I, [held()], r) == [CloseAllAction("weekend")]
    assert e.on_bar(fri, bars("AAA"), {"AAA": UP}, I, I, [], r) == []
    assert e.on_bar(sun, bars("AAA"), {"AAA": UP}, I, I, [], r) == []
    assert opens(e.on_bar(mon, bars("AAA"), {"AAA": UP}, I, I, [], r))
    cfg2, e2, r2 = mk()
    assert opens(e2.on_bar(fri, bars("AAA"), {"AAA": UP}, I, I, [], r2))


def test_state_roundtrip():
    cfg, e, r = mk()
    e.on_trade_closed(Trade("AAA", Side.LONG, 1, 100, 98.5, T0 - 5 * H, T0, -1.5, 0, 0, -1.5, 1.5, -1.0, "sl"))
    e.on_position_opened(held(tag="micro"), T0)
    e.guard.check(T0, 96_900, r)
    d = json.loads(json.dumps(e.state_dict()))
    e2 = DecisionEngine(cfg)
    e2.load_state_dict(d)
    assert e2.state_dict() == e.state_dict()
    assert e2.guard.is_halted(T0 + H) and e2.micro_days == {"2024-03-05"}
    assert e2.on_bar(T0 + H, bars("AAA"), {"AAA": UP}, I, 96_950, [held()], r) == [CloseAllAction("halted")]
