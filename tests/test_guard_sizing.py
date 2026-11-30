import numpy as np
import pandas as pd
import pytest

from propformer.config import Config, PhaseRules
from propformer.risk.guard import RiskGuard
from propformer.risk.rules import RuleTracker
from propformer.strategy.signals import cost_r, expected_value, generate_intents
from propformer.strategy.sizing import PropRiskSizer
from propformer.types import (CloseAllAction, HaltAction, PhaseStatus, Position, Side, SymbolBar,
                              SymbolPrediction, TradeIntent)

T0 = pd.Timestamp("2024-03-04 00:00", tz="UTC")
H = pd.Timedelta(hours=1)
I = 100_000.0


def mkcfg(phase=None, firm=None, risk=None, **kw):
    ph = {"name": "p1", "profit_target_pct": 10.0, "daily_loss_pct": 5.0, "max_loss_pct": 10.0, **(phase or {})}
    return Config.model_validate({"firm": {"phases": [ph], **(firm or {})}, "risk": risk or {}, **kw})


def mkrules(cfg, start=T0):
    return RuleTracker(cfg.firm, cfg.firm.phases[0], I, start)


def intent(entry=100.0, sd=2.0, tpd=4.0, side=Side.LONG, sym="BTCUSDT"):
    return TradeIntent(T0, sym, side, 0.5, 0.5, 0.3, entry, sd, tpd, sd / 1.5)


def pos(sym="ETHUSDT", side=Side.LONG, qty=10.0, entry=100.0, sd=2.0, risk=None):
    stop = entry - side.sign * sd
    return Position(sym, side, qty, entry, stop, entry + side.sign * 2 * sd, T0, risk if risk is not None else qty * sd)


# ------------------------------------------------------------------ signals
def test_signals_math():
    cfg = Config()
    c = cost_r(100.0, 2.0, cfg.costs)
    assert c == pytest.approx(((0.00055 + 0.0002) + (0.00055 + 0.0002 + 0.0005)) * 50)
    assert expected_value([0.4, 0.4, 0.2], 0.1, 2.0, 0.1, "cls") == pytest.approx(0.4 * 2 - 0.4 - 0.1)
    assert expected_value([0.4, 0.4, 0.2], 0.3, 2.0, 0.1, "reg") == pytest.approx(0.2)
    assert expected_value([0.4, 0.4, 0.2], 0.3, 2.0, 0.1, "blend") == pytest.approx((0.3 + 0.2) / 2)


def test_generate_intents_filters_and_sorts():
    cfg = Config.model_validate({"firm": {"allowed_symbols": ["A", "B", "C"]}})
    good = SymbolPrediction(np.array([0.6, 0.3, 0.1]), np.array([0.1, 0.8, 0.1]), 0.5, -0.5)
    flat = SymbolPrediction(np.array([0.3, 0.4, 0.3]), np.array([0.3, 0.4, 0.3]), 0, 0)
    short = SymbolPrediction(np.array([0.1, 0.8, 0.1]), np.array([0.7, 0.2, 0.1]), -0.5, 0.5)
    bars = {s: SymbolBar(100.0, 2.0) for s in ["A", "B", "C", "X"]}
    bars["D"] = SymbolBar(100.0, float("nan"))
    preds = {"A": good, "B": flat, "C": short, "X": good, "D": good}
    out = generate_intents(T0, bars, preds, cfg)
    assert [i.symbol for i in out] == ["C", "A"] or [i.symbol for i in out] == ["A", "C"]
    assert {i.symbol: i.side for i in out} == {"A": Side.LONG, "C": Side.SHORT}
    assert out[0].ev_r >= out[1].ev_r
    assert out[0].stop_distance == pytest.approx(1.5 * 2.0) and out[0].tp_distance == pytest.approx(3.0 * 2.0)
    rel = generate_intents(T0, bars, preds, cfg, relaxed=True)
    assert {i.symbol for i in rel} == {"A", "B", "C"}


# ------------------------------------------------------------------ guard
def test_floors_and_room_math():
    cfg = mkcfg()
    r, g = mkrules(cfg), RiskGuard(cfg)
    r.update(T0 + H, I, I)
    d, m = g.internal_floors(r)
    assert d == pytest.approx(I - 0.6 * 5_000)
    assert m == pytest.approx(90_000 + 0.25 * 10_000)
    assert g.effective_floor(r) == pytest.approx(max(d, m))
    p = pos()
    wc = p.worst_case_loss(100.0, 1.5, cfg.costs.taker_fee)
    assert wc == pytest.approx((2.0 + 0.5 * 2.0) * 10 + 0.00055 * 98 * 10)
    assert g.open_worst_case([p], {"ETHUSDT": 100.0}) == pytest.approx(wc)
    assert g.room(r, I, [p], {"ETHUSDT": 100.0}) == pytest.approx(I - max(d, m) - wc)
    assert g.room(r, I, [], {}) == pytest.approx(I - max(d, m))


def test_check_order_and_idempotency():
    cfg = mkcfg(risk={"soft_daily_stop_pct": 2.0})
    r, g = mkrules(cfg), RiskGuard(cfg)
    r.update(T0 + H, I, I)
    assert g.check(T0 + H, I, r) == []
    # soft stop (98k) before internal daily (97k)
    acts = g.check(T0 + 2 * H, 97_900, r)
    assert isinstance(acts[0], CloseAllAction) and acts[0].reason == "guard_soft_daily"
    assert isinstance(acts[1], HaltAction) and acts[1].until == pd.Timestamp("2024-03-05", tz="UTC")
    assert g.is_halted(T0 + 3 * H) and not g.is_halted(T0 + 24 * H)
    assert g.check(T0 + 3 * H, 97_800, r) == []  # idempotent
    # escalation to internal daily
    acts = g.check(T0 + 4 * H, 96_900, r)
    assert acts[0].reason == "guard_daily"
    assert g.check(T0 + 5 * H, 96_900, r) == []
    # escalation to internal max (92.5k) -> permanent, wins over daily
    acts = g.check(T0 + 6 * H, 92_500, r)
    assert acts[0].reason == "guard_max" and acts[1].until is None
    assert g.is_halted(T0 + 400 * H) and g.check(T0 + 7 * H, 50_000, r) == []


def test_max_beats_daily_when_both():
    cfg = mkcfg()
    r, g = mkrules(cfg), RiskGuard(cfg)
    assert g.check(T0, 90_000, r)[0].reason == "guard_max"


def test_rules_failed_permanent():
    cfg = mkcfg()
    r, g = mkrules(cfg), RiskGuard(cfg)
    r.update(T0 + H, I, 80_000)
    assert r.status == PhaseStatus.FAILED
    a = g.check(T0 + H, 80_000, r)
    assert a[0].reason == "rules_failed" and a[1].until is None
    assert g.check(T0 + 2 * H, 80_000, r) == []


def test_halt_until_reset_then_resumes():
    cfg = mkcfg()
    r, g = mkrules(cfg), RiskGuard(cfg)
    r.update(T0 + 10 * H, I, I)
    assert g.check(T0 + 11 * H, 96_900, r)[0].reason == "guard_daily"
    assert g.is_halted(T0 + 23 * H)
    r.update(T0 + 23 * H, 96_900, 96_900)
    r.update(T0 + 24 * H, 96_900, 96_900)
    assert g.check(T0 + 24 * H, 96_900, r) == []
    assert not g.is_halted(T0 + 24 * H)
    assert g.halt_reason is None


def test_profit_cap_and_consistency_cap():
    cfg = mkcfg(risk={"daily_profit_cap_pct": 2.0})
    r, g = mkrules(cfg), RiskGuard(cfg)
    assert g.check(T0, 101_900, r) == []
    assert g.check(T0 + H, 102_000, r)[0].reason == "guard_profit_cap"
    cfg2 = mkcfg(firm={"consistency_max_day_share": 0.4})  # 0.4*10k*0.9 = 3600
    r2, g2 = mkrules(cfg2), RiskGuard(cfg2)
    assert g2.check(T0, 103_599, r2) == []
    assert g2.check(T0 + H, 103_600, r2)[0].reason == "guard_profit_cap"


def test_guard_state_roundtrip():
    cfg = mkcfg()
    r, g = mkrules(cfg), RiskGuard(cfg)
    g.check(T0 + H, 96_900, r)
    g2 = RiskGuard(cfg)
    g2.load_state_dict(g.state_dict())
    assert g2.is_halted(T0 + 2 * H) and g2.halt_reason == "guard_daily"
    assert g2.state_dict() == g.state_dict()


# ------------------------------------------------------------------ sizing
def setup(**kw):
    cfg = mkcfg(**kw)
    r = mkrules(cfg)
    r.update(T0 + H, I, I)
    return cfg, r, RiskGuard(cfg), PropRiskSizer(cfg)


def test_basic_size():
    cfg, r, g, s = setup()
    q, ra = s.size(intent(), I, r, g, [], {})
    assert ra == pytest.approx(500.0) and q == pytest.approx(250.0)  # 0.5% of 100k, sd=2


def test_dd_scaling_and_no_trade_at_floor():
    cfg, r, g, s = setup(phase={"daily_loss_pct": 50.0})
    # internal max floor 92.5k, full = 7.5k; equity 96.25k -> headroom 3.75k -> scale 0.5
    q, ra = s.size(intent(), 96_250, r, g, [], {})
    assert ra == pytest.approx(250.0, rel=1e-6)
    _, ra = s.size(intent(), 93_000, r, g, [], {})  # scale clipped to 0.25 -> 125, then room limits
    assert 0 < ra <= 125.0 + 1e-9
    assert s.size(intent(), 92_500, r, g, [], {}) == (0.0, 0.0)


def test_glide_near_target():
    cfg, r, g, s = setup()
    eq = 110_000 * 1.001 - 200  # need = 200 -> risk <= 1.25*200/2 = 125
    _, ra = s.size(intent(), eq, r, g, [], {})
    assert ra == pytest.approx(125.0, rel=1e-6)
    cfg2, r2, g2, s2 = setup(risk={"target_glide": False})
    _, ra2 = s2.size(intent(), eq, r2, g2, [], {})
    assert ra2 == pytest.approx(500.0, rel=1e-6)


def test_firm_per_trade_cap():
    cfg, r, g, s = setup(firm={"max_risk_per_trade_pct": 0.3})
    _, ra = s.size(intent(), I, r, g, [], {})
    assert ra == pytest.approx(I * 0.003 / 1.5)


def test_max_risk_and_open_risk_cap():
    cfg, r, g, s = setup(risk={"base_risk_pct": 3.0, "max_risk_pct": 0.7, "max_open_risk_pct": 1.0})
    _, ra = s.size(intent(), I, r, g, [], {})
    assert ra == pytest.approx(700.0)
    p = pos(risk=600.0, qty=1.0, sd=2.0)
    _, ra = s.size(intent(), I, r, g, [p], {"ETHUSDT": 100.0})
    assert ra == pytest.approx(400.0, rel=1e-6)
    p2 = pos(risk=1000.0, qty=1.0)
    assert s.size(intent(), I, r, g, [p2], {}) == (0.0, 0.0)


def test_budget_vs_room():
    cfg, r, g, s = setup(phase={"daily_loss_pct": 50.0},
                        risk={"base_risk_pct": 1.0, "max_risk_pct": 1.0, "dd_scaling_gamma": 0.0})
    eq = 92_500 + 600.0  # room 600 (internal max floor), budget .95*600
    q, ra = s.size(intent(), eq, r, g, [], {})
    per = 1.5 + 2 * 0.00055 * 100 / 2
    assert ra == pytest.approx(0.95 * 600 / per, rel=1e-6)


def test_leverage_cap():
    cfg, r, g, s = setup(risk={"base_risk_pct": 1.0, "max_leverage": 2.0})
    q, ra = s.size(intent(entry=100.0, sd=0.5, tpd=1.0), I, r, g, [], {})
    assert q * 100 == pytest.approx(2.0 * I) and ra == pytest.approx(q * 0.5)
    cfg, r, g, s = setup(risk={"base_risk_pct": 1.0, "max_leverage": 5.0}, firm={"max_leverage": 1.0})
    q, _ = s.size(intent(entry=100.0, sd=0.5, tpd=1.0), I, r, g, [], {})
    assert q * 100 <= I + 1e-6
    p = pos(qty=1000.0, entry=100.0, risk=1.0)  # notional 100k already = 1x
    assert s.size(intent(entry=100.0, sd=0.5, tpd=1.0), I, r, g, [p], {"ETHUSDT": 100.0}) == (0.0, 0.0)


def test_micro_mode_and_min_notional():
    cfg, r, g, s = setup()
    _, ra = s.size(intent(), 111_000, r, g, [], {}, post_target=True)
    assert ra == pytest.approx(I * 0.05 / 100)
    cfg2, r2, g2, s2 = setup(risk={"min_notional": 1e9})
    assert s2.size(intent(), I, r2, g2, [], {}) == (0.0, 0.0)


def test_funded_mode_uses_funded_pct():
    cfg = mkcfg(risk={"mode": "funded", "phase_index": 0})
    r = RuleTracker(cfg.firm, cfg.firm.funded, I, T0)
    r.update(T0 + H, I, I)
    q, ra = PropRiskSizer(cfg).size(intent(), I, r, RiskGuard(cfg), [], {})
    assert ra == pytest.approx(250.0)


# ------------------------------------------------------------------ property test
def test_property_worst_case_stays_above_firm_floors():
    rng = np.random.default_rng(1234)
    nonzero = 0
    for k in range(500):
        mtype = rng.choice(["static", "trailing_intraday", "trailing_eod"])
        phase = dict(
            daily_loss_pct=float(rng.uniform(2, 6)), max_loss_pct=float(rng.uniform(4, 12)),
            daily_loss_basis=str(rng.choice(["initial", "day_start"])),
            daily_loss_reference=str(rng.choice(["balance", "equity", "max_balance_equity"])),
            max_loss_type=str(mtype), max_loss_basis=str(rng.choice(["initial", "peak"])),
            trailing_lock_at_initial=bool(rng.integers(2)), profit_target_pct=float(rng.choice([5.0, 10.0, 1000.0])),
        )
        cfg = mkcfg(
            phase=phase,
            risk=dict(base_risk_pct=float(rng.uniform(0.1, 3)), max_risk_pct=float(rng.uniform(0.5, 3)),
                      max_open_risk_pct=float(rng.uniform(1, 8)), daily_loss_buffer=float(rng.uniform(0.3, 1)),
                      max_loss_buffer=float(rng.uniform(0.3, 1)), slippage_buffer_mult=float(rng.uniform(1, 3)),
                      max_leverage=float(rng.uniform(1, 20))),
            firm={"max_risk_per_trade_pct": float(rng.choice([0.5, 1, 2]))} if rng.random() < 0.3 else {},
        )
        r, g, s = mkrules(cfg), RiskGuard(cfg), PropRiskSizer(cfg)
        eq = I
        t = T0
        for _ in range(int(rng.integers(1, 80))):
            t = t + H
            eq *= 1 + rng.normal(0, 0.006)
            if r.update(t, eq, eq) is not PhaseStatus.ACTIVE:
                break
        if r.status is not PhaseStatus.ACTIVE:
            continue
        positions, prices = [], {}
        for j in range(int(rng.integers(0, 5))):
            entry = float(rng.uniform(1, 5000))
            sd = entry * float(rng.uniform(0.002, 0.05))
            side = Side.LONG if rng.random() < 0.5 else Side.SHORT
            qty = float(eq * rng.uniform(0.05, 2.0) / entry)
            p = Position(f"S{j}", side, qty, entry, entry - side.sign * sd, None, t, qty * sd)
            positions.append(p)
            prices[p.symbol] = entry + side.sign * sd * float(rng.uniform(-1.2, 1.5))
        entry = float(rng.uniform(1, 5000))
        sd = entry * float(rng.uniform(0.002, 0.05))
        side = Side.LONG if rng.random() < 0.5 else Side.SHORT
        it = intent(entry=entry, sd=sd, tpd=2 * sd, side=side, sym="NEW")
        qty, risk = s.size(it, eq, r, g, positions, prices, post_target=bool(rng.random() < 0.15))
        assert qty >= 0 and risk == pytest.approx(qty * sd)
        if qty <= 0:
            continue
        nonzero += 1
        mult, tk = cfg.risk.slippage_buffer_mult, cfg.costs.taker_fee
        final = eq
        for p in positions:  # independent re-derivation of the stop-out equity
            stop_fill = p.stop_price - p.side.sign * (mult - 1) * abs(p.entry_price - p.stop_price)
            final += p.side.sign * (stop_fill - prices[p.symbol]) * p.qty - tk * abs(stop_fill) * p.qty
        stop = entry - side.sign * sd
        stop_fill = stop - side.sign * (mult - 1) * sd
        final += side.sign * (stop_fill - entry) * qty - tk * entry * qty - tk * abs(stop_fill) * qty
        assert final > max(r.daily_floor(), r.max_floor()), (k, final)
        assert final >= g.effective_floor(r) - 1e-6
    assert nonzero > 50
