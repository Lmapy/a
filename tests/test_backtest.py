import numpy as np
import pandas as pd
import pytest

from propformer.backtest.engine import Backtester
from propformer.backtest.report import summarize, write_backtest_report
from propformer.config import Config
from propformer.types import MarketPanel, PhaseStatus, PredictionSet, Side

T = 14
H = pd.Timedelta(hours=1)
T0 = pd.Timestamp("2024-03-05 00:00", tz="UTC")
IDX = pd.date_range(T0, periods=T, freq="h")
I = 100_000.0
DEC = 2  # decision bar (ATR with period 2 becomes valid at t=2); entry fills at open of bar 3
FILL_BAR = DEC + 1
SLIP, SSLIP, TAKER = 0.0002, 0.0005, 0.00055


def make_cfg(extra=None, phase=None, risk=None, labels=None, strategy=None):
    ph = {"name": "p1", "profit_target_pct": 50.0, "daily_loss_pct": 5.0, "max_loss_pct": 10.0,
          "min_trading_days": 1, **(phase or {})}
    raw = {"firm": {"phases": [ph], "account_size": I}, "labels": {"atr_period": 2, "horizon_bars": 6,
           **(labels or {})}, "risk": risk or {}, "strategy": strategy or {}}
    if extra:
        raw.update(extra)
    return Config.model_validate(raw)


def flat_panel(overrides=None, funding=None):
    """Two symbols; flat price 100 with +-0.5 range so ATR == 1.0. overrides: {(t, sym, field): value}."""
    o = np.full((T, 2), 100.0)
    c, h, l = o.copy(), o + 0.5, o - 0.5
    arrs = {"open": o, "high": h, "low": l, "close": c}
    for (t, a, f), v in (overrides or {}).items():
        arrs[f][t, a] = v
    fund = np.zeros((T, 2))
    for (t, a), v in (funding or {}).items():
        fund[t, a] = v
    return MarketPanel(IDX, ["AAA", "BBB"], "1h", arrs["open"], arrs["high"], arrs["low"], arrs["close"],
                       np.ones((T, 2)), fund)


def forced_preds(side=Side.LONG, bars=(DEC,)):
    ps = PredictionSet.empty(IDX, ["AAA", "BBB"])
    up, dn = np.array([0.6, 0.3, 0.1]), np.array([0.1, 0.8, 0.1])
    for t in bars:
        ps.p_long[t, 0] = up if side is Side.LONG else dn
        ps.p_short[t, 0] = dn if side is Side.LONG else up
        ps.r_long[t, 0] = 0.8 if side is Side.LONG else -0.8
        ps.r_short[t, 0] = -0.8 if side is Side.LONG else 0.8
    return ps


# expected entry (qty from 0.5 % risk on 100k with stop = 1.5 * ATR(=1.0))
FILL = 100.0 * (1 + SLIP)
STOP_D, TP_D = 1.5, 3.0
QTY = I * 0.005 / STOP_D
STOP, TP = FILL - STOP_D, FILL + TP_D
ENTRY_FEE = TAKER * FILL * QTY


def run(panel, cfg=None, **kw):
    cfg = cfg or make_cfg()
    preds = kw.pop("preds", forced_preds())
    return Backtester(cfg, panel, preds, **kw).run()


def test_long_tp_exact_pnl_fees_funding_r():
    rate = 0.001
    panel = flat_panel({(FILL_BAR + 1, 0, "high"): 103.5}, funding={(FILL_BAR + 1, 0): rate})
    res = run(panel, stop_on_pass=False)
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.side is Side.LONG and tr.exit_reason == "tp"
    assert tr.qty == pytest.approx(QTY)
    assert tr.entry_price == pytest.approx(FILL)
    assert tr.opened_at == IDX[FILL_BAR]
    exit_px = TP * (1 - SLIP)
    assert tr.exit_price == pytest.approx(exit_px)
    gross = (exit_px - FILL) * QTY
    fees = ENTRY_FEE + TAKER * exit_px * QTY
    funding = QTY * 100.0 * rate
    assert tr.gross_pnl == pytest.approx(gross)
    assert tr.fees == pytest.approx(fees)
    assert tr.funding == pytest.approx(funding)
    assert tr.pnl == pytest.approx(gross - fees - funding)
    assert tr.r_multiple == pytest.approx((gross - fees - funding) / (STOP_D * QTY))
    assert res.initial_balance + tr.pnl == pytest.approx(res.equity["balance"].iloc[-1])
    assert res.trades[0].closed_at == IDX[FILL_BAR + 1] + H


def test_stop_and_tp_levels_via_stop_loss_exit():
    panel = flat_panel({(FILL_BAR + 1, 0, "low"): 98.0})
    res = run(panel, stop_on_pass=False)
    tr = res.trades[0]
    assert tr.exit_reason == "sl"
    assert tr.exit_price == pytest.approx(STOP * (1 - SLIP - SSLIP))
    assert tr.pnl < 0 and tr.r_multiple < -1.0  # stop slippage and fees push beyond -1R


def test_sl_before_tp_on_same_bar():
    panel = flat_panel({(FILL_BAR + 1, 0, "low"): 98.0, (FILL_BAR + 1, 0, "high"): 104.0})
    tr = run(panel, stop_on_pass=False).trades[0]
    assert tr.exit_reason == "sl"


def test_gap_through_stop_exits_at_open():
    panel = flat_panel({(FILL_BAR + 1, 0, "open"): 97.0, (FILL_BAR + 1, 0, "low"): 96.5,
                        (FILL_BAR + 1, 0, "close"): 97.0, (FILL_BAR + 1, 0, "high"): 97.5})
    tr = run(panel, stop_on_pass=False).trades[0]
    assert tr.exit_reason == "sl"
    assert tr.exit_price == pytest.approx(97.0 * (1 - SLIP - SSLIP))
    assert tr.exit_price < STOP * (1 - SLIP - SSLIP)  # worse than the stop level
    assert tr.closed_at == IDX[FILL_BAR + 1]


def test_time_exit_after_horizon():
    cfg = make_cfg(labels={"horizon_bars": 3})
    res = run(flat_panel(), cfg, stop_on_pass=False)
    tr = res.trades[0]
    # held bars FILL_BAR..FILL_BAR+2 -> decision at close of FILL_BAR+2 -> exit at open of FILL_BAR+3
    assert tr.exit_reason == "time"
    assert tr.closed_at == IDX[FILL_BAR + 3]
    assert tr.exit_price == pytest.approx(100.0 * (1 - SLIP))


def test_short_trade_signs():
    panel = flat_panel({(FILL_BAR + 1, 0, "low"): 96.0})
    res = run(panel, preds=forced_preds(Side.SHORT), stop_on_pass=False)
    tr = res.trades[0]
    assert tr.side is Side.SHORT and tr.exit_reason == "tp"
    assert tr.entry_price == pytest.approx(100.0 * (1 - SLIP))
    assert tr.exit_price == pytest.approx((tr.entry_price - TP_D) * (1 + SLIP))
    assert tr.pnl > 0


def test_end_of_range_closes_open_position():
    cfg = make_cfg(labels={"horizon_bars": 50})
    res = run(flat_panel(), cfg, stop_on_pass=False)
    assert res.trades[-1].exit_reason == "end" and len(res.equity) == T
    assert res.equity["n_pos"].iloc[-1] == 0


def test_daily_loss_breach_via_equity_low_stops_run():
    # 3 % risk, firm daily floor 2 %: the stop (-3 %) is never touched, but the intrabar low (-2.1 %) is.
    cfg = make_cfg(phase={"daily_loss_pct": 2.0}, risk={
        "base_risk_pct": 3.0, "max_risk_pct": 3.0, "max_open_risk_pct": 5.0, "daily_loss_buffer": 3.0,
        "soft_daily_stop_pct": None})
    panel = flat_panel({(FILL_BAR + 1, 0, "low"): 98.9})
    res = run(panel, cfg, stop_on_fail=True)
    assert res.status is PhaseStatus.FAILED and res.fail_reason == "daily_loss"
    assert res.trades[-1].exit_reason == "failed"
    assert len(res.equity) == FILL_BAR + 2  # stopped at the breaching bar
    cont = run(panel, cfg, stop_on_fail=False)
    assert cont.status is PhaseStatus.FAILED and len(cont.equity) == T  # keeps running


def test_stop_on_pass_vs_continue():
    phase = {"profit_target_pct": 0.2, "min_trading_days": 1}
    panel = flat_panel({(FILL_BAR + 1, 0, "high"): 103.5})
    cfg = make_cfg(phase=phase)
    res = run(panel, cfg, stop_on_pass=True)
    assert res.status is PhaseStatus.PASSED and res.days_traded == 1
    assert res.passed_at == IDX[FILL_BAR + 1] + H and len(res.equity) == FILL_BAR + 2
    cont = run(panel, cfg, stop_on_pass=False)
    assert len(cont.equity) == T and cont.status is PhaseStatus.PASSED


def test_missing_bar_skips_triggers_and_marks_last_close():
    nan = float("nan")
    panel = flat_panel({(FILL_BAR + 1, 0, f): nan for f in ("open", "high", "low", "close")})
    panel.low[FILL_BAR + 2, 0] = 98.0
    res = run(panel, stop_on_pass=False)
    tr = res.trades[0]
    assert tr.exit_reason == "sl" and tr.closed_at == IDX[FILL_BAR + 2] + H  # not triggered on the empty bar
    assert np.isfinite(res.equity["equity"]).all()


def test_mode_override_does_not_mutate_cfg_and_phase_default():
    cfg = make_cfg()
    bt = Backtester(cfg, flat_panel(), forced_preds(), mode="funded", stop_on_pass=False)
    assert cfg.risk.mode == "challenge" and bt.cfg.risk.mode == "funded"
    assert bt.phase.name == "funded"


def test_summary_and_report_files(tmp_path):
    panel = flat_panel({(FILL_BAR + 1, 0, "high"): 103.5})
    res = run(panel, stop_on_pass=False)
    s = summarize(res)
    assert s["n_trades"] == 1 and s["win_rate"] == 1.0 and "AAA" in s["per_symbol"]
    assert s["total_return_pct"] > 0 and s["max_drawdown_pct"] >= 0
    assert res.summary()["n_trades"] == 1
    out = write_backtest_report(res, tmp_path / "bt", title="t")
    for f in ("summary.json", "trades.csv", "equity.csv", "equity.png", "report.md"):
        assert (out / f).exists() and (out / f).stat().st_size > 0
    assert len(pd.read_csv(out / "trades.csv")) == 1
