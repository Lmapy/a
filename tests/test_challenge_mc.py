import json

import numpy as np
import pandas as pd
import pytest

from propformer.backtest.challenge import simulate_challenges
from propformer.backtest.montecarlo import daily_r_sequences, recommend_risk, simulate_risk_grid
from propformer.backtest.pipeline import EVAL_PHASE, run_challenge
from propformer.backtest.engine import Backtester
from propformer.backtest.report import write_challenge_report, summarize
from propformer.config import Config
from propformer.data.synthetic import generate_synthetic_panel
from propformer.types import PredictionSet

SYMS = ["AAA", "BBB", "CCC"]


def synth(n=1600, seed=3):
    panel = generate_synthetic_panel(SYMS, "1h", n, "2024-01-01", seed, 0.0)
    ps = PredictionSet.empty(panel.index, SYMS)
    rng = np.random.default_rng(seed)
    T, A = len(panel.index), len(SYMS)
    for name in ("p_long", "p_short"):
        raw = rng.dirichlet([2.0, 2.0, 1.0], size=(T, A)).astype(np.float32)
        getattr(ps, name)[:] = raw
    ps.r_long[:] = rng.normal(0, 0.5, (T, A))
    ps.r_short[:] = rng.normal(0, 0.5, (T, A))
    ps.p_long[:300] = np.nan
    ps.p_short[:300] = np.nan
    return panel, ps


def cfg_small(**kw):
    return Config.model_validate({
        "labels": {"atr_period": 24, "horizon_bars": 24},
        "strategy": {"min_ev_r": 0.0, "min_p_tp": 0.0},
        "firm": {"phases": [{"name": "p1", "profit_target_pct": 3.0, "min_trading_days": 2},
                            {"name": "p2", "profit_target_pct": 2.0, "min_trading_days": 2}]},
        "backtest": {"challenge_start_every_days": 6, "challenge_max_days": 12, "funded_eval_days": 5,
                     "mc_runs": 200, "mc_block_days": 3, **kw},
    })


@pytest.fixture(scope="module")
def data():
    return synth()


def test_simulate_challenges_rates_in_unit_interval(data):
    panel, ps = data
    rep = simulate_challenges(cfg_small(), panel, ps)
    s = rep.summary
    assert s["n_attempts"] > 3 and s["n_resolved"] + s["n_censored"] == s["n_attempts"]
    if s["pass_rate_all"] is not None:
        assert 0.0 <= s["pass_rate_all"] <= 1.0
    for v in s["pass_rate_phase"].values():
        assert v is None or 0.0 <= v <= 1.0
    f = s["funded"]
    assert f["survival_rate"] is None or 0.0 <= f["survival_rate"] <= 1.0
    assert all(a.outcome in ("passed", "failed", "timeout", "censored") for a in rep.attempts)
    assert len(rep.attempts_df()) == len(rep.attempts)


def test_challenge_report_json(data, tmp_path):
    panel, ps = data
    rep = simulate_challenges(cfg_small(), panel, ps, include_funded=False)
    rep.to_json(tmp_path / "c.json")
    d = json.loads((tmp_path / "c.json").read_text())
    assert d["summary"]["n_attempts"] == len(rep.attempts)


def test_mc_table_sanity(data):
    panel, ps = data
    cfg = cfg_small()
    bt = Backtester(cfg, panel, ps, phase=EVAL_PHASE, mode="challenge", stop_on_pass=False, stop_on_fail=False)
    res = bt.run(initial_balance=cfg.initial_balance)
    daily = daily_r_sequences(res, cfg.firm)
    assert len(daily) >= 40
    tab = simulate_risk_grid(daily, cfg, risk_grid=[0.0, 0.5, 1.0, 2.0], n_runs=200, seed=1)
    assert list(tab.columns) == ["risk_pct", "pass_prob", "fail_daily", "fail_max", "timeout", "median_days"]
    tot = tab[["pass_prob", "fail_daily", "fail_max", "timeout"]].sum(axis=1)
    assert np.allclose(tot, 1.0)
    z = tab.iloc[0]
    assert z.fail_daily == 0 and z.fail_max == 0 and z.pass_prob == 0 and z.timeout == 1
    assert tab.iloc[-1].fail_daily + tab.iloc[-1].fail_max >= z.fail_daily + z.fail_max
    # deterministic given seed
    tab2 = simulate_risk_grid(daily, cfg, risk_grid=[0.0, 0.5, 1.0, 2.0], n_runs=200, seed=1)
    pd.testing.assert_frame_equal(tab, tab2)
    assert recommend_risk(tab) in tab["risk_pct"].tolist()


def test_mc_known_edge_passes_and_recommend_ties():
    cfg = cfg_small()
    daily = [[2.0, 2.0]] * 30  # deterministic strongly winning days
    tab = simulate_risk_grid(daily, cfg, risk_grid=[0.5, 1.0], n_runs=50, seed=0)
    assert (tab["pass_prob"] == 1.0).all()
    assert recommend_risk(tab) == 0.5  # tie -> lower risk
    losing = simulate_risk_grid([[-1.0, -1.0]] * 30, cfg, risk_grid=[1.0, 2.0], n_runs=50, seed=0)
    assert (losing["pass_prob"] == 0).all()


def test_daily_r_sequences_groups_by_firm_day(data):
    panel, ps = data
    cfg = cfg_small()
    res = Backtester(cfg, panel, ps, phase=EVAL_PHASE, mode="challenge", stop_on_pass=False,
                     stop_on_fail=False).run()
    days = daily_r_sequences(res, cfg.firm)
    assert sum(len(d) for d in days) == len(res.trades)
    assert any(len(d) == 0 for d in days) or len(days) > 0


def test_write_challenge_report_files(data, tmp_path):
    panel, ps = data
    cfg = cfg_small()
    rep = simulate_challenges(cfg, panel, ps, include_funded=False)
    res = Backtester(cfg, panel, ps, phase=EVAL_PHASE, mode="challenge", stop_on_pass=False,
                     stop_on_fail=False).run()
    tab = simulate_risk_grid(daily_r_sequences(res, cfg.firm), cfg, risk_grid=[0.5, 1.0], n_runs=50)
    out = write_challenge_report(rep, tab, summarize(res), tmp_path / "ch", model_trained_until="2024-02-01")
    for f in ("challenge_summary.json", "attempts.csv", "mc_risk.csv", "challenge.md", "challenge.png"):
        assert (out / f).exists()
    d = json.loads((out / "challenge_summary.json").read_text())
    for k in ("oos_n_trades", "oos_profit_factor", "oos_avg_r", "pass_rate_all", "pass_rate_phase",
              "recommended_risk_pct", "generated_at", "model_trained_until"):
        assert k in d
    assert d["oos_n_trades"] == len(res.trades) and d["model_trained_until"] == "2024-02-01"


def test_run_challenge_pipeline(data, tmp_path):
    panel, ps = data
    cfg = cfg_small(report_dir=str(tmp_path / "rep"))
    cfg.train.artifacts_dir = str(tmp_path / "art")
    d = run_challenge(cfg, panel, ps)
    assert d["oos_n_trades"] > 0 and (tmp_path / "rep" / "backtest" / "summary.json").exists()
    assert (tmp_path / "rep" / "challenge_summary.json").exists()


def test_no_edge_never_recommends_more_than_base_risk(data, tmp_path):
    """Random predictions on an unpredictable market: the MC optimum may drift to large
    'bold play' risk, but the recommendation must stay at or below the configured base risk."""
    panel, ps = data
    cfg = cfg_small(mc_risk_grid=[0.25, 0.5, 1.0, 2.0, 3.0])
    out = run_challenge(cfg, panel=panel, preds=ps, out_dir=tmp_path)
    assert out["edge_too_weak_for_more_risk"] is True
    assert out["recommended_risk_pct"] <= cfg.risk.base_risk_pct + 1e-12
    assert "mc_best_risk_pct" in out
    saved = json.loads((tmp_path / "challenge_summary.json").read_text(encoding="utf-8"))
    assert saved["recommended_risk_pct"] == out["recommended_risk_pct"]
