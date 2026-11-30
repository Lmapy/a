"""CLI tests (no network, no training)."""
from __future__ import annotations

import json

import pytest

from propformer.cli import build_parser, check_gate, main
from propformer.config import Config


def test_init_config_writes_loadable_yaml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no configs/default.yaml here -> built-in defaults
    out = tmp_path / "my.yaml"
    assert main(["--set", "risk.base_risk_pct=0.3", "init-config", "-o", str(out)]) == 0
    cfg = Config.load(out)
    assert cfg.risk.base_risk_pct == 0.3 and cfg.firm.phases
    assert main(["init-config", "-o", str(out)]) == 2  # refuses to overwrite
    assert main(["init-config", "-o", str(out), "--overwrite"]) == 0


def test_status_on_empty_state(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    rc = main(["--set", f"execution.state_dir={(tmp_path / 'st').as_posix()}", "status"])
    out = capsys.readouterr().out
    assert rc == 0 and "no state found" in out and "gate" in out


def test_explicit_missing_config_is_an_error(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "nope.yaml"), "status"]) == 2
    assert "not found" in capsys.readouterr().err


def _gate_cfg(tmp_path, summary=None):
    rd = tmp_path / "reports"
    if summary is not None:
        rd.mkdir()
        (rd / "challenge_summary.json").write_text(json.dumps(summary))
    return ["--set", f"backtest.report_dir={rd.as_posix()}",
            "--set", f"execution.state_dir={(tmp_path / 'st').as_posix()}"]


def test_live_requires_risk_flag(tmp_path, capsys):
    rc = main([*_gate_cfg(tmp_path), "live"])
    assert rc == 2 and "--i-accept-the-risk" in capsys.readouterr().err


def test_live_refuses_without_or_with_failing_gate(tmp_path, capsys):
    rc = main([*_gate_cfg(tmp_path), "live", "--i-accept-the-risk"])
    err = capsys.readouterr().err
    assert rc == 2 and "gate" in err and "challenge_summary.json" in err
    bad = {"oos_n_trades": 20, "oos_profit_factor": 0.9, "pass_rate_all": 0.05}
    d = tmp_path / "b"
    d.mkdir()
    rc = main([*_gate_cfg(d, bad), "live", "--i-accept-the-risk"])
    err = capsys.readouterr().err
    assert rc == 2 and "profit factor" in err and "pass rate" in err and "--force" in err


def test_gate_logic(tmp_path):
    good = {"oos_n_trades": 500, "oos_profit_factor": 1.4, "pass_rate_all": 0.6}
    args = _gate_cfg(tmp_path, good)
    cfg = Config.load(None, overrides=[a for a in args if "=" in a])
    ok, reasons, _ = check_gate(cfg)
    assert ok and reasons == []
    cfg.execution.gate_min_trades = 1000
    ok, reasons, _ = check_gate(cfg)
    assert not ok and len(reasons) == 1


def test_force_skips_gate_but_still_needs_model(tmp_path, capsys):
    rc = main([*_gate_cfg(tmp_path), "live", "--i-accept-the-risk", "--force"])
    err = capsys.readouterr().err
    assert rc == 2 and "no trained model" in err  # got past the gate, stopped at the missing model


def test_parser_help_documents_per_account_usage():
    text = build_parser().format_help()
    assert "ONE PROCESS PER ACCOUNT" in text and "execution.account_name" in text
    ns = build_parser().parse_args(["train", "--wf-only"])
    assert ns.wf_only and not ns.final_only
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--wf-only", "--final-only"])
