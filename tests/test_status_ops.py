"""status --clear-halt / --reset-account / floors display (no network)."""
from __future__ import annotations

import json
import shutil

import pandas as pd

from propformer.cli import main
from propformer.execution.live import state_paths
from tests.test_execution import Clock, Rig, T0


def _halted_state(tmp_path):
    rig = Rig(tmp_path)
    rig.step(T0)
    rig.broker.balance -= 3_600.0
    rig.step(T0 + pd.Timedelta(seconds=10))
    assert rig.trader.engine.guard.is_halted(Clock.now)
    rig.trader._persist()
    sp, _, _ = state_paths(rig.cfg, "paper")
    shutil.copy(tmp_path / "state.json", sp)
    return rig, sp


def _args(rig, *more):
    return ["--set", f"execution.state_dir={rig.tmp.as_posix()}",
            "--set", "data.symbols=[BTCUSDT,ETHUSDT]", "--set", f"execution.account_name={rig.cfg.execution.account_name}",
            "status", *more]


def test_status_shows_floors_and_halt(tmp_path, capsys):
    rig, _ = _halted_state(tmp_path)
    assert main(_args(rig)) == 0
    out = capsys.readouterr().out
    assert "firm floors" in out and "internal floors" in out and "room" in out and "HALTED" in out


def test_clear_halt_requires_confirmation(tmp_path, capsys, monkeypatch):
    rig, sp = _halted_state(tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    assert main(_args(rig, "--clear-halt")) == 0
    assert json.loads(sp.read_text())["engine"]["guard"]["halt_reason"]
    monkeypatch.setattr("builtins.input", lambda *_: "yes")
    assert main(_args(rig, "--clear-halt")) == 0
    assert json.loads(sp.read_text())["engine"]["guard"]["halt_reason"] is None


def test_clear_halt_yes_flag_and_resume(tmp_path):
    rig, sp = _halted_state(tmp_path)
    assert main(_args(rig, "--clear-halt", "--yes")) == 0
    shutil.copy(sp, tmp_path / "state.json")
    rig.make()
    assert not rig.trader.engine.guard.is_halted(Clock.now)


def test_reset_account_archives_state(tmp_path, monkeypatch):
    rig, sp = _halted_state(tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    assert main(_args(rig, "--reset-account")) == 0 and sp.exists()
    assert main(_args(rig, "--reset-account", "--yes")) == 0
    assert not sp.exists() and list(sp.parent.glob(f"{sp.stem}.*.bak"))
    assert main(_args(rig, "--reset-account", "--yes")) == 0  # nothing left: harmless
