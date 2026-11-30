from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from propformer.config import Config
from propformer.data import binance_vision as bv
from propformer.data import ccxt_source, generate_synthetic_panel, load_panel
from propformer.utils import utc_now

KL_HEADER = ",".join(bv.KLINE_COLS)


def kline_csv(start_ms, n, header=False, unit=1, step_ms=3_600_000, base=100.0):
    rows = [KL_HEADER] if header else []
    for i in range(n):
        t = (start_ms + i * step_ms) * unit
        p = base + i
        rows.append(f"{t},{p},{p+1},{p-1},{p+0.5},10,{t+1},1000,5,1,100,0")
    return ("\n".join(rows) + "\n").encode()


def zipped(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("f.csv", raw)
    return buf.getvalue()


MS_2024 = int(pd.Timestamp("2024-01-01", tz="UTC").timestamp() * 1000)


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize("header", [False, True])
@pytest.mark.parametrize("unit", [1, 1000])
def test_parse_kline(header, unit):
    df = bv.parse_kline_csv(kline_csv(MS_2024, 5, header=header, unit=unit))
    assert len(df) == 5 and list(df.columns) == bv.OHLCV
    assert df.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert df.index[1] - df.index[0] == pd.Timedelta(hours=1)
    assert df["close"].iloc[0] == 100.5


def test_parse_funding():
    raw = f"calc_time,funding_interval_hours,last_funding_rate\n{MS_2024},8,0.0001\n{MS_2024+8*3600000},8,-0.0002\n".encode()
    s = bv.parse_funding_csv(raw)
    assert list(s.values) == [0.0001, -0.0002]
    raw2 = f"{MS_2024*1000},8,0.0003\n".encode()
    assert bv.parse_funding_csv(raw2).index[0] == pd.Timestamp("2024-01-01", tz="UTC")


# ------------------------------------------------------------------ download with fake http
class FakeHTTP:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, url):
        self.calls.append(url)
        if "fundingRate" in url:
            if "2024-01" not in url:
                return None
            return zipped(f"calc_time,funding_interval_hours,last_funding_rate\n{MS_2024},8,0.0001\n".encode())
        if "2024-01.zip" in url:
            return zipped(kline_csv(MS_2024, 24, header=True))
        if "2024-02.zip" in url:
            return zipped(kline_csv(MS_2024 + 31 * 86_400_000, 24, header=False))
        return None  # 404


def test_download_incremental_and_load(tmp_path, monkeypatch):
    fake = FakeHTTP()
    monkeypatch.setattr(bv, "_fetch", fake)
    bv.download_binance_vision(["BTCUSDT"], "1h", "2024-01-01", "2024-03-01", tmp_path, workers=2)
    root = tmp_path / "binance_vision"
    df = pd.read_parquet(root / "1h" / "BTCUSDT.parquet")
    assert len(df) == 48 and df.index.tz is not None and df.index.name == "open_time"
    fund = pd.read_parquet(root / "funding" / "BTCUSDT.parquet")
    assert list(fund.columns) == ["rate"]
    manifest = (root / "_manifest.json").read_text()
    assert "kline/1h/BTCUSDT/2024-01" in manifest and "missing" in manifest  # funding 2024-02 404
    n1 = len(fake.calls)
    bv.download_binance_vision(["BTCUSDT"], "1h", "2024-01-01", "2024-03-01", tmp_path, workers=2)
    assert len(fake.calls) == 0 + n1  # all old months are in the manifest: nothing re-fetched
    ohlcv, funding = bv.load_binance_vision(tmp_path, ["BTCUSDT"], "1h")
    assert len(ohlcv["BTCUSDT"]) == 48 and len(funding["BTCUSDT"]) == 1


def test_fetch_retries_and_404(monkeypatch):
    class R:
        def __init__(self, code, content=b"x"):
            self.status_code, self.content = code, content

    seq = iter([R(500), R(503), R(200, b"ok")])
    monkeypatch.setattr(bv.requests, "get", lambda *a, **k: next(seq))
    monkeypatch.setattr(bv.time, "sleep", lambda s: None)
    assert bv._fetch("u") == b"ok"
    monkeypatch.setattr(bv.requests, "get", lambda *a, **k: R(404))
    assert bv._fetch("u") is None
    monkeypatch.setattr(bv.requests, "get", lambda *a, **k: R(500))
    with pytest.raises(RuntimeError):
        bv._fetch("u")


def test_recent_month_refreshed(tmp_path, monkeypatch):
    fake = FakeHTTP()
    monkeypatch.setattr(bv, "_fetch", fake)
    today = utc_now().floor("D")
    start = (today - pd.DateOffset(months=4)).strftime("%Y-%m-01")
    bv.download_binance_vision(["ETHUSDT"], "1h", start, None, tmp_path)
    n1 = len(fake.calls)
    bv.download_binance_vision(["ETHUSDT"], "1h", start, None, tmp_path)
    n2 = len(fake.calls) - n1
    assert 0 < n2 < n1  # only the most recent months are re-fetched


# ------------------------------------------------------------------ store
def test_load_panel_roundtrip_and_funding(tmp_path, monkeypatch):
    monkeypatch.setattr(bv, "_fetch", FakeHTTP())
    cfg = Config.load(overrides=[f"data.data_dir={tmp_path}", "data.symbols=[BTCUSDT]",
                                 "data.start='2024-01-01'", "data.end='2024-01-02'"])
    bv.download_binance_vision(cfg.data.symbols, "1h", "2024-01-01", "2024-03-01", tmp_path)
    panel = load_panel(cfg)
    assert panel.symbols == ["BTCUSDT"] and panel.T == 24  # trimmed to [start, end)
    assert panel.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert panel.funding[0, 0] == 0.0001 and panel.funding[1:].sum() == 0.0
    assert panel.close[0, 0] == 100.5


def test_load_panel_missing_cache(tmp_path):
    cfg = Config.load(overrides=[f"data.data_dir={tmp_path}", "data.symbols=[BTCUSDT]"])
    with pytest.raises(FileNotFoundError, match="download"):
        load_panel(cfg)


def test_load_panel_synthetic():
    cfg = Config.load(overrides=["data.source=synthetic", "data.symbols=[A,B]", "data.synthetic_bars=300"])
    assert load_panel(cfg).T == 300


# ------------------------------------------------------------------ synthetic
def test_synthetic_shapes_nan_repro():
    syms = ["A", "B", "C"]
    p = generate_synthetic_panel(syms, "1h", 500, seed=1)
    assert p.close.shape == (500, 3) and p.funding.shape == (500, 3)
    assert np.isnan(p.close[:50, -1]).all() and np.isfinite(p.close[50:]).all()
    assert np.isfinite(p.close[:, :2]).all()
    assert (p.high >= np.maximum(p.open, p.close) - 1e-9)[50:].all()
    assert (p.low <= np.minimum(p.open, p.close) + 1e-9)[50:].all()
    nz = np.flatnonzero(p.funding[:, 0] != 0)
    assert set(p.index[nz].hour) <= {0, 8, 16} and len(nz) > 50
    p2 = generate_synthetic_panel(syms, "1h", 500, seed=1)
    np.testing.assert_array_equal(np.nan_to_num(p.close), np.nan_to_num(p2.close))
    p3 = generate_synthetic_panel(syms, "1h", 500, seed=2)
    assert not np.allclose(np.nan_to_num(p.close), np.nan_to_num(p3.close))


def test_synthetic_signal_is_causal_and_predictive():
    syms = ["A", "B"]
    p0 = generate_synthetic_panel(syms, n_bars=4000, seed=5, signal_strength=0.0)
    p1 = generate_synthetic_panel(syms, n_bars=4000, seed=5, signal_strength=0.1)

    def score(p):
        lc = np.log(p.close)
        r = np.diff(lc, axis=0)
        mom = lc[12:-1] - lc[:-13]
        return np.corrcoef(mom[:, 0], r[12:, 0])[0, 1]

    assert score(p1) > score(p0) + 0.03
    # first 13 bars identical: the signal only depends on the past
    np.testing.assert_allclose(p0.close[:13], p1.close[:13])


# ------------------------------------------------------------------ ccxt
class FakeExchange:
    id = "bybit"
    has = {"fetchFundingRateHistory": True}

    def __init__(self, now):
        self.now = now
        self.bad_funding = False

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=None):
        step = 3_600_000
        t = since
        out = []
        cur_open = int(self.now.floor("1h").timestamp() * 1000)
        while len(out) < min(limit, 50) and t <= cur_open:  # includes in-progress bar
            out.append([t, 1.0, 2.0, 0.5, 1.5, 10.0])
            t += step
        return out

    def fetch_funding_rate_history(self, symbol, since=None, limit=None):
        if self.bad_funding:
            raise RuntimeError("nope")
        return [{"timestamp": since, "fundingRate": 0.0002}]


def test_fetch_recent_panel_drops_in_progress_bar():
    now = pd.Timestamp("2024-05-05 10:30", tz="UTC")
    ex = FakeExchange(now)
    p = ccxt_source.fetch_recent_panel(ex, ["BTCUSDT", "ETHUSDT"], "1h", 120, now=now)
    assert p.T == 120 and p.A == 2
    assert p.index[-1] == pd.Timestamp("2024-05-05 09:00", tz="UTC")  # 10:00 bar still open
    assert np.isfinite(p.close).all()
    ex.bad_funding = True
    p = ccxt_source.fetch_recent_panel(ex, ["BTCUSDT"], "1h", 10, now=now)
    assert p.T == 10 and (p.funding == 0).all()


def test_download_ccxt_writes_layout(tmp_path):
    ex = FakeExchange(utc_now())
    ccxt_source.download_ccxt("bybit", ["BTCUSDT"], "1h", "2024-01-01", "2024-01-03", tmp_path, exchange=ex)
    df = pd.read_parquet(tmp_path / "ccxt_bybit" / "1h" / "BTCUSDT.parquet")
    assert len(df) == 48 and df.index[-1] == pd.Timestamp("2024-01-02 23:00", tz="UTC")
    assert (tmp_path / "ccxt_bybit" / "funding" / "BTCUSDT.parquet").exists()
