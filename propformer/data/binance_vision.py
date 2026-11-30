"""Bulk history from data.binance.vision (USD-M futures klines + funding), cached as parquet."""
from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from ..utils import atomic_write_json, ensure_utc, get_logger, read_json, utc_now

log = get_logger(__name__)

BASE_URL = "https://data.binance.vision/data/futures/um"
SOURCE_DIR = "binance_vision"
MAX_RETRIES = 4  # module constant (not in config)
BACKOFF_SEC = 1.5
REFRESH_MONTHS = 2  # always re-download this many most recent months
KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
OHLCV = ["open", "high", "low", "close", "volume"]


# --------------------------------------------------------------------------- parsing
def _to_datetime(values: pd.Series) -> pd.DatetimeIndex:
    """Epoch ms (or µs when values > 1e14) -> UTC DatetimeIndex."""
    v = pd.to_numeric(values).to_numpy(dtype="int64")
    if len(v) and v.max() > 10**14:
        return pd.DatetimeIndex(pd.to_datetime(v, unit="us", utc=True))
    return pd.DatetimeIndex(pd.to_datetime(v, unit="ms", utc=True))


def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    first = raw[:200].split(b"\n", 1)[0].split(b",", 1)[0].strip()
    has_header = not first.lstrip(b"-").isdigit()
    return pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)


def _zip_csv(content: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        return zf.read(zf.namelist()[0])


def parse_kline_csv(raw: bytes) -> pd.DataFrame:
    """Kline CSV bytes (header optional, ms or µs times) -> OHLCV frame indexed by UTC open_time."""
    df = _read_csv_bytes(raw)
    if df.empty:
        return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC", name="open_time"))
    df = df.iloc[:, : len(KLINE_COLS)]
    df.columns = KLINE_COLS[: df.shape[1]]
    out = df[OHLCV].astype("float64")
    out.index = _to_datetime(df["open_time"]).rename("open_time")
    return out[~out.index.duplicated(keep="last")].sort_index()


def parse_funding_csv(raw: bytes) -> pd.Series:
    """Funding CSV bytes (calc_time, funding_interval_hours, last_funding_rate) -> Series 'rate'."""
    df = _read_csv_bytes(raw)
    if df.empty:
        return pd.Series([], dtype="float64", index=pd.DatetimeIndex([], tz="UTC"), name="rate")
    s = pd.Series(df.iloc[:, -1].astype("float64").to_numpy(), index=_to_datetime(df.iloc[:, 0]), name="rate")
    return s[~s.index.duplicated(keep="last")].sort_index()


# --------------------------------------------------------------------------- http
def _fetch(url: str) -> Optional[bytes]:
    """GET with retry/backoff. Returns None on 404; raises after MAX_RETRIES failures."""
    last: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.content
            last = RuntimeError(f"HTTP {r.status_code} for {url}")
        except requests.RequestException as e:
            last = e
        time.sleep(BACKOFF_SEC * (2 ** attempt))
    raise RuntimeError(f"download failed after {MAX_RETRIES} attempts: {url}") from last


# --------------------------------------------------------------------------- planning
def _month_start(ts: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(year=ts.year, month=ts.month, day=1, tz="UTC")


def _kline_url(sym: str, tf: str, period: str) -> str:
    if len(period) == 7:
        return f"{BASE_URL}/monthly/klines/{sym}/{tf}/{sym}-{tf}-{period}.zip"
    return f"{BASE_URL}/daily/klines/{sym}/{tf}/{sym}-{tf}-{period}.zip"


def _funding_url(sym: str, period: str) -> str:
    return f"{BASE_URL}/monthly/fundingRate/{sym}/{sym}-fundingRate-{period}.zip"


def _kline_task(sym: str, tf: str, month: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp,
                today: pd.Timestamp) -> list[str]:
    """Return the list of period strings (month 'YYYY-MM' or days 'YYYY-MM-DD') to fetch."""
    if month < _month_start(today):
        return [month.strftime("%Y-%m")]
    last = min(end, today) - pd.Timedelta(days=1)  # today's daily file is not published yet
    days = pd.date_range(max(month, start.floor("D")), last, freq="D", tz="UTC")
    return [d.strftime("%Y-%m-%d") for d in days]


# --------------------------------------------------------------------------- download
def download_binance_vision(
    symbols: list[str],
    timeframe: str,
    start: str,
    end: Optional[str],
    data_dir: str | Path,
    workers: int = 8,
) -> None:
    """Download klines + funding into ``{data_dir}/binance_vision`` (parquet, incremental)."""
    root = Path(data_dir) / SOURCE_DIR
    (root / timeframe).mkdir(parents=True, exist_ok=True)
    (root / "funding").mkdir(parents=True, exist_ok=True)
    manifest_path = root / "_manifest.json"
    manifest: dict = read_json(manifest_path, default={}) or {}

    today = utc_now().floor("D")
    start_ts = ensure_utc(start)
    end_ts = today if end is None else min(ensure_utc(end), today + pd.Timedelta(days=1))
    cur = _month_start(today)
    refresh_from = cur - pd.DateOffset(months=REFRESH_MONTHS - 1)
    months = pd.date_range(_month_start(start_ts), _month_start(end_ts - pd.Timedelta(seconds=1)),
                           freq="MS", tz="UTC")

    # jobs: (kind, sym, period, url, key)
    jobs: list[tuple[str, str, str, str, str]] = []
    for sym in symbols:
        for m in months:
            recent = m >= refresh_from
            for p in _kline_task(sym, timeframe, m, start_ts, end_ts, today):
                key = f"kline/{timeframe}/{sym}/{p}"
                if key in manifest and not recent:
                    continue
                jobs.append(("kline", sym, p, _kline_url(sym, timeframe, p), key))
            fkey = f"funding/{sym}/{m.strftime('%Y-%m')}"
            if not (fkey in manifest and not recent):
                jobs.append(("funding", sym, m.strftime("%Y-%m"), _funding_url(sym, m.strftime("%Y-%m")), fkey))

    results: dict[str, list] = {}
    lock = threading.Lock()

    def run(job):
        kind, sym, period, url, key = job
        try:
            content = _fetch(url)
            if content is None and kind == "kline" and len(period) == 7 and \
                    pd.Timestamp(period + "-01", tz="UTC") >= refresh_from:
                # monthly archive not published yet -> fall back to daily files
                m = pd.Timestamp(period + "-01", tz="UTC")
                last = min(end_ts, today, m + pd.DateOffset(months=1)) - pd.Timedelta(days=1)
                frames = []
                for d in pd.date_range(max(m, start_ts.floor("D")), last, freq="D", tz="UTC"):
                    c = _fetch(_kline_url(sym, timeframe, d.strftime("%Y-%m-%d")))
                    if c is not None:
                        frames.append(parse_kline_csv(_zip_csv(c)))
                return job, (pd.concat(frames) if frames else None), True
            if content is None:
                return job, None, True
            raw = _zip_csv(content)
            data = parse_kline_csv(raw) if kind == "kline" else parse_funding_csv(raw)
            return job, data, True
        except Exception as e:  # noqa: BLE001
            log.warning("failed %s: %s", url, e)
            return job, None, False

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for job, data, ok in ex.map(run, jobs):
            with lock:
                results.setdefault(f"{job[0]}:{job[1]}", []).append((job, data, ok))

    # merge into parquet per symbol
    for sym in symbols:
        for kind in ("kline", "funding"):
            items = results.get(f"{kind}:{sym}", [])
            if not items:
                continue
            new = [d for _, d, _ in items if d is not None and len(d)]
            path = (root / timeframe / f"{sym}.parquet") if kind == "kline" else (root / "funding" / f"{sym}.parquet")
            if new:
                parts = new
                if path.exists():
                    old = pd.read_parquet(path)
                    parts = [old if kind == "kline" else old["rate"], *new]
                merged = pd.concat(parts)
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                if kind == "kline":
                    merged.index = merged.index.rename("open_time")
                    merged.to_parquet(path)
                else:
                    merged.rename("rate").to_frame().to_parquet(path)
            for job, d, ok in items:
                if ok:
                    manifest[job[4]] = "ok" if d is not None else "missing"
    atomic_write_json(manifest_path, manifest)
    log.info("binance_vision: %d files processed for %d symbols", len(jobs), len(symbols))


# --------------------------------------------------------------------------- loading
def load_cached_frames(
    root: str | Path, symbols: list[str], timeframe: str
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series]]:
    """Read ``{root}/{tf}/{sym}.parquet`` and ``{root}/funding/{sym}.parquet`` (funding optional)."""
    root = Path(root)
    ohlcv: dict[str, pd.DataFrame] = {}
    funding: dict[str, pd.Series] = {}
    missing = []
    for s in symbols:
        p = root / timeframe / f"{s}.parquet"
        if not p.exists():
            missing.append(s)
            continue
        ohlcv[s] = pd.read_parquet(p)
        fp = root / "funding" / f"{s}.parquet"
        if fp.exists():
            funding[s] = pd.read_parquet(fp)["rate"]
    if missing:
        raise FileNotFoundError(
            f"no cached data for {missing} under {root}/{timeframe}; run `propformer download` first"
        )
    return ohlcv, funding


def load_binance_vision(data_dir: str | Path, symbols: list[str], timeframe: str):
    """Load cached binance_vision data (ohlcv dict, funding dict)."""
    return load_cached_frames(Path(data_dir) / SOURCE_DIR, symbols, timeframe)
