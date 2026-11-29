"""ccxt-based market data: historical download and the live "recent bars" feed."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ..types import MarketPanel
from ..utils import (atomic_write_json, ensure_utc, floor_to_bar, get_logger, timeframe_to_timedelta,
                     to_ccxt_symbol, utc_now)

log = get_logger(__name__)

# page sizes per exchange (module constants; conservative for OKX)
PAGE_LIMITS = {"okx": 100, "bybit": 1000, "binance": 1000, "binanceusdm": 1000, "bitget": 200}
DEFAULT_LIMIT = 500
MAX_PAGES = 5000
OHLCV = ["open", "high", "low", "close", "volume"]


def make_exchange(exchange_id: str, api_key: Optional[str] = None, secret: Optional[str] = None,
                  password: Optional[str] = None, testnet: bool = False):
    """Create a ccxt exchange configured for linear perpetual swaps."""
    import ccxt

    cls = getattr(ccxt, exchange_id)
    params: dict[str, Any] = {"enableRateLimit": True, "options": {"defaultType": "swap"}}
    if api_key:
        params["apiKey"] = api_key
    if secret:
        params["secret"] = secret
    if password:
        params["password"] = password
    ex = cls(params)
    if testnet:
        ex.set_sandbox_mode(True)
    return ex


def _limit(exchange) -> int:
    return PAGE_LIMITS.get(getattr(exchange, "id", ""), DEFAULT_LIMIT)


def _rows_to_frame(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC", name="open_time"))
    df = pd.DataFrame(rows).iloc[:, :6]
    df.columns = ["ts", *OHLCV]
    idx = pd.DatetimeIndex(pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True), name="open_time")
    out = df[OHLCV].astype("float64")
    out.index = idx
    return out[~out.index.duplicated(keep="last")].sort_index()


def _fetch_ohlcv_range(exchange, symbol: str, timeframe: str, since_ms: int, end_ms: Optional[int]) -> pd.DataFrame:
    """Paginate forward from since_ms until end_ms (exclusive) or no more data."""
    ccxt_sym = to_ccxt_symbol(symbol)
    step = int(timeframe_to_timedelta(timeframe).total_seconds() * 1000)
    limit = _limit(exchange)
    rows: list = []
    cursor = since_ms
    for _ in range(MAX_PAGES):
        page = exchange.fetch_ohlcv(ccxt_sym, timeframe, since=cursor, limit=limit)
        if not page:
            break
        rows.extend(page)
        last = int(page[-1][0])
        if last + step <= cursor:  # no progress
            break
        cursor = last + step
        if end_ms is not None and cursor >= end_ms:
            break
    df = _rows_to_frame(rows)
    if end_ms is not None and len(df):
        df = df[df.index < pd.Timestamp(end_ms, unit="ms", tz="UTC")]
    return df


def _fetch_funding(exchange, symbol: str, since_ms: int, end_ms: Optional[int]) -> pd.Series:
    """Funding history (best effort): Series 'rate' indexed by UTC time; empty on failure."""
    empty = pd.Series([], dtype="float64", index=pd.DatetimeIndex([], tz="UTC"), name="rate")
    if not getattr(exchange, "has", {}).get("fetchFundingRateHistory"):
        return empty
    ccxt_sym = to_ccxt_symbol(symbol)
    rows: list = []
    cursor = since_ms
    try:
        for _ in range(MAX_PAGES):
            page = exchange.fetch_funding_rate_history(ccxt_sym, since=cursor, limit=200)
            if not page:
                break
            rows.extend(page)
            last = int(page[-1]["timestamp"])
            if last < cursor or (end_ms is not None and last >= end_ms):
                break
            cursor = last + 1
    except Exception as e:  # noqa: BLE001
        log.warning("funding history unavailable for %s: %s", symbol, e)
    if not rows:
        return empty
    s = pd.Series(
        [float(r["fundingRate"]) for r in rows],
        index=pd.DatetimeIndex(pd.to_datetime([int(r["timestamp"]) for r in rows], unit="ms", utc=True)),
        name="rate",
    )
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if end_ms is not None:
        s = s[s.index < pd.Timestamp(end_ms, unit="ms", tz="UTC")]
    return s


def download_ccxt(exchange_id: str, symbols: list[str], timeframe: str, start: str,
                  end: Optional[str], data_dir: str | Path, exchange=None) -> None:
    """Download OHLCV + funding via ccxt into ``{data_dir}/ccxt_{exchange_id}/`` (parquet)."""
    ex = exchange or make_exchange(exchange_id)
    root = Path(data_dir) / f"ccxt_{exchange_id}"
    (root / timeframe).mkdir(parents=True, exist_ok=True)
    (root / "funding").mkdir(parents=True, exist_ok=True)
    since = int(ensure_utc(start).timestamp() * 1000)
    end_ms = None if end is None else int(ensure_utc(end).timestamp() * 1000)
    # never store the in-progress bar
    closed_ms = int(floor_to_bar(utc_now(), timeframe).timestamp() * 1000)
    end_ms = closed_ms if end_ms is None else min(end_ms, closed_ms)
    for sym in symbols:
        df = _fetch_ohlcv_range(ex, sym, timeframe, since, end_ms)
        if df.empty:
            log.warning("ccxt %s: no data for %s", exchange_id, sym)
            continue
        df.to_parquet(root / timeframe / f"{sym}.parquet")
        fund = _fetch_funding(ex, sym, since, end_ms)
        if len(fund):
            fund.to_frame().to_parquet(root / "funding" / f"{sym}.parquet")
        log.info("ccxt %s %s: %d bars", exchange_id, sym, len(df))
    atomic_write_json(root / "_manifest.json", {"timeframe": timeframe, "start": start, "end": end})


def fetch_recent_panel(exchange, symbols: list[str], timeframe: str, n_bars: int,
                       now: Optional[pd.Timestamp] = None) -> MarketPanel:
    """Last ``n_bars`` CLOSED bars per symbol (the in-progress bar is dropped)."""
    now_ts = ensure_utc(now) if now is not None else utc_now()
    delta = timeframe_to_timedelta(timeframe)
    cur_open = floor_to_bar(now_ts, timeframe)  # open of the in-progress bar
    since = cur_open - delta * (n_bars + 2)
    since_ms = int(since.timestamp() * 1000)
    cur_ms = int(cur_open.timestamp() * 1000)
    ohlcv: dict[str, pd.DataFrame] = {}
    funding: dict[str, pd.Series] = {}
    for sym in symbols:
        df = _fetch_ohlcv_range(exchange, sym, timeframe, since_ms, None)
        df = df[df.index < cur_open].tail(n_bars)
        ohlcv[sym] = df
        try:
            f = _fetch_funding(exchange, sym, since_ms, cur_ms)
        except Exception as e:  # noqa: BLE001
            log.warning("funding fetch failed for %s: %s", sym, e)
            f = None
        if f is not None and len(f):
            funding[sym] = f
    return MarketPanel.from_frames(ohlcv, timeframe, funding=funding or None)
