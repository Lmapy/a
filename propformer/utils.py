"""Small shared helpers: time, symbols, logging, seeding, devices, JSON state."""
from __future__ import annotations

import json
import logging
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_TF_RE = re.compile(r"^(\d+)([mhdw])$")
_TF_UNIT = {"m": 60, "h": 3600, "d": 86400, "w": 604800}


# --------------------------------------------------------------------------- time
def timeframe_to_seconds(tf: str) -> int:
    m = _TF_RE.match(tf.strip())
    if not m:
        raise ValueError(f"unsupported timeframe {tf!r} (use e.g. 15m, 1h, 4h, 1d)")
    return int(m.group(1)) * _TF_UNIT[m.group(2)]


def timeframe_to_timedelta(tf: str) -> pd.Timedelta:
    return pd.Timedelta(seconds=timeframe_to_seconds(tf))


def ensure_utc(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def firm_day_key(ts: Any, tz: str = "UTC", reset_hour: int = 0) -> str:
    """ISO date of the firm trading day containing ``ts`` (day starts at reset_hour local)."""
    local = ensure_utc(ts).tz_convert(tz)
    return (local - pd.Timedelta(hours=reset_hour)).date().isoformat()


def next_reset(ts: Any, tz: str = "UTC", reset_hour: int = 0) -> pd.Timestamp:
    """First daily-reset instant strictly after ``ts`` (returned in UTC)."""
    local = ensure_utc(ts).tz_convert(tz)
    day = (local - pd.Timedelta(hours=reset_hour)).date()
    for add in (1, 2):
        d = pd.Timestamp(day) + pd.Timedelta(days=add)
        cand = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=reset_hour).tz_localize(
            tz, nonexistent="shift_forward", ambiguous=False
        )
        if cand > local:
            return cand.tz_convert("UTC")
    raise RuntimeError("unreachable")


def floor_to_bar(ts: Any, timeframe: str) -> pd.Timestamp:
    return ensure_utc(ts).floor(timeframe_to_timedelta(timeframe))


# --------------------------------------------------------------------------- symbols
_QUOTES = ("USDT", "USDC", "USD")


def to_ccxt_symbol(sym: str) -> str:
    """'BTCUSDT' -> 'BTC/USDT:USDT' (ccxt unified linear-perp symbol)."""
    if "/" in sym:
        return sym
    for q in _QUOTES:
        if sym.endswith(q) and len(sym) > len(q):
            return f"{sym[: -len(q)]}/{q}:{q}"
    raise ValueError(f"cannot map {sym!r} to a ccxt perp symbol")


def from_ccxt_symbol(sym: str) -> str:
    """'BTC/USDT:USDT' -> 'BTCUSDT'."""
    if "/" not in sym:
        return sym
    base, rest = sym.split("/", 1)
    quote = rest.split(":", 1)[0]
    return f"{base}{quote}"


# --------------------------------------------------------------------------- logging
_LOG_READY = False


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> None:
    global _LOG_READY
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    _LOG_READY = True


def get_logger(name: str) -> logging.Logger:
    if not _LOG_READY:
        setup_logging()
    return logging.getLogger(name)


# --------------------------------------------------------------------------- torch helpers
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def resolve_device(pref: str = "auto"):
    import torch

    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if pref in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref in ("cuda", "mps"):
        logging.getLogger(__name__).warning("device %s unavailable, using cpu", pref)
    return torch.device("cpu")


# --------------------------------------------------------------------------- json state
def atomic_write_json(path: str | Path, obj: Any) -> None:
    """Write JSON atomically (temp file + replace) so a crash never corrupts state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(8):  # Windows: replace fails while another process has the target open
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))
