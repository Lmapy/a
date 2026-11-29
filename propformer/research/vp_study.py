"""Volume-profile strategy study: per-day fixed-range profiles (prior session / prior 3 days), nine strategies."""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .retest import Costs
from .volume_profile import build_profile, shape
from .vp_strategies import STRATEGIES, day_trades

BPD = 48  # 30m bars per UTC day
VARIANTS = {"SESSION": 48, "ROLL3D": 144}
MIN_RANK_N = 200
_DATA: dict = {}


# ----------------------------------------------------------------------------- data
def load_arrays(tf: str, data_dir: str, symbols: Optional[list[str]] = None) -> dict:
    from ..config import Config
    from ..data.store import load_panel
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    cfg = Config.load(str(cfg_path), overrides=[f"data.data_dir={data_dir}", f"data.timeframe={tf}"])
    panel = load_panel(cfg)
    syms = symbols or list(cfg.data.symbols)
    valid = panel.valid() & np.isfinite(panel.volume)
    out = {}
    for s in syms:
        a = panel.sym_idx(s)
        v = valid[:, a]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], v.astype(np.int8), [0]])))
        for q, (lo, hi) in enumerate(zip(edges[0::2], edges[1::2])):
            if hi - lo < BPD * 4:
                continue
            out[f"{s}#{q}"] = dict(sym=s, o=panel.open[lo:hi, a].copy(), h=panel.high[lo:hi, a].copy(),
                                   l=panel.low[lo:hi, a].copy(), c=panel.close[lo:hi, a].copy(),
                                   v=panel.volume[lo:hi, a].copy(), times=panel.index[lo:hi])
    return out


# ----------------------------------------------------------------------------- per-day logic
def day_levels(o, h, l, v, s: int, n_prior: int):
    """Profile and shape used for the day whose first bar is index s: bars [s-n_prior, s) only."""
    if s - n_prior < 0:
        return None, None
    pr = build_profile(o, h, l, v, s - n_prior, s)
    if pr is None:
        return None, None
    return pr, shape(pr)


def segment_days(a: dict, variant: str, costs: Costs, symbol: Optional[str] = None):
    """Yield (date, profile, shape, trades) for each complete day with a complete prior range."""
    t = pd.DatetimeIndex(a["times"])
    day = t.floor("D")
    dn = day.values
    starts = np.flatnonzero(np.concatenate([[True], dn[1:] != dn[:-1]]))
    ends = np.concatenate([starts[1:], [len(t)]])
    npri = VARIANTS[variant]
    for s, e in zip(starts, ends):
        if e - s != BPD or t[s] != day[s]:
            continue
        if s - npri < 0 or t[s - npri] != day[s] - pd.Timedelta(days=npri // BPD):
            continue
        pr, shp = day_levels(a["o"], a["h"], a["l"], a["v"], s, npri)
        if pr is None:
            continue
        tr = day_trades(a["o"][s:e], a["h"][s:e], a["l"][s:e], a["c"][s:e], pr, shp, costs)
        yield day[s], pr, shp, tr


def _job(key: str, variant: str) -> tuple:
    a = _DATA[key]
    costs = Costs()
    rows, shapes = [], []
    for date, pr, shp, trades in segment_days(a, variant, costs):
        shapes.append((a["sym"], variant, date, shp.kind, len(shp.thin) > 0))
        for r in trades:
            r.update(variant=variant, symbol=a["sym"], date=date, shape=shp.kind)
            rows.append(r)
    return rows, shapes


# ----------------------------------------------------------------------------- stats
def _agg(g: pd.DataFrame) -> dict:
    n = len(g)
    sd = g.net_r.std() if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    out = dict(n=n, win_rate=(g.outcome == "tp").mean(), expected_win=(1.0 / (1.0 + g.k)).mean(),
               mean_k=g.k.mean(), mean_gross_r=g.gross_r.mean(), mean_net_r=g.net_r.mean(), se_net=se,
               t_net=g.net_r.mean() / se if se and se > 0 else np.nan)
    out["excess_win"] = out["win_rate"] - out["expected_win"]
    return out


def make_stats(trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["period", "strategy", "variant", "target_name"]
    for key, g in trades.groupby(keys, sort=True):
        for dirn in ("long", "short", "both"):
            gg = g if dirn == "both" else g[g.direction == dirn]
            if len(gg) == 0:
                continue
            r = dict(zip(keys, key))
            r["direction"] = dirn
            r.update(_agg(gg))
            r["reached_target_eod_rate"] = (gg.reached_target_eod.astype(float).mean()
                                            if r["strategy"] == "EIGHTY" else np.nan)
            rows.append(r)
    cols = ["period", "strategy", "variant", "direction", "target_name", "n", "win_rate", "expected_win",
            "excess_win", "mean_k", "mean_gross_r", "mean_net_r", "se_net", "t_net", "reached_target_eod_rate"]
    return pd.DataFrame(rows)[cols]


def _fmt(df: pd.DataFrame, cols) -> str:
    d = df[cols].copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.4f}" if abs(x) < 10 else f"{x:.1f}")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in d.itertuples(index=False)) + "\n"


def write_summary(stats: pd.DataFrame, shapes: pd.DataFrame, out: Path, split: str, meta: str) -> None:
    L = [f"# Volume-profile strategy study\n\n{meta}\n\nDEV < {split} <= VAL. Net of fees/slippage (retest.Costs). "
         "expected_win = mean 1/(1+k) (random-walk benchmark).\n"]
    both = stats[stats.direction == "both"]
    cols = ["strategy", "variant", "target_name", "period", "n", "win_rate", "expected_win", "excess_win",
            "mean_k", "mean_gross_r", "mean_net_r", "t_net"]
    L.append("\n## Shape frequencies (profile of the prior range)\n")
    if len(shapes):
        sf = shapes.groupby(["variant", "shape"]).size().unstack(fill_value=0)
        fr = sf.div(sf.sum(1), axis=0).round(4)
        fr["n_profiles"] = sf.sum(1)
        fr["frac_with_thin_zone"] = shapes.groupby("variant").has_thin.mean().round(4)
        L.append(fr.reset_index().pipe(lambda d: _fmt(d, list(d.columns))))
    L.append("\n## 80% rule check (EIGHTY)\n")
    e = both[both.strategy == "EIGHTY"]
    if len(e):
        L.append(_fmt(e, ["variant", "period", "n", "reached_target_eod_rate", "win_rate", "expected_win",
                           "mean_net_r", "t_net"]))
        L.append("\nreached_target_eod_rate = fraction of triggers in which the opposite value-area edge traded "
                 "later the same day (stop ignored); the claim is ~80%.\n")
    L.append("\n## Per strategy and variant: DEV vs VAL\n")
    for st in STRATEGIES:
        s = both[both.strategy == st].sort_values(["variant", "target_name", "period"])
        if len(s):
            L.append(f"\n### {st}\n")
            L.append(_fmt(s, cols))
    L.append(f"\n## Ranking by DEV mean_net_r (n >= {MIN_RANK_N}), VAL alongside\n")
    dev = both[(both.period == "DEV") & (both.n >= MIN_RANK_N)]
    val = both[both.period == "VAL"].set_index(["strategy", "variant", "target_name"])
    rk = []
    for r in dev.sort_values("mean_net_r", ascending=False).itertuples():
        k = (r.strategy, r.variant, r.target_name)
        v = val.loc[k] if k in val.index else None
        rk.append(dict(strategy=r.strategy, variant=r.variant, target=r.target_name, dev_n=r.n,
                       dev_win=r.win_rate, dev_exp_win=r.expected_win, dev_net_r=r.mean_net_r, dev_t=r.t_net,
                       val_n=v.n if v is not None else np.nan, val_win=v.win_rate if v is not None else np.nan,
                       val_exp_win=v.expected_win if v is not None else np.nan,
                       val_net_r=v.mean_net_r if v is not None else np.nan,
                       val_t=v.t_net if v is not None else np.nan))
    if rk:
        d = pd.DataFrame(rk)
        L.append(_fmt(d, list(d.columns)))
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------- driver
def run_study(split: str = "2025-01-01", out: str = "artifacts/research/vp", symbols: Optional[list[str]] = None,
              data_dir: str = "data", tf: str = "30m", workers: Optional[int] = None) -> dict:
    t0 = time.time()
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    _DATA.clear()
    _DATA.update(load_arrays(tf, data_dir, symbols))
    jobs = [(k, v) for k in _DATA for v in VARIANTS]
    workers = workers or min(len(jobs), max(1, (mp.cpu_count() or 1)))
    rows, shp = [], []
    if workers > 1 and "fork" in mp.get_all_start_methods():
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            for r, s in ex.map(_job, [j[0] for j in jobs], [j[1] for j in jobs]):
                rows += r
                shp += s
    else:
        for k, v in jobs:
            r, s = _job(k, v)
            rows += r
            shp += s
    trades = pd.DataFrame(rows)
    shapes = pd.DataFrame(shp, columns=["symbol", "variant", "date", "shape", "has_thin"])
    if len(trades) == 0:
        raise RuntimeError("no trades produced")
    trades["year"] = trades.date.dt.year
    d = trades.date.dt.tz_localize(None) if trades.date.dt.tz is not None else trades.date
    trades["period"] = np.where(d < pd.Timestamp(split), "DEV", "VAL")
    if "reached_target_eod" not in trades:
        trades["reached_target_eod"] = np.nan
    trades = trades.rename(columns={"j": "entry_bar"})
    trades["date"] = trades.date.dt.strftime("%Y-%m-%d")
    cols = ["strategy", "variant", "symbol", "date", "direction", "shape", "target_name", "entry", "stop", "target",
            "k", "outcome", "gross_r", "net_r", "reached_target_eod", "bars_held", "year", "period"]
    trades = trades[cols]
    trades.to_csv(outp / "trades.csv", index=False)
    stats = make_stats(trades)
    stats.to_csv(outp / "stats.csv", index=False)
    meta = f"Symbols: {sorted({v['sym'] for v in _DATA.values()})}; {len(trades)} trades; {len(shapes)} profiles."
    write_summary(stats, shapes, outp, split, meta)
    print(f"vp study done in {time.time() - t0:.0f}s: {len(trades)} trades -> {outp}")
    return dict(trades=trades, stats=stats, shapes=shapes)
