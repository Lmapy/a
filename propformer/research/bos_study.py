"""BOS retest-and-continuation study: grid, baseline, feature buckets and a markdown summary."""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .retest import (OUT_TP, OUT_TIMEOUT, Costs, baseline_trades, chase_trades, retest_trades)
from .structure import atr, bos_events

KS = {"1h": [3, 5, 10, 20], "4h": [2, 3, 5, 10]}
W_BARS = {"1h": 48, "4h": 30}
HOLD = {"1h": 72, "4h": 30}
ZS = [0.0, 0.25, 0.5]
SS = [0.5, 1.0]
RS = [1.0, 2.0, 3.0]
REF = dict(z=0.25, s=0.5, r=2.0)
MIN_TRADES = 300

_DATA: dict = {}  # tf -> {"sym": {name: dict(arrays)}}; filled before forking workers


# ----------------------------------------------------------------------------- data
def load_arrays(tf: str, data_dir: str, symbols: Optional[list[str]] = None) -> dict:
    from ..config import Config
    from ..data.store import load_panel
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    ov = [f"data.data_dir={data_dir}", f"data.timeframe={tf}"]
    cfg = Config.load(str(cfg_path), overrides=ov)
    panel = load_panel(cfg)
    syms = symbols or list(cfg.data.symbols)
    valid = panel.valid()
    out = {}
    ctimes = panel.index + panel.bar_delta
    for s in syms:
        a = panel.sym_idx(s)
        v = valid[:, a]
        # split into contiguous runs of valid bars (never simulate across a data gap)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], v.astype(np.int8), [0]])))
        for q, (lo, hi) in enumerate(zip(edges[0::2], edges[1::2])):
            if hi - lo < 300:
                continue
            out[f"{s}#{q}"] = dict(sym=s, o=panel.open[lo:hi, a].copy(), h=panel.high[lo:hi, a].copy(),
                                   l=panel.low[lo:hi, a].copy(), c=panel.close[lo:hi, a].copy(),
                                   times=ctimes[lo:hi])
    return out


def costs_from_cfg(cfg=None) -> Costs:
    return Costs()


# ----------------------------------------------------------------------------- stats helpers
def _stats(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Aggregate per-trade rows. Needs columns net_r, win, year, symbol (+ optional bars_to_retest)."""
    g = df.groupby(keys, sort=False)
    out = g.agg(n_trades=("net_r", "size"), win_rate=("win", "mean"), mean_net_r=("net_r", "mean"),
                sd=("net_r", "std"))
    out["se"] = out.sd / np.sqrt(out.n_trades)
    out["t_stat"] = out.mean_net_r / out.se.replace(0, np.nan)
    if "bars_to_retest" in df:
        out["median_bars_to_retest"] = g.bars_to_retest.median()
    for col, name in (("year", "frac_positive_years"), ("symbol", "frac_positive_symbols")):
        sub = df.groupby(keys + [col], sort=False).net_r.mean().gt(0).groupby(level=list(range(len(keys)))).mean()
        out[name] = sub
    return out.drop(columns="sd").reset_index()


def _period(times: pd.Series, split: pd.Timestamp) -> np.ndarray:
    return np.where(times.to_numpy() < split.to_datetime64(), "DEV", "VAL")


# ----------------------------------------------------------------------------- per (tf, k) job
def _job_tfk(tf: str, k: int, split_s: str) -> dict:
    split = pd.Timestamp(split_s, tz="UTC").tz_convert("UTC").tz_localize(None)
    costs = costs_from_cfg()
    W, hold = W_BARS[tf], HOLD[tf]
    data = _DATA[tf]
    evs = []
    for key, a in data.items():
        e = bos_events(a["o"], a["h"], a["l"], a["c"], a["times"], a["sym"], tf, k)
        n = len(a["c"])
        e = e[e.t_break + W <= n - 1].copy()  # need the whole retest window observed
        e["seg"] = key
        evs.append(e)
    events = pd.concat(evs, ignore_index=True)
    events["time"] = events.time.dt.tz_convert("UTC").dt.tz_localize(None)
    events["period"] = _period(events.time, split)
    nE = len(events)
    flags = {z: np.zeros(nE, bool) for z in ZS}
    tr_parts, ch_parts = [], []
    for key, a in data.items():
        rows = np.flatnonzero(events.seg.to_numpy() == key)
        if len(rows) == 0:
            continue
        sub = events.iloc[rows]
        ev = dict(t=sub.t_break.to_numpy().astype(np.int64), L=sub.level.to_numpy(float),
                  atr_b=sub.atr_b.to_numpy(float), d=sub.direction.to_numpy(float))
        for z in ZS:
            for s in SS:
                res = retest_trades(a["o"], a["h"], a["l"], a["c"], ev, z, s, RS, W, hold, costs)
                fr, sel, sim = res["fr"], res["sel"], res["sim"]
                if s == SS[0]:
                    flags[z][rows[fr["retested"]]] = True
                keep = sim["ok"] & np.isfinite(sim["net_r"][:, 0])
                for ri, r in enumerate(RS):
                    tr_parts.append(pd.DataFrame({
                        "ev": rows[sel[keep]], "z": z, "s": s, "r": r,
                        "net_r": sim["net_r"][keep, ri], "gross_r": sim["gross_r"][keep, ri],
                        "win": sim["outcome"][keep, ri] == OUT_TP,
                        "timeout": sim["outcome"][keep, ri] == OUT_TIMEOUT,
                        "bars_in_trade": sim["bars_in_trade"][keep, ri],
                        "mfe_r": sim["mfe_r"][keep, ri], "mae_r": sim["mae_r"][keep, ri],
                        "new_extreme": sim["new_extreme"][keep, ri],
                        "bars_to_retest": fr["bars"][sel[keep]], "away_atr": fr["away_atr"][sel[keep]]}))
        for s in SS:
            sim = chase_trades(a["o"], a["h"], a["l"], a["c"], ev, s, RS, hold, costs)["sim"]
            keep = sim["ok"] & np.isfinite(sim["net_r"][:, 0])
            for ri, r in enumerate(RS):
                ch_parts.append(pd.DataFrame({
                    "ev": rows[keep], "z": -1.0, "s": s, "r": r, "net_r": sim["net_r"][keep, ri],
                    "win": sim["outcome"][keep, ri] == OUT_TP}))
    trades = pd.concat(tr_parts, ignore_index=True)
    chase = pd.concat(ch_parts, ignore_index=True)
    for df in (trades, chase):
        for col in ("period", "year", "symbol"):
            df[col] = events[col].to_numpy()[df.ev.to_numpy()]
    # ---- grid rows
    nbos = events.groupby("period").size()
    rr = {(p, z): flags[z][(events.period == p).to_numpy()].mean() for p in ("DEV", "VAL") for z in ZS
          if (events.period == p).any()}
    g1 = _stats(trades, ["period", "z", "s", "r"])
    g1["mode"] = "retest"
    g1["retest_rate"] = [rr.get((p, z), np.nan) for p, z in zip(g1.period, g1.z)]
    g2 = _stats(chase, ["period", "z", "s", "r"])
    g2["mode"] = "chase"
    g2["z"] = np.nan  # z is not used by chase entries
    g2["retest_rate"] = np.nan
    grid = pd.concat([g1, g2], ignore_index=True)
    grid["n_bos"] = grid.period.map(nbos)
    grid.insert(1, "tf", tf)
    grid.insert(2, "k", k)
    # ---- retest rate by z, both periods (diagnostic)
    rr_rows = [dict(period=p, tf=tf, k=k, z=z, n_bos=int(nbos.get(p, 0)), retest_rate=v) for (p, z), v in rr.items()]
    # ---- features on DEV at the reference config
    feats = _features(tf, k, events, flags[REF["z"]], trades)
    return dict(grid=grid, rr=pd.DataFrame(rr_rows), feats=feats, n_events=nE)


def _quartile_bucket(x: pd.Series, name: str) -> pd.Series:
    xs = x.dropna()
    try:
        q, edges = pd.qcut(xs, 4, retbins=True, duplicates="drop")
    except ValueError:
        return pd.Series(np.nan, index=x.index, dtype=object)
    lab = {iv: f"Q{i + 1} [{iv.left:.2f},{iv.right:.2f}]" for i, iv in enumerate(q.cat.categories)}
    return q.map(lab).astype(object).reindex(x.index)


def _fixed_bucket(x: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(x, edges, labels=labels, right=True).astype(object)


def _features(tf: str, k: int, events: pd.DataFrame, flag_ref: np.ndarray, trades: pd.DataFrame) -> pd.DataFrame:
    dev = events.period.to_numpy() == "DEV"
    ev = events[dev].copy()
    ev["ev"] = np.flatnonzero(dev)
    ev["retested"] = flag_ref[dev]
    t = trades[(trades.period == "DEV") & (trades.z == REF["z"]) & (trades.s == REF["s"]) & (trades.r == REF["r"])]
    t = t.merge(ev[["ev", "prominence_atr", "break_dist_atr", "swing_age_bars", "aligned", "choch", "swing_label",
                    "hour"]], on="ev", how="left")
    ev = ev.merge(t[["ev", "net_r", "win", "new_extreme"]], on="ev", how="left")
    specs = []  # (feature, event-level bucket series or None, trade-level bucket series or None)
    for f in ("prominence_atr", "break_dist_atr", "swing_age_bars"):
        edges = None
        b = _quartile_bucket(ev[f], f)
        specs.append((f, b))
    ev["aligned_b"] = np.where(ev.aligned, "aligned", "counter")
    ev["choch_b"] = np.where(ev.choch, "choch", "continuation")
    ev["hour_b"] = pd.cut(ev.hour, [-1, 7, 15, 23], labels=["00-07", "08-15", "16-23"]).astype(object)
    specs += [("aligned", ev.aligned_b), ("choch", ev.choch_b), ("swing_label", ev.swing_label)]
    if tf == "1h":
        specs.append(("hour_band", ev.hour_b))
    rows = []

    def add(feature, bucket, n_bos, rate, tr, newx_col="new_extreme"):
        tr = tr.dropna(subset=["net_r"])
        n = len(tr)
        rows.append(dict(tf=tf, k=k, feature=feature, bucket=bucket, n_bos=n_bos, retest_rate=rate, n_trades=n,
                         win_rate=tr.win.mean() if n else np.nan, mean_net_r=tr.net_r.mean() if n else np.nan,
                         se=(tr.net_r.std() / np.sqrt(n)) if n > 1 else np.nan,
                         new_extreme_rate=tr[newx_col].mean() if n else np.nan))
    for feature, b in specs:
        for lab in sorted([x for x in b.dropna().unique()]):
            m = (b == lab).to_numpy()
            add(feature, lab, int(m.sum()), ev.retested[m].mean(), ev[m])
    wmax = W_BARS[tf]
    away_edges = [-np.inf, 0.5, 1.0, 2.0, 4.0, np.inf]
    away_lab = ["<=0.5", "0.5-1", "1-2", "2-4", ">4"]
    bars_edges = [0, 1, 3, 8, 16, wmax]
    bars_lab = ["1", "2-3", "4-8", "9-16", f"17-{wmax}"]
    for feature, col, edges, labs in (("away_atr", "away_atr", away_edges, away_lab),
                                      ("bars_to_retest", "bars_to_retest", bars_edges, bars_lab)):
        b = _fixed_bucket(t[col], edges, labs)
        for lab in labs:
            m = (b == lab).to_numpy()
            add(feature, lab, np.nan, np.nan, t[m])
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- baseline job
def _job_baseline(tf: str, split_s: str) -> pd.DataFrame:
    split = pd.Timestamp(split_s, tz="UTC").tz_convert("UTC").tz_localize(None)
    costs = costs_from_cfg()
    hold = HOLD[tf]
    tots = sorted(set(round(z + s, 6) for z in ZS for s in SS))
    parts = []
    for key, a in _DATA[tf].items():
        n = len(a["c"])
        A = atr(a["h"], a["l"], a["c"], 14)
        ts = np.arange(14, n - hold - 1, 3)
        if len(ts) == 0:
            continue
        period = _period(pd.Series(pd.DatetimeIndex(a["times"]).tz_localize(None)[ts]), split)
        for d in (1.0, -1.0):
            dv = np.full(len(ts), d)
            for tot in tots:
                sim = baseline_trades(a["o"], a["h"], a["l"], a["c"], A, ts, dv, tot, RS, hold, costs)
                for ri, r in enumerate(RS):
                    ok = sim["ok"]
                    parts.append(pd.DataFrame({
                        "period": period[ok], "tot": tot, "r": r, "net_r": sim["net_r"][ok, ri],
                        "gross_r": sim["gross_r"][ok, ri], "win": sim["outcome"][ok, ri] == OUT_TP,
                        "gross_win": sim["gross_r"][ok, ri] > 0,
                        "timeout": sim["outcome"][ok, ri] == OUT_TIMEOUT}))
    df = pd.concat(parts, ignore_index=True)
    g = df.groupby(["period", "tot", "r"]).agg(n=("net_r", "size"), win_rate=("win", "mean"),
                                               mean_net_r=("net_r", "mean"), mean_gross_r=("gross_r", "mean"),
                                               timeout_rate=("timeout", "mean")).reset_index()
    g.insert(1, "tf", tf)
    return g.rename(columns={"tot": "z_plus_s"})


def _run_job(args):
    kind = args[0]
    if kind == "tfk":
        return ("tfk",) + args[1:3] + (_job_tfk(*args[1:]),)
    return ("base", args[1], None, _job_baseline(*args[1:]))


# ----------------------------------------------------------------------------- summary
def _md(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    if df.empty:
        return "(none)\n"
    cols = list(df.columns)

    def f(v, c):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            return f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}"
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r[c], c) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_summary(out: Path, grid: pd.DataFrame, base: pd.DataFrame, feats: pd.DataFrame, rrdf: pd.DataFrame,
                  split: str) -> None:
    L = [f"# BOS retest study (DEV < {split} <= VAL)\n"]
    keys = ["tf", "k", "z", "s", "r"]
    for tf in grid.tf.unique():
        L.append(f"\n## {tf}\n")
        g = grid[grid.tf == tf]
        rt = g[g["mode"] == "retest"]
        dev = rt[(rt.period == "DEV") & (rt.n_trades >= MIN_TRADES)].sort_values("mean_net_r", ascending=False)
        top = dev.head(10)
        val = rt[rt.period == "VAL"].set_index(keys)
        t = top[keys + ["n_trades", "win_rate", "mean_net_r", "t_stat", "frac_positive_years",
                        "frac_positive_symbols"]].copy()
        t.columns = keys + ["n_dev", "win_dev", "net_r_dev", "t_dev", "fpy_dev", "fps_dev"]
        for c_src, c_dst in (("n_trades", "n_val"), ("win_rate", "win_val"), ("mean_net_r", "net_r_val"),
                             ("t_stat", "t_val")):
            t[c_dst] = [val[c_src].get(tuple(x), np.nan) for x in top[keys].itertuples(index=False)]
        L.append(f"### Top 10 DEV retest configs by mean_net_r (n_trades >= {MIN_TRADES}), VAL alongside\n")
        L.append(_md(t))
        ch = g[g["mode"] == "chase"].set_index(["period", "k", "s", "r"])
        if len(top):
            b = top.iloc[0]
            L.append("### Baseline vs best DEV config vs matching chase\n")
            rows = []
            for p in ("DEV", "VAL"):
                bb = base[(base.tf == tf) & (base.period == p) & (np.isclose(base.z_plus_s, b.z + b.s)) &
                          (base.r == b.r)]
                rr_ = rt[(rt.period == p) & (rt.k == b.k) & (rt.z == b.z) & (rt.s == b.s) & (rt.r == b.r)]
                cc = ch.loc[(p, b.k, b.s, b.r)] if (p, b.k, b.s, b.r) in ch.index else None
                if len(bb):
                    rows.append(dict(period=p, what="baseline", n=bb.n.iloc[0], win=bb.win_rate.iloc[0],
                                     net_r=bb.mean_net_r.iloc[0]))
                if len(rr_):
                    rows.append(dict(period=p, what=f"best retest k={b.k:.0f} z={b.z} s={b.s} r={b.r:.0f}",
                                     n=rr_.n_trades.iloc[0], win=rr_.win_rate.iloc[0], net_r=rr_.mean_net_r.iloc[0]))
                if cc is not None:
                    rows.append(dict(period=p, what="chase same k,s,r", n=cc.n_trades, win=cc.win_rate,
                                     net_r=cc.mean_net_r))
            L.append(_md(pd.DataFrame(rows)))
        L.append("### Retest rate by k and z\n")
        r2 = rrdf[rrdf.tf == tf].pivot_table(index=["period", "k"], columns="z", values="retest_rate").reset_index()
        r2.columns = [f"z={c}" if isinstance(c, float) else c for c in r2.columns]
        L.append(_md(r2))
        if len(top):
            kb = int(top.iloc[0].k)
            L.append(f"### Feature buckets (DEV, k={kb}, z=0.25 s=0.5 r=2)\n")
            ft = feats[(feats.tf == tf) & (feats.k == kb)].drop(columns=["tf", "k"])
            L.append(_md(ft))
    (out / "summary.md").write_text("\n".join(L))


# ----------------------------------------------------------------------------- driver
def run_study(timeframes: list[str], split: str, out: str | Path, symbols: Optional[list[str]] = None,
              data_dir: str = "data", workers: int = 4) -> dict:
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for tf in timeframes:
        _DATA[tf] = load_arrays(tf, data_dir, symbols)
        print(f"[bos] loaded {tf}: {len(_DATA[tf])} symbols", flush=True)
    jobs = [("tfk", tf, k, split) for tf in timeframes for k in KS[tf]] + [("base", tf, split) for tf in timeframes]
    ctx = mp.get_context("fork")
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for r in ex.map(_run_job, jobs):
            print(f"[bos] done {r[0]} {r[1]} {r[2]} ({time.time() - t0:.0f}s)", flush=True)
            results.append(r)
    grid = pd.concat([r[3]["grid"] for r in results if r[0] == "tfk"], ignore_index=True)
    rrdf = pd.concat([r[3]["rr"] for r in results if r[0] == "tfk"], ignore_index=True)
    feats = pd.concat([r[3]["feats"] for r in results if r[0] == "tfk"], ignore_index=True)
    base = pd.concat([r[3] for r in results if r[0] == "base"], ignore_index=True)
    cols = ["period", "tf", "k", "z", "s", "r", "mode", "n_bos", "retest_rate", "n_trades", "win_rate", "mean_net_r",
            "se", "t_stat", "median_bars_to_retest", "frac_positive_years", "frac_positive_symbols"]
    grid = grid[cols].sort_values(["tf", "k", "mode", "period", "z", "s", "r"])
    grid.to_csv(out / "grid.csv", index=False)
    base.to_csv(out / "baseline.csv", index=False)
    feats.to_csv(out / "features.csv", index=False)
    rrdf.to_csv(out / "retest_rate.csv", index=False)
    write_summary(out, grid, base, feats, rrdf, split)
    print(f"[bos] wrote {out} in {time.time() - t0:.0f}s", flush=True)
    return dict(grid=grid, baseline=base, features=feats, retest_rate=rrdf)
