"""Pre-registered BOS+retest rules (fixed from 2021-2024 feature splits), evaluated once on 2025-2026.

Usage:  python scripts/bos_retest_rules.py [DATA_DIR]   (default: data)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without installing
import numpy as np, pandas as pd
from propformer.research import bos_study as bs
from propformer.research.structure import bos_events
from propformer.research.retest import retest_trades, OUT_TP

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
SPLIT = pd.Timestamp("2025-01-01", tz="UTC"); RS = np.array([1.0, 2.0, 3.0]); Z, S = 0.25, 1.0

def trades(tf, k):
    data = bs.load_arrays(tf, DATA_DIR); W, hold = bs.W_BARS[tf], bs.HOLD[tf]; costs = bs.costs_from_cfg()
    out = []
    for key, a in data.items():
        e = bos_events(a["o"], a["h"], a["l"], a["c"], a["times"], a["sym"], tf, k)
        e = e[e.t_break + W <= len(a["c"]) - 1].reset_index(drop=True)
        if not len(e):
            continue
        ev = dict(t=e.t_break.to_numpy().astype(np.int64), L=e.level.to_numpy(float),
                  atr_b=e.atr_b.to_numpy(float), d=e.direction.to_numpy(float))
        res = retest_trades(a["o"], a["h"], a["l"], a["c"], ev, Z, S, RS, W, hold, costs)
        fr, sel, sim = res["fr"], res["sel"], res["sim"]
        keep = sim["ok"] & np.isfinite(sim["net_r"][:, 0]); idx = sel[keep]
        df = e.iloc[idx][["symbol", "time", "direction", "break_dist_atr", "aligned", "year"]].reset_index(drop=True)
        df["bars_to_retest"] = fr["bars"][idx]
        for ri, r in enumerate(RS):
            df[f"r{int(r)}"] = sim["net_r"][keep, ri]; df[f"w{int(r)}"] = sim["outcome"][keep, ri] == OUT_TP
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    df["period"] = np.where(pd.to_datetime(df.time, utc=True) < SPLIT, "2021-24", "2025-26")
    return df

def row(name, d):
    o = {"rule": name}
    for p in ("2021-24", "2025-26"):
        x = d[d.period == p]; n = len(x)
        o[f"{p} n"] = n
        if n:
            o[f"{p} win@2R"] = round(x.w2.mean(), 3)
            for r in (1, 2, 3):
                m, se = x[f"r{r}"].mean(), x[f"r{r}"].std(ddof=1) / np.sqrt(max(n, 2))
                o[f"{p} R@{r}R"] = f"{m:+.3f} (t={m / se:+.1f})"
    return o

rows = []
for tf, k in (("1h", 20), ("4h", 10)):
    d = trades(tf, k)
    rows.append(row(f"{tf} k={k} ALL breaks (reference)", d))
    rows.append(row(f"{tf} R1 trend-aligned", d[d.aligned]))
    if tf == "1h":
        r2 = d[d.aligned & d.bars_to_retest.between(2, 8)]
        rows.append(row("1h R2 aligned + retest 2-8 bars", r2))
        rows.append(row("1h R3 R2 + break >= 0.9 ATR", r2[r2.break_dist_atr >= 0.9]))
        v = r2[r2.period == "2025-26"]; print("R2 2025-26 by year R@2R:", v.groupby("year").r2.agg(["count", "mean"]).round(3).to_dict())
res = pd.DataFrame(rows)
pd.set_option("display.width", 250); print(res.to_string(index=False))
print("(written to stdout only)")
