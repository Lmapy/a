"""Market-map study: what the input map says about where price goes next (model-free).

At every (4h bar t, asset) we read the *input* market map (see ``features.market_map``) and classify the
situation: position inside the value area of each volume window, volume node (LVN..HVN) at the price,
thin / thick pockets above and below, nearby swing-structure levels. We then compare what happened over
the next H bars (``features.future_map`` targets and triple-barrier labels) across situations, DEV vs VAL,
with month-clustered t-statistics. No model is trained.

Map encoding recap (see ``market_map.py``): the vp / tpo layers store ``log1p(bins * share)`` of the
window's volume (share per bin of the total window volume, volume outside the +/- span is simply not
shown); ``expm1(x) / bins`` recovers the share exactly up to float16 rounding. Only the four structure
layers are clipped (``LAYER_CLIP``); they hold ``sum(k / kmax * exp(-age / decay))`` of the levels in a bin.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

HOLDOUT_START = "2026-06-01"
WINDOWS = ("4h", "1d", "7d", "30d")
POCKET_WINDOWS = ("7d", "30d")
KS = (1, 2, 3)
LEVEL_MIN = 0.05  # structure weight above which a level counts as active (k=kmax: age < ~180 bars)
MIN_N = 100  # min samples per period for a finding to be called stable
VA_FRAC = 0.70
VA_CATS = ["below_VAL", "VAL_to_POC", "POC_to_VAH", "above_VAH"]
NODE_CATS = ["LVN", "q2", "q3", "q4", "HVN"]
POCKET_CATS = ["thin", "normal", "thick"]
DIST_CATS = ["(0,1]", "(1,2]", "(2,4]", "none_4"]
POC_DIST_CATS = ["poc_far_above", "poc_above_1_3", "poc_near", "poc_below_1_3", "poc_far_below"]
KEY_OUTCOMES = ["up_2", "dn_2", "range", "long_r", "short_r", "poc_touch_7d", "poc_touch_30d"]


# ----------------------------------------------------------------------------- pure helpers
def invert_shares(x: np.ndarray, bins: int) -> np.ndarray:
    """Invert ``log1p(bins * share)`` -> share of the window's volume per bin (float64, >= 0)."""
    return np.maximum(np.expm1(np.asarray(x, np.float64)), 0.0) / bins


def value_area(share: np.ndarray, frac: float = VA_FRAC, pos: Optional[float] = None):
    """Vectorised POC / value area of profiles ``share`` (N, bins) (volume per bin, any scale).

    POC = first bin of max volume. The area grows from the POC, each step adding the neighbouring bin with
    more volume (ties: the upper one; at an edge: the only neighbour) until it holds ``frac`` of the total
    in-window volume. Returns ``(poc, lo, hi, cat, valid)``: bin indices (hi inclusive), category index into
    ``VA_CATS`` of price position ``pos`` (bin-edge coordinate; default the window centre, i.e. offset 0),
    and ``valid`` = row has volume. Position: below ``lo`` -> below_VAL; below the POC bin centre ->
    VAL_to_POC; below ``hi + 1`` -> POC_to_VAH; else above_VAH."""
    s = np.asarray(share, np.float64)
    N, B = s.shape
    pos = B / 2.0 if pos is None else pos
    tot = s.sum(1)
    valid = tot > 0
    poc = s.argmax(1)
    rows = np.arange(N)
    lo = poc.copy()
    hi = poc.copy()
    acc = s[rows, poc].copy()
    target = frac * tot
    for _ in range(B):
        need = valid & (acc < target - 1e-12 * np.maximum(tot, 1e-300))
        can_l, can_h = lo > 0, hi < B - 1
        need &= can_l | can_h
        if not need.any():
            break
        lv = np.where(can_l, s[rows, np.maximum(lo - 1, 0)], -1.0)
        hv = np.where(can_h, s[rows, np.minimum(hi + 1, B - 1)], -1.0)
        go_h = hv >= lv
        add_h, add_l = need & go_h, need & ~go_h
        hi = np.where(add_h, hi + 1, hi)
        lo = np.where(add_l, lo - 1, lo)
        acc = acc + np.where(add_h, hv, 0.0) + np.where(add_l, lv, 0.0)
    cat = np.where(pos < lo, 0, np.where(pos < poc + 0.5, 1, np.where(pos < hi + 1, 2, 3)))
    return poc, lo, hi, cat, valid


def cluster_stats(y: np.ndarray, d: np.ndarray, g: np.ndarray, n_clusters: Optional[int] = None):
    """Mean of y in category d, difference vs the unconditional mean of y, cluster-robust t-stat.

    OLS y = a + b d with CR1 cluster-robust variance (clusters g, integer ids >= 0, e.g. calendar month);
    the difference to the unconditional mean is (1 - p) b with p = share of d, which has the same t.
    Returns (n_cat, mean_cat, mean_all, diff, t); NaN y entries are dropped."""
    m = np.isfinite(y)
    y, d, g = y[m].astype(np.float64), d[m].astype(bool), g[m]
    N = len(y)
    nc = int(d.sum())
    mean_all = float(y.mean()) if N else np.nan
    if nc == 0:
        return 0, np.nan, mean_all, np.nan, np.nan
    mean_cat = float(y[d].mean())
    if nc == N:
        return nc, mean_cat, mean_all, 0.0, np.nan
    mean_rest = float(y[~d].mean())
    b = mean_cat - mean_rest
    diff = b * (N - nc) / N
    e = y - np.where(d, mean_cat, mean_rest)
    ug, inv = np.unique(g, return_inverse=True)
    G = len(ug)
    if G < 2:
        return nc, mean_cat, mean_all, diff, np.nan
    s0 = np.bincount(inv, weights=e, minlength=G)
    s1 = np.bincount(inv, weights=e * d, minlength=G)
    # b is the second coefficient: row of (X'X)^-1 is [-nc, N] / (nc (N - nc))
    r0, r1 = -nc / (nc * (N - nc)), N / (nc * (N - nc))
    sc = r0 * s0 + r1 * s1
    var = G / (G - 1.0) * float((sc ** 2).sum())
    t = b / np.sqrt(var) if var > 0 else np.nan
    return nc, mean_cat, mean_all, diff, t


def net_r_adjust(cfg, side_cls: np.ndarray, entry: np.ndarray, atr: np.ndarray) -> np.ndarray:
    """Approximate round-trip cost in R for the labelled bracket (fees + slippage; funding ignored).

    entry fill: taker + slippage; TP exit: maker (``tp_is_maker``) or taker, + slippage; SL exit: taker +
    slippage + stop_slippage; timeout exit: taker + slippage. R = ``labels.sl_atr_mult`` x ATR."""
    c, lab = cfg.costs, cfg.labels
    cls = np.asarray(side_cls)
    exit_f = np.where(cls == 0, (c.maker_fee if c.tp_is_maker else c.taker_fee) + c.slippage,
                      np.where(cls == 1, c.taker_fee + c.slippage + c.stop_slippage, c.taker_fee + c.slippage))
    frac = c.taker_fee + c.slippage + exit_f
    with np.errstate(invalid="ignore", divide="ignore"):
        return frac * entry / (lab.sl_atr_mult * atr)


# ----------------------------------------------------------------------------- sample table
def _bucket_dist(first_off: np.ndarray) -> np.ndarray:
    """Distance bucket from the (positive) ATR distance of the nearest active level (NaN = none)."""
    out = np.full(len(first_off), "none_4", dtype=object)
    d = first_off
    with np.errstate(invalid="ignore"):
        out[d <= 4] = "(2,4]"
        out[d <= 2] = "(1,2]"
        out[d <= 1] = "(0,1]"
    return out


def _nearest_level(act: np.ndarray, offs: np.ndarray, above: bool) -> np.ndarray:
    """Positive ATR distance of the nearest active bin on one side of the price (NaN when none)."""
    side = offs > 0 if above else offs < 0
    a = act[:, side]
    o = np.abs(offs[side])
    idx = np.argsort(o)
    a, o = a[:, idx], o[idx]
    has = a.any(1)
    first = a.argmax(1)
    return np.where(has, o[first], np.nan)


def build_samples(cfg, panel, M: np.ndarray, mok: np.ndarray, fut: dict, labels, chunk: int = 20000) -> pd.DataFrame:
    """One row per (bar, asset) with map, future target and label arrays all available."""
    from ..features.future_map import bin_offsets_atr
    from ..features.market_map import map_channel_names

    mc = cfg.market_map
    names = map_channel_names(mc)
    ch = {n: i for i, n in enumerate(names)}
    bins = mc.bins
    offs = bin_offsets_atr(mc)
    mid = [bins // 2 - 1, bins // 2]
    ru, rd = np.asarray(fut["reach_up"], np.float64), np.asarray(fut["reach_dn"], np.float64)
    mask = np.asarray(mok, bool) & np.asarray(fut["ok"], bool) & np.isfinite(ru) & np.isfinite(rd) & labels.valid
    tt, aa = np.nonzero(mask)
    idx = panel.index
    month = (idx.year.values * 12 + idx.month.values)[tt]
    rows = []
    Ms = M
    inner = np.abs(offs) <= 0.5
    pocket_up = (offs >= 0.5) & (offs <= 2.0)
    pocket_dn = (offs <= -0.5) & (offs >= -2.0)
    for s in range(0, len(tt), chunk):
        t, a = tt[s:s + chunk], aa[s:s + chunk]
        X = Ms[t, a].astype(np.float32)  # (n, bins, C)
        occ = np.asarray(fut["occ"][t, a], np.float64)[:, 1:bins + 1]
        r_up, r_dn = ru[t, a], rd[t, a]
        d = {"t": t, "asset": a, "month": month[s:s + chunk]}
        for k in KS:
            d[f"up_{k}"] = (r_up >= k).astype(float)
            d[f"dn_{k}"] = (r_dn >= k).astype(float)
        d["range"] = r_up + r_dn
        d["reach_up"], d["reach_dn"] = r_up, r_dn
        d["stick"] = occ[:, inner].sum(1)
        for w in WINDOWS:
            sh = invert_shares(X[:, :, ch[f"vp_{w}"]], bins)
            poc, lo, hi, cat, valid = value_area(sh)
            d[f"va_pos_{w}"] = np.where(valid, np.array(VA_CATS, dtype=object)[cat], None)
            dens = sh[:, mid].mean(1)
            nz = sh > 0
            mean_nz = np.where(nz.any(1), (sh * nz).sum(1) / np.maximum(nz.sum(1), 1), np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                d[f"node_raw_{w}"] = np.where(valid, dens / mean_nz, np.nan)
            if w in POCKET_WINDOWS:
                for nm, pm in (("up", pocket_up), ("dn", pocket_dn)):
                    pk = sh[:, pm].mean(1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        ratio = np.where(dens > 0, pk / dens, np.where(pk > 0, np.inf, np.nan))
                    c = np.where(ratio < 0.5, "thin", np.where(ratio > 1.5, "thick", "normal")).astype(object)
                    c[~np.isfinite(ratio) & ~(ratio > 0)] = None
                    c[np.isnan(ratio)] = None
                    d[f"pocket_{nm}_{w}"] = np.where(valid, c, None)
                p = offs[poc]
                touch = np.where(p > 0, r_up >= p, r_dn >= -p).astype(float)
                near = np.abs(offs[None, :] - p[:, None]) <= 0.5
                d[f"poc_touch_{w}"] = np.where(valid, touch, np.nan)
                d[f"poc_magnet_{w}"] = np.where(valid, (occ * near).sum(1), np.nan)
                dist = -p  # price minus POC, in ATR (price above POC > 0)
                pc = np.where(dist > 3, "poc_far_below", np.where(dist > 1, "poc_below_1_3", np.where(
                    dist >= -1, "poc_near", np.where(dist >= -3, "poc_above_1_3", "poc_far_above")))).astype(object)
                # naming is by where the POC is relative to price
                d[f"poc_pos_{w}"] = np.where(valid, pc, None)
                d[f"poc_idx_{w}"] = np.where(valid, poc, -1)
        # structure
        for nm, cn, above in (("res", "res_unbroken", True), ("sup", "sup_unbroken", False),
                              ("flip_sup", "flip_support", False), ("flip_res", "flip_resistance", True)):
            act = X[:, :, ch[cn]] >= LEVEL_MIN
            dist = _nearest_level(act, offs, above)
            near1 = np.where(np.isfinite(dist) & (dist <= 1), "yes", "no").astype(object)
            side = "above" if above else "below"
            d[f"{nm}_{side}_1atr"] = near1
            if nm in ("res", "sup"):
                d[f"{nm}_{side}_dist"] = _bucket_dist(dist)
        rows.append(pd.DataFrame(d))
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if df.empty:
        return df
    # labels (gross / net)
    t, a = df.t.values, df.asset.values
    entry = panel.open[np.minimum(t + 1, panel.T - 1), a]
    atr = np.asarray(labels.atr)[t, a]
    for side, cls_arr, r_arr in (("long", labels.long_cls, labels.long_r), ("short", labels.short_cls, labels.short_r)):
        cls = np.asarray(cls_arr)[t, a]
        r = np.asarray(r_arr, np.float64)[t, a]
        df[f"{side}_tp"] = (cls == 0).astype(float)
        df[f"{side}_sl"] = (cls == 1).astype(float)
        df[f"{side}_r"] = r
        df[f"{side}_net_r"] = r - net_r_adjust(cfg, cls, entry, atr)
    df["time"] = panel.index[t]
    return df


def add_node_quintiles(df: pd.DataFrame, dev_mask: np.ndarray) -> None:
    """Quintile category of ``node_raw_w`` using DEV-period edges for every period."""
    for w in WINDOWS:
        raw = df[f"node_raw_{w}"].values
        dv = raw[dev_mask & np.isfinite(raw)]
        if len(dv) < 5:
            df[f"node_{w}"] = None
            continue
        edges = np.quantile(dv, [0.2, 0.4, 0.6, 0.8])
        q = np.searchsorted(edges, raw, side="right")
        df[f"node_{w}"] = np.where(np.isfinite(raw), np.array(NODE_CATS, dtype=object)[q], None)


# ----------------------------------------------------------------------------- statistics
OUTCOMES = ([f"up_{k}" for k in KS] + [f"dn_{k}" for k in KS] + ["range", "stick"]
            + [f"poc_magnet_{w}" for w in POCKET_WINDOWS] + [f"poc_touch_{w}" for w in POCKET_WINDOWS]
            + ["long_tp", "long_sl", "long_r", "long_net_r", "short_tp", "short_sl", "short_r", "short_net_r"])


def situation_columns() -> list[str]:
    cols = [f"va_pos_{w}" for w in WINDOWS] + [f"node_{w}" for w in WINDOWS]
    cols += [f"pocket_{s}_{w}" for w in POCKET_WINDOWS for s in ("up", "dn")]
    cols += [f"poc_pos_{w}" for w in POCKET_WINDOWS]
    cols += ["res_above_1atr", "sup_below_1atr", "flip_sup_below_1atr", "flip_res_above_1atr",
             "res_above_dist", "sup_below_dist"]
    return cols


def make_stats(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Long table: situation, category, period, outcome, n, mean, base, diff, t."""
    per = np.where(df.time < pd.Timestamp(split, tz="UTC"), "DEV", "VAL")
    out = []
    for period in ("DEV", "VAL"):
        pm = per == period
        sub = df[pm]
        g = sub.month.values
        for oc in OUTCOMES:
            y = sub[oc].values.astype(np.float64)
            valid = np.isfinite(y)
            out.append(dict(situation="ALL", category="all", period=period, outcome=oc, n=int(valid.sum()),
                            mean=float(y[valid].mean()) if valid.any() else np.nan,
                            base=float(y[valid].mean()) if valid.any() else np.nan, diff=0.0, t=np.nan))
        for sit in situation_columns():
            col = sub[sit].values
            for cat in pd.unique(col[pd.notna(col)]):
                d = col == cat
                for oc in OUTCOMES:
                    y = sub[oc].values.astype(np.float64)
                    n, mc_, mall, diff, t = cluster_stats(y, d, g)
                    out.append(dict(situation=sit, category=cat, period=period, outcome=oc, n=n, mean=mc_,
                                    base=mall, diff=diff, t=t))
    return pd.DataFrame(out)


def find_stable(stats: pd.DataFrame) -> pd.DataFrame:
    s = stats[stats.situation != "ALL"]
    dv = s[s.period == "DEV"].set_index(["situation", "category", "outcome"])
    vl = s[s.period == "VAL"].set_index(["situation", "category", "outcome"])
    j = dv.join(vl, lsuffix="_dev", rsuffix="_val", how="inner")
    ok = ((np.sign(j.diff_dev) == np.sign(j.diff_val)) & (j.diff_dev != 0) & (j.t_dev.abs() >= 2)
          & (j.t_val.abs() >= 1.5) & (j.n_dev >= MIN_N) & (j.n_val >= MIN_N))
    j = j[ok].copy()
    j["abs_diff"] = (j.diff_dev.abs() + j.diff_val.abs()) / 2
    return j.reset_index()[["situation", "category", "outcome", "n_dev", "mean_dev", "base_dev", "diff_dev", "t_dev",
                            "n_val", "mean_val", "base_val", "diff_val", "t_val", "abs_diff"]]


# ----------------------------------------------------------------------------- plots
def _plots(df: pd.DataFrame, split: str, out: Path, bins: int, offs: np.ndarray, occ_curves: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per = np.where(df.time < pd.Timestamp(split, tz="UTC"), "DEV", "VAL")
    ks = np.arange(0.25, 6.01, 0.25)

    def curves(ax, col, cats, reach, labels, colors):
        for cat, lab, c in zip(cats, labels, colors):
            for p, ls in (("DEV", "-"), ("VAL", "--")):
                m = (per == p) & (df[col].values == cat)
                r = df.loc[m, reach].values
                if len(r) < 30:
                    continue
                ax.plot(ks, [(r >= k).mean() for k in ks], ls, color=c, label=f"{lab} {p} (n={len(r)})")
        ax.set_xlabel("k (ATR)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    curves(axs[0], "res_above_dist", ["(0,1]", "none_4"], "reach_up", ["resistance within 1 ATR", "none within 4 ATR"],
           ["tab:red", "tab:blue"])
    axs[0].set_ylabel("P(reach_up >= k)")
    axs[0].set_title("Unbroken resistance above")
    curves(axs[1], "sup_below_dist", ["(0,1]", "none_4"], "reach_dn", ["support within 1 ATR", "none within 4 ATR"],
           ["tab:red", "tab:blue"])
    axs[1].set_ylabel("P(reach_dn >= k)")
    axs[1].set_title("Unbroken support below")
    fig.tight_layout()
    fig.savefig(out / "walls.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    cols = ["tab:red", "tab:gray", "tab:green"]
    curves(axs[0], "pocket_up_7d", POCKET_CATS, "reach_up", POCKET_CATS, cols)
    axs[0].set_ylabel("P(reach_up >= k)")
    axs[0].set_title("7d volume pocket above (+0.5..+2 ATR)")
    curves(axs[1], "pocket_dn_7d", POCKET_CATS, "reach_dn", POCKET_CATS, cols)
    axs[1].set_ylabel("P(reach_dn >= k)")
    axs[1].set_title("7d volume pocket below (-0.5..-2 ATR)")
    fig.tight_layout()
    fig.savefig(out / "pockets.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, (c, lab) in {"above": ("tab:red", "price 1-3 ATR above 7d POC"),
                          "below": ("tab:blue", "price 1-3 ATR below 7d POC")}.items():
        for p, ls in (("DEV", "-"), ("VAL", "--")):
            cv = occ_curves.get((key, p))
            if cv is None:
                continue
            x, y, n = cv
            ax.plot(x, y, ls, color=c, label=f"{lab} {p} (n={n})")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("offset from today's 7d POC (ATR)")
    ax.set_ylabel("mean next-H occupancy per bin")
    ax.set_title("Does price drift back to the POC?")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "magnet.png", dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(2, len(WINDOWS), figsize=(14, 6), sharey="row")
    for j, w in enumerate(WINDOWS):
        for i, (lab, f) in enumerate((("up_2 - dn_2", lambda s: s.up_2 - s.dn_2), ("range (ATR)", lambda s: s["range"]))):
            ax = axs[i, j]
            for q, (p, c) in enumerate((("DEV", "tab:blue"), ("VAL", "tab:orange"))):
                s = df[(per == p) & df[f"va_pos_{w}"].notna()]
                vals = [f(s[s[f"va_pos_{w}"] == cat]).mean() if (s[f"va_pos_{w}"] == cat).any() else np.nan
                        for cat in VA_CATS]
                ax.bar(np.arange(4) + (q - 0.5) * 0.38, vals, 0.38, color=c, label=p)
            ax.set_xticks(range(4))
            ax.set_xticklabels(VA_CATS, rotation=30, fontsize=7)
            ax.set_title(f"{w}: {lab}", fontsize=9)
            ax.grid(alpha=0.3, axis="y")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "value_area.png", dpi=110)
    plt.close(fig)


def _poc_occupancy(df: pd.DataFrame, fut: dict, split: str, bins: int, span: float) -> dict:
    """Mean next-H occupancy as a function of offset from the 7d POC bin for price 1-3 ATR above / below it."""
    res = {}
    per = np.where(df.time < pd.Timestamp(split, tz="UTC"), "DEV", "VAL")
    poc = df["poc_idx_7d"].values
    t, a = df.t.values, df.asset.values
    for key in ("above", "below"):
        for p in ("DEV", "VAL"):
            sel = (per == p) & (poc >= 0) & (df["poc_pos_7d"].values == ("poc_above_1_3" if key == "below" else "poc_below_1_3"))
            if not sel.any():
                continue
            occ = np.asarray(fut["occ"][t[sel], a[sel]], np.float64)[:, 1:bins + 1]
            k = poc[sel]
            acc = np.zeros(2 * bins - 1)
            cnt = np.zeros(2 * bins - 1)
            for j in range(bins):
                np.add.at(acc, j - k + bins - 1, occ[:, j])
                np.add.at(cnt, j - k + bins - 1, 1.0)
            rel = (np.arange(2 * bins - 1) - (bins - 1))
            ok = cnt > 20
            res[(key, p)] = (rel[ok] * (2.0 * span / bins), acc[ok] / cnt[ok], int(sel.sum()))
    return res


# ----------------------------------------------------------------------------- report
def _fmt(d: pd.DataFrame) -> str:
    cols = list(d.columns)
    d = d.copy()
    for c in cols:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}" if abs(x) < 100 else f"{x:.0f}")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in d.itertuples(index=False)) + "\n"


def _get(stats, sit, cat, oc, period, col="mean"):
    m = stats[(stats.situation == sit) & (stats.category == cat) & (stats.outcome == oc) & (stats.period == period)]
    return float(m[col].iloc[0]) if len(m) else np.nan


def _bottom_line(stats: pd.DataFrame) -> list[str]:
    def pair(sit, cat, oc):
        return (f"DEV {_get(stats, sit, cat, oc, 'DEV'):.3f} / VAL {_get(stats, sit, cat, oc, 'VAL'):.3f}"
                f" (all: {_get(stats, 'ALL', 'all', oc, 'DEV'):.3f} / {_get(stats, 'ALL', 'all', oc, 'VAL'):.3f})")
    L = ["## Bottom line (plain English)\n"]
    L.append("Numbers are DEV / VAL means; 'all' is the unconditional mean of the same period. "
             "Outcomes are over the next H bars; k is in ATR of bar t.\n")
    L.append(f"- **Walls?** Unbroken resistance within 1 ATR above: P(reach_up >= 1 ATR) = "
             f"{pair('res_above_dist', '(0,1]', 'up_1')}; P(reach_up >= 2 ATR) = "
             f"{pair('res_above_dist', '(0,1]', 'up_2')}. With no resistance within 4 ATR: up_2 = "
             f"{pair('res_above_dist', 'none_4', 'up_2')}. Support within 1 ATR below: P(reach_dn >= 2) = "
             f"{pair('sup_below_dist', '(0,1]', 'dn_2')} versus no support within 4 ATR "
             f"{pair('sup_below_dist', 'none_4', 'dn_2')}.")
    L.append(f"- **Open floor / air pockets?** Thin 7d pocket above: up_2 = {pair('pocket_up_7d', 'thin', 'up_2')}, "
             f"range = {pair('pocket_up_7d', 'thin', 'range')}; thick pocket above: up_2 = "
             f"{pair('pocket_up_7d', 'thick', 'up_2')}. Thin pocket below: dn_2 = {pair('pocket_dn_7d', 'thin', 'dn_2')}"
             f"; thick: {pair('pocket_dn_7d', 'thick', 'dn_2')}.")
    L.append(f"- **Nodes.** At an LVN (7d) the next-H range is {pair('node_7d', 'LVN', 'range')} and the share of "
             f"time spent within 0.5 ATR of today's close is {pair('node_7d', 'LVN', 'stick')}; at an HVN: range "
             f"{pair('node_7d', 'HVN', 'range')}, stick {pair('node_7d', 'HVN', 'stick')}.")
    L.append(f"- **Magnets.** Price 1-3 ATR above the 7d POC revisits the POC price (poc_touch_7d) "
             f"{pair('poc_pos_7d', 'poc_below_1_3', 'poc_touch_7d')}; price 1-3 ATR below it: "
             f"{pair('poc_pos_7d', 'poc_above_1_3', 'poc_touch_7d')}. 30d POC, same situations: "
             f"{pair('poc_pos_30d', 'poc_below_1_3', 'poc_touch_30d')} and "
             f"{pair('poc_pos_30d', 'poc_above_1_3', 'poc_touch_30d')}. (poc_pos_* names where the POC sits "
             f"relative to price.)")
    L.append("- Read these as descriptive: many situation x outcome cells are tested, so only the 'stable' "
             "tables below (same sign DEV/VAL, |t_DEV| >= 2, |t_VAL| >= 1.5, month-clustered) deserve attention, "
             "and even those are not tradable edges after costs unless long_net_r / short_net_r say so.\n")
    return L


def write_summary(stats: pd.DataFrame, stable: pd.DataFrame, out: Path, split: str, meta: str, cfg) -> None:
    L = ["# Market-map study: what the map says about where price goes\n", meta + "\n"]
    L += _bottom_line(stats)
    L.append(f"\nDEV < {split} <= VAL. Clusters = calendar month (all assets pooled). t = cluster-robust (CR1) t of "
             "the category-vs-rest difference; diff = category mean - unconditional mean of the period.\n")
    L.append("\n## Stable findings\n")
    if stable.empty:
        L.append("No stable findings.\n")
    cols = ["situation", "category", "n_dev", "mean_dev", "diff_dev", "t_dev", "n_val", "mean_val", "diff_val", "t_val"]
    for oc in KEY_OUTCOMES + [o for o in OUTCOMES if o not in KEY_OUTCOMES]:
        s = stable[stable.outcome == oc].sort_values("abs_diff", ascending=False)
        if s.empty:
            continue
        L.append(f"\n### {oc}  (stable: {len(s)}; top {min(len(s), 12)})\n")
        L.append(_fmt(s.head(12)[cols]))
    L.append("\n## Unconditional base rates\n")
    b = stats[stats.situation == "ALL"].pivot(index="outcome", columns="period", values="mean")
    n = stats[stats.situation == "ALL"].pivot(index="outcome", columns="period", values="n")
    t = pd.DataFrame({"DEV": b["DEV"], "VAL": b["VAL"], "n_DEV": n["DEV"], "n_VAL": n["VAL"]}).reindex(OUTCOMES)
    L.append(_fmt(t.reset_index()))
    L.append("\nlong_r / short_r are gross triple-barrier R (SL "
             f"{cfg.labels.sl_atr_mult} ATR, TP {cfg.labels.tp_atr_mult} ATR, {cfg.labels.horizon_bars} bars; the label "
             "R carries no costs). *_net_r subtracts an approximate round trip from [costs]: taker fee + slippage "
             "on entry and exit (+ stop slippage on SL; maker TP if tp_is_maker), funding ignored, in units of R "
             "at the entry price.\n")
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------- driver
def run_map_study(cfg, split: str = "2025-01-01", out_dir: str = "artifacts/research/map",
                  allow_holdout: bool = False, panel=None, fine="load") -> dict:
    from ..features.future_map import build_future_targets_cached
    from ..features.labels import build_labels
    from ..features.market_map import build_market_map_cached

    t0 = time.time()
    end = cfg.data.end
    if cfg.data.source != "synthetic" and not allow_holdout:
        if end is None or pd.Timestamp(end) > pd.Timestamp(HOLDOUT_START):
            raise ValueError(f"data.end={end} reaches into the reserved holdout (>= {HOLDOUT_START}); "
                             "pass allow_holdout=True / --allow-holdout to override")
    cfg = cfg.model_copy(deep=True)
    cfg.market_map.enabled = True
    cfg.market_map.forecast = True
    if panel is None:
        from ..data.store import load_panel
        panel = load_panel(cfg)
    if isinstance(fine, str):
        from ..data.store import load_fine_panel
        fine = load_fine_panel(cfg)
    M, mok = build_market_map_cached(cfg, panel, fine)
    fut = build_future_targets_cached(cfg, panel, fine)
    labels = build_labels(panel, cfg.labels)
    df = build_samples(cfg, panel, M, mok, fut, labels)
    if df.empty:
        raise RuntimeError("no usable samples")
    dev = (df.time < pd.Timestamp(split, tz="UTC")).values
    if not dev.any() or dev.all():
        raise RuntimeError(f"split {split} leaves DEV or VAL empty")
    add_node_quintiles(df, dev)
    stats = make_stats(df, split)
    stable = find_stable(stats)
    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)
    stats.to_csv(outp / "stats.csv", index=False)
    stable.to_csv(outp / "stable.csv", index=False)
    occ_curves = _poc_occupancy(df, fut, split, cfg.market_map.bins, cfg.market_map.span_atr)
    _plots(df, split, outp, cfg.market_map.bins, None, occ_curves)
    meta = (f"Symbols: {list(panel.symbols)}; {len(df)} samples (DEV {int(dev.sum())}, VAL {int((~dev).sum())}); "
            f"horizon {cfg.labels.horizon_bars} bars; data to {end}; {len(stable)} stable findings; "
            f"runtime {time.time() - t0:.0f}s.")
    write_summary(stats, stable, outp, split, meta, cfg)
    return dict(stats=stats, stable=stable, samples=df, out_dir=str(outp))
