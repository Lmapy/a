"""Volume-profile strategies on one day of 30m bars. Long logic only; shorts run on negated prices.

Signed space: p' = d * p, so a short is a long on negated prices (roles of VAL/VAH, HVN1/HVN2 swap).
"""
from __future__ import annotations

import numpy as np

from .retest import Costs

STRATEGIES = ["EIGHTY", "D_RANGE", "D_BREAKOUT", "P_SHAPE", "B_SHAPE", "LVN_REJECT", "LVN_RETEST",
              "HVN_ROTATE", "THIN"]


# ----------------------------------------------------------------------------- scanners (signed space, long)
# Each returns None or dict(j=bar index, kind="mkt"|"lim", px=close/limit, stop=, targets={name: T}, extra={}).
def _eighty(o, h, l, c, L, shp):
    if not o[0] < L["val"]:
        return None
    val, vah = L["val"], L["vah"]
    b = 0.1 * (vah - val)
    n = len(c)
    for i in range(1, n):
        if val <= c[i - 1] <= vah and val <= c[i] <= vah:
            reached = max(h[i + 1:], default=-np.inf) >= vah
            return dict(j=i, kind="mkt", px=c[i], stop=min(l[:i + 1]) - b, targets={"T": vah},
                        extra=dict(reached_target_eod=bool(reached)))
    return None


def _d_range(o, h, l, c, L, shp):
    if shp.kind != "D":
        return None
    val, vah, poc = L["val"], L["vah"], L["poc"]
    b = 0.1 * (vah - val)
    n = len(c)
    t = next((i for i in range(n) if l[i] <= val), None)
    if t is None:
        return None
    for i in range(t + 1, n):
        if c[i] > val:
            return dict(j=i, kind="mkt", px=c[i], stop=min(l[t:i + 1]) - b, targets={"T1": poc, "T2": vah})
    return None


def _d_breakout(o, h, l, c, L, shp):
    if shp.kind != "D":
        return None
    val, vah = L["val"], L["vah"]
    hh = vah - val
    lim = vah + 0.05 * hh
    n = len(c)
    a = next((i for i in range(n) if c[i] > vah), None)
    if a is None:
        return None
    for j in range(a + 1, n):
        if l[j] <= lim:
            return dict(j=j, kind="lim", px=lim, stop=vah - 0.25 * hh, targets={"T": vah + hh})
    return None


def _poc_touch(o, h, l, c, L, shp, want):
    if shp.kind != want:
        return None
    poc = L["poc"]
    hh = L["vah"] - L["val"]
    n = len(c)
    a = next((i for i in range(n) if h[i] > poc), None)
    if a is None:
        return None
    for j in range(a + 1, n):
        if l[j] <= poc:
            return dict(j=j, kind="lim", px=poc, stop=poc - 0.5 * hh, targets={"T": poc + hh})
    return None


def _p_shape(o, h, l, c, L, shp):
    return _poc_touch(o, h, l, c, L, shp, "P")


def _lvn_reject(o, h, l, c, L, shp):
    if shp.kind != "DD":
        return None
    lvn, sep = L["lvn"], L["hvn1"] - L["hvn2"]
    n = len(c)
    above = None
    touch = None
    for i in range(n):
        if touch is None:
            if above is not None and l[i] <= lvn:
                touch = i
            elif c[i] > lvn:
                above = i if above is None else above
        if touch is not None and c[i] > lvn:
            return dict(j=i, kind="mkt", px=c[i], stop=min(l[touch:i + 1]) - 0.1 * sep,
                        targets={"T": L["hvn1"]})
    return None


def _lvn_retest(o, h, l, c, L, shp):
    if shp.kind != "DD":
        return None
    lvn, sep = L["lvn"], L["hvn1"] - L["hvn2"]
    n = len(c)
    x = None
    for i in range(n):
        prev = c[i - 1] if i > 0 else o[0]
        if x is None:
            if c[i] > lvn and prev <= lvn:
                x = i
        elif l[i] <= lvn:
            return dict(j=i, kind="lim", px=lvn, stop=lvn - 0.25 * sep, targets={"T": L["hvn1"]})
    return None


def _hvn_rotate(o, h, l, c, L, shp):
    if shp.kind != "DD":
        return None
    h2, sep = L["hvn2"], L["hvn1"] - L["hvn2"]
    n = len(c)
    touched = False
    for i in range(n):
        if l[i] <= h2 + 0.05 * sep:
            touched = True
        if touched and c[i] > h2:
            return dict(j=i, kind="mkt", px=c[i], stop=h2 - 0.25 * sep, targets={"T": L["hvn1"]})
    return None


def _thin(o, h, l, c, L, shp):
    best = None
    n = len(c)
    for zl, zh in L["thin"]:
        below = o[0] < zl
        for i in range(n):
            if below and zl < c[i] < zh:
                if best is None or i < best["j"]:
                    best = dict(j=i, kind="mkt", px=c[i], stop=zl - 0.25 * (zh - zl), targets={"T": zh})
                break
            below = c[i] < zl
    return best


# ----------------------------------------------------------------------------- execution
def execute(so, sh, sl, sc, sig, T, costs: Costs):
    """Simulate one trade in signed space. Returns dict or None when the trade is invalid (k<=0, stop on wrong side)."""
    j, S = sig["j"], sig["stop"]
    n = len(sc)
    if j >= n - 1:
        return None
    if sig["kind"] == "mkt":
        F = sc[j] + abs(sc[j]) * costs.slippage
        efee = costs.taker
    else:
        F = min(so[j], sig["px"])
        efee = costs.maker
    D = F - S
    if D <= 0 or T <= F:
        return None
    k = (T - F) / D
    slip_stop = costs.stop_slippage + costs.slippage
    out, ex, fee, ei = None, 0.0, costs.taker, n - 1
    if sig["kind"] == "lim" and sl[j] <= S:  # filled and stopped within the fill bar (no target on the fill bar)
        out, ei = "sl", j
        ex = F if F <= S else S - abs(S) * slip_stop
    else:
        for i in range(j + 1, n):
            if sl[i] <= S:  # stop first on the same bar
                out, ei = "sl", i
                ex = so[i] if so[i] <= S else S - abs(S) * slip_stop
                break
            if sh[i] >= T:
                out, ei, fee = "tp", i, costs.maker
                ex = so[i] if so[i] >= T else T
                break
        if out is None:
            out = "eod"
            ex = sc[n - 1] - abs(sc[n - 1]) * costs.slippage
    pnl = ex - F
    return dict(entry=F, stop=S, target=T, k=k, outcome=out, gross_r=pnl / D,
                net_r=(pnl - efee * abs(F) - fee * abs(ex)) / D, bars_held=ei - j)


SCANNERS = {
    "EIGHTY": (_eighty, (1, -1), None),
    "D_RANGE": (_d_range, (1, -1), None),
    "D_BREAKOUT": (_d_breakout, (1, -1), None),
    "P_SHAPE": (_p_shape, (1,), None),
    "B_SHAPE": (_p_shape, (-1,), "b"),
    "LVN_REJECT": (_lvn_reject, (1, -1), None),
    "LVN_RETEST": (_lvn_retest, (1, -1), None),
    "HVN_ROTATE": (_hvn_rotate, (1, -1), None),
    "THIN": (_thin, (1, -1), None),
}


def _levels(pr, shp, d):
    if d > 0:
        return dict(val=pr.val, vah=pr.vah, poc=pr.poc, hvn1=shp.hvn1, hvn2=shp.hvn2, lvn=shp.lvn,
                    thin=list(shp.thin))
    return dict(val=-pr.vah, vah=-pr.val, poc=-pr.poc, hvn1=-shp.hvn2, hvn2=-shp.hvn1, lvn=-shp.lvn,
                thin=[(-zh, -zl) for zl, zh in shp.thin])


class _Mirror:
    """Shape view where P/b swap for the mirrored (short) direction."""

    def __init__(self, shp, d):
        self.kind = shp.kind if d > 0 else {"P": "b", "b": "P"}.get(shp.kind, shp.kind)


def day_trades(o, h, l, c, pr, shp, costs: Costs = None, only=None) -> list:
    """All trades for one day given the (prior-range) profile and shape. o,h,l,c are the day's bars (real prices)."""
    costs = costs or Costs()
    o, h, l, c = (np.asarray(x, float) for x in (o, h, l, c))
    res = []
    for d in (1, -1):
        if d > 0:
            so, sh, sl, sc = o, h, l, c
        else:
            so, sh, sl, sc = -o, -l, -h, -c
        so, sh, sl, sc = so.tolist(), sh.tolist(), sl.tolist(), sc.tolist()
        L = _levels(pr, shp, d)
        ms = _Mirror(shp, d)
        for name, (fn, dirs, _) in SCANNERS.items():
            if d not in dirs or (only and name not in only):
                continue
            if name == "P_SHAPE":      # long, P-shape only
                sig = _poc_touch(so, sh, sl, sc, L, shp, "P")
            elif name == "B_SHAPE":    # short = mirror of P_SHAPE on a b-shape profile
                sig = _poc_touch(so, sh, sl, sc, L, ms, "P")
            else:
                sig = fn(so, sh, sl, sc, L, shp)
            if sig is None:
                continue
            for tn, T in sig["targets"].items():
                r = execute(so, sh, sl, sc, sig, T, costs)
                if r is None:
                    continue
                r.update(strategy=name, direction="long" if d > 0 else "short", target_name=tn, j=sig["j"])
                for key in ("entry", "stop", "target"):
                    r[key] = r[key] * d
                if "reached_target_eod" in sig.get("extra", {}):
                    r["reached_target_eod"] = sig["extra"]["reached_target_eod"]
                res.append(r)
    return res
