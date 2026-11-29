"""Vectorised retest / chase / baseline trade simulators (bull case computed in direction-signed space).

Signed space: p_d = d * p, so a short is a long on negated prices. Exit prices are converted back to real prices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUT_TP, OUT_SL, OUT_TIMEOUT, OUT_NONE = 0, 1, 2, 3
OUT_NAMES = {OUT_TP: "tp", OUT_SL: "sl", OUT_TIMEOUT: "timeout", OUT_NONE: "none"}


@dataclass
class Costs:
    taker: float = 0.00055
    maker: float = 0.0002
    slippage: float = 0.0002
    stop_slippage: float = 0.0005


def find_retest(o, h, l, t, L, atr_b, d, z: float, W: int) -> dict:
    """First bar j in [t+1, t+W] with signed low <= E = L + z*ATR (signed). Requires t+W <= n-1."""
    N = len(t)
    if N == 0:
        e = np.array([])
        return dict(retested=np.zeros(0, bool), j=np.zeros(0, int), F=e, pre_ext=e, away_atr=e, bars=np.zeros(0, int))
    idx = t[:, None] + np.arange(0, W + 1)[None, :]
    dd = d[:, None]
    hd = np.where(dd > 0, h[idx], -l[idx])
    ld = np.where(dd > 0, l[idx], -h[idx])
    Ld = d * L
    Ed = Ld + z * atr_b
    hit = ld[:, 1:] <= Ed[:, None]
    retested = hit.any(1)
    first = hit.argmax(1)  # offset-1
    bars = first + 1
    j = t + bars
    cm = np.maximum.accumulate(hd, axis=1)
    pre_d = cm[np.arange(N), bars - 1]
    away = (pre_d - Ld) / atr_b
    Fd = np.minimum(d * o[np.minimum(j, len(o) - 1)], Ed)
    return dict(retested=retested, j=j, F=d * Fd, pre_ext=d * pre_d, away_atr=away, bars=bars)


def simulate(o, h, l, c, j, F, S, D, d, rs, hold: int, costs: Costs, entry_fee: float,
             check_entry_bar: bool = False, pre_ext=None) -> dict:
    """Simulate trades entered at bar j (fill F), exits scanned from bar j+1 over `hold` bars.

    Returns arrays of shape (N, R) (and ok (N,)). Trades with j+hold > n-1 are censored (ok False).
    """
    n = len(c)
    N = len(j)
    rs = np.asarray(rs, float)
    R = len(rs)
    ok = (j + hold) <= (n - 1)
    res = {k: np.full((N, R), np.nan) for k in ("gross_r", "net_r", "mfe_r", "mae_r")}
    res["outcome"] = np.full((N, R), OUT_NONE, dtype=np.int8)
    res["bars_in_trade"] = np.zeros((N, R), dtype=np.int32)
    res["new_extreme"] = np.zeros((N, R), dtype=bool)
    res["ok"] = ok
    if N == 0 or not ok.any():
        return res
    sel = np.flatnonzero(ok)
    jj, FF, SS, DD, dsel = j[sel], F[sel], S[sel], D[sel], d[sel]
    M = len(sel)
    H = hold
    idx = jj[:, None] + 1 + np.arange(H)[None, :]
    dc = dsel[:, None]
    O, C = o[idx], c[idx]
    od = dc * O
    hd = np.where(dc > 0, h[idx], -l[idx])
    ld = np.where(dc > 0, l[idx], -h[idx])
    Sd = dsel * SS
    Fd = dsel * FF
    Td = Fd[:, None] + rs[None, :] * DD[:, None]  # (M,R)
    stop_hit = ld <= Sd[:, None]
    first_stop = np.where(stop_hit.any(1), stop_hit.argmax(1), H)
    tp_hit = hd[:, :, None] >= Td[:, None, :]
    first_tp = np.where(tp_hit.any(1), tp_hit.argmax(1), H)  # (M,R)
    fs = first_stop[:, None]
    stop_wins = (fs < H) & (fs <= first_tp)
    tp_wins = (first_tp < H) & ~stop_wins
    exit_m = np.where(stop_wins, fs, np.where(tp_wins, first_tp, H - 1))
    ar = np.arange(M)[:, None]
    open_at = O[ar, exit_m]
    gap_stop = od[ar, exit_m] <= Sd[:, None]
    gap_tp = od[ar, exit_m] >= Td
    slip_stop = costs.stop_slippage + costs.slippage
    S_exit = SS - dsel * np.abs(SS) * slip_stop
    T_real = (FF[:, None] + dsel[:, None] * rs[None, :] * DD[:, None])
    close_last = C[:, H - 1]
    timeout_px = close_last - dsel * close_last * costs.slippage
    exit_px = np.where(stop_wins, np.where(gap_stop, open_at, S_exit[:, None]),
                       np.where(tp_wins, np.where(gap_tp, open_at, T_real), timeout_px[:, None]))
    fee_out = np.where(tp_wins, costs.maker, costs.taker)
    outcome = np.where(stop_wins, OUT_SL, np.where(tp_wins, OUT_TP, OUT_TIMEOUT)).astype(np.int8)
    bars_in = exit_m + 1
    # excursions up to (and including) the exit bar
    cmx = np.maximum.accumulate(hd, axis=1)
    cmn = np.minimum.accumulate(ld, axis=1)
    mfe = np.maximum((np.take_along_axis(cmx, exit_m, 1) - Fd[:, None]) / DD[:, None], 0.0)
    mae = np.minimum((np.take_along_axis(cmn, exit_m, 1) - Fd[:, None]) / DD[:, None], 0.0)
    if pre_ext is not None:
        pe = (dsel * pre_ext[sel])[:, None]
        newhit = hd > pe
        first_new = np.where(newhit.any(1), newhit.argmax(1), H)[:, None]
        newx = np.where(stop_wins, first_new < exit_m, first_new <= exit_m)
    else:
        newx = np.zeros((M, R), bool)
    if check_entry_bar:  # entry bar itself: stop only, never TP
        jdd = j[sel]
        ldj = np.where(dsel > 0, l[jdd], -h[jdd])
        es = ldj <= Sd
        if es.any():
            gap = Fd <= Sd
            epx = np.where(gap, FF, S_exit)
            exit_px = np.where(es[:, None], epx[:, None], exit_px)
            fee_out = np.where(es[:, None], costs.taker, fee_out)
            outcome = np.where(es[:, None], OUT_SL, outcome).astype(np.int8)
            bars_in = np.where(es[:, None], 0, bars_in)
            mfe = np.where(es[:, None], 0.0, mfe)
            mae = np.where(es[:, None], np.minimum(dsel[:, None] * (exit_px - FF[:, None]) / DD[:, None], 0.0), mae)
            newx = np.where(es[:, None], False, newx)
    pnl = dsel[:, None] * (exit_px - FF[:, None])
    gross = pnl / DD[:, None]
    net = (pnl - entry_fee * FF[:, None] - fee_out * exit_px) / DD[:, None]
    res["gross_r"][sel] = gross
    res["net_r"][sel] = net
    res["mfe_r"][sel] = mfe
    res["mae_r"][sel] = mae
    res["outcome"][sel] = outcome
    res["bars_in_trade"][sel] = bars_in
    res["new_extreme"][sel] = newx
    return res


def retest_trades(o, h, l, c, ev: dict, z: float, s: float, rs, W: int, hold: int, costs: Costs) -> dict:
    """ev: arrays t, L, atr_b, d. Returns retest info plus simulation results for retested events."""
    t, L, ab, d = ev["t"], ev["L"], ev["atr_b"], ev["d"]
    fr = find_retest(o, h, l, t, L, ab, d, z, W)
    m = fr["retested"]
    sel = np.flatnonzero(m)
    S = L - d * s * ab
    D = d * (fr["F"] - S)
    D = np.where(D > 0, D, np.nan)
    sim = simulate(o, h, l, c, fr["j"][sel], fr["F"][sel], S[sel], D[sel], d[sel], rs, hold, costs,
                   costs.maker, check_entry_bar=True, pre_ext=fr["pre_ext"][sel])
    return dict(fr=fr, sel=sel, sim=sim)


def chase_trades(o, h, l, c, ev: dict, s: float, rs, hold: int, costs: Costs) -> dict:
    t, L, ab, d = ev["t"], ev["L"], ev["atr_b"], ev["d"]
    F = c[t] * (1 + d * costs.slippage)
    S = L - d * s * ab
    D = d * (F - S)
    sim = simulate(o, h, l, c, t, F, S, D, d, rs, hold, costs, costs.taker)
    return dict(sim=sim)


def baseline_trades(o, h, l, c, atr_arr, ts, d, tot: float, rs, hold: int, costs: Costs) -> dict:
    """Entry at close[t] (maker fee, no slippage), D = tot*ATR_t, same exits/targets as the retest trade."""
    F = c[ts]
    D = tot * atr_arr[ts]
    S = F - d * D
    return simulate(o, h, l, c, ts, F, S, D, d, rs, hold, costs, costs.maker)
