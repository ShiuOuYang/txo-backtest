"""Event loop: decide after close of T with data <= T, fill on T+1. One position at a time."""
import numpy as np
import pandas as pd
from .config import MULT, SETTLE_TAX, TAX
from .data import days, is_weekly
from .signal import forward, nearest_strike


def tick(p):
    return 0.1 if p < 10 else 0.5 if p < 50 else 1.0 if p < 500 else 5.0 if p < 1000 else 10.0


def slip(p, par):
    m = 2.0 if par.fill == "close" else 1.0
    return m * max(par.slip_ticks * tick(p), par.slip_pct * p)


def buy(p, par):
    return p + slip(p, par)


def sell(p, par):
    return max(p - slip(p, par), 0.0)


def time_exit(kind, expiry, cal):
    if kind == "weekly":
        i = np.searchsorted(cal, expiry)
        return cal[i - 1]
    for d in cal[np.searchsorted(cal, expiry) - 12 if np.searchsorted(cal, expiry) >= 12 else 0:]:
        if days(d, expiry) <= 7:
            return d


def pick(panel, T, nxt, par, used, seg_end):
    lo, hi = par.dte
    c = [(panel.expiry(k), k) for k in panel.contracts(T)
         if panel.expiry(k) and is_weekly(k) == (par.kind == "weekly") and k not in used]
    c = sorted(x for x in c if lo <= days(nxt, x[0]) <= hi and x[0] <= seg_end)
    for exp, k in c:
        if nxt >= time_exit(par.kind, exp, panel.calendar):
            continue
        tab = panel.get(T, k)
        F = forward(tab)
        if np.isfinite(F):
            return k, exp, nearest_strike(tab.index, F)
    return None


def _px(panel, d, c, K, col):
    t = panel.get(d, c)
    return float(t.at[K, col]) if t is not None and K in t.index else np.nan


def _value(panel, d, c, K):
    v = 0.0
    for leg in "cp":
        x = _px(panel, d, c, K, leg + "s")
        v += x if np.isfinite(x) else _px(panel, d, c, K, leg + "c")
    return v


def run(panel, sig, par, start, end):
    """Returns (trades, decisions, notes)."""
    cal = panel.calendar
    ds = [d for d in cal if start <= d <= end and d <= panel.last]
    pos_of = {d: i for i, d in enumerate(cal)}
    trades, dec, notes, used = [], [], [], set()
    pos = None          # open position
    order = None        # ("entry", ...) or ("exit", reason), to be filled today
    fcol = "o" if par.fill == "open" else "c"

    for d in ds:
        # --- 1. fills for orders decided on an earlier day
        if order and order[0] == "entry":
            _, sd, c, exp, K = order
            order = None
            p = [_px(panel, d, c, K, leg + fcol) for leg in "cp"]
            if all(np.isfinite(p)):
                f = [buy(x, par) for x in p]
                used.add(c)
                pos = dict(signal=sd, entry=d, contract=c, expiry=exp, strike=K, raw_in=sum(p), prem=sum(f),
                           texit=time_exit(par.kind, exp, cal), legs={}, reason=None)
                pos["cost"] = 2 * par.fee / MULT + TAX * sum(f)
            else:
                notes.append((d, "entry_cancelled_no_price", c, K))
        if pos and pos["reason"] is None and order and order[0] == "exit":
            pos["reason"], pos["decided"] = order[1], order[2]
            order = None
        if pos:
            col = fcol
            if pos["reason"] is None and d >= pos["texit"]:
                pos["reason"], pos["decided"], col = "time", d, "c"
                dec.append((d, "time_exit", pos["contract"], pos["strike"]))
            if pos["reason"]:
                for leg in "cp":
                    if leg in pos["legs"]:
                        continue
                    x = _px(panel, d, pos["contract"], pos["strike"], leg + col)
                    if np.isfinite(x):
                        s = sell(x, par)
                        pos["legs"][leg] = s
                        pos["cost"] += par.fee / MULT + TAX * s
                    elif d >= pos["expiry"]:
                        pos["legs"][leg] = _settle(panel, d, pos, leg)
                        pos["cost"] += SETTLE_TAX * pos["strike"]
                        notes.append((d, "settled_approx", pos["contract"], pos["strike"]))
                    else:
                        notes.append((d, "exit_delayed", pos["contract"], pos["strike"]))
                if len(pos["legs"]) == 2:
                    out = sum(pos["legs"].values())
                    pnl = out - pos["prem"] - pos["cost"]
                    trades.append(dict(signal=pos["signal"], entry=pos["entry"], decided=pos["decided"], exit=d,
                                       contract=pos["contract"], expiry=pos["expiry"], strike=pos["strike"],
                                       premium=pos["prem"], proceeds=out, cost=pos["cost"], pnl_pts=pnl,
                                       pnl_ntd=pnl * MULT, ret=pnl / pos["prem"], reason=pos["reason"]))
                    pos = None
        # --- 2. decisions after today's close
        i = pos_of[d]
        if i + 1 >= len(cal):
            break
        nxt = cal[i + 1]
        if pos and pos["reason"] is None and nxt <= pos["expiry"]:
            v = _value(panel, d, pos["contract"], pos["strike"])
            why = "stop" if v <= (1 - par.stop) * pos["prem"] else "take" if v >= (1 + par.take) * pos["prem"] else None
            if why:
                order = ("exit", why, d)
                dec.append((d, why, pos["contract"], pos["strike"]))
        elif pos is None:
            pc = sig.pct.get(d, np.nan)
            if par.iv_pct >= 1 or (np.isfinite(pc) and pc <= par.iv_pct):
                k = pick(panel, d, nxt, par, used, end)
                if k and nxt <= end:
                    order = ("entry", d, *k)
                    dec.append((d, "entry", k[0], k[2]))
    if pos:
        notes.append((pos["entry"], "open_at_end", pos["contract"], pos["strike"]))
    return pd.DataFrame(trades), dec, notes


def _settle(panel, d, pos, leg):
    x = _px(panel, d, pos["contract"], pos["strike"], leg + "c")
    if np.isfinite(x):
        return x
    t = panel.get(d, pos["contract"])
    if t is None:
        return 0.0
    ok = t[t.cc.notna() & t.pc.notna()]
    if ok.empty:
        return 0.0
    k = (ok.cc - ok.pc).abs().idxmin()
    F = k + ok.cc[k] - ok.pc[k]
    return max(F - pos["strike"], 0.0) if leg == "c" else max(pos["strike"] - F, 0.0)
