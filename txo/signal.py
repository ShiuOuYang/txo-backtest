"""IV30 signal. Everything dated T uses only rows dated <= T."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr
from .data import days, is_weekly


def black76(F, K, t, vol, cp):
    s = vol * np.sqrt(t)
    d1 = np.log(F / K) / s + s / 2
    d2 = d1 - s
    return F * ndtr(d1) - K * ndtr(d2) if cp == "C" else K * ndtr(-d2) - F * ndtr(-d1)


def straddle_iv(F, K, t, price):
    f = lambda v: black76(F, K, t, v, "C") + black76(F, K, t, v, "P") - price
    try:
        return brentq(f, 1e-3, 5.0, xtol=1e-8)
    except ValueError:
        return np.nan


def forward(tab):
    """Put-call parity forward (r=0): median over the 3 traded strikes with smallest |C-P|."""
    cs, ps = tab["cs"].values, tab["ps"].values
    ok = (tab["cv"].values > 0) & (tab["pv"].values > 0) & np.isfinite(cs) & np.isfinite(ps)
    if not ok.any():
        return np.nan
    diff = (cs - ps)[ok]
    j = np.argsort(np.abs(diff), kind="stable")[:3]
    return float(np.median(tab.index.values[ok][j] + diff[j]))


def nearest_strike(strikes, F):
    s = np.sort(np.asarray(strikes, float))
    return float(s[np.argmin(np.abs(s - F))])     # argmin returns the lower strike on ties


def atm_iv(tab, dte):
    F = forward(tab)
    if not np.isfinite(F) or dte <= 0:
        return np.nan
    ok = tab[tab.cs.notna() & tab.ps.notna()]
    K = nearest_strike(ok.index, F)
    return straddle_iv(F, K, dte / 365, ok.cs[K] + ok.ps[K])


def iv30_on(panel, date):
    m = sorted((days(date, panel.expiry(c)), c) for c in panel.contracts(date)
               if panel.expiry(c) and not is_weekly(c))
    m = [(d, c) for d, c in m if d >= 7]
    if len(m) < 2:
        return np.nan
    (d1, c1), (d2, c2) = m[:2]
    v1, v2 = atm_iv(panel.get(date, c1), d1), atm_iv(panel.get(date, c2), d2)
    w1, w2 = v1 * v1 * d1, v2 * v2 * d2
    w = w1 + (w2 - w1) * (30 - d1) / (d2 - d1)
    return float(np.sqrt(w / 30)) if w > 0 else np.nan


def compute(panel, window=252):
    ds = [d for d in panel.calendar if d <= panel.last]
    iv = pd.Series([iv30_on(panel, d) for d in ds], index=ds, dtype=float)
    v = iv.dropna()
    pct = v.rolling(window).apply(lambda x: (x <= x[-1]).mean(), raw=True)
    return pd.DataFrame({"iv30": iv, "pct": pct.reindex(ds)})
