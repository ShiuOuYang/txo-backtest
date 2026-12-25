"""Synthetic TXO-like panel: GBM index, Black-76 prices with varying vol, monthly + weekly series."""
import numpy as np, pandas as pd
from txo.data import Panel, expiry_of, days
from txo.signal import black76


def make(start="2015-01-01", n=420, seed=1):
    rng = np.random.default_rng(seed)
    cal = [d.date().isoformat() for d in pd.bdate_range(start, periods=n + 80)]
    F, rows = 9000.0, []
    ym = pd.period_range(start[:7], periods=36, freq="M")
    names = [f"{p.year}{p.month:02d}" for p in ym] + [f"{p.year}{p.month:02d}W{w}" for p in ym for w in (1, 2, 4)]
    exp = {c: expiry_of(c, np.array(cal)) for c in names}
    for i, d in enumerate(cal[:n]):
        vol = 0.18 + 0.07 * np.sin(i / 25) + 0.01 * rng.standard_normal()
        Fo = F * np.exp(vol / 16 * rng.standard_normal() * 0.5)
        F = Fo * np.exp(vol / 16 * rng.standard_normal() * 0.8)
        for c, e in exp.items():
            t = days(d, e)
            if not (0 <= t <= (95 if "W" not in c else 7)):
                continue
            for K in np.arange(round(F / 100) * 100 - 800, round(F / 100) * 100 + 900, 100.0):
                r = dict(date=d, contract=c, strike=K, cv=10, pv=10)
                for s, cp in (("c", "C"), ("p", "P")):
                    r[s + "o"] = max(black76(Fo, K, max(t, .3) / 365, vol, cp), 0.1)
                    r[s + "c"] = max(black76(F, K, max(t, .01) / 365, vol, cp), 0.1)
                    r[s + "s"] = r[s + "c"] if t else np.nan
                rows.append(r)
    return Panel(pd.DataFrame(rows), cal)
