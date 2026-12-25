"""Detect use of future data by re-running the full pipeline on truncated / corrupted futures."""
import numpy as np
from . import engine, signal
from .data import Panel


def corrupt(panel, T, seed=0):
    """Randomly rescale every price after T."""
    rng = np.random.default_rng(seed)
    df = panel.df.copy()
    m = (df.date > T).values
    for c in ["co", "cc", "cs", "po", "pc", "ps"]:
        df.loc[m, c] = df.loc[m, c] * rng.uniform(0.2, 5.0, m.sum())
    return Panel(df, panel.calendar)


def check(panel, par, start, end, cuts, signal_fn=signal.compute):
    """Return a list of violations (empty = no look-ahead found)."""
    full_sig = signal_fn(panel, par.window)
    full = engine.run(panel, full_sig, par, start, end)[1]
    bad = []
    for T in cuts:
        for name, alt in (("truncate", panel.truncate(T)), ("corrupt", corrupt(panel, T))):
            s = signal_fn(alt, par.window)
            a, b = full_sig.loc[:T], s.loc[:T]
            if not np.allclose(a.values, b.reindex(a.index).values, equal_nan=True):
                bad.append((T, name, "signal"))
            if [x for x in full if x[0] <= T] != [x for x in engine.run(alt, s, par, start, end)[1] if x[0] <= T]:
                bad.append((T, name, "decision"))
    return bad


def cheating_signal(panel, window=252):
    """Deliberately wrong: today's signal is tomorrow's. The checker must catch it."""
    s = signal.compute(panel, window)
    return s.shift(-1)
