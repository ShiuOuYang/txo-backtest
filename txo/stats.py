import numpy as np


def block_boot_lower(x, block=4, n=10000, seed=20261225, q=0.05):
    """Lower bound (one-sided 95%) of the mean, circular block bootstrap."""
    x = np.asarray(x, float)
    N = len(x)
    if N < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    st = rng.integers(0, N, (n, int(np.ceil(N / block))))
    idx = ((st[:, :, None] + np.arange(block)) % N).reshape(n, -1)[:, :N]
    return float(np.quantile(x[idx].mean(1), q))


def equity(ret, frac=0.02):
    return np.cumprod(1 + frac * np.asarray(ret, float))


def summary(t):
    if len(t) == 0:
        return dict(n=0)
    r = t.ret.values
    eq = np.r_[1.0, equity(r)]
    loss = -r[r < 0].sum()
    return dict(n=len(r), mean=r.mean(), median=float(np.median(r)), win=(r > 0).mean(), lower95=block_boot_lower(r),
                pf=r[r > 0].sum() / loss if loss else np.inf, maxdd=float((1 - eq / np.maximum.accumulate(eq)).max()),
                total=eq[-1] - 1, ex_best=np.sort(r)[:-1].mean() if len(r) > 1 else np.nan,
                best=r.max(), worst=r.min(), ntd=t.pnl_ntd.sum())
