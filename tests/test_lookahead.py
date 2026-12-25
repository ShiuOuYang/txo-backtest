import numpy as np, pytest
from txo import engine, lookahead, signal
from txo.config import Params
from txo.data import days

PAR = {k: Params(kind=k, iv_pct=.5, window=60) for k in ("monthly", "weekly")}


def cuts(panel, sig, par):
    """Cut on actual decision days (hardest case) and the day before each."""
    dec = engine.run(panel, sig, par, panel.calendar[0], panel.last)[1]
    assert len(dec) > 6
    ds = sorted({d[0] for d in dec})[1:8:3]
    cal = list(panel.calendar)
    return sorted(set(ds) | {cal[cal.index(d) - 1] for d in ds})


@pytest.mark.parametrize("kind", ["monthly", "weekly"])
def test_no_lookahead(panel, sig, kind):
    par = PAR[kind]
    assert lookahead.check(panel, par, panel.calendar[0], panel.last, cuts(panel, sig, par)) == []


def test_checker_catches_cheater(panel, sig):
    par = PAR["weekly"]
    cheat = lookahead.cheating_signal(panel, par.window)
    dec = engine.run(panel, cheat, par, panel.calendar[0], panel.last)[1]
    at = [d[0] for d in dec if d[1] == "entry"][1:3]        # cut on the cheater's own entry days
    bad = lookahead.check(panel, par, panel.calendar[0], panel.last, at, lookahead.cheating_signal)
    assert any(b[2] == "signal" for b in bad) and any(b[2] == "decision" for b in bad)


@pytest.mark.parametrize("kind", ["monthly", "weekly"])
def test_fill_after_decision_and_contract_known(panel, sig, kind):
    t = engine.run(panel, sig, PAR[kind], panel.calendar[0], panel.last)[0]
    assert len(t) > 3
    assert (t.entry > t.signal).all()
    nt = t[t.reason != "time"]
    assert (nt.exit > nt.decided).all()
    for r in t.itertuples():
        assert r.strike in panel.get(r.signal, r.contract).index
        assert days(r.entry, r.expiry) >= PAR[kind].dte[0]


def test_percentile_matches_naive(panel, sig):
    v = sig.iv30.dropna()
    for i in (59, 100, 200, len(v) - 1):
        w = v.iloc[i - 59:i + 1]
        assert sig.pct[v.index[i]] == pytest.approx((w <= w.iloc[-1]).sum() / 60)
    assert sig.pct[v.index[:59]].isna().all()


def test_final_segment_locked():
    from txo import research
    with pytest.raises(PermissionError):
        research.segment_data("test")
