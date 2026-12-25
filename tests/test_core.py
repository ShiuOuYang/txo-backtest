import numpy as np, pandas as pd, pytest
from txo import engine, signal
from txo.config import Params
from txo.data import COLS, Panel, expiry_of, days


def tiny(prices, contract="202001", K=12000.0, cal=None):
    """prices: {date: (co, cc, cs, po, pc, ps)}; a neighbour strike set is not needed."""
    rows = [dict(date=d, contract=contract, strike=K, cv=1, pv=1, **dict(zip(["co", "cc", "cs", "po", "pc", "ps"], p)))
            for d, p in prices.items()]
    return Panel(pd.DataFrame(rows), cal)


CAL = [d.date().isoformat() for d in pd.bdate_range("2019-12-16", "2020-01-31")]
N = np.nan


def flat_sig(on):
    return pd.DataFrame({"iv30": .1, "pct": [0.1 if d in on else 0.9 for d in CAL]}, index=CAL)


def test_expiry_rule():
    c = np.array(CAL)
    assert expiry_of("202001", c) == "2020-01-15"
    assert expiry_of("202001W2", c) == "2020-01-08"
    assert expiry_of("202001", np.array([d for d in CAL if d != "2020-01-15"])) == "2020-01-16"
    assert expiry_of("202507F1", c) is None


def test_ticks():
    assert [engine.tick(p) for p in (9.9, 10, 49.5, 50, 499, 500, 999, 1000)] == [.1, .5, .5, 1, 1, 5, 5, 10]


def test_iv_roundtrip():
    for v in (.08, .2, .9):
        px = signal.black76(12000, 12100, 30 / 365, v, "C") + signal.black76(12000, 12100, 30 / 365, v, "P")
        assert signal.straddle_iv(12000, 12100, 30 / 365, px) == pytest.approx(v, abs=1e-6)


def test_nearest_strike_tie_takes_lower():
    assert signal.nearest_strike([100, 200], 150) == 100


def base():
    return {d: (100., 100., 100., 100., 100., 100.) for d in CAL if d <= "2020-01-15"}


def test_take_profit_hand_calc():
    p = base()
    p["2019-12-24"] = (100., 300., 300., 100., 150., 150.)      # value 450 >= 2x premium after this close
    p["2019-12-25"] = (400., 1., 1., 90., 1., 1.)               # filled at this open
    t, dec, _ = engine.run(tiny(p, cal=CAL), flat_sig({"2019-12-18"}), Params(), CAL[0], CAL[-1])
    r = t.iloc[0]
    assert (r.signal, r.entry, r.decided, r.exit, r.reason) == ("2019-12-18", "2019-12-19", "2019-12-24", "2019-12-25", "take")
    prem = 102 + 102                                            # slip = max(2 ticks=2, 1%=1)
    out = (400 - 4) + (90 - 2)                                  # 1% of 400 = 4
    cost = 4 * 25 / 50 + 0.001 * (prem + out)
    assert r.premium == prem and r.proceeds == out
    assert r.pnl_pts == pytest.approx(out - prem - cost)
    assert r.pnl_ntd == pytest.approx(50 * (out - prem - cost))
    assert r.ret == pytest.approx((out - prem - cost) / prem)


def test_stop_uses_next_open_not_trigger_price():
    p = base()
    p["2019-12-24"] = (100., 40., 40., 100., 40., 40.)
    p["2019-12-25"] = (10., 99., 99., 10., 99., 99.)
    r = engine.run(tiny(p, cal=CAL), flat_sig({"2019-12-18"}), Params(), CAL[0], CAL[-1])[0].iloc[0]
    assert r.reason == "stop" and r.exit == "2019-12-25" and r.proceeds == 18 and r.ret < -.9


def test_time_exit_at_close_first_day_within_7():
    r = engine.run(tiny(base(), cal=CAL), flat_sig({"2019-12-18"}), Params(), CAL[0], CAL[-1])[0].iloc[0]
    assert r.reason == "time" and r.exit == "2020-01-08" and days(r.exit, r.expiry) == 7 and r.proceeds == 196


def test_weekly_time_exit_day_before_expiry():
    p = {d: (50.,) * 6 for d in CAL if "2020-01-01" <= d <= "2020-01-08"}
    t = engine.run(tiny(p, "202001W2", cal=CAL), flat_sig({"2020-01-01"}), Params(kind="weekly"), CAL[0], CAL[-1])[0]
    assert t.iloc[0].entry == "2020-01-02" and t.iloc[0].exit == "2020-01-07"


def test_entry_cancelled_when_leg_missing():
    p = base(); p["2019-12-19"] = (100., 100., 100., N, 100., 100.)
    t, _, notes = engine.run(tiny(p, cal=CAL), flat_sig({"2019-12-18"}), Params(), CAL[0], CAL[-1])
    assert t.empty and notes[0][1] == "entry_cancelled_no_price"


def test_missing_exit_leg_is_delayed():
    p = base(); p["2020-01-08"] = (100., 100., 100., 100., N, 100.)
    t, _, notes = engine.run(tiny(p, cal=CAL), flat_sig({"2019-12-18"}), Params(), CAL[0], CAL[-1])
    assert t.iloc[0].exit == "2020-01-09" and notes[0][1] == "exit_delayed"


def test_no_exit_price_until_expiry_settles_intrinsic():
    p = base()
    for d in p:
        if d >= "2020-01-08":
            p[d] = (N,) * 6
    t, _, notes = engine.run(tiny(p, cal=CAL), flat_sig({"2019-12-18"}), Params(), CAL[0], CAL[-1])
    assert t.iloc[0].exit == "2020-01-15" and t.iloc[0].proceeds == 0 and any(n[1] == "settled_approx" for n in notes)


def test_no_entry_when_expiry_crosses_segment():
    assert engine.run(tiny(base(), cal=CAL), flat_sig({"2019-12-18"}), Params(), CAL[0], "2020-01-14")[0].empty


def test_filter_and_one_entry_per_expiry():
    p = tiny(base(), cal=CAL)
    assert engine.run(p, flat_sig(set()), Params(), CAL[0], CAL[-1])[0].empty
    assert len(engine.run(p, flat_sig(set(CAL)), Params(), CAL[0], CAL[-1])[0]) == 1


def test_zero_prices_become_nan(tmp_path):
    import gzip, json
    from txo.data import clean_file
    r = dict(date="2024-03-04", option_id="TXO", contract_date="202403", strike_price=1.0, call_put="call", open=0.0,
             max=0.0, min=0.0, close=0.0, volume=0, settlement_price=5.0, open_interest=0, trading_session="position")
    f = tmp_path / "txo_202403.json.gz"
    f.write_bytes(gzip.compress(json.dumps({"data": [r, {**r, "call_put": "put"}, {**r, "trading_session": "after_market"}]}).encode()))
    d, q = clean_file(f)
    assert len(d) == 1 and np.isnan(d.co[0]) and d.cs[0] == 5 and q["day_rows"] == 2
