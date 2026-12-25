"""Runs. `python -m txo.research dev`   : dev + val only (final segment never loaded)
        `python -m txo.research final` : unlocks the final test, once."""
import datetime as dt, hashlib, itertools, json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import pandas as pd
from . import engine, lookahead, signal
from .config import LOCK_DATE, SEGMENTS, Params
from .data import Panel, load
from .stats import summary

OUT = Path(__file__).resolve().parents[1] / "reports"
MARK = OUT / "FINAL_RUN.json"
KINDS = ("monthly", "weekly")
VARIANTS = {
    "main": {}, "benchmark": dict(iv_pct=1.0), "cost_x2": dict(fee=50.0, slip_ticks=4.0, slip_pct=0.02),
    "alt_close": dict(fill="close"),
}
GRID = list(itertools.product((.1, .2, .3), (.4, .5, .6), (.5, 1.0, 1.5)))


def code_hash():
    h = hashlib.sha256()
    for f in ("config.py", "data.py", "signal.py", "engine.py", "stats.py"):
        h.update((Path(__file__).parent / f).read_bytes())
    return h.hexdigest()[:16]


def segment_data(seg, unlock_final=False):
    """dev/val never load a single row after LOCK_DATE."""
    if seg == "test" and not unlock_final:
        raise PermissionError("final test segment is locked; use `python -m txo.research final`")
    return load(SEGMENTS["monthly"]["test"][1] if seg == "test" else LOCK_DATE)


def run_segments(panel, sig, segs):
    res = {}
    for kind in KINDS:
        for seg in segs:
            for name, kw in VARIANTS.items():
                t, _, notes = engine.run(panel, sig, replace(Params(kind=kind), **kw), *SEGMENTS[kind][seg])
                res[kind, seg, name] = (t, notes)
    return res


def run_grid(panel, sig):
    rows = []
    for kind in KINDS:
        for iv, st, tk in GRID:
            p = Params(kind=kind, iv_pct=iv, stop=st, take=tk)
            t = pd.concat([engine.run(panel, sig, p, *SEGMENTS[kind][s])[0] for s in ("dev", "val")])
            rows.append(dict(kind=kind, iv_pct=iv, stop=st, take=tk, n=len(t), mean=t.ret.mean() if len(t) else np.nan))
    return pd.DataFrame(rows)


def _la(args):
    kind, a, b, par = args
    p = load(LOCK_DATE)
    p = Panel(p.df[(p.df.date >= a) & (p.df.date <= b)], p.calendar)
    s = signal.compute(p, par.window)
    dec = [d[0] for d in engine.run(p, s, par, a, b)[1] if d[1] != "time_exit"]
    cuts = [dec[i] for i in sorted({0, len(dec) // 2, len(dec) - 1})] if dec else []
    bad = lookahead.check(p, par, a, b, cuts) if cuts else []
    ch = lookahead.check(p, par, a, b, cuts[:1], lookahead.cheating_signal) if cuts else []
    return dict(kind=kind, start=a, end=b, cuts=cuts, violations=bad, cheater_caught=bool(ch))


def real_lookahead():
    jobs = [(k, a, b, Params(kind=k)) for k in KINDS for a, b in (("2013-06-01", "2015-01-31"), ("2019-06-01", "2021-01-31"))]
    with ProcessPoolExecutor(4) as ex:
        return list(ex.map(_la, jobs))


def main(mode):
    OUT.mkdir(exist_ok=True)
    if mode == "dev":
        panel = segment_data("dev")
        sig = signal.compute(panel)
        r = dict(res=run_segments(panel, sig, ("dev", "val")), grid=run_grid(panel, sig), sig=sig,
                 last=panel.last, code=code_hash())
        r["lookahead"] = real_lookahead()
        pickle.dump(r, (OUT / "dev.pkl").open("wb"))
    else:
        if MARK.exists():
            raise SystemExit(f"final test already used: {MARK.read_text()}")
        d = pickle.load((OUT / "dev.pkl").open("rb"))
        if d["code"] != code_hash():
            raise SystemExit("code changed since dev run; rerun dev first")
        MARK.write_text(json.dumps(dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                        code=code_hash(), params=[asdict(Params(kind=k)) for k in KINDS]), indent=1))
        panel = segment_data("test", True)
        sig = signal.compute(panel)
        r = dict(res=run_segments(panel, sig, ("test",)), sig=sig, last=panel.last)
        pickle.dump(r, (OUT / "final.pkl").open("wb"))
    for k, (t, notes) in r["res"].items():
        s = summary(t)
        print(*k, {a: round(float(b), 4) for a, b in s.items()}, "notes", pd.Series([n[1] for n in notes], dtype=object).value_counts().to_dict())
    if mode == "dev":
        g = r["grid"]
        print((g["mean"] > 0).groupby(g.kind).mean())
        print(*r["lookahead"], sep="\n")


if __name__ == "__main__":
    main(sys.argv[1])
