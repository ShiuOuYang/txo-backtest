"""Raw JSON -> clean day-session panel. A price of 0 means 'no trade / not published' -> NaN."""
import datetime as dt, gzip, json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
COLS = ["co", "cc", "cs", "cv", "po", "pc", "ps", "pv"]


def clean_file(path):
    d = pd.DataFrame(json.loads(gzip.decompress(path.read_bytes()))["data"])
    q = {"file": path.name, "raw_rows": len(d)}
    if d.empty:
        return None, q
    d = d[(d.trading_session == "position") & (d.option_id == "TXO")].copy()
    key = ["date", "contract_date", "strike_price", "call_put"]
    q["day_rows"] = len(d)
    q["duplicates"] = int(d.duplicated(key).sum())
    d = d.drop_duplicates(key, keep="last")
    px = ["open", "max", "min", "close", "settlement_price"]
    q["negative"] = int((d[px] < 0).any(axis=1).sum())
    d[px] = d[px].where(d[px] > 0)
    bad = (d["max"] < d["min"]) | (d.open > d["max"]) | (d.open < d["min"]) | (d.close > d["max"]) | (d.close < d["min"])
    q["ohlc_inconsistent"] = int(bad.sum())
    d = d[~bad]
    d["date"] = d.date.str.slice(0, 10)
    p = d.pivot(index=["date", "contract_date", "strike_price"], columns="call_put",
                values=["open", "close", "settlement_price", "volume"])
    out = pd.DataFrame({
        "co": p["open"]["call"], "cc": p["close"]["call"], "cs": p["settlement_price"]["call"], "cv": p["volume"]["call"],
        "po": p["open"]["put"], "pc": p["close"]["put"], "ps": p["settlement_price"]["put"], "pv": p["volume"]["put"],
    }).reset_index().rename(columns={"contract_date": "contract", "strike_price": "strike"})
    return out, q


def build():
    CLEAN.mkdir(parents=True, exist_ok=True)
    qs = []
    for f in sorted(RAW.glob("txo_*.json.gz")):
        out, q = clean_file(f)
        qs.append(q)
        if out is not None:
            out.to_parquet(CLEAN / (f.name.split(".")[0] + ".parquet"))
    q = pd.DataFrame(qs)
    q.to_csv(CLEAN / "quality.csv", index=False)
    return q


def nth_wednesday(y, m, n):
    d = dt.date(y, m, 1)
    return d + dt.timedelta(days=(2 - d.weekday()) % 7 + 7 * (n - 1))


def expiry_of(contract, calendar):
    """Scheduled expiry (public rule), rolled to the next trading day. None if not a Wed/monthly series."""
    m = re.fullmatch(r"(\d{4})(\d{2})(?:W(\d))?", contract)
    if not m:
        return None
    d = nth_wednesday(int(m[1]), int(m[2]), int(m[3] or 3)).isoformat()
    i = np.searchsorted(calendar, d)
    # beyond the known calendar the scheduled date itself is used
    return calendar[i] if i < len(calendar) else d


def is_weekly(contract):
    return "W" in contract


def days(a, b):
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days


class Panel:
    """panel.get(date, contract) -> DataFrame indexed by strike, or None."""

    def __init__(self, df, calendar=None):
        df = df.sort_values(["date", "contract", "strike"])
        self.df = df
        self.calendar = np.array(sorted(df.date.unique()) if calendar is None else calendar)
        self.last = df.date.max()
        self._idx = {}
        for (d, c), g in df.groupby(["date", "contract"], sort=False):
            self._idx.setdefault(d, {})[c] = g.set_index("strike")[COLS]
        self._exp = {c: expiry_of(c, self.calendar) for c in df.contract.unique()}

    def contracts(self, date):
        return self._idx.get(date, {})

    def get(self, date, contract):
        return self._idx.get(date, {}).get(contract)

    def expiry(self, contract):
        return self._exp[contract]

    def truncate(self, date):
        """Same public trading calendar, but no price after `date`."""
        return Panel(self.df[self.df.date <= date], self.calendar)


def load(end):
    fs = [f for f in sorted(CLEAN.glob("txo_*.parquet")) if f.stem[4:8] <= end[:4]]
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return Panel(df[df.date <= end])


if __name__ == "__main__":
    print(build().drop(columns="file").sum())
