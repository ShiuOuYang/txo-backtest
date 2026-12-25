"""Download TXO daily data from FinMind, one gzip JSON per calendar year (resumable).

Respects the API's rate limit: on HTTP 402/429 it waits instead of retrying hard.
Raw responses are stored unmodified; MANIFEST.csv records time, rows and sha256.
Optional: set FINMIND_TOKEN for a higher quota.
"""
import csv, datetime as dt, gzip, hashlib, json, os, sys, time
import urllib.error, urllib.parse, urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
URL = "https://api.finmindtrade.com/api/v4/data"


def fetch(params):
    req = urllib.request.Request(URL + "?" + urllib.parse.urlencode(params))
    if tok := os.environ.get("FINMIND_TOKEN"):
        req.add_header("Authorization", f"Bearer {tok}")
    errors = 0
    while True:
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = r.read()
            if json.loads(body).get("status") == 200:
                return body
            raise RuntimeError(body[:200])
        except urllib.error.HTTPError as e:
            if e.code in (402, 429):
                print("  rate limited, waiting 120s", flush=True)
                time.sleep(120)
                continue
            if e.code < 500:
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            err = e
        errors += 1
        if errors > 6:
            raise err
        time.sleep(5 * errors)


def save(out, body):
    rows = json.loads(body)["data"]
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(body, 6))
    tmp.rename(out)
    man = RAW / "MANIFEST.csv"
    new = not man.exists()
    with man.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "downloaded_utc", "rows", "days", "first", "last", "sha256_json"])
        ds = {r["date"] for r in rows}
        w.writerow([out.name, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), len(rows), len(ds),
                    min(ds, default=""), max(ds, default=""), hashlib.sha256(body).hexdigest()])
    print(out.name, len(rows), len(ds), flush=True)


def main(first=2008, last=2026):
    """One request per year (the quota counts requests, not rows)."""
    RAW.mkdir(parents=True, exist_ok=True)
    for y in range(int(first), int(last) + 1):
        out = RAW / f"txo_{y}.json.gz"
        if not out.exists():
            save(out, fetch(dict(dataset="TaiwanOptionDaily", data_id="TXO",
                                 start_date=f"{y}-01-01", end_date=f"{y}-12-31")))
            time.sleep(1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
