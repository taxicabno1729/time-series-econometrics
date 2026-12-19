#!/usr/bin/env python3
"""Fetch daily commodity futures closes from Yahoo Finance and write a CSV.

Symbols: BZ=F (Brent), CL=F (WTI), GC=F (gold), HG=F (copper).
Real market data; CI uses the committed CSV and never hits the network.

    python3 scripts/fetch_data.py --range 5y --out data/commodities_daily.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SYMBOLS = {"brent": "BZ=F", "wti": "CL=F", "gold": "GC=F", "copper": "HG=F"}
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range={rng}&interval=1d"


def fetch(sym: str, rng: str) -> dict[str, float]:
    req = urllib.request.Request(
        URL.format(sym=sym, rng=rng),
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
    result = data["chart"]["result"][0]
    ts = result["timestamp"]
    close = result["indicators"]["quote"][0]["close"]
    out: dict[str, float] = {}
    for t, c in zip(ts, close):
        if c is None:
            continue
        day = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d")
        out[day] = float(c)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--range", default="5y")
    ap.add_argument("--out", default="data/commodities_daily.csv")
    args = ap.parse_args()

    series = {name: fetch(sym, args.range) for name, sym in SYMBOLS.items()}
    common = sorted(set.intersection(*[set(v) for v in series.values()]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", *SYMBOLS.keys()])
        w.writeheader()
        for day in common:
            w.writerow({"date": day, **{k: round(series[k][day], 4) for k in SYMBOLS}})

    print(f"wrote {out}: {len(common)} aligned trading days, "
          f"{common[0]} -> {common[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
