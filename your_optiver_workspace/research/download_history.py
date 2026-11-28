"""
Backfill the FULL market history (trades, orders, order books) from the exchange's
historical-data API. Uses HTTP, NOT the exchange connection, so it can run while
the bot is trading. Covers the time before our recorder/bot was connected.

Downloads are cached in research/history/cache (durable; the default /tmp cache is
not), so re-running only fetches what is missing. With --export the data is also
written as one parquet file per feed per day in research/history/.

Usage:
  /opt/venv/bin/python download_history.py                       # last 6 hours
  /opt/venv/bin/python download_history.py --hours 24 --export
  /opt/venv/bin/python download_history.py --start "2026-11-28 08:00" --end "2026-11-28 14:00"
  (times are UTC)

Loading in Python afterwards:
  import pandas as pd
  trades = pd.read_parquet("history/trades_20261128.parquet")
"""

import argparse
import os
import time
from datetime import datetime, timedelta, timezone

from optibook.historical_data_loader import HistoricalDataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "history")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
CHUNK = timedelta(hours=1)
FEEDS = ("trades", "orders", "pricebooks")
MAX_TRIES = 6


def parse_utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def with_retry(fn, what):
    """The API answers 429 (rate limit, 30 req/min) and sometimes 502; back off and retry."""
    delay = 5.0
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return fn()
        except Exception as e:  # requests.HTTPError, ValueError (429), timeouts
            msg = str(e).splitlines()[0][:160]
            if attempt == MAX_TRIES:
                print(f"  FAILED {what}: {msg}")
                return None
            print(f"  retry {attempt}/{MAX_TRIES - 1} for {what} in {delay:.0f}s: {msg}")
            time.sleep(delay)
            delay = min(delay * 2, 60.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", help="UTC, e.g. '2026-11-28 08:00'")
    ap.add_argument("--end", help="UTC, default now")
    ap.add_argument("--hours", type=float, default=6.0, help="if --start not given: this many hours back")
    ap.add_argument("--feeds", default=",".join(FEEDS))
    ap.add_argument("--export", action="store_true", help="also write one parquet per feed per day")
    args = ap.parse_args()

    end = parse_utc(args.end) if args.end else datetime.now(timezone.utc)
    start = parse_utc(args.start) if args.start else end - timedelta(hours=args.hours)
    feeds = [f.strip() for f in args.feeds.split(",") if f.strip()]
    os.makedirs(CACHE_DIR, exist_ok=True)
    loader = HistoricalDataLoader(data_dir=CACHE_DIR)
    print(f"Downloading {feeds} from {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC into {CACHE_DIR}")

    failed = []
    t = start
    while t < end:
        t2 = min(t + CHUNK, end)
        for feed in feeds:
            fn = getattr(loader, f"download_{feed}")
            res = with_retry(lambda: fn(t, t2, show_progress=False), f"{feed} {t:%H:%M}-{t2:%H:%M}")
            if res is None:
                failed.append((feed, t, t2))
            else:
                print(f"  {feed:10} {t:%m-%d %H:%M}-{t2:%H:%M}: {len(res)} file(s)")
        t = t2

    if args.export:
        day = start.replace(hour=0, minute=0, second=0, microsecond=0)
        while day < end:
            d0, d1 = max(day, start), min(day + timedelta(days=1), end)
            for feed in feeds:
                try:
                    df = getattr(loader, f"load_{feed}_df")(d0, d1)
                except Exception as e:
                    print(f"  export {feed} {day:%Y%m%d} failed: {e}")
                    continue
                path = os.path.join(OUT_DIR, f"{feed}_{day:%Y%m%d}.parquet")
                df.to_parquet(path, index=False)
                print(f"  wrote {path} ({len(df)} rows)")
            day += timedelta(days=1)

    if failed:
        print(f"\n{len(failed)} chunk(s) failed (API down?). Re-run later, cached chunks are skipped:")
        for feed, a, b in failed:
            print(f"  {feed} {a:%Y-%m-%d %H:%M} -> {b:%H:%M}")
    else:
        print("\nDone.")


if __name__ == "__main__":
    main()
