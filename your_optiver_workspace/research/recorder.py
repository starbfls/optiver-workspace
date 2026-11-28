"""
Market data recorder. READ-ONLY: never inserts, amends or deletes orders.

Records, for all instruments (see common/market_recorder.py for the file formats):
  data/books_<start>.csv   top 5 levels of each order book, every time it changes
  data/ticks_<start>.csv   every public trade (with buyer/seller if visible)
  data/feeds_<start>.csv   every social media post

Run:   /opt/venv/bin/python recorder.py
Stop:  Ctrl+C
Note:  it uses the team's single exchange connection, so no bot may run at the same
       time. The trading bot (market_maker/leadlag_mm.py) records the same files
       itself while it trades, so this script is only needed when no bot is running.
       History from before you connected: research/download_history.py.
"""

import sys
import time

from optibook.synchronous_client import Exchange

from common.market_recorder import DATA_DIR, MarketRecorder, now_iso

LOOP_SLEEP = 0.25
STATUS_EVERY = 30.0


def main():
    exchange = Exchange(max_nr_trade_history=1000)
    exchange.connect()
    time.sleep(1.0)
    instruments = exchange.get_instruments()
    rec = MarketRecorder(exchange, instruments)
    print(f"Recording {sorted(instruments)} into {DATA_DIR} (files *_{rec.stamp}.csv)")

    last_status = time.monotonic()
    try:
        while True:
            if not exchange.is_connected():
                print("Disconnected (someone else logged in?). Exiting.")
                sys.exit(1)

            for fd in rec.record_market():
                print(f"FEED {fd.timestamp}: {fd.post}")
            rec.flush()  # every loop, so monitor.py sees data within a second

            if time.monotonic() - last_status > STATUS_EVERY:
                last_status = time.monotonic()
                c = rec.counts
                print(f"{now_iso()} recorded books={c['books']} ticks={c['ticks']} feeds={c['feeds']}")

            time.sleep(LOOP_SLEEP)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        rec.close()


if __name__ == "__main__":
    main()
