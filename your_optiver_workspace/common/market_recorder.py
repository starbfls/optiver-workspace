"""
Shared market-data recorder. Used by research/recorder.py (stand-alone, read-only)
and by trading bots (recording while trading, since the team only has ONE exchange
connection and a separate recorder would kick the bot off).

All files go to research/data/ with one timestamp per session:

  books_<stamp>.csv    top LEVELS of every order book, written whenever the book changes
  ticks_<stamp>.csv    every public trade
  feeds_<stamp>.csv    every social media post
  fills_<stamp>.csv    our own fills (private trades)               -- bots only
  orders_<stamp>.csv   every insert / delete we send + the response  -- bots only
  status_<stamp>.csv   positions, cash and PnL every STATUS_EVERY s  -- bots only
  signals_<stamp>.csv  free-form per-loop strategy values            -- bots only

books/ticks/feeds have the same columns as the original recorder, so monitor.py and
earlier analysis keep working.
"""

import csv
import json
import os
import time
from datetime import datetime, timezone

LEVELS = 5
STATUS_EVERY = 5.0
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "data")


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def iso(ts):
    if ts is None:
        return ""
    return ts.isoformat() if hasattr(ts, "isoformat") else str(ts)


class MarketRecorder:
    def __init__(self, exchange, instruments, data_dir=DATA_DIR, levels=LEVELS, bot_files=False, tag=""):
        """bot_files=True also creates fills/orders/status/signals files."""
        self.exchange = exchange
        self.instruments = sorted(instruments)
        self.levels = levels
        os.makedirs(data_dir, exist_ok=True)
        self.stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + (f"_{tag}" if tag else "")
        self.data_dir = data_dir
        self._files = {}
        self._writers = {}

        book_header = ["recv_ts", "book_ts", "instrument"]
        for side in ("bid", "ask"):
            for i in range(1, levels + 1):
                book_header += [f"{side}{i}_px", f"{side}{i}_vol"]
        self._open("books", book_header)
        self._open("ticks", ["recv_ts", "trade_ts", "instrument", "price", "volume", "aggressor",
                             "buyer", "seller", "trade_id"])
        self._open("feeds", ["recv_ts", "feed_ts", "post", "meta_data"])
        if bot_files:
            self._open("fills", ["recv_ts", "trade_ts", "instrument", "side", "price", "volume",
                                 "order_id", "trade_id"])
            self._open("orders", ["recv_ts", "action", "instrument", "side", "price", "volume",
                                  "order_type", "order_id", "success", "error", "reason"])
            self._open("status", ["recv_ts", "pnl", "cash", "positions_json"])
            self._open("signals", ["recv_ts", "instrument", "values_json"])

        self._last_book_ts = {}
        self._last_status = 0.0
        self.counts = {k: 0 for k in self._writers}

    # ------------------------------------------------------------------ plumbing
    def _open(self, name, header):
        path = os.path.join(self.data_dir, f"{name}_{self.stamp}.csv")
        f = open(path, "w", newline="")
        w = csv.writer(f)
        w.writerow(header)
        self._files[name], self._writers[name] = f, w

    def _row(self, name, row):
        w = self._writers.get(name)
        if w is not None:
            w.writerow(row)
            self.counts[name] += 1

    def flush(self):
        for f in self._files.values():
            f.flush()

    def close(self):
        for f in self._files.values():
            try:
                f.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ market data
    def record_market(self):
        """Call once per loop: books that changed, new public trades, new feeds.
        Returns the list of new SocialMediaFeed objects (so a bot can react to them)."""
        ex = self.exchange
        self.new_ticks = []      # public trades polled in this call (bots can use them)
        for iid in self.instruments:
            book = ex.get_last_price_book(iid)
            if book is not None and book.timestamp != self._last_book_ts.get(iid):
                self._last_book_ts[iid] = book.timestamp
                row = [now_iso(), iso(book.timestamp), iid]
                for side in (book.bids or [], book.asks or []):
                    for i in range(self.levels):
                        row += [side[i].price, side[i].volume] if i < len(side) else ["", ""]
                self._row("books", row)

            for t in ex.poll_new_trade_ticks(iid):
                self.new_ticks.append(t)
                self._row("ticks", [now_iso(), iso(t.timestamp), t.instrument_id, t.price, t.volume,
                                    t.aggressor_side, t.buyer, t.seller, t.trade_id])

        feeds = ex.poll_new_social_media_feeds()
        for fd in feeds:
            self._row("feeds", [now_iso(), iso(fd.timestamp), fd.post, fd.meta_data])
        return feeds

    # ------------------------------------------------------------------ bot side
    def record_fills(self, iid):
        """Polls our private trades for iid, records them and returns them.
        Use this INSTEAD of exchange.poll_new_trades (polling consumes them)."""
        trades = self.exchange.poll_new_trades(iid)
        for t in trades:
            self._row("fills", [now_iso(), iso(t.timestamp), t.instrument_id, t.side, t.price, t.volume,
                                t.order_id, t.trade_id])
        return trades

    def record_order(self, action, iid, side="", price="", volume="", order_type="", order_id="",
                     response=None, reason=""):
        success = getattr(response, "success", "") if response is not None else ""
        error = getattr(response, "error_reason", "") if response is not None else ""
        if order_id == "" and response is not None:
            order_id = getattr(response, "order_id", "") or ""
        self._row("orders", [now_iso(), action, iid, side, price, volume, order_type, order_id,
                             success, error or "", reason])

    def record_status(self, force=False):
        """Positions / cash / PnL snapshot, at most every STATUS_EVERY seconds."""
        now = time.monotonic()
        if not force and now - self._last_status < STATUS_EVERY:
            return
        self._last_status = now
        ex = self.exchange
        try:
            pnl = ex.get_pnl()
        except Exception:
            pnl = ""
        self._row("status", [now_iso(), pnl, ex.get_cash(), json.dumps(ex.get_positions(), sort_keys=True)])

    def record_signal(self, iid, values):
        self._row("signals", [now_iso(), iid, json.dumps(values, separators=(",", ":"))])
