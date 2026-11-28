"""
Offline replay of leadlag_mm.LeadLagMM on recorded data (research/data/books_*.csv +
ticks_*.csv). Does NOT connect to the exchange, so it is safe to run while a bot or
recorder is live.

Fill model (rough, but no look-ahead):
  * IOC orders are delayed by one step (LATENCY, 0.2 s) and fill against the top
    level of the book at that later time, if still marketable.
  * Resting limit orders fill when a later public trade goes STRICTLY through our
    price (conservative: assumes we are last in the queue at our own level), or when
    the opposite best price crosses our price (we would have been picked off).
  * PnL = cash + position valued at the final mid.

Usage:
  /opt/venv/bin/python replay_backtest.py                        # first 40 min of the newest file
  /opt/venv/bin/python replay_backtest.py --minutes 60 --file 20261128_114043
  /opt/venv/bin/python replay_backtest.py --compare              # also run variants
"""

import argparse
import glob
import logging
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

import leadlag_mm as bot_mod

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "data")
STEP = 0.2
LEVELS = 5


class FakeExchange:
    def __init__(self, books, ticks, tick_size=0.1):
        self.t = None
        self.tick_size = tick_size
        self.instr = {i: SimpleNamespace(instrument_id=i, tick_size=tick_size) for i in books.instrument.unique()}
        # per instrument arrays for fast "latest book at time t"
        self.bk = {}
        for iid, g in books.groupby("instrument"):
            self.bk[iid] = (g.t.values, g)
        self.ticks = ticks.sort_values("t")
        self.tick_t = self.ticks.t.values
        self.tick_pos = 0
        self.cur = {}
        self.orders = {i: {} for i in self.instr}
        self.pending_ioc = []
        self.pos = {i: 0 for i in self.instr}
        self.cash = 0.0
        self.cash_by = {i: 0.0 for i in self.instr}
        self.new_trades = {i: [] for i in self.instr}
        self.next_id = 1
        self.public = []
        self.n_fills = {"ioc": 0, "passive": 0}
        self.volume = {"ioc": 0, "passive": 0}

    # ------------------------------------------------------------ simulation
    def _book_at(self, iid, t):
        ts, g = self.bk[iid]
        k = np.searchsorted(ts, t, side="right") - 1
        if k < 0:
            return None
        r = g.iloc[k]
        bids = [SimpleNamespace(price=r[f"bid{i}_px"], volume=int(r[f"bid{i}_vol"]))
                for i in range(1, LEVELS + 1) if not pd.isna(r[f"bid{i}_px"])]
        asks = [SimpleNamespace(price=r[f"ask{i}_px"], volume=int(r[f"ask{i}_vol"]))
                for i in range(1, LEVELS + 1) if not pd.isna(r[f"ask{i}_px"])]
        return SimpleNamespace(timestamp=r.t, instrument_id=iid, bids=bids, asks=asks)

    def _fill(self, iid, side, price, vol, kind, oid):
        s = 1 if side == "bid" else -1
        self.pos[iid] += s * vol
        self.cash -= s * vol * price
        self.cash_by[iid] -= s * vol * price
        self.n_fills[kind] += 1
        self.volume[kind] += vol
        self.new_trades[iid].append(SimpleNamespace(instrument_id=iid, side=side, price=price, volume=vol,
                                                    order_id=oid, trade_id=0, timestamp=self.t))

    def advance(self, t):
        prev = self.t
        self.t = t
        self.cur = {iid: self._book_at(iid, t) for iid in self.instr}
        # delayed IOCs against the new book
        for iid, side, price, vol, oid in self.pending_ioc:
            b = self.cur[iid]
            if b is None:
                continue
            if side == "bid" and b.asks and b.asks[0].price <= price + 1e-9:
                self._fill(iid, side, b.asks[0].price, min(vol, b.asks[0].volume), "ioc", oid)
            elif side == "ask" and b.bids and b.bids[0].price >= price - 1e-9:
                self._fill(iid, side, b.bids[0].price, min(vol, b.bids[0].volume), "ioc", oid)
        self.pending_ioc = []
        if prev is None:
            return
        # public trades in (prev, t] against our resting orders
        end = np.searchsorted(self.tick_t, t, side="right")
        for k in range(self.tick_pos, end):
            tr = self.ticks.iloc[k]
            for o in list(self.orders[tr.instrument].values()):
                through = (o.side == "bid" and tr.price < o.price - 1e-9) or \
                          (o.side == "ask" and tr.price > o.price + 1e-9)
                if through:
                    v = min(o.volume, int(tr.volume))
                    self._fill(o.instrument_id, o.side, o.price, v, "passive", o.order_id)
                    o.volume -= v
                    if o.volume <= 0:
                        del self.orders[o.instrument_id][o.order_id]
        self.public[:] = [self.ticks.iloc[k] for k in range(self.tick_pos, end)]
        self.tick_pos = end
        # crossed by the book -> picked off
        for iid, b in self.cur.items():
            if b is None:
                continue
            for o in list(self.orders[iid].values()):
                if (o.side == "bid" and b.asks and b.asks[0].price <= o.price + 1e-9) or \
                   (o.side == "ask" and b.bids and b.bids[0].price >= o.price - 1e-9):
                    self._fill(iid, o.side, o.price, o.volume, "passive", o.order_id)
                    del self.orders[iid][o.order_id]

    def mark_by(self):
        out = {}
        for iid, p in self.pos.items():
            b = self.cur.get(iid)
            mid = (b.bids[0].price + b.asks[0].price) / 2 if b and b.bids and b.asks else 0.0
            out[iid] = round(self.cash_by[iid] + p * mid, 1)
        return out

    def mark(self):
        val = 0.0
        for iid, p in self.pos.items():
            b = self.cur.get(iid)
            if p and b and b.bids and b.asks:
                val += p * (b.bids[0].price + b.asks[0].price) / 2
        return self.cash + val

    # ------------------------------------------------------------ Exchange API used by the bot
    def get_tradable_instruments(self):
        return dict(self.instr)

    get_instruments = get_tradable_instruments

    def get_last_price_book(self, iid):
        return self.cur.get(iid)

    def get_positions(self):
        return dict(self.pos)

    def get_outstanding_orders(self, iid):
        return dict(self.orders[iid])

    def insert_order(self, iid, *, price, volume, side, order_type="limit"):
        oid = self.next_id
        self.next_id += 1
        if order_type == "ioc":
            self.pending_ioc.append((iid, side, price, volume, oid))
        else:
            self.orders[iid][oid] = SimpleNamespace(order_id=oid, instrument_id=iid, price=price,
                                                    volume=volume, side=side)
        return SimpleNamespace(success=True, order_id=oid, error_reason=None)

    def delete_order(self, iid, *, order_id):
        self.orders[iid].pop(order_id, None)
        return SimpleNamespace(success=True, error_reason=None)

    def poll_new_trades(self, iid):
        out, self.new_trades[iid] = self.new_trades[iid], []
        return out

    def poll_new_trade_ticks(self, iid):
        out = [SimpleNamespace(timestamp=r.trade_ts, instrument_id=iid, price=r.price, volume=int(r.volume),
                               aggressor_side=r.aggressor, buyer="", seller="", trade_id=r.trade_id)
               for r in self.public if r.instrument == iid]
        return out

    def poll_new_social_media_feeds(self):
        return []

    def get_pnl(self):
        return self.mark()

    def get_cash(self):
        return self.cash


def load(stamp, minutes, offset):
    books = pd.read_csv(os.path.join(DATA, f"books_{stamp}.csv"))
    ticks = pd.read_csv(os.path.join(DATA, f"ticks_{stamp}.csv"))
    books["t"] = pd.to_datetime(books.book_ts, format="ISO8601").astype("int64") / 1e9
    ticks["t"] = pd.to_datetime(ticks.trade_ts, format="ISO8601").astype("int64") / 1e9
    t0 = books.t.min() + offset * 60
    t1 = t0 + minutes * 60
    books = books[(books.t <= t1)].sort_values("t")
    ticks = ticks[(ticks.t > t0) & (ticks.t <= t1)]
    return books, ticks, t0, t1


def run(books, ticks, t0, t1, label, overrides=None, record_dir=None):
    saved = {}
    for k, v in (overrides or {}).items():
        saved[k] = getattr(bot_mod, k)
        setattr(bot_mod, k, v)
    try:
        ex = FakeExchange(books, ticks)
        clock = {"t": t0}
        ex.advance(t0)
        bot = bot_mod.LeadLagMM(ex, clock=lambda: clock["t"], record=bool(record_dir), rec_dir=record_dir)
        bot.last_status = 1e18  # silence periodic status
        t = t0
        while t < t1:
            t += STEP
            clock["t"] = t
            ex.advance(t)
            bot.step()
        ex.advance(t + STEP)
        bot.close()
        pos = {k: v for k, v in ex.pos.items() if v}
        print(f"{label:38} PnL {ex.mark():9.1f} | fills ioc {ex.n_fills['ioc']:4d} ({ex.volume['ioc']:5d} lots)"
              f" passive {ex.n_fills['passive']:5d} ({ex.volume['passive']:6d} lots) | end pos {pos}")
        print(f"{'':38} per instrument: {ex.mark_by()}")
        return ex
    finally:
        for k, v in saved.items():
            setattr(bot_mod, k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="session stamp, e.g. 20261128_114043 (default: newest)")
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--offset", type=float, default=0, help="minutes to skip from the start of the file")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--record-dir", help="also test the recorder: write CSVs into this directory")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
    stamps = sorted(os.path.basename(p)[6:-4] for p in glob.glob(os.path.join(DATA, "books_*.csv")))
    stamp = args.file or stamps[-1]
    books, ticks, t0, t1 = load(stamp, args.minutes, args.offset)
    print(f"Replaying books_{stamp}.csv, {args.minutes:.0f} min from +{args.offset:.0f} min "
          f"({len(books)} book rows, {len(ticks)} trades)")

    run(books, ticks, t0, t1, "current config", record_dir=args.record_dir)
    if args.compare:
        both = {i: dict(c, quote="both") for i, c in bot_mod.CONFIG.items()}
        run(books, ticks, t0, t1, "+ two-sided quotes on all stocks", {"CONFIG": both})
        tight = {i: dict(quote="both", min_half=0.5) for i in bot_mod.CONFIG}
        run(books, ticks, t0, t1, "v1-like: tight quotes, no lead-lag", {"LEADLAG_WEIGHT": 0.0, "CONFIG": tight})
        only_take = {i: dict(c, quote="none") for i, c in bot_mod.CONFIG.items()}
        run(books, ticks, t0, t1, "takes only (no exit quotes)", {"CONFIG": only_take})

if __name__ == "__main__":
    main()
