"""
trade_23_sim -- offline replay of recorded Optibook sessions (no exchange connection).

* ReplaySession : loads research/data/books_<stamp>.csv + ticks_<stamp>.csv
* FakeExchange  : optibook-compatible subset (books, ticks, orders, fills, positions, PnL)
                  IOC  -> fills against the visible book (top 5 levels), as live (99% fill rate)
                  limit-> rests with FIFO queue position: fills when public trades at our price
                          exhaust the queue ahead, when a trade prints through our price, or
                          when the opposite touch moves onto our price
* backtest      : runs the real trade_23.Trade23 class on a simulated 0.2 s clock

Caveats: no market impact beyond consumed liquidity; book volume we took is not removed
from later snapshots; passive fills are an approximation. Use it to compare settings
and to catch bugs, not as a PnL forecast.

Usage:
  /opt/venv/bin/python trade_23_sim.py                              # all sessions
  /opt/venv/bin/python trade_23_sim.py --since 18:00 --model m.json
  /opt/venv/bin/python trade_23_sim.py --set take_edge=1.5 --quote
"""

import argparse
import glob
import logging
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trade_23 as T  # noqa: E402
import importlib  # noqa: E402
BOT = {"module": "trade_23", "cls": "Trade23"}

from common.market_recorder import DATA_DIR  # noqa: E402  (absolute: survives moving this file)
LEVELS = 5


# ============================================================== data
def find_sessions(data_dir=DATA_DIR, min_rows=4000, since=None, until=None):
    """[(books_path, ticks_path)] for recordings with >= min_rows book rows.
    since/until: 'HH:MM' (UTC) compared with the session start time in the file name."""
    out = []
    for f in sorted(glob.glob(os.path.join(data_dir, "books_*.csv"))):
        stamp = os.path.basename(f)[6:21]                  # YYYYMMDD_HHMMSS
        hhmm = f"{stamp[9:11]}:{stamp[11:13]}"
        if (since and hhmm < since) or (until and hhmm >= until):
            continue
        with open(f) as fh:
            n = sum(1 for _ in fh)
        if n < min_rows:
            continue
        tk = f.replace("books_", "ticks_")
        out.append((f, tk if os.path.exists(tk) else None))
    return out


class PV:
    __slots__ = ("price", "volume")

    def __init__(self, price, volume):
        self.price, self.volume = price, volume


class Book:
    __slots__ = ("timestamp", "instrument_id", "bids", "asks")

    def __init__(self, ts, iid, bids, asks):
        self.timestamp, self.instrument_id, self.bids, self.asks = ts, iid, bids, asks


class Tick:
    __slots__ = ("timestamp", "instrument_id", "price", "volume", "aggressor_side", "buyer", "seller", "trade_id")

    def __init__(self, ts, iid, price, volume, aggr):
        self.timestamp, self.instrument_id, self.price, self.volume = ts, iid, price, volume
        self.aggressor_side, self.buyer, self.seller, self.trade_id = aggr, "", "", 0


class ReplaySession:
    """Time-ordered book snapshots and public trades of one recording (exchange time, s)."""

    def __init__(self, books_path, ticks_path=None):
        self.name = os.path.basename(books_path)[6:-4]
        b = pd.read_csv(books_path)
        b = b.dropna(subset=["bid1_px", "ask1_px"])
        b = b[b.ask1_px > b.bid1_px]
        t = pd.to_datetime(b.book_ts, format="ISO8601", utc=True).astype("int64").values / 1e9
        order = np.argsort(t, kind="stable")
        b, t = b.iloc[order], t[order]
        self.instruments = sorted(b.instrument.unique())
        cols = [f"{s}{i}_{k}" for s in ("bid", "ask") for i in range(1, LEVELS + 1) for k in ("px", "vol")]
        vals = b[cols].values
        self.books = []
        for ti, iid, row in zip(t, b.instrument.values, vals):
            bids, asks = [], []
            for i in range(LEVELS):
                p, v = row[2 * i], row[2 * i + 1]
                if p == p and v == v and v > 0:
                    bids.append(PV(round(float(p), 6), int(v)))
                p, v = row[2 * LEVELS + 2 * i], row[2 * LEVELS + 2 * i + 1]
                if p == p and v == v and v > 0:
                    asks.append(PV(round(float(p), 6), int(v)))
            self.books.append((ti, Book(ti, iid, bids, asks)))
        self.ticks = []
        if ticks_path and os.path.exists(ticks_path):
            k = pd.read_csv(ticks_path)
            if len(k):
                tt = pd.to_datetime(k.trade_ts, format="ISO8601", utc=True).astype("int64").values / 1e9
                for ti, iid, p, v, a in sorted(zip(tt, k.instrument.values, k.price.values, k.volume.values,
                                                   k.aggressor.values), key=lambda r: r[0]):
                    self.ticks.append((ti, Tick(ti, iid, round(float(p), 6), int(v), a)))
        self.start = self.books[0][0] if self.books else 0.0
        self.end = self.books[-1][0] if self.books else 0.0


# ============================================================== fake exchange
class _Instr:
    def __init__(self, iid, tick):
        self.instrument_id, self.tick_size = iid, tick
        self.price_change_limit, self.price_limit = None, None


class _Resp:
    __slots__ = ("success", "order_id", "error_reason")

    def __init__(self, ok, oid=None, err=None):
        self.success, self.order_id, self.error_reason = ok, oid, err


class _Order:
    __slots__ = ("order_id", "instrument_id", "price", "volume", "side", "queue")

    def __init__(self, oid, iid, price, volume, side, queue):
        self.order_id, self.instrument_id, self.price, self.volume, self.side, self.queue = \
            oid, iid, price, volume, side, queue


class _Fill:
    __slots__ = ("timestamp", "order_id", "trade_id", "instrument_id", "price", "volume", "side")

    def __init__(self, ts, oid, iid, price, volume, side):
        self.timestamp, self.order_id, self.trade_id = ts, oid, 0
        self.instrument_id, self.price, self.volume, self.side = iid, price, volume, side


class FakeExchange:
    def __init__(self, session, tick=0.1, hard_limit=100):
        self.s = session
        self.instr = {i: _Instr(i, tick) for i in session.instruments}
        self.hard_limit = hard_limit
        self.book = {}
        self.consumed = defaultdict(int)          # (iid, side, price) -> lots taken from this snapshot
        self.new_ticks = defaultdict(list)
        self.new_fills = defaultdict(list)
        self.orders = defaultdict(dict)
        self.pos = defaultdict(int)
        self.cash = defaultdict(float)
        self.last_trade = {}
        self.ib = self.it = 0
        self.now = session.start
        self.next_id = 1
        self.n_msgs = 0
        self.traded = defaultdict(int)
        # temporary price impact of our own aggressive orders (0 = off, the default):
        # extra cost per lot = IMPACT * (lots taken / lots at the touch) ticks. Models that a
        # big IOC moves the price against us and alerts competitors -- the replay can't see it.
        self.impact = float(os.environ.get("SIM_IMPACT", "0"))
        self.impact_cost = 0.0

    # ------------------------------------------------ replay
    def advance_to(self, t):
        bs, ts = self.s.books, self.s.ticks
        while True:
            tb = bs[self.ib][0] if self.ib < len(bs) else np.inf
            tt = ts[self.it][0] if self.it < len(ts) else np.inf
            if min(tb, tt) > t:
                break
            if tb <= tt:
                bk = bs[self.ib][1]
                self.ib += 1
                self.book[bk.instrument_id] = bk
                for k in [k for k in self.consumed if k[0] == bk.instrument_id]:
                    del self.consumed[k]
                self._match_book(bk)
            else:
                tk = ts[self.it][1]
                self.it += 1
                self.new_ticks[tk.instrument_id].append(tk)
                self.last_trade[tk.instrument_id] = tk.price
                self._match_tick(tk)
        self.now = t

    def _fill(self, o, vol, price):
        d = 1 if o.side == "bid" else -1
        self.pos[o.instrument_id] += d * vol
        self.cash[o.instrument_id] -= d * vol * price
        self.traded[o.instrument_id] += vol
        self.new_fills[o.instrument_id].append(_Fill(self.now, o.order_id, o.instrument_id, price, vol, o.side))
        o.volume -= vol
        if o.volume <= 0:
            self.orders[o.instrument_id].pop(o.order_id, None)

    def _match_tick(self, tk):
        for o in list(self.orders[tk.instrument_id].values()):
            if o.side == "bid" and tk.aggressor_side == "ask" and tk.price <= o.price + 1e-9:
                through = tk.price < o.price - 1e-9
            elif o.side == "ask" and tk.aggressor_side == "bid" and tk.price >= o.price - 1e-9:
                through = tk.price > o.price + 1e-9
            else:
                continue
            if through:
                self._fill(o, min(o.volume, tk.volume), o.price)
            else:
                o.queue -= tk.volume
                if o.queue < 0:
                    self._fill(o, min(o.volume, -o.queue), o.price)
                    o.queue = 0

    def _match_book(self, bk):
        for o in list(self.orders[bk.instrument_id].values()):
            opp = bk.asks if o.side == "bid" else bk.bids
            same = bk.bids if o.side == "bid" else bk.asks
            if opp and ((o.side == "bid" and opp[0].price <= o.price + 1e-9) or
                        (o.side == "ask" and opp[0].price >= o.price - 1e-9)):
                self._fill(o, min(o.volume, opp[0].volume), o.price)
                continue
            lvl = next((l.volume for l in same if abs(l.price - o.price) < 1e-9), 0)
            o.queue = min(o.queue, lvl)

    # ------------------------------------------------ optibook API subset
    def is_connected(self):
        return True

    def get_tradable_instruments(self):
        return dict(self.instr)

    get_instruments = get_tradable_instruments

    def get_last_price_book(self, iid):
        """Recorded book plus our own resting orders (the real exchange book contains them)."""
        bk = self.book.get(iid)
        mine = self.orders[iid]
        if bk is None or not mine:
            return bk
        lv = {"bid": {l.price: l.volume for l in bk.bids}, "ask": {l.price: l.volume for l in bk.asks}}
        for o in mine.values():
            lv[o.side][o.price] = lv[o.side].get(o.price, 0) + o.volume
        bids = [PV(p, v) for p, v in sorted(lv["bid"].items(), reverse=True)]
        asks = [PV(p, v) for p, v in sorted(lv["ask"].items())]
        return Book(bk.timestamp, iid, bids, asks)

    def poll_new_trade_ticks(self, iid):
        out, self.new_ticks[iid] = self.new_ticks[iid], []
        return out

    def poll_new_trades(self, iid):
        out, self.new_fills[iid] = self.new_fills[iid], []
        return out

    def poll_new_social_media_feeds(self):
        return []

    def get_positions(self):
        return {i: self.pos[i] for i in self.instr}

    def get_cash(self):
        return sum(self.cash.values())

    def get_pnl(self, valuations=None):
        v = valuations or {}
        total = sum(self.cash.values())
        for i, p in self.pos.items():
            if p:
                px = v.get(i, self.last_trade.get(i))
                if px is None:
                    return float("nan")
                total += p * px
        return total

    def get_outstanding_orders(self, iid):
        return dict(self.orders[iid])

    def insert_order(self, iid, *, price, volume, side, order_type="limit"):
        self.n_msgs += 1
        tick = self.instr[iid].tick_size
        if side not in ("bid", "ask") or order_type not in ("limit", "ioc"):
            return _Resp(False, err="bad side/type")
        if not (1 <= volume <= 100000) or abs(price / tick - round(price / tick)) > 1e-6:
            return _Resp(False, err="bad price/volume")
        resting = sum(o.volume for o in self.orders[iid].values() if o.side == side)
        d = 1 if side == "bid" else -1
        if d * self.pos[iid] + resting + volume > self.hard_limit:
            return _Resp(False, err="position limit")
        oid = self.next_id
        self.next_id += 1
        bk = self.book.get(iid)
        o = _Order(oid, iid, price, volume, side, 0)
        self.orders[iid][oid] = o
        taken = 0
        if bk is not None:          # marketable part
            opp = bk.asks if side == "bid" else bk.bids
            oside = "ask" if side == "bid" else "bid"
            for lv in opp:
                if o.volume <= 0 or (side == "bid" and lv.price > price + 1e-9) or \
                        (side == "ask" and lv.price < price - 1e-9):
                    break
                key = (iid, oside, lv.price)
                avail = lv.volume - self.consumed[key]
                if avail <= 0:
                    continue
                q = min(avail, o.volume)
                self.consumed[key] += q
                self._fill(o, q, lv.price)
                taken += q
        if bk is not None and self.impact > 0 and taken:
            touch = max(1, opp[0].volume)
            extra = self.impact * (taken / touch) * self.instr[iid].tick_size * taken
            self.cash[iid] -= extra            # paid on top of the book prices
            self.impact_cost += extra
        if o.volume > 0:
            if order_type == "ioc":
                self.orders[iid].pop(oid, None)
            elif bk is not None:
                same = bk.bids if side == "bid" else bk.asks
                o.queue = next((l.volume for l in same if abs(l.price - price) < 1e-9), 0)
        return _Resp(True, oid)

    def delete_order(self, iid, *, order_id):
        self.n_msgs += 1
        if self.orders[iid].pop(order_id, None) is None:
            return _Resp(False, err="Could not find order id to delete")
        return _Resp(True)

    def amend_order(self, iid, *, order_id, volume):
        self.n_msgs += 1
        o = self.orders[iid].get(order_id)
        if o is None or volume < 1:
            return _Resp(False, err="bad amend")
        o.volume = volume
        return _Resp(True)

    def mids(self):
        return {i: 0.5 * (b.bids[0].price + b.asks[0].price) for i, b in self.book.items() if b.bids and b.asks}


# ============================================================== backtest
def run_session(job):
    books, ticks, model, cfg, step, verbose, bot_mod = job
    BOT["module"], BOT["cls"] = bot_mod
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    sess = ReplaySession(books, ticks)
    ex = FakeExchange(sess)
    clock = [sess.start + 1.0]
    ex.advance_to(clock[0])
    bank = T.ModelBank(model, cfg, loop_dt=step)
    mod = importlib.import_module(BOT["module"])
    bank = mod.ModelBank(model, cfg, loop_dt=step)
    bot = getattr(mod, BOT["cls"])(ex, bank, cfg, clock=lambda: clock[0], record=False)
    equity, t = [], clock[0]
    while t < sess.end:
        ex.advance_to(t)
        clock[0] = t
        bot.step()
        if not equity or t - equity[-1][0] >= 5.0:
            equity.append((t, ex.get_pnl(ex.mids())))
        ph = bot.c.get("phases") if hasattr(mod, "next_wake") else None
        t = mod.next_wake(t, ph) if ph else t + step      # exchange timestamps = wall clock
    mids = ex.mids()
    per = {i: ex.cash[i] + ex.pos[i] * mids.get(i, ex.last_trade.get(i, 0)) for i in ex.instr}
    eq = np.array([e for _, e in equity if e == e] or [0.0])
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    mk = {k: (v[0] / v[1], v[1]) for k, v in bot.stats["mk"].items() if v[1]}
    return dict(name=sess.name, minutes=(sess.end - sess.start) / 60, pnl=sum(per.values()), per=per,
                dd=dd, msgs=ex.n_msgs, takes=bot.stats["takes"], exits=bot.stats["exits"],
                fills=dict(bot.stats["fills"]), mk=mk, traded=dict(ex.traded),
                end_pos={i: p for i, p in ex.pos.items() if p})


def main(argv=None):
    ap = argparse.ArgumentParser(description="trade_23 replay backtest")
    ap.add_argument("--model", default=T.DEFAULT_MODEL)
    ap.add_argument("--bot", default="trade_23", help="bot module to replay, e.g. trade_01")
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--since"), ap.add_argument("--until")
    ap.add_argument("--min-rows", type=int, default=4000)
    ap.add_argument("--step", type=float, default=0.2, help="simulated loop period (s)")
    ap.add_argument("--quote", action="store_true")
    ap.add_argument("--no-online", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    ap.add_argument("--verbose", action="store_true", help="bot INFO logs (single process)")
    ap.add_argument("--procs", type=int, default=min(16, os.cpu_count() or 1))
    args = ap.parse_args(argv)
    cfg = importlib.import_module(args.bot).parse_overrides(args.set)   # the bot's own config keys
    if args.quote:
        cfg["quote"] = True
    if args.no_online:
        cfg["online"] = False
    sessions = find_sessions(args.data, args.min_rows, args.since, args.until)
    if not sessions:
        raise SystemExit("no sessions found")
    bot_mod = (args.bot, "Trade" + args.bot.split("_")[1])
    jobs = [(b, t, args.model, cfg, args.step, args.verbose, bot_mod) for b, t in sessions]
    if args.verbose or args.procs <= 1:
        res = [run_session(j) for j in jobs]
    else:
        with Pool(args.procs) as pool:
            res = pool.map(run_session, jobs)
    tot = defaultdict(float)
    print(f"{'session':28} {'min':>5} {'pnl':>8} {'maxDD':>7} {'takes':>5} {'exits':>5} {'msgs':>6}  fills / markout(t/lot)")
    for r in res:
        mk = " ".join(f"{k}:{v[0]:+.2f}({v[1]})" for k, v in r["mk"].items())
        print(f"{r['name']:28} {r['minutes']:5.1f} {r['pnl']:+8.1f} {r['dd']:7.1f} {r['takes']:5d} "
              f"{r['exits']:5d} {r['msgs']:6d}  {r['fills']}  {mk}")
        for i, v in r["per"].items():
            tot[i] += v
    minutes = sum(r["minutes"] for r in res)
    total = sum(r["pnl"] for r in res)
    print(f"\nTOTAL {total:+.1f} over {minutes:.0f} min ({60 * total / max(minutes, 1e-9):+.1f}/h), "
          f"worst session DD {max(r['dd'] for r in res):.1f}, losing sessions "
          f"{sum(r['pnl'] < 0 for r in res)}/{len(res)}")
    print("per stock:", " ".join(f"{k}:{v:+.1f}" for k, v in sorted(tot.items())))
    return res


if __name__ == "__main__":
    main()
