"""
Bot v3: lead-lag arbitrage on 3 stock pairs + records all market data while trading.

What the data (28-Nov, 11:40-13:38, research/data) showed
--------------------------------------------------------
* Three pairs move together: AVGO->NBIS (5s corr 0.96), MU->CRWV (0.86),
  NVDA->SNDK (0.85). The leader always moves first; the follower catches up
  0.5-2 s later (never the other way round).
* Quoting the followers naively is costly: big trades in NBIS / SNDK leave the
  passive side -6.3 / -4.6 ticks behind after 5 s. Those are lead-lag bots picking
  off stale quotes. v1/v2 quoted 1 tick wide on everything and lost ~90 in 15 min.
* AVGO / NVDA / AMD move 2-3 ticks per second against a 1-tick spread, so joining
  the touch there gets run over; one tick behind the touch the markout is positive.

Strategy
--------
1. Fair value = microprice. For a follower we add the catch-up still to come:
       gap = follower move - beta * leader move   (over the last LAG_WINDOW s)
       fv  = microprice - LEADLAG_WEIGHT * gap
   beta starts at the measured value and is re-estimated live.
2. Taker: when fv is more than `take_edge` ticks through the far touch of a
   follower, we take with an IOC (we become the lead-lag arb).
3. Exit: a passive "reduce-only" quote around fv (minus inventory skew,
   half-spread = max(min_half, vol_mult * 1s volatility)) on the side that closes
   the position; it gets filled once the follower has caught up.
   Two-sided market making is still available per stock (quote="both") but lost
   money in every replay, so it is off by default.
4. Risk: soft limit per instrument (stop adding), worst-case hard-limit check that
   counts resting orders, inventory skew, take cooldown, global message budget
   with cancels first, and any leftover position in a non-quoted stock (positions
   survive restarts) is automatically quoted out with reduce-only orders.

Everything is recorded into research/data/*_<stamp>_mm.csv (books, ticks, feeds,
our fills, every order we send, positions/PnL, per-loop signals), so no separate
recorder is needed (it would kick this bot off -- one connection per team).

Run:   cd market_maker && /opt/venv/bin/python leadlag_mm.py
Stop:  Ctrl+C  (the exchange cancels all our orders on disconnect; positions stay,
       use flatten.py to close them)
"""

import logging
import math
import os
import sys
import time
from collections import deque

from common.market_recorder import MarketRecorder

# ---------------------------------------------------------------- parameters
HARD_LIMIT = 100          # exchange position limit per instrument
LOOP_SLEEP = 0.2          # seconds between loop iterations
MSG_PER_SEC = 15          # own cap on insert/delete per 1s window (exchange allows ~25)
STATUS_EVERY = 10.0       # seconds between status log lines

# kill switch: anyone on the team can stop the bot safely with
#     touch /home/workspace/your_optiver_workspace/market_maker/STOP
# -> it cancels all orders, trades out of all positions (IOC, at most FLATTEN_MAX_TICKS
#    through the touch, FLATTEN_ROUNDS attempts) and exits. Delete the file to start again.
STOP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "STOP")
FLATTEN_MAX_TICKS = 5
FLATTEN_ROUNDS = 5

# follower -> (leader, beta measured from 5s mid changes on 28-Nov data)
PAIRS = {
    "SNDK": ("NVDA", 0.329),
    "NBIS": ("AVGO", 0.324),
    "CRWV": ("MU", 0.736),
}
LAG_WINDOW = 3.0          # s over which leader and follower moves are compared
LEADLAG_WEIGHT = 0.8      # share of the predicted catch-up put into fair value
BETA_SAMPLE = 5.0         # s between samples of the live beta estimate
BETA_HALFLIFE = 60        # samples (= 5 min)
BETA_MIN_SAMPLES = 30     # use the preset beta until this many samples
VOL_HALFLIFE = 5.0        # s, EWMA of mid variance
SKEW_TICKS_PER_LOT = 0.02  # fair value shift per lot held (50 lots -> 1 tick)
TAKE_COOLDOWN = 1.5       # s between two IOC takes on the same instrument

# live self-calibration of the taker from our OWN fills (real-time data):
# every IOC fill is marked TAKE_MARKOUT_S later against the mid (ticks per lot,
# spread paid included). Every ADAPT_EVERY new markouts the mean of the last
# ADAPT_WINDOW decides: losing -> raise take_edge, clearly winning -> lower it,
# badly losing -> pause that pair for PAUSE_SECONDS.
TAKE_MARKOUT_S = 5.0
ADAPT_WINDOW = 8
ADAPT_EVERY = 4
EDGE_MIN, EDGE_MAX = 1.5, 5.0
EDGE_UP, EDGE_DOWN = 0.5, 0.25
GOOD_MARKOUT = 1.0        # ticks/lot: lower the threshold above this
PAUSE_MARKOUT = -1.5      # ticks/lot: pause the pair below this
PAUSE_SECONDS = 180.0

# jump guard for two-sided quoting: if the mid moved more than JUMP_GUARD_TICKS in the
# last second, pull both quotes for JUMP_GUARD_SECONDS (a jump is when quotes get run over)
JUMP_GUARD_TICKS = 3.0
JUMP_GUARD_SECONDS = 2.0

# live check of two-sided market making from our own passive fills: if the mean 5s
# markout of the last MM_WINDOW passive fills is below MM_STOP_MARKOUT ticks/lot, the
# stock switches to reduce-only quoting for MM_STOP_SECONDS
MM_WINDOW = 20
MM_MIN_FILLS = 10
MM_STOP_MARKOUT = -0.3
MM_STOP_SECONDS = 300.0

# per instrument:
#   quote      "both"   = two-sided market making
#              "reduce" = only quote the side that reduces our position (exit taker trades)
#              "none"   = no passive quotes
#   size       lots per quote
#   min_half   minimum distance fair value -> quote, in ticks (0.5 = join a 1-tick touch,
#              1.0 = typically one tick behind the touch)
#   vol_mult   half-spread >= vol_mult * 1s mid volatility
#   take_edge  ticks of edge vs. the far touch to take with IOC (None = never take)
#   take_size  max lots per IOC
#   soft_limit no new risk beyond this position
#
# Chosen with replay_backtest.py on both recorded sessions (64 + 44 min):
#   two-sided quoting everywhere ............ -1400 / -750  (AVGO, AMD, NVDA worst)
#   v3 quoting + lead-lag fv + takes ........ -1100 / -296
#   takes + reduce-only quotes (this) ....... +147 / +234   (still +84 / +86 at 0.6 s latency)
# To try market making again on a stock, set its quote="both" and re-run the replay.
DEFAULT = dict(quote="none", size=5, min_half=1.0, vol_mult=0.5, take_edge=None, take_size=10, soft_limit=30)
CONFIG = {
    # live fills of mm_bot_adaptive (14:00-14:07): AMD +0.02, AVGO +0.03 per lot at 5s,
    # while SNDK -1.64 / NVDA -1.15 per lot -> market make only AMD / AVGO
    # 14:19:43 mm_bot_dynamic: AVGO jumped, NBIS followed +11% in 4 s, a short AVGO/NBIS
    # book lost 533 in 10 s. AVGO and AMD jump several % without warning -> no passive
    # quotes on them any more (leftover positions are still quoted out reduce-only).
    "AMD": dict(),
    "AVGO": dict(),
    "MU": dict(),
    "NVDA": dict(),
    "VRT": dict(),
    "SNDK": dict(quote="reduce", take_edge=2.0),   # most robust pair (+ in every test)
    "NBIS": dict(quote="reduce", take_edge=2.0),
    "CRWV": dict(quote="reduce", take_edge=2.0),
}

log = logging.getLogger("mm")


def setup_logging(logfile="leadlag_mm.log"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logfile)],
    )
    logging.getLogger("client").setLevel(logging.ERROR)


def cfg(iid):
    c = dict(DEFAULT)
    c.update(CONFIG.get(iid, {}))
    return c


# ---------------------------------------------------------------- helpers
class RateLimiter:
    """At most `per_sec` exchange requests in any `window` seconds."""

    def __init__(self, per_sec, clock, window=1.0):
        self.per_sec, self.window, self.clock = per_sec, window, clock
        self.sent = deque()

    def take(self):
        now = self.clock()
        while self.sent and now - self.sent[0] > self.window:
            self.sent.popleft()
        if len(self.sent) < self.per_sec:
            self.sent.append(now)
            return True
        return False


def round_down(price, tick):
    return round(math.floor(price / tick + 1e-9) * tick, 6)


def round_up(price, tick):
    return round(math.ceil(price / tick - 1e-9) * tick, 6)


def microprice(book):
    bb, ba = book.bids[0], book.asks[0]
    total = bb.volume + ba.volume
    if total <= 0:
        return (bb.price + ba.price) / 2
    return (bb.price * ba.volume + ba.price * bb.volume) / total


class MidHistory:
    """Mid samples of one instrument (local clock) + EWMA volatility per sqrt(second)."""

    def __init__(self, keep=15.0):
        self.keep = keep
        self.points = deque()
        self.var_rate = 0.0

    def add(self, t, mid):
        if self.points:
            t0, m0 = self.points[-1]
            dt = t - t0
            if dt <= 0:
                return
            w = -math.expm1(-dt / VOL_HALFLIFE)
            self.var_rate = (1 - w) * self.var_rate + w * (mid - m0) ** 2 / dt
        self.points.append((t, mid))
        while self.points and t - self.points[0][0] > self.keep:
            self.points.popleft()

    def at(self, t):
        """Last mid at or before t (None if history is too short)."""
        for ts, mid in reversed(self.points):
            if ts <= t:
                return mid
        return None

    def move(self, now, window):
        if not self.points:
            return None
        past = self.at(now - window)
        return None if past is None else self.points[-1][1] - past

    @property
    def sigma_1s(self):
        return math.sqrt(max(self.var_rate, 0.0))


class BetaEstimator:
    """EWMA regression of follower changes on leader changes, sampled every BETA_SAMPLE s."""

    def __init__(self, preset):
        self.preset = preset
        self.sxx = self.sxy = 0.0
        self.n = 0
        self.t0 = self.l0 = self.f0 = None
        self.alpha = 1 - 0.5 ** (1 / BETA_HALFLIFE)

    def update(self, now, lead_mid, foll_mid):
        if self.t0 is None:
            self.t0, self.l0, self.f0 = now, lead_mid, foll_mid
            return
        if now - self.t0 < BETA_SAMPLE:
            return
        dl, df = lead_mid - self.l0, foll_mid - self.f0
        a = self.alpha
        self.sxx = (1 - a) * self.sxx + a * dl * dl
        self.sxy = (1 - a) * self.sxy + a * dl * df
        self.n += 1
        self.t0, self.l0, self.f0 = now, lead_mid, foll_mid

    @property
    def beta(self):
        if self.n < BETA_MIN_SAMPLES or self.sxx <= 0:
            return self.preset
        return min(2 * self.preset, max(0.5 * self.preset, self.sxy / self.sxx))


# ---------------------------------------------------------------- the bot
class LeadLagMM:
    def __init__(self, exchange, clock=time.monotonic, record=True, rec_tag="mm", rec_dir=None):
        self.ex = exchange
        self.clock = clock
        self.instruments = exchange.get_tradable_instruments()
        # followers first: their quotes are the ones that get picked off
        order = [f for f in PAIRS if f in self.instruments]
        self.order = order + sorted(i for i in self.instruments if i not in order)
        self.hist = {i: MidHistory() for i in self.instruments}
        self.betas = {f: BetaEstimator(b) for f, (l, b) in PAIRS.items() if f in self.instruments}
        self.limiter = RateLimiter(MSG_PER_SEC, clock)
        self.last_take = {}
        self.last_status = -1e9
        self.last_signal_rec = {}
        self.state = {}
        # live taker calibration
        self.edge = {i: cfg(i)["take_edge"] for i in self.instruments}
        self.take_ids = set()                         # order ids of our IOCs
        self.pending_mk = deque()                      # (due_time, iid, side_sign, price, vol)
        self.markouts = {i: deque(maxlen=ADAPT_WINDOW) for i in self.instruments}
        self.new_mk = {i: 0 for i in self.instruments}
        self.paused_until = {}
        self.jump_until = {}
        self.mm_markouts = {i: deque(maxlen=MM_WINDOW) for i in self.instruments}
        self.mm_off_until = {}
        rec_kw ={"data_dir": rec_dir} if rec_dir else {}
        self.rec = MarketRecorder(exchange, self.instruments, bot_files=True, tag=rec_tag, **rec_kw) if record else None
        log.info("Trading %s | pairs %s", self.order, {f: l for f, (l, _) in PAIRS.items()})

    # ------------------------------------------------------------ fair value
    def fair_value(self, iid, book, now):
        micro = microprice(book)
        info = {"micro": round(micro, 4)}
        if iid in PAIRS:
            lead, _ = PAIRS[iid]
            beta = self.betas[iid].beta
            dl = self.hist[lead].move(now, LAG_WINDOW)
            df = self.hist[iid].move(now, LAG_WINDOW)
            info["beta"] = round(beta, 4)
            if dl is not None and df is not None:
                gap = df - beta * dl   # + = follower ran ahead / leader dropped -> follower should fall
                info["gap_ticks"] = round(gap / self.instruments[iid].tick_size, 2)
                return micro - LEADLAG_WEIGHT * gap, info
        return micro, info

    # ------------------------------------------------------------ orders
    def _insert(self, iid, side, price, volume, order_type, reason):
        if not self.limiter.take():
            return None
        resp = self.ex.insert_order(iid, price=price, volume=volume, side=side, order_type=order_type)
        if self.rec:
            self.rec.record_order("insert", iid, side, price, volume, order_type, response=resp, reason=reason)
        if not resp.success:
            log.warning("%s %s %s %d@%.2f rejected: %s", iid, order_type, side, volume, price, resp.error_reason)
        return resp

    def _delete(self, iid, order, reason):
        if not self.limiter.take():
            return False
        resp = self.ex.delete_order(iid, order_id=order.order_id)
        if self.rec:
            self.rec.record_order("delete", iid, order.side, order.price, order.volume, "limit",
                                  order_id=order.order_id, response=resp, reason=reason)
        return True

    # ------------------------------------------------------------ live calibration
    def _update_markouts(self, now):
        while self.pending_mk and self.pending_mk[0][0] <= now:
            _, iid, s, price, vol, kind = self.pending_mk.popleft()
            if not self.hist[iid].points:
                continue
            tick = self.instruments[iid].tick_size
            mk = s * (self.hist[iid].points[-1][1] - price) / tick
            if kind == "mm":
                self._mm_check(iid, mk, vol, now)
                continue
            self.markouts[iid].extend([mk] * min(vol, 5))   # weight by size, capped
            self.new_mk[iid] += 1
            log.info("MARKOUT %s %+.2f ticks/lot after %.0fs (vol %d)", iid, mk, TAKE_MARKOUT_S, vol)
            if self.rec:
                self.rec.record_signal(iid, {"markout_ticks": round(mk, 2), "vol": vol, "edge": self.edge[iid]})
            if self.new_mk[iid] >= ADAPT_EVERY and len(self.markouts[iid]) >= ADAPT_EVERY:
                self.new_mk[iid] = 0
                self._adapt(iid, now)

    def _mm_check(self, iid, mk, vol, now):
        q = self.mm_markouts[iid]
        q.extend([mk] * min(vol, 5))
        if self.rec:
            self.rec.record_signal(iid, {"mm_markout_ticks": round(mk, 2), "vol": vol})
        if len(q) >= MM_MIN_FILLS and now >= self.mm_off_until.get(iid, -1e9):
            mean = sum(q) / len(q)
            if mean < MM_STOP_MARKOUT:
                self.mm_off_until[iid] = now + MM_STOP_SECONDS
                q.clear()
                log.warning("MM STOP %s mean passive markout %.2f ticks/lot -> reduce-only for %.0fs",
                            iid, mean, MM_STOP_SECONDS)

    def _adapt(self, iid, now):
        mean = sum(self.markouts[iid]) / len(self.markouts[iid])
        old = self.edge[iid]
        if mean < PAUSE_MARKOUT:
            self.paused_until[iid] = now + PAUSE_SECONDS
            self.edge[iid] = min(EDGE_MAX, old + 2 * EDGE_UP)
            self.markouts[iid].clear()
            log.warning("ADAPT %s mean markout %.2f -> PAUSE %.0fs, edge %.2f -> %.2f",
                        iid, mean, PAUSE_SECONDS, old, self.edge[iid])
            return
        if mean < 0:
            self.edge[iid] = min(EDGE_MAX, old + EDGE_UP)
        elif mean > GOOD_MARKOUT:
            self.edge[iid] = max(EDGE_MIN, old - EDGE_DOWN)
        if self.edge[iid] != old:
            log.info("ADAPT %s mean markout %.2f -> edge %.2f -> %.2f", iid, mean, old, self.edge[iid])

    @staticmethod
    def _room(side, pos, orders):
        """Lots we may still add on `side` so that even if ALL resting orders on that side
        fill we stay within HARD_LIMIT."""
        resting = sum(o.volume for o in orders.values() if o.side == side)
        return HARD_LIMIT - resting - (pos if side == "bid" else -pos)

    # ------------------------------------------------------------ one loop
    def step(self):
        now = self.clock()
        if self.rec:
            for fd in self.rec.record_market():
                log.info("FEED %s", fd.post)

        positions = self.ex.get_positions()

        # 1) update histories with every valid book
        books = {}
        for iid in self.order:
            book = self.ex.get_last_price_book(iid)
            if not book or not book.bids or not book.asks or book.asks[0].price <= book.bids[0].price:
                continue
            books[iid] = book
            self.hist[iid].add(now, (book.bids[0].price + book.asks[0].price) / 2)
        for f, est in self.betas.items():
            lead = PAIRS[f][0]
            if f in books and lead in books:
                est.update(now, self.hist[lead].points[-1][1], self.hist[f].points[-1][1])

        # 2) fair values, takes, desired quotes
        desired = {}
        for iid in self.order:
            if iid not in books:
                continue
            book, c = books[iid], cfg(iid)
            tick = self.instruments[iid].tick_size
            pos = positions.get(iid, 0)
            fv, info = self.fair_value(iid, book, now)
            best_bid, best_ask = book.bids[0].price, book.asks[0].price

            # ---- taker: fair value through the far touch (threshold calibrated live)
            edge = self.edge.get(iid)
            if iid in PAIRS:
                info["edge"] = edge
            if (edge is not None and now - self.last_take.get(iid, -1e9) > TAKE_COOLDOWN
                    and now >= self.paused_until.get(iid, -1e9)):
                orders = self.ex.get_outstanding_orders(iid)
                if fv - best_ask >= edge * tick:
                    vol = min(c["take_size"], book.asks[0].volume, c["soft_limit"] - pos,
                              self._room("bid", pos, orders))
                    if vol > 0:
                        self.last_take[iid] = now
                        log.info("TAKE %s buy %d @ %.2f | fv %.3f edge %.1f ticks %s", iid, vol, best_ask,
                                 fv, (fv - best_ask) / tick, info)
                        r = self._insert(iid, "bid", best_ask, vol, "ioc", f"take edge={(fv - best_ask) / tick:.1f}")
                        if r is not None and r.success:
                            self.take_ids.add(r.order_id)
                elif best_bid - fv >= edge * tick:
                    vol = min(c["take_size"], book.bids[0].volume, c["soft_limit"] + pos,
                              self._room("ask", pos, orders))
                    if vol > 0:
                        self.last_take[iid] = now
                        log.info("TAKE %s sell %d @ %.2f | fv %.3f edge %.1f ticks %s", iid, vol, best_bid,
                                 fv, (best_bid - fv) / tick, info)
                        r = self._insert(iid, "ask", best_bid, vol, "ioc", f"take edge={(best_bid - fv) / tick:.1f}")
                        if r is not None and r.success:
                            self.take_ids.add(r.order_id)

            # ---- passive quotes
            if c["quote"] == "both" and now < self.mm_off_until.get(iid, -1e9):
                c["quote"] = "reduce"   # market making switched off by the live markout check
                info["mm_off"] = True
            if c["quote"] == "none" and pos != 0:
                c["quote"] = "reduce"   # never leave inventory without an exit order
            if c["quote"] in ("both", "reduce"):
                qfv = fv - SKEW_TICKS_PER_LOT * tick * pos
                half = max(c["min_half"] * tick, c["vol_mult"] * self.hist[iid].sigma_1s)
                bid_px = min(round_down(qfv - half, tick), round(best_ask - tick, 6))
                ask_px = max(round_up(qfv + half, tick), round(best_bid + tick, 6))
                bid_vol = max(0, min(c["size"], c["soft_limit"] - pos))
                ask_vol = max(0, min(c["size"], c["soft_limit"] + pos))
                if c["quote"] == "reduce":
                    bid_vol = min(c["size"], -pos) if pos < 0 else 0
                    ask_vol = min(c["size"], pos) if pos > 0 else 0
                else:
                    mv = self.hist[iid].move(now, 1.0)
                    if mv is not None and abs(mv) > JUMP_GUARD_TICKS * tick:
                        if now >= self.jump_until.get(iid, -1e9):
                            log.info("JUMP GUARD %s moved %+.1f ticks in 1s, quotes pulled", iid, mv / tick)
                        self.jump_until[iid] = now + JUMP_GUARD_SECONDS
                    if now < self.jump_until.get(iid, -1e9):
                        bid_vol = ask_vol = 0
                        info["jump_guard"] = True
                desired[iid] = {"bid": (bid_px, bid_vol), "ask": (ask_px, ask_vol)}
                info.update(fv=round(fv, 4), half=round(half, 4), bid=bid_px, ask=ask_px)
            info["pos"] = pos
            self.state[iid] = info
            if self.rec and (iid in PAIRS or now - self.last_signal_rec.get(iid, -1e9) >= 1.0):
                self.last_signal_rec[iid] = now
                self.rec.record_signal(iid, info)

        # 3) cancel every resting order that is no longer wanted (cancels first: a stale
        #    quote is what gets picked off; inserts only if budget is left)
        for iid in self.order:
            if iid not in desired:
                continue
            for o in list(self.ex.get_outstanding_orders(iid).values()):
                want_px, want_vol = desired[iid][o.side]
                same_side = [x for x in self.ex.get_outstanding_orders(iid).values() if x.side == o.side]
                keep = want_vol > 0 and len(same_side) == 1 and abs(o.price - want_px) < 1e-9
                if not keep:
                    self._delete(iid, o, f"requote {o.side} {o.price}->{want_px}")

        # 4) insert missing quotes (positions refreshed: an IOC above may have filled)
        positions = self.ex.get_positions()
        for iid in self.order:
            if iid not in desired:
                continue
            pos = positions.get(iid, 0)
            orders = self.ex.get_outstanding_orders(iid)
            for side in ("bid", "ask"):
                want_px, want_vol = desired[iid][side]
                if want_vol <= 0 or any(o.side == side for o in orders.values()):
                    continue
                vol = min(want_vol, self._room(side, pos, orders))
                if vol > 0:
                    self._insert(iid, side, want_px, vol, "limit", "quote")

        # 5) fills, status, recording
        for iid in self.order:
            trades = self.rec.record_fills(iid) if self.rec else self.ex.poll_new_trades(iid)
            for t in trades:
                log.info("FILL %s %s %d @ %.2f", iid, t.side, t.volume, t.price)
                if t.order_id in self.take_ids:
                    self.pending_mk.append((now + TAKE_MARKOUT_S, iid, 1 if t.side == "bid" else -1,
                                            t.price, t.volume, "take"))
                elif cfg(iid)["quote"] == "both":
                    self.pending_mk.append((now + TAKE_MARKOUT_S, iid, 1 if t.side == "bid" else -1,
                                            t.price, t.volume, "mm"))
        self._update_markouts(now)
        if self.rec:
            self.rec.record_status()
            self.rec.flush()
        if now - self.last_status > STATUS_EVERY:
            self.last_status = now
            pos_str = " ".join(f"{k}:{v}" for k, v in sorted(positions.items()) if v) or "flat"
            def mk(f):
                m = self.markouts[f]
                return f"{sum(m) / len(m):+.1f}" if m else "-"
            pairs = " ".join(f"{f}(b={self.betas[f].beta:.2f},gap={self.state.get(f, {}).get('gap_ticks', '-')},"
                             f"edge={self.edge[f]},mk={mk(f)}"
                             f"{',PAUSED' if now < self.paused_until.get(f, -1e9) else ''})"
                             for f in self.betas)
            try:
                pnl = self.ex.get_pnl()
            except Exception:
                pnl = float("nan")
            log.info("PnL %.1f | %s | %s", pnl, pos_str, pairs)

    def _wait_budget(self):
        while not self.limiter.take():
            time.sleep(0.05)

    def flatten_and_cancel(self):
        """Kill switch: cancel every order, then IOC out of all positions."""
        for iid in self.instruments:
            if self.ex.get_outstanding_orders(iid):
                self._wait_budget()
                self.ex.delete_orders(iid)
        for r in range(FLATTEN_ROUNDS):
            open_pos = {k: v for k, v in self.ex.get_positions().items() if v}
            log.warning("STOP flatten round %d: %s", r, open_pos or "flat")
            if not open_pos:
                return True
            for iid, pos in open_pos.items():
                book = self.ex.get_last_price_book(iid)
                tick = self.instruments[iid].tick_size
                if pos > 0 and book and book.bids:
                    side, px = "ask", round(book.bids[0].price - FLATTEN_MAX_TICKS * tick, 6)
                elif pos < 0 and book and book.asks:
                    side, px = "bid", round(book.asks[0].price + FLATTEN_MAX_TICKS * tick, 6)
                else:
                    continue
                self._wait_budget()
                resp = self.ex.insert_order(iid, price=px, volume=abs(pos), side=side, order_type="ioc")
                log.warning("STOP %s %s %d limit %.2f -> %s", iid, side, abs(pos), px,
                            "ok" if resp.success else resp.error_reason)
            time.sleep(1.0)
        left = {k: v for k, v in self.ex.get_positions().items() if v}
        log.warning("STOP done, positions left: %s", left or "flat")
        return not left

    def close(self):
        if self.rec:
            self.rec.record_status(force=True)
            self.rec.close()


def main():
    from optibook.synchronous_client import Exchange

    setup_logging()
    if os.path.exists(STOP_FILE):
        log.error("STOP file present (%s): delete it to start the bot. Not connecting.", STOP_FILE)
        sys.exit(2)
    exchange = Exchange(max_nr_trade_history=1000)
    exchange.connect()
    time.sleep(1.0)
    bot = LeadLagMM(exchange)
    log.info("Recording to research/data/*_%s.csv | kill switch: touch %s", bot.rec.stamp, STOP_FILE)
    try:
        while True:
            if not exchange.is_connected():
                log.error("Disconnected (teammate logged in?). Exiting.")
                sys.exit(1)
            if os.path.exists(STOP_FILE):
                log.warning("STOP file found -> cancel all, flatten, exit")
                bot.flatten_and_cancel()
                sys.exit(2)
            bot.step()
            time.sleep(LOOP_SLEEP)
    except KeyboardInterrupt:
        log.info("Stopped by user (exchange cancels our orders on disconnect; positions remain).")
    finally:
        bot.close()


if __name__ == "__main__":
    main()
