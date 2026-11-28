"""
Market-making bot v1 for the hackaTUM 2026 Optibook stock challenge.

Idea
----
For every stock: fair value = microprice of the top of book, shifted against
our inventory (skew). We place one passive bid and one passive ask around it.
Quotes are only touched when the desired price/volume actually changes, to
stay inside the 25 updates/second team budget.

Run:   /opt/venv/bin/python mm_bot.py
Stop:  Ctrl+C  (the exchange cancels all our orders on disconnect)
"""

import logging
import math
import sys
import time
from collections import deque

from optibook.synchronous_client import Exchange

# ---------------------------------------------------------------- parameters
QUOTE_SIZE = 5            # lots per quote
SOFT_LIMIT = 30           # stop adding to a position beyond this (hard exchange limit is 100)
HARD_LIMIT = 100          # exchange position limit per instrument
HALF_SPREAD = 0.05        # distance from fair value to our quote (before tick rounding)
SKEW_PER_LOT = 0.002      # fair value shift per lot of inventory (50 lots -> 0.1 = one tick)
LOOP_SLEEP = 0.25         # seconds between loop iterations
MSG_PER_SEC = 12          # our own cap, well below the exchange's 25/s (strict 1s window)
STATUS_EVERY = 10.0       # seconds between status log lines

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("mm_bot.log")],
)
log = logging.getLogger("mm")
logging.getLogger("client").setLevel(logging.ERROR)


# ---------------------------------------------------------------- helpers
class RateLimiter:
    """Strict sliding window: at most `per_sec` exchange requests in any 1.0s window.

    Only insert/amend/delete(s) reach the exchange; getters read a local cache.
    """

    def __init__(self, per_sec, window=1.0):
        self.per_sec = per_sec
        self.window = window
        self.sent = deque()

    def take(self, n=1):
        now = time.monotonic()
        while self.sent and now - self.sent[0] > self.window:
            self.sent.popleft()
        if len(self.sent) + n <= self.per_sec:
            self.sent.extend([now] * n)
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
    # more volume on the bid -> price more likely to tick up -> fair value closer to ask
    return (bb.price * ba.volume + ba.price * bb.volume) / total


# ---------------------------------------------------------------- core logic
def desired_quotes(book, position, tick):
    """Return ((bid_price, bid_vol), (ask_price, ask_vol)); vol 0 = no quote."""
    best_bid, best_ask = book.bids[0].price, book.asks[0].price
    fv = microprice(book) - SKEW_PER_LOT * position

    bid_px = round_down(fv - HALF_SPREAD, tick)
    ask_px = round_up(fv + HALF_SPREAD, tick)

    # never cross the spread with a passive quote
    bid_px = min(bid_px, round(best_ask - tick, 6))
    ask_px = max(ask_px, round(best_bid + tick, 6))

    # position limits: worst case (all our orders on a side fill) must stay within limits
    bid_vol = max(0, min(QUOTE_SIZE, SOFT_LIMIT - position))
    ask_vol = max(0, min(QUOTE_SIZE, SOFT_LIMIT + position))
    return (bid_px, bid_vol), (ask_px, ask_vol), fv


def sync_side(exchange, limiter, iid, side, orders, want_px, want_vol, position):
    """Make our resting orders on one side match (want_px, want_vol)."""
    mine = [o for o in orders.values() if o.side == side]

    # keep a single resting order if it is already at the right price
    if want_vol > 0 and len(mine) == 1 and abs(mine[0].price - want_px) < 1e-9:
        return

    for o in mine:
        if not limiter.take():
            return
        exchange.delete_order(iid, order_id=o.order_id)

    if want_vol <= 0:
        return

    # hard pre-emptive check (exchange disconnects you if this is breached)
    worst = position + want_vol if side == "bid" else -position + want_vol
    if worst > HARD_LIMIT:
        log.warning("%s %s skipped: worst-case position %d > %d", iid, side, worst, HARD_LIMIT)
        return

    if not limiter.take():
        return
    resp = exchange.insert_order(iid, price=want_px, volume=want_vol, side=side, order_type="limit")
    if not resp.success:
        log.warning("%s %s %d@%.1f rejected: %s", iid, side, want_vol, want_px, resp.error_reason)


def main():
    exchange = Exchange()
    exchange.connect()
    time.sleep(1.0)

    instruments = exchange.get_tradable_instruments()
    log.info("Trading %s", sorted(instruments))
    # No startup delete_orders: the exchange already cancelled our orders when the
    # previous connection dropped, and those 8 calls ate the request budget.
    limiter = RateLimiter(MSG_PER_SEC)
    last_status = 0.0

    while True:
        if not exchange.is_connected():
            log.error("Disconnected (teammate logged in?). Exiting.")
            sys.exit(1)

        positions = exchange.get_positions()

        for iid, inst in instruments.items():
            book = exchange.get_last_price_book(iid)
            if not book or not book.bids or not book.asks:
                continue  # empty side: do nothing this round

            pos = positions.get(iid, 0)
            (bpx, bvol), (apx, avol), fv = desired_quotes(book, pos, inst.tick_size)
            orders = exchange.get_outstanding_orders(iid)

            sync_side(exchange, limiter, iid, "bid", orders, bpx, bvol, pos)
            sync_side(exchange, limiter, iid, "ask", orders, apx, avol, pos)

            for t in exchange.poll_new_trades(iid):
                log.info("FILL %s %s %d @ %.1f", iid, t.side, t.volume, t.price)

        now = time.monotonic()
        if now - last_status > STATUS_EVERY:
            last_status = now
            pos_str = " ".join(f"{k}:{v}" for k, v in sorted(positions.items()) if v)
            log.info("PnL %.1f | net delta %d | %s", exchange.get_pnl(), sum(positions.values()), pos_str or "flat")

        time.sleep(LOOP_SLEEP)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Stopped by user (exchange cancels our orders on disconnect).")
