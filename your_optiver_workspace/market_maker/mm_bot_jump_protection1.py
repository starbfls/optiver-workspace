"""
Market-making bot v4: jump-protected adaptive spread and trend-aware execution for the hackaTUM 2026 Optibook stock challenge.

Idea
----
For every stock: fair value = microprice of the top of book, shifted against
our inventory (skew). We place one passive bid and one passive ask around it.
Half-spread adapts to EWMA price volatility and top-of-book imbalance.
Adds bounded trend signals, conservative order synchronization, rotation and markout logs.
Adds a per-stock jump cooldown; cancels risk-increasing orders first.
Parameters are illustrative and require calibration in the simulator.

Run:   /opt/venv/bin/python mm_bot_jump_protection.py
Stop:  Ctrl+C  (the exchange cancels all our orders on disconnect)
"""

import logging
import math
import sys
import time
from collections import deque


# ---------------------------------------------------------------- parameters
QUOTE_SIZE = 3            # lots per quote
SOFT_LIMIT = 20           # stop adding to a position beyond this (hard exchange limit is 100)
HARD_LIMIT = 100          # exchange position limit per instrument
HALF_SPREAD = 0.05        # original fixed half-spread for baseline comparison
DYNAMIC_SPREAD = True     # set False to use original fixed spread
BASE_HALF_TICKS = 0.5
MAX_HALF_TICKS = 3.0     # cap before tick rounding and passive quote constraints
VOL_WEIGHT = 0.50
IMBALANCE_WEIGHT = 0.25
VOL_DECAY_SECONDS = 5.0
VOL_HORIZON_SECONDS = 1.0
SKEW_PER_LOT = 0.005      # fair value shift per lot of inventory
LOOP_SLEEP = 0.25         # seconds between loop iterations
MSG_PER_SEC = 12          # our own cap, well below the exchange's 25/s (strict 1s window)
TREND_ENABLED = True
FAST_SECONDS = 2.0
SLOW_SECONDS = 8.0
TREND_THRESHOLD_TICKS = 0.75
IMBALANCE_CONFIRM = 0.25
TREND_SHIFT_TICKS = 0.5
RISK_QUOTE_SIZE = 2
JUMP_THRESHOLD_TICKS = 5.0
COOLDOWN_SECONDS = 3.0
MARKOUT_HORIZONS = (1.0, 5.0)
STATUS_EVERY = 10.0       # seconds between status log lines

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("mm_bot_jump_protection.log")],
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


# ---------------------------------------------------------------- dynamic spread
class DynamicSpread:
    """One instance per instrument; update once per valid book observation.

    Variance rate has units price^2 / second. Sigma has units price over
    VOL_HORIZON_SECONDS. Top-of-book imbalance is only a risk proxy, not
    a measured adverse-selection cost. Repeated snapshots may be stale.
    """

    def __init__(self):
        self.last_mid = None
        self.last_time = None
        self.variance_rate = 0.0
        self.sigma = 0.0
        self.imbalance = 0.0
        self.adverse_proxy = 0.0
        self.market_spread = 0.0
        self.half_spread = 0.0
        self.fast = self.slow = None
        self.trend_ticks = 0.0
        self.signal = 0
        self.jump_ticks = 0.0
        self.cooldown_until = 0.0

    def protected(self, now):
        return now < self.cooldown_until

    def update(self, book, tick, now=None):
        now = time.monotonic() if now is None else now
        if tick <= 0:
            raise ValueError("Tick size must be positive")
        bb, ba = book.bids[0], book.asks[0]
        mid = (bb.price + ba.price) / 2.0
        self.market_spread = ba.price - bb.price
        if self.market_spread <= 0:
            raise ValueError("Expected an uncrossed two-sided book")

        if self.last_time is None:
            self.last_mid, self.last_time = mid, now
            self.fast = self.slow = mid
        elif now > self.last_time:
            dt = now - self.last_time
            change = mid - self.last_mid
            self.jump_ticks = abs(change) / tick
            if self.jump_ticks + 1e-8 >= JUMP_THRESHOLD_TICKS:
                self.cooldown_until = max(self.cooldown_until, now + COOLDOWN_SECONDS)
            self.fast += -math.expm1(-dt / FAST_SECONDS) * (mid - self.fast)
            self.slow += -math.expm1(-dt / SLOW_SECONDS) * (mid - self.slow)
            # expm1 avoids numerical cancellation for very small dt.
            weight = -math.expm1(-dt / VOL_DECAY_SECONDS)
            self.variance_rate = ((1.0 - weight) * self.variance_rate
                                  + weight * change * change / dt)
            self.last_mid, self.last_time = mid, now

        self.sigma = math.sqrt(max(0.0, self.variance_rate) * VOL_HORIZON_SECONDS)
        total = bb.volume + ba.volume
        self.imbalance = (bb.volume - ba.volume) / total if total > 0 else 0.0
        self.trend_ticks = (self.fast - self.slow) / tick
        self.signal = 0
        if TREND_ENABLED:
            if self.trend_ticks > TREND_THRESHOLD_TICKS and self.imbalance > IMBALANCE_CONFIRM:
                self.signal = 1
            elif self.trend_ticks < -TREND_THRESHOLD_TICKS and self.imbalance < -IMBALANCE_CONFIRM:
                self.signal = -1
        self.adverse_proxy = 0.5 * self.market_spread * abs(self.imbalance)
        raw = (BASE_HALF_TICKS * tick + VOL_WEIGHT * self.sigma
               + IMBALANCE_WEIGHT * self.adverse_proxy)
        self.half_spread = min(MAX_HALF_TICKS * tick, max(0.5 * tick, raw))
        return self.half_spread


# ---------------------------------------------------------------- core logic
def desired_quotes(book, position, tick, half_spread=HALF_SPREAD, signal=0, protected=False):
    """Return ((bid_price, bid_vol), (ask_price, ask_vol)); vol 0 = no quote."""
    best_bid, best_ask = book.bids[0].price, book.asks[0].price
    fv = microprice(book) - SKEW_PER_LOT * position + signal * TREND_SHIFT_TICKS * tick

    bid_px = round_down(fv - half_spread, tick)
    ask_px = round_up(fv + half_spread, tick)

    # never cross the spread with a passive quote
    bid_px = min(bid_px, round(best_ask - tick, 6))
    ask_px = max(ask_px, round(best_bid + tick, 6))

    # position limits: worst case (all our orders on a side fill) must stay within limits
    bid_vol = max(0, min(QUOTE_SIZE, SOFT_LIMIT - position))
    ask_vol = max(0, min(QUOTE_SIZE, SOFT_LIMIT + position))
    # Reduce exposure-increasing fills, but do not penalize inventory-reducing quotes.
    if signal < 0 and position >= 0:
        bid_vol = min(bid_vol, RISK_QUOTE_SIZE)
    if signal > 0 and position <= 0:
        ask_vol = min(ask_vol, RISK_QUOTE_SIZE)
    if protected:
        # Do not cross flat, even if the full order fills.
        bid_vol = min(bid_vol, max(0, -position))
        ask_vol = min(ask_vol, max(0, position))
    if bid_px <= 0:
        bid_vol = 0
    return (bid_px, bid_vol), (ask_px, ask_vol), fv


def allowed_volume(position, side, want_vol, protected):
    directional_pos = position if side == "bid" else -position
    volume = max(0, min(want_vol, SOFT_LIMIT - directional_pos,
                        HARD_LIMIT - directional_pos))
    if protected:
        volume = min(volume, max(0, -directional_pos))
    return volume


def urgent_cancellations(exchange, limiter, iid, targets, protected):
    """Cancel disallowed/oversized orders before any new insert, across all stocks.

    Return False if an unsafe order remains or a cancel could not be confirmed.
    """
    sides = list(zip(("bid", "ask"), targets))
    if exchange.get_positions().get(iid, 0) < 0:
        sides.reverse()  # cancel risk-increasing asks first for short inventory
    for side, (_, want_vol) in sides:
        pos = exchange.get_positions().get(iid, 0)
        cap = allowed_volume(pos, side, want_vol, protected)
        mine = [o for o in exchange.get_outstanding_orders(iid).values() if o.side == side]
        if sum(o.volume for o in mine) <= cap:
            continue
        for o in mine:
            if not limiter.take():
                return False
            resp = exchange.delete_order(iid, order_id=o.order_id)
            if getattr(resp, "success", True) is False:
                log.warning("%s urgent cancel rejected: %s", iid, getattr(resp, "error_reason", "unknown"))
                return False
        # Cache may not yet reflect the delete; defer inserts to another loop.
        if any(o.side == side for o in exchange.get_outstanding_orders(iid).values()):
            return False
    return True


def sync_side(exchange, limiter, iid, side, want_px, want_vol, protected=False):
    """Use fresh cached orders and positions; fail closed on uncertain cancellation."""
    position = exchange.get_positions().get(iid, 0)
    want_vol = allowed_volume(position, side, want_vol, protected)
    orders = exchange.get_outstanding_orders(iid)
    mine = [o for o in orders.values() if o.side == side]
    # Keep partial fills at the same price (queue priority), but shrink unsafe size.
    if (want_vol > 0 and len(mine) == 1 and
            abs(mine[0].price - want_px) < 1e-9 and
            0 < mine[0].volume <= want_vol):
        return
    for o in mine:
        if not limiter.take():
            return
        resp = exchange.delete_order(iid, order_id=o.order_id)
        if getattr(resp, "success", True) is False:
            log.warning("%s cancel rejected: %s", iid, getattr(resp, "error_reason", "unknown"))
            return
    if want_vol <= 0:
        return
    orders = exchange.get_outstanding_orders(iid)
    # If old same-side orders have not disappeared from cache, wait for the next round.
    if any(o.side == side for o in orders.values()):
        return
    if any((o.side == "ask" and side == "bid" and want_px >= o.price) or
           (o.side == "bid" and side == "ask" and want_px <= o.price)
           for o in orders.values()):
        return
    book = exchange.get_last_price_book(iid)
    if not book or not book.bids or not book.asks or book.bids[0].price >= book.asks[0].price:
        return
    if (side == "bid" and want_px >= book.asks[0].price) or (side == "ask" and want_px <= book.bids[0].price):
        return
    position = exchange.get_positions().get(iid, 0)
    want_vol = allowed_volume(position, side, want_vol, protected)
    if want_vol <= 0 or not limiter.take():
        return
    resp = exchange.insert_order(iid, price=want_px, volume=want_vol, side=side, order_type="limit")
    if not resp.success:
        log.warning("%s %s %d@%.4f rejected: %s", iid, side, want_vol, want_px, resp.error_reason)


class MarkoutTracker:
    """Approximate markouts using local receipt time and next available book snapshot."""
    def __init__(self):
        self.pending = deque()
        self.totals = {h: [0.0, 0] for h in MARKOUT_HORIZONS}

    def add(self, trade, now):
        if trade.side in ("bid", "ask"):
            self.pending.append((now, trade.side, trade.price, trade.volume, 0))

    def update(self, iid, mid, now):
        for _ in range(len(self.pending)):
            t, side, price, volume, index = self.pending.popleft()
            while index < len(MARKOUT_HORIZONS) and now - t >= MARKOUT_HORIZONS[index]:
                h = MARKOUT_HORIZONS[index]
                value = (mid - price) * (1 if side == "bid" else -1)
                if now - t <= h + 1.0:
                    total = self.totals[h]
                    total[0] += value * volume
                    total[1] += volume
                    log.info("MARKOUT %s %s h=%.1fs observed=%.2fs value_per_lot=%+.4f volume=%d", iid, side, h, now-t, value, volume)
                index += 1
            if index < len(MARKOUT_HORIZONS):
                self.pending.append((t, side, price, volume, index))


def main():
    from optibook.synchronous_client import Exchange

    exchange = Exchange()
    exchange.connect()
    time.sleep(1.0)

    instruments = exchange.get_tradable_instruments()
    log.info("Trading %s", sorted(instruments))
    # No startup delete_orders: the exchange already cancelled our orders when the
    # previous connection dropped, and those 8 calls ate the request budget.
    limiter = RateLimiter(MSG_PER_SEC)
    last_status = 0.0
    spread_models = {iid: DynamicSpread() for iid in instruments}
    log.info("Dynamic spread enabled: %s", DYNAMIC_SPREAD)

    ids = list(instruments)
    if not ids:
        log.warning("No tradable instruments")
        return
    trackers = {iid: MarkoutTracker() for iid in ids}
    cursor = 0
    while True:
        if not exchange.is_connected():
            log.error("Disconnected. Exiting.")
            return
        positions = exchange.get_positions()
        targets = {}
        protections = {}
        # Observe every instrument before spending the order request budget.
        for iid, inst in instruments.items():
            now = time.monotonic()
            for trade in exchange.poll_new_trades(iid):
                log.info("FILL %s %s %d @ %.4f", iid, trade.side, trade.volume, trade.price)
                trackers[iid].add(trade, now)
            book = exchange.get_last_price_book(iid)
            if not book or not book.bids or not book.asks or book.asks[0].price <= book.bids[0].price:
                targets[iid] = ((0, 0), (0, 0))
                protections[iid] = True
                continue
            pos = positions.get(iid, 0)
            model = spread_models[iid]
            previous_time = model.last_time
            dynamic_half = model.update(book, inst.tick_size, now)
            protections[iid] = model.protected(now)
            if model.last_time != previous_time and model.jump_ticks + 1e-8 >= JUMP_THRESHOLD_TICKS:
                log.warning("JUMP %s ticks=%.2f position=%d cooldown=%.1fs", iid,
                            model.jump_ticks, pos, COOLDOWN_SECONDS)
            trackers[iid].update(iid, (book.bids[0].price + book.asks[0].price)/2, now)
            b, a, _ = desired_quotes(book, pos, inst.tick_size,
                dynamic_half if DYNAMIC_SPREAD else HALF_SPREAD, model.signal, protections[iid])
            targets[iid] = b, a
        # Rotate the first instrument each loop to avoid fixed-order starvation.
        ordered = ids[cursor:] + ids[:cursor]
        cursor = (cursor + 1) % len(ids)
        # First cancel unsafe orders, with protected instruments first.
        # No new orders anywhere while a required cancellation is unresolved.
        priority = sorted(ordered, key=lambda iid: not protections[iid])
        safe_to_insert = True
        for iid in priority:
            if not urgent_cancellations(exchange, limiter, iid, targets[iid], protections[iid]):
                safe_to_insert = False
        if safe_to_insert:
            for iid in ordered:
                pos = exchange.get_positions().get(iid, 0)
                sides = [("bid", targets[iid][0]), ("ask", targets[iid][1])]
                if pos > 0 or (pos == 0 and cursor % 2):
                    sides.reverse()
                for side, (price, volume) in sides:
                    sync_side(exchange, limiter, iid, side, price, volume, protections[iid])

        now = time.monotonic()
        if now - last_status > STATUS_EVERY:
            last_status = now
            positions = exchange.get_positions()
            pos_str = " ".join(f"{k}:{v}" for k, v in sorted(positions.items()) if v)
            log.info("PnL %.1f | net delta %d | %s", exchange.get_pnl(), sum(positions.values()), pos_str or "flat")
            for iid, model in spread_models.items():
                if model.last_time is None:
                    continue
                log.info("PROTECTION %s active=%s remaining=%.2fs position=%d",
                         iid, model.protected(now), max(0.0, model.cooldown_until - now),
                         positions.get(iid, 0))
                stats = trackers[iid].totals
                marks = " ".join(f"{h:g}s={total/n:+.4f}(n={n})" if n else f"{h:g}s=n/a" for h, (total,n) in stats.items())
                log.info("SIGNAL %s trend_ticks=%+.3f signal=%+d markout_per_lot %s", iid, model.trend_ticks, model.signal, marks)
                log.info("SPREAD %s market=%.4f sigma=%.4f imbalance=%+.3f "
                         "adverse_proxy=%.4f target_half=%.4f age=%.2fs",
                         iid, model.market_spread, model.sigma, model.imbalance,
                         model.adverse_proxy,
                         model.half_spread if DYNAMIC_SPREAD else HALF_SPREAD,
                         max(0.0, now - model.last_time))

        time.sleep(LOOP_SLEEP)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Stopped by user (exchange cancels our orders on disconnect).")
