"""
Market-making bot v4: mm_bot_adaptive.py + jump protection and instrument-level risk control.

mm_bot_adaptive.py is left untouched as the fallback. This file is self-contained
(it does not import the adaptive bot, whose import-time logging would write to its log).

What changed vs. mm_bot_adaptive.py
-----------------------------------
Incident 14:04:38 (log mm_bot_adaptive.log): NVDA 122.65 -> 130.45 (+78 ticks) and
SNDK 52.45 -> 55.45 whipsawing 52.65 <-> 55.85 within 3 s. A stale NVDA ask at 123.0
was swept (-7.65/lot), then the bot re-quoted SNDK into the whipsaw four more times.
NVDA ~ -38 and SNDK ~ -36 explain the whole session loss; the other six names made ~ +20.

  1. Jump detection in ticks, every loop, before any order is sent:
       * single-observation mid change >= JUMP_STEP_TICKS          (4 ticks; 0.12% of snapshots)
       * mid move vs. any mid in the last JUMP_WINDOW_SECONDS >= JUMP_WINDOW_TICKS
       * spread >= WIDE_SPREAD_TICKS, one-sided or crossed book (book swept / dislocated)
  2. COOLDOWN_SECONDS (3 s) after the last jump observation. Linked names (NVDA/SNDK,
     AVGO/NBIS, MU/CRWV - they jump together or with a 2-3 s lag in the recorded data)
     enter cooldown too.
  3. During cooldown, risk-increasing orders are cancelled FIRST, using a reserved part of
     the request budget that normal quoting cannot consume.
  4. During cooldown, inventory-reducing quotes are still allowed (repriced off the new
     book, extra COOLDOWN_EXTRA_TICKS of edge, volume capped so a position never flips).
  5. QUOTE_SIZE 5 -> 3, SOFT_LIMIT 60 -> 20, SKEW_PER_LOT 0.002 -> 0.005, RISK_QUOTE_SIZE 2 -> 1.
  6. Extreme depth imbalance (top-3 levels) or a thin side: the side that would be run over
     is pulled unless it reduces inventory.
  7. Instrument risk monitor: per-name mark-to-mid PnL since start; a loss of
     INSTR_LOSS_LIMIT within INSTR_LOSS_WINDOW puts the name in reduce-only mode.
     A portfolio net-delta guard blocks orders that add to |net delta| beyond NET_DELTA_LIMIT.
  8. Every order is checked against exchange constraints before sending: tick grid,
     price in [0, 1e6], volume in [1, 1e5], instrument.price_limit, instrument.price_change_limit
     (vs. last public trade, mid as fallback), hard/soft position limits incl. resting orders.

Run:   /opt/venv/bin/python mm_bot_jump_protection.py
       !! Connecting KICKS any running bot of our team (one connection per team). !!
Stop:  Ctrl+C  (the exchange cancels all our orders on disconnect; positions remain)
Log:   mm_bot_jump_protection.log next to this file.
Tests: /opt/venv/bin/python test_jump_protection.py      (offline, never connects)
"""

import logging
import math
import os
import sys
import time
from collections import deque


# ---------------------------------------------------------------- parameters
QUOTE_SIZE = 3            # lots per quote (was 5)
SOFT_LIMIT = 20           # max |position| incl. resting orders (was 60)
HARD_LIMIT = 100          # exchange position limit per instrument
SKEW_PER_LOT = 0.005      # fair value shift per lot (was 0.002): 20 lots -> 0.10 = one tick
RISK_QUOTE_SIZE = 1       # size on a side that fights the trend signal (was 2)
HALF_SPREAD = 0.05        # fixed half-spread when DYNAMIC_SPREAD is False
DYNAMIC_SPREAD = True
BASE_HALF_TICKS = 0.5
MAX_HALF_TICKS = 3.0
VOL_WEIGHT = 0.35
IMBALANCE_WEIGHT = 0.25
VOL_DECAY_SECONDS = 5.0
VOL_HORIZON_SECONDS = 1.0
TREND_ENABLED = True
FAST_SECONDS = 2.0
SLOW_SECONDS = 8.0
TREND_THRESHOLD_TICKS = 0.75
IMBALANCE_CONFIRM = 0.25
TREND_SHIFT_TICKS = 0.5

LOOP_SLEEP = 0.25
MSG_PER_SEC = 14          # total own cap on insert/amend/delete per 1 s (exchange ~25/s)
PRIORITY_RESERVE = 4      # of which normal quoting may NOT use these; kept for risk cancels
REQUOTE_TOLERANCE_TICKS = 1.0  # keep a resting quote up to this much LESS aggressive than target
                               # (the adaptive bot had 54% of its requests blocked by its own
                               # limiter in replay, leaving quotes stale; this frees budget)

# --- jump protection (thresholds calibrated on research/data/books_*.csv, 0.25 s snapshots:
#     99% of snapshot mid changes are <= 1 tick, 0.12% are >= 4 ticks, spread >= 5 ticks 0.06%)
JUMP_STEP_TICKS = 4.0
JUMP_WINDOW_SECONDS = 1.0
JUMP_WINDOW_TICKS = 6.0
WIDE_SPREAD_TICKS = 5.0
COOLDOWN_SECONDS = 3.0
LINKED_GROUPS = (("NVDA", "SNDK"), ("AVGO", "NBIS"), ("MU", "CRWV"))
LINKED_COOLDOWN = True
COOLDOWN_EXTRA_TICKS = 1.0   # extra edge on inventory-reducing quotes during cooldown

# --- extreme imbalance protection (top DEPTH_LEVELS levels; |imb| >= 0.9 in ~4% of snapshots,
#     P(adverse move >= 2 ticks in 1 s) ~2.5x baseline)
DEPTH_LEVELS = 3
EXTREME_IMBALANCE = 0.9
THIN_DEPTH = 150             # lots on one side across DEPTH_LEVELS (~1st percentile)

# --- instrument / portfolio risk monitor
INSTR_LOSS_LIMIT = 10.0      # mark-to-mid loss (cash units) within the window -> reduce-only
INSTR_LOSS_WINDOW = 60.0
REDUCE_ONLY_SECONDS = 30.0
NET_DELTA_LIMIT = 40         # block orders that push |sum of positions| beyond this

# --- exchange-wide order constraints
PRICE_MIN, PRICE_MAX = 0.0, 1_000_000.0
VOLUME_MIN, VOLUME_MAX = 1, 100_000

MARKOUT_HORIZONS = (1.0, 5.0)
STATUS_EVERY = 10.0

log = logging.getLogger("mm_jp")


# ---------------------------------------------------------------- helpers
class RateLimiter:
    """Strict sliding window with a priority reserve.

    Normal requests may use at most per_sec - reserve slots of any 1.0 s window, so
    risk-reducing cancels (priority=True) always find a free slot even when quoting is busy.
    """

    def __init__(self, per_sec, reserve=0, window=1.0, clock=time.monotonic):
        self.per_sec = per_sec
        self.reserve = reserve
        self.window = window
        self.clock = clock
        self.sent = deque()

    def take(self, n=1, priority=False):
        now = self.clock()
        while self.sent and now - self.sent[0] > self.window:
            self.sent.popleft()
        cap = self.per_sec if priority else self.per_sec - self.reserve
        if len(self.sent) + n <= cap:
            self.sent.extend([now] * n)
            return True
        return False


def round_down(price, tick):
    return round(math.floor(price / tick + 1e-9) * tick, 6)


def round_up(price, tick):
    return round(math.ceil(price / tick - 1e-9) * tick, 6)


def two_sided(book):
    return bool(book and book.bids and book.asks and book.bids[0].price < book.asks[0].price)


def microprice(book):
    bb, ba = book.bids[0], book.asks[0]
    total = bb.volume + ba.volume
    if total <= 0:
        return (bb.price + ba.price) / 2
    return (bb.price * ba.volume + ba.price * bb.volume) / total


def depth_imbalance(book, levels=DEPTH_LEVELS):
    """(imbalance over top `levels`, bid depth, ask depth)."""
    b = sum(level.volume for level in book.bids[:levels])
    a = sum(level.volume for level in book.asks[:levels])
    return ((b - a) / (b + a) if b + a > 0 else 0.0), b, a


def _field(obj, name):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def constrain_order(inst, side, price, volume, ref_price):
    """Apply every exchange constraint we know about. Returns (price, volume) or None.

    Bids are only ever moved DOWN and asks UP when clamped, so a clamp never makes an
    order more aggressive. ref_price is the last public trade (mid as fallback).
    """
    tick = inst.tick_size
    try:
        volume = int(volume)
    except (TypeError, ValueError):
        return None
    if volume < VOLUME_MIN or volume > VOLUME_MAX or tick <= 0:
        return None
    lo, hi = PRICE_MIN, PRICE_MAX
    plim = _field(inst, "price_limit")
    if plim is not None:
        if _field(plim, "min") is not None:
            lo = max(lo, float(_field(plim, "min")))
        if _field(plim, "max") is not None:
            hi = min(hi, float(_field(plim, "max")))
    pcl = _field(inst, "price_change_limit")
    if pcl is not None and ref_price:
        absolute = _field(pcl, "absolute_change")
        relative = _field(pcl, "relative_change")
        if absolute:
            lo, hi = max(lo, ref_price - absolute), min(hi, ref_price + absolute)
        if relative:
            lo, hi = max(lo, ref_price * (1 - relative)), min(hi, ref_price * (1 + relative))
    lo_g, hi_g = round_up(lo, tick), round_down(hi, tick)
    if lo_g > hi_g:
        return None
    price = round_down(price, tick) if side == "bid" else round_up(price, tick)
    if side == "bid":
        price = min(price, hi_g)
        if price < lo_g or price <= 0:
            return None
    else:
        price = max(price, lo_g)
        if price > hi_g or price <= 0:
            return None
    return round(price, 6), volume


def reduces(side, position):
    """True if a fill on `side` moves the position towards zero."""
    return (side == "bid" and position < 0) or (side == "ask" and position > 0)


# ---------------------------------------------------------------- dynamic spread (unchanged)
class DynamicSpread:
    """Same model as mm_bot_adaptive.py: EWMA vol + L1 imbalance spread, fast/slow trend."""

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

    def update(self, book, tick, now):
        bb, ba = book.bids[0], book.asks[0]
        mid = (bb.price + ba.price) / 2.0
        self.market_spread = ba.price - bb.price
        if self.last_time is None:
            self.last_mid, self.last_time = mid, now
            self.fast = self.slow = mid
        elif now > self.last_time:
            dt = now - self.last_time
            change = mid - self.last_mid
            self.fast += -math.expm1(-dt / FAST_SECONDS) * (mid - self.fast)
            self.slow += -math.expm1(-dt / SLOW_SECONDS) * (mid - self.slow)
            weight = -math.expm1(-dt / VOL_DECAY_SECONDS)
            self.variance_rate = (1.0 - weight) * self.variance_rate + weight * change * change / dt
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
        raw = BASE_HALF_TICKS * tick + VOL_WEIGHT * self.sigma + IMBALANCE_WEIGHT * self.adverse_proxy
        self.half_spread = min(MAX_HALF_TICKS * tick, max(0.5 * tick, raw))
        return self.half_spread


# ---------------------------------------------------------------- jump detection
class JumpDetector:
    """Detects price jumps from mid changes measured in ticks. One instance per instrument.

    update() returns (is_jump, reason, size_ticks). After a detection the reference window
    is reset to the new level, so a whipsaw back is detected as a fresh jump.
    """

    def __init__(self):
        self.window = deque()      # (time, mid)
        self.last_mid = None
        self.was_two_sided = False

    def update(self, book, tick, now):
        if not two_sided(book):
            # Book swept to one side, empty or crossed: treat as dislocation once it happens.
            hit = self.was_two_sided
            self.was_two_sided = False
            return hit, "one_sided_or_crossed", float("nan")
        bid, ask = book.bids[0].price, book.asks[0].price
        mid = (bid + ask) / 2.0
        spread_ticks = (ask - bid) / tick
        self.was_two_sided = True
        step = 0.0 if self.last_mid is None else (mid - self.last_mid) / tick
        while self.window and now - self.window[0][0] > JUMP_WINDOW_SECONDS:
            self.window.popleft()
        window_move = max(((mid - m) / tick for _, m in self.window), key=abs, default=0.0)
        self.last_mid = mid
        reason, size = None, 0.0
        if abs(step) >= JUMP_STEP_TICKS:
            reason, size = "step", step
        elif abs(window_move) >= JUMP_WINDOW_TICKS:
            reason, size = "window", window_move
        elif spread_ticks >= WIDE_SPREAD_TICKS - 1e-9:
            reason, size = "wide_spread", spread_ticks
        if reason:
            self.window.clear()
        self.window.append((now, mid))
        return reason is not None, reason, size


# ---------------------------------------------------------------- instrument risk monitor
class InstrumentRisk:
    """Per-instrument mark-to-mid PnL since bot start and a rolling loss trigger."""

    def __init__(self, start_position):
        self.start_position = start_position
        self.start_value = None
        self.cash = 0.0
        self.pnl = 0.0
        self.peak = 0.0
        self.hist = deque()
        self.reduce_only_until = 0.0
        self.cooldown_until = 0.0
        self.jumps = 0
        self.last_jump = ""
        self.fills = 0
        self.volume = 0

    def on_fill(self, side, price, volume):
        sign = 1 if side == "bid" else -1
        self.cash -= sign * price * volume
        self.fills += 1
        self.volume += volume

    def mark(self, position, mid, now):
        """Update PnL; return True if the loss trigger fired on this call."""
        if self.start_value is None:
            self.start_value = self.start_position * mid
        self.pnl = self.cash + position * mid - self.start_value
        self.peak = max(self.peak, self.pnl)
        self.hist.append((now, self.pnl))
        while self.hist and now - self.hist[0][0] > INSTR_LOSS_WINDOW:
            self.hist.popleft()
        window_high = max(p for _, p in self.hist)
        if window_high - self.pnl >= INSTR_LOSS_LIMIT:
            self.reduce_only_until = now + REDUCE_ONLY_SECONDS
            self.hist.clear()
            self.hist.append((now, self.pnl))
            return True
        return False

    def mode(self, now):
        if now < self.cooldown_until:
            return "cooldown"
        if now < self.reduce_only_until:
            return "reduce_only"
        return "normal"


# ---------------------------------------------------------------- quoting logic
def desired_quotes(book, position, tick, half_spread, signal=0, mode="normal",
                   net_delta=0, imbalance_info=None):
    """Return ((bid_px, bid_vol), (ask_px, ask_vol), fv, flags); vol 0 = no quote.

    mode: 'normal' | 'cooldown' | 'reduce_only'. In the non-normal modes only the
    inventory-reducing side may quote, and never more than |position| (no flip).
    """
    flags = []
    best_bid, best_ask = book.bids[0].price, book.asks[0].price
    fv = microprice(book) - SKEW_PER_LOT * position
    if mode == "normal":
        fv += signal * TREND_SHIFT_TICKS * tick
    half = half_spread + (COOLDOWN_EXTRA_TICKS * tick if mode == "cooldown" else 0.0)

    bid_px = round_down(fv - half, tick)
    ask_px = round_up(fv + half, tick)
    bid_px = min(bid_px, round(best_ask - tick, 6))     # never cross with a passive quote
    ask_px = max(ask_px, round(best_bid + tick, 6))

    bid_vol = max(0, min(QUOTE_SIZE, SOFT_LIMIT - position, HARD_LIMIT - position))
    ask_vol = max(0, min(QUOTE_SIZE, SOFT_LIMIT + position, HARD_LIMIT + position))

    if mode == "normal":
        if signal < 0 and position >= 0:
            bid_vol = min(bid_vol, RISK_QUOTE_SIZE)
        if signal > 0 and position <= 0:
            ask_vol = min(ask_vol, RISK_QUOTE_SIZE)
    else:
        bid_vol = min(bid_vol, -position) if position < 0 else 0
        ask_vol = min(ask_vol, position) if position > 0 else 0
        flags.append(mode)

    # Extreme imbalance / thin side: the side that a sweep would run over is pulled
    # unless it reduces inventory (then capped at |position|).
    if imbalance_info is not None:
        imb, bid_depth, ask_depth = imbalance_info
        ask_at_risk = imb >= EXTREME_IMBALANCE or ask_depth < THIN_DEPTH
        bid_at_risk = imb <= -EXTREME_IMBALANCE or bid_depth < THIN_DEPTH
        if ask_at_risk:
            ask_vol = min(ask_vol, position) if position > 0 else 0
            flags.append("ask_at_risk")
        if bid_at_risk:
            bid_vol = min(bid_vol, -position) if position < 0 else 0
            flags.append("bid_at_risk")

    # Portfolio net-delta guard: no order that adds to both |position| and |net delta|.
    if net_delta >= NET_DELTA_LIMIT and position >= 0:
        bid_vol = 0
        flags.append("net_long_cap")
    if net_delta <= -NET_DELTA_LIMIT and position <= 0:
        ask_vol = 0
        flags.append("net_short_cap")

    if bid_px <= 0:
        bid_vol = 0
    return (bid_px, max(0, bid_vol)), (ask_px, max(0, ask_vol)), fv, flags


class MarkoutTracker:
    """Approximate markouts using local receipt time and the next available book snapshot."""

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
                    self.totals[h][0] += value * volume
                    self.totals[h][1] += volume
                    log.info("MARKOUT %s %s h=%.1fs value_per_lot=%+.4f volume=%d",
                             iid, side, h, value, volume)
                index += 1
            if index < len(MARKOUT_HORIZONS):
                self.pending.append((t, side, price, volume, index))


# ---------------------------------------------------------------- the bot
class JumpProtectedMM:
    def __init__(self, exchange, clock=time.monotonic):
        self.ex = exchange
        self.clock = clock
        self.instruments = exchange.get_tradable_instruments()
        self.ids = sorted(self.instruments)
        start_pos = exchange.get_positions()
        self.limiter = RateLimiter(MSG_PER_SEC, PRIORITY_RESERVE, clock=clock)
        self.models = {i: DynamicSpread() for i in self.ids}
        self.jumps = {i: JumpDetector() for i in self.ids}
        self.risk = {i: InstrumentRisk(start_pos.get(i, 0)) for i in self.ids}
        self.markouts = {i: MarkoutTracker() for i in self.ids}
        self.last_trade_px = {}
        self.linked = {i: set() for i in self.ids}
        for group in LINKED_GROUPS:
            for a in group:
                if a in self.linked:
                    self.linked[a].update(b for b in group if b != a and b in self.linked)
        self.cursor = 0
        self.last_status = -1e18
        self.stats = {"jumps": 0, "risk_cancels": 0, "rejects": 0, "budget_blocked": 0}
        log.info("Trading %s | quote=%d soft=%d skew=%.4f cooldown=%.1fs jump step>=%.0f "
                 "window>=%.0f ticks/%.1fs spread>=%.0f", self.ids, QUOTE_SIZE, SOFT_LIMIT,
                 SKEW_PER_LOT, COOLDOWN_SECONDS, JUMP_STEP_TICKS, JUMP_WINDOW_TICKS,
                 JUMP_WINDOW_SECONDS, WIDE_SPREAD_TICKS)
        if any(start_pos.values()):
            log.info("Starting positions: %s", {k: v for k, v in sorted(start_pos.items()) if v})

    # ------------------------------------------------------------ order helpers
    def _send_cancel(self, iid, order, priority, why):
        if not self.limiter.take(priority=priority):
            self.stats["budget_blocked"] += 1
            return False
        resp = self.ex.delete_order(iid, order_id=order.order_id)
        if getattr(resp, "success", True) is False:
            log.warning("%s cancel %s rejected: %s", iid, order.order_id, getattr(resp, "error_reason", "?"))
            return False
        if why:
            log.info("%s %s cancel %s %d@%.4f", why, iid, order.side, order.volume, order.price)
        return True

    def _allowed_volume(self, iid, side, want_vol, mode, position):
        """Re-check limits against the freshest position right before sending."""
        directional = position if side == "bid" else -position
        vol = min(want_vol, SOFT_LIMIT - directional, HARD_LIMIT - directional)
        if mode != "normal":
            vol = min(vol, abs(position)) if reduces(side, position) else 0
        return max(0, vol)

    def sync_side(self, iid, side, want_px, want_vol, mode="normal", priority=False):
        """Make our resting orders on one side equal (want_px, want_vol). Fails closed."""
        position = self.ex.get_positions().get(iid, 0)
        want_vol = self._allowed_volume(iid, side, want_vol, mode, position)
        mine = [o for o in self.ex.get_outstanding_orders(iid).values() if o.side == side]
        # Keep a (partially filled) order for queue priority if it is at the target or at most
        # REQUOTE_TOLERANCE_TICKS LESS aggressive. A quote more aggressive than the target is
        # always repriced at once - that is the stale quote that gets picked off.
        if want_vol > 0 and len(mine) == 1 and 0 < mine[0].volume <= want_vol:
            tol = REQUOTE_TOLERANCE_TICKS * self.instruments[iid].tick_size + 1e-9
            behind = (want_px - mine[0].price) if side == "bid" else (mine[0].price - want_px)
            if -1e-9 <= behind <= tol:
                return
        for o in mine:
            if not self._send_cancel(iid, o, priority, None):
                return
        if want_vol <= 0:
            return
        orders = self.ex.get_outstanding_orders(iid)
        if any(o.side == side for o in orders.values()):
            return                                   # cancel not visible yet: wait a loop
        if any((o.side == "ask" and side == "bid" and want_px >= o.price) or
               (o.side == "bid" and side == "ask" and want_px <= o.price) for o in orders.values()):
            return                                   # would self-cross
        book = self.ex.get_last_price_book(iid)
        if not two_sided(book):
            return
        if (side == "bid" and want_px >= book.asks[0].price) or (side == "ask" and want_px <= book.bids[0].price):
            return                                   # book moved: would cross, stay passive
        position = self.ex.get_positions().get(iid, 0)
        want_vol = self._allowed_volume(iid, side, want_vol, mode, position)
        ref = self.last_trade_px.get(iid) or (book.bids[0].price + book.asks[0].price) / 2
        checked = constrain_order(self.instruments[iid], side, want_px, want_vol, ref)
        if checked is None:
            return
        px, vol = checked
        if (side == "bid" and px >= book.asks[0].price) or (side == "ask" and px <= book.bids[0].price):
            return
        if not self.limiter.take(priority=priority):
            self.stats["budget_blocked"] += 1
            return
        resp = self.ex.insert_order(iid, price=px, volume=vol, side=side, order_type="limit")
        if not resp.success:
            self.stats["rejects"] += 1
            log.warning("%s %s %d@%.4f rejected: %s", iid, side, vol, px, resp.error_reason)

    def cancel_risk_increasing(self, iid, position):
        """Priority path: pull every order whose fill would grow |position|."""
        orders = list(self.ex.get_outstanding_orders(iid).values())
        bad = [o for o in orders if not reduces(o.side, position)]
        if not bad:
            return
        if len(bad) == len(orders) and len(bad) > 1:
            # Everything goes: one delete_orders request instead of one per order.
            if self.limiter.take(priority=True):
                self.ex.delete_orders(iid)
                self.stats["risk_cancels"] += len(bad)
                log.info("RISK-CANCEL %s all %d orders (pos %d)", iid, len(bad), position)
            else:
                self.stats["budget_blocked"] += 1
            return
        for o in bad:
            if self._send_cancel(iid, o, True, "RISK-CANCEL"):
                self.stats["risk_cancels"] += 1

    # ------------------------------------------------------------ main step
    def trigger_cooldown(self, iid, now, reason, size, book_mid, position):
        risk = self.risk[iid]
        risk.cooldown_until = max(risk.cooldown_until, now + COOLDOWN_SECONDS)
        risk.jumps += 1
        risk.last_jump = f"{reason}:{size:+.1f}"
        self.stats["jumps"] += 1
        partners = sorted(self.linked[iid]) if LINKED_COOLDOWN else []
        for other in partners:
            r = self.risk[other]
            r.cooldown_until = max(r.cooldown_until, now + COOLDOWN_SECONDS)
        log.warning("JUMP %s %s %+.1f ticks mid=%s pos=%d -> cooldown %.1fs%s", iid, reason, size,
                    "n/a" if book_mid is None else f"{book_mid:.4f}", position, COOLDOWN_SECONDS,
                    f" (+linked {','.join(partners)})" if partners else "")

    def step(self):
        if not self.ex.is_connected():
            log.error("Disconnected.")
            return False
        positions = self.ex.get_positions()
        targets, modes = {}, {}

        # ---- 1. observe everything (local cache reads only, no requests)
        for iid in self.ids:
            inst, now = self.instruments[iid], self.clock()
            tick = inst.tick_size
            for trade in self.ex.poll_new_trades(iid):
                log.info("FILL %s %s %d @ %.4f", iid, trade.side, trade.volume, trade.price)
                self.risk[iid].on_fill(trade.side, trade.price, trade.volume)
                self.markouts[iid].add(trade, now)
            for tt in self.ex.poll_new_trade_ticks(iid) or []:
                if getattr(tt, "price", None):
                    self.last_trade_px[iid] = tt.price
            book = self.ex.get_last_price_book(iid)
            pos = positions.get(iid, 0)
            ok = two_sided(book)
            mid = (book.bids[0].price + book.asks[0].price) / 2 if ok else None
            jumped, reason, size = self.jumps[iid].update(book, tick, now)
            if jumped:
                self.trigger_cooldown(iid, now, reason, size, mid, pos)
            if not ok:
                targets[iid] = None
                continue
            self.models[iid].update(book, tick, now)
            self.markouts[iid].update(iid, mid, now)
            if self.risk[iid].mark(pos, mid, now):
                log.warning("RISK-ALERT %s pnl %.1f fell >= %.1f within %.0fs -> reduce-only %.0fs (pos %d)",
                            iid, self.risk[iid].pnl, INSTR_LOSS_LIMIT, INSTR_LOSS_WINDOW,
                            REDUCE_ONLY_SECONDS, pos)
            targets[iid] = book

        now = self.clock()
        net_delta = sum(positions.get(i, 0) for i in self.ids)
        quotes = {}
        for iid in self.ids:
            modes[iid] = self.risk[iid].mode(now)
            book = targets[iid]
            if book is None:
                quotes[iid] = ((0, 0), (0, 0))
                continue
            model = self.models[iid]
            half = model.half_spread if DYNAMIC_SPREAD else HALF_SPREAD
            b, a, _, _ = desired_quotes(book, positions.get(iid, 0), self.instruments[iid].tick_size,
                                        half, model.signal, modes[iid], net_delta, depth_imbalance(book))
            quotes[iid] = (b, a)

        # ---- 2. PRIORITY: risk-increasing orders on cooldown / reduce-only / broken books go first
        risky = [i for i in self.ids if modes[i] != "normal" or targets[i] is None]
        risky.sort(key=lambda i: -self.risk[i].cooldown_until)
        for iid in risky:
            pos = self.ex.get_positions().get(iid, 0)
            if targets[iid] is None:
                pos = 0       # no usable book: every order is a liability
            self.cancel_risk_increasing(iid, pos)
        # ...then reprice the inventory-reducing side off the new book (also priority).
        for iid in risky:
            if targets[iid] is None:
                continue
            pos = self.ex.get_positions().get(iid, 0)
            side = "bid" if pos < 0 else "ask" if pos > 0 else None
            if side:
                px, vol = quotes[iid][0] if side == "bid" else quotes[iid][1]
                self.sync_side(iid, side, px, vol, modes[iid], priority=True)

        # ---- 3. NORMAL quoting for the rest (cannot touch the reserved budget)
        normal = [i for i in self.ids if i not in risky]
        if normal:
            k = self.cursor % len(normal)
            normal = normal[k:] + normal[:k]
        self.cursor += 1
        for iid in normal:                          # cancel first: dead or over-limit quotes
            pos = self.ex.get_positions().get(iid, 0)
            for side, (_, volume) in zip(("bid", "ask"), quotes[iid]):
                direction = pos if side == "bid" else -pos
                outstanding = [o for o in self.ex.get_outstanding_orders(iid).values() if o.side == side]
                if outstanding and (volume == 0 or direction + sum(o.volume for o in outstanding) > SOFT_LIMIT):
                    self.sync_side(iid, side, 0, 0)
        for iid in normal:
            pos = self.ex.get_positions().get(iid, 0)
            sides = [("bid", quotes[iid][0]), ("ask", quotes[iid][1])]
            if pos > 0 or (pos == 0 and self.cursor % 2):
                sides.reverse()                     # reducing side first
            for side, (price, volume) in sides:
                self.sync_side(iid, side, price, volume)

        if now - self.last_status >= STATUS_EVERY:
            self.last_status = now
            self.log_status(now)
        return True

    def log_status(self, now):
        positions = self.ex.get_positions()
        pos_str = " ".join(f"{k}:{v}" for k, v in sorted(positions.items()) if v)
        log.info("PnL %.1f | net delta %d | %s | jumps %d risk_cancels %d rejects %d budget_blocked %d",
                 self.ex.get_pnl(), sum(positions.values()), pos_str or "flat", self.stats["jumps"],
                 self.stats["risk_cancels"], self.stats["rejects"], self.stats["budget_blocked"])
        for iid in self.ids:
            r, m = self.risk[iid], self.models[iid]
            marks = " ".join(f"{h:g}s={t / n:+.3f}(n={n})" if n else f"{h:g}s=n/a"
                             for h, (t, n) in self.markouts[iid].totals.items())
            log.info("RISK %s pos=%+d pnl=%+.1f peak=%+.1f dd=%.1f mode=%s cd=%.1fs ro=%.1fs "
                     "jumps=%d last=%s fills=%d sigma=%.3f half=%.3f markout %s",
                     iid, positions.get(iid, 0), r.pnl, r.peak, r.peak - r.pnl, r.mode(now),
                     max(0.0, r.cooldown_until - now), max(0.0, r.reduce_only_until - now),
                     r.jumps, r.last_jump or "-", r.fills, m.sigma, m.half_spread, marks)


def main():
    from optibook.synchronous_client import Exchange

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "mm_bot_jump_protection.log"))],
    )
    logging.getLogger("client").setLevel(logging.ERROR)
    exchange = Exchange()
    exchange.connect()
    time.sleep(1.0)
    bot = JumpProtectedMM(exchange)
    if not bot.ids:
        log.warning("No tradable instruments")
        return
    while bot.step():
        time.sleep(LOOP_SLEEP)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Stopped by user (exchange cancels our orders on disconnect).")
