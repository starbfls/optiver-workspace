"""Single-stock selective market maker for Optibook.

Run with --instrument SYMBOL to observe, or add --trade to submit orders.
Use a dedicated exchange session. On exit, cancel orders and report inventory.
"""

import argparse
from collections import deque
import logging
from statistics import mean
import time


SIDES = ("bid", "ask")
MIN_SPREAD = 2
ORDER_SIZE = 2
POSITION_LIMIT = 5
MARKOUT_DELAY = 3.0
MIN_SAMPLES = 12
MIN_MARKOUT = 0.25
MAX_HOLD = 20.0
MAX_LOSS = 25.0
LOG = logging.getLogger(__name__)


class SelectiveMM:
    def __init__(self, exchange, symbol, tick, trade=False, clock=time.monotonic):
        self.exchange = exchange
        self.symbol = symbol
        self.tick = tick
        self.trade = trade
        self.clock = clock
        self.previous_book = None
        self.mids = deque()
        self.pending = deque()
        self.markouts = {side: deque(maxlen=40) for side in SIDES}
        self.sent = deque()
        self.inventory_since = None
        self.previous_position = 0
        self.start_pnl = None
        self.loss_stop = False
        self.last_log = float('-inf')

    def _room_for_message(self):
        now = self.clock()
        while self.sent and now - self.sent[0] >= 1.0:
            self.sent.popleft()
        if len(self.sent) >= 10:
            return False
        self.sent.append(now)
        return True

    def _cancel(self, orders):
        for order in orders:
            if self._room_for_message():
                self.exchange.delete_order(self.symbol, order_id=order.order_id)

    def _markouts(self, now, book, trades, mid):
        if self.previous_book is not None:
            timestamp, prices = self.previous_book
            for side, price in prices.items():
                sign = 1 if side == "bid" else -1
                aggressor = "ask" if side == "bid" else "bid"
                if any(t.timestamp > timestamp and t.aggressor_side == aggressor
                       and sign * (t.price - price) < -self.tick / 2 for t in trades):
                    self.pending.append((now + MARKOUT_DELAY, side, price, sign))
        while self.pending and self.pending[0][0] <= now:
            due, side, price, sign = self.pending.popleft()
            if now - due <= 1.0:
                self.markouts[side].append(sign * (mid - price) / self.tick)

        bid, ask = book.bids[0].price, book.asks[0].price
        prices = dict(zip(SIDES, (bid, ask))) if ask - bid >= (MIN_SPREAD - 1e-6) * self.tick else {}
        self.previous_book = book.timestamp, prices
        return prices

    def _inventory(self, position, now):
        if not position:
            self.inventory_since = None
        elif not self.previous_position or position * self.previous_position < 0:
            self.inventory_since = now
        self.previous_position = position

    def step(self):
        now = self.clock()
        book = self.exchange.get_last_price_book(self.symbol)
        trades = self.exchange.poll_new_trade_ticks(self.symbol)
        if not book or not book.bids or not book.asks or book.bids[0].price >= book.asks[0].price:
            self.previous_book = None
            self.pending.clear()
            self.mids.clear()
            if self.trade:
                self._cancel(self.exchange.get_outstanding_orders(self.symbol).values())
            return

        bid, ask = book.bids[0].price, book.asks[0].price
        mid = (bid + ask) / 2
        prices = self._markouts(now, book, trades, mid)
        while len(self.mids) > 1 and self.mids[1][0] <= now - 1:
            self.mids.popleft()
        move = mid - self.mids[0][1] if self.mids else 0.0
        self.mids.append((now, mid))

        position = self.exchange.get_positions().get(self.symbol, 0) if self.trade else 0
        self._inventory(position, now)
        pnl = self.exchange.get_pnl() if self.trade else None
        if pnl is not None and pnl == pnl:
            if self.start_pnl is None:
                self.start_pnl = pnl
            self.loss_stop |= pnl - self.start_pnl <= -MAX_LOSS

        desired = {}
        for side in SIDES:
            sign = 1 if side == "bid" else -1
            score = self.markouts[side]
            if (side in prices and len(score) >= MIN_SAMPLES and mean(score) >= MIN_MARKOUT
                    and sign * position < POSITION_LIMIT and sign * move > -3 * self.tick
                    and (not self.trade or (pnl is not None and pnl == pnl)) and not self.loss_stop):
                desired[side] = prices[side], min(ORDER_SIZE, POSITION_LIMIT - sign * position)

        exit_side = "ask" if position > 0 else "bid"
        urgent = position != 0 and (self.loss_stop or now - self.inventory_since >= MAX_HOLD)
        if position:
            # Prioritize working down inventory instead of adding to it.
            desired.clear()
            if not urgent:
                desired[exit_side] = (ask if position > 0 else bid), min(ORDER_SIZE, abs(position))

        if now - self.last_log >= 10:
            LOG.info("%s position=%d pnl=%s scores=%s desired=%s urgent=%s", self.symbol, position, pnl,
                     {s: (len(q), round(mean(q), 2) if q else None) for s, q in self.markouts.items()},
                     desired, urgent)
            self.last_log = now
        if self.trade:
            self._reconcile(desired, position != 0, exit_side if urgent else None, bid, ask)

    def _reconcile(self, desired, exiting, urgent_side, bid, ask):
        orders = self.exchange.get_outstanding_orders(self.symbol)
        stale = [o for o in orders.values() if desired.get(o.side) != (o.price, o.volume)]
        if stale:
            self._cancel(stale)
            return  # Re-read orders, positions and prices before replacing anything.
        candidates = ({urgent_side: (bid if urgent_side == "ask" else ask, ORDER_SIZE)}
                      if urgent_side else desired)
        for side, (price, size) in candidates.items():
            orders = self.exchange.get_outstanding_orders(self.symbol)
            if any(o.side == side for o in orders.values()) or (urgent_side and orders):
                continue
            pos = self.exchange.get_positions().get(self.symbol, 0)
            sign = 1 if side == "bid" else -1
            if exiting or pos:
                size = min(size, -sign * pos)
            if size > 0 and self._room_for_message():
                result = self.exchange.insert_order(self.symbol, price=price, volume=size, side=side,
                                                    order_type="ioc" if urgent_side else "limit")
                if not result.success:
                    LOG.warning("Order rejected: %s", result.error_reason)

    def close(self):
        if not self.trade:
            return
        deadline = self.clock() + 3
        while self.exchange.is_connected() and self.clock() < deadline:
            orders = self.exchange.get_outstanding_orders(self.symbol)
            if not orders:
                break
            self._cancel(orders.values())
            time.sleep(0.2)
        if self.exchange.is_connected():
            LOG.info("Shutdown position=%s outstanding=%d", self.exchange.get_positions().get(self.symbol, 0),
                     len(self.exchange.get_outstanding_orders(self.symbol)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instrument', required=True)
    parser.add_argument('--seconds', type=int, default=300)
    parser.add_argument('--trade', action='store_true', help='Submit orders on the connected simulator')
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    try:
        from optibook.synchronous_client import Exchange
    except ModuleNotFoundError as exc:
        if exc.name != 'optibook':
            raise
        parser.exit(1, 'Optibook client missing. Run in the course Optibook DEVENV Python environment.\n')

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    exchange = Exchange()
    exchange.connect()
    instrument = exchange.get_tradable_instruments().get(args.instrument)
    if instrument is None:
        parser.exit(1, f'Instrument is unavailable: {args.instrument}\n')
    if args.trade and (exchange.get_positions().get(args.instrument, 0)
                       or exchange.get_outstanding_orders(args.instrument)):
        parser.exit(1, 'Start with zero inventory and no outstanding orders in this instrument.\n')
    bot = SelectiveMM(exchange, args.instrument, instrument.tick_size, args.trade)
    deadline = time.monotonic() + args.seconds
    try:
        while time.monotonic() < deadline:
            if not exchange.is_connected():
                raise RuntimeError('Exchange disconnected')
            bot.step()
            time.sleep(0.25)
    except KeyboardInterrupt:
        LOG.info('Stopped by user')
    finally:
        bot.close()


if __name__ == '__main__':
    main()
