"""Automatically scan the HackaTUM stock universe and quote selected sides."""

import argparse
from collections import deque
import logging
import math
from statistics import mean
import time

from selective_mm import MIN_MARKOUT, MIN_SAMPLES, SIDES, SelectiveMM


STOCKS = ('AMD', 'AVGO', 'CRWV', 'MU', 'NBIS', 'NVDA', 'SNDK', 'VRT')
MAX_ACTIVE = 3
MAX_GROSS_LOTS = 20
MAX_POSITION = 5
MAX_DRAWDOWN = 25
MAX_HOLD = 20
# Presets from mm_bot_15_40.py, in price units rather than percentage returns.
PAIRS = {'SNDK': ('NVDA', 0.314), 'NBIS': ('AVGO', 0.324), 'CRWV': ('MU', 0.736)}
TAKE_WINDOW = 3.0
TAKE_EDGE = 0.5
TAKE_COOLDOWN = 1.5
FLOW_IMBALANCE = 0.50
LOG = logging.getLogger(__name__)


class CompetitionMM:
    def __init__(self, exchange, ticks, trade=False, clock=time.monotonic, recorder=None,
                 recover_inventory=False):
        self.ex = exchange
        self.trade = trade
        self.clock = clock
        self.recorder = recorder
        self.market = MarketSnapshot(exchange) if recorder else exchange
        if recorder:
            recorder.exchange = self.market
        self.ticks = ticks
        self.signals = {s: SelectiveMM(exchange, s, tick) for s, tick in ticks.items()}
        self.messages = deque()
        self.inventory_since = {}
        self.last_take = {}
        self.recover_inventory = recover_inventory
        self.last_recovery = {}
        self.peak = None
        self.stopped = False
        self.last_log = -math.inf

    def message(self):
        now = self.clock()
        while self.messages and now - self.messages[0] >= 1:
            self.messages.popleft()
        if len(self.messages) >= 15:
            return False
        self.messages.append(now)
        return True

    def cancel(self, symbol, order):
        if self.message():
            result = self.ex.delete_order(symbol, order_id=order.order_id)
            if self.recorder:
                self.recorder.record_order('delete', symbol, order.side, order.price, order.volume,
                                           'limit', order.order_id, result, 'reconcile')
            if not result.success:
                LOG.warning('%s cancel rejected: %s', symbol, result.error_reason)

    def observe(self, symbol, now, book, trades):
        signal = self.signals[symbol]
        if not book or not book.bids or not book.asks or book.bids[0].price >= book.asks[0].price:
            signal.previous_book = None
            signal.pending.clear()
            signal.mids.clear()
            return None
        bid, ask = book.bids[0].price, book.asks[0].price
        mid = (bid + ask) / 2
        signal._markouts(now, book, trades, mid)
        while signal.mids and signal.mids[0][0] < now - TAKE_WINDOW - 1:
            signal.mids.popleft()
        signal.mids.append((now, mid))
        return book

    def entries(self, symbol, prices):
        signal = self.signals[symbol]
        now = signal.mids[-1][0]
        recent = [(ts, mid) for ts, mid in signal.mids if ts >= now - 2]
        if len(recent) < 4 or now - recent[0][0] < 1:
            return []
        tick = self.ticks[symbol]
        mids = [mid for _, mid in recent]
        volatility = (max(mids) - min(mids)) / tick
        spread = (prices[1] - prices[0]) / tick
        if spread + 1e-6 < 1 or volatility > 4:
            return []
        candidates = []
        for side, price, sign in zip(SIDES, prices, (1, -1)):
            q = signal.markouts[side]
            if sign * (mids[-1] - mids[0]) <= -tick:
                continue
            if len(q) >= MIN_SAMPLES:
                score = mean(q) - 0.25 * volatility
                if score >= MIN_MARKOUT and spread + 1e-6 >= max(2, volatility + 1):
                    candidates.append((score, side, price, 1 if volatility > 1 else 2))
                elif score >= MIN_MARKOUT and volatility <= 1 + 1e-6:
                    candidates.append((score, side, price, 1))
            elif volatility <= 1 + 1e-6:
                candidates.append((0.0, side, price, 1))
        return candidates

    def pair_adjustment(self, symbol, books, now):
        pair = PAIRS.get(symbol)
        if pair is None:
            return 0.0
        leader, beta = pair
        if leader not in books:
            return 0.0
        cutoff = now - TAKE_WINDOW
        moves = []
        for instrument in (leader, symbol):
            history = self.signals[instrument].mids
            past = next((mid for ts, mid in reversed(history) if ts <= cutoff), None)
            if past is None:
                return 0.0
            moves.append(history[-1][1] - past)
        return 0.8 * (beta * moves[0] - moves[1])

    def take(self, symbol, books, now):
        if now - self.last_take.get(symbol, -math.inf) < TAKE_COOLDOWN:
            return None
        book = books[symbol]
        bid, ask = book.bids[0], book.asks[0]
        volume = bid.volume + ask.volume
        tick = self.ticks[symbol]
        if volume <= 0 or ask.price - bid.price > (3 + 1e-6) * tick:
            return None
        microprice = (bid.price * ask.volume + ask.price * bid.volume) / volume
        adjustment = self.pair_adjustment(symbol, books, now)
        if not adjustment and ask.price - bid.price <= (1 + 1e-6) * tick:
            history = self.signals[symbol].mids
            past = next((mid for ts, mid in reversed(history) if ts <= now - 1), None)
            imbalance = (bid.volume - ask.volume) / volume
            if past is not None:
                move = history[-1][1] - past
                if abs(imbalance) >= FLOW_IMBALANCE and move * imbalance > 0:
                    adjustment = math.copysign(min(abs(move), tick), move)
        fair = microprice + adjustment
        buy_edge = (fair - ask.price) / tick
        sell_edge = (bid.price - fair) / tick
        if buy_edge + 1e-6 >= TAKE_EDGE and ask.volume > 0:
            return buy_edge, 'bid', ask.price, 1
        if sell_edge + 1e-6 >= TAKE_EDGE and bid.volume > 0:
            return sell_edge, 'ask', bid.price, 1
        return None

    def step(self, reduce_only=False, flatten=False):
        now = self.clock()
        positions = self.ex.get_positions() if self.trade else {}
        if self.recover_inventory and not any(positions.values()):
            self.recover_inventory = False
            LOG.info('Inherited inventory is flat; regular risk checks apply.')
        pnl = self.ex.get_pnl() if self.trade else None
        valid_pnl = pnl is not None and math.isfinite(pnl)
        if valid_pnl:
            self.peak = pnl if self.peak is None else max(pnl, self.peak)
            self.stopped |= self.peak - pnl >= MAX_DRAWDOWN
        can_open = not (reduce_only or flatten or self.stopped or self.recover_inventory) and (not self.trade or valid_pnl)
        if self.recorder:
            self.market.books.clear()
            self.market.trades.clear()
            self.recorder.record_market()
        books = {}
        for symbol in self.ticks:
            book = self.observe(symbol, now, self.market.get_last_price_book(symbol),
                                self.market.poll_new_trade_ticks(symbol))
            if book is not None:
                books[symbol] = book
        exits, ranked = {}, []
        for symbol in self.ticks:
            pos = positions.get(symbol, 0)
            if not pos:
                self.inventory_since.pop(symbol, None)
            else:
                self.inventory_since.setdefault(symbol, now)
            if symbol not in books:
                continue
            book = books[symbol]
            prices = book.bids[0].price, book.asks[0].price
            urgent = False
            if pos:
                bid, ask = prices
                side = 'ask' if pos > 0 else 'bid'
                urgent = self.recover_inventory or flatten or self.stopped or now - self.inventory_since[symbol] >= MAX_HOLD
                if self.recover_inventory and now - self.last_recovery.get(symbol, -math.inf) < TAKE_COOLDOWN:
                    continue
                price = (bid if pos > 0 else ask) if urgent else (ask if pos > 0 else bid)
                exits[symbol, side] = price, min(abs(pos), 2), 'ioc' if urgent else 'limit'
            if can_open and not urgent and abs(pos) < MAX_POSITION:
                take = self.take(symbol, books, now)
                if take and (not pos or take[1] == ('bid' if pos > 0 else 'ask')):
                    candidates = [take]
                else:
                    take = None
                    candidates = self.entries(symbol, prices) if not pos else []
                if candidates:
                    ranked.append((bool(take), max(c[0] for c in candidates), symbol, candidates))

        entries = {(symbol, side): (price, size, 'ioc' if taking else 'limit')
                   for taking, _, symbol, candidates in sorted(ranked, reverse=True)[:MAX_ACTIVE]
                   for _, side, price, size in candidates}
        # Withdraw the passive exit before taking, to avoid hitting our own order.
        taking_symbols = {symbol for (symbol, _), order in entries.items() if order[2] == 'ioc'}
        exits = {key: order for key, order in exits.items() if key[0] not in taking_symbols}
        if now - self.last_log >= 10:
            LOG.info('mode=%s can_open=%s pnl=%s positions=%s stop=%s candidates=%s samples=%s',
                     'trade' if self.trade else 'observe', can_open, pnl,
                     {s: p for s, p in positions.items() if p}, self.stopped,
                     [(s, side, order[2]) for (s, side), order in entries.items()],
                     {s: tuple(len(self.signals[s].markouts[side]) for side in SIDES) for s in self.ticks})
            self.last_log = now
        if self.trade:
            self.reconcile(exits, entries)
        if self.recorder:
            for symbol in self.ticks:
                self.recorder.record_signal(symbol, {
                    'orders': {side: order for (s, side), order in (exits | entries).items() if s == symbol},
                    'samples': {side: len(q) for side, q in self.signals[symbol].markouts.items()},
                    'can_open': can_open,
                })
            self.record_fills()
            self.recorder.record_status()
            self.recorder.flush()

    def record_fills(self):
        for symbol in self.ticks:
            for fill in self.recorder.record_fills(symbol):
                LOG.info('FILL %s %s %d @ %s order=%s trade=%s',
                         symbol, fill.side, fill.volume, fill.price, fill.order_id, fill.trade_id)

    def reconcile(self, exits, entries):
        desired = exits | entries
        outstanding = {s: self.ex.get_outstanding_orders(s) for s in self.ticks}
        blocked = set()
        for symbol, orders in outstanding.items():
            seen = set()
            for order in orders.values():
                key = symbol, order.side
                if key in seen or desired.get(key) != (order.price, order.volume, 'limit'):
                    self.cancel(symbol, order)
                    blocked.add(symbol)
                seen.add(key)

        positions = self.ex.get_positions()
        # Reserve all outstanding volume, even on exit orders, for this iteration.
        gross = sum(abs(p) for p in positions.values()) + sum(
            o.volume for orders in outstanding.values() for o in orders.values())
        for (symbol, side), (price, size, kind) in desired.items():
            orders = outstanding[symbol]
            if symbol in blocked or any(o.side == side for o in orders.values()) or (kind == 'ioc' and orders):
                continue
            pos = self.ex.get_positions().get(symbol, 0)
            signed = pos if side == 'bid' else -pos
            if (symbol, side) in exits:
                size = min(size, -signed)
            elif pos and (kind != 'ioc' or signed < 0):
                continue
            else:
                size = min(size, MAX_GROSS_LOTS - gross)
            size = min(size, MAX_POSITION - signed)
            if size > 0 and self.message():
                if kind == 'ioc' and (symbol, side) in entries:
                    self.last_take[symbol] = self.clock()
                elif kind == 'ioc' and self.recover_inventory:
                    self.last_recovery[symbol] = self.clock()
                result = self.ex.insert_order(symbol, price=price, volume=size, side=side, order_type=kind)
                if self.recorder:
                    reason = 'exit' if (symbol, side) in exits else 'entry'
                    self.recorder.record_order('insert', symbol, side, price, size, kind,
                                               response=result, reason=reason)
                if result.success:
                    gross += size
                    LOG.info('%s %s %s %d @ %s', symbol, kind, side, size, price)
                else:
                    LOG.warning('%s insert rejected: %s', symbol, result.error_reason)


class MarketSnapshot:
    """Share one poll per symbol between the recorder and the strategy."""

    def __init__(self, exchange):
        self.exchange = exchange
        self.books = {}
        self.trades = {}

    def __getattr__(self, name):
        return getattr(self.exchange, name)

    def get_last_price_book(self, symbol):
        if symbol not in self.books:
            self.books[symbol] = self.exchange.get_last_price_book(symbol)
        return self.books[symbol]

    def poll_new_trade_ticks(self, symbol):
        if symbol not in self.trades:
            self.trades[symbol] = self.exchange.poll_new_trade_ticks(symbol)
        return self.trades[symbol]


def main(bot_class=CompetitionMM, log_file='comp_mm.log', tag='comp'):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--trade', action='store_true', help='Submit orders (default)')
    mode.add_argument('--observe', dest='trade', action='store_false', help='Record signals without submitting orders')
    parser.set_defaults(trade=True)
    parser.add_argument('--resume-inventory', action='store_true',
                        help='Reduce existing positions with IOC before allowing new entries')
    parser.add_argument('--seconds', type=int, default=1800)
    parser.add_argument('--reduce-last', type=int, default=60, help='Seconds before stop to stop opening positions')
    parser.add_argument('--flatten-last', type=int, default=0, help='Optional final seconds of IOC liquidation')
    args = parser.parse_args()
    if args.seconds <= 0 or min(args.reduce_last, args.flatten_last) < 0:
        parser.error('Invalid duration or end-window')
    try:
        from optibook.synchronous_client import Exchange
    except ModuleNotFoundError as exc:
        if exc.name != 'optibook':
            raise
        parser.exit(1, 'Optibook client missing. Use the course DEVENV.\n')
    from common import market_recorder


    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding='utf-8')])
    exchange = Exchange()
    exchange.connect()
    deadline = time.monotonic() + args.seconds
    recorder = None
    try:
        instruments = exchange.get_tradable_instruments()
        ticks = {s: instruments[s].tick_size for s in STOCKS if s in instruments}
        if not ticks:
            parser.exit(1, 'No competition stocks available.\n')
        LOG.info('Mode=%s | scanning %s', 'trade' if args.trade else 'observe (orders disabled)', ', '.join(ticks))
        if args.trade and args.seconds <= max(args.reduce_last, args.flatten_last):
            LOG.warning('End window covers the entire run; opening orders are disabled.')
        positions = {s: p for s, p in exchange.get_positions().items() if p} if args.trade else {}
        if args.trade and any(exchange.get_outstanding_orders(s) for s in instruments):
            parser.exit(1, 'Outstanding orders exist. Cancel them before starting.\n')
        if positions and not args.resume_inventory:
            parser.exit(1, 'Existing inventory. Start after reset or use --resume-inventory to reduce it first.\n')
        if positions.keys() - ticks.keys():
            parser.exit(1, 'Existing inventory includes unavailable competition stocks.\n')
        if positions:
            LOG.info('Recovering existing inventory before opening new positions: %s', positions)
        recorder = market_recorder.MarketRecorder(exchange, ticks, bot_files=True, tag=tag)
        bot = bot_class(exchange, ticks, args.trade, recorder=recorder,
                        recover_inventory=bool(positions))
        LOG.info('Recording CSV files to %s with session %s', recorder.data_dir, recorder.stamp)
        while (remaining := deadline - time.monotonic()) > 0:
            if not exchange.is_connected():
                parser.exit(1, 'Disconnected from Optibook.\n')
            try:
                bot.step(reduce_only=remaining <= args.reduce_last, flatten=remaining <= args.flatten_last)
            except (OSError, RuntimeError, AssertionError):
                LOG.exception('Exchange request failed')
                if args.trade and exchange.is_connected():
                    bot.stopped = True
                    bot.reconcile({}, {})
            time.sleep(0.2)
    finally:
        try:
            if exchange.is_connected():
                if recorder:
                    bot.record_fills()
                    recorder.record_status(force=True)
                if args.trade:
                    LOG.info('Final PnL=%s positions=%s', exchange.get_pnl(), exchange.get_positions())
        finally:
            if recorder:
                recorder.close()
            if exchange.is_connected():
                exchange.disconnect()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Stopped by user (exchange cancels our orders on disconnect).")
