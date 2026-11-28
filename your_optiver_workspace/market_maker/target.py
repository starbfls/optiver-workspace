"""Long-only IOC strategy with exits based on actual entry fills."""

import logging
import math

from comp_mm import CompetitionMM, main


ORDER_SIZE = 10
STOCK_LIMIT = 30
GROSS_LIMIT = 60
PROFIT_TICKS = 2
LOSS_TICKS = 4
HOLD_SECONDS = 30
ENTRY_INTERVAL = 0.6
DRAWDOWN_LIMIT = 50
LOG = logging.getLogger(__name__)


class TargetTurnover(CompetitionMM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cost = {}
        self.last_buy = {}

    def record_fills(self):
        for symbol in self.ticks:
            fills = (self.recorder.record_fills(symbol) if self.recorder
                     else self.ex.poll_new_trades(symbol))
            for fill in fills:
                quantity, average = self.cost.get(symbol, (0, 0.0))
                if fill.side == 'bid':
                    total = quantity + fill.volume
                    self.cost[symbol] = total, (quantity * average + fill.volume * fill.price) / total
                else:
                    self.cost[symbol] = max(0, quantity - fill.volume), average
                LOG.info('FILL %s %s %d @ %s order=%s trade=%s',
                         symbol, fill.side, fill.volume, fill.price, fill.order_id, fill.trade_id)

    def step(self, reduce_only=False, flatten=False):
        now = self.clock()
        positions = self.ex.get_positions() if self.trade else {}
        if self.trade:
            self.record_fills()
        pnl = self.ex.get_pnl() if self.trade else None
        valid_pnl = pnl is not None and math.isfinite(pnl)
        if valid_pnl:
            self.peak = pnl if self.peak is None else max(pnl, self.peak)
            self.stopped |= self.peak - pnl >= DRAWDOWN_LIMIT
        if self.recover_inventory and not any(positions.values()):
            self.recover_inventory = False
            self.cost.clear()
        can_buy = not (reduce_only or flatten or self.stopped or self.recover_inventory)
        can_buy &= not self.trade or valid_pnl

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

        exits, buys = [], []
        for symbol, tick in self.ticks.items():
            position = positions.get(symbol, 0)
            if position:
                self.inventory_since.setdefault(symbol, now)
            else:
                self.inventory_since.pop(symbol, None)
            book = books.get(symbol)
            if book is None:
                continue
            bid, ask = book.bids[0], book.asks[0]
            quantity, average = self.cost.get(symbol, (0, 0.0))
            known_cost = position > 0 and position == quantity
            gain = (bid.price - average) / tick if known_cost else None
            timed_out = position and now - self.inventory_since[symbol] >= HOLD_SECONDS
            if position and (flatten or self.stopped or self.recover_inventory or timed_out
                             or (gain is not None and (gain >= PROFIT_TICKS - 1e-6 or gain <= -LOSS_TICKS))):
                side, level = ('ask', bid) if position > 0 else ('bid', ask)
                exits.append((symbol, side, level.price, min(abs(position), level.volume, ORDER_SIZE)))
                continue
            if not can_buy or position < 0 or (position and not known_cost):
                continue
            if now - self.last_buy.get(symbol, -math.inf) < ENTRY_INTERVAL:
                continue
            signal = self.take(symbol, books, now)
            if signal and signal[1] == 'bid':
                buys.append((signal[0], symbol, ask.price, min(ask.volume, ORDER_SIZE, STOCK_LIMIT - position)))

        gross = sum(abs(p) for p in positions.values())
        for symbol, side, price, size in exits:
            self.execute(symbol, side, price, size, 'exit')
        for _, symbol, price, size in sorted(buys, reverse=True):
            size = min(size, GROSS_LIMIT - gross)
            if self.execute(symbol, 'bid', price, size, 'entry'):
                gross += size

        if now - self.last_log >= 10:
            LOG.info('mode=%s pnl=%s positions=%s candidates=%s exits=%s',
                     'trade' if self.trade else 'observe', pnl, positions, buys, exits)
            self.last_log = now
        if self.recorder:
            self.recorder.record_status()
            self.recorder.flush()

    def execute(self, symbol, side, price, size, reason):
        if not self.trade or size <= 0 or self.ex.get_outstanding_orders(symbol) or not self.message():
            return False
        if reason == 'entry':
            self.last_buy[symbol] = self.clock()
        result = self.ex.insert_order(symbol, price=price, volume=size, side=side, order_type='ioc')
        if self.recorder:
            self.recorder.record_order('insert', symbol, side, price, size, 'ioc',
                                       response=result, reason=reason)
        if result.success:
            LOG.info('%s %s IOC %s %d @ %s', reason, symbol, side, size, price)
        else:
            LOG.warning('%s insert rejected: %s', symbol, result.error_reason)
        return result.success


if __name__ == "__main__":
    try:
        main(TargetTurnover, log_file='target.log', tag='target')
    except KeyboardInterrupt:
        LOG.info("Stopped by user (exchange cancels our orders on disconnect).")
