"""
Trade out of all positions with IOC orders, but with a bounded price
(at most MAX_TICKS worse than the best price), unlike the notebook version
that uses 0.10 / 100000 and can sweep the whole book.

Run:   /opt/venv/bin/python flatten.py
"""

import time

from optibook.synchronous_client import Exchange

MAX_TICKS = 5      # how many ticks through the touch we are willing to pay
ROUNDS = 5         # repeat a few times; the book may not have enough volume at once

exchange = Exchange()
exchange.connect()
time.sleep(1.0)
instruments = exchange.get_instruments()

for r in range(ROUNDS):
    positions = exchange.get_positions()
    open_pos = {k: v for k, v in positions.items() if v}
    print(f"round {r}: {open_pos or 'flat'}  PnL {exchange.get_pnl():.2f}")
    if not open_pos:
        break
    for iid, pos in open_pos.items():
        tick = instruments[iid].tick_size
        book = exchange.get_last_price_book(iid)
        exchange.delete_orders(iid)
        if pos > 0 and book and book.bids:
            px = round(book.bids[0].price - MAX_TICKS * tick, 6)
            resp = exchange.insert_order(iid, price=px, volume=pos, side="ask", order_type="ioc")
        elif pos < 0 and book and book.asks:
            px = round(book.asks[0].price + MAX_TICKS * tick, 6)
            resp = exchange.insert_order(iid, price=px, volume=-pos, side="bid", order_type="ioc")
        else:
            print(f"  {iid}: no book on the needed side, skipped")
            continue
        print(f"  {iid}: {'sell' if pos > 0 else 'buy'} {abs(pos)} limit {px} -> {resp.success} {resp.error_reason or ''}")
        time.sleep(0.1)
    time.sleep(1.0)

print("final positions:", exchange.get_positions())
