import unittest
from types import SimpleNamespace

from comp_mm_hybrid import HybridMM, PROFILES, Quote, Sizing, STOCKS, outstanding_sizes, worst_case_exposure


class FakeExchange:
    def __init__(self):
        self.positions = {}
        self.orders = {"NBIS": {}, "AVGO": {}}
        self.submitted = []
        self.book = SimpleNamespace(
            bids=[SimpleNamespace(price=10., volume=10)],
            asks=[SimpleNamespace(price=10.25, volume=10)],
        )

    def get_positions(self):
        return self.positions.copy()

    def get_pnl(self):
        return 0.

    def get_outstanding_orders(self, symbol):
        return self.orders[symbol].copy()

    def get_last_price_book(self, symbol):
        return self.book

    def poll_new_trades(self, symbol):
        return []

    def insert_order(self, symbol, *, price, volume, side, order_type):
        order_id = len(self.submitted) + 1
        self.submitted.append((symbol, side, volume, order_type))
        if order_type == 'limit':
            self.orders[symbol][order_id] = SimpleNamespace(
                order_id=order_id, price=price, volume=volume, side=side,
            )
        return SimpleNamespace(success=True, order_id=order_id)

    def delete_order(self, symbol, *, order_id):
        del self.orders[symbol][order_id]
        return SimpleNamespace(success=True)


class InventoryHedgingTest(unittest.TestCase):
    def setUp(self):
        self.ex = FakeExchange()
        self.now = 0.
        self.bot = HybridMM(self.ex, {"NBIS": .25, "AVGO": .25}, trade=True, clock=lambda: self.now)
        self.bot.configure_hedging({"NBIS": ("AVGO", .5)}, position_limit=15)

    def step(self, elapsed=0., **kwargs):
        self.now += elapsed
        self.bot.step(**kwargs)

    def hedge_orders(self):
        return [order for order in self.ex.submitted if order[0] == "AVGO"]

    def test_threshold_existing_position_and_partial_fill(self):
        self.ex.positions["NBIS"] = 12
        self.step()
        self.assertEqual(self.hedge_orders(), [])
        self.ex.positions.update(NBIS=13, AVGO=-1)
        self.step(.2)
        self.assertEqual(self.hedge_orders(), [("AVGO", "ask", 2, "limit")])
        order = next(iter(self.ex.orders["AVGO"].values()))
        order.volume -= 1
        self.ex.positions["AVGO"] -= 1
        self.step(.2)
        self.assertEqual(len(self.hedge_orders()), 1)
        self.assertEqual(self.ex.orders["AVGO"][order.order_id].volume, 1)

    def test_unwind_and_cancel_obsolete_orders(self):
        self.ex.positions.update(NBIS=24, AVGO=-4)
        self.step()
        self.assertEqual(self.hedge_orders()[-1], ("AVGO", "ask", 2, "limit"))
        self.ex.positions["NBIS"] = 8
        self.step(.2)
        self.assertFalse(self.ex.orders["AVGO"])
        self.step(.2)
        self.assertEqual(len(self.hedge_orders()), 1)
        self.step(1.)
        self.step(1.)
        self.assertEqual(self.hedge_orders()[-1], ("AVGO", "bid", 4, "limit"))

    def test_caps_and_reduce_only(self):
        self.ex.positions["NBIS"] = -34
        self.step()
        self.assertEqual(self.hedge_orders()[-1], ("AVGO", "bid", 5, "limit"))
        self.ex.orders["AVGO"].clear()
        self.ex.positions.update(NBIS=-50, AVGO=8)
        self.step(1.)
        self.step(1.)
        self.assertEqual(len(self.hedge_orders()), 1)
        self.bot.configure_hedging({"NBIS": ("AVGO", 1.)}, position_limit=10)
        self.ex.positions.update(NBIS=-24, AVGO=8)
        self.step(.2, reduce_only=True)
        self.assertEqual(len(self.hedge_orders()), 1)
        self.step(.2)
        self.assertEqual(self.hedge_orders()[-1], ("AVGO", "bid", 2, "limit"))

    def test_disabled_keeps_original_inventory_exit(self):
        self.bot.hedge_pairs.clear()
        self.ex.positions.update(NBIS=24, AVGO=-2)
        self.step()
        self.assertEqual(self.hedge_orders(), [("AVGO", "bid", 2, "limit")])

    def test_leader_makes_markets_until_trigger_and_after_unwind(self):
        self.ex.book.asks[0].price = 10.5
        for _ in range(7):
            self.step(.2)
        self.assertNotIn('AVGO', self.bot.hedge_symbols)
        self.assertTrue(self.ex.orders['AVGO'])
        self.ex.positions['NBIS'] = 13
        self.step(.2)
        self.assertIn('AVGO', self.bot.hedge_symbols)
        self.ex.positions.update(NBIS=10, AVGO=-2)
        self.step(.2)
        self.assertIn('AVGO', self.bot.hedge_armed)
        self.ex.positions['NBIS'] = 8
        self.step(.2)
        self.assertNotIn('AVGO', self.bot.hedge_armed)
        self.assertIn('AVGO', self.bot.hedge_symbols)
        self.ex.positions['AVGO'] = 0
        self.step(.2)
        self.assertNotIn('AVGO', self.bot.hedge_symbols)

    def test_reserve_for_hedge_and_reducing_order(self):
        self.bot.sizing = Sizing(max_gross=20, hedge_reserve=5)
        self.ex.positions['NBIS'] = 13
        maker = Quote('NBIS', 'bid', 10., 10, 'limit', 'maker')
        self.bot.reconcile([], [maker])
        self.assertFalse(self.ex.orders['NBIS'])
        self.assertEqual(self.bot.risk_rejections['hedge_reserve'], 1)
        hedge = Quote('AVGO', 'ask', 10.25, 3, 'limit', 'hedge')
        self.bot.messages.extend([self.now] * 9)
        self.bot.reconcile([], [hedge, maker], hedge_can_open=True)
        self.assertEqual(self.hedge_orders()[-1], ('AVGO', 'ask', 3, 'limit'))
        self.ex.positions['NBIS'] = 18
        reduction = Quote('NBIS', 'ask', 10.25, 5, 'limit', 'maker')
        self.bot.reconcile([], [hedge, reduction], hedge_can_open=True)
        self.assertEqual(self.ex.submitted[-1], ('NBIS', 'ask', 5, 'limit'))


class OrderSizingTest(unittest.TestCase):
    def setUp(self):
        self.ex = FakeExchange()
        self.now = 0.
        self.bot = HybridMM(self.ex, {"NBIS": .25, "AVGO": .25}, trade=True, clock=lambda: self.now)

    def test_size_responds_to_score_volatility_inventory_and_depth(self):
        size = lambda edge, vol, pos, side, depth: self.bot.order_size(edge, vol, pos, side, depth)[0]
        self.assertGreater(size(1.1, 0, 0, 'bid', 100), size(.5, 0, 0, 'bid', 100))
        self.assertGreater(size(1.1, 0, 0, 'bid', 100), size(1.1, 1, 0, 'bid', 100))
        self.assertGreater(size(1.1, 0, 6, 'ask', 100), size(1.1, 0, 6, 'bid', 100))
        self.assertEqual(size(1.1, 0, 0, 'bid', 1), 1)

    def test_ioc_uses_depth_and_rejection_logs_exchange_reason(self):
        self.bot.enable_taker = True
        self.bot.fair = lambda *args: 10.625
        self.ex.book.asks[0].volume = 4
        for i in range(6):
            self.now = i * .2
            self.bot.states['NBIS'].observe(self.ex.book, .25, self.now)
        quote, = [q for q in self.bot.candidates('NBIS', self.ex.book, {}, self.now)
                  if q.role == 'taker']
        self.assertEqual((quote.side, quote.size), ('bid', 4))
        self.ex.insert_order = lambda *args, **kwargs: SimpleNamespace(success=False, error_reason='test rejection')
        with self.assertLogs('hybrid', 'WARNING') as logs:
            self.bot.reconcile([], [quote])
        self.assertIn('size=4 error=test rejection', logs.output[-1])

    def test_six_symbols_share_budget_under_message_limit(self):
        symbols = STOCKS[:6]
        self.ex.orders = {s: {} for s in symbols}
        self.ex.book.asks[0].price = 10.5
        ticks = dict.fromkeys(symbols, .25)
        self.bot = HybridMM(self.ex, ticks, True, clock=lambda: self.now, sizing=Sizing(max_active=6))
        for i in range(6):
            self.now = i * .2
            self.bot.step()
        self.assertEqual(len({s for s, _, _, _ in self.ex.submitted}), 6)
        self.assertLessEqual(len(self.ex.submitted), 9)
        self.assertTrue(all(size >= 3 for _, _, size, _ in self.ex.submitted))
        self.now += 1
        self.bot.step()
        self.assertTrue(all(len(orders) == 2 for orders in self.ex.orders.values()))

    def test_outside_pending_orders_count_and_one_share_has_a_reason(self):
        self.ex.orders['OTHER'] = {50: SimpleNamespace(side='bid', volume=44)}
        self.bot.exposure_symbols = ('NBIS', 'AVGO', 'OTHER')
        quotes = [Quote('NBIS', side, price, 7, 'limit', 'maker')
                  for side, price in [('bid', 10.), ('ask', 10.25)]]
        self.bot.reconcile([], quotes)
        self.assertEqual(self.ex.submitted, [])
        self.assertIn('below_min_order_size size=1 gross_headroom',
                      self.bot.order_skips['NBIS', 'bid', 'maker'])
        self.ex.positions['NBIS'] = 1
        exit_quote = Quote('NBIS', 'ask', 10.25, 1, 'limit', 'exit')
        with self.assertLogs('hybrid', 'INFO') as logs:
            self.bot.reconcile([exit_quote], [])
        self.assertEqual(self.ex.submitted[-1], ('NBIS', 'ask', 1, 'limit'))
        self.assertIn('remaining_inventory', logs.output[-1])

    def test_retains_small_reprice_and_unwinds_on_flatten(self):
        quote = Quote('NBIS', 'bid', 10., 5, 'limit', 'maker')
        self.bot.reconcile([], [quote])
        self.ex.book.asks[0].price = 10.5
        self.bot.reconcile([], [Quote('NBIS', 'bid', 10.25, 4, 'limit', 'maker')])
        self.assertEqual(len(self.ex.submitted), 1)
        self.assertEqual(len(self.ex.orders['NBIS']), 1)
        self.ex.positions['NBIS'] = 4
        self.bot.step(flatten=True)
        self.assertFalse(self.ex.orders['NBIS'])
        self.now += .2
        self.bot.step(flatten=True)
        self.assertEqual(self.ex.submitted[-1], ('NBIS', 'ask', 4, 'ioc'))

    def test_pending_cancel_and_partial_fill_at_limit(self):
        self.ex.positions['NBIS'] = 10
        self.bot.reconcile([], [Quote('NBIS', 'bid', 10., 10, 'limit', 'maker')])
        order = next(iter(self.ex.orders['NBIS'].values()))
        self.assertEqual(order.volume, 5)

        def cancel_with_partial_fill(symbol, *, order_id):
            if order.volume == 5:
                order.volume -= 2
                self.ex.positions[symbol] += 2
            return SimpleNamespace(success=True)  # Still visible in outstanding orders.

        self.ex.delete_order = cancel_with_partial_fill
        replacement = Quote('NBIS', 'bid', 9.5, 10, 'limit', 'maker')
        self.bot.reconcile([], [replacement])
        self.assertEqual(len(self.ex.submitted), 1)
        self.assertEqual(self.ex.positions['NBIS'] + order.volume, 15)
        self.bot.reconcile([], [replacement])
        self.assertEqual(len(self.ex.submitted), 1)
        self.ex.orders['NBIS'].clear()
        self.bot.reconcile([], [replacement])
        self.assertEqual(self.ex.submitted[-1], ('NBIS', 'bid', 3, 'limit'))

    def test_profile_limits_after_orders_and_partial_fills(self):
        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                ex = FakeExchange()
                symbols = STOCKS[:6]
                ex.orders = {s: {} for s in symbols}
                ex.book.asks[0].price = 10.5
                bot = HybridMM(ex, dict.fromkeys(symbols, .25), True, clock=lambda: self.now, sizing=profile)
                for i in range(30):
                    self.now = i * .2
                    bot.step()
                    for symbol, orders in ex.orders.items():
                        for oid, order in list(orders.items()):
                            if (i + oid) % 5 == 0:
                                ex.positions[symbol] = ex.positions.get(symbol, 0) + (1 if order.side == 'bid' else -1)
                                order.volume -= 1
                                if not order.volume:
                                    del orders[oid]
                    risk = worst_case_exposure(ex.positions, outstanding_sizes(ex.orders))
                    self.assertLessEqual(max(risk.values()), profile.position_limit)
                    self.assertLessEqual(sum(risk.values()), profile.max_gross)

    def test_fill_metrics_and_hedge_execution_cost(self):
        self.bot.configure_hedging({'NBIS': ('AVGO', .5)}, 15)
        self.ex.positions['NBIS'] = 13
        self.bot.step()
        oid = next(iter(self.ex.orders['AVGO']))
        fill = SimpleNamespace(order_id=oid, side='ask', price=10.25, volume=1)
        self.ex.poll_new_trades = lambda symbol: [fill] if symbol == 'AVGO' else []
        self.now = .2
        self.bot.step()
        self.ex.poll_new_trades = lambda symbol: []
        self.now = 1.2
        self.bot.step()
        with self.assertLogs('hybrid', 'INFO') as logs:
            self.bot.log_stats(self.now, .6)
        self.assertIn("filled={'hedge': 1}", logs.output[-1])
        self.assertIn('hedge_cost_vs_submit_mid=-0.125', logs.output[-1])
        self.assertIn("markout_ticks={'hedge': 0.5}", logs.output[-1])
        self.assertIn('pnl_per_min=30.0', logs.output[-1])


if __name__ == '__main__':
    unittest.main()
