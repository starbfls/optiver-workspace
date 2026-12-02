"""Offline execution regressions using the replay exchange only."""
from types import SimpleNamespace
import unittest

from trade_05_edit import CONFIG, DEFAULT_MODEL, ModelBank, RateLimiter, Trade05, next_wake
from trade_23_sim import Book, FakeExchange, PV, _Resp


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        self.now = 1.
        self.exchange = FakeExchange(SimpleNamespace(instruments=["AMD", "MU"], start=0.))
        self.exchange.book = {
            s: Book(1., s, [PV(99.9, 100)], [PV(100.1, 100)]) for s in self.exchange.instr
        }
        self.bot = Trade05(self.exchange, ModelBank(DEFAULT_MODEL, {}), {},
                           clock=lambda: self.now, record=False)
        self.bot.last_mid = {"AMD": 100., "MU": 100.}

    def test_failed_cancel_and_delayed_ack_block_self_cross(self):
        response = self.exchange.insert_order("AMD", price=100., volume=5, side="ask")
        for reply in (_Resp(False, err="rejected"), _Resp(True)):
            self.exchange.delete_order = lambda *args, **kwargs: reply
            orders = self.exchange.get_outstanding_orders("AMD")
            self.assertFalse(self.bot._ioc("AMD", "bid", 100., 5, "take", "test", orders, 0))
            self.assertIn(response.order_id, orders)
            self.assertIn(response.order_id, self.exchange.orders["AMD"])
        self.assertEqual(self.exchange.n_msgs, 1)

    def test_confirmed_cancel_waits_one_cycle(self):
        response = self.exchange.insert_order("AMD", price=100., volume=5, side="ask")
        self.assertFalse(self.bot._ioc("AMD", "bid", 100.1, 5, "take", "test",
                                       self.exchange.get_outstanding_orders("AMD"), 0))
        self.assertNotIn(response.order_id, self.exchange.orders["AMD"])
        self.assertFalse(self.bot._insert("AMD", "bid", 100.1, 5, "ioc", "take", "same cycle"))
        self.bot.blocked_symbols.clear()
        self.assertTrue(self.bot._insert("AMD", "bid", 100.1, 5, "ioc", "take", "next cycle").success)

    def test_pending_ioc_reserves_exposure_and_40_is_total_slow_limit(self):
        self.exchange.pos["AMD"] = 35
        self.exchange.insert_order = lambda *args, **kwargs: _Resp(True, oid=100)
        self.assertEqual(self.bot._max_pos("AMD"), 20)
        self.assertEqual(self.bot._position_limit("AMD"), 40)
        self.assertTrue(self.bot._insert("AMD", "bid", 100.1, 12, "ioc", "take", "test").success)
        self.assertEqual(self.bot.submitted[100][2], 5)
        self.assertFalse(self.bot._insert("AMD", "bid", 100.1, 1, "ioc", "take", "test"))

    def test_duplicate_and_gross_cap(self):
        self.bot.c["max_gross_notional"] = 1001.
        self.assertTrue(self.bot._insert("AMD", "bid", 100., 10, "limit", "quote", "test").success)
        self.assertFalse(self.bot._insert("AMD", "bid", 99.9, 1, "limit", "quote", "test"))
        self.assertFalse(self.bot._insert("MU", "bid", 100., 1, "limit", "quote", "test"))
        self.assertTrue(self.bot._insert("AMD", "ask", 100.1, 10, "limit", "quote", "both sides").success)

    def test_inventory_opt_in_and_nonzero_recovery(self):
        self.exchange.pos["AMD"] = 42
        with self.assertRaisesRegex(RuntimeError, "--resume-inventory"):
            self.bot.adopt_inventory(False)
        self.bot.adopt_inventory(True)
        self.bot.step()
        self.assertTrue(self.bot.recover)
        self.assertLess(self.exchange.pos["AMD"], 42)
        self.now += 1.
        self.bot.step()
        self.assertFalse(self.bot.recover)
        self.assertGreater(self.exchange.pos["AMD"], 0)

    def test_safe_adopted_inventory_sets_entry_and_pnl_baseline(self):
        self.exchange.pos["AMD"] = 10
        self.exchange.cash["AMD"] = -995.
        self.bot.adopt_inventory(True)
        self.bot.step()
        self.assertTrue(self.bot.can_add)
        self.assertFalse(self.bot.recover)
        self.assertEqual(self.bot.start_pnl, 5.)
        self.assertEqual(self.bot.entry_px["AMD"], 100.)

    def test_inherited_order_quarantine_covers_partial_fill(self):
        response = self.exchange.insert_order("AMD", price=100., volume=5, side="bid")
        order = self.exchange.orders["AMD"][response.order_id]
        delete = self.exchange.delete_order
        def delayed(*args, **kwargs):
            if order.volume == 5:
                self.exchange._fill(order, 2, order.price)
            return _Resp(True)
        self.exchange.delete_order = delayed
        self.bot.adopt_inventory(True)
        self.bot.step()
        self.assertEqual(order.volume, 3)
        self.assertFalse(self.bot.can_add)
        self.assertNotIn(order.order_id, self.bot.order_kind)
        self.exchange.delete_order = delete
        self.bot.step()
        self.assertFalse(self.bot.can_add)
        self.now += .25
        self.bot.step()
        self.assertTrue(self.bot.can_add)
        self.assertEqual(self.exchange.pos["AMD"], 2)

    def test_invalid_pnl_stale_book_and_disconnect(self):
        self.exchange.get_pnl = lambda **_: float("nan")
        self.bot.step()
        self.assertFalse(self.bot.can_add)
        order = self.exchange.insert_order("AMD", price=100., volume=5, side="bid")
        self.now += 6.
        self.bot.step()
        self.assertNotIn(order.order_id, self.exchange.orders["AMD"])
        messages = self.exchange.n_msgs
        self.exchange.is_connected = lambda: False
        with self.assertRaises(ConnectionError):
            self.bot.step()
        self.assertEqual(self.exchange.n_msgs, messages)

    def test_message_window_and_minimum_sleep(self):
        limiter = RateLimiter(CONFIG["msg_per_sec"], lambda: self.now)
        for _ in range(15):
            self.assertTrue(limiter.take())
        self.assertFalse(limiter.take())
        self.now += 1.
        self.assertTrue(limiter.take())
        for now in (0., .012, .25, .512, .75, .999):
            self.assertGreaterEqual(next_wake(now, CONFIG["phases"]) - now, .2 - 1e-9)


if __name__ == "__main__":
    unittest.main()
