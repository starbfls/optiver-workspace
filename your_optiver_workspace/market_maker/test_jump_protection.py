"""
Offline tests for mm_bot_jump_protection.py. Never connects to the exchange.

Run:  /opt/venv/bin/python test_jump_protection.py -v
"""

import logging
import unittest
from types import SimpleNamespace as NS

import mm_bot_jump_protection as jp

logging.basicConfig(level=logging.CRITICAL)
TICK = 0.1


def book(bid, ask, bid_vol=200, ask_vol=200, depth=3000):
    """Synthetic book: L1 volumes as given, then two deep levels (like the real books)."""
    bids = [NS(price=round(bid, 6), volume=bid_vol)] + [NS(price=round(bid - k * TICK, 6), volume=depth) for k in (1, 2)]
    asks = [NS(price=round(ask, 6), volume=ask_vol)] + [NS(price=round(ask + k * TICK, 6), volume=depth) for k in (1, 2)]
    return NS(bids=bids, asks=asks, timestamp=None)


class StrictFakeExchange:
    """Fake exchange that enforces the exchange rules and records every request.

    Fills: a resting order is filled in full when the book crosses its price (picked off),
    which is exactly the stale-quote adverse selection seen in the incident.
    """

    def __init__(self, books, positions=None, price_limit=None, price_change_limit=None):
        self.instr = {i: NS(instrument_id=i, tick_size=TICK, price_limit=price_limit,
                            price_change_limit=price_change_limit) for i in books}
        self.books = dict(books)
        self.pos = {i: 0 for i in books}
        self.pos.update(positions or {})
        self.cash = {i: 0.0 for i in books}
        self.orders = {i: {} for i in books}
        self.fills = {i: [] for i in books}
        self.last_trade = {i: (b.bids[0].price + b.asks[0].price) / 2 for i, b in books.items()}
        self.next_id = 1
        self.t = 0.0
        self.requests = []          # (t, kind, iid, side, price, volume)
        self.violations = []

    # -- simulation
    def set_book(self, iid, b):
        self.books[iid] = b
        for o in list(self.orders[iid].values()):
            crossed = (o.side == "bid" and b.asks and b.asks[0].price <= o.price + 1e-9) or \
                      (o.side == "ask" and b.bids and b.bids[0].price >= o.price - 1e-9)
            if crossed:
                s = 1 if o.side == "bid" else -1
                self.pos[iid] += s * o.volume
                self.cash[iid] -= s * o.volume * o.price
                self.fills[iid].append(NS(side=o.side, price=o.price, volume=o.volume))
                self.last_trade[iid] = o.price
                del self.orders[iid][o.order_id]
                if abs(self.pos[iid]) > 100:
                    self.violations.append(("position_limit", iid, self.pos[iid]))

    def pnl(self, iid):
        b = self.books[iid]
        return self.cash[iid] + self.pos[iid] * (b.bids[0].price + b.asks[0].price) / 2

    def _rate_check(self):
        recent = [r for r in self.requests if self.t - r[0] < 1.0]
        if len(recent) > 25:
            self.violations.append(("rate", self.t, len(recent)))

    # -- Exchange API
    def is_connected(self):
        return True

    def get_tradable_instruments(self):
        return dict(self.instr)

    def get_last_price_book(self, iid):
        return self.books[iid]

    def get_positions(self):
        return dict(self.pos)

    def get_outstanding_orders(self, iid):
        return dict(self.orders[iid])

    def poll_new_trades(self, iid):
        out, self.fills[iid] = self.fills[iid], []
        return out

    def poll_new_trade_ticks(self, iid):
        return []

    def get_pnl(self):
        return sum(self.pnl(i) for i in self.instr)

    def insert_order(self, iid, *, price, volume, side, order_type="limit"):
        self.requests.append((self.t, "insert", iid, side, price, volume))
        self._rate_check()
        inst = self.instr[iid]
        err = None
        if abs(price / TICK - round(price / TICK)) > 1e-6:
            err = "tick"
        elif not (0 <= price <= 1e6) or not (1 <= volume <= 1e5) or int(volume) != volume:
            err = "range"
        elif side not in ("bid", "ask") or order_type not in ("limit", "ioc"):
            err = "side/type"
        elif inst.price_limit and not (inst.price_limit.min <= price <= inst.price_limit.max):
            err = "price_limit"
        elif inst.price_change_limit and abs(price - self.last_trade[iid]) > inst.price_change_limit.absolute_change + 1e-9:
            err = "price_change_limit"
        else:
            b = self.books[iid]
            if (side == "bid" and price >= b.asks[0].price) or (side == "ask" and price <= b.bids[0].price):
                err = "crossing (test expects passive quotes only)"
            resting = sum(o.volume for o in self.orders[iid].values() if o.side == side)
            worst = self.pos[iid] + (resting + volume) * (1 if side == "bid" else -1)
            if abs(worst) > 100:
                err = "position_limit"
        if err:
            self.violations.append((err, iid, side, price, volume))
            return NS(success=False, order_id=None, error_reason=err)
        oid = self.next_id
        self.next_id += 1
        self.orders[iid][oid] = NS(order_id=oid, instrument_id=iid, price=price, volume=volume, side=side)
        return NS(success=True, order_id=oid, error_reason=None)

    def delete_order(self, iid, *, order_id):
        self.requests.append((self.t, "delete", iid, None, None, None))
        self._rate_check()
        ok = self.orders[iid].pop(order_id, None) is not None
        return NS(success=ok, error_reason=None if ok else "unknown order")

    def delete_orders(self, iid):
        self.requests.append((self.t, "delete_all", iid, None, None, None))
        self._rate_check()
        self.orders[iid].clear()


# ====================================================================== unit tests
class TestJumpDetector(unittest.TestCase):
    def test_noise_does_not_trigger(self):
        d = jp.JumpDetector()
        mid = 122.65
        for k in range(400):
            mid += TICK * (1 if k % 3 == 0 else -1) * (0.5 if k % 2 else 1)
            hit, _, _ = d.update(book(mid - 0.05, mid + 0.05), TICK, k * 0.25)
            self.assertFalse(hit, f"false jump at step {k}")

    def test_single_step_jump(self):
        d = jp.JumpDetector()
        d.update(book(122.6, 122.7), TICK, 0.0)
        hit, reason, size = d.update(book(130.4, 130.5), TICK, 0.25)
        self.assertTrue(hit)
        self.assertEqual(reason, "step")
        self.assertAlmostEqual(size, 78.0, places=6)

    def test_window_catches_staircase(self):
        d = jp.JumpDetector()
        hits = []
        for k in range(6):          # +2 ticks every 0.25 s: no single step >= 4
            m = 52.45 + 0.2 * k
            hits.append(d.update(book(m - 0.05, m + 0.05), TICK, k * 0.25)[:2])
        self.assertIn((True, "window"), hits)

    def test_wide_spread_and_one_sided(self):
        d = jp.JumpDetector()
        d.update(book(52.4, 52.5), TICK, 0.0)
        self.assertEqual(d.update(book(52.4, 52.9), TICK, 0.25)[1], "wide_spread")
        one_sided = NS(bids=[NS(price=52.4, volume=10)], asks=[])
        self.assertEqual(d.update(one_sided, TICK, 0.5)[:2], (True, "one_sided_or_crossed"))
        self.assertFalse(d.update(one_sided, TICK, 0.75)[0])     # only on the transition

    def test_resets_after_jump_and_catches_whipsaw(self):
        d = jp.JumpDetector()
        d.update(book(52.4, 52.5), TICK, 0.0)
        self.assertTrue(d.update(book(55.4, 55.5), TICK, 0.25)[0])
        self.assertFalse(d.update(book(55.4, 55.5), TICK, 0.5)[0])  # stable at new level
        self.assertTrue(d.update(book(52.6, 52.7), TICK, 0.75)[0])  # whipsaw back = new jump


class TestQuotes(unittest.TestCase):
    B = book(122.6, 122.7)

    def q(self, pos, mode="normal", net=0, imb=None, signal=0):
        return jp.desired_quotes(self.B, pos, TICK, 0.05, signal, mode, net, imb)

    def test_parameters(self):
        self.assertEqual((jp.QUOTE_SIZE, jp.SOFT_LIMIT, jp.SKEW_PER_LOT, jp.COOLDOWN_SECONDS),
                         (3, 20, 0.005, 3.0))

    def test_size_and_soft_limit(self):
        (bp, bv), (ap, av), _, _ = self.q(0)
        self.assertEqual((bv, av), (3, 3))
        self.assertEqual(self.q(19)[0][1], 1)
        self.assertEqual(self.q(20)[0][1], 0)
        self.assertEqual(self.q(-20)[1][1], 0)
        self.assertEqual(self.q(25)[0][1], 0)

    def test_skew(self):
        fv0, fv10 = self.q(0)[2], self.q(10)[2]
        self.assertAlmostEqual(fv0 - fv10, 0.05, places=9)

    def test_cooldown_flat_quotes_nothing(self):
        (_, bv), (_, av), _, _ = self.q(0, "cooldown")
        self.assertEqual((bv, av), (0, 0))

    def test_cooldown_allows_only_reducing_without_flip(self):
        (_, bv), (_, av), _, _ = self.q(-5, "cooldown")
        self.assertEqual((bv, av), (3, 0))
        (_, bv), (_, av), _, _ = self.q(-2, "cooldown")
        self.assertEqual((bv, av), (2, 0))
        (_, bv), (_, av), _, _ = self.q(7, "reduce_only")
        self.assertEqual((bv, av), (0, 3))

    def test_cooldown_reducing_quote_is_wider(self):
        normal_bid = self.q(-5)[0][0]
        cool_bid = self.q(-5, "cooldown")[0][0]
        self.assertLess(cool_bid, normal_bid + 1e-9)

    def test_extreme_imbalance(self):
        (_, bv), (_, av), _, f = self.q(0, imb=(0.95, 5000, 300))   # bids heavy: ask at risk
        self.assertEqual((bv, av), (3, 0))
        (_, bv), (_, av), _, _ = self.q(2, imb=(0.95, 5000, 300))   # long: ask reduces, capped
        self.assertEqual((bv, av), (3, 2))
        (_, bv), (_, av), _, _ = self.q(0, imb=(0.0, 100, 3000))    # thin bid side
        self.assertEqual((bv, av), (0, 3))

    def test_net_delta_guard(self):
        (_, bv), (_, av), _, _ = self.q(-3, net=-45)
        self.assertEqual(av, 0)
        self.assertEqual(bv, 3)
        (_, bv), _, _, _ = self.q(3, net=45)
        self.assertEqual(bv, 0)

    def test_quotes_never_cross(self):
        for pos in range(-20, 21):
            (bp, _), (ap, _), _, _ = self.q(pos)
            self.assertLess(bp, 122.7 + 1e-9)
            self.assertGreater(ap, 122.6 - 1e-9)


class TestConstraints(unittest.TestCase):
    inst = NS(tick_size=TICK, price_limit=None, price_change_limit=None)

    def test_grid_and_ranges(self):
        self.assertEqual(jp.constrain_order(self.inst, "bid", 122.649, 3, 122.65), (122.6, 3))
        self.assertEqual(jp.constrain_order(self.inst, "ask", 122.651, 3, 122.65), (122.7, 3))
        self.assertIsNone(jp.constrain_order(self.inst, "bid", 10.0, 0, 10))
        self.assertIsNone(jp.constrain_order(self.inst, "bid", 10.0, 100_001, 10))
        self.assertIsNone(jp.constrain_order(self.inst, "bid", 0.0, 1, 10))
        self.assertIsNone(jp.constrain_order(self.inst, "ask", 1_000_000.1, 1, 10))

    def test_price_limit(self):
        inst = NS(tick_size=TICK, price_limit=NS(min=50.0, max=55.0), price_change_limit=None)
        self.assertEqual(jp.constrain_order(inst, "bid", 56.0, 1, 54)[0], 55.0)   # moved down: safe
        self.assertIsNone(jp.constrain_order(inst, "bid", 49.9, 1, 54))
        self.assertEqual(jp.constrain_order(inst, "ask", 49.0, 1, 54)[0], 50.0)   # moved up: safe
        self.assertIsNone(jp.constrain_order(inst, "ask", 55.1, 1, 54))
        inst_dict = NS(tick_size=TICK, price_limit={"min": 50.0, "max": None}, price_change_limit=None)
        self.assertIsNone(jp.constrain_order(inst_dict, "bid", 49.0, 1, 54))

    def test_price_change_limit(self):
        inst = NS(tick_size=TICK, price_limit=None,
                  price_change_limit=NS(absolute_change=1.0, relative_change=None))
        self.assertIsNone(jp.constrain_order(inst, "bid", 120.0, 1, 122.65))
        self.assertEqual(jp.constrain_order(inst, "ask", 125.0, 1, 122.65), None)
        self.assertEqual(jp.constrain_order(inst, "bid", 122.0, 1, 122.65), (122.0, 1))


class TestRateLimiter(unittest.TestCase):
    def test_reserve_kept_for_priority(self):
        t = {"now": 0.0}
        lim = jp.RateLimiter(14, 4, clock=lambda: t["now"])
        self.assertEqual(sum(lim.take() for _ in range(20)), 10)
        self.assertEqual(sum(lim.take(priority=True) for _ in range(20)), 4)
        t["now"] = 1.01
        self.assertTrue(lim.take())


# ====================================================================== incident replay
class TestIncident(unittest.TestCase):
    """Re-create 14:04:38: NVDA 122.65 -> 130.45 and SNDK whipsaw 52.45 -> 55.45."""

    def setUp(self):
        self.books = {"NVDA": book(122.6, 122.7), "SNDK": book(52.4, 52.5), "AMD": book(177.0, 177.1)}

    def make(self, positions=None, **kw):
        ex = StrictFakeExchange(self.books, positions, **kw)
        clock = {"t": 0.0}
        bot = jp.JumpProtectedMM(ex, clock=lambda: clock["t"])
        bot.last_status = 1e18

        def run_until(t_end, schedule=()):
            sched = sorted(schedule)
            while clock["t"] < t_end - 1e-9:
                clock["t"] = round(clock["t"] + 0.25, 6)
                ex.t = clock["t"]
                while sched and sched[0][0] <= clock["t"] + 1e-9:
                    _, iid, b = sched.pop(0)
                    ex.set_book(iid, b)
                bot.step()
        return ex, bot, clock, run_until

    def jump_schedule(self, t0):
        return [(t0, "NVDA", book(130.4, 130.5)), (t0, "SNDK", book(55.2, 55.7)),
                (t0 + 0.5, "SNDK", book(52.6, 52.7)), (t0 + 1.25, "SNDK", book(55.8, 55.9)),
                (t0 + 2.0, "SNDK", book(55.4, 55.5))]

    def test_cancels_first_no_risk_inserts_in_cooldown(self):
        ex, bot, clock, run_until = self.make()
        run_until(5.0)
        self.assertTrue(ex.orders["NVDA"] and ex.orders["SNDK"], "should be quoting before the jump")
        n_before = len(ex.requests)
        run_until(5.25, [(5.25, "NVDA", book(130.4, 130.5))])
        first = [r for r in ex.requests[n_before:] if r[2] in ("NVDA", "SNDK")]
        self.assertTrue(first and first[0][1].startswith("delete"), first[:3])
        self.assertEqual(ex.orders["SNDK"], {}, "linked SNDK quotes must be pulled too")
        pos_after_jump = dict(ex.pos)
        run_until(8.0, self.jump_schedule(5.5)[1:])
        for t, kind, iid, side, _, _ in ex.requests:
            if kind == "insert" and iid in ("NVDA", "SNDK") and 5.25 <= t < 8.0:
                p = pos_after_jump[iid]
                self.assertTrue(jp.reduces(side, p), f"risk-increasing insert during cooldown {iid} {side} t={t}")
        self.assertEqual(ex.violations, [])

    def test_reducing_order_allowed_during_cooldown(self):
        ex, bot, clock, run_until = self.make(positions={"NVDA": -5})
        run_until(2.0)
        run_until(2.25, [(2.25, "NVDA", book(130.4, 130.5))])
        run_until(3.5)
        self.assertEqual(bot.risk["NVDA"].mode(clock["t"]), "cooldown")
        sides = {o.side for o in ex.orders["NVDA"].values()}
        self.assertEqual(sides, {"bid"}, "short NVDA: only the buy-back bid may rest during cooldown")
        self.assertTrue(all(o.volume <= 5 for o in ex.orders["NVDA"].values()))

    def test_cooldown_expires(self):
        ex, bot, clock, run_until = self.make()
        run_until(1.0)
        run_until(1.25, [(1.25, "NVDA", book(123.1, 123.2))])   # 5-tick jump, small loss
        self.assertEqual(bot.risk["NVDA"].mode(4.0), "cooldown")
        run_until(5.0)
        self.assertEqual(bot.risk["NVDA"].mode(clock["t"]), "normal")
        self.assertEqual({o.side for o in ex.orders["NVDA"].values()}, {"bid", "ask"})

    def test_big_instrument_loss_triggers_reduce_only(self):
        ex, bot, clock, run_until = self.make()
        run_until(1.0)
        run_until(1.25, [(1.25, "NVDA", book(130.4, 130.5))])   # stale ask picked off: ~ -23
        self.assertLess(ex.pos["NVDA"], 0)
        run_until(10.0)
        self.assertEqual(bot.risk["NVDA"].mode(clock["t"]), "reduce_only")
        self.assertTrue(all(o.side == "bid" for o in ex.orders["NVDA"].values()))

    def test_priority_cancel_when_budget_exhausted(self):
        ex, bot, clock, run_until = self.make()
        run_until(2.0)
        while bot.limiter.take():          # burn the whole normal budget
            pass
        ex.t = clock["t"] = 2.25
        ex.set_book("NVDA", book(130.4, 130.5))
        bot.step()
        p = ex.pos["NVDA"]
        self.assertTrue(all(jp.reduces(o.side, p) for o in ex.orders["NVDA"].values()),
                        "only inventory-reducing NVDA orders may survive")
        self.assertEqual(ex.orders["SNDK"], {}, "flat linked SNDK: everything pulled")
        self.assertGreater(bot.stats["risk_cancels"], 0)

    def test_limits_hold_over_long_random_walk(self):
        import random
        rnd = random.Random(7)
        ex, bot, clock, run_until = self.make(price_limit=None)
        mids = {i: (b.bids[0].price + b.asks[0].price) / 2 for i, b in self.books.items()}
        for k in range(1200):
            sched = []
            for iid in mids:
                mids[iid] += TICK * rnd.choice((-1, 0, 0, 1)) + (TICK * rnd.choice((-40, 40)) if rnd.random() < 0.003 else 0)
                m = round(round(mids[iid] / 0.05) * 0.05, 6)
                bid = jp.round_down(m - 0.01, TICK)
                sched.append((clock["t"] + 0.25, iid, book(bid, round(bid + TICK, 6), rnd.randint(1, 400), rnd.randint(1, 400))))
            run_until(clock["t"] + 0.25, sched)
            for iid in mids:
                resting = {s: sum(o.volume for o in ex.orders[iid].values() if o.side == s) for s in ("bid", "ask")}
                self.assertLessEqual(ex.pos[iid] + resting["bid"], jp.SOFT_LIMIT)
                self.assertGreaterEqual(ex.pos[iid] - resting["ask"], -jp.SOFT_LIMIT)
        self.assertEqual(ex.violations, [])

    def test_exchange_price_limits_respected(self):
        limit = NS(min=50.0, max=60.0)
        ex, bot, clock, run_until = self.make(price_limit=limit,
                                              price_change_limit=NS(absolute_change=5.0, relative_change=None))
        run_until(3.0)
        self.assertEqual(ex.violations, [])
        for t, kind, iid, side, px, vol in ex.requests:
            if kind == "insert":
                self.assertTrue(50.0 <= px <= 60.0)


if __name__ == "__main__":
    unittest.main()
