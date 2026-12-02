"""Offline-only comparison. Run with the workspace on PYTHONPATH."""
import argparse
from collections import defaultdict, deque
import importlib
import json
import logging
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import trade_23_sim as sim


def receive_clock(session, books, ticks):
    """Use recorder arrival times as a delayed-feed execution proxy."""
    def clocks(path, field, valid=None):
        frame = pd.read_csv(path)
        if valid is not None:
            frame = frame[valid(frame)]
        frame = frame.assign(event=pd.to_datetime(frame[field], format="ISO8601", utc=True))
        frame = frame.sort_values("event", kind="stable")
        return pd.to_datetime(frame.recv_ts, format="ISO8601", utc=True).astype("int64").to_numpy() / 1e9

    arrivals = clocks(books, "book_ts", lambda f: f.ask1_px > f.bid1_px)
    session.books = sorted(zip(arrivals, (book for _, book in session.books)), key=lambda x: x[0])
    if session.ticks:
        arrivals = clocks(ticks, "trade_ts")
        session.ticks = sorted(zip(arrivals, (tick for _, tick in session.ticks)), key=lambda x: x[0])
    session.start, session.end = session.books[0][0], session.books[-1][0]


class MetricsExchange(sim.FakeExchange):
    def __init__(self, session, impact):
        super().__init__(session)
        self.impact = impact
        self.accepted = defaultdict(int)
        self.closed_lots = self.hold_seconds = 0
        self.lots = defaultdict(deque)

    def insert_order(self, iid, *, price, volume, side, order_type="limit"):
        response = super().insert_order(iid, price=price, volume=volume, side=side, order_type=order_type)
        if response.success:
            self.accepted[order_type] += volume
        return response

    def _fill(self, order, volume, price):
        # _match_* is called during advance_to, before the loop clock changes.
        self.now = self.event_now
        super()._fill(order, volume, price)
        left = volume
        lots = self.lots[order.instrument_id]
        while left and lots and lots[0][0] != order.side:
            side, qty, opened = lots.popleft()
            closed = min(left, qty)
            self.closed_lots += closed
            self.hold_seconds += closed * max(0., self.now - opened)
            left -= closed
            if qty > closed:
                lots.appendleft((side, qty - closed, opened))
        if left:
            lots.append((order.side, left, self.now))

    def _match_book(self, book):
        self.event_now = self.s.books[self.ib-1][0]
        return super()._match_book(book)

    def _match_tick(self, tick):
        self.event_now = self.s.ticks[self.it-1][0]
        return super()._match_tick(tick)

    def advance_to(self, t):
        super().advance_to(t)
        self.event_now = t


def replay(session, model, name, module, config, impact, received, competition=False):
    mod = importlib.import_module(module)
    ex = MetricsExchange(session, impact)
    clock = [session.start + 1.]
    ex.advance_to(clock[0])
    bot = getattr(mod, "Trade" + module.split("_")[1])(
        ex, mod.ModelBank(str(model), config, loop_dt=.2), config, clock=lambda: clock[0], record=False)
    end = session.end
    if competition:
        bot.end_at = clock[0] + 1800
        end = bot.end_at
    peak = drawdown = max_lots = max_notional = 0.
    while clock[0] < end:
        ex.advance_to(clock[0])
        bot.step()
        mids = ex.mids()
        pnl = ex.get_pnl(mids)
        if np.isfinite(pnl):
            peak = max(peak, pnl)
            drawdown = max(drawdown, peak - pnl)
        risk = {}
        for s, q in ex.pos.items():
            by_side = {side: sum(o.volume for o in ex.orders[s].values() if o.side == side)
                       for side in ("bid", "ask")}
            risk[s] = max(q + by_side["bid"], -q + by_side["ask"])
        max_lots = max(max_lots, max(risk.values(), default=0))
        max_notional = max(max_notional, sum(q * mids.get(s, 0) for s, q in risk.items()))
        phases = bot.c["phases"]
        clock[0] = mod.next_wake(clock[0], phases) if phases else clock[0] + .2
    mids = ex.mids()
    per = {s: ex.cash[s] + ex.pos[s] * mids.get(s, ex.last_trade.get(s, 0.)) for s in ex.instr}
    return dict(session=session.name, variant=name, impact=impact, receive_clock=received,
                minutes=(end-session.start)/60, pnl=sum(per.values()), per=per, dd=drawdown,
                filled=sum(ex.traded.values()), submitted=sum(ex.accepted.values()), markout=bot.stats["mk"],
                hold_seconds=ex.hold_seconds, closed_lots=ex.closed_lots, max_lots=max_lots,
                max_notional=max_notional, impact_cost=ex.impact_cost,
                end_pos={s: q for s, q in ex.pos.items() if q})


def run(job):
    (books, ticks), model, variants, received, competition = job
    session = sim.ReplaySession(books, ticks)
    if received:
        receive_clock(session, books, ticks)
    if competition and session.end - session.start < 1801:
        return []
    return [replay(session, model, name, module, config, impact, received, competition)
            for name, module, config, impact in variants]


def variants(suite):
    if suite == "baseline":
        return [(name, mod, cfg, .5) for name, mod, cfg in [
            ("03", "trade_03", {}), ("04", "trade_04", {}),
            ("05_15", "trade_05", {"single_lots": 15})]]
    if suite in {"test", "test-receive", "competition"}:
        impacts = (.5,) if suite == "competition" else (0., .5, 1.)
        return [(name, mod, cfg, impact) for impact in impacts
                for name, mod, cfg in (("original", "trade_05", {}), ("edit", "trade_05_edit", {}))]
    cases = {"original": ("trade_05", {}), "edit": ("trade_05_edit", {}),
             "fast": ("trade_05_edit", {"slow": False}),
             "slow": ("trade_05_edit", {"fast": False}),
             "ridge": ("trade_05_edit", {"use_trees": False}),
             "fixed-clock": ("trade_05_edit", {"phases": None, "bold": False}),
             "short-pauses": ("trade_05_edit", {"lock_pause_s": 60., "drawdown_pause_s": 60.})}
    cases.update({f"hold-{n}": ("trade_05_edit", {"max_hold_s": float(n)}) for n in (15, 30, 120)})
    cases.update({f"lots-{n}": ("trade_05_edit", {"single_lots": n}) for n in (15, 20, 30)})
    return [(name, mod, cfg, .5) for name, (mod, cfg) in cases.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("baseline", "validation", "test", "test-receive", "competition"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--session", help="Replay a single eligible session by recording name")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    root = Path(__file__).resolve().parent
    model = root / ("trade_23_model.json" if args.suite == "baseline" else "trade_23_model_2100.json")
    sessions = sim.find_sessions()
    if args.suite != "baseline":
        trained = json.loads(model.read_text(encoding="utf-8"))["meta"]["sessions"]
        boundary = "20261128_234105"
        def eligible(pair):
            name = Path(pair[0]).stem[6:]
            return name > max(trained) and ((name < boundary) == (args.suite == "validation"))
        sessions = [pair for pair in sessions if eligible(pair)]
    if args.session:
        sessions = [pair for pair in sessions if Path(pair[0]).stem[6:] == args.session]
    if not sessions:
        parser.error("no eligible recordings")
    cases = variants(args.suite)
    batches = [[case] for case in cases] if args.session else [cases]
    jobs = [(pair, model, batch, args.suite == "test-receive", args.suite == "competition")
            for pair in sessions for batch in batches]
    with Pool(args.workers, initializer=logging.disable, initargs=(logging.CRITICAL,)) as pool:
        with args.output.open("x", encoding="utf-8") as stream:
            for rows in pool.imap_unordered(run, jobs):
                if not rows:
                    continue
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(rows[0]["session"], flush=True)


if __name__ == "__main__":
    main()
