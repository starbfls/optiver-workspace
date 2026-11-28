"""
Offline replay: mm_bot_adaptive.py (unmodified) vs mm_bot_jump_protection.py on recorded
books/trades (research/data). Never connects to the exchange; safe next to a live bot.

Fill model = replay_backtest.FakeExchange (resting order fills when a later public trade goes
strictly through it, or when the book crosses it = picked off). PnL marked at mid.
"jump PnL" = mark-to-mid PnL change in [t-1s, t+10s] around every >= 4-tick mid step in the data.

Usage: /opt/venv/bin/python replay_jump_protection.py [--file 20261128_114043] [--minutes 30]
"""

import argparse
import glob
import importlib
import logging
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

import replay_backtest as rb
import mm_bot_jump_protection as jp

STEP = 0.25


class ReplayExchange(rb.FakeExchange):
    def __init__(self, books, ticks, t_end):
        super().__init__(books, ticks)
        self.t_end = t_end
        self.max_abs_pos = {i: 0 for i in self.instr}
        self.marks = []          # (t, {iid: mark})

    def connect(self):
        pass

    def is_connected(self):
        return self.t < self.t_end

    def delete_orders(self, iid):
        self.orders[iid].clear()

    def get_pnl(self, valuations=None):
        return self.mark()

    def advance(self, t):
        super().advance(t)
        for i, p in self.pos.items():
            self.max_abs_pos[i] = max(self.max_abs_pos[i], abs(p))
        self.marks.append((t, self.mark_by()))


def jump_times(books, tick=0.1, threshold=4):
    out = []
    for iid, g in books.groupby("instrument"):
        g = g.dropna(subset=["bid1_px", "ask1_px"])
        mid = ((g.bid1_px + g.ask1_px) / 2).values
        step = np.abs(np.diff(mid)) / tick
        out += [(g.t.values[k + 1], iid) for k in np.nonzero(step >= threshold)[0]]
    return out


def jump_pnl(ex, jumps):
    ts = np.array([t for t, _ in ex.marks])
    total = 0.0
    by = {}
    for t, iid in jumps:
        a, b = np.searchsorted(ts, t - 1.0), min(np.searchsorted(ts, t + 10.0), len(ts) - 1)
        if a >= len(ts) or b <= a:
            continue
        d = ex.marks[b][1][iid] - ex.marks[a][1][iid]
        by[iid] = by.get(iid, 0.0) + d
        total += d
    return total, by


def run_adaptive(books, ticks, t0, t1):
    """Run the ORIGINAL mm_bot_adaptive.main() against the fake exchange with a fake clock."""
    here = os.getcwd()
    os.chdir(tempfile.mkdtemp())          # its import-time FileHandler must not touch real logs
    try:
        mod = importlib.import_module("mm_bot_adaptive")
    finally:
        os.chdir(here)
    mod.log.setLevel(logging.WARNING)
    ex = ReplayExchange(books, ticks, t1)
    clock = {"t": t0}
    ex.advance(t0)

    def sleep(dt):
        clock["t"] += max(dt, STEP) if dt >= 0.2 else dt
        ex.advance(clock["t"])
    mod.time = SimpleNamespace(monotonic=lambda: clock["t"], sleep=sleep, time=lambda: clock["t"])
    import optibook.synchronous_client as sc
    saved = sc.Exchange
    sc.Exchange = lambda *a, **k: ex
    try:
        mod.main()
    finally:
        sc.Exchange = saved
    return ex


def run_jp(books, ticks, t0, t1, overrides=None):
    saved = {k: getattr(jp, k) for k in (overrides or {})}
    for k, v in (overrides or {}).items():
        setattr(jp, k, v)
    try:
        ex = ReplayExchange(books, ticks, t1)
        clock = {"t": t0}
        ex.advance(t0)
        bot = jp.JumpProtectedMM(ex, clock=lambda: clock["t"])
        bot.last_status = 1e18
        while bot.step():
            clock["t"] += STEP
            ex.advance(clock["t"])
        return ex, bot.stats
    finally:
        for k, v in saved.items():
            setattr(jp, k, v)


def report(label, ex, jumps, stats=None):
    jtot, jby = jump_pnl(ex, jumps)
    by = ex.mark_by()
    print(f"{label:34} PnL {ex.mark():+8.1f} | jump-window PnL {jtot:+8.1f} | ex-jump {ex.mark() - jtot:+7.1f}"
          f" | passive fills {ex.n_fills['passive']:4d} ({ex.volume['passive']:5d} lots)"
          f" | max|pos| {max(ex.max_abs_pos.values()):3d}")
    print(f"{'':34} NVDA {by.get('NVDA', 0):+7.1f} SNDK {by.get('SNDK', 0):+7.1f} | per-instr max|pos| "
          + " ".join(f"{k}:{v}" for k, v in sorted(ex.max_abs_pos.items()))
          + (f" | jumps {stats['jumps']} risk_cancels {stats['risk_cancels']} budget_blocked {stats['budget_blocked']}"
             if stats else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", action="append", help="session stamp(s); default: all large book files")
    ap.add_argument("--minutes", type=float, default=1e9)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
    logging.getLogger("mm_jp").setLevel(logging.ERROR)
    stamps = args.file or [os.path.basename(p)[6:-4] for p in sorted(glob.glob(os.path.join(rb.DATA, "books_*.csv")))
                           if os.path.getsize(p) > 1_000_000]
    no_protect = dict(JUMP_STEP_TICKS=1e9, JUMP_WINDOW_TICKS=1e9, WIDE_SPREAD_TICKS=1e9, EXTREME_IMBALANCE=2.0,
                      THIN_DEPTH=0, INSTR_LOSS_LIMIT=1e9, NET_DELTA_LIMIT=10**9)
    for stamp in stamps:
        books, ticks, t0, t1 = rb.load(stamp, args.minutes, 0)
        t1 = min(t1, books.t.max())
        jumps = [(t, i) for t, i in jump_times(books) if t0 + 1 < t < t1 - 10]
        print(f"\n=== books_{stamp}: {(t1 - t0) / 60:.0f} min, {len(books)} book rows, {len(ticks)} trades, "
              f"{len(jumps)} jumps >= 4 ticks")
        report("A adaptive (original file)", run_adaptive(books, ticks, t0, t1), jumps)
        ex, st = run_jp(books, ticks, t0, t1)
        report("B jump-protection (3/20/0.005)", ex, jumps, st)
        ex, st = run_jp(books, ticks, t0, t1, dict(QUOTE_SIZE=5))
        report("C = B with QUOTE_SIZE 5", ex, jumps, st)
        ex, st = run_jp(books, ticks, t0, t1, no_protect)
        report("D = B params only, no protection", ex, jumps, st)
        ex, st = run_jp(books, ticks, t0, t1, dict(LINKED_COOLDOWN=False))
        report("E = B without linked cooldown", ex, jumps, st)
        ex, st = run_jp(books, ticks, t0, t1, dict(REQUOTE_TOLERANCE_TICKS=0.0))
        report("F = B without requote tolerance", ex, jumps, st)


if __name__ == "__main__":
    main()
