"""
Live market monitor. Reads the CSV files written by recorder.py -- it does NOT
connect to the exchange, so it can run next to the recorder (or a bot) safely.

Every REFRESH seconds it prints:
  1. per stock: mid, % change over 1/5/15 min, L1 imbalance, last jump
  2. pairs (leader -> follower): how far the follower is from its fair value
     implied by the leader (in ticks), with a BUY/SELL hint when the gap is big
  3. the most recent jumps across all stocks

Run:   /opt/venv/bin/python monitor.py
Stop:  Ctrl+C
"""

import csv
import glob
import os
import time
from collections import deque
from datetime import datetime, timedelta

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REFRESH = 5.0
HISTORY = timedelta(minutes=30)
TICK = 0.1

JUMP_PCT = 1.2            # a move of more than this % within JUMP_WINDOW counts as a jump
JUMP_WINDOW = 30          # seconds
PAIR_ALERT_TICKS = 3      # show BUY/SELL hint when follower is this many ticks off
LAG_WINDOW = 10           # seconds: compare follower's and leader's moves over this window
BETA_MIN_SAMPLES = 15     # 60s samples needed before re-estimating beta from live data

# leader -> follower, with the price beta measured on 11:40-12:45 data
# (1.0 move in the leader -> beta move in the follower)
PAIRS = [
    ("AVGO", "NBIS", 0.357),
    ("NVDA", "SNDK", 0.281),
    ("MU", "CRWV", 0.810),
]


def parse_ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)


class BookReader:
    """Incrementally reads complete new lines from all books_*.csv files (oldest first),
    so a recorder restart (new file) keeps the history."""

    def __init__(self):
        self.offsets = {}
        self.headers = {}

    def read_new(self):
        rows = []
        for path in sorted(glob.glob(os.path.join(DATA_DIR, "books_*.csv"))):
            with open(path, "r", newline="") as f:
                f.seek(self.offsets.get(path, 0))
                chunk = f.read()
            end = chunk.rfind("\n")
            if end < 0:
                continue
            complete = chunk[: end + 1]
            self.offsets[path] = self.offsets.get(path, 0) + len(complete.encode())
            lines = complete.splitlines()
            if path not in self.headers:
                self.headers[path], lines = next(csv.reader([lines[0]])), lines[1:]
            rows += [dict(zip(self.headers[path], r)) for r in csv.reader(lines)]
        return rows


class Series:
    """1-second sampled mid / imbalance history for one stock."""

    def __init__(self):
        self.points = deque()          # (second, mid, imbalance)
        self.jumps = deque(maxlen=20)  # (time, pct)

    def add(self, t, mid, imb):
        sec = t.replace(microsecond=0)
        if self.points and sec < self.points[-1][0]:
            return  # out-of-order row (overlapping files)
        if self.points and self.points[-1][0] == sec:
            self.points[-1] = (sec, mid, imb)
            return
        self.points.append((sec, mid, imb))
        while self.points and sec - self.points[0][0] > HISTORY:
            self.points.popleft()
        self._check_jump(sec, mid)

    def _check_jump(self, sec, mid):
        ref = self.mid_at(sec - timedelta(seconds=JUMP_WINDOW))
        if ref is None:
            return
        pct = 100 * (mid / ref - 1)
        if abs(pct) >= JUMP_PCT and (not self.jumps or (sec - self.jumps[-1][0]).total_seconds() > 60):
            self.jumps.append((sec, pct))

    def mid_at(self, t):
        """Last mid at or before time t (scans from the newest point backwards)."""
        for sec, mid, _ in reversed(self.points):
            if sec <= t:
                return mid
        return None

    @property
    def last(self):
        return self.points[-1] if self.points else None

    def change_pct(self, minutes):
        if not self.points:
            return None
        ref = self.mid_at(self.points[-1][0] - timedelta(minutes=minutes))
        return None if ref is None else 100 * (self.points[-1][1] / ref - 1)

    def sampled(self, step=60):
        """{second: mid} every `step` seconds, aligned to the clock."""
        out = {}
        for sec, mid, _ in self.points:
            if int(sec.timestamp()) % step == 0:
                out[sec] = mid
        return out


def live_beta(lead, foll, default):
    a, b = lead.sampled(), foll.sampled()
    keys = sorted(set(a) & set(b))
    if len(keys) < BETA_MIN_SAMPLES + 1:
        return default, False
    dx = [a[k2] - a[k1] for k1, k2 in zip(keys, keys[1:])]
    dy = [b[k2] - b[k1] for k1, k2 in zip(keys, keys[1:])]
    vx = sum(x * x for x in dx)
    if vx == 0:
        return default, False
    return sum(x * y for x, y in zip(dx, dy)) / vx, True


def pair_gap(lead, foll, beta):
    """Lag gap in ticks: follower's move over the last LAG_WINDOW seconds minus beta x the
    leader's move over the same window. + = follower moved too much (or leader dropped and
    follower has not followed yet) -> follower expected to come down.
    Using recent moves (not a long-run mean) means a permanent level shift between the two
    stocks does not create a false signal; the gap returns to ~0 once the follower caught up."""
    if not lead.last or not foll.last:
        return None
    t = min(lead.last[0], foll.last[0])
    l0, f0 = lead.mid_at(t - timedelta(seconds=LAG_WINDOW)), foll.mid_at(t - timedelta(seconds=LAG_WINDOW))
    l1, f1 = lead.mid_at(t), foll.mid_at(t)
    if None in (l0, f0, l1, f1):
        return None
    return ((f1 - f0) - beta * (l1 - l0)) / TICK


def fmt(v, spec="+5.1f", none="    -"):
    return none if v is None else format(v, spec)


def render(series):
    os.system("clear")
    now = datetime.utcnow().strftime("%H:%M:%S")
    print(f"MARKET MONITOR  {now} UTC   (data: {DATA_DIR})\n")
    print(f"{'STOCK':6}{'MID':>9}{'1m%':>7}{'5m%':>7}{'15m%':>7}{'IMB':>7}   LAST JUMP")
    for iid in sorted(series):
        s = series[iid]
        if not s.last:
            continue
        _, mid, imb = s.last
        jump = f"{s.jumps[-1][0]:%H:%M:%S} {s.jumps[-1][1]:+.1f}%" if s.jumps else "-"
        print(f"{iid:6}{mid:9.2f}{fmt(s.change_pct(1)):>7}{fmt(s.change_pct(5)):>7}"
              f"{fmt(s.change_pct(15)):>7}{imb:+7.2f}   {jump}")

    print(f"\nPAIRS  (lag gap = follower move - beta x leader move over last {LAG_WINDOW}s, in ticks;"
          f" + = follower ahead/too high, - = follower behind/too low)")
    for lead_id, foll_id, beta0 in PAIRS:
        if lead_id not in series or foll_id not in series:
            continue
        beta, is_live = live_beta(series[lead_id], series[foll_id], beta0)
        gap = pair_gap(series[lead_id], series[foll_id], beta)
        hint = ""
        if gap is not None and abs(gap) >= PAIR_ALERT_TICKS:
            hint = f"  <-- {'SELL' if gap > 0 else 'BUY'} {foll_id} / {'BUY' if gap > 0 else 'SELL'} {lead_id}"
        print(f"  {lead_id:5}-> {foll_id:5} beta {beta:.3f} ({'live' if is_live else 'preset'})"
              f"  gap {fmt(gap, '+6.1f', '     -')}{hint}")

    jumps = sorted(((t, iid, p) for iid, s in series.items() for t, p in s.jumps), reverse=True)[:8]
    print("\nRECENT JUMPS (>%.1f%% in %ds)" % (JUMP_PCT, JUMP_WINDOW))
    for t, iid, p in jumps:
        partners = [f for l, f, _ in PAIRS if l == iid] + [l for l, f, _ in PAIRS if f == iid]
        note = f"  (pair: {partners[0]})" if partners else ""
        print(f"  {t:%H:%M:%S} {iid:5} {p:+5.1f}%{note}")
    if not jumps:
        print("  none yet")


def main():
    reader = BookReader()
    series = {}
    print("Loading recorded data ...")
    while True:
        for r in reader.read_new():
            try:
                bp, ap = float(r["bid1_px"]), float(r["ask1_px"])
                bv, av = float(r["bid1_vol"]), float(r["ask1_vol"])
            except (ValueError, KeyError):
                continue  # empty side in the book
            imb = (bv - av) / (bv + av) if bv + av > 0 else 0.0
            series.setdefault(r["instrument"], Series()).add(parse_ts(r["recv_ts"]), (bp + ap) / 2, imb)
        if series:
            render(series)
        time.sleep(REFRESH)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
