"""
Cross-stock correlation study on recorded data (research/data/books_*.csv).
Offline, safe to run any time. Prints:

  1. return correlation matrix at several horizons (1s / 5s / 60s)
  2. lead-lag scan over ALL ordered pairs: does stock A's move predict stock B's
     move in the next 0.25-3 s?  (only pairs above a threshold are listed)
  3. per linked pair: beta, stability of the correlation over time (rolling 5 min),
     and the price-level spread (follower - beta * leader): std in ticks and
     mean-reversion half-life -> can the spread itself be traded?
  4. jumps: when a leader moves > JUMP_PCT within 30 s, how much of the
     beta-implied move does the follower make, and how fast?

Usage:  /opt/venv/bin/python correlation_study.py
"""

import glob
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TICK = 0.1
STEP = "250ms"
LEADLAG_MIN = 0.10        # list ordered pairs whose best lagged corr is above this
JUMP_PCT = 0.8


def load_sessions():
    """One 250ms mid grid per recording session (sessions are not stitched: gaps)."""
    out = []
    for f in sorted(glob.glob(os.path.join(DATA, "books_*.csv"))):
        b = pd.read_csv(f).dropna(subset=["bid1_px", "ask1_px"])
        if len(b) < 5000:          # skip very short sessions
            continue
        b["ts"] = pd.to_datetime(b.book_ts, format="ISO8601", utc=True)
        b["mid"] = (b.bid1_px + b.ask1_px) / 2
        m = b.set_index("ts").groupby("instrument").mid.resample(STEP).last().unstack(0).ffill().dropna()
        out.append((os.path.basename(f)[6:-4], m))
    return out


def half_life(x):
    """AR(1) half-life (in samples) of a series; inf if not mean reverting."""
    x = x.dropna()
    dx, lag = x.diff().dropna(), x.shift(1).dropna()
    lag = lag.loc[dx.index]
    lag = lag - lag.mean()
    b = (lag * dx).sum() / (lag ** 2).sum()
    return np.inf if b >= 0 else -np.log(2) / np.log(1 + b)


def main():
    sessions = load_sessions()
    for name, m in sessions:
        print(f"session {name}: {m.index[0]:%H:%M} -> {m.index[-1]:%H:%M} UTC, {len(m)} x 250ms")
    allm = pd.concat([m for _, m in sessions])
    stocks = list(allm.columns)

    # 1) correlation at several horizons (returns computed inside each session)
    print("\n1) RETURN CORRELATION")
    for h, label in (("1s", "1s"), ("5s", "5s"), ("60s", "60s")):
        rets = pd.concat([m.resample(h).last().diff() for _, m in sessions])
        print(f"\n  horizon {label}")
        print(rets.corr().round(2).to_string().replace("\n", "\n  "))

    # 2) lead-lag scan over all ordered pairs
    print(f"\n2) LEAD-LAG SCAN (corr of A's 250ms return now with B's return k steps later, k=1..12)")
    rows = []
    for a in stocks:
        for b_ in stocks:
            if a == b_:
                continue
            best, bestk = 0.0, 0
            for _, m in sessions:
                ra, rb = m[a].diff(), m[b_].diff()
                cs = [ra.corr(rb.shift(-k)) for k in range(1, 13)]
                k = int(np.nanargmax(cs))
                if cs[k] > best:
                    best, bestk = cs[k], k + 1
            rows.append((a, b_, best, bestk * 0.25))
    ll = pd.DataFrame(rows, columns=["leader", "follower", "best_corr", "at_lag_s"]).sort_values("best_corr", ascending=False)
    print(ll[ll.best_corr > LEADLAG_MIN].round(3).to_string(index=False))
    print(f"  ({(ll.best_corr <= LEADLAG_MIN).sum()} other ordered pairs below {LEADLAG_MIN})")

    # 3) linked pairs: beta, stability, level spread
    pairs = [(r.leader, r.follower) for r in ll[ll.best_corr > 0.2].itertuples()]
    print("\n3) LINKED PAIRS")
    for lead, foll in pairs:
        d5 = pd.concat([m[[lead, foll]].resample("5s").last().diff() for _, m in sessions]).dropna()
        beta = (d5[lead] * d5[foll]).sum() / (d5[lead] ** 2).sum()
        roll = pd.concat([m[[lead, foll]].resample("5s").last().diff().rolling(60).corr().unstack()[lead][foll]
                          for _, m in sessions]).dropna()
        print(f"  {lead} -> {foll}: beta {beta:.3f} | rolling 5-min corr min {roll.min():.2f} "
              f"median {roll.median():.2f} max {roll.max():.2f}")
        for name, m in sessions:
            s = (m[foll] - beta * m[lead]).resample("1s").last()
            s = s - s.rolling(600, min_periods=60).mean()          # vs 10-min moving average
            hl = half_life(s)
            print(f"      session {name}: spread vs 10-min mean: std {s.std() / TICK:5.1f} ticks, "
                  f"|spread|>5 ticks {100 * (s.abs() > 5 * TICK).mean():4.1f}% of time, "
                  f"half-life {hl:5.0f} s")

    # 4) jumps in the leader and the follower's response
    print(f"\n4) LEADER JUMPS (> {JUMP_PCT}% in 30 s) and follower response (share of beta-implied move)")
    for lead, foll in pairs:
        d5 = pd.concat([m[[lead, foll]].resample("5s").last().diff() for _, m in sessions]).dropna()
        beta = (d5[lead] * d5[foll]).sum() / (d5[lead] ** 2).sum()
        resp = {k: [] for k in (0, 1, 2, 5, 10)}
        n = 0
        for _, m in sessions:
            s1 = m[[lead, foll]].resample("1s").last()
            r30 = s1[lead].pct_change(30) * 100
            start = (r30.abs() > JUMP_PCT) & (r30.abs().shift(1) <= JUMP_PCT)
            for t in s1.index[start.fillna(False).values]:
                i = s1.index.get_loc(t)
                if i < 30 or i + 10 >= len(s1):
                    continue
                n += 1
                lmove = s1[lead].iloc[i] - s1[lead].iloc[i - 30]
                for k in resp:
                    fmove = s1[foll].iloc[i + k] - s1[foll].iloc[i - 30]
                    resp[k].append(fmove / (beta * lmove))
        if n:
            print(f"  {lead} -> {foll}: {n} jumps | follower made " +
                  ", ".join(f"{100 * np.median(v):.0f}% after +{k}s" for k, v in resp.items()))


if __name__ == "__main__":
    main()
