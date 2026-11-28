"""
Re-calibrate the lead-lag bot from recorded data (research/data/books_*.csv, ticks_*.csv,
including the files written by the bot itself). Offline, safe to run any time.

Prints
  1. per stock: spread, 1s / 60s volatility in ticks, number of trades
  2. 5s-return correlation matrix (which stocks move together)
  3. per pair: beta (paste into PAIRS in market_maker/leadlag_mm.py) and the
     lead-lag cross-correlation (does the follower still lag? by how much?)
  4. passive markouts per stock (positive = quoting there earns money)

Usage:  /opt/venv/bin/python analyze_pairs.py [--last-hours 2]
"""

import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PAIRS = [("NVDA", "SNDK"), ("AVGO", "NBIS"), ("MU", "CRWV")]
TICK = 0.1


def load(kind, since):
    frames = []
    for f in sorted(glob.glob(os.path.join(DATA, f"{kind}_*.csv"))):
        df = pd.read_csv(f)
        if len(df):
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    col = "book_ts" if kind == "books" else "trade_ts"
    df["ts"] = pd.to_datetime(df[col], format="ISO8601", utc=True)
    df = df[df.ts >= since] if since is not None else df
    # the bot and the stand-alone recorder may have overlapped -> drop duplicates
    key = ["instrument", col] if kind == "books" else ["trade_id"]
    return df.drop_duplicates(subset=key).sort_values("ts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-hours", type=float, default=None)
    args = ap.parse_args()
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=args.last_hours) if args.last_hours else None

    b = load("books", since).dropna(subset=["bid1_px", "ask1_px"])
    t = load("ticks", since)
    b["mid"] = (b.bid1_px + b.ask1_px) / 2
    b["spr"] = ((b.ask1_px - b.bid1_px) / TICK).round()
    print(f"Data: {b.ts.min():%m-%d %H:%M} -> {b.ts.max():%m-%d %H:%M} UTC, {len(b)} book rows, {len(t)} trades\n")

    m = b.set_index("ts").groupby("instrument").mid.resample("250ms").last().unstack(0).ffill()
    r1 = m.resample("1s").last().diff()
    stats = pd.DataFrame({
        "mid": m.iloc[-1],
        "spread_ticks": b.groupby("instrument").spr.mean(),
        "vol_1s_ticks": r1.std() / TICK,
        "vol_60s_ticks": m.resample("1s").last().diff(60).std() / TICK,
        "trades": t.groupby("instrument").size(),
    }).round(2)
    print("1) STOCKS\n" + stats.to_string() + "\n")

    print("2) 5s RETURN CORRELATION\n" + m.resample("5s").last().diff().corr().round(2).to_string() + "\n")

    print("3) PAIRS  (xcorr of 250ms returns: leader now vs follower k*250ms later)")
    suggested = {}
    for lead, foll in PAIRS:
        if lead not in m or foll not in m:
            continue
        d5 = m[[lead, foll]].resample("5s").last().diff().dropna()
        beta = (d5[lead] * d5[foll]).sum() / (d5[lead] ** 2).sum()
        rl, rf = m[lead].diff(), m[foll].diff()
        xc = [rl.corr(rf.shift(-k)) for k in range(0, 13)]
        back = [rf.corr(rl.shift(-k)) for k in range(1, 5)]
        peak = int(np.argmax(xc[1:])) + 1
        print(f"  {lead:4} -> {foll:4} beta {beta:.3f} | lag corr k=0..12: "
              + " ".join(f"{x:+.2f}" for x in xc)
              + f" | peak at {peak * 0.25:.2f}s | reverse (foll leads) max {max(back):+.2f}")
        suggested[foll] = (lead, round(float(beta), 3))
    print(f"\n  paste into leadlag_mm.py:  PAIRS = {suggested}\n")

    print("4) PASSIVE MARKOUTS (ticks per trade earned by the resting side; >0 = quoting pays)")
    rows = []
    for iid, g in t.groupby("instrument"):
        if iid not in m:
            continue
        s = np.where(g.aggressor == "ask", 1, -1)
        row = {"instrument": iid}
        for h in ("1s", "5s", "30s"):
            fut = m[iid].reindex(g.ts + pd.Timedelta(h), method="ffill").values
            row[h] = np.nanmean(s * (fut - g.price.values) / TICK)
        big = (g.volume >= g.volume.quantile(0.9)).values
        fut = m[iid].reindex(g.ts + pd.Timedelta("5s"), method="ffill").values
        mk = s * (fut - g.price.values) / TICK
        row["5s_small"], row["5s_big"] = np.nanmean(mk[~big]), np.nanmean(mk[big])
        rows.append(row)
    print(pd.DataFrame(rows).set_index("instrument").round(2).to_string())


if __name__ == "__main__":
    main()
