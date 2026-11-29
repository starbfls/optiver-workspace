"""Offline eight-stock hedge study using Optibook order-book snapshots."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


STOCKS = ("AMD", "AVGO", "CRWV", "MU", "NBIS", "NVDA", "SNDK", "VRT")
HEDGERS = ("AVGO", "MU", "NVDA")
PAIRS = {"NBIS": "AVGO", "CRWV": "MU", "SNDK": "NVDA"}
DATA_DIR = Path(__file__).resolve().with_name("data")


def load_changes(files):
    sessions = []
    for file in files:
        book = pd.read_csv(file, usecols=["book_ts", "instrument", "bid1_px", "ask1_px"])
        book = book[book.instrument.isin(STOCKS) & (book.bid1_px > 0) & (book.ask1_px > book.bid1_px)].copy()
        if book.empty:
            continue
        book["ts"] = pd.to_datetime(book.book_ts, format="ISO8601", utc=True)
        book["mid"] = (book.bid1_px + book.ask1_px) / 2
        mids = book.sort_values("ts").pivot_table(index="ts", columns="instrument", values="mid", aggfunc="last")
        # At each five-second boundary, use only observations received by that boundary.
        grid = mids.resample("5s", label="right", closed="right").last().ffill(limit=1)
        sessions.append(grid.reindex(columns=STOCKS).diff().dropna())
    if not sessions:
        return pd.DataFrame(columns=STOCKS)
    changes = pd.concat(sessions).sort_index()
    return changes.loc[~changes.index.duplicated(keep="last")]


def basket_hedge(cov, positions, hedgers):
    """Return incremental hedge lots before rounding, balancing variance and size."""
    if not hedgers:
        return pd.Series(dtype=float)
    hh = cov.loc[hedgers, hedgers].to_numpy()
    exposure = (cov.loc[hedgers] @ positions).to_numpy()
    penalty = 0.10 * np.diag(hh)
    quantities = np.linalg.lstsq(hh + np.diag(penalty), -exposure, rcond=None)[0]
    return pd.Series(quantities, index=hedgers)


def pair_ratios(cov):
    ratios = {}
    for follower, leader in PAIRS.items():
        variance = cov.loc[leader, leader]
        if variance > 0:
            beta = float(cov.loc[follower, leader] / variance)
            if math.isfinite(beta) and beta != 0:
                ratios[follower] = {"leader": leader, "beta": beta}
    return ratios


def pair_hedge(cov, positions):
    hedge = pd.Series(0.0, index=list(HEDGERS))
    for follower, pair in pair_ratios(cov).items():
        hedge[pair["leader"]] -= positions[follower] * pair["beta"]
    return hedge


def evaluate(test, positions, hedge):
    before = test @ positions
    after = test @ positions.add(hedge, fill_value=0)
    base = before.std()
    return base, after.std(), 1 - after.var() / before.var() if base > 0 else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("books", nargs="*", type=Path, help="Book CSV files, defaults to research/data/books_*.csv")
    parser.add_argument("--positions", nargs="+", metavar="STOCK=LOTS",
                        help="Optional inventory, e.g. NBIS=20 SNDK=10 CRWV=-5")
    parser.add_argument("--export-pairs", type=Path, help="Write training pair ratios for comp_mm_hybrid")
    args = parser.parse_args()
    positions = pd.Series(0.0, index=STOCKS)
    for item in args.positions or []:
        symbol, sep, size = item.partition("=")
        if not sep or symbol not in positions.index:
            parser.error(f"Invalid position: {item}")
        try:
            positions[symbol] = int(size)
        except ValueError:
            parser.error(f"Invalid lot count: {size}")

    files = args.books or sorted(DATA_DIR.glob("books_*.csv"))
    if not files:
        parser.exit(1, f"No book CSV files found in {DATA_DIR}. Supply recorded books_*.csv files.\n")
    changes = load_changes(files)
    if len(changes) < 100:
        parser.exit(1, f"Only {len(changes)} synchronized observations; need at least 100.\n")
    split = int(len(changes) * 0.7)
    train, test = changes.iloc[:split], changes.iloc[split:]
    cov = train.cov()
    corr = train.corr()
    print(f"5-second price changes: {len(train)} training / {len(test)} test observations")
    print(f"Test period: {test.index[0]} – {test.index[-1]}")
    print("\nTraining correlation\n", corr.round(3).to_string())
    active = train.columns[train.std() > 0]
    if len(active):
        factor = np.linalg.eigvalsh(corr.loc[active, active].to_numpy())[-1] / len(active)
        print(f"First principal component share of standardized variance: {factor:.1%}")
    print("\nFollower  Leader  Train beta  Test correlation")
    for follower, leader in PAIRS.items():
        variance = cov.loc[leader, leader]
        beta = cov.loc[follower, leader] / variance if variance > 0 else np.nan
        print(f"{follower:8}  {leader:6}  {beta:10.3f}  {test[follower].corr(test[leader]):16.3f}")

    print("\nOut-of-sample single-stock hedges (incremental lots per share, before rounding)")
    for symbol in STOCKS:
        single = pd.Series(0.0, index=STOCKS)
        single[symbol] = 1
        hedgers = [s for s in HEDGERS if s != symbol and cov.loc[s, s] > 0]
        hedge = basket_hedge(cov, single, hedgers)
        _, _, reduction = evaluate(test, single, hedge)
        print(f"{symbol:5} variance_reduction={reduction:+.1%} hedge={hedge.round(3).to_dict()}")

    if positions.abs().sum():
        print("\nPortfolio hedge validation (rounded lots; before execution costs)")
        for name, hedge in (
            ("pair", pair_hedge(cov, positions)),
            ("partial pair", .5 * pair_hedge(cov, positions.where(positions.abs() > 15, 0))),
            ("basket", basket_hedge(cov, positions, [s for s in HEDGERS if cov.loc[s, s] > 0])),
        ):
            lots = hedge.round().astype(int)
            before, after, reduction = evaluate(test, positions, lots)
            print(f"{name:6} orders={lots.to_dict()}  sigma={before:.3f}->{after:.3f}  variance_reduction={reduction:+.1%}")

    if args.export_pairs:
        ratios = pair_ratios(cov)
        if not ratios:
            parser.error("No usable pair ratios in the training data")
        args.export_pairs.write_text(json.dumps(ratios, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
