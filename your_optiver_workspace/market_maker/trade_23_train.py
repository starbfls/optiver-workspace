"""
trade_23_train -- fit trade_23's factor models from recorded sessions.

1. pair betas (follower vs leader) from 5 s mid changes
2. replay every session through trade_23.FeatureEngine on a 0.2 s grid -- the SAME code
   the live bot runs, so there is no train/serve skew
3. labels: mid change after h seconds (ticks, clipped) for each horizon
4. per stock and horizon: winsorise, standardise, ridge; lambda by leave-one-session-out
   CV; prints out-of-sample R2 / IC and the strongest factor weights
5. writes trade_23_model.json (weights, scaling, prior precision for online learning)

Usage:
  /opt/venv/bin/python trade_23_train.py                         # all recorded data
  /opt/venv/bin/python trade_23_train.py --until 18:00 --out /tmp/m.json   # walk-forward test
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trade_23 as T  # noqa: E402
import trade_23_sim as S  # noqa: E402
from gbdt import GBDT  # noqa: E402

STEP = 0.2
HORIZONS = (1.0, 2.0, 5.0)
LAMBDAS = (1e-3, 1e-2, 5e-2, 0.2)
GB_HORIZON = 5.0                         # trees only where they pay: the trading horizon
GB_STOCKS = set(T.PAIRS)                 # followers; on the others trees overfit (research)
GB_PARAMS = dict(n_trees=150, depth=3, lr=0.08, min_leaf=300, l2=50.0, subsample=0.5)
GB_WEIGHTS = (0.0, 0.25, 0.5, 0.75)


def estimate_betas(sessions):
    diffs = []
    for b, _ in sessions:
        d = pd.read_csv(b, usecols=["book_ts", "instrument", "bid1_px", "ask1_px"]).dropna()
        d["ts"] = pd.to_datetime(d.book_ts, format="ISO8601", utc=True)
        d["mid"] = (d.bid1_px + d.ask1_px) / 2
        m = d.set_index("ts").groupby("instrument").mid.resample("5s").last().unstack(0).ffill()
        diffs.append(m.diff().dropna())
    d = pd.concat(diffs)
    out = {}
    for f, l in T.PAIRS.items():
        if f in d and l in d:
            x, y = d[l], d[f]
            out[f] = float((x * y).sum() / (x * x).sum())
            print(f"  beta {l}->{f}: {out[f]:.3f}  corr {x.corr(y):.2f}  ({len(d)} x 5s)")
    return out


def session_features(job):
    """Replay one session; returns {stock: (X, mids_at_rows, row_grid_index)} + mid grid."""
    books, ticks, betas = job
    sess = S.ReplaySession(books, ticks)
    ex = S.FakeExchange(sess)
    stocks = sess.instruments
    fe = T.FeatureEngine({s: 0.1 for s in stocks}, betas)
    grid = np.arange(sess.start + 1.0, sess.end, STEP)
    mids = np.full((len(grid), len(stocks)), np.nan)
    rows = {s: ([], []) for s in stocks}
    for gi, t in enumerate(grid):
        ex.advance_to(t)
        trades = {s: ex.poll_new_trade_ticks(s) for s in stocks}
        books_now = {s: T.clean_book(ex.get_last_price_book(s)) for s in stocks}
        books_now = {s: b for s, b in books_now.items() if b is not None}
        fe.update(t, books_now, trades)
        for j, s in enumerate(stocks):
            if s in books_now:
                mids[gi, j] = T.book_mid(books_now[s])
                x = fe.vector(s, t)
                if x is not None:
                    rows[s][0].append(x)
                    rows[s][1].append(gi)
    out = {}
    for j, s in enumerate(stocks):
        X, gi = rows[s]
        if not X:
            continue
        gi = np.asarray(gi)
        m = mids[:, j]
        ys = {}
        for h in HORIZONS:
            k = int(round(h / STEP))
            fut = np.full(len(m), np.nan)
            fut[:-k] = m[k:]
            ys[h] = (fut[gi] - m[gi]) / 0.1
        out[s] = (np.vstack(X), ys)
    return sess.name, out


def ridge_fit(Z, y, lam):
    n = len(Z)
    C = Z.T @ Z / n
    P0 = C + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(P0, Z.T @ y / n)
    return w, P0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=S.DATA_DIR)
    ap.add_argument("--since"), ap.add_argument("--until")
    ap.add_argument("--min-rows", type=int, default=4000)
    ap.add_argument("--out", default=T.DEFAULT_MODEL)
    ap.add_argument("--label-clip", type=float, default=T.CONFIG["label_clip"])
    args = ap.parse_args(argv)

    sessions = S.find_sessions(args.data, args.min_rows, args.since, args.until)
    if len(sessions) < 2:
        raise SystemExit(f"need >= 2 sessions, found {len(sessions)}")
    print(f"{len(sessions)} sessions: {[os.path.basename(b)[6:-4] for b, _ in sessions]}")
    betas = estimate_betas(sessions)
    t0 = time.time()
    with Pool(min(len(sessions), os.cpu_count() or 1)) as pool:
        res = pool.map(session_features, [(b, t, betas) for b, t in sessions])
    print(f"features built in {time.time() - t0:.0f}s")

    model = {"meta": {"trained_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                      "sessions": [n for n, _ in res], "step": STEP, "label_clip": args.label_clip},
             "horizons": [f"{h:g}" for h in HORIZONS], "stocks": {}}
    stocks = sorted({s for _, d in res for s in d})
    for s in stocks:
        names = T.feature_names(s)
        parts = [(k, d[s]) for k, (_, d) in enumerate(res) if s in d]
        X = np.vstack([p[0] for _, p in parts])
        sid = np.concatenate([np.full(len(p[0]), k) for k, p in parts])
        Y = {h: np.concatenate([p[1][h] for _, p in parts]) for h in HORIZONS}
        lo, hi = np.percentile(X, 0.5, axis=0), np.percentile(X, 99.5, axis=0)
        Xc = np.clip(X, lo, hi)
        mu, sd = Xc.mean(0), Xc.std(0)
        sd[sd < 1e-9] = 1.0
        Z = (Xc - mu) / sd
        spec = {"names": names, "lo": lo.tolist(), "hi": hi.tolist(), "mu": mu.tolist(), "sd": sd.tolist(),
                "models": {}}
        if s in betas:
            spec["beta"], spec["leader"] = betas[s], T.PAIRS[s]
        best_P0 = None
        line = [f"{s:5} n={len(Z):6d}"]
        for h in HORIZONS:
            y = np.clip(Y[h], -args.label_clip, args.label_clip)
            ok = np.isfinite(y)
            Zh, yh, sh = Z[ok], y[ok], sid[ok]
            scores = {}
            for lam in LAMBDAS:                     # leave-one-session-out
                P = np.full(len(yh), np.nan)
                for k in np.unique(sh):
                    te = sh == k
                    if te.sum() < 300 or (~te).sum() < 1000:
                        continue
                    w, _ = ridge_fit(Zh[~te], yh[~te], lam)
                    P[te] = Zh[te] @ w
                m = np.isfinite(P)
                scores[lam] = (1 - np.sum((yh[m] - P[m]) ** 2) / np.sum(yh[m] ** 2),
                               np.corrcoef(P[m], yh[m])[0, 1], P, m)
            lam = max(scores, key=lambda l: scores[l][0])
            r2, ic, P, m = scores[lam]
            w, P0 = ridge_fit(Zh, yh, lam)
            if h == T.CONFIG["take_horizon"] or best_P0 is None:
                best_P0 = P0
            spec["models"][f"{h:g}"] = {"w": w.tolist(), "lambda": lam, "oos_r2": float(r2), "oos_ic": float(ic),
                                        "resid_sd": float(np.std(yh - Zh @ w))}
            line.append(f"| {h:g}s R2 {r2:+.3f} IC {ic:.3f} lam {lam:g}")
            if h == GB_HORIZON and s in GB_STOCKS:
                # 4 time-blocked folds over sessions -> out-of-sample tree predictions, then
                # pick the blend weight with ridge's leave-one-session-out predictions
                Xh = Xc[ok]
                uniq = np.unique(sh)
                folds = np.array_split(uniq, 4)
                G = np.full(len(yh), np.nan)
                for f in folds:
                    te = np.isin(sh, f)
                    if te.sum() < 300 or (~te).sum() < 1000:
                        continue
                    G[te] = GBDT(**GB_PARAMS).fit(Xh[~te], yh[~te]).predict(Xh[te])
                mm = m & np.isfinite(G)
                r2w = {wg: 1 - np.sum((yh[mm] - ((1 - wg) * P[mm] + wg * G[mm])) ** 2) / np.sum(yh[mm] ** 2)
                       for wg in GB_WEIGHTS}
                wg = max(r2w, key=r2w.get)
                spec["models"][f"{h:g}"]["w_gbdt"] = wg
                spec["models"][f"{h:g}"]["oos_r2_blend"] = float(r2w[wg])
                if wg > 0:
                    spec["models"][f"{h:g}"]["gbdt"] = GBDT(**GB_PARAMS).fit(Xh, yh).to_dict()
                line.append(f"[trees w={wg:g} R2 {r2w[0.0]:+.3f}->{r2w[wg]:+.3f}]")
            if h == T.CONFIG["take_horizon"]:
                top = sorted(zip(names, w), key=lambda t: -abs(t[1]))[:5]
                tops = " ".join(f"{n}{v:+.2f}" for n, v in top)
        spec["P0"] = best_P0.tolist()
        model["stocks"][s] = spec
        print(" ".join(line), "|", tops)
    with open(args.out + ".tmp", "w") as fh:
        json.dump(model, fh)
    os.replace(args.out + ".tmp", args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
