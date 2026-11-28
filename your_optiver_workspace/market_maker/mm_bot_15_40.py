"""
mm_bot_15:40 -- correlation-driven lead-lag strategy with layered risk control.
Built from mm_bot.py (v1) + the research on all data recorded on 28-Nov.

RESEARCH (research/correlation_study.py, 11:40-13:42 + live sessions)
---------------------------------------------------------------------
* Of the 56 ordered stock pairs only 3 are linked; all others |corr| < 0.1:
      leader -> follower   1s corr  5s corr  60s corr   follower catches up
      AVGO   -> NBIS        0.86     0.96     0.99      68% instantly, 90% after 1 s
      NVDA   -> SNDK        0.07     0.83     0.98      15% after 1 s, 30% after 2 s, 114% after 5 s
      MU     -> CRWV        0.77     0.86     0.95      within ~0.5 s
  The leader ALWAYS moves first; the follower never leads.
* AMD and VRT are unrelated to everything (pure noise for this strategy).
* Rolling 5-min correlation is NOT stable (NVDA/SNDK min -0.07, AVGO/NBIS min 0.31)
  -> the relationship must be checked live, not assumed.
* Passive quotes in the followers get picked off by lead-lag traders (SNDK/NVDA
  fills of a two-sided market maker lost 1.1-1.6 per lot after 5 s, live 14:00-14:07).

STRATEGY
--------
  fair value(follower) = microprice - 0.8 * (follower move - beta * leader move)
  over the pair's lag window. If fair value is `edge` ticks through the far touch
  -> take with an IOC (buy the lagging follower / sell it). Exit passively with a
  reduce-only quote once the follower has caught up.
  Optional two-sided market making on MM_STOCKS (off by default: lost money in replay).

RISK CONTROL (in order of severity)
-----------------------------------
  1. Per order   : hard limit check counting ALL resting orders (worst case <= 100),
                   take size cap, take cooldown, message rate cap (cancels first).
  2. Per stock   : TAKE_LIMIT lots max from taking, MAX_HOLD_S max holding time
                   (then exit with IOC), jump guard for market making.
  3. Per pair    : live beta + live correlation; correlation < CORR_MIN -> pair off.
                   Live markout of our own takes: losing -> raise edge, badly losing
                   -> pause the pair.
  4. Portfolio   : gross exposure cap (sum |pos| * price), drawdown from the session
                   peak -> no new risk for a while, session loss limit -> reduce-only
                   (flatten) until restart.
  5. Operations  : exceptions in one loop are logged and skipped; startup uses the
                   recorded history to calibrate; everything is recorded to
                   research/data/*_<stamp>_1540.csv.

Run:   cd market_maker && /opt/venv/bin/python "mm_bot_15:40.py"
Stop:  Ctrl+C  (exchange cancels our orders on disconnect; positions remain)
Only ONE program may be connected per team: stop any other bot first.
"""

import glob
import logging
import math
import os
import sys
import time
import traceback
from collections import deque

from common.market_recorder import DATA_DIR, MarketRecorder

# ============================================================ parameters
HARD_LIMIT = 100              # exchange position limit per stock
LOOP_SLEEP = 0.2
MSG_PER_SEC = 15              # own cap on insert/delete per second (exchange ~25)
STATUS_EVERY = 10.0

# --- linked pairs: follower -> leader, beta (re-estimated at start from history and
#     live), lag window (s) over which moves are compared, take edge (ticks)
PAIRS = {
    # optimised on 108 min of replay (14:55 grid, total PnL / max drawdown):
    #   edge 2.0 lag 3 hold 20s: +357 / 13.5  <- chosen
    #   edge 1.5: +297   edge 2.5: +321   edge 3.0: +283   lag 2: +234   lag 4: +214
    #   hold 30s: +347   hold 60s: +251   + auto market making: -147 / 175
    "SNDK": dict(leader="NVDA", beta=0.314, lag=3.0, edge=2.0),
    "NBIS": dict(leader="AVGO", beta=0.324, lag=3.0, edge=2.0),
    "CRWV": dict(leader="MU", beta=0.736, lag=3.0, edge=2.0),
}
LEADLAG_WEIGHT = 0.8          # share of the predicted catch-up put into fair value
HISTORY_HOURS = 3.0           # fallback window for the startup calibration
RECENT_MINUTES = 30.0         # preferred window: the market changes (14:02 reset), recent data first
RECENT_MIN_SAMPLES = 100      # 5s samples needed to trust the recent window (~8 min)
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mm_bot_15_40_state.json")
STATE_MAX_AGE_S = 1200.0      # reuse learned state after a restart if younger than this
STATE_SAVE_EVERY = 30.0

# --- taking
TAKE_SIZE = 10
TAKE_LIMIT = 30               # max position built by taking, per follower
TAKE_COOLDOWN = 1.5           # s between takes on one stock
# live 14:57-15:02: CRWV moved on its own (gap -13 ticks without MU moving) and we bought
# into the fall, then flipped buy->sell within 2.6 s. Two filters against that:
# replay (2 morning + 2 live sessions, total PnL): no filter 350.6 | reverse cooldown 351.0
# (live part -12.5 -> 0.0) | + leader filter 291.1 (fading the follower's own moves still paid
# in the morning) -> leader filter off for now (set 0.5 to enable), reverse cooldown on
LEADER_SHARE = 0.0            # >0: take only if the LEADER's move explains >= this share of the gap
REVERSE_COOLDOWN = 5.0        # s after a take: a take the other way may only reduce, not flip

# --- passive quotes
MM_STOCKS = set()             # always market make these (e.g. {"AMD"}); see MM_AUTO
# MM_AUTO: market make a stock only while the LIVE passive markout of all public trades in
# it is positive (mean over the last MM_PUB_WINDOW trades, 5 s after each trade):
# on at >= MM_PUB_ENTER ticks, off below MM_PUB_EXIT. Live 14:10-14:46: MU/NVDA/SNDK/NBIS
# +0.15..+0.4 ticks (pays), AVGO -0.44 (does not); in the morning almost all were negative.
MM_AUTO = False               # replay: switching MM on from public markouts lost -147
MM_PUB_WINDOW = 100
MM_PUB_MIN_TRADES = 40
MM_PUB_ENTER = 0.15
MM_PUB_EXIT = 0.0
QUOTE_SIZE = 5
MIN_HALF_TICKS = 1.0          # quote at least this far from fair value
VOL_MULT = 0.5                # half-spread >= VOL_MULT * 1s volatility
SKEW_TICKS_PER_LOT = 0.02     # inventory skew (50 lots -> 1 tick)
MM_SOFT_LIMIT = 30

# --- risk limits
MAX_HOLD_S = 20.0             # a position older than this is exited with IOC
STOPOUT_RETRY_S = 5.0
STOPOUT_MAX_SPREAD_TICKS = 3  # do not cross a book wider than this when stopping out
MAX_GROSS_NOTIONAL = 12000.0  # sum |position| * price across stocks: no new risk above
MAX_DRAWDOWN = 100.0          # session PnL this far below its peak -> pause new risk
DRAWDOWN_PAUSE_S = 300.0
MAX_SESSION_LOSS = 300.0      # session PnL below -this -> reduce-only until restart
CORR_MIN = 0.4                # live 5s-change correlation of a pair below this -> pair off
JUMP_GUARD_TICKS = 3.0        # market making: 1s move above this pulls quotes
JUMP_GUARD_S = 2.0
MAX_CONSECUTIVE_ERRORS = 20

# --- live learning
BETA_SAMPLE_S = 5.0
BETA_HALFLIFE = 60            # samples (5 min)
BETA_MIN_SAMPLES = 24         # 2 min before live values replace the calibrated ones
VOL_HALFLIFE_S = 5.0
MARKOUT_S = 5.0
ADAPT_WINDOW, ADAPT_EVERY = 8, 4
EDGE_MIN, EDGE_MAX, EDGE_UP, EDGE_DOWN = 1.5, 5.0, 0.5, 0.25
GOOD_MARKOUT, PAUSE_MARKOUT, PAIR_PAUSE_S = 1.0, -1.5, 180.0
MM_WINDOW, MM_MIN_FILLS, MM_STOP_MARKOUT, MM_STOP_S = 20, 10, -0.3, 300.0

log = logging.getLogger("mm1540")


# ============================================================ helpers
class RateLimiter:
    def __init__(self, per_sec, clock):
        self.per_sec, self.clock, self.sent = per_sec, clock, deque()

    def take(self):
        now = self.clock()
        while self.sent and now - self.sent[0] > 1.0:
            self.sent.popleft()
        if len(self.sent) < self.per_sec:
            self.sent.append(now)
            return True
        return False


def round_down(p, tick):
    return round(math.floor(p / tick + 1e-9) * tick, 6)


def round_up(p, tick):
    return round(math.ceil(p / tick - 1e-9) * tick, 6)


def microprice(book):
    bb, ba = book.bids[0], book.asks[0]
    tot = bb.volume + ba.volume
    return (bb.price + ba.price) / 2 if tot <= 0 else (bb.price * ba.volume + ba.price * bb.volume) / tot


class MidHistory:
    """Mid samples (local clock) and EWMA volatility per sqrt(second)."""

    def __init__(self, keep=15.0):
        self.keep, self.points, self.var_rate = keep, deque(), 0.0

    def add(self, t, mid):
        if self.points:
            t0, m0 = self.points[-1]
            if t <= t0:
                return
            w = -math.expm1(-(t - t0) / VOL_HALFLIFE_S)
            self.var_rate = (1 - w) * self.var_rate + w * (mid - m0) ** 2 / (t - t0)
        self.points.append((t, mid))
        while self.points and t - self.points[0][0] > self.keep:
            self.points.popleft()

    @property
    def last(self):
        return self.points[-1][1] if self.points else None

    def move(self, now, window):
        if not self.points:
            return None
        for ts, mid in reversed(self.points):
            if ts <= now - window:
                return self.points[-1][1] - mid
        return None

    @property
    def sigma_1s(self):
        return math.sqrt(max(self.var_rate, 0.0))


class PairStats:
    """Live EWMA beta and correlation of 5s changes (leader, follower)."""

    def __init__(self, beta0, corr0):
        self.beta0, self.corr0 = beta0, corr0
        self.sxx = self.syy = self.sxy = 0.0
        self.n, self.t0, self.l0, self.f0 = 0, None, None, None
        self.a = 1 - 0.5 ** (1 / BETA_HALFLIFE)

    def update(self, now, l, f):
        if self.t0 is None:
            self.t0, self.l0, self.f0 = now, l, f
            return
        if now - self.t0 < BETA_SAMPLE_S:
            return
        dl, df, a = l - self.l0, f - self.f0, self.a
        self.sxx = (1 - a) * self.sxx + a * dl * dl
        self.syy = (1 - a) * self.syy + a * df * df
        self.sxy = (1 - a) * self.sxy + a * dl * df
        self.n += 1
        self.t0, self.l0, self.f0 = now, l, f

    @property
    def live(self):
        return self.n >= BETA_MIN_SAMPLES and self.sxx > 0 and self.syy > 0

    @property
    def beta(self):
        if not self.live:
            return self.beta0
        return min(2 * self.beta0, max(0.5 * self.beta0, self.sxy / self.sxx))

    @property
    def corr(self):
        return self.sxy / math.sqrt(self.sxx * self.syy) if self.live else self.corr0


# ============================================================ startup calibration
def calibrate_from_history(hours=HISTORY_HOURS):
    """Re-estimate beta / correlation of each pair from recorded books (research/data).
    Uses the last RECENT_MINUTES if that holds enough data (the market regime changes),
    otherwise the last `hours`. Keeps the presets if there is no data."""
    if _calibrate(RECENT_MINUTES / 60.0, RECENT_MIN_SAMPLES):
        return
    log.info("calibration: not enough data in the last %.0f min, using last %.1f h", RECENT_MINUTES, hours)
    _calibrate(hours, 200)


def _calibrate(hours, min_samples):
    try:
        import pandas as pd
    except ImportError:
        log.warning("pandas missing, using preset betas")
        return
    cutoff = time.time() - hours * 3600
    files = [f for f in sorted(glob.glob(os.path.join(DATA_DIR, "books_*.csv"))) if os.path.getmtime(f) >= cutoff]
    diffs = []
    for f in files:
        try:
            b = pd.read_csv(f, usecols=["book_ts", "instrument", "bid1_px", "ask1_px"]).dropna()
        except Exception as e:
            log.warning("calibration: cannot read %s: %s", f, e)
            continue
        if len(b) < 2000:
            continue
        b["ts"] = pd.to_datetime(b.book_ts, format="ISO8601", utc=True)
        b = b[b.ts >= pd.Timestamp(cutoff, unit="s", tz="UTC")]
        b["mid"] = (b.bid1_px + b.ask1_px) / 2
        m = b.set_index("ts").groupby("instrument").mid.resample("5s").last().unstack(0).ffill()
        diffs.append(m.diff().dropna())
    if not diffs:
        log.warning("calibration: no recorded data in the last %.1f h", hours)
        return False
    d = pd.concat(diffs)
    if len(d) < min_samples:
        return False
    log.info("calibration on %d recorded files, %d x 5s samples (last %.1f h):", len(diffs), len(d), hours)
    for f, p in PAIRS.items():
        lead = p["leader"]
        if f not in d or lead not in d:
            continue
        x, y = d[lead], d[f]
        beta = float((x * y).sum() / (x * x).sum())
        corr = float(x.corr(y))
        log.info("   %s -> %s  beta %.3f (preset %.3f)  corr %.2f", lead, f, beta, p["beta"], corr)
        if corr >= CORR_MIN:
            p["beta"], p["corr0"] = round(beta, 4), corr
        else:
            p["corr0"] = corr
            log.warning("   %s: historical correlation %.2f < %.2f -> pair starts disabled", f, corr, CORR_MIN)
    return True


# ============================================================ strategy
class Strategy:
    def __init__(self, exchange, clock=time.monotonic, record=True, rec_dir=None):
        self.ex, self.clock = exchange, clock
        self.instr = exchange.get_tradable_instruments()
        self.followers = [f for f in PAIRS if f in self.instr and PAIRS[f]["leader"] in self.instr]
        self.order = self.followers + sorted(i for i in self.instr if i not in self.followers)
        self.hist = {i: MidHistory() for i in self.instr}
        self.pair = {f: PairStats(PAIRS[f]["beta"], PAIRS[f].get("corr0", 0.8)) for f in self.followers}
        self.edge = {f: PAIRS[f]["edge"] for f in self.followers}
        self.limiter = RateLimiter(MSG_PER_SEC, clock)
        # learning state
        self.last_take, self.take_ids, self.pending = {}, set(), deque()
        self.last_take_side, self.lead_ok = {}, {}
        self.mk = {f: deque(maxlen=ADAPT_WINDOW) for f in self.followers}
        self.new_mk = {f: 0 for f in self.followers}
        self.pair_pause_until = {}
        self.mm_mk = {i: deque(maxlen=MM_WINDOW) for i in self.instr}
        self.mm_off_until, self.jump_until = {}, {}
        self.pub_pending = deque()                                   # (due, iid, side, price)
        self.pub_mk = {i: deque(maxlen=MM_PUB_WINDOW) for i in self.instr}
        self.mm_auto_on = set()
        # risk state
        self.pos_since, self.prev_pos, self.last_stopout = {}, {}, {}
        self.start_pnl, self.peak, self.mode, self.pause_until = None, 0.0, "normal", -1e9
        self.can_add, self.session_pnl, self.gross = True, 0.0, 0.0
        self.last_status, self.state = -1e9, {}
        kw = {"data_dir": rec_dir} if rec_dir else {}
        self.rec = MarketRecorder(exchange, self.instr, bot_files=True, tag="1540", **kw) if record else None
        log.info("stocks %s | pairs %s | MM on %s", self.order,
                 {f: PAIRS[f]["leader"] for f in self.followers}, sorted(MM_STOCKS) or "none")

    # ---------------------------------------------------------- orders
    def _insert(self, iid, side, price, vol, otype, reason):
        if vol <= 0 or not self.limiter.take():
            return None
        r = self.ex.insert_order(iid, price=price, volume=vol, side=side, order_type=otype)
        log.info("ORDER %s %s %s %d @ %.4f id=%s accepted=%s reason=%s",
                 iid, otype, side, vol, price, getattr(r, "order_id", None), r.success, reason)
        if self.rec:
            self.rec.record_order("insert", iid, side, price, vol, otype, response=r, reason=reason)
        if not r.success:
            log.warning("%s %s %s %d@%.2f rejected: %s", iid, otype, side, vol, price, r.error_reason)
        return r

    def _delete(self, iid, o, reason):
        if not self.limiter.take():
            return False
        r = self.ex.delete_order(iid, order_id=o.order_id)
        log.info("CANCEL %s %s %d @ %.4f id=%s accepted=%s reason=%s",
                 iid, o.side, o.volume, o.price, o.order_id, getattr(r, "success", None), reason)
        if self.rec:
            self.rec.record_order("delete", iid, o.side, o.price, o.volume, "limit",
                                  order_id=o.order_id, response=r, reason=reason)
        return True

    @staticmethod
    def _room(side, pos, orders):
        """Lots that may still be added on `side` so that even if every resting order on that
        side fills, the position stays within HARD_LIMIT."""
        resting = sum(o.volume for o in orders.values() if o.side == side)
        return HARD_LIMIT - resting - (pos if side == "bid" else -pos)

    # ---------------------------------------------------------- portfolio risk
    def _update_risk(self, now, positions):
        try:
            pnl = self.ex.get_pnl()
        except Exception:
            pnl = None
        if pnl is not None and not math.isnan(pnl):
            if self.start_pnl is None:
                self.start_pnl = pnl
            self.session_pnl = pnl - self.start_pnl
            self.peak = max(self.peak, self.session_pnl)
        if self.mode != "reduce_only" and self.session_pnl <= -MAX_SESSION_LOSS:
            self.mode = "reduce_only"
            log.error("RISK session PnL %.1f <= -%.0f -> REDUCE-ONLY until restart", self.session_pnl, MAX_SESSION_LOSS)
        elif self.mode == "normal" and self.peak - self.session_pnl >= MAX_DRAWDOWN:
            self.mode, self.pause_until = "paused", now + DRAWDOWN_PAUSE_S
            log.warning("RISK drawdown %.1f from peak %.1f -> no new risk for %.0fs",
                        self.peak - self.session_pnl, self.peak, DRAWDOWN_PAUSE_S)
        elif self.mode == "paused" and now >= self.pause_until:
            self.mode, self.peak = "normal", self.session_pnl
            log.info("RISK pause over, trading normally again")
        self.gross = sum(abs(p) * (self.hist[i].last or 0.0) for i, p in positions.items() if i in self.hist)
        self.can_add = self.mode == "normal" and self.gross < MAX_GROSS_NOTIONAL

        # holding time: restart the clock whenever the position grows or flips
        for iid in self.instr:
            p, q = positions.get(iid, 0), self.prev_pos.get(iid, 0)
            if p == 0:
                self.pos_since.pop(iid, None)
            elif q == 0 or abs(p) > abs(q) or (p > 0) != (q > 0):
                self.pos_since[iid] = now
            self.prev_pos[iid] = p

    # ---------------------------------------------------------- live learning
    def _markouts(self, now):
        while self.pending and self.pending[0][0] <= now:
            _, iid, s, price, vol, kind = self.pending.popleft()
            mid = self.hist[iid].last
            if mid is None:
                continue
            mk = s * (mid - price) / self.instr[iid].tick_size
            if self.rec:
                self.rec.record_signal(iid, {"markout_ticks": round(mk, 2), "kind": kind, "vol": vol})
            if kind == "mm":
                q = self.mm_mk[iid]
                q.extend([mk] * min(vol, 5))
                if len(q) >= MM_MIN_FILLS and sum(q) / len(q) < MM_STOP_MARKOUT:
                    log.warning("MM STOP %s passive markout %.2f ticks/lot -> reduce-only %.0fs",
                                iid, sum(q) / len(q), MM_STOP_S)
                    self.mm_off_until[iid] = now + MM_STOP_S
                    q.clear()
                continue
            log.info("MARKOUT %s take %+.2f ticks/lot after %.0fs", iid, mk, MARKOUT_S)
            self.mk[iid].extend([mk] * min(vol, 5))
            self.new_mk[iid] += 1
            if self.new_mk[iid] >= ADAPT_EVERY and len(self.mk[iid]) >= ADAPT_EVERY:
                self.new_mk[iid] = 0
                mean, old = sum(self.mk[iid]) / len(self.mk[iid]), self.edge[iid]
                if mean < PAUSE_MARKOUT:
                    self.pair_pause_until[iid] = now + PAIR_PAUSE_S
                    self.edge[iid] = min(EDGE_MAX, old + 2 * EDGE_UP)
                    self.mk[iid].clear()
                    log.warning("ADAPT %s takes losing %.2f -> pair paused %.0fs, edge %.2f->%.2f",
                                iid, mean, PAIR_PAUSE_S, old, self.edge[iid])
                elif mean < 0:
                    self.edge[iid] = min(EDGE_MAX, old + EDGE_UP)
                elif mean > GOOD_MARKOUT:
                    self.edge[iid] = max(EDGE_MIN, old - EDGE_DOWN)
                if self.edge[iid] != old:
                    log.info("ADAPT %s mean markout %.2f -> edge %.2f->%.2f", iid, mean, old, self.edge[iid])

    # ---------------------------------------------------------- fair value
    def _fair_value(self, iid, book, now, info):
        fv = microprice(book)
        if iid in self.pair:
            p, lead = self.pair[iid], PAIRS[iid]["leader"]
            dl = self.hist[lead].move(now, PAIRS[iid]["lag"])
            df = self.hist[iid].move(now, PAIRS[iid]["lag"])
            info.update(beta=round(p.beta, 3), corr=round(p.corr, 2))
            self.lead_ok[iid] = False
            if dl is not None and df is not None:
                gap = df - p.beta * dl     # + : follower too high vs leader -> should fall
                info["gap_ticks"] = round(gap / self.instr[iid].tick_size, 2)
                fv -= LEADLAG_WEIGHT * gap
                catch_up, lead_part = -gap, p.beta * dl
                # leader-driven: the leader moved in the direction of the expected catch-up
                # and explains at least LEADER_SHARE of it
                self.lead_ok[iid] = LEADER_SHARE <= 0 or (catch_up * lead_part > 0
                                                          and abs(lead_part) >= LEADER_SHARE * abs(catch_up))
                info["lead_ok"] = self.lead_ok[iid]
        return fv

    def _public_markouts(self, now):
        """Live passive markout of ALL public trades -> switch market making on/off per stock."""
        while self.pub_pending and self.pub_pending[0][0] <= now:
            _, iid, s, price = self.pub_pending.popleft()
            mid = self.hist[iid].last if iid in self.hist else None
            if mid is not None:
                self.pub_mk[iid].append(s * (mid - price) / self.instr[iid].tick_size)
        if not MM_AUTO:
            return
        for iid, q in self.pub_mk.items():
            if len(q) < MM_PUB_MIN_TRADES:
                continue
            mean = sum(q) / len(q)
            if iid not in self.mm_auto_on and mean >= MM_PUB_ENTER:
                self.mm_auto_on.add(iid)
                log.info("MM AUTO ON  %s: live passive markout %+.2f ticks over %d trades", iid, mean, len(q))
            elif iid in self.mm_auto_on and mean < MM_PUB_EXIT:
                self.mm_auto_on.discard(iid)
                log.info("MM AUTO OFF %s: live passive markout %+.2f ticks over %d trades", iid, mean, len(q))

    def save_state(self, now):
        """Persist what was learned live, so a restart continues from it."""
        import json
        wall = time.time()
        st = {"saved_at": wall, "pairs": {}}
        for f in self.followers:
            p = self.pair[f]
            st["pairs"][f] = {"edge": float(self.edge[f]), "beta": float(p.beta), "corr": float(p.corr),
                              "live": bool(p.live),
                              "paused_for": float(max(0.0, self.pair_pause_until.get(f, -1e9) - now))}
        try:
            with open(STATE_FILE + ".tmp", "w") as fh:
                json.dump(st, fh, indent=1)
            os.replace(STATE_FILE + ".tmp", STATE_FILE)
        except OSError as e:
            log.warning("state save failed: %s", e)

    def load_state(self):
        import json
        try:
            with open(STATE_FILE) as fh:
                st = json.load(fh)
        except (OSError, ValueError):
            return
        age = time.time() - st.get("saved_at", 0)
        if age > STATE_MAX_AGE_S:
            log.info("state file is %.0f min old, ignored", age / 60)
            return
        now = self.clock()
        for f, v in st.get("pairs", {}).items():
            if f not in self.pair:
                continue
            self.edge[f] = min(EDGE_MAX, max(EDGE_MIN, v["edge"]))
            if v.get("live"):   # live estimates beat the historical calibration
                self.pair[f].beta0, self.pair[f].corr0 = v["beta"], v["corr"]
            if v.get("paused_for", 0) > 0:
                self.pair_pause_until[f] = now + v["paused_for"]
            log.info("state restored (%.0fs old) %s: edge %.2f beta %.3f corr %.2f%s", age, f, self.edge[f],
                     self.pair[f].beta0, self.pair[f].corr0,
                     f" paused {v['paused_for']:.0f}s" if v.get("paused_for", 0) > 0 else "")

    def _pair_ok(self, iid, now):
        p = self.pair.get(iid)
        return (p is not None and p.corr >= CORR_MIN and now >= self.pair_pause_until.get(iid, -1e9))

    # ---------------------------------------------------------- one loop
    def step(self):
        now = self.clock()
        if self.rec:
            for fd in self.rec.record_market():
                log.info("FEED %s", fd.post)
            ticks = self.rec.new_ticks
        else:
            ticks = [t for iid in self.instr for t in self.ex.poll_new_trade_ticks(iid)]
        for t in ticks:   # passive side bought when the aggressor sold
            s = 1 if t.aggressor_side == "ask" else -1
            self.pub_pending.append((now + MARKOUT_S, t.instrument_id, s, t.price))

        positions = self.ex.get_positions()
        books = {}
        for iid in self.order:
            b = self.ex.get_last_price_book(iid)
            if b and b.bids and b.asks and b.asks[0].price > b.bids[0].price:
                books[iid] = b
                self.hist[iid].add(now, (b.bids[0].price + b.asks[0].price) / 2)
        for f, p in self.pair.items():
            lead = PAIRS[f]["leader"]
            if f in books and lead in books:
                p.update(now, self.hist[lead].last, self.hist[f].last)
        self._update_risk(now, positions)
        self._public_markouts(now)

        desired = {}
        for iid in self.order:
            if iid not in books:
                self.state[iid] = {"take": "invalid_book"}
                continue
            book, tick = books[iid], self.instr[iid].tick_size
            pos = positions.get(iid, 0)
            best_bid, best_ask = book.bids[0].price, book.asks[0].price
            info = {"pos": pos}
            fv = self._fair_value(iid, book, now, info)

            # ---- 1. lead-lag take
            if iid in self.pair:
                info.update(take="edge_below_threshold", threshold=self.edge[iid],
                            buy_edge=round((fv - best_ask) / tick, 2),
                            sell_edge=round((best_bid - fv) / tick, 2))
                if self.pair[iid].corr < CORR_MIN:
                    info["take"] = "correlation_below_threshold"
                elif now < self.pair_pause_until.get(iid, -1e9):
                    info["take"] = "markout_pause"
                elif not self.lead_ok.get(iid):
                    info["take"] = "lead_signal_unavailable_or_filtered"
                elif now - self.last_take.get(iid, -1e9) <= TAKE_COOLDOWN:
                    info["take"] = "cooldown"
            if (iid in self.pair and self._pair_ok(iid, now) and self.lead_ok.get(iid)
                    and now - self.last_take.get(iid, -1e9) > TAKE_COOLDOWN):
                edge = self.edge[iid]
                orders = self.ex.get_outstanding_orders(iid)
                side = None
                if fv - best_ask >= edge * tick:
                    side, px, avail = "bid", best_ask, book.asks[0].volume
                    vol = min(TAKE_SIZE, avail, TAKE_LIMIT - pos, self._room("bid", pos, orders))
                    adds_risk = pos >= 0
                elif best_bid - fv >= edge * tick:
                    side, px, avail = "ask", best_bid, book.bids[0].volume
                    vol = min(TAKE_SIZE, avail, TAKE_LIMIT + pos, self._room("ask", pos, orders))
                    adds_risk = pos <= 0
                if (side and side != self.last_take_side.get(iid)
                        and now - self.last_take.get(iid, -1e9) < REVERSE_COOLDOWN):
                    vol = min(vol, abs(pos)) if adds_risk is False else 0   # reduce only, never flip
                if side:
                    info["take"] = ("size_or_reverse_limit" if vol <= 0 else
                                    "portfolio_risk" if adds_risk and not self.can_add else "submit")
                if side and vol > 0 and (self.can_add or not adds_risk):
                    self.last_take[iid] = now
                    self.last_take_side[iid] = side
                    ed = (fv - px) / tick if side == "bid" else (px - fv) / tick
                    log.info("TAKE %s %s %d @ %.2f | fv %.3f edge %.1f | %s", iid,
                             "BUY" if side == "bid" else "SELL", vol, px, fv, ed, info)
                    r = self._insert(iid, side, px, vol, "ioc", f"lead-lag fv={fv:.4f} {info}")
                    if r is not None and r.success:
                        self.take_ids.add(r.order_id)
                        pos = self.ex.get_positions().get(iid, 0)

            # ---- 2. stop-out: position held too long -> exit with IOC
            since = self.pos_since.get(iid)
            if (pos != 0 and since is not None and now - since > MAX_HOLD_S
                    and now - self.last_stopout.get(iid, -1e9) > STOPOUT_RETRY_S
                    and best_ask - best_bid <= STOPOUT_MAX_SPREAD_TICKS * tick + 1e-9):
                self.last_stopout[iid] = now
                side = "ask" if pos > 0 else "bid"
                for o in list(self.ex.get_outstanding_orders(iid).values()):
                    if o.side == side:
                        self._delete(iid, o, "stop-out")
                px = best_bid if pos > 0 else best_ask
                vol = min(abs(pos), TAKE_SIZE)
                log.warning("STOP-OUT %s held %.0fs > %.0fs: %s %d @ %.2f", iid, now - since, MAX_HOLD_S,
                            "SELL" if pos > 0 else "BUY", vol, px)
                self._insert(iid, side, px, vol, "ioc",
                             f"max_hold held={now - since:.1f}s limit={MAX_HOLD_S}s pos={pos}")

            # ---- 3. passive quotes
            mm = ((iid in MM_STOCKS or iid in self.mm_auto_on) and self.can_add
                  and now >= self.mm_off_until.get(iid, -1e9))
            if mm:
                mv = self.hist[iid].move(now, 1.0)
                if mv is not None and abs(mv) > JUMP_GUARD_TICKS * tick:
                    if now >= self.jump_until.get(iid, -1e9):
                        log.info("JUMP GUARD %s %+.1f ticks in 1s, quotes pulled", iid, mv / tick)
                    self.jump_until[iid] = now + JUMP_GUARD_S
                mm = now >= self.jump_until.get(iid, -1e9)
            if mm or pos != 0:
                qfv = fv - SKEW_TICKS_PER_LOT * tick * pos
                half = max(MIN_HALF_TICKS * tick, VOL_MULT * self.hist[iid].sigma_1s)
                bid_px = min(round_down(qfv - half, tick), round(best_ask - tick, 6))
                ask_px = max(round_up(qfv + half, tick), round(best_bid + tick, 6))
                if mm:
                    bid_vol = max(0, min(QUOTE_SIZE, MM_SOFT_LIMIT - pos))
                    ask_vol = max(0, min(QUOTE_SIZE, MM_SOFT_LIMIT + pos))
                else:   # reduce-only: exit the position, never add
                    bid_vol = min(QUOTE_SIZE, -pos) if pos < 0 else 0
                    ask_vol = min(QUOTE_SIZE, pos) if pos > 0 else 0
                desired[iid] = {"bid": (bid_px, bid_vol), "ask": (ask_px, ask_vol)}
                info.update(fv=round(fv, 4), quote_fv=round(qfv, 4), half_ticks=round(half / tick, 2),
                            bid=bid_px, ask=ask_px, mm=mm)
            else:
                desired[iid] = {"bid": (0.0, 0), "ask": (0.0, 0)}
            self.state[iid] = info
            if self.rec and iid in self.pair:
                self.rec.record_signal(iid, info)

        # ---- 4. cancel unwanted orders first (stale quotes are what gets picked off)
        for iid in self.order:
            if iid not in desired:
                continue
            orders = self.ex.get_outstanding_orders(iid)
            for o in list(orders.values()):
                px, vol = desired[iid][o.side]
                same = [x for x in orders.values() if x.side == o.side]
                if not (vol > 0 and len(same) == 1 and abs(o.price - px) < 1e-9):
                    reason = "side_disabled" if vol <= 0 else "duplicate_side" if len(same) != 1 else "price_changed"
                    self._delete(iid, o, f"{reason} target_price={px} target_size={vol}")

        # ---- 5. insert missing quotes
        positions = self.ex.get_positions()
        for iid in self.order:
            if iid not in desired:
                continue
            pos, orders = positions.get(iid, 0), self.ex.get_outstanding_orders(iid)
            for side in ("bid", "ask"):
                px, vol = desired[iid][side]
                if vol > 0 and not any(o.side == side for o in orders.values()):
                    info = self.state[iid]
                    role = "market_make" if info["mm"] else "inventory_exit"
                    self._insert(iid, side, px, min(vol, self._room(side, pos, orders)), "limit",
                                 f"{role} pos={pos} fv={info['fv']} quote_fv={info['quote_fv']} half_ticks={info['half_ticks']}")

        # ---- 6. fills -> markouts
        for iid in self.order:
            trades = self.rec.record_fills(iid) if self.rec else self.ex.poll_new_trades(iid)
            for t in trades:
                log.info("FILL %s %s %d @ %.2f id=%s", iid, t.side, t.volume, t.price, t.order_id)
                s = 1 if t.side == "bid" else -1
                if t.order_id in self.take_ids:
                    self.pending.append((now + MARKOUT_S, iid, s, t.price, t.volume, "take"))
                elif iid in MM_STOCKS or iid in self.mm_auto_on:
                    self.pending.append((now + MARKOUT_S, iid, s, t.price, t.volume, "mm"))
        self._markouts(now)

        if self.rec:
            self.rec.record_status()
            self.rec.flush()
            if now - getattr(self, "last_save", -1e9) > STATE_SAVE_EVERY:
                self.last_save = now
                self.save_state(now)
        if now - self.last_status > STATUS_EVERY:
            self.last_status = now
            self._status(positions, now)
            log.info("DECISION %s", {f: self.state.get(f, {}) for f in self.followers})

    def _status(self, positions, now):
        pos = " ".join(f"{k}:{v}" for k, v in sorted(positions.items()) if v) or "flat"
        pairs = []
        for f in self.followers:
            m = self.mk[f]
            flags = "" if self._pair_ok(f, now) else ",OFF"
            pairs.append(f"{f}(b={self.pair[f].beta:.2f},c={self.pair[f].corr:.2f},gap={self.state.get(f, {}).get('gap_ticks', '-')},"
                         f"edge={self.edge[f]:.2f},mk={sum(m) / len(m):+.1f}{flags})" if m else
                         f"{f}(b={self.pair[f].beta:.2f},c={self.pair[f].corr:.2f},gap={self.state.get(f, {}).get('gap_ticks', '-')},"
                         f"edge={self.edge[f]:.2f}{flags})")
        mm_on = sorted((MM_STOCKS | self.mm_auto_on) - {i for i, t in self.mm_off_until.items() if t > now})
        log.info("PnL session %+.1f (peak %+.1f) | mode %s | gross %.0f | %s | %s | MM %s",
                 self.session_pnl, self.peak, self.mode, self.gross, pos, " ".join(pairs), mm_on or "-")

    def close(self):
        if self.rec:
            try:
                self.rec.record_status(force=True)   # fails if we were kicked off: then skip it
            except Exception as e:
                log.info("final status not recorded (%s)", e)
            self.rec.close()


# ============================================================ main
def main():
    from optibook.synchronous_client import Exchange

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("mm_bot_15_40.log")])
    logging.getLogger("client").setLevel(logging.ERROR)

    calibrate_from_history()      # before connecting: uses the data recorded so far

    exchange = Exchange(max_nr_trade_history=1000)
    exchange.connect()
    time.sleep(1.0)
    bot = Strategy(exchange)
    bot.load_state()
    log.info("recording to research/data/*_%s.csv", bot.rec.stamp)
    errors = 0
    try:
        while True:
            if not exchange.is_connected():
                log.error("Disconnected (another program logged in with our account?). Exiting.")
                sys.exit(1)
            try:
                bot.step()
                errors = 0
            except Exception:
                errors += 1
                log.error("loop error %d/%d:\n%s", errors, MAX_CONSECUTIVE_ERRORS, traceback.format_exc())
                if errors >= MAX_CONSECUTIVE_ERRORS:
                    log.error("too many consecutive errors, exiting")
                    sys.exit(1)
            time.sleep(LOOP_SLEEP)
    except KeyboardInterrupt:
        log.info("Stopped by user (orders are cancelled on disconnect, positions remain).")
    finally:
        bot.save_state(bot.clock())
        bot.close()


if __name__ == "__main__":
    main()
