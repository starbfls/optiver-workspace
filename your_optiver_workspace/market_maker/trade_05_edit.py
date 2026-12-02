"""
trade_05_edit -- trade_05 with stricter order and inventory reconciliation
==================================================================
The strategy notes and replay figures below describe the inherited trade_05
baseline. See trade_05_audit.py for matched offline comparisons.

Named public trades (post-reset) show the leaders carry inventory: per stock their
position swings by 160-313 lots (std 33-85) and is still ~85-95% in place after 30 s
(autocorrelation). We turned positions over within seconds (autocorr 0.05-0.23).
Their net delta is 29-49% of gross: they do not hedge the pairs.
Speed: our event IOCs already leave at +15 ms after the second (team-043 trades at
+24 ms); the remaining limit is the workspace's >= 0.2 s sleep, so nothing to gain there.

Changes vs trade_04 (replay, all sessions, impact 0.5):
  max_hold_s   15 -> 60 s   +4871 -> +5549, worst DD 124 -> 124, 25 sessions better / 4 worse
                            (30 s +5402, 120 s +5539: a plateau, not a lucky value)
  single_lots  15 -> 40     with the above: +6545, worst DD 213, 24 better / 5 worse
                            (AMD +398 -> +1214, MU +172 -> +439)
  Rejected: exit_scale 2.5 (+5777 but DD 156, AMD worse).
Bigger, longer positions = bigger swings: a drawdown of ~200 inside a session is possible.

-----------------------------------------------------------------------------------------
trade_04 -- trade_03 + a slow "fair price" layer that holds positions for minutes
==================================================================================
fast layer (unchanged from trade_03): lead-lag ML signal, clock-aligned wake-ups, bold
  sweeps in the 60 ms after each leader-move instant, take-profit at 1.75x the prediction.
slow layer (new, class SlowFair): fair price = rolling 10 min mean of the mid (1 s
  samples). Prices of the non-followers mean-revert over minutes (variance ratio at
  300 s: MU 0.72, AMD 0.85; 1 = random walk). |z| > 2.5 -> target position of 15 lots
  against the deviation, held until the price is back at fair value (z = 0), stop at
  |z| > 4.5 or after 10 min. Only AMD and MU: the others lost in the replay.
  The slow layer outputs TARGET positions; the fast layer trades around them (all its
  decisions use position - target) and moves the real position to the target, passively
  at fair value first, by IOC after slow_exec_s.

Replay, all 34 sessions, impact 0.5:  fast only +4239  ->  fast + slow(AMD, MU) +4871,
  worst drawdown unchanged (124.8), 12 sessions better / 6 worse. AMD -0 -> +398,
  MU +22 -> +172. Tested and rejected: hedged pair stat-arb (-1077), reversion on
  AVGO / NVDA / VRT.

Notes: the slow layer needs ~5 min of samples after a (re)start before it trades.
       --set slow=false gives exactly trade_03.
-----------------------------------------------------------------------------------------
trade_03 -- trade_02 + wake-ups aligned to the exchange clock (learned from the leaders)
=========================================================================================
What the winners do (named public trades recorded 22:01 onwards, 60 participants):
  * The money comes from LivelyLasagnas, the organiser's passive market maker in the
    three followers (-123k after the 23:08 reset). Its quotes go stale when a leader
    jumps; the top team (team-043, +17k in 120 min) sweeps them with 80-100 lot IOCs.
  * Prices move on a clock: leader jumps happen at the start of each second (smaller
    wave at .5 s). Aggressor profit on the followers, all teams, by ms within the second:
        0-25 ms +5.3 t/lot | 25-50 ms +6.0 | 50-100 +0.4 | 100-500 -0.3..-0.8 | 500-550 +2.4
    team-043 places 84% of its aggressive volume in the first 50 ms. We (team-067) placed
    almost nothing there: our 0.2 s loop woke at random phases.
  -> trade_03 wakes at .012 / .250 / .512 / .750 of every exchange second (each sleep is
     still >= 0.2 s, as the workspace requires), so the decision right after each price
     move is made inside the profitable 50 ms window instead of 0-200 ms later.

  The replay CANNOT validate this: recorded books are 0.2 s snapshots, and the stale
  quotes of the first 25 ms are already gone in them (replay: phases +518 vs fixed +621).
  Judge it live: compare take markouts ("mk {'take': ...}" in the PnL lines) with trade_02.

-----------------------------------------------------------------------------------------
trade_02 -- the version I would run: impact-aware sizing on the proven lead-lag edge
====================================================================================
Design principles (each one measured on data the model never saw):

  1. ONE real edge, exploited hard. Followers lag their leaders by 1-5 s
     (NVDA->SNDK, AVGO->NBIS, MU->CRWV). Ridge + gradient-boosted-tree ensemble predicts
     the 5 s move (OOS IC 0.3-0.5). The five other stocks are inputs, not trades: on
     them neither taking nor passive quoting made money (tested both ways).
  2. Size where the edge is, but assume our orders move the price. The replay cannot
     see our own impact, so sizes were chosen under an explicit impact model
     (trade_23_sim.py, SIM_IMPACT=k: extra cost k * lots/touch ticks per lot):
                          no impact            impact 0.5           impact 1.0
       60 lots            +415/+21/+189        +366/+16/+178        +316/+12/+166
       100 lots           +773/+48/+349        +655/+38/+318        +538/+28/+287
       100 lots, liq 0.3  +704/+55/+325        +621/+49/+301        +538/+42/+277
       (18-22h / 22-23h / after-reset data). 100 lots wins at every impact level;
       capping each IOC at 30% of visible liquidity costs nothing once impact exists
       and is best on the quiet 22-23h data -> chosen.
  3. Let winners run: take profit at 1.75x the prediction (large predictions are
     shrunk; realised move ~1.4x on |pred| >= 1 tick).
  4. Noise control: thresholds scale with short/long volatility; persistence filters
     were tested and rejected (the edge decays within one 0.2 s loop).
  5. Protect what was made: profit lock (>35% give-back of a +60 session -> 5 min
     reduce-only), drawdown pause, session-loss stop, reset detection on restart.

  Expect larger swings than trade_23: drawdowns of 30-60 are possible inside a
  profitable session. No strategy guarantees profit.

  Run:      /opt/venv/bin/python trade_02.py   [--duration 30 for the competition]
  Backtest: /opt/venv/bin/python trade_23_sim.py --bot trade_02   (SIM_IMPACT=0.5 to stress)
  Retrain:  /opt/venv/bin/python trade_23_train.py   (model shared: trade_23_model.json)

--------------------------------------------------------------------------- trade_23 notes

trade_23 -- high-frequency ML trader for Optibook: ridge + gradient-boosted-tree ensemble
==========================================================================================
Universe: AMD AVGO CRWV MU NBIS NVDA SNDK VRT (tick 0.1, +-100 lots per stock).
Self-contained: trade_23.py + gbdt.py (+ trade_23_train.py / trade_23_sim.py offline).

与 trade_22 的区别 (为提高交易频率而重新设计)
--------------------------------------------
  1. 模型: 线性岭回归 (在线学习)  +  梯度提升树 GBDT (纯 numpy, 非线性/因子交互)
     的集成。树只用在跟随股的 5 秒预测上, 权重由按时间分块的交叉验证选出
     (训练集里树在非跟随股上会产生假信号, 故不用)。
  2. 分层门槛: 跟随股 (SNDK/NBIS/CRWV, 领先-滞后+统计套利 alpha) 门槛 0.3 tick,
     其余股票 1.0 tick -> 多做有把握的小单, 不在弱信号股票上乱交易。
  3. 信心仓位: 门槛处 10 手, 每多 0.5 tick 预期收益 +10 手, 单笔最多 30 手。
  样本外回测 (18:00 前训练, 18:00 后 97 分钟测试):
     trade_22  83 笔主动单  +213.5  最大回撤 9.5
     trade_23 170 笔主动单  +272.5  最大回撤 9.0  亏损会话 0/6

五类思想 -> 因子族 (模型按股票自动决定权重与正负号)
  [一] 趋势跟踪   ret1 / ret2 / ret5 / ret30         权重为正 = 动量   (NBIS)
  [二] 均值回归   ret0.4 / dev30 / dev120            权重为负 = 回归   (CRWV, SNDK)
  [三] 统计套利   pair30 / pair120 / gap3            跟随股相对领涨股价差的回归
                  lead0.4 .. lead5 / lead_micro       领先-滞后: NVDA->SNDK, AVGO->NBIS, MU->CRWV
  [四] 多因子     obi1 / obi3 / micro / wall / flow / sp   订单簿与成交流微观结构因子
  [五] 高频执行   0.2s 循环, IOC 多档扫单, 先撤后挂, 自限速, 硬风控

TRADING LOGIC (per stock, every loop)
-------------------------------------
  alpha  = ensemble prediction of the mid move over 5 s, in ticks; fv = mid + alpha*tick
  TAKE   fv beyond the far touch by >= theta -> IOC, may sweep levels while edge >= sweep_edge;
         theta scales with (30 s / 10 min realised volatility), clipped to 0.7-2x;
         target position = take_unit * (1 + extra_edge / size_step), capped by max_pos
  EXIT   passive offer at mid + exit_scale * 5 s alpha (1.5: undoes ridge shrinkage of
         large predictions); IOC on signal reversal, stop
         loss, or max_hold_s without supporting alpha
  QUOTE  (optional --quote) alpha-gated passive quotes -- lost money in replay, off

RISK
----
  order   : worst-case limit check (position + resting orders <= 100), own volume removed
            from the book before features, no self-crossing, message cap
  stock   : max position, adaptive theta from live take markouts, pause when losing,
            model-health gate (live IC), stale/invalid book -> pull quotes
  account : gross notional cap, drawdown pause, session loss -> reduce-only,
            --duration: reduce-only then IOC flatten before the end
  ops     : exceptions logged and skipped, learned state saved (trade_23_state.json),
            market data recorded to research/data/*_t23.csv for retraining

RUN
---
  cd market_maker
  /opt/venv/bin/python trade_23_train.py                 # (re)train ridge + trees (~3 min)
  /opt/venv/bin/python trade_23_sim.py                   # replay backtest, no connection
  /opt/venv/bin/python trade_23.py                       # live
  /opt/venv/bin/python trade_23.py --duration 30         # competition: flatten before 30 min
  /opt/venv/bin/python trade_23.py --dry-run             # live signals, no orders
  /opt/venv/bin/python trade_23.py --set take_edge=0.5   # override any CONFIG key
Only ONE program may be connected per team: stop any other bot first.
"""

import argparse
import bisect
import json
import logging
import math
import os
import sys
import time
import traceback
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gbdt import GBDT  # noqa: E402  pure-numpy gradient-boosted trees (same folder)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "trade_23_model.json")   # shared model (retrain: trade_23_train.py)
STATE_FILE = os.path.join(HERE, "trade_05_edit_state.json")
log = logging.getLogger("trade_05_edit")
HARD_LIMIT = 100
MESSAGE_LIMIT = 15

# ============================================================== feature definition
# Shared by live trading, training and the simulator -- change here only.
PAIRS = {"SNDK": "NVDA", "NBIS": "AVGO", "CRWV": "MU"}   # follower -> leader
WALL_LOTS = 500
BOOK_LEVELS = 5
OWN_RET = (0.4, 1.0, 2.0, 5.0, 30.0)
LEAD_RET = (0.4, 1.0, 2.0, 3.0, 5.0)
EMA_TAUS = (30.0, 120.0)
FLOW_WINDOWS = (1.0, 5.0)
FLOW_PRIOR_LOTS = 20.0
HISTORY_KEEP_S = 35.0
WARMUP_S = 5.0

BASE_NAMES = (["obi1", "obi3", "micro", "wall", "sp"]
              + [f"ret{w:g}" for w in OWN_RET]
              + [f"dev{t:g}" for t in EMA_TAUS]
              + [f"flow{w:g}" for w in FLOW_WINDOWS])
PAIR_NAMES = ([f"lead{w:g}" for w in LEAD_RET] + ["gap3"]
              + [f"pair{t:g}" for t in EMA_TAUS] + ["lead_micro", "lead_obi"])


def feature_names(stock):
    return BASE_NAMES + (PAIR_NAMES if stock in PAIRS else [])


# ============================================================== configuration
CONFIG = dict(
    hard_limit=100, loop_sleep=0.2, msg_per_sec=15, status_every=10.0,
    # model / online learning
    take_horizon=5.0, quote_horizon=1.0, exit_horizon=5.0, online=True,
    prior_seconds=900.0,          # prior worth this many seconds of live data
    forget_halflife_s=900.0,      # live sufficient statistics decay
    refit_every_s=10.0, label_clip=8.0,
    health_halflife_s=600.0, health_min_s=300.0, min_live_ic=0.03,
    # taking
    take_edge=0.3, take_edge_other=1.0, take_edge_min=0.3, take_edge_max=3.0,
    sweep_edge=0.3, max_sweep_ticks=3, take_unit=20, size_step=0.5, max_take=60, take_cooldown=0.6,
    use_trees=True,
    fast=True,
    # 60 lots on the two followers with the strongest edge (user choice 23:13): 18-22h
    # +302 -> +393 at DD 10 -> 11.5; tonight's live data +17 -> +12 (DD 14 -> 20).
    max_pos={"SNDK": 100, "NBIS": 100, "CRWV": 60}, max_pos_default=20,     # trade_01: exchange max on the two best followers
    # exits
    exit_edge=0.0, max_hold_s=60.0,                 # trade_05: 15 -> 60 s (top teams hold for minutes)
    hold_alpha=0.5, stop_loss_ticks=5.0,
    exit_size=20, exit_skew=0.02, exit_retry_s=1.0, exit_max_spread=3,
    # exit_scale: on predictions >= 1 tick the realised 5 s move is ~1.4x the prediction
    # (OOS slope SNDK 1.42 NBIS 1.40 CRWV 1.38: ridge shrinkage) -> offers sat too close.
    # 1.25 (conservative) improved both held-out sets: 18-22h +272->+294, live 22h+ +6->+11.
    # exit_premium / exit_min_hold_s were not consistent across the two sets -> kept off.
    # 23:35 update: 1.5 (close to the measured 1.4) improved all three data sets incl. the
    # post-reset session with a big SNDK move: 18-22h +393->+410, 22-23h +12->+16, 23:08+ +195->+203.
    exit_scale=1.75, exit_premium=0.0, exit_min_hold_s=0.0,                  # trade_01: let winners run further
    # passive alpha-gated quoting
    quote=False, quote_size=5, quote_edge=0.8, quote_keep_edge=0.6, quote_max_pos=10,
    # passive quotes only where public passive fills paid in BOTH tested sessions (live
    # 22h+ and 20h): MU NVDA AMD VRT. Never the followers (picked off by lead-lag traders).
    quote_stocks=["AMD", "MU", "NVDA", "VRT"], quote_wall_max=None,
    # markout adaptation
    markout_s=5.0, adapt_every=4, adapt_window=12, health_on_margin=0.02,
    # noise controls (defaults = original behaviour)
    confirm_loops=1,                 # take only after N consecutive loops of the same signal
    # vol_exp=1: theta *= clip(sd_30s / sd_10min, 0.7, 2). Improved both held-out sets
    # (18-22h +294->+302, live 22h+ +11->+17, DD 16.4->14.0). confirm_loops 2/3 cost
    # 40-60% (the lead-lag edge decays within a loop) -> kept at 1.
    vol_exp=1.0, vol_short_s=30.0, vol_long_s=600.0, vol_clip=(0.7, 2.0),
    adapt_up=0.25, adapt_down=0.1, good_markout=1.5, pause_markout=-1.5, pause_s=120.0,
    # account risk
    max_gross_notional=35000.0,
    max_drawdown=150.0, drawdown_pause_s=180.0,
    liq_frac=0.3,                    # max share of visible liquidity one IOC may take (robust under impact)
    # wake-up phases within each exchange second. Leader prices move in the first ~150 ms
    # of a second (and a smaller wave at .5 s); the top team's sweeps land at +25 ms.
    # Waking a few ms after those instants instead of at a random phase. None = old fixed sleep.
    phases=[0.012, 0.25, 0.512, 0.75],
    # ---- slow fair-value layer (SlowFair); targets are executed by the fast layer
    slow=True, slow_sample_s=1.0, slow_window_s=600.0, slow_min_frac=0.5,
    # Replay of all 34 sessions (SIM_IMPACT=0.5), fast layer alone = +4239:
    #   pairs + singles(5) +3400 | pairs only +3162 | pairs, no stop +2046 (DD 1293!)
    #   singles(5) only +4433 | singles AMD+MU only +4871 (12 sessions better, 6 worse, DD unchanged)
    # Hedged pair trading looked great at mid prices but loses after real execution and
    # fights the fast lead-lag layer -> off (pair_lots=0). AVGO/NVDA/VRT reversion lost.
    pair_entry_z=2.0, pair_lots=0,                   # follower lots per pair signal (+beta x leader); 0 = off
    single_stocks=["AMD", "MU"], single_entry_z=2.5, single_lots=40,   # trade_05: 15 -> 40
    slow_exit_z=0.0, slow_stop_z=4.5, slow_max_hold_s=600.0, slow_cooldown_s=120.0,
    slow_max_pos=60, slow_exec_s=5.0,                # IOC toward the target after this many s
    # ---- bold mode inside the event windows (followers only)
    quote_window=[0.0, 1.0],         # [from, to) of the second in which quotes may rest
    bold=True, event_phases=[0.0, 0.5], event_window_s=0.06,
    event_theta_mult=0.5,            # half the threshold
    event_max_take=100, event_liq_frac=1.0, event_sweep_ticks=5,   # sweep all stale quotes
    max_session_loss=400.0, stale_book_s=5.0,
    # ---- trade_01 profit protection (defaults off; set below after the backtests)
    ramp_pnl=0.0, ramp_mult=1.0,             # size_mult = ramp_mult until session PnL >= ramp_pnl
    lock_start=60.0, lock_giveback=0.35, lock_pause_s=300.0,  # profit lock ON: >35% give-back of a +60 session -> 5 min reduce
    state_max_age_s=1200.0, state_save_every=30.0,
    reset_jump=0.03,                 # any stock >3% away from the saved price -> reset, ignore state
)

# --sensitive preset (tested with SIM_IMPACT=0.5 on 18-22h / 22-23h / after-reset data):
#   default    +621 DD 39 118 takes | +48.5 DD 38 17 takes | +301 DD 16 22 takes
#   sensitive  +476 DD 18 180 takes | +32.2 DD 21 40 takes | +214 DD 3.4 39 takes
SENSITIVE = dict(take_edge=0.1, take_edge_min=0.1, take_unit=5, size_step=0.25)


def next_wake(now, phases, min_gap=0.2):
    """Earliest time >= now + min_gap whose fractional second is one of `phases`
    (keeps the workspace rule of sleeping >= 0.2 s every loop)."""
    base = math.floor(now)
    best = None
    for k in (0, 1, 2):
        for p in phases:
            t = base + k + p
            if t >= now + min_gap - 1e-9 and (best is None or t < best):
                best = t
    return best


# ============================================================== small helpers
class RateLimiter:
    def __init__(self, per_sec, clock):
        self.per_sec, self.clock, self.sent = per_sec, clock, deque()

    def left(self):
        now = self.clock()
        while self.sent and now - self.sent[0] >= 1.0:
            self.sent.popleft()
        return self.per_sec - len(self.sent)

    def take(self, reserve=0):
        if self.left() <= reserve:
            return False
        self.sent.append(self.clock())
        return True


def round_down(p, tick):
    return round(math.floor(p / tick + 1e-9) * tick, 6)


def round_up(p, tick):
    return round(math.ceil(p / tick - 1e-9) * tick, 6)


class Level:
    __slots__ = ("price", "volume")

    def __init__(self, price, volume):
        self.price, self.volume = price, volume


class CleanBook:
    """Top levels of a book with our own resting volume removed."""
    __slots__ = ("bids", "asks", "timestamp")

    def __init__(self, bids, asks, timestamp=None):
        self.bids, self.asks, self.timestamp = bids, asks, timestamp


def clean_book(book, own_orders=None):
    """Book without our own orders (top BOOK_LEVELS); None if a side is empty or crossed."""
    if book is None or not book.bids or not book.asks:
        return None
    own = {}
    for o in (own_orders or {}).values():
        k = (o.side, round(o.price, 6))
        own[k] = own.get(k, 0) + o.volume

    def side(levels, name):
        out = []
        for lv in levels:
            v = lv.volume - own.get((name, round(lv.price, 6)), 0)
            if v > 0:
                out.append(Level(lv.price, v))
                if len(out) >= BOOK_LEVELS:
                    break
        return out

    bids, asks = side(book.bids, "bid"), side(book.asks, "ask")
    if not bids or not asks or asks[0].price <= bids[0].price:
        return None
    return CleanBook(bids, asks, getattr(book, "timestamp", None))


def book_mid(b):
    return 0.5 * (b.bids[0].price + b.asks[0].price)


# ============================================================== feature engine
class _Buf:
    """Time-stamped samples with O(log n) look-back."""
    __slots__ = ("t", "v")

    def __init__(self):
        self.t, self.v = [], []

    def add(self, t, v):
        if self.t and t <= self.t[-1]:
            self.v[-1] = v
            return
        self.t.append(t)
        self.v.append(v)
        if self.t[0] < t - HISTORY_KEEP_S - 10.0:
            i = bisect.bisect_left(self.t, t - HISTORY_KEEP_S)
            del self.t[:i]
            del self.v[:i]

    def ago(self, now, w):
        i = bisect.bisect_right(self.t, now - w + 1e-6) - 1
        return self.v[i] if i >= 0 else None

    def span(self, now):
        return now - self.t[0] if self.t else 0.0


class _StockState:
    def __init__(self):
        self.mids = _Buf()
        self.ema = {}
        self.last_t = None
        self.flow = deque()
        self.ok = False
        self.mid = self.obi1 = self.obi3 = self.micro = self.wall = self.sp = 0.0
        self.pema, self.pair_t = {}, None


class FeatureEngine:
    """Per-stock factor vectors from successive (clean) books and public trades."""

    def __init__(self, ticks, betas):
        self.tick = dict(ticks)
        self.pairs = {f: l for f, l in PAIRS.items() if f in ticks and l in ticks and f in betas}
        self.beta = dict(betas)
        self.st = {s: _StockState() for s in ticks}

    def update(self, now, books, trades):
        """books: stock -> CleanBook or None; trades: stock -> new TradeTicks."""
        for s, st in self.st.items():
            for tr in trades.get(s, ()):
                sg = 1.0 if tr.aggressor_side == "bid" else -1.0 if tr.aggressor_side == "ask" else 0.0
                st.flow.append((now, sg * tr.volume, float(tr.volume)))
            while st.flow and st.flow[0][0] < now - FLOW_WINDOWS[-1] - 1e-9:
                st.flow.popleft()
            b = books.get(s)
            st.ok = b is not None
            if b is None:
                continue
            tk = self.tick[s]
            bb, bv, ba, av = b.bids[0].price, b.bids[0].volume, b.asks[0].price, b.asks[0].volume
            mid = 0.5 * (bb + ba)
            tot = bv + av
            st.obi1 = (bv - av) / tot if tot > 0 else 0.0
            cb = sum(min(x.volume, WALL_LOTS - 1) for x in b.bids[:3])
            ca = sum(min(x.volume, WALL_LOTS - 1) for x in b.asks[:3])
            st.obi3 = (cb - ca) / (cb + ca) if cb + ca > 0 else 0.0
            st.micro = ((bb * av + ba * bv) / tot - mid) / tk if tot > 0 else 0.0
            wb = next((x.price for x in b.bids if x.volume >= WALL_LOTS), None)
            wa = next((x.price for x in b.asks if x.volume >= WALL_LOTS), None)
            st.wall = (0.5 * (wb + wa) - mid) / tk if wb is not None and wa is not None else 0.0
            st.sp = (ba - bb) / tk - 1.0
            dt = now - st.last_t if st.last_t is not None else None
            for tau in EMA_TAUS:
                if dt is None or tau not in st.ema:
                    st.ema[tau] = mid
                else:
                    st.ema[tau] += -math.expm1(-dt / tau) * (mid - st.ema[tau])
            st.mid, st.last_t = mid, now
            st.mids.add(now, mid)
        for f, l in self.pairs.items():
            a, b = self.st[f], self.st[l]
            if not (a.ok and b.ok):
                continue
            ps = a.mid - self.beta[f] * b.mid
            dt = now - a.pair_t if a.pair_t is not None else None
            for tau in EMA_TAUS:
                if dt is None or tau not in a.pema:
                    a.pema[tau] = ps
                else:
                    a.pema[tau] += -math.expm1(-dt / tau) * (ps - a.pema[tau])
            a.pair_t = now

    def vector(self, s, now):
        st = self.st[s]
        if not st.ok or st.mids.span(now) < WARMUP_S:
            return None
        tk = self.tick[s]
        v = [st.obi1, st.obi3, st.micro, st.wall, st.sp]
        for w in OWN_RET:
            old = st.mids.ago(now, w)
            v.append((st.mid - old) / tk if old is not None else 0.0)
        for tau in EMA_TAUS:
            v.append((st.mid - st.ema[tau]) / tk)
        for w in FLOW_WINDOWS:
            sv = tv = 0.0
            for t, a, b in st.flow:
                if t > now - w - 1e-9:
                    sv += a
                    tv += b
            v.append(sv / (tv + FLOW_PRIOR_LOTS))
        if s in PAIRS:
            l = self.pairs.get(s)
            if l is None:
                return None
            L = self.st[l]
            if not L.ok or L.mids.span(now) < WARMUP_S or not st.pema:
                return None
            beta = self.beta[s]
            lead = {}
            for w in LEAD_RET:
                old = L.mids.ago(now, w)
                lead[w] = beta * (L.mid - old) / tk if old is not None else 0.0
                v.append(lead[w])
            own3 = st.mids.ago(now, 3.0)
            v.append(((st.mid - own3) / tk if own3 is not None else 0.0) - lead[3.0])
            ps = st.mid - beta * L.mid
            for tau in EMA_TAUS:
                v.append((ps - st.pema[tau]) / tk)
            v.append(beta * L.micro * self.tick[l] / tk)
            v.append(L.obi1)
        return np.asarray(v, dtype=float)


# ============================================================== machine learning
class OnlineRidge:
    """Ridge regression trained offline (prior) and updated online.

    Posterior mean of a Bayesian linear model whose prior is `prior_n` pseudo-samples
    from the training distribution (precision P0 = C0 + lambda I, mean w0), plus live
    samples weighted by exponential forgetting:
        w = (prior_n P0 + S)^-1 (prior_n P0 w0 + r),  S = sum l^age z z',  r = sum l^age z y
    """

    def __init__(self, w0, P0, prior_n, lam):
        self.w0 = np.asarray(w0, float)
        self.P0 = np.asarray(P0, float)
        self.prior_n, self.lam = prior_n, lam
        k = len(self.w0)
        self.S, self.r, self.n = np.zeros((k, k)), np.zeros(k), 0.0
        self.w = self.w0.copy()

    def update(self, z, y):
        self.S *= self.lam
        self.r *= self.lam
        self.n = self.n * self.lam + 1.0
        self.S += np.outer(z, z)
        self.r += z * y

    def refit(self):
        A = self.prior_n * self.P0 + self.S
        b = self.prior_n * self.P0 @ self.w0 + self.r
        try:
            w = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return
        if np.all(np.isfinite(w)):
            self.w = w


class _Health:
    """Exponentially weighted live correlation between predictions and outcomes."""
    __slots__ = ("a", "spy", "spp", "syy", "n")

    def __init__(self, lam):
        self.a, self.spy, self.spp, self.syy, self.n = lam, 0.0, 0.0, 0.0, 0.0

    def add(self, p, y):
        a = self.a
        self.spy = a * self.spy + p * y
        self.spp = a * self.spp + p * p
        self.syy = a * self.syy + y * y
        self.n = a * self.n + 1.0

    @property
    def ic(self):
        d = math.sqrt(self.spp * self.syy)
        return self.spy / d if d > 0 else 0.0


class ModelBank:
    """All per-stock, per-horizon models + delayed-label online learning."""

    def __init__(self, path, cfg=None, loop_dt=None):
        c = dict(CONFIG, **(cfg or {}))
        with open(path) as fh:
            spec = json.load(fh)
        self.cfg, self.meta = c, spec.get("meta", {})
        self.horizons = sorted(float(h) for h in spec["horizons"])
        for need in (c["take_horizon"], c["quote_horizon"], c["exit_horizon"]):
            if need not in self.horizons:
                raise ValueError(f"model has horizons {self.horizons}, config needs {need}")
        dt = loop_dt or c["loop_sleep"]
        prior_n = c["prior_seconds"] / dt
        lam = 0.5 ** (dt / c["forget_halflife_s"])
        hlam = 0.5 ** (dt / c["health_halflife_s"])
        self.specs, self.models, self.health, self.static = {}, {}, {}, {}
        self.trees, self.w_tree = {}, {}            # (stock, horizon) -> GBDT, blend weight
        self.betas = {}
        for s, sp in spec["stocks"].items():
            names = sp["names"]
            if names != feature_names(s):
                raise ValueError(f"{s}: model features {names} != code features {feature_names(s)}; retrain")
            self.specs[s] = {k: np.asarray(sp[k], float) for k in ("lo", "hi", "mu", "sd")}
            if "beta" in sp:
                self.betas[s] = float(sp["beta"])
            for h in self.horizons:
                m = sp["models"][f"{h:g}"]
                self.models[s, h] = OnlineRidge(m["w"], sp["P0"], prior_n, lam)
                if m.get("gbdt") and m.get("w_gbdt", 0) > 0 and c["use_trees"]:
                    self.trees[s, h], self.w_tree[s, h] = GBDT.from_dict(m["gbdt"]), float(m["w_gbdt"])
                self.health[s, h] = _Health(hlam)
                self.static[s, h] = _Health(hlam)
        self.min_health_n = c["health_min_s"] / dt
        self.pending = {s: deque() for s in self.specs}
        self.mid_hist = {s: _Buf() for s in self.specs}
        self.last_refit = -1e18

    def transform(self, s, x):
        sp = self.specs[s]
        return (np.clip(x, sp["lo"], sp["hi"]) - sp["mu"]) / sp["sd"]

    def predict(self, s, z, x=None):
        """Ridge (online) prediction, blended with the offline trees where training chose so.
        Trees see the clipped raw factors; only the ridge part learns online."""
        out = {}
        for h in self.horizons:
            p = float(z @ self.models[s, h].w)
            g = self.trees.get((s, h))
            if g is not None and x is not None:
                sp, wg = self.specs[s], self.w_tree[s, h]
                p = (1 - wg) * p + wg * g.predict_one(np.clip(x, sp["lo"], sp["hi"]))
            out[h] = p
        return out

    def observe(self, s, now, z, mid, preds):
        self.pending[s].append((now, z, mid, preds))

    def learn(self, s, now, mid, tick):
        """Labels for samples older than the longest horizon -> online update + health."""
        q = self.pending[s]
        H = self.horizons[-1]
        clip = self.cfg["label_clip"]
        hist = self.mid_hist[s]
        while q and now - q[0][0] >= H - 1e-6:
            t0, z, m0, preds = q.popleft()
            for h in self.horizons:            # mid at t0 + h from the recorded mid history
                mh = hist.ago(t0 + h, 0.0) if h < H else mid
                if mh is None:
                    continue
                y = max(-clip, min(clip, (mh - m0) / tick))
                if self.cfg["online"]:
                    self.models[s, h].update(z, y)
                self.health[s, h].add(preds[h], y)
                self.static[s, h].add(float(z @ self.models[s, h].w0), y)

    def record_mid(self, s, now, mid):
        self.mid_hist[s].add(now, mid)

    def maybe_refit(self, now):
        if not self.cfg["online"] or now - self.last_refit < self.cfg["refit_every_s"]:
            return
        self.last_refit = now
        for m in self.models.values():
            if m.n > 0:
                m.refit()

    def live_ic(self, s, h):
        hs = self.health[s, h]
        return hs.ic, hs.n >= self.min_health_n

    # ------------------------------------------------ persistence of learned state
    def state(self):
        return {f"{s}|{h:g}": {"S": m.S.tolist(), "r": m.r.tolist(), "n": m.n}
                for (s, h), m in self.models.items()}

    def load_state(self, st):
        for key, v in st.items():
            s, h = key.split("|")
            m = self.models.get((s, float(h)))
            if m is not None and np.shape(v["S"]) == m.S.shape:
                m.S, m.r, m.n = np.asarray(v["S"]), np.asarray(v["r"]), float(v["n"])
                m.refit()


# ============================================================== slow fair-value layer
class SlowFair:
    """Slow 'fair price' layer: rolling-window anchors and target inventory.

    Research (1 s mids, 11 sessions, costs included):
      * prices mean-revert over minutes: variance ratio at 300 s NVDA 0.67, MU 0.72,
        SNDK 0.76, AVGO 0.84, AMD 0.85, VRT 0.92 (1 = random walk)
      * pair spread follower - beta * leader reverts (half-life 25-700 s). Hedged z-score
        trade, 10 min window, |z| > 2 in, z = 0 out, cost 1+beta ticks: SNDK +4.3 t/trade
        (11/11 sessions won), CRWV +2.1 (9/11), NBIS +1.7 (9/11); positive in all 27 tested
        (window x entry) combinations.
      * single stock vs own 10 min mean, |z| > 2.5: AMD +12 t/trade, NVDA +10, VRT +6,
        MU +5, AVGO +5 -- positive but unhedged and noisy (5-8 of 11 sessions) -> small size.
    Fair price = rolling mean of the window; the layer only outputs TARGET positions, the
    fast layer's exit machinery moves the real position there (passive first, IOC after
    slow_exec_s)."""

    def __init__(self, cfg, stocks, betas):
        self.c = cfg
        self.stocks = list(stocks)
        self.pairs = {f: (l, betas[f]) for f, l in PAIRS.items() if f in stocks and l in stocks and f in betas}
        n = int(cfg["slow_window_s"] / cfg["slow_sample_s"])
        self.series = {k: deque(maxlen=n) for k in list(self.stocks) + [f"pair:{f}" for f in self.pairs]}
        self.last_sample = -1e18
        self.state = {}            # signal key -> dict(dir, since, entry_z)
        self.cool = {}             # signal key -> no re-entry before this time
        self.z = {}

    def _z(self, key, x):
        q = self.series[key]
        if len(q) < self.c["slow_min_frac"] * q.maxlen:
            return None
        a = np.fromiter(q, float)
        sd = a.std()
        return (x - a.mean()) / sd if sd > 1e-9 else None

    def update(self, now, mids, can_open):
        """mids: stock -> mid (ticks irrelevant, z is scale free). Returns stock -> target lots."""
        c = self.c
        if now - self.last_sample >= c["slow_sample_s"]:
            self.last_sample = now
            for s in self.stocks:
                if s in mids:
                    self.series[s].append(mids[s])
            for f, (l, beta) in self.pairs.items():
                if f in mids and l in mids:
                    self.series[f"pair:{f}"].append(mids[f] - beta * mids[l])
        targets = {s: 0 for s in self.stocks}
        signals = [(f"pair:{f}", (mids[f] - b * mids[l]) if f in mids and l in mids else None,
                    c["pair_entry_z"], c["pair_lots"]) for f, (l, b) in self.pairs.items()]
        signals += [(s, mids.get(s), c["single_entry_z"], c["single_lots"]) for s in c["single_stocks"] if s in self.series]
        for key, x, entry, lots in signals:
            z = self._z(key, x) if x is not None else None
            self.z[key] = z
            st = self.state.get(key)
            if z is None:
                continue
            if st is None:
                if can_open and abs(z) > entry and now >= self.cool.get(key, -1e18):
                    self.state[key] = st = {"dir": -1 if z > 0 else 1, "since": now, "z0": z}
                    log.info("SLOW OPEN %s z=%+.2f -> %s %d", key, z, "BUY" if st["dir"] > 0 else "SELL", lots)
            else:
                done = st["dir"] * z >= -c["slow_exit_z"]                  # back at fair value
                stop = abs(z) > c["slow_stop_z"] or now - st["since"] > c["slow_max_hold_s"]
                if done or stop:
                    log.info("SLOW %s %s z=%+.2f after %.0fs", "STOP" if stop and not done else "CLOSE",
                             key, z, now - st["since"])
                    if stop and not done:
                        self.cool[key] = now + c["slow_cooldown_s"]
                    del self.state[key]
                    st = None
            if st is not None:
                if key.startswith("pair:"):
                    f = key[5:]
                    l, beta = self.pairs[f]
                    targets[f] += st["dir"] * lots                         # follower leg
                    targets[l] -= st["dir"] * int(round(beta * lots))      # hedge: beta lots of leader
                else:
                    targets[key] += st["dir"] * lots
        m = c["slow_max_pos"]
        return {s: max(-m, min(m, v)) for s, v in targets.items()}

    def seed(self, samples):
        """samples: stock -> list of 1 s mids (oldest first). Fills the windows at start-up
        so the layer can trade immediately instead of after slow_min_frac * window."""
        for s, xs in samples.items():
            if s in self.series:
                self.series[s].extend(xs)
        for f, (l, beta) in self.pairs.items():
            a, b = samples.get(f), samples.get(l)
            if a and b:
                n = min(len(a), len(b))
                self.series[f"pair:{f}"].extend(x - beta * y for x, y in zip(a[-n:], b[-n:]))

    def flat(self):
        if self.state:
            log.info("SLOW all signals closed (risk mode)")
        self.state.clear()


# ============================================================== strategy
class Trade05:
    def __init__(self, exchange, bank, cfg=None, clock=time.monotonic, record=True, dry_run=False):
        self.ex, self.bank, self.clock = exchange, bank, clock
        # wall/exchange clock for the event windows (the replay's clock already is one)
        self.wall = time.time if clock is time.monotonic else clock
        self.c = c = dict(CONFIG, **(cfg or {}))
        if not 1 <= c["hard_limit"] <= HARD_LIMIT or not 1 <= c["msg_per_sec"] <= MESSAGE_LIMIT:
            raise ValueError("hard_limit must be 1–100 and msg_per_sec must be 1–15")
        self.dry = dry_run
        self.instr = exchange.get_tradable_instruments()
        self.stocks = sorted(s for s in self.instr if s in bank.specs)
        if not self.stocks:
            raise RuntimeError("no tradable instrument has a trained model")
        ignored = sorted(set(self.instr) - set(self.stocks))
        if ignored:
            log.warning("no model for %s -> not traded", ignored)
        self.tick = {s: self.instr[s].tick_size for s in self.stocks}
        self.fe = FeatureEngine(self.tick, bank.betas)
        self.slow = SlowFair(c, self.stocks, bank.betas)
        self.target = {s: 0 for s in self.stocks}
        self.eff_since, self.prev_eff = {}, {}
        self.limiter = RateLimiter(c["msg_per_sec"], clock)
        self.Ht, self.Hq, self.He = c["take_horizon"], c["quote_horizon"], c["exit_horizon"]
        # per-stock state
        # followers carry the lead-lag/stat-arb alpha -> low threshold, many trades;
        # the other stocks only trade on a clearly larger predicted move
        self.base_theta = {s: c["take_edge"] if s in PAIRS else c["take_edge_other"] for s in self.stocks}
        self.theta = dict(self.base_theta)
        self.last_take, self.last_exit, self.pause_until = {}, {}, {}
        self.fpos, self.entry_px, self.pos_since, self.prev_pos = {}, {}, {}, {}
        self.mk = {s: deque(maxlen=c["adapt_window"]) for s in self.stocks}
        self.new_mk = {s: 0 for s in self.stocks}
        self.pending_mk = deque()
        self.order_kind = {}
        self.submitted = {}
        self.blocked_symbols = set()
        self.inherited = set()
        self.recover = False
        self.pnl_valid = False
        self.risk_symbols = set(exchange.get_instruments()) | set(self.instr)
        self.last_book_change, self.last_book_ts = {}, {}
        self.health_off = set()
        self.alpha = {}
        self.last_mid = {}
        self.streak = {}                 # stock -> (direction, consecutive loops)
        self.vol = {}                    # stock -> [last mid, short var, long var]
        # account state
        self.start_pnl, self.session_pnl, self.peak = None, 0.0, 0.0
        self.mode, self.mode_until, self.can_add, self.gross = "normal", -1e18, True, 0.0
        self.end_at, self.reduce_last, self.flatten_last = None, 90.0, 30.0
        self.last_status, self.last_save = -1e18, -1e18
        self.stats = {"msgs": 0, "takes": 0, "exits": 0, "quotes": 0, "fills": {}, "mk": {}}
        self.rec = None
        if record:
            from common.market_recorder import MarketRecorder
            self.rec = MarketRecorder(exchange, self.instr, bot_files=True, tag="t05_edit")
        log.info("trade_05_edit stocks %s | pairs %s | betas %s | horizons take %gs quote %gs | quote %s | online %s",
                 self.stocks, self.fe.pairs, {k: round(v, 3) for k, v in bank.betas.items()},
                 self.Ht, self.Hq, c["quote"], c["online"])

    # ---------------------------------------------------------- order plumbing
    def _max_pos(self, s):
        full = self.c["max_pos"].get(s, self.c["max_pos_default"])
        return min(self.c["hard_limit"], max(self.c["take_unit"], int(full * getattr(self, "size_mult", 1.0))))

    def _room(self, side, pos, orders):
        resting = sum(o.volume for o in orders.values() if o.side == side)
        return self.c["hard_limit"] - resting - (pos if side == "bid" else -pos)

    def _position_limit(self, s):
        c = self.c
        fast = c["max_pos"].get(s, c["max_pos_default"])
        slow = c["single_lots"] if c["slow"] and s in c["single_stocks"] else 0
        if c["slow"] and c["pair_lots"] and (s in PAIRS or s in PAIRS.values()):
            slow = c["slow_max_pos"]
        return min(c["hard_limit"], max(fast, min(slow, c["slow_max_pos"])))

    def _snapshot(self):
        orders = {s: self.ex.get_outstanding_orders(s) for s in sorted(self.risk_symbols)}
        return self.ex.get_positions(), orders

    def _exposure(self, positions, orders, now_pending=True):
        exposure = {}
        for s in positions.keys() | orders.keys():
            resting = orders.get(s, {})
            bids = sum(o.volume for o in resting.values() if o.side == "bid")
            asks = sum(o.volume for o in resting.values() if o.side == "ask")
            for oid, (iid, side, qty, _) in (self.submitted.items() if now_pending else ()):
                if iid == s and oid not in resting:
                    bids += qty if side == "bid" else 0
                    asks += qty if side == "ask" else 0
            pos = positions.get(s, 0)
            exposure[s] = max(pos + bids, -pos + asks)
        return exposure

    def _notional(self, exposure, orders, proposed=None):
        prices = dict(self.last_mid)
        for s, by_id in orders.items():
            for order in by_id.values():
                prices[s] = max(prices.get(s, 0), order.price)
        for s, _, _, price in self.submitted.values():
            prices[s] = max(prices.get(s, 0), price)
        if proposed:
            s, price = proposed
            prices[s] = max(prices.get(s, 0), price)
        return sum(qty * prices.get(s, math.inf) for s, qty in exposure.items() if qty), prices

    def adopt_inventory(self, allowed):
        positions, orders = self._snapshot()
        active = {s: q for s, q in positions.items() if q}
        self.inherited = {(s, oid) for s, by_id in orders.items() for oid in by_id}
        blocked = bool(active or self.inherited) and not allowed and not self.dry
        log.info("STARTUP allowed=%s positions=%s outstanding=%s unmodeled=%s",
                 not blocked, active, sorted(self.inherited), sorted(active.keys() - self.tick.keys()))
        if blocked:
            raise RuntimeError("existing positions or orders require --resume-inventory")

    def _price_ok(self, s, px):
        lim = getattr(self.instr[s], "price_limit", None)
        if lim is not None and ((lim.min is not None and px < lim.min) or (lim.max is not None and px > lim.max)):
            return False
        return 0 <= px <= 1_000_000

    def _insert(self, s, side, px, vol, otype, kind, reason, reserve=0):
        vol = int(vol)
        if vol <= 0 or not self._price_ok(s, px):
            return None
        if s in self.blocked_symbols or not self.ex.is_connected():
            return None
        positions, outstanding = self._snapshot()
        direction = 1 if side == "bid" else -1
        resting = outstanding[s]
        pending = [(sd, q, p) for oid, (iid, sd, q, p) in self.submitted.items()
                   if iid == s and oid not in resting]
        working = [(o.side, o.volume, o.price) for o in resting.values()] + pending
        if any(sd != side and direction * (px - price) >= -1e-9 for sd, _, price in working):
            return None
        if otype == "limit" and any(sd == side for sd, _, _ in working):
            return None
        pos = positions.get(s, 0)
        same = sum(q for sd, q, _ in working if sd == side)
        signed = direction * pos + same
        reducing = max(0, -signed)
        exposure = self._exposure(positions, outstanding)
        gross, prices = self._notional(exposure, outstanding, (s, px))
        vol = min(vol, self._position_limit(s) - signed, HARD_LIMIT - signed)
        if (not self.can_add or gross > self.c["max_gross_notional"]
                or any(q > self._position_limit(i) for i, q in exposure.items())):
            vol = min(vol, reducing)
        else:
            spare = self.c["max_gross_notional"] - gross
            vol = min(vol, exposure[s] - signed + int(spare / prices[s]))
        if vol <= 0:
            return None
        if not self.limiter.take(reserve):
            return None
        self.stats["msgs"] += 1
        if self.dry:
            log.info("DRY %s %s %s %d @ %.2f [%s] %s", s, otype, side, vol, px, kind, reason)
            return None
        r = self.ex.insert_order(s, price=px, volume=vol, side=side, order_type=otype)
        if self.rec:
            self.rec.record_order("insert", s, side, px, vol, otype, response=r, reason=f"{kind} {reason}")
        if r.success:
            self.submitted[r.order_id] = (s, side, vol, px)
            self.order_kind[r.order_id] = kind
            if len(self.order_kind) > 20000:
                for k in list(self.order_kind)[:10000]:
                    del self.order_kind[k]
            log.info("ORDER %s %s %s %d @ %.2f id=%s [%s] %s", s, otype, side, vol, px, r.order_id, kind, reason)
        else:
            log.warning("REJECT %s %s %s %d @ %.2f [%s]: %s", s, otype, side, vol, px, kind, r.error_reason)
        return r

    def _delete(self, s, o, reason):
        self.blocked_symbols.add(s)
        if not self.ex.is_connected():
            return False
        if not self.limiter.take():
            return False
        self.stats["msgs"] += 1
        if self.dry:
            return True
        r = self.ex.delete_order(s, order_id=o.order_id)
        if self.rec:
            self.rec.record_order("delete", s, o.side, o.price, o.volume, "limit",
                                  order_id=o.order_id, response=r, reason=reason)
        log.debug("CANCEL %s %s %d @ %.2f id=%s %s ok=%s", s, o.side, o.volume, o.price, o.order_id, reason,
                  getattr(r, "success", None))
        return bool(r.success and o.order_id not in self.ex.get_outstanding_orders(s))

    def _ioc(self, s, side, px, vol, kind, reason, orders, pos):
        """IOC with self-cross protection and worst-case limit check."""
        tick = self.tick[s]
        for o in list(orders.values()):          # never trade against our own resting orders
            if o.side != side and ((side == "bid" and o.price <= px + 1e-9) or (side == "ask" and o.price >= px - 1e-9)):
                if self._delete(s, o, f"self_cross_before_{kind}"):
                    orders.pop(o.order_id, None)
                return 0  # Refresh position and book next loop, even after confirmed cancellation.
        vol = min(int(vol), self._room(side, pos, orders))
        if vol <= 0:
            return 0
        reserve = 0 if kind in ("exit", "stop", "flatten") else 2
        r = self._insert(s, side, round(round(px / tick) * tick, 6), vol, "ioc", kind, reason, reserve)
        if r is not None and r.success:
            return self.submitted[r.order_id][2]
        return 0

    # ---------------------------------------------------------- account risk
    def _update_risk(self, now, positions, books):
        mids = {s: book_mid(b) for s, b in books.items()}
        self.last_mid.update(mids)
        try:
            pnl = self.ex.get_pnl(valuations={s: m for s, m in self.last_mid.items()})
        except Exception:
            pnl = None
        self.pnl_valid = pnl is not None and math.isfinite(pnl)
        if self.pnl_valid:
            if self.start_pnl is None:
                self.start_pnl = pnl
            self.session_pnl = pnl - self.start_pnl
            self.peak = max(self.peak, self.session_pnl)
        c = self.c
        if self.end_at is not None and self.mode != "flatten":
            left = self.end_at - now
            if left <= self.flatten_last:
                self.mode = "flatten"
                log.warning("RISK %.0fs left -> FLATTEN with IOC", left)
            elif left <= self.reduce_last and self.mode != "reduce_only":
                self.mode = "reduce_only"
                log.warning("RISK %.0fs left -> reduce-only", left)
        if self.mode not in ("reduce_only", "flatten") and self.session_pnl <= -c["max_session_loss"]:
            self.mode = "reduce_only"
            log.error("RISK session PnL %.1f <= -%.0f -> REDUCE-ONLY until restart", self.session_pnl,
                      c["max_session_loss"])
        elif (self.mode == "normal" and self.peak >= c["lock_start"]
              and self.session_pnl <= self.peak * (1 - c["lock_giveback"])):
            # profit lock: never hand back more than lock_giveback of a good session
            self.mode, self.mode_until = "paused", now + c["lock_pause_s"]
            log.warning("PROFIT LOCK session %.1f gave back > %.0f%% of peak %.1f -> no new risk for %.0fs",
                        self.session_pnl, 100 * c["lock_giveback"], self.peak, c["lock_pause_s"])
        elif self.mode == "normal" and self.peak - self.session_pnl >= c["max_drawdown"]:
            self.mode, self.mode_until = "paused", now + c["drawdown_pause_s"]
            log.warning("RISK drawdown %.1f from peak %.1f -> no new risk for %.0fs",
                        self.peak - self.session_pnl, self.peak, c["drawdown_pause_s"])
        elif self.mode == "paused" and now >= self.mode_until:
            self.mode, self.peak = "normal", self.session_pnl
            log.info("RISK pause over")
        self.gross = sum(abs(p) * self.last_mid.get(s, 0.0) for s, p in positions.items() if s in self.tick)
        self.can_add = self.pnl_valid and self.mode == "normal" and self.gross < c["max_gross_notional"]
        # size ramp: trade at ramp_mult of full size until the session has made ramp_pnl
        # (risk the market's money, not ours)
        self.size_mult = 1.0 if self.session_pnl >= c["ramp_pnl"] else c["ramp_mult"]
        for s in self.stocks:
            p, q = positions.get(s, 0), self.prev_pos.get(s, 0)
            if p == 0:
                self.pos_since.pop(s, None)
            elif q == 0 or abs(p) > abs(q) or (p > 0) != (q > 0):
                self.pos_since[s] = now
            self.prev_pos[s] = p
            if self.fpos.get(s, 0) != p:           # resync (startup / missed fill)
                self.fpos[s] = p
                if p == 0:
                    self.entry_px.pop(s, None)
                elif s not in self.entry_px and s in self.last_mid:
                    self.entry_px[s] = self.last_mid[s]

    def _on_fill(self, s, side, price, vol):
        d = 1 if side == "bid" else -1
        p, e = self.fpos.get(s, 0), self.entry_px.get(s)
        q = d * vol
        if p == 0 or (p > 0) == (q > 0):
            e = price if e is None or p == 0 else (e * abs(p) + price * vol) / (abs(p) + vol)
        elif abs(q) > abs(p):
            e = price
        p += q
        self.fpos[s] = p
        if p == 0:
            self.entry_px.pop(s, None)
        else:
            self.entry_px[s] = e

    # ---------------------------------------------------------- per-stock trading
    def _vol_factor(self, s, mid):
        """(short / long realised loop volatility) ** vol_exp, clipped. 1.0 when vol_exp = 0.
        In a noisier-than-usual book the same predicted edge is less reliable."""
        c = self.c
        v = self.vol.get(s)
        if v is None:
            self.vol[s] = [mid, 0.0, 0.0]
            return 1.0
        dm2 = (mid - v[0]) ** 2
        dt = c["loop_sleep"]
        v[1] += (1 - 0.5 ** (dt / c["vol_short_s"])) * (dm2 - v[1])
        v[2] += (1 - 0.5 ** (dt / c["vol_long_s"])) * (dm2 - v[2])
        v[0] = mid
        if c["vol_exp"] == 0 or v[2] <= 0:
            return 1.0
        lo, hi = c["vol_clip"]
        return min(hi, max(lo, math.sqrt(v[1] / v[2]))) ** c["vol_exp"]

    def _take_allowed(self, s, now):
        if now < self.pause_until.get(s, -1e18) or now - self.last_take.get(s, -1e18) < self.c["take_cooldown"]:
            return False
        ic, mature = self.bank.live_ic(s, self.Ht)
        if mature and ic < self.c["min_live_ic"]:
            if s not in self.health_off:
                self.health_off.add(s)
                log.warning("HEALTH %s live IC %.3f < %.3f -> taking off", s, ic, self.c["min_live_ic"])
            return False
        if s in self.health_off:
            if mature and ic < self.c["min_live_ic"] + self.c["health_on_margin"]:
                return False
            self.health_off.discard(s)
            log.info("HEALTH %s live IC %.3f -> taking on again", s, ic)
        return True

    def _trade_stock(self, s, now, book, pos, orders, T=0):
        """pos = real position, T = slow-layer target. All trading decisions use the
        effective position pe = pos - T (the fast layer trades around the target); limit
        checks use the real position."""
        c, tick = self.c, self.tick[s]
        pe = pos - T
        stale = book is not None and now - self.last_book_change.get(s, now) > c["stale_book_s"]
        if book is None or stale:
            for o in list(orders.values()):
                self._delete(s, o, "no_or_stale_book")
            return
        bb, ba = book.bids[0].price, book.asks[0].price
        mid = 0.5 * (bb + ba)
        x = self.fe.vector(s, now) if c["fast"] else None
        ready = x is not None
        if ready:
            z = self.bank.transform(s, x)
            preds = self.bank.predict(s, z, x)
            self.bank.observe(s, now, z, mid, preds)
            a_take, a_quote, a_exit = preds[self.Ht], preds[self.Hq], preds[self.He]
        else:
            a_take = a_quote = a_exit = 0.0
        self.alpha[s] = a_take
        fv = mid + a_take * tick
        buy_edge, sell_edge = (fv - ba) / tick, (bb - fv) / tick
        th = self.theta[s] * self._vol_factor(s, mid)
        # event window: the first event_window_s after each leader-move instant (.000 / .500).
        # Live and across all teams, follower takes there earned +5..+6 ticks/lot; outside
        # them aggressive trades lost -> be bold only inside.
        frac = self.wall() % 1.0
        ev = c["bold"] and any(0.0 <= frac - p < c["event_window_s"] for p in c["event_phases"])
        if ev and s in PAIRS:
            th *= c["event_theta_mult"]
        acted = False

        # ---- 1. take
        if ready and self.mode in ("normal", "paused", "reduce_only") and self._take_allowed(s, now):
            want = 1 if buy_edge >= th else -1 if sell_edge >= th else 0
            # persistence filter: the same-direction signal must hold for confirm_loops
            # consecutive loops (1 = act at once). Filters single-snapshot book flicker.
            d0, n0 = self.streak.get(s, (0, 0))
            self.streak[s] = (want, n0 + 1 if want == d0 and want else (1 if want else 0))
            if want and self.streak[s][1] < c["confirm_loops"]:
                want = 0
            if want:
                edge = buy_edge if want > 0 else sell_edge
                # conviction sizing: take_unit lots at the threshold, + take_unit per size_step
                # ticks of extra edge -> many small trades on weak signals, big ones on strong
                steps = 1 + int(max(0.0, edge - th) / c["size_step"])
                target = want * min(self._max_pos(s), c["take_unit"] * steps)
                max_take = max(c["take_unit"], int((c["event_max_take"] if ev else c["max_take"]) * getattr(self, "size_mult", 1.0)))
                vol = min(abs(target - pe), max_take) if want * (target - pe) > 0 else 0
                if vol and not self.can_add:              # risk-reducing part only
                    vol = min(vol, abs(pe)) if want * pe < 0 else 0
                if vol:
                    if want > 0:
                        sweep = c["event_sweep_ticks"] if ev else c["max_sweep_ticks"]
                        px = min(round_down(fv - c["sweep_edge"] * tick, tick), round(ba + sweep * tick, 6))
                        avail = sum(l.volume for l in book.asks if l.price <= px + 1e-9)
                        side = "bid"
                    else:
                        sweep = c["event_sweep_ticks"] if ev else c["max_sweep_ticks"]
                        px = max(round_up(fv + c["sweep_edge"] * tick, tick), round(bb - sweep * tick, 6))
                        avail = sum(l.volume for l in book.bids if l.price >= px - 1e-9)
                        side = "ask"
                    # liquidity cap: never take more than liq_frac of what is visible up to our
                    # limit price -- a big sweep moves the price and tips off competitors
                    vol = min(vol, avail, max(1, int((c["event_liq_frac"] if ev else c["liq_frac"]) * avail)))
                    if vol > 0:
                        done = self._ioc(s, side, px, vol, "take",
                                         f"alpha={a_take:+.2f} edge={edge:.2f} th={th:.2f} pos={pos} target={T}"
                                         f"{' EVENT' if ev else ''}", orders, pos)
                        if done:
                            self.last_take[s] = now
                            self.stats["takes"] += 1
                            acted = True

        # ---- 2. urgent exits
        if pe != 0 and not acted and now - self.last_exit.get(s, -1e18) >= c["exit_retry_s"]:
            d = 1 if pe > 0 else -1
            held = now - self.eff_since.get(s, now)
            # stop loss only for pure fast-layer inventory; slow positions have their z-stop
            pnl_ticks = d * (mid - self.entry_px.get(s, mid)) / tick if T == 0 else 0.0
            hold_limit = c["max_hold_s"] if T == 0 else c["slow_exec_s"]
            against = sell_edge if d > 0 else buy_edge
            why = []
            if self.mode == "flatten" or (self.recover and pos):
                why.append("flatten")
            if ready and against >= c["exit_edge"]:
                why.append(f"reversal({against:.2f})")
            if pnl_ticks <= -c["stop_loss_ticks"]:
                why.append(f"stop({pnl_ticks:.1f}t)")
            if held > hold_limit and d * a_take < c["hold_alpha"]:
                why.append(f"max_hold({held:.0f}s)" if T == 0 else f"to_target({T})")
            wide = (ba - bb) / tick > c["exit_max_spread"] + 1e-9
            if why and (not wide or self.mode == "flatten" or self.recover
                        or any(w.startswith("stop") for w in why)):
                side, px = ("ask", bb) if d > 0 else ("bid", ba)
                touch = book.bids[0].volume if d > 0 else book.asks[0].volume
                vol = min(abs(pe), c["exit_size"], touch)
                kind = "flatten" if self.mode == "flatten" else "stop" if any(w.startswith("stop") for w in why) else "exit"
                if self._ioc(s, side, px, vol, kind, f"{'+'.join(why)} pos={pos} target={T} alpha={a_take:+.2f}", orders, pos):
                    self.last_exit[s] = now
                    self.stats["exits"] += 1
                    acted = True

        # ---- 3. passive orders: exit offer + optional alpha-gated quote
        want = {"bid": None, "ask": None}
        if not acted and self.mode != "flatten":
            # take profit at the slow fair value. exit_scale > 1 undoes the ridge shrinkage of
            # large predictions, exit_premium asks extra ticks, exit_min_hold_s delays the offer
            # (defaults 1 / 0 / 0 = original behaviour)
            d = 1 if pe > 0 else -1
            fq = mid + (c["exit_scale"] * a_exit - c["exit_skew"] * pe + d * c["exit_premium"]) * tick
            held = now - self.eff_since.get(s, now)
            if pe != 0 and held >= c["exit_min_hold_s"]:
                if pe > 0:
                    want["ask"] = (max(round(bb + tick, 6), round_up(fq, tick)), min(pe, c["exit_size"]), "exit_passive")
                else:
                    want["bid"] = (min(round(ba - tick, 6), round_down(fq, tick)), min(-pe, c["exit_size"]), "exit_passive")
            # safe-quoting window (fraction of the exchange second): rest quotes only from
            # quote_window[0] to quote_window[1], i.e. never across the whole-second jump where
            # passive fills lose (-0.32 t/lot on the five non-followers, -5 on the followers)
            qf = self.wall() % 1.0
            qlo, qhi = c["quote_window"]
            quoting = (c["quote"] and ready and self.can_add and s not in self.health_off
                       and now >= self.pause_until.get(s, -1e18)
                       and qlo <= qf < qhi
                       and (c["quote_stocks"] is None or s in c["quote_stocks"]))
            if quoting:
                fq0 = mid + a_quote * tick
                # wall guard: only quote a side whose organiser wall sits <= quote_wall_max ticks
                # behind our price (a filled quote then risks at most that many ticks quickly)
                wmax = c["quote_wall_max"]
                wb = next((l.price for l in book.bids if l.volume >= WALL_LOTS), None)
                wa = next((l.price for l in book.asks if l.volume >= WALL_LOTS), None)
                bid_ok = wmax is None or (wb is not None and (bb - wb) / tick <= wmax + 1e-9)
                ask_ok = wmax is None or (wa is not None and (wa - ba) / tick <= wmax + 1e-9)
                if want["bid"] is None and pos < c["quote_max_pos"] and bid_ok:
                    keep = any(o.side == "bid" and abs(o.price - bb) < 1e-9 for o in orders.values())
                    if (fq0 - bb) / tick >= (c["quote_keep_edge"] if keep else c["quote_edge"]):
                        want["bid"] = (bb, c["quote_size"], "quote")
                if want["ask"] is None and pos > -c["quote_max_pos"] and ask_ok:
                    keep = any(o.side == "ask" and abs(o.price - ba) < 1e-9 for o in orders.values())
                    if (ba - fq0) / tick >= (c["quote_keep_edge"] if keep else c["quote_edge"]):
                        want["ask"] = (ba, c["quote_size"], "quote")
        self._reconcile(s, orders, want, pos, acted, pe)

    def _reconcile(self, s, orders, want, pos, acted, pe=None):
        """Cancel first, then insert what is missing. After an IOC this loop (`acted`) the
        position is stale, so only cancel and leave new passive orders to the next loop."""
        for side in ("bid", "ask"):
            mine = [o for o in orders.values() if o.side == side]
            w = want[side]
            keep = None
            same_side = sum(o.volume for o in mine)
            signed = (pos if side == "bid" else -pos) + same_side
            if (w is not None and len(mine) == 1 and mine[0].order_id in self.order_kind
                    and abs(mine[0].price - w[0]) < 1e-9 and mine[0].volume <= w[1]
                    and signed <= self._position_limit(s) and (self.can_add or signed <= 0)):
                keep = mine[0]
            for o in mine:
                if o is not keep and self._delete(s, o, "requote" if w else "not_wanted"):
                    orders.pop(o.order_id, None)
            if w is not None and keep is None and not acted and not any(o.side == side for o in orders.values()):
                px, vol, kind = w
                vol = min(vol, self._room(side, pos, orders))
                if kind == "exit_passive":
                    vol = min(vol, abs(pos if pe is None else pe))
                r = self._insert(s, side, px, vol, "limit", kind, f"pos={pos} alpha={self.alpha.get(s, 0):+.2f}",
                                 reserve=0 if kind == "exit_passive" else 3)
                if r is not None and r.success:
                    self.stats["quotes"] += kind == "quote"

    # ---------------------------------------------------------- fills & adaptation
    def _fills(self, now):
        for s in self.stocks:
            trades = self.rec.record_fills(s) if self.rec else self.ex.poll_new_trades(s)
            for t in trades:
                kind = self.order_kind.get(t.order_id, "unknown")
                self._on_fill(s, t.side, t.price, t.volume)
                self.stats["fills"][kind] = self.stats["fills"].get(kind, 0) + t.volume
                d = 1 if t.side == "bid" else -1
                self.pending_mk.append((now + self.c["markout_s"], s, d, t.price, t.volume, kind))
                log.info("FILL %s %s %d @ %.2f [%s] id=%s", s, t.side, t.volume, t.price, kind, t.order_id)
        c = self.c
        while self.pending_mk and self.pending_mk[0][0] <= now:
            _, s, d, px, vol, kind = self.pending_mk.popleft()
            mid = self.last_mid.get(s)
            if mid is None:
                continue
            mk = d * (mid - px) / self.tick[s]
            a = self.stats["mk"].setdefault(kind, [0.0, 0])
            a[0] += mk * vol
            a[1] += vol
            if kind != "take":
                continue
            log.info("MARKOUT %s take %+.2f ticks/lot after %.0fs", s, mk, c["markout_s"])
            self.mk[s].extend([mk] * min(vol, 3))
            self.new_mk[s] += 1
            if self.new_mk[s] >= c["adapt_every"] and len(self.mk[s]) >= c["adapt_every"]:
                self.new_mk[s] = 0
                m, old = sum(self.mk[s]) / len(self.mk[s]), self.theta[s]
                if m < c["pause_markout"]:
                    self.pause_until[s] = now + c["pause_s"]
                    self.theta[s] = min(c["take_edge_max"], old + 2 * c["adapt_up"])
                    self.mk[s].clear()
                    log.warning("ADAPT %s takes losing %.2f t/lot -> paused %.0fs, theta %.2f->%.2f",
                                s, m, c["pause_s"], old, self.theta[s])
                elif m < 0:
                    self.theta[s] = min(c["take_edge_max"], old + c["adapt_up"])
                elif m > c["good_markout"]:
                    self.theta[s] = max(min(c["take_edge_min"], self.base_theta[s]) if s in PAIRS else self.base_theta[s], old - c["adapt_down"])
                if self.theta[s] != old:
                    log.info("ADAPT %s markout %.2f -> theta %.2f->%.2f", s, m, old, self.theta[s])

    # ---------------------------------------------------------- main step
    def step(self):
        if not self.ex.is_connected():
            raise ConnectionError("exchange disconnected")
        now = self.clock()
        self.submitted.clear()
        self.blocked_symbols.clear()
        if self.rec:
            self.rec.record_market()
            ticks = self.rec.new_ticks
        else:
            ticks = [t for s in self.stocks for t in self.ex.poll_new_trade_ticks(s)]
        by_stock = {}
        for t in ticks:
            by_stock.setdefault(t.instrument_id, []).append(t)
        positions, orders = self._snapshot()
        self.inherited.intersection_update((s, oid) for s, by_id in orders.items() for oid in by_id)
        for s, oid in sorted(self.inherited):
            self._delete(s, orders[s][oid], "inherited")
        books = {}
        for s in self.stocks:
            raw = self.ex.get_last_price_book(s)
            ts = getattr(raw, "timestamp", None)
            if ts != self.last_book_ts.get(s) or s not in self.last_book_change:
                self.last_book_ts[s], self.last_book_change[s] = ts, now
            b = clean_book(raw, orders[s])
            if b is not None and now - self.last_book_change[s] <= self.c["stale_book_s"]:
                books[s] = b
        self.fe.update(now, books, by_stock)
        for s, b in books.items():
            m = book_mid(b)
            self.bank.record_mid(s, now, m)
            self.bank.learn(s, now, m, self.tick[s])
        self.bank.maybe_refit(now)
        self._update_risk(now, positions, books)
        exposure = self._exposure(positions, orders)
        self.gross, _ = self._notional(exposure, orders)
        above_position = sorted(s for s, qty in exposure.items() if qty > self._position_limit(s))
        recover = bool(self.inherited or above_position or self.gross > self.c["max_gross_notional"])
        if recover != self.recover:
            log.info("RECOVERY active=%s gross=%.1f above_position=%s inherited=%s",
                     recover, self.gross, above_position, sorted(self.inherited))
        self.recover = recover
        self.can_add &= not recover

        # stocks with the strongest signal act first (message budget is shared)
        mids = {s: book_mid(b) for s, b in books.items()}
        if self.c["slow"] and self.can_add:
            self.target = self.slow.update(now, mids, can_open=self.can_add)
        else:
            if self.c["slow"]:
                self.slow.update(now, mids, can_open=False)
                self.slow.flat()
            self.target = {s: 0 for s in self.stocks}
        for s in self.stocks:                       # how long the effective position has been open
            e, q = positions.get(s, 0) - self.target.get(s, 0), self.prev_eff.get(s, 0)
            if e == 0:
                self.eff_since.pop(s, None)
            elif q == 0 or abs(e) > abs(q) or (e > 0) != (q > 0):
                self.eff_since[s] = now
            self.prev_eff[s] = e
        order = sorted(self.stocks, key=lambda s: -abs(self.alpha.get(s, 0.0)))
        for s in order:
            if s not in self.blocked_symbols:
                self._trade_stock(s, now, books.get(s), positions.get(s, 0), orders[s], self.target.get(s, 0))
        self._fills(now)

        if self.rec:
            self.rec.record_status()
            self.rec.flush()
        if now - self.last_status >= self.c["status_every"]:
            self.last_status = now
            self._status(now)

    def _status(self, now):
        pos = self.ex.get_positions()
        p = " ".join(f"{k}:{v}" for k, v in sorted(pos.items()) if v) or "flat"
        parts = []
        for s in self.stocks:
            ic, mature = self.bank.live_ic(s, self.Ht)
            ics = self.bank.static[s, self.Ht].ic
            m = self.mk[s]
            parts.append(f"{s}(a={self.alpha.get(s, 0):+.2f} th={self.theta[s]:.2f} ic={ic:.2f}/{ics:.2f}"
                         f"{'' if mature else '~'}{' mk=%+.1f' % (sum(m) / len(m)) if m else ''}"
                         f"{' OFF' if s in self.health_off else ''})")
        mk = {k: round(v[0] / v[1], 2) for k, v in self.stats["mk"].items() if v[1]}
        log.info("PnL %+.1f (peak %+.1f) mode %s gross %.0f | %s | msgs %d takes %d exits %d | fills %s mk %s",
                 self.session_pnl, self.peak, self.mode, self.gross, p, self.stats["msgs"], self.stats["takes"],
                 self.stats["exits"], self.stats["fills"], mk)
        log.info("SIGNAL %s", " ".join(parts))
        if self.c["slow"]:
            zs = " ".join(f"{k.replace('pair:', 'pair-')}={v:+.1f}" for k, v in self.slow.z.items() if v is not None)
            tg = " ".join(f"{k}:{v:+d}" for k, v in self.target.items() if v) or "none"
            log.info("SLOW targets %s | open %s | z %s", tg, sorted(self.slow.state) or "-", zs or "(warming up)")

    # ---------------------------------------------------------- persistence
    def seed_slow_from_recordings(self, max_age_s=120.0):
        """Warm the slow layer from research/data recordings of the last window (live only).
        Skipped after a market reset (recorded prices > reset_jump away from the book)."""
        c = self.c
        if not c["slow"]:
            return
        try:
            import glob
            import pandas as pd
            from common.market_recorder import DATA_DIR
        except Exception as e:
            log.info("slow seed skipped (%s)", e)
            return
        now = time.time()
        files = [f for f in glob.glob(os.path.join(DATA_DIR, "books_*.csv"))
                 if now - os.path.getmtime(f) <= c["slow_window_s"] + max_age_s and os.path.getsize(f) > 0]
        frames = []
        for f in sorted(files, key=os.path.getmtime)[-3:]:
            try:
                frames.append(pd.read_csv(f, usecols=["recv_ts", "instrument", "bid1_px", "ask1_px"]).dropna())
            except Exception as e:
                log.info("slow seed: cannot read %s (%s)", os.path.basename(f), e)
        if not frames:
            log.info("slow seed: no recent recordings -> warming up live")
            return
        b = pd.concat(frames)
        b["ts"] = pd.to_datetime(b.recv_ts, format="ISO8601", utc=True)
        b = b[b.ts >= pd.Timestamp(now - c["slow_window_s"], unit="s", tz="UTC")]
        if b.empty or now - b.ts.max().timestamp() > max_age_s:
            log.info("slow seed: recordings too old -> warming up live")
            return
        b["mid"] = (b.bid1_px + b.ask1_px) / 2
        m = b.set_index("ts").groupby("instrument").mid.resample(f"{c['slow_sample_s']:g}s").last().unstack(0).ffill().dropna()
        cur = {}
        for st in self.stocks:
            bk = clean_book(self.ex.get_last_price_book(st))
            if bk is not None:
                cur[st] = book_mid(bk)
        jumps = {st: abs(cur[st] / m[st].iloc[-1] - 1) for st in cur if st in m}
        if not jumps or max(jumps.values()) > c["reset_jump"]:
            log.warning("slow seed skipped: market reset since the recording (%s)",
                        {k: f"{100 * v:.1f}%" for k, v in jumps.items() if v > c["reset_jump"]} or "no overlap")
            return
        self.slow.seed({st: m[st].tolist() for st in self.stocks if st in m})
        log.info("slow layer seeded with %d s of recorded mids -> trading at once", len(m))

    def save_state(self, path=STATE_FILE):
        st = {"saved_at": time.time(), "theta": self.theta, "take_edge": [self.c["take_edge"], self.c["take_edge_other"]],
              "mids": dict(self.last_mid), "model": self.bank.state()}
        try:
            with open(path + ".tmp", "w") as fh:
                json.dump(st, fh)
            os.replace(path + ".tmp", path)
        except OSError as e:
            log.warning("state save failed: %s", e)

    def load_state(self, path=STATE_FILE):
        try:
            with open(path) as fh:
                st = json.load(fh)
        except (OSError, ValueError):
            return
        age = time.time() - st.get("saved_at", 0)
        if age > self.c["state_max_age_s"]:
            log.info("state file %.0f min old -> ignored", age / 60)
            return
        # market reset detection: the exchange re-opens at the day's start prices. Learned
        # thresholds / online statistics from before a reset describe a different market.
        now_mids = {}
        for s in self.stocks:
            b = clean_book(self.ex.get_last_price_book(s))
            if b is not None:
                now_mids[s] = book_mid(b)
        old = st.get("mids", {})
        jumps = {s: abs(now_mids[s] / old[s] - 1) for s in now_mids if old.get(s)}
        if not old or not jumps or max(jumps.values()) > self.c["reset_jump"]:
            worst = max(jumps, key=jumps.get) if jumps else None
            log.warning("state ignored: %s -> treating as a market reset, starting from the trained model",
                        f"{worst} moved {100 * jumps[worst]:.1f}% since the save" if worst else "no saved prices")
            return
        if st.get("take_edge") != [self.c["take_edge"], self.c["take_edge_other"]]:      # threshold config changed: start from it
            st["theta"] = {}
            log.info("take_edge changed since the saved state -> theta reset to %.2f", self.c["take_edge"])
        for s, v in st.get("theta", {}).items():
            if s in self.theta:
                self.theta[s] = min(self.c["take_edge_max"], max(self.c["take_edge_min"], v))
        try:
            self.bank.load_state(st.get("model", {}))
        except Exception as e:
            log.warning("model state not restored: %s", e)
            return
        log.info("state restored (%.0fs old): theta %s", age, {k: round(v, 2) for k, v in self.theta.items()})

    def close(self):
        if self.rec:
            try:
                self.rec.record_status(force=True)
            except Exception:
                pass
            self.rec.close()


# ============================================================== main
def parse_overrides(items):
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if k not in CONFIG:
            raise SystemExit(f"unknown config key {k!r}; known: {sorted(CONFIG)}")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="trade_05_edit fair-value + fast ML bot with order risk checks")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--duration", type=float, default=0.0, help="minutes; 0 = until Ctrl+C")
    ap.add_argument("--reduce-last", type=float, default=90.0, help="seconds before end: reduce-only")
    ap.add_argument("--flatten-last", type=float, default=30.0, help="seconds before end: IOC flatten")
    ap.add_argument("--sensitive", action="store_true",
                    help="more, smaller trades: follower threshold 0.1, 5 lots per step (replay: "
                         "~1.5-2.3x trades, ~25-30%% less PnL, about half the drawdown)")
    ap.add_argument("--quote", action="store_true", help="enable alpha-gated passive quoting")
    ap.add_argument("--no-online", action="store_true", help="freeze the model (no live learning)")
    ap.add_argument("--dry-run", action="store_true", help="compute signals, send no orders")
    ap.add_argument("--resume-inventory", action="store_true", help="adopt positions and cancel inherited orders")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore saved learned state")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="override a CONFIG value")
    ap.add_argument("--log", default="trade_05_edit.log")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.log)])
    logging.getLogger("client").setLevel(logging.ERROR)
    cfg = {}
    if args.sensitive:
        cfg.update(SENSITIVE)
    cfg.update(parse_overrides(args.set))          # explicit --set always wins
    if args.quote:
        cfg["quote"] = True
    if args.no_online:
        cfg["online"] = False
    if args.sensitive:
        log.info("SENSITIVE mode: %s", SENSITIVE)
    bank = ModelBank(args.model, cfg)
    log.info("model %s trained %s on %s", args.model, bank.meta.get("trained_at"), bank.meta.get("sessions"))

    from optibook.synchronous_client import Exchange
    exchange = Exchange(max_nr_trade_history=1000)
    exchange.connect()
    time.sleep(1.0)
    bot = Trade05(exchange, bank, cfg, record=not args.no_record, dry_run=args.dry_run)
    try:
        bot.adopt_inventory(args.resume_inventory)
    except Exception:
        bot.close()
        exchange.disconnect()
        raise
    if not args.fresh:
        bot.load_state()
    bot.seed_slow_from_recordings()
    if args.duration > 0:
        bot.end_at = bot.clock() + args.duration * 60
        bot.reduce_last, bot.flatten_last = args.reduce_last, args.flatten_last
        log.info("session %.1f min: reduce-only last %.0fs, flatten last %.0fs",
                 args.duration, args.reduce_last, args.flatten_last)
    errors = 0
    try:
        while True:
            if not exchange.is_connected():
                log.error("Disconnected (someone else logged in with our account?). Exiting.")
                sys.exit(1)
            try:
                bot.step()
                errors = 0
            except Exception:
                errors += 1
                log.error("loop error %d:\n%s", errors, traceback.format_exc())
                if errors >= 20:
                    log.error("too many consecutive errors, exiting")
                    sys.exit(1)
            now = bot.clock()
            if now - bot.last_save > bot.c["state_save_every"]:
                bot.last_save = now
                bot.save_state()
            if bot.end_at is not None and now >= bot.end_at and not any(exchange.get_positions().values()):
                log.info("session over and flat -> exit")
                break
            if bot.end_at is not None and now >= bot.end_at + 60:
                log.warning("session over, positions left: %s", exchange.get_positions())
                break
            if bot.c["phases"]:
                wall = time.time()                           # exchange clock is in sync (fills ~3 ms)
                time.sleep(next_wake(wall, bot.c["phases"]) - wall)   # always >= 0.2 s
            else:
                time.sleep(max(0.2, bot.c["loop_sleep"]))     # workspace rule: >= 0.2 s per loop
    except KeyboardInterrupt:
        log.info("Stopped by user (orders are cancelled on disconnect, positions remain).")
    finally:
        bot.save_state()
        bot.close()
        try:
            pos = exchange.get_positions() if exchange.is_connected() else "unknown (disconnected)"
        except Exception:
            pos = "unknown"
        log.info("final PnL %+.1f positions %s", bot.session_pnl, pos)
        if exchange.is_connected():
            exchange.disconnect()


if __name__ == "__main__":
    main()
