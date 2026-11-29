"""HackaTUM hybrid: selective passive MM, dynamic quotes, bounded IOC and risk gates.

Standalone except for optibook (loaded only by main). Inventory hedging is opt-in.
All thresholds are initial hypotheses; validate against recorded simulation data.
"""
import argparse
import json
import logging
import math
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, stdev

LOG = logging.getLogger('hybrid')
STOCKS = ('AMD', 'AVGO', 'CRWV', 'MU', 'NBIS', 'NVDA', 'SNDK', 'VRT')
PAIRS = {'SNDK': ('NVDA', .314), 'NBIS': ('AVGO', .324), 'CRWV': ('MU', .736)}
SIDES = ('bid', 'ask')
MAX_ACTIVE = 5
MAX_POSITION = 15
MAX_GROSS = 45
MAX_HOLD = 20.0
MAX_DRAWDOWN = 25.0
MSG_LIMIT = 12
ENTRY_MSG_LIMIT = 9  # leave headroom for cancellations / exits
JUMP_TICKS = 5.0
COOLDOWN = 3.0
MAX_RANGE = 4.0
TAKE_EDGE = .75
TAKE_COOLDOWN = 1.5
MIN_SAMPLES = 8
MARKOUT_HORIZON = 1.0
MARKOUT_MAX_AGE = 120.0
QUOTE_SIZE = 5
EPS = 1e-8
BASE_QUOTE_SIZE = 3
EXIT_SIZE = 5
MIN_ORDER_SIZE = 3
MAX_ORDER_SIZE = 15
HEDGE_TRIGGER = 12
HEDGE_RELEASE = 8
HEDGE_FRACTION = .5
HEDGE_SIZE = 5
HEDGE_COOLDOWN = 2.

def sign(side):
    return 1 if side == 'bid' else -1


def round_price(p, tick, side):
    n = math.floor(p / tick + EPS) if side == 'bid' else math.ceil(p / tick - EPS)
    return round(n * tick, 8)


def valid(book):
    return bool(book and book.bids and book.asks and
                0 < book.bids[0].price < book.asks[0].price)


def outstanding_sizes(outstanding):
    sizes = {s: dict.fromkeys(SIDES, 0) for s in outstanding}
    for s, orders in outstanding.items():
        for order in orders.values():
            sizes[s][order.side] += order.volume
    return sizes


def worst_case_exposure(positions, working):
    exposure = {s: abs(q) for s, q in positions.items()}
    for s, volumes in working.items():
        q = positions.get(s, 0)
        exposure[s] = max(q + volumes['bid'], -q + volumes['ask'])
    return exposure


class State:
    def __init__(self):
        self.mids = deque()
        self.fast = self.slow = None
        self.var = self.imbalance = self.trend = self.sigma = 0.0
        self.cooldown = -math.inf
        self.pending = deque()
        self.marks = defaultdict(lambda: deque(maxlen=80))
        self.markout_sum = Counter()
        self.markout_count = Counter()

    def invalidate(self, now):
        self.mids.clear()
        self.fast = self.slow = None
        self.var = self.trend = self.sigma = 0.0
        self.cooldown = max(self.cooldown, now + COOLDOWN)

    def observe(self, book, tick, now):
        bid, ask = book.bids[0], book.asks[0]
        mid = (bid.price + ask.price) / 2
        if self.mids:
            ts, old = self.mids[-1]
            dt = now - ts
            if dt > 1.5:
                self.invalidate(now)
            elif dt > 0:
                d = (mid-old)/tick
                if abs(d) >= JUMP_TICKS-EPS:
                    self.cooldown = max(self.cooldown, now+COOLDOWN)
                    LOG.warning('JUMP %.2f ticks', d)
                w = -math.expm1(-dt/5)
                self.var = (1-w)*self.var + w*d*d/dt
                self.fast += -math.expm1(-dt/2)*(mid-self.fast)
                self.slow += -math.expm1(-dt/8)*(mid-self.slow)
        if self.fast is None:
            self.fast = self.slow = mid
        self.mids.append((now, mid))
        while self.mids and self.mids[0][0] < now-4.5:
            self.mids.popleft()
        self.trend = (self.fast-self.slow)/tick
        self.sigma = math.sqrt(max(0, self.var))
        total = bid.volume+ask.volume
        self.imbalance = (bid.volume-ask.volume)/total if total else 0
        # Markouts are actual own fills, using receipt time, not exchange event time.
        while self.pending and now-self.pending[0][0] >= MARKOUT_HORIZON:
            t, side, p, kind = self.pending.popleft()
            if now-t <= MARKOUT_HORIZON+.75:
                value = sign(side)*(mid-p)/tick
                self.markout_sum[kind] += value
                self.markout_count[kind] += 1
                if kind in ('maker', 'taker'):
                    self.marks[kind, side].append((now, value))
                LOG.info('MARKOUT %s %s %.3f ticks', kind, side, value)

    def move(self, now, seconds):
        if not self.mids:
            return None
        past = next(((t, p) for t,p in reversed(self.mids) if t <= now-seconds), None)
        return self.mids[-1][1]-past[1] if past and now-seconds-past[0] <= .75 else None

    def range_ticks(self, now, tick):
        prices = [p for t,p in self.mids if t >= now-2]
        return (max(prices)-min(prices))/tick if prices else math.inf

    def ready(self, now):
        return len(self.mids) >= 4 and now-self.mids[0][0] >= 1

    def stats(self, kind, side, now):
        q = self.marks[kind, side]
        while q and q[0][0] < now-MARKOUT_MAX_AGE:
            q.popleft()
        values = [v for _, v in q]
        n = len(values)
        return n, mean(values) if n else 0., stdev(values)/math.sqrt(n) if n > 1 else 0.


@dataclass(frozen=True)
class Quote:
    symbol: str
    side: str
    price: float
    size: int
    kind: str  # limit or ioc
    role: str  # maker, taker, exit or hedge
    score: float = 0.
    reason: str = ''


@dataclass(frozen=True)
class Sizing:
    min_size: int = MIN_ORDER_SIZE
    max_size: int = MAX_ORDER_SIZE
    max_active: int = MAX_ACTIVE
    max_gross: int = MAX_GROSS
    position_limit: int = MAX_POSITION
    hedge_reserve: int = HEDGE_SIZE


PROFILES = {
    'conservative': Sizing(max_size=8, max_active=4, max_gross=35),
    'balanced': Sizing(),
    'high-volume': Sizing(max_active=6, max_gross=60),
}


class HybridMM:
    def __init__(self, exchange, ticks, trade=False, clock=time.monotonic,
                 enable_taker=False, resume_inventory=False, sizing=None):
        self.ex, self.ticks, self.trade, self.clock = exchange, ticks, trade, clock
        self.enable_taker = enable_taker
        self.recover = resume_inventory
        self.states = {s: State() for s in ticks}
        self.messages = deque()
        self.last_take = defaultdict(lambda: -math.inf)
        self.inventory = {}
        self.order_roles = {}
        self.peak = None
        self.stopped = False
        self.last_log = -math.inf
        self.hedge_pairs = {}
        self.sizing = sizing or Sizing()
        self.position_limit = self.sizing.position_limit
        self.hedge_limit = min(MAX_POSITION, self.position_limit)
        self.exposure_symbols = tuple(ticks)
        self.order_skips = {}
        self.hedge_fraction = HEDGE_FRACTION
        self.hedge_trigger = HEDGE_TRIGGER
        self.hedge_release = HEDGE_RELEASE
        self.hedge_armed = set()
        self.hedge_symbols = set()
        self.last_hedge = defaultdict(lambda: -math.inf)
        self.accepted_volume = Counter()
        self.filled_volume = Counter()
        self.hedge_mid = {}
        self.hedge_cost = 0.
        self.hedge_cost_volume = 0
        self.risk_rejections = Counter()
        self.exchange_rejections = 0
        self.pnl_start = None

    def configure_hedging(self, pairs, position_limit, fraction=HEDGE_FRACTION,
                          trigger=HEDGE_TRIGGER, release=HEDGE_RELEASE):
        self.hedge_pairs = {leader: (follower, beta) for follower, (leader, beta) in pairs.items()
                            if follower in self.ticks and leader in self.ticks}
        self.position_limit = min(self.position_limit, position_limit)
        self.hedge_limit = min(MAX_POSITION, self.position_limit)
        self.hedge_fraction = fraction
        self.hedge_trigger, self.hedge_release = trigger, release

    def hedge_target(self, symbol, positions):
        follower, beta = self.hedge_pairs[symbol]
        source = positions.get(follower, 0)
        threshold = self.hedge_release if symbol in self.hedge_armed else self.hedge_trigger
        if abs(source) <= threshold:
            return 0
        target = round(-self.hedge_fraction * beta * source)
        return max(-self.hedge_limit, min(self.hedge_limit, target))

    def hedge_delta(self, symbol, positions, can_open):
        current = positions.get(symbol, 0)
        target = self.hedge_target(symbol, positions)
        # Close an obsolete hedge before opening one in the opposite direction.
        if current * target < 0:
            target = 0
        if not can_open and abs(target) >= abs(current):
            return 0
        return target - current

    def log_stats(self, now, pnl):
        markout_sum, markout_count = Counter(), Counter()
        for state in self.states.values():
            for role, value in state.markout_sum.items():
                markout_sum[role] += value
            markout_count.update(state.markout_count)
        markout = {role: round(markout_sum[role] / count, 3) for role, count in markout_count.items()}
        fill_ratio = {role: self.filled_volume[role] / volume for role, volume in self.accepted_volume.items()}
        pnl_per_min = None
        if self.pnl_start and pnl is not None and math.isfinite(pnl):
            started, initial = self.pnl_start
            if now > started:
                pnl_per_min = 60 * (pnl - initial) / (now - started)
        LOG.info('STATS filled=%s submitted=%s fill_ratio=%s pnl_per_min=%s markout_ticks=%s '
                 'markout_samples=%s hedge_cost_vs_submit_mid=%s hedge_cost_shares=%s '
                 'risk_rejections=%s exchange_rejections=%s',
                 dict(self.filled_volume), dict(self.accepted_volume), fill_ratio, pnl_per_min,
                 markout, dict(markout_count), round(self.hedge_cost, 4), self.hedge_cost_volume,
                 dict(self.risk_rejections), self.exchange_rejections)

    def message(self, entry=False):
        now = self.clock()
        while self.messages and now-self.messages[0] >= 1:
            self.messages.popleft()
        if len(self.messages) >= (ENTRY_MSG_LIMIT if entry else MSG_LIMIT):
            return False
        self.messages.append(now)
        return True

    def pair_signal(self, symbol, books, now):
        if symbol not in PAIRS:
            return 0.
        leader, beta = PAIRS[symbol]
        if leader not in books or self.states[leader].cooldown > now:
            return 0.
        a, b = self.states[leader].move(now, 3), self.states[symbol].move(now, 3)
        if a is None or b is None:
            return 0.
        # Original beta in price units; bound prediction in follower ticks.
        return max(-2., min(2., .8*(beta*a-b)/self.ticks[symbol]))

    def update_market(self, books, now):
        """Allow a combined strategy to update cross-stock signals once per loop."""

    def fair(self, symbol, book, books, now, pos=0):
        st, tick = self.states[symbol], self.ticks[symbol]
        b,a = book.bids[0].price, book.asks[0].price
        micro = (a+b)/2 + .5*(a-b)*st.imbalance
        momentum = 0.
        if abs(st.trend) >= .75 and abs(st.imbalance) >= .25 and st.trend*st.imbalance > 0:
            momentum = math.copysign(.5, st.trend)
        # Avoid double-counting pair and momentum signals.
        alpha = max(-2., min(2., self.pair_signal(symbol, books, now)+momentum))
        return micro+tick*(alpha-.15*pos)

    def order_size(self, edge, sigma, position, side, depth):
        cfg = self.sizing
        strength = max(0., min(1., (edge - .25) / 1.25))
        size = (cfg.min_size + (cfg.max_size - cfg.min_size) * strength) / (1 + sigma)
        imbalance = max(-1., min(1., sign(side) * position / self.position_limit))
        size = max(cfg.min_size, min(cfg.max_size, round(size * (1 - imbalance))))
        return min(size, depth), f'size_signal={size} sigma={sigma:.2f} inventory={position} depth={depth}'

    def candidates(self, symbol, book, books, now, *, include_taker=True, position=0):
        st, tick = self.states[symbol], self.ticks[symbol]
        b,a = book.bids[0].price, book.asks[0].price
        width = (a-b)/tick
        rng = st.range_ticks(now, tick)
        if not st.ready(now) or st.cooldown > now or rng > MAX_RANGE+EPS or width < 1-EPS:
            return []
        fv = self.fair(symbol, book, books, now, position)
        half = min(3., .5+.5*st.sigma+.125*width*abs(st.imbalance))
        move = st.move(now, 1)
        if move is None:
            return []
        out = []
        for side in SIDES:
            d = sign(side)
            if d*move/tick <= -1+EPS or (d*st.trend < -.75 and d*st.imbalance < -.25):
                continue
            raw = fv-d*half*tick
            px = round_price(min(raw,a-tick) if d==1 else max(raw,b+tick), tick, side)
            if px <= 0:
                continue
            distance = max(0., d*((b if d==1 else a)-px)/tick)
            if distance > 1+EPS:  # no deeply resting orders in this short-horizon model
                continue
            model_edge = d*(fv-px)/tick
            n, avg, se = st.stats('maker', side, now)
            # Shrink noisy realized markouts toward current modeled edge; not independent samples.
            w = n/(n+MIN_SAMPLES)
            edge = (1-w)*model_edge + w*(avg-.5*se) - .25*rng
            if n >= MIN_SAMPLES and avg <= 0:
                continue
            if n < MIN_SAMPLES and rng > 1+EPS:
                continue
            if edge < .25:
                continue
            reference_size = QUOTE_SIZE if n >= MIN_SAMPLES and rng <= 1+EPS and edge >= .75 else BASE_QUOTE_SIZE
            # Ranking heuristic in price units; distance penalty is NOT a fill probability estimate.
            unit_edge = edge / (1 + distance)
            score = tick * reference_size * unit_edge
            depth = book.asks[0].volume if side == 'bid' else book.bids[0].volume
            size, sizing_reason = self.order_size(unit_edge, st.sigma, position, side, depth)
            reason = (f'fv={fv:.4f} spread_ticks={width:.2f} range_ticks={rng:.2f} '
                      f'half_ticks={half:.2f} imbalance={st.imbalance:.2f} '
                      f'model_edge={model_edge:.2f} markout_n={n} markout_mean={avg:.2f} '
                      f'adjusted_edge={edge:.2f} score={score:.3f} {sizing_reason}')
            if size > 0:
                out.append(Quote(symbol, side, px, size, 'limit', 'maker', score, reason))
        if include_taker and self.enable_taker and now-self.last_take[symbol] >= TAKE_COOLDOWN and width <= 3+EPS:
            for side, px, depth in [('bid', a, book.asks[0].volume), ('ask', b, book.bids[0].volume)]:
                d = sign(side)
                edge = d*(fv-px)/tick - .25*st.sigma
                n, avg, se = st.stats('taker', side, now)
                if depth > 0 and edge >= TAKE_EDGE and not (n >= MIN_SAMPLES and avg-.5*se <= 0):
                    size, sizing_reason = self.order_size(edge, st.sigma, position, side, depth)
                    reason = (f'fv={fv:.4f} bid={b} ask={a} edge_ticks={edge:.2f} threshold={TAKE_EDGE} '
                              f'markout_n={n} markout_mean={avg:.2f} {sizing_reason}')
                    out.append(Quote(symbol, side, px, size, 'ioc', 'taker', tick*edge, reason))
        return out

    def step(self, reduce_only=False, flatten=False):
        now = self.clock()
        read_inventory = self.trade or bool(self.hedge_pairs)
        pos = self.ex.get_positions() if read_inventory else {}
        if self.recover and not any(pos.values()):
            self.recover = False
        pnl = self.ex.get_pnl() if read_inventory else None
        good_pnl = pnl is not None and math.isfinite(pnl)
        if good_pnl:
            if self.pnl_start is None:
                self.pnl_start = (now, pnl)
            self.peak = pnl if self.peak is None else max(pnl,self.peak)
            self.stopped |= self.peak-pnl >= MAX_DRAWDOWN
        can_open = not (reduce_only or flatten or self.stopped or self.recover) and (good_pnl or not self.trade)
        books = {}
        for symbol,tick in self.ticks.items():
            st = self.states[symbol]
            if self.trade:
                for fill in self.ex.poll_new_trades(symbol):
                    if fill.side in SIDES:
                        role = self.order_roles.get((symbol, getattr(fill,'order_id',None)), 'unknown')
                        self.filled_volume[role] += fill.volume
                        mid = self.hedge_mid.get((symbol, fill.order_id))
                        if role == 'hedge' and mid is not None:
                            self.hedge_cost += sign(fill.side) * (fill.price - mid) * fill.volume
                            self.hedge_cost_volume += fill.volume
                        st.pending.append((now,fill.side,fill.price,role))
                        LOG.info('FILL %s %s %s %s role=%s id=%s',symbol,fill.side,fill.volume,fill.price,role,fill.order_id)
            book = self.ex.get_last_price_book(symbol)
            if valid(book):
                st.observe(book,tick,now)
                books[symbol] = book
            else:
                st.invalidate(now)
                while st.pending and now-st.pending[0][0] > MARKOUT_HORIZON+.75:
                    st.pending.popleft()
        self.update_market(books, now)
        exits, groups, decisions = [], [], {}
        hedges, passive_exits = [], {}
        manage_hedges = good_pnl and not (flatten or self.stopped or self.recover)
        self.hedge_armed = {
            s for s, (follower, _) in self.hedge_pairs.items()
            if abs(pos.get(follower, 0)) > (self.hedge_release if s in self.hedge_armed else self.hedge_trigger)
        }
        if manage_hedges:
            self.hedge_symbols = {
                s for s in self.hedge_pairs
                if (s in self.hedge_symbols and pos.get(s, 0))
                or (can_open and self.hedge_target(s, pos)
                    and (pos.get(s, 0) or abs(self.hedge_target(s, pos)) >= 2))
            }
        for s,tick in self.ticks.items():
            q = pos.get(s,0)
            old_sign, since = self.inventory.get(s,(0,now))
            if q:
                self.inventory[s] = (1 if q>0 else -1, since if old_sign*q>0 else now)
            else:
                self.inventory.pop(s,None)
            held = now - self.inventory.get(s, (0, now))[1]
            if s not in books:
                decisions[s] = 'invalid_book'
                continue
            book, st = books[s], self.states[s]
            b,a = book.bids[0].price,book.asks[0].price
            urgent_inventory = q and (held >= MAX_HOLD or
                                      (st.cooldown > now and q * st.trend < -.75 * abs(q)))
            if manage_hedges and s in self.hedge_symbols and not urgent_inventory:
                delta = self.hedge_delta(s, pos, can_open)
                decisions[s] = 'manage_hedge'
                if delta:
                    side = 'bid' if delta > 0 else 'ask'
                    hedges.append(Quote(s, side, b if delta > 0 else a,
                                        min(abs(delta), HEDGE_SIZE), 'limit', 'hedge'))
                continue
            if q:
                side = 'ask' if q>0 else 'bid'
                triggers = [name for active, name in (
                    (self.stopped, 'drawdown'), (self.recover, 'inventory_recovery'),
                    (flatten, 'session_flatten'), (held>=MAX_HOLD, 'max_hold'),
                    (st.cooldown>now and q*st.trend < -.75*abs(q), 'adverse_jump'),
                ) if active]
                urgent = bool(triggers)
                if urgent:
                    px = b if q>0 else a
                    depth = book.bids[0].volume if q>0 else book.asks[0].volume
                    size = min(abs(q), EXIT_SIZE, depth)
                else:
                    fv = self.fair(s,book,books,now,q)
                    px = round_price(max(b+tick,min(a,fv)) if q>0 else min(a-tick,max(b,fv)),tick,side)
                    size = min(abs(q), EXIT_SIZE)
                if size>0:
                    reason = f"{'+'.join(triggers) if urgent else 'passive_inventory_exit'} pos={q} held={held:.1f}s bid={b} ask={a}"
                    exit_quote = Quote(s,side,px,size,'ioc' if urgent else 'limit','exit',reason=reason)
                    if urgent:
                        exits.append(exit_quote)
                    else:
                        passive_exits[s] = exit_quote
                decisions[s] = 'manage_inventory'
                if urgent:
                    continue
            if can_open:
                cs = self.candidates(s,book,books,now,include_taker=not q,position=q)
                passive = [c for c in cs if c.role=='maker']
                takers = [c for c in cs if c.role=='taker']
                # Compare best direction, rather than unconditional IOC priority.
                best_m = max((c.score for c in passive),default=-math.inf)
                best_t = max(takers,key=lambda c:c.score,default=None)
                chosen = [best_t] if best_t and best_t.score>best_m else passive
                if chosen:
                    groups.append((max(c.score for c in chosen),s,chosen))
                else:
                    decisions[s] = ('warming_up' if not st.ready(now) else
                                    'jump_cooldown' if st.cooldown>now else
                                    'range_above_limit' if st.range_ticks(now,tick)>MAX_RANGE+EPS else
                                    'no_side_passed_quote_filters')
            elif not q:
                decisions[s] = 'entry_disabled_by_risk_or_session'
        selected_groups = sorted(groups,key=lambda g:(-g[0],g[1]))[:self.sizing.max_active]
        ranked_sides = [sorted(cs, key=lambda c: (sign(c.side)*pos.get(s,0), -c.score))
                        for _,s,cs in selected_groups]
        entries = [cs[i] for i in range(2) for cs in ranked_sides if i < len(cs)]
        entry_sides = {(c.symbol, c.side) for c in entries}
        exits.extend(c for c in passive_exits.values() if (c.symbol,c.side) not in entry_sides)
        exits.sort(key=lambda c:c.kind!='ioc')
        if self.trade:
            if self.hedge_pairs:
                self.reconcile(exits, hedges + entries, hedge_can_open=can_open)
            else:
                self.reconcile(exits,entries)
        if now-self.last_log >= 5:
            LOG.info('pnl=%s peak=%s stopped=%s positions=%s entries=%s exits=%s',
                     pnl,self.peak,self.stopped,pos,entries,exits)
            if self.hedge_pairs:
                LOG.info('HEDGE orders=%s', hedges)
            if self.order_skips:
                LOG.info('ORDER_SKIP %s', self.order_skips)
            if self.trade:
                self.log_stats(now, pnl)
            selected = {c.symbol for c in entries}
            decisions.update({s: 'selected' if s in selected else 'outside_active_rank' for _,s,_ in groups})
            LOG.info('DECISION mode=%s can_open=%s reduce_only=%s flatten=%s recover=%s valid_pnl=%s taker=%s %s',
                     'trade' if self.trade else 'observe',can_open,reduce_only,flatten,self.recover,good_pnl,
                     self.enable_taker,decisions)
            self.last_log=now
        return exits,entries

    def reconcile(self, exits, entries, *, hedge_can_open=False):
        desired = {(c.symbol,c.side):c for c in exits+entries}
        outstanding = {s:self.ex.get_outstanding_orders(s) for s in self.exposure_symbols}
        pos = self.ex.get_positions()
        working = outstanding_sizes(outstanding)
        gross_over_limit = sum(worst_case_exposure(pos, working).values()) > self.sizing.max_gross
        self.order_skips = {}
        cancels = []
        for s in self.ticks:
            orders = outstanding[s]
            side_volume = working[s]
            seen = set()
            for o in orders.values():
                c = desired.get((s,o.side))
                q = pos.get(s,0)
                reducing = sign(o.side)*q<0
                role = self.order_roles.get((s, o.order_id))
                hedge_delta = self.hedge_delta(s, pos, hedge_can_open) if c and c.role == 'hedge' else 0
                # Keep passive quotes one tick behind the desired price.
                price_matches = c and (abs(o.price - c.price) < EPS or
                                       (c.role in ('maker', 'hedge') and
                                        0 < sign(o.side) * (c.price - o.price) <= self.ticks[s] + EPS))
                size_matches = c and 0 < o.volume <= c.size + (c.role == 'maker' and (reducing or q == 0))
                gross_safe = not gross_over_limit or side_volume[o.side] <= -sign(o.side) * q
                position_safe = sign(o.side) * q + side_volume[o.side] <= self.position_limit
                keep = (c and c.kind=='limit' and o.side not in seen and gross_safe and
                        position_safe and price_matches and size_matches and
                        ((role == 'hedge' and c.role == 'hedge' and
                          side_volume[o.side] <= sign(o.side) * hedge_delta) or
                         (role != 'hedge' and ((c.role=='exit' and reducing and side_volume[o.side]<=abs(q)) or
                                              (c.role=='maker' and role=='maker')))))
                # Markout classification is based on order creation, not current role.
                if not keep:
                    priority = 0 if not reducing else 1
                    reason = ('no_desired_quote' if c is None else 'ioc_replacement' if c.kind=='ioc'
                              else 'duplicate_side' if o.side in seen else 'price_changed' if not price_matches
                              else 'gross_limit' if not gross_safe else 'position_limit' if not position_safe
                              else 'size_or_position_changed')
                    cancels.append((priority,s,o,reason))
                else:
                    seen.add(o.side)
        blocked = set()
        unsafe_pending = False
        for priority,s,o,reason in sorted(cancels,key=lambda x:x[0]):
            blocked.add(s)  # wait at least one cycle after any cancellation
            maintenance = (reason in ('price_changed', 'size_or_position_changed')
                           and desired[s, o.side].role == 'maker'
                           and sign(o.side) * pos.get(s, 0) + working[s][o.side] <= self.position_limit
                           and not gross_over_limit)
            if not self.message(entry=maintenance):
                unsafe_pending |= priority==0 and not maintenance
                continue
            result=self.ex.delete_order(s,order_id=o.order_id)
            LOG.info('CANCEL %s %s %s @ %s id=%s accepted=%s reason=%s',
                     s,o.side,o.volume,o.price,o.order_id,result.success,reason)
            if not result.success:
                unsafe_pending |= priority==0 and not maintenance
                LOG.warning('Cancel rejected %s %s',s,result.error_reason)
            if priority==0 and not maintenance and o.order_id in self.ex.get_outstanding_orders(s):
                unsafe_pending=True
        # Keep the original reservations through this cycle, including cancel
        # acknowledgements that may race with a partial fill.
        remaining = {c.symbol for c in entries if c.role in ('maker', 'taker')
                     and c.symbol not in blocked and not any(
                         o.side == c.side for o in outstanding[c.symbol].values())}
        def priority(c):
            if c.role == 'exit':
                return 0
            if c.role == 'hedge':
                return 1
            return 2 if sign(c.side) * pos.get(c.symbol, 0) < 0 else 3

        for c in sorted(exits + entries, key=priority):
            s,side=c.symbol,c.side
            allocation_count = len(remaining) if s in remaining else 1
            skip_key = (s, side, c.role)
            if s in blocked:
                self.order_skips[skip_key] = 'awaiting_cancel'
                continue
            orders=outstanding[s]
            if any(o.side==side for o in orders.values()) or ((c.kind=='ioc' or c.role=='hedge') and orders):
                self.order_skips[skip_key] = 'outstanding_order'
                continue
            if c.role in ('maker', 'taker'):
                remaining.discard(s)
            if any(o.side!=side and sign(side)*(c.price-o.price)>=-EPS for o in orders.values()):
                self.order_skips[skip_key] = 'self_cross'
                continue
            book=self.ex.get_last_price_book(s)
            if not valid(book):
                self.order_skips[skip_key] = 'invalid_execution_book'
                continue
            b,a=book.bids[0].price,book.asks[0].price
            if c.kind=='limit' and (c.price>=a-EPS if side=='bid' else c.price<=b+EPS):
                self.order_skips[skip_key] = 'limit_would_cross'
                continue
            if c.kind=='ioc' and (a>c.price+EPS if side=='bid' else b<c.price-EPS):
                self.order_skips[skip_key] = 'ioc_price_moved'
                continue
            positions = self.ex.get_positions()
            q = positions.get(s, 0)
            d = sign(side)
            signed_position = d * q
            side_qty = working[s][side]
            limits = {'requested': c.size}
            reducing_capacity = max(0, -signed_position - side_qty)
            ordinary = c.role in ('maker', 'taker')
            if unsafe_pending and ordinary:
                limits['pending_cancel'] = reducing_capacity
            if c.kind == 'ioc' or c.role == 'maker':
                touch = book.asks[0] if side == 'bid' else book.bids[0]
                limits['touch_depth'] = touch.volume
            if c.role=='exit':
                limits['remaining_inventory'] = -signed_position - side_qty
            elif c.role == 'hedge':
                now = self.clock()
                if self.states[s].cooldown > now or now - self.last_hedge[s] < HEDGE_COOLDOWN:
                    self.order_skips[skip_key] = 'hedge_cooldown'
                    continue
                limits['hedge_delta'] = d * self.hedge_delta(s, positions, hedge_can_open) - side_qty
            else:
                if self.states[s].cooldown>self.clock() or self.stopped or (q and c.role == 'taker'):
                    self.order_skips[skip_key] = 'jump_cooldown_or_risk_gate'
                    continue
            limits['position_headroom'] = self.position_limit - signed_position - side_qty
            if c.role != 'exit':
                exposure = worst_case_exposure(positions, working)
                gross = sum(exposure.values())
                spare = self.sizing.max_gross - gross
                if spare < 0:
                    limits['gross_headroom'] = reducing_capacity
                else:
                    available = exposure[s] - signed_position - side_qty
                    limits['gross_headroom'] = available + spare
                    if ordinary and self.hedge_pairs:
                        spare = max(0, spare - self.sizing.hedge_reserve)
                        limits['hedge_reserve'] = available + spare
                    if ordinary and allocation_count > 1:
                        limits['allocation'] = max(reducing_capacity,
                                                   available + max(self.sizing.min_size, spare // allocation_count))
            size = min(limits.values())
            binding = '+'.join(key for key, value in limits.items() if value == size)
            below_minimum = ordinary and 0 < size < self.sizing.min_size
            if size <= 0 or (below_minimum and not reducing_capacity):
                detail = f'below_min_order_size size={size} ' if below_minimum else ''
                self.order_skips[skip_key] = f'{detail}{binding} {limits} {c.reason}'
                for key in ('position_headroom', 'gross_headroom', 'hedge_reserve', 'allocation', 'pending_cancel'):
                    if limits.get(key) == size:
                        self.risk_rejections[key] += 1
                continue
            if below_minimum and size > reducing_capacity:
                size = reducing_capacity
                limits['remaining_inventory'] = size
                binding = 'remaining_inventory'
            if c.role == 'hedge' and size == 1 and not reducing_capacity:
                self.order_skips[skip_key] = f'one_share_hedge_top_up {binding} {limits}'
                continue
            if not self.message(entry=ordinary and size > reducing_capacity):
                self.order_skips[skip_key] = 'message_rate_limit'
                continue
            result=self.ex.insert_order(s,price=c.price,volume=int(size),side=side,order_type=c.kind)
            if c.role=='taker':
                self.last_take[s]=self.clock()
            if c.role == 'hedge':
                self.last_hedge[s] = self.clock()
            if result.success:
                self.accepted_volume[c.role] += size
                oid=getattr(result,'order_id',None)
                if oid is not None:
                    self.order_roles[s,oid]=c.role
                    if c.role == 'hedge':
                        self.hedge_mid[s, oid] = (b + a) / 2
                if c.kind == 'limit':
                    orders[oid] = c  # Reserve against self-crosses later in this cycle.
                working[s][side] += size
                LOG.info('ORDER %s %s %s %s @ %s id=%s reason=%s size_bound=%s limits=%s',
                         c.role,s,side,size,c.price,oid,c.reason,binding,limits)
            else:
                self.exchange_rejections += 1
                LOG.warning('Insert rejected %s %s %s size=%s error=%s size_bound=%s limits=%s reason=%s',
                            c.role,s,side,size,result.error_reason,binding,limits,c.reason)


def load_hedge_pairs(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not data:
        raise ValueError('Expected a nonempty hedge_model pair export')
    pairs = {}
    for follower, values in data.items():
        if follower not in PAIRS or not isinstance(values, dict):
            raise ValueError(f'Invalid hedge pair: {follower}')
        leader, beta = values.get('leader'), values.get('beta')
        if (leader != PAIRS[follower][0] or type(beta) not in (int, float)
                or not math.isfinite(beta) or not beta):
            raise ValueError(f'Invalid hedge pair: {follower}')
        pairs[follower] = (leader, beta)
    return pairs


def main(bot_class=HybridMM, log_file='comp_mm_hybrid.log', trade_default=True,
         taker_default=False, seconds_default=300, prepare=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--trade',action='store_true',help='Submit orders')
    mode.add_argument('--observe',dest='trade',action='store_false',help='Evaluate signals without submitting orders')
    parser.set_defaults(trade=None)
    parser.add_argument('--enable-taker',action=argparse.BooleanOptionalAction,default=taker_default,
                        help='Enable or disable IOC entries')
    parser.add_argument('--resume-inventory',action='store_true')
    parser.add_argument('--hedge-pairs', type=Path, help='Pair ratios exported by hedge_model.py')
    parser.add_argument('--hedge-fraction', type=float, default=HEDGE_FRACTION)
    parser.add_argument('--hedge-trigger', type=int, default=HEDGE_TRIGGER, help='Arm above this absolute inventory')
    parser.add_argument('--hedge-release', type=int, default=HEDGE_RELEASE, help='Disarm at or below this inventory')
    parser.add_argument('--hedge-reserve', type=int, help='Gross shares reserved for hedge orders')
    parser.add_argument('--profile', choices=PROFILES, default='balanced')
    parser.add_argument('--position-limit', type=int, help='Competition per-instrument position limit')
    parser.add_argument('--min-order-size', type=int)
    parser.add_argument('--max-order-size', type=int)
    parser.add_argument('--max-active', type=int, choices=range(4, 7))
    parser.add_argument('--max-gross', type=int)
    parser.add_argument('--seconds',type=int,default=seconds_default)
    parser.add_argument('--reduce-last',type=int,default=60)
    parser.add_argument('--flatten-last',type=int,default=20)
    args=parser.parse_args()
    if args.seconds<=0 or not 0<=args.flatten_last<=args.reduce_last:
        parser.error('Require duration > 0 and 0 <= flatten-last <= reduce-last')
    overrides = {key: getattr(args, key) for key in ('max_active', 'max_gross', 'position_limit', 'hedge_reserve')}
    overrides.update(min_size=args.min_order_size, max_size=args.max_order_size)
    sizing = replace(PROFILES[args.profile], **{key: value for key, value in overrides.items() if value is not None})
    if not 3 <= sizing.min_size <= sizing.max_size <= 15:
        parser.error('Require 3 <= min-order-size <= max-order-size <= 15')
    if sizing.max_gross < 1 or sizing.position_limit < 1:
        parser.error('Require positive gross and position limits')
    if sizing.hedge_reserve < 0:
        parser.error('Require nonnegative hedge reserve')
    pairs = {}
    if args.hedge_pairs:
        if args.trade is None or not args.position_limit or args.position_limit < 1:
            parser.error('Hedging requires explicit --trade or --observe and a positive --position-limit')
        if not 0 < args.hedge_fraction <= 1:
            parser.error('Require 0 < hedge-fraction <= 1')
        if not 0 <= args.hedge_release < args.hedge_trigger < sizing.position_limit:
            parser.error('Require 0 <= hedge-release < hedge-trigger < position-limit')
        if sizing.hedge_reserve >= sizing.max_gross:
            parser.error('Require hedge reserve < max-gross')
        try:
            pairs = load_hedge_pairs(args.hedge_pairs)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if args.trade is None:
        args.trade = trade_default
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(log_file)])
    if prepare:
        prepare()
    from optibook.synchronous_client import Exchange
    ex=Exchange(); ex.connect()
    bot=None
    try:
        instruments=ex.get_tradable_instruments()
        ticks={s:instruments[s].tick_size for s in STOCKS if s in instruments}
        if not ticks:
            raise RuntimeError('No competition stocks found')
        if args.trade:
            if any(ex.get_outstanding_orders(s) for s in instruments):
                raise RuntimeError('Cancel existing orders before starting')
            pos={s:q for s,q in ex.get_positions().items() if q}
            if pos.keys()-ticks.keys() or (pos and not args.resume_inventory):
                raise RuntimeError('Existing inventory: flatten first or explicitly use --resume-inventory')
        usable_pairs = {s: pair for s, pair in pairs.items() if s in ticks and pair[0] in ticks}
        if pairs and not usable_pairs:
            raise RuntimeError('No calibrated hedge pair is tradable')
        # With hedging configured, explicitly resumed positions use normal inventory management.
        recover = args.trade and bool(pos) and not usable_pairs
        bot=bot_class(ex,ticks,args.trade,enable_taker=args.enable_taker,resume_inventory=recover)
        bot.sizing = sizing
        bot.position_limit = sizing.position_limit
        bot.exposure_symbols = tuple(ex.get_instruments())
        if usable_pairs:
            bot.configure_hedging(usable_pairs, sizing.position_limit, args.hedge_fraction,
                                  args.hedge_trigger, args.hedge_release)
        deadline=time.monotonic()+args.seconds
        while (remaining:=deadline-time.monotonic())>0 and ex.is_connected():
            bot.step(remaining<=args.reduce_last,remaining<=args.flatten_last)
            time.sleep(.2)
    except KeyboardInterrupt:
        LOG.info('Interrupted')
    finally:
        if ex.is_connected():
            try:
                if args.trade and bot is not None:
                    # No new orders on shutdown. Disconnect cancellation is exchange-dependent.
                    bot.reconcile([],[])
                    LOG.info('Final pnl=%s positions=%s',ex.get_pnl(),ex.get_positions())
            finally:
                ex.disconnect()


if __name__=='__main__':
    main()
