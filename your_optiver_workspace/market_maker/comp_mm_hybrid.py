"""HackaTUM hybrid: selective passive MM, dynamic quotes, bounded IOC and risk gates.

Standalone except for optibook (loaded only by main). Default is observation only.
All thresholds are initial hypotheses; validate against recorded simulation data.
"""
import argparse
import logging
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from statistics import mean, stdev

LOG = logging.getLogger('hybrid')
STOCKS = ('AMD', 'AVGO', 'CRWV', 'MU', 'NBIS', 'NVDA', 'SNDK', 'VRT')
PAIRS = {'SNDK': ('NVDA', .314), 'NBIS': ('AVGO', .324), 'CRWV': ('MU', .736)}
SIDES = ('bid', 'ask')
MAX_ACTIVE = 3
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
TAKE_SIZE = 3
EXIT_SIZE = 5

def sign(side):
    return 1 if side == 'bid' else -1


def round_price(p, tick, side):
    n = math.floor(p / tick + EPS) if side == 'bid' else math.ceil(p / tick - EPS)
    return round(n * tick, 8)


def valid(book):
    return bool(book and book.bids and book.asks and
                0 < book.bids[0].price < book.asks[0].price)


class State:
    def __init__(self):
        self.mids = deque()
        self.fast = self.slow = None
        self.var = self.imbalance = self.trend = self.sigma = 0.0
        self.cooldown = -math.inf
        self.pending = deque()
        self.marks = defaultdict(lambda: deque(maxlen=80))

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
    role: str  # maker, taker or exit
    score: float = 0.
    reason: str = ''


class HybridMM:
    def __init__(self, exchange, ticks, trade=False, clock=time.monotonic,
                 enable_taker=False, resume_inventory=False):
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

    def candidates(self, symbol, book, books, now):
        st, tick = self.states[symbol], self.ticks[symbol]
        b,a = book.bids[0].price, book.asks[0].price
        width = (a-b)/tick
        rng = st.range_ticks(now, tick)
        if not st.ready(now) or st.cooldown > now or rng > MAX_RANGE+EPS or width < 1-EPS:
            return []
        fv = self.fair(symbol, book, books, now)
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
            size = QUOTE_SIZE if n >= MIN_SAMPLES and rng <= 1+EPS and edge >= .75 else BASE_QUOTE_SIZE
            # Ranking heuristic in price units; distance penalty is NOT a fill probability estimate.
            score = tick*size*edge/(1+distance)
            reason = (f'fv={fv:.4f} spread_ticks={width:.2f} range_ticks={rng:.2f} '
                      f'half_ticks={half:.2f} imbalance={st.imbalance:.2f} '
                      f'model_edge={model_edge:.2f} markout_n={n} markout_mean={avg:.2f} '
                      f'adjusted_edge={edge:.2f} score={score:.3f}')
            out.append(Quote(symbol, side, px, size, 'limit', 'maker', score, reason))
        if self.enable_taker and now-self.last_take[symbol] >= TAKE_COOLDOWN and width <= 3+EPS:
            for side, px, depth in [('bid', a, book.asks[0].volume), ('ask', b, book.bids[0].volume)]:
                d = sign(side)
                edge = d*(fv-px)/tick - .25*st.sigma
                n, avg, se = st.stats('taker', side, now)
                if depth > 0 and edge >= TAKE_EDGE and not (n >= MIN_SAMPLES and avg-.5*se <= 0):
                    reason = (f'fv={fv:.4f} bid={b} ask={a} edge_ticks={edge:.2f} threshold={TAKE_EDGE} '
                              f'sigma={st.sigma:.2f} markout_n={n} markout_mean={avg:.2f}')
                    out.append(Quote(symbol, side, px, 1, 'ioc', 'taker', tick*edge, reason))
        return out

    def step(self, reduce_only=False, flatten=False):
        now = self.clock()
        pos = self.ex.get_positions() if self.trade else {}
        if self.recover and not any(pos.values()):
            self.recover = False
        pnl = self.ex.get_pnl() if self.trade else None
        good_pnl = pnl is not None and math.isfinite(pnl)
        if good_pnl:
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
        exits, groups, decisions = [], [], {}
        for s,tick in self.ticks.items():
            q = pos.get(s,0)
            old_sign, since = self.inventory.get(s,(0,now))
            if q:
                self.inventory[s] = (1 if q>0 else -1, since if old_sign*q>0 else now)
            else:
                self.inventory.pop(s,None)
            if s not in books:
                decisions[s] = 'invalid_book'
                continue
            book, st = books[s], self.states[s]
            b,a = book.bids[0].price,book.asks[0].price
            if q:
                side = 'ask' if q>0 else 'bid'
                held = now-self.inventory[s][1]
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
                    exits.append(Quote(s,side,px,size,'ioc' if urgent else 'limit','exit',reason=reason))
                decisions[s] = 'manage_inventory'
            elif can_open:
                cs = self.candidates(s,book,books,now)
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
            else:
                decisions[s] = 'entry_disabled_by_risk_or_session'
        entries = [c for _,_,cs in sorted(groups,key=lambda g:(-g[0],g[1]))[:MAX_ACTIVE] for c in cs]
        entries.sort(key=lambda c:-c.score)
        exits.sort(key=lambda c:c.kind!='ioc')
        if self.trade:
            self.reconcile(exits,entries)
        if now-self.last_log >= 5:
            LOG.info('pnl=%s peak=%s stopped=%s positions=%s entries=%s exits=%s',pnl,self.peak,self.stopped,pos,entries,exits)
            selected = {c.symbol for c in entries}
            decisions.update({s: 'selected' if s in selected else 'outside_active_rank' for _,s,_ in groups})
            LOG.info('DECISION mode=%s can_open=%s reduce_only=%s flatten=%s recover=%s valid_pnl=%s taker=%s %s',
                     'trade' if self.trade else 'observe',can_open,reduce_only,flatten,self.recover,good_pnl,
                     self.enable_taker,decisions)
            self.last_log=now
        return exits,entries

    def reconcile(self, exits, entries):
        desired = {(c.symbol,c.side):c for c in exits+entries}
        pos = self.ex.get_positions()
        outstanding = {s:self.ex.get_outstanding_orders(s) for s in self.ticks}
        cancels = []
        for s,orders in outstanding.items():
            seen = set()
            for o in orders.values():
                c = desired.get((s,o.side))
                q = pos.get(s,0)
                reducing = sign(o.side)*q<0
                keep = (c and c.kind=='limit' and o.side not in seen and
                        abs(o.price-c.price)<EPS and 0<o.volume<=c.size and
                        ((c.role=='exit' and reducing and o.volume<=abs(q)) or
                         (c.role=='maker' and q==0)))
                # Markout classification is based on order creation, not current role.
                if not keep:
                    priority = 0 if not reducing else 1
                    reason = ('no_desired_quote' if c is None else 'ioc_replacement' if c.kind=='ioc'
                              else 'duplicate_side' if o.side in seen else 'price_changed' if abs(o.price-c.price)>=EPS
                              else 'size_or_position_changed')
                    cancels.append((priority,s,o,reason))
                else:
                    seen.add(o.side)
        blocked = set()
        unsafe_pending = False
        for priority,s,o,reason in sorted(cancels,key=lambda x:x[0]):
            blocked.add(s)  # wait at least one cycle after any cancellation
            if not self.message():
                unsafe_pending |= priority==0
                continue
            result=self.ex.delete_order(s,order_id=o.order_id)
            LOG.info('CANCEL %s %s %s @ %s id=%s accepted=%s reason=%s',
                     s,o.side,o.volume,o.price,o.order_id,result.success,reason)
            if not result.success:
                unsafe_pending |= priority==0
                LOG.warning('Cancel rejected %s %s',s,result.error_reason)
            if priority==0 and o.order_id in self.ex.get_outstanding_orders(s):
                unsafe_pending=True
        # Conservatively reserve all prior outstanding lots, including exits and cancels.
        gross=sum(abs(q) for q in self.ex.get_positions().values())+sum(o.volume for orders in outstanding.values() for o in orders.values())
        for c in exits+entries:
            s,side=c.symbol,c.side
            if s in blocked or (c.role!='exit' and unsafe_pending):
                continue
            orders=self.ex.get_outstanding_orders(s)
            if any(o.side==side for o in orders.values()) or (c.kind=='ioc' and orders):
                continue
            if any(o.side!=side and sign(side)*(c.price-o.price)>=-EPS for o in orders.values()):
                continue
            book=self.ex.get_last_price_book(s)
            if not valid(book):
                continue
            b,a=book.bids[0].price,book.asks[0].price
            if c.kind=='limit' and (c.price>=a-EPS if side=='bid' else c.price<=b+EPS):
                continue
            if c.kind=='ioc' and (a>c.price+EPS if side=='bid' else b<c.price-EPS):
                continue
            q=self.ex.get_positions().get(s,0)
            if c.role=='exit':
                size=min(c.size,-sign(side)*q)
            else:
                if q or self.states[s].cooldown>self.clock() or self.stopped:
                    continue
                size=min(c.size,MAX_GROSS-gross,MAX_POSITION)
            if size<=0 or not self.message(entry=c.role!='exit'):
                continue
            result=self.ex.insert_order(s,price=c.price,volume=int(size),side=side,order_type=c.kind)
            if c.role=='taker':
                self.last_take[s]=self.clock()
            if result.success:
                oid=getattr(result,'order_id',None)
                if oid is not None:
                    self.order_roles[s,oid]=c.role
                gross+=size
                LOG.info('ORDER %s %s %s %s @ %s id=%s reason=%s requested_size=%s',
                         c.role,s,side,size,c.price,oid,c.reason,c.size)
            else:
                LOG.warning('Insert rejected %s %s reason=%s',s,result.error_reason,c.reason)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--trade',action='store_true',help='Submit orders (default)')
    mode.add_argument('--observe',dest='trade',action='store_false',help='Evaluate signals without submitting orders')
    parser.set_defaults(trade=True)
    parser.add_argument('--enable-taker',action='store_true',help='Opt in to experimental IOC entries')
    parser.add_argument('--resume-inventory',action='store_true')
    parser.add_argument('--seconds',type=int,default=300)
    parser.add_argument('--reduce-last',type=int,default=60)
    parser.add_argument('--flatten-last',type=int,default=20)
    args=parser.parse_args()
    if args.seconds<=0 or not 0<=args.flatten_last<=args.reduce_last:
        parser.error('Require duration > 0 and 0 <= flatten-last <= reduce-last')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler('comp_mm_hybrid.log')])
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
        bot=HybridMM(ex,ticks,args.trade,enable_taker=args.enable_taker,resume_inventory=args.resume_inventory)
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
