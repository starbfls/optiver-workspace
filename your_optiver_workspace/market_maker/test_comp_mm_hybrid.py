"""Offline smoke tests: python -m unittest test_comp_mm_hybrid.py"""
import unittest
from types import SimpleNamespace as N
from comp_mm_hybrid import HybridMM, Quote, State, STOCKS


def book(mid=100., tick=.1, imbalance=0):
    return N(bids=[N(price=round(mid-tick/2,8),volume=10+imbalance)], asks=[N(price=round(mid+tick/2,8),volume=10-imbalance)])


class Exchange:
    def __init__(self):
        self.pos={}; self.pnl=0.; self.books={s:book(100.05) for s in STOCKS}; self.orders={s:{} for s in STOCKS}; self.sent=[]; self.fills={s:[] for s in STOCKS}; self.n=0; self.reject=False
    def get_positions(self): return dict(self.pos)
    def get_pnl(self): return self.pnl
    def get_last_price_book(self,s): return self.books[s]
    def get_outstanding_orders(self,s): return dict(self.orders[s])
    def poll_new_trades(self,s):
        f=self.fills[s]; self.fills[s]=[]; return f
    def delete_order(self,s,order_id):
        self.sent.append(('delete',s,order_id))
        if self.reject: return N(success=False,error_reason='test')
        self.orders[s].pop(order_id,None); return N(success=True)
    def insert_order(self,s,price,volume,side,order_type):
        self.n+=1; self.sent.append(('insert',s,side,price,volume,order_type))
        if order_type=='limit': self.orders[s][self.n]=N(order_id=self.n,price=price,volume=volume,side=side)
        else: self.pos[s]=self.pos.get(s,0)+volume*(1 if side=='bid' else -1)
        return N(success=True,order_id=self.n)


class Tests(unittest.TestCase):
    def setUp(self):
        self.t=0.; self.ex=Exchange(); self.bot=HybridMM(self.ex,{s:.1 for s in STOCKS},True,clock=lambda:self.t)
    def warm(self):
        for i in range(7):
            self.t=i*.2; self.bot.step()
    def test_select_and_jump_cancel(self):
        self.warm()
        active=[s for s,orders in self.ex.orders.items() if orders]
        self.assertTrue(active); self.assertLessEqual(len(active),3)
        s=active[0]; self.t+=.2; self.ex.books[s]=book(100.65)
        _,entries=self.bot.step()
        self.assertFalse(any(c.symbol==s for c in entries)); self.assertFalse(self.ex.orders[s]); self.assertGreater(self.bot.states[s].cooldown,self.t)
    def test_drawdown_exit(self):
        self.warm(); self.ex.pos['AMD']=3; self.ex.pnl=-26; self.t+=1.1
        exits,entries=self.bot.step(); self.assertTrue(self.bot.stopped); self.assertFalse(entries); self.assertTrue(any(c.symbol=='AMD' and c.kind=='ioc' for c in exits))
        self.t+=1.1; self.bot.step(); self.assertLess(self.ex.pos['AMD'],3)
    def test_reduce_only(self):
        self.ex.pos['AMD']=-3; self.t=1.; exits,entries=self.bot.step(reduce_only=True)
        self.assertFalse(entries); self.assertEqual(exits[0].side,'bid'); self.assertLessEqual(exits[0].size,3)
    def test_partial_keep(self):
        c=Quote('AMD','bid',100,2,'limit','maker'); self.ex.orders['AMD'][1]=N(order_id=1,price=100,volume=1,side='bid')
        self.bot.reconcile([],[c]); self.assertFalse(self.ex.sent)
    def test_failed_cancel_blocks_new_entry(self):
        self.ex.orders['AMD'][1]=N(order_id=1,price=100,volume=1,side='bid'); self.ex.reject=True
        self.bot.reconcile([],[Quote('MU','bid',100,1,'limit','maker')]); self.assertFalse(any(x[0]=='insert' for x in self.ex.sent))
    def test_rate_reserve(self):
        self.assertEqual(sum(self.bot.message(entry=True) for _ in range(20)),9)
        self.assertEqual(sum(self.bot.message() for _ in range(20)),3)
        self.t=1.01; self.assertTrue(self.bot.message(entry=True))
    def test_actual_fill_markout(self):
        st=State(); st.pending.append((0,'bid',100.,'maker')); st.observe(book(100.2),.1,1.0)
        n,avg,_=st.stats('maker','bid',1.0); self.assertEqual(n,1); self.assertAlmostEqual(avg,2.)
    def test_observe_no_orders(self):
        b=HybridMM(self.ex,{'AMD':.1},False,clock=lambda:self.t)
        for i in range(10): self.t=i*.2; b.step()
        self.assertFalse(self.ex.sent)
    def test_flatten_ioc_exit(self):
        self.ex.pos['AMD']=1; self.bot.step(flatten=True); self.assertEqual(self.ex.pos['AMD'],0)
    def test_gross_limit(self):
        self.ex.pos['AMD']=20
        self.bot.reconcile([],[Quote('MU','bid',100,2,'limit','maker')]); self.assertFalse(self.ex.sent)

if __name__=='__main__': unittest.main()
