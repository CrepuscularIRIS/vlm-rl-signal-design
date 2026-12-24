import itertools
import math
import unittest
from positive_evidence import allocate, from_ledger


class TestAllocation(unittest.TestCase):
    def test_example(self):
        p = [.20,.21,.79,.85]
        r = allocate(p,[30,45,17],normalize=False)
        for got,ref in zip(r.delayed,[.155,.45,.045]):
            self.assertAlmostEqual(got,ref)
        self.assertAlmostEqual(sum(r.delayed),.65)
        self.assertAlmostEqual(allocate(p,[30,45,17]).delayed[0],.155/.65)

    def test_one_hop(self):
        self.assertEqual(allocate([.5,.5,.5,1],[4,8,10]).delayed,(0,.25,.75))
        self.assertEqual(allocate([0,.5,.5,.25],[4,8,10]).delayed,(1,0,0))
        self.assertEqual(allocate([.7,.6,.5],[4,8]).delayed,(0,0))
        self.assertEqual(allocate([0],[ ]).delayed,())

    def test_small_gain(self):
        a=allocate([.4,.4,.40000001],[5,8])
        self.assertEqual(a.delayed,(.25,.75))
        self.assertAlmostEqual(sum(a.gain),1e-8)

    def test_invalid(self):
        for p,n in [([0,1],[0]),([.4],[2]),([0,math.nan],[2]),([0,1.1],[2])]:
            with self.assertRaises(ValueError):
                allocate(p,n)
        with self.assertRaises(ValueError):
            allocate([0,1],[1],rho=1.1)

    def test_support(self):
        row=dict(Y=1,raw_all=0,excluded=False,C=2,kind='G4',fw_status='ready',
                 fw=dict(gold=[.1,.1,.5],lengths=[5,10]))
        self.assertEqual(from_ledger(row).per_token_d,(.05,.075))
        for k,v in dict(Y=0,raw_all=1,excluded=True,C=1,fw=None,fw_status='missing_gold').items():
            self.assertIsNone(from_ledger({**row,k:v}))

    def test_conservation(self):
        for t in range(1,6):
            n=tuple(range(3,3+t))
            for g in itertools.product([0.,.25,1.],repeat=t+1):
                for norm,rho in itertools.product([True,False],[0.,.25,1.]):
                    a=allocate(g,n,rho=rho,normalize=norm)
                    expected=float(any(a.gain)) if norm else sum(a.gain)
                    for delta in (a.per_token_i,a.per_token_d):
                        self.assertGreaterEqual(min(delta),0.)
                        self.assertAlmostEqual(sum(s*x for s,x in zip(delta,n)),expected)
                    for j in range(1,t):
                        # Difference of prefix masses equals the amount crossing that edge.
                        self.assertAlmostEqual(sum(a.delayed[:j])-sum(a.immediate[:j]),rho*a.immediate[j])
