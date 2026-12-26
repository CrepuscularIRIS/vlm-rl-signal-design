import unittest
from credit import kappa_group,apply
class T(unittest.TestCase):
 def test_floor(self):
    tau,k=kappa_group([[0,.001],[0,.2],[0,.4],[0,.8]])
    self.assertAlmostEqual(tau,.3)
    self.assertAlmostEqual(k[0][0],.001/.3)
    self.assertAlmostEqual(k[-1][0],1.)
 def test_low(self):
    tau,k=kappa_group([[0,.001]]*8)
    self.assertEqual(k[0],[1])
 def test_zero(self):
    self.assertEqual(kappa_group([[.1,.1],[0,0],None,[.3],[0,.01]]),(0,[[0.],[0.],[],[],[1.]]))
 def test_recovery(self):
    _,k=kappa_group([[.9,.1,.2,.8]])
    for v,j in zip(k[0],[-8,1,6]):self.assertAlmostEqual(v,j/15)
 def test_masks(self):
    a=[.05]*12
    b=apply(a,[1,-.25],[([1,2],[4]),([6],[7,8])])
    self.assertEqual(b,[.05,.45,.45,.05,.45,.05,-.05,-.05,-.05,.05,.05,.05])
    self.assertRaises(ValueError,apply,a,[1],[([0],[0])])
 def test_invalid(self):
    self.assertRaises(ValueError,kappa_group,[[.1,float('nan')]])
if __name__=='__main__':unittest.main()
