import unittest
from core_metrics import summarize,continue_index,mcy
class CoreTests(unittest.TestCase):
    def row(self,i,y=0,complete=True,request=False,crops=0,violation=False):
        return dict(family='synthetic',draw=i,Y=y,complete=complete,first_request=request,crops=crops,zero_budget_request=violation,tokens=10)
    def test_pass(self):
        r=[self.row(i,y=int(i==0)) for i in range(8)]
        m=summarize(r);self.assertEqual(m['pass1'],.125);self.assertEqual(m['pass8'],1)
    def test_invalid_request(self):
        r=[self.row(i,complete=False,request=True,violation=True) for i in range(8)]
        m=summarize(r);self.assertEqual(m['pass1'],0);self.assertEqual(m['first_request'],1);self.assertEqual(m['completion'],0);self.assertEqual(m['zero_budget_request'],8)
        self.assertIsNone(m['mean_crops_correct'])
    def test_incomplete_slots(self):
        with self.assertRaises(AssertionError):summarize([self.row(i) for i in range(7)])
    def test_n1_no_pass8(self):
        self.assertIsNone(summarize([self.row(0,y=1)],n=1)['pass8'])
    def test_continue(self):
        self.assertAlmostEqual(continue_index({'C':{'first_request':.2},**{s:{'first_request':.8} for s in 'BMT'}})['J'],.6)
    def test_mcy(self):
        self.assertAlmostEqual(mcy(.5,.55,1,2,True),5)
        self.assertIsNone(mcy(.5,.55,2,1,True));self.assertIsNone(mcy(.5,.55,1,2,False))
if __name__=='__main__':unittest.main()
