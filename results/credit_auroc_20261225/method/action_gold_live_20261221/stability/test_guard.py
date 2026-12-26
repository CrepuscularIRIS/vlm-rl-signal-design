import unittest
from guard import field_credit, length_receipt, rms_control

class TestGuard(unittest.TestCase):
    def test_field(self):
        for v in [-5,-.12,0,.12,5]:
            for b in [4,16,20,21,44,272,307]:
                for k,n in [(1,0),(2,3)]:
                    box,source=field_credit(v,b,n,k)
                    self.assertAlmostEqual(box*b,v*min(b,20))
                    self.assertAlmostEqual(source,v if n else 0.)
                    if b<=20:self.assertEqual(box,v)
    def test_layout(self):
        for args in [(1,0,0,1),(1,4,3,1),(1,4,0,2),(float('nan'),4,0,1)]:
            with self.assertRaises(ValueError):field_credit(*args)
    def test_scale(self):
        self.assertEqual(rms_control([.02,.02]),[0,0])
        a=rms_control([.015303,.015301,.015421,.015163,.014798,.015996])
        self.assertTrue(all(.9<x<1.1 for x in a))
    def test_observe(self):
        ids=list(range(640))
        r=length_receipt(ids,'<think>abc</think><grounding>{"bbox_2d":[0.'+'7'*500,'length',1)
        self.assertEqual(r['longest_digits'],500)
        self.assertEqual(r['truncated_ids'],ids)
        self.assertEqual(r['offsets']['</grounding>'],-1)
        self.assertNotIn('truncated_ids',length_receipt([5],'x','stop',2))
if __name__=='__main__':unittest.main()
