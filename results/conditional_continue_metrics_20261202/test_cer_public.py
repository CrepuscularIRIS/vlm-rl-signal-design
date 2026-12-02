import json,unittest
from pathlib import Path
from fractions import Fraction as F
from cer_metric import View,layout_progress,family_progress,balanced_cer,UndefinedMetric
D=Path(__file__).resolve().parent
v=View.from_geometry
root=v([0,0,100,100],[10,10]);ref=v([0,0,100,100],[100,100]);left=v([0,0,50,100],[50,100]);right=v([50,0,100,100],[50,100]);weak=v([0,0,100,100],[55,55])
class CER(unittest.TestCase):
 def p(self,crops,focus=(0,0,100,100)):
  return layout_progress(focus,[root],[root,ref],crops)[0]
 def test_no_call(self):self.assertEqual(self.p([]),(F(0),))
 def test_repeat(self):self.assertEqual(self.p([root,root]),(F(0),F(0),F(0)))
 def test_reference(self):self.assertEqual(self.p([ref]),(F(0),F(1)))
 def test_partial_and_disjoint_union(self):self.assertEqual(self.p([left,left,right]),(F(0),F(1,2),F(1,2),F(1)))
 def test_partial_density(self):self.assertEqual(self.p([weak]),(F(0),F(1,2)))
 def test_cap(self):self.assertEqual(self.p([v([0,0,100,100],[500,500])]),(F(0),F(1)))
 def test_wrong_region(self):self.assertEqual(self.p([right],(0,0,50,100)),(F(0),F(0)))
 def test_zero_gap(self):
  with self.assertRaises(UndefinedMetric):layout_progress([0,0,100,100],[root,ref],[root,ref],[])
 def test_invalid_box(self):
  with self.assertRaises(ValueError):v([0,0,0,1],[1,1])
  with self.assertRaises(ValueError):self.p([v([-1,0,50,100],[50,100])])
 def test_multi_layout_equal(self):
  path,_,_=family_progress([[0,0,50,100],[50,0,100,100]],[root],[root,ref],[left]);self.assertEqual(path[-1],F(1,2))
 def test_state_balance(self):self.assertEqual(balanced_cer([F(1),F(1)],[F(0)]),F(1,2))
if __name__=='__main__':unittest.main(verbosity=2)
