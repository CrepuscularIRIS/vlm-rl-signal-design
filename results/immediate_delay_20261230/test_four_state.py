import itertools
import math
import unittest
from four_state import credit


class FourStateTests(unittest.TestCase):
    def test_three_examples(self):
        for vals, expected in [
            ((.20, .25, .20, .90, .35), (.05, .50, .50)),
            ((.20, .20, .20, .90, .90), (0., 0., 0.)),
            ((.20, .80, .25, .85, .40), (.55, 0., .55)),
        ]:
            a = credit(*vals[:3], future=vals[3], masked_future=vals[4])
            for x, target in zip((a.immediate, a.delayed, a.combined), expected):
                self.assertAlmostEqual(x, target)

    def test_negative_start_gap_is_visible(self):
        a = credit(.40, .20, .50, future=.70, masked_future=.80)
        self.assertAlmostEqual(a.delayed, .20)
        self.assertAlmostEqual(a.final_gap, -.10)

    def test_last(self):
        a = credit(.20, .50, .40, last=True)
        self.assertIsNone(a.delayed)
        self.assertAlmostEqual(a.combined, .10)

    def test_missing_or_invalid(self):
        for v in (None, math.inf, math.nan, -.1, 1.1):
            with self.assertRaises(ValueError):
                credit(.2, .3, .2, future=.6, masked_future=v)
        with self.assertRaises(ValueError):
            credit(-2, -1, -.9, scale="trace", future=.1, masked_future=-.7)
        with self.assertRaises(ValueError):
            credit(.1, .2, .3, future=.4, last=True)

    def test_algebra_and_bounds(self):
        for vals in itertools.product((.01, .25, .5, .75, 1.), repeat=5):
            for scale in ("prob", "trace"):
                raw = vals if scale == "prob" else tuple(map(math.log, vals))
                s = credit(*raw[:3], future=raw[3], masked_future=raw[4], scale=scale)
                a, b, c, d, e = (raw if scale == "prob" else
                                  tuple(-math.log(.1-x) for x in raw))
                self.assertAlmostEqual(s.immediate, max(0, min(b-a, b-c)))
                self.assertAlmostEqual(s.delayed, max(0, min(d-b, (d-e)-(b-c))))
                self.assertLessEqual(s.delayed, max(0, d-b))
                self.assertAlmostEqual(s.combined, max(s.immediate, s.delayed))
                if scale == "prob":
                    self.assertTrue(0 <= s.combined <= 1)


if __name__ == "__main__":
    unittest.main()
