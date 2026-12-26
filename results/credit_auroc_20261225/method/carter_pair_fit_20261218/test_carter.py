import unittest
from carter_reference import Path, advantage, guide_probability, guided_group, need_label


class TestCarter(unittest.TestCase):
    def test_label(self):
        self.assertEqual(need_label([0]*8), 1)
        self.assertEqual(need_label([0]*7+[1]), 0)
        with self.assertRaises(ValueError):
            need_label([0]*7)

    def test_route(self):
        self.assertEqual([guide_probability(p) for p in (0, .01, .011, .49, .5, 1)],
                         [1, 1, .5, .5, 0, 0])
        self.assertTrue(guided_group(.2, .49))
        self.assertFalse(guided_group(.2, .5))

    def test_ea_mixed(self):
        r = advantage([Path(1, 1), Path(1, 3), Path(0, 0)], guided=False)
        self.assertEqual(r.reference, 1)
        self.assertEqual(r.auxiliary, (.025, -.025, 0))
        self.assertAlmostEqual(r.outcome[0], 1 / (2**.5 + 3e-6))
        self.assertAlmostEqual(r.total[0] - r.total[1], .05)

    def test_aa_validity(self):
        g = [Path(1, 0), Path(1, 0, attempted=True), Path(1, 0, code=True),
             Path(1, 0, valid_end=False), Path(1, 1), Path(0, 0)]
        r = advantage(g, guided=True)
        self.assertEqual([round(x, 6) for x in r.auxiliary], [.16, -.04, -.04, -.04, -.04, 0])

    def test_historical_min(self):
        g = [Path(1, 1), Path(1, 3), Path(1, 0, valid_end=False), Path(1, 0, retained=False)]
        r = advantage(g, guided=False, past_min=0)
        self.assertAlmostEqual(r.auxiliary[0], .02)
        self.assertEqual(r.auxiliary[2:], (0, 0))
        self.assertEqual(advantage(g, guided=False, past_min=4).reference, 1)

    def test_no_separation(self):
        for guided in (False, True):
            for ys in ([0]*8, [1]+[0]*7, [1]*8):
                r = advantage([Path(y, 2) for y in ys], guided=guided)
                self.assertEqual(r.auxiliary, (0,)*8)

    def test_all_correct(self):
        r = advantage([Path(1, 0), Path(1, 1)], guided=False)
        self.assertEqual(r.total, (.025, -.025))

    def test_mixed_g8(self):
        for k in range(1, 8):
            for guided in (False, True):
                for ddof in (0, 1):
                    g = [Path(int(i < k), i % 6) for i in range(8)]
                    r = advantage(g, guided=guided, ddof=ddof)
                    self.assertAlmostEqual(sum(r.auxiliary), 0)
                    self.assertGreater(min(r.total[:k]), max(r.total[k:]))
                    self.assertEqual(r.total[k:], r.outcome[k:])
