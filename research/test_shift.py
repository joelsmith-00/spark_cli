import itertools
import unittest
from fractions import Fraction as F

from shift import REPORT, audit, exact, radius


class TestShift(unittest.TestCase):
    def test_grid_against_enumeration(self):
        weights = [F(1, 4), F(1, 4), F(1, 2)]
        grid = [(F(i, 8), F(j, 8), F(8-i-j, 8))
                for i in range(9) for j in range(9-i)]
        for gains in itertools.product((-1, 0, 1), repeat=3):
            distances = [sum(abs(x-y) for x,y in zip(q, weights))/2
                         for q in grid if sum(x*g for x,g in zip(q,gains)) <= 0]
            self.assertEqual(radius(weights, gains), min(distances, default=None))

    def test_archive(self):
        rows = audit(REPORT.read_text(encoding="utf8"))
        self.assertEqual([r[-1] for r in rows], [0,F(18,55),F(18,55),
                                                F(1,5),F(27,140),F(51,275)])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            radius([F(1,3)], [0])
        with self.assertRaises(ValueError):
            audit(REPORT.read_text(encoding="utf8").replace("20 / 2", "21 / 2"))

    def test_discordance(self):
        self.assertEqual(exact(0,0), 1)
        self.assertEqual(exact(11,2), F(23,1024))
