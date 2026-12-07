import unittest

from environment import outcomes


class CheckpointCost(unittest.TestCase):
    def test_stopping_tree(self):
        # Early EOS, paid late restart, and direct delegation have different costs.
        def run(p, q, tokens):
            return outcomes(p, q, int(tokens > 256), 0, 1, tokens, 100)

        self.assertEqual(run(0, 1, 256), (0, 256, 0))
        self.assertEqual(run(0, 1, 257), (1, 756, 1))
        self.assertEqual(run(1, 1, 257), (1, 500, 0))
        self.assertEqual(run(0, 0, 257), (0, 257, 0))
        correct, cost, late = run(0.25, 0.5, 257)
        self.assertEqual((correct, late), (0.625, 0.375))
        self.assertEqual(cost, 0.25*500 + 0.375*756 + 0.375*257)
