import unittest
import app as a


class Tests(unittest.TestCase):
    def test_cost(self):
        y = a.np.array([0, 1])
        self.assertEqual(a.metrics(y, 1-y, .5)["cost"], 5)

    def test_no_test_leakage(self):
        x, y = a.sample()
        first = a.evaluate(x, y)
        y[1200:] = 1-y[1200:]
        self.assertEqual(first["threshold"], a.evaluate(x, y)["threshold"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            a.evaluate(a.np.zeros((10, 3)), a.np.zeros(10))
