import unittest
import numpy as np
from experiment import split_data, tilt, fit_models, evaluate, TEST_ANGLES


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x_train, cls.x_test, cls.y_train, cls.y_test = split_data()
        cls.models = fit_models(cls.x_train, cls.y_train)

    def test_split_and_shapes(self):
        self.assertEqual(len(self.y_train) + len(self.y_test), 1797)
        self.assertEqual(self.x_test.shape, (450, 8, 8))

    def test_zero_rotation_matches_original(self):
        np.testing.assert_array_equal(tilt(self.x_test, 0), self.x_test)

    def test_rotating_batch_matches_individual(self):
        np.testing.assert_allclose(tilt(self.x_test[:2], 15),
                                   np.concatenate([tilt(a[None], 15) for a in self.x_test[:2]]))

    def test_predictions(self):
        rows, predictions = evaluate(self.models, self.x_test, self.y_test)
        self.assertEqual(len(rows), 2 * len(TEST_ANGLES))
        self.assertTrue(all(0 <= row["accuracy"] <= 1 for row in rows))
        for pair in predictions.values():
            self.assertTrue(all(p.shape == (450,) for p in pair))


if __name__ == "__main__":
    unittest.main()
