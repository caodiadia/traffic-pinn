import unittest

import numpy as np
import torch

from scripts.eval_surrogate_tv_b2 import infer_b2_sequence


class InferB2SequenceTest(unittest.TestCase):
    def test_feeds_previous_prediction_into_next_period_phi(self):
        class Net:
            capacity = np.ones(2)
            bpr_alpha = 1.0
            bpr_beta = 1.0

        class Model:
            def __init__(self):
                self.phis = []

            def __call__(self, od, phi):
                self.phis.append(phi.detach().cpu().numpy().copy())
                return torch.ones((1, 2), dtype=torch.float32)

        model = Model()
        od_t = np.zeros((2, 3), dtype=np.float32)
        period_means = np.array([2.0, 3.0], dtype=np.float32)

        pred = infer_b2_sequence(model, Net(), od_t, period_means, "cpu")

        self.assertEqual(pred.shape, (2, 2))
        np.testing.assert_allclose(pred[0], [2.0, 2.0])
        np.testing.assert_allclose(model.phis[0], np.ones((1, 2)))
        np.testing.assert_allclose(model.phis[1], np.array([[3.0, 3.0]]))


if __name__ == "__main__":
    unittest.main()
