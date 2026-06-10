import unittest

import numpy as np

from scripts.train_surrogate_tv_b2 import build_phi_trajectories


class BuildPhiTrajectoriesTest(unittest.TestCase):
    def test_uses_flow_dataset_length_not_external_train_length(self):
        class Net:
            capacity = np.ones(2)
            bpr_alpha = 0.15
            bpr_beta = 4.0

        flows = np.ones((2, 3, 2), dtype=np.float32)

        phi = build_phi_trajectories(Net(), flows)

        self.assertEqual(phi.shape, flows.shape)
        np.testing.assert_allclose(phi[:, 0, :], 1.0)


if __name__ == "__main__":
    unittest.main()
