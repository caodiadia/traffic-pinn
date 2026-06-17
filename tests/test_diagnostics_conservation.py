import unittest

import numpy as np

from traffic_assignment.diagnostics import node_conservation_metrics, supplies_from_od_matrices
from traffic_assignment.time_varying_od import reconstruct_tv_od_split


class NodeConservationMetricsTest(unittest.TestCase):
    def test_zero_when_flow_matches_node_supply(self):
        incidence_out = np.array([[1.0], [0.0]])
        incidence_in = np.array([[0.0], [1.0]])
        flows = np.array([[10.0]])
        supplies = np.array([[10.0, -10.0]])

        metrics = node_conservation_metrics(flows, supplies, incidence_out, incidence_in)

        self.assertEqual(metrics["mean_abs_residual"], 0.0)
        self.assertEqual(metrics["rmse_residual"], 0.0)
        self.assertEqual(metrics["relative_l1_residual_pct"], 0.0)

    def test_reports_relative_l1_residual(self):
        incidence_out = np.array([[1.0], [0.0]])
        incidence_in = np.array([[0.0], [1.0]])
        flows = np.array([[8.0]])
        supplies = np.array([[10.0, -10.0]])

        metrics = node_conservation_metrics(flows, supplies, incidence_out, incidence_in)

        self.assertEqual(metrics["mean_abs_residual"], 2.0)
        self.assertEqual(metrics["rmse_residual"], 2.0)
        self.assertAlmostEqual(metrics["relative_l1_residual_pct"], 20.0)

    def test_supplies_from_full_od_matrices(self):
        od = np.array([[[0.0, 10.0], [3.0, 0.0]]])

        supplies = supplies_from_od_matrices(od)

        np.testing.assert_allclose(supplies, np.array([[7.0, -7.0]]))

    def test_reconstruct_tv_od_split_replays_rng_sequence(self):
        base = np.array([[0.0, 10.0], [5.0, 0.0]])
        profile = np.array([0.4, 0.6])
        seed = 7

        rng = np.random.default_rng(seed)
        generated = []
        from traffic_assignment.time_varying_od import generate_tv_od

        for _ in range(3):
            generated.append(generate_tv_od(base, rng, T=2, profile=profile))

        train = reconstruct_tv_od_split(base, profile, "train", {"train": 2, "val": 1}, seed=seed)
        val = reconstruct_tv_od_split(base, profile, "val", {"train": 2, "val": 1}, seed=seed)

        np.testing.assert_allclose(train, np.stack(generated[:2], axis=0))
        np.testing.assert_allclose(val, np.stack(generated[2:], axis=0))


if __name__ == "__main__":
    unittest.main()
