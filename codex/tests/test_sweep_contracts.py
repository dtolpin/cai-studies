from __future__ import annotations

import unittest

import jax.numpy as jnp
import numpy as np

from mppi.gridworld import GridWorld, GridWorldSpec
from mppi.policy_vsmc import _systematic_resample_indices_u, surrogate_objective_from_arrays


class TestSweepContracts(unittest.TestCase):
    def test_state_features_match_expected_cell_centers(self):
        env = GridWorld(
            GridWorldSpec(
                n_rows=4,
                n_cols=4,
                start=(0, 0),
                goal_cells=((3, 3),),
            )
        )
        # 4x4 centers at {-0.75, -0.25, 0.25, 0.75}
        # with y increasing upward.
        s_start = env.coord_to_state((0, 0))
        s_goal = env.coord_to_state((3, 3))
        x0, y0 = env.state_features(s_start)
        xg, yg = env.state_features(s_goal)
        self.assertAlmostEqual(float(x0), -0.75, places=6)
        self.assertAlmostEqual(float(y0), 0.75, places=6)
        self.assertAlmostEqual(float(xg), 0.75, places=6)
        self.assertAlmostEqual(float(yg), -0.75, places=6)

    def test_systematic_resampling_matches_formula(self):
        probs = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
        u = 0.37
        idx = _systematic_resample_indices_u(probs, u)

        # Manual replica of the systematic resampling formula.
        n = len(probs)
        step = 1.0 / n
        i = -1
        cum = 0.0
        expected = []
        while len(expected) != n:
            if u < cum:
                expected.append(i)
                u += step
            else:
                i = (i + 1) % n
                cum += probs[i]
        self.assertEqual(idx, expected)

    def test_surrogate_uses_resample_aware_logz(self):
        # Single-particle/single-action synthetic trace:
        # step increments = [1, 2, 3], resampled at t=1 and t=2.
        # logZ contributions should be:
        # t0: none
        # t1: (1+2)
        # t2: (3) after reset at t1
        # total logZ = 6 for n=1.
        features = jnp.zeros((3, 1, 2), dtype=jnp.float32)
        actions = jnp.zeros((3, 1), dtype=jnp.int32)
        first_visit = jnp.zeros((3, 1), dtype=jnp.float32)
        rewards = jnp.array([[1.0], [2.0], [3.0]], dtype=jnp.float32)
        resampled = jnp.array([0.0, 1.0, 1.0], dtype=jnp.float32)

        # Dummy params for one-action setup: logits always 0 => logq terms are 0.
        params = [{"w": jnp.zeros((2, 1), dtype=jnp.float32), "b": jnp.zeros((1,), dtype=jnp.float32)}]
        obj = surrogate_objective_from_arrays(
            params,
            features,
            actions,
            first_visit,
            rewards,
            resampled,
            num_actions=1,
        )
        # With num_actions=1 and first_visit=0, score-function term is zero, so obj = logZ.
        self.assertAlmostEqual(float(obj), 6.0, places=6)


if __name__ == "__main__":
    unittest.main()
