"""Exercise two-way Metal feedback and worker failure while an MLX graph is waiting."""

import unittest
from importlib.util import find_spec

import mlx.core as mx
import numpy as np

from walk_workers import WalkWorkers


@unittest.skipUnless(find_spec("steel_walk_feedback"), "requires the example's compiled MLX extension")
class WalkWorkersTests(unittest.TestCase):
    def test_feedback_keeps_each_control_and_surfaces_worker_failure(self):
        with WalkWorkers() as workers:
            x = mx.array([1, 2], dtype=mx.float32)
            ex = workers.exchange(3, (2,), [(2,), (2,)])
            snapshots = []
            for i in range(3):
                value, negative = ex.step(x, i)
                snapshots.append(negative)
                x = value + 1
            workers.complete(ex, 3, lambda i, a: (2 * a, -a), snapshots)
            np.testing.assert_array_equal(mx.stack(snapshots), [[-1, -2], [-3, -5], [-7, -11]])

            def fail(i, a):
                raise ValueError("physics failed")

            ex = workers.exchange(1, (2,), [(2,)])
            with self.assertRaisesRegex(ValueError, "physics failed"):
                workers.complete(ex, 1, fail, ex.step(x, 0))
