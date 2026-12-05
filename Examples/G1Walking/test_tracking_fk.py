"""Regression tests against the pinned M1Mimic kinematics and MLX autodiff."""

import unittest
from importlib.util import find_spec

if find_spec("m1mic") is None:
    raise unittest.SkipTest("Set PYTHONPATH to the prepared M1Mimic checkout for this example")

import mlx.core as mx
import numpy as np
from m1mic.kin import Kinematics
from steel_scene import load_meta
from tracking_fk import TrackingKinematics


class TrainingKernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(31)

    def array(self, shape):
        return mx.array(self.rng.standard_normal(shape).astype(np.float32))

    def test_link_motion_and_pullback(self):
        meta = load_meta()
        reference = Kinematics(meta)
        optimized = TrackingKinematics(meta)
        j = reference.num_joints
        for batch, all_bodies in [((), True), ((2, 5), False)]:
            with self.subTest(batch=batch):
                inputs = [self.array((*batch, *dims)) for dims in [(3,), (3, 3), (3,), (3,), (j,), (j,)]]

                def original(*state, all_bodies=all_bodies):
                    return reference.forward(*state, all_bodies=all_bodies)

                def fused(*state, all_bodies=all_bodies):
                    return optimized.forward(*state, all_bodies=all_bodies)

                seeds = [self.array(x.shape) for x in original(*inputs)]
                expected, gradients = mx.vjp(original, inputs, seeds)
                result, pullback = mx.vjp(fused, inputs, seeds)
                for a, b in zip((*expected, *gradients), (*result, *pullback), strict=True):
                    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=3e-5, rtol=3e-5)

                def score(state, seeds=seeds, fused=fused):
                    return sum(mx.sum(x * g) for x, g in zip(fused(*state), seeds, strict=True)).item()

                direction = [self.array(x.shape) * 0.1 for x in inputs]
                epsilon = 0.002
                plus, minus = [
                    [x + sign * epsilon * u for x, u in zip(inputs, direction)] for sign in (1, -1)
                ]
                difference = (score(plus) - score(minus)) / (2 * epsilon)
                projected = sum(mx.sum(g * u) for g, u in zip(pullback, direction)).item()
                np.testing.assert_allclose(projected, difference, atol=0.04, rtol=0.005)
