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

    def test_free_root_tangent_matches_recorded_coordinates(self):
        from types import SimpleNamespace
        from m1mic.mdp import unflatten_state
        from rollout import WalkTrainer
        from steel_scene import tracking_state

        com = mx.array([.12, -.08, .09])
        order = mx.array([0])
        trainer = SimpleNamespace(com=com, to_tracker=order)
        q = mx.array([[.3, .2, .7, 0., 0., 0., 1., .1]])
        v = mx.array([[.1, .2, .3, .4, -.5, .6, .2]])
        state = tracking_state(q, v, com, order)
        tangent = mx.zeros((1, 14)).at[:, 3].add(1)
        _, derivative = mx.jvp(lambda x: WalkTrainer._lift(trainer, state, x),
                               [mx.zeros_like(tangent)], [tangent])
        eps = .001
        def rotated(sign):
            angle = sign * eps / 2
            quat = mx.array([[np.sin(angle), 0., 0., np.cos(angle)]], dtype=q.dtype)
            pose = mx.concatenate((q[:, :3], quat, q[:, 7:]), axis=1)
            return unflatten_state(tracking_state(pose, v, com, order))
        for actual, plus, minus in zip(derivative, rotated(1), rotated(-1), strict=True):
            np.testing.assert_allclose(np.asarray(actual), np.asarray((plus-minus)/(2*eps)), atol=3e-5)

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
