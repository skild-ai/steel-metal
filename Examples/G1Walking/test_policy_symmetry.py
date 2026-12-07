"""Check left/right action symmetry and its optimizer gradient on the G1 observation layout."""

import unittest
from importlib.util import find_spec

if find_spec("m1mic") is None:
    raise unittest.SkipTest("Set PYTHONPATH to the prepared M1Mimic checkout for this example")

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from m1mic import nets
from m1mic.algorithm import Mirror
from m1mic.sim import XiLayout
from m1mic.mdp import obs_dim
from m1mic.motion import GOAL_Q_OFFSET
from policy_symmetry import G1Reflection
from steel_scene import load_meta


class PolicySymmetryTests(unittest.TestCase):
    def test_mirrored_policy_and_projected_gradient(self):
        meta = load_meta()
        joints = len(meta["joint_names"])
        history, frames = 3, 2
        rng = np.random.default_rng(42)
        dim = obs_dim(joints)
        goal_dim = frames * (15 + 2 * joints)
        actor, buffers = nets.pi_init(rng, dim, goal_dim, joints, history, z_dim=8,
                                      enc_hidden=(16,), dec_hidden=(16,))
        rules = G1Reflection(meta, Mirror(meta["joint_names"], XiLayout(meta)), actor, history, frames)
        actor = rules.project(actor, initialize=True)
        obs = mx.array(rng.normal(size=(4, history, dim)).astype("f"))
        goal = mx.array(rng.normal(size=(4, goal_dim)).astype("f"))
        buffers = rules.balance_statistics({
            "obs_norm": nets.rn_update(buffers["obs_norm"], obs),
            "goal_norm": nets.rn_update(buffers["goal_norm"], goal),
        })
        ref = (GOAL_Q_OFFSET, mx.array(meta["default_joint_pos"]), mx.array(meta["action_scale"]))
        output_rule = rules.layers["dec"][-1][2:]

        def mirror(x, rule):
            indices, signs = rule
            return mx.take(x, indices, axis=-1) * signs

        def reflected_action(parameters):
            reflected_obs = mirror(obs, rules.normalizers["obs_norm"])
            reflected_goal = mirror(goal, rules.normalizers["goal_norm"])
            return mirror(nets.pi_apply(parameters, buffers, reflected_obs, reflected_goal, ref), output_rule)

        np.testing.assert_allclose(reflected_action(actor), nets.pi_apply(actor, buffers, obs, goal, ref),
                                   rtol=2e-5, atol=1e-5)
        cotangent = mx.array(rng.normal(size=(4, joints)).astype("f"))

        def direct(params):
            return (nets.pi_apply(params, buffers, obs, goal, ref) * cotangent).sum()

        def two_sides(params):
            return 0.5 * (direct(params) + (reflected_action(params) * cotangent).sum())

        for (name, actual), (_, expected) in zip(tree_flatten(rules.project(mx.grad(direct)(actor))),
                                                   tree_flatten(mx.grad(two_sides)(actor))):
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5, err_msg=name)
