"""Sagittal reflection of G1 observations, reference frames and motor commands."""

import math

import mlx.core as mx
import numpy as np


def concatenate(*fields):
    offset = 0
    indices, signs = [], []
    for index, sign in fields:
        indices.extend(offset + index)
        signs.extend(sign)
        offset += len(index)
    return np.asarray(indices, dtype=np.int32), np.asarray(signs, dtype=np.float32)


def hidden_pairs(width):
    if width % 2:
        raise ValueError("Mirrored G1 policies require even hidden widths")
    return np.roll(np.arange(width, dtype=np.int32), width // 2), np.ones(width, dtype=np.float32)


class G1Reflection:
    def __init__(self, meta, mirror, policy, history, goal_frames):
        # Use the same signed joint permutation as the pinned G1 motion tracker.
        joints, signs = np.asarray(mirror.perm), np.asarray(mirror.sign)
        if not (np.allclose(np.asarray(meta["default_joint_pos"])[joints] * signs, meta["default_joint_pos"])
                and np.allclose(np.asarray(meta["action_scale"])[joints], meta["action_scale"])):
            raise ValueError("Joint targets and motor scales must respect sagittal reflection")

        direction = np.array([1, -1, 1], np.float32)
        joint = joints, signs
        linear = np.arange(3), direction
        angular = np.arange(3), -direction
        # The 6D orientation representation stores the first two columns of R.
        orientation = np.arange(6), (direction[:, None] * direction[None, :2]).ravel()
        obs = concatenate(joint, joint, angular, linear, joint, orientation)
        frame = concatenate(linear, orientation, linear, angular, joint, joint)
        goal = concatenate(*([frame] * goal_frames))
        inputs = {"enc": goal, "dec": concatenate(hidden_pairs(policy["enc"][-1]["b"].size),
                                                   *([obs] * history))}
        self.normalizers = {name: tuple(map(mx.array, perm))
                            for name, perm in (("obs_norm", obs), ("goal_norm", goal))}
        self.layers = {}
        for name, layers in policy.items():
            rule = inputs[name]
            self.layers[name] = []
            for index, layer in enumerate(layers):
                output = joint if name == "dec" and index == len(layers) - 1 else hidden_pairs(layer["b"].size)
                if layer["w"].shape != (len(rule[0]), len(output[0])):
                    raise ValueError("Actor dimensions disagree with the G1 observation or goal layout")
                self.layers[name].append(tuple(map(mx.array, (*rule, *output))))
                rule = output

    def project(self, policy, *, initialize=False):
        # At initialization combine two independent weights at their original variance.
        # Subsequent projections are the orthogonal average with the reflected tensor.
        factor = math.sqrt(0.5) if initialize else 0.5
        projected = {}
        for name, layers in policy.items():
            result = []
            for layer, (rows, row_signs, cols, col_signs) in zip(layers, self.layers[name]):
                weights, bias = layer["w"], layer["b"]
                reflected = mx.take(mx.take(weights, rows, axis=0), cols, axis=1) * row_signs[:, None] * col_signs
                result.append({"w": (weights + reflected) * factor,
                               "b": (bias + mx.take(bias, cols) * col_signs) * factor})
            projected[name] = result
        return projected

    def balance_statistics(self, buffers):
        result = dict(buffers)
        for name, (indices, signs) in self.normalizers.items():
            stats = buffers[name]
            mean, var = stats["mean"], stats["var"]
            mirrored_mean = mx.take(mean, indices) * signs
            # Pool the within-side variance and the between-side means.
            result[name] = dict(stats, mean=(mean + mirrored_mean) * 0.5,
                                var=(var + mx.take(var, indices)) * 0.5 + ((mean - mirrored_mean) * 0.5) ** 2)
        return result
