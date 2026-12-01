# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Closed-form 5 ms Steel fixture for a two-kilogram sphere on a level plane."""

import numpy as np


def sphere_step(gap, velocity):
    """Return outgoing (linear xyz, angular xyz) for the test sphere.

    Radius 0.1 m, isotropic inertia 0.1 kg m², unit friction, zero restitution
    and no damping. The normal and both tangents decouple in effective mass.
    """
    gap = np.asarray(gap, dtype=np.float64)
    result = np.array(velocity, dtype=np.float64, copy=True)
    result[..., 2] -= 9.81 * 0.005
    target = -np.where(gap < 0, 0.2, 1.0) * gap / 0.005
    normal_change = np.where(gap <= 0.004, np.maximum(target - result[..., 2], 0), 0)
    result[..., 2] += normal_change

    # Steel applies the impulse at the midpoint of the surface witnesses.
    lever = 0.1 + 0.5 * gap
    tangent = result[..., :2] + lever[..., None] * np.stack(
        (-result[..., 4], result[..., 3]), axis=-1
    )
    tangent_mobility = 1 / 2 + lever**2 / 0.1
    impulse = -tangent / tangent_mobility[..., None]
    norm = np.linalg.norm(impulse, axis=-1)
    scale = np.minimum(
        1.0, np.divide(2 * normal_change, norm, out=np.ones_like(norm), where=norm > 0)
    )
    impulse *= scale[..., None]
    result[..., :2] += impulse / 2
    result[..., 3:5] += (
        lever[..., None] * np.stack((impulse[..., 1], -impulse[..., 0]), axis=-1) / 0.1
    )
    return result
