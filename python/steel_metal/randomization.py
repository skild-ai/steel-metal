# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-world model parameters: the simulation-side seam for domain randomization.

The simulator draws nothing itself. ``randomize`` draws per-world values from
a seeded NumPy generator. A caller can also fill ``WorldParameters`` directly.
These values initialize the model. A simulation can update supported body, joint,
shape and gravity properties between steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model import Model


@dataclass(frozen=True)
class WorldParameters:
    """Per-world overrides of a Model's parameters, world-major. None keeps the model's values.

    * ``gravity`` [worlds, 3], acceleration in world axes [m/s²].
    * ``link_mass_scale`` [worlds, links_per_world], > 0: scales each link's mass and inertia.
    * ``link_friction`` [worlds, links_per_world], >= 0: replaces each link's friction coefficient.
    * ``drive_gain_scale`` [worlds, dofs_per_world], >= 0: scales each DOF's drive stiffness and damping.
    """

    link_mass_scale: Optional[np.ndarray] = None
    link_friction: Optional[np.ndarray] = None
    drive_gain_scale: Optional[np.ndarray] = None
    gravity: Optional[np.ndarray] = None


def model_dofs(model: Model) -> int:
    """DOFs per world of a model (free 6, ball 3, revolute and prismatic 1, fixed 0)."""
    return model.dof_count


def randomize(model: Model, worlds: int, seed: int, *, mass_scale: Optional[tuple[float, float]] = None,
              friction: Optional[tuple[float, float]] = None,
              gain_scale: Optional[tuple[float, float]] = None) -> WorldParameters:
    """Uniform per-world draws from ``numpy.random.default_rng(seed)``: one mass
    scale per link, one friction per link, one gain scale per DOF, each from
    its (low, high) range; a range left None is not randomized. The same seed
    gives the same parameters."""
    rng = np.random.default_rng(seed)
    links = model.link_count
    dofs = model_dofs(model)

    def draw(bounds, width):
        if bounds is None:
            return None
        low, high = bounds
        return rng.uniform(low, high, (worlds, width)).astype(np.float32)

    return WorldParameters(link_mass_scale=draw(mass_scale, links), link_friction=draw(friction, links),
                           drive_gain_scale=draw(gain_scale, dofs))
