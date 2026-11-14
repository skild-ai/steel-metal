"""Per-world model parameters: the simulation-side seam for domain randomization.

The simulator draws nothing itself. ``randomize`` draws per-world values from
a seeded numpy generator; any other source works as long as it fills a
``WorldParameters``. They are fixed when the Sim is created.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model import Model


@dataclass(frozen=True)
class WorldParameters:
    """Per-world overrides of a Model's parameters, world-major. None keeps the model's values.

    * ``link_mass_scale`` [worlds, links_per_world], > 0: scales each link's mass and inertia.
    * ``link_friction`` [worlds, links_per_world], >= 0: replaces each link's friction coefficient.
    * ``drive_gain_scale`` [worlds, dofs_per_world], >= 0: scales each DOF's drive stiffness and damping.
    """

    link_mass_scale: Optional[np.ndarray] = None
    link_friction: Optional[np.ndarray] = None
    drive_gain_scale: Optional[np.ndarray] = None


def model_dofs(model: Model) -> int:
    """DOFs per world of a Model (free 6, ball 3, revolute and prismatic 1, fixed 0)."""
    per_joint = {"free": 6, "ball": 3, "revolute": 1, "prismatic": 1, "fixed": 0}
    return sum(per_joint[link.joint] for links in model.articulations for link in links)


def randomize(model: Model, worlds: int, seed: int, *, mass_scale: Optional[tuple[float, float]] = None,
              friction: Optional[tuple[float, float]] = None,
              gain_scale: Optional[tuple[float, float]] = None) -> WorldParameters:
    """Uniform per-world draws from ``numpy.random.default_rng(seed)``: one mass
    scale per link, one friction per link, one gain scale per DOF, each from
    its (low, high) range; a range left None is not randomized. The same seed
    gives the same parameters."""
    rng = np.random.default_rng(seed)
    links = sum(len(a) for a in model.articulations)
    dofs = model_dofs(model)

    def draw(bounds, width):
        if bounds is None:
            return None
        low, high = bounds
        return rng.uniform(low, high, (worlds, width)).astype(np.float32)

    return WorldParameters(link_mass_scale=draw(mass_scale, links), link_friction=draw(friction, links),
                           drive_gain_scale=draw(gain_scale, dofs))
