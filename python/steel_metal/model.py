"""Model authoring: articulations of links (a body plus the joint to its parent)."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, field
from typing import Sequence

from . import _native as native

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # x, y, z, w


@dataclass(frozen=True)
class Pose:
    """A rigid transform. Quaternions are (x, y, z, w)."""

    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Link:
    """One body and the joint attaching it to `parent` (-1 = world).

    Anchors place the joint frame in the parent body frame and in this body's
    frame. Drives are implicit PD on the joint coordinate; their position and
    velocity targets, and a joint torque, are per-step inputs of the Sim.
    """

    joint: str = "revolute"  # revolute | prismatic | ball | fixed | free (root only)
    parent: int = -1
    parent_anchor: Pose = Pose()
    child_anchor: Pose = Pose()
    axis: Vec3 = (0.0, 0.0, 1.0)
    mass: float = 1.0
    inertia: Vec3 = (1.0, 1.0, 1.0)  # principal, about the COM
    com: Vec3 = (0.0, 0.0, 0.0)
    gravity_scale: float = 1.0
    armature: float = 0.0
    stiffness: float = 0.0  # drive position gain (target_ke)
    damping: float = 0.0  # drive velocity gain (target_kd)
    passive_stiffness: float = 0.0
    passive_damping: float = 0.0
    effort_limit: float = math.inf
    limits: tuple[float, float] = (-math.inf, math.inf)
    velocity_limit: float = math.inf

    def _desc(self) -> native.LinkDesc:
        if self.joint not in native.JOINT:
            raise ValueError(f"unknown joint {self.joint!r}; expected one of {sorted(native.JOINT)}")
        d = native.LinkDesc()
        native.lib.steel_link_desc_init(ctypes.byref(d))
        d.joint_type = native.JOINT[self.joint]
        d.parent = self.parent
        for target, pose in ((d.parent_anchor, self.parent_anchor), (d.child_anchor, self.child_anchor)):
            target.position[:] = list(pose.position)
            target.rotation[:] = list(pose.rotation)
        d.axis[:] = list(self.axis)
        d.mass = self.mass
        d.inertia[:] = list(self.inertia)
        d.com[:] = list(self.com)
        d.gravity_scale = self.gravity_scale
        d.armature = self.armature
        d.target_ke = self.stiffness
        d.target_kd = self.damping
        d.passive_stiffness = self.passive_stiffness
        d.passive_damping = self.passive_damping
        d.effort_limit = self.effort_limit
        d.limit_lower, d.limit_upper = self.limits
        d.velocity_limit = self.velocity_limit
        return d


@dataclass
class Model:
    """One world's worth of articulations. A Sim replicates it `worlds` times."""

    articulations: list[list[Link]] = field(default_factory=list)
    gravity: Vec3 = (0.0, 0.0, -9.81)

    def add_articulation(self, links: Sequence[Link]) -> "Model":
        self.articulations.append(list(links))
        return self

    def _build(self) -> ctypes.c_void_p:
        """Create a C model handle. The caller destroys it."""
        handle = ctypes.c_void_p()
        native.check(native.lib.steel_model_create(ctypes.byref(handle)))
        try:
            native.check(native.lib.steel_model_set_gravity(handle, (ctypes.c_float * 3)(*self.gravity)))
            for links in self.articulations:
                native.check(native.lib.steel_model_begin_articulation(handle))
                for link in links:
                    index = ctypes.c_int32()
                    native.check(native.lib.steel_model_add_link(handle, ctypes.byref(link._desc()), ctypes.byref(index)))
        except BaseException:
            native.lib.steel_model_destroy(handle)
            raise
        return handle


def pendulum_chain(links: int = 3, length: float = 0.5, mass: float = 1.0, *, stiffness: float = 0.0,
                   damping: float = 0.0, axis: Vec3 = (0.0, 1.0, 0.0)) -> Model:
    """An N-link revolute chain hanging from the world origin.

    Links are thin rods along +x of their own frame, so the chain starts
    horizontal (q = 0) and swings down under gravity (-z) about `axis`.
    Joint coordinates: one angle per link; DOFs: one per link.
    """
    if links < 1:
        raise ValueError("links must be at least 1")
    half = 0.5 * length
    rod = mass * length * length / 12.0
    inertia = (1e-4, rod, rod)
    chain = [
        Link(joint="revolute", parent=i - 1,
             parent_anchor=Pose((half, 0.0, 0.0)) if i > 0 else Pose(),
             child_anchor=Pose((-half, 0.0, 0.0)), axis=axis, mass=mass, inertia=inertia,
             stiffness=stiffness, damping=damping)
        for i in range(links)
    ]
    return Model().add_articulation(chain)
