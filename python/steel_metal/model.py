"""Model authoring: articulations of links (a body plus the joint to its parent)."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from . import _native as native

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # x, y, z, w


@dataclass(frozen=True)
class Pose:
    """A rigid transform. Quaternions are (x, y, z, w)."""

    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Sphere:
    """A sphere collision shape centered on the link's body frame."""

    radius: float


@dataclass(frozen=True)
class Box:
    """A box collision shape centered on the link's body frame."""

    half_extents: Vec3


@dataclass(frozen=True)
class Capsule:
    """A capsule along the link's local z axis; `half_length` excludes the caps."""

    radius: float
    half_length: float


Shape = Union[Sphere, Box, Capsule]


@dataclass(frozen=True)
class Ground:
    """The analytic ground plane z = 0 of every world."""

    friction: float = 0.8
    restitution: float = 0.0


@dataclass(frozen=True)
class Link:
    """One body and the joint attaching it to `parent` (-1 = world).

    Anchors place the joint frame in the parent body frame and in this body's
    frame. Drives are implicit PD on the joint coordinate; their position and
    velocity targets, and a joint torque, are per-step inputs of the Sim.
    `shape` collides with the ground and with the shapes of other links
    (never with the parent link), with the given friction and restitution.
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
    shape: Optional[Shape] = None
    friction: float = 0.8
    restitution: float = 0.0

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
        if isinstance(self.shape, Sphere):
            d.shape_type, d.shape_size[:] = native.SHAPE["sphere"], [self.shape.radius, 0.0, 0.0]
        elif isinstance(self.shape, Box):
            d.shape_type, d.shape_size[:] = native.SHAPE["box"], list(self.shape.half_extents)
        elif isinstance(self.shape, Capsule):
            d.shape_type = native.SHAPE["capsule"]
            d.shape_size[:] = [self.shape.radius, self.shape.half_length, 0.0]
        elif self.shape is not None:
            raise TypeError(f"shape must be a Sphere, Box, Capsule or None, not {type(self.shape).__name__}")
        d.friction = self.friction
        d.restitution = self.restitution
        return d


@dataclass
class Model:
    """One world's worth of articulations. A Sim replicates it `worlds` times."""

    articulations: list[list[Link]] = field(default_factory=list)
    gravity: Vec3 = (0.0, 0.0, -9.81)
    ground: Optional[Ground] = None  # None: no ground plane

    def add_articulation(self, links: Sequence[Link]) -> "Model":
        self.articulations.append(list(links))
        return self

    def _build(self) -> ctypes.c_void_p:
        """Create a C model handle. The caller destroys it."""
        handle = ctypes.c_void_p()
        native.check(native.lib.steel_model_create(ctypes.byref(handle)))
        try:
            native.check(native.lib.steel_model_set_gravity(handle, (ctypes.c_float * 3)(*self.gravity)))
            if self.ground is not None:
                native.check(native.lib.steel_model_set_ground(handle, 1, self.ground.friction,
                                                               self.ground.restitution))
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


def free_box(half_extents: Vec3 = (0.1, 0.1, 0.1), mass: float = 1.0, height: float = 0.5, *,
             friction: float = 0.8, ground: Ground = Ground()) -> Model:
    """A box on a free joint, `height` above the ground plane (box center).

    Joint coordinates: position xyz then quaternion xyzw (7); DOFs: linear
    then angular velocity (6)."""
    hx, hy, hz = half_extents
    inertia = tuple(mass / 3.0 * (b * b + c * c) for b, c in ((hy, hz), (hx, hz), (hx, hy)))
    box = Link(joint="free", parent_anchor=Pose((0.0, 0.0, height)), mass=mass, inertia=inertia,
               shape=Box(half_extents), friction=friction)
    return Model(ground=ground).add_articulation([box])


def quadruped(*, stiffness: float = 80.0, damping: float = 2.0, height: float = 0.47,
              ground: Ground = Ground(friction=1.0)) -> Model:
    """A four-legged articulation on a ground plane: a box torso on a free
    joint and four legs of a hip and a knee (revolute about y, PD-driven
    toward the drive targets; 0 is straight down), with capsule links.

    Joint coordinates: torso pose (7) then hip, knee per leg in the order
    front-left, front-right, rear-left, rear-right (8); DOFs: 6 + 8."""
    torso = Link(joint="free", parent_anchor=Pose((0.0, 0.0, height)), mass=6.0,
                 inertia=(0.03, 0.13, 0.15), shape=Box((0.25, 0.12, 0.05)))
    links = [torso]
    segment = 0.2
    rod = (segment * segment / 12.0)
    for x, y in ((0.2, 0.12), (0.2, -0.12), (-0.2, 0.12), (-0.2, -0.12)):
        hip = len(links)
        for index, mass in ((0, 0.5), (1, 0.3)):
            links.append(Link(
                joint="revolute", parent=0 if index == 0 else hip,
                parent_anchor=Pose((x, y, -0.05)) if index == 0 else Pose((0.0, 0.0, -0.5 * segment)),
                child_anchor=Pose((0.0, 0.0, 0.5 * segment)), axis=(0.0, 1.0, 0.0), mass=mass,
                inertia=(mass * rod, mass * rod, 1e-4), stiffness=stiffness, damping=damping,
                limits=(-2.5, 2.5), shape=Capsule(0.025, 0.5 * segment - 0.025), friction=1.0))
    return Model(ground=ground).add_articulation(links)
