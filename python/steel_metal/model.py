# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Model authoring: articulations of links (a body plus the joint to its parent)."""

from __future__ import annotations

import ctypes
import math
from numbers import Integral, Real
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from . import _native as native
from .errors import InvalidArgumentError

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # x, y, z, w


def _torsion_radius(radius: float) -> float:
    value = ctypes.c_float(radius)
    if radius != 0 and not (math.isfinite(value.value) and value.value >= 2.0**-126):
        raise InvalidArgumentError("torsional patch radius must be zero or a positive normal float32 [m]")
    return value.value


def _write_material(desc, *, gap: Optional[float], margin: float, adhesion: float,
                    torsion_radius: float, torsional_friction: float, rolling_friction: float,
                    contact_dimension: Optional[int]) -> None:
    desc.adhesion = adhesion
    if gap is not None:
        if math.isnan(gap):
            raise InvalidArgumentError("shape gap must not be NaN")
        desc.gap = gap
    desc.surface_margin = margin
    desc.torsion_radius = _torsion_radius(torsion_radius)
    desc.torsional_friction = torsional_friction
    desc.rolling_friction = rolling_friction
    if contact_dimension is not None:
        if isinstance(contact_dimension, bool) or not isinstance(contact_dimension, Integral) or contact_dimension not in (3, 4, 6):
            raise ValueError("contact_dimension must be 3, 4 or 6")
        desc.contact_dimension = int(contact_dimension)


@dataclass(frozen=True)
class Pose:
    """A rigid transform. Quaternions are (x, y, z, w)."""

    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Plane:
    """A local XY sheet, unbounded when both half extents are zero."""

    half_width: float = 0.
    half_length: float = 0.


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


@dataclass(frozen=True)
class Cylinder:
    """Round end caps of the given radius, with local Z half-height and optional circular barrel."""
    radius: float
    half_length: float
    barrel_radius: float = 0.0


@dataclass(frozen=True)
class Cone:
    """A circular base at -half_length and tip at +half_length on local Z."""
    radius: float
    half_length: float


@dataclass(frozen=True)
class Ellipsoid:
    """Semi-axes along the shape's local X, Y and Z."""
    radii: tuple[float, float, float]


@dataclass(frozen=True)
class ConvexHull:
    """The convex hull of at least four points in the shape frame (collision pipeline only).

    The points need not be centred or be the hull's vertices only: interior
    points are dropped when the hull is cooked."""

    vertices: tuple[Vec3, ...]

    def __init__(self, vertices: Sequence[Sequence[float]]):
        object.__setattr__(self, "vertices", tuple(tuple(float(c) for c in v) for v in vertices))


Shape = Union[Plane, Sphere, Box, Capsule, Cylinder, Cone, Ellipsoid, ConvexHull]


@dataclass(frozen=True)
class Collider:
    """A collision shape on a link, placed by ``pose`` in the link's body frame.

    ``friction`` and ``restitution`` default to the link's. ``group``: 0
    collides with every shape; shapes with nonzero groups collide only when
    the groups are equal. Anything beyond one centred sphere, box or capsule
    per link (several colliders, a pose, a hull, a group, filters)
    runs on the collision pipeline (SteelCollision's Metal producer inside
    the resident loop), which ``Sim(contacts="auto")`` selects by itself."""

    shape: Shape
    pose: Pose = Pose()
    friction: Optional[float] = None
    restitution: Optional[float] = None
    group: int = 0
    adhesion: Optional[float] = None
    min_torsional_patch_radius: Optional[float] = None
    gap: Optional[float] = None
    torsional_friction: Optional[float] = None
    rolling_friction: Optional[float] = None
    contact_dimension: Optional[int] = None

    margin: Optional[float] = None


# A shape of a model: (link name or model-wide link index, index into that
# link's shapes, where ``Link.shape`` comes first, then ``Link.colliders``).
ShapeRef = tuple[Union[str, int], int]

@dataclass(frozen=True)
class Ground:
    """The analytic ground plane z = 0 of every world."""

    friction: float = 0.8
    restitution: float = 0.0
    adhesion: float = 0.0
    min_torsional_patch_radius: float = 0.0
    gap: Optional[float] = None
    torsional_friction: float = 0.0
    rolling_friction: float = 0.0
    contact_dimension: Optional[int] = None
    margin: float = 0.0


@dataclass(frozen=True)
class JointAxis:
    """One D6 axis, expressed in its joint frame, with its own drive and bounds."""

    axis: Vec3
    limits: tuple[float, float] = (-math.inf, math.inf)
    velocity_limit: float = math.inf
    effort_limit: float = math.inf
    armature: float = 0.0
    stiffness: float = 0.0
    damping: float = 0.0
    passive_stiffness: float = 0.0
    passive_damping: float = 0.0
    spring_reference: float = 0.0
    friction: float = 0.0
    friction_load_coefficient: float = 0.0

    clamp_explicit_drive_effort: bool = False

    def _write(self, out):
        out.clamp_explicit_drive_effort = self.clamp_explicit_drive_effort
        out.axis[:] = self.axis
        out.lower, out.upper = self.limits
        out.target_ke, out.target_kd = self.stiffness, self.damping
        for name in ("armature", "velocity_limit", "effort_limit", "passive_stiffness", "passive_damping",
                     "spring_reference", "friction", "friction_load_coefficient"):
            setattr(out, name, getattr(self, name))


@dataclass(frozen=True)
class Link:
    """One body and the joint attaching it to `parent` (-1 = world).

    Anchors place the joint frame in the parent body frame and in this body's
    frame. Drives are implicit PD on the joint coordinate; their position and
    velocity targets, and a joint torque, are per-step inputs of the Sim.
    `shape` collides with the ground and with the shapes of other links
    (never with the parent link), with the given friction and restitution.
    """

    joint: str = "revolute"  # revolute, prismatic, ball, fixed, free (root), d6
    parent: int = -1
    parent_anchor: Pose = Pose()
    child_anchor: Pose = Pose()
    axis: Vec3 = (0.0, 0.0, 1.0)
    mass: float = 1.0
    inertia: Vec3 = (1.0, 1.0, 1.0)  # principal, about the COM
    com: Vec3 = (0.0, 0.0, 0.0)
    gravity_scale: float = 1.0
    # A FREE root may specify six diagonals in its parent-anchor axes, translation then rotation.
    armature: Union[float, Sequence[float]] = 0.0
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
    name: str = ""  # body name, unique within the model when set
    joint_name: str = ""  # name of the joint to the parent; controllers address joints by it
    colliders: Sequence[Collider] = ()
    linear_axes: Sequence[JointAxis] = ()
    angular_axes: Sequence[JointAxis] = ()
    adhesion: float = 0.0

    angular_damping: Optional[float] = None
    linear_damping: float = 0.0
    max_linear_speed: float = 0.0
    max_angular_speed: float = 0.0
    max_depenetration_speed: float = 0.0
    spring_reference: float = 0.0
    joint_friction: float = 0.0
    joint_friction_load_coefficient: float = 0.0
    clamp_explicit_drive_effort: bool = False

    kinematic: bool = False
    min_torsional_patch_radius: float = 0.0
    gap: Optional[float] = None
    torsional_friction: float = 0.0
    rolling_friction: float = 0.0
    contact_dimension: Optional[int] = None

    margin: float = 0.0
    # Cable joint parameters (used when joint == "cable").
    cable_inextensible: bool = False
    cable_rest_rotation: Quat = (0.0, 0.0, 0.0, 1.0)
    cable_stiffness: Optional[Sequence[float]] = None
    cable_damping: Optional[Sequence[float]] = None
    dahl_eps_max: float = 0.0
    dahl_tau: float = 0.0

    def _set_free_armature(self, handle, index: int) -> None:
        if isinstance(self.armature, Real):
            return
        values = tuple(self.armature)
        if self.joint != "free" or len(values) != 6:
            raise ValueError("an armature vector requires a free joint and six diagonals")
        diagonal = (ctypes.c_float * 6)(*values)
        native.check(native.lib.steel_model_set_free_armature(handle, index, diagonal))

    def all_colliders(self) -> list[Collider]:
        """This link's collision shapes: ``shape`` (centred) first, then ``colliders``."""
        own = [] if self.shape is None else [Collider(self.shape)]
        return own + list(self.colliders)

    def _desc(self) -> native.LinkDesc:
        if self.joint not in native.JOINT:
            raise ValueError(f"unknown joint {self.joint!r}; expected one of {sorted(native.JOINT)}")
        d = native.LinkDesc()
        native.lib.steel_link_desc_init(ctypes.byref(d))
        d.joint_type = native.JOINT[self.joint]
        if self.joint == "cable":
            d.d6_linear = 0 if self.cable_inextensible else 3
            d.d6_angular = 3
            ndof = int(d.d6_linear + d.d6_angular)
            stiff = tuple(self.cable_stiffness) if self.cable_stiffness is not None else (self.passive_stiffness,) * ndof
            damp = tuple(self.cable_damping) if self.cable_damping is not None else (self.passive_damping,) * ndof
            if len(stiff) != ndof or len(damp) != ndof:
                raise ValueError(f"cable_stiffness and cable_damping must each have {ndof} entries")
            for i in range(ndof):
                d.d6_axes[i].passive_stiffness = stiff[i]
                d.d6_axes[i].passive_damping = damp[i]
                d.d6_axes[i].armature = float(self.armature) if isinstance(self.armature, Real) else 0.0
            d.cable_rest_rotation[:] = list(self.cable_rest_rotation)
            d.dahl_eps_max = self.dahl_eps_max
            d.dahl_tau = self.dahl_tau
        else:
            axes = (*self.linear_axes, *self.angular_axes)
            if bool(axes) != (self.joint == "d6") or max(len(self.linear_axes), len(self.angular_axes)) > 3:
                raise ValueError("D6 requires one to six axes, at most three linear and three angular")
            d.d6_linear, d.d6_angular = len(self.linear_axes), len(self.angular_axes)
            for i, axis in enumerate(axes):
                axis._write(d.d6_axes[i])
        _write_material(
            d, gap=self.gap, margin=self.margin, adhesion=self.adhesion,
            torsion_radius=self.min_torsional_patch_radius,
            torsional_friction=self.torsional_friction, rolling_friction=self.rolling_friction,
            contact_dimension=self.contact_dimension)
        d.kinematic = self.kinematic
        d.angular_damping = -1 if self.angular_damping is None else self.angular_damping
        for name in ("linear_damping", "max_linear_speed", "max_angular_speed", "max_depenetration_speed",
                     "spring_reference", "joint_friction", "joint_friction_load_coefficient", "clamp_explicit_drive_effort"):
            setattr(d, name, getattr(self, name))
        d.parent = self.parent
        for target, pose in ((d.parent_anchor, self.parent_anchor), (d.child_anchor, self.child_anchor)):
            target.position[:] = list(pose.position)
            target.rotation[:] = list(pose.rotation)
        d.axis[:] = list(self.axis)
        d.mass = self.mass
        d.inertia[:] = list(self.inertia)
        d.com[:] = list(self.com)
        d.gravity_scale = self.gravity_scale
        d.armature = float(self.armature) if isinstance(self.armature, Real) else 0.0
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
        elif self.shape is not None and not isinstance(self.shape, (Plane, Cylinder, Cone, Ellipsoid, ConvexHull)):
            raise TypeError(f"shape must be a Plane, Sphere, Box, Capsule, Cylinder, Cone, Ellipsoid, ConvexHull or None, "
                            f"not {type(self.shape).__name__}")
        if isinstance(self.shape, (Plane, Cylinder, Cone, Ellipsoid, ConvexHull)):
            d.shape_type = native.SHAPE["none"]  # added as a collider by Model._build
        d.friction = self.friction
        d.restitution = self.restitution
        d.name = self.name.encode() if self.name else None
        d.joint_name = self.joint_name.encode() if self.joint_name else None
        return d


@dataclass(frozen=True)
class Mimic:
    """Bilateral relation q[follower] = offset + scale * q[leader]."""
    follower: int
    leader: int
    offset: float = 0.0
    scale: float = 1.0
    enabled: bool = True

    def _add(self, handle):
        native.check(native.lib.steel_model_add_mimic(handle, self.follower, self.leader, self.offset,
                                                     self.scale, self.enabled))


@dataclass(frozen=True)
class Closure:
    """A loop between model-wide body indices. Use -1 for world. A hinge uses each frame's Z axis."""
    joint: str
    parent: int
    child: int
    parent_frame: Pose = Pose()
    child_frame: Pose = Pose()
    enabled: bool = True

    def _add(self, handle):
        if self.joint not in ("revolute", "ball", "fixed"):
            raise ValueError("closure joint must be revolute, ball, or fixed")
        frames = []
        for pose in (self.parent_frame, self.child_frame):
            frame = native.Transform()
            frame.position[:], frame.rotation[:] = pose.position, pose.rotation
            frames.append(frame)
        native.check(native.lib.steel_model_add_closure(
            handle, native.JOINT[self.joint], self.parent, self.child, ctypes.byref(frames[0]), ctypes.byref(frames[1]), self.enabled))


def _compute_inertia(shape: Shape, mass: float) -> Vec3:
    if isinstance(shape, Box):
        hx, hy, hz = shape.half_extents
        return (mass * (hy * hy + hz * hz) / 3.0,
                mass * (hx * hx + hz * hz) / 3.0,
                mass * (hx * hx + hy * hy) / 3.0)
    if isinstance(shape, Sphere):
        i = 0.4 * mass * shape.radius * shape.radius
        return (i, i, i)
    if isinstance(shape, Cylinder):
        r, h = shape.radius, 2.0 * shape.half_length
        ixy = mass * (3.0 * r * r + h * h) / 12.0
        iz = 0.5 * mass * r * r
        return (ixy, ixy, iz)
    if isinstance(shape, Ellipsoid):
        a, b, c = shape.radii
        return (0.2 * mass * (b * b + c * c),
                0.2 * mass * (a * a + c * c),
                0.2 * mass * (a * a + b * b))
    if isinstance(shape, Capsule):
        r, h = shape.radius, 2.0 * shape.half_length
        vc = math.pi * r * r * h
        vs = (4.0 / 3.0) * math.pi * r * r * r
        mc = mass * vc / (vc + vs)
        ms = mass - mc
        iz = 0.5 * mc * r * r + 0.4 * ms * r * r
        ixy = mc * (3.0 * r * r + h * h) / 12.0 + ms * (0.4 * r * r + 0.25 * h * h + 0.375 * h * r)
        return (ixy, ixy, iz)
    raise ValueError(
        f"cannot auto-compute inertia for {type(shape).__name__}; pass explicit inertia=(ix, iy, iz)"
    )


class _ModelBuilderMixin:
    def add_body(
        self,
        shape: Shape,
        *,
        mass: float = 1.0,
        inertia: Union[str, Vec3] = "auto",
        position: Vec3 = (0.0, 0.0, 0.0),
        pose: Optional[Pose] = None,
        friction: float = 0.8,
        restitution: float = 0.0,
        fixed: bool = False,
        name: str = "",
    ):
        """Add a single free (or fixed) rigid body to the model.

        Pass ``inertia="auto"`` to compute analytical principal moments for primitive shapes
        (Box, Sphere, Capsule, Cylinder, Ellipsoid), or pass an explicit ``(ix, iy, iz)`` tuple.
        """
        if inertia == "auto":
            resolved_inertia = _compute_inertia(shape, mass)
        elif isinstance(inertia, str):
            raise ValueError(f"inertia must be 'auto' or a 3-tuple, not {inertia!r}")
        else:
            resolved_inertia = inertia
        anchor = pose if pose is not None else Pose(position=position)
        link = Link(
            joint="fixed" if fixed else "free",
            parent=-1,
            parent_anchor=anchor,
            mass=mass,
            inertia=resolved_inertia,
            shape=shape,
            friction=friction,
            restitution=restitution,
            name=name,
        )
        return self.add_articulation([link])


@dataclass(eq=False)
class Model(_ModelBuilderMixin):
    """One world's worth of articulations. A Sim replicates it `worlds` times."""

    articulations: list[list[Link]] = field(default_factory=list)
    gravity: Vec3 = (0.0, 0.0, -9.81)
    ground: Optional[Ground] = None  # None: no ground plane
    # Shape pairs that never collide (collision pipeline).
    filters: list[tuple[ShapeRef, ShapeRef]] = field(default_factory=list)

    constraints: list[Union[Mimic, Closure]] = field(default_factory=list)

    def add_constraint(self, constraint: Union[Mimic, Closure]) -> "Model":
        self.constraints.append(constraint)
        return self

    def add_articulation(self, links: Sequence[Link]) -> "Model":
        self.articulations.append(list(links))
        return self

    @property
    def links(self) -> list[Link]:
        """Every link, model-wide index order (articulation by articulation)."""
        return [link for links in self.articulations for link in links]

    @property
    def link_count(self) -> int:
        """Links per world."""
        return len(self.links)

    @property
    def dof_count(self) -> int:
        """DOFs per world (free 6, ball 3, revolute and prismatic 1, fixed 0)."""
        per_joint = {"free": 6, "ball": 3, "revolute": 1, "prismatic": 1, "fixed": 0}
        return sum(len(link.linear_axes) + len(link.angular_axes) if link.joint == "d6"
                   else per_joint[link.joint] for link in self.links)

    def link_index(self, name: Union[str, int]) -> int:
        """Model-wide index of the link named ``name`` (an int is returned as is)."""
        if isinstance(name, int):
            return name
        for index, link in enumerate(self.links):
            if link.name == name:
                return index
        raise KeyError(f"no link named {name!r}")

    def filter(self, a: ShapeRef, b: ShapeRef) -> "Model":
        """Shapes ``a`` and ``b`` (``(link, shape index on that link)``) never collide."""
        self.filters.append((a, b))
        return self

    def _shape_desc(self, link: Link, collider: Collider) -> tuple[native.ShapeDesc, list]:
        d = native.ShapeDesc()
        native.lib.steel_shape_desc_init(ctypes.byref(d))
        _write_material(
            d,
            gap=link.gap if collider.gap is None else collider.gap,
            margin=link.margin if collider.margin is None else collider.margin,
            adhesion=link.adhesion if collider.adhesion is None else collider.adhesion,
            torsion_radius=link.min_torsional_patch_radius if collider.min_torsional_patch_radius is None else collider.min_torsional_patch_radius,
            torsional_friction=link.torsional_friction if collider.torsional_friction is None else collider.torsional_friction,
            rolling_friction=link.rolling_friction if collider.rolling_friction is None else collider.rolling_friction,
            contact_dimension=link.contact_dimension if collider.contact_dimension is None else collider.contact_dimension,
        )
        shape, keep = collider.shape, []
        if isinstance(shape, Plane):
            d.type, d.size[:] = native.SHAPE["plane"], [shape.half_width, shape.half_length, 0.]
        elif isinstance(shape, Sphere):
            d.type, d.size[:] = native.SHAPE["sphere"], [shape.radius, 0.0, 0.0]
        elif isinstance(shape, Box):
            d.type, d.size[:] = native.SHAPE["box"], list(shape.half_extents)
        elif isinstance(shape, Capsule):
            d.type, d.size[:] = native.SHAPE["capsule"], [shape.radius, shape.half_length, 0.0]
        elif isinstance(shape, Cylinder):
            d.type, d.size[:] = native.SHAPE["cylinder"], [shape.radius, shape.half_length, shape.barrel_radius]
        elif isinstance(shape, Cone):
            d.type, d.size[:] = native.SHAPE["cone"], [shape.radius, shape.half_length, 0.0]
        elif isinstance(shape, Ellipsoid):
            d.type, d.size[:] = native.SHAPE["ellipsoid"], list(shape.radii)
        elif isinstance(shape, ConvexHull):
            flat = (ctypes.c_float * (3 * len(shape.vertices)))(*[c for v in shape.vertices for c in v])
            keep.append(flat)
            d.type, d.vertices, d.vertex_count = native.SHAPE["convex_hull"], flat, len(shape.vertices)
        else:
            raise TypeError(f"collider shape must be a Plane, Sphere, Box, Capsule, Cylinder, Cone, Ellipsoid or ConvexHull, "
                            f"not {type(shape).__name__}")
        d.pose.position[:] = list(collider.pose.position)
        d.pose.rotation[:] = list(collider.pose.rotation)
        d.friction = link.friction if collider.friction is None else collider.friction
        d.restitution = link.restitution if collider.restitution is None else collider.restitution
        if not 0 <= int(collider.group) < 2**32:
            raise ValueError(f"collider group must be in [0, 2**32), not {collider.group}")
        d.collision_group = int(collider.group)
        return d, keep

    def _build(self) -> ctypes.c_void_p:
        """Create a C model handle. The caller releases it with ``_release``."""
        handle = ctypes.c_void_p()
        native.check(native.lib.steel_model_create(ctypes.byref(handle)))
        try:
            native.check(native.lib.steel_model_set_gravity(handle, (ctypes.c_float * 3)(*self.gravity)))
            if self.ground is not None:
                gd = native.GroundDesc()
                native.lib.steel_ground_desc_init(ctypes.byref(gd))
                gd.enabled = 1
                gd.friction = self.ground.friction
                gd.restitution = self.ground.restitution
                _write_material(
                    gd, gap=self.ground.gap, margin=self.ground.margin, adhesion=self.ground.adhesion,
                    torsion_radius=self.ground.min_torsional_patch_radius,
                    torsional_friction=self.ground.torsional_friction,
                    rolling_friction=self.ground.rolling_friction,
                    contact_dimension=self.ground.contact_dimension)
                native.check(native.lib.steel_model_set_ground(handle, ctypes.byref(gd)))
            for links in self.articulations:
                native.check(native.lib.steel_model_begin_articulation(handle))
                for link in links:
                    index = ctypes.c_int32()
                    native.check(native.lib.steel_model_add_link(handle, ctypes.byref(link._desc()), ctypes.byref(index)))
            # Shapes: a link's own centred primitive was added with it; the
            # rest go through steel_model_add_shape, in link order.
            shape_of: dict[tuple[int, int], int] = {}
            next_shape = 0
            for index, link in enumerate(self.links):
                if isinstance(link.shape, (Sphere, Box, Capsule)):
                    shape_of[(index, 0)] = next_shape
                    next_shape += 1
            for index, link in enumerate(self.links):
                own = isinstance(link.shape, (Sphere, Box, Capsule))
                for k, collider in enumerate(link.all_colliders()):
                    if own and k == 0:
                        continue
                    desc, keep = self._shape_desc(link, collider)
                    out = ctypes.c_int32()
                    native.check(native.lib.steel_model_add_shape(handle, index, ctypes.byref(desc), ctypes.byref(out)))
                    shape_of[(index, k)] = out.value
                    del keep
                link._set_free_armature(handle, index)
            for constraint in self.constraints:
                constraint._add(handle)
            for a, b in self.filters:
                pair = []
                for ref in (a, b):
                    link, k = self.link_index(ref[0]), int(ref[1])
                    if (link, k) not in shape_of:
                        raise ValueError(f"filter names shape {k} of link {ref[0]!r}, which has "
                                         f"{len(self.links[link].all_colliders()) if 0 <= link < len(self.links) else 0} shapes")
                    pair.append(shape_of[(link, k)])
                native.check(native.lib.steel_model_filter_shape_pair(handle, pair[0], pair[1]))
        except BaseException:
            native.lib.steel_model_destroy(handle)
            raise
        return handle

    def _release(self, handle: ctypes.c_void_p) -> None:
        native.lib.steel_model_destroy(handle)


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


def cable_chain(
    points: Sequence[Vec3],
    *,
    radius: float = 0.01,
    density: float = 1000.0,
    youngs_modulus: Optional[float] = None,
    poissons_ratio: float = 0.3,
    stretch_rigidity: Optional[float] = None,
    shear_rigidity: Optional[float] = None,
    bend_rigidity: Optional[float] = None,
    twist_rigidity: Optional[float] = None,
    stretch_damping: float = 0.0,
    shear_damping: Optional[float] = None,
    bend_damping: float = 0.0,
    twist_damping: Optional[float] = None,
    dahl_eps_max: float = 0.0,
    dahl_tau: float = 0.0,
    inextensible: bool = False,
    pin_start: bool = False,
    friction: float = 0.5,
    restitution: float = 0.0,
    ground: Optional[Ground] = None,
    name: str = "cable",
) -> Model:
    """Build a discretized elastic cable / rod articulation (Newton `add_rod` math).

    Units & Newton conversion:
    - Stiffnesses (``stretch_rigidity`` [N], ``shear_rigidity`` [N],
      ``bend_rigidity`` [N·m²], ``twist_rigidity`` [N·m²]) are section rigidities
      divided by dual segment length ``l_dual = 0.5 * (L_{i-1} + L_i)`` to yield
      per-joint stiffnesses [N/m] and [N·m/rad].
    - Dampings (``stretch_damping`` [N·s], ``shear_damping`` [N·s],
      ``bend_damping`` [N·m²·s], ``twist_damping`` [N·m²·s]) are likewise section
      viscous rigidities divided by ``l_dual``. Newton's ``add_rod`` takes
      per-joint damping directly without dividing by ``l_dual``; to port a Newton
      ``add_rod`` scene with segment length ``l_dual``, pass
      ``damping = newton_per_joint_damping * l_dual``.
    - Initial bends in ``points`` are encoded in each joint's ``parent_anchor``
      rotation via parallel-transported segment frames, so both the initial
      endpoints and the unloaded rest shape preserve authored bends.
    """
    pts = [tuple(float(c) for c in p) for p in points]
    if len(pts) < 2:
        raise ValueError("cable_chain requires at least 2 points")
    if youngs_modulus is not None:
        G = youngs_modulus / (2.0 * (1.0 + poissons_ratio))
        area = math.pi * radius * radius
        I_sec = 0.25 * math.pi * (radius ** 4)
        J_sec = 2.0 * I_sec
        EA = youngs_modulus * area
        kGA = 0.9 * G * area
        EI = youngs_modulus * I_sec
        GJ = G * J_sec
    else:
        EA = 1e4 if stretch_rigidity is None else float(stretch_rigidity)
        kGA = EA if shear_rigidity is None else float(shear_rigidity)
        EI = 1e-2 if bend_rigidity is None else float(bend_rigidity)
        GJ = EI if twist_rigidity is None else float(twist_rigidity)
    c_shear = stretch_damping if (shear_damping is None and shear_rigidity is None) else (0.0 if shear_damping is None else float(shear_damping))
    c_twist = bend_damping if (twist_damping is None and twist_rigidity is None) else (0.0 if twist_damping is None else float(twist_damping))

    def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    def _norm(a): return math.sqrt(_dot(a, a))
    def _unit(a):
        n = _norm(a)
        return (a[0] / n, a[1] / n, a[2] / n)
    def _mat_to_quat(u, v, t):
        m00, m01, m02 = u[0], v[0], t[0]
        m10, m11, m12 = u[1], v[1], t[1]
        m20, m21, m22 = u[2], v[2], t[2]
        tr = m00 + m11 + m22
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            q = ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
        elif m00 > m11 and m00 > m22:
            s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
            q = (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
        elif m11 > m22:
            s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
            q = ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
        else:
            s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
            q = ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
        n = math.sqrt(sum(c * c for c in q))
        return tuple(c / n for c in q)

    seg_count = len(pts) - 1
    lengths = [_norm(_sub(pts[i + 1], pts[i])) for i in range(seg_count)]
    tangents = [_unit(_sub(pts[i + 1], pts[i])) for i in range(seg_count)]
    ref = (1.0, 0.0, 0.0) if abs(tangents[0][0]) < 0.9 else (0.0, 1.0, 0.0)
    u = _unit(_cross(ref, tangents[0]))
    v = _cross(tangents[0], u)
    frames = [_mat_to_quat(u, v, tangents[0])]
    for i in range(1, seg_count):
        tp, tc = tangents[i - 1], tangents[i]
        ax = _cross(tp, tc)
        sa = _norm(ax)
        ca = max(-1.0, min(1.0, _dot(tp, tc)))
        if sa > 1e-12:
            k = (ax[0] / sa, ax[1] / sa, ax[2] / sa)
            ang = math.atan2(sa, ca)
            c, s = math.cos(ang), math.sin(ang)
            ku = _cross(k, u)
            kd = _dot(k, u)
            u = tuple(u[j] * c + ku[j] * s + k[j] * kd * (1.0 - c) for j in range(3))
        elif ca < 0.0:
            u = (-u[0], -u[1], -u[2])
        ut = _dot(u, tc)
        u = _unit((u[0] - ut * tc[0], u[1] - ut * tc[1], u[2] - ut * tc[2]))
        v = _cross(tc, u)
        frames.append(_mat_to_quat(u, v, tc))

    def _qconj(q):
        return (-q[0], -q[1], -q[2], q[3])

    def _qmul(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )

    area = math.pi * radius * radius
    links = []
    for i in range(seg_count):
        L = lengths[i]
        h = 0.5 * L
        m = density * area * L
        i_trans = m * (radius * radius * 0.25 + (h * h) / 3.0)
        i_axial = m * (radius * radius * 0.5)
        shape = Capsule(radius, h)
        if i == 0:
            mid = tuple(0.5 * (pts[0][k] + pts[1][k]) for k in range(3))
            links.append(Link(
                joint="fixed" if pin_start else "free",
                parent=-1,
                parent_anchor=Pose(mid, frames[0]),
                mass=m, inertia=(i_trans, i_trans, i_axial),
                shape=shape, friction=friction, restitution=restitution,
                name=f"{name}_seg0", joint_name=f"{name}_root",
            ))
        else:
            l_dual = 0.5 * (lengths[i - 1] + lengths[i])
            inv_l = 1.0 / max(l_dual, 1e-12)
            ke_ang = (EI * inv_l, EI * inv_l, GJ * inv_l)
            kd_ang = (bend_damping * inv_l, bend_damping * inv_l, c_twist * inv_l)
            if inextensible:
                stiff, damp = ke_ang, kd_ang
            else:
                stiff = (kGA * inv_l, kGA * inv_l, EA * inv_l, *ke_ang)
                damp = (c_shear * inv_l, c_shear * inv_l, stretch_damping * inv_l, *kd_ang)
            q_rel = _qmul(_qconj(frames[i - 1]), frames[i])
            qn = math.sqrt(sum(c * c for c in q_rel))
            if qn > 0.0:
                q_rel = tuple(c / qn for c in q_rel)
            links.append(Link(
                joint="cable",
                parent=i - 1,
                parent_anchor=Pose((0.0, 0.0, 0.5 * lengths[i - 1]), q_rel),
                child_anchor=Pose((0.0, 0.0, -0.5 * lengths[i])),
                mass=m, inertia=(i_trans, i_trans, i_axial),
                shape=shape, friction=friction, restitution=restitution,
                cable_inextensible=inextensible,
                cable_stiffness=stiff, cable_damping=damp,
                dahl_eps_max=dahl_eps_max, dahl_tau=dahl_tau,
                name=f"{name}_seg{i}", joint_name=f"{name}_j{i - 1}_{i}",
            ))
    return Model(ground=ground).add_articulation(links)
