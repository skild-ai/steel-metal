"""Model authoring: articulations of links (a body plus the joint to its parent)."""

from __future__ import annotations

import ctypes
import math
from numbers import Integral, Real
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from . import _native as native
from .errors import InvalidArgumentError, NotAvailableError

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # x, y, z, w


def _set_contact_dimension(handle, link: int, slot: int, dimension: int) -> None:
    if not isinstance(dimension, Integral) or dimension not in (3, 4, 6):
        raise ValueError("contact_dimension must be 3, 4 or 6")
    native.check(native.require_symbol("steel_model_set_shape_contact_dimension")(handle, link, slot, dimension))


def _set_angular_friction(handle, link: int, slot: int, spin: float, roll: float) -> None:
    if not hasattr(native.lib, "steel_model_set_shape_angular_friction"):
        raise NotAvailableError("Rebuild SteelC to use spin and rolling friction materials")
    native.check(native.lib.steel_model_set_shape_angular_friction(handle, link, slot, spin, roll))


def _set_shape_gap(handle, link: int, slot: int, gap: float) -> None:
    if not hasattr(native.lib, "steel_model_set_shape_gap"):
        raise NotAvailableError("Rebuild SteelC to use per-shape contact gaps")
    native.check(native.lib.steel_model_set_shape_gap(handle, link, slot, gap))


def _torsion_radius(radius: float) -> ctypes.c_float:
    value = ctypes.c_float(radius)
    if radius != 0 and not (math.isfinite(value.value) and value.value >= 2.0**-126):
        raise InvalidArgumentError("torsional patch radius must be zero or a positive normal float32 [m]")
    return value


def _set_torsion_radius(handle, link: int, slot: int, radius: float) -> None:
    if not hasattr(native.lib, "steel_model_set_shape_torsion_radius"):
        raise NotAvailableError("Rebuild SteelC to use articulated contact torsion")
    native.check(native.lib.steel_model_set_shape_torsion_radius(handle, link, slot, _torsion_radius(radius)))


@dataclass(frozen=True)
class Pose:
    """A rigid transform. Quaternions are (x, y, z, w)."""

    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class Heightfield:
    """Shared static terrain. Heights are metres in Y-major rows, centered at the local origin."""
    heights: Sequence[Sequence[float]]
    half_extents: tuple[float, float]
    pose: Pose = Pose()
    friction: float = 0.8
    restitution: float = 0.0
    gap: Optional[float] = None

    def _add(self, handle) -> None:
        rows = len(self.heights)
        cols = len(self.heights[0]) if rows else 0
        if rows < 2 or cols < 2 or any(len(row) != cols for row in self.heights):
            raise ValueError("heightfield needs a rectangular grid with at least two rows and columns")
        if not hasattr(native.lib, "steel_model_add_heightfield"):
            raise NotAvailableError("Rebuild SteelC to use sampled heightfields")
        data = (ctypes.c_float * (rows * cols))(*(x for row in self.heights for x in row))
        frame = native.Transform()
        frame.position[:], frame.rotation[:] = self.pose.position, self.pose.rotation
        native.check(native.lib.steel_model_add_heightfield(
            handle, rows, cols, *self.half_extents, data, len(data), ctypes.byref(frame),
            self.friction, self.restitution, -1.0 if self.gap is None else self.gap))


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
class Torus:
    """A torus about the shape's local z axis (collision pipeline only)."""

    major_radius: float
    minor_radius: float


@dataclass(frozen=True)
class ConvexHull:
    """The convex hull of at least four points in the shape frame (collision pipeline only).

    The points need not be centred or be the hull's vertices only: interior
    points are dropped when the hull is cooked."""

    vertices: tuple[Vec3, ...]

    def __init__(self, vertices: Sequence[Sequence[float]]):
        object.__setattr__(self, "vertices", tuple(tuple(float(c) for c in v) for v in vertices))


Shape = Union[Plane, Sphere, Box, Capsule, Cylinder, Cone, Ellipsoid, Torus, ConvexHull]


@dataclass(frozen=True)
class Collider:
    """A collision shape on a link, placed by ``pose`` in the link's body frame.

    ``friction`` and ``restitution`` default to the link's. ``group``: 0
    collides with every shape; shapes with nonzero groups collide only when
    the groups are equal. Anything beyond one centred sphere, box or capsule
    per link (several colliders, a pose, a torus, a hull, a group, filters)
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

    joint: str = "revolute"  # revolute, prismatic, ball, fixed, free (root), d6, distance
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

    def _set_free_armature(self, handle, index: int) -> None:
        if isinstance(self.armature, Real):
            return
        values = tuple(self.armature)
        if self.joint != "free" or len(values) != 6:
            raise ValueError("an armature vector requires a free joint and six diagonals")
        diagonal = (ctypes.c_float * 6)(*values)
        native.check(native.lib.steel_model_set_free_armature(handle, index, diagonal))

    def _set_shape_materials(self, handle, link_index: int) -> None:
        for slot, collider in enumerate(self.all_colliders()):
            radius = self.min_torsional_patch_radius if collider.min_torsional_patch_radius is None else collider.min_torsional_patch_radius
            spin = self.torsional_friction if collider.torsional_friction is None else collider.torsional_friction
            margin = self.margin if collider.margin is None else collider.margin
            if margin:
                native.check(native.require_symbol("steel_model_set_shape_surface_margin")(handle, link_index, slot, margin))
            gap = self.gap if collider.gap is None else collider.gap
            if gap is not None:
                _set_shape_gap(handle, link_index, slot, gap)
            roll = self.rolling_friction if collider.rolling_friction is None else collider.rolling_friction
            dimension = self.contact_dimension if collider.contact_dimension is None else collider.contact_dimension
            if dimension is not None:
                _set_contact_dimension(handle, link_index, slot, dimension)
            if spin != 0 or roll != 0:
                _set_angular_friction(handle, link_index, slot, spin, roll)
            if radius != 0:
                _set_torsion_radius(handle, link_index, slot, radius)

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
        axes = (*self.linear_axes, *self.angular_axes)
        if bool(axes) != (self.joint == "d6") or max(len(self.linear_axes), len(self.angular_axes)) > 3:
            raise ValueError("D6 requires one to six axes, at most three linear and three angular")
        d.d6_linear, d.d6_angular = len(self.linear_axes), len(self.angular_axes)
        for i, axis in enumerate(axes):
            axis._write(d.d6_axes[i])
        d.adhesion = self.adhesion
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
        elif self.shape is not None and not isinstance(self.shape, (Plane, Cylinder, Cone, Ellipsoid, Torus, ConvexHull)):
            raise TypeError(f"shape must be a Plane, Sphere, Box, Capsule, Cylinder, Cone, Ellipsoid, Torus, ConvexHull or None, "
                            f"not {type(self.shape).__name__}")
        if isinstance(self.shape, (Plane, Cylinder, Cone, Ellipsoid, Torus, ConvexHull)):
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


@dataclass
class Model:
    """One world's worth of articulations. A Sim replicates it `worlds` times."""

    articulations: list[list[Link]] = field(default_factory=list)
    gravity: Vec3 = (0.0, 0.0, -9.81)
    ground: Optional[Ground] = None  # None: no ground plane
    # Shape pairs that never collide (collision pipeline).
    filters: list[tuple[ShapeRef, ShapeRef]] = field(default_factory=list)

    constraints: list[Union[Mimic, Closure]] = field(default_factory=list)

    heightfields: list[Heightfield] = field(default_factory=list)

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
        per_joint = {"free": 6, "distance": 6, "ball": 3, "revolute": 1, "prismatic": 1, "fixed": 0}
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
        d.adhesion = link.adhesion if collider.adhesion is None else collider.adhesion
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
        elif isinstance(shape, Torus):
            d.type, d.size[:] = native.SHAPE["torus"], [shape.major_radius, shape.minor_radius, 0.0]
        elif isinstance(shape, ConvexHull):
            flat = (ctypes.c_float * (3 * len(shape.vertices)))(*[c for v in shape.vertices for c in v])
            keep.append(flat)
            d.type, d.vertices, d.vertex_count = native.SHAPE["convex_hull"], flat, len(shape.vertices)
        else:
            raise TypeError(f"collider shape must be a Plane, Sphere, Box, Capsule, Cylinder, Cone, Ellipsoid, Torus or ConvexHull, "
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
                native.check(native.lib.steel_model_set_ground(handle, 1, self.ground.friction,
                                                               self.ground.restitution))
            if self.ground is not None and self.ground.adhesion != 0:
                native.check(native.lib.steel_model_set_ground_adhesion(handle, self.ground.adhesion))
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
                link._set_shape_materials(handle, index)
            if self.ground is not None and (self.ground.torsional_friction != 0 or self.ground.rolling_friction != 0):
                _set_angular_friction(handle, -1, 0, self.ground.torsional_friction, self.ground.rolling_friction)
            if self.ground is not None and self.ground.contact_dimension is not None:
                _set_contact_dimension(handle, -1, 0, self.ground.contact_dimension)
            if self.ground is not None and self.ground.margin:
                native.check(native.require_symbol("steel_model_set_shape_surface_margin")(handle, -1, 0, self.ground.margin))
            if self.ground is not None and self.ground.gap is not None:
                _set_shape_gap(handle, -1, 0, self.ground.gap)
            if self.ground is not None and self.ground.min_torsional_patch_radius != 0:
                _set_torsion_radius(handle, -1, 0, self.ground.min_torsional_patch_radius)
            for terrain in self.heightfields:
                terrain._add(handle)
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


def pushing_arm(*, stiffness: float = 300.0, damping: float = 30.0, box_position: Vec3 = (0.55, 0.25),
                ground: Ground = Ground(friction=0.6)) -> Model:
    """A two-joint arm sweeping in the horizontal plane above a ground, and a
    box on the ground within its reach: the worked example of name-based
    control (Documentation/PythonAPI.md, "An arm pushing a box").

    Joints (named): ``shoulder`` and ``elbow``, revolute about z and PD-driven,
    then ``box``, the box's free joint. Links (named): ``upper_arm`` (0.4 m),
    ``forearm`` (0.35 m, with a paddle at its tip) and ``box`` (0.16 m cube).
    The arm's capsules are posed colliders, so the sim runs on the collision
    pipeline. At q = 0 the arm points along +x."""
    lie_along_x = Pose(rotation=(0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)))
    upper = Link(joint="revolute", name="upper_arm", joint_name="shoulder", parent_anchor=Pose((0.0, 0.0, 0.08)),
                 axis=(0.0, 0.0, 1.0), mass=1.0, inertia=(1e-3, 0.0135, 0.0135), com=(0.2, 0.0, 0.0),
                 stiffness=stiffness, damping=damping, friction=0.5,
                 colliders=[Collider(Capsule(0.03, 0.17), Pose((0.2, 0.0, 0.0), lie_along_x.rotation))])
    fore = Link(joint="revolute", name="forearm", joint_name="elbow", parent=0, parent_anchor=Pose((0.4, 0.0, 0.0)),
                axis=(0.0, 0.0, 1.0), mass=0.8, inertia=(1e-3, 0.009, 0.009), com=(0.18, 0.0, 0.0),
                stiffness=stiffness, damping=damping, friction=0.5,
                colliders=[Collider(Capsule(0.03, 0.12), Pose((0.15, 0.0, 0.0), lie_along_x.rotation)),
                           Collider(Box((0.02, 0.08, 0.05)), Pose((0.33, 0.0, 0.0)))])
    half = 0.08
    box = Link(joint="free", name="box", joint_name="box",
               parent_anchor=Pose((box_position[0], box_position[1], half)), mass=0.5,
               inertia=(0.5 * (2 * half) ** 2 / 6,) * 3, shape=Box((half, half, half)), friction=0.6)
    return Model(ground=ground).add_articulation([upper, fore]).add_articulation([box])
