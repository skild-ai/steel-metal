"""Watch a live Sim in a window while Python steps it (see Documentation/Viewer.md).

    import steel_metal as sm
    from steel_metal import viewer

    sim = sm.Sim(sm.pendulum_chain(4), worlds=16, dt=1/240, substeps=4)
    viewer.show(sim)                         # sim.step() every frame until the window closes

    def control():                           # or your own loop body: a policy, a planner...
        sim.step(joint_torque=-2.0 * sim.joint_qd.numpy())
        return sim.time < 10.0               # False closes the window
    viewer.Viewer(sim).run(control)

The viewer runs in this process and reads the Sim's body-pose buffers in place on the GPU: nothing
is copied per frame. macOS needs windows on the main thread, so ``run`` must be called from
Python's main thread and blocks until the window closes. It loads ``libSteelViewerC.dylib``, built
from the Viewer package: ``swift build -c release --package-path Viewer --product SteelViewerC``.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import math

from .errors import InvalidArgumentError, SteelError
from .model import Box, Capsule, ConvexHull, Pose, Sphere, Torus, Vec3
from .sim import Sim

ABI_VERSION = 1
_KIND = {"box": 0, "sphere": 1, "capsule": 2, "inertia": 3}
_PALETTE = [(0.80, 0.42, 0.25), (0.27, 0.52, 0.78), (0.40, 0.68, 0.40), (0.85, 0.73, 0.30),
            (0.60, 0.45, 0.75), (0.30, 0.68, 0.70), (0.78, 0.40, 0.52), (0.62, 0.62, 0.66)]


class ViewerError(SteelError):
    """The viewer could not be created, could not render, or the step callback failed."""


@dataclass(frozen=True)
class Shape:
    """A shape drawn on link ``link`` (per-world index, model order), in that link's frame.

    ``kind`` and ``size``: "box" (full extents x, y, z), "sphere" (radius,), "capsule" (length
    between the cap centres along local z, radius)."""

    link: int
    kind: str
    size: Sequence[float]
    pose: Pose = Pose()
    color: Vec3 = (0.6, 0.6, 0.6)


class _ShapeDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("body", ctypes.c_int32),
        ("kind", ctypes.c_int32),
        ("size", ctypes.c_float * 3),
        ("mass", ctypes.c_float),
        ("position", ctypes.c_float * 3),
        ("rotation", ctypes.c_float * 4),
        ("color", ctypes.c_float * 3),
    ]


class _ViewerDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("worlds", ctypes.c_uint32),
        ("bodies_per_world", ctypes.c_uint32),
        ("body_positions", ctypes.c_void_p),
        ("body_rotations", ctypes.c_void_p),
        ("shapes", ctypes.POINTER(_ShapeDesc)),
        ("shape_count", ctypes.c_uint32),
        ("has_camera", ctypes.c_int32),
        ("camera_eye", ctypes.c_float * 3),
        ("camera_target", ctypes.c_float * 3),
        ("shows_ground", ctypes.c_int32),
        ("world_spacing", ctypes.c_float),
    ]


_StepFn = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double))


def _candidates() -> list[Path]:
    viewer = Path(__file__).resolve().parents[2] / "Viewer" / ".build"
    configs = ("release", "debug")
    if os.environ.get("STEEL_METAL_BUILD") in configs:
        configs = (os.environ["STEEL_METAL_BUILD"],)
    return [viewer / config / "libSteelViewerC.dylib" for config in configs]


def _load() -> ctypes.CDLL:
    found = [path for path in _candidates() if path.exists()]
    if not found:
        tried = ", ".join(str(path) for path in _candidates())
        raise ImportError(f"libSteelViewerC.dylib not found (tried {tried}). Build it with "
                          "`swift build -c release --package-path Viewer --product SteelViewerC`.")
    lib = ctypes.CDLL(str(found[0]))
    P, vp, st = ctypes.POINTER, ctypes.c_void_p, ctypes.c_int32
    sigs = {
        "steel_viewer_abi_version": ([], ctypes.c_uint32),
        "steel_viewer_last_error_message": ([], ctypes.c_char_p),
        "steel_viewer_shape_init": ([P(_ShapeDesc)], None),
        "steel_viewer_desc_init": ([P(_ViewerDesc)], None),
        "steel_viewer_create": ([P(_ViewerDesc), P(vp)], st),
        "steel_viewer_destroy": ([vp], None),
        "steel_viewer_run": ([vp, ctypes.c_char_p, _StepFn, vp, st], st),
        "steel_viewer_render_png": ([vp, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                     _StepFn, vp], st),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = argtypes, restype
    if lib.steel_viewer_abi_version() != ABI_VERSION:
        raise ImportError(f"{found[0]} has viewer ABI {lib.steel_viewer_abi_version()}; expected {ABI_VERSION}")
    return lib


_lib = _load()


def _check(status: int) -> None:
    if status != 0:
        message = _lib.steel_viewer_last_error_message().decode("utf-8", "replace")
        raise InvalidArgumentError(message) if status == 1 else ViewerError(message)


def _rotate(q, v):
    """Rotate vector v by unit quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx))


def collision_shapes(sim: Sim) -> list[Shape]:
    """The links' collision shapes as viewer shapes, in each link's frame.

    Spheres, boxes and capsules are drawn exactly. The viewer has no torus or
    mesh primitive, so a torus is drawn as a ring of 16 spheres of its minor
    radius and a convex hull as its bounding box in the shape frame."""
    shapes: list[Shape] = []
    links = sim.model.links
    for index, link in enumerate(links):
        color = _PALETTE[index % len(_PALETTE)]
        for collider in link.all_colliders():
            shape, pose = collider.shape, collider.pose
            if isinstance(shape, Sphere):
                shapes.append(Shape(index, "sphere", (shape.radius,), pose, color))
            elif isinstance(shape, Box):
                shapes.append(Shape(index, "box", tuple(2 * h for h in shape.half_extents), pose, color))
            elif isinstance(shape, Capsule):
                shapes.append(Shape(index, "capsule", (2 * shape.half_length, shape.radius), pose, color))
            elif isinstance(shape, Torus):
                for k in range(16):
                    angle = 2 * math.pi * k / 16
                    local = (shape.major_radius * math.cos(angle), shape.major_radius * math.sin(angle), 0.0)
                    offset = _rotate(pose.rotation, local)
                    position = tuple(p + o for p, o in zip(pose.position, offset))
                    shapes.append(Shape(index, "sphere", (shape.minor_radius,), Pose(position, pose.rotation), color))
            elif isinstance(shape, ConvexHull):
                lo = [min(v[i] for v in shape.vertices) for i in range(3)]
                hi = [max(v[i] for v in shape.vertices) for i in range(3)]
                centre = _rotate(pose.rotation, tuple(0.5 * (a + b) for a, b in zip(lo, hi)))
                position = tuple(p + c for p, c in zip(pose.position, centre))
                shapes.append(Shape(index, "box", tuple(b - a for a, b in zip(lo, hi)), Pose(position, pose.rotation),
                                    color))
    return shapes


def default_shapes(sim: Sim) -> list[_ShapeDesc]:
    """The links' collision shapes (``collision_shapes``) when the model has
    any; otherwise one box per link with the link's mass and principal
    inertia, centred on its COM."""
    links = getattr(sim.model, "links", None)
    if links is None:  # a NativeModel: no Python-side geometry
        raise InvalidArgumentError("a model loaded by libSteelC has no Python-side shapes: pass shapes=[...]")
    if any(link.all_colliders() for link in links):
        return [_shape_desc(shape) for shape in collision_shapes(sim)]
    descs = []
    for index, link in enumerate(links):
        d = _ShapeDesc()
        _lib.steel_viewer_shape_init(ctypes.byref(d))
        d.body, d.kind, d.mass = index, _KIND["inertia"], link.mass
        d.size[:], d.position[:] = list(link.inertia), list(link.com)
        d.color[:] = list(_PALETTE[index % len(_PALETTE)])
        descs.append(d)
    return descs


def _shape_desc(shape: Shape) -> _ShapeDesc:
    if shape.kind not in ("box", "sphere", "capsule"):
        raise InvalidArgumentError(f"shape kind must be box, sphere or capsule, not {shape.kind!r}")
    size = list(shape.size) + [0.0] * (3 - len(shape.size))
    d = _ShapeDesc()
    _lib.steel_viewer_shape_init(ctypes.byref(d))
    d.body, d.kind = shape.link, _KIND[shape.kind]
    d.size[:], d.position[:], d.rotation[:], d.color[:] = size[:3], list(shape.pose.position), \
        list(shape.pose.rotation), list(shape.color)
    return d


class Viewer:
    """A window (or offscreen renderer) on a Sim's bodies, fed from its pose buffers in place.

    ``shapes`` describe what each link looks like; by default every link is drawn as the box with
    its mass and inertia. ``camera`` is ``(eye, target)``; by default the view is fitted to the
    bodies. Batched worlds are laid out on a grid ``spacing`` apart (default: fitted). The ground
    plane (z = 0) is drawn when the model has one (``ground=None``), so models such as
    ``pendulum_chain`` that hang below the origin are not hidden."""

    def __init__(self, sim: Sim, shapes: Optional[Sequence[Shape]] = None, *,
                 camera: Optional[tuple[Vec3, Vec3]] = None, ground: Optional[bool] = None, spacing: float = 0.0):
        if ground is None:
            ground = getattr(sim.model, "ground", None) is not None
        self._handle = None
        self.sim = sim  # the viewer reads its buffers: keep it alive
        descs = default_shapes(sim) if shapes is None else [_shape_desc(shape) for shape in shapes]
        array = (_ShapeDesc * max(len(descs), 1))(*descs)
        desc = _ViewerDesc()
        _lib.steel_viewer_desc_init(ctypes.byref(desc))
        desc.worlds, desc.bodies_per_world = sim.worlds, sim.links_per_world
        desc.body_positions = sim.body_position.mtl_buffer
        desc.body_rotations = sim.body_rotation.mtl_buffer
        desc.shapes, desc.shape_count = array, len(descs)
        if camera is not None:
            desc.has_camera = 1
            desc.camera_eye[:], desc.camera_target[:] = list(camera[0]), list(camera[1])
        desc.shows_ground, desc.world_spacing = int(ground), float(spacing)
        handle = ctypes.c_void_p()
        _check(_lib.steel_viewer_create(ctypes.byref(desc), ctypes.byref(handle)))
        self._handle = handle

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.steel_viewer_destroy(self._handle)
            self._handle = None

    def _callback(self, step: Optional[Callable[[], Optional[bool]]]):
        """The C step function, and a list that receives the first exception it raised."""
        step = step or self.sim.step
        raised: list[BaseException] = []

        def call(_user, time):
            try:
                more = step()
                time[0] = self.sim.time
                return 0 if more is False else 1
            except BaseException as error:  # re-raised by the caller after the run returns
                raised.append(error)
                return -1

        return _StepFn(call), raised

    def run(self, step: Optional[Callable[[], Optional[bool]]] = None, *, title: str = "steel-metal",
            paused: bool = False) -> None:
        """Open the window and block until it closes. ``step`` advances the simulation once per
        drawn frame (default ``sim.step``); returning False closes the window. An exception in
        ``step`` closes it and is raised here. Call from the main thread."""
        callback, raised = self._callback(step)
        status = _lib.steel_viewer_run(self._handle, title.encode(), callback, None, int(paused))
        if raised:
            raise raised[0]
        _check(status)

    def render_png(self, path, *, frames: int = 0, step: Optional[Callable[[], Optional[bool]]] = None,
                   size: tuple[int, int] = (1280, 720)) -> None:
        """Without a window: call ``step`` ``frames`` times, then write the picture to ``path``."""
        callback, raised = self._callback(step)
        status = _lib.steel_viewer_render_png(self._handle, os.fspath(path).encode(), int(size[0]), int(size[1]),
                                              int(frames), callback, None)
        if raised:
            raise raised[0]
        _check(status)


def show(sim: Sim, step: Optional[Callable[[], Optional[bool]]] = None, **options) -> None:
    """``Viewer(sim, **options).run(step)``: watch ``sim`` until the window closes."""
    Viewer(sim, **options).run(step)
