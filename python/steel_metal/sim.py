# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Batched simulation with zero-copy state and control buffers."""

from __future__ import annotations

import ctypes
import os
from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from . import _dlpack, _native as native
from .errors import InvalidArgumentError, NotAvailableError, UnsupportedModelError
from .model import Model
from .randomization import WorldParameters, model_dofs

# A world selection: None (every world), a bool mask of length `worlds`, or a
# sequence/array of world indices.
Worlds = Union[None, Sequence[int], Sequence[bool], np.ndarray, Any]


def _is_mlx(value: Any) -> bool:
    return type(value).__module__.startswith("mlx")


class _NativeSim:
    """Owns a native simulator: destroyed once the Sim and every view or DLPack export of its
    memory are gone. Buffers, their views and exports refer to this owner and never to the Sim:
    NumPy and MLX arrays keep what they reference alive without the garbage collector seeing it,
    so a Sim reachable from an array it holds (a cached view, a queued MLX input) could never be
    collected."""

    def __init__(self, handle: ctypes.c_void_p):
        self.handle = handle
        self.closed = False

    def check_open(self) -> None:
        if self.closed:
            raise InvalidArgumentError("Sim is closed")

    def __del__(self):
        handle = getattr(self, "handle", None)
        if handle:
            native.lib.steel_sim_synchronize(handle)  # finish queued steps; a failure no longer matters
            native.lib.steel_sim_destroy(handle)
            self.handle = None


class _Export:
    """The DLPack producer of a Buffer's memory. MLX keeps the producer of a zero-copy import
    alive for the life of the array, so the array a Buffer caches is imported from this object,
    which holds only the native owner, rather than from the Buffer itself."""

    def __init__(self, owner: _NativeSim, address: int, mtl_buffer: int, byte_offset: int,
                 shape: tuple[int, ...], writable: bool):
        self._owner = owner
        self.address, self.mtl_buffer, self.byte_offset = address, mtl_buffer, byte_offset
        self.shape, self.writable = shape, writable

    def __dlpack_device__(self) -> tuple[int, int]:
        if self.mtl_buffer == 0:
            return (_dlpack.KDL_CPU, 0)
        return (_dlpack.KDL_METAL, 0)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        self._owner.check_open()
        if copy:
            raise BufferError("steel_metal buffers export without copying only")
        cpu = (dl_device is not None and tuple(dl_device)[0] == _dlpack.KDL_CPU) or (
            dl_device is None and self.mtl_buffer == 0
        )
        if dl_device is not None and not cpu and tuple(dl_device) != (_dlpack.KDL_METAL, 0):
            raise BufferError(f"cannot export to DLPack device {dl_device}")
        versioned = max_version is not None and max_version[0] >= 1
        if cpu:  # unified memory or headless CPU buffer: export CPU address
            return _dlpack.export_capsule(data=self.address, device=(_dlpack.KDL_CPU, 0), shape=self.shape,
                                          owner=self._owner, versioned=versioned, read_only=not self.writable)
        if self.mtl_buffer == 0:
            raise BufferError("Metal DLPack export is unavailable without a Metal device")
        return _dlpack.export_capsule(data=self.mtl_buffer, device=(_dlpack.KDL_METAL, 0), shape=self.shape,
                                      byte_offset=self.byte_offset, owner=self._owner, versioned=versioned,
                                      read_only=not self.writable)


class Buffer:
    """A float32 array owned by a Sim, in shared Metal memory: the solver's
    own state or control memory, not a copy.

    The memory and its address never change while the Sim is open; the
    contents change in place. Exports without copying:

    * ``numpy()``: an ndarray view of the CPU address (read-only for outputs).
    * ``mlx()``: an ``mlx.core`` array over the same MTLBuffer (DLPack, Metal).
    * ``__dlpack__``: any DLPack consumer that accepts Metal arrays.
    """

    def __init__(self, sim: "Sim | _NativeSim", name: str, desc: Optional[native.BufferDesc] = None):
        owner = sim if isinstance(sim, _NativeSim) else sim._native
        if desc is None:
            desc = native.BufferDesc()
            native.check(native.lib.steel_sim_get_buffer(owner.handle, native.BUFFER[name], ctypes.byref(desc)))
        self._owner = owner  # not the Sim: arrays that keep this Buffer alive must not keep the Sim
        self.name = name
        self.shape = tuple(int(desc.shape[i]) for i in range(desc.ndim))
        self.dtype = np.float32
        self.writable = bool(desc.writable)
        self.nbytes = int(desc.byte_length)
        self.address = int(desc.data)  # CPU address of element 0
        self.mtl_buffer = int(desc.mtl_buffer or 0)  # id<MTLBuffer> (0 if headless CPU)
        self.byte_offset = int(desc.byte_offset)  # of element 0 in mtl_buffer
        count = int(np.prod(self.shape)) if self.shape else 0
        storage = (ctypes.c_float * max(count, 1)).from_address(self.address)
        storage._steel_owner = owner  # numpy views keep the simulator's memory alive
        view = np.ctypeslib.as_array(storage)[:count].reshape(self.shape)
        view.flags.writeable = self.writable
        self._numpy = view
        self._export = _Export(self._owner, self.address, self.mtl_buffer, self.byte_offset, self.shape,
                               self.writable)
        self._mlx = None

    def _set_writable(self, writable: bool) -> None:
        self.writable = bool(writable)
        self._numpy.flags.writeable = self.writable
        self._export.writable = self.writable

    def __repr__(self) -> str:
        kind = "input" if self.writable else "output"
        return f"<steel_metal.Buffer {self.name} {kind} shape={self.shape} float32>"

    def numpy(self) -> np.ndarray:
        """Zero-copy ndarray view. Outputs are read-only views."""
        self._owner.check_open()
        return self._numpy

    def __array__(self, dtype=None, copy=None):
        if copy:
            return np.array(self._numpy, dtype=dtype, copy=True)
        return self._numpy if dtype is None else self._numpy.astype(dtype, copy=False)

    def mlx(self):
        """Zero-copy ``mlx.core.array`` over this buffer (``mx.from_dlpack(copy=False)``).

        The same array object is returned every time. Holding it here keeps
        MLX from donating this memory to the output of an operation."""
        self._owner.check_open()
        if self._mlx is None:
            import mlx.core as mx

            self._mlx = mx.from_dlpack(self._export, copy=False)
        return self._mlx

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._export.__dlpack_device__()

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        return self._export.__dlpack__(stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)


class BucketView:
    """Zero-copy view of one execution bucket inside a heterogeneous (or homogeneous) Sim.

    Pure homogeneous buckets expose rectangular buffers (``[worlds, coords_per_world]``,
    ``[worlds, dofs_per_world]``, ``[worlds, links_per_world, 4]``) directly over the
    bucket's resident ``MTLBuffer`` with zero gather/scatter overhead for per-embodiment
    policies. Heterogeneous CSR buckets expose flat ragged arrays.
    """

    def __init__(self, sim: "Sim", bucket_index: int):
        info = native.BucketInfo()
        info.struct_size = ctypes.sizeof(native.BucketInfo)
        native.check(native.lib.steel_sim_bucket_info(sim._handle, bucket_index, ctypes.byref(info), None, 0))
        wids = (ctypes.c_uint32 * max(int(info.world_count), 1))()
        native.check(native.lib.steel_sim_bucket_info(
            sim._handle, bucket_index, ctypes.byref(info), wids, int(info.world_count)))
        self._owner = sim._native  # hold _NativeSim, never Sim, to avoid a Sim <-> BucketView reference cycle
        self.index = int(info.bucket_index)
        self.worlds = int(info.world_count)
        self.is_pure_homogeneous = bool(info.is_pure_homogeneous)
        self.coords_per_world = int(info.coords_per_world)
        self.dofs_per_world = int(info.dofs_per_world)
        self.links_per_world = int(info.links_per_world)
        self.total_coords = int(info.total_coords)
        self.total_dofs = int(info.total_dofs)
        self.total_links = int(info.total_links)
        self.world_ids = np.asarray(wids[:self.worlds], dtype=np.uint32).copy()
        self._buffers: dict[str, Buffer] = {}
        for name in ("joint_q", "joint_qd", "target_pos", "target_vel", "joint_torque",
                     "body_position", "body_rotation"):
            desc = native.BufferDesc()
            native.check(native.lib.steel_sim_bucket_buffer(
                self._owner.handle, bucket_index, native.BUFFER[name], ctypes.byref(desc)))
            self._buffers[name] = Buffer(self._owner, f"bucket[{bucket_index}].{name}", desc=desc)

    def __repr__(self) -> str:
        kind = "pure" if self.is_pure_homogeneous else "csr"
        return (f"<steel_metal.BucketView #{self.index} {kind} worlds={self.worlds} "
                f"coords={self.total_coords} dofs={self.total_dofs} links={self.total_links}>")

    @property
    def joint_q(self) -> Buffer:
        return self._buffers["joint_q"]

    @property
    def q(self) -> Buffer:
        return self._buffers["joint_q"]

    @property
    def joint_qd(self) -> Buffer:
        return self._buffers["joint_qd"]

    @property
    def qd(self) -> Buffer:
        return self._buffers["joint_qd"]

    @property
    def target_pos(self) -> Buffer:
        return self._buffers["target_pos"]

    @property
    def target_vel(self) -> Buffer:
        return self._buffers["target_vel"]

    @property
    def joint_torque(self) -> Buffer:
        return self._buffers["joint_torque"]

    @property
    def body_wrench(self) -> Buffer:
        """Per-bucket world-frame force xyz and torque xyz at each body COM."""
        self._owner.check_open()
        if "body_wrench" not in self._buffers:
            desc = native.BufferDesc()
            native.check(native.lib.steel_sim_bucket_buffer(
                self._owner.handle, self.index, native.BUFFER["body_wrench"], ctypes.byref(desc)))
            self._buffers["body_wrench"] = Buffer(self._owner, f"bucket[{self.index}].body_wrench", desc=desc)
        return self._buffers["body_wrench"]

    @property
    def body_parent_f(self) -> Buffer:
        """Per-bucket reaction wrench on each link's parent joint (when requested via observables)."""
        self._owner.check_open()
        if "body_parent_f" not in self._buffers:
            desc = native.BufferDesc()
            native.check(native.lib.steel_sim_bucket_buffer(
                self._owner.handle, self.index, native.BUFFER["body_parent_f"], ctypes.byref(desc)))
            self._buffers["body_parent_f"] = Buffer(self._owner, f"bucket[{self.index}].body_parent_f", desc=desc)
        return self._buffers["body_parent_f"]

    def _refresh_input_writability(self) -> None:
        self._owner.check_open()
        for name in ("target_pos", "target_vel", "joint_torque", "body_wrench"):
            buf = self._buffers.get(name)
            if buf is None:
                continue
            desc = native.BufferDesc()
            native.check(native.lib.steel_sim_bucket_buffer(
                self._owner.handle, self.index, native.BUFFER[name], ctypes.byref(desc)))
            buf._set_writable(bool(desc.writable))

    @property
    def body_position(self) -> Buffer:
        return self._buffers["body_position"]

    @property
    def body_pos(self) -> Buffer:
        return self._buffers["body_position"]

    @property
    def body_rotation(self) -> Buffer:
        return self._buffers["body_rotation"]

    @property
    def body_rot(self) -> Buffer:
        return self._buffers["body_rotation"]


@dataclass(frozen=True)
class CompileReport:
    """Diagnostic report returned by ``Sim.compile(...)``."""

    strategy: str
    cache_tier: str
    backend: str
    dofs_per_world: int
    world_count: int
    compile_ms: float
    verification_passed: bool
    max_error: float
    injected: bool
    rolled_pgs: bool

    @staticmethod
    def _from(raw: native.CompileReportStruct) -> "CompileReport":
        return CompileReport(
            strategy=native.COMPILE_STRATEGY_NAMES.get(int(raw.strategy), "fallback"),
            cache_tier=native.COMPILE_CACHE_TIER_NAMES.get(int(raw.cache_tier), "none"),
            backend=native.BACKEND_NAMES.get(int(raw.backend), "metal"),
            dofs_per_world=int(raw.dofs_per_world),
            world_count=int(raw.world_count),
            compile_ms=float(raw.compile_ms),
            verification_passed=bool(raw.verification_passed),
            max_error=float(raw.max_error),
            injected=bool(raw.injected),
            rolled_pgs=bool(raw.rolled_pgs),
        )


@dataclass(frozen=True)
class LinkLayout:
    """Where one link and its joint live in a Sim's arrays (per world).

    ``coords`` indexes a row of ``joint_q``; ``dofs`` a row of ``joint_qd``
    and of the inputs. ``parent`` is a model-wide link index (-1 = world)."""

    index: int
    name: str
    joint_name: str
    joint: str
    parent: int
    articulation: int
    coords: slice
    dofs: slice
    shape_count: int
    driven: bool
    limits: tuple[float, float]
    effort_limit: float

    @staticmethod
    def _from(index: int, info: native.LinkInfo) -> "LinkLayout":
        return LinkLayout(index=index, name=(info.name or b"").decode(), joint_name=(info.joint_name or b"").decode(),
                          joint=native.JOINT_NAMES[info.joint_type], parent=int(info.parent),
                          articulation=int(info.articulation),
                          coords=slice(int(info.coord_start), int(info.coord_start + info.coord_count)),
                          dofs=slice(int(info.dof_start), int(info.dof_start + info.dof_count)),
                          shape_count=int(info.shape_count), driven=bool(info.driven),
                          limits=(float(info.limit_lower), float(info.limit_upper)),
                          effort_limit=float(info.effort_limit))


class Joint:
    """Named, zero-copy views of one joint's columns in every world.

    ``q`` [worlds, coords] and ``qd`` [worlds, dofs] are read-only views of the
    state; ``target_pos``, ``target_vel`` and ``joint_torque`` [worlds, dofs]
    are writable views of the inputs. They are numpy views of the Sim's own
    memory: writing ``joint.target_pos[:] = 0.3`` sets that joint's drive
    target in every world for the next step. The same ownership rules as the
    Sim's buffers apply (no access while a ``wait=False`` step is queued)."""

    def __init__(self, sim: "Sim", layout: LinkLayout):
        self.layout = layout
        self.name = layout.joint_name or layout.name
        self._sim = sim

    def __repr__(self) -> str:
        return f"<steel_metal.Joint {self.name!r} {self.layout.joint} dofs={self.layout.dofs}>"

    @property
    def q(self) -> np.ndarray:
        return self._sim.joint_q.numpy()[:, self.layout.coords]

    @property
    def qd(self) -> np.ndarray:
        return self._sim.joint_qd.numpy()[:, self.layout.dofs]

    @property
    def target_pos(self) -> np.ndarray:
        return self._sim.target_pos.numpy()[:, self.layout.dofs]

    @target_pos.setter
    def target_pos(self, value) -> None:
        self.target_pos[...] = value

    @property
    def target_vel(self) -> np.ndarray:
        return self._sim.target_vel.numpy()[:, self.layout.dofs]

    @target_vel.setter
    def target_vel(self, value) -> None:
        self.target_vel[...] = value

    @property
    def joint_torque(self) -> np.ndarray:
        return self._sim.joint_torque.numpy()[:, self.layout.dofs]

    @joint_torque.setter
    def joint_torque(self, value) -> None:
        self.joint_torque[...] = value


class Snapshot:
    """The complete state of some worlds of one Sim at one step: joint
    coordinates, velocities and all solver history, held in GPU memory.
    Restore it with ``Sim.restore``."""

    def __init__(self, sim: "Sim", handle: ctypes.c_void_p):
        self._sim = sim  # a snapshot keeps its Sim alive
        self._handle = handle
        self.world_count = int(native.lib.steel_snapshot_world_count(handle))

    def __repr__(self) -> str:
        return f"<steel_metal.Snapshot of {self.world_count} worlds>"

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle:
            native.lib.steel_snapshot_destroy(handle)
            self._handle = None


class Sim:
    """`worlds` independent replicas of a Model, stepped together on Metal.

    State (outputs, the solver's own memory): ``joint_q`` [worlds,
    coords_per_world], ``joint_qd`` [worlds, dofs_per_world], and each link's
    pose, ``body_position`` (x, y, z, 0) and ``body_rotation`` (quaternion x,
    y, z, w), [worlds, links_per_world, 4]. Controls (inputs, caller-owned):
    ``target_pos``, ``target_vel``, ``joint_torque`` [worlds, dofs_per_world].

    ``solve_mode="serial"`` sweeps each world's rows in order.
    ``solve_mode="colored"`` runs independent constraints together. With
    ``contact_response="immediate"`` it shares serial's direct closure solve
    and orders updates to the same articulation. Both schedules use the
    same synchronous control and pose buffers: ``step(n)`` holds inputs across
    all n substeps, and ``step(1)`` exposes the state for the next control update.
    See Documentation/PythonAPI.md for colored mode's feature limits.

    ``closure_warmstart=True`` transports the previous substep's physical loads
    to the current iterative loop and cable closure rows, with or without
    contact warm starts. It requires immediate response on models with loops.
    Directly factored closures do not use a seed. With ``False``,
    ``contact_warmstart=True`` can reuse raw closure rows. ``None`` inherits
    the preset (off by default).

    Solver configuration (Newton's names, Documentation/Modes.md):
    ``contact_response`` "immediate" or "propagation", ``preset`` "default"
    (Newton ``SolverSteel``'s defaults) or "scene" (an imported model's solver
    block). ``on_failure`` is what a step does
    when a world fails (row capacity or non-finite state): "raise" (the step
    raises; stepping raises SimFailedError until the failed worlds are
    restored), "isolate" (flag them in ``failed`` and keep going) or "reset"
    (reset them at the end of the step). ``world_parameters`` sets per-world
    masses, frictions and drive gains (domain randomization; see ``randomize``).

    ``contacts`` picks the contact pipeline: "auto" (the built-in analytic
    narrow phase when every link has at most one centred sphere, box or
    capsule and there are no groups or filters; the collision pipeline
    otherwise), "built-in" (fails with UnsupportedModelError naming what it
    cannot represent) or "pipeline" (SteelCollision's Metal producer inside the
    resident loop: convex hulls, several posed colliders per link,
    groups, filters; ``max_contact_pairs_per_world`` bounds each world's
    contact pairs, and a world over it fails alone, as ``on_failure`` says).

    Joints and links are addressed by name: ``joint("elbow")``,
    ``joint_index``, ``dof_slice``, ``coord_slice``, ``set_targets``; ``links``
    lists the layout of every link.
    ``collision_pair_budget`` caps the total number of manifolds the serial GPU
    collision producer allocates across the batch. It is independent of the
    solver's per-world pair limit and the broad-phase candidate capacity.
    Exceeding the aggregate budget reports a batch capacity failure.
    ``mass_matrix_relative_load`` loads the factored mass matrix as
    ``H + load * diag(H)``; the default 0 factors ``H`` as Newton does.

    Execution backend and kernel compilation: ``backend`` selects ``"auto"``
    (default; Metal when available, otherwise CPU), ``"metal"``, or ``"cpu"``
    (the C++20 ``SteelRef`` solver). Passing ``compile=True`` (or a mode string
    ``"auto"``, ``"full_step"``, ``"dynamics"``, ``"disabled"``) traces,
    compiles, and injects specialized kernels at construction; ``compile_verify``
    enables differential verification before injection and ``compile_cache_dir``
    selects a persistent Metal binary-archive cache directory.
    """

    OUTPUTS = ("joint_q", "joint_qd", "body_position", "body_rotation")
    INPUTS = native.INPUTS

    def __init__(self, model: Union[Model, Sequence[Model], Mapping[Model, int]],
                 worlds: Optional[int] = None, *, dt: float = 1.0 / 240.0, substeps: int = 1,
                 iterations: int = 12, velocity_iterations: int = 0,
                 contact_response: Optional[str] = None, preset: str = "default", on_failure: str = "raise",
                 max_rows_per_world: Optional[int] = None, max_contact_pairs_per_world: Optional[int] = None,
                 collision_pair_budget: Optional[int] = None,
                 articulation_constraint_max: Optional[int] = None, free_body_constraint_max: Optional[int] = None,
                 propagation_constraint_max: Optional[int] = None,
                 world_parameters: Optional[WorldParameters] = None, contacts: str = "auto",
                 solve_mode: Optional[str] = None, friction_law: str = "preset", nesterov: Optional[bool] = None,
                 sleeping: Optional[bool] = None, sleep_steps: Optional[int] = None,
                 sleep_linear_speed: Optional[float] = None, sleep_angular_speed: Optional[float] = None,
                 sleep_quiet_time: Optional[float] = None,
                 contact_compliance: Optional[bool] = None,
                 contact_warmstart: Optional[bool] = None, contact_warmstart_decay: Optional[float] = None,
                 closure_warmstart: Optional[bool] = None,
                 contact_gap_gate: Optional[float] = None,
                 joint_limit_activation_gap: Optional[float] = None,
                 fuse_joint_velocity_limits: Optional[bool] = None,
                 speculative_contact_gap_max: Optional[float] = None,
                 body_pair_reduction: Optional[bool] = None, body_pair_cell_size: Optional[float] = None,
                 update_mass_matrix_interval: Optional[int] = None,
                 mass_matrix_relative_load: Optional[float] = None,
                 pinch_blocks: Optional[bool] = None,
                 contact_hertz: Optional[float] = None,
                 contact_damping_ratio: Optional[float] = None,
                 observables=(),
                 bucket_inputs: bool = False,
                 backend: str = "auto",
                 compile: Union[bool, str] = False,
                 compile_cache_dir: Optional[Union[str, os.PathLike]] = None,
                 compile_verify: bool = True):
        if contact_response is None:
            contact_response = "scene" if preset == "scene" else "auto"
        if not isinstance(backend, str) or backend not in native.BACKEND:
            raise InvalidArgumentError(f"backend must be one of {sorted(native.BACKEND)}, not {backend!r}")
        compile_mode: Optional[str]
        if isinstance(compile, bool):
            compile_mode = "auto" if compile else None
        elif compile is None:
            compile_mode = None
        elif isinstance(compile, str):
            if compile not in native.COMPILE_MODE:
                raise InvalidArgumentError(
                    f"compile must be a bool or one of {sorted(native.COMPILE_MODE)}, not {compile!r}")
            compile_mode = None if compile == "disabled" else compile
        else:
            raise InvalidArgumentError(
                f"compile must be a bool or one of {sorted(native.COMPILE_MODE)}, not {compile!r}")
        for name, value, table in (("contact_response", contact_response, native.CONTACT_RESPONSE),
                                   ("contacts", contacts, native.CONTACTS),
                                   ("friction_law", friction_law, native.FRICTION_LAW),
                                   ("preset", preset, native.PRESET), ("on_failure", on_failure, native.FAILURE_POLICY)):
            if value not in table:
                raise InvalidArgumentError(f"{name} must be one of {sorted(table)}, not {value!r}")
        heterogeneous_spec: Optional[list[tuple[Model, int]]] = None
        if isinstance(model, Mapping):
            if worlds is not None:
                raise InvalidArgumentError("worlds must not be passed when constructing Sim from a {model: count} mapping")
            if not model:
                raise InvalidArgumentError("heterogeneous model mapping must not be empty")
            heterogeneous_spec = []
            for m, count in model.items():
                if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or int(count) < 1:
                    raise InvalidArgumentError(f"model count must be an integer >= 1, got {count!r}")
                heterogeneous_spec.append((m, int(count)))
            worlds = sum(c for _, c in heterogeneous_spec)
            primary_model = heterogeneous_spec[0][0]
        elif isinstance(model, (list, tuple)):
            if worlds is not None:
                raise InvalidArgumentError("worlds must not be passed when constructing Sim from a list of models")
            if not model:
                raise InvalidArgumentError("heterogeneous model list must not be empty")
            heterogeneous_spec = []
            for entry in model:
                if isinstance(entry, tuple) and len(entry) == 2 and not isinstance(entry[1], Model):
                    m, count = entry
                    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or int(count) < 1:
                        raise InvalidArgumentError(f"model count must be an integer >= 1, got {count!r}")
                    heterogeneous_spec.append((m, int(count)))
                else:
                    heterogeneous_spec.append((entry, 1))
            worlds = sum(c for _, c in heterogeneous_spec)
            primary_model = heterogeneous_spec[0][0]
        else:
            primary_model = model
            if worlds is None:
                worlds = 1
        if solve_mode is None:
            solve_mode = getattr(primary_model, "preferred_solve_mode", "serial") if preset == "scene" else "serial"
        if solve_mode not in native.SOLVE_MODE:
            raise InvalidArgumentError("solve_mode must be 'serial' or 'colored'")
        if closure_warmstart is not None and not isinstance(closure_warmstart, (bool, np.bool_)):
            raise InvalidArgumentError("closure_warmstart must be True, False, or None")
        if isinstance(substeps, bool) or int(substeps) < 1:
            raise InvalidArgumentError("substeps must be at least 1")
        if isinstance(worlds, bool) or worlds < 1:
            raise InvalidArgumentError("worlds must be at least 1")
        self._handle = None
        desc = native.SimDesc()
        native.lib.steel_sim_desc_init(ctypes.byref(desc))
        desc.worlds = int(worlds)
        desc.solve_mode = native.SOLVE_MODE[solve_mode]
        desc.backend = native.BACKEND[backend]
        if sleep_steps is not None:
            if isinstance(sleep_steps, bool) or not isinstance(sleep_steps, (int, np.integer)) or not 1 <= sleep_steps <= 0xffffffff:
                raise InvalidArgumentError("sleep_steps must be in [1, 4294967295]")
            desc.sleep_steps = int(sleep_steps)
        names = {observables} if isinstance(observables, str) else set(observables)
        unknown = names - {"contact_f", "body_awake", "body_parent_f"}
        if unknown:
            raise InvalidArgumentError(f"unknown observables: {sorted(unknown)}")
        desc.observables = sum(bit for name, bit in native.OBSERVE.items() if name in names)
        desc.friction_law = native.FRICTION_LAW[friction_law]
        desc.dt = float(dt)
        desc.contact_response = native.CONTACT_RESPONSE[contact_response]
        desc.options_preset = native.PRESET[preset]
        desc.failure_policy = native.FAILURE_POLICY[on_failure]
        desc.contacts = native.CONTACTS[contacts]
        desc.iterations = int(iterations)
        desc.velocity_iterations = int(velocity_iterations)
        if max_rows_per_world is not None and int(max_rows_per_world) < 1:
            raise InvalidArgumentError("max_rows_per_world must be at least 1")
        if max_contact_pairs_per_world is not None and int(max_contact_pairs_per_world) < 1:
            raise InvalidArgumentError("max_contact_pairs_per_world must be at least 1")
        desc.max_rows_per_world = 0 if max_rows_per_world is None else int(max_rows_per_world)
        desc.max_contact_pairs_per_world = 0 if max_contact_pairs_per_world is None else int(max_contact_pairs_per_world)
        if collision_pair_budget is not None:
            if (isinstance(collision_pair_budget, bool) or not isinstance(collision_pair_budget, (int, np.integer))
                    or not 1 <= collision_pair_budget <= 0xFFFFFFFF):
                raise InvalidArgumentError("collision_pair_budget must be a positive uint32")
            desc.collision_pair_budget = collision_pair_budget
        keep = []  # parameter arrays stay alive until the sim is created
        if world_parameters is not None:
            if heterogeneous_spec is not None:
                raise InvalidArgumentError("world_parameters is only supported for single-model homogeneous Sim")
            links = primary_model.link_count
            for name, width in (("link_mass_scale", links), ("link_friction", links),
                                ("drive_gain_scale", model_dofs(primary_model))):
                values = getattr(world_parameters, name)
                if values is None:
                    continue
                array = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
                if array.shape != (int(worlds), width):
                    raise InvalidArgumentError(f"{name} has shape {array.shape}, expected ({int(worlds)}, {width})")
                keep.append(array)
                setattr(desc, name, array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if update_mass_matrix_interval is not None and (
                isinstance(update_mass_matrix_interval, bool)
                or not isinstance(update_mass_matrix_interval, (int, np.integer))
                or not 1 <= update_mass_matrix_interval < 2**31):
            raise InvalidArgumentError("update_mass_matrix_interval requires a positive 32-bit integer")
        float_overrides = {
            "sleep_linear_speed": sleep_linear_speed,
            "sleep_angular_speed": sleep_angular_speed,
            "sleep_quiet_time": sleep_quiet_time,
            "contact_hertz": contact_hertz,
            "contact_damping_ratio": contact_damping_ratio,
            "contact_warmstart_decay": contact_warmstart_decay,
            "contact_gap_gate": contact_gap_gate,
            "joint_limit_activation_gap": joint_limit_activation_gap,
            "body_pair_cell_size": body_pair_cell_size,
            "speculative_contact_gap_max": speculative_contact_gap_max,
            "mass_matrix_relative_load": mass_matrix_relative_load,
        }
        for name, value in float_overrides.items():
            if value is not None:
                if np.isnan(value):
                    raise InvalidArgumentError(f"{name} must not be NaN")
                setattr(desc, name, float(value))
        int_overrides = {
            "nesterov": nesterov,
            "sleeping": sleeping,
            "contact_warmstart": contact_warmstart,
            "contact_compliance": contact_compliance,
            "fuse_joint_velocity_limits": fuse_joint_velocity_limits,
            "update_mass_matrix_interval": update_mass_matrix_interval,
            "body_pair_reduction": body_pair_reduction,
            "pinch_blocks": pinch_blocks,
        }
        for name, value in int_overrides.items():
            if value is not None:
                setattr(desc, name, int(value))
        capacities = (articulation_constraint_max, free_body_constraint_max, propagation_constraint_max)
        if any(value is not None for value in capacities):
            for value in capacities:
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 1 <= value <= 65535):
                    raise InvalidArgumentError("constraint row budgets must be positive integers in the packed row range")
            desc.articulation_constraint_max = 32 if articulation_constraint_max is None else int(articulation_constraint_max)
            desc.free_body_constraint_max = 512 if free_body_constraint_max is None else int(free_body_constraint_max)
            desc.propagation_constraint_max = 0 if propagation_constraint_max is None else int(propagation_constraint_max)
        if heterogeneous_spec is not None:
            create_hetero = getattr(native.lib, "steel_sim_create_heterogeneous", None)
            if create_hetero is None:
                raise NotAvailableError("heterogeneous Sim requires a newer build of SteelC")
            if world_parameters is not None:
                raise InvalidArgumentError("world_parameters is only supported for single-model homogeneous Sim")
            if closure_warmstart is not None:
                raise InvalidArgumentError("closure_warmstart override is not yet supported with heterogeneous Sim")
            built = []
            try:
                for m, _ in heterogeneous_spec:
                    built.append((m, m._build()))
                n_models = len(built)
                handle_arr = (ctypes.c_void_p * n_models)(*(h for _, h in built))
                count_arr = (ctypes.c_uint32 * n_models)(*(c for _, c in heterogeneous_spec))
                handle = ctypes.c_void_p()
                native.check(create_hetero(handle_arr, count_arr, n_models, ctypes.byref(desc), ctypes.byref(handle)))
            finally:
                for m, h in built:
                    m._release(h)
        else:
            model_handle = primary_model._build()
            try:
                handle = ctypes.c_void_p()
                if closure_warmstart is None:
                    native.check(native.lib.steel_sim_create(model_handle, ctypes.byref(desc), ctypes.byref(handle)))
                else:
                    create = getattr(native.lib, "steel_sim_create_with_closure_warmstart", None)
                    if create is None:
                        raise NotAvailableError("closure_warmstart requires a newer build of SteelC")
                    native.check(create(model_handle, ctypes.byref(desc), int(closure_warmstart), ctypes.byref(handle)))
            finally:
                primary_model._release(model_handle)
        self._handle = handle
        self._native = _NativeSim(handle)
        self.solve_mode = solve_mode
        # SteelResidentSolver retires the oldest command before a third one can be queued.
        # Retain one input group per submission, including steps that bind no MLX arrays.
        self._pending: deque[list] = deque(maxlen=2)
        self.model = primary_model  # what each world contains (the viewer draws its links)
        self.world_parameters = world_parameters
        self.substeps = int(substeps)
        self.preset, self.on_failure = preset, on_failure
        info = self._info()
        self.contact_response = {0: "immediate", 1: "propagation"}[info.contact_response]
        if self.solve_mode == "colored" and self.contact_response == "propagation" and substeps > 32:
            self.close()
            raise InvalidArgumentError("colored solver requires 1–32 substeps")
        self.worlds = int(info.worlds)
        if world_parameters is not None and world_parameters.gravity is not None:
            self.set_gravity(world_parameters.gravity)
        self.coords_per_world = int(info.coords_per_world)
        self.dofs_per_world = int(info.dofs_per_world)
        self.links_per_world = int(info.links_per_world)
        self.dt = float(info.dt)
        self.shapes_per_world = int(info.shapes_per_world)
        self.contact_pipeline = native.CONTACT_NAMES[int(info.contact_pipeline)]
        is_homo_fn = getattr(native.lib, "steel_sim_is_homogeneous", None)
        self.is_homogeneous: bool = bool(is_homo_fn(self._handle)) if is_homo_fn is not None else True
        offsets_fn = getattr(native.lib, "steel_sim_world_offsets", None)
        if offsets_fn is not None:
            n_off = self.worlds + 1
            c_arr = (ctypes.c_uint32 * n_off)()
            d_arr = (ctypes.c_uint32 * n_off)()
            b_arr = (ctypes.c_uint32 * n_off)()
            native.check(offsets_fn(self._handle, c_arr, d_arr, b_arr, n_off))
            self.world_q_start = np.asarray(c_arr, dtype=np.int32).copy()
            self.world_qd_start = np.asarray(d_arr, dtype=np.int32).copy()
            self.world_body_start = np.asarray(b_arr, dtype=np.int32).copy()
        else:
            w_idx = np.arange(self.worlds + 1, dtype=np.int32)
            self.world_q_start = w_idx * self.coords_per_world
            self.world_qd_start = w_idx * self.dofs_per_world
            self.world_body_start = w_idx * self.links_per_world
        self._buffers = {name: Buffer(self, name) for name in self.OUTPUTS + self.INPUTS if name != "body_wrench"}
        if "body_parent_f" in names and self.is_homogeneous:
            try:
                self._buffers["body_parent_f"] = Buffer(self, "body_parent_f")
            except UnsupportedModelError:
                pass  # Multi-bucket uniform batch: body_parent_f is accessed per bucket via sim.buckets[k].body_parent_f
        bucket_count_fn = getattr(native.lib, "steel_sim_bucket_count", None)
        if bucket_count_fn is not None:
            n_buckets = int(bucket_count_fn(self._handle))
            self.buckets: tuple[BucketView, ...] = tuple(BucketView(self, i) for i in range(n_buckets))
        else:
            self.buckets = ()
        self._bucket_inputs = False
        if bucket_inputs:
            self.bucket_inputs = True
        layouts = []
        for index in range(self.links_per_world):
            out = native.LinkInfo()
            native.check(native.lib.steel_sim_get_link_info(self._handle, index, ctypes.byref(out)))
            layouts.append(LinkLayout._from(index, out))
        self.links: list[LinkLayout] = layouts
        self._by_joint = {l.joint_name: l for l in layouts if l.joint_name}
        self._by_link = {l.name: l for l in layouts if l.name}
        self._compile_report: Optional[CompileReport] = None
        if compile_mode is not None:
            try:
                self.compile(mode=compile_mode, verify=bool(compile_verify), cache_dir=compile_cache_dir)
            except Exception:
                self.close()
                raise

    @property
    def backend(self) -> str:
        """Resolved execution backend: ``'metal'`` or ``'cpu'``."""
        self._check_open()
        out = ctypes.c_int32()
        native.check(native.lib.steel_sim_get_backend(self._handle, ctypes.byref(out)))
        return native.BACKEND_NAMES[int(out.value)]

    @property
    def compile_report(self) -> Optional[CompileReport]:
        """Diagnostic report from the most recent ``compile(...)`` call, or ``None``."""
        return self._compile_report

    @property
    def last_step_used_compiled(self) -> bool:
        """Whether the most recent ``step(...)`` executed a compiled/specialized kernel."""
        self._check_open()
        out = ctypes.c_int32()
        native.check(native.lib.steel_sim_last_step_used_compiled(self._handle, ctypes.byref(out)))
        return bool(out.value)

    def compile(
        self,
        mode: str = "auto",
        *,
        verify: bool = True,
        verify_tolerance: float = 2e-3,
        verify_steps: int = 2,
        allow_fallback: bool = True,
        loop_rolled_pgs: bool = True,
        schedule_live_range: bool = True,
        cache_dir: Optional[Union[str, os.PathLike]] = None,
    ) -> CompileReport:
        """Trace, compile, differentially verify, and inject specialized solver kernels.

        ``mode`` selects the compilation strategy: ``'auto'`` (profitability model),
        ``'full_step'`` (Metal 1-thread-per-world contact-free full step),
        ``'dynamics'`` (specialized dynamics stage on Metal or baked dynamics on CPU),
        or ``'disabled'`` (clear compiled hooks and return a fallback report).
        """
        self._check_open()
        if not isinstance(mode, str) or mode not in native.COMPILE_MODE:
            raise InvalidArgumentError(
                f"mode must be one of {sorted(native.COMPILE_MODE)}, not {mode!r}")
        if (isinstance(verify_steps, bool) or not isinstance(verify_steps, (int, np.integer))
                or not 1 <= int(verify_steps) <= 0xffffffff):
            raise InvalidArgumentError("verify_steps must be an integer in [1, 4294967295]")
        tol = float(verify_tolerance)
        if not np.isfinite(tol) or tol < 0:
            raise InvalidArgumentError("verify_tolerance must be finite and non-negative")
        opts = native.CompileOptions()
        native.lib.steel_compile_options_init(ctypes.byref(opts))
        opts.mode = native.COMPILE_MODE[mode]
        opts.verify = int(bool(verify))
        opts.verify_tolerance = tol
        opts.verify_steps = int(verify_steps)
        opts.allow_fallback = int(bool(allow_fallback))
        opts.loop_rolled_pgs = int(bool(loop_rolled_pgs))
        opts.schedule_live_range = int(bool(schedule_live_range))
        cache_dir_bytes = os.fsencode(os.fspath(cache_dir)) if cache_dir is not None else None
        opts.cache_dir = cache_dir_bytes
        raw = native.CompileReportStruct()
        native.check(native.lib.steel_sim_compile(self._handle, ctypes.byref(opts), ctypes.byref(raw)))
        report = CompileReport._from(raw)
        self._compile_report = report
        return report

    def clear_compiled(self) -> None:
        """Remove any compiled kernel hooks and revert to the general solver."""
        self._check_open()
        native.check(native.lib.steel_sim_clear_compiled(self._handle))
        self._compile_report = None

    @property
    def bucket_inputs(self) -> bool:
        """Whether per-bucket control buffers (instead of unified buffers) drive stepping."""
        return self._bucket_inputs

    @bucket_inputs.setter
    def bucket_inputs(self, enabled: bool) -> None:
        self._check_open()
        flag = bool(enabled)
        setter = getattr(native.lib, "steel_sim_set_bucket_inputs", None)
        if setter is None:
            if flag:
                raise NotAvailableError("bucket_inputs requires a newer build of SteelC")
            self._bucket_inputs = False
            return
        native.check(setter(self._handle, int(flag)))
        self._bucket_inputs = flag
        for name in self.INPUTS:
            buf = self._buffers.get(name)
            if buf is None:
                continue
            desc = native.BufferDesc()
            native.check(native.lib.steel_sim_get_buffer(self._handle, native.BUFFER[name], ctypes.byref(desc)))
            buf._set_writable(bool(desc.writable))
        for bucket in self.buckets:
            bucket._refresh_input_writability()

    @property
    def constraint_overflow(self) -> np.ndarray:
        """Sticky world flags, followed by the global contact-overflow flag."""
        self._check_open()
        flags = (ctypes.c_uint32 * (self.worlds + 1))()
        native.check(native.lib.steel_sim_constraint_overflow(self._handle, flags, len(flags)))
        return np.asarray(flags, dtype=bool)

    def check_constraint_capacity(self) -> None:
        """Raise CapacityError if any world or the global slot lost contact or constraint rows."""
        self._check_open()
        native.check(native.lib.steel_sim_check_constraint_capacity(self._handle))

    # -- lifetime ---------------------------------------------------------
    def close(self) -> None:
        """Release the simulator. Views exported earlier keep the memory alive."""
        self._closed = True
        if hasattr(self, "_native"):
            self._native.closed = True

    def _check_open(self) -> None:
        if getattr(self, "_closed", False):
            raise InvalidArgumentError("Sim is closed")

    def __del__(self):
        # Queued steps read their MLX inputs on the GPU: hold them until those steps are done.
        native_sim = getattr(self, "_native", None)
        if getattr(self, "_pending", None) and native_sim is not None and native_sim.handle:
            native.lib.steel_sim_synchronize(native_sim.handle)  # a failure no longer matters

    def __enter__(self) -> "Sim":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- buffers ----------------------------------------------------------
    @property
    def joint_q(self) -> Buffer:
        """Joint coordinates [worlds, coords_per_world] or CSR [total_coords] (output)."""
        return self._buffers["joint_q"]

    @property
    def q(self) -> Buffer:
        """Alias for ``joint_q``."""
        return self._buffers["joint_q"]

    @property
    def joint_qd(self) -> Buffer:
        """Joint velocities [worlds, dofs_per_world] or CSR [total_dofs] (output).

        A floating root stores the linear velocity of the root body's center
        of mass (COM) in m/s, then angular velocity in rad/s, both in world
        axes. Its joint_q position tracks the body origin. For body-to-world
        rotation R and local COM offset c, the origin velocity is
        ``v_origin = v_com - cross(omega, R @ c)``.
        """
        return self._buffers["joint_qd"]

    @property
    def qd(self) -> Buffer:
        """Alias for ``joint_qd``."""
        return self._buffers["joint_qd"]

    @property
    def body_position(self) -> Buffer:
        """[worlds, links, 4] or CSR [total_links, 4]: each link's body origin in the world frame (w is 0);
        the forward kinematics of joint_q (output)."""
        return self._buffers["body_position"]

    @property
    def body_pos(self) -> Buffer:
        """Alias for ``body_position``."""
        return self._buffers["body_position"]

    @property
    def body_rotation(self) -> Buffer:
        """[worlds, links, 4] or CSR [total_links, 4]: each link's orientation as a unit quaternion (x, y, z, w) (output).

        The orientation is that of the frame the link was authored in, as Newton's ``body_q``,
        whatever its inertia tensor, also after ``set_body_mass_properties`` turns the link's
        principal axes in some worlds."""
        return self._buffers["body_rotation"]

    @property
    def body_rot(self) -> Buffer:
        """Alias for ``body_rotation``."""
        return self._buffers["body_rotation"]

    @property
    def target_pos(self) -> Buffer:
        """Drive position targets [worlds, dofs_per_world] (input)."""
        return self._buffers["target_pos"]

    @property
    def target_vel(self) -> Buffer:
        """Drive velocity targets [worlds, dofs_per_world] (input)."""
        return self._buffers["target_vel"]

    @property
    def joint_torque(self) -> Buffer:
        """Joint forces and torques [worlds, dofs_per_world] (input)."""
        return self._buffers["joint_torque"]

    def update_shape_material(self, link: int, slot: int = 0, *, friction=None, restitution=None,
                              world: Optional[int] = None) -> None:
        """Change one collider's friction or restitution before the next step. Omitted values persist.

        Slot zero selects the first collider on a link. Link -1 selects static geometry.
        A shared built-in static collider has one material for all worlds. Contact history of the
        edited collider is cleared; other contacts keep theirs.
        """
        self._check_open()
        if (not isinstance(link, (int, np.integer)) or not -1 <= link < self.links_per_world or
                not isinstance(slot, (int, np.integer)) or not 0 <= slot <= 0xffffffff):
            raise InvalidArgumentError("invalid link or collider slot")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for shape material")
        params = [ctypes.pointer(ctypes.c_float(v)) if v is not None else None for v in (friction, restitution)]
        native.check(native.lib.steel_sim_update_shape_material(
            self._handle, -1 if world is None else int(world), int(link), int(slot), *params))

    def set_iterations(self, iterations: int) -> None:
        """Change the position iteration count at the next step boundary, preserving state and history.

        Other solver settings are fixed when the solver is built; build a new ``Sim`` to change them.
        """
        self._check_open()
        if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or not 1 <= iterations <= 0xffffffff:
            raise InvalidArgumentError("iterations must be a positive 32-bit integer")
        native.check(native.lib.steel_sim_set_iterations(self._handle, int(iterations)))

    def update_link_frames(self, link: int, *, parent=None, child=None, world: Optional[int] = None) -> None:
        """Change a joint's parent or child attachment pose between steps, preserving joint state."""
        self._check_open()
        if not isinstance(link, (int, np.integer)) or not 0 <= link < self.links_per_world:
            raise InvalidArgumentError("invalid link")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for link frames")
        def frame(pose):
            if pose is None:
                return None
            value = native.Transform()
            value.position[:], value.rotation[:] = pose.position, pose.rotation
            return ctypes.pointer(value)
        native.check(native.lib.steel_sim_update_link_frames(
            self._handle, -1 if world is None else int(world), int(link), frame(parent), frame(child)))

    def update_joint_dof(self, dof: int, *, armature=None, stiffness=None, damping=None, effort=None,
                         friction=None, world: Optional[int] = None) -> None:
        """Change a DOF's rotor inertia, drive gains, drive effort bound or dry friction between steps.

        A selected world receives the update independently. Omitted values retain their current
        settings. A nonpositive or infinite effort removes the bound. A change that requires a
        different compiled response reports an error.
        """
        self._check_open()
        if not isinstance(dof, (int, np.integer)) or not 0 <= dof < self.dofs_per_world:
            raise InvalidArgumentError("invalid joint DOF")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for joint update")
        values = (armature, stiffness, damping, effort, friction)
        pointers = [ctypes.pointer(ctypes.c_float(v)) if v is not None else None for v in values]
        native.check(native.lib.steel_sim_update_joint_dof(
            self._handle, -1 if world is None else int(world), int(dof), *pointers))

    def set_body_inertia(self, link: int, *, mass: float, inertia, world: Optional[int] = None) -> None:
        """Set mass [kg] and the three principal moments [kg m²] about the link COM.

        The moments are along the link's compiled principal axes. The change applies to the next
        step. With no world index every replica receives it. State, controls, buffers and time persist.
        """
        self._check_open()
        moments = np.ascontiguousarray(inertia, dtype=np.float32)
        if moments.shape != (3,) or not isinstance(link, (int, np.integer)) or not 0 <= link < self.links_per_world:
            raise InvalidArgumentError("set_body_inertia requires a valid link and three principal moments")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for inertial update")
        native.check(native.lib.steel_sim_set_body_inertia(
            self._handle, -1 if world is None else int(world), int(link), float(mass),
            moments.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))

    def set_body_mass_properties(self, link: int, *, mass: Optional[float] = None, com=None, inertia=None,
                                 world: Optional[int] = None) -> None:
        """Set a link's mass [kg], centre of mass [m] and inertia tensor [kg m²] between steps.

        ``com`` (3,) is in the link frame the model was authored in, and ``inertia`` (3, 3) is the
        symmetric positive-definite tensor about the COM in that frame. Omitted values persist.
        As when loading a model with these values, the tensor's principal axes become the link's
        body frame: when they change, its joint frames and COM follow, and ``body_rotation`` keeps
        reporting the authored link frame. ``set_body_inertia`` instead sets moments along the
        current axes.
        With no world index every replica receives the change. Joint state, controls and time
        persist; contact warm starts of the edited worlds are cleared. With
        ``update_mass_matrix_interval`` > 1 the edited worlds refresh their mass factor at the
        next step; the other worlds keep their schedule.
        """
        self._check_open()
        if not isinstance(link, (int, np.integer)) or not 0 <= link < self.links_per_world:
            raise InvalidArgumentError("invalid link")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for inertial update")
        if mass is None and com is None and inertia is None:
            raise InvalidArgumentError("supply mass, com or inertia")
        arrays = []
        for value, shape, name in ((com, (3,), "com"), (inertia, (3, 3), "inertia")):
            array = None if value is None else np.ascontiguousarray(value, dtype=np.float32)
            if array is not None and array.shape != shape:
                raise InvalidArgumentError(f"{name} must have shape {shape}")
            arrays.append(array)
        pointers = [None if mass is None else ctypes.pointer(ctypes.c_float(mass))] + [
            None if array is None else array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for array in arrays]
        native.check(native.lib.steel_sim_set_body_mass_properties(
            self._handle, -1 if world is None else int(world), int(link), *pointers))

    def set_gravity(self, gravity, *, world: Optional[int] = None) -> None:
        """Set acceleration in m/s². Accepts xyz or [worlds, 3], or one xyz for a selected local world."""
        self._check_open()
        values = np.ascontiguousarray(gravity, dtype=np.float32)
        if world is not None:
            if values.shape != (3,) or not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds:
                raise InvalidArgumentError("a selected local world needs an xyz gravity vector and a valid world index")
            native.check(native.lib.steel_sim_set_gravity_at_world(
                self._handle, int(world), values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
            return
        elif values.shape not in ((3,), (self.worlds, 3)):
            raise InvalidArgumentError(f"gravity must have shape (3,) or ({self.worlds}, 3)")
        native.check(native.lib.steel_sim_set_world_gravity(
            self._handle, values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), values.size // 3))

    @property
    def body_wrench(self) -> Buffer:
        """World-frame force xyz and torque xyz at the COM, [worlds, links_per_world, 6].

        Loads add to joint torques and persist across steps. Write zeros to clear them.
        """
        self._check_open()
        if "body_wrench" not in self._buffers:
            self._buffers["body_wrench"] = Buffer(self, "body_wrench")
        return self._buffers["body_wrench"]

    def _info(self) -> native.SimInfo:
        info = native.SimInfo()
        native.check(native.lib.steel_sim_get_info(self._handle, ctypes.byref(info)))
        return info

    @property
    def time(self) -> float:
        """Simulated seconds since creation or the last full ``set_state``."""
        return float(self._info().time)

    @property
    def substep_count(self) -> int:
        """Substeps since creation or the last full ``set_state``."""
        return int(self._info().substep_count)

    # -- names and layout -------------------------------------------------
    @property
    def link_names(self) -> list[str]:
        """Link names in model-wide order ("" for unnamed links)."""
        return [l.name for l in self.links]

    @property
    def joint_names(self) -> list[str]:
        """Joint names in model-wide order (the joint attaching each link; "" when unnamed)."""
        return [l.joint_name for l in self.links]

    def _layout(self, name: Union[str, int]) -> LinkLayout:
        if isinstance(name, (int, np.integer)):
            if not 0 <= int(name) < len(self.links):
                raise KeyError(f"link index {name} is outside [0, {len(self.links)})")
            return self.links[int(name)]
        if name in self._by_joint:
            return self._by_joint[name]
        if name in self._by_link:
            return self._by_link[name]
        known = sorted(set(self._by_joint) | set(self._by_link))
        raise KeyError(f"no joint or link named {name!r}; known: {known}")

    def link_index(self, name: Union[str, int]) -> int:
        """Model-wide index of a link, by link name or by the name of its joint.
        Row ``link_index(n)`` of ``body_position[w]`` is that link's pose."""
        return self._layout(name).index

    joint_index = link_index  # a joint is the one attaching its link

    def dof_slice(self, name: Union[str, int]) -> slice:
        """Columns of ``joint_qd`` and of the inputs that belong to a joint."""
        return self._layout(name).dofs

    def coord_slice(self, name: Union[str, int]) -> slice:
        """Columns of ``joint_q`` that belong to a joint."""
        return self._layout(name).coords

    def joint(self, name: Union[str, int]) -> Joint:
        """Named zero-copy views of one joint's state and inputs (see ``Joint``)."""
        self._check_open()
        return Joint(self, self._layout(name))

    def set_targets(self, targets: Mapping[Union[str, int], Any], *, velocity: bool = False,
                    worlds: Worlds = None) -> None:
        """Write drive targets by joint name: ``{"elbow": 0.4, "shoulder": [...]}``.
        Values broadcast to [len(worlds), dofs of that joint] (for a one-dof
        joint, a 1-D array is one value per world); ``worlds`` limits
        the rows written (None = all). ``velocity`` writes ``target_vel``
        instead of ``target_pos``. A host write, like ``set_inputs``."""
        self.synchronize()
        name = "target_vel" if velocity else "target_pos"
        buffer = self._buffers[name]
        if not buffer.writable:
            raise InvalidArgumentError(
                "cannot write unified targets while bucket_inputs=True; write to sim.buckets[k] or set sim.bucket_inputs = False")
        native.check(native.lib.steel_sim_bind_device_input(self._handle, native.BUFFER[name], None, 0, 0))
        buffer = buffer._numpy
        rows = np.arange(self.worlds) if worlds is None else self._indices(worlds).astype(np.int64)
        for joint, value in targets.items():
            columns = self.dof_slice(joint)
            width = columns.stop - columns.start
            array = np.asarray(value, dtype=np.float32)
            if width == 1 and array.ndim == 1 and array.shape[0] == rows.size:
                array = array[:, None]  # one value per world for a one-dof joint
            try:
                buffer[rows, columns] = np.broadcast_to(array, (rows.size, width))
            except ValueError as error:
                raise InvalidArgumentError(f"{joint}: {error}") from None

    # -- world selections -------------------------------------------------
    def _mask(self, mask) -> Optional[np.ndarray]:
        """A world mask with an optional trailing global entry, or None for all."""
        if mask is None:
            return None
        flags = np.ascontiguousarray(np.asarray(mask).reshape(-1) != 0, dtype=np.uint8)
        if flags.shape[0] not in (self.worlds, self.worlds + 1):
            raise InvalidArgumentError(f"reset mask has {flags.shape[0]} entries, expected {self.worlds} or {self.worlds + 1}")
        return flags

    def _indices(self, worlds: Worlds) -> np.ndarray:
        """World indices (uint32) from None, a bool mask or an index sequence."""
        if worlds is None:
            return np.arange(self.worlds, dtype=np.uint32)
        if isinstance(worlds, (int, np.integer)):
            worlds = [int(worlds)]
        array = np.asarray(worlds).reshape(-1)
        if array.dtype == np.bool_:
            if array.shape[0] != self.worlds:
                raise InvalidArgumentError(f"world mask has {array.shape[0]} entries, expected {self.worlds}")
            return np.flatnonzero(array).astype(np.uint32)
        if array.size and not np.issubdtype(array.dtype, np.integer):
            raise InvalidArgumentError(f"worlds must be indices or a bool mask, not {array.dtype}")
        if array.size and (array.min() < 0 or array.max() >= self.worlds):
            raise InvalidArgumentError(f"world indices must be in [0, {self.worlds})")
        return np.ascontiguousarray(array, dtype=np.uint32)

    @staticmethod
    def _uint32_pointer(array: np.ndarray):
        return array.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

    def _source(self, value, rows: int, width: int, keep: list) -> native.Source:
        """Rows [rows, width] from numpy-like values (host) or an MLX array (GPU)."""
        source = native.Source()
        if _is_mlx(value):
            import mlx.core as mx

            array = mx.contiguous(mx.broadcast_to(value.astype(mx.float32), (rows, width)))
            mx.eval(array)
            mtl, offset, _, _ = _dlpack.metal_span(array)
            keep.append(array)
            source.mtl_buffer, source.byte_offset, source.count = mtl, offset, rows * width
            return source
        try:
            array = np.ascontiguousarray(np.broadcast_to(np.asarray(value, dtype=np.float32), (rows, width)))
        except ValueError as error:
            raise InvalidArgumentError(f"expected values broadcastable to ({rows}, {width}): {error}") from None
        keep.append(array)
        source.host = array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        source.count = array.size
        return source

    # -- stepping ---------------------------------------------------------
    def set_inputs(self, **inputs) -> list:
        """Write controls for the next step. numpy-like values are copied into
        the input buffer (one host memcpy). Evaluated MLX arrays are bound
        zero-copy: the next step copies them on the GPU, inside its own command
        buffer, straight from MLX's MTLBuffer. Returns objects that must stay
        alive until that step (``step`` handles this itself)."""
        self._check_open()
        keep = []
        for name, value in inputs.items():
            if name not in self.INPUTS:
                raise InvalidArgumentError(f"unknown input {name!r}; expected one of {self.INPUTS}")
            if value is None:
                continue
            buffer = getattr(self, name)
            if not buffer.writable:
                raise InvalidArgumentError(
                    f"cannot write unified {name} while bucket_inputs=True; write to sim.buckets[k] or set sim.bucket_inputs = False")
            if _is_mlx(value):
                import mlx.core as mx

                if value.dtype != mx.float32:
                    raise InvalidArgumentError(f"{name}: expected float32, got {value.dtype}")
                if tuple(value.shape) != buffer.shape:
                    raise InvalidArgumentError(f"{name}: expected shape {buffer.shape}, got {tuple(value.shape)}")
                mx.eval(value)
                mtl, offset, _, strides = _dlpack.metal_span(value)
                contiguous = tuple(stride // buffer._numpy.itemsize for stride in buffer._numpy.strides)
                if strides is not None and tuple(strides) != contiguous:
                    value = mx.contiguous(value)
                    mx.eval(value)
                    mtl, offset, _, _ = _dlpack.metal_span(value)
                native.check(native.lib.steel_sim_bind_device_input(self._handle, native.BUFFER[name], mtl,
                                                                   offset, buffer.nbytes))
                keep.append(value)
            else:
                # Queued steps read the input buffers when they execute.
                self.synchronize()
                # A host write replaces any MLX array bound earlier for this input.
                native.check(native.lib.steel_sim_bind_device_input(self._handle, native.BUFFER[name], None, 0, 0))
                array = np.asarray(value, dtype=np.float32)
                try:
                    np.copyto(buffer._numpy, np.broadcast_to(array, buffer.shape))
                except ValueError as error:
                    raise InvalidArgumentError(f"{name}: {error}") from None
        return keep

    def set_contact_refresh_substeps(self, substeps: int) -> None:
        """Set the serial collision producer's maximum substeps between refreshes."""
        self._check_open()
        if not isinstance(substeps, (int, np.integer)) or not 1 <= substeps <= 0xffffffff:
            raise InvalidArgumentError("contact refresh substeps must be a positive uint32")
        configure = getattr(native.lib, "steel_sim_set_contact_refresh_substeps", None)
        if configure is None:
            raise UnsupportedModelError("contact refresh settings require an updated SteelC library")
        native.check(configure(self._handle, int(substeps)))

    def step(self, substeps: Optional[int] = None, *, wait: bool = True, **inputs) -> None:
        """Advance every world by `substeps` (default: the Sim's) solver
        substeps of dt with controls held constant, in one GPU submission.
        Keyword inputs are applied first (see ``set_inputs``). Blocks until
        the GPU is done; then joint_q, joint_qd and the body poses hold the new
        state. A world failure is handled as ``on_failure`` says.

        ``wait=False`` submits the step and returns at once (pipelined
        submission, at most two steps queued; supported on the Metal backend
        only — raises ``UnsupportedModelError`` on CPU). Until ``synchronize()``
        the GPU owns the sim's memory: do not read outputs (numpy or MLX views) or
        write inputs in place. Pass per-step inputs as MLX arrays, which are
        copied inside the step; a numpy input synchronizes first. Every other
        Sim call synchronizes first, and failures surface there."""
        self._check_open()
        n = self.substeps if substeps is None else int(substeps)
        if n < 1:
            raise InvalidArgumentError("substeps must be at least 1")
        if not wait:
            if self.backend == "cpu":
                raise UnsupportedModelError("asynchronous stepping is only supported on the Metal backend")
            if self.solve_mode == "colored":
                raise UnsupportedModelError("asynchronous stepping is unavailable with the colored solver")
        if self.solve_mode == "colored" and self.contact_response == "propagation" and n > 32:
            raise InvalidArgumentError("colored solver requires 1–32 substeps")
        keep = self.set_inputs(**inputs)
        if wait:
            native.check(native.lib.steel_sim_step(self._handle, n))
            self._pending.clear()
        else:
            native.check(native.lib.steel_sim_step_async(self._handle, n))
            self._pending.append(keep)
        del keep

    def backward_tape(self, *, implicit_regularization=0.0):
        """Create a serial implicit endpoint tape using the simulation's contact geometry.

        Optional nonnegative regularization affects only the backward contact solve.
        """
        from .backward_tape import BackwardTape

        return BackwardTape(self, implicit_regularization=implicit_regularization)

    @property
    def serial_gpu_seconds(self) -> float:
        """GPU command duration for the last serial step, including pose publication."""
        self._check_open()
        elapsed = ctypes.c_double()
        native.check(
            native.lib.steel_sim_serial_gpu_time(self._handle, ctypes.byref(elapsed))
        )
        return elapsed.value

    def synchronize(self) -> None:
        """Wait for steps submitted with ``wait=False`` and raise their
        failures as ``step`` would. Returns at once when nothing is queued."""
        self._check_open()
        try:
            native.check(native.lib.steel_sim_synchronize(self._handle))
        finally:
            self._pending.clear()

    # -- reset and state --------------------------------------------------
    def reset(self, mask=None) -> None:
        """Put the masked worlds (bool/0-1 array of length `worlds`, numpy or
        MLX; None = all) back to their reset state now, without stepping:
        joint_q/joint_qd from their reset templates (creation, the last full
        ``set_state``, or ``set_reset_state``), all solver history cleared and
        failures dropped. Controls are not touched; time keeps counting."""
        self._check_open()
        flags = self._mask(mask)
        if flags is None:
            native.check(native.lib.steel_sim_reset(self._handle, None, 0))
        else:
            native.check(native.lib.steel_sim_reset(
                self._handle, flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), flags.shape[0]))

    def reset_history(self, mask=None) -> None:
        """Newton's ``SolverSteel.reset(state, world_mask)``: clear the solver
        history (warm starts, friction anchors, row impulses, ...) of the
        masked worlds and leave their state alone. A final optional mask entry
        selects the shared global history. Omitting the mask restarts the full solver cadence."""
        self._check_open()
        flags = self._mask(mask)
        pointer = None if flags is None else flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        native.check(native.lib.steel_sim_reset_history(self._handle, pointer, 0 if flags is None else flags.shape[0]))

    def _write(self, slot: int, joint_q, joint_qd, worlds: Worlds) -> None:
        self._check_open()
        indices = self._indices(worlds)
        if indices.size == 0:
            return
        keep: list = []
        if self.is_homogeneous:
            q = self._source(joint_q, indices.size, self.coords_per_world, keep)
            qd = None if joint_qd is None else self._source(joint_qd, indices.size, self.dofs_per_world, keep)
        else:
            def _flat_source(value, expected_count: int) -> native.Source:
                arr = np.ascontiguousarray(
                    np.asarray(np.array(value) if _is_mlx(value) else value, dtype=np.float32).reshape(-1))
                if arr.size != expected_count:
                    raise InvalidArgumentError(
                        f"expected {expected_count} flat float32 values for selected ragged worlds, got {arr.size}")
                keep.append(arr)
                src = native.Source()
                src.host = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                src.count = arr.size
                return src
            total_q = sum(int(self.world_q_start[w + 1] - self.world_q_start[w]) for w in indices)
            total_qd = sum(int(self.world_qd_start[w + 1] - self.world_qd_start[w]) for w in indices)
            q = _flat_source(joint_q, total_q)
            qd = None if joint_qd is None else _flat_source(joint_qd, total_qd)
        native.check(native.lib.steel_sim_write_state(
            self._handle, slot, self._uint32_pointer(indices), indices.size, ctypes.byref(q),
            None if qd is None else ctypes.byref(qd)))

    def set_state(self, joint_q, joint_qd=None, *, worlds: Worlds = None) -> None:
        """Write the state of chosen worlds; rows broadcast to [len(worlds), n].
        numpy values are copied from the host, MLX arrays on the GPU. Rows are
        validated (finite, unit quaternions) before anything is written.

        For floating roots, supply the body origin position in joint_q and
        the body's COM velocity in joint_qd. See :attr:`joint_qd`.

        With ``worlds`` (indices or a bool mask): writes those worlds' joint_q
        and joint_qd (None = zero velocity), clears their solver history and
        failures, and refreshes their body poses. Other worlds, time and the
        reset templates are untouched.

        Without ``worlds``: a full re-initialization. Every world gets the
        state, which also becomes every world's reset template; all history,
        failures, time and substep_count are cleared."""
        if worlds is not None:
            self._write(native.STATE_CURRENT, joint_q, joint_qd, worlds)
            return
        self._check_open()
        to_host = (lambda v: np.array(v)) if _is_mlx(joint_q) else (lambda v: v)
        q = np.ascontiguousarray(np.asarray(to_host(joint_q), dtype=np.float32).reshape(-1))
        qd = None if joint_qd is None else np.ascontiguousarray(
            np.asarray(np.array(joint_qd) if _is_mlx(joint_qd) else joint_qd, dtype=np.float32).reshape(-1))
        fp = ctypes.POINTER(ctypes.c_float)
        native.check(native.lib.steel_sim_set_state(
            self._handle, q.ctypes.data_as(fp), q.size,
            None if qd is None else qd.ctypes.data_as(fp), 0 if qd is None else qd.size))

    def set_reset_state(self, joint_q, joint_qd=None, *, worlds: Worlds = None) -> None:
        """Set the reset templates of chosen worlds (None = all), which ``reset``
        restores: per-world initial conditions, e.g. randomized. Same row
        rules as ``set_state``; the live state is not touched."""
        self._write(native.STATE_RESET, joint_q, joint_qd, worlds)

    # -- branching and snapshots ------------------------------------------
    def branch(self, source: int, targets: Worlds) -> None:
        """Copy the complete state of world `source` (joint_q, joint_qd and all
        solver history) to `targets` on the GPU. Under identical controls the
        targets then step bitwise as the source does. A target equal to the
        source is ignored; controls and reset templates are not copied. After
        per-world model edits (e.g. ``set_body_mass_properties``), a target whose
        mass properties differ from the source's refreshes its mass factor at the
        next step, and one whose link frames differ starts with cleared contact
        history; ``restore`` does the same against the snapshot's worlds. Other
        worlds are left alone."""
        self._check_open()
        indices = self._indices(targets)
        if not 0 <= int(source) < self.worlds:
            raise InvalidArgumentError(f"source world {source} is not in [0, {self.worlds})")
        native.check(native.lib.steel_sim_branch(self._handle, int(source), self._uint32_pointer(indices),
                                                 indices.size))

    def snapshot(self, worlds: Worlds = None) -> Snapshot:
        """Capture the complete state (what ``branch`` copies) of chosen worlds
        (None = all) into GPU memory."""
        self._check_open()
        handle = ctypes.c_void_p()
        if worlds is None:
            native.check(native.lib.steel_sim_snapshot(self._handle, None, 0, ctypes.byref(handle)))
        else:
            indices = self._indices(worlds)
            native.check(native.lib.steel_sim_snapshot(self._handle, self._uint32_pointer(indices), indices.size,
                                                       ctypes.byref(handle)))
        return Snapshot(self, handle)

    def restore(self, snapshot: Snapshot, worlds: Worlds = None) -> None:
        """Write a snapshot back: its i-th world into ``worlds[i]`` (None = the
        worlds it was taken from). A one-world snapshot may be restored into
        any number of worlds. A restored world replays bitwise what followed
        the capture. Time keeps counting."""
        self._check_open()
        if not isinstance(snapshot, Snapshot) or snapshot._sim is not self:
            raise InvalidArgumentError("the snapshot was not taken from this Sim")
        if worlds is None:
            native.check(native.lib.steel_sim_restore(self._handle, snapshot._handle, None, 0))
        else:
            indices = self._indices(worlds)
            native.check(native.lib.steel_sim_restore(self._handle, snapshot._handle, self._uint32_pointer(indices),
                                                      indices.size))

    # -- observables ------------------------------------------------------
    @property
    def contact_forces(self) -> np.ndarray:
        """Retained contact rows of the latest substep, as a structured array.

        Body IDs index the flattened world-major body array. Static sides use -1.
        Shape IDs follow the collision producer's shape table.
        Native serial collision uses -1 for unavailable shape IDs. The witness
        midpoint is in the simulation coordinates of its world before integration.
        The normal points from A to B and the force is on A.
        """
        self._check_open()
        count = ctypes.c_uint64()
        read = native.lib.steel_sim_get_contact_forces
        native.check(read(self._handle, None, 0, ctypes.byref(count)))
        rows = np.empty(count.value, dtype=np.dtype(native.ContactForce))
        if rows.size:
            native.check(read(self._handle, rows.ctypes.data_as(ctypes.POINTER(native.ContactForce)), rows.size,
                              ctypes.byref(count)))
        return rows

    def indexed_contact_forces(self, keys) -> np.ndarray:
        """World-space force on input side A for each (world, shape A, shape B, feature) key.

        Supply integer rows in the desired slot order. Missing and disabled contacts produce
        zero rows. The result has shape [slots, 6] with three trailing zero torque components.
        """
        self._check_open()
        ids = np.asarray(keys)
        if ids.ndim != 2 or ids.shape[1] != 4 or ids.dtype.kind not in "iu":
            raise InvalidArgumentError("contact keys must be integer rows [slots, 4]")
        if np.any(ids < -2147483648) or np.any(ids > 4294967295):
            raise InvalidArgumentError("contact keys must fit 32-bit identity words")
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        output = np.empty((len(ids), 6), dtype=np.float32)
        read = native.lib.steel_sim_get_indexed_contact_forces
        native.check(read(self._handle, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids),
                          output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
        return output

    @property
    def contact_f(self) -> np.ndarray:
        """Contact force in world axes followed by three zero torque components.

        Row order follows contact_forces. Pure contact couples are omitted.
        """
        rows = self.contact_forces
        return np.concatenate((rows["force"], rows["torque"]), axis=1)

    @property
    def body_parent_f(self) -> Buffer:
        """Incoming parent-joint wrenches of the latest substep [worlds, links_per_world, 6] (output).

        Newton's ``body_parent_f``: the wrench each link receives from its parent (or the world)
        through its joint. Force xyz [N] then torque xyz [N m] about the link's center of mass,
        world axes. It is the inverse dynamics of the solved motion less gravity, ``body_wrench``
        (except on kinematic links, as in Newton) and the solved contact forces on the link's
        subtree; drives, limits and joint torques act through the motion. A sleeping link keeps its
        last value. ``reset``, ``reset_history`` and ``set_state`` zero the affected worlds;
        ``branch`` and ``restore`` copy it with the rest of the state. Request it with
        ``observables="body_parent_f"`` (serial or colored immediate, without loop closures).
        """
        self._check_open()
        if "body_parent_f" not in self._buffers:
            raise InvalidArgumentError("body_parent_f was not requested at construction")
        return self._buffers["body_parent_f"]

    @property
    def body_awake(self) -> np.ndarray:
        """Snapshot of each body's wake state, shaped (worlds, links) or (total_bodies,) for ragged batches."""
        self._check_open()
        shape = (self.worlds, self.links_per_world) if self.is_homogeneous else (int(self.world_body_start[-1]),)
        awake = np.empty(shape, dtype=np.bool_)
        native.check(native.lib.steel_sim_get_body_awake(
            self._handle, awake.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), awake.size))
        return awake

    # -- failures ---------------------------------------------------------
    def _status(self) -> np.ndarray:
        status = np.zeros(self.worlds, np.uint8)
        native.check(native.lib.steel_sim_get_world_status(
            self._handle, status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), self.worlds))
        return status

    @property
    def failed(self) -> np.ndarray:
        """Bool mask [worlds]: worlds that failed and have not been restored
        (reset, set_state, branch or restore) since."""
        self._check_open()
        return (self._status() & native.WORLD_FAILED) != 0

    @property
    def last_step_failures(self) -> np.ndarray:
        """Bool mask [worlds]: worlds that failed during the last step (row
        capacity, contact pair capacity or non-finite state), including those
        ``on_failure="reset"`` has already reset."""
        self._check_open()
        bits = native.WORLD_LAST_CAPACITY | native.WORLD_LAST_NON_FINITE | native.WORLD_LAST_CONTACTS
        return (self._status() & bits) != 0

    @property
    def last_step_contact_failures(self) -> np.ndarray:
        """Bool mask [worlds]: worlds whose contacts were incomplete during the
        last step (more pairs than ``max_contact_pairs_per_world``; collision
        pipeline only). Their pairs were dropped in those substeps."""
        self._check_open()
        return (self._status() & native.WORLD_LAST_CONTACTS) != 0

    def memory_usage(self) -> dict[str, int]:
        """Live GPU memory and sparse-row occupancy for this simulation."""
        self._check_open()
        out = native.MemoryUsage()
        native.check(native.lib.steel_sim_memory_usage(self._handle, ctypes.byref(out)))
        return {
            "allocated_bytes": int(out.allocated_bytes),
            "recommended_max_bytes": int(out.recommended_max_bytes),
            "sparse_resident_bytes": int(out.sparse_resident_bytes),
            "sparse_virtual_bytes": int(out.sparse_virtual_bytes),
            "mapped_rows_per_world": int(out.mapped_rows_per_world),
            "max_rows_per_world": int(out.max_rows_per_world),
        }
