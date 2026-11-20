"""Batched simulation with zero-copy state and control buffers."""

from __future__ import annotations

import ctypes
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


class Buffer:
    """A float32 array owned by a Sim, in shared Metal memory: the solver's
    own state or control memory, not a copy.

    The memory and its address never change while the Sim is open; the
    contents change in place. Exports without copying:

    * ``numpy()``: an ndarray view of the CPU address (read-only for outputs).
    * ``mlx()``: an ``mlx.core`` array over the same MTLBuffer (DLPack, Metal).
    * ``__dlpack__``: any DLPack consumer that accepts Metal arrays.
    """

    def __init__(self, sim: "Sim", name: str):
        desc = native.BufferDesc()
        native.check(native.lib.steel_sim_get_buffer(sim._handle, native.BUFFER[name], ctypes.byref(desc)))
        self._sim = sim
        self.name = name
        self.shape = tuple(int(desc.shape[i]) for i in range(desc.ndim))
        self.dtype = np.float32
        self.writable = bool(desc.writable)
        self.nbytes = int(desc.byte_length)
        self.address = int(desc.data)  # CPU address of element 0
        self.mtl_buffer = int(desc.mtl_buffer)  # id<MTLBuffer>
        self.byte_offset = int(desc.byte_offset)  # of element 0 in mtl_buffer
        count = int(np.prod(self.shape))
        storage = (ctypes.c_float * max(count, 1)).from_address(self.address)
        storage._steel_owner = sim  # numpy views keep the Sim (and its memory) alive
        view = np.ctypeslib.as_array(storage)[:count].reshape(self.shape)
        view.flags.writeable = self.writable
        self._numpy = view
        self._mlx = None

    def __repr__(self) -> str:
        kind = "input" if self.writable else "output"
        return f"<steel_metal.Buffer {self.name} {kind} shape={self.shape} float32>"

    def numpy(self) -> np.ndarray:
        """Zero-copy ndarray view. Outputs are read-only views."""
        self._sim._check_open()
        return self._numpy

    def __array__(self, dtype=None, copy=None):
        if copy:
            return np.array(self._numpy, dtype=dtype, copy=True)
        return self._numpy if dtype is None else self._numpy.astype(dtype, copy=False)

    def mlx(self):
        """Zero-copy ``mlx.core.array`` over this buffer (``mx.from_dlpack(copy=False)``).

        The same array object is returned every time. Holding it here keeps
        MLX from donating this memory to the output of an operation."""
        self._sim._check_open()
        if self._mlx is None:
            import mlx.core as mx

            self._mlx = mx.from_dlpack(self, copy=False)
        return self._mlx

    def __dlpack_device__(self) -> tuple[int, int]:
        return (_dlpack.KDL_METAL, 0)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        self._sim._check_open()
        if copy:
            raise BufferError("steel_metal buffers export without copying only")
        cpu = dl_device is not None and tuple(dl_device)[0] == _dlpack.KDL_CPU
        if dl_device is not None and not cpu and tuple(dl_device) != (_dlpack.KDL_METAL, 0):
            raise BufferError(f"cannot export to DLPack device {dl_device}")
        versioned = max_version is not None and max_version[0] >= 1
        if cpu:  # unified memory: the same bytes through their CPU address
            return _dlpack.export_capsule(data=self.address, device=(_dlpack.KDL_CPU, 0), shape=self.shape,
                                          owner=self._sim, versioned=versioned, read_only=not self.writable)
        return _dlpack.export_capsule(data=self.mtl_buffer, device=(_dlpack.KDL_METAL, 0), shape=self.shape,
                                      byte_offset=self.byte_offset, owner=self._sim, versioned=versioned,
                                      read_only=not self.writable)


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
    ``solve_mode="colored"`` runs independent contacts together and batches compatible worlds. Both use the
    same synchronous control and pose buffers: ``step(n)`` holds inputs across
    all n substeps, and ``step(1)`` exposes the state for the next control update.
    See Documentation/PythonAPI.md for colored mode's feature limits.

    Serial solver configuration (Newton's names, Documentation/Modes.md):
    ``contact_response`` "immediate" or "propagation", ``preset`` "default" or
    "newton" (``SteelOptions.newtonSteel``). ``on_failure`` is what a step does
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
    resident loop: tori, convex hulls, several posed colliders per link,
    groups, filters; ``max_contact_pairs_per_world`` bounds each world's
    contact pairs, and a world over it fails alone, as ``on_failure`` says).

    Joints and links are addressed by name: ``joint("elbow")``,
    ``joint_index``, ``dof_slice``, ``coord_slice``, ``set_targets``; ``links``
    lists the layout of every link.
    """

    OUTPUTS = ("joint_q", "joint_qd", "body_position", "body_rotation")
    INPUTS = native.INPUTS

    def __init__(self, model: Model, worlds: int, *, dt: float = 1.0 / 240.0, substeps: int = 1,
                 iterations: int = 12, velocity_iterations: int = 0,
                 contact_response: Optional[str] = None, preset: str = "default", on_failure: str = "raise",
                 max_rows_per_world: int = 64, max_contact_pairs_per_world: int = 16,
                 world_parameters: Optional[WorldParameters] = None, contacts: str = "auto",
                 solve_mode: Optional[str] = None, friction_law: str = "preset", nesterov: Optional[bool] = None,
                 propagation_same_articulation_rows: Optional[bool] = None, bilateral_preelimination: Optional[bool] = None,
                 bilateral_include_mimics: Optional[bool] = None, sleeping: Optional[bool] = None, sleep_steps: Optional[int] = None,
                 sleep_linear_speed: Optional[float] = None, sleep_angular_speed: Optional[float] = None,
                 sleep_quiet_time: Optional[float] = None,
                 contact_regularization: Optional[float] = None, observables=()):
        if contact_response is None:
            contact_response = "scene" if preset == "scene" else "auto"
        for name, value, table in (("contact_response", contact_response, native.CONTACT_RESPONSE),
                                   ("contacts", contacts, native.CONTACTS),
                                   ("friction_law", friction_law, native.FRICTION_LAW),
                                   ("preset", preset, native.PRESET), ("on_failure", on_failure, native.FAILURE_POLICY)):
            if value not in table:
                raise InvalidArgumentError(f"{name} must be one of {sorted(table)}, not {value!r}")
        if solve_mode is None:
            solve_mode = getattr(model, "preferred_solve_mode", "serial") if preset == "scene" else "serial"
        if solve_mode not in ("serial", "colored"):
            raise InvalidArgumentError("solve_mode must be 'serial' or 'colored'")
        create = native.lib.steel_sim_create
        if solve_mode == "colored":
            create = getattr(native.lib, "steel_sim_create_colored", None)
            if create is None:
                raise NotAvailableError("Rebuild SteelC for colored simulations")
            if not 1 <= substeps <= 32:
                raise InvalidArgumentError("colored solver requires 1–32 substeps")
        if int(substeps) < 1:
            raise InvalidArgumentError("substeps must be at least 1")
        if worlds < 1:
            raise InvalidArgumentError("worlds must be at least 1")
        self._handle = None
        desc = native.SimDesc()
        native.lib.steel_sim_desc_init(ctypes.byref(desc))
        desc.worlds = int(worlds)
        if sleep_steps is not None and not 1 <= sleep_steps <= 0xffffffff:
            raise InvalidArgumentError("sleep_steps must be in [1, 4294967295]")
        if sleep_quiet_time is not None:
            if not np.isfinite(sleep_quiet_time) or sleep_quiet_time < 0 or sleep_steps is not None:
                raise InvalidArgumentError("sleep_quiet_time requires nonnegative seconds and no sleep_steps override")
            desc.sleep_quiet_time = sleep_quiet_time
        if contact_regularization is not None:
            if not np.isfinite(contact_regularization) or contact_regularization < 0:
                raise InvalidArgumentError("contact_regularization must be finite and nonnegative")
            desc.contact_regularization = contact_regularization
        names = {observables} if isinstance(observables, str) else set(observables)
        unknown = names - {"contact_f", "body_parent_f", "body_awake"}
        if unknown:
            raise InvalidArgumentError(f"unknown observables: {sorted(unknown)}")
        desc.observables = int("contact_f" in names) | (int("body_parent_f" in names) << 1)
        desc.friction_law = native.FRICTION_LAW[friction_law]
        for name, value in (("nesterov", nesterov), ("propagation_same_articulation_rows", propagation_same_articulation_rows),
                            ("bilateral_preelimination", bilateral_preelimination), ("bilateral_include_mimics", bilateral_include_mimics),
                            ("sleeping", sleeping), ("sleep_linear_speed", sleep_linear_speed), ("sleep_angular_speed", sleep_angular_speed)):
            if value is not None:
                setattr(desc, name, value)
        if sleep_steps is not None:
            desc.sleep_steps = sleep_steps
        desc.dt = float(dt)
        desc.contact_response = native.CONTACT_RESPONSE[contact_response]
        desc.options_preset = native.PRESET[preset]
        desc.failure_policy = native.FAILURE_POLICY[on_failure]
        desc.contacts = native.CONTACTS[contacts]
        desc.iterations = int(iterations)
        desc.velocity_iterations = int(velocity_iterations)
        desc.max_rows_per_world = int(max_rows_per_world)
        desc.max_contact_pairs_per_world = int(max_contact_pairs_per_world)
        keep = []  # parameter arrays stay alive until the sim is created
        if world_parameters is not None:
            links = model.link_count
            for name, width in (("link_mass_scale", links), ("link_friction", links),
                                ("drive_gain_scale", model_dofs(model))):
                values = getattr(world_parameters, name)
                if values is None:
                    continue
                array = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
                if array.shape != (int(worlds), width):
                    raise InvalidArgumentError(f"{name} has shape {array.shape}, expected ({int(worlds)}, {width})")
                keep.append(array)
                setattr(desc, name, array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        model_handle = model._build()
        try:
            handle = ctypes.c_void_p()
            native.check(create(model_handle, ctypes.byref(desc), ctypes.byref(handle)))
        finally:
            model._release(model_handle)
        self._handle = handle
        mimic_rows, loop_closures = ctypes.c_uint32(), ctypes.c_uint32()
        native.check(native.lib.steel_sim_constraint_counts(self._handle, ctypes.byref(mimic_rows), ctypes.byref(loop_closures)))
        self.mimic_rows, self.loop_closures = mimic_rows.value, loop_closures.value
        self.solve_mode = solve_mode
        self._pending: list = []  # MLX inputs of queued (wait=False) steps
        self.model = model  # what each world contains (the viewer draws its links)
        self.world_parameters = world_parameters
        self.substeps = int(substeps)
        self.preset, self.on_failure = preset, on_failure
        info = self._info()
        self.contact_response = {0: "immediate", 1: "propagation"}[info.contact_response]
        self.worlds = int(info.worlds)
        self.coords_per_world = int(info.coords_per_world)
        self.dofs_per_world = int(info.dofs_per_world)
        self.links_per_world = int(info.links_per_world)
        self.dt = float(info.dt)
        self.shapes_per_world = int(info.shapes_per_world)
        self.contact_pipeline = native.CONTACT_NAMES[int(info.contact_pipeline)]
        self._buffers = {name: Buffer(self, name) for name in self.OUTPUTS + self.INPUTS}
        layouts = []
        for index in range(self.links_per_world):
            out = native.LinkInfo()
            native.check(native.lib.steel_sim_get_link_info(self._handle, index, ctypes.byref(out)))
            layouts.append(LinkLayout._from(index, out))
        self.links: list[LinkLayout] = layouts
        self._by_joint = {l.joint_name: l for l in layouts if l.joint_name}
        self._by_link = {l.name: l for l in layouts if l.name}

    # -- lifetime ---------------------------------------------------------
    def close(self) -> None:
        """Release the simulator. Views exported earlier keep the memory alive."""
        self._closed = True

    def _check_open(self) -> None:
        if getattr(self, "_closed", False):
            raise InvalidArgumentError("Sim is closed")

    def __enter__(self) -> "Sim":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle:
            native.lib.steel_sim_destroy(handle)
            self._handle = None

    # -- buffers ----------------------------------------------------------
    @property
    def joint_q(self) -> Buffer:
        """Joint coordinates [worlds, coords_per_world] (output)."""
        return self._buffers["joint_q"]

    @property
    def joint_qd(self) -> Buffer:
        """Joint velocities [worlds, dofs_per_world] (output)."""
        return self._buffers["joint_qd"]

    @property
    def body_position(self) -> Buffer:
        """[worlds, links, 4]: each link's body origin in the world frame (w is 0);
        the forward kinematics of joint_q (output)."""
        return self._buffers["body_position"]

    @property
    def body_rotation(self) -> Buffer:
        """[worlds, links, 4]: each link's orientation as a unit quaternion (x, y, z, w) (output)."""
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
        native.check(native.lib.steel_sim_bind_device_input(self._handle, native.BUFFER[name], None, 0, 0))
        buffer = self._buffers[name]._numpy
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
        """A uint8 mask of length worlds, or None for all."""
        if mask is None:
            return None
        flags = np.ascontiguousarray(np.asarray(mask).reshape(-1) != 0, dtype=np.uint8)
        if flags.shape[0] != self.worlds:
            raise InvalidArgumentError(f"reset mask has {flags.shape[0]} entries, expected {self.worlds}")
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
            buffer = self._buffers[name]
            if _is_mlx(value):
                import mlx.core as mx

                if value.dtype != mx.float32:
                    raise InvalidArgumentError(f"{name}: expected float32, got {value.dtype}")
                if tuple(value.shape) != buffer.shape:
                    raise InvalidArgumentError(f"{name}: expected shape {buffer.shape}, got {tuple(value.shape)}")
                mx.eval(value)
                mtl, offset, _, strides = _dlpack.metal_span(value)
                contiguous = (buffer.shape[1], 1)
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

    def step(self, substeps: Optional[int] = None, *, wait: bool = True, **inputs) -> None:
        """Advance every world by `substeps` (default: the Sim's) solver
        substeps of dt with controls held constant, in one GPU submission.
        Keyword inputs are applied first (see ``set_inputs``). Blocks until
        the GPU is done; then joint_q, joint_qd and the body poses hold the new
        state. A world failure is handled as ``on_failure`` says.

        ``wait=False`` submits the step and returns at once (pipelined
        submission, at most two steps queued). Until ``synchronize()`` the GPU
        owns the sim's memory: do not read outputs (numpy or MLX views) or
        write inputs in place. Pass per-step inputs as MLX arrays, which are
        copied inside the step; a numpy input synchronizes first. Every other
        Sim call synchronizes first, and failures surface there."""
        self._check_open()
        n = self.substeps if substeps is None else int(substeps)
        if n < 1:
            raise InvalidArgumentError("substeps must be at least 1")
        if self.solve_mode == "colored":
            if not wait:
                raise UnsupportedModelError("asynchronous stepping is unavailable with the colored solver")
            if n > 32:
                raise InvalidArgumentError("colored solver requires 1–32 substeps")
        keep = self.set_inputs(**inputs)
        if wait:
            native.check(native.lib.steel_sim_step(self._handle, n))
            self._pending.clear()
        else:
            native.check(native.lib.steel_sim_step_async(self._handle, n))
            self._pending.extend(keep)
        del keep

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

    def update_mimic(self, row: int, *, offset=None, scale=None, enabled=None) -> None:
        """Edit a scalar mimic row in every replica. Omitted fields retain their values."""
        self._check_open()
        if not 0 <= row < self.mimic_rows:
            raise InvalidArgumentError("mimic row index is out of range")
        def scalar(value):
            return None if value is None else ctypes.byref(ctypes.c_float(value))
        native.check(native.lib.steel_sim_update_mimic(
            self._handle, row, scalar(offset), scalar(scale), -1 if enabled is None else int(enabled)))

    def update_loop_closure(self, index: int, *, enabled=None, parent_anchor=None, child_anchor=None,
                            parent_hinge_axis=None, child_hinge_axis=None, rest_rotation=None) -> None:
        """Edit a loop in every replica. Endpoint vectors use authored body frames, or world axes for a
        world parent. A weld's xyzw rest rotation maps its child body frame into its parent body frame."""
        self._check_open()
        if not 0 <= index < self.loop_closures:
            raise InvalidArgumentError("loop closure index is out of range")
        def vector(value, length):
            if value is None:
                return None
            a = np.asarray(value, dtype=np.float32)
            if a.shape != (length,):
                raise InvalidArgumentError(f"expected a vector of length {length}")
            return (ctypes.c_float * length)(*a)
        native.check(native.lib.steel_sim_update_loop_closure(
            self._handle, index, -1 if enabled is None else int(enabled), vector(parent_anchor, 3),
            vector(child_anchor, 3), vector(parent_hinge_axis, 3), vector(child_hinge_axis, 3),
            vector(rest_rotation, 4)))

    def reset_history(self, mask=None) -> None:
        """Newton's ``SolverSteel.reset(state, world_mask)``: clear the solver
        history (warm starts, friction anchors, row impulses, ...) of the
        masked worlds and leave their state alone."""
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
        q = self._source(joint_q, indices.size, self.coords_per_world, keep)
        qd = None if joint_qd is None else self._source(joint_qd, indices.size, self.dofs_per_world, keep)
        native.check(native.lib.steel_sim_write_state(
            self._handle, slot, self._uint32_pointer(indices), indices.size, ctypes.byref(q),
            None if qd is None else ctypes.byref(qd)))

    def set_state(self, joint_q, joint_qd=None, *, worlds: Worlds = None) -> None:
        """Write the state of chosen worlds; rows broadcast to [len(worlds), n].
        numpy values are copied from the host, MLX arrays on the GPU. Rows are
        validated (finite, unit quaternions) before anything is written.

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
        source is ignored; controls and reset templates are not copied."""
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

    @property
    def contact_f(self) -> np.ndarray:
        """Contact force in world axes followed by three zero torque components.

        Row order follows contact_forces. Pure contact couples are omitted.
        """
        rows = self.contact_forces
        return np.concatenate((rows["force"], rows["torque"]), axis=1)

    @property
    def body_parent_f(self) -> np.ndarray:
        """Joint reaction from the final solve, shaped (worlds, links, 6).

        Force and torque use world axes. Torque is about the body's COM at the
        start of the substep. Sleeping bodies retain their last solved reaction.
        """
        self._check_open()
        output = np.empty((self.worlds, self.links_per_world, 6), dtype=np.float32)
        native.check(native.lib.steel_sim_get_body_parent_forces(
            self._handle, output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), output.size))
        return output

    @property
    def body_awake(self) -> np.ndarray:
        """Snapshot of each body's wake state, shaped (worlds, links)."""
        self._check_open()
        awake = np.empty((self.worlds, self.links_per_world), dtype=np.bool_)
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
