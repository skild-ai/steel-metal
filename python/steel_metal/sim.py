"""Batched simulation with zero-copy state and control buffers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from . import _dlpack, _native as native
from .errors import InvalidArgumentError, NotAvailableError, UnsupportedModelError
from .model import Model, _torsion_radius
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
                 articulation_constraint_max: Optional[int] = None, free_body_constraint_max: Optional[int] = None,
                 propagation_constraint_max: Optional[int] = None, row_watermark: bool = False,
                 warn_constraint_overflow: Optional[bool] = None,
                 world_parameters: Optional[WorldParameters] = None, contacts: str = "auto",
                 solve_mode: Optional[str] = None, friction_law: str = "preset", nesterov: Optional[bool] = None,
                 propagation_same_articulation_rows: Optional[bool] = None, bilateral_preelimination: Optional[bool] = None,
                 bilateral_include_mimics: Optional[bool] = None, sleeping: Optional[bool] = None, sleep_steps: Optional[int] = None,
                 sleep_linear_speed: Optional[float] = None, sleep_angular_speed: Optional[float] = None,
                 sleep_quiet_time: Optional[float] = None,
                 free_rigid_torsional_friction: Optional[float] = None, free_rigid_rolling_friction: Optional[float] = None,
                 contact_compliance: Optional[bool] = None,
                 contact_warmstart: Optional[bool] = None, contact_warmstart_decay: Optional[float] = None,
                 friction_anchor_beta: Optional[float] = None, contact_friction_position_iterations: Optional[int] = None,
                 contact_friction_gap_max: Optional[float] = None, contact_gap_gate: Optional[float] = None,
                 sleep_skip_constraints: Optional[bool] = None, joint_limit_activation_gap: Optional[float] = None,
                 fuse_joint_velocity_limits: Optional[bool] = None, row_schedule: Optional[str] = None, propagation_color_order: Optional[str] = None,
                 speculative_contact_gap_max: Optional[float] = None,
                 contact_matching: Optional[str] = None, contact_matching_pos_threshold: Optional[float] = None,
                 contact_matching_normal_dot_threshold: Optional[float] = None, contact_matching_body_frame: Optional[bool] = None,
                 body_pair_reduction: Optional[bool] = None, body_pair_cell_size: Optional[float] = None,
                 reduce_heightfield_contacts: Optional[bool] = None, deterministic: Optional[str] = None, update_mass_matrix_interval: Optional[int] = None, contact_regularization: Optional[float] = None, observables=()):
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
        if contact_gap_gate is not None and (not np.isfinite(contact_gap_gate) or contact_gap_gate < 0):
            raise InvalidArgumentError("contact_gap_gate must be finite and nonnegative")
        schedules = {"interleaved": 0, "contact_then_internal": 1, "phased": 2}
        color_orders = {"contact": 0, "longest_first": 1, "rotating": 2}
        if row_schedule is not None and row_schedule not in schedules:
            raise InvalidArgumentError(f"unknown row_schedule: {row_schedule}")
        if propagation_color_order is not None and propagation_color_order not in color_orders:
            raise InvalidArgumentError(f"unknown propagation_color_order: {propagation_color_order}")
        if joint_limit_activation_gap is not None and not joint_limit_activation_gap >= 0:
            raise InvalidArgumentError("joint_limit_activation_gap must be nonnegative")
        if update_mass_matrix_interval is not None and not (isinstance(update_mass_matrix_interval, int) and 1 <= update_mass_matrix_interval < 2**31):
            raise InvalidArgumentError("update_mass_matrix_interval requires a positive 32-bit integer")
        modes = {"not_guaranteed": 0, "run_to_run": 1}
        if deterministic is not None and deterministic not in modes:
            raise InvalidArgumentError("deterministic must be 'not_guaranteed' or 'run_to_run'")
        matching_modes = {"disabled": 0, "latest": 1, "sticky": 2}
        if speculative_contact_gap_max is not None and not (np.isfinite(speculative_contact_gap_max) and speculative_contact_gap_max >= 0):
            raise InvalidArgumentError("speculative_contact_gap_max must be finite and nonnegative")
        if contact_matching is not None and contact_matching not in matching_modes:
            raise InvalidArgumentError("contact_matching must be 'disabled', 'latest' or 'sticky'")
        if contact_matching_pos_threshold is not None:
            position = ctypes.c_float(contact_matching_pos_threshold).value
            if not np.isfinite(position) or position < 0 or (position == 0 and contact_matching_pos_threshold != 0):
                raise InvalidArgumentError("contact_matching_pos_threshold must be a representable nonnegative float")
        if contact_matching_normal_dot_threshold is not None and not (-1 <= contact_matching_normal_dot_threshold <= 1):
            raise InvalidArgumentError("contact_matching_normal_dot_threshold must lie in [-1, 1]")
        if contact_matching == "sticky" and body_pair_reduction:
            raise InvalidArgumentError("sticky contact matching is incompatible with body-pair reduction")
        if body_pair_cell_size is not None and not (np.isfinite(body_pair_cell_size) and body_pair_cell_size > 0):
            raise InvalidArgumentError("body_pair_cell_size must be finite and positive")
        override_values = {
            "body_pair_reduction": body_pair_reduction, "body_pair_cell_size": body_pair_cell_size,
            "reduce_heightfield_contacts": reduce_heightfield_contacts, "speculative_contact_gap_max": speculative_contact_gap_max,
            "contact_matching": matching_modes.get(contact_matching), "contact_matching_body_frame": contact_matching_body_frame,
            "contact_matching_pos_threshold": contact_matching_pos_threshold, "contact_matching_normal_dot_threshold": contact_matching_normal_dot_threshold,
            "deterministic": modes.get(deterministic),
            "update_mass_matrix_interval": update_mass_matrix_interval,
            "row_schedule": schedules.get(row_schedule), "propagation_color_order": color_orders.get(propagation_color_order),
            "joint_limit_activation_gap": joint_limit_activation_gap, "fuse_joint_velocity_limits": fuse_joint_velocity_limits,
            "contact_gap_gate": contact_gap_gate, "sleep_skip_constraints": sleep_skip_constraints,
            "free_rigid_torsional_friction": free_rigid_torsional_friction,
            "free_rigid_rolling_friction": free_rigid_rolling_friction,
            "contact_compliance": contact_compliance,
            "contact_warmstart": contact_warmstart, "contact_warmstart_decay": contact_warmstart_decay,
            "friction_anchor_beta": friction_anchor_beta, "contact_friction_position_iterations": contact_friction_position_iterations,
            "contact_friction_gap_max": contact_friction_gap_max,
        }
        overrides = None
        if any(value is not None for value in override_values.values()):
            if not hasattr(native.lib, "steel_sim_create_with_options"):
                raise NotAvailableError("Rebuild SteelC to use solver overrides")
            overrides = native.SolverOverrides()
            native.lib.steel_solver_overrides_init(ctypes.byref(overrides))
            for name, value in override_values.items():
                if value is not None:
                    if name in ("friction_anchor_beta", "contact_warmstart_decay", "free_rigid_torsional_friction", "free_rigid_rolling_friction") and (not np.isfinite(value) or value < 0):
                        raise InvalidArgumentError(f"{name} must be finite and nonnegative")
                    if name == "contact_friction_gap_max" and np.isnan(value):
                        raise InvalidArgumentError(f"{name} must not be NaN")
                    if name == "contact_friction_position_iterations" and (int(value) != value or not -1 <= value <= 2147483647):
                        raise InvalidArgumentError(f"{name} must be -1 or a nonnegative 32-bit integer")
                    setattr(overrides, name, value)
        limits = None
        warning = True if warn_constraint_overflow is None else bool(warn_constraint_overflow)
        warning_flag = int(warning)
        if warn_constraint_overflow is None and hasattr(native.lib, "steel_sim_get_warn_constraint_overflow"):
            warning_flag = 0xffffffff  # Inherit the scene or preset when overriding row budgets.
        capacities = (articulation_constraint_max, free_body_constraint_max, propagation_constraint_max)
        if row_watermark and all(value is None for value in capacities):
            raise InvalidArgumentError("row_watermark requires a per-family row budget "
                                       "(articulation_, free_body_ or propagation_constraint_max)")
        if any(value is not None for value in capacities):
            if not hasattr(native.lib, "steel_sim_create_with_constraint_limits"):
                raise NotAvailableError("Rebuild SteelC to use per-family constraint budgets")
            for value in capacities:
                if value is not None and (not isinstance(value, (int, np.integer)) or not 1 <= value <= 65535):
                    raise InvalidArgumentError("constraint row budgets must be positive integers in the packed row range")
            limits = native.ConstraintLimits(ctypes.sizeof(native.ConstraintLimits),
                32 if articulation_constraint_max is None else articulation_constraint_max,
                512 if free_body_constraint_max is None else free_body_constraint_max,
                0 if propagation_constraint_max is None else propagation_constraint_max, bool(row_watermark), warning_flag)
        elif warn_constraint_overflow is not None:
            native.require_symbol("steel_sim_set_warn_constraint_overflow")
        self._warn_constraint_overflow = warning
        model_handle = model._build()
        try:
            handle = ctypes.c_void_p()
            if limits is not None:
                native.check(native.lib.steel_sim_create_with_constraint_limits(model_handle, ctypes.byref(desc),
                    int(solve_mode == "colored"), None if overrides is None else ctypes.byref(overrides),
                    ctypes.byref(limits), ctypes.byref(handle)))
            elif overrides is None:
                native.check(create(model_handle, ctypes.byref(desc), ctypes.byref(handle)))
            else:
                native.check(native.lib.steel_sim_create_with_options(model_handle, ctypes.byref(desc), int(solve_mode == "colored"),
                                                                      ctypes.byref(overrides), ctypes.byref(handle)))
        finally:
            model._release(model_handle)
        self._handle = handle
        if limits is None and warn_constraint_overflow is not None:
            self.warn_constraint_overflow = warning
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
        if world_parameters is not None and world_parameters.gravity is not None:
            self.set_gravity(world_parameters.gravity)
        self.coords_per_world = int(info.coords_per_world)
        self.dofs_per_world = int(info.dofs_per_world)
        self.links_per_world = int(info.links_per_world)
        self.dt = float(info.dt)
        self.shapes_per_world = int(info.shapes_per_world)
        self.contact_pipeline = native.CONTACT_NAMES[int(info.contact_pipeline)]
        self._buffers = {name: Buffer(self, name) for name in self.OUTPUTS + self.INPUTS if name != "body_wrench"}
        layouts = []
        for index in range(self.links_per_world):
            out = native.LinkInfo()
            native.check(native.lib.steel_sim_get_link_info(self._handle, index, ctypes.byref(out)))
            layouts.append(LinkLayout._from(index, out))
        self.links: list[LinkLayout] = layouts
        self._by_joint = {l.joint_name: l for l in layouts if l.joint_name}
        self._by_link = {l.name: l for l in layouts if l.name}

    @property
    def warn_constraint_overflow(self) -> bool:
        self._check_open()
        read = getattr(native.lib, "steel_sim_get_warn_constraint_overflow", None)
        if read is None:
            return self._warn_constraint_overflow
        value = ctypes.c_uint32()
        native.check(read(self._handle, ctypes.byref(value)))
        return bool(value.value)

    @warn_constraint_overflow.setter
    def warn_constraint_overflow(self, enabled: bool) -> None:
        self._check_open()
        native.check(native.lib.steel_sim_set_warn_constraint_overflow(self._handle, int(bool(enabled))))
        self._warn_constraint_overflow = bool(enabled)

    @property
    def constraint_overflow(self) -> np.ndarray:
        """Sticky world flags, followed by the global contact-overflow flag."""
        self._check_open()
        flags = (ctypes.c_uint32 * (self.worlds + 1))()
        native.check(native.lib.steel_sim_constraint_overflow(self._handle, flags, len(flags)))
        return np.asarray(flags, dtype=bool)

    def snapshot_constraint_status(self) -> None:
        """Capture status after the steps submitted so far."""
        self._check_open()
        native.check(native.lib.steel_sim_snapshot_constraint_status(self._handle))

    def check_constraint_capacity(self, *, snapshot: bool = False) -> None:
        """Raise if a selected world or the global slot lost contact or constraint rows."""
        self._check_open()
        native.check(native.lib.steel_sim_check_constraint_capacity(self._handle, int(snapshot)))

    def constraint_row_watermarks(self) -> dict[str, int]:
        """Read retained, requested, dropped and overflow counts accumulated since construction."""
        self._check_open()
        marks = (ctypes.c_uint32 * 16)()
        native.check(native.lib.steel_sim_constraint_watermarks(self._handle, marks, len(marks)))
        labels = ("high_water", "raw_high_water", "dropped_contact_rows_high_water",
                  "overflow_excess_high_water", "overflow_world_steps")
        result = {f"{family}_{label}": marks[5 * i + j]
                  for i, family in enumerate(("articulation", "free_body", "propagation"))
                  for j, label in enumerate(labels)}
        result["contact_high_water"] = marks[15]
        return result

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

    def update_shape_geometry(self, link: int, slot: int = 0, *, pose=None, source=None, gap=None,
                              margin=None, world: Optional[int] = None) -> None:
        """Set an owner-local Pose or copy geometry from an authored (link, slot) in the same replica.

        Link -1 selects a static collider. A source supplies its current shape type and dimensions
        while the destination keeps its material, ownership and filters. A shared serial static
        collider must be updated in all worlds. Terrain variants require matching leaf counts.
        A gap admits separated witnesses without shifting the support surface. A margin shifts the
        support surface outward. Both distances are per collider, in metres.
        """
        self._check_open()
        def valid_index(value, low, high):
            return isinstance(value, (int, np.integer)) and low <= value < high
        if not valid_index(link, -1, self.links_per_world) or not valid_index(slot, 0, 2**32):
            raise InvalidArgumentError("invalid destination collider")
        if world is not None and not valid_index(world, 0, self.worlds):
            raise InvalidArgumentError("invalid geometry world")
        donor, member = -2, 0
        if source is not None:
            if (not isinstance(source, (tuple, list)) or len(source) != 2 or
                    not valid_index(source[0], -1, self.links_per_world) or not valid_index(source[1], 0, 2**32)):
                raise InvalidArgumentError("source must be a (link, collider slot) pair")
            donor, member = source
        frame = None
        if pose is not None:
            position, rotation = np.asarray(pose.position), np.asarray(pose.rotation)
            if (position.shape != (3,) or rotation.shape != (4,) or not np.isfinite(position).all()
                    or not np.isfinite(rotation).all() or np.linalg.norm(rotation) < 1e-6):
                raise InvalidArgumentError("shape pose requires a finite position and nonzero rotation")
            frame = native.Transform()
            frame.position[:], frame.rotation[:] = position, rotation
        args = (self._handle, -1 if world is None else int(world), int(link), int(slot),
                ctypes.byref(frame) if frame is not None else None, int(donor), int(member))
        if gap is None and margin is None:
            native.check(native.require_symbol("steel_sim_update_shape_geometry")(*args))
            return
        distances = []
        for value in (gap, margin):
            if value is not None and not np.isfinite(value):
                raise InvalidArgumentError("shape gap and margin must be finite")
            distances.append(None if value is None else ctypes.byref(ctypes.c_float(value)))
        native.check(native.require_symbol("steel_sim_update_shape_geometry_properties")(*args, *distances))

    def update_shape_material(self, link: int, slot: int = 0, *, friction=None, restitution=None,
                              adhesion=None, torsional_friction=None, rolling_friction=None,
                              contact_dimension=None, min_torsional_patch_radius=None, world: Optional[int] = None) -> None:
        """Change one collider's material before the next step. Omitted fields keep their values.

        Adhesion is the pull-off force in newtons. Torsional and rolling coefficients are in metres.
        Contact dimensions 3, 4 and 6 select point friction, spin, and spin plus rolling. Positive
        adhesion and angular rows require their corresponding construction-time support. Articulated
        patch torsion uses min_torsional_patch_radius (m) and requires a positive radius on a shape at construction.
        Slot zero selects the first collider on a link. Link -1 selects static geometry.
        A shared built-in static collider has one material for all worlds.
        """
        self._check_open()
        if (not isinstance(link, (int, np.integer)) or not -1 <= link < self.links_per_world or
                not isinstance(slot, (int, np.integer)) or not 0 <= slot <= 0xffffffff):
            raise InvalidArgumentError("invalid link or collider slot")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for shape material")
        target = (self._handle, -1 if world is None else int(world), int(link), int(slot))
        if all(v is None for v in (adhesion, torsional_friction, rolling_friction, contact_dimension, min_torsional_patch_radius)):
            params = [ctypes.pointer(ctypes.c_float(v)) if v is not None else None for v in (friction, restitution)]
            native.check(native.require_symbol("steel_sim_update_shape_material")(*target, *params))
            return
        if contact_dimension is not None and (not isinstance(contact_dimension, (int, np.integer))
                                              or contact_dimension not in (3, 4, 6)):
            raise InvalidArgumentError("contact_dimension must be 3, 4 or 6")
        values = native.ShapeMaterialUpdate()
        for field, value in (("friction", friction), ("restitution", restitution), ("adhesion", adhesion),
                             ("torsional_friction", torsional_friction), ("rolling_friction", rolling_friction)):
            if value is not None:
                setattr(values, field, ctypes.pointer(ctypes.c_float(value)))
        if contact_dimension is not None:
            values.contact_dimension = ctypes.pointer(ctypes.c_int32(contact_dimension))
        if min_torsional_patch_radius is not None:
            radius = _torsion_radius(min_torsional_patch_radius)
            native.check(native.require_symbol("steel_sim_update_shape_properties_v2")(*target, ctypes.byref(values), ctypes.byref(radius)))
        else:
            native.check(native.require_symbol("steel_sim_update_shape_properties")(*target, ctypes.byref(values)))

    def update_step_settings(self, **settings) -> None:
        """Apply Newton scalar options at the next step boundary, preserving state and history.

        Accepts baumgarte, relaxation, velocity_drive_mode, contact_warmstart_decay,
        restitution_velocity_threshold, contact_speculative_scale, contact_gap_gate and
        contact_friction_gap_max and warn_constraint_overflow. None removes the contact gap gate. Friction-row layout
        (all contacts or only contacts within a finite gap) is fixed when the solver is built.
        """
        self._check_open()
        if not hasattr(native.lib, "steel_sim_update_step_settings"):
            raise NotAvailableError("Rebuild SteelC to change solver settings between steps")
        warning = settings.pop("warn_constraint_overflow", None)
        if warning is not None:
            if not isinstance(warning, (bool, np.bool_)):
                raise InvalidArgumentError("warn_constraint_overflow must be a boolean")
            native.require_symbol("steel_sim_set_warn_constraint_overflow")
        update = native.StepSettings()
        names = dict(update._fields_)
        for key, value in settings.items():
            if key not in names:
                raise InvalidArgumentError(f"unknown runtime solver setting {key!r}")
            if key == "velocity_drive_mode":
                if value not in ("freeze", "active"):
                    raise InvalidArgumentError("velocity_drive_mode must be freeze or active")
                pointer = ctypes.pointer(ctypes.c_int32(value == "active"))
            else:
                if value is None and key in ("contact_gap_gate", "contact_friction_gap_max"):
                    value = float("inf")
                pointer = ctypes.pointer(ctypes.c_float(value))
            setattr(update, key, pointer)
        native.check(native.lib.steel_sim_update_step_settings(self._handle, ctypes.byref(update)))
        if warning is not None:
            self.warn_constraint_overflow = warning

    def set_body_kinematic(self, link: int, enabled: bool, *, world: Optional[int] = None) -> None:
        """Switch a retained body's DOFs between prescribed and dynamic response without changing state."""
        self._set_body_flag("steel_sim_set_body_kinematic", link, enabled, world)

    def set_body_gravity(self, link: int, enabled: bool, *, world: Optional[int] = None) -> None:
        """Enable or disable world gravity for a body without resetting its state."""
        self._set_body_flag("steel_sim_set_body_gravity", link, enabled, world)

    def _set_body_flag(self, symbol, link, enabled, world) -> None:
        self._check_open()
        if not isinstance(link, (int, np.integer)) or not 0 <= link < self.links_per_world:
            raise InvalidArgumentError("invalid link")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for body flag")
        if not isinstance(enabled, (bool, np.bool_)):
            raise InvalidArgumentError("enabled must be a boolean")
        native.check(native.require_symbol(symbol)(
            self._handle, -1 if world is None else int(world), int(link), int(enabled)))

    def update_link_frames(self, link: int, *, parent=None, child=None, com=None, world: Optional[int] = None) -> None:
        """Change joint attachment poses or body-local COM between steps, preserving joint state."""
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
        if com is not None and np.shape(com) != (3,):
            raise InvalidArgumentError("com requires three local coordinates")
        centre = (ctypes.c_float * 3)(*com) if com is not None else None
        native.check(native.require_symbol("steel_sim_update_link_frames")(
            self._handle, -1 if world is None else int(world), int(link), frame(parent), frame(child), centre))

    def update_body_motion(self, link: int, *, linear_damping=None, angular_damping=None, max_linear_speed=None,
                           max_angular_speed=None, max_depenetration_speed=None, world: Optional[int] = None) -> None:
        """Change free-root drag rates and per-body speed or contact-correction bounds between steps.

        Speeds use world-axis components. Zero or positive infinity removes a speed bound.
        An omitted property retains its value. A selected world changes only that replica.
        """
        self._check_open()
        if not isinstance(link, (int, np.integer)) or not 0 <= link < self.links_per_world:
            raise InvalidArgumentError("invalid body for motion properties")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for motion properties")
        fields = (linear_damping, angular_damping, max_linear_speed, max_angular_speed, max_depenetration_speed)
        values = [ctypes.pointer(ctypes.c_float(v)) if v is not None else None for v in fields]
        native.check(native.require_symbol("steel_sim_update_body_motion")(
            self._handle, -1 if world is None else int(world), int(link), *values))

    def set_joint_axis(self, dof: int, direction, *, world: Optional[int] = None) -> None:
        """Change a hinge, slider or individual D6 direction in the joint frame between steps."""
        self._check_open()
        axis = np.ascontiguousarray(direction, dtype=np.float32)
        if axis.shape != (3,) or not isinstance(dof, (int, np.integer)) or not 0 <= dof < self.dofs_per_world:
            raise InvalidArgumentError("set_joint_axis requires a 3-vector and valid DOF")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for joint axis")
        native.check(native.require_symbol("steel_sim_set_joint_axis")(
            self._handle, -1 if world is None else int(world), int(dof),
            axis.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))

    def set_joint_limits(self, dof: int, *, lower=None, upper=None, velocity=None, effort=None, world: Optional[int] = None) -> None:
        """Change scalar joint position, speed and drive effort bounds. Nonpositive or infinite effort removes its bound."""
        self._check_open()
        if not isinstance(dof, (int, np.integer)) or not 0 <= dof < self.dofs_per_world:
            raise InvalidArgumentError("invalid joint DOF")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for joint limits")
        values = [ctypes.pointer(ctypes.c_float(v)) if v is not None else None for v in (lower, upper, velocity)]
        args = (self._handle, -1 if world is None else int(world), int(dof), *values)
        if effort is None:
            native.check(native.require_symbol("steel_sim_set_joint_limits")(*args))
        else:
            native.check(native.require_symbol("steel_sim_set_joint_limits_and_effort")(*args, float(effort)))

    def update_joint_dof(self, dof: int, *, armature=None, stiffness=None, damping=None, passive_stiffness=None,
                         passive_damping=None, spring_reference=None, world: Optional[int] = None) -> None:
        """Change a DOF's rotor inertia, drive gains or passive spring properties between steps.

        A selected world receives the update independently. Omitted values retain their current
        settings. A change that requires a different compiled response reports an error.
        """
        self._check_open()
        if not isinstance(dof, (int, np.integer)) or not 0 <= dof < self.dofs_per_world:
            raise InvalidArgumentError("invalid joint DOF")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for joint update")
        values = (armature, stiffness, damping, passive_stiffness, passive_damping, spring_reference)
        pointers = [ctypes.pointer(ctypes.c_float(v)) if v is not None else None for v in values]
        native.check(native.require_symbol("steel_sim_update_joint_dof")(
            self._handle, -1 if world is None else int(world), int(dof), *pointers))

    def set_joint_friction(self, dof: int, *, friction=None, load_coefficient=None, world: Optional[int] = None) -> None:
        """Edit the dry friction bound and its load-dependent contribution on a joint DOF."""
        self._check_open()
        if not isinstance(dof, (int, np.integer)) or not 0 <= dof < self.dofs_per_world:
            raise InvalidArgumentError("invalid joint DOF")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for joint friction")
        pointers = [None if v is None else ctypes.pointer(ctypes.c_float(v)) for v in (friction, load_coefficient)]
        native.check(native.require_symbol("steel_sim_set_joint_friction")(
            self._handle, -1 if world is None else int(world), int(dof), *pointers))

    def set_body_inertia(self, link: int, *, mass: float, inertia, world: Optional[int] = None) -> None:
        """Set mass [kg] and inertia [kg m²] about the link COM.

        Pass a (3, 3) symmetric positive definite tensor in the authored link frame or three
        moments along its compiled principal axes. The change applies to the next step. With no
        world index every replica receives it. Current state, controls, buffers and time persist.
        """
        self._check_open()
        moments = np.ascontiguousarray(inertia, dtype=np.float32)
        if moments.shape not in ((3,), (3, 3)) or not isinstance(link, (int, np.integer)) or not 0 <= link < self.links_per_world:
            raise InvalidArgumentError("set_body_inertia requires a valid link and three moments or a 3 by 3 tensor")
        if world is not None and (not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds):
            raise InvalidArgumentError("invalid world for inertial update")
        symbol = "steel_sim_set_body_inertia_tensor" if moments.ndim == 2 else "steel_sim_set_body_inertia"
        native.check(native.require_symbol(symbol)(
            self._handle, -1 if world is None else int(world), int(link), float(mass),
            moments.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))

    def set_gravity(self, gravity, *, world: Optional[int] = None) -> None:
        """Set acceleration in m/s². Accepts xyz or [worlds, 3], or one xyz for a selected local world."""
        self._check_open()
        values = np.ascontiguousarray(gravity, dtype=np.float32)
        if world is not None:
            if values.shape != (3,) or not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds:
                raise InvalidArgumentError("a selected local world needs an xyz gravity vector and a valid world index")
            native.check(native.require_symbol("steel_sim_set_gravity_at_world")(
                self._handle, int(world), values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
            return
        elif values.shape not in ((3,), (self.worlds, 3)):
            raise InvalidArgumentError(f"gravity must have shape (3,) or ({self.worlds}, 3)")
        native.check(native.require_symbol("steel_sim_set_world_gravity")(
            self._handle, values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), values.size // 3))

    @property
    def body_wrench(self) -> Buffer:
        """World-frame force xyz and torque xyz at the COM, [worlds, links_per_world, 6].

        Loads add to joint torques and persist across steps. Write zeros to clear them.
        """
        self._check_open()
        if "body_wrench" not in self._buffers:
            try:
                self._buffers["body_wrench"] = Buffer(self, "body_wrench")
            except InvalidArgumentError as error:
                if "unknown buffer" in str(error):
                    raise NotAvailableError("The loaded SteelC library predates body wrenches") from error
                raise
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

    @property
    def imported_equality_count(self) -> int:
        """Number of original MuJoCo equality rows in the imported model."""
        count = ctypes.c_uint32()
        native.check(native.require_symbol("steel_sim_imported_equality_count")(self._handle, ctypes.byref(count)))
        return count.value

    def set_imported_equality_enabled(self, row: int, enabled: bool) -> None:
        """Validate the source-row flag. Use update_mimic or update_loop_closure to edit its physical constraint."""
        if not 0 <= row < self.imported_equality_count:
            raise InvalidArgumentError("imported equality index is out of range")
        native.check(native.require_symbol("steel_sim_set_imported_equality_enabled")(self._handle, row, int(enabled)))

    def update_mimic(self, row: int, *, offset=None, scale=None, enabled=None, world=None) -> None:
        """Edit one replica's scalar mimic, or every replica's when world is omitted."""
        self._check_open()
        if not 0 <= row < self.mimic_rows:
            raise InvalidArgumentError("mimic row index is out of range")
        def scalar(value):
            return None if value is None else ctypes.byref(ctypes.c_float(value))
        args = (row, scalar(offset), scalar(scale), -1 if enabled is None else int(enabled))
        self._update_constraint("steel_sim_update_mimic", world, args)

    def _update_constraint(self, symbol, world, args):
        if world is None:
            native.check(getattr(native.lib, symbol)(self._handle, *args))
            return
        if not isinstance(world, (int, np.integer)) or not 0 <= world < self.worlds:
            raise InvalidArgumentError("world index is out of range")
        native.check(native.require_symbol(symbol + "_world")(self._handle, int(world), *args))

    def update_loop_closure(self, index: int, *, enabled=None, parent_anchor=None, child_anchor=None,
                            parent_hinge_axis=None, child_hinge_axis=None, rest_rotation=None, world=None) -> None:
        """Edit one or every replica's loop. Endpoint vectors use authored body frames, or world axes for a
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
        args = (index, -1 if enabled is None else int(enabled), vector(parent_anchor, 3),
                vector(child_anchor, 3), vector(parent_hinge_axis, 3), vector(child_hinge_axis, 3),
                vector(rest_rotation, 4))
        self._update_constraint("steel_sim_update_loop_closure", world, args)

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
    def deterministic(self) -> str:
        """Selected same-GPU repeatability mode, including an inherited scene setting."""
        self._check_open()
        mode = ctypes.c_int32()
        native.check(native.lib.steel_sim_get_determinism(self._handle, ctypes.byref(mode)))
        return ("not_guaranteed", "run_to_run")[mode.value]

    @property
    def contact_matches(self):
        """Current, new and broken contacts from the most recent collision detection.

        previous_index addresses the preceding sorted current array. -1 means the shape pair was absent,
        -2 means the current witness moved beyond the thresholds or lost a one-to-one claim.
        """
        self._check_open()
        read = native.require_symbol("steel_sim_get_contact_matches")
        def rows(broken):
            count = ctypes.c_uint64()
            native.check(read(self._handle, broken, None, 0, ctypes.byref(count)))
            result = np.empty(count.value, dtype=np.dtype(native.ContactMatch))
            if result.size:
                native.check(read(self._handle, broken, result.ctypes.data_as(ctypes.POINTER(native.ContactMatch)), result.size, ctypes.byref(count)))
            return result
        current = rows(0)
        return {"current": current, "new": current[current["previous_index"] < 0], "broken": rows(1)}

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
        read = native.require_symbol("steel_sim_get_indexed_contact_forces")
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
