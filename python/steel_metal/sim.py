"""Batched simulation with zero-copy state and control buffers."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from . import _dlpack, _native as native
from .errors import InvalidArgumentError
from .model import Model


def _is_mlx(value: Any) -> bool:
    return type(value).__module__.startswith("mlx")


class Buffer:
    """A world-major float32 array owned by a Sim, in shared Metal memory.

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
        self.byte_offset = int(desc.byte_offset)
        storage = (ctypes.c_float * max(int(np.prod(self.shape)), 1)).from_address(self.address)
        storage._steel_owner = sim  # numpy views keep the Sim (and its memory) alive
        view = np.ctypeslib.as_array(storage)[: int(np.prod(self.shape))].reshape(self.shape)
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


class Sim:
    """`worlds` independent replicas of a Model, stepped together on Metal.

    State (outputs): ``joint_q`` [worlds, coords_per_world], ``joint_qd``
    [worlds, dofs_per_world], and each link's pose, ``body_position`` (x, y, z,
    unused) and ``body_rotation`` (quaternion x, y, z, w), [worlds,
    links_per_world, 4]. Controls (inputs, caller-owned): ``target_pos``,
    ``target_vel``, ``joint_torque`` [worlds, dofs_per_world].
    """

    OUTPUTS = ("joint_q", "joint_qd", "body_position", "body_rotation")
    INPUTS = native.INPUTS

    def __init__(self, model: Model, worlds: int, *, dt: float = 1.0 / 240.0, substeps: int = 1,
                 iterations: int = 12, velocity_iterations: int = 0, solve_mode: str = "serial",
                 max_rows_per_world: int = 64, max_contact_pairs_per_world: int = 16):
        if solve_mode not in native.SOLVE_MODE:
            raise InvalidArgumentError(f"solve_mode must be one of {sorted(native.SOLVE_MODE)}")
        if int(substeps) < 1:
            raise InvalidArgumentError("substeps must be at least 1")
        self._handle = None
        desc = native.SimDesc()
        native.lib.steel_sim_desc_init(ctypes.byref(desc))
        desc.worlds = int(worlds)
        desc.dt = float(dt)
        desc.solve_mode = native.SOLVE_MODE[solve_mode]
        desc.iterations = int(iterations)
        desc.velocity_iterations = int(velocity_iterations)
        desc.max_rows_per_world = int(max_rows_per_world)
        desc.max_contact_pairs_per_world = int(max_contact_pairs_per_world)
        if worlds < 1:
            raise InvalidArgumentError("worlds must be at least 1")
        model_handle = model._build()
        try:
            handle = ctypes.c_void_p()
            native.check(native.lib.steel_sim_create(model_handle, ctypes.byref(desc), ctypes.byref(handle)))
        finally:
            native.lib.steel_model_destroy(model_handle)
        self._handle = handle
        self.model = model  # what each world contains (the viewer draws its links)
        self.substeps = int(substeps)
        info = self._info()
        self.worlds = int(info.worlds)
        self.coords_per_world = int(info.coords_per_world)
        self.dofs_per_world = int(info.dofs_per_world)
        self.links_per_world = int(info.links_per_world)
        self.dt = float(info.dt)
        self._buffers = {name: Buffer(self, name) for name in self.OUTPUTS + self.INPUTS}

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
        return self._buffers["joint_q"]

    @property
    def joint_qd(self) -> Buffer:
        return self._buffers["joint_qd"]

    @property
    def body_position(self) -> Buffer:
        """[worlds, links, 4]: each link's body origin in the world frame (w unused)."""
        return self._buffers["body_position"]

    @property
    def body_rotation(self) -> Buffer:
        """[worlds, links, 4]: each link's orientation as a unit quaternion (x, y, z, w)."""
        return self._buffers["body_rotation"]

    @property
    def target_pos(self) -> Buffer:
        return self._buffers["target_pos"]

    @property
    def target_vel(self) -> Buffer:
        return self._buffers["target_vel"]

    @property
    def joint_torque(self) -> Buffer:
        return self._buffers["joint_torque"]

    def _info(self) -> native.SimInfo:
        info = native.SimInfo()
        native.check(native.lib.steel_sim_get_info(self._handle, ctypes.byref(info)))
        return info

    @property
    def time(self) -> float:
        return float(self._info().time)

    @property
    def substep_count(self) -> int:
        return int(self._info().substep_count)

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
                # A host write replaces any MLX array bound earlier for this input.
                native.check(native.lib.steel_sim_bind_device_input(self._handle, native.BUFFER[name], None, 0, 0))
                array = np.asarray(value, dtype=np.float32)
                try:
                    np.copyto(buffer._numpy, np.broadcast_to(array, buffer.shape))
                except ValueError as error:
                    raise InvalidArgumentError(f"{name}: {error}") from None
        return keep

    def step(self, substeps: int | None = None, **inputs) -> None:
        """Advance every world by `substeps` (default: the Sim's) solver
        substeps of dt with controls held constant, in one GPU submission.
        Keyword inputs are applied first (see ``set_inputs``). Blocks until
        the GPU is done; then joint_q/joint_qd hold the new state."""
        keep = self.set_inputs(**inputs)
        n = self.substeps if substeps is None else int(substeps)
        if n < 1:
            raise InvalidArgumentError("substeps must be at least 1")
        native.check(native.lib.steel_sim_step(self._handle, n))
        del keep

    def reset(self, mask=None) -> None:
        """Restore masked worlds (bool/0-1 array of length `worlds`; None = all)
        to the reset state: joint_q/joint_qd from creation or the last
        ``set_state``, with all solver history cleared. joint_q/joint_qd show
        it on return; controls are not touched."""
        self._check_open()
        if mask is None:
            native.check(native.lib.steel_sim_reset(self._handle, None, 0))
            return
        flags = np.ascontiguousarray(np.asarray(mask).reshape(-1) != 0, dtype=np.uint8)
        if flags.shape[0] != self.worlds:
            raise InvalidArgumentError(f"reset mask has {flags.shape[0]} entries, expected {self.worlds}")
        native.check(native.lib.steel_sim_reset(self._handle, flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                                                flags.shape[0]))

    def set_state(self, joint_q, joint_qd=None) -> None:
        """Replace every world's state and make it the reset state. Clears
        solver history, pending resets, time and a failed status."""
        self._check_open()
        q = np.ascontiguousarray(np.asarray(joint_q, dtype=np.float32).reshape(-1))
        qd = None if joint_qd is None else np.ascontiguousarray(np.asarray(joint_qd, dtype=np.float32).reshape(-1))
        fp = ctypes.POINTER(ctypes.c_float)
        native.check(native.lib.steel_sim_set_state(
            self._handle, q.ctypes.data_as(fp), q.size,
            None if qd is None else qd.ctypes.data_as(fp), 0 if qd is None else qd.size))
