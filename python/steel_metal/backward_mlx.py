# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a recorded serial pullback on MLX's own Metal stream."""

import ctypes
from functools import lru_cache
from pathlib import Path
from threading import Lock

import mlx.core as mx
import numpy as np

from . import _dlpack, _native
from ._native import BackwardBuffer
from .errors import UnsupportedModelError


class _RecordedBuffer:
    def __init__(self, tape, index, shape):
        self.shape = shape
        self.ptr = ctypes.c_void_p()
        _native.check(
            _native.lib.steel_backward_recorded_buffer(
                tape._handle, index, ctypes.byref(self.ptr)
            )
        )

    @classmethod
    def owned(cls, pointer, shape):
        buffer = cls.__new__(cls)
        buffer.ptr, buffer.shape = pointer, shape
        return buffer

    def __dlpack_device__(self):
        return _dlpack.KDL_METAL, 0

    def __dlpack__(self, *, stream=None, max_version=None, **kwargs):
        return _dlpack.export_capsule(
            data=self.ptr.value,
            device=self.__dlpack_device__(),
            shape=self.shape,
            owner=self,
            versioned=max_version is not None and max_version[0] >= 1,
            read_only=True,
        )

    def __del__(self):
        if self.ptr:
            _native.lib.steel_backward_release_buffer(self.ptr)


@lru_cache(maxsize=32)
def kernel(n, support_fd, parallel_columns=False, rigid=False, constrained=False):
    shader = (
        Path(_native.shader_directory()) / "Serial/BackwardTape.metal"
    ).read_text()
    inputs = [
        "mass",
        "jac",
        "samples",
        "gains",
        "seeds",
        "normal",
        "vectors",
        "params",
        "columns",
        "effective",
        "active",
        "rows",
        "geometry",
    ]
    if support_fd:
        inputs.append("supportDifference")
    if rigid:
        inputs.append("rigidDrift")
    if constrained:
        inputs.append("constraintResponse")
    return mx.fast.metal_kernel(
        name=f"steel_scene_vjp_{n}" + ("_fd" if support_fd else "") + ("_columns" if parallel_columns else "") + ("_drift" if rigid else "") + ("_constraints" if constrained else ""),
        input_names=inputs,
        output_names=["out"],
        header=f"#define BACKWARD_DOFS {n}\n#define BACKWARD_CONTACT_FD {int(support_fd)}\n"
        + shader,
        source=f"""
        Config c = {{}};
        {"c.rigidRotations = rigidDrift_shape[1];" if rigid else ""}
        {"c.hasConstraintResponse = 1;" if constrained else ""}
        c.worlds = uint(params[4]);
        c.probes = uint(params[5]);
        c.maxRows = (rows_shape[1] - 1) / (N + 1);
        c.duration = params[0]; c.dt = params[1]; c.band = params[2]; c.friction = params[3];
        constexpr bool cooperative = {str(parallel_columns).lower()};
        uint world = cooperative ? threadgroup_position_in_grid.x : thread_position_in_grid.x;
        if (!cooperative || thread_index_in_threadgroup == 0) {{
            backward_vjp(c, mass, (device const float4*)jac, (device const Sample*)samples,
                         (device const float2*)gains, seeds, normal, vectors, out, world,
                         columns, effective, (device const float4*)active, (device const float2*)rows,
                         geometry{", supportDifference" if support_fd else ""}
            #if STEEL_BACKWARD_SPLIT_COLUMNS
                         , !cooperative{", (device const float4*)rigidDrift" if rigid else ", nullptr" if constrained else ""}{", (device const float4*)constraintResponse" if constrained else ""}
            #endif
                         );
        }}
        #if STEEL_BACKWARD_SPLIT_COLUMNS
        if (cooperative) {{
            // The solve produces one force cotangent shared by every Jacobian column.
            threadgroup_barrier(mem_flags::mem_device);
            for (int d = int(thread_index_in_threadgroup); d < 2 * N; d += 32)
                contract_free_motion_column(world, d, c.worlds * N, columns, out);
        }}
        #endif
        """,
    )


def _endpoint_seeds(worlds, dofs, pose_seed, velocity_seed):
    seeds = mx.stack([pose_seed, velocity_seed], stream=mx.gpu)
    if seeds.shape != (2, worlds, dofs) or seeds.dtype != mx.float32:
        raise ValueError("expected float32 tangent seeds shaped (worlds, DOFs)")
    return seeds

def _metal_endpoint_vjp(seeds, count, apply, *interval):
    _, worlds, dofs = seeds.shape
    seeds = mx.contiguous(seeds, stream=mx.gpu)
    mx.eval(seeds)
    pointer, offset, _, _ = _dlpack.metal_span(seeds)
    out = ctypes.c_void_p()
    _native.check(apply(*interval, pointer, offset, worlds * dofs, ctypes.byref(out)))
    return mx.from_dlpack(_RecordedBuffer.owned(out, (count, 5, worlds, dofs)), copy=False)


class EndpointReverseCursor:
    """Reverse recorded endpoint tapes once, in order from the last physics substep.

    Each apply consumes the interval [start, start + count). Add the local loss
    and policy feedback to its incoming state gradient. The cursor carries the
    separate impulse and friction-anchor gradients between calls. Create a new
    cursor for each traversal and close it after the final pullback.
    """

    def __init__(self, tapes):
        self._lock = Lock()
        self._handle = ctypes.c_void_p()
        steps = [step for tape in tapes for step in tape.substeps]
        if not steps or any(t._sim is not steps[0]._sim or not t._interval or not t._handle for t in steps):
            raise ValueError("expected completed tapes from one simulator")
        if not all(t._endpoint for t in steps):
            raise UnsupportedModelError("expected serial endpoint recordings without probes")
        if not hasattr(_native.lib, "steel_backward_cursor_create"):
            raise UnsupportedModelError("endpoint cursors require an updated SteelC library")
        self._worlds, self._dofs = steps[0]._sim.worlds, steps[0]._sim.dofs_per_world
        self._count = len(steps)
        handles = (ctypes.c_void_p * len(steps))(*(t._handle for t in steps))
        _native.check(_native.lib.steel_backward_cursor_create(handles, len(steps), ctypes.byref(self._handle)))

    def apply(self, start, count, pose_seed, velocity_seed):
        """Return per-substep (pose, velocity, position target, velocity target, torque) gradients."""
        seeds = _endpoint_seeds(self._worlds, self._dofs, pose_seed, velocity_seed)
        with self._lock:
            if not self._handle or start < 0 or count <= 0 or start + count > self._count:
                raise ValueError("expected an open cursor and a nonempty interval within the recording")
            return _metal_endpoint_vjp(
                seeds, count, _native.lib.steel_backward_cursor_apply_metal, self._handle, start, count,
            )

    def apply_host(self, start, count, seeds):
        """Consume (2, worlds, DOFs) NumPy seeds and return synchronized NumPy gradients."""
        if (
            not isinstance(seeds, np.ndarray)
            or seeds.shape != (2, self._worlds, self._dofs)
            or seeds.dtype != np.float32
        ):
            raise ValueError("expected float32 pose and velocity seeds shaped (2, worlds, DOFs)")
        with self._lock:
            if not self._handle or start < 0 or count <= 0 or start + count > self._count:
                raise ValueError("expected an open cursor and a nonempty interval within the recording")
            if not hasattr(_native.lib, "steel_backward_cursor_apply_host"):
                raise UnsupportedModelError("host endpoint cursors require an updated SteelC library")
            seeds = np.ascontiguousarray(seeds)
            out = np.empty((count, 5, self._worlds, self._dofs), dtype=np.float32)
            _native.check(_native.lib.steel_backward_cursor_apply_host(
                self._handle, start, count, seeds.ctypes.data, self._worlds * self._dofs, out.ctypes.data))
            return out

    def close(self):
        with self._lock:
            if self._handle:
                _native.lib.steel_backward_cursor_destroy(self._handle)
                self._handle = None

    def __del__(self):
        self.close()


class MLXRecording:
    """Views of one completed interval. Evaluate all dependent MLX work before recording over the tape."""

    def __init__(self, tape, *, _single=False):
        if not hasattr(_native.lib, "steel_backward_recorded_buffer"):
            raise UnsupportedModelError(
                "MLX recordings require an updated serial SteelC library"
            )
        if tape._interval <= 0:
            raise ValueError("expected a recorded interval")
        steps = tape.substeps
        tape = steps[0]
        self.w, self.n, self.p = tape._sim.worlds, tape._sim.dofs_per_world, tape._count
        w, n, p = self.w, self.n, self.p
        executed = ctypes.c_uint32()
        _native.check(_native.lib.steel_backward_has_executed_response(tape._handle, ctypes.byref(executed)))
        if tape._endpoint:
            self.buffers = []
            by_kind = {}
        else:
            by_kind = self._contact_buffers(tape, bool(executed.value))
            self.buffers = list(by_kind.values())
        self.rigid_rotations = by_kind.get(BackwardBuffer.RIGID_DRIFT)
        self.constraint_response = by_kind.get(BackwardBuffer.CONSTRAINT_RESPONSE)
        self._executed = bool(executed.value)
        self._executed_response = None
        self._sequence_key = self._sequence_response = None
        self.impulse_history = [
            mx.from_dlpack(_RecordedBuffer(tape, kind, shape), copy=False)
            for kind, shape in tape._impulse_history_layout()
        ]
        self.anchor_layout = tape._anchor_layout()
        p_anchor = self.anchor_layout[1].shape[1]
        self.anchor_buffers = [
            mx.from_dlpack(_RecordedBuffer(tape, i, shape), copy=False) if p_anchor else mx.zeros(shape)
            for i, shape in [
                (BackwardBuffer.ANCHOR_BIRTH, (w, p_anchor, 6, n)),
                (BackwardBuffer.ANCHOR_RESPONSE, (w, p_anchor, 6, 2, n)),
            ]
        ]
        self._has_support_modes = tape.support_modes
        self._following = (
            [] if _single else [MLXRecording(t, _single=True) for t in steps[1:]]
        )
        self._sim = tape._sim
        self._tape = tape
        dt = tape._sim.dt
        self.params = mx.array([dt, dt, tape._band, tape._friction, w, p])

    def _contact_buffers(self, tape, executed):
        w, n, p = self.w, self.n, self.p
        shapes = [(w, n, n), (w, p, n, 4), (w, p, 16), (w, n, 2)]
        shapes.extend([(w, 2 * n, n), (w, n, n), (w, n, 4)])
        indices = [
            BackwardBuffer.FACTORS, BackwardBuffer.PROBE_JACOBIAN, BackwardBuffer.PROBE_SAMPLES,
            BackwardBuffer.DRIVE_GAINS, BackwardBuffer.FREE_COLUMNS, BackwardBuffer.EFFECTIVE_MASS,
            BackwardBuffer.ACTIVE_DRIVES,
        ]
        capacity = ctypes.c_uint32()
        _native.check(
            _native.lib.steel_backward_get_contact_row_capacity(
                tape._handle, ctypes.byref(capacity)
            )
        )
        if not executed or p:
            indices.extend([BackwardBuffer.CONTACT_BASIS, BackwardBuffer.CONTACT_GEOMETRY])
            shapes.extend([(w, capacity.value * (n + 1) + 1, 2), (w, capacity.value, n)])
        count_rotations = getattr(_native.lib, "steel_backward_rigid_rotation_count", None)
        if count_rotations is not None:
            count = ctypes.c_uint32()
            _native.check(count_rotations(tape._handle, ctypes.byref(count)))
            if count.value:
                indices.append(BackwardBuffer.RIGID_DRIFT)
                shapes.append((w, count.value, 16, 4))
        if tape._affine:
            indices.append(BackwardBuffer.CONSTRAINT_RESPONSE)
            shapes.append((w, 2, n, n, 4))
        return {
            kind: (
                mx.zeros(shape) if 0 in shape
                else mx.from_dlpack(_RecordedBuffer(tape, kind, shape), copy=False)
            )
            for kind, shape in zip(indices, shapes, strict=True)
        }

    @property
    def executed_response(self):
        """Materialize full endpoint columns only if an MLX graph requests them."""
        if self._executed and self._executed_response is None:
            shape = (self.w, 2, self.n, 5, self.n)
            self._executed_response = mx.from_dlpack(
                _RecordedBuffer(self._tape, BackwardBuffer.EXECUTED_RESPONSE, shape), copy=False)
        return self._executed_response

    @staticmethod
    def _physics_records(recordings):
        records = [step for r in recordings for step in (r, *r._following)]
        if not records or any(r._sim is not records[0]._sim for r in records):
            raise ValueError("expected scene contact recordings from one simulation")
        return records

    @staticmethod
    def _apply_endpoint_seeds(records, seeds):
        handles = (ctypes.c_void_p * len(records))(*(r._tape._handle for r in records))
        return _metal_endpoint_vjp(
            seeds, len(records), _native.lib.steel_backward_apply_endpoint_sequence_metal, handles, len(records),
        )

    def apply(self, pose_seed, velocity_seed):
        """Apply one endpoint seed immediately, with controls summed over this interval."""
        steps = self.apply_sequence([self], pose_seed, velocity_seed)
        if len(steps) == 1:
            return steps[0]
        return mx.concatenate([steps[0][:2], mx.sum(steps[:, 2:], axis=0)])

    @staticmethod
    def apply_sequence(recordings, pose_seed, velocity_seed):
        """Apply one GPU adjoint to a contiguous endpoint recording. Return gradients per substep."""
        records = MLXRecording._physics_records(recordings)
        if not all(r._tape._endpoint for r in records) or not hasattr(
            _native.lib, "steel_backward_apply_endpoint_sequence_metal"
        ):
            raise UnsupportedModelError("direct MLX adjoints require serial endpoint recordings without probes")
        seeds = _endpoint_seeds(records[0].w, records[0].n, pose_seed, velocity_seed)
        return MLXRecording._apply_endpoint_seeds(records, seeds)

    @staticmethod
    def _sequence_columns(records):
        # Worlds are independent, so one basis direction serves every world.
        # The resulting constant operator also works under grad, compile and vmap.
        first = records[0]
        key = tuple(r._tape for r in records)
        if first._sequence_key != key:
            basis = mx.eye(2 * first.n).reshape(2 * first.n, 2, 1, first.n)
            columns = [MLXRecording._apply_endpoint_seeds(
                records, mx.broadcast_to(axis, (2, first.w, first.n))) for axis in basis]
            first._sequence_response = mx.stack(columns)
            first._sequence_key = key
        return first._sequence_response

    @staticmethod
    def backward_sequence(
        recordings,
        pose_seed,
        velocity_seed,
        *,
        support_differences=None,
        normal_seed=None,
        impulse_seed=None,
    ):
        """Per-physics-step MLX VJPs, including cotangents through anchor creation.

        A shared normal_seed and impulse_seed are applied at each substep, as
        for a loss on impulses summed over the sequence.
        """
        from .backward_tape import _AnchorAdjoint, _pull_impulse_history

        records = MLXRecording._physics_records(recordings)
        differences = (
            [None] * len(records)
            if support_differences is None
            else list(support_differences)
        )
        pairs = list(zip(records, differences, strict=True))
        if all(r._tape._endpoint for r in records) and hasattr(_native.lib, "steel_backward_apply_endpoint_sequence_metal"):
            first = records[0]
            if any(d is not None for _, d in pairs):
                raise ValueError("an endpoint recording has no finite-difference probe correction")
            if normal_seed is not None and normal_seed.shape != (first.w, 0):
                raise ValueError("expected an empty normal probe seed")
            if impulse_seed is not None and impulse_seed.shape != (first.w, 0, 3):
                raise ValueError("expected an empty impulse probe seed")
            seeds = _endpoint_seeds(first.w, first.n, pose_seed, velocity_seed)
            columns = MLXRecording._sequence_columns(records)
            by_world = seeds.transpose(1, 0, 2).reshape(first.w, 2 * first.n)
            gradients = mx.einsum("wi,itcwj->tcwj", by_world, columns)
            return [gradients[i] for i in range(len(records))]
        history = _AnchorAdjoint([r.anchor_layout for r in records], mx)
        result = []
        stored_seed = None
        for r, diff in reversed(pairs):
            g = r._step_vjp(
                pose_seed,
                velocity_seed,
                mx.zeros((r.w, r.p)) if normal_seed is None else normal_seed,
                mx.zeros((r.w, r.p, 3)) if impulse_seed is None else impulse_seed,
                support_difference=diff,
            )
            if r.impulse_history:
                g, stored_seed = _pull_impulse_history(mx, r.impulse_history, stored_seed, pose_seed,
                                                      velocity_seed, g, r._sim.dt)
            q = history.apply(
                r.anchor_layout,
                pose_seed,
                velocity_seed,
                g[0],
                lambda: r.anchor_buffers[0],
                lambda: r.anchor_buffers[1],
            )
            result.append(mx.concatenate([q[None], g[1:]], axis=0))
            pose_seed, velocity_seed = q, g[1]
        return result[::-1]

    @property
    def contact(self):
        """Per-probe normal impulse, total world impulse xyz, and final substep impulse magnitude."""
        if self.p == 0:
            empty = mx.zeros((self.w, 0))
            return empty, mx.zeros((self.w, 0, 3)), empty
        sample = self.buffers[2]
        normal, impulse, last = sample[..., 8], sample[..., 12:15], sample[..., 15]
        for r in self._following:
            dn, di, last = r.contact
            normal, impulse = normal + dn, impulse + di
        return normal, impulse, last

    @staticmethod
    def grouped_root(tape):
        """Borrow the free-root XYZW quaternions in link order at the end of a grouped step.

        Shape is (worlds, roots, 4), with the root axis omitted for one root.
        """
        roots = sum(link.joint == "free" and link.parent < 0 for link in tape._sim.links)
        if not roots:
            raise ValueError("the simulation has no free roots")
        if roots > 1 and not hasattr(_native.lib, "steel_backward_create_scene_with_barrier"):
            raise UnsupportedModelError("multi-root snapshots require an updated SteelC library")
        shape = (tape._sim.worlds, 4) if roots == 1 else (tape._sim.worlds, roots, 4)
        return mx.from_dlpack(
            _RecordedBuffer(tape, BackwardBuffer.ROOT_QUATERNIONS, shape), copy=False
        )

    @staticmethod
    def support_modes(tape, gap_directions=None):
        """Return analytic velocity columns in per-support gap, vx, vy, vz order."""
        w, n = tape._sim.worlds, tape._sim.dofs_per_world
        has_xyz = hasattr(_native.lib, "steel_fd_configure_directions")
        columns = mx.from_dlpack(
            _RecordedBuffer(tape, BackwardBuffer.SUPPORT_MODES, (w, 12 if has_xyz else 8, n)),
            copy=False,
        )
        if not has_xyz:
            if gap_directions is not None:
                raise UnsupportedModelError("directional support modes require an updated SteelC library")
            return columns
        modes = columns.reshape(w, 2, 6, n)
        gap = modes[:, :, 2:3] if gap_directions is None else mx.sum(
            modes[:, :, :3] * gap_directions[None, :, :, None], axis=2, keepdims=True
        )
        return mx.concatenate((gap, modes[:, :, 3:]), axis=2).reshape(w, 8, n)

    def backward(
        self,
        pose_seed,
        velocity_seed,
        normal_seed,
        impulse_seed,
        *,
        support_difference=None,
    ):
        if self._following:
            if support_difference is not None:
                raise ValueError(
                    "use one FD correction per physics substep with backward_sequence"
                )
            grads = self.backward_sequence(
                [self],
                pose_seed,
                velocity_seed,
                normal_seed=normal_seed,
                impulse_seed=impulse_seed,
            )
            return mx.concatenate([grads[0][:2], sum(g[2:] for g in grads)])
        return self._step_vjp(
            pose_seed,
            velocity_seed,
            normal_seed,
            impulse_seed,
            support_difference=support_difference,
        )

    def _step_vjp(
        self,
        pose_seed,
        velocity_seed,
        normal_seed,
        impulse_seed,
        *,
        support_difference=None,
    ):
        if support_difference is not None and not self._has_support_modes:
            raise ValueError(
                "support_difference requires a recording with finite_difference=True"
            )
        endpoint = None
        if self.executed_response is not None:
            seeds = mx.stack([pose_seed, velocity_seed])
            if seeds.shape != (2, self.w, self.n) or seeds.dtype != mx.float32:
                raise ValueError("expected float32 tangent seeds shaped (worlds, DOFs)")
            endpoint = mx.einsum("swi,wsicj->cwj", seeds, self.executed_response)
            if self.p == 0:
                if normal_seed.shape != (self.w, 0) or impulse_seed.shape != (self.w, 0, 3):
                    raise ValueError("invalid probe seed shape")
                return endpoint
            pose_seed, velocity_seed = mx.zeros_like(pose_seed), mx.zeros_like(velocity_seed)
        measured = recorded_vjp(
            self.buffers[:9],
            self.params,
            pose_seed,
            velocity_seed,
            normal_seed,
            impulse_seed,
            rigid_rotations=self.rigid_rotations,
            constraint_response=self.constraint_response,
            support_difference=support_difference,
        )
        return measured if endpoint is None else measured + endpoint


def recorded_vjp(
    buffers,
    params,
    pose_seed,
    velocity_seed,
    normal_seed,
    impulse_seed,
    *,
    rigid_rotations=None,
    constraint_response=None,
    support_difference=None,
):
    """Apply a scene VJP. Optional recorded responses can be supplied by name."""
    if len(buffers) < 9:
        raise ValueError("expected nine base recording buffers")
    if len(buffers) > 9:
        # Older callers append optional arrays to the base list in this order.
        if any(x is not None for x in (rigid_rotations, constraint_response, support_difference)):
            raise ValueError("supply optional buffers either by name or in the recording")
        tail = iter(buffers[9:])
        item = next(tail)
        if item.ndim == 4:
            rigid_rotations, item = item, next(tail, None)
        if item is not None and item.ndim == 5:
            constraint_response, item = item, next(tail, None)
        support_difference = item
        if next(tail, None) is not None:
            raise ValueError("unexpected trailing recording buffers")
    w, p, n, _ = buffers[1].shape
    seeds = mx.stack((pose_seed, velocity_seed))
    if (
        seeds.shape != (2, w, n)
        or normal_seed.shape != (w, p)
        or impulse_seed.shape != (w, p, 3)
    ):
        raise ValueError("invalid MLX tape cotangent shapes")
    inputs = [seeds, normal_seed, impulse_seed]
    if any(x.dtype != mx.float32 for x in inputs):
        raise ValueError("MLX tape cotangents must be float32")

    # MLX declares inputs shorter than eight elements in Metal's constant address space.
    # The shared native kernel takes device pointers, including for single-world recordings.
    def device_array(a):
        if a.size == 0:
            return mx.zeros(8, dtype=a.dtype)
        if a.size < 8:
            # Repeat complete worlds so row-capacity metadata stays valid.
            return mx.concatenate([a] * ((8 + a.size - 1) // a.size), axis=0)
        return a

    arrays = [device_array(a) for a in [*buffers[:4], *inputs]]
    arguments = [*arrays, params]
    support_fd = support_difference is not None
    if support_fd and (
        p < 2
        or p % 2
        or support_difference.shape not in ((w, 8, n), (w, 12, n))
        or support_difference.dtype != mx.float32
    ):
        raise ValueError(
            "expected two equally sampled supports with four or six float32 contact columns each"
        )
    arguments.extend(device_array(a) for a in buffers[4:9])
    if support_fd:
        difference = support_difference
        if difference.shape == (w, 8, n):
            # Four-column callers supply a vertical gap derivative.
            modes = difference.reshape(w, 2, 4, n)
            zeros = mx.zeros((w, 2, 2, n), dtype=mx.float32)
            difference = mx.concatenate((zeros, modes), axis=2).reshape(w, 12, n)
        arguments.append(device_array(difference))
    # Small batches have too few independent worlds to occupy the GPU. Assign
    # one SIMD group to each world and share its column contractions across lanes.
    parallel_columns = 16 <= n <= 64 and w <= 128
    if rigid_rotations is not None:
        if rigid_rotations.ndim != 4 or rigid_rotations.shape[0] != w or rigid_rotations.shape[2:] != (16, 4):
            raise ValueError("invalid rigid drift tape shape")
        arguments.append(rigid_rotations)
    if constraint_response is not None:
        if constraint_response.shape != (w, 2, n, n, 4):
            raise ValueError("invalid executed constraint response shape")
        arguments.append(constraint_response)
    compiled = kernel(n, support_fd, parallel_columns, rigid_rotations is not None, constraint_response is not None)
    return compiled(
        inputs=arguments,
        output_shapes=[(5, w, n)],
        output_dtypes=[mx.float32],
        grid=(w * (32 if parallel_columns else 1), 1, 1),
        threadgroup=(32, 1, 1),
    )[0]
