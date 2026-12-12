# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""One reusable tangent-space VJP for a serial Metal control step."""

import ctypes
import warnings

import numpy as np

from . import _native as native
from .errors import InvalidArgumentError, UnsupportedModelError


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class BackwardBatch:
    """Record hard steps normally and finish their contact derivatives together on context exit."""

    def __init__(self, sim):
        self._sim = sim
        self._tapes = []
        self._active = False

    def __enter__(self):
        if self._active:
            raise InvalidArgumentError("backward batch already entered")
        self._active = True
        return self

    def record(self, tapes, inputs):
        tapes = list(tapes)
        if (
            not self._active
            or not tapes
            or len(set(tapes)) != len(tapes)
            or any(t._sim is not self._sim or not t._handle or t._batch is not None for t in tapes)
        ):
            raise InvalidArgumentError("a backward batch requires distinct open tapes from its simulator")
        # A native interval can fail after recording its first substep.
        for tape in tapes:
            tape._batch = self
        self._tapes.extend(tapes)
        return BackwardTape._record_steps(tapes, False, inputs, deferred=True)

    def __exit__(self, exc_type, exc, tb):
        completed = False
        try:
            live = [t._handle for t in self._tapes if t._handle]
            if live:
                handles = (ctypes.c_void_p * len(live))(*live)
                if exc_type is None:
                    native.check(native.lib.steel_backward_finish_batch(handles, len(handles)))
                else:
                    native.check(native.lib.steel_backward_discard_batch(handles, len(handles)))
            completed = exc_type is None
        except Exception:
            if exc_type is None:
                raise
        finally:
            for tape in self._tapes:
                if not completed:
                    tape._interval = 0
                tape._batch = None
            self._active = False
            self._tapes.clear()


class BackwardTape:
    def __init__(
        self,
        sim,
        probes,
        plane_height,
        box,
        band,
        friction,
        *,
        contact_barrier_energy=None,
        finite_difference=False,
        implicit_regularization=0.0,
    ):
        sim._check_open()
        if sim.solve_mode != "serial" or not hasattr(
            native.lib, "steel_backward_create_scene"
        ):
            raise UnsupportedModelError(
                "the backward tape requires the serial backend and a backward-enabled SteelC"
            )
        probes = list(probes)
        links = np.array(
            [sim.link_index(link) for link, _, _ in probes], dtype=np.int32
        )
        points = np.array(
            [(*point, radius) for _, point, radius in probes], dtype=np.float32
        )
        if probes and points.shape != (len(probes), 4):
            raise InvalidArgumentError("each probe needs a local xyz point and radius")
        terrain = np.ascontiguousarray(
            ((0, 0, plane_height), (0, 0, 0)) if box is None else box, dtype=np.float32
        )
        if terrain.shape != (2, 3):
            raise InvalidArgumentError(
                "box must contain center xyz and half-extents xyz"
            )
        self._sim = sim
        self._count = len(probes)
        self._band, self._friction = float(band), float(friction)
        self._interval = 0
        self._handle = ctypes.c_void_p()
        args = (
            sim._handle, links.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            _ptr(points), len(links), int(box is not None), _ptr(terrain), band, friction,
        )
        output = int(finite_difference), ctypes.byref(self._handle)
        create = getattr(native.lib, "steel_backward_create_scene_with_barrier", None)
        if contact_barrier_energy is None:
            native.check(native.lib.steel_backward_create_scene(*args, *output))
        elif create is not None:
            native.check(create(*args, contact_barrier_energy, *output))
        else:
            raise UnsupportedModelError("custom contact barrier energy requires an updated SteelC library")
        self._support_links = (
            tuple(dict.fromkeys(map(int, links))) if finite_difference else ()
        )
        self.support_modes = finite_difference
        self._subtapes = []
        self._endpoint = False
        if not all(hasattr(native.lib, symbol) for symbol in (
            "steel_backward_apply_endpoint_sequence", "steel_backward_has_executed_response",
            "steel_backward_has_constraint_response",
        )):
            self.close()
            raise UnsupportedModelError("backward tapes require a matching SteelC library")
        if not probes:
            flag = ctypes.c_uint32()
            native.check(native.lib.steel_backward_has_executed_response(self._handle, ctypes.byref(flag)))
            self._endpoint = bool(flag.value)
        affine = ctypes.c_uint32()
        native.check(native.lib.steel_backward_has_constraint_response(self._handle, ctypes.byref(affine)))
        self._affine = bool(affine.value)
        self._batch = None
        self._constructor = (list(probes), plane_height, box, band, friction)
        self._barrier_energy = contact_barrier_energy
        self._implicit_regularization = 0.0
        if implicit_regularization != 0.0:
            self.implicit_regularization = implicit_regularization
        self.backward_gpu_seconds = 0.0

    def close(self):
        for child in getattr(self, "_subtapes", ()):
            child.close()
        self._subtapes = []
        if getattr(self, "_handle", None):
            native.lib.steel_backward_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    @property
    def implicit_regularization(self):
        """Backward-only contact/friction Tikhonov regularization (0.0 = exact, e.g. 1e-2 for RL/trajopt)."""
        return self._implicit_regularization

    @implicit_regularization.setter
    def implicit_regularization(self, value):
        val = float(value)
        if not np.isfinite(val) or val < 0.0:
            raise InvalidArgumentError("implicit_regularization must be finite and nonnegative")
        if not self._handle:
            raise InvalidArgumentError("closed backward tape")
        setter = getattr(native.lib, "steel_backward_set_implicit_regularization", None)
        if setter is None:
            raise UnsupportedModelError("implicit_regularization requires an updated SteelC library")
        native.check(setter(self._handle, ctypes.c_float(val)))
        for child in self._subtapes:
            child.implicit_regularization = val
        self._implicit_regularization = val

    @property
    def method(self):
        """State pullback selected by the native solver for this tape."""
        if self._endpoint:
            return "implicit_endpoint"
        if self._affine:
            return "conditional_coulomb_with_affine_constraints"
        return "conditional_coulomb"

    def step(self, substeps=None, **inputs):
        """Advance the normal serial simulation and replace the recorded interval.
        Returns the GPU duration of the instrumented forward command in seconds.
        """
        self._sim._check_open()
        if not self._handle:
            raise InvalidArgumentError("closed backward tape")
        if self._batch is not None:
            raise InvalidArgumentError("finish the backward batch before recording over its tape")
        n = self._sim.substeps if substeps is None else substeps
        if not isinstance(n, (int, np.integer)) or not 1 <= n <= 0xFFFFFFFF:
            raise InvalidArgumentError("substeps must be a positive uint32")
        self._interval = 0
        if n > 1:
            while len(self._subtapes) < n:
                self._subtapes.append(
                    BackwardTape(
                        self._sim,
                        *self._constructor,
                        contact_barrier_energy=self._barrier_energy,
                        finite_difference=self.support_modes,
                        implicit_regularization=self.implicit_regularization,
                    )
                )
            sequence = self._subtapes[:n]
            elapsed = self._record_steps(sequence, True, inputs)
            self._interval = int(n)
            return elapsed
        keep = self._sim.set_inputs(**inputs)
        elapsed = ctypes.c_double()
        native.check(
            native.lib.steel_backward_step(self._handle, int(n), ctypes.byref(elapsed))
        )
        self._interval = int(n)
        self._sim._pending.clear()
        del keep
        return elapsed.value

    @property
    def contact_solve_diagnostics(self):
        """Scaled residual and damped-adjoint flag for each (substep, world) of a finished tape."""
        self._sim._check_open()
        if not self._handle or not self._interval or self._batch is not None:
            raise InvalidArgumentError("expected a finished contact tape")
        if not hasattr(native.lib, "steel_backward_get_contact_residuals"):
            raise UnsupportedModelError("contact solve diagnostics require an updated SteelC library")
        values = np.empty((len(self.substeps), self._sim.worlds), dtype=np.float32)
        for tape, row in zip(self.substeps, values):
            native.check(native.lib.steel_backward_get_contact_residuals(tape._handle, _ptr(row), row.size))
        damped = np.signbit(values)
        if np.any(damped):
            warnings.warn(
                "Steel used a damped contact adjoint. The marked derivatives can differ "
                "substantially from the undamped response.",
                RuntimeWarning,
                stacklevel=2,
            )
        return {"residual": np.abs(values), "damped": damped}

    @property
    def normal_impulses(self):
        """Realized normal impulses over the recorded interval, in N s per probe."""
        if not self._handle:
            raise InvalidArgumentError("closed backward tape")
        if self._interval > 1:
            return sum(t._step_impulses() for t in self.substeps)
        return self._step_impulses()

    def _step_impulses(self):
        values = np.empty((self._sim.worlds, self._count), dtype=np.float32)
        native.check(
            native.lib.steel_backward_get_normal_impulses(
                self._handle, _ptr(values), values.size
            )
        )
        return values

    @staticmethod
    def step_sequence(tapes, *, batch=None, **inputs):
        """Record consecutive hard physics steps. A backward_batch finishes their derivatives on exit."""
        if batch is None:
            return BackwardTape._record_steps(tapes, False, inputs)
        return batch.record(tapes, inputs)

    @staticmethod
    def _record_steps(tapes, held_interval, inputs, *, deferred=False):
        tapes = list(tapes)
        if not tapes or not hasattr(native.lib, "steel_backward_record_steps"):
            raise UnsupportedModelError(
                "a nonempty sequence and a grouping-enabled SteelC are required"
            )
        sim = tapes[0]._sim
        if not deferred and any(t._batch is not None for t in tapes):
            raise InvalidArgumentError("finish the backward batch before recording over its tape")
        if any(t._sim is not sim or not t._handle for t in tapes) or len(
            set(tapes)
        ) != len(tapes):
            raise InvalidArgumentError(
                "expected distinct open tapes from one simulator"
            )
        sim._check_open()
        retained = sim.set_inputs(**inputs)
        handles = (ctypes.c_void_p * len(tapes))(*(t._handle for t in tapes))
        elapsed = ctypes.c_double()
        for t in tapes:
            t._interval = 0
        flags = native.BackwardRecordFlag(0)
        if held_interval:
            flags |= native.BackwardRecordFlag.HELD_INTERVAL
        if deferred:
            flags |= native.BackwardRecordFlag.DEFER_CONTACT_SOLVE
        native.check(
            native.lib.steel_backward_record_steps(
                handles, len(tapes), flags, ctypes.byref(elapsed)
            )
        )
        for t in tapes:
            t._interval = 1
        sim._pending.clear()
        del retained
        return elapsed.value

    @property
    def substeps(self):
        """Individual physics tapes in chronological order for a held control interval."""
        return (
            tuple(self._subtapes[: self._interval]) if self._interval > 1 else (self,)
        )

    def _impulse_history_layout(self):
        count = getattr(native.lib, "steel_backward_impulse_history_slots", None)
        slots = ctypes.c_uint32()
        if count is not None:
            native.check(count(self._handle, ctypes.byref(slots)))
        if not slots.value:
            return []
        h, w, n = slots.value, self._sim.worlds, self._sim.dofs_per_world
        return [(native.BackwardBuffer.IMPULSE_HISTORY_TRANSPORT, (w, 2*n+h, h)),
                (native.BackwardBuffer.IMPULSE_HISTORY_INPUTS, (h, 5, w, n))]

    def _impulse_history(self):
        arrays = []
        for kind, shape in self._impulse_history_layout():
            data = np.empty(shape, dtype=np.float32)
            native.check(native.lib.steel_backward_copy_impulse_history(self._handle, kind, _ptr(data), data.size))
            arrays.append(data)
        return arrays

    def _anchor_layout(self):
        rows = ctypes.c_uint32()
        native.check(
            native.lib.steel_backward_anchor_points(self._handle, ctypes.byref(rows))
        )
        points = rows.value
        shape = self._sim.worlds, points
        origins = np.empty(shape, np.uint64)
        slots = np.empty(shape, np.int32)
        generation = ctypes.c_uint64()
        native.check(
            native.lib.steel_backward_anchor_lineage(
                self._handle,
                origins.size,
                ctypes.byref(generation),
                origins.ctypes.data,
                slots.ctypes.data,
            )
        )
        return generation.value, origins, slots

    @staticmethod
    def backward_sequence(tapes, grad_q, grad_qd, *, grad_normal_impulse=None, return_solver_residuals=False):
        """Differentiate a contiguous rollout, treating anchors predating the rollout as given.

        Returns each substep's input cotangents in forward order. The first entry
        contains the initial state gradient. Sum control cotangents across the
        substeps over which a control was held. The same grad_normal_impulse is
        applied at every substep, as for a loss on their summed impulses.
        On hard endpoint tapes, return_solver_residuals also returns per-world
        contact and adjoint residuals in the same chronological order.
        """
        steps = [step for tape in tapes for step in tape.substeps]
        if not steps or any(t._sim is not steps[0]._sim for t in steps):
            raise InvalidArgumentError(
                "expected scene contact recordings from one simulation"
            )
        shape = (steps[0]._sim.worlds, steps[0]._sim.dofs_per_world)
        q, v = (np.ascontiguousarray(seed, dtype=np.float32) for seed in (grad_q, grad_qd))
        if q.shape != shape or v.shape != shape:
            raise InvalidArgumentError(f"expected a pair of tangent seeds shaped {shape}")
        if all(s._endpoint for s in steps):
            if grad_normal_impulse is not None and np.shape(grad_normal_impulse) != (shape[0], 0):
                raise InvalidArgumentError("expected an empty probe seed")
            handles = (ctypes.c_void_p * len(steps))(*(s._handle for s in steps))
            stacked = np.ascontiguousarray(np.stack([q, v]))
            output = np.empty((len(steps), 5, *shape), dtype=np.float32)
            elapsed = (ctypes.c_double * len(steps))()
            args = (handles, len(steps), _ptr(stacked), q.size, _ptr(output), elapsed)
            if return_solver_residuals:
                apply = getattr(native.lib, "steel_backward_apply_endpoint_sequence_with_residuals", None)
                if apply is None:
                    raise UnsupportedModelError("solver residuals require an updated SteelC library")
                values = np.empty((len(steps), shape[0], 5), dtype=np.float32)
                native.check(apply(*args, _ptr(values), values.size))
            else:
                native.check(native.lib.steel_backward_apply_endpoint_sequence(*args))
            for step, seconds in zip(steps, elapsed):
                step.backward_gpu_seconds = seconds
            names = ("q_tangent", "qd", "target_pos", "target_vel", "joint_torque")
            gradients = [dict(zip(names, step)) for step in output]
            if return_solver_residuals:
                fields = ("normal_m_s", "tangent_m_s", "angular_rad_s", "adjoint_relative")
                report = dict(zip(fields, np.moveaxis(values[..., :4], -1, 0)))
                report["roundoff_accepted"] = values[..., 4].astype(bool)
                return gradients, report
            return gradients
        if return_solver_residuals:
            raise UnsupportedModelError("solver residuals require a hard endpoint tape")
        layouts = [s._anchor_layout() for s in steps]
        history = _AnchorAdjoint(layouts, np)
        gradients = []
        impulse_seed = None
        for t, layout in reversed(list(zip(steps, layouts))):
            g = t._backward_step(q, v, grad_normal_impulse=grad_normal_impulse)
            response = t._impulse_history()
            if response:
                step, impulse_seed = _pull_impulse_history(np, response, impulse_seed, q, v,
                                                          np.stack(list(g.values())), t._sim.dt)
                g = dict(zip(g, step))
            world, points = layout[1].shape
            n = t._sim.dofs_per_world

            def read(i, shape):
                a = np.empty(shape, np.float32)
                native.check(
                    native.lib.steel_backward_copy_anchor_derivatives(
                        t._handle, i, a.ctypes.data, a.size
                    )
                )
                return a

            q0 = history.apply(
                layout,
                q,
                v,
                g["q_tangent"],
                lambda: read(native.BackwardBuffer.ANCHOR_BIRTH, (world, points, 6, n)),
                lambda: read(native.BackwardBuffer.ANCHOR_RESPONSE, (world, points, 6, 2, n)),
            )
            g["q_tangent"] = q0
            q, v = q0, g["qd"]
            gradients.append(g)
        return gradients[::-1]

    def backward(self, grad_q, grad_qd, *, grad_normal_impulse=None, return_solver_residuals=False):
        """Optionally return (gradients, residuals) for a hard endpoint tape.

        Residual arrays are shaped (substeps, worlds) and use the supplied loss seed.
        """
        if self._interval > 1 or return_solver_residuals:
            gradients = BackwardTape.backward_sequence(
                [self], grad_q, grad_qd, grad_normal_impulse=grad_normal_impulse,
                return_solver_residuals=return_solver_residuals,
            )
            if return_solver_residuals:
                gradients, residuals = gradients
            self.backward_gpu_seconds = sum(
                t.backward_gpu_seconds for t in self.substeps
            )
            result = gradients[0].copy()
            for key in ("joint_torque", "target_pos", "target_vel"):
                result[key] = sum(g[key] for g in gradients)
            return (result, residuals) if return_solver_residuals else result
        return self._backward_step(
            grad_q, grad_qd, grad_normal_impulse=grad_normal_impulse
        )

    def _backward_step(self, grad_q, grad_qd, *, grad_normal_impulse=None):
        """Apply the recorded VJP. q and qd seeds have shape (worlds, DOFs);
        orientation perturbations are three-component joint tangents. Optional
        normal impulse seeds have shape (worlds, probes). Results are float32
        arrays by input name. A tape survives subsequent ordinary sim steps.
        """
        shape = (self._sim.worlds, self._sim.dofs_per_world)
        seeds = np.ascontiguousarray(np.stack((grad_q, grad_qd)), dtype=np.float32)
        if seeds.shape != (2, *shape):
            raise InvalidArgumentError(
                f"expected a pair of tangent seeds shaped {shape}"
            )
        normal = None
        if grad_normal_impulse is not None:
            normal = np.ascontiguousarray(grad_normal_impulse, dtype=np.float32)
            if normal.shape != (shape[0], self._count):
                raise InvalidArgumentError(
                    "expected a normal impulse seed per world and probe"
                )
        if not self._handle or self._interval < 1:
            raise InvalidArgumentError("expected a completed recording")
        result = np.empty((5, *shape), dtype=np.float32)
        elapsed = ctypes.c_double()
        native.check(
            native.lib.steel_backward_apply(
                self._handle,
                _ptr(seeds),
                shape[0] * shape[1],
                None if normal is None else _ptr(normal),
                shape[0] * self._count,
                _ptr(result),
                ctypes.byref(elapsed),
            )
        )
        self.backward_gpu_seconds = elapsed.value
        return dict(
            zip(("q_tangent", "qd", "target_pos", "target_vel", "joint_torque"), result)
        )


def _pull_impulse_history(xp, buffers, later, pose_seed, speed_seed, result, dt):
    """Transpose the persistent step state, including closure impulses or adaptive intervals."""
    transport, inputs = buffers
    n = speed_seed.shape[-1]
    visible = xp.concatenate((dt*pose_seed, speed_seed), axis=-1)
    previous = xp.einsum("wo,woh->wh", visible, transport[:, :2*n])
    if later is not None:
        previous = previous + xp.einsum("wi,wih->wh", later, transport[:, 2*n:])
        result = result + xp.einsum("wh,hfwn->fwn", later, inputs)
    return result, previous


class _AnchorAdjoint:
    """Accumulate cotangents on the birth state of each retained material point."""

    def __init__(self, layouts, xp):
        self.xp = xp
        self.shapes = {generation: origins.shape for generation, origins, _ in layouts}
        self.pending = {}
        if len(self.shapes) != len(layouts) or any(
            b[0] != a[0] + 1 for a, b in zip(layouts, layouts[1:])
        ):
            raise InvalidArgumentError(
                "expected consecutive, distinct recordings in forward order"
            )

    def apply(self, layout, q, v, input_q, birth, response):
        xp = self.xp
        generation, origins, slots = layout
        if generation in self.pending:
            local = self.pending.pop(generation)
            input_q = input_q + (birth() * local[..., None]).sum(axis=(1, 2))
        sources = [int(g) for g in np.unique(origins) if g in self.shapes]
        if sources:
            seeds = xp.stack([q, v], axis=1)[:, None, None]
            local = (response() * seeds).sum(axis=(-1, -2)).reshape(-1, 6)
            for g in sources:
                src = np.flatnonzero(origins.ravel() == g)
                dst = slots.ravel()[src]
                shape = self.shapes[g]
                adj = self.pending.get(g)
                if adj is None:
                    adj = xp.zeros((*shape, 6), dtype=xp.float32)
                flat = adj.reshape(-1, 6)
                if xp is np:
                    np.add.at(flat, dst, local[src])
                else:
                    flat = flat.at[xp.array(dst)].add(local[xp.array(src)])
                self.pending[g] = flat.reshape(*shape, 6)
        return input_q
