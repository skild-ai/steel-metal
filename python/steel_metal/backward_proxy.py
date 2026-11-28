"""One reusable tangent-space VJP for a serial Metal control step."""

import ctypes

import numpy as np

from . import _native as native
from .errors import InvalidArgumentError, UnsupportedModelError


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class BackwardProxy:
    def __init__(
        self,
        sim,
        probes,
        plane_height,
        box,
        band,
        friction,
        free_motion=False,
        contact_rows=False,
        contact_geometry=False,
        contact_response_time=0.0,
        support_modes=False,
    ):
        sim._check_open()
        if sim.solve_mode != "serial" or not hasattr(native.lib, "steel_proxy_create"):
            raise UnsupportedModelError(
                "the backward proxy requires the serial backend and a proxy-enabled SteelC"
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
        native.check(
            native.lib.steel_proxy_create(
                sim._handle,
                links.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                _ptr(points),
                len(links),
                int(box is not None),
                _ptr(terrain),
                band,
                friction,
                ctypes.byref(self._handle),
            )
        )
        if not np.isfinite(contact_response_time) or contact_response_time < 0:
            raise InvalidArgumentError(
                "contact_response_time must be finite and nonnegative"
            )
        self._support_links = (
            tuple(dict.fromkeys(map(int, links))) if support_modes else ()
        )
        self.support_modes = support_modes
        contact_geometry = contact_geometry or support_modes
        contact_rows = contact_rows or contact_geometry or contact_response_time > 0
        self.contact_geometry = contact_geometry
        self.free_motion = free_motion or contact_rows
        self.contact_rows = contact_rows
        if self.free_motion:
            if not hasattr(native.lib, "steel_proxy_enable_free_motion"):
                raise UnsupportedModelError(
                    "free-motion recording requires an updated SteelC library"
                )
            native.check(native.lib.steel_proxy_enable_free_motion(self._handle))
        if contact_rows:
            if not hasattr(native.lib, "steel_proxy_enable_contact_rows"):
                raise UnsupportedModelError(
                    "contact-row recording requires an updated SteelC library"
                )
            native.check(native.lib.steel_proxy_enable_contact_rows(self._handle))
        if contact_geometry:
            name = (
                "steel_proxy_enable_support_modes"
                if support_modes
                else "steel_proxy_enable_contact_geometry"
            )
            if not hasattr(native.lib, name):
                raise UnsupportedModelError(
                    "contact geometry recording requires an updated SteelC library"
                )
            native.check(getattr(native.lib, name)(self._handle))
        if contact_response_time > 0:
            if not hasattr(native.lib, "steel_proxy_set_contact_response_time"):
                raise UnsupportedModelError(
                    "contact response time requires an updated SteelC library"
                )
            native.check(
                native.lib.steel_proxy_set_contact_response_time(
                    self._handle, contact_response_time
                )
            )
        self.backward_gpu_seconds = 0.0

    def close(self):
        if getattr(self, "_handle", None):
            native.lib.steel_proxy_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def step(self, substeps=None, **inputs):
        """Advance the normal serial simulation and replace the recorded interval.
        Returns the GPU duration of the instrumented forward command in seconds.
        """
        self._sim._check_open()
        if not self._handle:
            raise InvalidArgumentError("closed backward proxy")
        n = self._sim.substeps if substeps is None else substeps
        if not isinstance(n, (int, np.integer)) or not 1 <= n <= 0xFFFFFFFF:
            raise InvalidArgumentError("substeps must be a positive uint32")
        keep = self._sim.set_inputs(**inputs)
        elapsed = ctypes.c_double()
        native.check(
            native.lib.steel_proxy_step(self._handle, int(n), ctypes.byref(elapsed))
        )
        self._interval = int(n)
        self._sim._pending.clear()
        del keep
        return elapsed.value

    @property
    def normal_impulses(self):
        """Realized normal impulses over the recorded interval, in N s per probe."""
        if not self._handle:
            raise InvalidArgumentError("closed backward proxy")
        values = np.empty((self._sim.worlds, self._count), dtype=np.float32)
        native.check(
            native.lib.steel_proxy_get_normal_impulses(
                self._handle, _ptr(values), values.size
            )
        )
        return values

    @staticmethod
    def step_sequence(tapes, **inputs):
        """Record consecutive one-step tapes in one synchronously submitted Metal command buffer."""
        tapes = list(tapes)
        if not tapes or not hasattr(native.lib, "steel_proxy_step_sequence"):
            raise UnsupportedModelError(
                "a nonempty sequence and a grouping-enabled SteelC are required"
            )
        sim = tapes[0]._sim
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
        native.check(
            native.lib.steel_proxy_step_sequence(
                handles, len(tapes), ctypes.byref(elapsed)
            )
        )
        for t in tapes:
            t._interval = 1
        sim._pending.clear()
        del retained
        return elapsed.value

    def backward(self, grad_q, grad_qd, *, grad_normal_impulse=None):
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
        if not self._handle:
            raise InvalidArgumentError("closed backward proxy")
        result = np.empty((5, *shape), dtype=np.float32)
        elapsed = ctypes.c_double()
        native.check(
            native.lib.steel_proxy_backward(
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
