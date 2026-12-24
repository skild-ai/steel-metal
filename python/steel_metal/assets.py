# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Robot descriptions from files: ``steel_metal.load("arm.urdf")``.

``load`` returns a model a ``Sim`` accepts, with link and joint names, so a
controller addresses joints by name (``sim.joint("elbow")``). Two routes:

* **Python importers** registered for a file suffix with ``register_importer``.
  An importer returns a ``Model`` built from ``Link`` and ``Collider`` objects.
  This is the hook for formats read in Python, for example USD through
  ``pxr`` (``usd-core``), which steel_metal does not depend on::

      def load_usd(path, *, fixed_base, scale):
          from pxr import Usd, UsdPhysics   # the importer's own dependency
          ...                              # walk the stage, build sm.Link(...) per rigid body
          return sm.Model(ground=sm.Ground()).add_articulation(links)

      sm.register_importer(".usd", load_usd)

* **The native importers** of libSteelC (``steel_model_load``): URDF
  (``.urdf``), MJCF (``.xml``, ``.mjcf``) and USD text (``.usda``) through the
  SteelAssets importers and SceneCompiler, the path the Swift viewer uses too
  (Documentation/Assets.md). ``model.import_report`` lists every element the
  importer did not carry or approximated; files the importers cannot read raise
  ``AssetError`` and, unless ``lenient=True``, features the solver cannot
  represent raise ``UnsupportedFeatureError``, both with ``.element`` naming the
  element. Other suffixes raise ``NotAvailableError``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Union

from . import _native as native
from .errors import InvalidArgumentError
from .model import Box, Capsule, Closure, Link, Mimic, Model, Sphere, _ModelBuilderMixin

Importer = Callable[..., Model]
_IMPORTERS: dict[str, Importer] = {}


def register_importer(suffix: str, importer: Importer) -> None:
    """Use ``importer(path, *, fixed_base, scale) -> Model`` for files ending in
    ``suffix`` (case-insensitive, with the dot: ".usd"). Replaces an earlier one."""
    if not suffix.startswith("."):
        raise ValueError(f"suffix must start with a dot, not {suffix!r}")
    _IMPORTERS[suffix.lower()] = importer


class ImportReportEntry(NamedTuple):
    """One line of an import report: ``kind`` is "ignored" (read but not
    carried), "converted" (changed by the import) or "approximated" (lenient
    compilation, plus scene-folder mesh colliders that collide as their convex
    hulls, which are listed in both modes with attribute "meshHull")."""

    kind: str
    element: str
    attribute: str
    reason: str


class NativeModel(_ModelBuilderMixin):
    """A model held by libSteelC (from ``steel_model_load``). A ``Sim`` accepts it
    like a ``Model``; its names and layout come from the library."""

    def __init__(self, handle: ctypes.c_void_p, source: str = ""):
        self._handle = handle
        self.source = source
        self.preferred_solve_mode = "colored" if native.lib.steel_model_prefers_colored(handle) else "serial"
        self._refresh()
        report = ctypes.c_char_p()
        native.check(native.lib.steel_model_get_import_report(handle, ctypes.byref(report)))
        lines = (report.value or b"").decode("utf-8", "replace").splitlines()
        self.import_report = [ImportReportEntry(*(line.split("\t") + ["", "", "", ""])[:4]) for line in lines if line]

    def add_constraint(self, constraint: Union[Mimic, Closure]) -> "NativeModel":
        constraint._add(self._handle)
        return self

    def add_articulation(self, links) -> "NativeModel":
        """Add a tree of ``Link``s (for example a free box next to a loaded arm).
        Parents index links of this list; the first link's parent is -1. On a
        loaded model the links join its description and compile with it."""
        handle = self._handle
        native.check(native.lib.steel_model_begin_articulation(handle))
        first = self.link_count
        helper = Model()
        for link in links:
            index = ctypes.c_int32()
            native.check(native.lib.steel_model_add_link(handle, ctypes.byref(link._desc()), ctypes.byref(index)))
            own = isinstance(link.shape, (Sphere, Box, Capsule))
            for k, collider in enumerate(link.all_colliders()):
                if own and k == 0:
                    continue
                desc, keep = helper._shape_desc(link, collider)
                out = ctypes.c_int32()
                native.check(native.lib.steel_model_add_shape(handle, first + index.value, ctypes.byref(desc),
                                                              ctypes.byref(out)))
                del keep
            link._set_free_armature(handle, first + index.value)
        self._refresh()
        return self

    def _refresh(self) -> None:
        handle = self._handle
        self.link_count = int(native.lib.steel_model_link_count(handle))
        self.shape_count = int(native.lib.steel_model_shape_count(handle))
        infos = []
        for index in range(self.link_count):
            info = native.LinkInfo()
            native.check(native.lib.steel_model_get_link_info(handle, index, ctypes.byref(info)))
            infos.append(info)
        self.link_names = [(i.name or b"").decode() for i in infos]
        self.joint_names = [(i.joint_name or b"").decode() for i in infos]
        self.dof_count = sum(int(i.dof_count) for i in infos)

    def __repr__(self) -> str:
        return f"<steel_metal.NativeModel {self.source!r}: {self.link_count} links, {self.dof_count} dofs>"

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle:
            native.lib.steel_model_destroy(handle)
            self._handle = None

    def _build(self) -> ctypes.c_void_p:
        return self._handle  # steel_sim_create copies the model

    def _release(self, handle: ctypes.c_void_p) -> None:
        pass  # owned by this object


def load(path: Union[str, os.PathLike], *, fixed_base: bool = False, scale: float = 1.0,
         world: Optional[int] = None, lenient: bool = False) -> Union[Model, NativeModel]:
    """Load a robot or scene description. A Python importer registered for the
    file's suffix wins; otherwise libSteelC's native importers (URDF, MJCF, USDA).

    ``fixed_base`` welds a URDF root link (else it floats) or an MJCF model's
    first body (else as authored); ``scale`` multiplies every length.
    ``world`` optionally selects one local world of a Newton scene folder, including its shared scenery,
    so ``Sim(model, worlds=N)`` replicates that world (and is required for ``solve_mode="colored"``).
    Omitting ``world`` on a multi-world folder loads all worlds together for serial heterogeneous batching.

    ``lenient`` approximates unsupported features instead of raising
    ``UnsupportedFeatureError`` (each approximation is in ``import_report``)."""
    path = Path(path)
    importer = _IMPORTERS.get(path.suffix.lower())
    if importer is not None:
        if world is not None:
            raise InvalidArgumentError("world selection requires the native Newton scene loader")
        return importer(path, fixed_base=fixed_base, scale=scale)
    options = native.LoadOptions()
    native.lib.steel_load_options_init(ctypes.byref(options))
    options.fixed_base = int(bool(fixed_base))
    options.scale = float(scale)
    options.lenient = int(bool(lenient))
    handle = ctypes.c_void_p()
    if world is None:
        native.check(native.lib.steel_model_load(os.fsencode(path), ctypes.byref(options), ctypes.byref(handle)))
    else:
        if not isinstance(world, int) or not 0 <= world <= 0xffffffff:
            raise InvalidArgumentError("world must be a nonnegative local world index")
        native.check(native.lib.steel_model_load_world(os.fsencode(path), ctypes.byref(options), world, ctypes.byref(handle)))
    return NativeModel(handle, str(path))
