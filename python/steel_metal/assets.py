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

* **The native importer** of libSteelC (``steel_model_load``: URDF and MJCF
  through the SteelAssets importers and SceneCompiler). This build does not
  include it: ``load`` raises ``NotAvailableError`` for a suffix with no Python
  importer.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Callable, Union

from . import _native as native
from .model import Model

Importer = Callable[..., Model]
_IMPORTERS: dict[str, Importer] = {}


def register_importer(suffix: str, importer: Importer) -> None:
    """Use ``importer(path, *, fixed_base, scale) -> Model`` for files ending in
    ``suffix`` (case-insensitive, with the dot: ".usd"). Replaces an earlier one."""
    if not suffix.startswith("."):
        raise ValueError(f"suffix must start with a dot, not {suffix!r}")
    _IMPORTERS[suffix.lower()] = importer


class NativeModel:
    """A model held by libSteelC (from ``steel_model_load``). A ``Sim`` accepts it
    like a ``Model``; its names and layout come from the library."""

    def __init__(self, handle: ctypes.c_void_p, source: str = ""):
        self._handle = handle
        self.source = source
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


def load(path: Union[str, os.PathLike], *, fixed_base: bool = False, scale: float = 1.0) -> Union[Model, NativeModel]:
    """Load a robot description. A Python importer registered for the file's
    suffix wins; otherwise libSteelC's native importer (URDF, MJCF) is asked,
    which raises ``NotAvailableError`` in builds without it."""
    path = Path(path)
    importer = _IMPORTERS.get(path.suffix.lower())
    if importer is not None:
        return importer(path, fixed_base=fixed_base, scale=scale)
    options = native.LoadOptions()
    native.lib.steel_load_options_init(ctypes.byref(options))
    options.fixed_base = int(bool(fixed_base))
    options.scale = float(scale)
    handle = ctypes.c_void_p()
    native.check(native.lib.steel_model_load(os.fsencode(path), ctypes.byref(options), ctypes.byref(handle)))
    return NativeModel(handle, str(path))
