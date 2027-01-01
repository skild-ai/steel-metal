# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""steel_metal: the Steel (Steel) rigid-body solver on Metal, from Python.

    import steel_metal as sm
    sim = sm.Sim(sm.pendulum_chain(3), worlds=1024, dt=1/240, substeps=4)
    q = sim.joint_q.mlx()        # zero-copy view, [1024, 3]
    sim.step(joint_torque=tau)   # tau: mx.array [1024, 3], copied on the GPU

See Documentation/PythonAPI.md.
"""

from ._native import lib as _lib
from .errors import (AssetError, CapacityError, InvalidArgumentError, MetalError, NonFiniteStateError,
                     NotAvailableError, RowCapacityError, SimFailedError, SteelError, UnsupportedFeatureError,
                     UnsupportedModelError)
from ._native import shader_directory
from .model import (Box, Capsule, Closure, Collider, Cone, ConvexHull, Cylinder, Ellipsoid, Ground, JointAxis, Link, Mimic, Model, Plane, Pose, Sphere, cable_chain, free_box,
                    pendulum_chain)
from .randomization import WorldParameters, randomize
from .sim import BucketView, Buffer, CompileReport, Joint, LinkLayout, Sim, Snapshot
from .assets import ImportReportEntry, NativeModel, load, register_importer

__version__ = _lib.steel_version_string().decode()

__all__ = [
    "AssetError", "Box", "BucketView", "Buffer", "CompileReport", "ImportReportEntry", "UnsupportedFeatureError", "CapacityError", "Capsule", "Collider", "Cone", "ConvexHull", "Cylinder", "Ellipsoid", "Ground", "InvalidArgumentError", "Joint", "JointAxis", "Closure", "Mimic",
    "Link", "LinkLayout", "MetalError", "Model", "NativeModel", "NonFiniteStateError", "NotAvailableError", "Plane", "Pose",
    "RowCapacityError", "Sim", "SimFailedError", "Snapshot", "Sphere", "SteelError", "UnsupportedModelError", "WorldParameters",
    "cable_chain", "free_box", "load", "pendulum_chain", "randomize", "register_importer",
    "shader_directory", "__version__",
]
