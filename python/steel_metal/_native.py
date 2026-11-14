"""ctypes bindings for libSteelC (Sources/SteelC/CSteel/include/steel.h)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from .errors import raise_for_status

ABI_VERSION = 1

c_float3 = ctypes.c_float * 3
c_float4 = ctypes.c_float * 4
c_int64x4 = ctypes.c_int64 * 4


class Transform(ctypes.Structure):
    _fields_ = [("position", c_float3), ("rotation", c_float4)]


class LinkDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("joint_type", ctypes.c_int32),
        ("parent", ctypes.c_int32),
        ("parent_anchor", Transform),
        ("child_anchor", Transform),
        ("axis", c_float3),
        ("mass", ctypes.c_float),
        ("inertia", c_float3),
        ("com", c_float3),
        ("gravity_scale", ctypes.c_float),
        ("armature", ctypes.c_float),
        ("target_ke", ctypes.c_float),
        ("target_kd", ctypes.c_float),
        ("passive_stiffness", ctypes.c_float),
        ("passive_damping", ctypes.c_float),
        ("effort_limit", ctypes.c_float),
        ("limit_lower", ctypes.c_float),
        ("limit_upper", ctypes.c_float),
        ("velocity_limit", ctypes.c_float),
    ]


class SimDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("worlds", ctypes.c_uint32),
        ("dt", ctypes.c_float),
        ("solve_mode", ctypes.c_int32),
        ("iterations", ctypes.c_uint32),
        ("velocity_iterations", ctypes.c_uint32),
        ("max_rows_per_world", ctypes.c_uint32),
        ("max_contact_pairs_per_world", ctypes.c_uint32),
    ]


class SimInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("worlds", ctypes.c_uint32),
        ("coords_per_world", ctypes.c_uint32),
        ("dofs_per_world", ctypes.c_uint32),
        ("links_per_world", ctypes.c_uint32),
        ("dt", ctypes.c_float),
        ("time", ctypes.c_double),
        ("substep_count", ctypes.c_uint64),
    ]


class BufferDesc(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("byte_length", ctypes.c_uint64),
        ("mtl_buffer", ctypes.c_void_p),
        ("byte_offset", ctypes.c_uint64),
        ("dtype", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("shape", c_int64x4),
        ("strides", c_int64x4),
        ("writable", ctypes.c_int32),
    ]


JOINT = {"prismatic": 0, "revolute": 1, "fixed": 2, "free": 3, "ball": 4}
SOLVE_MODE = {"serial": 0, "colored": 1}
BUFFER = {"joint_q": 0, "joint_qd": 1, "target_pos": 2, "target_vel": 3, "joint_torque": 4,
          "body_position": 5, "body_rotation": 6}
INPUTS = ("target_pos", "target_vel", "joint_torque")


def _candidates() -> list[Path]:
    """The library built by SwiftPM in this repository: release first, then debug."""
    repo = Path(__file__).resolve().parents[2]
    configs = ("release", "debug")
    if os.environ.get("STEEL_METAL_BUILD") in configs:
        configs = (os.environ["STEEL_METAL_BUILD"],)
    return [repo / ".build" / config / "libSteelC.dylib" for config in configs]


def _load() -> ctypes.CDLL:
    candidates = _candidates()
    found = [path for path in candidates if path.exists()]
    if not found:
        tried = ", ".join(str(path) for path in candidates)
        raise ImportError(
            f"libSteelC.dylib not found (tried {tried}). Build it with "
            "`swift build -c release --product SteelC`.")
    path = found[0]
    lib = ctypes.CDLL(str(path))
    P = ctypes.POINTER
    vp = ctypes.c_void_p
    st = ctypes.c_int32
    sigs = {
        "steel_version_string": ([], ctypes.c_char_p),
        "steel_abi_version": ([], ctypes.c_uint32),
        "steel_last_error_message": ([], ctypes.c_char_p),
        "steel_link_desc_init": ([P(LinkDesc)], None),
        "steel_sim_desc_init": ([P(SimDesc)], None),
        "steel_model_create": ([P(vp)], st),
        "steel_model_destroy": ([vp], None),
        "steel_model_set_gravity": ([vp, P(ctypes.c_float)], st),
        "steel_model_begin_articulation": ([vp], st),
        "steel_model_add_link": ([vp, P(LinkDesc), P(ctypes.c_int32)], st),
        "steel_sim_create": ([vp, P(SimDesc), P(vp)], st),
        "steel_sim_destroy": ([vp], None),
        "steel_sim_get_info": ([vp, P(SimInfo)], st),
        "steel_sim_get_buffer": ([vp, ctypes.c_int32, P(BufferDesc)], st),
        "steel_sim_bind_device_input": ([vp, ctypes.c_int32, vp, ctypes.c_uint64, ctypes.c_uint64], st),
        "steel_sim_step": ([vp, ctypes.c_uint32], st),
        "steel_sim_reset": ([vp, P(ctypes.c_uint8), ctypes.c_uint64], st),
        "steel_sim_set_state": ([vp, P(ctypes.c_float), ctypes.c_uint64, P(ctypes.c_float), ctypes.c_uint64], st),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    abi = lib.steel_abi_version()
    if abi != ABI_VERSION:
        raise ImportError(f"{path} has C ABI version {abi}; this package expects {ABI_VERSION}")
    return lib


lib = _load()


def check(status: int) -> None:
    """Raise the Python exception for a nonzero steel_status."""
    if status != 0:
        raise_for_status(status, lib.steel_last_error_message().decode("utf-8", "replace"))
