# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""ctypes bindings for libSteelC (Sources/SteelC/CSteel/include/steel.h)."""

from __future__ import annotations

import ctypes
from enum import IntEnum, IntFlag
import os
from pathlib import Path

from .errors import raise_for_status

ABI_VERSION = 7


class BackwardRecordFlag(IntFlag):
    HELD_INTERVAL = 1
    DEFER_CONTACT_SOLVE = 2


class BackwardBuffer(IntEnum):
    FACTORS = 0
    PROBE_JACOBIAN = 1
    PROBE_SAMPLES = 2
    DRIVE_GAINS = 3
    FREE_COLUMNS = 4
    EFFECTIVE_MASS = 5
    ACTIVE_DRIVES = 6
    ROOT_QUATERNIONS = 9
    SUPPORT_MODES = 10
    CONTACT_BASIS = 11
    CONTACT_GEOMETRY = 12
    ANCHOR_BIRTH = 13
    ANCHOR_RESPONSE = 14
    RIGID_DRIFT = 15
    CONSTRAINT_RESPONSE = 16
    IMPULSE_HISTORY_TRANSPORT = 17
    IMPULSE_HISTORY_INPUTS = 18
    EXECUTED_RESPONSE = 19

FRICTION_LAW = {"preset": 0, "material": 1, "fixed_normal": 2, "bisection": 3,
                "bisection_desaxce": 4, "bisection_de_saxce": 4, "coulomb_newton": 5}

c_float3 = ctypes.c_float * 3
c_float4 = ctypes.c_float * 4
c_int64x4 = ctypes.c_int64 * 4


class Transform(ctypes.Structure):
    _fields_ = [("position", c_float3), ("rotation", c_float4)]


class DofDesc(ctypes.Structure):
    _fields_ = [("axis", c_float3)] + [(name, ctypes.c_float) for name in (
        "armature", "target_ke", "target_kd", "effort_limit", "lower", "upper", "velocity_limit",
        "passive_stiffness", "passive_damping", "spring_reference", "friction", "friction_load_coefficient")] + [("clamp_explicit_drive_effort", ctypes.c_int32)]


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
        ("shape_type", ctypes.c_int32),
        ("shape_size", c_float3),
        ("friction", ctypes.c_float),
        ("restitution", ctypes.c_float),
        ("name", ctypes.c_char_p),
        ("joint_name", ctypes.c_char_p),
        ("d6_linear", ctypes.c_uint32), ("d6_angular", ctypes.c_uint32),
        ("d6_axes", DofDesc * 6), ("adhesion", ctypes.c_float),
        ("gap", ctypes.c_float), ("surface_margin", ctypes.c_float),
        ("torsion_radius", ctypes.c_float),
        ("torsional_friction", ctypes.c_float), ("rolling_friction", ctypes.c_float),
        ("contact_dimension", ctypes.c_int32),
        ("angular_damping", ctypes.c_float), ("linear_damping", ctypes.c_float),
        ("max_linear_speed", ctypes.c_float), ("max_angular_speed", ctypes.c_float), ("max_depenetration_speed", ctypes.c_float),
        ("spring_reference", ctypes.c_float), ("joint_friction", ctypes.c_float), ("joint_friction_load_coefficient", ctypes.c_float),
        ("clamp_explicit_drive_effort", ctypes.c_int32), ("kinematic", ctypes.c_int32),
    ]


class ShapeDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("type", ctypes.c_int32),
        ("size", c_float3),
        ("pose", Transform),
        ("friction", ctypes.c_float),
        ("restitution", ctypes.c_float),
        ("collision_group", ctypes.c_uint32),
        ("vertices", ctypes.POINTER(ctypes.c_float)),
        ("vertex_count", ctypes.c_uint32),
        ("adhesion", ctypes.c_float),
        ("gap", ctypes.c_float),
        ("surface_margin", ctypes.c_float),
        ("torsion_radius", ctypes.c_float),
        ("torsional_friction", ctypes.c_float),
        ("rolling_friction", ctypes.c_float),
        ("contact_dimension", ctypes.c_int32),
    ]


class GroundDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("enabled", ctypes.c_int32),
        ("friction", ctypes.c_float),
        ("restitution", ctypes.c_float),
        ("adhesion", ctypes.c_float),
        ("gap", ctypes.c_float),
        ("surface_margin", ctypes.c_float),
        ("torsion_radius", ctypes.c_float),
        ("torsional_friction", ctypes.c_float),
        ("rolling_friction", ctypes.c_float),
        ("contact_dimension", ctypes.c_int32),
    ]


class LoadOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("fixed_base", ctypes.c_int32),
        ("scale", ctypes.c_float),
        ("lenient", ctypes.c_int32),
    ]


class LinkInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("joint_name", ctypes.c_char_p),
        ("joint_type", ctypes.c_int32),
        ("parent", ctypes.c_int32),
        ("articulation", ctypes.c_uint32),
        ("coord_start", ctypes.c_uint32),
        ("coord_count", ctypes.c_uint32),
        ("dof_start", ctypes.c_uint32),
        ("dof_count", ctypes.c_uint32),
        ("shape_count", ctypes.c_uint32),
        ("driven", ctypes.c_int32),
        ("limit_lower", ctypes.c_float),
        ("limit_upper", ctypes.c_float),
        ("effort_limit", ctypes.c_float),
    ]


class SimDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("worlds", ctypes.c_uint32),
        ("dt", ctypes.c_float),
        ("iterations", ctypes.c_uint32),
        ("velocity_iterations", ctypes.c_uint32),
        ("max_rows_per_world", ctypes.c_uint32),
        ("max_contact_pairs_per_world", ctypes.c_uint32),
        ("articulation_constraint_max", ctypes.c_uint32),
        ("free_body_constraint_max", ctypes.c_uint32),
        ("propagation_constraint_max", ctypes.c_uint32),
        ("solve_mode", ctypes.c_int32),
        ("contact_response", ctypes.c_int32),
        ("options_preset", ctypes.c_int32),
        ("failure_policy", ctypes.c_int32),
        ("contacts", ctypes.c_int32),
        ("link_mass_scale", ctypes.POINTER(ctypes.c_float)),
        ("link_friction", ctypes.POINTER(ctypes.c_float)),
        ("drive_gain_scale", ctypes.POINTER(ctypes.c_float)),
        ("friction_law", ctypes.c_int32),
        ("nesterov", ctypes.c_int32),
        ("sleeping", ctypes.c_int32),
        ("sleep_steps", ctypes.c_uint32),
        ("sleep_linear_speed", ctypes.c_float),
        ("sleep_angular_speed", ctypes.c_float),
        ("sleep_quiet_time", ctypes.c_float),
        ("contact_regularization", ctypes.c_float),
        ("contact_warmstart", ctypes.c_int32),
        ("contact_warmstart_decay", ctypes.c_float),
        ("friction_anchor_beta", ctypes.c_float),
        ("contact_friction_position_iterations", ctypes.c_int32),
        ("contact_friction_gap_max", ctypes.c_float),
        ("contact_compliance", ctypes.c_int32),
        ("contact_gap_gate", ctypes.c_float),
        ("joint_limit_activation_gap", ctypes.c_float),
        ("fuse_joint_velocity_limits", ctypes.c_int32),
        ("free_rigid_torsional_friction", ctypes.c_float),
        ("free_rigid_rolling_friction", ctypes.c_float),
        ("update_mass_matrix_interval", ctypes.c_int32),
        ("body_pair_reduction", ctypes.c_int32),
        ("body_pair_cell_size", ctypes.c_float),
        ("speculative_contact_gap_max", ctypes.c_float),
        ("observables", ctypes.c_uint32),
        ("collision_pair_budget", ctypes.c_uint32),
        ("mass_matrix_relative_load", ctypes.c_float),
    ]


class ContactForce(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in ("world", "body_a", "body_b", "shape_a", "shape_b")]
    _fields_ += [("feature", ctypes.c_uint32)] + [(name, c_float3) for name in ("point", "normal", "force", "torque")]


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
        ("shapes_per_world", ctypes.c_uint32),
        ("contact_pipeline", ctypes.c_int32), ("contact_response", ctypes.c_int32),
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


class Source(ctypes.Structure):
    _fields_ = [
        ("host", ctypes.POINTER(ctypes.c_float)),
        ("mtl_buffer", ctypes.c_void_p),
        ("byte_offset", ctypes.c_uint64),
        ("count", ctypes.c_uint64),
    ]


JOINT = {"prismatic": 0, "revolute": 1, "fixed": 2, "free": 3, "ball": 4, "d6": 5}
SOLVE_MODE = {"serial": 0, "colored": 1}
SHAPE = {"plane": 9, "none": 0, "sphere": 1, "box": 2, "capsule": 3, "convex_hull": 5, "cylinder": 6, "cone": 7, "ellipsoid": 8}
JOINT_NAMES = {code: name for name, code in JOINT.items()}
CONTACTS = {"auto": 0, "built-in": 1, "pipeline": 2}
CONTACT_NAMES = {code: name for name, code in CONTACTS.items()} | {3: "colored"}
CONTACT_RESPONSE = {"immediate": 0, "propagation": 1, "scene": 2, "auto": 3}
PRESET = {"default": 0, "scene": 2}
FAILURE_POLICY = {"raise": 0, "isolate": 1, "reset": 2}
BUFFER = {"joint_q": 0, "joint_qd": 1, "target_pos": 2, "target_vel": 3, "joint_torque": 4,
          "body_position": 5, "body_rotation": 6, "body_wrench": 7, "body_parent_f": 8}
INPUTS = ("target_pos", "target_vel", "joint_torque", "body_wrench")
STATE_CURRENT, STATE_RESET = 0, 1
OBSERVE = {"contact_f": 1, "body_parent_f": 2}  # steel_sim_desc.observables bits
WORLD_FAILED, WORLD_LAST_CAPACITY, WORLD_LAST_NON_FINITE, WORLD_LAST_CONTACTS = 1, 2, 4, 8


LIBRARY_ENV = "STEEL_METAL_LIB"


def build_configurations() -> tuple[str, ...]:
    config = os.environ.get("STEEL_METAL_BUILD")
    if config is None:
        return ("release", "debug")
    if config not in ("release", "debug"):
        raise ImportError(f"STEEL_METAL_BUILD must be release or debug, got {config!r}")
    return (config,)


def _candidates() -> list[Path]:
    """An explicit library or build selection takes precedence over package discovery."""
    if os.environ.get(LIBRARY_ENV):
        return [Path(os.environ[LIBRARY_ENV])]
    package = Path(__file__).resolve().parent
    builds = [package.parents[1] / ".build" / c / "libSteelC.dylib" for c in build_configurations()]
    if "STEEL_METAL_BUILD" in os.environ:
        return builds
    return [package / "_lib" / "libSteelC.dylib", *builds]


def _load() -> ctypes.CDLL:
    candidates = _candidates()
    found = [path for path in candidates if path.exists()]
    if not found:
        tried = ", ".join(str(path) for path in candidates)
        raise ImportError(
            f"libSteelC.dylib not found (tried {tried}). Build it with "
            "`swift build -c release --product SteelC`, or set STEEL_METAL_LIB.")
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
        "steel_shader_directory": ([P(ctypes.c_char_p)], st),
        "steel_ground_desc_init": ([P(GroundDesc)], None),
        "steel_model_set_ground": ([vp, P(GroundDesc)], st),
        "steel_sim_reset_history": ([vp, P(ctypes.c_uint8), ctypes.c_uint64], st),
        "steel_sim_write_state": ([vp, ctypes.c_int32, P(ctypes.c_uint32), ctypes.c_uint64, P(Source), P(Source)], st),
        "steel_sim_branch": ([vp, ctypes.c_uint32, P(ctypes.c_uint32), ctypes.c_uint64], st),
        "steel_sim_snapshot": ([vp, P(ctypes.c_uint32), ctypes.c_uint64, P(vp)], st),
        "steel_sim_restore": ([vp, vp, P(ctypes.c_uint32), ctypes.c_uint64], st),
        "steel_snapshot_world_count": ([vp], ctypes.c_uint64),
        "steel_snapshot_destroy": ([vp], None),
        "steel_sim_step_async": ([vp, ctypes.c_uint32], st),
        "steel_sim_synchronize": ([vp], st),
        "steel_sim_get_contact_forces": ([vp, P(ContactForce), ctypes.c_uint64, P(ctypes.c_uint64)], st),
        "steel_sim_get_body_awake": ([vp, P(ctypes.c_uint8), ctypes.c_uint64], st),
        "steel_sim_get_world_status": ([vp, P(ctypes.c_uint8), ctypes.c_uint64], st),
        "steel_shape_desc_init": ([P(ShapeDesc)], None),
        "steel_model_add_closure": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P(Transform), P(Transform), ctypes.c_uint32], st),
        "steel_model_add_mimic": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_uint32], st),
        "steel_model_add_shape": ([vp, ctypes.c_int32, P(ShapeDesc), P(ctypes.c_int32)], st),
        "steel_model_filter_shape_pair": ([vp, ctypes.c_int32, ctypes.c_int32], st),
        "steel_model_link_count": ([vp], ctypes.c_uint32),
        "steel_model_shape_count": ([vp], ctypes.c_uint32),
        "steel_model_get_link_info": ([vp, ctypes.c_uint32, P(LinkInfo)], st),
        "steel_sim_get_link_info": ([vp, ctypes.c_uint32, P(LinkInfo)], st),
        "steel_load_options_init": ([P(LoadOptions)], None),
        "steel_model_load": ([ctypes.c_char_p, P(LoadOptions), P(vp)], st),
        "steel_model_prefers_colored": ([vp], ctypes.c_uint32),
        "steel_model_get_import_report": ([vp, P(ctypes.c_char_p)], st),
        "steel_last_error_element": ([], ctypes.c_char_p),
    }
    sigs.update({
        "steel_sim_update_link_frames": ([vp, ctypes.c_int32, ctypes.c_uint32, P(Transform), P(Transform)], st),
        "steel_sim_get_indexed_contact_forces": ([vp, P(ctypes.c_int32), ctypes.c_uint64, P(ctypes.c_float)], st),
        "steel_model_load_world": ([ctypes.c_char_p, P(LoadOptions), ctypes.c_uint32, P(vp)], st),
        "steel_sim_set_world_gravity": ([vp, P(ctypes.c_float), ctypes.c_uint32], st),
        "steel_sim_set_gravity_at_world": ([vp, ctypes.c_uint32, P(ctypes.c_float)], st),
        "steel_sim_set_body_inertia": ([vp, ctypes.c_int32, ctypes.c_uint32, ctypes.c_float, P(ctypes.c_float)], st),
        "steel_sim_update_joint_dof": ([vp, ctypes.c_int32, ctypes.c_uint32] + [P(ctypes.c_float)] * 5, st),
        "steel_sim_update_shape_material": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, P(ctypes.c_float), P(ctypes.c_float)], st),
        "steel_sim_set_iterations": ([vp, ctypes.c_uint32], st),
        "steel_model_set_free_armature": ([vp, ctypes.c_int32, P(ctypes.c_float)], st),
        "steel_sim_check_constraint_capacity": ([vp], st),
        "steel_sim_constraint_overflow": ([vp, P(ctypes.c_uint32), ctypes.c_uint32], st),
    })
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    if hasattr(lib, "steel_backward_cursor_destroy"):
        lib.steel_backward_cursor_destroy.argtypes = [vp]
        lib.steel_backward_cursor_destroy.restype = None
    if hasattr(lib, "steel_backward_release_buffer"):
        lib.steel_backward_release_buffer.argtypes = [vp]
        lib.steel_backward_release_buffer.restype = None
    if hasattr(lib, "steel_backward_destroy"):
        lib.steel_backward_destroy.argtypes = [vp]
        lib.steel_backward_destroy.restype = None
    optional = {
        "steel_backward_create_scene": [
            vp,
            P(ctypes.c_int32),
            P(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_int32,
            P(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int32,
            P(vp),
        ],
        "steel_backward_create_scene_with_barrier": [
            vp,
            P(ctypes.c_int32),
            P(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_int32,
            P(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int32,
            P(vp),
        ],
        "steel_backward_impulse_history_slots": [vp, P(ctypes.c_uint32)],
        "steel_backward_copy_impulse_history": [vp, ctypes.c_uint32, vp, ctypes.c_uint64],
        "steel_backward_anchor_points": [vp, ctypes.POINTER(ctypes.c_uint32)],
        "steel_backward_anchor_lineage": [
            vp,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            vp,
            vp,
        ],
        "steel_backward_copy_anchor_derivatives": [
            vp,
            ctypes.c_uint32,
            vp,
            ctypes.c_uint64,
        ],
        "steel_fd_sim_create": [vp, P(SimDesc), P(vp)],
        "steel_fd_configure": [
            vp,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
        ],
        "steel_fd_configure_directions": [
            vp, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, P(ctypes.c_float),
        ],
        "steel_sim_set_contact_refresh_substeps": [vp, ctypes.c_uint32],
        "steel_fd_velocity": [vp, P(vp)],
        "steel_backward_finish_batch": [P(vp), ctypes.c_uint32],
        "steel_backward_discard_batch": [P(vp), ctypes.c_uint32],
        "steel_backward_record_steps": [
            P(vp),
            ctypes.c_uint32,
            ctypes.c_int32,
            P(ctypes.c_double),
        ],
        "steel_backward_cursor_create": [P(vp), ctypes.c_uint32, P(vp)],
        "steel_backward_cursor_apply_host": [vp, ctypes.c_uint32, ctypes.c_uint32, vp, ctypes.c_uint64, vp],
        "steel_backward_cursor_apply_metal": [vp, ctypes.c_uint32, ctypes.c_uint32, vp, ctypes.c_uint64, ctypes.c_uint64, P(vp)],
        "steel_backward_apply_endpoint_sequence_metal": [P(vp), ctypes.c_uint32, vp, ctypes.c_uint64, ctypes.c_uint64, P(vp)],
        "steel_backward_apply_endpoint_sequence": [P(vp), ctypes.c_uint32, P(ctypes.c_float), ctypes.c_uint64,
                                                   P(ctypes.c_float), P(ctypes.c_double)],
        "steel_backward_apply_endpoint_sequence_with_residuals": [
            P(vp), ctypes.c_uint32, P(ctypes.c_float), ctypes.c_uint64, P(ctypes.c_float),
            P(ctypes.c_double), P(ctypes.c_float), ctypes.c_uint64,
        ],
        "steel_backward_has_executed_response": [vp, P(ctypes.c_uint32)],
        "steel_backward_set_implicit_regularization": [vp, ctypes.c_float],
        "steel_backward_has_constraint_response": [vp, P(ctypes.c_uint32)],
        "steel_backward_rigid_rotation_count": [vp, P(ctypes.c_uint32)],
        "steel_backward_get_contact_row_capacity": [vp, P(ctypes.c_uint32)],
        "steel_backward_recorded_buffer": [vp, ctypes.c_uint32, P(vp)],
        "steel_backward_get_contact_residuals": [vp, P(ctypes.c_float), ctypes.c_uint32],
        "steel_backward_get_normal_impulses": [vp, P(ctypes.c_float), ctypes.c_uint64],
        "steel_backward_step": [vp, ctypes.c_uint32, P(ctypes.c_double)],
        "steel_backward_apply": [
            vp,
            P(ctypes.c_float),
            ctypes.c_uint64,
            P(ctypes.c_float),
            ctypes.c_uint64,
            P(ctypes.c_float),
            P(ctypes.c_double),
        ],
        "steel_sim_serial_gpu_time": [vp, P(ctypes.c_double)],
    }
    for name, argtypes in optional.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = st
    abi = lib.steel_abi_version()
    if abi != ABI_VERSION:
        raise ImportError(f"{path} has C ABI version {abi}; this package expects {ABI_VERSION}")
    return lib


lib = _load()


library_path = Path(lib._name)


def check(status: int) -> None:
    """Raise the Python exception for a nonzero steel_status."""
    if status != 0:
        raise_for_status(status, lib.steel_last_error_message().decode("utf-8", "replace"),
                         lib.steel_last_error_element().decode("utf-8", "replace"))


def shader_directory() -> str:
    """The directory the library compiles its Metal shaders from."""
    out = ctypes.c_char_p()
    check(lib.steel_shader_directory(ctypes.byref(out)))
    return out.value.decode()
