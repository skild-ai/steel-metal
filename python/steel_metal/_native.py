"""ctypes bindings for libSteelC (Sources/SteelC/CSteel/include/steel.h)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from .errors import NotAvailableError, raise_for_status

ABI_VERSION = 6

FRICTION_LAW = {"preset": 0, "material": 1, "fixed_normal": 2, "bisection": 3,
                "bisection_desaxce": 4, "bisection_de_saxce": 4, "coulomb_newton": 5}

c_float3 = ctypes.c_float * 3
c_float4 = ctypes.c_float * 4
c_int64x4 = ctypes.c_int64 * 4


class StepSettings(ctypes.Structure):
    _fields_ = [(name, ctypes.POINTER(ctypes.c_float)) for name in
                ("baumgarte", "relaxation", "contact_warmstart_decay", "restitution_velocity_threshold",
                 "contact_speculative_scale", "contact_gap_gate", "contact_friction_gap_max")]
    _fields_ += [("velocity_drive_mode", ctypes.POINTER(ctypes.c_int32))]


class ShapeMaterialUpdate(ctypes.Structure):
    _fields_ = [(name, ctypes.POINTER(ctypes.c_float)) for name in
                ("friction", "restitution", "adhesion", "torsional_friction", "rolling_friction")]
    _fields_ += [("contact_dimension", ctypes.POINTER(ctypes.c_int32))]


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
        ("vertex_count", ctypes.c_uint32), ("adhesion", ctypes.c_float),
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
        ("contact_response", ctypes.c_int32),
        ("options_preset", ctypes.c_int32),
        ("failure_policy", ctypes.c_int32),
        ("contacts", ctypes.c_int32),
        ("link_mass_scale", ctypes.POINTER(ctypes.c_float)),
        ("link_friction", ctypes.POINTER(ctypes.c_float)),
        ("drive_gain_scale", ctypes.POINTER(ctypes.c_float)),
        ("friction_law", ctypes.c_int32),
        ("nesterov", ctypes.c_int32),
        ("propagation_same_articulation_rows", ctypes.c_int32),
        ("bilateral_preelimination", ctypes.c_int32),
        ("bilateral_include_mimics", ctypes.c_int32),
        ("sleeping", ctypes.c_int32),
        ("sleep_steps", ctypes.c_uint32),
        ("sleep_linear_speed", ctypes.c_float),
        ("sleep_angular_speed", ctypes.c_float), ("sleep_quiet_time", ctypes.c_float),
        ("contact_regularization", ctypes.c_float), ("observables", ctypes.c_uint32),
    ]


class ConstraintLimits(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "struct_size", "articulation", "free_body", "propagation", "row_watermark", "warn_constraint_overflow")]


class SolverOverrides(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("contact_warmstart", ctypes.c_int32),
        ("contact_warmstart_decay", ctypes.c_float), ("friction_anchor_beta", ctypes.c_float),
        ("contact_friction_position_iterations", ctypes.c_int32), ("contact_friction_gap_max", ctypes.c_float),
        ("contact_compliance", ctypes.c_int32), ("row_schedule", ctypes.c_int32),
        ("propagation_color_order", ctypes.c_int32), ("sleep_skip_constraints", ctypes.c_int32),
        ("contact_gap_gate", ctypes.c_float), ("joint_limit_activation_gap", ctypes.c_float), ("fuse_joint_velocity_limits", ctypes.c_int32),
        ("free_rigid_torsional_friction", ctypes.c_float), ("free_rigid_rolling_friction", ctypes.c_float),
        ("update_mass_matrix_interval", ctypes.c_int32), ("deterministic", ctypes.c_int32),
        ("body_pair_reduction", ctypes.c_int32), ("reduce_heightfield_contacts", ctypes.c_int32), ("body_pair_cell_size", ctypes.c_float),
        ("contact_matching", ctypes.c_int32), ("contact_matching_body_frame", ctypes.c_int32),
        ("contact_matching_pos_threshold", ctypes.c_float), ("contact_matching_normal_dot_threshold", ctypes.c_float),
        ("speculative_contact_gap_max", ctypes.c_float),
    ]


class ContactMatch(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in ("world", "shape_a", "shape_b", "index", "previous_index")] + [("feature", ctypes.c_uint32)]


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


JOINT = {"prismatic": 0, "revolute": 1, "fixed": 2, "free": 3, "ball": 4, "d6": 5, "distance": 6}
SHAPE = {"plane": 9, "none": 0, "sphere": 1, "box": 2, "capsule": 3, "torus": 4, "convex_hull": 5, "cylinder": 6, "cone": 7, "ellipsoid": 8}
JOINT_NAMES = {code: name for name, code in JOINT.items()}
CONTACTS = {"auto": 0, "built-in": 1, "pipeline": 2}
CONTACT_NAMES = {code: name for name, code in CONTACTS.items()} | {3: "colored"}
CONTACT_RESPONSE = {"immediate": 0, "propagation": 1, "scene": 2, "auto": 3}
PRESET = {"default": 0, "newton": 1, "scene": 2}
FAILURE_POLICY = {"raise": 0, "isolate": 1, "reset": 2}
BUFFER = {"joint_q": 0, "joint_qd": 1, "target_pos": 2, "target_vel": 3, "joint_torque": 4,
          "body_position": 5, "body_rotation": 6, "body_wrench": 7}
INPUTS = ("target_pos", "target_vel", "joint_torque", "body_wrench")
STATE_CURRENT, STATE_RESET = 0, 1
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
        "steel_model_set_ground_adhesion": ([vp, ctypes.c_float], st),
        "steel_model_set_ground": ([vp, ctypes.c_int32, ctypes.c_float, ctypes.c_float], st),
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
        "steel_sim_get_body_parent_forces": ([vp, P(ctypes.c_float), ctypes.c_uint64], st),
        "steel_sim_constraint_counts": ([vp, P(ctypes.c_uint32), P(ctypes.c_uint32)], st),
        "steel_sim_update_mimic": ([vp, ctypes.c_uint32, P(ctypes.c_float), P(ctypes.c_float), ctypes.c_int32], st),
        "steel_sim_update_loop_closure": ([vp, ctypes.c_uint32, ctypes.c_int32] + [P(ctypes.c_float)] * 5, st),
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
    # ABI 6 libraries may predate these additive features.
    optional = {
        "steel_sim_imported_equality_count": ([vp, P(ctypes.c_uint32)], st),
        "steel_sim_set_imported_equality_enabled": ([vp, ctypes.c_uint32, ctypes.c_uint32], st),
        "steel_sim_update_body_motion": ([vp, ctypes.c_int32, ctypes.c_uint32] + [P(ctypes.c_float)] * 5, st),
        "steel_sim_set_body_kinematic": ([vp, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32], st),
        "steel_sim_set_body_gravity": ([vp, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32], st),
        "steel_sim_update_link_frames": ([vp, ctypes.c_int32, ctypes.c_uint32, P(Transform), P(Transform), P(ctypes.c_float)], st),
        "steel_sim_set_joint_limits": ([vp, ctypes.c_int32, ctypes.c_uint32] + [P(ctypes.c_float)] * 3, st),
        "steel_sim_get_determinism": ([vp, P(ctypes.c_int32)], st),
        "steel_sim_get_contact_matches": ([vp, ctypes.c_uint32, P(ContactMatch), ctypes.c_uint64, P(ctypes.c_uint64)], st),
        "steel_sim_get_indexed_contact_forces": ([vp, P(ctypes.c_int32), ctypes.c_uint64, P(ctypes.c_float)], st),
        "steel_model_load_world": ([ctypes.c_char_p, P(LoadOptions), ctypes.c_uint32, P(vp)], st),
        "steel_sim_set_world_gravity": ([vp, P(ctypes.c_float), ctypes.c_uint32], st),
        "steel_sim_set_gravity_at_world": ([vp, ctypes.c_uint32, P(ctypes.c_float)], st),
        "steel_sim_set_body_inertia": ([vp, ctypes.c_int32, ctypes.c_uint32, ctypes.c_float, P(ctypes.c_float)], st),
        "steel_sim_set_body_inertia_tensor": ([vp, ctypes.c_int32, ctypes.c_uint32, ctypes.c_float, P(ctypes.c_float)], st),
        "steel_sim_update_mimic_world": ([vp, ctypes.c_int32, ctypes.c_uint32, P(ctypes.c_float), P(ctypes.c_float), ctypes.c_int32], st),
        "steel_sim_update_loop_closure_world": ([vp, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32] + [P(ctypes.c_float)] * 5, st),
        "steel_sim_set_joint_axis": ([vp, ctypes.c_int32, ctypes.c_uint32, P(ctypes.c_float)], st),
        "steel_sim_set_joint_limits_and_effort": ([vp, ctypes.c_int32, ctypes.c_uint32] + [P(ctypes.c_float)] * 3 + [ctypes.c_float], st),
        "steel_sim_set_joint_friction": ([vp, ctypes.c_int32, ctypes.c_uint32] + [P(ctypes.c_float)] * 2, st),
        "steel_sim_update_joint_dof": ([vp, ctypes.c_int32, ctypes.c_uint32] + [P(ctypes.c_float)] * 6, st),
        "steel_sim_update_shape_geometry_properties": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
            P(Transform), ctypes.c_int32, ctypes.c_uint32, P(ctypes.c_float), P(ctypes.c_float)], st),
        "steel_sim_update_shape_geometry": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, P(Transform), ctypes.c_int32, ctypes.c_uint32], st),
        "steel_model_set_shape_surface_margin": ([vp, ctypes.c_int32, ctypes.c_uint32, ctypes.c_float], st),
        "steel_model_set_shape_contact_dimension": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32], st),
        "steel_sim_update_shape_properties_v2": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, P(ShapeMaterialUpdate), P(ctypes.c_float)], st),
        "steel_sim_update_shape_properties": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, P(ShapeMaterialUpdate)], st),
        "steel_sim_update_shape_material": ([vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, P(ctypes.c_float), P(ctypes.c_float)], st),
    }
    sigs.update({name: signature for name, signature in optional.items() if hasattr(lib, name)})
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    abi = lib.steel_abi_version()
    if abi != ABI_VERSION:
        raise ImportError(f"{path} has C ABI version {abi}; this package expects {ABI_VERSION}")
    if hasattr(lib, "steel_sim_update_step_settings"):
        lib.steel_sim_update_step_settings.argtypes = [vp, P(StepSettings)]
        lib.steel_sim_update_step_settings.restype = st
    if hasattr(lib, "steel_model_add_heightfield"):
        lib.steel_model_add_heightfield.argtypes = [
            vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float, P(ctypes.c_float),
            ctypes.c_uint64, P(Transform), ctypes.c_float, ctypes.c_float, ctypes.c_float]
        lib.steel_model_add_heightfield.restype = st
    if hasattr(lib, "steel_model_set_free_armature"):
        lib.steel_model_set_free_armature.argtypes = [vp, ctypes.c_int32, ctypes.POINTER(ctypes.c_float)]
        lib.steel_model_set_free_armature.restype = st
    if hasattr(lib, "steel_model_set_shape_angular_friction"):
        lib.steel_model_set_shape_angular_friction.argtypes = [vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float]
        lib.steel_model_set_shape_angular_friction.restype = st
    if hasattr(lib, "steel_model_set_shape_gap"):
        lib.steel_model_set_shape_gap.argtypes = [vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
        lib.steel_model_set_shape_gap.restype = st
    if hasattr(lib, "steel_model_set_shape_torsion_radius"):
        lib.steel_model_set_shape_torsion_radius.argtypes = [vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
        lib.steel_model_set_shape_torsion_radius.restype = st
    if hasattr(lib, "steel_sim_get_warn_constraint_overflow"):
        lib.steel_sim_get_warn_constraint_overflow.argtypes = [vp, P(ctypes.c_uint32)]
        lib.steel_sim_get_warn_constraint_overflow.restype = st
    if hasattr(lib, "steel_sim_create_with_constraint_limits"):
        for name, args in {
            "steel_sim_create_with_constraint_limits": [vp, P(SimDesc), ctypes.c_uint32, P(SolverOverrides), P(ConstraintLimits), P(vp)],
            "steel_sim_snapshot_constraint_status": [vp],
            "steel_sim_check_constraint_capacity": [vp, ctypes.c_uint32],
            "steel_sim_set_warn_constraint_overflow": [vp, ctypes.c_uint32],
            "steel_sim_constraint_overflow": [vp, P(ctypes.c_uint32), ctypes.c_uint32],
            "steel_sim_constraint_watermarks": [vp, P(ctypes.c_uint32), ctypes.c_uint32],
        }.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = args, st
    if hasattr(lib, "steel_sim_create_with_options"):
        lib.steel_solver_overrides_init.argtypes = [P(SolverOverrides)]
        lib.steel_solver_overrides_init.restype = None
        lib.steel_sim_create_with_options.argtypes = [vp, P(SimDesc), ctypes.c_uint32, P(SolverOverrides), P(vp)]
        lib.steel_sim_create_with_options.restype = st
    if hasattr(lib, "steel_sim_create_colored"):
        lib.steel_sim_create_colored.argtypes = lib.steel_sim_create.argtypes
        lib.steel_sim_create_colored.restype = lib.steel_sim_create.restype
    return lib


lib = _load()


def require_symbol(name: str):
    function = getattr(lib, name, None)
    if function is None:
        raise NotAvailableError(f"The loaded SteelC library predates {name}; rebuild SteelC to use this feature")
    return function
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
