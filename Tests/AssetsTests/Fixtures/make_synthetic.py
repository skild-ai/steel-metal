# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0
"""Write the `synthetic_driven` fixture: a tiny hand-made scene in the steel-webgpu format.

None of the small exported scenes carries baked targets or visual meshes (those come only with the
robot scenes, which bundle third-party models), so this one exercises them: two revolute links driven
by 3 frames of targets, an inline visual mesh with UVs in scene.bin, a shared visual mesh file with
u16 indices and UVs (odd index count, so the UV block is padded), and a visual-only hull.

    python3 make_synthetic.py   # from this folder; rewrites synthetic_driven/ and shared/
"""

import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "synthetic_driven"
SHARED = HERE / "shared" / "meshes"

blob = bytearray()


def put(values, fmt):
    while len(blob) % 4:
        blob.append(0)
    off = len(blob)
    blob.extend(struct.pack("<%d%s" % (len(values), fmt), *values))
    return {"off": off, "n": len(values)}


def box_hull(hx, hy, hz, planes=True):
    verts = [(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    idx = {v: i for i, v in enumerate(verts)}

    def v(sx, sy, sz):
        return idx[(sx * hx, sy * hy, sz * hz)]

    # Counter-clockwise seen from outside.
    faces = [
        ((1, 0, 0), hx, [v(1, -1, -1), v(1, 1, -1), v(1, 1, 1), v(1, -1, 1)]),
        ((-1, 0, 0), hx, [v(-1, -1, -1), v(-1, -1, 1), v(-1, 1, 1), v(-1, 1, -1)]),
        ((0, 1, 0), hy, [v(-1, 1, -1), v(-1, 1, 1), v(1, 1, 1), v(1, 1, -1)]),
        ((0, -1, 0), hy, [v(-1, -1, -1), v(1, -1, -1), v(1, -1, 1), v(-1, -1, 1)]),
        ((0, 0, 1), hz, [v(-1, -1, 1), v(1, -1, 1), v(1, 1, 1), v(-1, 1, 1)]),
        ((0, 0, -1), hz, [v(-1, -1, -1), v(-1, 1, -1), v(1, 1, -1), v(1, -1, -1)]),
    ]
    starts, fv, fp = [], [], []
    for n, d, ids in faces:
        starts.append(len(fv))
        fv.extend(ids)
        fp.extend([*n, d])
    starts.append(len(fv))
    ref = {"verts": put([c for p in verts for c in p], "f")}
    if planes:
        ref["face_planes"] = put(fp, "f")
    ref.update(face_start=put(starts, "I"), face_verts=put(fv, "I"), nv=len(verts), nf=len(faces))
    return ref


I_BOX = [0.001, 0.0, 0.0, 0.0, 0.002, 0.0, 0.0, 0.0, 0.003]
link_hull = box_hull(0.05, 0.02, 0.15)
visual_hull = box_hull(0.03, 0.03, 0.03, planes=False)
inline_mesh = {
    "v": put([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], "f"),
    "i": put([0, 1, 2, 0, 2, 3], "I"),
    "uv": put([0, 0, 1, 0, 0, 1, 1, 1], "f"),
}
# 2 driven dofs x 3 frames.
targets = put([0.0, 0.0, 0.5, -0.25, 1.0, -0.5], "f")

# Shared mesh file: 3 positions, 3 u16 indices (6 bytes, padded to 8), 3 uv pairs.
SHARED.mkdir(parents=True, exist_ok=True)
pos = struct.pack("<9f", 0, 0, 0, 2, 0, 0, 0, 2, 0)
ind = struct.pack("<3H", 0, 1, 2) + b"\0\0"
uvs = struct.pack("<6f", 0, 0, 1, 0, 0, 1)
(SHARED / "triangle.bin").write_bytes(pos + ind + uvs)

steel = {"mu": 0.8, "gap": 0.01, "restitution": 0.0, "mu_torsional": 0.005, "mu_rolling": 0.0001, "group": 1,
         "condim": 3, "ke": 2500.0, "kd": 100.0, "torsion_radius": 0.0, "world": -1}
scene = {
    "gravity": [0.0, 0.0, -9.81],
    "fps": 60,
    "substeps": 8,
    "iterations": 16,
    "bodies": {
        "count": 2,
        "mass": [1.5, 0.75],
        "inertia": [I_BOX, I_BOX],
        "com": [[0.0, 0.0, -0.15], [0.0, 0.0, -0.15]],
        "q": [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 1.0]],
        "twist": [[0.0] * 6, [0.0] * 6],
        "label": ["upper", "lower"],
        "kinematic": [False, False],
        "no_gravity": [False, True],
    },
    "joints": {
        "count": 2, "type": [1, 1], "parent": [-1, 0], "child": [0, 1],
        "X_p": [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, -0.3, 0.0, 0.0, 0.0, 1.0]],
        "X_c": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        "axis": [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], "dof_dim": [[0, 1], [0, 1]],
        "mimic_joint": [-1, -1], "mimic_coeffs": [[0.0, 1.0], [0.0, 1.0]],
        "q_start": [0, 1, 2], "qd_start": [0, 1, 2], "articulation": [0, 0], "q": [0.0, 0.0],
        "armature": [0.01, 0.01], "ke": [400.0, 200.0], "kd": [20.0, 10.0], "effort": [50.0, 25.0],
        "lower": [-1.5, -2.0], "upper": [1.5, 2.0], "vel_limit": [1000000.0, 1000000.0], "friction": [0.0, 0.0],
        "friction_load_coefficient": [], "spring_stiffness": [0.0, 3.0], "spring_ref": [0.0, 0.25],
        "passive_damping": [0.0, 0.1], "target_q": [0.0, 0.0], "target_qd": [0.0, 0.0], "target_mode": [1, 1],
        "damping": [20.0, 10.0], "articulation_start": [0, 2], "label": ["shoulder", "elbow"],
    },
    "shapes": [
        {"sid": 0, "body": -1, "xf": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "type": 1, "color": [0.1, 0.1, 0.1],
         "plane": True, **steel},
        {"sid": 1, "body": 0, "xf": [0.0, 0.0, -0.15, 0.0, 0.0, 0.0, 1.0], "type": 7, "color": [0.9, 0.6, 0.2],
         "hull": link_hull, "visible": True, **steel},
        {"sid": 2, "body": 1, "xf": [0.0, 0.0, -0.15, 0.0, 0.0, 0.0, 1.0], "type": 7, "color": [0.1, 0.4, 0.7],
         "hull": link_hull, "visible": False, **steel},
    ],
    "visuals": [
        {"body": 0, "xf": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "color": [1.0, 0.0, 0.0], "mesh": inline_mesh},
        {"body": 1, "xf": [0.0, 0.0, -0.3, 0.0, 0.0, 0.0, 1.0], "color": [0.0, 1.0, 0.0],
         "mesh": {"file": "../shared/meshes/triangle.bin", "nv": 3, "ni": 3, "index": "u16", "uv": True, "crease": True}},
        {"body": -1, "xf": [0.5, 0.0, 0.03, 0.0, 0.0, 0.0, 1.0], "color": [0.0, 0.0, 1.0], "hull": visual_hull},
    ],
    "filters": [[1, 2]],
    "mimics": [],
    "targets": targets,
    "target_frames": 3,
    "driven": 2,
    "targets_held": False,
    "mouse_drag": "all",
    "integral_count": 1,
    "demo": "synthetic_driven",
    "control": {"type": "fader", "fader_q": 0, "wheel_v": 1, "travel": 0.24, "max_speed": 6.0},
    "solver": {"substeps": 8, "iterations": 16, "enable_joint_friction": False, "enable_joint_velocity_limits": False,
               "enable_joint_limits": True, "drive_mode": "rows", "contact_regularization": 0.005},
    "info": {"about": "Synthetic fixture for SteelSceneIO tests.", "camera": {"eye": [1.0, -2.0, 1.0], "target": [0.0, 0.0, 0.5]}},
    "joint_type_names": {"PRISMATIC": 0, "REVOLUTE": 1, "BALL": 2, "FIXED": 3, "FREE": 4, "DISTANCE": 5, "D6": 6, "CABLE": 7},
    "geo_type_names": {"NONE": 0, "PLANE": 1, "HFIELD": 2, "SPHERE": 3, "CAPSULE": 4, "ELLIPSOID": 5, "CYLINDER": 6,
                       "BOX": 7, "MESH": 8, "CONE": 9, "CONVEX_MESH": 10, "GAUSSIAN": 11},
}
OUT.mkdir(exist_ok=True)
(OUT / "scene.json").write_text(json.dumps(scene))
(OUT / "scene.bin").write_bytes(bytes(blob))
print(f"scene.bin {len(blob)} bytes; targets at {targets['off']}")
