# SPDX-License-Identifier: Apache-2.0
"""Write a Newton ``Model`` as a steel-webgpu scene folder (``scene.json`` + ``scene.bin``).

Adapted from steel-webgpu ``tools/newton_export.py`` (``hull_of``, ``shape_points`` and the body /
joint / shape blocks of ``export_model`` are copied from it, Apache-2.0). Differences from the
original, all additive so the browser reader still loads these folders:

- ``gravity`` comes from the model (the original hard-codes ``[0, 0, -9.81]``) and ``fps`` /
  ``substeps`` describe the golden's ``dt`` (``dt = 1 / fps / substeps``).
- ``solver`` holds the exact ``SolverSteel`` keyword arguments of the golden run.
- ``joints.qd``: initial joint velocities (the original carries only free-root twists).
- ``bodies.angular_damping`` / ``bodies.linear_damping`` always hold the values Steel applies
  (its built-in defaults when the model registers no ``steel:`` attributes).
- ``worlds``: ``world_count`` and the world of every body, joint, articulation and shape
  (``-1`` = global). The original format has no notion of worlds.
- No visual meshes, textures or the shared asset store (the golden scenes have only primitives).
"""

import json
import math
from pathlib import Path

import numpy as np

import newton

CYL_SEGMENTS = 24


def hull_of(points):
    """Convex hull as vertices + polygon faces (coplanar triangles merged)."""
    from scipy.spatial import ConvexHull

    points = np.asarray(points, dtype=np.float64)
    hull = ConvexHull(points)
    used = np.unique(hull.simplices)
    remap = {int(v): i for i, v in enumerate(used)}
    verts = points[used]
    planes = []  # (normal, offset, [triangles])
    for tri, eq in zip(hull.simplices, hull.equations, strict=True):
        n, d = eq[:3], -eq[3]
        for p in planes:
            if np.dot(p[0], n) > 1.0 - 1e-6 and abs(p[1] - d) < 1e-6:
                p[2].append(tri)
                break
        else:
            planes.append([n, d, [tri]])
    faces = []
    for n, d, tris in planes:
        ids = sorted({remap[int(v)] for t in tris for v in t})
        c = verts[ids].mean(axis=0)
        u = verts[ids[0]] - c
        u /= np.linalg.norm(u) + 1e-30
        w = np.cross(n, u)
        ids.sort(key=lambda i: math.atan2(np.dot(verts[i] - c, w), np.dot(verts[i] - c, u)))
        faces.append({"n": n.tolist(), "d": float(d), "v": ids})
    return verts, faces


def shape_points(model, s):
    t = int(model.shape_type.numpy()[s])
    scale = model.shape_scale.numpy()[s]
    G = newton.GeoType
    if t == G.BOX:
        hx, hy, hz = scale
        return np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    if t == G.CYLINDER:
        r, h = scale[0], scale[1]
        a = np.arange(CYL_SEGMENTS) * 2 * math.pi / CYL_SEGMENTS
        ring = np.column_stack([r * np.cos(a), r * np.sin(a)])
        return np.vstack([np.column_stack([ring, np.full(len(a), z)]) for z in (-h, h)])
    if t == G.CAPSULE:
        r, h = scale[0], scale[1]
        pts = []
        for z0, sgn in ((h, 1), (-h, -1)):
            for el in np.linspace(0, math.pi / 2, 4):
                for az in np.arange(12) * 2 * math.pi / 12:
                    pts.append([r * math.cos(el) * math.cos(az), r * math.cos(el) * math.sin(az), z0 + sgn * r * math.sin(el)])
        return np.unique(np.round(np.array(pts), 9), axis=0)
    if t == G.SPHERE:
        r = scale[0]
        pts = []
        for el in np.linspace(-math.pi / 2, math.pi / 2, 7):
            for az in np.arange(12) * 2 * math.pi / 12:
                pts.append([r * math.cos(el) * math.cos(az), r * math.cos(el) * math.sin(az), r * math.sin(el)])
        return np.unique(np.round(np.array(pts), 9), axis=0)
    raise ValueError(f"unsupported shape type {t}")


def export_scene(model, out, *, name, solver_options, fps, substeps, iterations, body_twist, angular_damping,
                 linear_damping, info=None):
    """Write ``scene.json`` and ``scene.bin`` for ``model`` (initial state = ``model.joint_q`` / ``joint_qd``)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    G = newton.GeoType
    blob = bytearray()

    def put(arr, dtype):
        nonlocal blob
        a = np.ascontiguousarray(arr, dtype=dtype)
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob += a.tobytes()
        return {"off": off, "n": int(a.size)}

    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy()
    bodies = {
        "count": model.body_count,
        "mass": model.body_mass.numpy().tolist(),
        "inertia": model.body_inertia.numpy().reshape(-1, 9).tolist(),
        "com": model.body_com.numpy().tolist(),
        "q": body_q.tolist(),
        "twist": np.asarray(body_twist, dtype=np.float64).reshape(model.body_count, 6).tolist(),
        "label": list(model.body_label),
        "kinematic": ((model.body_flags.numpy() & int(newton.BodyFlags.KINEMATIC)) != 0).tolist(),
        "no_gravity": model.body_disable_gravity.numpy().astype(bool).tolist()
        if getattr(model, "body_disable_gravity", None) is not None
        else [],
        "angular_damping": [float(v) for v in angular_damping],
        "linear_damping": [float(v) for v in linear_damping],
    }
    jt = model.joint_type.numpy()
    joints = {
        "count": model.joint_count,
        "type": jt.tolist(),
        "parent": model.joint_parent.numpy().tolist(),
        "child": model.joint_child.numpy().tolist(),
        "X_p": model.joint_X_p.numpy().tolist(),
        "X_c": model.joint_X_c.numpy().tolist(),
        "axis": model.joint_axis.numpy().tolist(),
        "dof_dim": model.joint_dof_dim.numpy().tolist(),
        "q_start": model.joint_q_start.numpy().tolist(),
        "qd_start": model.joint_qd_start.numpy().tolist(),
        "articulation": model.joint_articulation.numpy().tolist(),
        "q": model.joint_q.numpy().tolist(),
        "qd": model.joint_qd.numpy().tolist(),
        "armature": model.joint_armature.numpy().tolist(),
        "ke": model.joint_target_ke.numpy().tolist(),
        "kd": model.joint_target_kd.numpy().tolist(),
        "effort": model.joint_effort_limit.numpy().tolist(),
        "lower": model.joint_limit_lower.numpy().tolist(),
        "upper": model.joint_limit_upper.numpy().tolist(),
        "vel_limit": model.joint_velocity_limit.numpy().tolist(),
        "friction": model.joint_friction.numpy().tolist(),
        "friction_load_coefficient": [],
        "spring_stiffness": model.joint_spring_stiffness.numpy().tolist()
        if getattr(model, "joint_spring_stiffness", None) is not None
        else [],
        "spring_ref": model.joint_spring_ref.numpy().tolist() if getattr(model, "joint_spring_ref", None) is not None else [],
        "passive_damping": model.joint_damping.numpy().tolist() if model.joint_damping is not None else [],
        "target_q": model.joint_target_q.numpy().tolist(),
        "target_qd": model.joint_target_qd.numpy().tolist(),
        "target_mode": model.joint_target_mode.numpy().tolist() if hasattr(model, "joint_target_mode") else [],
        "damping": model.joint_target_kd.numpy().tolist(),
        "articulation_start": model.articulation_start.numpy().tolist(),
        "label": list(model.joint_label),
        "mimic_joint": [],
        "mimic_coeffs": [],
    }
    flags = model.shape_flags.numpy()
    stype = model.shape_type.numpy()
    sbody = model.shape_body.numpy()
    sxf = model.shape_transform.numpy()
    mu = model.shape_material_mu.numpy()
    restitution = model.shape_material_restitution.numpy()
    mu_torsional = model.shape_material_mu_torsional.numpy()
    mu_rolling = model.shape_material_mu_rolling.numpy()
    shape_ke = model.shape_material_ke.numpy()
    shape_kd = model.shape_material_kd.numpy()
    gap = model.shape_gap.numpy()
    groups = model.shape_collision_group.numpy()
    worlds = model.shape_world.numpy()
    hull_cache = {}
    shapes = []
    for s in range(model.shape_count):
        collide = bool(flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES))
        t = int(stype[s])
        entry = {"sid": s, "body": int(sbody[s]), "xf": sxf[s].tolist(), "type": t, "color": [0.7, 0.7, 0.7]}
        material = {
            "mu": float(mu[s]),
            "gap": float(gap[s]),
            "restitution": float(restitution[s]),
            "mu_torsional": float(mu_torsional[s]),
            "mu_rolling": float(mu_rolling[s]),
            "group": int(groups[s]),
            "condim": 3,
            "ke": float(shape_ke[s]),
            "kd": float(shape_kd[s]),
            "torsion_radius": 0.0,
            "world": int(worlds[s]),
        }
        if t == G.PLANE:
            entry.update(plane=True, **material)
            shapes.append(entry)
            continue
        if not collide:
            continue
        scale = model.shape_scale.numpy()[s]
        key = (t, tuple(np.round(scale, 9)))
        if key not in hull_cache:
            verts, faces = hull_of(shape_points(model, s))
            fv, fstart, fn = [], [], []
            for f in faces:
                fstart.append(len(fv))
                fv.extend(f["v"])
                fn.extend(f["n"] + [f["d"]])
            hull_cache[key] = {
                "verts": put(verts, np.float32),
                "face_planes": put(fn, np.float32),
                "face_start": put(fstart + [len(fv)], np.uint32),
                "face_verts": put(fv, np.uint32),
                "nv": len(verts),
                "nf": len(faces),
            }
        entry.update(hull=hull_cache[key], visible=bool(flags[s] & int(newton.ShapeFlags.VISIBLE)), **material)
        # Primitive parameters for every analytic type (the original keeps only sphere and capsule;
        # "box" is an addition: half extents).
        if t == G.SPHERE:
            entry["prim"] = {"kind": 1, "r": float(scale[0]), "h": 0.0}
        elif t == G.CAPSULE:
            entry["prim"] = {"kind": 2, "r": float(scale[0]), "h": float(scale[1])}
        elif t == G.BOX:
            entry["box"] = [float(v) for v in scale]
        shapes.append(entry)
    index = {e["sid"]: i for i, e in enumerate(shapes)}
    filters = sorted(
        {tuple(sorted((index[a], index[c]))) for a, c in model.shape_collision_filter_pairs if a in index and c in index}
    )
    scene = {
        "gravity": [float(v) for v in np.asarray(model.gravity.numpy()).reshape(-1, 3)[0]],
        "fps": fps,
        "substeps": substeps,
        "iterations": iterations,
        "bodies": bodies,
        "joints": joints,
        "shapes": shapes,
        "visuals": [],
        "filters": [list(p) for p in filters],
        "mimics": [],
        "targets": put(np.zeros((0, 1), np.float32), np.float32),
        "target_frames": 0,
        "driven": 0,
        "targets_held": False,
        "mouse_drag": False,
        "integral_count": 0,
        "demo": name,
        "control": None,
        "solver": {"substeps": substeps, "iterations": iterations, **solver_options},
        "info": json.loads(json.dumps(info or {}, default=lambda o: np.asarray(o).tolist())),
        "joint_type_names": {m.name: int(m.value) for m in newton.JointType},
        "geo_type_names": {m.name: int(m.value) for m in newton.GeoType},
        "worlds": {
            "count": int(model.world_count),
            "body": model.body_world.numpy().tolist(),
            "joint": model.joint_world.numpy().tolist(),
            "articulation": model.articulation_world.numpy().tolist(),
            "shape": model.shape_world.numpy().tolist(),
        },
    }
    (out / "scene.json").write_text(json.dumps(scene, indent=None, separators=(",", ":")) + "\n")
    (out / "scene.bin").write_bytes(bytes(blob))
    return scene
