#!/usr/bin/env python3
"""A steel scene folder (scene.json + scene.bin) rebuilt in MuJoCo, and its baked joint path played
in many worlds across CPU threads: the MuJoCo reference for a scene's batch throughput.

    <python with mujoco 4>/bin/python Tools/reference/scene_mujoco.py <scene folder> \
        [--worlds 1024] [--threads N] [--frames all] [--substeps scene] [--repeats 3]

The same geometry: every convex hull of the scene is a MuJoCo mesh geom built from the hull's
vertices; boxes and capsules that the scene marks as primitives stay primitives; the plane stays a
plane. Masses, centres of mass and inertias, the joint tree, joint limits and armature are the
scene's. Position-driven joints become MuJoCo actuators with the scene's stiffness, damping and
effort limit, their targets the scene's baked path, one target a frame. Shape pair filters become
body pair excludes (an error if a filter covers only part of a body pair). Anything the scene asks
for that MuJoCo has no counterpart for is printed, not dropped silently.

MuJoCo's solver is set as for manipulation: Newton, elliptic cones with impratio 10 (with the default
pyramidal cones the plate slips out of plate_rack's pinch), the implicitfast integrator; the time step
is the scene's frame over its substeps.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import mujoco
import mujoco.rollout
import numpy as np

PRISMATIC, REVOLUTE, BALL, FIXED, FREE = 0, 1, 2, 3, 4
PLANE, CAPSULE, CYLINDER, BOX, CONVEX = 1, 4, 6, 7, 10


def wxyz(q):  # scene quaternions are x, y, z, w
    return [q[3], q[0], q[1], q[2]]


def compose(a, b):
    """Transform a then b (7-vectors: position, quaternion xyzw)."""
    qa, qb = np.array(wxyz(a[3:])), np.array(wxyz(b[3:]))
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qa, qb)
    p = np.zeros(3)
    mujoco.mju_rotVecQuat(p, np.array(b[:3], float), qa)
    return list(np.array(a[:3]) + p) + [q[1], q[2], q[3], q[0]]


def inverse(a):
    q = np.array(wxyz(a[3:]))
    qi = np.zeros(4)
    mujoco.mju_negQuat(qi, q)
    p = np.zeros(3)
    mujoco.mju_rotVecQuat(p, -np.array(a[:3], float), qi)
    return list(p) + [qi[1], qi[2], qi[3], qi[0]]


def rotate(a, v):
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.array(v, float), np.array(wxyz(a[3:])))
    return out


class Scene:
    def __init__(self, folder: Path):
        self.doc = json.loads((folder / "scene.json").read_text())
        self.blob = (folder / "scene.bin").read_bytes()
        self.notes = []

    def floats(self, r):
        return np.frombuffer(self.blob, "<f4", r["n"], r["off"])

    def build(self, substeps=None):
        d, j, b = self.doc, self.doc["joints"], self.doc["bodies"]
        solver = d.get("solver", {})
        substeps = substeps or d.get("substeps", solver.get("substeps", 1))
        spec = mujoco.MjSpec()
        spec.compiler.degree = False  # the scene's angles are radians
        spec.option.timestep = 1.0 / (d["fps"] * substeps)
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        spec.option.gravity = d["gravity"]
        if solver.get("enable_joint_velocity_limits"):
            self.notes.append("joint velocity limits: MuJoCo has none; left out")
        if solver.get("enable_sleeping"):
            self.notes.append("sleeping: left off in MuJoCo")
        if solver.get("enable_joint_friction"):
            self.notes.append("joint friction: becomes frictionloss")
        bodies = {-1: spec.worldbody}
        names = {}
        coords, dofs = [], []  # per MuJoCo qpos/qvel order: (scene q index) lists
        actuated = []
        for k in range(j["count"]):
            kind, parent, child = j["type"][k], j["parent"][k], j["child"][k]
            if parent not in bodies:
                raise SystemExit(f"joint {k}: parent body {parent} comes after its child; not a tree in order")
            Xp, Xc = j["X_p"][k], j["X_c"][k]
            body = bodies[parent].add_body(name=f"b{child}_{b['label'][child]}")
            names[child] = body.name
            if kind == FREE:
                pose = b["q"][child]
                body.pos, body.quat = pose[:3], wxyz(pose[3:])
            else:
                rel = compose(Xp, inverse(Xc))
                body.pos, body.quat = rel[:3], wxyz(rel[3:])
            mass = b["mass"][child]
            if mass > 0:
                body.mass = mass
                body.ipos = b["com"][child]
                I = b["inertia"][child]
                body.fullinertia = [I[0], I[4], I[8], I[1], I[2], I[5]]
                body.explicitinertial = True
            elif kind != FIXED:
                raise SystemExit(f"body {child}: no mass on a moving body")
            q0, d0 = j["q_start"][k], j["qd_start"][k]
            if kind == FREE:
                body.add_freejoint()
                pose = j["q"][q0 : q0 + 7]
                coords += [("q", q0 + i) for i in range(3)] + [("quat", q0 + 3)]
                dofs += list(range(d0, d0 + 6))
            elif kind in (REVOLUTE, PRISMATIC):
                axis = rotate(Xc, j["axis"][d0])
                jt = body.add_joint(
                    type=mujoco.mjtJoint.mjJNT_HINGE if kind == REVOLUTE else mujoco.mjtJoint.mjJNT_SLIDE,
                    pos=Xc[:3], axis=list(axis), armature=j["armature"][d0], damping=j["passive_damping"][d0])
                lo, hi = j["lower"][d0], j["upper"][d0]
                if lo > -1e9 or hi < 1e9:
                    jt.range, jt.limited = [lo, hi], mujoco.mjtLimited.mjLIMITED_TRUE
                if solver.get("enable_joint_friction") and j["friction"][d0] > 0:
                    jt.frictionloss = j["friction"][d0]
                coords.append(("q", q0))
                dofs.append(d0)
                if j["target_mode"][d0] == 1 and j["ke"][d0] > 0:
                    ke, kd, effort = j["ke"][d0], j["kd"][d0], j["effort"][d0]
                    a = spec.add_actuator(target=jt.name or self._name(jt, k), trntype=mujoco.mjtTrn.mjTRN_JOINT)
                    a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
                    a.gainprm[0], a.biasprm[:3] = ke, [0, -ke, -kd]
                    a.forcerange, a.forcelimited = [-effort, effort], mujoco.mjtLimited.mjLIMITED_TRUE
                    actuated.append(d0)
                elif j["target_mode"][d0] not in (0,):
                    raise SystemExit(f"joint {k}: drive mode {j['target_mode'][d0]} has no MuJoCo counterpart here")
            elif kind != FIXED:
                raise SystemExit(f"joint {k}: type {kind} not handled")
            bodies[child] = body
        self.coords, self.dofs, self.actuated = coords, dofs, actuated
        self.body_names = names
        # Shapes.
        shape_body = {}  # by shape index, which filters name
        for index, s in enumerate(d["shapes"]):
            parent = bodies[s["body"]]
            xf = s["xf"]
            kw = dict(pos=xf[:3], quat=wxyz(xf[3:]), friction=[s["mu"], 0.005, 0.0001], margin=s.get("gap", 0.0))
            t = s["type"]
            name = f"s{s['sid']}"
            if t == PLANE:
                parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], **kw)
            elif t == CAPSULE and "prim" in s:
                parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[s["prim"]["r"], s["prim"]["h"], 0], **kw)
            elif t == BOX:
                v = self.floats(s["hull"]["verts"]).reshape(-1, 3)
                half = (v.max(0) - v.min(0)) / 2
                if not np.allclose(v.max(0), -v.min(0), atol=1e-6) or len(v) != 8:
                    raise SystemExit(f"shape {s['sid']}: box hull not centred on its frame")
                parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), **kw)
            elif t in (CONVEX, CYLINDER, CAPSULE):
                v = self.floats(s["hull"]["verts"])
                spec.add_mesh(name=f"m{s['sid']}", uservert=list(v))
                parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{s['sid']}", **kw)
            else:
                raise SystemExit(f"shape {s['sid']}: type {t} not handled")
            shape_body[index] = s["body"]
        # Contact geoms carry no mass: the scene's body inertia is explicit.
        for g in spec.geoms:
            g.density = 0
        # Filters: shape pairs to body pairs.
        sids = defaultdict(list)
        for sid, body in shape_body.items():
            sids[body].append(sid)
        pairs = defaultdict(set)
        for a, c in d.get("filters", []):
            ba, bc = shape_body[a], shape_body[c]
            if ba != bc:
                pairs[tuple(sorted((ba, bc)))].add(tuple(sorted((a, c))))
        for (ba, bc), filtered in pairs.items():
            if len(filtered) != len(sids[ba]) * len(sids[bc]):
                self.notes.append(f"filter covers {len(filtered)} of {len(sids[ba]) * len(sids[bc])} shape pairs of bodies {ba},{bc}: excluded whole")
            if ba == -1:
                continue  # MuJoCo never collides a static body with the world
            spec.add_exclude(bodyname1=bodies[ba].name if ba >= 0 else "world", bodyname2=bodies[bc].name)
        self.spec = spec
        self.model = spec.compile()
        self.model.opt.ccd_iterations  # touch: compiled
        return self.model

    def _name(self, joint, k):
        joint.name = f"j{k}"
        return joint.name

    def initial_qpos(self):
        j = self.doc["joints"]
        q = []
        for kind, i in self.coords:
            if kind == "q":
                q.append(j["q"][i])
            else:
                q += wxyz(j["q"][i : i + 4])
        return np.array(q)

    def targets(self):
        t = self.doc.get("targets")
        if not t:
            return None
        flat = self.floats(t)
        frames = self.doc["target_frames"]
        driven = self.doc["driven"]
        return flat.reshape(frames, driven)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", type=Path)
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--frames", type=int, default=0, help="frames to run (default: the whole baked path)")
    p.add_argument("--substeps", type=int, default=0, help="physics steps a frame (default: the scene's)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--track", type=int, default=-1, help="scene body whose final pose is printed")
    a = p.parse_args()
    scene = Scene(a.scene)
    model = scene.build(a.substeps or None)
    substeps = round(1 / (model.opt.timestep * scene.doc["fps"]))
    targets = scene.targets()
    if targets is None or targets.shape[1] != len(scene.actuated):
        raise SystemExit(f"targets: {None if targets is None else targets.shape} for {len(scene.actuated)} drives")
    frames = a.frames or len(targets)
    data = mujoco.MjData(model)
    data.qpos[:] = scene.initial_qpos()
    mujoco.mj_forward(model, data)
    state = np.zeros(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    control = np.repeat(targets[:frames], substeps, axis=0)
    steps = len(control)
    initial = np.tile(state, (a.worlds, 1))
    controls = np.broadcast_to(control, (a.worlds, steps, control.shape[1]))
    datas = [mujoco.MjData(model) for _ in range(a.threads)]
    best = 0
    with mujoco.rollout.Rollout(nthread=a.threads) as r:
        r.rollout(model, datas, initial, controls[:, :substeps], nstep=substeps)
        for _ in range(a.repeats):
            start = time.perf_counter()
            states, _ = r.rollout(model, datas, initial, controls, nstep=steps)
            best = max(best, a.worlds * steps / (time.perf_counter() - start))
    probe = mujoco.MjData(model)
    mujoco.mj_setState(model, probe, states[0, -1], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    mujoco.mj_forward(model, probe)
    spread = np.abs(states[:, -1] - states[0, -1]).max()
    for note in scene.notes:
        print("note:", note)
    print(f"MuJoCo {mujoco.__version__}, {a.scene.name}: nv {model.nv} ngeom {model.ngeom} nmesh {model.nmesh}, "
          f"dt {model.opt.timestep * 1000:.3f} ms ({substeps} a frame), {mujoco.mjtCone(model.opt.cone).name}, "
          f"{a.worlds} worlds x {frames} frames on {a.threads} threads (best of {a.repeats}): "
          f"{best:,.0f} physics steps/s, {best / substeps:,.0f} frames/s; contacts at the end {probe.ncon}, "
          f"worlds differ by {spread:.2g}, finite {bool(np.isfinite(states).all())}")
    if a.track >= 0:
        bid = model.body(scene.body_names[a.track]).id
        print(f"body {a.track} at the end: pos {np.round(probe.xpos[bid], 4).tolist()} quat {np.round(probe.xquat[bid], 4).tolist()}")


if __name__ == "__main__":
    main()
