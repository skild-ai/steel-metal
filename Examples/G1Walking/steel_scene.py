"""Nominal BlinkMimic G1 with its authored primitive colliders and four-point soles."""

import json
import tempfile
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

import m1mic
import mlx.core as mx
import steel_metal as sm
from m1mic.mdp import unflatten_state
from m1mic.motion import CONTROL_DT
from m1mic.rot import quat_to_mat


def vector(values):
    return " ".join(str(float(x)) for x in values)


ASSETS = Path(m1mic.__file__).resolve().parent.parent / "assets/g1"


def load_meta():
    return json.loads((ASSETS / "meta.json").read_text())


def root_com(meta):
    i = meta["tracked_body_ids"][meta["tracked_bodies"].index("pelvis")]
    return mx.array(meta["exact"]["body_ipos"][i], dtype=mx.float32)


def build_scene(meta):
    root = ET.parse(ASSETS / "scene.xml").getroot()
    world = root.find("worldbody")
    model = ET.Element("mujoco", {"model": "m1mic G1"})
    ET.SubElement(model, "compiler", angle="radian")
    model.append(world)
    for light in list(world.findall("light")):
        world.remove(light)
    collision_bodies = []
    exact = meta["exact"]
    joint_dofs = dict(zip(meta["joint_names"], meta["dof_adr"]))
    bodies = list(world.iter("body"))
    if len(bodies) + 1 != meta["counts"]["nbody"] or any(
        bodies[i - 1].get("name").rsplit("/", 1)[-1] != name
        for i, name in zip(meta["tracked_body_ids"], meta["tracked_bodies"])
    ):
        raise ValueError("Body order differs between the G1 scene and the parameter table")
    for i, body in enumerate(bodies, 1):
        name = body.get("name")
        inertial = body.find("inertial")
        if inertial is not None:
            inertial.attrib.update(
                pos=vector(exact["body_ipos"][i]),
                mass=str(exact["body_mass"][i]),
                diaginertia=vector(exact["body_inertia"][i]),
            )
        for geom in list(body.findall("geom")):
            if geom.get("type") == "mesh" or geom.get("conaffinity") == "0":
                body.remove(geom)
                continue
            geom.attrib.pop("material", None)
            # The pinned scene's robot primitives all share the same ground-only mask.
            if name != "terrain" and (
                geom.get("contype", "1"),
                geom.get("conaffinity", "1"),
            ) != ("0", "1"):
                raise ValueError(f"Unexpected collision mask on {name}")
            geom.set("friction", "1 0.005 0.0001")
        if name != "terrain" and body.findall("geom"):
            collision_bodies.append(name)
        for joint in body.findall("joint"):
            if joint.get("type") != "free":
                dof = joint_dofs[joint.get("name").rsplit("/", 1)[-1]]
                joint.set("armature", str(exact["dof_armature"][dof]))
    # Steel reads explicit MJCF exclusions. Translate the G1 mask to those pairs
    # so, for example, a wrist cylinder can hit the floor but never a sole sphere.
    contacts = ET.SubElement(model, "contact")
    for left, right in combinations(collision_bodies, 2):
        ET.SubElement(contacts, "exclude", body1=left, body2=right)
    acts = ET.SubElement(model, "actuator")
    authored = {a.get("joint").rsplit("/", 1)[-1]: a for a in root.find("actuator")}
    for name, i in zip(meta["joint_names"], meta["actuator_of_joint"]):
        a = authored[name]
        if a.get("biastype") != "affine":
            raise ValueError(f"Unsupported drive on {name}")
        ET.SubElement(
            acts,
            "position",
            joint=a.get("joint"),
            kp=str(exact["actuator_gainprm"][i][0]),
            kv=str(-exact["actuator_biasprm"][i][2]),
            forcerange=a.get("forcerange"),
        )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "g1.xml"
        ET.ElementTree(model).write(path)
        return sm.load(path)


def offset(R, com):
    return (R * com).sum(-1)


def steel_coordinates(raw, com, to_steel):
    p, R, v, w, q, qd = unflatten_state(raw)
    return (
        mx.concatenate([p, raw[:, 4:7], raw[:, 3:4], q[:, to_steel]], -1),
        mx.concatenate([v + mx.linalg.cross(w, offset(R, com)), w, qd[:, to_steel]], -1),
    )


def tracking_state(q, v, com, to_tracker):
    quat = mx.concatenate([q[:, 6:7], q[:, 3:6]], -1)
    quat = mx.where(quat[:, :1] < 0, -quat, quat)
    arm = offset(quat_to_mat(quat), com)
    return mx.concatenate(
        [
            q[:, :3],
            quat,
            v[:, :3] - mx.linalg.cross(v[:, 3:6], arm),
            v[:, 3:6],
            q[:, 7:][:, to_tracker],
            v[:, 6:][:, to_tracker],
        ],
        -1,
    )


def joint_permutations(sim, meta):
    links = sorted(
        (l for l in sim.links if l.dofs.stop - l.dofs.start == 1),
        key=lambda l: l.dofs.start,
    )
    names = [l.joint_name.rsplit("/", 1)[-1] for l in links]
    tracker = meta["joint_names"]
    if sorted(names) != sorted(tracker) or len(names) != 29:
        raise ValueError(f"Different simulated and reference joints: {names} vs {tracker}")
    return mx.array([tracker.index(name) for name in names]), mx.array(
        [names.index(name) for name in tracker]
    )


def hard_simulator(
    meta,
    worlds,
    *,
    warm_start=True,
    nesterov=True,
    solver_iterations=4,
    physics_substeps=2,
):
    model = build_scene(meta)
    sim = sm.Sim(
        model,
        worlds,
        dt=CONTROL_DT / physics_substeps,
        substeps=physics_substeps,
        iterations=solver_iterations,
        preset="newton",
        contacts="pipeline",
        max_rows_per_world=256,
        max_contact_pairs_per_world=12,
        body_pair_reduction=True,
        contact_warmstart=warm_start,
        nesterov=nesterov,
    )
    sim.set_contact_refresh_substeps(physics_substeps)
    return sim
