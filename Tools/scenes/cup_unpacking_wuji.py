#!/usr/bin/env python3
"""cup_unpacking with a Wuji hand on the arm in place of the two-finger gripper.

Splices two exported scene folders: the arm, the box, the mug and the packing pieces of
``cup_unpacking``, and the 20-joint Wuji hand of ``toy_piano``, mounted on the arm's last link with
the hand's own mount. The arm keeps the gripper's joint path, and the hand closes when the gripper
does. The hand lifts and carries the mug; it does not set it down on the mark (see ``OPEN``).

    python3 Tools/scenes/cup_unpacking_wuji.py <scenes dir> [--pieces N] [--hands 2] [--name NAME]

``--pieces N`` keeps the mug and the first N packing pieces. ``--hands 2`` adds a second arm and
hand across the box from the first (turned half a circle about the mug), following the same joint
path; the two reach for the same mug. ``--name`` names the scene and its folder.

<scenes dir> holds ``cup_unpacking``, ``toy_piano`` and ``shared`` (steel-webgpu's assets/scenes).
The scene is written to <scenes dir>/<name>, beside ``shared``, which its visuals use.
"""

import json
import sys
from pathlib import Path

import numpy as np

NAME = "cup_unpacking_wuji"
ARM_JOINTS = 7  # the fixed base and six revolute joints, in both scenes
# Finger joint targets [rad] with the hand open and closed, per finger: the thumb, then four alike.
# The open hand is a loose claw: flat fingers reach 8 cm past where the gripper's fingers meet and
# knock the mug away. With this pose and the gripper's own arm path the hand digs the mug out, lifts
# it past 0.25 m and carries it in 15 of 16 copies on the colored step and in every world on the
# serial solver (immediate response); it does not set the mug down on the gripper's mark.
OPEN = [[0.7, 0.4, 0.42, 0.42]] + [[0.54, 0.0, 0.5, 0.46]] * 4
CLOSED = [[1.3, 0.7, 0.9, 0.9]] + [[1.2, 0.0, 1.1, 1.0]] * 4


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def rotate(q, v):
    u, w = np.array(q[:3]), q[3]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def compose(a, b):
    """The transform ``a`` after ``b``: [x, y, z, qx, qy, qz, qw]."""
    return np.concatenate([np.array(a[:3]) + rotate(a[3:], np.array(b[:3])), quat_mul(a[3:], b[3:])])


def inverse(a):
    q = np.array([-a[3], -a[4], -a[5], a[6]])
    return np.concatenate([-rotate(q, np.array(a[:3])), q])


def body_poses(scene, joints, q):
    """World poses of the children of ``joints`` (fixed, revolute, prismatic), parents first."""
    J, names = scene["joints"], scene["joint_type_names"]
    poses = {-1: np.array([0, 0, 0, 0, 0, 0, 1.0])}
    for j in joints:
        kind, axis = J["type"][j], None
        motion = np.array([0, 0, 0, 0, 0, 0, 1.0])
        if kind != names["FIXED"]:
            axis, value = np.array(J["axis"][J["qd_start"][j]]), q[J["q_start"][j]]
            if kind == names["REVOLUTE"]:
                motion[3:] = [*(axis * np.sin(value / 2)), np.cos(value / 2)]
            elif kind == names["PRISMATIC"]:
                motion[:3] = axis * value
            else:
                raise ValueError(f"joint {j} of type {kind}")
        poses[J["child"][j]] = compose(compose(compose(poses[J["parent"][j]], J["X_p"][j]), motion), inverse(J["X_c"][j]))
    return poses


class Blob:
    def __init__(self, data=b""):
        self.data = bytearray(data)

    def put(self, values, dtype):
        a = np.ascontiguousarray(values, dtype=dtype)
        while len(self.data) % 4:
            self.data.append(0)
        off = len(self.data)
        self.data += a.tobytes()
        return {"off": off, "n": int(a.size)}


def variant(scene, targets, robot_joints, pieces, hands):
    """The scene with only the first ``pieces`` packing pieces and with ``hands`` robots.

    A scene's bodies are its joints' children, so it is rebuilt from a list of (joint, copy): each
    robot's joints, then the free bodies kept. A second robot stands half a circle about the mug
    from the first and follows the same targets.
    """
    J, B = scene["joints"], scene["bodies"]
    joint_count, dof_count, coordinate_count = J["count"], J["qd_start"][-1], J["q_start"][-1]
    free = list(range(robot_joints, joint_count))
    mug = scene["info"]["tracked_body"]
    kept = [j for j in free if J["child"][j] == mug] + [j for j in free if J["child"][j] != mug][:pieces]
    entries = [(j, copy) for copy in range(hands) for j in range(robot_joints)] + [(j, 0) for j in sorted(kept)]
    body = {(J["child"][j], copy): i for i, (j, copy) in enumerate(entries)}

    def place(old, copy):
        """A body's new index: its own copy's, the first copy's for a body there is one of, -1 for the world."""
        return -1 if old < 0 else body.get((old, copy), body.get((old, 0)))

    centre = np.array(B["q"][mug][:2])
    across = np.array([2 * centre[0], 2 * centre[1], 0, 0, 0, 1, 0])
    joints = {"count": len(entries)}
    for key, values in J.items():
        if key in ("count", "q_start", "qd_start", "articulation_start", "parent", "child", "articulation"):
            continue
        merged = []
        for j, copy in entries:
            if len(values) == joint_count:
                value = values[j]
                if key == "X_p" and copy == 1 and J["parent"][j] < 0:
                    value = [float(v) for v in compose(across, value)]
                merged.append(value)
            elif len(values) == dof_count:
                merged += values[J["qd_start"][j]:J["qd_start"][j + 1]]
            elif len(values) == coordinate_count:
                merged += values[J["q_start"][j]:J["q_start"][j + 1]]
            else:
                raise ValueError(f"joints.{key} has {len(values)} entries")
        joints[key] = merged
    joints["parent"] = [place(J["parent"][j], copy) for j, copy in entries]
    joints["child"] = [place(J["child"][j], copy) for j, copy in entries]
    joints["q_start"], joints["qd_start"], joints["articulation"], joints["articulation_start"] = [0], [0], [], []
    articulations = {}
    for i, (j, copy) in enumerate(entries):
        joints["q_start"].append(joints["q_start"][-1] + J["q_start"][j + 1] - J["q_start"][j])
        joints["qd_start"].append(joints["qd_start"][-1] + J["qd_start"][j + 1] - J["qd_start"][j])
        key = (J["articulation"][j], copy)
        if key not in articulations:
            articulations[key] = len(articulations)
            joints["articulation_start"].append(i)
        joints["articulation"].append(articulations[key])
    joints["articulation_start"].append(len(entries))

    bodies = {"count": len(entries)}
    for key in ("mass", "inertia", "com", "q", "label"):
        bodies[key] = [B[key][J["child"][j]] for j, _ in entries]
    rebuilt = {**scene, "joints": joints}
    for b, pose in body_poses(rebuilt, range(hands * robot_joints), joints["q"]).items():
        if b >= 0:
            bodies["q"][b] = [float(v) for v in pose]

    # A shape or visual of a body goes with every copy of that body; a static one stays single.
    shapes, shape = [], {}
    for s in scene["shapes"]:
        for copy in range(hands if (s.get("body", -1), 1) in body else 1):
            if s.get("body", -1) >= 0 and (s["body"], copy) not in body:
                continue
            shape[(s["sid"], copy)] = len(shapes)
            shapes.append({**s, "sid": len(shapes), "body": place(s.get("body", -1), copy)})
    filters = []
    for a, b in scene["filters"]:
        for copy in range(hands):
            pair = (shape.get((a, copy), shape.get((a, 0))), shape.get((b, copy), shape.get((b, 0))))
            if None not in pair and list(pair) not in filters:
                filters.append(list(pair))
    visuals = []
    for v in scene["visuals"]:
        for copy in range(hands if (v.get("body", -1), 1) in body else 1):
            if v.get("body", -1) < 0 or (v["body"], copy) in body:
                visuals.append({**v, "body": place(v.get("body", -1), copy)})

    info = dict(scene["info"])
    info["tracked_body"] = body[(mug, 0)]
    info["unpack_pieces"] = [body[(b, 0)] for b in info["unpack_pieces"] if (b, 0) in body]
    return {**scene, "bodies": bodies, "joints": joints, "shapes": shapes, "visuals": visuals, "filters": filters,
            "info": info}, np.tile(targets, (1, hands))


def main(scenes, out, pieces=None, hands=1, name=NAME):
    cup = json.loads((scenes / "cup_unpacking/scene.json").read_text())
    cup_blob = (scenes / "cup_unpacking/scene.bin").read_bytes()
    piano = json.loads((scenes / "toy_piano/scene.json").read_text())
    piano_blob = (scenes / "toy_piano/scene.bin").read_bytes()
    CB, CJ, PB, PJ = cup["bodies"], cup["joints"], piano["bodies"], piano["joints"]
    assert [l.split("/")[-1] for l in CB["label"][:ARM_JOINTS]] == [l.split("/")[-1] for l in PB["label"][:ARM_JOINTS]]

    # The forward kinematics here reproduce both exports' body poses.
    for scene, count in ((cup, 11), (piano, 28)):
        poses = body_poses(scene, range(count), scene["joints"]["q"])
        worst = max(np.abs(poses[b] - np.array(scene["bodies"]["q"][b])).max() for b in range(count))
        assert worst < 1e-4, worst

    # Joints: the cup's arm, the piano's hand (a fixed mount and 20 revolute joints), the cup's free bodies.
    gripper_joints = [j for j in range(CJ["count"]) if CJ["articulation"][j] == 0 and j >= ARM_JOINTS]
    hand_joints = [j for j in range(PJ["count"]) if PJ["articulation"][j] == 0 and j >= ARM_JOINTS]
    free_joints = [j for j in range(CJ["count"]) if CJ["articulation"][j] != 0]
    gripper_bodies = {CJ["child"][j] for j in gripper_joints}
    hand_bodies = [PJ["child"][j] for j in hand_joints]
    cup_body, piano_body = {-1: -1}, {}
    for b in range(ARM_JOINTS):
        cup_body[b] = b
    for i, b in enumerate(hand_bodies):
        piano_body[b] = ARM_JOINTS + i
    piano_body[ARM_JOINTS - 1] = ARM_JOINTS - 1  # the hand's mount is the arm's last link
    for b in range(CB["count"]):
        if b >= ARM_JOINTS and b not in gripper_bodies:
            cup_body[b] = len(cup_body) - 1 + len(hand_bodies)
    body_count = ARM_JOINTS + len(hand_bodies) + CB["count"] - ARM_JOINTS - len(gripper_bodies)

    parts = [(cup, list(range(ARM_JOINTS)), cup_body), (piano, hand_joints, piano_body), (cup, free_joints, cup_body)]
    joint_count, dof_count, coordinate_count = CJ["count"], CJ["qd_start"][-1], CJ["q_start"][-1]
    joints = {"count": sum(len(p[1]) for p in parts)}
    for key, values in CJ.items():
        if key in ("count", "q_start", "qd_start", "articulation_start", "parent", "child", "articulation"):
            continue
        merged = []
        for scene, members, _ in parts:
            J = scene["joints"]
            for j in members:
                if len(values) == joint_count:
                    merged.append(J[key][j])
                elif len(values) == dof_count:
                    merged += J[key][J["qd_start"][j]:J["qd_start"][j + 1]]
                elif len(values) == coordinate_count:
                    merged += J[key][J["q_start"][j]:J["q_start"][j + 1]]
                else:
                    raise ValueError(f"joints.{key} has {len(values)} entries")
        joints[key] = merged
    joints["parent"] = [m[s["joints"]["parent"][j]] for s, members, m in parts for j in members]
    joints["child"] = [m[s["joints"]["child"][j]] for s, members, m in parts for j in members]
    joints["q_start"], joints["qd_start"] = [0], [0]
    for scene, members, _ in parts:
        J = scene["joints"]
        for j in members:
            joints["q_start"].append(joints["q_start"][-1] + J["q_start"][j + 1] - J["q_start"][j])
            joints["qd_start"].append(joints["qd_start"][-1] + J["qd_start"][j + 1] - J["qd_start"][j])
    robot_joints = ARM_JOINTS + len(hand_joints)
    joints["articulation"] = [0] * robot_joints + list(range(1, len(free_joints) + 1))
    joints["articulation_start"] = [0] + list(range(robot_joints, joints["count"] + 1))

    # The hand starts open; its joints' coordinates follow the arm's six.
    finger_dofs = len(hand_joints) - 1
    arm_dofs = CJ["qd_start"][ARM_JOINTS]
    hand_open = [v for finger in OPEN for v in finger]
    hand_closed = [v for finger in CLOSED for v in finger]
    assert len(hand_open) == finger_dofs
    lower, upper = joints["lower"][arm_dofs:arm_dofs + finger_dofs], joints["upper"][arm_dofs:arm_dofs + finger_dofs]
    assert all(lo <= v <= hi for pose in (hand_open, hand_closed) for v, lo, hi in zip(pose, lower, upper))
    for key in ("q", "target_q"):
        joints[key][arm_dofs:arm_dofs + finger_dofs] = hand_open

    # Bodies: per-body values from their own scenes, poses from the kinematics of the spliced robot.
    order = [(cup, b) for b in range(ARM_JOINTS)] + [(piano, b) for b in hand_bodies]
    order += [(cup, b) for b in range(ARM_JOINTS, CB["count"]) if b not in gripper_bodies]
    bodies = {"count": body_count}
    for key in ("mass", "inertia", "com", "q", "label"):
        bodies[key] = [scene["bodies"][key][b] for scene, b in order]
    spliced = {**cup, "joints": joints}
    for b, pose in body_poses(spliced, range(robot_joints), joints["q"]).items():
        if b >= 0:
            bodies["q"][b] = [float(v) for v in pose]

    # Shapes: the cup's without the gripper's, then the hand's as convex hulls, their data copied over.
    blob = Blob(cup_blob)
    convex = cup["geo_type_names"]["CONVEX_MESH"]
    shapes, cup_shape = [], {}
    for s in cup["shapes"]:
        if s.get("body", -1) in gripper_bodies:
            continue
        cup_shape[s["sid"]] = len(shapes)
        shapes.append({**s, "sid": len(shapes), "body": cup_body[s.get("body", -1)]})
    hulls = {}
    hand_shapes = []
    for s in piano["shapes"]:
        if s.get("body", -1) not in hand_bodies:
            continue
        h = s["hull"]
        key = h["verts"]["off"]
        if key not in hulls:
            hulls[key] = {
                **{name: blob.put(np.frombuffer(piano_blob, dtype, h[name]["n"], h[name]["off"]), dtype)
                   for name, dtype in (("verts", np.float32), ("face_planes", np.float32), ("face_start", np.uint32), ("face_verts", np.uint32))},
                "nv": h["nv"], "nf": h["nf"],
            }
        hand_shapes.append(len(shapes))
        shapes.append({**s, "sid": len(shapes), "body": piano_body[s["body"]], "hull": hulls[key], "type": convex})
    # The robot does not collide with itself: every pair of its shapes is filtered, as in both sources.
    robot_shapes = [i for i, s in enumerate(shapes) if 0 <= s["body"] < ARM_JOINTS + len(hand_bodies)]
    filters = [[a, b] for k, a in enumerate(robot_shapes) for b in robot_shapes[k + 1:]]
    kept = {tuple(sorted(f)) for f in filters}
    for a, b in cup["filters"]:
        if a in cup_shape and b in cup_shape and tuple(sorted((cup_shape[a], cup_shape[b]))) not in kept:
            filters.append([cup_shape[a], cup_shape[b]])

    visuals = [{**v, "body": cup_body[v.get("body", -1)]} for v in cup["visuals"] if v.get("body", -1) not in gripper_bodies]
    visuals += [{**v, "body": piano_body[v["body"]]} for v in piano["visuals"] if v.get("body", -1) in hand_bodies]

    # Targets: the arm's six columns as they are; the fingers close as far as the gripper does.
    frames, driven = cup["target_frames"], cup["driven"]
    path = np.frombuffer(cup_blob, np.float32, cup["targets"]["n"], cup["targets"]["off"]).reshape(frames, driven)
    grip = path[:, arm_dofs:].mean(axis=1)
    closing = np.clip((grip.max() - grip) / max(grip.max() - grip.min(), 1e-9), 0, 1)
    targets = np.zeros((frames, arm_dofs + finger_dofs), np.float32)
    targets[:, :arm_dofs] = path[:, :arm_dofs]
    targets[:, arm_dofs:] = np.array(hand_open) + closing[:, None] * (np.array(hand_closed) - np.array(hand_open))

    info = dict(cup["info"])
    info["tracked_body"] = cup_body[info["tracked_body"]]
    info["unpack_pieces"] = [cup_body[b] for b in info["unpack_pieces"]]
    info["task"] += ", with a Wuji hand"
    scene = {
        **cup,
        "bodies": bodies,
        "joints": joints,
        "shapes": shapes,
        "visuals": visuals,
        "filters": filters,
        "demo": name,
        "info": info,
    }
    if pieces is not None or hands != 1:
        scene, targets = variant(scene, targets, robot_joints, len(free_joints) if pieces is None else pieces, hands)
    scene["targets"] = blob.put(targets, np.float32)
    scene["driven"] = targets.shape[1]
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.json").write_text(json.dumps(scene))
    (out / "scene.bin").write_bytes(bytes(blob.data))
    robots = hands * robot_joints
    print(f"{name}: {scene['bodies']['count']} bodies, {hands} robot(s) of {scene['joints']['qd_start'][robot_joints]} dofs, "
          f"{scene['bodies']['count'] - robots} free bodies, {len(scene['shapes'])} shapes, {frames} frames -> {out}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("--pieces", type=int)
    parser.add_argument("--hands", type=int, default=1, choices=(1, 2))
    parser.add_argument("--name", default=NAME)
    arguments = parser.parse_args()
    main(arguments.scenes, arguments.scenes / arguments.name, arguments.pieces, arguments.hands, arguments.name)
