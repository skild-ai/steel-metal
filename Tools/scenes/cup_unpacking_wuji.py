#!/usr/bin/env python3
"""cup_unpacking with a Wuji hand on the arm in place of the two-finger gripper.

Splices two exported scene folders: the arm, the box, the mug and the packing pieces of
``cup_unpacking``, and the 20-joint Wuji hand of ``toy_piano``, mounted on the arm's last link with
the hand's own mount. The arm follows the gripper's path with its last link set back (``WRIST_OFFSET``,
solved joint by joint), and the hand opens and closes when the gripper does. The hand lifts and
carries the mug but does not set it down on the mark: see ``WRIST_OFFSET``.

    python3 Tools/scenes/cup_unpacking_wuji.py <scenes dir> [<out folder>]

<scenes dir> holds ``cup_unpacking``, ``toy_piano`` and ``shared`` (steel-webgpu's assets/scenes).
The output defaults to <scenes dir>/cup_unpacking_wuji, beside ``shared``, which its visuals use.
"""

import json
import sys
from pathlib import Path

import numpy as np

NAME = "cup_unpacking_wuji"
ARM_JOINTS = 7  # the fixed base and six revolute joints, in both scenes
# Finger joint targets [rad] with the hand open and closed, per finger: the thumb, then four alike.
# The open hand is a loose claw: flat fingers reach 8 cm past where the gripper's fingers meet.
OPEN = [[0.7, 0.4, 0.42, 0.42]] + [[0.54, 0.0, 0.5, 0.46]] * 4
CLOSED = [[1.3, 0.7, 0.9, 0.9]] + [[1.2, 0.0, 1.1, 1.0]] * 4
# Where the arm's last link goes, in its own frame, relative to where the gripper's path has it [m]:
# 3 cm back along the tool axis. Of some 25 placements, poses, finger strengths and speeds tried,
# this one digs the mug out, lifts it upright by 0.32 m and carries it, and drops it about 7 cm
# from where the gripper sets it down: the scene's placement check does not pass.
WRIST_OFFSET = [0.0, -0.03, 0.0]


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


def rotation_vector(q):
    q = q if q[3] >= 0 else -q
    return 2 * np.array(q[:3])


def offset_arm_path(scene, path, offset):
    """The arm's joint path with its last link moved by ``offset`` in that link's frame, same orientation."""
    if not np.any(offset):
        return path
    arm = range(ARM_JOINTS)
    last = scene["joints"]["child"][ARM_JOINTS - 1]
    shift = np.array([*offset, 0, 0, 0, 1.0])

    def wrist(q):
        return body_poses(scene, arm, q)[last]

    def error(q, goal):
        pose = wrist(q)
        turn = quat_mul(goal[3:], np.array([-pose[3], -pose[4], -pose[5], pose[6]]))
        return np.concatenate([goal[:3] - pose[:3], rotation_vector(turn)])

    out = np.array(path, np.float64)
    q = out[0].copy()
    for f in range(len(out)):
        goal = compose(wrist(out[f]), shift)
        q = q + (out[f] - (out[f - 1] if f else out[f]))  # follow the original path's step
        for _ in range(30):
            e = error(q, goal)
            if np.abs(e).max() < 1e-6:
                break
            jacobian = np.zeros((6, len(q)))
            for k in range(len(q)):
                bumped = q.copy()
                bumped[k] += 1e-6
                jacobian[:, k] = (e - error(bumped, goal)) / 1e-6
            q = q + np.linalg.solve(jacobian.T @ jacobian + 1e-8 * np.eye(len(q)), jacobian.T @ e)
        assert np.abs(error(q, goal)).max() < 1e-4, (f, np.abs(error(q, goal)).max())
        out[f] = q
    return out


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


def main(scenes, out):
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
    targets[:, :arm_dofs] = offset_arm_path(cup, path[:, :arm_dofs], np.array(WRIST_OFFSET))
    targets[:, arm_dofs:] = np.array(hand_open) + closing[:, None] * (np.array(hand_closed) - np.array(hand_open))

    # The scene starts on the path.
    for key in ("q", "target_q"):
        joints[key][:arm_dofs] = [float(v) for v in targets[0, :arm_dofs]]
    for b, pose in body_poses({**cup, "joints": joints}, range(robot_joints), joints["q"]).items():
        if b >= 0:
            bodies["q"][b] = [float(v) for v in pose]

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
        "targets": blob.put(targets, np.float32),
        "driven": arm_dofs + finger_dofs,
        "demo": NAME,
        "info": info,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.json").write_text(json.dumps(scene))
    (out / "scene.bin").write_bytes(bytes(blob.data))
    print(f"{NAME}: {body_count} bodies, {joints['count']} joints, {joints['qd_start'][robot_joints]} robot dofs, "
          f"{len(shapes)} shapes ({len(hand_shapes)} of the hand), {frames} frames -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    main(root, Path(sys.argv[2]) if len(sys.argv) > 2 else root / NAME)
