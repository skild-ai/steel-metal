#!/usr/bin/env python3
"""The batch-throughput humanoid workload: a Unitree G1 (29 dofs, free base) standing on a floor
with two boxes at its feet, its joints held by PD drives at the pose it starts in.

The same scene as Tools/reference/mujoco_g1.py, built with Newton from the G1 MJCF and written in
the scene-folder format by steel-webgpu's exporter:

    <newton venv>/bin/python Tools/scenes/g1_boxes.py <g1_29dof.xml> <scenes dir> [--name g1_boxes]

Physics step 5 ms (4 substeps of a 50 Hz frame is the same 5 ms); collision shapes are the MJCF's
own collision geoms.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

import newton

sys.path.insert(0, str(Path.home() / "Documents/GitHub/steel-webgpu/tools"))
from newton_export import export_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("g1", type=Path)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("--name", default="g1_boxes")
    arguments = parser.parse_args()

    builder = newton.ModelBuilder()
    builder.default_joint_cfg.target_ke = 500.0
    builder.default_joint_cfg.target_kd = 10.0
    builder.add_mjcf(
        str(arguments.g1), xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), floating=True,
        enable_self_collisions=False, ignore_inertial_definitions=False, collapse_fixed_joints=False,
    )
    # Every hinge holds its starting angle (the MJCF places the pelvis at its standing height).
    for dof in range(6, builder.joint_dof_count):
        builder.joint_target_ke[dof] = 500.0
        builder.joint_target_kd[dof] = 10.0
        builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
    boxes = []
    for i, x in enumerate((0.35, -0.35)):
        box = builder.add_body(xform=wp.transform(wp.vec3(x, 0.25, 0.08), wp.quat_identity()), label=f"box{i}")
        builder.add_shape_box(box, hx=0.08, hy=0.08, hz=0.08, cfg=newton.ModelBuilder.ShapeConfig(density=1.0 / 0.004096))
        boxes.append(box)
    # One ground: Newton's plane. Newton's MJCF import filters every robot geom against the MJCF's
    # own floor (MuJoCo, reading contype/conaffinity, lets them touch), so that floor touched only
    # the boxes, doubling their contacts. Filter it against the boxes too (the exporter writes every
    # plane as colliding, whatever its flags).
    floors = [k for k in range(builder.shape_count)
              if builder.shape_body[k] == -1 and builder.shape_type[k] == newton.GeoType.PLANE]
    box_shapes = [k for k in range(builder.shape_count) if builder.shape_body[k] in boxes]
    for floor in floors:
        for k in box_shapes:
            builder.add_shape_collision_filter_pair(floor, k)
    builder.add_ground_plane()
    # Contacts within 2 mm, not Newton's default 10 cm: at 10 cm every shin and ankle mesh near the
    # floor made speculative contacts (36 points a world against MuJoCo's 16, which uses margin 0).
    for k in range(builder.shape_count):
        builder.shape_gap[k] = 0.002
    model = builder.finalize(device="cpu")
    out = arguments.scenes / arguments.name
    export_model(
        model, out, name=arguments.name,
        solver={"substeps": 4, "iterations": 8, "enable_joint_limits": True, "contact_warmstart": True},
        info={"about": "Unitree G1 holding its pose on a floor, two boxes at its feet: the batch-throughput humanoid."},
    )
    # 50 Hz frames of four 5 ms steps, as the MuJoCo reference (the exporter writes 60 Hz).
    scene = json.loads((out / "scene.json").read_text())
    scene["fps"] = 50
    (out / "scene.json").write_text(json.dumps(scene))
    print(f"{arguments.name}: {model.body_count} bodies, {model.joint_dof_count} dofs, {model.shape_count} shapes -> {out}")


if __name__ == "__main__":
    main()
