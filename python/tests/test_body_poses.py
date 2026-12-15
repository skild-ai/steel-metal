# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Body pose buffers: forward kinematics of joint_q, zero-copy, through step, reset and set_state."""

import math

import numpy as np
import pytest
import steel_metal as sm

from conftest import LINKS, WORLDS


def chain_poses(angles):
    """Origins and quaternions of the pendulum_chain links (0.5 m rods along +x, hinges about y)."""
    positions, rotations = [], []
    joint, heading = np.zeros(3), 0.0
    for angle in angles:
        heading += angle
        direction = np.array([math.cos(heading), 0.0, -math.sin(heading)])
        positions.append(joint + 0.25 * direction)
        rotations.append([0.0, math.sin(heading / 2), 0.0, math.cos(heading / 2)])
        joint = joint + 0.5 * direction
    return np.array(positions), np.array(rotations)


def test_shapes_and_initial_poses(sim):
    assert sim.body_position.shape == (WORLDS, LINKS, 4)
    assert sim.body_rotation.shape == (WORLDS, LINKS, 4)
    assert not sim.body_position.writable
    positions, rotations = chain_poses([0.0] * LINKS)
    for world in range(WORLDS):
        np.testing.assert_allclose(sim.body_position.numpy()[world, :, :3], positions, atol=1e-6)
        np.testing.assert_allclose(sim.body_rotation.numpy()[world], rotations, atol=1e-6)


def test_poses_follow_the_state(sim):
    angles = np.linspace(0.2, 0.6, WORLDS * LINKS, dtype=np.float32).reshape(WORLDS, LINKS)
    sim.set_state(angles)
    for world in range(WORLDS):
        positions, rotations = chain_poses(angles[world])
        np.testing.assert_allclose(sim.body_position.numpy()[world, :, :3], positions, atol=1e-5)
        q = sim.body_rotation.numpy()[world]
        np.testing.assert_allclose(np.abs((q * rotations).sum(axis=1)), 1.0, atol=1e-5)  # equal up to sign
    view = sim.body_position.numpy()
    sim.step()
    q = sim.joint_q.numpy()
    for world in range(WORLDS):
        positions, _ = chain_poses(q[world])
        np.testing.assert_allclose(view[world, :, :3], positions, atol=1e-4)  # the same view, updated in place


def test_reset_restores_masked_poses(sim):
    start = sim.body_position.numpy().copy()
    for _ in range(5):
        sim.step()
    moved = sim.body_position.numpy().copy()
    assert not np.allclose(moved, start)
    mask = np.zeros(WORLDS, bool)
    mask[[1, 4]] = True
    sim.reset(mask)
    after = sim.body_position.numpy()
    np.testing.assert_array_equal(after[mask], start[mask])
    np.testing.assert_array_equal(after[~mask], moved[~mask])


def test_long_chain_publishes_across_simd_groups():
    links = 39
    angles = np.linspace(-0.09, 0.12, links, dtype=np.float32)[None, :]
    with sm.Sim(sm.pendulum_chain(links), worlds=1, solve_mode="serial") as sim:
        sim.set_state(angles)
        for _ in range(2):
            expected_pos, expected_rot = chain_poses(sim.joint_q.numpy()[0])
            np.testing.assert_allclose(sim.body_position.numpy()[0, :, :3], expected_pos, atol=2e-5)
            dots = (sim.body_rotation.numpy()[0] * expected_rot).sum(axis=1)
            np.testing.assert_allclose(np.abs(dots), 1.0, atol=2e-5)
            sim.step()


def test_poses_export_to_mlx_without_copy(sim):
    mx = pytest.importorskip("mlx.core")

    poses = sim.body_position.mlx()
    sim.step()
    np.testing.assert_array_equal(np.array(poses), sim.body_position.numpy())
    assert poses.shape == (WORLDS, LINKS, 4) and poses.dtype == mx.float32


def test_authored_body_rotation_off_diagonal_inertia(tmp_path):
    """Issue #99: off-diagonal inertia rotates the solver principal frame; authored_body_rotation recovers the link frame."""
    import json
    import shutil
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "Tests" / "AssetsTests" / "Fixtures" / "d6"
    dst = tmp_path / "d6"
    dst.mkdir()
    shutil.copyfile(src / "scene.bin", dst / "scene.bin")
    base_doc = json.loads((src / "scene.json").read_text())

    # Test both identity authored orientation and a non-identity 3D orientation that does not
    # commute with the ~45 deg Z principal-axis rotation (verifying right-multiplication order).
    non_id = np.array([0.25, -0.35, 0.15, math.sqrt(1.0 - 0.25**2 - 0.35**2 - 0.15**2)], dtype=np.float64)
    for start_rot in ([0.0, 0.0, 0.0, 1.0], non_id.tolist()):
        for xy in (0.0, 0.0005):
            doc = json.loads(json.dumps(base_doc))
            doc["bodies"]["inertia"][0] = [0.0025, xy, 0.0, xy, 0.0025, 0.0, 0.0, 0.0, 0.0035]
            doc["bodies"]["q"][0][3:] = start_rot
            doc["joints"]["X_p"][0][3:] = start_rot
            (dst / "scene.json").write_text(json.dumps(doc))

            model = sm.load(dst, lenient=False)
            with sm.Sim(model, worlds=1, preset="scene", solve_mode="serial") as sim:
                b = sim.link_index("body_0")
                raw = sim.body_rotation.numpy()[0, b]
                authored = sim.authored_body_rotation()[0, b]
                expected = np.asarray(start_rot, dtype=np.float32)

                # Authored rotation matches the authored link frame up to quaternion sign.
                assert abs(float(np.dot(authored, expected))) == pytest.approx(1.0, abs=1e-5)

                # Principal rotation is exposed on LinkLayout; off-diagonal inertia has non-identity raw pose.
                pr = np.asarray(sim.links[b].principal_rotation, dtype=np.float32)
                if xy == 0.0:
                    assert abs(float(np.dot(pr, [0, 0, 0, 1]))) == pytest.approx(1.0, abs=1e-5)
                    assert abs(float(np.dot(raw, expected))) == pytest.approx(1.0, abs=1e-5)
                else:
                    assert abs(float(np.dot(pr, [0, 0, 0, 1]))) < 0.99
                    assert abs(float(np.dot(raw, expected))) < 0.99

