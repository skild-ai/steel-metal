# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for heterogeneous multi-world batching via the Python & MLX API."""

from __future__ import annotations

import numpy as np
import pytest

import steel_metal as sm


def _box_model(height: float = 0.35, mass: float = 1.2) -> sm.Model:
    return sm.free_box(half_extents=(0.1, 0.1, 0.1), mass=mass, height=height, friction=0.7)


def test_heterogeneous_mapping_dual_views_parity_and_reset():
    box = _box_model(height=0.35, mass=1.2)
    chain2 = sm.pendulum_chain(2, length=0.25, mass=1.0)
    chain3 = sm.pendulum_chain(3, length=0.25, mass=0.8)

    # 24 boxes (pure rectangular bucket) + 2 two-link chains + 2 three-link chains (CSR bucket) = 28 worlds
    with sm.Sim({box: 24, chain2: 2, chain3: 2}, dt=1 / 240, substeps=4, contacts="pipeline") as sim:
        assert not sim.is_homogeneous
        assert sim.worlds == 28
        assert sim.world_q_start[24] == 168
        assert sim.world_q_start[26] == 172
        assert sim.world_q_start[28] == 178
        assert sim.world_qd_start[24] == 144
        assert sim.world_qd_start[28] == 154
        assert sim.world_body_start[28] == 34

        # Unified CSR flat buffers
        assert sim.q.shape == (178,)
        assert sim.qd.shape == (154,)
        assert sim.body_pos.shape == (34, 4)
        assert sim.body_rot.shape == (34, 4)

        # Dual zero-copy rectangular per-bucket view for the 24-world pure box bucket + 1 coalesced CSR bucket
        assert len(sim.buckets) == 2
        pure_boxes = [b for b in sim.buckets if b.is_pure_homogeneous and b.worlds == 24]
        csr_chains = [b for b in sim.buckets if not b.is_pure_homogeneous and b.worlds == 4]
        assert len(pure_boxes) == 1
        assert len(csr_chains) == 1
        b_box = pure_boxes[0]
        assert b_box.q.shape == (24, 7)
        assert b_box.qd.shape == (24, 6)
        assert b_box.body_pos.shape == (24, 1, 4)
        assert b_box.world_ids.tolist() == list(range(24))

        for _ in range(6):
            sim.step()

        q_all = sim.q.numpy().copy()
        qd_all = sim.qd.numpy().copy()

        # Verify pure bucket zero-copy view matches unified CSR slice bit-for-bit!
        np.testing.assert_allclose(b_box.q.numpy(), q_all[:168].reshape(24, 7), atol=1e-6)
        np.testing.assert_allclose(b_box.qd.numpy(), qd_all[:144].reshape(24, 6), atol=1e-6)

        # Compare every heterogeneous world against isolated homogeneous single-model oracles!
        oracles = {}
        for name, m in (("box", box), ("c2", chain2), ("c3", chain3)):
            with sm.Sim(m, worlds=1, dt=1 / 240, substeps=4, contacts="auto") as iso:
                for _ in range(6):
                    iso.step()
                oracles[name] = (iso.joint_q.numpy()[0].copy(), iso.joint_qd.numpy()[0].copy())

        for w in range(28):
            key = "box" if w < 24 else ("c2" if w < 26 else "c3")
            qs, qe = int(sim.world_q_start[w]), int(sim.world_q_start[w + 1])
            ds, de = int(sim.world_qd_start[w]), int(sim.world_qd_start[w + 1])
            np.testing.assert_allclose(q_all[qs:qe], oracles[key][0], atol=3e-4)
            np.testing.assert_allclose(qd_all[ds:de], oracles[key][1], atol=5e-4)

        # Masked reset of odd worlds only
        saved_w0_z = float(sim.q.numpy()[2])
        mask = np.array([w % 2 == 1 for w in range(28)], dtype=bool)
        sim.reset(mask)
        assert abs(float(sim.q.numpy()[2]) - saved_w0_z) < 1e-6
        assert abs(float(sim.q.numpy()[int(sim.world_q_start[1]) + 2]) - 0.35) < 1e-5


def test_heterogeneous_list_and_dlpack_mlx_zero_copy():
    box = _box_model(height=0.40, mass=1.0)
    chain2 = sm.pendulum_chain(2, length=0.25, mass=1.0)
    with sm.Sim([box, chain2], dt=1 / 240, substeps=2, contacts="pipeline") as sim:
        assert not sim.is_homogeneous
        assert sim.worlds == 2
        sim.step()
        # Verify zero-copy Metal DLPack export metadata & numpy shared-memory aliasing
        assert sim.q.__dlpack_device__()[0] == 8  # kDLMetal
        assert sim.q.__dlpack__() is not None
        assert sim.q.numpy().ctypes.data == sim.q.address
        for bucket in sim.buckets:
            assert bucket.q.__dlpack_device__()[0] == 8  # kDLMetal
            assert bucket.q.__dlpack__() is not None
            assert bucket.q.numpy().ctypes.data == bucket.q.address

        # Also verify MLX zero-copy when mlx with from_dlpack is installed
        try:
            import mlx.core as mx
        except ImportError:
            return
        if not hasattr(mx, "from_dlpack"):
            return
        q_mx = sim.q.mlx()
        assert q_mx.shape == (9,)
        mx.eval(q_mx)
        np.testing.assert_allclose(np.asarray(q_mx), sim.q.numpy(), atol=0.0)
        for bucket in sim.buckets:
            bq = bucket.q.mlx()
            mx.eval(bq)
            np.testing.assert_allclose(np.asarray(bq), bucket.q.numpy(), atol=0.0)


def test_heterogeneous_body_wrench_and_rejects_world_parameters():
    box = _box_model(height=0.55, mass=1.2)
    chain2 = sm.pendulum_chain(2, length=0.25, mass=1.0)
    chain3 = sm.pendulum_chain(3, length=0.25, mass=0.8)

    with pytest.raises(sm.InvalidArgumentError):
        sm.Sim([box, chain2], world_parameters=sm.WorldParameters(link_mass_scale=np.ones((2, 1), dtype=np.float32)))

    with sm.Sim({box: 24, chain2: 2, chain3: 2}, dt=1 / 240, substeps=4, contacts="pipeline") as sim:
        wrench = sim.body_wrench.numpy()
        assert wrench.shape == (34, 6)
        wrench[0] = [18.0, -6.0, 4.0, 0.5, -0.3, 0.2]
        for _ in range(4):
            sim.step()
        q_all = sim.q.numpy().copy()
        assert q_all[0] > 0.02
        assert abs(q_all[int(sim.world_q_start[1])]) < 1e-5

        with sm.Sim(box, worlds=1, dt=1 / 240, substeps=4, contacts="pipeline") as iso:
            iso.body_wrench.numpy()[0, 0] = [18.0, -6.0, 4.0, 0.5, -0.3, 0.2]
            for _ in range(4):
                iso.step()
            np.testing.assert_allclose(q_all[:7], iso.joint_q.numpy()[0], atol=3e-4)


def test_heterogeneous_default_box_bucket_inputs_contact_ids_and_atomic_set_state():
    # 1. Default group-0 box wrapped in a list must settle on the ground identically to Sim(box).
    box = sm.free_box(height=0.095)
    with sm.Sim(box, worlds=1, dt=0.01, substeps=1, contacts="pipeline", observables="contact_f") as single, \
         sm.Sim([box], dt=0.01, substeps=1, contacts="pipeline", observables="contact_f") as batch:
        for _ in range(20):
            single.step()
            batch.step()
        np.testing.assert_allclose(batch.q.numpy(), single.joint_q.numpy(), atol=2e-4)
        assert batch.contact_forces.size == single.contact_forces.size and batch.contact_forces.size > 0

    # 2. Mixed ground coverage under contacts="auto" must route to producer cleanly.
    box_g = sm.free_box(height=0.095, ground=sm.Ground())
    box_ng = sm.free_box(height=0.095, ground=None)
    with sm.Sim([box_g, box_ng], dt=0.01, substeps=1, contacts="auto") as mix:
        for _ in range(20):
            mix.step()
        q_mix = mix.q.numpy()
        assert q_mix[0, 2] > 0.09
        assert q_mix[1, 2] < 0.0

    # 3. Extensible cable parameters & fractional gravity_scale parity.
    m_cab = sm.Model(gravity=(0.0, 0.0, 0.0))
    m_cab.add_articulation([
        sm.Link(
            joint="cable",
            mass=2.0,
            inertia=(0.05, 0.05, 0.05),
            cable_inextensible=False,
            cable_stiffness=(2000.0, 2000.0, 2000.0, 0.0, 0.0, 0.0),
            cable_damping=(5.0, 5.0, 5.0, 0.0, 0.0, 0.0),
        )
    ])
    with sm.Sim(m_cab, worlds=1, dt=0.01, substeps=1) as s1, sm.Sim([m_cab], dt=0.01, substeps=1) as sb:
        q0 = np.array([[0.05, 0, 0, 0, 0, 0, 1]], dtype=np.float32)
        s1.set_state(q0)
        sb.set_state(q0)
        s1.joint_torque.numpy()[0, 0] = 2.5
        sb.joint_torque.numpy()[0, 0] = 2.5
        s1.step()
        sb.step()
        v1 = float(s1.joint_qd.numpy()[0, 0])
        vb = float(sb.qd.numpy()[0, 0])
        assert vb < -0.3 and abs(v1 - vb) < 1e-4

    m_gs = sm.Model()
    m_gs.add_articulation([
        sm.Link(joint="prismatic", axis=(0, 0, 1), mass=1.0, inertia=(0.01, 0.01, 0.01), gravity_scale=0.25)
    ])
    with sm.Sim(m_gs, worlds=1, dt=0.01, substeps=1) as s1, sm.Sim([m_gs], dt=0.01, substeps=1) as sb:
        s1.step()
        sb.step()
        v1 = float(s1.joint_qd.numpy()[0, 0])
        vb = float(sb.qd.numpy()[0, 0])
        assert abs(vb - (-0.024525)) < 1e-4 and abs(v1 - vb) < 1e-6

    # 4. BucketView inputs read-only by default, writable & preserved when bucket_inputs=True,
    #    plus remapped contact_forces world/body IDs across two buckets and atomic set_state!
    chain2 = sm.pendulum_chain(2, length=0.25, mass=1.0)
    with sm.Sim({chain2: 24, box: 1}, dt=1 / 240, substeps=4, contacts="pipeline", observables="contact_f") as sim:
        assert len(sim.buckets) == 2
        chain_bucket = next(b for b in sim.buckets if b.worlds == 24)
        # Default mode: separate bucket input view is read-only.
        with pytest.raises(ValueError):
            chain_bucket.joint_torque.numpy().flat[0] = 10.0

        # Enable bucket_inputs: bucket torque is writable & preserved; unified inputs are read-only.
        sim.bucket_inputs = True
        with pytest.raises(sm.InvalidArgumentError):
            sim.step(joint_torque=np.zeros(sim.q.shape[0] - 1, dtype=np.float32))
        chain_bucket.joint_torque.numpy()[0, 0] = 10.0
        sim.step()
        assert abs(float(chain_bucket.joint_torque.numpy()[0, 0]) - 10.0) < 1e-6
        qd = sim.qd.numpy()
        assert abs(float(qd[0]) - float(qd[2])) > 0.1

        # Contact forces for world 24 box (in bucket 1) must report world=24, body=48, static=-1.
        cf = sim.contact_forces
        box_cf = cf[cf["world"] == 24]
        assert box_cf.size > 0
        for row in box_cf:
            dyn = int(row["body_a"]) if int(row["body_a"]) >= 0 else int(row["body_b"])
            stat = int(row["body_a"]) if int(row["body_a"]) < 0 else int(row["body_b"])
            assert dyn == 48
            assert stat == -1

        # Atomic set_state: NaN in last world leaves world 0 untouched; omitting qd succeeds and sets reset template.
        before_q0 = float(sim.q.numpy()[0])
        bad_q = np.zeros(sim.q.shape, dtype=np.float32)
        bad_q[0] = 0.5
        bad_q[-1] = np.nan
        with pytest.raises(sm.InvalidArgumentError):
            sim.set_state(bad_q)
        assert abs(float(sim.q.numpy()[0]) - before_q0) < 1e-6

        good_q = np.zeros(sim.q.shape, dtype=np.float32)
        good_q[0] = 0.25
        good_q[48 + 2] = 0.45
        good_q[48 + 6] = 1.0
        sim.set_state(good_q)  # qd omitted!
        sim.step()
        sim.reset()
        assert abs(float(sim.q.numpy()[0]) - 0.25) < 1e-5
        assert abs(float(sim.q.numpy()[48 + 2]) - 0.45) < 1e-5


def test_heterogeneous_body_awake_auto_reset_gravity_wrench_switch_budget_and_error_remap():
    from pathlib import Path

    box095 = sm.free_box(height=0.095, mass=1.0)
    chain2 = sm.pendulum_chain(2, length=0.25, mass=1.0)

    # 1. P0: ragged batch body_awake uses flat shape (total_bodies,).
    with sm.Sim({box095: 24, chain2: 1}, dt=0.01, substeps=1, contacts="pipeline") as sim:
        awake = sim.body_awake
        assert awake.shape == (26,)
        assert awake.dtype == np.bool_
        assert bool(awake.all())

    # 2. P1: autoReset publishes reset state to unified views for both blocking and async steps.
    for wait in (True, False):
        with sm.Sim({chain2: 24, box095: 1}, dt=0.01, substeps=1, contacts="pipeline",
                    max_rows_per_world=1, on_failure="reset") as sim:
            sim.step(wait=wait)
            if not wait:
                sim.synchronize()
            assert bool(sim.last_step_failures[24]) and not bool(sim.last_step_failures[:24].any())
            assert abs(float(sim.q.numpy()[48 + 2]) - 0.095) < 1e-5
            assert abs(float(sim.qd.numpy()[48 + 2])) < 1e-5
            assert abs(float(sim.body_pos.numpy()[48, 2]) - 0.095) < 1e-5

    # 3. P1: targeted set_gravity preserves distinct authored gravities of other worlds.
    def _grav_box(gz: float) -> sm.Model:
        m = sm.Model(gravity=(0.0, 0.0, gz))
        m.add_articulation([
            sm.Link(joint="free", mass=1.0, inertia=(0.01, 0.01, 0.01),
                    parent_anchor=sm.Pose((0.0, 0.0, 2.0)), shape=sm.Box((0.1, 0.1, 0.1)))
        ])
        return m

    with sm.Sim([_grav_box(-9.81), _grav_box(0.0), _grav_box(-2.0)], dt=0.01, substeps=1, contacts="pipeline") as sim:
        sim.set_gravity((0.0, 0.0, -4.0), world=0)
        sim.step()
        qd = sim.qd.numpy()
        np.testing.assert_allclose([qd[0, 2], qd[1, 2], qd[2, 2]], [-0.04, 0.0, -0.02], atol=1e-4)

    # 4. P1: homogeneous imported model still accepts world_parameters.
    urdf = Path(__file__).resolve().parents[2] / "Tests" / "AssetsTests" / "Fixtures" / "two_link_arm.urdf"
    arm = sm.load(urdf, fixed_base=True)
    wp = sm.WorldParameters(
        link_mass_scale=np.full((2, arm.link_count), 1.25, dtype=np.float32),
        link_friction=np.full((2, arm.link_count), 0.6, dtype=np.float32),
        drive_gain_scale=np.full((2, arm.dof_count), 0.8, dtype=np.float32),
    )
    with sm.Sim(arm, worlds=2, dt=1 / 240, world_parameters=wp) as arm_sim:
        arm_sim.step()
        assert np.isfinite(arm_sim.joint_q.numpy()).all()

    # 5. P1: bucket wrench stops applying after switching back to unified inputs (without touching sim.body_wrench).
    zero_box = _grav_box(0.0)
    with sm.Sim({chain2: 24, zero_box: 1}, dt=0.01, substeps=1, contacts="pipeline", bucket_inputs=True) as sim:
        box_bucket = next(b for b in sim.buckets if b.worlds == 1)
        box_bucket.body_wrench.numpy()[0, 0, 0] = 10.0
        sim.step()
        assert abs(float(sim.qd.numpy()[48]) - 0.1) < 1e-4
        sim.bucket_inputs = False
        sim.step()
        assert abs(float(sim.qd.numpy()[48]) - 0.1) < 1e-4

    # 6. P2: explicit collision_pair_budget is rejected cleanly on batched creation.
    with pytest.raises(sm.UnsupportedModelError):
        sm.Sim([box095, box095], dt=0.01, substeps=1, contacts="pipeline", collision_pair_budget=1)

    # 7. P2: strict RowCapacityError reports user-order world 24 of 25 (matching last_step_failures).
    for wait in (True, False):
        with sm.Sim({chain2: 24, box095: 1}, dt=0.01, substeps=1, contacts="pipeline",
                    max_rows_per_world=1, on_failure="raise") as sim:
            try:
                sim.step(wait=wait)
                if not wait:
                    sim.synchronize()
                raise AssertionError("Expected CapacityError")
            except sm.CapacityError as err:
                msg = str(err)
                assert "1 of 25 worlds" in msg, msg
                assert "world 24" in msg, msg
            assert bool(sim.last_step_failures[24]) and not bool(sim.last_step_failures[:24].any())
