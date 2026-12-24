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
