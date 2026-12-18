# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

import ctypes
from unittest.mock import Mock

import numpy as np
import pytest

import steel_metal as sm
from steel_metal import _native as native


def _two_art_model():
    model = sm.Model(ground=sm.Ground(friction=0.8))
    model.add_articulation([
        sm.Link(joint="prismatic", axis=(0, 0, 1), shape=sm.Box((0.02, 0.04, 0.02)), mass=1.0),
    ])
    model.add_articulation([
        sm.Link(joint="free", shape=sm.Box((0.02, 0.02, 0.02)), mass=0.05),
    ])
    return model


@pytest.mark.parametrize("stale_abi", [8, 9, 10, 11])
def test_reject_mismatched_abi_before_binding_descriptors(monkeypatch, stale_abi):
    old = Mock(spec=["steel_abi_version"])
    old.steel_abi_version.return_value = stale_abi
    monkeypatch.setattr(ctypes, "CDLL", lambda path: old)
    with pytest.raises(ImportError, match=f"C ABI version {stale_abi}"):
        native._load()


def test_sim_desc_default_pinch_blocks():
    desc = native.SimDesc()
    native.lib.steel_sim_desc_init(ctypes.byref(desc))
    assert desc.struct_size == ctypes.sizeof(desc)
    assert desc.pinch_blocks == -1


@pytest.mark.parametrize("solve_mode", ["serial", "colored"])
@pytest.mark.parametrize("pinch_blocks", [None, False, True])
def test_sim_accepts_pinch_blocks(solve_mode, pinch_blocks):
    model = _two_art_model()
    with sm.Sim(model, 1, dt=1.0 / 240.0, iterations=4, solve_mode=solve_mode, pinch_blocks=pinch_blocks) as sim:
        sim.step(2)
        assert np.all(np.isfinite(sim.joint_q.numpy()))


@pytest.mark.parametrize("invalid", [-2, 2])
def test_sim_rejects_invalid_pinch_blocks(invalid):
    model = _two_art_model()
    with pytest.raises(sm.InvalidArgumentError, match="pinch_blocks"):
        sm.Sim(model, 1, pinch_blocks=invalid)
