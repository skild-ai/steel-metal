# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Joints and links by name: layout queries, named views, named targets, and
asset loading (a typed error until the native importer is wired)."""

import ctypes

import numpy as np
import pytest

import steel_metal as sm
from test_controllers import pushing_arm
from steel_metal import _native


def test_layout_and_named_views():
    with sm.Sim(pushing_arm(), worlds=4) as sim:
        assert sim.joint_names == ["shoulder", "elbow", "box"]
        assert sim.link_names == ["upper_arm", "forearm", "box"]
        assert sim.joint_index("elbow") == 1 and sim.link_index("forearm") == 1
        assert sim.dof_slice("elbow") == slice(1, 2) and sim.coord_slice("box") == slice(2, 9)
        assert sim.dof_slice("box") == slice(2, 8)
        layout = sim.links[1]
        assert (layout.joint, layout.parent, layout.driven, layout.shape_count) == ("revolute", 0, True, 2)
        elbow = sim.joint("forearm")  # by link name too
        elbow.target_pos[:] = 0.25
        np.testing.assert_array_equal(sim.target_pos.numpy()[:, 1], 0.25)
        sim.set_targets({"shoulder": [0.1, 0.2, 0.3, 0.4]})
        np.testing.assert_allclose(sim.target_pos.numpy()[:, 0], [0.1, 0.2, 0.3, 0.4], rtol=1e-6)
        sim.set_targets({"shoulder": -1.0}, worlds=[2])
        np.testing.assert_allclose(sim.target_pos.numpy()[:, 0], [0.1, 0.2, -1.0, 0.4], rtol=1e-6)
        assert np.shares_memory(sim.joint("box").q, sim.joint_q.numpy())
        with pytest.raises(KeyError, match="wrist"):
            sim.joint("wrist")


def test_names_are_validated():
    duplicate = sm.Model().add_articulation([sm.Link(name="a"), sm.Link(name="a", parent=0)])
    with pytest.raises(sm.InvalidArgumentError, match="used twice"):
        sm.Sim(duplicate, worlds=1)


def test_unnamed_models_still_work():
    with sm.Sim(sm.pendulum_chain(2), worlds=1) as sim:
        assert sim.joint_names == ["", ""]
        assert sim.dof_slice(1) == slice(1, 2)


def test_model_level_queries_match_the_sim():
    arm = pushing_arm()
    native = sm.NativeModel(arm._build(), "python-built")  # the path a loaded model takes
    assert native.link_names == ["upper_arm", "forearm", "box"]
    assert native.joint_names == ["shoulder", "elbow", "box"]
    assert (native.link_count, native.dof_count, native.shape_count) == (3, 8, 4)
    with sm.Sim(native, worlds=2) as sim:
        assert sim.joint_names == native.joint_names
        assert sim.contact_pipeline == "pipeline"


def test_load_without_an_importer_is_a_typed_error(tmp_path):
    # URDF, MJCF and USDA have native importers (tests/test_load.py); other suffixes do not.
    path = tmp_path / "arm.sdf"
    path.write_text("<sdf/>")
    with pytest.raises(sm.NotAvailableError, match="no importer"):
        sm.load(path)


def test_python_importers_are_a_hook(tmp_path):
    seen = {}

    def fake_usd(path, *, fixed_base, scale):
        seen.update(path=path, fixed_base=fixed_base, scale=scale)
        return pushing_arm()

    sm.register_importer(".usda", fake_usd)
    try:
        model = sm.load(tmp_path / "scene.usda", fixed_base=True, scale=0.5)
        assert isinstance(model, sm.Model) and seen["fixed_base"] and seen["scale"] == 0.5
    finally:
        # A registered importer wins over the native one for the rest of the session.
        sm.assets._IMPORTERS.pop(".usda", None)
