import numpy as np
import pytest

import steel_metal as sm


@pytest.mark.parametrize("mode,contacts", [("serial", "pipeline"), ("colored", "auto")])
@pytest.mark.parametrize("matching", ["disabled", "latest"])
@pytest.mark.parametrize("edit", ["geometry", "material"])
def test_edit_preserves_an_independent_stack_warm_start(mode, contacts, matching, edit):
    model = sm.Model(ground=sm.Ground(), gravity=(0., 0., -10.))
    for i in range(3):
        model.add_articulation([sm.Link(joint="free", shape=sm.Box((.1, .1, .1)),
                                       parent_anchor=sm.Pose((0., 0., .1 + .20 * i)))])
    model.add_articulation([sm.Link(joint="free", shape=sm.Sphere(.1),
                                    parent_anchor=sm.Pose((1., 0., .10)))])
    # A single sweep makes the next stack velocity sensitive to a lost warm start.
    with sm.Sim(model, 2, solve_mode=mode, contacts=contacts, preset="newton", dt=1/240,
                iterations=1, deterministic="run_to_run", contact_matching=matching,
                contact_warmstart=True) as sim:
        for _ in range(20):
            sim.step()
        np.testing.assert_allclose(sim.joint_qd.numpy()[0, :18], sim.joint_qd.numpy()[1, :18], atol=2e-6, rtol=0)
        if edit == "geometry":
            sim.update_shape_geometry(3, pose=sm.Pose((.0001, 0., 0.)), world=1)
        else:
            sim.update_shape_material(3, friction=.3, world=1)
        sim.step()
        np.testing.assert_allclose(sim.joint_qd.numpy()[0, :18], sim.joint_qd.numpy()[1, :18], atol=2e-6, rtol=0)
