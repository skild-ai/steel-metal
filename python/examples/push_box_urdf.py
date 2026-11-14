"""A URDF arm pushing a box, addressed by joint name.

    python examples/push_box_urdf.py            # headless: prints how far the box moved
    python examples/push_box_urdf.py --view     # watch it (needs libSteelViewerC.dylib)

The arm is Viewer/Examples/ArmPushBox/arm.urdf (joints "yaw", "shoulder",
"elbow", position-driven by the importer), loaded with its base welded to the
world. A free box is added next to it; the keyframes reach past the box, lower
the paddle and sweep it sideways. The same script in Swift is the arm-push-box
example of the viewer package (Documentation/Assets.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import steel_metal as sm

ARM = Path(__file__).resolve().parents[2] / "Viewer" / "Examples" / "ArmPushBox" / "arm.urdf"

# time (s), yaw, shoulder, elbow (rad)
KEYFRAMES = np.array([[0.0, 0.0, 0.0, 0.0],
                      [1.0, 0.3, 0.6, 1.2],
                      [2.0, 0.3, 1.0, 1.5],
                      [4.0, -1.0, 1.0, 1.5],
                      [5.0, -1.0, 0.3, 0.6]])
JOINTS = ("yaw", "shoulder", "elbow")


def make_sim(worlds: int = 1) -> sm.Sim:
    model = sm.load(ARM, fixed_base=True)
    for entry in model.import_report:
        print(f"{entry.kind}: {entry.element} {entry.attribute}: {entry.reason}")
    model.add_articulation([sm.Link(joint="free", name="box", joint_name="box", mass=0.5,
                                    inertia=(1.6e-3, 1.6e-3, 1.6e-3), shape=sm.Box((0.07, 0.07, 0.07)),
                                    parent_anchor=sm.Pose((0.45, -0.3, 0.07)))])
    return sm.Sim(model, worlds=worlds, dt=1 / 240, substeps=4)


def keyframe_step(sim: sm.Sim) -> bool:
    """One control step: interpolate the keyframes at the sim's time, write the
    drive targets by joint name, step. Returns False after the last keyframe."""
    t = sim.time
    sim.set_targets({name: np.interp(t, KEYFRAMES[:, 0], KEYFRAMES[:, 1 + k]) for k, name in enumerate(JOINTS)})
    sim.step()
    return sim.time < KEYFRAMES[-1, 0]


def main() -> None:
    sim = make_sim()
    start = sim.joint("box").q[0, :3].copy()
    if "--view" in sys.argv:
        from steel_metal import viewer
        viewer.show(sim, lambda: keyframe_step(sim))
    else:
        while keyframe_step(sim):
            pass
    end = sim.joint("box").q[0, :3]
    print("box moved from", np.round(start, 3), "to", np.round(end, 3))


if __name__ == "__main__":
    main()
