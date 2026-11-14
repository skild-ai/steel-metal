"""An arm following keyframes to push a box, addressed by joint name.

    python examples/push_box.py            # headless: prints where the box ended up
    python examples/push_box.py --view     # watch it (needs libSteelViewerC.dylib)

The arm is ``sm.pushing_arm()``: joints "shoulder" and "elbow" (PD-driven,
revolute about z), and a free "box". Its colliders are posed capsules and a
paddle, so the Sim runs on the collision pipeline by itself.
"""

from __future__ import annotations

import sys

import numpy as np

import steel_metal as sm

# time (s), shoulder (rad), elbow (rad): hold behind the box, sweep through it.
KEYFRAMES = np.array([[0.0, 1.3, 0.0],
                      [0.5, 1.3, 0.0],
                      [2.5, -0.4, 0.2],
                      [3.0, -0.4, 0.2]])


def make_sim(worlds: int = 1) -> sm.Sim:
    sim = sm.Sim(sm.pushing_arm(), worlds=worlds, dt=1 / 240, substeps=4)
    q = sim.joint_q.numpy().copy()
    q[:, sim.coord_slice("shoulder")] = KEYFRAMES[0, 1]  # start clear of the box
    q[:, sim.coord_slice("elbow")] = KEYFRAMES[0, 2]
    sim.set_state(q)
    return sim


def keyframe_step(sim: sm.Sim) -> bool:
    """One control step: interpolate the keyframes at the sim's time, write the
    two drive targets by name, step. Returns False after the last keyframe."""
    t = sim.time
    sim.set_targets({"shoulder": np.interp(t, KEYFRAMES[:, 0], KEYFRAMES[:, 1]),
                     "elbow": np.interp(t, KEYFRAMES[:, 0], KEYFRAMES[:, 2])})
    sim.step()
    return sim.time < KEYFRAMES[-1, 0]


def main() -> None:
    sim = make_sim()
    if "--view" in sys.argv:
        from steel_metal import viewer
        viewer.show(sim, lambda: keyframe_step(sim))
    else:
        while keyframe_step(sim):
            pass
    print("box position", sim.joint("box").q[0, :3])


if __name__ == "__main__":
    main()
