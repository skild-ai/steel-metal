"""Any external controller drives a Sim through the same few calls.

A controller is a callable ``controller(sim) -> None`` run once per control
step before ``sim.step()``: it reads state (zero-copy views) and writes
inputs. Nothing in steel_metal knows about it. Three shapes of the pattern,
all on the quadruped (contacts with the ground every step):

* ``ScriptedPD``: keyframed joint targets, interpolated in numpy, written by name.
* ``NumpyPolicy``: observation -> action with a numpy "network" (a stub with
  fixed random weights: the plumbing, not a trained policy).
* ``MLXPolicy``: the same in MLX, reading the state as MLX arrays over the
  solver's memory and handing the action to ``step`` without a host copy.

    python examples/controllers.py [scripted|numpy|mlx] [--view]
"""

from __future__ import annotations

import sys
from typing import Callable

import numpy as np

import steel_metal as sm

LEG_JOINTS = [f"{leg}_{part}" for leg in ("front_left", "front_right", "rear_left", "rear_right")
              for part in ("hip", "knee")]


def named_quadruped() -> sm.Model:
    """``sm.quadruped()`` with names: torso "torso" (joint "root"), legs
    "<leg>_hip" / "<leg>_knee" for front_left, front_right, rear_left, rear_right."""
    model = sm.quadruped()
    links = model.articulations[0]
    names = ["root"] + LEG_JOINTS
    from dataclasses import replace
    model.articulations[0] = [replace(link, name="torso" if i == 0 else names[i] + "_link", joint_name=names[i])
                              for i, link in enumerate(links)]
    return model


class ScriptedPD:
    """A trot-like keyframe loop: hips swing in antiphase, knees follow."""

    def __init__(self, period: float = 0.6, amplitude: float = 0.35):
        self.period, self.amplitude = period, amplitude

    def __call__(self, sim: sm.Sim) -> None:
        phase = 2 * np.pi * sim.time / self.period
        targets = {}
        for k, leg in enumerate(("front_left", "front_right", "rear_left", "rear_right")):
            offset = 0.0 if k in (0, 3) else np.pi  # diagonal pairs together
            targets[f"{leg}_hip"] = self.amplitude * np.sin(phase + offset)
            targets[f"{leg}_knee"] = -0.5 * self.amplitude * (1 + np.cos(phase + offset))
        sim.set_targets(targets)


class NumpyPolicy:
    """obs = [joint_q, joint_qd] of every world -> leg targets, a tiny tanh MLP."""

    def __init__(self, sim: sm.Sim, seed: int = 0, scale: float = 0.3):
        rng = np.random.default_rng(seed)
        obs = sim.coords_per_world + sim.dofs_per_world
        self.w1 = rng.normal(0, 1 / np.sqrt(obs), (obs, 32)).astype(np.float32)
        self.w2 = rng.normal(0, 1 / np.sqrt(32), (32, len(LEG_JOINTS))).astype(np.float32)
        self.scale = scale
        self.columns = np.concatenate([np.arange(sim.dof_slice(j).start, sim.dof_slice(j).stop) for j in LEG_JOINTS])

    def __call__(self, sim: sm.Sim) -> None:
        obs = np.concatenate([sim.joint_q.numpy(), sim.joint_qd.numpy()], axis=1)  # zero-copy reads
        action = self.scale * np.tanh(np.tanh(obs @ self.w1) @ self.w2)
        targets = np.zeros((sim.worlds, sim.dofs_per_world), np.float32)
        targets[:, self.columns] = action
        sim.set_inputs(target_pos=targets)


class MLXPolicy:
    """The same MLP in MLX: state read as MLX arrays over the solver's memory,
    the action bound to the next step on the GPU (no host round trip)."""

    def __init__(self, sim: sm.Sim, seed: int = 0, scale: float = 0.3):
        import mlx.core as mx

        self.mx = mx
        key = mx.random.key(seed)
        k1, k2 = mx.random.split(key)
        obs = sim.coords_per_world + sim.dofs_per_world
        self.w1 = mx.random.normal((obs, 32), key=k1) / np.sqrt(obs)
        self.w2 = mx.random.normal((32, len(LEG_JOINTS)), key=k2) / np.sqrt(32)
        self.scale = scale
        mask = np.zeros((len(LEG_JOINTS), sim.dofs_per_world), np.float32)
        for row, joint in enumerate(LEG_JOINTS):
            mask[row, sim.dof_slice(joint).start] = 1.0
        self.scatter = mx.array(mask)  # action columns -> dof columns
        self.q, self.qd = sim.joint_q.mlx(), sim.joint_qd.mlx()

    def __call__(self, sim: sm.Sim) -> None:
        mx = self.mx
        obs = mx.concatenate([self.q, self.qd], axis=1)
        action = self.scale * mx.tanh(mx.tanh(obs @ self.w1) @ self.w2)
        sim.set_inputs(target_pos=(action @ self.scatter).astype(mx.float32))


def run(sim: sm.Sim, controller: Callable[[sm.Sim], None], steps: int) -> None:
    """The whole integration: control, then step, once per control step."""
    for _ in range(steps):
        controller(sim)
        sim.step()


def main() -> None:
    kind = next((a for a in sys.argv[1:] if not a.startswith("--")), "scripted")
    sim = sm.Sim(named_quadruped(), worlds=16, dt=1 / 240, substeps=4, on_failure="reset")
    controller = {"scripted": lambda: ScriptedPD(), "numpy": lambda: NumpyPolicy(sim),
                  "mlx": lambda: MLXPolicy(sim)}[kind]()
    if "--view" in sys.argv:
        from steel_metal import viewer

        def frame():
            controller(sim)
            sim.step()
        viewer.show(sim, frame)
    else:
        run(sim, controller, 240)
        print(kind, "torso heights", np.round(sim.joint("root").q[:, 2], 3))


if __name__ == "__main__":
    main()
