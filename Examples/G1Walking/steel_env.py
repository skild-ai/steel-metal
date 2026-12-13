"""Resident Steel collection and probe worlds for the upstream tracking task."""

import mlx.core as mx
import numpy as np
from m1mic.mdp import flatten_state
from m1mic.sim import Sim
from steel_scene import (
    hard_simulator,
    joint_permutations,
    root_com,
    steel_coordinates,
    tracking_state,
)


class SteelEnv(Sim):
    def __init__(
        self,
        meta,
        n,
        mdp,
        *,
        warm_start=True,
        nesterov=True,
        solver_iterations=4,
        physics_substeps=2,
        **kwargs,
    ):
        super().__init__(None, meta, n, mdp, **kwargs)
        self.native = hard_simulator(
            meta,
            n,
            warm_start=warm_start,
            nesterov=nesterov,
            solver_iterations=solver_iterations,
            physics_substeps=physics_substeps,
        )
        self.perm, self.inv = joint_permutations(self.native, meta)
        self.control = np.zeros((n, self.native.dofs_per_world), dtype=np.float32)
        self.order = np.asarray(self.perm)
        self.paused_worlds = self.paused_snapshot = None
        self.com = root_com(meta)
        self.read_state = mx.compile(lambda q, v: tracking_state(q, v, self.com, self.inv))

    def physics_storage(self):
        return {"raw": np.zeros((self.N, 13 + 2 * self.J), np.float32)}

    def init(self, motion):
        st = super().init(motion)
        st["xi"][:, self.layout.friction] = 1.0
        st["xi"][:, self.layout.com] = 0.0
        return st

    def flat_state(self, st, idx=None):
        return st["raw"] if idx is None else st["raw"][idx]

    def write_reset(self, st, idx, state):
        self.paused_worlds = self.paused_snapshot = None
        raw = flatten_state(state)
        q, v = steel_coordinates(raw, self.com, self.perm)
        self.native.set_state(q, v, worlds=idx)
        st["raw"][idx] = np.asarray(raw)

    def advance(self, st, target, xi, idx):
        if np.any(xi[:, 0] != 1) or np.any(xi[:, self.layout.com] != 0):
            raise ValueError("This Steel environment uses nominal friction and COM")
        active = np.ones(self.N, bool)
        if idx is not None:
            active[:] = False
            active[idx] = True
        if self.eval_mode:
            active &= ~st["done_eval"]
        if not active.any():
            return
        paused = None
        if not active.all():
            worlds = np.flatnonzero(~active)
            # The probe worlds stay frozen until their next reset. Steel rebases
            # warm-history stamps when restoring the same snapshot at a later step.
            if self.eval_mode and np.array_equal(worlds, self.paused_worlds):
                paused = self.paused_snapshot
            else:
                paused = self.native.snapshot(worlds=worlds)
                if self.eval_mode:
                    self.paused_worlds, self.paused_snapshot = worlds, paused
            target = np.where(active[:, None], target, self.default_q)
        elif self.eval_mode:
            self.paused_worlds = self.paused_snapshot = None
        self.control[:, 6:] = target[:, self.order]
        try:
            self.native.step(target_pos=self.control)
            self.native.check_constraint_capacity()
        finally:
            if paused is not None:
                self.native.restore(paused)
        raw = np.asarray(self.read_state(self.native.joint_q.mlx(), self.native.joint_qd.mlx()))
        # step_core retains the old array for replay. Replace it without aliasing.
        st["raw"] = np.where(active[:, None], raw, st["raw"])
