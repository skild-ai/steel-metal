"""Differentiate a closed-loop policy rollout on the hard Steel trajectory."""

from contextlib import closing

import mlx.core as mx
import numpy as np
from m1mic import nets, optim
from m1mic.algorithm import M1mic
from m1mic.mdp import unflatten_state
from m1mic.rot import mm3, skew
from steel_env import SteelEnv
from steel_metal.backward_mlx import EndpointReverseCursor
from steel_scene import (
    hard_simulator,
    joint_permutations,
    load_meta,
    offset,
    root_com,
    steel_coordinates,
    tracking_state,
)
from tracking_fk import TrackingKinematics


class WalkTrainer(M1mic):
    def __init__(self, config, *, warm_start, nesterov, solver_iterations=4, physics_substeps=2, mirror_policy=False):
        self.workers = None
        self.mirror_policy = mirror_policy
        self.reflection = None
        self.options = {
            "warm_start": warm_start,
            "nesterov": nesterov,
            "solver_iterations": solver_iterations,
            "physics_substeps": physics_substeps,
        }
        if config.vel_share:
            raise ValueError("This example trains the motion tracking actor")
        super().__init__(config)
        self.kin = self.mdp.kin = TrackingKinematics(self.meta)
        mx.set_cache_limit(512 * 1024 * 1024)

    def setup_physics(self, cfg):
        self.meta = load_meta()

    def make_env(self, n, mdp, **kwargs):
        return SteelEnv(self.meta, n, mdp, **self.options, **kwargs)

    def init(self):
        super().init()
        c = self.cfg
        if self.mirror_policy:
            from policy_symmetry import G1Reflection

            self.reflection = G1Reflection(self.meta, self.mirror, self.pi, c.hist, c.goal_frames)
            self.pi = self.reflection.project(self.pi, initialize=True)
            self.opt_pi = optim.init(self.pi, self.pi_mask)
            self.avg = self.pi, self.pi_b
        self.steel = hard_simulator(self.meta, c.pi_batch, **self.options)
        self.to_steel, self.to_tracker = joint_permutations(self.steel, self.meta)
        self.com = root_com(self.meta)
        self.nominal = mx.array(self.meta["default_joint_pos"])
        self.scale = mx.array(self.meta["action_scale"])
        self.tapes = [self.steel.backward_tape() for _ in range(c.horizon)]
        if any(t.method != "implicit_endpoint" for t in self.tapes):
            raise ValueError("G1 training requires the implicit endpoint backward method")
        self.wm, self.wm_b, self.opt_wm = {}, {}, {}
        self.finish_actor = mx.compile(self._pi_update_fn)
        self.score_seeds = mx.compile(mx.value_and_grad(self._score, argnums=(0, 1)))
        self.seed_in, self.seed_out = (
            mx.compile(self._seed_in),
            mx.compile(self._seed_out),
        )
        self.actor_update, self._pi_update = (
            self._closed_loop_update,
            self.record_and_update,
        )
        self.action = mx.compile(lambda pi, b, h, goal, z: nets.pi_apply(pi, b, h, goal, self.ref, z=z))
        self.read_state = mx.compile(lambda q, v: tracking_state(q, v, self.com, self.to_tracker))
        self.next_history = mx.compile(
            lambda h, s, a, xi, f, noise: mx.concatenate(
                [
                    h[:, 1:],
                    (self.mdp.obs(self.motion, unflatten_state(s), a, xi, f) + noise)[:, None],
                ],
                axis=1,
            )
        )

    def project_policy(self, parameters):
        return self.reflection.project(parameters) if self.reflection is not None else parameters

    def project_policy_normalizers(self, buffers):
        return self.reflection.balance_statistics(buffers) if self.reflection is not None else buffers

    def eprobe_tick(self, it):
        if self.workers is None:
            return super().eprobe_tick(it)
        # Reset selection and its random draws still happen on their original update.
        self.eprobe_control(it)
        if self.ep["left"]:
            self.workers.schedule_probes(self.eprobe_steps)

    def policy_update(self, lr, pi_lr):
        try:
            return super().policy_update(lr, pi_lr)
        finally:
            if self.workers is not None:
                self.workers.finish_probes()

    def _label_fn(self, wm_b, s, s1, f1, a, a_prev, xi, cmd=None):
        state = unflatten_state(s1)
        return (
            self.mdp.reward(self.motion, state, f1, a, a_prev),
            self.mdp.termination(self.motion, state, f1),
            {},
        )

    def wm_updates(self, lr):
        return {"wm": 0.0, "wm8": 0.0}

    def record_and_update(self, pi, opt, pi_b, wm, wm_b, critic, critic_b, start, hist, n_hist, noise, lr):
        mo, xi = self.motion, start["xi"]
        self.steel.set_state(*steel_coordinates(start["s"], self.com, self.to_steel))
        frames = mx.minimum(start["f"][None] + mx.arange(self.cfg.horizon)[:, None], mo.num_frames - 1)
        goals = mo.goal(frames, self.cfg.goal_frames)
        latent = nets.pi_encode(pi, pi_b, goals)
        h = self.mdp.obs(mo, unflatten_state(hist["s"]), hist["a_prev"], hist["xi"], hist["f"]) + n_hist
        states, actions, histories = [], [], []
        next_frames = mx.minimum(frames + 1, mo.num_frames - 1)
        B, D = self.steel.worlds, self.steel.dofs_per_world
        feedback = None
        if self.workers is not None:
            feedback = self.workers.exchange(self.cfg.horizon, (B, D), [self.steel.joint_q.shape, (B, D)])
        for t in range(self.cfg.horizon):
            # Save the exact noisy history that produced this control.
            histories.append(h)
            action = self.action(pi, pi_b, h, goals[t], latent[t])
            target = self.nominal + xi[:, self.layout.joint_offset] + self.scale * action
            target = mx.concatenate([mx.zeros((self.cfg.pi_batch, 6)), target[:, self.to_steel]], axis=-1)
            if states:
                target = mx.depends(target, states[-1])
            if feedback is None:
                self.tapes[t].step(self.steel.substeps, target_pos=target)
                q, v = self.steel.joint_q.mlx(), self.steel.joint_qd.mlx()
            else:
                q, v = feedback.step(target, t)
            state = self.read_state(q, v)
            states.append(state)
            actions.append(action)
            h = self.next_history(
                h,
                state,
                action,
                xi,
                next_frames[t],
                noise[t],
            )
        if feedback is None:
            mx.eval(states[-1])
        else:

            def step(i, target):
                self.tapes[i].step(self.steel.substeps, target_pos=target)
                return np.asarray(self.steel.joint_q), np.asarray(self.steel.joint_qd)

            self.workers.complete(feedback, len(states), step, states[-1])
        self.steel.check_constraint_capacity()
        with closing(EndpointReverseCursor(self.tapes)) as self.cursor:
            return self.actor_update(
                pi,
                opt,
                pi_b,
                {
                    "states": mx.stack(states),
                    "actions": mx.stack(actions),
                    "histories": mx.stack(histories),
                    "goals": goals,
                    "latent": latent,
                    "next_frames": next_frames,
                },
                {},
                critic,
                critic_b,
                start,
                hist,
                n_hist,
                noise,
                lr,
            )

    def _lift(self, state, x):
        p, R, v, w, q, qd = unflatten_state(state)
        n = q.shape[-1] + 6
        dp, dr, dj, dv, dw, djd = mx.split(x, [3, 6, n, n + 3, n + 6], axis=-1)
        drot = mm3(skew(dr), R)
        arm, darm = offset(R, self.com), offset(drot, self.com)
        return (
            # The Euler tape translates the free joint origin. Only its velocity is at the COM.
            p + dp,
            R + drot,
            v + dv - mx.linalg.cross(dw, arm) - mx.linalg.cross(w, darm),
            w + dw,
            q + dj[..., self.to_tracker],
            qd + djd[..., self.to_tracker],
        )

    def _obs_pull(self, state, action, xi, f1, dh):
        x = mx.zeros((state.shape[0], 2 * self.steel.dofs_per_world))

        def observe(tangent, control):
            return self.mdp.obs(self.motion, self._lift(state, tangent), control, xi, f1)

        _, (dx, da) = mx.vjp(observe, [x, action], [dh[:, -1]])
        return dx, da

    def _policy_pull(self, pi, pi_b, h, g, z, da, dh):
        def act(obs):
            return nets.pi_apply(pi, pi_b, obs, g, self.ref, z=z)

        _, (prior,) = mx.vjp(act, [h], [da])
        return prior + mx.concatenate([mx.zeros_like(dh[:, :1]), dh[:, :-1]], axis=1)

    def _score(self, x, actions, states, start, frames, goals, critic, critic_b):
        # The recorded trajectory is fixed for this partial derivative. The reverse
        # sweep below adds the state, action and observation-history dependencies.
        cfg, mo, mdp = self.cfg, self.motion, self.mdp
        H, B = frames.shape
        xi_n = self.layout.normalize(start["xi"])
        state = self._lift(states, x)
        traj = tuple(
            mx.concatenate([first[None], following])
            for first, following in zip(unflatten_state(start["s"]), state)
        )

        def flat(value):
            return value.reshape((-1,) + value.shape[2:])

        fk = self.kin.forward(*(flat(value) for value in traj))
        fk = tuple(v.reshape((H + 1, B) + v.shape[1:]) for v in fk)
        previous = mx.concatenate([start["a_prev"][None], actions[:-1]])
        r = mdp.reward(
            mo,
            tuple(map(flat, state)),
            flat(frames),
            flat(actions),
            flat(previous),
            w_contact=cfg.contact_reward,
            fk=tuple(flat(v[1:]) for v in fk),
        ).reshape(H, B)
        d = mdp.soft_termination(mo, tuple(map(flat, state)), flat(frames)).reshape(H, B)
        g_last = mo.goal(frames[-1], cfg.goal_frames)
        features = mdp.critic_features(mo, tuple(v[-1] for v in state), frames[-1], xi_n, bp=fk[0][-1])
        v = nets.critic_apply(critic, critic_b, mx.concatenate([features, g_last], axis=-1))
        alive = mx.cumprod(1 - d, axis=0)
        weight = mx.concatenate([mx.ones_like(alive[:1]), alive[:-1]])
        discount = mx.power(cfg.gamma, mx.arange(H).astype(mx.float32))[:, None]
        score = (discount * weight * r).sum(0) + cfg.gamma**H * alive[-1] * v
        f = mx.minimum(start["f"][None] + mx.arange(H)[:, None], mo.num_frames - 1)
        return -score.mean(), {
            "S_c": traj,
            "bp_c": fk[0],
            "F": f,
            "F1": frames,
            "G": goals,
            "g_H": g_last,
            "xi_n": xi_n,
            "r": r,
            "d": d,
            "c_t": weight,
            "surv": alive[-1],
        }

    def _seed_in(self, state, action, xi, f1, dh, local, future):
        dx, da = self._obs_pull(state, action, xi, f1, dh)
        q, v = mx.split(local + dx + future, 2, axis=-1)
        return q, v, da

    def _seed_out(self, pi, pi_b, h, g, z, dh, da, local, result):
        future = mx.concatenate([result[0, 0], result[0, 1]], axis=-1)
        seed = local + da + result[:, 2, :, 6:].sum(0)[:, self.to_tracker] * self.scale
        return future, self._policy_pull(pi, pi_b, h, g, z, seed, dh), seed

    def _closed_loop_update(
        self,
        pi,
        opt,
        pi_b,
        record,
        unused,
        critic,
        critic_b,
        start,
        hist,
        n_hist,
        noise,
        lr,
    ):
        states, actions = record["states"], record["actions"]
        hs, goals, z, f1 = (record[k] for k in ("histories", "goals", "latent", "next_frames"))
        x = mx.zeros((*states.shape[:2], 2 * self.steel.dofs_per_world))
        (score, aux), (state_bar, action_bar) = self.score_seeds(
            x, actions, states, start, f1, goals, critic, critic_b
        )
        future, dh = mx.zeros_like(x[0]), mx.zeros_like(hs[0])
        seeds = []
        count = self.steel.substeps
        H, B = states.shape[:2]
        D = self.steel.dofs_per_world
        feedback = self.workers.exchange(H, (2, B, D), [(count, 5, B, D)]) if self.workers else None
        for t in reversed(range(H)):
            q, v, da = self.seed_in(states[t], actions[t], start["xi"], f1[t], dh, state_bar[t], future)
            if feedback is None:
                result = self.cursor.apply(t * count, count, q, v)
            else:
                result, = feedback.step(mx.stack([q, v]), H - 1 - t)
            future, dh, seed = self.seed_out(pi, pi_b, hs[t], goals[t], z[t], dh, da, action_bar[t], result)
            seeds.append(seed)
        rec = {
            "hist": hs,
            "goals": goals,
            "score": score,
            "aux": aux,
            "seed": mx.stack(seeds[::-1]),
        }
        if feedback is not None:

            def pull(i, cotangent):
                return [self.cursor.apply_host((H - i - 1) * count, count, cotangent)]

            self.workers.complete(feedback, H, pull, rec["seed"])
        return self.finish_actor(pi, opt, pi_b, rec, {}, critic, critic_b, start, hist, n_hist, noise, lr)

    def imagine(self, pi, pi_b, record, unused, critic, critic_b, start, h0, noise):
        # Its primal value is the original tracking score. Seed a single batched
        # actor VJP with the total action derivatives from all control boundaries.
        policy = nets.pi_apply(pi, pi_b, record["hist"], record["goals"], self.ref)
        return record["score"] + ((policy - mx.stop_gradient(policy)) * record["seed"]).sum(), record["aux"]
