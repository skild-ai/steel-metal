# SPDX-License-Identifier: Apache-2.0
"""Small deterministic scenes for the Newton SolverSteel goldens.

Every scene is a ``Spec``: a builder function, the initial joint state, the SolverSteel keyword
arguments and the step schedule. Units are SI, Z is up, gravity is (0, 0, -9.81).
"""

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton

# Contact gap of every shape (steel-webgpu's tools/scenes.py uses the same 1 cm instead of Newton's
# 10 cm default, which would create speculative contacts a hand-width away).
GAP = 0.01
FPS = 60
SUBSTEPS = 4
DT = 1.0 / (FPS * SUBSTEPS)

# Options passed to every SolverSteel. Everything not listed is the constructor default, and the
# golden's JSON records the full effective option set read back from the solver.
BASE_OPTIONS = {
    "iterations": 12,
    "enable_joint_limits": True,
}

# Options of every newton.CollisionPipeline (everything else default).
PIPELINE_OPTIONS = {"deterministic": True}


def tf(p=(0.0, 0.0, 0.0), q=None):
    return wp.transform(wp.vec3(*p), wp.quat_identity() if q is None else q)


def quat_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(angle / 2)
    return wp.quat(*(axis * s), math.cos(angle / 2))


def builder():
    b = newton.ModelBuilder()  # up_axis Z, gravity -9.81
    b.default_shape_cfg.gap = GAP
    return b


def cfg(**kw):
    c = newton.ModelBuilder.ShapeConfig(gap=GAP)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


@dataclass
class Spec:
    name: str
    about: str
    build: object  # () -> ModelBuilder (not finalized)
    steps: int = 240
    options: dict = field(default_factory=dict)  # added to BASE_OPTIONS
    # (model, joint_q, joint_qd) -> None; edits the numpy initial state in place
    init: object = None
    # [{"after_step": k, "type": "reset", "worlds": [..]}]
    events: list = field(default_factory=list)
    checks: list = field(default_factory=list)  # names of extra self-checks run by export_golden

    def solver_options(self):
        return {**BASE_OPTIONS, **self.options}


# ---------------------------------------------------------------------------------------------
# Scene pieces


def add_drop_box(b, z=0.3, yaw=0.3, mu=0.5):
    body = b.add_body(xform=tf((0.0, 0.0, z), quat_axis_angle((0, 0, 1), yaw)), label="box")
    b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg(mu=mu, density=1000.0))
    return body


INCLINE_ANGLE = math.radians(20.0)


def add_incline_box(b, mu, start=-0.6, clearance=0.001):
    """A static 20 deg slab (downhill = +x) and a 10 cm box ``clearance`` above its top face."""
    rot = quat_axis_angle((0, 1, 0), INCLINE_ANGLE)
    R = np.array(wp.quat_to_matrix(rot)).reshape(3, 3)
    center = np.array((0.0, 0.0, 0.5))
    b.add_shape_box(-1, xform=tf(center, rot), hx=1.0, hy=0.4, hz=0.05, cfg=cfg(mu=mu), label="incline")
    n = R[:, 2]
    p = center + R @ np.array((start, 0.0, 0.0)) + n * (0.05 + 0.05 + clearance)
    body = b.add_body(xform=tf(p, rot), label="box")
    b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=cfg(mu=mu, density=500.0))
    return body


def add_chain(b, links=4, base=(0.0, 0.0, 1.0), limits=None, drive=None, collide=False):
    """Fixed-base chain of revolute links (axis y); at q = 0 the links point along +x."""
    half = 0.1
    joints = []
    parent = -1
    for i in range(links):
        link = b.add_link(label=f"link{i}")
        b.add_shape_box(link, hx=half, hy=0.02, hz=0.02, cfg=cfg(density=1000.0, has_shape_collision=collide))
        kw = {}
        if limits is not None:
            kw.update(limit_lower=limits[i][0], limit_upper=limits[i][1])
        if drive is not None:
            kw.update(target_q=drive["target_q"][i], target_ke=drive["ke"], target_kd=drive["kd"])
        j = b.add_joint_revolute(
            parent,
            link,
            parent_xform=tf(base) if parent < 0 else tf((half, 0.0, 0.0)),
            child_xform=tf((-half, 0.0, 0.0)),
            axis=(0.0, 1.0, 0.0),
            label=f"joint{i}",
            **kw,
        )
        joints.append(j)
        parent = link
    b.add_articulation(joints, label="chain")
    return joints


def driven_four_bar():
    """A powered crank and a passive rocker joined by a 40 cm coupler; see Newton's four-bar test."""
    b = builder()
    # The links meet at their bearings. Disable link geometry collisions to measure the loop in isolation.
    shape = cfg(has_shape_collision=False)
    def link(name, center, half):
        body = b.add_link(xform=tf(center), label=name)
        b.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=shape)
        return body

    crank = link("crank", (0, 0, .5), (.02, .02, .1))
    coupler = link("coupler", (.2, 0, .4), (.2, .02, .02))
    rocker = link("rocker", (.4, 0, .5), (.02, .02, .1))
    axis = (0, 1, 0)
    drive = b.add_joint_revolute(-1, crank, axis=axis, parent_xform=tf((0, 0, .6)),
                                 child_xform=tf((0, 0, .1)), target_q=.6, target_ke=50.,
                                 target_kd=5., label="crank_drive")
    bearing = b.add_joint_revolute(crank, coupler, axis=axis, parent_xform=tf((0, 0, -.1)),
                                   child_xform=tf((-.2, 0, 0)), label="coupler_bearing")
    follower = b.add_joint_revolute(-1, rocker, axis=axis, parent_xform=tf((.4, 0, .6)),
                                    child_xform=tf((0, 0, .1)), label="passive_rocker")
    b.add_articulation([drive, bearing, follower], label="four_bar")
    b.add_joint_ball(coupler, rocker, parent_xform=tf((.2, 0, 0)),
                     child_xform=tf((0, 0, -.1)), label="closure")
    return b


def add_floating_base(b, z=0.45):
    """A box torso on a free joint with two revolute legs (axis y) hanging from its ends."""
    torso = b.add_link(xform=tf((0.0, 0.0, z), quat_axis_angle((1, 0.3, 0), 0.25)), label="torso")
    b.add_shape_box(torso, hx=0.15, hy=0.08, hz=0.05, cfg=cfg(mu=0.6, density=800.0))
    joints = [b.add_joint_free(torso, label="root")]
    for i, (x, q0) in enumerate(((-0.13, 0.4), (0.13, -0.6))):
        leg = b.add_link(label=f"leg{i}")
        b.add_shape_capsule(leg, radius=0.025, half_height=0.08, cfg=cfg(mu=0.6, density=800.0))
        joints.append(
            b.add_joint_revolute(
                torso,
                leg,
                parent_xform=tf((x, 0.0, -0.05)),
                child_xform=tf((0.0, 0.0, 0.105)),
                axis=(0.0, 1.0, 0.0),
                limit_lower=-1.2,
                limit_upper=1.2,
                label=f"hip{i}",
            )
        )
    b.add_articulation(joints, label="walker")
    return joints


# ---------------------------------------------------------------------------------------------
# Initial-state helpers (numpy, edited in place)


def set_free(model, q, qd, joint, pos=None, quat=None, lin=None, ang=None):
    s = model.joint_q_start.numpy()[joint]
    d = model.joint_qd_start.numpy()[joint]
    if pos is not None:
        q[s : s + 3] = pos
    if quat is not None:
        q[s + 3 : s + 7] = quat
    if lin is not None:
        qd[d : d + 3] = lin
    if ang is not None:
        qd[d + 3 : d + 6] = ang


def set_revolute(model, q, qd, joint, angle=None, rate=None):
    if angle is not None:
        q[model.joint_q_start.numpy()[joint]] = angle
    if rate is not None:
        qd[model.joint_qd_start.numpy()[joint]] = rate


def joints_labelled(model, suffix):
    return [j for j, label in enumerate(model.joint_label) if label.split("/")[-1] == suffix]


# ---------------------------------------------------------------------------------------------
# Scenes


def box_drop():
    b = builder()
    b.add_ground_plane(cfg=cfg(mu=0.5))
    add_drop_box(b)
    return b


def incline(mu):
    def build():
        b = builder()
        add_incline_box(b, mu)
        return b

    return build


CHAIN_Q0 = (0.5, -0.3, 0.2, 0.1)


def chain():
    b = builder()
    add_chain(b)
    return b


def chain_init(model, q, qd):
    for j, a in zip(range(4), CHAIN_Q0, strict=True):
        set_revolute(model, q, qd, j, angle=a)


CHAIN_LIMITS = ((-0.2, 0.6), (-0.35, 0.35), (-0.35, 0.35), (-0.35, 0.35))
CHAIN_DRIVE = {"target_q": (0.3, -0.3, 0.3, -0.3), "ke": 20.0, "kd": 0.5}


def chain_limits_drive():
    b = builder()
    add_chain(b, limits=CHAIN_LIMITS, drive=CHAIN_DRIVE)
    return b


def chain_limits_drive_init(model, q, qd):
    for j, (a, w) in enumerate(((0.8, 2.0), (0.3, 0.0), (-0.5, -3.0), (0.0, 4.0))):
        set_revolute(model, q, qd, j, angle=a, rate=w)


def floating_base():
    b = builder()
    b.add_ground_plane(cfg=cfg(mu=0.6))
    add_floating_base(b)
    return b


def floating_base_init(model, q, qd):
    set_free(model, q, qd, 0, lin=(0.3, 0.0, 0.0), ang=(0.0, 0.0, 1.5))
    set_revolute(model, q, qd, 1, angle=0.4, rate=1.0)
    set_revolute(model, q, qd, 2, angle=-0.6)


# Friction scenes (Documentation/Friction.md): sliding to rest, spin, combine modes, restitution.


def add_resting_box(b, half=(0.1, 0.1, 0.1), mu=0.5, restitution=0.0, density=1000.0):
    body = b.add_body(xform=tf((0.0, 0.0, half[2])), label="box")
    b.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=cfg(mu=mu, density=density, restitution=restitution))
    return body


def box_slide():
    b = builder()
    b.add_ground_plane(cfg=cfg(mu=0.5))
    add_resting_box(b, half=(0.15, 0.1, 0.05))
    return b


def box_slide_init(model, q, qd):
    """Thrown along the ground: slides at mu g = 4.9 m/s^2 and stops after about 0.33 s."""
    set_free(model, q, qd, 0, lin=(1.5, 0.6, 0.0), ang=(0.0, 0.0, 0.8))


def box_spin():
    b = builder()
    b.add_ground_plane(cfg=cfg(mu=0.5))
    add_resting_box(b, half=(0.15, 0.1, 0.05))
    return b


def box_spin_init(model, q, qd):
    """Spinning in place about the vertical: the friction anchors' couple stops it."""
    set_free(model, q, qd, 0, ang=(0.0, 0.0, 4.0))


def incline_combine():
    """A box with mu 0.2 on a slab with mu 0.8: 'min' combines to 0.2 < tan 20 deg and it slides
    (the default 'average', 0.5, would stick)."""
    b = builder()
    rot = quat_axis_angle((0, 1, 0), INCLINE_ANGLE)
    R = np.array(wp.quat_to_matrix(rot)).reshape(3, 3)
    center = np.array((0.0, 0.0, 0.5))
    b.add_shape_box(-1, xform=tf(center, rot), hx=1.0, hy=0.4, hz=0.05, cfg=cfg(mu=0.8), label="incline")
    p = center + R @ np.array((-0.6, 0.0, 0.0)) + R[:, 2] * (0.05 + 0.05 + 0.001)
    body = b.add_body(xform=tf(p, rot), label="box")
    b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=cfg(mu=0.2, density=500.0))
    return b


def bounce():
    """A sphere with restitution 0.6 dropped with a sideways speed onto a ground of restitution 0.6."""
    b = builder()
    b.add_ground_plane(cfg=cfg(mu=0.5, restitution=0.6))
    body = b.add_body(xform=tf((0.0, 0.0, 0.4)), label="ball")
    b.add_shape_sphere(body, radius=0.1, cfg=cfg(mu=0.5, density=500.0, restitution=0.6))
    return b


def bounce_init(model, q, qd):
    set_free(model, q, qd, 0, lin=(0.5, 0.0, 0.0))


WORLDS = 4


def _template_box_chain():
    t = builder()
    add_drop_box(t)
    add_chain(t, links=2, base=(0.0, 0.5, 1.0))
    return t


def multi_world():
    b = builder()
    b.replicate(_template_box_chain(), WORLDS)
    b.add_ground_plane(cfg=cfg(mu=0.5))
    return b


def multi_world_init(model, q, qd):
    """Per world: different drop height, yaw and twist of the box, and different chain angles."""
    free = [j for j, t in enumerate(model.joint_type.numpy()) if t == newton.JointType.FREE]
    joint_world = model.joint_world.numpy()
    for w in range(WORLDS):
        jf = [j for j in free if joint_world[j] == w][0]
        yaw = 0.3 + 0.4 * w
        set_free(
            model, q, qd, jf,
            pos=(0.0, 0.0, 0.25 + 0.1 * w),
            quat=np.array(quat_axis_angle((0.3 + 0.2 * w, 0.1, 1.0), yaw)),
            lin=(0.2 * w, -0.1 * w, 0.0),
            ang=(0.0, 0.5 * w, 1.0 - 0.5 * w),
        )
        revs = [j for j in range(model.joint_count) if joint_world[j] == w and model.joint_type.numpy()[j] == newton.JointType.REVOLUTE]
        set_revolute(model, q, qd, revs[0], angle=0.2 + 0.3 * w)
        set_revolute(model, q, qd, revs[1], angle=-0.4 + 0.2 * w, rate=0.5 * w)


def _template_incline_chain():
    t = builder()
    add_incline_box(t, mu=0.8, clearance=0.0)
    add_chain(t, links=2, base=(0.0, 1.0, 1.0))
    return t


def reset_worlds():
    b = builder()
    b.replicate(_template_incline_chain(), WORLDS)
    return b


def reset_worlds_init(model, q, qd):
    """Per world: the box starts at rest, touching the slab, at a different place and yaw on it; the chain
    starts at different angles. The boxes stick, so at the reset each box sits close to its initial pose
    with a loaded friction patch whose carried anchor the reset has to discard."""
    joint_world = model.joint_world.numpy()
    jt = model.joint_type.numpy()
    qs = model.joint_q_start.numpy()
    rot = np.array(quat_axis_angle((0, 1, 0), INCLINE_ANGLE))
    R = np.array(wp.quat_to_matrix(wp.quat(*rot))).reshape(3, 3)
    for w in range(WORLDS):
        jf = [j for j in range(model.joint_count) if joint_world[j] == w and jt[j] == newton.JointType.FREE][0]
        pos = q[qs[jf] : qs[jf] + 3] + R @ np.array((0.1 * w, 0.05 * w, 0.0))
        quat = np.array(wp.quat(*rot) * quat_axis_angle((0, 0, 1), 0.3 * w))
        set_free(model, q, qd, jf, pos=pos, quat=quat)
        revs = [j for j in range(model.joint_count) if joint_world[j] == w and jt[j] == newton.JointType.REVOLUTE]
        set_revolute(model, q, qd, revs[0], angle=0.1 + 0.4 * w)
        set_revolute(model, q, qd, revs[1], angle=-0.2 * w)


SCENES = {
    s.name: s
    for s in (
        Spec("driven_four_bar", "A crank drives a passive rocker through a ball closure for three seconds.",
             driven_four_bar, steps=720, options={"iterations": 16}),
        Spec("box_drop", "A 20 cm box (8 kg) dropped from 20 cm onto the ground plane, landing and resting.", box_drop),
        Spec("incline_stick", "A 10 cm box on a 20 deg static slab with mu = 0.8 (> tan 20 deg): it settles and sticks.", incline(0.8)),
        Spec("incline_slip", "The same box with mu = 0.2 (< tan 20 deg): it slides down at about 1.5 m/s^2.", incline(0.2)),
        Spec("chain", "A 4-link revolute chain (axis y) on a fixed base, released from a bent pose; no contacts, no limits.", chain, init=chain_init),
        Spec(
            "chain_limits_drive",
            "The 4-link chain with joint limits and implicit PD position drives (drive_mode augmented); "
            "starts outside two limits with joint velocities.",
            chain_limits_drive,
            init=chain_limits_drive_init,
        ),
        Spec(
            "floating_base",
            "A box torso on a free joint with two limited revolute legs, thrown spinning onto the ground "
            "(immediate articulated contact response).",
            floating_base,
            init=floating_base_init,
        ),
        Spec(
            "floating_base_propagation",
            "floating_base with articulated_contact_response='propagation' and solve_mode='colored' "
            "(on CPU the colored mode sweeps in serial order).",
            floating_base,
            init=floating_base_init,
            options={"articulated_contact_response": "propagation", "solve_mode": "colored"},
        ),
        Spec(
            "multi_world",
            "4 worlds of {free box dropped on the shared ground plane, 2-link fixed-base chain}, all at the "
            "same place, with different initial states per world.",
            multi_world,
            init=multi_world_init,
            checks=["world_independence"],
        ),
        Spec(
            "box_slide",
            "A 0.3 x 0.2 x 0.1 m box thrown along the ground (1.5, 0.6) m/s with spin 0.8 rad/s, mu 0.5: "
            "it slides to rest (friction patches release while sliding and re-anchor at rest).",
            box_slide,
            init=box_slide_init,
        ),
        Spec(
            "box_slide_point",
            "box_slide with point friction (friction_anchor_beta=0): friction rows at every contact.",
            box_slide,
            init=box_slide_init,
            options={"friction_anchor_beta": 0.0},
        ),
        Spec(
            "box_slide_shared",
            "box_slide with point friction and contact_shared_anchor=True: every contact row acts at the "
            "midpoint of its witness points.",
            box_slide,
            init=box_slide_init,
            options={"friction_anchor_beta": 0.0, "contact_shared_anchor": True},
        ),
        Spec(
            "box_spin",
            "The 0.3 x 0.2 x 0.1 m box spinning at 4 rad/s about the vertical on the ground, mu 0.5: the "
            "two patch anchors' friction couple stops it.",
            box_spin,
            init=box_spin_init,
        ),
        Spec(
            "incline_combine",
            "A 10 cm box with mu 0.2 on a 20 deg slab with mu 0.8, friction_combine='min': slides at mu 0.2.",
            incline_combine,
            options={"friction_combine": "min"},
        ),
        Spec(
            "bounce",
            "A 0.1 m sphere with restitution 0.6 dropped from 0.3 m onto a ground with restitution 0.6, "
            "moving sideways at 0.5 m/s: it bounces (rebound -e u_start) and rolls.",
            bounce,
            init=bounce_init,
        ),
        Spec(
            "reset_worlds",
            "4 worlds of {box resting on a 20 deg slab with mu 0.8, 2-link chain}; after step 120 worlds 1 and 3 are "
            "written back to their initial state and SolverSteel.reset(state, world_mask) is called for them.",
            reset_worlds,
            init=reset_worlds_init,
            events=[{"after_step": 120, "type": "reset", "worlds": [1, 3]}],
            checks=["reset_replay"],
        ),
    )
}
