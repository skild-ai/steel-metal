# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared serial scenes, signed perturbations and tape checks."""

import ctypes

import numpy as np
import pytest
import steel_metal as sm

DT = 0.005


def serial(model, worlds, *, dt=DT, iterations=64, **options):
    settings = dict(preset="newton", solve_mode="serial", contacts="auto", observables="contact_f")
    return sm.Sim(model, worlds, dt=dt, iterations=iterations, **(settings | options))


def scene(*links, gravity=(0, 0, 0), ground=None):
    return sm.Model(gravity=gravity, ground=ground).add_articulation(links)


def sphere(*, gravity=(0, 0, 0), friction=0, inertia=0.1, **options):
    sole = sm.Link(
        name="sole", joint="free", mass=2, inertia=(inertia,) * 3, angular_damping=0,
        friction=friction, restitution=0, shape=sm.Sphere(0.1), **options,
    )
    return scene(sole, gravity=gravity, ground=sm.Ground(friction=friction))


def rail_foot(colliders, ground=sm.Ground(friction=1)):
    return scene(
        sm.Link(joint="prismatic", axis=(1, 0, 0)),
        sm.Link(name="foot", parent=0, joint="prismatic", axis=(0, 0, 1),
                mass=2, colliders=colliders, friction=1, restitution=0),
        gravity=(0, 0, -9.81), ground=ground,
    )


def state(sim):
    return tuple(a.numpy().copy() for a in (sim.joint_q, sim.joint_qd))


def assert_state(sim, expected):
    for actual, reference in zip(state(sim), expected, strict=True):
        np.testing.assert_array_equal(actual.view("u4"), reference.view("u4"))


def record(sim, steps=1, probes=(), **inputs):
    """Record an interval from the same complete initial state as a hard reference."""
    start = sim.snapshot()
    sim.step(steps, **inputs)
    expected = state(sim)
    sim.restore(start)
    tape = sim.backward_tape(probes)
    tape.step(steps, **inputs)
    assert_state(sim, expected)
    return tape


def basis(values, axis):
    seed = np.zeros_like(values)
    seed[..., axis] = 1
    return seed


def signed(values, width):
    return (values[1::2] - values[2::2]) / (2 * width)


def writable_coordinates(sim):
    # A synchronized test edit of q preserves the already-created friction anchor.
    return np.ctypeslib.as_array(
        (ctypes.c_float * sim.worlds * sim.coords_per_world).from_address(sim.joint_q.address)
    ).reshape(sim.worlds, sim.coords_per_world)


def mlx_vjp(tape, pose, rate, *, normal=None, vector=None, **options):
    mx = pytest.importorskip("mlx.core")
    from steel_metal.backward_mlx import MLXRecording

    shape = (tape._sim.worlds, tape._count)
    return np.asarray(MLXRecording(tape).backward(
        mx.array(pose), mx.array(rate), mx.zeros(shape) if normal is None else mx.array(normal),
        mx.zeros((*shape, 3)) if vector is None else mx.array(vector), **options,
    ))
