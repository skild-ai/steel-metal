# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy sharing with numpy and MLX: same memory, observed from both sides."""

import gc
import weakref

import numpy as np
import pytest

import steel_metal as sm
from steel_metal import _dlpack

from conftest import LINKS, WORLDS

mx = pytest.importorskip("mlx.core")


def test_numpy_views_alias_sim_memory(sim):
    view = sim.joint_q.numpy()
    assert view.ctypes.data == sim.joint_q.address
    assert sim.joint_q.numpy() is view  # one persistent view
    assert not view.flags.writeable and sim.joint_torque.numpy().flags.writeable
    sim.step()
    assert np.abs(view).max() > 0  # updated in place, no refetch
    assert np.asarray(sim.joint_q).ctypes.data == sim.joint_q.address


def test_numpy_view_keeps_memory_alive():
    s = sm.Sim(sm.pendulum_chain(1), worlds=2)
    s.step()
    view = s.joint_q.numpy()
    expected = view.copy()
    del s
    gc.collect()
    np.testing.assert_array_equal(view, expected)


def _refs(sim):
    return weakref.ref(sim), weakref.ref(sim._native)


def test_cached_mlx_view_does_not_keep_a_dropped_sim():
    exports = _dlpack.live_exports()
    sim = sm.Sim(sm.pendulum_chain(2), worlds=1)
    sim.joint_q.mlx()  # cached on the Buffer, not held here
    sim_ref, owner_ref = _refs(sim)
    del sim
    gc.collect()
    assert sim_ref() is None and owner_ref() is None
    assert _dlpack.live_exports() == exports

    sim = sm.Sim(sm.pendulum_chain(2), worlds=1)
    sim.step(4)
    expected = sim.joint_q.numpy().copy()
    q = sim.joint_q.mlx()  # held by the caller: keeps the memory, not the Sim
    sim_ref, owner_ref = _refs(sim)
    del sim
    gc.collect()
    assert sim_ref() is None and owner_ref() is not None
    np.testing.assert_array_equal(np.array(q), expected)
    del q
    gc.collect()
    assert owner_ref() is None and _dlpack.live_exports() == exports


@pytest.mark.parametrize("held", [False, True])
def test_queued_mlx_input_does_not_keep_a_dropped_sim(held):
    exports = _dlpack.live_exports()
    sim = sm.Sim(sm.pendulum_chain(2), worlds=1)
    tau = mx.from_dlpack(sim.joint_q, copy=False)  # imported from the Buffer itself
    sim.step(wait=False, joint_torque=tau)
    sim_ref, owner_ref = _refs(sim)
    if not held:
        del tau
    del sim
    gc.collect()
    assert sim_ref() is None  # dropping it waited for the queued step and released its input
    if held:
        assert owner_ref() is not None  # the caller's array still views the simulator's memory
        mx.eval(tau * 2)
        del tau
        mx.synchronize()  # MLX releases an operation's inputs when its command buffer completes
        gc.collect()
    assert owner_ref() is None and _dlpack.live_exports() == exports


def test_queued_mlx_inputs_retire_with_their_steps(sim):
    refs = []
    try:
        for i in range(16):
            tau = mx.full((WORLDS, LINKS), i * 0.01, dtype=mx.float32)
            refs.append(weakref.ref(tau))
            sim.step(wait=False, joint_torque=tau)
            del tau
        gc.collect()
        assert all(ref() is None for ref in refs[:-2])
        assert all(ref() is not None for ref in refs[-2:])

        # Even a step with no new inputs retires the oldest queued step.
        sim.step(wait=False)
        assert refs[-2]() is None and refs[-1]() is not None
    finally:
        sim.synchronize()
    assert refs[-1]() is None


def test_mlx_import_is_zero_copy(sim):
    q = mx.from_dlpack(sim.joint_q, copy=False)  # raises if a copy were needed
    mtl, offset, shape, _ = _dlpack.metal_span(q)
    assert (mtl, offset, shape) == (sim.joint_q.mtl_buffer, 0, (WORLDS, LINKS))
    assert sim.joint_q.mlx() is sim.joint_q.mlx()


def test_mlx_sees_simulator_writes(sim):
    q = sim.joint_q.mlx()
    assert float(mx.abs(q).max()) == 0.0
    sim.step()  # the GPU writes the buffer; MLX reads the same memory
    np.testing.assert_array_equal(np.array(q), sim.joint_q.numpy())
    assert float(mx.abs(q).max()) > 0


def test_numpy_write_is_visible_to_mlx_and_back(sim):
    tau_mx = sim.joint_torque.mlx()
    sim.joint_torque.numpy()[2, 1] = 7.5
    assert float(tau_mx[2, 1]) == 7.5
    # And DLPack with dl_device=CPU gives numpy the same bytes.
    tau_np = np.from_dlpack(sim.joint_torque, device="cpu")
    assert tau_np.ctypes.data == sim.joint_torque.address and tau_np[2, 1] == 7.5


def test_mlx_actions_bind_without_host_copy(sim):
    torque = mx.arange(WORLDS * LINKS, dtype=mx.float32).reshape(WORLDS, LINKS) / 10.0
    mx.eval(torque)
    sim.joint_torque.numpy()[:] = 123.0
    keep = sim.set_inputs(joint_torque=torque)  # bind only: no host write
    assert np.all(sim.joint_torque.numpy() == 123.0)
    mtl, _, _, _ = _dlpack.metal_span(torque)
    assert mtl != sim.joint_torque.mtl_buffer  # MLX's own MTLBuffer is the source
    sim.step()  # copied on the GPU inside the step's command buffer
    np.testing.assert_array_equal(sim.joint_torque.numpy(), np.array(torque))
    del keep


def test_mlx_body_wrench_copies_all_worlds_and_axes(sim):
    source = mx.arange(WORLDS * LINKS * 6, dtype=mx.float32).reshape(WORLDS, 6, LINKS)
    wrenches = mx.transpose(source, (0, 2, 1)) * .001
    sim.step(body_wrench=wrenches)
    np.testing.assert_array_equal(sim.body_wrench.numpy(), np.array(wrenches))


def test_mlx_and_numpy_actions_give_identical_trajectories(sim):
    torque = np.sin(np.arange(WORLDS * LINKS, dtype=np.float32)).reshape(WORLDS, LINKS)
    for _ in range(5):
        sim.step(joint_torque=torque)
    with_numpy = sim.joint_q.numpy().copy()
    sim.set_state(np.zeros((WORLDS, LINKS), np.float32))
    torque_mx = mx.array(torque)
    for _ in range(5):
        sim.step(joint_torque=torque_mx)
    np.testing.assert_array_equal(sim.joint_q.numpy(), with_numpy)


def test_mlx_policy_round_trip(sim):
    q, qd = sim.joint_q.mlx(), sim.joint_qd.mlx()
    for _ in range(5):
        action = -2.0 * q - 0.5 * qd  # reads simulator memory directly
        sim.step(joint_torque=action)  # writes it back without a host copy
    assert np.all(np.isfinite(sim.joint_q.numpy()))
    np.testing.assert_array_equal(np.array(q), sim.joint_q.numpy())


def test_mlx_does_not_donate_or_write_simulator_memory(sim):
    sim.joint_torque.numpy()[:] = 1.0
    for op in (lambda x: x * 3.0, mx.exp, lambda x: -x):
        y = op(mx.from_dlpack(sim.joint_torque, copy=False))  # temporary is the sole reference
        mx.eval(y)
        assert _dlpack.metal_span(y)[0] != sim.joint_torque.mtl_buffer
    x = sim.joint_torque.mlx()
    x2 = mx.array(x)
    x2[:] = 5.0  # MLX "in-place" ops produce new buffers
    mx.eval(x2)
    assert np.all(sim.joint_torque.numpy() == 1.0)


def test_mlx_views_alias_and_copies_snapshot(sim):
    q = sim.joint_q.mlx()
    view, snapshot = q[:, 0], mx.array(q)
    mx.eval(view, snapshot)
    sim.step()
    assert float(mx.abs(view).max()) > 0  # a view follows the simulator
    assert float(mx.abs(snapshot).max()) == 0  # mx.array(...) copied


def test_dlpack_exports_are_released(sim):
    gc.collect()
    base = _dlpack.live_exports()
    a = mx.from_dlpack(sim.joint_qd, copy=False)
    capsule = sim.joint_qd.__dlpack__()
    assert _dlpack.live_exports() == base + 2
    del a, capsule
    gc.collect()
    assert _dlpack.live_exports() == base


def test_bound_input_validation(sim):
    with pytest.raises(sm.InvalidArgumentError):
        sim.step(joint_torque=mx.zeros((WORLDS, LINKS + 1)))
    with pytest.raises(sm.InvalidArgumentError):
        sim.step(joint_torque=mx.zeros((WORLDS, LINKS), dtype=mx.float16))
    noncontiguous = mx.ones((LINKS, WORLDS)).T
    sim.step(joint_torque=noncontiguous)
    assert np.all(sim.joint_torque.numpy() == 1.0)


def test_reset_accepts_mlx_mask(sim):
    sim.step()
    mask = mx.arange(WORLDS) % 2 == 0
    sim.reset(mask)
    q = sim.joint_q.numpy()
    assert np.all(q[0::2] == 0) and np.abs(q[1::2]).max() > 0


def test_host_write_replaces_pending_mlx_binding(sim):
    sim.set_inputs(joint_torque=mx.full((WORLDS, LINKS), 4.0))
    sim.set_inputs(joint_torque=np.full((WORLDS, LINKS), 2.0, np.float32))
    sim.step()
    assert np.all(sim.joint_torque.numpy() == 2.0)
