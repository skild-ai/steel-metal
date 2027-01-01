# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for selectable backends ('metal', 'cpu', 'auto') and one-call kernel auto-compilation."""

import numpy as np
import pytest

import steel_metal as sm


def _contact_free_pendulum(links: int = 3) -> sm.Model:
    return sm.pendulum_chain(links, length=0.5, mass=1.0, stiffness=15.0, damping=1.5)


def _ground_contact_pendulum() -> sm.Model:
    half = 0.25
    mass = 1.0
    rod = mass * (2 * half) ** 2 / 12.0
    inertia = (1e-3, rod, rod)
    links = [
        sm.Link(
            joint="revolute",
            parent=-1,
            parent_anchor=sm.Pose((0.0, 0.0, 0.35)),
            child_anchor=sm.Pose((-half, 0.0, 0.0)),
            axis=(0.0, 1.0, 0.0),
            mass=mass,
            inertia=inertia,
            stiffness=10.0,
            damping=1.0,
        ),
        sm.Link(
            joint="revolute",
            parent=0,
            parent_anchor=sm.Pose((half, 0.0, 0.0)),
            child_anchor=sm.Pose((-half, 0.0, 0.0)),
            axis=(0.0, 1.0, 0.0),
            mass=mass,
            inertia=inertia,
            stiffness=10.0,
            damping=1.0,
            shape=sm.Sphere(0.12),
            friction=0.8,
        ),
    ]
    return sm.Model(ground=sm.Ground(friction=0.8)).add_articulation(links)


def _assert_quat_allclose(a: np.ndarray, b: np.ndarray, *, atol: float = 2e-3) -> None:
    dots = np.sum(a * b, axis=-1, keepdims=True)
    aligned = np.where(dots < 0.0, -b, b)
    np.testing.assert_allclose(a, aligned, rtol=0.0, atol=atol)


def test_metal_compile_full_step_parity_vs_metal_and_cpu():
    model = _contact_free_pendulum(3)
    worlds = 32
    torques = np.linspace(-0.6, 0.6, worlds * 3, dtype=np.float32).reshape(worlds, 3)

    with (
        sm.Sim(model, worlds=worlds, dt=1.0 / 240.0, substeps=2, backend="metal", compile=True) as compiled,
        sm.Sim(model, worlds=worlds, dt=1.0 / 240.0, substeps=2, backend="metal", compile=False) as metal_ref,
        sm.Sim(model, worlds=worlds, dt=1.0 / 240.0, substeps=2, backend="cpu", compile=False) as cpu_ref,
    ):
        assert compiled.backend == "metal"
        assert metal_ref.backend == "metal"
        assert cpu_ref.backend == "cpu"

        report = compiled.compile_report
        assert isinstance(report, sm.CompileReport)
        assert report.strategy == "full_step"
        assert report.backend == "metal"
        assert report.injected is True
        assert report.verification_passed is True
        assert report.dofs_per_world == 3
        assert report.world_count == worlds
        assert report.compile_ms >= 0.0

        for _ in range(15):
            compiled.step(joint_torque=torques)
            metal_ref.step(joint_torque=torques)
            cpu_ref.step(joint_torque=torques)

        assert compiled.last_step_used_compiled is True
        assert metal_ref.last_step_used_compiled is False
        assert cpu_ref.last_step_used_compiled is False

        for ref in (metal_ref, cpu_ref):
            np.testing.assert_allclose(compiled.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=2e-3)
            np.testing.assert_allclose(compiled.joint_qd.numpy(), ref.joint_qd.numpy(), rtol=0.0, atol=5e-3)
            np.testing.assert_allclose(
                compiled.body_position.numpy(), ref.body_position.numpy(), rtol=0.0, atol=2e-3
            )
            _assert_quat_allclose(compiled.body_rotation.numpy(), ref.body_rotation.numpy(), atol=2e-3)


@pytest.mark.parametrize("contacts", ["built-in", "pipeline"])
def test_metal_compile_dynamics_with_ground_contact(contacts):
    model = _ground_contact_pendulum()
    worlds = 16

    with (
        sm.Sim(model, worlds=worlds, dt=1.0 / 240.0, iterations=10, contacts=contacts, backend="metal", compile=True) as compiled,
        sm.Sim(model, worlds=worlds, dt=1.0 / 240.0, iterations=10, contacts=contacts, backend="metal", compile=False) as metal_ref,
    ):
        report = compiled.compile_report
        assert isinstance(report, sm.CompileReport)
        assert report.strategy == "dynamics"
        assert report.backend == "metal"
        assert report.injected is True
        assert report.verification_passed is True

        for _ in range(30):
            compiled.step(1)
            metal_ref.step(1)

        assert compiled.last_step_used_compiled is True
        assert metal_ref.last_step_used_compiled is False
        np.testing.assert_allclose(compiled.joint_q.numpy(), metal_ref.joint_q.numpy(), rtol=0.0, atol=2e-3)
        np.testing.assert_allclose(compiled.joint_qd.numpy(), metal_ref.joint_qd.numpy(), rtol=0.0, atol=5e-3)
        np.testing.assert_allclose(
            compiled.body_position.numpy(), metal_ref.body_position.numpy(), rtol=0.0, atol=2e-3
        )
        _assert_quat_allclose(compiled.body_rotation.numpy(), metal_ref.body_rotation.numpy(), atol=2e-3)


def test_metal_compile_persistent_cache_hit(tmp_path):
    model = _contact_free_pendulum(3)
    cache_dir = tmp_path / "steel-kernel-cache"

    with sm.Sim(
        model, worlds=16, dt=1.0 / 240.0, backend="metal", compile=True, compile_cache_dir=cache_dir
    ) as sim1:
        r1 = sim1.compile_report
        assert r1 is not None and r1.injected is True
        assert r1.cache_tier in ("cold", "archive", "memory")

    with sm.Sim(
        model, worlds=16, dt=1.0 / 240.0, backend="metal", compile=True, compile_cache_dir=cache_dir
    ) as sim2:
        r2 = sim2.compile_report
        assert r2 is not None and r2.injected is True
        assert r2.cache_tier in ("memory", "archive")


def test_live_invalidation_and_recompile():
    model = _contact_free_pendulum(3)
    worlds = 16

    with (
        sm.Sim(model, worlds=worlds, dt=1.0 / 240.0, iterations=10, backend="metal", compile=True) as compiled,
        sm.Sim(model, worlds=worlds, dt=1.0 / 240.0, iterations=10, backend="metal", compile=False) as ref,
    ):
        compiled.step(4)
        ref.step(4)
        assert compiled.last_step_used_compiled is True
        np.testing.assert_allclose(compiled.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=1e-3)

        # Live mass property edit invalidates compiled kernels and falls back with exact parity.
        compiled.set_body_mass_properties(1, mass=2.5)
        ref.set_body_mass_properties(1, mass=2.5)
        compiled.step(4)
        ref.step(4)
        assert compiled.last_step_used_compiled is False
        np.testing.assert_allclose(compiled.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=1e-3)

        # Recompiling re-specializes cleanly for the updated mass.
        re_report = compiled.compile()
        assert re_report.injected is True
        compiled.step(4)
        ref.step(4)
        assert compiled.last_step_used_compiled is True
        np.testing.assert_allclose(compiled.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=1e-3)

        # Live iteration count change invalidates compiled kernels too.
        compiled.set_iterations(6)
        ref.set_iterations(6)
        compiled.step(4)
        ref.step(4)
        assert compiled.last_step_used_compiled is False
        np.testing.assert_allclose(compiled.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=1e-3)

        re_report_2 = compiled.compile()
        assert re_report_2.injected is True
        compiled.step(4)
        ref.step(4)
        assert compiled.last_step_used_compiled is True
        np.testing.assert_allclose(compiled.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=1e-3)


def test_clear_compiled_reverts_cleanly():
    model = _contact_free_pendulum(3)

    with (
        sm.Sim(model, worlds=16, dt=1.0 / 240.0, backend="metal", compile="full_step") as sim,
        sm.Sim(model, worlds=16, dt=1.0 / 240.0, backend="metal", compile="disabled") as ref,
    ):
        assert ref.compile_report is None
        sim.step(2)
        ref.step(2)
        assert sim.last_step_used_compiled is True
        assert ref.last_step_used_compiled is False

        sim.clear_compiled()
        assert sim.compile_report is None
        sim.step(2)
        ref.step(2)
        assert sim.last_step_used_compiled is False
        np.testing.assert_allclose(sim.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=1e-3)

        disabled_report = sim.compile(mode="disabled")
        assert disabled_report.strategy == "fallback"
        assert disabled_report.injected is False


def test_cpu_backend_parity_views_operations_and_compile():
    # 1) Ground-contact parity vs Metal + views, reset, gravity, mass edits, snapshot/restore.
    contact_model = _ground_contact_pendulum()
    worlds = 8

    with (
        sm.Sim(contact_model, worlds=worlds, dt=1.0 / 240.0, iterations=10, backend="cpu") as cpu_sim,
        sm.Sim(contact_model, worlds=worlds, dt=1.0 / 240.0, iterations=10, backend="metal") as metal_sim,
    ):
        assert cpu_sim.backend == "cpu"
        assert metal_sim.backend == "metal"

        for _ in range(25):
            cpu_sim.step(1)
            metal_sim.step(1)

        np.testing.assert_allclose(cpu_sim.joint_q.numpy(), metal_sim.joint_q.numpy(), rtol=0.0, atol=2e-3)
        np.testing.assert_allclose(cpu_sim.joint_qd.numpy(), metal_sim.joint_qd.numpy(), rtol=0.0, atol=5e-3)
        np.testing.assert_allclose(
            cpu_sim.body_position.numpy(), metal_sim.body_position.numpy(), rtol=0.0, atol=2e-3
        )
        _assert_quat_allclose(cpu_sim.body_rotation.numpy(), metal_sim.body_rotation.numpy(), atol=2e-3)

        # Optional zero-copy MLX view verification when mlx is installed.
        try:
            import mlx.core as mx
        except ImportError:
            mx = None
        if mx is not None and hasattr(mx, "from_dlpack"):
            q_mlx = cpu_sim.joint_q.mlx()
            np.testing.assert_array_equal(np.asarray(q_mlx), cpu_sim.joint_q.numpy())

        # Snapshot / restore replay.
        snap = cpu_sim.snapshot()
        q_at_snap = cpu_sim.joint_q.numpy().copy()
        cpu_sim.step(5)
        q_after = cpu_sim.joint_q.numpy().copy()
        assert np.abs(q_after - q_at_snap).max() > 1e-4
        cpu_sim.restore(snap)
        np.testing.assert_array_equal(cpu_sim.joint_q.numpy(), q_at_snap)
        cpu_sim.step(5)
        np.testing.assert_allclose(cpu_sim.joint_q.numpy(), q_after, rtol=0.0, atol=1e-6)

        # Masked reset restores only selected worlds.
        mask = np.zeros(worlds, dtype=bool)
        mask[[1, 4]] = True
        before_q = cpu_sim.joint_q.numpy().copy()
        cpu_sim.reset(mask)
        np.testing.assert_array_equal(cpu_sim.joint_q.numpy()[mask], 0.0)
        np.testing.assert_array_equal(cpu_sim.joint_q.numpy()[~mask], before_q[~mask])

        # Per-world gravity override and mass property live edit.
        cpu_sim.set_gravity((0.0, 0.0, 0.0), world=0)
        metal_sim.reset()
        cpu_sim.reset()
        cpu_sim.set_gravity((0.0, 0.0, -3.5))
        metal_sim.set_gravity((0.0, 0.0, -3.5))
        cpu_sim.set_body_mass_properties(1, mass=2.0)
        metal_sim.set_body_mass_properties(1, mass=2.0)
        cpu_sim.step(10)
        metal_sim.step(10)
        np.testing.assert_allclose(cpu_sim.joint_q.numpy(), metal_sim.joint_q.numpy(), rtol=0.0, atol=2e-3)

    # 2) CPU baked compilation (`compile=True` on `backend="cpu"`).
    pendulum = _contact_free_pendulum(3)
    with (
        sm.Sim(pendulum, worlds=8, dt=1.0 / 240.0, substeps=2, backend="cpu", compile=True) as cpu_compiled,
        sm.Sim(pendulum, worlds=8, dt=1.0 / 240.0, substeps=2, backend="cpu", compile=False) as cpu_uncompiled,
    ):
        report = cpu_compiled.compile_report
        assert isinstance(report, sm.CompileReport)
        assert report.backend == "cpu"
        assert report.strategy == "cpu_baked"
        assert report.cache_tier == "none"
        assert report.injected is True
        assert report.verification_passed is True

        torques = np.linspace(-0.4, 0.4, 8 * 3, dtype=np.float32).reshape(8, 3)
        for _ in range(15):
            cpu_compiled.step(joint_torque=torques)
            cpu_uncompiled.step(joint_torque=torques)

        assert cpu_compiled.last_step_used_compiled is True
        assert cpu_uncompiled.last_step_used_compiled is False
        np.testing.assert_allclose(cpu_compiled.joint_q.numpy(), cpu_uncompiled.joint_q.numpy(), rtol=0.0, atol=1e-3)
        np.testing.assert_allclose(cpu_compiled.joint_qd.numpy(), cpu_uncompiled.joint_qd.numpy(), rtol=0.0, atol=5e-3)

        cpu_compiled.clear_compiled()
        assert cpu_compiled.compile_report is None
        cpu_compiled.step(joint_torque=torques)
        assert cpu_compiled.last_step_used_compiled is False

    # 3) backend="auto" resolves cleanly to a concrete backend.
    with sm.Sim(pendulum, worlds=4, backend="auto") as auto_sim:
        assert auto_sim.backend in ("metal", "cpu")
        auto_sim.step(2)
        assert np.all(np.isfinite(auto_sim.joint_q.numpy()))


def test_invalid_backend_and_compile_mode():
    model = _contact_free_pendulum(2)

    for bad_backend in ("cuda", "vulkan", "", 123):
        with pytest.raises(sm.InvalidArgumentError, match="backend"):
            sm.Sim(model, worlds=1, backend=bad_backend)

    for bad_compile in ("bogus", "jit", 123):
        with pytest.raises(sm.InvalidArgumentError, match="compile"):
            sm.Sim(model, worlds=1, compile=bad_compile)

    with pytest.raises(sm.UnsupportedModelError):
        sm.Sim(model, worlds=1, backend="cpu", solve_mode="colored")

    with sm.Sim(model, worlds=2, backend="metal") as sim:
        with pytest.raises(sm.InvalidArgumentError, match="mode"):
            sim.compile(mode="bogus")
        with pytest.raises(sm.InvalidArgumentError, match="verify_tolerance"):
            sim.compile(verify_tolerance=-1.0)
        with pytest.raises(sm.InvalidArgumentError, match="verify_steps"):
            sim.compile(verify=True, verify_steps=0)
        with pytest.raises(sm.InvalidArgumentError, match="verify_steps"):
            sim.compile(verify=True, verify_steps=1 << 32)


def test_7dof_constrained_arm_auto_selects_full_step():
    m = sm.Model()
    links = []
    for i in range(7):
        axis = (0, 0, 1) if i % 2 == 0 else (0, 1, 0)
        links.append(sm.Link(
            joint="revolute",
            parent=i - 1,
            axis=axis,
            parent_anchor=sm.Pose((0.0, 0.0, 0.25 if i > 0 else 0.0)),
            child_anchor=sm.Pose((0.0, 0.0, -0.12)),
            mass=1.5 - 0.1 * i,
            inertia=(0.015, 0.015, 0.008),
            limits=(-2.2, 2.2),
            stiffness=80.0,
            damping=8.0,
            effort_limit=40.0,
            velocity_limit=4.0,
        ))
    m.add_articulation(links)

    with (
        sm.Sim(m, worlds=16, dt=1.0 / 240.0, substeps=4, iterations=12, backend="metal", compile=True) as comp,
        sm.Sim(m, worlds=16, dt=1.0 / 240.0, substeps=4, iterations=12, backend="metal", compile=False) as base,
    ):
        rep = comp.compile_report
        assert rep is not None
        assert rep.strategy == "full_step"
        assert rep.injected is True
        assert rep.rolled_pgs is True
        assert rep.verification_passed is True

        for _ in range(10):
            comp.step()
            base.step()

        assert comp.last_step_used_compiled is True
        np.testing.assert_allclose(comp.joint_q.numpy(), base.joint_q.numpy(), rtol=0.0, atol=1e-3)
        np.testing.assert_allclose(comp.joint_qd.numpy(), base.joint_qd.numpy(), rtol=0.0, atol=5e-3)


def test_multi_articulation_world_auto_compiles_with_parity():
    m = sm.Model(ground=sm.Ground())
    for i in range(6):
        m.add_body(
            pose=sm.Pose((0.0, 0.0, 0.15 + i * 0.25)),
            mass=1.0,
            inertia=(0.02, 0.02, 0.02),
            shape=sm.Box((0.1, 0.1, 0.1)),
        )

    with (
        sm.Sim(m, worlds=32, dt=1.0 / 240.0, substeps=4, iterations=10, backend="metal", compile=True) as comp,
        sm.Sim(m, worlds=32, dt=1.0 / 240.0, substeps=4, iterations=10, backend="metal", compile=False) as base,
    ):
        rep = comp.compile_report
        assert rep is not None
        assert rep.strategy == "dynamics"
        assert rep.injected is True
        assert rep.verification_passed is True

        for _ in range(10):
            comp.step()
            base.step()

        assert comp.last_step_used_compiled is True
        np.testing.assert_allclose(comp.joint_q.numpy(), base.joint_q.numpy(), rtol=0.0, atol=2e-3)
        np.testing.assert_allclose(comp.joint_qd.numpy(), base.joint_qd.numpy(), rtol=0.0, atol=5e-3)


def test_cpu_off_diagonal_inertia_matches_metal(tmp_path):
    tilted = np.array(
        [[0.5, 0.0625, -0.03125], [0.0625, 0.375, 0.015625], [-0.03125, 0.015625, 0.25]],
        dtype=np.float32,
    )
    skewed = np.array(
        [[0.25, -0.125, 0.0625], [-0.125, 0.5, 0.03125], [0.0625, 0.03125, 0.375]],
        dtype=np.float32,
    )
    q0 = np.tile(np.array([0, 0, 1, 0, 0, 0, 1], np.float32), (2, 1))
    qd0 = np.tile(np.array([0.5, -0.25, 0.125, 1.5, -2.0, 3.0], np.float32), (2, 1))

    # 1) Programmatic free sphere edited to off-diagonal inertia tensor.
    model = sm.Model(gravity=(0.0, 0.0, 0.0)).add_articulation(
        [
            sm.Link(
                joint="free",
                parent_anchor=sm.Pose((0.0, 0.0, 1.0)),
                mass=1.0,
                inertia=(0.25, 0.25, 0.5),
                angular_damping=0.0,
                shape=sm.Sphere(0.1),
            )
        ]
    )
    with (
        sm.Sim(model, worlds=2, dt=0.005, backend="cpu") as cpu_sim,
        sm.Sim(model, worlds=2, dt=0.005, backend="metal") as metal_sim,
    ):
        for s in (cpu_sim, metal_sim):
            s.set_state(q0, qd0)
            s.set_body_mass_properties(0, mass=2.0, com=(0.125, -0.25, 0.0625), inertia=tilted)
        for _ in range(40):
            cpu_sim.step(1)
            metal_sim.step(1)
        np.testing.assert_allclose(cpu_sim.joint_q.numpy(), metal_sim.joint_q.numpy(), rtol=0.0, atol=1e-3)
        np.testing.assert_allclose(cpu_sim.joint_qd.numpy(), metal_sim.joint_qd.numpy(), rtol=0.0, atol=2e-3)
        np.testing.assert_allclose(
            cpu_sim.body_position.numpy(), metal_sim.body_position.numpy(), rtol=0.0, atol=1e-3
        )
        _assert_quat_allclose(cpu_sim.body_rotation.numpy(), metal_sim.body_rotation.numpy(), atol=1e-3)

    # 2) Imported MJCF with initial non-diagonal fullinertia, then edited to another non-diagonal tensor.
    mjcf = tmp_path / "skewed_free.xml"
    mjcf.write_text(
        '<mujoco><option gravity="0 0 0"/><worldbody>'
        '<body name="body" pos="0 0 1"><freejoint/>'
        '<inertial pos="-0.0625 0.125 0.25" mass="1.5" '
        'fullinertia="0.25 0.5 0.375 -0.125 0.0625 0.03125"/>'
        "</body></worldbody></mujoco>"
    )
    imported = sm.load(mjcf)
    with (
        sm.Sim(imported, worlds=2, dt=0.005, backend="cpu") as cpu_sim,
        sm.Sim(imported, worlds=2, dt=0.005, backend="metal") as metal_sim,
    ):
        for s in (cpu_sim, metal_sim):
            s.set_state(q0, qd0)
        _assert_quat_allclose(cpu_sim.body_rotation.numpy(), metal_sim.body_rotation.numpy(), atol=1e-5)
        for s in (cpu_sim, metal_sim):
            s.set_body_mass_properties(0, mass=2.0, com=(0.125, -0.25, 0.0625), inertia=tilted)
            s.set_body_mass_properties(0, mass=1.5, com=(-0.0625, 0.125, 0.25), inertia=skewed)
        for _ in range(30):
            cpu_sim.step(1)
            metal_sim.step(1)
        np.testing.assert_allclose(cpu_sim.joint_q.numpy(), metal_sim.joint_q.numpy(), rtol=0.0, atol=1e-3)
        _assert_quat_allclose(cpu_sim.body_rotation.numpy(), metal_sim.body_rotation.numpy(), atol=1e-3)


@pytest.mark.parametrize("policy", ["isolate", "reset"])
def test_cpu_failure_policy_survives_nan_and_row_overflow(policy):
    model = sm.free_box(half_extents=(0.1, 0.1, 0.05), height=0.05)
    with (
        sm.Sim(model, worlds=4, substeps=2, on_failure=policy, backend="cpu") as sim,
        sm.Sim(model, worlds=4, substeps=2, backend="cpu") as reference,
    ):
        torque = np.zeros(sim.joint_torque.shape, np.float32)
        torque[2, 2] = np.nan
        sim.step(joint_torque=torque)
        reference.step()
        assert sim.last_step_failures.tolist() == [False, False, True, False]
        keep = [0, 1, 3]
        np.testing.assert_array_equal(sim.joint_q.numpy()[keep], reference.joint_q.numpy()[keep])
        if policy == "isolate":
            assert sim.failed.tolist() == [False, False, True, False]
            assert np.isnan(sim.joint_q.numpy()[2]).any()
            sim.step(joint_torque=0.0)
            reference.step()
            np.testing.assert_array_equal(sim.joint_q.numpy()[keep], reference.joint_q.numpy()[keep])
            sim.reset(sim.failed)
        else:
            assert not sim.failed.any()
            np.testing.assert_array_equal(sim.joint_q.numpy()[2], np.float32([0, 0, 0.05, 0, 0, 0, 1]))
        assert not sim.failed.any()
        assert np.isfinite(sim.joint_q.numpy()).all()

    # Row-capacity overflow in world 1 must not freeze healthy world 0.
    sphere = sm.Model(ground=sm.Ground()).add_articulation(
        [sm.Link(joint="free", parent_anchor=sm.Pose((0.0, 0.0, 0.05)), mass=1.0, inertia=(0.01,) * 3, shape=sm.Sphere(0.1))]
    )
    with sm.Sim(sphere, worlds=2, dt=1.0 / 240.0, max_rows_per_world=1, on_failure=policy, backend="cpu") as ov:
        q = np.array([[0, 0, 5.0, 0, 0, 0, 1], [0, 0, 0.05, 0, 0, 0, 1]], np.float32)
        ov.set_state(q)
        ov.step(10)
        assert not ov.failed[0]
        assert ov.joint_q.numpy()[0, 2] < 4.995
        if policy == "isolate":
            assert ov.failed[1]
            z_mid = float(ov.joint_q.numpy()[0, 2])
            ov.step(10)
            assert ov.joint_q.numpy()[0, 2] < z_mid - 0.01


def test_cpu_overlapping_self_mlx_input():
    try:
        import mlx.core as mx
    except ImportError:
        pytest.skip("mlx not installed")
    if not hasattr(mx, "from_dlpack"):
        pytest.skip("mlx.from_dlpack unavailable")

    model = _contact_free_pendulum(3)
    torques = np.linspace(-0.5, 0.5, 4 * 3, dtype=np.float32).reshape(4, 3)
    with (
        sm.Sim(model, worlds=4, dt=1.0 / 240.0, backend="cpu") as sim_alias,
        sm.Sim(model, worlds=4, dt=1.0 / 240.0, backend="cpu") as sim_ref,
    ):
        sim_alias.joint_torque.numpy()[...] = torques
        # Passing the buffer's own MLX view binds the exact same backing MTLBuffer memory.
        sim_alias.step(4, joint_torque=sim_alias.joint_torque.mlx())
        sim_ref.step(4, joint_torque=torques)
        np.testing.assert_allclose(sim_alias.joint_q.numpy(), sim_ref.joint_q.numpy(), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(sim_alias.joint_qd.numpy(), sim_ref.joint_qd.numpy(), rtol=0.0, atol=1e-6)


def test_headless_cpu_dlpack_export():
    from steel_metal import _dlpack
    from steel_metal.sim import _Export

    class _DummyOwner:
        def check_open(self) -> None:
            pass

    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    export = _Export(_DummyOwner(), arr.ctypes.data, 0, 0, arr.shape, writable=True)
    assert export.__dlpack_device__() == (_dlpack.KDL_CPU, 0)

    imported = np.from_dlpack(export)
    np.testing.assert_array_equal(imported, arr)
    assert imported.ctypes.data == arr.ctypes.data

    with pytest.raises(BufferError, match="Metal"):
        export.__dlpack__(dl_device=(_dlpack.KDL_METAL, 0))


def test_full_step_keeps_drive_history_between_dispatches():
    links = [
        sm.Link(
            joint="revolute",
            parent=i - 1,
            axis=(0, 0, 1) if i % 2 == 0 else (0, 1, 0),
            parent_anchor=sm.Pose((0, 0, 0.25 if i else 0)),
            child_anchor=sm.Pose((0, 0, -0.12)),
            mass=1.5 - 0.1 * i,
            inertia=(0.015, 0.015, 0.008),
            limits=(-0.25, 0.25),
            stiffness=80.0,
            damping=8.0,
            effort_limit=40.0,
            velocity_limit=4.0,
        )
        for i in range(4)
    ]
    model = sm.Model().add_articulation(links)

    def velocity(compiled: bool, group: int) -> np.ndarray:
        with sm.Sim(model, worlds=8, backend="metal", iterations=12, dt=1 / 240, compile=compiled) as sim:
            sim.target_pos.numpy()[:] = 0.48
            for _ in range(20 // group):
                sim.step(group)
            return sim.joint_qd.numpy().copy()

    ref = velocity(False, 20)
    np.testing.assert_array_equal(velocity(False, 1), ref)
    np.testing.assert_allclose(velocity(True, 20), ref, rtol=0.0, atol=2e-3)
    np.testing.assert_allclose(velocity(True, 1), ref, rtol=0.0, atol=2e-3)


@pytest.mark.parametrize("policy", ["isolate", "reset"])
def test_cpu_overflow_only_affects_one_world_with_mimic(policy):
    model = sm.Model(ground=sm.Ground())
    model.add_articulation(
        [
            sm.Link(
                joint="free",
                parent_anchor=sm.Pose((0, 0, 0.05)),
                mass=1.0,
                inertia=(0.01,) * 3,
                shape=sm.Sphere(0.1),
            )
        ]
    )
    model.add_articulation(
        [
            sm.Link(joint="revolute", parent=i - 1, axis=(0, 1, 0), mass=1.0, inertia=(0.01,) * 3)
            for i in range(2)
        ]
    )
    model.add_constraint(sm.Mimic(follower=2, leader=1))
    with sm.Sim(model, worlds=2, backend="cpu", max_rows_per_world=2, on_failure=policy) as sim:
        q = sim.joint_q.numpy().copy()
        q[:, 2] = [5.0, 0.05]
        sim.set_state(q)
        sim.step(10)
        assert sim.last_step_failures.tolist() == [False, True]
        assert float(sim.joint_q.numpy()[0, 2]) == pytest.approx(4.9906325, abs=1e-5)


def test_auto_respects_strict_compilation():
    model = sm.pendulum_chain(3, length=0.5, mass=1.0, stiffness=15.0, damping=1.5)
    with sm.Sim(model, worlds=8, backend="metal", sleeping=True) as sim:
        with pytest.raises(sm.UnsupportedModelError):
            sim.compile(mode="auto", allow_fallback=False)


def test_async_cpu_rejects_asynchronous_step():
    with sm.Sim(sm.pendulum_chain(3), worlds=8, backend="cpu") as sim:
        sim.joint_torque.numpy()[2, 0] = np.nan
        with pytest.raises(sm.UnsupportedModelError):
            sim.step(wait=False)


def test_compilation_preserves_explicit_row_cap():
    links = [
        sm.Link(
            parent=i - 1,
            parent_anchor=sm.Pose((0.25, 0, 0)) if i else sm.Pose(),
            child_anchor=sm.Pose((-0.25, 0, 0)),
            axis=(0, 1, 0),
            inertia=(1e-4, 0.02, 0.02),
            limits=(-0.01, 0.01),
        )
        for i in range(4)
    ]
    model = sm.Model().add_articulation(links)
    for compiled in (False, True):
        with sm.Sim(model, worlds=8, max_rows_per_world=1, backend="metal", compile=compiled) as sim:
            with pytest.raises(sm.RowCapacityError):
                for _ in range(10):
                    sim.step(1)


def test_full_step_warm_start_matches_mid_sim_switch_and_zero_limit_gap():
    links = [
        sm.Link(
            joint="revolute",
            parent=i - 1,
            axis=(0, 0, 1) if i % 2 == 0 else (0, 1, 0),
            parent_anchor=sm.Pose((0, 0, 0.25 if i else 0)),
            child_anchor=sm.Pose((0, 0, -0.12)),
            mass=1.5 - 0.1 * i,
            inertia=(0.015, 0.015, 0.008),
            limits=(-0.25, 0.25),
            stiffness=80.0,
            damping=8.0,
            effort_limit=40.0,
            velocity_limit=4.0,
        )
        for i in range(4)
    ]
    model = sm.Model().add_articulation(links)

    # 1. Switching compiled <-> general mid-simulation preserves bPositionLambda row indexing.
    with (
        sm.Sim(model, worlds=8, backend="metal", iterations=12, dt=1 / 240, compile=False) as ref,
        sm.Sim(model, worlds=8, backend="metal", iterations=12, dt=1 / 240, compile=True) as switched,
    ):
        ref.target_pos.numpy()[:] = 0.48
        switched.target_pos.numpy()[:] = 0.48
        ref.step(8)
        switched.step(8)
        assert switched.last_step_used_compiled is True
        switched.clear_compiled()
        ref.step(6)
        switched.step(6)
        assert switched.last_step_used_compiled is False
        switched.compile()
        ref.step(6)
        switched.step(6)
        assert switched.last_step_used_compiled is True
        np.testing.assert_allclose(switched.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=2e-3)
        np.testing.assert_allclose(switched.joint_qd.numpy(), ref.joint_qd.numpy(), rtol=0.0, atol=5e-3)

    # 2. Finite joint_limit_activation_gap=0.0 with finite limits + drives must not diverge.
    with (
        sm.Sim(
            model, worlds=8, backend="metal", iterations=12, dt=1 / 240,
            joint_limit_activation_gap=0.0, compile=False,
        ) as ref0,
        sm.Sim(
            model, worlds=8, backend="metal", iterations=12, dt=1 / 240,
            joint_limit_activation_gap=0.0, compile=True,
        ) as comp0,
    ):
        assert comp0.compile_report is not None
        assert comp0.compile_report.strategy == "full_step"
        ref0.target_pos.numpy()[:] = 0.48
        comp0.target_pos.numpy()[:] = 0.48
        for _ in range(20):
            ref0.step(1)
            comp0.step(1)
        np.testing.assert_allclose(comp0.joint_q.numpy(), ref0.joint_q.numpy(), rtol=0.0, atol=2e-3)
        np.testing.assert_allclose(comp0.joint_qd.numpy(), ref0.joint_qd.numpy(), rtol=0.0, atol=5e-3)


def test_compilation_preserves_constraint_family_budgets():
    links = [
        sm.Link(
            joint="revolute",
            parent=i - 1,
            parent_anchor=sm.Pose((0.25, 0, 0)) if i else sm.Pose(),
            child_anchor=sm.Pose((-0.25, 0, 0)),
            axis=(0, 1, 0),
            mass=1.0,
            inertia=(0.01, 0.02, 0.02),
            stiffness=80.0,
            damping=8.0,
            effort_limit=40.0,
        )
        for i in range(2)
    ]
    model = sm.Model().add_articulation(links)
    with (
        sm.Sim(
            model, worlds=8, backend="metal", dt=1 / 240, iterations=12,
            articulation_constraint_max=1, compile=False,
        ) as ref,
        sm.Sim(
            model, worlds=8, backend="metal", dt=1 / 240, iterations=12,
            articulation_constraint_max=1, compile=True,
        ) as comp,
    ):
        ref.target_pos.numpy()[:] = 0.5
        comp.target_pos.numpy()[:] = 0.5
        ref.step(10)
        comp.step(10)
        assert comp.constraint_overflow.tolist() == ref.constraint_overflow.tolist()
        assert any(comp.constraint_overflow)
        np.testing.assert_allclose(comp.joint_q.numpy(), ref.joint_q.numpy(), rtol=0.0, atol=2e-3)
        np.testing.assert_allclose(comp.joint_qd.numpy(), ref.joint_qd.numpy(), rtol=0.0, atol=5e-3)


def test_rejected_async_cpu_step_does_not_mutate_controls():
    model = sm.pendulum_chain(3, length=0.5, mass=1.0)
    with (
        sm.Sim(model, worlds=4, backend="cpu", dt=1 / 240) as sim,
        sm.Sim(model, worlds=4, backend="cpu", dt=1 / 240) as ref,
    ):
        with pytest.raises(sm.UnsupportedModelError):
            sim.step(wait=False, joint_torque=np.full((4, 3), 25.0, dtype=np.float32))
        np.testing.assert_array_equal(sim.joint_torque.numpy(), 0.0)
        sim.step(4)
        ref.step(4)
        np.testing.assert_array_equal(sim.joint_q.numpy(), ref.joint_q.numpy())
        np.testing.assert_array_equal(sim.joint_qd.numpy(), ref.joint_qd.numpy())


def test_cpu_isolate_finite_failed_world_keeps_stepping_like_metal():
    model = sm.Model(ground=sm.Ground())
    model.add_articulation(
        [
            sm.Link(
                joint="free",
                parent_anchor=sm.Pose((0, 0, 0.05)),
                mass=1.0,
                inertia=(0.01,) * 3,
                shape=sm.Sphere(0.1),
            )
        ]
    )
    with (
        sm.Sim(model, worlds=2, backend="cpu", max_rows_per_world=1, on_failure="isolate", dt=1 / 240) as cpu,
        sm.Sim(model, worlds=2, backend="metal", max_rows_per_world=1, on_failure="isolate", dt=1 / 240) as gpu,
    ):
        q0 = np.array([[0, 0, 5.0, 0, 0, 0, 1], [0, 0, 0.05, 0, 0, 0, 1]], dtype=np.float32)
        cpu.set_state(q0)
        gpu.set_state(q0)
        cpu.step(5)
        gpu.step(5)
        assert cpu.failed.tolist() == [False, True]
        assert gpu.failed.tolist() == [False, True]
        z1_after_5 = float(cpu.joint_q.numpy()[1, 2])
        cpu.step(10)
        gpu.step(10)
        assert cpu.failed.tolist() == [False, True]
        # Finite failed world must keep advancing on its own (not freeze at its initial/pre-step pose).
        assert abs(float(cpu.joint_q.numpy()[1, 2]) - z1_after_5) > 1e-4
        np.testing.assert_allclose(cpu.joint_q.numpy(), gpu.joint_q.numpy(), rtol=0.0, atol=2e-3)
        np.testing.assert_allclose(cpu.joint_qd.numpy(), gpu.joint_qd.numpy(), rtol=0.0, atol=5e-3)


def _separated_free_boxes_model(count: int, *, reverse_x: bool = False) -> sm.Model:
    model = sm.Model(ground=sm.Ground())
    indices = range(count - 1, -1, -1) if reverse_x else range(count)
    for i in indices:
        model.add_articulation(
            [
                sm.Link(
                    joint="free",
                    parent_anchor=sm.Pose((float(i) * 0.5, 0.0, 0.095)),
                    mass=1.0,
                    inertia=(0.01, 0.01, 0.01),
                    shape=sm.Box((0.1, 0.1, 0.1)),
                )
            ]
        )
    return model


@pytest.mark.parametrize("policy", ["isolate", "reset"])
def test_cpu_contact_overflow_isolates_world_without_aborting_batch(policy):
    # 18 separated free boxes per world -> 72 contact candidates in world 1 (> initial 64-record buffer),
    # while world 0 is safely at z=5.0 m. With no aggregate budget, CPU must retry detection at the full
    # candidate size and isolate only world 1 just like Metal.
    n_boxes = 18
    model = _separated_free_boxes_model(n_boxes)
    kw = dict(
        worlds=2,
        dt=1.0 / 240.0,
        contacts="pipeline",
        max_contact_pairs_per_world=1,
        on_failure=policy,
    )
    with sm.Sim(model, backend="cpu", **kw) as cpu, sm.Sim(model, backend="metal", **kw) as gpu:
        q0 = cpu.joint_q.numpy().copy()
        q0[0, 2::7] = 5.0
        q0[1, 2::7] = 0.095
        cpu.set_state(q0)
        gpu.set_state(q0)

        cpu.step(1)
        gpu.step(1)

        assert cpu.last_step_contact_failures.tolist() == [False, True]
        assert gpu.last_step_contact_failures.tolist() == [False, True]
        if policy == "isolate":
            assert cpu.failed.tolist() == [False, True]
            assert gpu.failed.tolist() == [False, True]
        else:
            assert cpu.failed.tolist() == [False, False]
            assert gpu.failed.tolist() == [False, False]
        # Healthy world 0 advanced identically on CPU and Metal.
        assert np.all(cpu.joint_q.numpy()[0, 2::7] < 5.0)
        np.testing.assert_allclose(cpu.joint_q.numpy(), gpu.joint_q.numpy(), rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(cpu.joint_qd.numpy(), gpu.joint_qd.numpy(), rtol=0.0, atol=1e-3)

    # Strict mode with no aggregate budget must flag only world 1 and raise CapacityError.
    with sm.Sim(
        model,
        worlds=2,
        dt=1.0 / 240.0,
        contacts="pipeline",
        max_contact_pairs_per_world=1,
        on_failure="raise",
        backend="cpu",
    ) as strict_sim:
        q0 = strict_sim.joint_q.numpy().copy()
        q0[0, 2::7] = 5.0
        q0[1, 2::7] = 0.095
        strict_sim.set_state(q0)
        with pytest.raises(sm.CapacityError):
            strict_sim.step(1)
        assert strict_sim.failed.tolist() == [False, True]
        assert strict_sim.last_step_contact_failures.tolist() == [False, True]

    # Explicit aggregate collision_pair_budget exceeded raises CapacityError (never UnsupportedModelError).
    with sm.Sim(
        model,
        worlds=2,
        dt=1.0 / 240.0,
        contacts="pipeline",
        max_contact_pairs_per_world=1,
        collision_pair_budget=1,
        on_failure=policy,
        backend="cpu",
    ) as budgeted:
        q0 = budgeted.joint_q.numpy().copy()
        q0[0, 2::7] = 5.0
        q0[1, 2::7] = 0.095
        budgeted.set_state(q0)
        with pytest.raises(sm.CapacityError, match="collision producer capacity 1"):
            budgeted.step(1)


def test_cpu_contact_overflow_drops_all_runs_order_independently():
    # Two separated boxes touching the ground in world 1 with a one-pair limit must have ALL runs
    # dropped for world 1 (zero contact rows, free fall matching Metal, invariant to box order).
    model_fwd = _separated_free_boxes_model(2, reverse_x=False)
    model_rev = _separated_free_boxes_model(2, reverse_x=True)
    kw = dict(
        worlds=2,
        dt=1.0 / 240.0,
        contacts="pipeline",
        max_contact_pairs_per_world=1,
        on_failure="isolate",
        observables=("contact_f",),
    )
    with (
        sm.Sim(model_fwd, backend="cpu", **kw) as cpu_fwd,
        sm.Sim(model_rev, backend="cpu", **kw) as cpu_rev,
        sm.Sim(model_fwd, backend="metal", **kw) as gpu_fwd,
    ):
        for sim in (cpu_fwd, cpu_rev, gpu_fwd):
            q0 = sim.joint_q.numpy().copy()
            q0[0, 2::7] = 5.0
            q0[1, 2::7] = 0.095
            sim.set_state(q0)
            sim.step(1)

        assert cpu_fwd.failed.tolist() == [False, True]
        assert gpu_fwd.failed.tolist() == [False, True]
        assert cpu_fwd.last_step_contact_failures.tolist() == [False, True]
        # Zero contact forces reported for overflowed world 1 on CPU.
        cf = cpu_fwd.contact_forces
        assert int(np.sum(cf["world"] == 1)) == 0

        # Both world-1 boxes fall freely to ~0.09483 m, matching Metal.
        np.testing.assert_allclose(cpu_fwd.joint_q.numpy(), gpu_fwd.joint_q.numpy(), rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(cpu_fwd.joint_qd.numpy(), gpu_fwd.joint_qd.numpy(), rtol=0.0, atol=1e-3)
        assert np.all(cpu_fwd.joint_q.numpy()[1, 2::7] < 0.0949)

        # Reordering the two boxes gives bitwise-identical vertical trajectory for both boxes.
        z_fwd = np.sort(cpu_fwd.joint_q.numpy()[1, 2::7])
        z_rev = np.sort(cpu_rev.joint_q.numpy()[1, 2::7])
        vz_fwd = np.sort(cpu_fwd.joint_qd.numpy()[1, 2::6])
        vz_rev = np.sort(cpu_rev.joint_qd.numpy()[1, 2::6])
        np.testing.assert_array_equal(z_fwd, z_rev)
        np.testing.assert_array_equal(vz_fwd, vz_rev)


@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_restore_and_branch_replace_pending_mass_refresh(backend):
    model = sm.pendulum_chain(3)
    kw = dict(dt=1.0 / 60.0, update_mass_matrix_interval=8, backend=backend)

    # Sequence 1: step(5) -> reset world 1 -> branch(0, [1]) -> step(1) matches bitwise.
    with sm.Sim(model, worlds=2, **kw) as sim:
        sim.step(5)
        sim.reset(np.array([False, True]))
        sim.branch(0, [1])
        np.testing.assert_array_equal(sim.joint_q.numpy()[0], sim.joint_q.numpy()[1])
        np.testing.assert_array_equal(sim.joint_qd.numpy()[0], sim.joint_qd.numpy()[1])
        sim.step(1)
        np.testing.assert_array_equal(sim.joint_q.numpy()[0], sim.joint_q.numpy()[1])
        np.testing.assert_array_equal(sim.joint_qd.numpy()[0], sim.joint_qd.numpy()[1])

    # Sequence 2: step(5) -> full snapshot -> reset world 1 -> restore(snap) -> step(1) matches reference bitwise.
    with sm.Sim(model, worlds=2, **kw) as sim, sm.Sim(model, worlds=2, **kw) as ref:
        sim.step(5)
        ref.step(5)
        snap = sim.snapshot()
        sim.reset(np.array([False, True]))
        sim.restore(snap)
        sim.step(1)
        ref.step(1)
        np.testing.assert_array_equal(sim.joint_q.numpy(), ref.joint_q.numpy())
        np.testing.assert_array_equal(sim.joint_qd.numpy(), ref.joint_qd.numpy())

    # Sequence 3: partial branch preserves pending mass refresh on unrelated world 2.
    with sm.Sim(model, worlds=3, **kw) as sim, sm.Sim(model, worlds=2, **kw) as ref_reset:
        sim.step(5)
        ref_reset.step(5)
        sim.reset(np.array([False, True, True]))
        ref_reset.reset(np.array([False, True]))
        sim.branch(0, [1])
        sim.step(1)
        ref_reset.step(1)
        np.testing.assert_array_equal(sim.joint_q.numpy()[0], sim.joint_q.numpy()[1])
        np.testing.assert_array_equal(sim.joint_qd.numpy()[0], sim.joint_qd.numpy()[1])
        np.testing.assert_array_equal(sim.joint_q.numpy()[2], ref_reset.joint_q.numpy()[1])
        np.testing.assert_array_equal(sim.joint_qd.numpy()[2], ref_reset.joint_qd.numpy()[1])
        assert not np.array_equal(sim.joint_qd.numpy()[2], sim.joint_qd.numpy()[0])

    # A full reset invalidates every factor. Restoring one row must leave the other pending.
    with sm.Sim(model, worlds=2, **kw) as sim, sm.Sim(model, worlds=2, **kw) as ref:
        sim.step(5)
        ref.step(5)
        snap = sim.snapshot([0])
        sim.reset(np.array([True, True]))
        sim.restore(snap, [0])
        ref.reset(np.array([False, True]))
        sim.step(1)
        ref.step(1)
        np.testing.assert_array_equal(sim.joint_q.numpy(), ref.joint_q.numpy())
        np.testing.assert_array_equal(sim.joint_qd.numpy(), ref.joint_qd.numpy())
