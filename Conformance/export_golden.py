# SPDX-License-Identifier: Apache-2.0
"""Run the golden scenes through Newton's SolverSteel on CPU and write Conformance/golden/<scene>/.

    .venv/bin/python export_golden.py              # every scene
    .venv/bin/python export_golden.py box_drop ... # selected scenes
    .venv/bin/python export_golden.py --out DIR    # elsewhere (check_golden.py uses this)

Each folder holds scene.json + scene.bin (steel-webgpu scene format, see scene_export.py),
golden.json (options, versions, array index, events, self-check results) and trajectory.bin
(raw little-endian arrays, offsets in golden.json). See README.md for the layout.
"""

import argparse
import hashlib
import inspect
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import warp as wp

wp.config.quiet = True

import newton  # noqa: E402
from newton.solvers import SolverSteel  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden_scenes as gs  # noqa: E402
from scene_export import export_scene  # noqa: E402

FORMAT_VERSION = 1
ALIGN = 16


def newton_source():
    """Version and VCS commit of the installed newton (from the PEP 610 direct_url.json)."""
    dist = metadata.distribution("newton")
    info = {"version": dist.version}
    direct = dist.read_text("direct_url.json")
    if direct:
        d = json.loads(direct)
        info["url"] = d.get("url")
        vcs = d.get("vcs_info") or {}
        info["commit"] = vcs.get("commit_id")
        info["requested_revision"] = vcs.get("requested_revision")
    return info


def versions():
    return {
        "newton": newton_source(),
        "warp": wp.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "device": "cpu",
    }


def effective_options(solver):
    """Every SolverSteel constructor option as the solver holds it after construction."""
    out = {}
    for name in inspect.signature(SolverSteel.__init__).parameters:
        if name in ("self", "model"):
            continue
        try:
            v = getattr(solver, name)
        except Exception:  # noqa: BLE001
            continue
        if v is None or isinstance(v, (bool, int, float, str)):
            out[name] = v
        else:
            out[name] = str(v)
    return out


def build_model(spec):
    b = spec.build()
    model = b.finalize(device="cpu")
    q = model.joint_q.numpy().copy()
    qd = model.joint_qd.numpy().copy()
    if spec.init is not None:
        spec.init(model, q, qd)
    model.joint_q.assign(q)
    model.joint_qd.assign(qd)
    return model


def _world_of_coords(model):
    jw = model.joint_world.numpy()
    qs, ds = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    qw = np.repeat(jw, np.diff(qs))
    dw = np.repeat(jw, np.diff(ds))
    return qw, dw


def _normalize_free_quats(model, q):
    qs = model.joint_q_start.numpy()
    for j, t in enumerate(model.joint_type.numpy()):
        if t == newton.JointType.FREE:
            quat = q[qs[j] + 3 : qs[j] + 7]
            q[qs[j] + 3 : qs[j] + 7] = quat / np.linalg.norm(quat)


def simulate(spec, perturb=None, noise=None, model=None):
    """Step ``spec`` and return (model, solver, arrays).

    Only for the tolerance study (tolerance_study.py), never for a golden:
    ``perturb`` = (seed, eps) adds uniform noise in [-eps, eps] to the initial joint_q / joint_qd;
    ``noise`` = (seed, rel, floor) replaces joint_q / joint_qd by x (1 + U(-rel, rel)) + U(-floor, floor)
    after every step,
    a stand-in for the round-off of a different float32 implementation. Free-joint quaternions are
    renormalized and body_q / body_qd recomputed with eval_fk after either."""
    model = model or build_model(spec)
    q0 = model.joint_q.numpy().copy()
    qd0 = model.joint_qd.numpy().copy()
    if perturb is not None:
        seed, eps = perturb
        rng = np.random.default_rng(seed)
        q0 = (q0 + rng.uniform(-eps, eps, q0.shape)).astype(np.float32)
        qd0 = (qd0 + rng.uniform(-eps, eps, qd0.shape)).astype(np.float32)
        _normalize_free_quats(model, q0)
    state_0, state_1, control = model.state(), model.state(), model.control()
    state_0.joint_q.assign(q0)
    state_0.joint_qd.assign(qd0)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model, **gs.PIPELINE_OPTIONS)
    contacts = pipeline.contacts()
    solver = SolverSteel(model, **spec.solver_options())

    T = spec.steps
    rec = {
        "joint_q": np.zeros((T + 1, model.joint_coord_count), np.float32),
        "joint_qd": np.zeros((T + 1, model.joint_dof_count), np.float32),
        "body_q": np.zeros((T + 1, model.body_count, 7), np.float32),
        "body_qd": np.zeros((T + 1, model.body_count, 6), np.float32),
    }
    contact_rows = []

    def record(k, state):
        rec["joint_q"][k] = state.joint_q.numpy()
        rec["joint_qd"][k] = state.joint_qd.numpy()
        rec["body_q"][k] = state.body_q.numpy()
        rec["body_qd"][k] = state.body_qd.numpy()

    def record_contacts():
        n = int(contacts.rigid_contact_count.numpy()[0])
        row = {"count": n}
        for key in ("shape0", "shape1", "point0", "point1", "offset0", "offset1", "normal", "margin0", "margin1"):
            row[key] = getattr(contacts, f"rigid_contact_{key}").numpy()[:n].copy()
        contact_rows.append(row)

    noise_rng = np.random.default_rng(noise[0]) if noise is not None else None

    def add_noise(state):
        jq, jqd = state.joint_q.numpy(), state.joint_qd.numpy()
        rel, floor = noise[1], noise[2]
        jq = (jq * (1.0 + noise_rng.uniform(-rel, rel, jq.shape)) + noise_rng.uniform(-floor, floor, jq.shape)).astype(np.float32)
        jqd = (jqd * (1.0 + noise_rng.uniform(-rel, rel, jqd.shape)) + noise_rng.uniform(-floor, floor, jqd.shape)).astype(np.float32)
        _normalize_free_quats(model, jq)
        state.joint_q.assign(jq)
        state.joint_qd.assign(jqd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    record(0, state_0)
    events = {e["after_step"]: e for e in spec.events}
    qw, dw = _world_of_coords(model)
    for k in range(1, T + 1):
        pipeline.collide(state_0, contacts)
        record_contacts()
        state_0.clear_forces()
        solver.step(state_0, state_1, control, contacts, gs.DT)
        state_0, state_1 = state_1, state_0
        if noise_rng is not None:
            add_noise(state_0)
        e = events.get(k)
        if e is not None and e["type"] == "reset":
            worlds = e["worlds"]
            sel_q, sel_d = np.isin(qw, worlds), np.isin(dw, worlds)
            jq, jqd = state_0.joint_q.numpy(), state_0.joint_qd.numpy()
            jq[sel_q] = q0[sel_q]
            jqd[sel_d] = qd0[sel_d]
            state_0.joint_q.assign(jq)
            state_0.joint_qd.assign(jqd)
            art_mask = wp.array(np.isin(model.articulation_world.numpy(), worlds), dtype=wp.bool, device="cpu")
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0, mask=art_mask)
            world_mask = np.zeros(model.world_count + 1, bool)
            world_mask[worlds] = True
            if not e.get("skip_solver_reset", False):
                solver.reset(state_0, wp.array(world_mask, dtype=wp.bool, device="cpu"))
        record(k, state_0)

    cmax = max([r["count"] for r in contact_rows] + [1])
    rec["contact_count"] = np.zeros(T + 1, np.int32)
    rec["contact_shape0"] = np.full((T + 1, cmax), -1, np.int32)
    rec["contact_shape1"] = np.full((T + 1, cmax), -1, np.int32)
    for key in ("point0", "point1", "offset0", "offset1", "normal"):
        rec[f"contact_{key}"] = np.zeros((T + 1, cmax, 3), np.float32)
    for key in ("margin0", "margin1"):
        rec[f"contact_{key}"] = np.zeros((T + 1, cmax), np.float32)
    for k, r in enumerate(contact_rows, start=1):
        n = r["count"]
        rec["contact_count"][k] = n
        for key in ("shape0", "shape1", "point0", "point1", "offset0", "offset1", "normal", "margin0", "margin1"):
            rec[f"contact_{key}"][k, :n] = r[key]
    return model, solver, rec


STATE_ARRAYS = ("joint_q", "joint_qd", "body_q", "body_qd")


def pack(rec):
    """Concatenate arrays into one little-endian blob; return (bytes, index)."""
    blob = bytearray()
    index = []
    for name, a in rec.items():
        a = np.ascontiguousarray(a)
        assert a.dtype in (np.float32, np.int32)
        blob += bytes(-len(blob) % ALIGN)
        index.append(
            {"name": name, "dtype": "float32" if a.dtype == np.float32 else "int32", "shape": list(a.shape), "offset": len(blob), "nbytes": a.nbytes}
        )
        blob += a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
    return bytes(blob), index


def unpack(blob, index):
    out = {}
    for e in index:
        dt = np.dtype("<f4" if e["dtype"] == "float32" else "<i4")
        out[e["name"]] = np.frombuffer(blob, dtype=dt, count=int(np.prod(e["shape"])), offset=e["offset"]).reshape(e["shape"])
    return out


def max_diff(a, b):
    return {k: float(np.max(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)), initial=0.0)) for k in STATE_ARRAYS}


def check_world_independence(spec, model, rec):
    """Each world of the batch against the same world simulated alone (other worlds' bodies frozen out
    is not possible in one model, so the comparison runs a 1-world model built from the template)."""
    results = {}
    jw, bw = model.joint_world.numpy(), model.body_world.numpy()
    qw, dw = _world_of_coords(model)
    for w in range(model.world_count):
        single = gs.Spec(spec.name + f"_w{w}", "", lambda: _single_world_builder(spec), steps=spec.steps, options=spec.options)
        m1 = build_model(single)
        q, qd = m1.joint_q.numpy(), m1.joint_qd.numpy()
        q[:] = model.joint_q.numpy()[qw == w]
        qd[:] = model.joint_qd.numpy()[dw == w]
        m1.joint_q.assign(q)
        m1.joint_qd.assign(qd)
        _, _, r1 = simulate(single, model=m1)
        sliced = {
            "joint_q": rec["joint_q"][:, qw == w],
            "joint_qd": rec["joint_qd"][:, dw == w],
            "body_q": rec["body_q"][:, bw == w],
            "body_qd": rec["body_qd"][:, bw == w],
        }
        results[f"world_{w}"] = max_diff(sliced, r1)
    del jw
    return {"description": "max |batch world w - same world simulated as a 1-world model| over all steps", "max_abs_diff": results}


def _single_world_builder(spec):
    if spec.name == "multi_world":
        b = gs.builder()
        b.replicate(gs._template_box_chain(), 1)
        b.add_ground_plane(cfg=gs.cfg(mu=0.5))
        return b
    raise ValueError(spec.name)


def check_reset_replay(spec, model, rec):
    """After a reset to the initial state, a reset world must replay its own first steps; other worlds
    must match a run without the reset."""
    e = spec.events[0]
    k0 = e["after_step"]
    n = spec.steps - k0
    bw = model.body_world.numpy()
    qw, dw = _world_of_coords(model)
    no_reset = gs.Spec(spec.name, "", spec.build, steps=spec.steps, options=spec.options, init=spec.init)
    _, _, r0 = simulate(no_reset)
    out = {}
    for w in range(model.world_count):
        sel = {"joint_q": qw == w, "joint_qd": dw == w, "body_q": bw == w, "body_qd": bw == w}
        if w in e["worlds"]:
            # Row k0 holds the state written by the reset; row k0 + i is i steps after it.
            a = {k: rec[k][k0 : k0 + n + 1][:, sel[k]] for k in STATE_ARRAYS}
            b = {k: r0[k][0 : n + 1][:, sel[k]] for k in STATE_ARRAYS}
            out[f"world_{w}"] = {
                "reset": True,
                "compare": f"rows {k0}..{k0 + n} vs rows 0..{n} of the run without reset",
                "max_abs_diff": max_diff(a, b),
            }
        else:
            a = {k: rec[k][:, sel[k]] for k in STATE_ARRAYS}
            b = {k: r0[k][:, sel[k]] for k in STATE_ARRAYS}
            out[f"world_{w}"] = {"reset": False, "compare": "whole run vs run without reset", "max_abs_diff": max_diff(a, b)}
    # Negative control: write the state back but skip SolverSteel.reset. The carried friction-patch
    # anchors of the reset worlds then leak into the replay.
    control_spec = gs.Spec(spec.name, "", spec.build, steps=spec.steps, options=spec.options, init=spec.init,
                           events=[{**e, "skip_solver_reset": True}])
    _, _, rc = simulate(control_spec)
    control = {}
    for w in e["worlds"]:
        sel = {"joint_q": qw == w, "joint_qd": dw == w, "body_q": bw == w, "body_qd": bw == w}
        a = {k: rc[k][k0 : k0 + n + 1][:, sel[k]] for k in STATE_ARRAYS}
        b = {k: r0[k][0 : n + 1][:, sel[k]] for k in STATE_ARRAYS}
        control[f"world_{w}"] = max_diff(a, b)
    return {
        "description": "reset replay and isolation",
        "results": out,
        "without_solver_reset": {
            "description": "same replay comparison when the state is written back but SolverSteel.reset is not called",
            "max_abs_diff": control,
        },
    }


CHECKS = {"world_independence": check_world_independence, "reset_replay": check_reset_replay}


def export(spec, out_root):
    model, solver, rec = simulate(spec)
    out = Path(out_root) / spec.name
    out.mkdir(parents=True, exist_ok=True)
    opts = spec.solver_options()
    twist = rec["body_qd"][0].astype(np.float64)
    ang = solver._rigid_body_angular_damping.numpy()[: model.body_count]
    lin = solver._rigid_body_linear_damping.numpy()[: model.body_count]
    export_scene(
        model, out, name=spec.name, solver_options={k: v for k, v in opts.items() if k != "iterations"},
        fps=gs.FPS, substeps=gs.SUBSTEPS, iterations=opts["iterations"], body_twist=twist,
        angular_damping=ang, linear_damping=lin, info={"about": spec.about},
    )
    blob, index = pack(rec)
    (out / "trajectory.bin").write_bytes(blob)
    meta = {
        "format_version": FORMAT_VERSION,
        "scene": spec.name,
        "about": spec.about,
        "versions": versions(),
        "dt": gs.DT,
        "fps": gs.FPS,
        "substeps": gs.SUBSTEPS,
        "steps": spec.steps,
        "gravity": [float(v) for v in np.asarray(model.gravity.numpy()).reshape(-1, 3)[0]],
        "solver_options": opts,
        "solver_options_effective": effective_options(solver),
        "collision_pipeline": {**gs.PIPELINE_OPTIONS, "shape_gap": gs.GAP},
        "step_loop": "per step k = 1..steps: pipeline.collide(state_{k-1}); state_{k-1}.clear_forces(); "
        "solver.step(state_{k-1}, state_k, control, contacts, dt); then events with after_step == k",
        "control": "model.control() (constant: joint_target_q / joint_target_qd / gains from the model; joint_f = 0)",
        "events": spec.events,
        "counts": {
            "world_count": int(model.world_count),
            "body_count": model.body_count,
            "joint_count": model.joint_count,
            "joint_coord_count": model.joint_coord_count,
            "joint_dof_count": model.joint_dof_count,
            "articulation_count": model.articulation_count,
            "shape_count": model.shape_count,
        },
        "body_world": model.body_world.numpy().tolist(),
        "joint_world": model.joint_world.numpy().tolist(),
        "joint_type": model.joint_type.numpy().tolist(),
        "joint_q_start": model.joint_q_start.numpy().tolist(),
        "joint_qd_start": model.joint_qd_start.numpy().tolist(),
        "body_label": list(model.body_label),
        "joint_label": list(model.joint_label),
        "trajectory": {"file": "trajectory.bin", "byte_order": "little", "sha256": hashlib.sha256(blob).hexdigest(), "arrays": index},
        "self_checks": {name: CHECKS[name](spec, model, rec) for name in spec.checks},
    }
    (out / "golden.json").write_text(json.dumps(meta, indent=1) + "\n")
    size = sum(p.stat().st_size for p in out.iterdir())
    print(f"{spec.name}: {spec.steps} steps, bodies {model.body_count}, worlds {model.world_count}, "
          f"max contacts {int(rec['contact_count'].max())}, {size / 1024:.0f} KiB")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*", help="scene names (default: all)")
    ap.add_argument("--out", default=str(HERE / "golden"))
    args = ap.parse_args(argv)
    names = args.scenes or list(gs.SCENES)
    for name in names:
        try:
            export(gs.SCENES[name], args.out)
        except Exception as exc:  # record and move on
            print(f"{name}: FAILED {type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()
