# SPDX-License-Identifier: Apache-2.0
"""Check the goldens in Conformance/golden/.

    .venv/bin/python check_golden.py                 # structure + rerun reproduction, every scene
    .venv/bin/python check_golden.py box_drop chain  # selected scenes
    .venv/bin/python check_golden.py --no-rerun      # structure only (no Newton run)
    .venv/bin/python check_golden.py --tolerant      # rerun judged by tolerances.json instead of bitwise

Structure: the sha256 of trajectory.bin, array shapes against the counts, finite values, unit
quaternions, int32 contact data in range, scene.json counts. Rerun: the scene is stepped again with
the exporter's code and compared with the stored arrays: bitwise when the Newton commit and Warp
version match the golden's, otherwise within ``reproduce`` of tolerances.json up to its ``horizon``.
Exit status 1 on any failure.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STATE = ("joint_q", "joint_qd", "body_q", "body_qd")


def load(folder):
    from export_golden import unpack

    meta = json.loads((folder / "golden.json").read_text())
    blob = (folder / "trajectory.bin").read_bytes()
    return meta, blob, unpack(blob, meta["trajectory"]["arrays"])


def check_structure(folder):
    errors = []
    meta, blob, arr = load(folder)
    if hashlib.sha256(blob).hexdigest() != meta["trajectory"]["sha256"]:
        errors.append("trajectory.bin sha256 mismatch")
    c, T = meta["counts"], meta["steps"]
    want = {
        "joint_q": (T + 1, c["joint_coord_count"]),
        "joint_qd": (T + 1, c["joint_dof_count"]),
        "body_q": (T + 1, c["body_count"], 7),
        "body_qd": (T + 1, c["body_count"], 6),
        "contact_count": (T + 1,),
    }
    for name, shape in want.items():
        if tuple(arr[name].shape) != shape:
            errors.append(f"{name} shape {arr[name].shape} != {shape}")
    for name, a in arr.items():
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            errors.append(f"{name} has non-finite values")
    qn = np.linalg.norm(arr["body_q"][..., 3:7].astype(np.float64), axis=-1)
    if np.abs(qn - 1).max(initial=0) > 1e-5:
        errors.append(f"body_q quaternion norm off by {np.abs(qn - 1).max():.2e}")
    n = arr["contact_count"]
    cmax = arr["contact_shape0"].shape[1]
    if n[0] != 0 or (n < 0).any() or (n > cmax).any():
        errors.append("contact_count out of range")
    for k in range(T + 1):
        s0, s1 = arr["contact_shape0"][k], arr["contact_shape1"][k]
        if ((s0[: n[k]] < 0) | (s0[: n[k]] >= c["shape_count"]) | (s1[: n[k]] < 0)).any() or (s0[n[k]:] != -1).any():
            errors.append(f"contact shapes invalid at row {k}")
            break
    scene = json.loads((folder / "scene.json").read_text())
    if scene["bodies"]["count"] != c["body_count"] or scene["joints"]["count"] != c["joint_count"]:
        errors.append("scene.json counts differ from golden.json")
    if not (folder / "scene.bin").exists():
        errors.append("scene.bin missing")
    if (folder / "scene.bin").stat().st_size % 4:
        errors.append("scene.bin size not a multiple of 4")
    size = sum(p.stat().st_size for p in folder.iterdir())
    if size > 1_100_000:
        errors.append(f"golden is {size} bytes (> ~1 MB)")
    return errors, meta, arr


def _rotation_angle(qa, qb):
    """Angle [rad] of the relative rotation between xyzw quaternions (robust near zero)."""
    qa = qa / np.linalg.norm(qa, axis=-1, keepdims=True)
    qb = qb / np.linalg.norm(qb, axis=-1, keepdims=True)
    va, wa = qa[..., :3], qa[..., 3:4]
    vb, wb = qb[..., :3], qb[..., 3:4]
    # q_rel = conj(qa) * qb
    w = wa * wb + np.sum(va * vb, axis=-1, keepdims=True)
    v = wa * vb - wb * va - np.cross(va, vb)
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), np.abs(w[..., 0]))


def diff_series(a, b):
    """Per-row deviation metrics between two runs (arrays of length rows); see tolerance_study.json meta."""
    f = lambda x: x.astype(np.float64)  # noqa: E731
    out = {}
    pa, pb = f(a["body_q"]), f(b["body_q"])
    va, vb = f(a["body_qd"]), f(b["body_qd"])
    rows = pa.shape[0]

    def per_row(x):
        return x.reshape(rows, -1).max(axis=1) if x.size else np.zeros(rows)

    out["body_pos"] = per_row(np.linalg.norm(pa[..., :3] - pb[..., :3], axis=-1))
    out["body_rot"] = per_row(_rotation_angle(pa[..., 3:7], pb[..., 3:7]))
    out["body_lin_vel"] = per_row(np.linalg.norm(va[..., :3] - vb[..., :3], axis=-1))
    out["body_ang_vel"] = per_row(np.linalg.norm(va[..., 3:] - vb[..., 3:], axis=-1))
    out["joint_q"] = per_row(np.abs(f(a["joint_q"]) - f(b["joint_q"])))
    out["joint_qd"] = per_row(np.abs(f(a["joint_qd"]) - f(b["joint_qd"])))
    return out


def diff_stats(a, b, rows=None):
    """Max of each diff_series metric over rows [0, rows] (all rows for None), plus bitwise max abs diffs."""
    sl = slice(None) if rows is None else slice(0, rows + 1)
    a = {k: a[k][sl] for k in STATE}
    b = {k: b[k][sl] for k in STATE}
    out = {k: float(v.max(initial=0.0)) for k, v in diff_series(a, b).items()}
    out["bitwise_equal"] = all(np.array_equal(a[k].view(np.int32), b[k].view(np.int32)) for k in STATE)
    return out


def within(stats, tol):
    return all(stats[k] <= v for k, v in tol.items())


def same_versions(meta):
    import warp as wp

    from export_golden import newton_source

    src = newton_source()
    g = meta["versions"]
    return src.get("commit") == g["newton"].get("commit") and wp.__version__ == g["warp"]


def rerun(name, arr, rows=None):
    import golden_scenes as gs
    from export_golden import simulate

    _, _, rec = simulate(gs.SCENES[name])
    return diff_stats(rec, arr, rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--golden", default=str(HERE / "golden"))
    ap.add_argument("--no-rerun", action="store_true")
    ap.add_argument("--tolerant", action="store_true", help="compare with tolerances.json even when versions match")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args(argv)
    root = Path(args.golden)
    tolerances = json.loads((HERE / "tolerances.json").read_text())
    names = args.scenes or sorted(p.name for p in root.iterdir() if (p / "golden.json").exists())
    failed = False
    report = {}
    for name in names:
        folder = root / name
        errors, meta, arr = check_structure(folder)
        entry = {"structure_errors": errors}
        line = f"{name}: structure {'ok' if not errors else 'FAIL ' + '; '.join(errors)}"
        if not args.no_rerun:
            exact = same_versions(meta) and not args.tolerant
            tol = tolerances["scenes"][name]
            stats = rerun(name, arr, None if exact else tol["horizon"])
            ok = stats["bitwise_equal"] if exact else within(stats, tol["reproduce"])
            entry["rerun"] = {"stats": stats, "required": "bitwise" if exact else "tolerances.json reproduce", "ok": ok}
            line += f", rerun {'bitwise' if stats['bitwise_equal'] else ('within tolerance' if ok else 'FAIL')}"
            if not stats["bitwise_equal"]:
                line += " " + json.dumps({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in stats.items()})
            errors = errors + ([] if ok else ["rerun"])
        print(line, flush=True)
        failed |= bool(errors)
        report[name] = entry
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
