# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""A staged copy of the native library runs from an unrelated directory and
compiles its shaders from the bundle next to it, not from the build tree."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import stage_native
from steel_metal import _native

SCRIPT = """
import numpy as np, steel_metal as sm
from steel_metal import _native
print(_native.library_path)
print(sm.shader_directory())
sim = sm.Sim(sm.free_box(), worlds=2, substeps=4)
for _ in range(30):
    sim.step()
assert np.isfinite(sim.joint_q.numpy()).all()
print(float(sim.joint_q.numpy()[0, 2]))
arm = sm.Sim(sm.free_box(), worlds=1, contacts="pipeline")  # the collision pipeline compiles its own shaders
arm.step()
assert arm.contact_pipeline == "pipeline"
with sm.Sim(sm.free_box(), worlds=1, preset="newton") as recorded:
    tape = recorded.backward_tape()
    tape.step(1)
    seed = np.ones((1, recorded.dofs_per_world), dtype=np.float32)
    assert np.isfinite(tape.backward(seed, seed)["qd"]).all()
"""


def run(env_overrides: dict) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("STEEL_METAL_LIB", "STEEL_METAL_RESOURCES")}
    env.update(env_overrides)
    env["PYTHONPATH"] = str(Path(stage_native.__file__).resolve().parent)
    return subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=300)


def test_staged_library_loads_shaders_from_its_own_folder(tmp_path):
    config = _native.library_path.parent.name  # the configuration the tests use
    config = config if config in ("release", "debug") else "release"
    folder = tmp_path / "relocated" / "native"
    library = stage_native.stage(folder, config=config)
    result = run({"STEEL_METAL_LIB": str(library)})
    assert result.returncode == 0, result.stderr
    loaded, shaders, height = result.stdout.split("\n")[:3]
    assert Path(loaded).resolve() == library.resolve()
    bundle = (folder / stage_native.BUNDLE).resolve()
    relative = Path(shaders).resolve().relative_to(bundle)
    assert relative in (Path("Shaders"), Path("Contents/Resources/Shaders"))
    for shader in ["Serial/Solver.metal", "Serial/ContactBlocks.metal"]:
        assert (bundle / relative / shader).is_file()
    assert 0.0 < float(height) < 0.5  # the box fell toward the ground
    assert (folder / "steel-metal_SteelCollision.bundle").is_dir()


def test_invalid_resource_override_is_an_error(tmp_path):
    result = run({"STEEL_METAL_RESOURCES": str(tmp_path / "missing")})
    assert result.returncode != 0
    assert "STEEL_METAL_RESOURCES" in result.stderr


def test_explicit_build_selection(monkeypatch):
    monkeypatch.delenv("STEEL_METAL_LIB", raising=False)
    monkeypatch.setenv("STEEL_METAL_BUILD", "debug")
    paths = _native._candidates()
    assert len(paths) == 1
    assert paths[0].parts[-3:] == (".build", "debug", "libSteelC.dylib")
    monkeypatch.setenv("STEEL_METAL_BUILD", "deubg")
    with pytest.raises(ImportError, match="STEEL_METAL_BUILD"):
        _native._candidates()
