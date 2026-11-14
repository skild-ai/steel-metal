"""The Python viewer hook, headless (a window needs a person to close it)."""

import struct
import zlib

import numpy as np
import pytest

import steel_metal as sm

viewer = pytest.importorskip("steel_metal.viewer", reason="libSteelViewerC.dylib is not built",
                             exc_type=ImportError)


def png_pixels(path):
    """RGBA rows of an 8-bit PNG (no external image library)."""
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, offset = {}, 8
    while offset < len(data):
        length, kind = struct.unpack(">I4s", data[offset:offset + 8])
        chunks.setdefault(kind, b"")
        chunks[kind] += data[offset + 8:offset + 8 + length]
        offset += 12 + length
    width, height, depth, color = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert depth == 8
    channels = {2: 3, 6: 4}[color]
    raw = zlib.decompress(chunks[b"IDAT"])
    stride = width * channels
    rows, previous = [], bytearray(stride)
    for y in range(height):
        kind, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            left = line[x - channels] if x >= channels else 0
            up, corner = previous[x], previous[x - channels] if x >= channels else 0
            if kind == 1:
                line[x] = (line[x] + left) & 255
            elif kind == 2:
                line[x] = (line[x] + up) & 255
            elif kind == 3:
                line[x] = (line[x] + (left + up) // 2) & 255
            elif kind == 4:
                p = left + up - corner
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                line[x] = (line[x] + (left if pa <= pb and pa <= pc else up if pb <= pc else corner)) & 255
        rows.append(bytes(line))
        previous = line
    return np.frombuffer(b"".join(rows), np.uint8).reshape(height, width, channels)


@pytest.fixture
def sim():
    s = sm.Sim(sm.pendulum_chain(3), worlds=4, dt=1 / 240, substeps=4)
    yield s
    s.close()


def test_renders_the_live_sim(sim, tmp_path):
    view = viewer.Viewer(sim, camera=((0.5, -3.5, 0.6), (0.6, 0.0, -0.4)), ground=False)
    view.render_png(tmp_path / "start.png", size=(320, 200))
    steps = []
    view.render_png(tmp_path / "later.png", frames=40, size=(320, 200), step=lambda: steps.append(sim.step()))
    assert len(steps) == 40
    start, later = png_pixels(tmp_path / "start.png"), png_pixels(tmp_path / "later.png")
    assert start.shape[:2] == (200, 320)
    assert len(np.unique(start.reshape(-1, start.shape[2]), axis=0)) > 20, "something is drawn"
    assert (np.abs(start.astype(int) - later.astype(int)) > 8).any(axis=2).sum() > 100, "the chain swung"


def test_step_returning_false_stops_and_errors_propagate(sim, tmp_path):
    view = viewer.Viewer(sim, [viewer.Shape(link, "capsule", (0.5, 0.03), sm.Pose(rotation=(0, 0.7071068, 0, 0.7071068)))
                               for link in range(3)])
    calls = []

    def step():
        calls.append(1)
        return len(calls) < 3

    view.render_png(tmp_path / "a.png", frames=10, step=step, size=(64, 64))
    assert len(calls) == 3

    def broken():
        raise RuntimeError("policy exploded")

    with pytest.raises(RuntimeError, match="policy exploded"):
        view.render_png(tmp_path / "b.png", frames=2, step=broken, size=(64, 64))


def test_bad_shapes_are_rejected(sim):
    with pytest.raises(sm.InvalidArgumentError, match="out of range"):
        viewer.Viewer(sim, [viewer.Shape(7, "box", (0.1, 0.1, 0.1))])
    with pytest.raises(sm.InvalidArgumentError):
        viewer.Viewer(sim, [viewer.Shape(0, "cone", (0.1,))])


def test_collision_shapes_are_drawn(tmp_path):
    cube = [(x, y, z) for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.05, 0.05)]
    model = sm.pushing_arm()
    model.add_articulation([sm.Link(joint="free", name="ring", parent_anchor=sm.Pose((0.0, -0.6, 0.3)),
                                    colliders=[sm.Collider(sm.Torus(0.12, 0.03))]),
                            ])
    model.add_articulation([sm.Link(joint="free", name="crate", parent_anchor=sm.Pose((-0.5, 0.0, 0.3)),
                                    shape=sm.ConvexHull(cube))])
    model.filter(("ring", 0), ("crate", 0))
    with sm.Sim(model, worlds=1, dt=1 / 240, substeps=4) as sim:
        shapes = viewer.collision_shapes(sim)
        kinds = [(s.link, s.kind) for s in shapes]
        assert kinds.count((3, "sphere")) == 16  # the torus as a ring of spheres
        assert (4, "box") in kinds and kinds.count((1, "capsule")) == 1 and (1, "box") in kinds
        crate = next(s for s in shapes if s.link == 4)
        np.testing.assert_allclose(crate.size, (0.2, 0.2, 0.1))
        view = viewer.Viewer(sim)  # collision shapes and the ground by default
        view.render_png(tmp_path / "arm.png", frames=5, size=(160, 120))
        assert len(np.unique(png_pixels(tmp_path / "arm.png").reshape(-1, png_pixels(tmp_path / "arm.png").shape[2]), axis=0)) > 10
