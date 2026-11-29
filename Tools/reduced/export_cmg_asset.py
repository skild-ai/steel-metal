#!/usr/bin/env python3
"""Export CMG's collision-independent material map tables for Steel."""
import argparse
import ctypes as c
import json
import struct
from pathlib import Path


class Pack(c.Structure):
    _fields_ = [
        *((name, c.c_int) for name in
          "cubature listed nodes internal modes mode_offset framed dofs order frame_words pairs max_pairs active".split()),
        *((name, c.c_double) for name in ("mu", "lam", "density", "mass")),
        ("positions", c.POINTER(c.c_float)),
        ("weights", c.POINTER(c.c_float)),
        ("material", c.POINTER(c.c_float)),
        ("density_at_points", c.POINTER(c.c_float)),
        ("anchors", c.POINTER(c.c_int)),
        ("anchor_count", c.c_int),
        ("pair_offsets", c.POINTER(c.c_int)),
        ("pair_nodes", c.POINTER(c.c_int)),
        ("pair_weights", c.POINTER(c.c_float)),
        ("pair_frames", c.POINTER(c.c_float)),
        ("pair_modes", c.POINTER(c.c_float)),
        ("node_parents", c.POINTER(c.c_int)),
        ("node_clamped", c.POINTER(c.c_int)),
        ("node_coordinates", c.POINTER(c.c_int)),
        ("node_attachments", c.POINTER(c.c_float)),
        ("node_attachment_frames", c.POINTER(c.c_float)),
        ("node_attachment_columns", c.POINTER(c.c_float)),
        ("node_attachment_modes", c.POINTER(c.c_float)),
        ("reference", c.c_void_p),
    ]


def export(lib_path, body, points, output, framed=False):
    # This is an offline adapter to ev_pack, pinned to CMG 6add693f. The
    # resulting directory is self-contained and does not link CMG at runtime.
    lib = c.CDLL(str(lib_path.resolve()))
    lib.ev_pack_build.argtypes = [c.c_char_p, c.POINTER(c.c_double), c.POINTER(c.c_int),
                                  c.c_int, c.c_int, c.c_char_p, c.c_int]
    lib.ev_pack_build.restype = c.POINTER(Pack)
    lib.ev_pack_free.argtypes = [c.POINTER(Pack)]
    lib.ev_pack_free.restype = None
    flat = [coordinate for point in points for coordinate in point]
    if any(len(point) != 3 for point in points):
        raise ValueError("each probe must be a three-component rest-space point")
    error = c.create_string_buffer(1024)
    handle = lib.ev_pack_build(
        bytes(body.resolve()), (c.c_double * len(flat))(*flat), (c.c_int * len(points))(),
        len(points), int(framed), error, len(error))
    if not handle:
        raise ValueError(error.value.decode())
    try:
        p = handle.contents
        samples = p.cubature + p.listed
        lengths = {
            "positions": 3 * samples, "weights": p.cubature, "material": 2 * p.cubature,
            "density_at_points": p.cubature, "pair_offsets": samples + 1,
            "pair_nodes": p.pairs, "pair_weights": 4 * p.pairs,
            "pair_frames": p.pairs * p.frame_words, "pair_modes": 12 * p.modes * p.pairs,
            "node_parents": p.nodes, "node_clamped": p.nodes, "node_coordinates": 12 * p.nodes,
            "node_attachments": 3 * p.nodes, "node_attachment_frames": p.nodes * p.frame_words,
            "node_attachment_columns": 9 * p.nodes, "node_attachment_modes": 3 * p.nodes * p.modes,
        }
        output.mkdir(parents=True, exist_ok=False)
        fields = dict(Pack._fields_)
        for name, size in lengths.items():
            kind = "i" if fields[name]._type_ is c.c_int else "f"
            (output / f"{name}.bin").write_bytes(struct.pack(f"<{size}{kind}", *getattr(p, name)[:size]))
        header = {name: getattr(p, name) for name in
                  "cubature listed nodes internal modes mode_offset framed dofs order frame_words pairs".split()}
        header["format"] = "steel_reduced_v1"
        (output / "header.json").write_text(json.dumps(header, indent=2) + "\n")
    finally:
        lib.ev_pack_free(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab_library", type=Path)
    parser.add_argument("compiled_body", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--points", type=Path, help="JSON array of rest-space probe positions in metres")
    parser.add_argument("--framed", action="store_true", help="enable the free SE(3) frame")
    args = parser.parse_args()
    points = json.loads(args.points.read_text()) if args.points else []
    export(args.lab_library, args.compiled_body, points, args.output, args.framed)


if __name__ == "__main__":
    main()
