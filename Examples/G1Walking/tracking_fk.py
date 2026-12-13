"""G1 tracking forward kinematics and its reverse-mode derivative on an MLX Metal stream."""

from pathlib import Path

import mlx.core as mx
import numpy as np
from m1mic.kin import Kinematics

_FORWARD = """
    uint link = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x;
    threadgroup LinkMotion motion[BODIES];
    for (int level = 0; level < LEVELS; ++level) {
        if (link < BODIES && tree[5 * link + 2] == level) {
            LinkMotion x;
            if (level == 0) {
                x = {load3(p + row * 3), loadR(R + row * 9), load3(v + row * 3), load3(w + row * 3)};
            } else {
                LinkMotion parent = motion[tree[5 * link]];
                int j = row * JOINTS + tree[5 * link + 1];
                auto g = geometry + 15 * link;
                float3 axis = load3(g + 3);
                float3x3 jointFrame = parent.R * loadR(g + 6);
                x.p = parent.p + parent.R * load3(g);
                x.R = jointFrame * rotation(axis, cos(q[j]), sin(q[j]));
                x.v = parent.v + cross(parent.w, x.p - parent.p);
                x.w = parent.w + (jointFrame * axis) * qd[j];
            }
            motion[link] = x;
            storeMotion(out + (row * BODIES + link) * 18, x);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_REVERSE = """
    uint link = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x;
    // Each child writes one message. Its parent gathers after the level barrier.
    threadgroup LinkMotion toParent[BODIES];
    for (int level = LEVELS - 1; level >= 0; --level) {
        if (link < BODIES && tree[5 * link + 2] == level) {
            LinkMotion a = loadMotion(cotangent + (row * BODIES + link) * 18);
            for (int i = tree[5 * link + 3]; i < tree[5 * link + 4]; ++i) {
                LinkMotion child = toParent[children[i]];
                a.p += child.p; a.R += child.R; a.v += child.v; a.w += child.w;
            }
            device float* gradient = out + row * (18 + 2 * JOINTS);
            if (level == 0) {
                storeMotion(gradient, a);
            } else {
                int parentIndex = tree[5 * link];
                int joint = tree[5 * link + 1];
                int j = row * JOINTS + joint;
                auto g = geometry + 15 * link;
                float3 offset = load3(g), axis = load3(g + 3);
                float3x3 rest = loadR(g + 6);
                LinkMotion parent = loadMotion(poses + (row * BODIES + parentIndex) * 18);
                float3 arm = load3(poses + (row * BODIES + link) * 18) - parent.p;
                float3x3 jointFrame = parent.R * rest;
                float c = cos(q[j]), s = sin(q[j]);
                float3x3 barFrame = a.R * transpose(rotation(axis, c, s)) + outer3(a.w * qd[j], axis);
                LinkMotion message;
                message.p = a.p;
                message.R = barFrame * transpose(rest) + outer3(a.p + cross(a.v, parent.w), offset);
                message.v = a.v;
                message.w = a.w + cross(arm, a.v);
                toParent[link] = message;
                gradient[18 + joint] = inner3(a.R, jointFrame * rotationDerivative(axis, c, s));
                gradient[18 + JOINTS + joint] = dot(a.w, jointFrame * axis);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


class TrackingKinematics(Kinematics):
    """One Metal threadgroup per state. Each link has a lane within the group."""

    def __init__(self, meta):
        super().__init__(meta)
        n, j = self.num_bodies, self.num_joints
        if self.parent[0] != -1 or any(not 0 <= p < i for i, p in enumerate(self.parent[1:], 1)):
            raise ValueError("G1 tracking expects a single parent-ordered tree")
        if sorted(self.joint_idx[1:]) != list(range(j)):
            raise ValueError("G1 tracking expects one hinge per non-root link")

        depths = [0] * n
        children = []
        tree = []
        for i, parent in enumerate(self.parent):
            if i:
                depths[i] = depths[parent] + 1
            first = len(children)
            children.extend(k for k, p in enumerate(self.parent) if p == i)
            tree.append((parent, self.joint_idx[i], depths[i], first, len(children)))
        tree = mx.array(tree, dtype=mx.int32)
        children = mx.array(children, dtype=mx.int32)
        geometry = mx.array(
            np.column_stack(
                [
                    meta["kin_off_p"],
                    meta["kin_axes"],
                    np.asarray(meta["kin_off_R"]).reshape(n, 9),
                ]
            ).astype(np.float32)
        )
        self.tracked = mx.array(self.tracked_idx, dtype=mx.int32)
        threads = ((n + 31) // 32) * 32
        header = Path(__file__).with_name("tracking_fk.metal").read_text()

        def kernel(name, inputs, body):
            return mx.fast.metal_kernel(
                name=name,
                input_names=inputs,
                output_names=["out"],
                header=header,
                source=body,
            )

        forward = kernel(
            "g1_tracking_fk",
            ["p", "R", "v", "w", "q", "qd", "tree", "geometry"],
            _FORWARD,
        )
        reverse = kernel(
            "g1_tracking_fk_reverse",
            ["q", "qd", "tree", "geometry", "children", "poses", "cotangent"],
            _REVERSE,
        )
        layout = [("BODIES", n), ("JOINTS", j), ("LEVELS", max(depths) + 1)]

        def launch(op, inputs, shape, rows):
            return op(
                inputs=inputs,
                template=layout,
                grid=(rows * threads, 1, 1),
                threadgroup=(threads, 1, 1),
                output_shapes=[shape],
                output_dtypes=[mx.float32],
            )[0]

        @mx.custom_function
        def all_links(p, R, v, w, q, qd):
            return launch(
                forward,
                [p, R, v, w, q, qd, tree, geometry],
                (*p.shape[:-1], n, 18),
                p.size // 3,
            )

        @all_links.vjp
        def pullback(primals, cotangent, poses):
            p, R, _v, _w, q, qd = primals
            a = launch(
                reverse,
                [q, qd, tree, geometry, children, poses, cotangent],
                (*p.shape[:-1], 18 + 2 * j),
                p.size // 3,
            )
            gp, gR, gv, gw, gq, gqd = mx.split(a, [3, 12, 15, 18, 18 + j], axis=-1)
            return gp, gR.reshape(R.shape), gv, gw, gq, gqd

        self._all_links = all_links

    def forward(self, p, R, v, w, q, qd, all_bodies=False):
        batch = p.shape[:-1]
        shapes = [(3,), (3, 3), (3,), (3,), (self.num_joints,), (self.num_joints,)]
        inputs = (p, R, v, w, q, qd)
        if not p.size or any(
            x.shape != (*batch, *tail) or x.dtype != mx.float32 for x, tail in zip(inputs, shapes)
        ):
            return super().forward(*inputs, all_bodies=all_bodies)
        a = self._all_links(*inputs)
        if not all_bodies:
            a = mx.take(a, self.tracked, axis=-2)
        pos, rot, vel, ang = mx.split(a, [3, 12, 15], axis=-1)
        return pos, rot.reshape((*rot.shape[:-1], 3, 3)), vel, ang
