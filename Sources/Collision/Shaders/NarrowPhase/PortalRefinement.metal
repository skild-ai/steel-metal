// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
//
// The generic convex path (MPR, GJK and the contact manifold) is an altered Metal implementation
// inspired by Newton commits 37b75a212112cebc35bdbfb521357b8a2900d6be and
// 8e2f385a3d17f27152479e77c5472d14f95ae09f. Newton's implementations derive from Jitter Physics 2
// (MIT), with MPR based on XenoCollide (zlib). See Documentation/THIRD_PARTY_NOTICES.md.

// The ordinary narrow phase and its piecewise analytic differential follow the same
// support queries, portal updates and material-witness interpolation. A support
// accessor returns the inflated Minkowski vertex and both uninflated support points.
namespace steel_portal {
// Hull support point along d (hull frame), computed across the SIMD group.
template <bool SOLO, typename Hulls>
inline float3 support_vertex(thread const Hulls& hulls, uint hull, float3 d, uint lane) {
    float best = -1e30f;
    float3 point = float3(0);
    for (uint v = lane; v < hulls.vertex_count(hull); v += (SOLO ? 1u : 32u)) {
        const float3 x = hulls.hull_vertex(hull, v);
        const float s = dot(d, x);
        if (s > best) {
            best = s;
            point = x;
        }
    }
    if (SOLO) {
        return point;
    }
    const float m = simd_max(best);
    const uint winner = simd_min(best == m ? lane : 0xffffffffu);
    return simd_shuffle(point, ushort(winner));
}

template <typename V> struct Pair {
    V a, b;
};
template <typename V> struct Vertex {
    V point;
    Pair<V> support;
};
template <typename S, typename V> struct Result {
    V normal;
    S depth;
    Pair<V> material;
};
// The closest point of the final portal to the origin determines the material
// witness on both hulls, even when the support plane contains an entire edge.
template <typename S, typename V> inline Pair<V> witness(Vertex<V> a, Vertex<V> b, Vertex<V> c) {
    const V ab = b.point - a.point, ac = c.point - a.point;
    const V normal = cross(ab, ac);
    const S area2 = dot(normal, normal);
    S weights[3] = {S(-1), S(-1), S(-1)};
    if (area2 > 0) {
        const V origin = -a.point;
        const S wb = dot(cross(origin, ac), normal) / area2;
        const S wc = dot(cross(ab, origin), normal) / area2;
        weights[0] = 1 - wb - wc;
        weights[1] = wb;
        weights[2] = wc;
    }
    if (weights[0] < 0 || weights[1] < 0 || weights[2] < 0) {
        const V points[3] = {a.point, b.point, c.point};
        S best = INFINITY;
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3;
            const V edge = points[j] - points[i];
            const S t = clamp(-dot(points[i], edge) / max(dot(edge, edge), S(FLT_MIN)), S(0), S(1));
            const V point = points[i] + t * edge;
            const S distance2 = dot(point, point);
            if (distance2 < best) {
                best = distance2;
                weights[(j + 1) % 3] = S(0);
                weights[i] = 1 - t;
                weights[j] = t;
            }
        }
    }
    return Pair<V>{a.support.a * weights[0] + b.support.a * weights[1] + c.support.a * weights[2],
                   a.support.b * weights[0] + b.support.b * weights[1] + c.support.b * weights[2]};
}
// v0 joins the hull centers. A negative depth denotes a miss.
template <typename S, typename V, typename Support> inline Result<S, V> refine(V v0, thread const Support& support) {
    const Result<S, V> none{V(0, 0, 1), S(-1), {V(0), V(0)}};
    if (dot(v0, v0) < 1e-14f) {
        v0 = V(1e-5f, 0, 0);
    }
    V n = -v0;
    Vertex<V> v1 = support(n);
    if (dot(v1.point, n) <= 0) {
        return none;
    }
    n = cross(v1.point, v0);
    if (dot(n, n) < 1e-14f) {
        const V nn = normalize(v1.point - v0);
        return {nn, dot(v1.point, nn), v1.support};
    }
    Vertex<V> v2 = support(n);
    if (dot(v2.point, n) <= 0) {
        return none;
    }
    n = cross(v1.point - v0, v2.point - v0);
    if (dot(n, v0) > 0) {
        const Vertex<V> tmp = v1;
        v1 = v2;
        v2 = tmp;
        n = -n;
    }
    Vertex<V> v3 = {};
    bool found = false;
    for (uint i = 0; i < 32u; i++) {
        v3 = support(n);
        if (dot(v3.point, n) <= 0) {
            return none;
        }
        if (dot(cross(v1.point, v3.point), v0) < 0) {
            v2 = v3;
            n = cross(v1.point - v0, v3.point - v0);
            continue;
        }
        if (dot(cross(v3.point, v2.point), v0) < 0) {
            v1 = v3;
            n = cross(v3.point - v0, v2.point - v0);
            continue;
        }
        found = true;
        break;
    }
    if (!found) {
        return none;
    }
    for (uint i = 0; i < 32u; i++) {
        n = cross(v2.point - v1.point, v3.point - v1.point);
        const S ln = length(n);
        if (ln < 1e-12f) {
            break;
        }
        n = n / ln;
        if (dot(n, v1.point - v0) < 0) {
            n = -n;
        }
        const Vertex<V> v4 = support(n);
        const S d1 = dot(n, v1.point);
        if (dot(v4.point, n) - d1 < 1e-6f || i == 31u) {
            if (d1 < 0) {
                return none;
            }
            return {n, d1, witness<S>(v1, v2, v3)};
        }
        if (dot(v4.point, n) < 0) {
            return none;
        }
        const V c = cross(v4.point, v0);
        if (dot(v1.point, c) > 0) {
            if (dot(v2.point, c) > 0) {
                v1 = v4;
            } else {
                v3 = v4;
            }
        } else {
            if (dot(v3.point, c) > 0) {
                v2 = v4;
            } else {
                v1 = v4;
            }
        }
    }
    const S d1 = dot(n, v1.point);
    if (d1 < 0) {
        return none;
    }
    return {n, d1, witness<S>(v1, v2, v3)};
}

} // namespace steel_portal
