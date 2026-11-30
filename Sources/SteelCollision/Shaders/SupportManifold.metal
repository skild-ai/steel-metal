// Newton's generic contact manifold for two polyhedra, as main's colored narrow phase builds it:
// five supports of each shape tilted two degrees about the normal give two small polygons; flat
// features are clipped together and reduced to four points by rotating calipers, a vertex on a
// face keeps the samples over that face, and the deepest witness is kept beside them. The work is
// ten support queries (lane-parallel when a SIMD group shares the pair) and polygons of at most
// ten vertices, whatever the size of the hulls.
namespace npm {

constant float manifold_epsilon = 1e-5f;
constant float cos_tilt = 0.9993908270190958f; // 2 degrees
constant float sin_tilt = 0.03489949670250097f;
constant float cos_deep = 0.9999984769132877f; // 0.1 degrees
constant float2 pentagon[5] = {float2(1.0f, 0.0f), float2(0.30901699437494745f, 0.9510565162951535f),
                               float2(-0.8090169943749473f, 0.5877852522924732f),
                               float2(-0.8090169943749476f, -0.587785252292473f),
                               float2(0.30901699437494723f, -0.9510565162951536f)};

struct Polygon {
    float2 v[10];
};
// Tracks the plane through a feature's support points.
struct Tracker {
    float3 first, last, normal;
    float area2;
    bool nonplanar;
};
struct Plane {
    float d;
    float3 n;
};
struct PlanePair {
    Plane a, b;
};
struct Basis {
    float3 u, v;
};
struct Manifold {
    float3 point[5];
    float depth[5];
    uint count;
};

static inline float signed_area(float2 a, float2 b, float2 q) {
    return (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x);
}

static inline bool add_distinct(thread Polygon& polygon, int count, float2 v) {
    if (count > 0) {
        const float2 d = polygon.v[0] - v;
        if (dot(d, d) < manifold_epsilon * manifold_epsilon) {
            return false;
        }
    }
    if (count > 1) {
        const float2 d = polygon.v[count - 1] - v;
        if (dot(d, d) < manifold_epsilon * manifold_epsilon) {
            return false;
        }
    }
    polygon.v[count] = v;
    return true;
}

// Clip the loop against the half plane left of s0 -> s1; returns the new vertex count.
static inline int clip_loop(float2 s0, float2 s1, thread Polygon& loop, int count0) {
    int count = count0;
    if (count < 3) {
        return count;
    }
    float2 ia = float2(0), ib = float2(0);
    int ca = -1, cb = -1;
    bool keep = false;
    bool previous_out = signed_area(s0, s1, loop.v[0]) <= 0;
    for (int i = 0; i < count; i++) {
        const int next = (i + 1) % count;
        const bool out = signed_area(s0, s1, loop.v[next]) <= 0;
        if (out != previous_out) {
            const float2 a = loop.v[i], b = loop.v[next];
            const float sa = signed_area(s0, s1, a), sb = signed_area(s0, s1, b);
            const float t = abs(sa) / abs(sa - sb);
            const float2 x = (1.0f - t) * a + t * b;
            if (ca < 0) {
                ca = i;
                keep = !previous_out;
                ia = x;
            } else {
                cb = i;
                ib = x;
            }
        }
        previous_out = out;
    }
    if (ca >= 0 && cb >= 0) {
        int last = -1, grown = count, i = 0;
        for (int guard = 0; guard < 24 && i < count; guard++) {
            if (keep) {
                last++;
                loop.v[last] = loop.v[i];
            }
            if (i == ca || i == cb) {
                const float2 point = i == ca ? ia : ib;
                if (last == i && !keep) {
                    last++;
                    for (int k = min(grown, 9); k > last; k--) {
                        loop.v[k] = loop.v[k - 1];
                    }
                    loop.v[last] = point;
                    grown++;
                    i++;
                    cb++;
                    count++;
                } else {
                    last++;
                    loop.v[last] = point;
                }
                keep = !keep;
            }
            i++;
        }
        return last + 1;
    }
    return previous_out ? 0 : count;
}

// Clip `loop` (ln vertices) by the convex polygon `trim` (tn vertices), in place.
static inline int clip_polygons(thread Polygon& trim, int tn, thread Polygon& loop, int ln) {
    if (tn <= 1) {
        return min(1, ln);
    }
    if (tn == 2 || ln == 2) {
        // Clip the segment itself; two nonparallel segments meet in at most the witness point.
        float2 start = loop.v[0], end = loop.v[1];
        if (tn == 2) {
            start = trim.v[0];
            end = trim.v[1];
        }
        const float2 dir = end - start;
        const float l2 = dot(dir, dir);
        if (l2 <= manifold_epsilon * manifold_epsilon) {
            return 0;
        }
        float lo = 0, hi = 1;
        if (tn == 2 && ln == 2) {
            const float2 os = loop.v[0], od = loop.v[1] - os;
            const float cr = dir.x * od.y - dir.y * od.x;
            if (abs(cr) > 1e-6f * sqrt(l2 * dot(od, od))) {
                return 0;
            }
            const float t0 = dot(os - start, dir) / l2, t1 = dot(loop.v[1] - start, dir) / l2;
            lo = max(lo, min(t0, t1));
            hi = min(hi, max(t0, t1));
        } else {
            const bool use_loop = tn == 2;
            const int pc = use_loop ? ln : tn;
            for (int i = 0; i < pc; i++) {
                const float2 e0 = use_loop ? loop.v[i] : trim.v[i];
                const float2 e1 = use_loop ? loop.v[(i + 1) % pc] : trim.v[(i + 1) % pc];
                const float a = signed_area(e0, e1, start), b = signed_area(e0, e1, end);
                if (a < 0 && b < 0) {
                    return 0;
                }
                if (a < 0) {
                    lo = max(lo, a / (a - b));
                } else if (b < 0) {
                    hi = min(hi, a / (a - b));
                }
            }
        }
        if (hi <= lo) {
            return 0;
        }
        loop.v[0] = start + lo * dir;
        loop.v[1] = start + hi * dir;
        return 2;
    }
    int count = ln;
    const float2 t0 = trim.v[0];
    for (int i = 0; i < tn; i++) {
        const float2 s1 = i == tn - 1 ? t0 : trim.v[i + 1];
        count = clip_loop(trim.v[i], s1, loop, count);
    }
    return count;
}

// Newton multicontact.polygon_width: half the double area over the largest extent.
static inline float sampled_polygon_width(thread const Polygon& p, int count) {
    if (count < 3) return 0.0f;
    float2 lo = p.v[0], hi = p.v[0];
    float twice_area = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float2 a = p.v[i], b = p.v[i + 1 == count ? 0 : i + 1];
        lo = min(lo, a);
        hi = max(hi, a);
        twice_area += a.x * b.y - b.x * a.y;
    }
    const float2 size = hi - lo;
    return max(size.x, size.y) > 0.0f ? 0.5f * abs(twice_area) / max(size.x, size.y) : 0.0f;
}

static inline int remove_zero_edges(thread Polygon& loop, int count, float distance) {
    if (count < 2) {
        return 0;
    }
    int w = 0;
    for (int r = 1; r < count; r++) {
        const float2 d = loop.v[r] - loop.v[w];
        if (dot(d, d) > distance * distance) {
            w++;
            loop.v[w] = loop.v[r];
        }
    }
    int n = w + 1;
    if (w > 0) {
        const float2 d = loop.v[w] - loop.v[0];
        if (dot(d, d) < distance * distance) {
            n = w;
        }
    }
    return n < 2 ? 0 : n;
}

// Four vertices spanning the polygon: the diameter's ends and the farthest point on each side.
static inline int4 rotating_calipers(thread Polygon& h, int n) {
    int p1 = 0, p3 = 1;
    const float2 d0 = h.v[0] - h.v[1];
    float md = dot(d0, d0);
    const float te = 1e-3f;
    int j = 1;
    for (int i = 0; i < n; i++) {
        const float2 hi = h.v[i], hi1 = h.v[(i + 1) % n];
        for (int g = 0; g < 16; g++) {
            if (signed_area(hi, hi1, h.v[(j + 1) % n]) > signed_area(hi, hi1, h.v[j])) {
                j = (j + 1) % n;
            } else {
                break;
            }
        }
        const float2 hj = h.v[j];
        const float2 a = hi - hj;
        if (dot(a, a) > md * (1.0f + te)) {
            md = dot(a, a);
            p1 = i;
            p3 = j;
        }
        const float2 b = hi1 - hj;
        if (dot(b, b) > md * (1.0f + te)) {
            md = dot(b, b);
            p1 = (i + 1) % n;
            p3 = j;
        }
    }
    int p2 = 0, p4 = 0;
    float m1 = 0, m2 = 0;
    const float2 q1 = h.v[p1], q3 = h.v[p3];
    for (int i = 0; i < n; i++) {
        const float ar = signed_area(q1, q3, h.v[i]);
        if (ar > m1 * (1.0f + te)) {
            m1 = ar;
            p2 = i;
        } else if (-ar > m2 * (1.0f + te)) {
            m2 = -ar;
            p4 = i;
        }
    }
    return int4(p1, p2, p3, p4);
}

static inline Basis tangent_basis(float3 n) {
    if (n.z < 0) {
        const float a = 1.0f / (1.0f - n.z), b = n.x * n.y * a;
        return Basis{float3(1.0f - n.x * n.x * a, -b, n.x), float3(b, n.y * n.y * a - 1.0f, -n.y)};
    }
    const float a = 1.0f / (1.0f + n.z), b = -n.x * n.y * a;
    return Basis{float3(1.0f - n.x * n.x * a, b, -n.x), float3(b, 1.0f - n.y * n.y * a, -n.y)};
}

static inline Tracker track(Tracker t, float3 x, uint index, bool check) {
    Tracker o = t;
    if (index == 0u) {
        o.first = x;
        o.area2 = 0;
        o.normal = float3(0);
        o.nonplanar = false;
    } else if (index == 1u) {
        o.last = x;
    } else {
        if (check && o.area2 > 0) {
            const float off = dot(o.normal, x - o.first);
            if (off * off > manifold_epsilon * manifold_epsilon * o.area2) {
                o.nonplanar = true;
            }
        }
        const float3 c = cross(o.last - o.first, x - o.first);
        const float a2 = dot(c, c);
        if (a2 > o.area2) {
            o.area2 = a2;
            o.normal = c;
        }
        o.last = x;
    }
    return o;
}
static inline bool on_tracked_plane(Tracker t, float3 x) {
    const float off = dot(t.normal, x - t.first);
    return !t.nonplanar && off * off <= manifold_epsilon * manifold_epsilon * t.area2;
}
static inline float3 line_plane_normal(float3 dir, float3 reference) {
    const float3 nn = cross(cross(dir, reference), dir);
    const float l = length(nn);
    return l > 1e-12f ? nn * (1.0f / l) : reference;
}
static inline PlanePair feature_planes(Tracker ta, float3 pa, Tracker tb, float3 pb, float3 n) {
    Plane A{0, float3(0)}, B{0, float3(0)};
    if (ta.area2 == 0 && tb.area2 == 0) {
        A.n = line_plane_normal(ta.last - ta.first, n);
        A.d = -dot(0.5f * (ta.first + ta.last), A.n);
        B.n = line_plane_normal(tb.last - tb.first, n);
        B.d = -dot(0.5f * (tb.first + tb.last), B.n);
        return PlanePair{A, B};
    }
    if (ta.area2 > 0) {
        A.n = ta.normal * (1.0f / sqrt(max(1e-12f, ta.area2)));
        A.d = -dot(pa, A.n);
    }
    if (tb.area2 > 0) {
        B.n = tb.normal * (1.0f / sqrt(max(1e-12f, tb.area2)));
        B.d = -dot(pb, B.n);
    }
    if (ta.area2 == 0) {
        A.n = line_plane_normal(ta.last - ta.first, B.n);
        A.d = -dot(0.5f * (ta.first + ta.last), A.n);
    }
    if (tb.area2 == 0) {
        B.n = line_plane_normal(tb.last - tb.first, A.n);
        B.d = -dot(0.5f * (tb.first + tb.last), B.n);
    }
    return PlanePair{A, B};
}
static inline float3 project_along(Plane plane, float3 x, float3 n) {
    const float den = dot(n, plane.n);
    if (abs(den) < 1e-12f) {
        return x;
    }
    return x + n * (-(dot(x, plane.n) + plane.d) / den);
}
// A projected sample on an edge belongs to the face within Newton's length tolerance.
static inline bool contact_polygon_contains(thread const Polygon& polygon, int count, float2 point) {
    if (count < 3) return false;
    float side = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float2 start = polygon.v[i];
        const float2 edge = polygon.v[(i + 1 == count) ? 0 : i + 1] - start;
        const float2 offset = point - start;
        const float cross2 = edge.x * offset.y - edge.y * offset.x;
        if (cross2 * cross2 > manifold_epsilon * manifold_epsilon * dot(edge, edge)) {
            if (side == 0.0f) side = sign(cross2);
            else if (side * cross2 < 0.0f) return false;
        }
    }
    return true;
}

// Newton's sampled vertex–face case. Each retained point projects onto a verified flat
// supporting face. The caller adds the deepest witness separately and applies the contact gap.
static inline uint vertex_face_contacts(thread Manifold& out, bool face_on_b, Plane face, float3 n,
                                        float3 deepest, thread const float3* samples,
                                        thread const Polygon& vertices, int sample_count,
                                        thread const Polygon& polygon, int face_count) {
    float depths[5];
    int shallowest = 0, candidates = 0;
    for (int i = 0; i < sample_count; ++i) {
        depths[i] = 1e30f;
        const float3 delta = samples[i] - deepest;
        if (dot(delta, delta) <= manifold_epsilon * manifold_epsilon ||
            !contact_polygon_contains(polygon, face_count, vertices.v[i])) continue;
        const float3 on_face = project_along(face, samples[i], n);
        const float distance = dot(on_face - samples[i], n);
        depths[i] = face_on_b ? distance : -distance;
        if (candidates == 0 || depths[i] > depths[shallowest]) shallowest = i;
        ++candidates;
    }
    if (candidates > 4) depths[shallowest] = 1e30f;
    uint count = 0;
    for (int i = 0; i < sample_count; ++i) {
        if (depths[i] >= 1e30f) continue;
        out.point[count] = 0.5f * (samples[i] + project_along(face, samples[i], n));
        out.depth[count++] = depths[i];
    }
    return count;
}


} // namespace npm

// Support of a polyhedron relative to origin o.
inline float3 npmSupport(thread const NPCShape& shape, float3 d, float3 o, device const uint2* ranges,
                         device const float4* vertices) {
    return npcShapeSupport(shape, d, ranges, vertices).point - o;
}
inline bool npmPlaneSupports(thread const NPCShape& shape, float3 dir, float d, float3 o, device const uint2* ranges,
                             device const float4* vertices) {
    const float off = dot(dir, npmSupport(shape, dir, o, ranges, vertices)) + d;
    return off * off <= npm::manifold_epsilon * npm::manifold_epsilon * dot(dir, dir);
}

// Contacts of polyhedra a and b (box or hull) from witnesses wa on a and wb on b and the unit
// normal n from a to b, with Newton's generic manifold. Contacts farther apart than detect along
// n are dropped. Returns the count (at most five).
inline int npSupportManifold(thread const NPCShape& a, thread const NPCShape& b, float3 wa, float3 wb, float3 n,
                             float detect, device const uint2* ranges, device const float4* vertices,
                             thread NPCManifoldContact* contacts) {
    using namespace npm;
    // Work relative to the witness midpoint, as main works in A's frame, for precision.
    const float3 o = 0.5f * (wa + wb);
    wa -= o;
    wb -= o;
    Manifold out = {};
    const Basis tb = tangent_basis(n);
    Polygon A = {}, B = {};
    float3 points_a[5], points_b[5];
    int ac = 0, bc = 0;
    Tracker ta{float3(0), float3(0), float3(0), 0, false};
    Tracker tbk = ta;
    for (uint e = 0; e < 5u; e++) {
        const float2 cs = pentagon[e] * sin_tilt;
        const float3 d = n * cos_tilt + cs.x * tb.u + cs.y * tb.v;
        const float3 x = npmSupport(a, d, o, ranges, vertices);
        if (add_distinct(A, ac, float2(dot(tb.u, x), dot(tb.v, x)))) {
            points_a[ac] = x;
            ac++;
            ta = track(ta, x, uint(ac - 1), true);
        }
        const float3 y = npmSupport(b, -d, o, ranges, vertices);
        if (add_distinct(B, bc, float2(dot(tb.u, y), dot(tb.v, y)))) {
            points_b[bc] = y;
            bc++;
            tbk = track(tbk, y, uint(bc - 1), true);
        }
    }
    uint count = 0u;
    float ndot = 0;
    const bool flat_a = on_tracked_plane(ta, wa);
    const bool flat_b = on_tracked_plane(tbk, wb);
    if (flat_a != flat_b) {
        // A tessellated surface can span several planes while resting against one flat face.
        const bool face_b = flat_b;
        const Tracker face = face_b ? tbk : ta;
        if (face.area2 > 0.0f) {
            const float3 fn = face.normal * rsqrt(face.area2);
            const float fd = -dot(face_b ? wb : wa, fn);
            const bool flip = face_b ? dot(fn, n) > 0 : dot(fn, n) < 0;
            const float3 dir = flip ? -fn : fn;
            const float d = flip ? -fd : fd;
            if (fabs(dot(fn, n)) >= cos_tilt && npmPlaneSupports(face_b ? b : a, dir, d, o, ranges, vertices)) {
                count = vertex_face_contacts(out, face_b, Plane{fd, fn}, n, face_b ? wa : wb,
                                             face_b ? points_a : points_b, face_b ? A : B, face_b ? ac : bc,
                                             face_b ? B : A, face_b ? bc : ac);
            }
        }
    } else if (ac >= 2 && bc >= 2 && flat_a && flat_b) {
        const PlanePair pr = feature_planes(ta, wa, tbk, wb, n);
        bool ok = fabs(dot(n, pr.a.n)) >= cos_tilt && fabs(dot(n, pr.b.n)) >= cos_tilt;
        if (ok && (ta.area2 == 0 || dot(cross(n, pr.a.n), cross(n, pr.a.n)) > 0)) {
            const bool flip = dot(pr.a.n, n) < 0;
            ok = npmPlaneSupports(a, flip ? -pr.a.n : pr.a.n, flip ? -pr.a.d : pr.a.d, o, ranges, vertices);
        }
        if (ok && (tbk.area2 == 0 || dot(cross(n, pr.b.n), cross(n, pr.b.n)) > 0)) {
            const bool flip = dot(pr.b.n, n) > 0;
            ok = npmPlaneSupports(b, flip ? -pr.b.n : pr.b.n, flip ? -pr.b.d : pr.b.d, o, ranges, vertices);
        }
        if (ok) {
            ndot = fabs(dot(pr.a.n, pr.b.n));
            // Limit merging by the original feature widths before clipping overwrites B.
            const float merge = clamp(0.5f * min(sampled_polygon_width(A, ac), sampled_polygon_width(B, bc)),
                                      manifold_epsilon, 0.0031622776601683794f);
            int lc = remove_zero_edges(B, clip_polygons(A, ac, B, bc), merge);
            if (lc > 1) {
                int4 idx = int4(0, 1, 2, 3);
                if (lc > 4) {
                    idx = rotating_calipers(B, lc);
                    lc = 4;
                }
                for (int i = 0; i < lc; i++) {
                    const float2 q = B.v[idx[i]];
                    const float3 pl = q.x * tb.u + q.y * tb.v;
                    const float3 pa = project_along(pr.a, pl, n), pb = project_along(pr.b, pl, n);
                    out.point[count] = 0.5f * (pa + pb);
                    out.depth[count] = dot(pb - pa, n);
                    count++;
                }
            } else {
                ndot = 0;
            }
        }
    }
    if (ndot < cos_deep || count == 0u) {
        out.point[count] = 0.5f * (wa + wb);
        out.depth[count] = dot(wb - wa, n);
        count++;
    }
    int kept = 0;
    for (uint i = 0u; i < count; i++) {
        if (out.depth[i] > detect) continue;
        const float3 p = out.point[i] + o;
        const float halfDepth = 0.5f * out.depth[i];
        contacts[kept].pointA = p - n * halfDepth;
        contacts[kept].pointB = p + n * halfDepth;
        // Keyed by sample, as main keys its manifold points.
        contacts[kept].features = uint2(NPC_FEATURE_CLIPPED | 0x0E00000u | i, NPC_FEATURE_CLIPPED | 0x0E00000u | i);
        kept++;
    }
    return kept;
}
