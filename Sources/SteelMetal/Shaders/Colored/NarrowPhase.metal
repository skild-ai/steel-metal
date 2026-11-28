// The narrow phase: the contacts of every candidate pair. A threadgroup of 32 threads (one SIMD
// group) works on one pair at a time: the lanes share the scans over faces, edges and vertices, and
// lane 0 writes the contacts. A contact kept here is a candidate for the frame (ContactRefresh.metal).
// The routines follow Newton's collision pipeline, so contacts match Newton's.
//
// Hulls live in the static tables: a hull record in scene_u is (first vertex, vertex count, first
// face, face count); faces are planes in scene_f plus a vertex loop in scene_u; edges carry their
// two vertices and two faces.
// A contact written to `raw` is five float4:
//   0: point (midway between the surfaces), signed distance
//   1: normal from body a to body b, friction coefficient
//   2: packed body pair, shape a, shape b, feature
//   3: restitution, torsional friction, rolling friction, torsion radius
//   4: compliance stiffness, compliance damping, reduction group of a, of b
// and one float4 at MAXC * 5 holding the two shapes' own friction coefficients.

constant uint lanes = 32u;

// Newton geometry types.
constant uint geometry_plane = 1u;
constant uint geometry_sphere = 3u;
constant uint geometry_capsule = 4u;
constant uint geometry_ellipsoid = 5u;
constant uint geometry_cylinder = 6u;
constant uint geometry_box = 7u;
constant uint geometry_cone = 9u;
constant uint geometry_convex = 10u;
constant uint geometry_mesh_sdf = 11u;

// Tolerances of Newton's manifold builder (geometry/multicontact.py).
constant float manifold_epsilon = 1e-5f;
constant float cos_tilt = 0.9993908270190958f; // 2 degrees
constant float sin_tilt = 0.03489949670250097f;
constant float cos_deep = 0.9999984769132877f; // 0.1 degrees
constant float witness_tolerance = 1e-3f;
constant float sat_tie = 1e-5f;
constant float2 pentagon[5] = {float2(1.0f, 0.0f), float2(0.30901699437494745f, 0.9510565162951535f),
                               float2(-0.8090169943749473f, 0.5877852522924732f),
                               float2(-0.8090169943749476f, -0.587785252292473f),
                               float2(0.30901699437494723f, -0.9510565162951536f)};

struct FaceQuery {
    float separation;
    uint face;
};
struct EdgeQuery {
    float separation;
    float3 axis, a0, a1, b0, b1;
    uint id;
};
// Closest points of a segment and a hull: kind 0 on a face interior, 1 on an edge.
struct SegmentQuery {
    float distance2;
    float3 on_segment, on_hull;
    uint face;
    uint kind;
};
struct PointPair {
    float3 a, b;
};
// Distance, contact point and normal of two spheres.
struct SphereContact {
    float4 point;
    float3 normal;
};
struct Geometry {
    uint type;
    float3 scale;
    uint hull;
};
#if HAS_CURVED
inline bool is_curved(uint t) {
    return t == geometry_cylinder || t == geometry_cone || t == geometry_ellipsoid;
}

inline uint curved_kind(uint t) {
    return t == geometry_cylinder ? SHAPE_CYLINDER : (t == geometry_cone ? SHAPE_CONE : SHAPE_ELLIPSOID);
}

// NPC hull ranges are uint2. Each four-word colored hull header begins with (first vertex, count).
inline NPCShape query_shape(Geometry g, float3 position, float4 rotation) {
    NPCShape s;
    s.collider = 2u * g.hull;
    s.center = position;
    s.rotation = rotation;
    s.kind = is_curved(g.type) ? curved_kind(g.type) : SHAPE_HULL;
    float3 dims = g.scale;
    if (g.type == geometry_sphere) { s.kind = SHAPE_SPHERE; dims = float3(2 * g.scale.x); }
    if (g.type == geometry_box) { s.kind = SHAPE_BOX; dims = 2 * g.scale; }
    if (g.type == geometry_capsule) { s.kind = SHAPE_CAPSULE; dims = float3(2 * g.scale.y, g.scale.x, 0); }
    s.dimensions = float4(dims, length(dims));
    return s;
}
#endif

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
struct ManifoldJob {
    bool pending;
    uint shape_a, shape_b;
    Geometry a, b;
    float3 position;
    float4 orientation;
    float4 relative_rotation;
    float3 relative_position;
    float3 witness_a, witness_b, normal;
    float threshold;
};

static inline PointPair closest_on_segments(float3 a0, float3 a1, float3 b0, float3 b1) {
    const float3 d1 = a1 - a0, d2 = b1 - b0, r = a0 - b0;
    const float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    float s = 0, t = 0;
    if (a <= 1e-12f && e <= 1e-12f) {
        return PointPair{a0, b0};
    }
    if (a <= 1e-12f) {
        t = clamp(f / e, 0.0f, 1.0f);
    } else {
        const float c = dot(d1, r);
        if (e <= 1e-12f) {
            s = clamp(-c / a, 0.0f, 1.0f);
        } else {
            const float b = dot(d1, d2), den = a * e - b * b;
            if (den > 1e-12f) {
                s = clamp((b * f - c * e) / den, 0.0f, 1.0f);
            }
            t = (b * s + f) / e;
            if (t < 0) {
                t = 0;
                s = clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1) {
                t = 1;
                s = clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    return PointPair{a0 + d1 * s, b0 + d2 * t};
}

// Newton's collide_sphere_sphere on centres p1, p2.
static inline SphereContact sphere_sphere(float3 p1, float r1, float3 p2, float r2) {
    const float3 dv = p2 - p1;
    const float l = length(dv);
    const float3 n = l == 0 ? float3(1, 0, 0) : dv / l;
    const float d = l - (r1 + r2);
    return SphereContact{float4(p1 + n * (r1 + 0.5f * d), d), n};
}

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

static inline bool is_planar(Geometry g) {
    return g.type == geometry_box || g.type == geometry_convex;
}
static inline bool is_discrete(uint type) {
    return type == geometry_box || type == geometry_convex || type == geometry_plane;
}

// The narrow phase of one pair, as seen by one of its 32 lanes.
#if MESH_SDF_PASS
// Edge minimization has longer tiles than field sampling at the same width.
constant uint meshFittedTiles = 2u * MESH_WORK_TILES;
#endif

// The host schedules fresh collision work every substep when slack is nonzero.
inline float mesh_detection_interval(float dt, float frameDt, float detectionSlack) {
    return detectionSlack != 0.f ? dt : frameDt;
}

struct NarrowPhase {
    const device float4* scene_f;
    const device uint* scene_u;
    const device float4* poses;
    const device float4* twists;
    constant StepParams& params;
    const device uint2* pairs;
    device atomic_uint* counters;
    device float4* raw;
    bool one_simd;
    bool accepts_pick;
    // Shared by the pair's lanes.
    threadgroup float* lane_value;
    threadgroup uint* lane_index;
    threadgroup float2& shared_best;
    threadgroup EdgeQuery& shared_edge;
    threadgroup uint& shared_flag;
    threadgroup SegmentQuery& shared_segment;
    // The generic manifold is built once, at the end, from whichever path queued it.
    ManifoldJob job;

    // Hull tables.
    float3 hull_vertex(uint hull, uint i) const { return scene_f[SF_VERTS + scene_u[SU_HULL + hull * 4u] + i].xyz; }
    uint vertex_count(uint hull) const { return scene_u[SU_HULL + hull * 4u + 1u]; }
    uint first_face(uint hull) const { return scene_u[SU_HULL + hull * 4u + 2u]; }
    uint face_count(uint hull) const { return scene_u[SU_HULL + hull * 4u + 3u]; }
    float4 face_plane(uint face) const { return scene_f[SF_FPLANE + face]; }
    uint loop_start(uint face) const { return scene_u[SU_FACE + face * 2u]; }
    uint loop_count(uint face) const { return scene_u[SU_FACE + face * 2u + 1u]; }
    uint loop_vertex(uint k) const { return scene_u[SU_FV + k]; }
    uint edge_count(uint hull) const { return scene_u[SU_HEDGE + hull * 2u + 1u]; }
    // Edge k of a hull: vertices v0 < v1 and its two faces.
    uint4 edge(uint hull, uint k) const {
        const uint o = SU_EDGE + (scene_u[SU_HEDGE + hull * 2u] + k) * 4u;
        return uint4(scene_u[o], scene_u[o + 1u], scene_u[o + 2u], scene_u[o + 3u]);
    }
    float3 hull_centre(uint hull) const { return scene_f[SF_HAABB + hull * 2u].xyz; }
    float3 hull_half(uint hull) const { return scene_f[SF_HAABB + hull * 2u + 1u].xyz; }

    // Shape records.
    float4 shape_field(uint shape, uint k) const { return scene_f[SF_SHAPE + shape * 7u + k]; }
    // Kind (0 hull, 1 sphere, 2 capsule, 4 plane), radius, half height.
    float4 primitive(uint shape) const { return shape_field(shape, 3u); }
    uint geometry_type(uint shape) const { return uint(shape_field(shape, 6u).x); }
    // Newton type and scale; spheres and capsules use Newton's 1e-4 Minkowski core.
    Geometry geometry(uint shape) const {
        const float4 g = shape_field(shape, 6u);
        Geometry r{uint(g.x), g.yzw, uint(shape_field(shape, 0u).y)};
        if (r.type == geometry_sphere || r.type == geometry_capsule) {
            r.scale.x = 1e-4f;
        }
        return r;
    }

    // The largest, over this lane's faces of A, of the least distance of B's vertices to the face.
    // B is given in A's frame by (rotation, translation).
    FaceQuery face_query(uint ha, uint hb, float4 rotation, float3 translation, uint lane) const {
        FaceQuery best{-1e30f, 0u};
        const uint fo = first_face(ha), nf = face_count(ha), nv = vertex_count(hb);
        for (uint f = lane; f < nf; f += lanes) {
            const float4 plane = face_plane(fo + f);
            const float3 nb = rotate_inverse(rotation, plane.xyz);
            float m = 1e30f;
            for (uint v = 0; v < nv; v++) {
                m = min(m, dot(nb, hull_vertex(hb, v)));
            }
            const float s = m + dot(plane.xyz, translation) - plane.w;
            if (s > best.separation) {
                best = FaceQuery{s, f};
            }
        }
        return best;
    }
    float support_min(uint hull, float3 n) const {
        float m = 1e30f;
        for (uint v = 0; v < vertex_count(hull); v++) {
            m = min(m, dot(n, hull_vertex(hull, v)));
        }
        return m;
    }
    float support_max(uint hull, float3 n) const {
        float m = -1e30f;
        for (uint v = 0; v < vertex_count(hull); v++) {
            m = max(m, dot(n, hull_vertex(hull, v)));
        }
        return m;
    }

    // Edge-edge axes in A's frame, over this lane's edge pairs.
    EdgeQuery edge_query(uint ha, uint hb, float4 rotation, float3 translation, uint lane) const {
        EdgeQuery best{-1e30f, float3(0), float3(0), float3(0), float3(0), float3(0), 0u};
        const uint foa = first_face(ha), fob = first_face(hb);
        const float3 centre_a = hull_centre(ha);
        const float3 centre_b = rotate(rotation, hull_centre(hb)) + translation;
        const uint nea = edge_count(ha), neb = edge_count(hb);
        for (uint k = lane; k < nea * neb; k += lanes) {
            const uint4 ea = edge(ha, k / neb), eb = edge(hb, k % neb);
            // Gauss map: only edge pairs whose normal arcs cross build a face of the Minkowski
            // difference (Gregorius); the margin keeps the near-boundary pairs the exact support
            // test below may accept.
            const float3 a = face_plane(foa + ea.z).xyz, b = face_plane(foa + ea.w).xyz;
            const float3 c = -rotate(rotation, face_plane(fob + eb.z).xyz),
                         d = -rotate(rotation, face_plane(fob + eb.w).xyz);
            const float3 bxa = cross(b, a), dxc = cross(d, c);
            const float cba = dot(c, bxa), dba = dot(d, bxa), adc = dot(a, dxc), bdc = dot(b, dxc);
            if (cba * dba > 1e-3f || adc * bdc > 1e-3f || cba * bdc < -1e-3f) {
                continue;
            }
            const uint va0 = ea.x, va1 = ea.y, vb0 = eb.x, vb1 = eb.y;
            const float3 a0 = hull_vertex(ha, va0), a1 = hull_vertex(ha, va1);
            const float3 da = a1 - a0;
            const float3 b0 = rotate(rotation, hull_vertex(hb, vb0)) + translation,
                         b1 = rotate(rotation, hull_vertex(hb, vb1)) + translation;
            float3 axis = cross(da, b1 - b0);
            const float l = length(axis);
            if (l < 1e-6f * length(da) * length(b1 - b0)) {
                continue;
            }
            axis = axis / l;
            if (dot(axis, centre_b - centre_a) < 0) {
                axis = -axis;
            }
            const float amax = support_max(ha, axis),
                        bmin = dot(axis, translation) + support_min(hb, rotate_inverse(rotation, axis));
            const float s = bmin - amax;
            // Only the edges that are the supports along the axis: parallel edges share the axis
            // and separation, and the closest points of a non-supporting pair land on the wrong edges.
            const float tol = 1e-4f + 1e-3f * (length(da) + length(b1 - b0));
            if (dot(axis, a0) < amax - tol || dot(axis, a1) < amax - tol || dot(axis, b0) > bmin + tol
                || dot(axis, b1) > bmin + tol) {
                continue;
            }
            if (s > best.separation) {
                best = EdgeQuery{s, axis, a0, a1, b0, b1, (va0 << 24) ^ (va1 << 16) ^ (vb0 << 8) ^ vb1};
            }
        }
        return best;
    }

    // The velocity of the point of a body that is at world position p.
    float3 point_velocity(int body, float3 p) const {
        if (body < 0) {
            return float3(0);
        }
        return twists[uint(body) * 2u].xyz
               + cross(twists[uint(body) * 2u + 1u].xyz, p - poses[P_BODY + uint(body) * 2u].xyz);
    }

    // Append one contact of shapes a and b: point p, normal n from a to b, distance phi.
    void emit(uint sa, uint sb, float3 p, float3 n, float phi, uint key) {
        const int ba = int(shape_field(sa, 0u).x);
        const int bb = int(shape_field(sb, 0u).x);
        const Bodies bodies{scene_f};
        const float ma_surface = shape_field(sa, 1u).w, mb_surface = shape_field(sb, 1u).w;
        phi -= ma_surface + mb_surface;
        p += (0.5f * (ma_surface - mb_surface)) * n;
        // A candidate (ContactRefresh.metal): within the shapes' gaps, or closing fast enough at
        // the contact point to get there before the next detection. Half a frame of free fall
        // covers a pair that starts closing from rest.
        const float gap = min(shape_field(sa, 0u).w + shape_field(sb, 0u).w, params.contact_gap);
        const float closing = dot(n, point_velocity(ba, p) - point_velocity(bb, p));
#if HAS_PREDICT_CONTACTS
        const float candidateGap = min(params.contact_gap, max(gap, min(F_PREDICT_CAP, max(0.0f,closing)*params.frame_dt)));
        if (phi > candidateGap) return;
        const float impact = phi > gap ? max(0.0f, params.frame_dt-phi/closing) : -1.0f;
#else
        const float reach = max(closing, 0.0f) * params.frame_dt
                            + 0.5f * max(length(world_gravity(params, poses, scene_f, ba)), length(world_gravity(params, poses, scene_f, bb))) * params.frame_dt * params.frame_dt;
        if (phi > gap + reach) {
            return;
        }
        const float candidateGap = gap, impact = 0;
#endif
#if GLOBAL_CONTACT_WORLDS
        const uint domain_a = scene_u[SU_CONTACT_WORLD + sa], domain_b = scene_u[SU_CONTACT_WORLD + sb];
        const uint low = min(domain_a >> 1, domain_b >> 1), high = max(domain_a >> 1, domain_b >> 1);
        const bool responds = (domain_a != 0u && !bodies.is_fixed(ba)) || (domain_b != 0u && !bodies.is_fixed(bb));
        if (low == 1u && high > 2u && responds) {
            if (phi <= params.contact_gap) {
                store(&counters[16u + high - 2u], 1u);
                store(&counters[16u + GLOBAL_CONTACT_WORLDS], 1u);
            }
            return;
        }
#endif
        // Pair materials by Steel's friction_combine (mu, torsional, rolling) and restitution_combine.
        const float4 ma = shape_field(sa, 4u), mb = shape_field(sb, 4u);
        const float mu = steel_combine(shape_field(sa, 0u).z, shape_field(sb, 0u).z, FRICTION_COMBINE);
        // Angular coefficients: articulated contacts combine them when the scene enables torsional
        // and rolling friction; free-body contacts take the larger of the shapes' condim >= 4 (spin)
        // and 6 (rolling) values.
        const bool articulated = (ba >= 0 && bodies.kind(ba) >= 2u) || (bb >= 0 && bodies.kind(bb) >= 2u);
        float torsional = 0, rolling = 0;
        if (articulated) {
            if (ANG_ART == 1u) {
                torsional = steel_combine(ma.y, mb.y, FRICTION_COMBINE);
                rolling = steel_combine(ma.z, mb.z, FRICTION_COMBINE);
            }
        } else {
            torsional = max(ma.w >= 4.0f ? ma.y : 0.0f, mb.w >= 4.0f ? mb.y : 0.0f);
            rolling = max(ma.w >= 6.0f ? ma.z : 0.0f, mb.w >= 6.0f ? mb.z : 0.0f);
            if (F_FR_MUT >= 0.0f) {
                torsional = F_FR_MUT;
            }
            if (F_FR_MUR >= 0.0f) {
                rolling = F_FR_MUR;
            }
        }
        // Contact torsion radius (articulated contacts only): the larger of the two shapes'.
        const float torsion_radius = articulated ? max(shape_field(sa, 3u).w, shape_field(sb, 3u).w) : 0.0f;
        const float3 material =
            float3(steel_combine(clamp(ma.x, 0.0f, 1.0f), clamp(mb.x, 0.0f, 1.0f), RESTITUTION_COMBINE), torsional, rolling);
        int a = ba, b = bb;
        float3 normal = n;
        float2 shape_mu = float2(shape_field(sa, 0u).z, shape_field(sb, 0u).z);
        if (a > b) {
            a = bb;
            b = ba;
            normal = -n;
            shape_mu = shape_mu.yx;
        }
        const uint k = fetch_add(&counters[1], 1u);
        if (k >= MAXC) {
            return;
        }
        raw[MAXC * 5u + k] = float4(shape_mu, candidateGap, impact);
        raw[k * 5u] = float4(p, phi);
        raw[k * 5u + 1u] = float4(normal, mu);
        raw[k * 5u + 2u] = as_type<float4>(ManifoldContactIDs::make(a, b, sa, sb, key).words);
        raw[k * 5u + 3u] = float4(material, torsion_radius);
        // Contact compliance: the shapes' stiffnesses in series, dampings summed.
        const float ka = shape_field(sa, 5u).x, kb = shape_field(sb, 5u).x;
        const float kc = (ka > 0 && kb > 0) ? ka * kb / (ka + kb) : 0.0f;
        // Reduction groups of the two shapes (body-pair contact reduction).
        float ga = shape_field(sa, 5u).z, gb = shape_field(sb, 5u).z;
        if (ba > bb) {
            const float t = ga;
            ga = gb;
            gb = t;
        }
        raw[k * 5u + 4u] = float4(kc, shape_field(sa, 5u).y + shape_field(sb, 5u).y, ga, gb);
    }

    // Hull support point along d (hull frame), computed across the SIMD group.
    float3 support_lanes(uint hull, float3 d, uint lane) const {
        float best = -1e30f;
        float3 point = float3(0);
        for (uint v = lane; v < vertex_count(hull); v += lanes) {
            const float3 x = hull_vertex(hull, v);
            const float s = dot(d, x);
            if (s > best) {
                best = s;
                point = x;
            }
        }
        const float m = simd_max(best);
        const uint winner = simd_min(best == m ? lane : 0xffffffffu);
        return simd_shuffle(point, ushort(winner));
    }
    // Support of (B + sphere r) - (A + sphere r) along d, in A's frame.
    float3
    support_difference(uint ha, uint hb, float4 rotation, float3 translation, float r, float3 d, uint lane) const {
        const float3 sb = rotate(rotation, support_lanes(hb, rotate_inverse(rotation, d), lane)) + translation;
        const float3 sa = support_lanes(ha, -d, lane);
        return sb - sa + (2.0f * r) * normalize(d);
    }
    // Minkowski portal refinement (XenoCollide) on the shapes inflated by r. Returns the outward
    // Minkowski normal and the inflated depth; w < 0 when the inflated shapes miss.
    float4 portal_refinement(uint ha, uint hb, float4 rotation, float3 translation, float r, uint lane) const {
        const float4 none = float4(0, 0, 1, -1);
        float3 v0 = rotate(rotation, hull_centre(hb)) + translation - hull_centre(ha);
        if (dot(v0, v0) < 1e-14f) {
            v0 = float3(1e-5f, 0, 0);
        }
        float3 n = -v0;
        float3 v1 = support_difference(ha, hb, rotation, translation, r, n, lane);
        if (dot(v1, n) <= 0) {
            return none;
        }
        n = cross(v1, v0);
        if (dot(n, n) < 1e-14f) {
            const float3 nn = normalize(v1 - v0);
            return float4(nn, dot(v1, nn));
        }
        float3 v2 = support_difference(ha, hb, rotation, translation, r, n, lane);
        if (dot(v2, n) <= 0) {
            return none;
        }
        n = cross(v1 - v0, v2 - v0);
        if (dot(n, v0) > 0) {
            const float3 tmp = v1;
            v1 = v2;
            v2 = tmp;
            n = -n;
        }
        float3 v3 = float3(0);
        bool found = false;
        for (uint i = 0; i < 32u; i++) {
            v3 = support_difference(ha, hb, rotation, translation, r, n, lane);
            if (dot(v3, n) <= 0) {
                return none;
            }
            if (dot(cross(v1, v3), v0) < 0) {
                v2 = v3;
                n = cross(v1 - v0, v3 - v0);
                continue;
            }
            if (dot(cross(v3, v2), v0) < 0) {
                v1 = v3;
                n = cross(v3 - v0, v2 - v0);
                continue;
            }
            found = true;
            break;
        }
        if (!found) {
            return none;
        }
        for (uint i = 0; i < 32u; i++) {
            n = cross(v2 - v1, v3 - v1);
            const float ln = length(n);
            if (ln < 1e-12f) {
                break;
            }
            n = n / ln;
            if (dot(n, v1 - v0) < 0) {
                n = -n;
            }
            const float3 v4 = support_difference(ha, hb, rotation, translation, r, n, lane);
            const float d1 = dot(n, v1);
            if (dot(v4, n) - d1 < 1e-6f || i == 31u) {
                if (d1 < 0) {
                    return none;
                }
                return float4(n, d1);
            }
            if (dot(v4, n) < 0) {
                return none;
            }
            const float3 c = cross(v4, v0);
            if (dot(v1, c) > 0) {
                if (dot(v2, c) > 0) {
                    v1 = v4;
                } else {
                    v3 = v4;
                }
            } else {
                if (dot(v3, c) > 0) {
                    v2 = v4;
                } else {
                    v1 = v4;
                }
            }
        }
        const float d1 = dot(n, v1);
        if (d1 < 0) {
            return none;
        }
        return float4(n, d1);
    }

    // Sphere and capsule pairs (sphere first). A shared capsule contact line can support both ends.
    void primitive_pair(uint sa, uint sb, float3 pa, float4 qa, float3 pb, float4 qb, float threshold) {
        const float4 A = shape_field(sa, 6u), B = shape_field(sb, 6u);
        const float3 ua = rotate(qa, float3(0, 0, A.z)), ub = rotate(qb, float3(0, 0, B.z));
        const uint base = hash(sa * 7919u + sb * 104729u);
        SphereContact c[2] = {};
        uint count = 1u;
        if (uint(A.x) == geometry_sphere) {
            const float3 a = pb - ub, ab = (pb + ub) - a;
            c[0] = sphere_sphere(pa, A.y, a + clamp(dot(pa - a, ab) / (dot(ab, ab) + 1e-6f), 0.0f, 1.0f) * ab, B.y);
        } else {
            const float3 dif = pa - pb;
            const float ma = dot(ua, ua), mb = -dot(ua, ub), mc = dot(ub, ub);
            const float u = -dot(ua, dif), v = dot(ub, dif);
            const float det = ma * mc - mb * mb;
            // When there is a contact line, sample the overlapping capsule axes at both ends.
            // Keep the exact closest pair for skew or end-to-end geometry.
            if (ma > 0.0f && mc > 0.0f && mb * mb > 0.96f * ma * mc) {
                const float3 axis = ua * rsqrt(ma);
                const float ha = sqrt(ma), hb = abs(dot(ub, axis));
                const float offset = dot(pb - pa, axis);
                const float lo = max(-ha, offset - hb), hi = min(ha, offset + hb);
                if (hi - lo > 1e-5f) {
                    const float3 a0 = pa + lo * axis, a1 = pa + hi * axis;
                    const float3 b0 = pb + ub * clamp((lo - offset) / dot(ub, axis), -1.0f, 1.0f);
                    const float3 b1 = pb + ub * clamp((hi - offset) / dot(ub, axis), -1.0f, 1.0f);
                    const SphereContact c0 = sphere_sphere(a0, A.y, b0, B.y);
                    const SphereContact c1 = sphere_sphere(a1, A.y, b1, B.y);
                    const float gap = shape_field(sa, 0u).w + shape_field(sb, 0u).w;
                    if (max(c0.point.w, c1.point.w) <= min(gap, threshold) && dot(c0.normal, c1.normal) >= 0.995f) {
                        emit(sa, sb, c0.point.xyz, c0.normal, c0.point.w, hash(base ^ 13u));
                        emit(sa, sb, c1.point.xyz, c1.normal, c1.point.w, hash(base ^ 990u));
                        return;
                    }
                }
            }
            if (abs(det) >= 1e-15f) {
                const float inv_det = 1.0f / det;
                float x1 = (mc * u - mb * v) * inv_det, x2 = (ma * v - mb * u) * inv_det;
                if (x1 > 1) {
                    x1 = 1;
                    x2 = (v - mb) / mc;
                } else if (x1 < -1) {
                    x1 = -1;
                    x2 = (v + mb) / mc;
                }
                if (x2 > 1) {
                    x2 = 1;
                    x1 = clamp((u - mb) / ma, -1.0f, 1.0f);
                } else if (x2 < -1) {
                    x2 = -1;
                    x1 = clamp((u + mb) / ma, -1.0f, 1.0f);
                }
                c[0] = sphere_sphere(pa + ua * x1, A.y, pb + ub * x2, B.y);
            } else {
                c[0] = sphere_sphere(pa + ua, A.y, pb + ub * clamp((v - mb) / mc, -1.0f, 1.0f), B.y);
                c[1] = sphere_sphere(pa - ua, A.y, pb + ub * clamp((v + mb) / mc, -1.0f, 1.0f), B.y);
                c[1].normal = c[0].normal;
                count = 2u;
            }
        }
        for (uint i = 0; i < count; i++) {
            if (c[i].point.w <= threshold) {
                emit(sa, sb, c[i].point.xyz, c[0].normal, c[i].point.w, hash(base ^ (i * 977u + 13u)));
            }
        }
    }

    // A plane (normal = its local z) against a sphere, capsule, box or cylinder: Newton's analytic
    // routines. `flip` when the plane is shape B.
    void
    plane_contacts(uint plane, uint other, float3 pp, float4 pq, float3 op, float4 oq, float threshold, bool flip) {
        const float3 n = rotate(pq, float3(0, 0, 1));
        const uint sa = flip ? other : plane, sb = flip ? plane : other;
        const float3 nab = flip ? -n : n;
        const uint base = hash(sa * 7919u + sb * 104729u);
        const float4 g = shape_field(other, 6u);
        const uint type = uint(g.x);
        float d[4] = {1e30f, 1e30f, 1e30f, 1e30f};
        float3 x[4] = {};
        uint count = 0u;
        if (type == geometry_sphere || type == geometry_capsule) {
            const float3 u = rotate(oq, float3(0, 0, g.z));
            const uint ends = type == geometry_sphere ? 1u : 2u;
            for (uint i = 0; i < ends; i++) {
                const float3 e = op + (i == 1u ? -u : u);
                d[i] = dot(n, e - pp) - g.y;
                x[i] = e - n * (g.y + 0.5f * d[i]);
            }
            count = ends;
        } else if (type == geometry_box) {
            // The four deepest corners within the margin.
            const float cd0 = dot(op - pp, n);
            uint worst = 0u;
            const float3x3 rot = rotation_matrix(oq);
            for (uint i = 0; i < 8u; i++) {
                const float3 c =
                    rot * float3((i & 1u) != 0u ? g.y : -g.y, (i & 2u) != 0u ? g.z : -g.z, (i & 4u) != 0u ? g.w : -g.w);
                const float cd = cd0 + dot(n, c);
                if (cd > threshold) {
                    continue;
                }
                const float3 cp = c + op - 0.5f * n * cd;
                if (count < 4u) {
                    d[count] = cd;
                    x[count] = cp;
                    if (count == 0u || cd > d[worst]) {
                        worst = count;
                    }
                    count++;
                } else if (cd < d[worst]) {
                    d[worst] = cd;
                    x[worst] = cp;
                    worst = 0u;
                    for (uint k = 1u; k < 4u; k++) {
                        if (d[k] > d[worst]) {
                            worst = k;
                        }
                    }
                }
            }
#if HAS_CURVED
        } else if (type == geometry_ellipsoid || type == geometry_cone || (type == geometry_cylinder && g.w > 0)) {
            const float3 direction = rotate_inverse(oq, -n);
            float3 local[4];
            local[0] = npcCurvedSupport(curved_kind(type), g.yzw, direction);
            count = 1u;
            // A horizontal disk carries load through its rim, including a cone resting on its base.
            if (type != geometry_ellipsoid && abs(direction.z) > 0.99999f && (type == geometry_cylinder || direction.z < 0)) {
                const float z = direction.z < 0 ? -g.z : g.z;
                local[0] = float3(g.y, 0, z);
                local[1] = float3(-0.5f * g.y, 0.8660254f * g.y, z);
                local[2] = float3(-0.5f * g.y, -0.8660254f * g.y, z);
                count = 3u;
            }
            for (uint k = 0; k < count; k++) {
                float3 p = op + rotate(oq, local[k]);
                d[k] = dot(n, p - pp);
                x[k] = p - n * (0.5f * d[k]);
            }
#endif
        } else if (type == geometry_cylinder) {
            // Deepest rim point, then three cap points (within 22.5 degrees of upright) or the
            // opposite rim and the cap's side point (rolling).
            float3 axis = rotate(oq, float3(0, 0, 1));
            float dna = dot(n, axis);
            if (dna > 0) {
                axis = -axis;
                dna = -dna;
            }
            const float3 cap = op + axis * g.z;
            float3 pa = -n + axis * dna;
            const float l2 = dot(pa, pa);
            const bool has = l2 > 1e-10f;
            if (has) {
                pa = pa * (1.0f / sqrt(l2));
            }
            const bool flat = -dna >= 0.9238795325112867f;
            float3 pf = float3(0);
            if (flat || !has) {
                float3 rf = float3(1, 0, 0);
                if (abs(dot(axis, rf)) > 0.9f) {
                    rf = float3(0, 1, 0);
                }
                pf = normalize(rf - axis * dot(axis, rf));
            }
            const float3 dp = has ? pa : pf;
            const float3 deepest = cap + dp * g.y;
            d[0] = dot(deepest - pp, n);
            x[0] = deepest - n * (d[0] * 0.5f);
            count = 1u;
            const float mt = 0.01f * max(g.y, g.z);
            float3 candidate[3] = {};
            uint candidates = 0u;
            if (flat) {
                const float3 u = pf * g.y, v = cross(axis, pf) * g.y;
                candidate[0] = cap + u;
                candidate[1] = cap - 0.5f * u + 0.8660254f * v;
                candidate[2] = cap - 0.5f * u - 0.8660254f * v;
                candidates = 3u;
            } else {
                const float3 u = dp * g.y, v = cross(axis, dp) * g.y;
                candidate[0] = op - axis * g.z + u;
                const float dpv = dot(cap + v - pp, n), dnv = dot(cap - v - pp, n);
                candidate[1] = dpv <= dnv ? cap + v : cap - v;
                candidates = 2u;
            }
            for (uint k = 0; k < candidates; k++) {
                const float dk = dot(candidate[k] - pp, n);
                const float3 pk = candidate[k] - n * (dk * 0.5f);
                if (count < 4u && dot(pk - x[0], pk - x[0]) > mt * mt) {
                    d[count] = dk;
                    x[count] = pk;
                    count++;
                }
            }
        }
        for (uint i = 0; i < count; i++) {
            if (d[i] <= threshold) {
                emit(sa, sb, x[i], nab, d[i], hash(base ^ (i + 7u)));
            }
        }
    }

    // A segment (sphere or capsule core, endpoints in the hull frame, radius r) against the faces
    // of a hull.
    FaceQuery face_query_segment(uint hull, float3 e0, float3 e1, float r, uint lane) const {
        FaceQuery best{-1e30f, 0u};
        const uint fo = first_face(hull);
        for (uint f = lane; f < face_count(hull); f += lanes) {
            const float4 plane = face_plane(fo + f);
            const float s = min(dot(plane.xyz, e0), dot(plane.xyz, e1)) - plane.w - r;
            if (s > best.separation) {
                best = FaceQuery{s, f};
            }
        }
        return best;
    }
    bool segment_hits_hull(uint hull, float3 e0, float3 e1) const {
        float t0 = 0, t1 = 1;
        for (uint f = 0; f < face_count(hull); f++) {
            const float4 plane = face_plane(first_face(hull) + f);
            const float d0 = dot(plane.xyz, e0) - plane.w, d1 = dot(plane.xyz, e1) - plane.w;
            if (d0 > 0 && d1 > 0) {
                return false;
            }
            if (d0 > 0) {
                t0 = max(t0, d0 / (d0 - d1));
            } else if (d1 > 0) {
                t1 = min(t1, d0 / (d0 - d1));
            }
        }
        return t0 <= t1;
    }
    // Closest points of a segment outside a hull and the hull: endpoints over face interiors, the
    // segment against every face edge.
    SegmentQuery segment_hull_query(uint hull, float3 e0, float3 e1, uint lane) const {
        SegmentQuery best{1e30f, float3(0), float3(0), 0u, 1u};
        const uint fo = first_face(hull);
        for (uint f = lane; f < face_count(hull); f += lanes) {
            const float4 plane = face_plane(fo + f);
            const uint start = loop_start(fo + f), count = loop_count(fo + f);
            bool in0 = dot(plane.xyz, e0) > plane.w, in1 = dot(plane.xyz, e1) > plane.w;
            for (uint k = 0; k < count; k++) {
                const float3 r0 = hull_vertex(hull, loop_vertex(start + k));
                const float3 r1 = hull_vertex(hull, loop_vertex(start + (k + 1u) % count));
                const float3 out = cross(r1 - r0, plane.xyz);
                if (dot(e0 - r0, out) > 0) {
                    in0 = false;
                }
                if (dot(e1 - r0, out) > 0) {
                    in1 = false;
                }
                const PointPair c = closest_on_segments(e0, e1, r0, r1);
                const float d2 = dot(c.a - c.b, c.a - c.b);
                if (d2 < best.distance2) {
                    best = SegmentQuery{d2, c.a, c.b, f, 1u};
                }
            }
            // Ties go to the face so a capsule lying on it keeps its two-point manifold.
            if (in0) {
                const float sd = dot(plane.xyz, e0) - plane.w;
                if (sd * sd <= best.distance2 * 1.0001f) {
                    best = SegmentQuery{sd * sd, e0, e0 - plane.xyz * sd, f, 0u};
                }
            }
            if (in1) {
                const float sd = dot(plane.xyz, e1) - plane.w;
                if (sd * sd <= best.distance2 * 1.0001f) {
                    best = SegmentQuery{sd * sd, e1, e1 - plane.xyz * sd, f, 0u};
                }
            }
        }
        return best;
    }
    // Contacts of a segment on the reference face of a hull. hull_shape and segment_shape are the
    // shape ids for the key; `flip` when the hull is shape B (normals go from A to B).
    void segment_on_face(uint hull_shape,
                         uint segment_shape,
                         uint hull,
                         uint face,
                         float3 e0,
                         float3 e1,
                         float r,
                         float3 wp,
                         float4 wq,
                         float threshold,
                         bool flip) {
        const float4 plane = face_plane(first_face(hull) + face);
        float t0 = 0, t1 = 1;
        const uint start = loop_start(first_face(hull) + face), count = loop_count(first_face(hull) + face);
        for (uint k = 0; k < count; k++) {
            const float3 r0 = hull_vertex(hull, loop_vertex(start + k));
            const float3 r1 = hull_vertex(hull, loop_vertex(start + (k + 1u) % count));
            const float3 out = cross(r1 - r0, plane.xyz);
            const float d0 = dot(e0 - r0, out), d1 = dot(e1 - r0, out);
            if (d0 > 0 && d1 > 0) {
                t0 = 2;
                break;
            }
            if (d0 > 0) {
                t0 = max(t0, d0 / (d0 - d1));
            }
            if (d1 > 0) {
                t1 = min(t1, d0 / (d0 - d1));
            }
        }
        float ts[2] = {t0, t1};
        uint n = 2u;
        if (t0 > t1) {
            // The segment misses the face polygon: use its deeper endpoint.
            ts[0] = dot(plane.xyz, e0) <= dot(plane.xyz, e1) ? 0.0f : 1.0f;
            n = 1u;
        } else if (t1 - t0 < 1e-4f || length(e1 - e0) < 1e-7f) {
            n = 1u;
        }
        const float3 nw = rotate(wq, plane.xyz);
        const uint sa = flip ? segment_shape : hull_shape, sb = flip ? hull_shape : segment_shape;
        const uint base = hash(sa * 7919u + sb * 104729u);
        for (uint i = 0; i < n; i++) {
            const float3 x = e0 + (e1 - e0) * ts[i];
            const float sd = dot(plane.xyz, x) - plane.w;
            const float phi = sd - r;
            if (phi > threshold) {
                continue;
            }
            const float3 mid = x - plane.xyz * (0.5f * (sd + r));
            emit(sa, sb, wp + rotate(wq, mid), flip ? -nw : nw, phi, hash(base ^ (face * 131u + i * 7u + 3u)));
        }
    }

    // Support maps of Newton's generic manifold.
    float3 support(Geometry g, float3 d) const {
        if (g.type == geometry_box) {
            const float th = 1e-10f * max(abs(d.x), max(abs(d.y), abs(d.z)));
            return float3(d.x >= -th ? g.scale.x : -g.scale.x, d.y >= -th ? g.scale.y : -g.scale.y,
                          d.z >= -th ? g.scale.z : -g.scale.z);
        }
        if (g.type == geometry_sphere || g.type == geometry_capsule) {
            const float l2 = dot(d, d);
            float3 p = (l2 > 1e-12f ? d * rsqrt(l2) : float3(1, 0, 0)) * g.scale.x;
            if (g.type == geometry_capsule) {
                p.z += d.z >= 0 ? g.scale.y : -g.scale.y;
            }
            return p;
        }
#if HAS_CURVED
        if (is_curved(g.type)) return npcCurvedSupport(curved_kind(g.type), g.scale, d);
#endif
        if (g.type == geometry_cylinder) {
            const float3 xy = float3(d.x, d.y, 0);
            const float l2 = dot(xy, xy);
            float3 p = l2 > 1e-12f ? xy * rsqrt(l2) * g.scale.x : float3(g.scale.x, 0, 0);
            if (d.z > 0) {
                p.z = g.scale.y;
            } else if (d.z < 0) {
                p.z = -g.scale.y;
            }
            return p;
        }
        float best = -1e10f;
        float3 point = float3(0);
        for (uint v = 0; v < vertex_count(g.hull); v++) {
            const float3 x = hull_vertex(g.hull, v);
            const float s = dot(x, d);
            if (s > best) {
                best = s;
                point = x;
            }
        }
        return point;
    }
    // Capsule and flat-cylinder sides perpendicular to the normal give a line feature.
    float3 feature_support(Geometry g, float3 d, float3 n) const {
        float3 p = support(g, d);
        if ((g.type == geometry_capsule || (g.type == geometry_cylinder && g.scale.z == 0)) && abs(n.z) <= 1e-4f) {
            const float3 radial = normalize(float3(n.x, n.y, 0)) * g.scale.x;
            p = float3(radial.x, radial.y, d.z >= 0 ? g.scale.y : -g.scale.y);
        }
        return p;
    }
    bool plane_supports(Geometry g, float3 dir, float d) const {
        const float off = dot(dir, support(g, dir)) + d;
        return off * off <= manifold_epsilon * manifold_epsilon * dot(dir, dir);
    }

    // Manifold of A (the frame of the computation) and B (pose rq, rt in A's frame) from the
    // witnesses wa, wb and the normal n (A to B): up to four polygon points, then the deepest
    // witness contact.
    Manifold build_manifold(Geometry ga, Geometry gb, float4 rq, float3 rt, float3 wa, float3 wb, float3 n) const {
        Manifold out = {};
#if HAS_CURVED
        // Curved queries carry the full sphere radius. Its support feature at a
        // fixed normal is a single point; a polygon of tilted sphere samples
        // invents lever arms and rolls a stationary sphere off a flat cap.
        if ((ga.type == geometry_sphere && is_curved(gb.type)) || (gb.type == geometry_sphere && is_curved(ga.type))) {
            out.count = 1;
            out.point[0] = 0.5f * (wa + wb);
            out.depth[0] = dot(wb - wa, n);
            return out;
        }
#endif
        float3 feature_normal = n;
        if (ga.type == geometry_cylinder && gb.type == geometry_cylinder && ga.scale.z == 0 && gb.scale.z == 0) {
            const float3 axis_b = rotate(rq, float3(0, 0, 1));
            const float3 ro = float3(rt.x, rt.y, 0);
            if (axis_b.x * axis_b.x + axis_b.y * axis_b.y <= 1e-12f && abs(rt.z) < ga.scale.y + gb.scale.y
                && dot(ro, ro) > 1e-20f) {
                const float3 rn = normalize(ro);
                if (dot(n, rn) >= cos_tilt) {
                    feature_normal = rn;
                }
            }
        }
        const Basis tb = tangent_basis(n);
        const bool planar_a = is_planar(ga), planar_b = is_planar(gb);
        const float3 centre = 0.5f * (wa + wb);
        Polygon A = {}, B = {};
        float3 points_a[5], points_b[5];
        int ac = 0, bc = 0;
        Tracker ta{float3(0), float3(0), float3(0), 0, false};
        Tracker tbk = ta;
        const float3 lnb = rotate_inverse(rq, -n), lfb = rotate_inverse(rq, -feature_normal);
        const float3 lta = rotate_inverse(rq, -tb.u), ltb = rotate_inverse(rq, -tb.v);
        for (uint e = 0; e < 5u; e++) {
            const float2 cs = pentagon[e] * sin_tilt;
            const float3 x = feature_support(ga, n * cos_tilt + cs.x * tb.u + cs.y * tb.v, feature_normal);
            const float3 xa = x - centre;
            if (add_distinct(A, ac, float2(dot(tb.u, xa), dot(tb.v, xa)))) {
                points_a[ac] = x;
                ac++;
                ta = track(ta, x, uint(ac - 1), planar_a);
            }
            const float3 y = rotate(rq, feature_support(gb, lnb * cos_tilt + cs.x * lta + cs.y * ltb, lfb)) + rt;
            const float3 yb = y - centre;
            if (add_distinct(B, bc, float2(dot(tb.u, yb), dot(tb.v, yb)))) {
                points_b[bc] = y;
                bc++;
                tbk = track(tbk, y, uint(bc - 1), planar_b);
            }
        }
        uint count = 0u;
        float ndot = 0;
        const bool flat_a = !planar_a || on_tracked_plane(ta, wa);
        const bool flat_b = !planar_b || on_tracked_plane(tbk, wb);
        if (planar_a && planar_b && flat_a != flat_b) {
            // A tessellated surface can span several planes while resting against one flat face.
            const bool face_b = flat_b;
            const Tracker face = face_b ? tbk : ta;
            if (face.area2 > 0.0f) {
                const float3 fn = face.normal * rsqrt(face.area2);
                const float fd = -dot(face_b ? wb : wa, fn);
                const bool flip = face_b ? dot(fn, n) > 0 : dot(fn, n) < 0;
                const float3 dir = flip ? -fn : fn;
                const float d = flip ? -fd : fd;
                if (abs(dot(fn, n)) >= cos_tilt &&
                    (face_b ? plane_supports(gb, rotate_inverse(rq, dir), d + dot(dir, rt))
                            : plane_supports(ga, dir, d))) {
                    count = vertex_face_contacts(out, face_b, Plane{fd, fn}, n, face_b ? wa : wb,
                                                 face_b ? points_a : points_b, face_b ? A : B, face_b ? ac : bc,
                                                 face_b ? B : A, face_b ? bc : ac);
                }
            }
        } else if (ac >= 2 && bc >= 2 && flat_a && flat_b) {
            const PlanePair pr = feature_planes(ta, wa, tbk, wb, n);
            bool ok = abs(dot(n, pr.a.n)) >= cos_tilt && abs(dot(n, pr.b.n)) >= cos_tilt;
            if (ok && planar_a && (ta.area2 == 0 || dot(cross(n, pr.a.n), cross(n, pr.a.n)) > 0)) {
                const bool flip = dot(pr.a.n, n) < 0;
                ok = plane_supports(ga, flip ? -pr.a.n : pr.a.n, flip ? -pr.a.d : pr.a.d);
            }
            if (ok && planar_b && (tbk.area2 == 0 || dot(cross(n, pr.b.n), cross(n, pr.b.n)) > 0)) {
                const bool flip = dot(pr.b.n, n) > 0;
                const float3 db = flip ? -pr.b.n : pr.b.n;
                const float dd = flip ? -pr.b.d : pr.b.d;
                ok = plane_supports(gb, rotate_inverse(rq, db), dd + dot(db, rt));
            }
            if (ok) {
                ndot = abs(dot(pr.a.n, pr.b.n));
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
                        const float3 pl = q.x * tb.u + q.y * tb.v + centre;
                        const float3 a = project_along(pr.a, pl, n), b = project_along(pr.b, pl, n);
                        out.point[count] = 0.5f * (a + b);
                        out.depth[count] = dot(b - a, n);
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
        out.count = count;
        return out;
    }

    // The collision paths only queue the manifold; the kernel builds it once, so the compiler
    // keeps one copy of the builder.
    void queue_manifold(uint sa,
                        uint sb,
                        Geometry ga,
                        Geometry gb,
                        float3 pa,
                        float4 qa,
                        float4 rq,
                        float3 rt,
                        float3 wa,
                        float3 wb,
                        float3 n,
                        float threshold) {
        job = ManifoldJob{true, sa, sb, ga, gb, pa, qa, rq, rt, wa, wb, n, threshold};
    }
    // Build, post-process (Minkowski radius, axial rolling) and emit the queued manifold.
    void run_manifold() {
        const ManifoldJob j = job;
        const Manifold m =
            build_manifold(j.a, j.b, j.relative_rotation, j.relative_position, j.witness_a, j.witness_b, j.normal);
        const float3 nw = rotate(j.orientation, j.normal);
#if HAS_CURVED
        const bool core = !is_curved(j.a.type) && !is_curved(j.b.type);
#else
        constexpr bool core = true;
#endif
        const float ra =
            core && (j.a.type == geometry_sphere || j.a.type == geometry_capsule) ? shape_field(j.shape_a, 6u).y : 0.0f;
        const float rb =
            core && (j.b.type == geometry_sphere || j.b.type == geometry_capsule) ? shape_field(j.shape_b, 6u).y : 0.0f;
        const bool axial_a = j.a.type == geometry_cylinder || j.a.type == geometry_cone;
        const bool axial_b = j.b.type == geometry_cylinder || j.b.type == geometry_cone;
        bool roll = false;
        float3 roll_origin = float3(0), roll_normal = float3(0);
        if ((is_discrete(j.a.type) && axial_b) || (is_discrete(j.b.type) && axial_a)) {
            const bool on_b = is_discrete(j.a.type) && axial_b;
            const float3 axis = on_b ? rotate(multiply(j.orientation, j.relative_rotation), float3(0, 0, 1))
                                     : rotate(j.orientation, float3(0, 0, 1));
            const float3 an = on_b ? nw : -nw;
            // Cones are not handled; cylinders roll when the axis is within 2 degrees of the tangent plane.
            if (abs(dot(axis, an)) <= sin_tilt) {
                roll = true;
                roll_origin = on_b ? j.position + rotate(j.orientation, j.relative_position) : j.position;
                roll_normal = normalize(cross(axis, an));
            }
        }
        const uint base = hash(j.shape_a * 7919u + j.shape_b * 104729u);
        for (uint i = 0; i < m.count; i++) {
            float3 p = j.position + rotate(j.orientation, m.point[i]) + nw * (0.5f * ra) - nw * (0.5f * rb);
            const float d = m.depth[i] - ra - rb;
            if (roll) {
                p = p - roll_normal * dot(p - roll_origin, roll_normal);
            }
            if (d > j.threshold) {
                continue;
            }
            emit(j.shape_a, j.shape_b, p, nw, d, hash(base ^ (i * 0x9e3779b1u + 0x51u)));
        }
    }

    // How far x lies outside the hull (negative inside).
    float outside(uint hull, float3 x) const {
        float m = -1e30f;
        for (uint f = 0; f < face_count(hull); f++) {
            const float4 plane = face_plane(first_face(hull) + f);
            m = max(m, dot(plane.xyz, x) - plane.w);
        }
        return m;
    }
    // Where o + t n meets the face of the hull most aligned with n (hull frame), or the plane through
    // the support point s normal to n when that tilted face would misstate the depth (deep overlap).
    float3 ray_to_face(uint hull, float3 o, float3 n, float3 s) const {
        float best = -2.0f;
        float4 plane = float4(0);
        for (uint f = 0; f < face_count(hull); f++) {
            const float4 q = face_plane(first_face(hull) + f);
            if (dot(q.xyz, n) > best) {
                best = dot(q.xyz, n);
                plane = q;
            }
        }
        const float3 x = o + n * ((plane.w - dot(plane.xyz, o)) / dot(plane.xyz, n));
        if (abs(dot(x - s, n)) > witness_tolerance) {
            return o + n * dot(s - o, n);
        }
        return x;
    }
    // Witnesses on the supporting planes along n, inside both hulls as portal refinement's are: B's
    // support point when it lies over A (preferred when A holds the reference face), else A's. A
    // tie-broken support corner of the larger shape can sit outside the overlap.
    PointPair support_witnesses(Geometry ga, Geometry gb, float4 rq, float3 rt, float3 n, bool reference_a) const {
        const float3 sa = support(ga, n);
        const float3 lb = support(gb, rotate_inverse(rq, -n));
        const float3 sb = rotate(rq, lb) + rt;
        const PointPair wb{ray_to_face(ga.hull, sb, n, sa), sb};
        const PointPair wa{sa, rotate(rq, ray_to_face(gb.hull, rotate_inverse(rq, sa - rt), rotate_inverse(rq, -n), lb))
                                   + rt};
        const float ob = max(outside(ga.hull, wb.a), outside(gb.hull, rotate_inverse(rq, wb.b - rt)));
        const float oa = max(outside(ga.hull, wa.a), outside(gb.hull, rotate_inverse(rq, wa.b - rt)));
        if ((reference_a && !(oa < ob - 1e-6f)) || (!reference_a && ob < oa - 1e-6f)) {
            return wb;
        }
        return wa;
    }

    // A hull pair from the separating-axis results: the edge axis or the reference face, then
    // Newton's manifold.
    void hull_pair(uint sa,
                   uint sb,
                   uint ha,
                   uint hb,
                   float3 pa,
                   float4 qa,
                   float4 rBA,
                   float3 tBA,
                   float threshold,
                   FaceQuery fa,
                   FaceQuery fb,
                   EdgeQuery eq) {
        const Geometry ga = geometry(sa), gb = geometry(sb);
        // The least-penetrating axis wins, as in Newton; the tolerance only breaks ties toward faces.
        if (eq.separation > max(fa.separation, fb.separation) + sat_tie) {
            const PointPair c = closest_on_segments(eq.a0, eq.a1, eq.b0, eq.b1);
            queue_manifold(sa, sb, ga, gb, pa, qa, rBA, tBA, c.a, c.b, eq.axis, threshold);
            return;
        }
        const bool reference_a = !(fb.separation > fa.separation + sat_tie);
        const float3 n = reference_a ? face_plane(first_face(ha) + fa.face).xyz
                                     : -rotate(rBA, face_plane(first_face(hb) + fb.face).xyz);
        const PointPair w = support_witnesses(ga, gb, rBA, tBA, n, reference_a);
        queue_manifold(sa, sb, ga, gb, pa, qa, rBA, tBA, w.a, w.b, n, threshold);
    }
    // A planar support can contact both ends of a long thin hull even while it is
    // tilted enough that feature sampling finds only one end. Keep the deepest
    // vertex, then spread the remaining contacts over the near support patch.
    // Vertex-based keys keep an impulse attached to the same physical point.
    void hull_on_plane(uint sa, uint sb, uint hull, float3 pa, float3 pb, float4 qb, float3 n, float threshold,
                       uint face) {
        const float3 local_n = rotate_inverse(qb, n);
        const float offset = dot(pb - pa, n);
        const float deepest = support_min(hull, local_n) + offset;
        if (deepest > threshold) {
            return;
        }
        // Compare depths on the scale of the contact margin, independent of hull size.
        const float depth_scale =
            max(manifold_epsilon, 0.1f * (shape_field(sa, 0u).w + shape_field(sb, 0u).w));
        const uint key = hash(sa * 7919u + sb * 104729u + face * 149u);
        uint selected[4];
        float3 projections[4];
        for (uint count = 0; count < 4u; count++) {
            float best = -INFINITY;
            uint winner = UINT_MAX;
            float3 projection = float3(0);
            for (uint i = 0; i < vertex_count(hull); i++) {
                const float3 v = hull_vertex(hull, i);
                const float height = dot(local_n, v);
                const float gap = height + offset;
                if (gap > threshold) {
                    continue;
                }
                const float3 tangent = v - height * local_n;
                float score = count == 0u ? -gap : INFINITY;
                for (uint j = 0; j < count; j++) {
                    const float3 delta = tangent - projections[j];
                    score = i == selected[j] ? -INFINITY : min(score, dot(delta, delta));
                }
                if (count != 0u) {
                    // Prefer the lower vertex when two project to nearly the same place.
                    const float depth_weight = 1.0f + max(0.0f, gap - deepest) / depth_scale;
                    score /= depth_weight * depth_weight;
                }
                if (score > best) {
                    best = score;
                    winner = i;
                    projection = tangent;
                }
            }
            if (winner == UINT_MAX || (count != 0u && best <= manifold_epsilon * manifold_epsilon)) {
                break;
            }
            selected[count] = winner;
            projections[count] = projection;
            const float3 support_vertex = hull_vertex(hull, winner);
            const float gap = dot(local_n, support_vertex) + offset;
            const float3 point = pb + rotate(qb, support_vertex) - 0.5f * gap * n;
            emit(sa, sb, point, n, gap, hash(key ^ (winner + 0x6f584175u)));
        }
    }

    // Only take the planar path if the full hull projects onto this support face.
    // Edge and corner contacts still use the general convex manifold.
    bool hull_over_face(uint support, uint face, uint hull, float4 rotation, float3 translation, float3 normal) const {
        const uint start = loop_start(face), count = loop_count(face);
        for (uint k = 0; k < count; k++) {
            const float3 a = hull_vertex(support, loop_vertex(start + k));
            const float3 b = hull_vertex(support, loop_vertex(start + (k + 1u) % count));
            const float3 outward = cross(b - a, normal);
            if (dot(translation - a, outward) + support_max(hull, rotate_inverse(rotation, outward)) > 0) {
                return false;
            }
        }
        return true;
    }

    // A capsule (shape c, world pose pc, qc) against a hull shape h (pose wp, wq): witnesses and
    // normal in the hull frame, the manifold in the capsule's frame.
    void capsule_hull(
        uint c, uint h, float3 pc, float4 qc, float3 wp, float4 wq, float3 wc, float3 wh, float3 nh, float threshold) {
        if (dot(wh - wc, nh) - shape_field(c, 6u).y > threshold) {
            return;
        }
        const float4 rq = multiply(conjugate(qc), wq);
        const float3 rt = rotate_inverse(qc, wp - pc);
        queue_manifold(c, h, geometry(c), geometry(h), pc, qc, rq, rt, rotate(rq, wc) + rt, rotate(rq, wh) + rt,
                       rotate(rq, nh), threshold);
    }
    // Large hulls: portal refinement's normal, the reference side from face alignment.
    void large_hull_pair(
        uint sa, uint sb, uint ha, uint hb, float3 pa, float4 qa, float4 rBA, float3 tBA, float threshold, float3 n) {
        float align_a = -2.0f;
        for (uint f = 0; f < face_count(ha); f++) {
            align_a = max(align_a, dot(face_plane(first_face(ha) + f).xyz, n));
        }
        float align_b = -2.0f;
        for (uint f = 0; f < face_count(hb); f++) {
            align_b = max(align_b, -dot(rotate(rBA, face_plane(first_face(hb) + f).xyz), n));
        }
        const Geometry ga = geometry(sa), gb = geometry(sb);
        const PointPair w = support_witnesses(ga, gb, rBA, tBA, n, align_a >= align_b);
        queue_manifold(sa, sb, ga, gb, pa, qa, rBA, tBA, w.a, w.b, n, threshold);
    }

    // Lane 0 publishes a value every lane computed identically, so all lanes branch together.
    bool agree(uint lane, bool value) {
        if (one_simd)
            return simd_broadcast(uint(value), 0u) != 0u;
        if (lane == 0u) {
            shared_flag = value ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool agreed = shared_flag != 0u;
        // Every lane has read the flag before lane 0 can write the next one.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return agreed;
    }
    // Preserve the serial scan's first-lane tie break. If lane zero starts
    // with NaN, every ordered comparison against it is false.
    uint winning_lane(uint lane, float value, bool smallest) {
        if (one_simd) {
            const float best = smallest ? simd_min(value) : simd_max(value);
            const uint winner = simd_min(value == best ? lane : lanes);
            return isnan(simd_broadcast(value, 0u)) ? 0u : winner;
        }
        lane_value[lane] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            uint best = 0u;
            for (uint k = 1u; k < lanes; k++) {
                if (smallest ? lane_value[k] < lane_value[best] : lane_value[k] > lane_value[best])
                    best = k;
            }
            lane_index[0] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return lane_index[0];
    }

    // The best face over all lanes.
    FaceQuery reduce(uint lane, FaceQuery q) {
        if (one_simd) {
            const ushort winner = ushort(winning_lane(lane, q.separation, false));
            return FaceQuery{simd_shuffle(q.separation, winner), simd_shuffle(q.face, winner)};
        }
        lane_value[lane] = q.separation;
        lane_index[lane] = q.face;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            uint b = 0u;
            for (uint k = 1u; k < lanes; k++) {
                if (lane_value[k] > lane_value[b]) {
                    b = k;
                }
            }
            shared_best = float2(lane_value[b], float(lane_index[b]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float2 r = shared_best;
        return FaceQuery{r.x, uint(r.y)};
    }

    float candidate_threshold(uint sa, uint sb) const {
        // The detection margin: the shapes' gaps, plus the most the pair can close before the next
        // detection (each shape's reach, the bodies' relative travel, half a frame of free fall).
        // This bounds which pairs are examined; `emit` then keeps the contacts that can close.
        const int body_a = int(shape_field(sa, 0u).x), body_b = int(shape_field(sb, 0u).x);
        const float3 va = body_a >= 0 ? twists[uint(body_a) * 2u].xyz : float3(0);
        const float3 vb = body_b >= 0 ? twists[uint(body_b) * 2u].xyz : float3(0);
        const float gap = shape_field(sa, 0u).w + shape_field(sb, 0u).w;
        const float surface = shape_field(sa, 1u).w + shape_field(sb, 1u).w;
        const float gravity = max(length(world_gravity(params, poses, scene_f, body_a)),
                                  length(world_gravity(params, poses, scene_f, body_b)));
        const bool sweep = uint(shape_field(sa, 6u).x) == geometry_mesh_sdf
                        && uint(shape_field(sb, 6u).x) == geometry_mesh_sdf;
        const float interval = sweep ? mesh_detection_interval(params.dt, params.frame_dt, params.detection_slack) : params.frame_dt;
        const float closing = poses[P_SHAPE + sa * 2u].w + poses[P_SHAPE + sb * 2u].w
                            + (length(vb - va) + 0.5f * gravity * interval) * interval;
        return (sweep ? min(gap, params.contact_gap) + closing : min(gap + closing, params.contact_gap)) + surface;
    }

#if MESH_SDF_PASS
    NPCShape sdf_shape(uint shape) const {
        const float4 g = shape_field(shape, 6u);
        uint kind = SHAPE_HULL;
        float3 size = g.yzw;
        const uint hull = uint(shape_field(shape, 0u).y);
        float reach = 0.0f;
        switch (uint(g.x)) {
            case geometry_plane: kind = SHAPE_PLANE; break;
            case geometry_box: kind = SHAPE_BOX; size *= 2.0f; break;
            case geometry_sphere: kind = SHAPE_SPHERE; size = float3(2.0f * g.y); break;
            case geometry_capsule: kind = SHAPE_CAPSULE; size = float3(2.0f * g.z, g.y, g.y); break;
            case geometry_cylinder: kind = SHAPE_CYLINDER; break;
            case geometry_cone: kind = SHAPE_CONE; break;
            case geometry_ellipsoid: kind = SHAPE_ELLIPSOID; break;
            case geometry_mesh_sdf: kind = SHAPE_MESH_SDF; break;
        }
        if (kind != SHAPE_PLANE) reach = length(abs(hull_centre(hull)) + hull_half(hull));
        return NPCShape{shape, kind, poses[P_SHAPE + shape * 2u].xyz,
                        poses[P_SHAPE + shape * 2u + 1u], float4(size, reach)};
    }

    uint2 sdf_hull_range(uint shape, uint kind) const {
        if (kind != SHAPE_HULL) return uint2(0);
        const uint hull = uint(shape_field(shape, 0u).y);
        return uint2(scene_u[SU_HULL + 4u * hull], vertex_count(hull));
    }

    MeshSDFMotion sdf_motion(thread const MeshSDFPair& query, uint sa, uint sb, device const float* art) const {
        MeshSDFMotion motion = {};
        const float interval = mesh_detection_interval(params.dt, params.frame_dt, params.detection_slack);
        if (query.a.kind == SHAPE_MESH_SDF && query.b.kind == SHAPE_MESH_SDF) {
            const Bodies bodies{scene_f};
            for (uint j = 0; j < 2; ++j) {
                const int body = int(shape_field(j ? sb : sa, 0u).x);
                const float3 center = j ? query.b.center : query.a.center;
                if (body >= 0 && bodies.kind(body) == body_free) {
                    const Twist v = free_body_velocity(uint(body), twists, poses, bodies, params, art, accepts_pick);
                    motion.spin[j] = interval * v.angular;
                    motion.shift[j] = interval * v.linear + cross(motion.spin[j], center - poses[P_BODY + 2u * uint(body)].xyz);
                } else {
                    motion.shift[j] = interval * point_velocity(body, center);
                    motion.spin[j] = body < 0 ? float3(0) : interval * twists[2u * uint(body) + 1u].xyz;
                }
            }
        }
        return motion;
    }

    static uint fittedBinRecords() { return (meshFittedTiles * meshFittedBinCount + 3u) / 4u; }

    static uint fittedEdgeRecords(MeshSDFCollider a, MeshSDFCollider b) {
        return fittedBinRecords() + a.edgeRange.y + b.edgeRange.y;
    }

    static uint projectedEndRecords() {
        return (sizeof(MeshProjectedEnd) + sizeof(MeshSDFCachedWitness) - 1u) / sizeof(MeshSDFCachedWitness);
    }

    static uint translationRecords() { return (3u + MESH_WORK_TILES + 3u) / 4u; }

    template<typename T> static uint sweepRecords() {
        return (2u * MESH_WORK_TILES * sizeof(T) + sizeof(MeshSDFCachedWitness) - 1u) / sizeof(MeshSDFCachedWitness);
    }

    // The job list contains broad-phase pair indices. Each pair has one tile
    // group per disjoint input range, with separate output for every tile.
    bool mesh_gather_surface(thread const MeshSDFPair& query, MeshSDFCollider a, MeshSDFCollider b, uint side,
                             uint tile, uint lane, uint width, device MeshSDFCachedWitness* output,
                             device const float* distances, device const float4* samples, float margin = -FLT_MAX) const {
        bool touches = false;
        const MeshPairSampleQuery sampleQuery(query, a, b, side, FLT_MAX, samples, samples);
        for (uint i = tile * width + lane; i < sampleQuery.range.y; i += width * MESH_WORK_TILES) {
            MeshSDFWitness w{};
            if (!sampleQuery.sample(i, distances, w)) w.feature = UINT_MAX;
            touches |= w.feature != UINT_MAX && w.gap <= margin;
            output[i] = {packed_float3(w.midpoint), w.gap, packed_float3(w.normal), w.feature};
        }
        return touches;
    }

    void mesh_work(uint pair, uint tile, uint pass, uint lane, uint width, device const uint4* offsets,
                   device MeshSDFCachedWitness* scratch, device const float* art,
                   threadgroup atomic_uint* edgeBins, device const MeshSDFCollider* fields,
                   device const float* distances, device const float4* samples) const {
        const uint2 shapes = pairs[pair];
        const MeshSDFPair query{sdf_shape(shapes.x), sdf_shape(shapes.y), uint2(0), uint2(0)};
        const MeshSDFCollider a = fields[shapes.x], b = fields[shapes.y];
        const uint4 slots = offsets[pair];
        const float reach = candidate_threshold(shapes.x, shapes.y);
        const float margin = shape_field(shapes.x, 1u).w + shape_field(shapes.y, 1u).w;
        const float baseGap = min(shape_field(shapes.x, 0u).w + shape_field(shapes.y, 0u).w, params.contact_gap);
        if (pass == 0u) {
            bool touches = false;
            for (uint side = 0u; side < 2u; ++side) {
                if (slots[side] == UINT_MAX) continue;
                touches |= mesh_gather_surface(query, a, b, side, tile, lane, width, scratch + slots[side],
                                                distances, samples, margin);
            }
            // This only selects work worth precomputing. A missing hint
            // leaves the direct projected sweep available at emission.
            const bool touching = simd_any(touches);
            if (lane == 0u && slots.w != UINT_MAX && touching)
                atomic_store_explicit(reinterpret_cast<device atomic_uint*>(scratch + slots.w) + 4u, 1u,
                                      memory_order_relaxed);
        }
        if (pass == 1u && slots.z == UINT_MAX) return;
        if (pass != 1u && slots.w == UINT_MAX) return;
        const auto motion = sdf_motion(query, shapes.x, shapes.y, art);
        if (pass == 0u) {
            device float2* translation = reinterpret_cast<device float2*>(scratch + slots.w);
            device atomic_uint* veto = reinterpret_cast<device atomic_uint*>(translation);
            const float2 times = meshTranslationCandidateTimes(query, motion, margin, fields, veto, samples,
                                                               tile, MESH_WORK_TILES, lane, width);
            if (lane == 0u) translation[3u + tile] = times;
            return;
        }
        if (pass == 2u) {
            device auto* store = scratch + slots.w;
            const uint address = reinterpret_cast<device const uint*>(store)[1];
            if (address == UINT_MAX) return;
            device auto* sweep = scratch + (address & 0x7fffffffu);
            device auto* faces = address >> 31u ? reinterpret_cast<device MeshSweepFaceTile*>(sweep + sweepRecords<MeshSweepTile>()) : nullptr;
            gatherIncidentSweep(query, motion, margin, reach, a, b, distances, samples, lane, width, tile, MESH_WORK_TILES,
                                reinterpret_cast<device MeshSweepTile*>(sweep), faces);
            return;
        }
        const float travel = length(motion.shift[1] - motion.shift[0]) + length(motion.spin[0]) * query.a.dimensions.w
                           + length(motion.spin[1]) * query.b.dimensions.w;
        const bool moving = travel > 0.5f * min(a.originVoxel.w, b.originVoxel.w);
        MeshPatchBin bins[meshPatchSlots];
        MeshEdgeSupports edges;
        edges.clear();
        gatherMeshFittedBins(query, reach, a, b, samples, distances, lane, width, moving, &edges, edgeBins,
                             margin, min(reach, margin + baseGap), margin + travel, tile, meshFittedTiles, bins,
                             scratch + slots.z + fittedBinRecords());
        device uint2* results = reinterpret_cast<device uint2*>(scratch + slots.z);
        publishMeshFittedBins(bins, edges, results + tile * meshFittedBinCount, lane, width);
    }

    void mesh_project_end(uint pair, uint lane, uint width, device const uint4* offsets,
                          device MeshSDFCachedWitness* scratch, device const float* art, threadgroup atomic_uint* edgeBins,
                          device const MeshSDFCollider* fields, device const float* distances,
                          device const float4* samples) const {
        const uint4 slots = offsets[pair];
        const bool hasFit = slots.z != UINT_MAX;
        if (!hasFit && slots.w == UINT_MAX) return;
        const uint2 shape = pairs[pair];
        MeshSDFPair query{sdf_shape(shape.x), sdf_shape(shape.y), uint2(0), uint2(0)};
        const MeshSDFCollider a = fields[shape.x], b = fields[shape.y];
        const uint extra = hasFit ? slots.z + fittedEdgeRecords(a, b) : reinterpret_cast<device uint*>(scratch + slots.w)[2];
        if (extra == UINT_MAX) return;
        device auto* output = reinterpret_cast<device MeshProjectedEnd*>(scratch + extra);
        if (lane == 0u) {
            output->ready = 0u;
            output->initialReady = 0u;
        }
        if (!hasFit && !atomic_load_explicit(reinterpret_cast<device atomic_uint*>(scratch + slots.w) + 4u,
                                            memory_order_relaxed)) return;
        const float spacing = min(a.originVoxel.w, b.originVoxel.w);
        auto motion = sdf_motion(query, shape.x, shape.y, art);
        const float travel = length(motion.shift[1] - motion.shift[0])
            + length(motion.spin[0]) * query.a.dimensions.w + length(motion.spin[1]) * query.b.dimensions.w;
        if (travel <= spacing) return;
        for (uint side = 0u; side < 2u; ++side)
            if (slots[side] != UINT_MAX) query.surface[side] = scratch + slots[side];
        if (hasFit) {
            query.fittedBins = reinterpret_cast<device const uint2*>(scratch + slots.z);
            query.fittedEdges = scratch + slots.z + fittedBinRecords();
            query.workTiles = MESH_WORK_TILES;
            query.fittedTiles = meshFittedTiles;
        }
        const float reach = candidate_threshold(shape.x, shape.y);
        const float margin = shape_field(shape.x, 1u).w + shape_field(shape.y, 1u).w;
        const float baseGap = min(shape_field(shape.x, 0u).w + shape_field(shape.y, 0u).w, params.contact_gap);
        MeshSurfacePatch patch;
        float3 normals[MESH_PATCH_CAPACITY];
        MeshEdgeSupports edges;
        edges.clear();
        const bool fitted = npMeshSDFContacts(query, reach, samples, fields, distances, samples, lane, width, patch, normals,
                                              travel > 0.5f * spacing, &edges, edgeBins, margin,
                                              min(reach, margin + baseGap), margin + travel);
        if (!fitted && !hasFit && lane == 0u) {
            output->initialPatch.count = patch.count;
            output->initialPatch.normalBA = patch.normalBA;
            for (int i = 0; i < patch.count; ++i) {
                output->initialPatch.contacts[i] = patch.contacts[i];
                output->initialNormals[i] = normals[i];
            }
            output->initialReady = 1u;
        }
        if (fitted != hasFit
            || !projectMeshEnd(query, motion, fitted, margin, spacing, fields, distances, lane, patch, normals)) return;
        if (lane == 0u) {
            output->motion = motion;
            output->ready = 1u;
        }
    }

    void mesh_gather_end(uint pair, uint tile, uint lane, uint width, device const uint4* offsets,
                         device MeshSDFCachedWitness* scratch, threadgroup atomic_uint* edgeBins,
                         device const MeshSDFCollider* fields, device const float* distances,
                         device const float4* samples) const {
        const uint4 slots = offsets[pair];
        const bool hasFit = slots.z != UINT_MAX;
        if (!hasFit && slots.w == UINT_MAX) return;
        const uint2 shape = pairs[pair];
        const MeshSDFCollider a = fields[shape.x], b = fields[shape.y];
        const uint start = hasFit ? slots.z + fittedEdgeRecords(a, b) : reinterpret_cast<device uint*>(scratch + slots.w)[2];
        if (start == UINT_MAX) return;
        device const auto* input = reinterpret_cast<device const MeshProjectedEnd*>(scratch + start);
        if (!input->ready) return;
        const MeshSDFMotion motion = input->motion;
        const MeshSDFPair initial{sdf_shape(shape.x), sdf_shape(shape.y), uint2(0), uint2(0)};
        const float margin = shape_field(shape.x, 1u).w + shape_field(shape.y, 1u).w;
        if (!hasFit) {
            device const uint* header = reinterpret_cast<device const uint*>(scratch + slots.w);
            // The projected sweep and end-pose surface query write disjoint records.
            if (tile < MESH_WORK_TILES) {
                const uint address = header[1] & 0x7fffffffu;
                gatherIncidentSweep(initial, motion, margin, candidate_threshold(shape.x, shape.y), a, b, distances,
                                    samples, lane, width, tile, MESH_WORK_TILES,
                                    reinterpret_cast<device MeshSweepTile*>(scratch + address), nullptr, true);
            } else if (header[3] != UINT_MAX) {
                const uint surface = header[3], surfaceTile = tile - MESH_WORK_TILES;
                const MeshSDFPair end{meshSweepPose(initial.a, motion.shift[0], motion.spin[0], 1.f),
                                      meshSweepPose(initial.b, motion.shift[1], motion.spin[1], 1.f), uint2(0), uint2(0)};
                mesh_gather_surface(end, a, b, 0u, surfaceTile, lane, width, scratch + surface, distances, samples);
                mesh_gather_surface(end, a, b, 1u, surfaceTile, lane, width, scratch + surface + a.sampleRange.y,
                                    distances, samples);
            }
            return;
        }
        const float reach = projectedMeshEndReach(initial, motion, margin);
        const MeshSDFPair query{meshSweepPose(initial.a, motion.shift[0], motion.spin[0], 1.f),
                                meshSweepPose(initial.b, motion.shift[1], motion.spin[1], 1.f), uint2(0), uint2(0)};
        MeshPatchBin bins[meshPatchSlots];
        MeshEdgeSupports unused;
        unused.clear();
        gatherMeshFittedBins(query, reach, a, b, samples, distances, lane, width, true, nullptr, edgeBins,
                             0.f, FLT_MAX, 0.f, tile, meshFittedTiles, bins);
        device uint2* winners = reinterpret_cast<device uint2*>(scratch + start + projectedEndRecords());
        publishMeshFittedBins(bins, unused, winners + tile * meshFittedBinCount, lane, width);
    }

    void mesh_jobs(uint count, device uint4* offsets, device uint* jobs, device MeshSDFCachedWitness* scratch,
                   device const MeshSDFCollider* fields, device const float* distances) const {
        uint used = 0, length = 0;
        for (uint pair = 0; pair < count; ++pair) {
            offsets[pair] = uint4(UINT_MAX);
            const uint2 shape = pairs[pair];
            if (geometry_type(shape.x) != geometry_mesh_sdf || geometry_type(shape.y) != geometry_mesh_sdf) continue;
            const MeshSDFPair query{sdf_shape(shape.x), sdf_shape(shape.y), uint2(0), uint2(0)};
            if (meshPairBoundsSeparated(query, candidate_threshold(shape.x, shape.y))) continue;
            // Reserve the small translation veto for every job before
            // allocating larger, optional caches for individual pairs.
            const uint translation = translationRecords();
            if (translation > MESH_WORK_CAPACITY - used) continue;
            offsets[pair].w = used;
            device uint* header = reinterpret_cast<device uint*>(scratch + used);
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(header), 0u, memory_order_relaxed);
            header[1] = UINT_MAX;
            header[2] = UINT_MAX;
            header[3] = UINT_MAX;
            atomic_store_explicit(reinterpret_cast<device atomic_uint*>(header) + 4u, 0u, memory_order_relaxed);
            used += translation;
            jobs[++length] = pair;
        }
        // Fitted ranks and projected end poses are more expensive to
        // recompute than the raw sampled surface.
        for (uint index = 1u; index <= length; ++index) {
            const uint pair = jobs[index];
            const uint2 shape = pairs[pair];
            const MeshSDFPair query{sdf_shape(shape.x), sdf_shape(shape.y), uint2(0), uint2(0)};
            const MeshSDFCollider a = fields[shape.x], b = fields[shape.y];
            uint spanning = UINT_MAX;
            const bool fitted = !a.sampleBlocks.w && !b.sampleBlocks.w && meshKeepsDirections(query)
                && meshEnclosesShaft(query, a, b, distances, min(a.originVoxel.w, b.originVoxel.w), spanning);
            if (!fitted) continue;
            const uint records = fittedEdgeRecords(a, b) + projectedEndRecords() + fittedBinRecords();
            if (records > MESH_WORK_CAPACITY - used) continue;
            offsets[pair].z = used;
            used += records;
        }
        for (uint index = 1u; index <= length; ++index) {
            const uint pair = jobs[index];
            const uint2 shape = pairs[pair];
            const bool fitted = offsets[pair].z != UINT_MAX;
            const uint records = sweepRecords<MeshSweepTile>() + (fitted ? 0u : sweepRecords<MeshSweepFaceTile>());
            if (records > MESH_WORK_CAPACITY - used) continue;
            device uint* header = reinterpret_cast<device uint*>(scratch + offsets[pair].w);
            header[1] = used | (fitted ? 0u : 0x80000000u);
            used += records;
            if (!fitted && projectedEndRecords() <= MESH_WORK_CAPACITY - used) {
                header[2] = used;
                used += projectedEndRecords();
            }
        }
        for (uint index = 1u; index <= length; ++index) {
            const uint pair = jobs[index];
            const uint2 shape = pairs[pair];
            for (uint side = 0; side < 2u; ++side) {
                const uint samples = fields[shape[side]].sampleRange.y;
                if (samples == 0u || samples > MESH_WORK_CAPACITY - used) continue;
                offsets[pair][side] = used;
                used += samples;
            }
        }
        for (uint index = 1u; index <= length; ++index) {
            const uint pair = jobs[index];
            device uint* header = reinterpret_cast<device uint*>(scratch + offsets[pair].w);
            if (header[2] == UINT_MAX) continue;
            const uint2 shape = pairs[pair];
            const uint total = fields[shape.x].sampleRange.y + fields[shape.y].sampleRange.y;
            if (total == 0u || total > MESH_WORK_CAPACITY - used) continue;
            header[3] = used;
            used += total;
        }
        jobs[0] = length;
    }

    void collide_sdf(uint pair, uint lane, uint width, device const float* art, device const MeshSDFCollider* fields,
                     device const float* distances, device const float4* samples, threadgroup atomic_uint* edgeBins,
                     threadgroup MeshContactRow* rows, device const uint4* offsets,
                     device MeshSDFCachedWitness* scratch) {
        const uint2 shapes = pairs[pair];
        const uint kindX = geometry_type(shapes.x), kindY = geometry_type(shapes.y);
        if (kindX != geometry_mesh_sdf && kindY != geometry_mesh_sdf) return;
        const bool swap = kindX > kindY;
        const uint sa = swap ? shapes.y : shapes.x, sb = swap ? shapes.x : shapes.y;
        const NPCShape a = sdf_shape(sa), b = sdf_shape(sb);
        MeshSDFPair query{a, b, sdf_hull_range(sa, a.kind), sdf_hull_range(sb, b.kind)};
        const uint4 slots = MESH_WORK_CAPACITY > 0u ? offsets[pair] : uint4(UINT_MAX);
        for (uint side = 0; side < 2u; ++side) {
            if (slots[side] != UINT_MAX) query.surface[side] = scratch + slots[side];

        }
        if (slots.z != UINT_MAX) {
            query.fittedBins = reinterpret_cast<device const uint2*>(scratch + slots.z);
            query.fittedEdges = scratch + slots.z + fittedBinRecords();
            const uint start = slots.z + fittedEdgeRecords(fields[sa], fields[sb]);
            query.projectedEnd = reinterpret_cast<device const MeshProjectedEnd*>(scratch + start);
            query.endBins = reinterpret_cast<device const uint2*>(scratch + start + projectedEndRecords());
        }
        if (slots.w != UINT_MAX) {
            query.translation = reinterpret_cast<device const float2*>(scratch + slots.w) + 3u;
            query.translationVeto = reinterpret_cast<device atomic_uint*>(scratch + slots.w);
            device const uint* header = reinterpret_cast<device const uint*>(scratch + slots.w);
            const uint address = header[1];
            if (header[2] != UINT_MAX)
                query.projectedSweep = reinterpret_cast<device const MeshProjectedEnd*>(scratch + header[2]);
            if (header[3] != UINT_MAX) query.genericEndSurface = scratch + header[3];
            if (address != UINT_MAX) {
                device const auto* sweep = scratch + (address & 0x7fffffffu);
                query.incidentSweep = reinterpret_cast<device const MeshSweepTile*>(sweep);
                if (address >> 31u)
                    query.incidentFaces = reinterpret_cast<device const MeshSweepFaceTile*>(sweep + sweepRecords<MeshSweepTile>());
            }
        }
        query.workTiles = MESH_WORK_TILES;
        query.fittedTiles = meshFittedTiles;
        MeshContactOutput found{rows, 0u, float3(0)};
        const auto motion = sdf_motion(query, sa, sb, art);
        meshPairContactsForStep(query, motion, shape_field(sa,1u).w + shape_field(sb,1u).w,
            min(shape_field(sa,0u).w + shape_field(sb,0u).w, params.contact_gap), candidate_threshold(sa,sb),
            scene_f + SF_VERTS, fields, distances, samples, lane, width, found, edgeBins);
        const uint seed = hash(sa * 7919u + sb * 104729u);
        for (uint i = lane; i < found.count; i += width) {
            const MeshContactRow row = rows[i];
            const float3 aPoint = row.pointA, bPoint = row.pointB, normal = row.normal;
            emit(sa, sb, .5f * (aPoint + bPoint), normal, dot(normal, bPoint - aPoint), hash(seed ^ row.feature));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif

    void collide(uint pair, uint lane) {
        const uint2 shapes = pairs[pair];
#if HAS_MESH_SDF
        if (geometry_type(shapes.x) == geometry_mesh_sdf || geometry_type(shapes.y) == geometry_mesh_sdf) return;
#endif
        // Newton's pair order: shape A has the lower geometry type.
        const bool swap = geometry_type(shapes.x) > geometry_type(shapes.y);
        const uint sa = swap ? shapes.y : shapes.x, sb = swap ? shapes.x : shapes.y;
        const uint ha = uint(shape_field(sa, 0u).y);
        const uint hb = uint(shape_field(sb, 0u).y);
        const float3 pa = poses[P_SHAPE + sa * 2u].xyz;
        const float4 qa = poses[P_SHAPE + sa * 2u + 1u];
        const float3 pb = poses[P_SHAPE + sb * 2u].xyz;
        const float4 qb = poses[P_SHAPE + sb * 2u + 1u];
        const float threshold = candidate_threshold(sa, sb);
        const float4 rBA = multiply(conjugate(qa), qb);
        const float3 tBA = rotate_inverse(qa, pb - pa);
        const float4 rAB = conjugate(rBA);
        const float3 tAB = rotate_inverse(qb, pa - pb);
        const float4 ka = primitive(sa), kb = primitive(sb);

        if (agree(lane, ka.x == 4.0f || kb.x == 4.0f)) {
            if (lane == 0u) {
                if (geometry_type(sb) == geometry_convex) {
                    hull_on_plane(sa, sb, hb, pa, pb, qb, rotate(qa, float3(0, 0, 1)), threshold, 0u);
                } else {
                    plane_contacts(sa, sb, pa, qa, pb, qb, threshold, false);
                }
            }
            return;
        }
#if HAS_CURVED
        if (agree(lane, is_curved(geometry_type(sa)) || is_curved(geometry_type(sb)))) {
            if (lane == 0u) {
                Geometry a = geometry(sa), b = geometry(sb);
                a.scale = shape_field(sa, 6u).yzw;
                b.scale = shape_field(sb, 6u).yzw;
                NPCShape shapeA = query_shape(a, float3(0), float4(0, 0, 0, 1)), shapeB = query_shape(b, tBA, rBA);
                device const uint2* ranges = reinterpret_cast<device const uint2*>(scene_u + SU_HULL);
                device const float4* vertices = scene_f + SF_VERTS;
                NPCResult w;
                const bool analytic = (shapeA.kind == SHAPE_SPHERE || shapeB.kind == SHAPE_SPHERE)
                    && npcRoundCylinderWitness(shapeA, shapeB, ranges, vertices, w);
                if (!analytic) w = npcMPR(shapeA, shapeB, ranges, vertices);
                if (!analytic && !npcCorrectedMPRIsConsistent(w)) {
                    w = npcGJKWithIterationLimit(shapeA, shapeB, threshold, ranges, vertices, 64);
                    if (!w.valid || w.overlap) {
                        w = npcMPR(shapeB, shapeA, ranges, vertices);
                        if (npcCorrectedMPRIsConsistent(w)) {
                            float3 tmp = w.pointA; w.pointA = w.pointB; w.pointB = tmp; w.normalAB = -w.normalAB;
                        } else {
                            w = npcMPRWithEnlarge(shapeA, shapeB, ranges, vertices, max(0.001f, min(0.05f, threshold)));
                            if (!npcCorrectedMPRIsConsistent(w) &&
                                !npcRoundCylinderWitness(shapeA, shapeB, ranges, vertices, w)) {
                                store(&counters[CURVED_QUERY_STATUS], 1u);
                                return;
                            }
                        }
                    }
                }
                if (w.valid && w.signedDistance <= threshold) {
                    queue_manifold(sa, sb, a, b, pa, qa, rBA, tBA, w.pointA, w.pointB, w.normalAB, threshold);
                }
            }
            return;
        }
#endif
        if (agree(lane, ka.x != 0.0f && kb.x != 0.0f)) {
            if (lane == 0u) {
                primitive_pair(sa, sb, pa, qa, pb, qb, threshold);
            }
            return;
        }
        if (agree(lane, ka.x != 0.0f || kb.x != 0.0f)) {
            // One primitive against a hull: work in the hull's frame.
            const bool flip = ka.x != 0.0f;
            const uint hull_shape = flip ? sb : sa, primitive_shape = flip ? sa : sb;
            const uint h = flip ? hb : ha;
            const float4 pr = flip ? ka : kb;
            const float4 rq = flip ? rAB : rBA;
            const float3 rt = flip ? tAB : tBA;
            const float3 u = rotate(rq, float3(0, 0, pr.z));
            const float3 e0 = rt - u, e1 = rt + u;
            const FaceQuery fq = reduce(lane, face_query_segment(h, e0, e1, pr.y, lane));
            if (agree(lane, fq.separation > threshold)) {
                return;
            }
            const float3 wp = flip ? pb : pa;
            const float4 wq = flip ? qb : qa;
            // A box has a rectangular support face. Clipping the centerline gives
            // distinct, exact support points without sampling a tangent polygon.
            const bool clip_capsule = pr.x == 2.0f && geometry_type(hull_shape) == geometry_box;
            // A capsule core crossing a face plane can still miss the hull past an edge.
            if (agree(lane, fq.separation + pr.y > 1e-6f || (pr.x == 2.0f && !segment_hits_hull(h, e0, e1)))) {
                // Core outside the hull: face planes alone overstate overlap beside edges, so use
                // the exact closest features.
                const SegmentQuery mine = segment_hull_query(h, e0, e1, lane);
                if (lane == winning_lane(lane, mine.distance2, true)) {
                    shared_segment = mine;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u && pr.x == 2.0f && !clip_capsule) {
                    const SegmentQuery q = shared_segment;
                    const float d = sqrt(q.distance2);
                    if (d >= 1e-9f) {
                        const float3 nh = (q.on_hull - q.on_segment) / d;
                        capsule_hull(primitive_shape, hull_shape, flip ? pa : pb, flip ? qa : qb, wp, wq,
                                     q.on_segment + nh * 1e-4f, q.on_hull, nh, threshold);
                    }
                } else if (lane == 0u) {
                    const SegmentQuery q = shared_segment;
                    const float d = sqrt(q.distance2);
                    const float phi = d - pr.y;
                    const float3 n = (q.on_segment - q.on_hull) / max(d, 1e-9f);
                    if (phi > threshold || d < 1e-9f) {
                    } else if (dot(n, face_plane(first_face(h) + (clip_capsule ? q.face : fq.face)).xyz) >
                               (clip_capsule ? 0.9999f : 0.999f)) {
                        segment_on_face(hull_shape, primitive_shape, h, clip_capsule ? q.face : fq.face, e0, e1,
                                        pr.y, wp, wq, threshold, flip);
                    } else {
                        const uint sa2 = flip ? primitive_shape : hull_shape, sb2 = flip ? hull_shape : primitive_shape;
                        const float3 nw = rotate(wq, n);
                        const uint key =
                            hash(hash(sa2 * 7919u + sb2 * 104729u) ^ (q.face * 131u + q.kind * 17u + 0x9e37u));
                        emit(sa2, sb2, wp + rotate(wq, q.on_hull + n * (0.5f * phi)), flip ? -nw : nw, phi, key);
                    }
                }
                return;
            }
            if (lane == 0u && pr.x == 2.0f && !clip_capsule) {
                // Core inside the hull: the deeper endpoint against the least-penetrated face.
                const float4 plane = face_plane(first_face(h) + fq.face);
                const float3 x = dot(plane.xyz, e0) <= dot(plane.xyz, e1) ? e0 : e1;
                capsule_hull(primitive_shape, hull_shape, flip ? pa : pb, flip ? qa : qb, wp, wq, x - plane.xyz * 1e-4f,
                             x - plane.xyz * (dot(plane.xyz, x) - plane.w), -plane.xyz, threshold);
            } else if (lane == 0u) {
                segment_on_face(hull_shape, primitive_shape, h, fq.face, e0, e1, pr.y, wp, wq, threshold, flip);
            }
            return;
        }

        const FaceQuery fa = reduce(lane, face_query(ha, hb, rBA, tBA, lane));
        if (agree(lane, fa.separation > threshold)) {
            return;
        }
        const FaceQuery fb = reduce(lane, face_query(hb, ha, rAB, tAB, lane));
        if (agree(lane, fb.separation > threshold)) {
            return;
        }
        const Bodies bodies{scene_f};
        const int body_a = int(shape_field(sa, 0u).x), body_b = int(shape_field(sb, 0u).x);
        const bool flip_support = geometry_type(sa) == geometry_convex && bodies.is_fixed(body_b);
        if (geometry_type(sb) == geometry_convex && bodies.is_fixed(flip_support ? body_b : body_a)) {
            const uint support = flip_support ? hb : ha;
            const uint hull = flip_support ? ha : hb;
            const FaceQuery f = flip_support ? fb : fa;
            const uint face_index = first_face(support) + f.face;
            const float4 face = face_plane(face_index);
            const float3 normal = rotate(flip_support ? qb : qa, face.xyz);
            const float3 supportedGravity = world_gravity(params, poses, scene_f, flip_support ? body_a : body_b);
            const bool use_plane = lane == 0u && dot(normal, supportedGravity) < -0.98f * length(supportedGravity)
                                   && f.separation >= (flip_support ? fa : fb).separation - sat_tie
                                   && hull_over_face(support, face_index, hull, flip_support ? rAB : rBA,
                                                     flip_support ? tAB : tBA, face.xyz);
            if (agree(lane, use_plane)) {
                if (lane == 0u) {
                    hull_on_plane(flip_support ? sb : sa, flip_support ? sa : sb, hull,
                                  (flip_support ? pb : pa) + face.w * normal,
                                  flip_support ? pa : pb, flip_support ? qa : qb, normal, threshold, f.face + 1u);
                }
                return;
            }
        }
        const EdgeQuery no_edge{-1e30f, float3(0), float3(0), float3(0), float3(0), float3(0), 0u};
        EdgeQuery eq = no_edge;
        const bool small_hulls = agree(lane, vertex_count(ha) <= 16u && vertex_count(hb) <= 16u);
        if (!small_hulls) {
            // Face-only separating axes misjudge edge contacts on large hulls; use portal
            // refinement's normal instead, unless a face axis separates the hulls better (the
            // portal can take the far side of a thin wall in deep overlap).
            const float4 m = portal_refinement(ha, hb, rBA, tBA, 0.5f * threshold, lane);
            if (lane == 0u && m.w >= 0) {
                const float3 n = -m.xyz;
                const float sep = dot(n, tBA) + support_min(hb, rotate_inverse(rBA, n)) - support_max(ha, n);
                if (max(fa.separation, fb.separation) > sep + 1e-4f) {
                    hull_pair(sa, sb, ha, hb, pa, qa, rBA, tBA, threshold, fa, fb, no_edge);
                } else {
                    large_hull_pair(sa, sb, ha, hb, pa, qa, rBA, tBA, threshold, n);
                }
            }
            return;
        }
        // A point of one convex hull inside the other's eroded halfspaces
        // bounds separation on every unit axis. For a positive cutoff, two
        // points inside the respective hulls closer than cutoff also suffice.
        const float limit = min(threshold, max(fa.separation, fb.separation) + sat_tie);
        const bool other_side = lane >= 16u;
        const uint home = other_side ? hb : ha, visitor = other_side ? ha : hb, vi = lane % 16u;
        const float4 rot = other_side ? rAB : rBA;
        const float3 offset = other_side ? tAB : tBA;
        bool covered = false;
        if (one_simd && vi < vertex_count(visitor)) {
            float3 point = rotate(rot, hull_vertex(visitor, vi)) + offset;
            const float scale = 1.0f + length(offset) + length(abs(hull_centre(home)) + hull_half(home))
                                + length(abs(hull_centre(visitor)) + hull_half(visitor));
            const float eps = scale * 2e-6f;
            float erosion = max(0.0f, -limit) + eps;
            float step = 0.0f;
            if (limit > 0.0f) {
                const float4 ref = face_plane(first_face(home) + (other_side ? fb.face : fa.face));
                const float len = length(ref.xyz);
                step = max(0.0f, (dot(ref.xyz, point) - ref.w) / len + 2.0f * eps);
                point -= ref.xyz * (step / len);
            }
            covered = (limit <= 0.0f || step + eps < limit);
            for (uint f = 0; covered && f < face_count(home); f++) {
                const float4 plane = face_plane(first_face(home) + f);
                covered = dot(plane.xyz, point) - plane.w < -erosion * length(plane.xyz);
            }
        }
        const bool skip_edges = one_simd && simd_any(covered);
        if (skip_edges) {
            if (lane == 0u)
                hull_pair(sa, sb, ha, hb, pa, qa, rBA, tBA, threshold, fa, fb, no_edge);
            return;
        }
        const EdgeQuery mine = edge_query(ha, hb, rBA, tBA, lane);
        if (lane == winning_lane(lane, mine.separation, false)) {
            shared_edge = mine;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        eq = shared_edge;
        if (agree(lane, eq.separation > threshold)) {
            return;
        }
        if (lane == 0u) {
            hull_pair(sa, sb, ha, hb, pa, qa, rBA, tBA, threshold, fa, fb, eq);
        }
    }
};

// One threadgroup of 32 threads per candidate pair.
kernel void narrow_phase(const device float4* scene_f [[buffer(0)]],
                         const device uint* scene_u [[buffer(1)]],
                         const device float4* poses [[buffer(2)]],
                         const device float4* twists [[buffer(3)]],
                         device atomic_uint* counters [[buffer(4)]],
                         const device uint2* pairs [[buffer(5)]],
                         device float4* raw [[buffer(6)]],
                         constant StepParams& params [[buffer(15)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],
                         uint simd_width [[threads_per_simdgroup]],
#if PACK_MANIFOLDS || MESH_WORK_PASS == 2 || MESH_WORK_PASS == 3 || MESH_WORK_PASS == 4
                         uint3 groups [[threadgroups_per_grid]],
#endif
#if PACK_MANIFOLDS
                         device ManifoldJob* jobs [[buffer(19)]],
                         uint3 threads [[threads_per_threadgroup]],
#endif
#if MESH_SDF_PASS
                         device const float* art [[buffer(10)]],
                         device const MeshSDFCollider* fields [[buffer(21)]],
                         device const float* distances [[buffer(22)]],
                         device const float4* samples [[buffer(23)]],
                         device uint4* meshOffsets [[buffer(24)]],
                         device uint* meshJobs [[buffer(25)]],
                         device MeshSDFCachedWitness* meshScratch [[buffer(26)]],
#endif
                         constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], group.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], group.z);
    poses = batch_const_plane(poses, planeStrides[2], group.z);
    twists = batch_const_plane(twists, planeStrides[3], group.z);
    counters = batch_plane(counters, planeStrides[4], group.z);
    pairs = batch_const_plane(pairs, planeStrides[5], group.z);
    raw = batch_plane(raw, planeStrides[6], group.z);
#if MESH_SDF_PASS
    threadgroup atomic_uint edgeBins[meshEdgeSlots];
    threadgroup MeshContactRow meshRows[MESH_MANIFOLD_CAPACITY];
#endif
    threadgroup float lane_value[32];
    threadgroup uint lane_index[32];
    threadgroup float2 shared_best;
    threadgroup EdgeQuery shared_edge;
    threadgroup uint shared_flag;
    threadgroup SegmentQuery shared_segment;
    NarrowPhase narrow{scene_f,    scene_u,    poses,       twists,      params,      pairs,          counters,     raw,
                       simd_width == lanes, group.z == 0u, lane_value, lane_index, shared_best, shared_edge, shared_flag,
                       shared_segment, ManifoldJob{}};
#if PACK_MANIFOLDS
    // Sorting writes the new canonical contact list after all jobs have finished. When the
    // queue fills, the pair's original lane finishes its own patch immediately.
    jobs = batch_plane(jobs, planeStrides[19], group.z);
    constexpr uint capacity = MAXC * 6u * sizeof(float4) / sizeof(ManifoldJob);
#if BUILD_MANIFOLDS
    const uint count = min(load(&counters[15]), capacity);
    for (uint i = group.x * threads.x + lane; i < count; i += groups.x * threads.x) {
        narrow.job = jobs[i];
        narrow.run_manifold();
    }
    return;
#endif
#endif
    // The host dispatches a number of threadgroups it chooses, without knowing how many pairs the
    // broad phase found (reading that back would make the frame wait for the CPU). Each
    // threadgroup takes every narrow_groups-th pair, so every pair is examined whatever that
    // number is; it is fastest when there is a threadgroup per pair.
    const uint pair_count = min(load(&counters[0]), uint(MAXP));
#if MESH_SDF_PASS
    meshOffsets = batch_plane(meshOffsets, planeStrides[24], group.z);
    meshJobs = batch_plane(meshJobs, planeStrides[25], group.z);
    meshScratch = batch_plane(meshScratch, planeStrides[26], group.z);
#if MESH_WORK_PASS == 1
    if (lane == 0u) narrow.mesh_jobs(pair_count, meshOffsets, meshJobs, meshScratch, fields, distances);
    return;
#elif MESH_WORK_PASS == 2
    // Dispatch the expensive searches independently so a long edge tile
    // does not serialize the sweep on the same pair.
    const uint jobCount = meshJobs[0];
    const uint pairTiles = jobCount * MESH_WORK_TILES;
    const uint interleaved = 3u * pairTiles;
    const uint total = interleaved + jobCount * (meshFittedTiles - MESH_WORK_TILES);
    for (uint work = group.x; work < total; work += groups.x) {
        const bool additionalFit = work >= interleaved;
        const uint index = additionalFit ? pairTiles + work - interleaved : work / 3u;
        const uint job = index % jobCount, tile = index / jobCount;
        narrow.mesh_work(meshJobs[1u + job], tile, additionalFit ? 1u : work % 3u, lane, simd_width,
                         meshOffsets, meshScratch, batch_const_plane(art, planeStrides[10], group.z),
                         edgeBins, fields, distances, samples);
    }
    return;
#elif MESH_WORK_PASS == 3
    for (uint job = group.x; job < meshJobs[0]; job += groups.x)
        narrow.mesh_project_end(meshJobs[1u + job], lane, simd_width, meshOffsets, meshScratch,
                                batch_const_plane(art, planeStrides[10], group.z), edgeBins, fields, distances, samples);
    return;
#elif MESH_WORK_PASS == 4
    const uint jobCount = meshJobs[0];
    for (uint work = group.x; work < jobCount * meshFittedTiles; work += groups.x) {
        const uint tile = work / jobCount;
        const uint pair = meshJobs[1u + work % jobCount];
        narrow.mesh_gather_end(pair, tile, lane, simd_width, meshOffsets, meshScratch, edgeBins, fields, distances, samples);
    }
    return;
#endif
#endif
    for (uint pair = group.x; pair < pair_count; pair += params.narrow_groups) {
#if MESH_SDF_PASS
        narrow.collide_sdf(pair, lane, simd_width, batch_const_plane(art, planeStrides[10], group.z), fields, distances, samples, edgeBins, meshRows, meshOffsets, meshScratch);
#else
        narrow.job = ManifoldJob{};
        narrow.collide(pair, lane);
        if (narrow.job.pending) {
#if PACK_MANIFOLDS
            const uint slot = fetch_add(&counters[15], 1u);
            if (slot < capacity) {
                jobs[slot] = narrow.job;
                continue;
            }
#endif
            narrow.run_manifold();
        }
#endif
    }
}
