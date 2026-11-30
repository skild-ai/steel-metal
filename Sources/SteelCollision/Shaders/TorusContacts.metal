#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Tori: the serial producer's analytic torus pairs (a torus with a sphere,
// box, capsule, torus or plane). Newton has no torus and the shared pair
// narrow phase (PackedNarrowPhase.metal) none either, so these stay here;
// a torus never meets a hull or a curved shape (validateTorusHullPairs).
// Every routine fills `out` with world witnesses (xA on collider A, xB on B),
// a feature id per contact and one normal from B toward A.
// ============================================================================

inline float3 npClosestOnSegment(float3 p, float3 a, float3 b) {
    float3 ab = b - a;
    float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12f), 0.0f, 1.0f);
    return a + ab * t;
}

struct TorusFrame {
    float3 center; // world
    float3 axis;   // world (unit)
    float3 u, v;   // spine plane basis
    float R, r;
};

inline TorusFrame torusFrame(float3 pos, float4 q, float R, float r) {
    TorusFrame t;
    t.center = pos;
    t.axis = q_rotate(q, float3(0, 0, 1));
    t.u = abs(t.axis.x) > abs(t.axis.z) ? float3(-t.axis.y, t.axis.x, 0) : float3(0, -t.axis.z, t.axis.y);
    t.u = normalize(t.u);
    t.v = cross(t.axis, t.u);
    t.R = R;
    t.r = r;
    return t;
}

inline float3 torusProjSpine(TorusFrame t, float3 p) {
    float3 d = p - t.center;
    d -= t.axis * dot(t.axis, d);
    float l = length(d);
    return l < 1e-6f ? t.center + t.u * t.R : t.center + d / l * t.R;
}

// One torus contact sample.
struct TorusHit {
    float3 xT;        // point on torus surface
    float3 xO;        // point on other shape
    float3 n;         // other -> torus
    float separation; // signed surface gap (negative = penetration)
    uint feature;
};

// Spine samples of the torus-vs-shape search.
#define TORUS_SPINE_SAMPLES 32
// Contacts kept per torus pair; each masks +-3 neighbouring samples (45 deg).
#define TORUS_MAX_HITS 4

inline void npTorusPairContacts(thread const NPPair& p, thread const CollisionParams& P, thread NPPairContacts& out) {
    out.count = 0;
    TorusHit hits[TORUS_MAX_HITS];
    int nHits = 0;
    bool tIsA = p.stA == SHAPE_TORUS;
    float4 shapeT = tIsA ? p.shapeA : p.shapeB;
    float4 shapeO = tIsA ? p.shapeB : p.shapeA;
    float4 qT = tIsA ? p.qA : p.qB;
    float4 qO = tIsA ? p.qB : p.qA;
    float3 pT = tIsA ? p.centerA : p.centerB;
    float3 pO = tIsA ? p.centerB : p.centerA;
    TorusFrame T = torusFrame(pT, qT, shapeT.x, shapeT.y);

    uint otherType = tIsA ? p.stB : p.stA;
    // Detection margin: catch fast approaches before deep penetration.
    float detectM = max(P.collisionMargin, 0.8f * T.r);

    if (otherType == SHAPE_SPHERE) {
        // torus - sphere (exact closed form)
        float rs = shapeO.x * 0.5f;
        float3 spine = torusProjSpine(T, pO);
        float3 d = pO - spine;
        float dist = length(d);
        if (dist <= T.r + rs + detectM) {
            float3 n = dist > 1e-6f ? d / dist : float3(0, 0, 1); // torus -> sphere
            hits[0].xT = spine + n * T.r;
            hits[0].xO = pO - n * rs;
            hits[0].n = -n; // other -> torus
            hits[0].separation = dist - T.r - rs;
            hits[0].feature = 0;
            nHits = 1;
        }
    } else {
        // torus vs torus/box/capsule: sample the spine densely; each sample
        // has an exact closest point on the other shape. Pick the deepest
        // angularly spread candidates, then refine with two alternating
        // projection steps. Deterministic and stable.
        float dists[TORUS_SPINE_SAMPLES];
        float3 closest[TORUS_SPINE_SAMPLES];
        bool isBox = otherType == SHAPE_BOX;
        bool isCap = otherType == SHAPE_CAPSULE;
        TorusFrame T2;
        float4 qOc = q_conj(qO);
        float3 halfO = shapeO.xyz * 0.5f;
        float otherR = 0.0f;
        float3 cs0 = float3(0), cs1 = float3(0);
        if (isCap) {
            float chalf = shapeO.x * 0.5f;
            float3 axO = q_rotate(qO, float3(0, 0, 1));
            cs0 = pO - axO * chalf;
            cs1 = pO + axO * chalf;
            otherR = shapeO.y;
        } else if (!isBox) {
            T2 = torusFrame(pO, qO, shapeO.x, shapeO.y);
            otherR = T2.r;
        }

        for (int i = 0; i < TORUS_SPINE_SAMPLES; i++) {
            float ang = float(i) / float(TORUS_SPINE_SAMPLES) * 2.0f * M_PI_F;
            float3 q = T.center + (T.u * cos(ang) + T.v * sin(ang)) * T.R;
            float3 b;
            if (isBox) {
                b = q_rotate(qO, clamp(q_rotate(qOc, q - pO), -halfO, halfO)) + pO;
            } else if (isCap) {
                b = npClosestOnSegment(q, cs0, cs1);
            } else {
                b = torusProjSpine(T2, q);
            }
            closest[i] = b;
            dists[i] = distance(q, b);
        }

        // Greedy: deepest first, then deepest with >= 45 deg separation.
        bool used[TORUS_SPINE_SAMPLES];
        for (int i = 0; i < TORUS_SPINE_SAMPLES; i++)
            used[i] = false;
        for (int pick = 0; pick < TORUS_MAX_HITS; pick++) {
            int best = -1;
            float bd = FLT_MAX;
            for (int i = 0; i < TORUS_SPINE_SAMPLES; i++) {
                if (used[i])
                    continue;
                if (dists[i] < bd) {
                    bd = dists[i];
                    best = i;
                }
            }
            if (best < 0)
                break;
            if (bd - T.r - otherR > detectM)
                break;
            // Mask neighbours within 45 degrees.
            for (int k = -3; k <= 3; k++) {
                used[(best + k + TORUS_SPINE_SAMPLES) % TORUS_SPINE_SAMPLES] = true;
            }

            // Refine: two alternating projection steps from this sample.
            float ang = float(best) / float(TORUS_SPINE_SAMPLES) * 2.0f * M_PI_F;
            float3 q = T.center + (T.u * cos(ang) + T.v * sin(ang)) * T.R;
            float3 b = closest[best];
            for (int it2 = 0; it2 < 2; it2++) {
                q = torusProjSpine(T, b);
                if (isBox) {
                    b = q_rotate(qO, clamp(q_rotate(qOc, q - pO), -halfO, halfO)) + pO;
                } else if (isCap) {
                    b = npClosestOnSegment(q, cs0, cs1);
                } else {
                    b = torusProjSpine(T2, q);
                }
            }
            float3 d = q - b;
            float dist = length(d);
            float3 n;
            float3 xO_ = b;
            if (dist < 1e-6f) {
                if (isBox) {
                    // Spine inside the box: face ejection with true depth.
                    float3 lb = q_rotate(qOc, q - pO);
                    float3 pen = halfO - fabs(lb);
                    int axisI = 0;
                    if (pen.y < pen[axisI])
                        axisI = 1;
                    if (pen.z < pen[axisI])
                        axisI = 2;
                    float3 nl = float3(0);
                    nl[axisI] = lb[axisI] >= 0.0f ? 1.0f : -1.0f;
                    n = q_rotate(qO, nl);
                    xO_ = q + n * pen[axisI];
                } else if (isCap) {
                    n = normalize(cross(T.axis, normalize(cs1 - cs0)) + float3(1e-4f, 0, 0));
                } else {
                    n = normalize(cross(T.axis, T2.axis) + float3(1e-4f, 0, 0));
                }
            } else {
                if (dist - T.r - otherR > detectM)
                    continue;
                n = d / dist; // other -> torus
            }
            hits[nHits].xT = q - n * T.r;
            hits[nHits].xO = xO_ + (isBox ? float3(0) : n * otherR);
            hits[nHits].n = n;
            hits[nHits].separation = dist - T.r - otherR;
            hits[nHits].feature = uint(best);
            nHits++;
        }
    }

    if (nHits == 0)
        return;

    // The deepest contact's normal defines the manifold normal.
    int deep = 0;
    float minSeparation = FLT_MAX;
    for (int h = 0; h < nHits; h++) {
        if (hits[h].separation < minSeparation) {
            minSeparation = hits[h].separation;
            deep = h;
        }
    }
    float3 nTorus = hits[deep].n; // other -> torus
    // A box threaded through a torus can yield opposing face samples. One
    // manifold carries one separating normal, so compact to the deepest
    // coherent patch instead of applying unrelated witnesses through it.
    int coherentHits = 0;
    for (int h = 0; h < nHits; h++) {
        if (dot(hits[h].n, nTorus) > 0.5f) {
            hits[coherentHits++] = hits[h];
        }
    }
    nHits = coherentHits;

    out.count = nHits;
    out.normalBA = tIsA ? nTorus : -nTorus;
    for (int i = 0; i < nHits; i++) {
        out.contacts[i].xA = tIsA ? hits[i].xT : hits[i].xO;
        out.contacts[i].xB = tIsA ? hits[i].xO : hits[i].xT;
        out.contacts[i].feature = hits[i].feature;
    }
}

// A torus on a plane: the deepest point of its tube along the plane normal, or four points of a
// level ring. `reach` is the pair's contact margin.
inline void npTorusPlaneContacts(thread const NPPair& p, float reach, thread NPPairContacts& out) {
    const bool planeA = p.stA == SHAPE_PLANE;
    out.count = 0;
    const float3 origin = planeA ? p.centerA : p.centerB, center = planeA ? p.centerB : p.centerA;
    const float4 rotation = planeA ? p.qB : p.qA;
    const float3 n = q_rotate(planeA ? p.qA : p.qB, float3(0, 0, 1));
    const float4 shape = planeA ? p.shapeB : p.shapeA;
    // Precomputed pairs bypass broad-phase distance culling.
    const float centerGap = dot(center - origin, n);
    if (centerGap > shape.w + reach + 4 * FLT_EPSILON * max(abs(centerGap), shape.w)) return;
    const float3 localN = q_rotate(q_conj(rotation), n), size = shape.xyz;
    out.normalBA = planeA ? -n : n;
    const float radial = length(localN.xy);
    const uint count = radial <= 1e-6f ? 4u : 1u;
    for (uint k = 0; k < count; ++k) {
        const float2 ray = radial > 1e-6f ? -localN.xy / radial
            : (k == 0 ? float2(1, 0) : k == 1 ? float2(0, 1) : k == 2 ? float2(-1, 0) : float2(0, -1));
        const float3 local = float3(ray * size.x, 0) - localN * size.y;
        const float3 point = center + q_rotate(rotation, local);
        const float gap = dot(point - origin, n);
        if (gap > reach) continue;
        const float3 projected = point - gap * n;
        out.contacts[out.count++] = {planeA ? projected : point, planeA ? point : projected, k};
    }
}
