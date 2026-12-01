// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// A bounded flat manifold in canonical candidate order. Geometry and identity
// stay in the detection buffer; the schedule owns the retained-point mask.
struct FlatSupportPoints {
    enum : int { slots = 1 };
    const device float4* contacts;
    device atomic_uint* order;
    device atomic_uint* kept;
    bool includes(int) const { return true; }
    uint index(int id) const { return atomic_load_explicit(order + id, memory_order_relaxed); }
    uint2 shapes(int id) const {
        return ManifoldContactIDs::from_storage(contacts[5u * index(id) + 2u]).words.yz;
    }
    bool read(int id, thread float3& n, thread float3& p, thread float& gap) const {
        const uint contact = index(id);
        const float4 point = contacts[5u * contact];
        n = contacts[5u * contact + 1u].xyz;
        p = point.xyz;
        gap = point.w;
        return true;
    }
    void drop(int id) const { atomic_store_explicit(kept + id, 0u, memory_order_relaxed); }
};

constant constexpr int REDUCE_KEEP = 4;
constant constexpr int REDUCE_GROUPS = 4;
constant constexpr float REDUCE_COS = 0.95f;

// A compact compound manifold keeps the deepest point, the farthest point,
// the widest triangle and its opposite witness in each normal group.
// Readers expose the native contact order and mark discarded slots in place.
template <typename View>
inline void reduce_support_polygon(View view, int first, int end) {
    int active = 0;
#define REDUCE_FOR_EACH(BODY)                                      \
    for (int q = first; q < end; ++q) {                            \
        if (!view.includes(q)) continue;                           \
        for (int k = 0; k < View::slots; ++k) {                    \
            const int id = q * View::slots + k;                    \
            float3 n, point; float gap;                            \
            if (!view.read(id, n, point, gap)) continue;           \
            BODY                                                   \
        }                                                          \
    }
    // Common compound-foot contacts all share the deepest point's normal group.
    // For a small group, keep its witnesses in slot order while scoring the same
    // four support points as the general multi-normal walk below.
    constexpr int shortLimit = 16;
    float3 points[shortLimit];
    float3 normals[shortLimit];
    int slots[shortLimit];
    int deepestSlot = 0;
    float minimumGap = INFINITY;
    REDUCE_FOR_EACH({
        if (active < shortLimit) {
            points[active] = point;
            normals[active] = n;
            slots[active] = id;
            if (gap < minimumGap) {
                minimumGap = gap;
                deepestSlot = active;
            }
        }
        active++;
    })
    if (active <= REDUCE_KEEP)
        return;
    if (active <= shortLimit) {
        float3 nr = normals[deepestSlot], origin = points[deepestSlot];
        bool single = true;
        int farthest = -1;
        float farScore = -1;
        for (int k = 0; k < active; k++) {
            single = single && dot(normals[k], nr) >= REDUCE_COS;
            float3 d = points[k] - origin;
            d -= dot(d, nr) * nr;
            float score = dot(d, d);
            if (k != deepestSlot && score > farScore) {
                farthest = k;
                farScore = score;
            }
        }
        if (single && farthest >= 0) {
            float3 edge = points[farthest] - origin;
            int widest = -1;
            float best = -1, side = 0;
            for (int k = 0; k < active; k++) {
                float area = dot(cross(edge, points[k] - origin), nr);
                if (k != deepestSlot && k != farthest && fabs(area) > best) {
                    best = fabs(area);
                    side = area;
                    widest = k;
                }
            }
            int across = -1, fallback = -1;
            float far = -1;
            best = -1;
            for (int k = 0; k < active; k++) {
                if (k == deepestSlot || k == farthest || k == widest)
                    continue;
                float3 d = points[k] - origin;
                float area = dot(cross(edge, d), nr);
                if (area * side < 0 && fabs(area) > best) {
                    best = fabs(area);
                    across = k;
                }
                d -= dot(d, nr) * nr;
                if (dot(d, d) > far) {
                    far = dot(d, d);
                    fallback = k;
                }
            }
            if (across < 0)
                across = fallback;
            for (int k = 0; k < active; k++) {
                if (k == deepestSlot || k == farthest || k == widest || k == across)
                    continue;
                int id = slots[k];
                view.drop(id);
            }
            return;
        }
    }
    float3 groupNormal[REDUCE_GROUPS];
    int kept[REDUCE_GROUPS * REDUCE_KEEP];
    int groups = 0;
    for (int i = 0; i < REDUCE_GROUPS * REDUCE_KEEP; i++)
        kept[i] = -1;
    // The group a contact belongs to: the first whose normal it is near (groups found so far).
#define REDUCE_GROUP_OF(N, OUT)                                                                                        \
OUT = -1;                                                                                                          \
for (int g2 = 0; g2 < groups; g2++)                                                                                \
    if (dot(N, groupNormal[g2]) >= REDUCE_COS) {                                                                   \
        OUT = g2;                                                                                                  \
        break;                                                                                                     \
    }
    for (; groups < REDUCE_GROUPS; groups++) {
        // Deepest contact in no group yet: the next group's reference.
        int deepest = -1;
        float deepestGap = INFINITY;
        float3 deepestNormal = 0, deepestPoint = 0;
        REDUCE_FOR_EACH({
            int g;
            REDUCE_GROUP_OF(n, g)
            if (g < 0 && gap < deepestGap) {
                deepestGap = gap;
                deepest = id;
                deepestNormal = n;
                deepestPoint = point;
            }
        })
        if (deepest < 0)
            break;
        groupNormal[groups] = deepestNormal;
        int me = groups;
        thread int* keep = kept + me * REDUCE_KEEP;
        keep[0] = deepest;
        float3 nr = deepestNormal, p1 = deepestPoint;
        // Farthest from the deepest, in the contact plane.
        float best = -1;
        float3 p2 = p1;
        int groupsSoFar = groups + 1;
        REDUCE_FOR_EACH({
            int g = -1;
            for (int g2 = 0; g2 < groupsSoFar; g2++)
                if (dot(n, groupNormal[g2]) >= REDUCE_COS) {
                    g = g2;
                    break;
                }
            float3 d = point - p1;
            d -= dot(d, nr) * nr;
            float score = dot(d, d);
            if (g == me && id != deepest && score > best) {
                best = score;
                keep[1] = id;
                p2 = point;
            }
        })
        // Widest triangle with those two, then the point across its first edge.
        float side = 0;
        best = -1;
        float3 edge = p2 - p1;
        REDUCE_FOR_EACH({
            int g = -1;
            for (int g2 = 0; g2 < groupsSoFar; g2++)
                if (dot(n, groupNormal[g2]) >= REDUCE_COS) {
                    g = g2;
                    break;
                }
            float area = dot(cross(edge, point - p1), nr);
            if (g == me && id != keep[0] && id != keep[1] && fabs(area) > best) {
                best = fabs(area);
                keep[2] = id;
                side = area;
            }
        })
        best = -1;
        int fallback = -1;
        float fallbackScore = -1;
        REDUCE_FOR_EACH({
            int g = -1;
            for (int g2 = 0; g2 < groupsSoFar; g2++)
                if (dot(n, groupNormal[g2]) >= REDUCE_COS) {
                    g = g2;
                    break;
                }
            if (g == me && id != keep[0] && id != keep[1] && id != keep[2]) {
                float area = dot(cross(edge, point - p1), nr);
                if (area * side < 0 && fabs(area) > best) {
                    best = fabs(area);
                    keep[3] = id;
                }
                float3 d = point - p1;
                d -= dot(d, nr) * nr;
                if (dot(d, d) > fallbackScore) {
                    fallbackScore = dot(d, d);
                    fallback = id;
                }
            }
        })
        if (keep[3] < 0)
            keep[3] = fallback;
    }
    // Switch off every grouped contact that was not kept.
    REDUCE_FOR_EACH({
        int g;
        REDUCE_GROUP_OF(n, g)
        if (g >= 0) {
            bool keepIt = false;
            for (int j = 0; j < REDUCE_KEEP; j++)
                keepIt = keepIt || kept[g * REDUCE_KEEP + j] == id;
            if (!keepIt)
                view.drop(id);
        }
        (void)gap;
        (void)point;
    })
#undef REDUCE_GROUP_OF
#undef REDUCE_FOR_EACH
}
