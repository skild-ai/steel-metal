// Exact first contact for translating mesh surfaces. A common separating normal
// may support several disconnected faces at different heights within the pair.
struct MeshCastTriangle {
    float3 point[3];

    float3 edge(uint i) const { return point[(i + 1u) % 3u] - point[i]; }
    float3 normal() const { return cross(edge(0), edge(1)); }
    float3 lower() const { return min(point[0], min(point[1], point[2])); }
    float3 upper() const { return max(point[0], max(point[1], point[2])); }
    float2 project(float3 n) const {
        const float a = dot(point[0], n), b = dot(point[1], n), c = dot(point[2], n);
        return float2(min(a, min(b, c)), max(a, max(b, c)));
    }
};

inline MeshCastTriangle meshCastTriangle(device const float4* data, uint address) {
    return {{data[address].xyz, data[address + 1u].xyz, data[address + 2u].xyz}};
}

inline bool meshCastAxis(thread const MeshCastTriangle& a,
                         thread const MeshCastTriangle& b,
                         float3 delta,
                         float3 axis,
                         float tolerance,
                         thread float2& interval) {
    const float magnitude = length(axis);
    if (magnitude < 1.e-16f)
        return true;
    const float3 n = axis / magnitude;
    const float speed = dot(n, delta);
    const float2 source = a.project(n), target = b.project(n);
    const float lo = target.x - source.y, hi = target.y - source.x;
    if (abs(speed) < tolerance)
        return lo <= tolerance && hi >= -tolerance;
    const float2 crossing = float2(lo, hi) / speed;
    interval.x = max(interval.x, min(crossing.x, crossing.y));
    interval.y = min(interval.y, max(crossing.x, crossing.y));
    return interval.x <= interval.y + 2.f * FLT_EPSILON;
}

inline float meshTriangleCast(thread const MeshCastTriangle& a,
                              thread const MeshCastTriangle& b,
                              float3 delta,
                              float3 direction,
                              float end,
                              float tolerance) {
    float2 time(0.f, end);
    for (uint i = 0; i < 3u; ++i) {
        // Projected edge normals also separate triangles coplanar at impact.
        if (!meshCastAxis(a, b, delta, cross(direction, a.edge(i)), tolerance, time)
            || !meshCastAxis(a, b, delta, cross(direction, b.edge(i)), tolerance, time))
            return FLT_MAX;
    }
    if (!meshCastAxis(a, b, delta, a.normal(), tolerance, time)
        || !meshCastAxis(a, b, delta, b.normal(), tolerance, time))
        return FLT_MAX;
    for (uint i = 0; i < 3u; ++i)
        for (uint j = 0; j < 3u; ++j)
            if (!meshCastAxis(a, b, delta, cross(a.edge(i), b.edge(j)), tolerance, time))
                return FLT_MAX;
    return time.x;
}

inline float meshCross2(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}

// Vertices within roundoff of a triangle's supporting plane define a point,
// line or face. Hulls are in the tangent plane shared across this impact.
struct MeshCastFeature {
    float2 vertices[3];
    uint count;

    bool contains(float2 point, float tolerance) const {
        if (count == 1u)
            return length_squared(point - vertices[0]) <= tolerance * tolerance;
        if (count == 2u) {
            const float2 edge = vertices[1] - vertices[0];
            const float t = clamp(dot(point - vertices[0], edge) / max(length_squared(edge), 1.e-30f), 0.f, 1.f);
            return length_squared(point - mix(vertices[0], vertices[1], t)) <= tolerance * tolerance;
        }
        const float orientation = meshCross2(vertices[1] - vertices[0], vertices[2] - vertices[0]);
        for (uint i = 0; i < 3u; ++i) {
            const float2 edge = vertices[(i + 1u) % 3u] - vertices[i];
            if (copysign(1.f, orientation) * meshCross2(edge, point - vertices[i]) < -tolerance * length(edge))
                return false;
        }
        return true;
    }
};

inline MeshCastFeature
meshCastFeature(thread const MeshCastTriangle& triangle, float height, float3 n, float3 u, float3 v, float tolerance) {
    MeshCastFeature feature = {};
    for (uint i = 0; i < 3u; ++i) {
        const float3 p = triangle.point[i];
        if (abs(dot(p, n) - height) <= tolerance)
            feature.vertices[feature.count++] = float2(dot(p, u), dot(p, v));
    }
    return feature;
}

struct MeshCastFootprint {
    float score[8];
    float3 point[8];
    uint id[8];

    void clear() {
        for (uint k = 0; k < 8u; ++k) {
            score[k] = -FLT_MAX;
            point[k] = float3(0);
            id[k] = UINT_MAX;
        }
    }

    void offer(float2 uv, float height, uint feature) {
        const float value[8] = {uv.x, uv.x + uv.y, uv.y, uv.y - uv.x, -uv.x, -uv.x - uv.y, -uv.y, uv.x - uv.y};
        for (uint k = 0; k < 8u; ++k) {
            if (value[k] > score[k] || (value[k] == score[k] && feature < id[k])) {
                score[k] = value[k];
                point[k] = float3(uv, height);
                id[k] = feature;
            }
        }
    }

    // The finite footprint is the intersection of the two supporting features.
    void intersect(
        thread const MeshCastFeature& a, thread const MeshCastFeature& b, float height, uint face, float tolerance) {
        if (!a.count || !b.count)
            return;
        for (uint i = 0; i < a.count; ++i)
            if (b.contains(a.vertices[i], tolerance))
                offer(a.vertices[i], height, face ^ i);
        for (uint j = 0; j < b.count; ++j)
            if (a.contains(b.vertices[j], tolerance))
                offer(b.vertices[j], height, face ^ (3u + j));
        const uint edgesA = a.count == 3u ? 3u : a.count - 1u, edgesB = b.count == 3u ? 3u : b.count - 1u;
        for (uint i = 0; i < edgesA; ++i) {
            const float2 x = a.vertices[i], dx = a.vertices[(i + 1u) % a.count] - x;
            for (uint j = 0; j < edgesB; ++j) {
                const float2 y = b.vertices[j], dy = b.vertices[(j + 1u) % b.count] - y;
                const float determinant = meshCross2(dx, dy);
                if (abs(determinant) <= FLT_EPSILON * length(dx) * length(dy))
                    continue;
                const float s = meshCross2(y - x, dy) / determinant, t = meshCross2(y - x, dx) / determinant;
                if (s >= 0.f && s <= 1.f && t >= 0.f && t <= 1.f)
                    offer(x + s * dx, height, face ^ (6u + 3u * i + j));
            }
        }
    }
};

inline bool meshTranslationPlaneContacts(thread const MeshSDFPair& pair,
                                         thread const MeshSDFMotion& motion,
                                         float margin,
                                         device const MeshSDFCollider* fields,
                                         device const float4* data,
                                         uint lane,
                                         uint width,
                                         thread NPPairContacts& contacts,
                                         thread float3* normals) {
    if (margin > 0.f)
        return false;
    const uint side = length_squared(motion.shift[1]) >= length_squared(motion.shift[0]) ? 1u : 0u;
    const NPCShape source = side ? pair.b : pair.a, target = side ? pair.a : pair.b;
    const MeshSDFCollider a = fields[source.collider], b = fields[target.collider];
    const float3 movement = motion.shift[side] - motion.shift[1u - side];
    const float travel = length(movement);
    if (travel < max(a.originVoxel.w, b.originVoxel.w))
        return false;
    const float tolerance = 8.f * FLT_EPSILON * max(source.dimensions.w + target.dimensions.w, travel);
    if (source.dimensions.w * length(motion.spin[side]) + target.dimensions.w * length(motion.spin[1u - side])
        > tolerance)
        return false;

    const float4 inverse = q_conj(target.rotation), rotation = q_mul(inverse, source.rotation);
    const float3 offset = q_rotate(inverse, source.center - target.center), delta = q_rotate(inverse, movement);
    const float3 n = -delta / travel;
    const float3 u = normalize(cross(n, abs(n.x) < .8f ? float3(1, 0, 0) : float3(0, 1, 0))), v = cross(n, u);
    const float timeTolerance = 2.f * tolerance / travel;
    float first = FLT_MAX, incompatible = FLT_MAX, footprintTime = FLT_MAX;
    MeshCastFootprint footprint;
    footprint.clear();
    uint node = a.triangleTree.x, ordinal = 0u;
    while (node < a.triangleTree.y) {
        const uint count = as_type<uint>(data[node + 1u].w);
        node += 2u;
        const uint firstIndex = (lane + width - ordinal % width) % width;
        for (uint index = firstIndex; index < count; index += width) {
            const uint triangle = node + 3u * index;
            MeshCastTriangle src = meshCastTriangle(data, triangle);
            for (uint i = 0; i < 3u; ++i)
                src.point[i] = offset + q_rotate(rotation, src.point[i]);
            const float3 lower = src.lower() + min(delta, float3(0)) - tolerance;
            const float3 upper = src.upper() + max(delta, float3(0)) + tolerance;
            const float height = src.project(n).x;
            uint other = b.triangleTree.x;
            while (other < b.triangleTree.y) {
                const float4 lo = data[other], hi = data[other + 1u];
                if (any(lower > hi.xyz) || any(upper < lo.xyz)) {
                    other = as_type<uint>(lo.w);
                    continue;
                }
                const uint leafCount = as_type<uint>(hi.w);
                other += 2u;
                for (uint j = 0; j < leafCount; ++j, other += 3u) {
                    const MeshCastTriangle dst = meshCastTriangle(data, other);
                    if (any(dst.upper() < lower) || any(dst.lower() > upper))
                        continue;
                    const float level = dst.project(n).y, gap = height - level;
                    const float end = min(1.f, first + timeTolerance);
                    if (gap > travel * end + tolerance)
                        continue;
                    const float hit = meshTriangleCast(src, dst, delta, n, end, tolerance);
                    if (hit == FLT_MAX)
                        continue;
                    first = min(first, hit);
                    // Every simultaneous hit must admit this physical separating
                    // plane, including side faces at an edge of the support.
                    if (gap - hit * travel < -2.f * tolerance) {
                        incompatible = min(incompatible, hit);
                        continue;
                    }
                    if (hit > footprintTime + timeTolerance)
                        continue;
                    if (hit + timeTolerance < footprintTime)
                        footprint.clear();
                    footprintTime = min(footprintTime, hit);
                    const auto featureA = meshCastFeature(src, height, n, u, v, tolerance);
                    const auto featureB = meshCastFeature(dst, level, n, u, v, tolerance);
                    footprint.intersect(featureA, featureB, .5f * (height + level),
                                        triangle * 0x9e3779b1u ^ other * 0x85ebca6bu, tolerance);
                }
            }
        }
        node += 3u * count;
        ordinal += count;
    }
    first = simd_min(first);
    if (first == FLT_MAX || simd_min(incompatible) <= first + timeTolerance)
        return false;
    const float4 toA = q_conj(pair.a.rotation);
    const float3 normal = q_rotate(toA, q_rotate(target.rotation, side ? n : -n));
    MeshSDFWitness selected[8];
    uint kept = 0u;
    for (uint k = 0; k < 8u; ++k) {
        const float score = footprintTime <= first + timeTolerance ? footprint.score[k] : -FLT_MAX;
        const float best = simd_max(score);
        if (best == -FLT_MAX)
            continue;
        const float3 p = footprint.point[k], midpoint = p.x * u + p.y * v + p.z * n;
        const MeshSDFWitness local = {
            q_rotate(toA, target.center - pair.a.center + q_rotate(target.rotation, midpoint)), normal, first * travel,
            (1u << 31) | (side << 29) | (footprint.id[k] & 0x1fffffffu)};
        const auto witness = selectMeshWitness(local, score, best, lane, width);
        bool duplicate = false;
        for (uint i = 0; i < kept; ++i)
            duplicate |= length_squared(witness.midpoint - selected[i].midpoint) <= tolerance * tolerance;
        if (!duplicate)
            selected[kept++] = witness;
    }
    if (kept < 3u)
        return false;
    // A one-dimensional first contact can pivot into another face during the
    // step. Leave that case to the general angular and sliding contact queries.
    float area = 0.f;
    for (uint i = 2u; i < kept; ++i)
        area += abs(dot(normal, cross(selected[i - 1u].midpoint - selected[0].midpoint,
                                      selected[i].midpoint - selected[0].midpoint)));
    if (area <= tolerance * tolerance)
        return false;
    if (!lane) {
        contacts.count = 0;
        contacts.normalBA = float3(0);
        for (uint i = 0; i < min(kept, uint(MESH_MANIFOLD_CAPACITY)); ++i)
            emitMeshWitness(selected[i], pair.a, contacts, normals);
    }
    return true;
}
