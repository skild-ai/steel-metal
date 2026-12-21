// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Mesh contacts, after Newton's mesh collision (newton/_src/geometry):
// - a mesh and a plane: every mesh vertex within reach of the plane;
// - a mesh and a convex shape: the triangle hierarchy finds the nearby triangles
//   that face the shape, and each collides with it as Newton's narrow_phase.py
//   does: portal refinement or GJK, then the manifold builder, through the shared
//   narrow phase (meshTriangleConvexContacts);
// - two meshes: every feature edge of each mesh is searched for its deepest
//   point in the other's distance field (sdf_contact.py, do_edge_sdf_collision_func).
// The candidates of a pair are reduced by contact_reduction.py's slots: twenty
// icosahedron normal bins, each with six spatial extremes and its deepest
// contact, and a hundred voxel cells that keep their deepest contact.
// Contacts are speculative: every candidate within `reach` is kept with its own
// signed gap. There is no swept or time-of-impact query.
// A threadgroup takes one pair. Its SIMD groups split the candidates by block (block b
// to group b % groups), each reduces its own blocks, and the groups' slot winners merge
// by the order-free winner rule; thread zero owns the pair's output.

struct MeshSDFCollider {
    float4 originVoxel;      // grid origin (mesh frame), voxel size
    uint4 dimensionsOffset;  // grid dimensions, first distance
    uint2 vertexRange;       // mesh vertices in the sample buffer
    uint2 edgeRange;         // feature edges, two records each
    uint2 triangleTree;      // triangle hierarchy [start, end)
    uint2 reserved;
    float4 cell;             // per-axis cell size, w the largest
};

struct MeshSDFPair {
    NPCShape a, b;      // `collider` is the shape index into the field headers
    uint hullA, hullB;  // hull-range index of a convex hull shape for the support map
};

struct MeshContactOutput {
    threadgroup MeshContactRow* rows;
    uint count;
    float3 normalBA;
};

// Buffers shared by every mesh query of a detection.
struct MeshQueryData {
    device const MeshSDFCollider* fields;
    device const float* distances;
    device const float4* samples;
    device const uint2* hullRanges;
    device const float4* hullVertices;
};

inline float trilinearMeshSDFValue(float d000, float d100, float d010, float d110,
                                   float d001, float d101, float d011, float d111,
                                   float3 f) {
    const float z0y0 = mix(d000, d100, f.x), z0y1 = mix(d010, d110, f.x);
    const float z1y0 = mix(d001, d101, f.x), z1y1 = mix(d011, d111, f.x);
    return mix(mix(z0y0, z0y1, f.y), mix(z1y0, z1y1, f.y), f.z);
}

inline void trilinearMeshSDF(float d000, float d100, float d010, float d110,
                             float d001, float d101, float d011, float d111,
                             float3 f, float3 cell,
                             thread float& distance, thread float3& gradient) {
    float z0y0 = mix(d000, d100, f.x), z0y1 = mix(d010, d110, f.x);
    float z1y0 = mix(d001, d101, f.x), z1y1 = mix(d011, d111, f.x);
    float z0 = mix(z0y0, z0y1, f.y), z1 = mix(z1y0, z1y1, f.y);
    distance = mix(z0, z1, f.z);
    gradient = float3(mix(mix(d100 - d000, d110 - d010, f.y), mix(d101 - d001, d111 - d011, f.y), f.z),
                      mix(z0y1 - z0y0, z1y1 - z1y0, f.z), z1 - z0) / cell;
}

// Slow brick-boundary trilinear query as a free noinline function taking scalars by value so
// `MeshSDFView` stays 100% in registers on the hot interior-brick and AABB-cull paths and LLVM
// never unrolls the 8-corner coarse fallback across call sites.
__attribute__((noinline))
float sampleMeshSDFBrickBoundary(float3 gp, uint3 b, uint3 bi, uint brickFlat, uint brickId,
                                 uint3 brickDims, uint3 coarseMaxCell, uint coarseY, uint coarseZ,
                                 uint coarseOffset, uint tableOffset, uint bricksOffset,
                                 device const float* distances) {
    const float3 f = gp - float3(b);
    const uint3 l = b & 7u;
    const bool bx = l.x == 7u, by = l.y == 7u, bz = l.z == 7u;
    // Single-face brick boundary fast path (87% of boundary cells): 1 neighbor lookup instead of 8.
    if (uint(bx) + uint(by) + uint(bz) == 1u) {
        const uint nFlat = brickFlat + (bx ? 1u : (by ? brickDims.x : brickDims.x * brickDims.y));
        const uint nid = as_type<uint>(distances[tableOffset + nFlat]);
        if (nid != UINT_MAX) {
            const uint base0 = bricksOffset + (brickId << 9u) + l.x + (l.y << 3u) + (l.z << 6u);
            if (bx) {
                const uint base1 = bricksOffset + (nid << 9u) + (l.y << 3u) + (l.z << 6u);
                return trilinearMeshSDFValue(distances[base0], distances[base1],
                                             distances[base0 + 8u], distances[base1 + 8u],
                                             distances[base0 + 64u], distances[base1 + 64u],
                                             distances[base0 + 72u], distances[base1 + 72u], f);
            } else if (by) {
                const uint base1 = bricksOffset + (nid << 9u) + l.x + (l.z << 6u);
                return trilinearMeshSDFValue(distances[base0], distances[base0 + 1u],
                                             distances[base1], distances[base1 + 1u],
                                             distances[base0 + 64u], distances[base0 + 65u],
                                             distances[base1 + 64u], distances[base1 + 65u], f);
            } else {
                const uint base1 = bricksOffset + (nid << 9u) + l.x + (l.y << 3u);
                return trilinearMeshSDFValue(distances[base0], distances[base0 + 1u],
                                             distances[base0 + 8u], distances[base0 + 9u],
                                             distances[base1], distances[base1 + 1u],
                                             distances[base1 + 8u], distances[base1 + 9u], f);
            }
        }
    }
    float d[8];
    #pragma clang loop unroll(disable)
    for (uint k = 0u; k < 8u; ++k) {
        const uint3 g = b + uint3(k & 1u, (k >> 1u) & 1u, k >> 2u);
        const uint3 cbi = g >> 3u;
        if (all(cbi == bi)) {
            const uint3 cl = g & 7u;
            d[k] = distances[bricksOffset + (brickId << 9u) + cl.x + (cl.y << 3u) + (cl.z << 6u)];
        } else {
            const uint cid = as_type<uint>(distances[tableOffset + cbi.x + brickDims.x * (cbi.y + brickDims.y * cbi.z)]);
            if (cid != UINT_MAX) {
                const uint3 cl = g & 7u;
                d[k] = distances[bricksOffset + (cid << 9u) + cl.x + (cl.y << 3u) + (cl.z << 6u)];
            } else {
                const float3 cp = float3(g) * 0.5f;
                const uint3 cb = min(uint3(cp), coarseMaxCell);
                const float3 cf = cp - float3(cb);
                const uint ci = coarseOffset + cb.x + coarseY * cb.y + coarseZ * cb.z;
                d[k] = trilinearMeshSDFValue(distances[ci], distances[ci + 1u],
                                             distances[ci + coarseY], distances[ci + coarseY + 1u],
                                             distances[ci + coarseZ], distances[ci + coarseZ + 1u],
                                             distances[ci + coarseZ + coarseY], distances[ci + coarseZ + coarseY + 1u], cf);
            }
        }
    }
    return trilinearMeshSDFValue(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], f);
}

// Precomputed sparse-SDF header invariants hoisted once per mesh side so edge
// searches and centred-difference normals skip repeated header loads, divisions,
// offset arithmetic, and unused trilinear gradient math.
struct MeshSDFView {
    float3 origin;
    float3 upper;
    float3 cell;
    float3 invCell;
    uint3 dims;
    uint3 maxCell;
    float3 maxCoord;
    uint3 brickDims;
    uint3 coarseMaxCell;
    uint coarseY;
    uint coarseZ;
    uint coarseOffset;
    uint tableOffset;
    uint bricksOffset;
    float halfCellDiag;
    bool valid;

    static MeshSDFView make(MeshSDFCollider field) {
        MeshSDFView v;
        v.origin = field.originVoxel.xyz;
        v.cell = field.cell.xyz;
        v.dims = field.dimensionsOffset.xyz;
        v.valid = all(v.dims >= 2u) && all(v.cell > 0.f);
        if (!v.valid) {
            v.upper = v.origin;
            v.invCell = float3(0.f);
            v.maxCell = uint3(0u);
            v.maxCoord = float3(0.f);
            v.brickDims = uint3(0u);
            v.coarseMaxCell = uint3(0u);
            v.coarseY = 0u;
            v.coarseZ = 0u;
            v.coarseOffset = 0u;
            v.tableOffset = 0u;
            v.bricksOffset = 0u;
            v.halfCellDiag = 0.f;
            return v;
        }
        v.invCell = 1.f / v.cell;
        v.maxCell = v.dims - 2u;
        v.maxCoord = float3(v.dims - 1u);
        v.upper = v.origin + v.maxCoord * v.cell;
        v.brickDims = (v.dims + 7u) >> 3u;
        const uint3 coarseDims = (v.brickDims << 2u) + 1u;
        v.coarseMaxCell = coarseDims - 2u;
        v.coarseY = coarseDims.x;
        v.coarseZ = coarseDims.x * coarseDims.y;
        v.coarseOffset = field.dimensionsOffset.w;
        v.tableOffset = v.coarseOffset + v.coarseZ * coarseDims.z;
        v.bricksOffset = v.tableOffset + v.brickDims.x * v.brickDims.y * v.brickDims.z;
        v.halfCellDiag = 0.5f * length(v.cell);
        return v;
    }

    inline float sampleCoarseGrid(float3 cp, device const float* distances) const {
        const uint3 cb = min(uint3(cp), coarseMaxCell);
        const float3 cf = cp - float3(cb);
        const uint ci = coarseOffset + cb.x + coarseY * cb.y + coarseZ * cb.z;
        return trilinearMeshSDFValue(distances[ci], distances[ci + 1u],
                                     distances[ci + coarseY], distances[ci + coarseY + 1u],
                                     distances[ci + coarseZ], distances[ci + coarseZ + 1u],
                                     distances[ci + coarseZ + coarseY], distances[ci + coarseZ + coarseY + 1u], cf);
    }

    inline float sampleBrickGrid(float3 gp, const device float* brick) const {
        const uint3 b = min(uint3(gp), maxCell);
        const float3 f = gp - float3(b);
        const uint3 l = b & 7u;
        const uint i = l.x + (l.y << 3u) + (l.z << 6u);
        return trilinearMeshSDFValue(brick[i], brick[i + 1u], brick[i + 8u], brick[i + 9u],
                                     brick[i + 64u], brick[i + 65u], brick[i + 72u], brick[i + 73u], f);
    }

    // Distance-only query at a grid-space coordinate gp guaranteed inside [0, maxCoord].
    // Hot interior-brick and coarse paths stay inline in registers; brick boundaries call out-of-line.
    inline float sampleGridInside(float3 gp, device const float* distances) const {
        const uint3 b = min(uint3(gp), maxCell);
        const uint3 bi = b >> 3u;
        const uint brickFlat = bi.x + brickDims.x * (bi.y + brickDims.y * bi.z);
        const uint brickId = as_type<uint>(distances[tableOffset + brickFlat]);
        if (brickId != UINT_MAX) {
            const uint3 l = b & 7u;
            if (l.x < 7u && l.y < 7u && l.z < 7u) {
                const float3 f = gp - float3(b);
                const uint i = bricksOffset + (brickId << 9u) + l.x + (l.y << 3u) + (l.z << 6u);
                return trilinearMeshSDFValue(distances[i], distances[i + 1u], distances[i + 8u], distances[i + 9u],
                                             distances[i + 64u], distances[i + 65u], distances[i + 72u], distances[i + 73u], f);
            }
            return sampleMeshSDFBrickBoundary(gp, b, bi, brickFlat, brickId, brickDims, coarseMaxCell,
                                              coarseY, coarseZ, coarseOffset, tableOffset, bricksOffset, distances);
        }
        return sampleCoarseGrid(gp * 0.5f, distances);
    }

    inline float sampleDistanceClamped(float3 point, device const float* distances) const {
        if (!valid) return FLT_MAX;
        const float3 clamped = clamp(point, origin, upper);
        const float3 gp = clamp((clamped - origin) * invCell, float3(0.f), maxCoord);
        const float value = sampleGridInside(gp, distances);
        const float3 outside = point - clamped;
        const float outside2 = dot(outside, outside);
        return outside2 > 0.f ? value + sqrt(outside2) : value;
    }

    inline float sampleDistanceFromClamped(float3 clamped, float outside2, device const float* distances) const {
        if (!valid) return FLT_MAX;
        const float3 gp = clamp((clamped - origin) * invCell, float3(0.f), maxCoord);
        const float value = sampleGridInside(gp, distances);
        return outside2 > 0.f ? value + sqrt(outside2) : value;
    }

    inline float3 contactGradient(float3 point, device const float* distances) const;
};

// Centred-difference contact normal, passed MeshSDFView by value so the caller never forces
// MeshSDFView into thread-local stack memory on the 98% of edges that don't emit a contact.
__attribute__((noinline))
float3 meshSDFViewContactGradient(MeshSDFView v, float3 point, device const float* distances) {
    if (!v.valid) return float3(0, 0, 1);
    const float3 outside = point - clamp(point, v.origin, v.upper);
    if (any(outside != 0.f)) {
        const float away = length(outside);
        if (away > 0.f) return outside / away;
    }
    const float3 p = clamp((point - v.origin) * v.invCell, float3(0.f), v.maxCoord);
    if (all(p >= 0.5f) && all(p <= v.maxCoord - 0.5f)) {
        const uint3 bMin = min(uint3(p - 0.5f), v.maxCell);
        const uint3 bMax = min(uint3(p + 0.5f), v.maxCell);
        const uint3 bi = bMin >> 3u;
        if (all((bMax >> 3u) == bi)) {
            const uint brickId = as_type<uint>(distances[v.tableOffset + bi.x + v.brickDims.x * (bi.y + v.brickDims.y * bi.z)]);
            if (brickId != UINT_MAX && all((bMax & 7u) < 7u)) {
                const device float* brick = distances + v.bricksOffset + (brickId << 9u);
                float3 gradient;
                #pragma clang loop unroll(disable)
                for (uint axis = 0u; axis < 3u; ++axis) {
                    float3 delta = float3(0.f);
                    delta[axis] = 0.5f;
                    gradient[axis] = (v.sampleBrickGrid(p + delta, brick) - v.sampleBrickGrid(p - delta, brick)) * v.invCell[axis];
                }
                return gradient;
            }
            if (brickId == UINT_MAX) {
                float3 gradient;
                #pragma clang loop unroll(disable)
                for (uint axis = 0u; axis < 3u; ++axis) {
                    float3 delta = float3(0.f);
                    delta[axis] = 0.5f;
                    gradient[axis] = (v.sampleCoarseGrid((p + delta) * 0.5f, distances)
                                    - v.sampleCoarseGrid((p - delta) * 0.5f, distances)) * v.invCell[axis];
                }
                return gradient;
            }
        }
        float3 gradient;
        #pragma clang loop unroll(disable)
        for (uint axis = 0u; axis < 3u; ++axis) {
            float3 delta = float3(0.f);
            delta[axis] = 0.5f;
            gradient[axis] = (v.sampleGridInside(p + delta, distances) - v.sampleGridInside(p - delta, distances)) * v.invCell[axis];
        }
        return gradient;
    }
    float3 gradient;
    #pragma clang loop unroll(disable)
    for (uint axis = 0u; axis < 3u; ++axis) {
        const float h = 0.5f * v.cell[axis];
        float3 step = float3(0);
        step[axis] = h;
        const float plus = v.sampleDistanceClamped(point + step, distances);
        const float minus = v.sampleDistanceClamped(point - step, distances);
        gradient[axis] = (plus - minus) * v.invCell[axis];
    }
    return gradient;
}

inline float3 MeshSDFView::contactGradient(float3 point, device const float* distances) const {
    return meshSDFViewContactGradient(*this, point, distances);
}

inline float sampleCoarseMeshSDFValue(float3 cp, uint3 coarseDims,
                                      uint coarseOffset, device const float* distances) {
    uint3 cb = min(uint3(cp), coarseDims - 2u);
    float3 cf = cp - float3(cb);
    uint cy = coarseDims.x, cz = cy * coarseDims.y;
    uint ci = coarseOffset + cb.x + cy * cb.y + cz * cb.z;
    float z0y0 = mix(distances[ci], distances[ci + 1u], cf.x);
    float z0y1 = mix(distances[ci + cy], distances[ci + cy + 1u], cf.x);
    float z1y0 = mix(distances[ci + cz], distances[ci + cz + 1u], cf.x);
    float z1y1 = mix(distances[ci + cz + cy], distances[ci + cz + cy + 1u], cf.x);
    return mix(mix(z0y0, z0y1, cf.y), mix(z1y0, z1y1, cf.y), cf.z);
}

inline float sampleFineMeshSDFCorner(uint3 g, uint3 brickDims, uint3 coarseDims,
                                     uint coarseOffset, uint tableOffset, uint bricksOffset,
                                     device const float* distances) {
    uint3 cbi = g >> 3u;
    uint cid = as_type<uint>(distances[tableOffset + cbi.x + brickDims.x * (cbi.y + brickDims.y * cbi.z)]);
    if (cid != UINT_MAX) {
        uint3 l = g & 7u;
        return distances[bricksOffset + (cid << 9u) + l.x + (l.y << 3u) + (l.z << 6u)];
    }
    return sampleCoarseMeshSDFValue(float3(g) * 0.5f, coarseDims, coarseOffset, distances);
}

// Packed sparse SDF layout at `field.dimensionsOffset.w`:
//   [coarseDistances (coarseDims, 2x cell)] [brickTable (brickDims, uint32 bits)] [active 8x8x8 float32 bricks]
// Empty bricks (UINT_MAX) fall back to trilinear interpolation on the 2x coarse grid.
inline bool sampleMeshSDF(float3 point, MeshSDFCollider field, device const float* distances,
                          thread float& distance, thread float3& gradient) {
    const float3 cell = field.cell.xyz;
    float3 p = (point - field.originVoxel.xyz) / cell;
    uint3 dims = field.dimensionsOffset.xyz;
    if (any(p < 0.0f) || any(p > float3(dims - 1u))) return false;
    uint3 brickDims = (dims + 7u) >> 3u;
    uint3 coarseDims = (brickDims << 2u) + 1u;
    uint coarseOffset = field.dimensionsOffset.w;
    uint tableOffset = coarseOffset + coarseDims.x * coarseDims.y * coarseDims.z;

    uint3 b = min(uint3(p), dims - 2u);
    uint3 bi = b >> 3u;
    uint brickFlat = bi.x + brickDims.x * (bi.y + brickDims.y * bi.z);
    uint brickId = as_type<uint>(distances[tableOffset + brickFlat]);
    if (brickId != UINT_MAX) {
        uint bricksOffset = tableOffset + brickDims.x * brickDims.y * brickDims.z;
        float3 f = p - float3(b);
        uint3 l = b & 7u;
        if (l.x < 7u && l.y < 7u && l.z < 7u) {
            uint i = bricksOffset + (brickId << 9u) + l.x + (l.y << 3u) + (l.z << 6u);
            trilinearMeshSDF(distances[i], distances[i + 1u], distances[i + 8u], distances[i + 9u],
                             distances[i + 64u], distances[i + 65u], distances[i + 72u], distances[i + 73u],
                             f, cell, distance, gradient);
            return true;
        }
        float d[8];
        for (uint k = 0u; k < 8u; ++k) {
            uint3 g = b + uint3(k & 1u, (k >> 1u) & 1u, k >> 2u);
            d[k] = sampleFineMeshSDFCorner(g, brickDims, coarseDims, coarseOffset, tableOffset, bricksOffset, distances);
        }
        trilinearMeshSDF(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], f, cell, distance, gradient);
        return true;
    }

    float3 cp = p * 0.5f;
    uint3 cb = min(uint3(cp), coarseDims - 2u);
    float3 cf = cp - float3(cb);
    uint cy = coarseDims.x, cz = cy * coarseDims.y;
    uint ci = coarseOffset + cb.x + cy * cb.y + cz * cb.z;
    trilinearMeshSDF(distances[ci], distances[ci + 1u], distances[ci + cy], distances[ci + cy + 1u],
                     distances[ci + cz], distances[ci + cz + 1u], distances[ci + cz + cy], distances[ci + cz + cy + 1u],
                     cf, cell * 2.0f, distance, gradient);
    return true;
}

// Outside the grid the field continues as the distance to the grid box plus the
// value at the nearest grid point (Newton's sample_clamped). The returned
// direction is the outward field gradient, unnormalized.
inline float sampleMeshSDFClamped(float3 point, MeshSDFCollider field, device const float* distances,
                                  thread float3& direction) {
    const float3 lower = field.originVoxel.xyz;
    const float3 upper = lower + float3(field.dimensionsOffset.xyz - 1u) * field.cell.xyz;
    const float3 clamped = clamp(point, lower, upper);
    float value;
    float3 gradient;
    if (!sampleMeshSDF(clamped, field, distances, value, gradient)) {
        direction = float3(0, 0, 1);
        return FLT_MAX;
    }
    const float3 outside = point - clamped;
    const float away = length(outside);
    direction = away > 0.f ? outside / away : gradient;
    return value + away;
}

// The contact normal of a mesh-mesh candidate: outside the grid box the unit vector from the clamped
// point; inside, a centred difference with a half-cell step per axis, each value sampled with the box
// extrapolation (not the cell's trilinear derivative, which is piecewise constant across a curved
// surface such as a thread).
inline float3 meshSDFContactGradient(float3 point, MeshSDFCollider field, device const float* distances) {
    return MeshSDFView::make(field).contactGradient(point, distances);
}

inline float3 closestOnMaterialTriangle(float3 point, float3 a, float3 b, float3 c) {
    const float3 ab = b - a, ac = c - a, ap = point - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return a;
    const float3 bp = point - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return a + d1 / (d1 - d3) * ab;
    const float3 cp = point - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return a + d2 / (d2 - d6) * ac;
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f) return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b);
    const float denominator = 1.f / (va + vb + vc);
    return a + ab * (vb * denominator) + ac * (vc * denominator);
}

// The nearest mesh triangle within sqrt(bestSquared) of a mesh-frame point.
// The hierarchy stores each node's bounds, the address past its subtree and,
// for a leaf, its triangles' vertices; every step moves to a later address.
__attribute__((noinline))
uint closestMeshTriangle(float3 point, MeshSDFCollider field, device const float4* samples,
                         thread float& bestSquared, thread float3& closest) {
    uint triangle = UINT_MAX;
    for (uint node = field.triangleTree.x; node < field.triangleTree.y;) {
        const float4 lo = samples[node], hi = samples[node + 1u];
        const float3 outside = max(max(lo.xyz - point, point - hi.xyz), 0.f);
        if (length_squared(outside) > bestSquared) {
            node = max(as_type<uint>(lo.w), node + 2u);
            continue;
        }
        node += 2u;
        const uint count = min(as_type<uint>(hi.w), 8u);
        for (uint i = 0; i < count; ++i) {
            const float3 a = samples[node++].xyz, b = samples[node++].xyz, c = samples[node++].xyz;
            const float3 p = closestOnMaterialTriangle(point, a, b, c);
            const float squared = length_squared(point - p);
            if (squared < bestSquared) {
                closest = p;
                bestSquared = squared;
                triangle = node - 3u - field.triangleTree.x;
            }
        }
    }
    return triangle;
}

// ---------------------------------------------------------------------------
// Contact reduction (contact_reduction.py, icosahedron configuration).
// meshNormalBins and meshBinNormals[meshNormalBins] are generated from meshReductionNormals
// (CollisionGPUTypes.swift) ahead of this file.

constant uint meshSpatialDirections = 6u;
constant uint meshVoxelSlots = 100u;
constant uint meshReductionSlots = meshNormalBins * (meshSpatialDirections + 1u) + meshVoxelSlots;
constant uint meshReductionTiles = (meshReductionSlots + 31u) / 32u;
// The SIMD groups one pair may spread over: each reduces its own candidate blocks, and the
// groups' slot winners merge (the winner rule does not depend on the order).
constant uint meshMaxSimdGroups = 8u;
// A slot packs the top 22 bits of an ordered score with a 10-bit candidate
// index within one block of 1024 candidates. Each block is merged into the
// lanes' slot winners before the next block starts.
constant uint meshCandidateBlock = 1024u;
// Spatial extremes take candidates within this fraction of the reference
// mesh's diagonal (contact_reduction_global.py BETA_THRESHOLD).
constant float meshReductionBeta = 1.0e-4f;

inline uint meshOrderedScore(float value) {
    const uint bits = as_type<uint>(value);
    return bits ^ ((bits >> 31u) ? UINT_MAX : 0x80000000u);
}

// Voxel resolution of a box: about meshVoxelSlots cells shaped like the box.
inline uint3 meshVoxelGrid(float3 size) {
    const float cell = pow(max(size.x * size.y * size.z, 1.e-30f) / float(meshVoxelSlots), 1.f / 3.f);
    uint3 grid = uint3(clamp(rint(size / max(cell, 1.e-30f)), 1.f, float(meshVoxelSlots)));
    for (uint i = 0; i < 3u * meshVoxelSlots && grid.x * grid.y * grid.z > meshVoxelSlots; ++i) {
        const uint longest = grid.x >= max(grid.y, grid.z) ? 0u : grid.y >= grid.z ? 1u : 2u;
        --grid[longest];
    }
    return grid;
}

struct MeshReduction {
    threadgroup atomic_uint* bins;
    NPCShape reference;  // the mesh whose frame holds the voxel cells
    uint3 grid;
    float beta;
    uint keys[meshReductionTiles], ranks[meshReductionTiles];

    MeshReduction(threadgroup atomic_uint* storage, NPCShape mesh, uint lane, uint width)
        : bins(storage), reference(mesh) {
        grid = meshVoxelGrid(max(mesh.dimensions.xyz, float3(1.e-8f)));
        beta = meshReductionBeta * length(mesh.dimensions.xyz);
        for (uint i = 0; i < meshReductionTiles; ++i) {
            keys[i] = UINT_MAX;
            ranks[i] = 0u;
        }
        for (uint i = lane; i < meshReductionSlots; i += width)
            atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    void offerSlot(uint slot, float score, uint id) const {
        // Equal scores keep the lower candidate.
        const uint packed = ((meshOrderedScore(score) >> 10u) << 10u) | (meshCandidateBlock - 1u - (id & (meshCandidateBlock - 1u)));
        atomic_fetch_max_explicit(bins + slot, max(packed, 1u), memory_order_relaxed);
    }

    // One candidate: world contact point, normal from A to B and signed gap.
    void offer(float3 point, float3 normal, float gap, uint id) const {
        uint bin = 0;
        float best = -FLT_MAX;
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < meshNormalBins; ++i) {
            const float cosine = dot(normal, meshBinNormals[i]);
            if (cosine > best) {
                best = cosine;
                bin = i;
            }
        }
        const uint base = bin * (meshSpatialDirections + 1u);
        offerSlot(base + meshSpatialDirections, -gap, id);
        const float3 local = q_rotate(q_conj(reference.rotation), point - reference.center);
        if (gap < beta) {
            const float3 pole = meshBinNormals[bin], seed = abs(pole.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0);
            const float3 u = normalize(seed - pole * dot(seed, pole)), v = cross(pole, u);
            const float3 offset = point - reference.center;
            const float2 position = float2(dot(offset, u), dot(offset, v));
            const float s0 = position.x;
            const float s1 = 0.5f * position.x + 0.8660254037844386f * position.y;
            const float s2 = -0.5f * position.x + 0.8660254037844386f * position.y;
            const float scores[meshSpatialDirections] = {s0, s1, s2, -s0, -s1, -s2};
            for (uint i = 0; i < meshSpatialDirections; ++i)
                offerSlot(base + i, scores[i], id);
        }
        const float3 cellf = (local / max(reference.dimensions.xyz, float3(1.e-8f)) + .5f) * float3(grid);
        const uint3 cell = uint3(clamp(cellf, float3(0), float3(grid - 1u)));
        const uint voxel = min(cell.x + grid.x * (cell.y + grid.y * cell.z), meshVoxelSlots - 1u);
        offerSlot(meshNormalBins * (meshSpatialDirections + 1u) + voxel, -gap, id);
    }

    // A mesh-mesh edge candidate. It competes for the spatial slots, the deepest slot of its normal
    // bin and a voxel slot (the cell taken in the edge owner's frame), an inner one (closer than
    // about a voxel) outranking any outer one in each. Unlike Newton, outer candidates take the
    // deepest and voxel slots no inner one holds: a face approaching another inside the
    // speculative gap is otherwise outranked spatially by farther, wider edges and gets no contact.
    void offerTieredCached(float3 point, float3 normal, float gap, uint id, bool inner,
                           float3 ownerCenter, float4 ownerInvRot, float3 ownerInvSize, uint3 ownerGrid) const {
        uint bin = 0;
        float best = -FLT_MAX;
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < meshNormalBins; ++i) {
            const float cosine = dot(normal, meshBinNormals[i]);
            if (cosine > best) {
                best = cosine;
                bin = i;
            }
        }
        const uint base = bin * (meshSpatialDirections + 1u);
        const uint low = meshCandidateBlock - 1u - (id & (meshCandidateBlock - 1u));
        const float3 pole = meshBinNormals[bin], seed = abs(pole.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0);
        const float3 u = normalize(seed - pole * dot(seed, pole)), v = cross(pole, u);
        const float3 offset = point - reference.center;
        const float2 position = float2(dot(offset, u), dot(offset, v));
        const uint tier = inner ? 0x80000000u : 0u;
        const float s0 = position.x;
        const float s1 = 0.5f * position.x + 0.8660254037844386f * position.y;
        const float s2 = -0.5f * position.x + 0.8660254037844386f * position.y;
        const float scores[meshSpatialDirections] = {s0, s1, s2, -s0, -s1, -s2};
        for (uint i = 0; i < meshSpatialDirections; ++i) {
            const uint packed = tier | ((meshOrderedScore(scores[i]) >> 11u) << 10u) | low;
            atomic_fetch_max_explicit(bins + base + i, max(packed, 1u), memory_order_relaxed);
        }
        const uint nearest = tier | ((meshOrderedScore(-gap) >> 11u) << 10u) | low;
        atomic_fetch_max_explicit(bins + base + meshSpatialDirections, max(nearest, 1u), memory_order_relaxed);
        const float3 local = q_rotate(ownerInvRot, point - ownerCenter);
        const float3 cellf = (local * ownerInvSize + .5f) * float3(ownerGrid);
        const uint3 cell = uint3(clamp(cellf, float3(0), float3(ownerGrid - 1u)));
        const uint voxel = min(cell.x + ownerGrid.x * (cell.y + ownerGrid.y * cell.z), meshVoxelSlots - 1u);
        atomic_fetch_max_explicit(bins + meshNormalBins * (meshSpatialDirections + 1u) + voxel, max(nearest, 1u),
                                  memory_order_relaxed);
    }

    void offerTiered(float3 point, float3 normal, float gap, uint id, bool inner, NPCShape owner) const {
        const float3 size = max(owner.dimensions.xyz, float3(1.e-8f));
        offerTieredCached(point, normal, gap, id, inner, owner.center, q_conj(owner.rotation), 1.f / size,
                          meshVoxelGrid(size));
    }

    // Merge the block of candidates [first, first + meshCandidateBlock) into the
    // slot winners and clear the slots. Every lane calls this together.
    void flush(uint first, uint lane, uint width) thread {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < meshReductionSlots; k += width) {
            const uint packed = atomic_load_explicit(bins + k, memory_order_relaxed);
            atomic_store_explicit(bins + k, 0u, memory_order_relaxed);
            if (!packed) continue;
            const uint rank = packed >> 10u;
            const uint id = first + (meshCandidateBlock - 1u - (packed & (meshCandidateBlock - 1u)));
            const uint i = k / width;
            if (rank > ranks[i] || (rank == ranks[i] && id < keys[i])) {
                ranks[i] = rank;
                keys[i] = id;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
};

// ---------------------------------------------------------------------------
// Mesh triangles against a convex shape.

// The most contacts one triangle contributes.
constant uint meshTriangleContacts = 8u;

struct MeshTriangle {
    float3 a, b, c;  // world positions
};

// A mesh triangle against a convex shape goes through the shared narrow phase
// (PackedNarrowPhase.metal) as Newton's narrow_phase.py does through its convex pair
// code: the triangle is a convex shape of its own, a flat hull of its three vertices
// with two opposed faces (Newton's TRIANGLE is two-sided) and three edges. Each lane of
// the mesh query runs Newton's convex pair alone for its own triangle (SOLO,
// collide_support_mapped): portal refinement or GJK, then the manifold builder.

// The triangle's ids: no solver shape, hull or face uses them.
constant uint meshTriangleShape = 0xfffffff0u;
constant uint meshTriangleHull = 0xfffffff1u;
constant uint meshTriangleFace = 0xfffffff2u;  // and the next: the back face
constant uint meshTriangleLoop = 0xfffffff8u;  // the two loops, three entries each

// The rotation that takes the basis (x, y, z) to the world axes' images.
inline float4 meshBasisRotation(float3 x, float3 y, float3 z) {
    const float trace = x.x + y.y + z.z;
    float4 q;
    if (trace > 0.f) {
        const float s = 0.5f / sqrt(trace + 1.f);
        q = float4((y.z - z.y) * s, (z.x - x.z) * s, (x.y - y.x) * s, 0.25f / s);
    } else if (x.x > y.y && x.x > z.z) {
        const float s = 2.f * sqrt(1.f + x.x - y.y - z.z);
        q = float4(0.25f * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s);
    } else if (y.y > z.z) {
        const float s = 2.f * sqrt(1.f + y.y - x.x - z.z);
        q = float4((y.x + x.y) / s, 0.25f * s, (z.y + y.z) / s, (z.x - x.z) / s);
    } else {
        const float s = 2.f * sqrt(1.f + z.z - x.x - y.y);
        q = float4((z.x + x.z) / s, (z.y + y.z) / s, 0.25f * s, (x.y - y.x) / s);
    }
    return normalize(q);
}

// The shared narrow phase's view of one triangle and one convex shape: the triangle's
// tables here, the convex shape's from the solver (`Hulls`: its hull tables and shape
// records, as a PackedNarrowPhase scene has them).
template <typename Hulls>
struct MeshTriangleScene {
    Hulls hulls;
    uint convex;               // the convex shape's index in the solver's records
    float3 convexCenter;
    float4 convexRotation;
    float3 corner[3];          // the triangle in its own frame: centroid at 0, in z = 0, v0 on +x
    float3 lower, upper;       // the triangle's bounds in its frame
    float3 triangleCenter;     // the triangle's frame
    float4 triangleRotation;
    float reach;
    // The contacts: on the triangle, on the convex shape, normal from the triangle.
    float3 onTriangle[meshTriangleContacts], onConvex[meshTriangleContacts];
    float3 normal;
    uint count;

    // Returns false for a triangle without area.
    bool place(thread const MeshTriangle& t) {
        const float3 c = (t.a + t.b + t.c) / 3.f;
        const float3 crossed = cross(t.b - t.a, t.c - t.a);
        const float scale = max(max(length_squared(t.b - t.a), length_squared(t.c - t.a)), length_squared(t.c - t.b));
        const float3 toA = t.a - c;
        if (!(length_squared(crossed) > 1.e-12f * scale * scale) || !(length_squared(toA) > 0.f)) return false;
        const float3 z = normalize(crossed), x = normalize(toA - z * dot(toA, z)), y = cross(z, x);
        triangleCenter = c;
        triangleRotation = meshBasisRotation(x, y, z);
        const float3 world[3] = {t.a, t.b, t.c};
        lower = float3(FLT_MAX);
        upper = float3(-FLT_MAX);
        for (uint i = 0; i < 3u; ++i) {
            const float3 d = world[i] - c;
            corner[i] = float3(dot(d, x), dot(d, y), 0.f);
            lower = min(lower, corner[i]);
            upper = max(upper, corner[i]);
        }
        corner[0].y = 0.f;
        return true;
    }

    float3 hull_vertex(uint hull, uint i) const {
        return hull == meshTriangleHull ? corner[min(i, 2u)] : hulls.hull_vertex(hull, i);
    }
    uint vertex_count(uint hull) const { return hull == meshTriangleHull ? 3u : hulls.vertex_count(hull); }
    uint first_face(uint hull) const { return hull == meshTriangleHull ? meshTriangleFace : hulls.first_face(hull); }
    uint face_count(uint hull) const { return hull == meshTriangleHull ? 2u : hulls.face_count(hull); }
    // Front face (z up, loop 0 1 2) and back face (z down, loop 0 2 1).
    float4 face_plane(uint face) const {
        if (face == meshTriangleFace) return float4(0, 0, 1, 0);
        if (face == meshTriangleFace + 1u) return float4(0, 0, -1, 0);
        return hulls.face_plane(face);
    }
    uint loop_start(uint face) const {
        return face >= meshTriangleFace && face <= meshTriangleFace + 1u ? meshTriangleLoop + 3u * (face - meshTriangleFace)
                                                                      : hulls.loop_start(face);
    }
    uint loop_count(uint face) const {
        return face >= meshTriangleFace && face <= meshTriangleFace + 1u ? 3u : hulls.loop_count(face);
    }
    uint loop_vertex(uint k) const {
        if (k >= meshTriangleLoop) {
            const uint i = k - meshTriangleLoop;
            return i < 3u ? i : (i == 3u ? 0u : (i == 4u ? 2u : 1u));
        }
        return hulls.loop_vertex(k);
    }
    // Edges as the colored packer lists them: (0 1), (1 2), (0 2), each on both faces.
    uint edge_count(uint hull) const { return hull == meshTriangleHull ? 3u : hulls.edge_count(hull); }
    uint4 edge(uint hull, uint k) const {
        if (hull == meshTriangleHull) return k == 0u ? uint4(0, 1, 0, 1) : (k == 1u ? uint4(1, 2, 0, 1) : uint4(0, 2, 0, 1));
        return hulls.edge(hull, k);
    }
    float3 hull_centre(uint hull) const { return hull == meshTriangleHull ? 0.5f * (lower + upper) : hulls.hull_centre(hull); }
    float3 hull_half(uint hull) const { return hull == meshTriangleHull ? 0.5f * (upper - lower) : hulls.hull_half(hull); }

    uint2 pair_shapes(uint) const { return uint2(meshTriangleShape, convex); }
    // The triangle is a Newton convex (type 10) hull.
    float4 geometry_record(uint shape) const {
        return shape == meshTriangleShape ? float4(10, 1, 1, 1) : hulls.geometry_record(shape);
    }
    float4 primitive(uint shape) const { return shape == meshTriangleShape ? float4(0) : hulls.primitive(shape); }
    uint hull_of(uint shape) const { return shape == meshTriangleShape ? meshTriangleHull : hulls.hull_of(shape); }
    float gap(uint) const { return 0.f; }
    float3 position(uint shape) const { return shape == meshTriangleShape ? triangleCenter : convexCenter; }
    float4 rotation(uint shape) const { return shape == meshTriangleShape ? triangleRotation : convexRotation; }
    // A mesh is no flat support face; leave the shortcut out.
    bool fixed(uint) const { return false; }
    float3 gravity(uint) const { return float3(0); }
    float threshold(uint, uint) const { return reach; }
    uint key_seed(uint, uint) const { return 0u; }

    // Curved shapes meet the triangle through SupportMapping's triangle kind (NPC_TRIANGLE_SUPPORT).
    uint query_collider(uint shape) const { return hulls.query_collider(shape); }
    device const uint2* query_ranges() const { return hulls.query_ranges(); }
    device const float4* query_vertices() const { return hulls.query_vertices(); }
#if HAS_CURVED
    NPCShape query_shape(uint shape, Geometry g, float3 position, float4 rotation) const {
        if (shape != meshTriangleShape) return ::query_shape(g, query_collider(shape), position, rotation);
        NPCShape s;
        s.kind = SHAPE_TRIANGLE;
        s.center = position;
        s.rotation = rotation;
        s.dimensions = float4(corner[0].x, corner[1].x, corner[1].y, corner[2].x);
        s.collider = as_type<uint>(corner[2].y);
        return s;
    }
#endif
    // No certified witness: Newton takes portal refinement's answer as it is.
    bool query_failed(thread const NPCShape& a, thread const NPCShape& b, device const uint2* ranges,
                      device const float4* points, thread NPCResult& w) {
        w = npcMPR(a, b, ranges, points);
        return w.valid;
    }

    void emit(uint sa, uint, float3 p, float3 n, float phi, uint) {
        if (count >= meshTriangleContacts || !(phi <= reach)) return;
        const bool fromTriangle = sa == meshTriangleShape;
        const float3 a = p - (0.5f * phi) * n, b = p + (0.5f * phi) * n;
        onTriangle[count] = fromTriangle ? a : b;
        onConvex[count] = fromTriangle ? b : a;
        if (count == 0u) normal = fromTriangle ? n : -n;
        count++;
    }
};

// The contacts of a triangle and a convex shape (shape `convex` of the solver, with world pose):
// at most meshTriangleContacts (point on the triangle, point on the convex shape) with gaps up to
// `reach`, `normal` from the triangle to the convex shape.
template <typename Hulls>
__attribute__((noinline))
uint meshTriangleConvexContacts(thread const MeshTriangle& triangle, thread const Hulls& hulls,
                                thread const NPCShape& convex, float reach, thread float3* onTriangle,
                                thread float3* onConvex, thread float3& normal) {
    MeshTriangleScene<Hulls> scene{hulls, convex.collider, convex.center, convex.rotation, {}, float3(0), float3(0),
                                   float3(0), float4(0, 0, 0, 1), reach, {}, {}, float3(0, 0, 1), 0u};
    if (!scene.place(triangle)) return 0u;
    PackedNarrowPhase<MeshTriangleScene<Hulls>, true> narrow{
        scene, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ManifoldJob{}};
    // Newton's per-triangle cost: portal refinement or GJK for the witnesses, then the manifold.
    narrow.collide_support_mapped(0u, 0u);
    if (narrow.job.pending) narrow.run_manifold();
    for (uint k = 0; k < narrow.scene.count; ++k) {
        onTriangle[k] = narrow.scene.onTriangle[k];
        onConvex[k] = narrow.scene.onConvex[k];
    }
    normal = narrow.scene.normal;
    return narrow.scene.count;
}

// ---------------------------------------------------------------------------
// The pair query.

// Precomputed per-side invariants for mesh-mesh feature-edge queries, hoisted once per side
// outside the edge loop so every edge skips repeated header loads, quaternion math and cbrt voxel grids.
struct MeshEdgeSideCache {
    uint side;
    uint targetSide;
    NPCShape source;
    NPCShape target;
    MeshSDFCollider targetField;
    MeshSDFView targetView;
    float4 rotation;
    float3 offset;
    float searchPrecHalf;
    float inner;
    float4 ownerInvRot;
    float3 ownerInvSize;
    uint3 ownerGrid;
    uint edgeStart;
    uint edgeCount;
};

struct MeshEdgeSDFEval {
    thread const MeshSDFView* view;
    device const float* distances;
    const device float* singleBrick;
    float3 v0, edge;
    float3 p0, pe;
    bool edgeInside;
    bool singleCoarse;

    inline float eval(float t) const {
        if (singleBrick != nullptr) {
            const float3 gp = clamp(p0 + pe * t, float3(0.f), view->maxCoord);
            return view->sampleBrickGrid(gp, singleBrick);
        }
        if (singleCoarse) {
            const float3 gp = clamp(p0 + pe * t, float3(0.f), view->maxCoord);
            return view->sampleCoarseGrid(gp * 0.5f, distances);
        }
        if (edgeInside) {
            const float3 gp = clamp(p0 + pe * t, float3(0.f), view->maxCoord);
            return view->sampleGridInside(gp, distances);
        }
        return view->sampleDistanceClamped(v0 + edge * t, distances);
    }
};

template <typename Hulls>
struct MeshPairQuery {
    MeshSDFPair pair;
    MeshQueryData data;
    Hulls hulls;  // the solver's hull tables and shape records, for the convex side
    float reach, precision;
    bool meshA, meshB;  // which shapes are meshes
    uint planeSide;     // the plane side of a mesh-plane pair, or 2

    NPCShape mesh() const { return meshA ? pair.a : pair.b; }
    NPCShape other() const { return meshA ? pair.b : pair.a; }
    MeshSDFCollider field(uint side) const { return data.fields[side ? pair.b.collider : pair.a.collider]; }

    // A candidate id: kind in the top bits and an index the candidate can be rebuilt from.
    //   plane:  vertex index
    //   convex: (triangle address in the hierarchy << 3) | contact index
    //   edges:  (side << 28) | (edge index << 2) | part (0 interior, 1 v0, 2 v1)

    // Mesh vertex i against the plane.
    bool plane_contact(uint id, thread float3& pointA, thread float3& pointB, thread float3& normal) const {
        const NPCShape plane = planeSide ? pair.b : pair.a, shape = planeSide ? pair.a : pair.b;
        const MeshSDFCollider f = field(1u - planeSide);
        if (id >= f.vertexRange.y) return false;
        const float3 n = q_rotate(plane.rotation, float3(0, 0, 1));
        const float3 point = shape.center + q_rotate(shape.rotation, data.samples[f.vertexRange.x + id].xyz);
        const float gap = dot(point - plane.center, n);
        if (!(gap <= reach)) return false;
        const float3 onPlane = point - gap * n;
        pointA = planeSide ? point : onPlane;
        pointB = planeSide ? onPlane : point;
        normal = planeSide ? -n : n;
        return true;
    }

    NPCShape convex_shape() const {
        NPCShape convex = other();
        if (convex.kind == SHAPE_HULL) convex.collider = meshA ? pair.hullB : pair.hullA;
        return convex;
    }

    MeshTriangle triangle_at(uint address) const {
        const NPCShape m = mesh();
        return {m.center + q_rotate(m.rotation, data.samples[address].xyz),
                m.center + q_rotate(m.rotation, data.samples[address + 1u].xyz),
                m.center + q_rotate(m.rotation, data.samples[address + 2u].xyz)};
    }

    // Contacts of the triangle at a hierarchy address, oriented from A to B.
    uint triangle_contacts(uint address, thread float3* pointsA, thread float3* pointsB, thread float3& normal) const {
        float3 onTriangle[meshTriangleContacts], onConvex[meshTriangleContacts], fromTriangle = float3(0);
        const uint count = min(meshTriangleConvexContacts(triangle_at(address), hulls, other(), reach,
                                                          onTriangle, onConvex, fromTriangle), meshTriangleContacts);
        for (uint k = 0; k < count; ++k) {
            pointsA[k] = meshA ? onTriangle[k] : onConvex[k];
            pointsB[k] = meshA ? onConvex[k] : onTriangle[k];
        }
        normal = meshA ? fromTriangle : -fromTriangle;
        return count;
    }

    // Every contact of the triangle at candidate id `first` (contact index 0) to the reduction.
    void offer_triangle(thread const MeshReduction& reduction, uint first) const {
        float3 a[meshTriangleContacts], b[meshTriangleContacts], n;
        const uint count = triangle_contacts(mesh_tree().x + (first >> 3u), a, b, n);
        for (uint k = 0; k < count; ++k) reduction.offer(.5f * (a[k] + b[k]), n, dot(b[k] - a[k], n), first | k);
    }

    bool convex_contact(uint id, thread float3& pointA, thread float3& pointB, thread float3& normal) const {
        float3 a[meshTriangleContacts], b[meshTriangleContacts];
        const uint count = triangle_contacts(mesh_tree().x + (id >> 3u), a, b, normal);
        if ((id & 7u) >= count) return false;
        pointA = a[id & 7u];
        pointB = b[id & 7u];
        return true;
    }

    uint2 mesh_tree() const { return field(meshA ? 0u : 1u).triangleTree; }

    // Two meshes meet through each one's feature edges against the other's field. A box or hull
    // keeps the triangle path: its face-clipped manifold holds flat contacts exactly, where edge
    // samples of a voxel field round the corners and crossings of an overlap (Newton routes it
    // through edges when SDFs are on for all shapes; that held a gripped block 9x worse here).
    bool edge_route() const { return planeSide == 2u && meshA && meshB; }
    uint edge_count_of(uint side) const { return min(field(side).edgeRange.y, 0x03ffffffu); }

    // A mesh's field at a point of its frame.
    float distance_on(uint side, float3 p, thread float3& direction) const {
        return sampleMeshSDFClamped(p, field(side), data.distances, direction);
    }

    // Feature edge `index` of a mesh in its frame, and which endpoints it owns (each vertex
    // belongs to one edge).
    void side_edge(uint side, uint index, thread float3& v0, thread float3& v1, thread uint& owned) const {
        const MeshSDFCollider f = field(side);
        const float4 r0 = data.samples[f.edgeRange.x + 2u * index];
        const float4 r1 = data.samples[f.edgeRange.x + 2u * index + 1u];
        v0 = r0.xyz;
        v1 = r1.xyz;
        owned = as_type<uint>(r1.w);
    }

    MeshEdgeSideCache make_edge_side_cache(uint side) const {
        MeshEdgeSideCache c;
        c.side = side;
        c.targetSide = 1u - side;
        c.source = side ? pair.b : pair.a;
        c.target = side ? pair.a : pair.b;
        const MeshSDFCollider sf = field(side);
        c.targetField = field(c.targetSide);
        c.targetView = MeshSDFView::make(c.targetField);
        const float4 inverse = q_conj(c.target.rotation);
        c.rotation = q_mul(inverse, c.source.rotation);
        c.offset = q_rotate(inverse, c.source.center - c.target.center);
        c.searchPrecHalf = 0.5f * min(precision, c.targetView.halfCellDiag);
        c.inner = precision + min(c.targetView.halfCellDiag, max(reach - precision, 0.f));
        c.ownerInvRot = q_conj(c.source.rotation);
        const float3 ownerSize = max(c.source.dimensions.xyz, float3(1.e-8f));
        c.ownerInvSize = 1.f / ownerSize;
        c.ownerGrid = meshVoxelGrid(ownerSize);
        c.edgeStart = sf.edgeRange.x;
        c.edgeCount = min(sf.edgeRange.y, 0x03ffffffu);
        return c;
    }

    // Newton's do_edge_sdf_collision_func: Brent's method for the deepest point
    // of an edge in a side's distance, five queries past the cached midpoint value,
    // then both endpoints. `endpoint` is 0 for an interior point, 1 for v0 and 2 for v1.
    float edge_search_cached(float3 v0, float3 v1, float midpoint, thread const MeshEdgeSideCache& c,
                             thread float3& point, thread uint& endpoint, thread float2& ends) const {
        const float golden = 0.381966011f;
        const float3 edge = v1 - v0;
        const float length2 = length_squared(edge);
        const float inverseLength = length2 > 0.f ? rsqrt(length2) : 1.e12f;
        // Search precision: the margins, at most the queried field's voxel radius.
        const float floor = c.searchPrecHalf * inverseLength;
        const bool edgeInside = all(min(v0, v1) >= c.targetView.origin) && all(max(v0, v1) <= c.targetView.upper);
        float3 p0 = float3(0.f), pe = float3(0.f);
        const device float* singleBrick = nullptr;
        bool singleCoarse = false;
        if (edgeInside) {
            p0 = clamp((v0 - c.targetView.origin) * c.targetView.invCell, float3(0.f), c.targetView.maxCoord);
            const float3 p1 = clamp((v1 - c.targetView.origin) * c.targetView.invCell, float3(0.f), c.targetView.maxCoord);
            pe = p1 - p0;
            const uint3 bMin = min(uint3(min(p0, p1)), c.targetView.maxCell);
            const uint3 bMax = min(uint3(max(p0, p1)), c.targetView.maxCell);
            const uint3 bi = bMin >> 3u;
            if (all((bMax >> 3u) == bi)) {
                const uint brickId = as_type<uint>(data.distances[
                    c.targetView.tableOffset + bi.x + c.targetView.brickDims.x * (bi.y + c.targetView.brickDims.y * bi.z)]);
                if (brickId != UINT_MAX && all((bMax & 7u) < 7u)) {
                    singleBrick = data.distances + c.targetView.bricksOffset + (brickId << 9u);
                } else if (brickId == UINT_MAX) {
                    singleCoarse = true;
                }
            }
        }
        const MeshEdgeSDFEval sdfEval{&c.targetView, data.distances, singleBrick, v0, edge, p0, pe, edgeInside, singleCoarse};
        float a = 0.f, b = 1.f, x = .5f, w = .5f, v = .5f;
        float fx = midpoint, fw = midpoint, fv = midpoint;
        float d = 0.f, e = 0.f;
        // Sample a symmetric golden pair first, use the three values to tighten the bracket, then
        // spend three Brent queries.
        if (floor < .25f) {
            const float left = .5f - .5f * golden, right = .5f + .5f * golden;
            const float fl = sdfEval.eval(left);
            const float fr = sdfEval.eval(right);
            if (fl < fx && fl <= fr) {
                b = .5f; x = left; fx = fl; w = .5f; fw = midpoint; v = right; fv = fr;
            } else if (fr < fx) {
                a = .5f; x = right; fx = fr; w = .5f; fw = midpoint; v = left; fv = fl;
            } else {
                a = left; b = right; w = left; fw = fl; v = right; fv = fr;
            }
        }
        const uint iterations = floor < .25f ? 3u : 5u;
        #pragma clang loop unroll(disable)
        for (uint iteration = 0; iteration < iterations; ++iteration) {
            const float m = .5f * (a + b);
            const float tol = max(1.e-2f * abs(x) + 1.e-8f, floor), tol2 = 2.f * tol;
            if (abs(x - m) <= tol2 - .5f * (b - a)) break;
            bool parabolic = false;
            float trial = 0.f;
            if (abs(e) > tol) {
                const float r = (x - w) * (fx - fv);
                float q = (x - v) * (fx - fw);
                float p = (x - v) * q - (x - w) * r;
                q = 2.f * (q - r);
                if (q > 0.f) p = -p;
                else q = -q;
                if (abs(p) < .5f * abs(q * e)) {
                    trial = p / q;
                    const float u = x + trial;
                    parabolic = u - a >= tol2 && b - u >= tol2;
                }
            }
            if (parabolic) {
                e = d;
                d = trial;
            } else {
                e = x >= m ? a - x : b - x;
                d = golden * e;
            }
            const float u = abs(d) >= tol ? x + d : (d > 0.f ? x + tol : x - tol);
            const float fu = sdfEval.eval(u);
            if (fu <= fx) {
                if (u < x) b = x;
                else a = x;
                v = w; fv = fw;
                w = x; fw = fx;
                x = u; fx = fu;
            } else {
                if (u < x) a = u;
                else b = u;
                if (fu <= fw || w == x) {
                    v = w; fv = fw;
                    w = u; fw = fu;
                } else if (fu <= fv || v == x || v == w) {
                    v = u; fv = fu;
                }
            }
        }
        // Brent's bracket only describes the local interior search: a nonconvex field can
        // have a deeper well at either endpoint, so both are always checked (Newton main).
        endpoint = 0u;
        float bestT = x, best = fx;
        const float f0 = sdfEval.eval(0.f);
        if (f0 < best) { bestT = 0.f; best = f0; endpoint = 1u; }
        const float f1 = sdfEval.eval(1.f);
        if (f1 < best) { bestT = 1.f; best = f1; endpoint = 2u; }
        ends = float2(f0, f1);
        point = v0 + edge * bestT;
        return best;
    }

    // The contact of a point `local` of the target side's frame at `gap`, with the field's
    // direction there, oriented from A to B.
    void edge_finish_cached(thread const MeshEdgeSideCache& c, float3 local, float gap, float3 direction,
                            thread float3& pointA, thread float3& pointB, thread float3& normal) const {
        // Newton main's _recover_flat_texture_contact: inside a mesh where the field has no usable
        // gradient (a medial point), the exact nearest surface point gives the normal and depth,
        // kept when it agrees with the field within the cell's half diagonal.
        if (gap < 0.f && length_squared(direction) < 1.e-6f) {
            const float tolerance = c.targetView.halfCellDiag;
            const float radius = (tolerance - gap) * 1.01f;
            float bestSquared = radius * radius;
            float3 closest;
            if (closestMeshTriangle(local, c.targetField, data.samples, bestSquared, closest) != UINT_MAX) {
                const float3 offset = closest - local;
                const float span = sqrt(length_squared(offset));
                if (span > 0.f && abs(span + gap) <= tolerance) {
                    direction = offset;
                    gap = -span;
                }
            }
        }
        const float magnitude = length(direction);
        direction = magnitude > 0.f ? direction / magnitude : normalize(local + float3(0, 0, 1.e-12f));
        const float3 outward = q_rotate(c.target.rotation, direction);
        const float3 point = c.target.center + q_rotate(c.target.rotation, local);
        const float3 onTarget = point - gap * outward;
        pointA = c.side ? onTarget : point;
        pointB = c.side ? point : onTarget;
        normal = c.side ? outward : -outward;
    }

    // Every candidate of feature edge `index` of a side, each edge loaded and moved into the
    // target frame once. Returns a mask of the valid parts (bit 0 interior, bits 1 and 2 the
    // owned endpoints), each part's contact at its index; an edge whose midpoint is past half its
    // length plus the reach has none, since a distance field changes by at most the distance moved.
    uint edge_candidates_cached(thread const MeshEdgeSideCache& c, uint index,
                                thread float3* pa, thread float3* pb, thread float3* pn) const {
        if (index >= c.edgeCount || !c.targetView.valid) return 0u;
        const float4 r0 = data.samples[c.edgeStart + 2u * index];
        const float4 r1 = data.samples[c.edgeStart + 2u * index + 1u];
        const float3 e0 = r0.xyz, e1 = r1.xyz;
        const uint owned = as_type<uint>(r1.w);
        const float3 v0 = c.offset + q_rotate(c.rotation, e0), v1 = c.offset + q_rotate(c.rotation, e1);
        const float3 mid = 0.5f * (v0 + v1);
        const float halfLength = 0.5f * distance(v0, v1);
        const float cull = halfLength + reach;
        // Tight AABB bounding-sphere pre-cull before touching the sparse SDF grid:
        // on the grid box boundary the distance field is >= 0, so outside distance > cull guarantees midpoint > cull.
        const float3 clampedMid = clamp(mid, c.targetView.origin, c.targetView.upper);
        const float3 outsideMid = mid - clampedMid;
        const float outsideMid2 = dot(outsideMid, outsideMid);
        if (outsideMid2 > 0.f && (cull <= 0.f || outsideMid2 > cull * cull)) return 0u;
        const float midpoint = c.targetView.sampleDistanceFromClamped(clampedMid, outsideMid2, data.distances);
        if (!(midpoint <= cull)) return 0u;
        uint endpoint;
        float3 local;
        float2 ends;
        const float gap = edge_search_cached(v0, v1, midpoint, c, local, endpoint, ends);
        if (!(gap <= reach)) return 0u;
        // A penetration the gap-widened search found must also pass the inner edge cull of a
        // 1-Lipschitz distance field.
        if (gap < precision) {
            const float innerCull = halfLength + precision;
            if (outsideMid2 > innerCull * innerCull || midpoint > innerCull) return 0u;
        }
        // An endpoint winner belongs to the edge that owns that corner; an edge owning no corner
        // emits only interior winners.
        uint mask = 0u;
        if (endpoint == 0u || (owned & endpoint) != 0u) {
            const float3 direction = c.targetView.contactGradient(local, data.distances);
            edge_finish_cached(c, local, gap, direction, pa[endpoint], pb[endpoint], pn[endpoint]);
            mask = 1u << endpoint;
        }
        // Unlike Newton, an owned endpoint as deep as the winner within the search precision is a
        // contact of its own: a face lying flat on another keeps its corners, which one point of
        // an edge at a single depth cannot represent. Without surface margins the tie still covers
        // an edge tilted by up to 10 µrad, so a face flat to float rounding keeps its corners.
        const float tie = max(c.searchPrecHalf, 2.e-5f * halfLength);
        #pragma clang loop unroll(disable)
        for (uint part = 1u; part <= 2u; ++part) {
            const float depth = part == 1u ? ends.x : ends.y;
            if (part == endpoint || (owned & part) == 0u || !(depth <= gap + tie) || !(depth <= reach)) continue;
            const float3 corner = part == 1u ? v0 : v1;
            const float3 cornerDirection = c.targetView.contactGradient(corner, data.distances);
            edge_finish_cached(c, corner, depth, cornerDirection, pa[part], pb[part], pn[part]);
            mask |= 1u << part;
        }
        return mask;
    }

    bool offer_edge_cached(thread const MeshReduction& reduction, thread const MeshEdgeSideCache& c, uint index) const {
        float3 a[3], b[3], n[3];
        const uint mask = edge_candidates_cached(c, index, a, b, n);
        if (!mask) return false;
        for (uint part = 0u; part < 3u; ++part) {
            if ((mask & (1u << part)) == 0u) continue;
            const float gap = dot(b[part] - a[part], n[part]);
            reduction.offerTieredCached(.5f * (a[part] + b[part]), n[part], gap,
                                        (c.side << 28u) | (index << 2u) | part, gap < c.inner,
                                        c.source.center, c.ownerInvRot, c.ownerInvSize, c.ownerGrid);
        }
        return true;
    }

    // A winning edge candidate rebuilt at export using a hoisted side cache.
    bool edge_contact_cached(thread const MeshEdgeSideCache& c, uint index, uint part,
                             thread float3& pointA, thread float3& pointB, thread float3& normal) const {
        if (part == 3u) return false;
        float3 a[3], b[3], n[3];
        if ((edge_candidates_cached(c, index, a, b, n) & (1u << part)) == 0u) return false;
        pointA = a[part];
        pointB = b[part];
        normal = n[part];
        return true;
    }

    bool edge_contact(uint id, thread float3& pointA, thread float3& pointB, thread float3& normal) const {
        const uint side = id >> 28u, index = (id >> 2u) & 0x03ffffffu, part = id & 3u;
        const MeshEdgeSideCache c = make_edge_side_cache(side);
        return edge_contact_cached(c, index, part, pointA, pointB, normal);
    }

    bool contact(uint id, thread float3& pointA, thread float3& pointB, thread float3& normal) const {
        if (planeSide < 2u) return plane_contact(id, pointA, pointB, normal);
        if (edge_route()) return edge_contact(id, pointA, pointB, normal);
        return convex_contact(id, pointA, pointB, normal);
    }

    void offer_id(thread const MeshReduction& reduction, uint id) const {
        float3 a, b, n;
        if (plane_contact(id, a, b, n)) reduction.offer(.5f * (a + b), n, dot(b - a, n), id);
    }

    // The convex shape's bounds in the mesh frame, grown by the reach.
    void convex_bounds(thread float3& lower, thread float3& upper) const {
        const NPCShape m = mesh(), convex = convex_shape();
        for (uint axis = 0; axis < 3u; ++axis) {
            float3 basis = float3(0);
            basis[axis] = 1.f;
            const float3 direction = q_rotate(m.rotation, basis);
            const float3 high = npcShapeSupportSerial(convex, direction, data.hullRanges, data.hullVertices).point;
            const float3 low = npcShapeSupportSerial(convex, -direction, data.hullRanges, data.hullVertices).point;
            upper[axis] = dot(high - m.center, direction) + reach;
            lower[axis] = dot(low - m.center, direction) - reach;
        }
    }

    // Mesh-mesh feature-edge gather across `chunkCount` threadgroups of `groups` SIMD groups each.
    // Sub-blocks of 64 edges (four per 256-edge candidate block) stripe spatially clustered
    // active edges uniformly across all threadgroups while keeping bit-exact slot winners.
    void gather_edges(thread MeshReduction& reduction, uint lane, uint width, uint group, uint groups,
                      uint chunk, uint chunkCount) const {
        const uint edgesPerBlock = meshCandidateBlock / 4u;
        const uint subBlockEdges = 64u;
        const uint totalGroups = chunkCount * groups;
        const uint globalGroup = chunk * groups + group;
        const uint count0 = edge_count_of(0u);
        const uint count1 = edge_count_of(1u);
        const uint blocks0 = (count0 + subBlockEdges - 1u) / subBlockEdges;
        const uint blocks1 = (count1 + subBlockEdges - 1u) / subBlockEdges;
        #pragma clang loop unroll(disable)
        for (uint side = 0u; side < 2u; ++side) {
            const uint count = side == 0u ? count0 : count1;
            const uint sideBlocks = side == 0u ? blocks0 : blocks1;
            const uint sideBase = side == 0u ? 0u : blocks0;
            const uint startOffset = (globalGroup + totalGroups - (sideBase % totalGroups)) % totalGroups;
            if (startOffset >= sideBlocks) continue;
            const MeshEdgeSideCache cache = make_edge_side_cache(side);
            for (uint b = startOffset; b < sideBlocks; b += totalGroups) {
                const uint subFirst = b * subBlockEdges;
                const uint subEnd = min(count, subFirst + subBlockEdges);
                const uint alignedFirst = subFirst & ~(edgesPerBlock - 1u);
                bool anyOffered = false;
                for (uint i = subFirst + lane; i < subEnd; i += width) {
                    if (offer_edge_cached(reduction, cache, i)) anyOffered = true;
                }
                if (simd_any(anyOffered)) {
                    reduction.flush((side << 28u) | (alignedFirst << 2u), lane, width);
                }
            }
        }
    }

    // Every candidate goes through the reduction; returns with the winners in `reduction`.
    // Candidate block b belongs to SIMD group b % groups.
    void gather(thread MeshReduction& reduction, uint lane, uint width, uint group, uint groups) const {
        if (planeSide < 2u) {
            const uint count = field(1u - planeSide).vertexRange.y;
            for (uint first = 0; first < count; first += meshCandidateBlock) {
                if ((first / meshCandidateBlock) % groups != group) continue;
                const uint end = min(count, first + meshCandidateBlock);
                for (uint i = first + lane; i < end; i += width) offer_id(reduction, i);
                reduction.flush(first, lane, width);
            }
            return;
        }
        if (edge_route()) {
            gather_edges(reduction, lane, width, group, groups, 0u, 1u);
            return;
        }
        // Midphase: walk the triangle hierarchy uniformly; queue each overlapping
        // triangle on the next lane. The queue is processed when it is full or the
        // next triangle starts a new candidate block.
        float3 lower, upper;
        convex_bounds(lower, upper);
        // Newton keeps the triangles whose front faces the convex shape's interior point
        // (collision_core.py, _mesh_triangle_is_front_facing_local).
        const NPCShape m = mesh();
        const float3 inside = q_rotate(q_conj(m.rotation), other().center - m.center);
        const uint2 tree = mesh_tree();
        uint queued = 0u, mine = UINT_MAX, block = UINT_MAX;
        for (uint node = tree.x; node < tree.y;) {
            const float4 lo = data.samples[node], hi = data.samples[node + 1u];
            if (any(lo.xyz > upper) || any(hi.xyz < lower)) {
                node = max(as_type<uint>(lo.w), node + 2u);
                continue;
            }
            node += 2u;
            const uint count = min(as_type<uint>(hi.w), 8u);
            // The leaf's triangles are tested at once, one per lane; the queue below takes the
            // survivors in order.
            bool keep = false;
            if (lane < count) {
                const uint t = node + 3u * lane;
                const float3 a = data.samples[t].xyz, b = data.samples[t + 1u].xyz, c = data.samples[t + 2u].xyz;
                keep = !(any(min(min(a, b), c) > upper) || any(max(max(a, b), c) < lower))
                    && !(dot(cross(b - a, c - a), inside - a) < 0.f);
            }
            const ulong kept = ulong(simd_vote::vote_t(simd_ballot(keep)));
            for (uint i = 0; i < count; ++i, node += 3u) {
                if (((kept >> i) & 1ul) == 0ul) continue;
                const uint id = (node - tree.x) << 3u;
                const uint idBlock = id / meshCandidateBlock;
                if (idBlock % groups != group) continue;
                if (queued == width || (queued > 0u && idBlock != block)) {
                    if (mine != UINT_MAX) offer_triangle(reduction, mine);
                    reduction.flush(block * meshCandidateBlock, lane, width);
                    queued = 0u;
                    mine = UINT_MAX;
                }
                block = idBlock;
                if (lane == queued) mine = id;
                ++queued;
            }
        }
        if (queued > 0u) {
            if (mine != UINT_MAX) offer_triangle(reduction, mine);
            reduction.flush(block * meshCandidateBlock, lane, width);
        }
    }
};

// Shared winner rebuild, deduplication and compaction after `winners` holds merged `(rank, key)`.
template <typename Hulls, bool EdgeOnly = false>
__attribute__((noinline))
void meshPairContactsFinish(thread const MeshPairQuery<Hulls>& query, uint lane, uint width,
                            uint group, uint groups, thread MeshContactOutput& out,
                            threadgroup uint* winners) {
    threadgroup uint* key = winners + meshReductionSlots;
    threadgroup uint* valid = winners + 2u * meshReductionSlots;
    const uint thread_id = group * width + lane, threads = groups * width;
    const bool isEdge = EdgeOnly || query.edge_route();
    const bool triangles = !EdgeOnly && query.planeSide == 2u && !isEdge;
    for (uint slot = thread_id; slot < meshReductionSlots; slot += threads) valid[slot] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    MeshEdgeSideCache edgeCache;
    uint cachedSide = 2u;
    for (uint k = 0; k < meshReductionTiles; ++k) {
        const uint slot = thread_id + k * threads;
        if (slot >= meshReductionSlots) break;
        const uint id = key[slot];
        if (id == UINT_MAX) continue;
        bool first = true;
        for (uint earlier = 0; first && earlier < slot; ++earlier) first = key[earlier] != id;
        if (!first) continue;
        if (isEdge) {
            const uint side = id >> 28u, index = (id >> 2u) & 0x03ffffffu, part = id & 3u;
            if (side < 2u) {
                if (cachedSide != side) {
                    edgeCache = query.make_edge_side_cache(side);
                    cachedSide = side;
                }
                float3 a, b, n;
                if (query.edge_contact_cached(edgeCache, index, part, a, b, n)) {
                    out.rows[slot] = {packed_float3(a), packed_float3(b), packed_float3(n), id};
                    valid[slot] = 1u;
                }
            }
            continue;
        }
        if constexpr (!EdgeOnly) {
            if (!triangles) {
                float3 a, b, n;
                if (query.plane_contact(id, a, b, n)) {
                    out.rows[slot] = {packed_float3(a), packed_float3(b), packed_float3(n), id};
                    valid[slot] = 1u;
                }
                continue;
            }
            // Mesh against a convex shape: a winning triangle's query runs once, by the first slot
            // that holds one of its contacts, and fills every later slot that triangle won.
            const uint triangle = id >> 3u;
            bool owner = true;
            for (uint earlier = 0; owner && earlier < slot; ++earlier)
                owner = key[earlier] == UINT_MAX || (key[earlier] >> 3u) != triangle;
            if (!owner) continue;
            float3 a[meshTriangleContacts], b[meshTriangleContacts], n;
            const uint count = query.triangle_contacts(query.mesh_tree().x + triangle, a, b, n);
            for (uint s = slot; s < meshReductionSlots; ++s) {
                const uint other = key[s];
                if (other == UINT_MAX || (other >> 3u) != triangle || (other & 7u) >= count) continue;
                bool firstOther = true;
                for (uint earlier = 0; firstOther && earlier < s; ++earlier) firstOther = key[earlier] != other;
                if (!firstOther) continue;
                out.rows[s] = {packed_float3(a[other & 7u]), packed_float3(b[other & 7u]), packed_float3(n), other};
                valid[s] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0u;
    for (uint slot = 0; slot < meshReductionSlots; ++slot) total += valid[slot];
    MeshContactRow staged[meshReductionTiles];
    for (uint k = 0; k < meshReductionTiles; ++k) {
        const uint slot = thread_id + k * threads;
        if (slot < meshReductionSlots && valid[slot]) staged[k] = out.rows[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < meshReductionTiles; ++k) {
        const uint slot = thread_id + k * threads;
        if (slot >= meshReductionSlots) break;
        if (!valid[slot]) continue;
        uint row = 0u;
        for (uint earlier = 0; earlier < slot; ++earlier) row += valid[earlier];
        if (row < MESH_MANIFOLD_CAPACITY) out.rows[row] = staged[k];
    }
    out.count = min(uint(MESH_MANIFOLD_CAPACITY), total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Pass 1 of a multi-threadgroup mesh-mesh pair: gather chunk `chunk` of `chunkCount` and write
// this threadgroup's `meshReductionSlots` `(rank, key)` winners to `chunkOut`.
template <typename Hulls>
inline void meshPairEdgeChunk(thread const MeshSDFPair& pair, float reach, float precision,
                              thread const MeshQueryData& data, thread const Hulls& hulls, uint lane, uint width,
                              uint group, uint groups, uint chunk, uint chunkCount,
                              threadgroup atomic_uint* bins, threadgroup uint* winners,
                              device uint2* chunkOut) {
    const MeshPairQuery<Hulls> query{pair, data, hulls, reach, precision, pair.a.kind == SHAPE_MESH_SDF,
                                     pair.b.kind == SHAPE_MESH_SDF,
                                     pair.a.kind == SHAPE_PLANE ? 0u : pair.b.kind == SHAPE_PLANE ? 1u : 2u};
    if (!query.edge_route()) return;
    MeshReduction reduction(bins + group * meshReductionSlots, query.mesh(), lane, width);
    query.gather_edges(reduction, lane, width, group, groups, chunk, chunkCount);
    threadgroup uint* rank = winners;
    threadgroup uint* key = winners + meshReductionSlots;
    for (uint g = 0; g < groups; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group != g) continue;
        for (uint tile = 0; tile < meshReductionTiles; ++tile) {
            const uint slot = tile * width + lane;
            if (slot >= meshReductionSlots) continue;
            const uint r = reduction.ranks[tile], k = reduction.keys[tile];
            if (g == 0u || (k != UINT_MAX && (key[slot] == UINT_MAX || r > rank[slot] || (r == rank[slot] && k < key[slot])))) {
                rank[slot] = r;
                key[slot] = k;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thread_id = group * width + lane, threads = groups * width;
    for (uint slot = thread_id; slot < meshReductionSlots; slot += threads) {
        chunkOut[slot] = uint2(rank[slot], key[slot]);
    }
}

// Pass 2 of a multi-threadgroup mesh-mesh pair: merge `chunkCount` partial winner tables from
// `chunkIn` and rebuild the winning contacts in slot order.
template <typename Hulls>
inline void meshPairContactsFromChunks(thread const MeshSDFPair& pair, float reach, float precision,
                                       thread const MeshQueryData& data, thread const Hulls& hulls, uint lane,
                                       uint width, uint group, uint groups, uint chunkCount,
                                       device const uint2* chunkIn, thread MeshContactOutput& out,
                                       threadgroup uint* winners) {
    out.count = 0u;
    out.normalBA = float3(0);
    const MeshPairQuery<Hulls> query{pair, data, hulls, reach, precision, pair.a.kind == SHAPE_MESH_SDF,
                                     pair.b.kind == SHAPE_MESH_SDF,
                                     pair.a.kind == SHAPE_PLANE ? 0u : pair.b.kind == SHAPE_PLANE ? 1u : 2u};
    if (!query.edge_route()) return;
    threadgroup uint* rank = winners;
    threadgroup uint* key = winners + meshReductionSlots;
    const uint thread_id = group * width + lane, threads = groups * width;
    for (uint slot = thread_id; slot < meshReductionSlots; slot += threads) {
        uint bestR = 0u;
        uint bestK = UINT_MAX;
        for (uint c = 0u; c < chunkCount; ++c) {
            const uint2 rk = chunkIn[c * meshReductionSlots + slot];
            if (rk.y != UINT_MAX && (bestK == UINT_MAX || rk.x > bestR || (rk.x == bestR && rk.y < bestK))) {
                bestR = rk.x;
                bestK = rk.y;
            }
        }
        rank[slot] = bestR;
        key[slot] = bestK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    meshPairContactsFinish<Hulls, true>(query, lane, width, group, groups, out, winners);
}

// The contacts of a pair with at least one mesh, written to `out.rows` (lane zero
// owns the count after the final barrier).
template <typename Hulls>
inline void meshPairContacts(thread const MeshSDFPair& pair, float reach, float precision,
                             thread const MeshQueryData& data, thread const Hulls& hulls, uint lane, uint width,
                             uint group, uint groups, thread MeshContactOutput& out, threadgroup atomic_uint* bins,
                             threadgroup uint* winners) {
    // Every thread of the threadgroup takes the same pair: `groups` SIMD groups of `width` lanes.
    // `bins` holds meshReductionSlots words per SIMD group, `winners` 3 meshReductionSlots words.
    out.count = 0u;
    out.normalBA = float3(0);
    const MeshPairQuery<Hulls> query{pair, data, hulls, reach, precision, pair.a.kind == SHAPE_MESH_SDF,
                                     pair.b.kind == SHAPE_MESH_SDF,
                                     pair.a.kind == SHAPE_PLANE ? 0u : pair.b.kind == SHAPE_PLANE ? 1u : 2u};
    if (!query.meshA && !query.meshB) return;
    MeshReduction reduction(bins + group * meshReductionSlots, query.mesh(), lane, width);
    query.gather(reduction, lane, width, group, groups);
    // Merge the SIMD groups' slot winners: the higher rank, then the lower candidate.
    threadgroup uint* rank = winners;
    threadgroup uint* key = winners + meshReductionSlots;
    for (uint g = 0; g < groups; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group != g) continue;
        for (uint tile = 0; tile < meshReductionTiles; ++tile) {
            const uint slot = tile * width + lane;
            if (slot >= meshReductionSlots) continue;
            const uint r = reduction.ranks[tile], k = reduction.keys[tile];
            if (g == 0u || (k != UINT_MAX && (key[slot] == UINT_MAX || r > rank[slot] || (r == rank[slot] && k < key[slot])))) {
                rank[slot] = r;
                key[slot] = k;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    meshPairContactsFinish<Hulls, false>(query, lane, width, group, groups, out, winners);
}
