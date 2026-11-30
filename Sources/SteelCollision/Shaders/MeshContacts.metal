// Mesh contacts, after Newton's mesh collision (newton/_src/geometry):
// - a mesh and a plane: every mesh vertex within reach of the plane;
// - a mesh and a convex shape: the triangle hierarchy finds the nearby triangles
//   and each triangle collides with the shape through the convex pair code
//   (narrow_phase.py); see the hand-off at meshTriangleConvexContacts;
// - two meshes: every feature edge of each mesh is searched for its deepest
//   point in the other's distance field (sdf_contact.py, do_edge_sdf_collision_func).
// The candidates of a pair are reduced by contact_reduction.py's slots: twenty
// icosahedron normal bins, each with six spatial extremes and its deepest
// contact, and a hundred voxel cells that keep their deepest contact.
// Contacts are speculative: every candidate within `reach` is kept with its own
// signed gap. There is no swept or time-of-impact query.
// A SIMD group cooperates on one pair; only lane zero owns the pair's output.

struct MeshSDFCollider {
    float4 originVoxel;      // grid origin (mesh frame), voxel size
    uint4 dimensionsOffset;  // grid dimensions, first distance
    uint2 vertexRange;       // mesh vertices in the sample buffer
    uint2 edgeRange;         // feature edges, two records each
    uint2 triangleTree;      // triangle hierarchy [start, end)
    uint2 reserved;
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

inline bool sampleMeshSDF(float3 point, MeshSDFCollider field, device const float* distances,
                          thread float& distance, thread float3& gradient) {
    float voxel = field.originVoxel.w;
    float3 p = (point - field.originVoxel.xyz) / voxel;
    uint3 dims = field.dimensionsOffset.xyz;
    if (any(p < 0.0f) || any(p > float3(dims - 1u))) return false;
    uint3 b = min(uint3(p), dims - 2u);
    float3 f = p - float3(b);
    uint y = dims.x, z = dims.x * dims.y;
    uint i = field.dimensionsOffset.w + b.x + y * b.y + z * b.z;
    float d000 = distances[i], d100 = distances[i + 1], d010 = distances[i + y], d110 = distances[i + y + 1];
    float d001 = distances[i + z], d101 = distances[i + z + 1];
    float d011 = distances[i + z + y], d111 = distances[i + z + y + 1];
    float z0y0 = mix(d000, d100, f.x), z0y1 = mix(d010, d110, f.x);
    float z1y0 = mix(d001, d101, f.x), z1y1 = mix(d011, d111, f.x);
    float z0 = mix(z0y0, z0y1, f.y), z1 = mix(z1y0, z1y1, f.y);
    distance = mix(z0, z1, f.z);
    gradient = float3(mix(mix(d100-d000, d110-d010, f.y), mix(d101-d001, d111-d011, f.y), f.z),
                      mix(z0y1-z0y0, z1y1-z1y0, f.z), z1-z0) / voxel;
    return true;
}

// Outside the grid the field continues as the distance to the grid box plus the
// value at the nearest grid point (Newton's sample_clamped). The returned
// direction is the outward field gradient, unnormalized.
inline float sampleMeshSDFClamped(float3 point, MeshSDFCollider field, device const float* distances,
                                  thread float3& direction) {
    const float3 lower = field.originVoxel.xyz;
    const float3 upper = lower + float3(field.dimensionsOffset.xyz - 1u) * field.originVoxel.w;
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

inline float3 closestOnMaterialEdge(float3 point, float3 start, float3 edge) {
    return start + clamp(dot(point - start, edge) / max(dot(edge, edge), 1.e-30f), 0.f, 1.f) * edge;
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
inline uint closestMeshTriangle(float3 point, MeshSDFCollider field, device const float4* samples,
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
// Contact reduction (contact_reduction.py, default icosahedron configuration).

constant uint meshNormalBins = 20u;
constant uint meshSpatialDirections = 6u;
constant uint meshVoxelSlots = 100u;
constant uint meshReductionSlots = meshNormalBins * (meshSpatialDirections + 1u) + meshVoxelSlots;
constant uint meshReductionTiles = (meshReductionSlots + 31u) / 32u;
// A slot packs the top 22 bits of an ordered score with a 10-bit candidate
// index within one block of 1024 candidates. Each block is merged into the
// lanes' slot winners before the next block starts.
constant uint meshCandidateBlock = 1024u;
// Spatial extremes take candidates within this fraction of the reference
// mesh's diagonal (contact_reduction_global.py BETA_THRESHOLD).
constant float meshReductionBeta = 1.0e-4f;

constant float3 meshBinNormals[meshNormalBins] = {
    float3(0.801030710f, 0.296408060f, -0.520088510f), float3(0.296408080f, 0.801030700f, -0.520088510f),
    float3(-0.296408060f, 0.520088510f, -0.801030710f), float3(-0.158165950f, -0.158165960f, -0.974662540f),
    float3(0.520088510f, -0.296408080f, -0.801030700f), float3(0.801030700f, -0.520088510f, 0.296408080f),
    float3(0.520088510f, -0.801030710f, -0.296408060f), float3(0.577350270f, 0.577350270f, 0.577350270f),
    float3(0.974662540f, 0.158165950f, 0.158165960f), float3(-0.520088510f, 0.801030710f, 0.296408060f),
    float3(0.158165960f, 0.974662540f, 0.158165950f), float3(-0.974662540f, -0.158165950f, -0.158165960f),
    float3(-0.801030700f, 0.520088510f, -0.296408080f), float3(-0.158165960f, -0.974662540f, -0.158165950f),
    float3(-0.577350270f, -0.577350270f, -0.577350270f), float3(0.158165950f, 0.158165960f, 0.974662540f),
    float3(-0.520088510f, 0.296408080f, 0.801030700f), float3(-0.801030710f, -0.296408060f, 0.520088510f),
    float3(-0.296408080f, -0.801030700f, 0.520088510f), float3(0.296408060f, -0.520088510f, 0.801030710f)};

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
        // Newton gives the spatial extremes only to candidates within beta. A
        // speculative candidate that is still apart competes below every
        // touching one, so an approaching face keeps its support polygon.
        {
            const float3 pole = meshBinNormals[bin], seed = abs(pole.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0);
            const float3 u = normalize(seed - pole * dot(seed, pole)), v = cross(pole, u);
            const float3 offset = point - reference.center;
            const float2 position = float2(dot(offset, u), dot(offset, v));
            const float extent = 4.f * length(reference.dimensions.xyz);
            const float tier = gap < beta ? 0.f : 4.f * extent;
            for (uint i = 0; i < meshSpatialDirections; ++i) {
                const float angle = float(i) * (2.f * M_PI_F / float(meshSpatialDirections));
                offerSlot(base + i, clamp(dot(position, float2(cos(angle), sin(angle))), -extent, extent) - tier, id);
            }
        }
        const float3 cellf = (local / max(reference.dimensions.xyz, float3(1.e-8f)) + .5f) * float3(grid);
        const uint3 cell = uint3(clamp(cellf, float3(0), float3(grid - 1u)));
        const uint voxel = min(cell.x + grid.x * (cell.y + grid.y * cell.z), meshVoxelSlots - 1u);
        offerSlot(meshNormalBins * (meshSpatialDirections + 1u) + voxel, -gap, id);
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

    // A candidate that wins several slots is emitted once, by its first slot.
    uint uniqueKey(uint tile, uint lane, uint width) const {
        const uint id = keys[tile];
        bool duplicate = false;
        for (uint previous = 0; previous <= tile; ++previous)
            for (ushort k = 0; k < width; ++k) {
                const uint other = simd_shuffle(keys[previous], k);
                duplicate |= (previous != tile || k < lane) && id == other;
            }
        return duplicate ? UINT_MAX : id;
    }
};

// ---------------------------------------------------------------------------
// Mesh triangles against a convex shape.

// The most contacts one triangle contributes.
constant uint meshTriangleContacts = 8u;

struct MeshTriangle {
    float3 a, b, c;  // world positions
};

// HAND-OFF to the unified narrow phase (Newton: narrow_phase.py
// narrow_phase_process_mesh_triangle_contacts_kernel). A mesh triangle collides
// with a convex shape through the same convex pair code as any other pair: the
// triangle as a support-map shape, MPR/GJK for the witness, then the pair's
// manifold. Write at most meshTriangleContacts contacts (the point on the
// triangle, the point on the convex shape) with gaps up to `reach`, set
// `normal` from the triangle to the convex shape and return the count. The
// midphase above it (the triangle hierarchy walk) and the reduction below it are
// done; the convex shape's hull, if any, is `data.hullRanges[convex.collider]`.
// Until the unified narrow phase fills this in, a mesh and a convex shape have
// no contacts.
inline uint meshTriangleConvexContacts(thread const MeshTriangle& triangle, thread const NPCShape& convex, float reach,
                                       thread const MeshQueryData& data, thread float3* onTriangle,
                                       thread float3* onConvex, thread float3& normal) {
    return 0u;
}

// ---------------------------------------------------------------------------
// The pair query.

struct MeshPairQuery {
    MeshSDFPair pair;
    MeshQueryData data;
    float reach, precision;
    bool meshA, meshB;  // which shapes are meshes
    uint planeSide;     // the plane side of a mesh-plane pair, or 2

    NPCShape mesh() const { return meshA ? pair.a : pair.b; }
    NPCShape other() const { return meshA ? pair.b : pair.a; }
    MeshSDFCollider field(uint side) const { return data.fields[side ? pair.b.collider : pair.a.collider]; }

    // A candidate id: kind in the top bits and an index the candidate can be rebuilt from.
    //   plane:  vertex index
    //   convex: (triangle address in the hierarchy << 3) | contact index
    //   edges:  (side << 28) | edge index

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
        const uint count = min(meshTriangleConvexContacts(triangle_at(address), convex_shape(), reach, data,
                                                          onTriangle, onConvex, fromTriangle), meshTriangleContacts);
        for (uint k = 0; k < count; ++k) {
            pointsA[k] = meshA ? onTriangle[k] : onConvex[k];
            pointsB[k] = meshA ? onConvex[k] : onTriangle[k];
        }
        normal = meshA ? fromTriangle : -fromTriangle;
        return count;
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

    // Newton's do_edge_sdf_collision_func: Brent's method for the deepest point
    // of an edge in a field, five queries past the cached midpoint value, then
    // the endpoints Brent's bracket still contains. `endpoint` is 0 for an
    // interior point, 1 for v0 and 2 for v1.
    float edge_search(float3 v0, float3 v1, float midpoint, MeshSDFCollider target,
                      thread float3& point, thread uint& endpoint) const {
        const float golden = 0.381966011f;
        const float3 edge = v1 - v0;
        const float length2 = length_squared(edge);
        const float inverseLength = length2 > 0.f ? rsqrt(length2) : 1.e12f;
        const float floor = .5f * min(precision, .5f * target.originVoxel.w) * inverseLength;
        float a = 0.f, b = 1.f, x = .5f, w = .5f, v = .5f;
        float fx = midpoint, fw = midpoint, fv = midpoint;
        float d = 0.f, e = 0.f;
        float3 unused;
        for (uint iteration = 0; iteration < 5u; ++iteration) {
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
            const float fu = sampleMeshSDFClamped(v0 + edge * u, target, data.distances, unused);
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
        endpoint = 0u;
        float bestT = x, best = fx;
        if (a == 0.f) {
            const float f0 = sampleMeshSDFClamped(v0, target, data.distances, unused);
            if (f0 < best) { bestT = 0.f; best = f0; endpoint = 1u; }
        }
        if (b == 1.f) {
            const float f1 = sampleMeshSDFClamped(v1, target, data.distances, unused);
            if (f1 < best) { bestT = 1.f; best = f1; endpoint = 2u; }
        }
        point = v0 + edge * bestT;
        return best;
    }

    // Feature edge `index` of mesh `side` against the other mesh's field.
    bool edge_contact(uint id, thread float3& pointA, thread float3& pointB, thread float3& normal) const {
        const uint side = id >> 28u, index = id & 0x0fffffffu;
        const NPCShape source = side ? pair.b : pair.a, target = side ? pair.a : pair.b;
        const MeshSDFCollider sourceField = field(side), targetField = field(1u - side);
        if (index >= sourceField.edgeRange.y) return false;
        const float4 r0 = data.samples[sourceField.edgeRange.x + 2u * index];
        const float4 r1 = data.samples[sourceField.edgeRange.x + 2u * index + 1u];
        const float4 inverse = q_conj(target.rotation);
        const float4 rotation = q_mul(inverse, source.rotation);
        const float3 offset = q_rotate(inverse, source.center - target.center);
        const float3 v0 = offset + q_rotate(rotation, r0.xyz), v1 = offset + q_rotate(rotation, r1.xyz);
        const float3 middle = .5f * (v0 + v1);
        float3 direction;
        const float midpoint = sampleMeshSDFClamped(middle, targetField, data.distances, direction);
        if (!(midpoint <= .5f * distance(v0, v1) + reach)) return false;
        float3 local;
        uint endpoint;
        const float gap = edge_search(v0, v1, midpoint, targetField, local, endpoint);
        // Each mesh vertex belongs to one of its edges (corner ownership).
        const uint owned = as_type<uint>(r1.w);
        if (!(gap < reach) || (endpoint != 0u && !(owned & endpoint))) return false;
        sampleMeshSDFClamped(local, targetField, data.distances, direction);
        const float magnitude = length(direction);
        direction = magnitude > 0.f ? direction / magnitude : normalize(local + float3(0, 0, 1.e-12f));
        const float3 outward = q_rotate(target.rotation, direction);
        const float3 point = target.center + q_rotate(target.rotation, local);
        const float3 onTarget = point - gap * outward;
        pointA = side ? onTarget : point;
        pointB = side ? point : onTarget;
        normal = side ? outward : -outward;
        return true;
    }

    bool contact(uint id, thread float3& pointA, thread float3& pointB, thread float3& normal) const {
        if (planeSide < 2u) return plane_contact(id, pointA, pointB, normal);
        if (meshA && meshB) return edge_contact(id, pointA, pointB, normal);
        return convex_contact(id, pointA, pointB, normal);
    }

    void offer_id(thread const MeshReduction& reduction, uint id) const {
        float3 a, b, n;
        if (contact(id, a, b, n)) reduction.offer(.5f * (a + b), n, dot(b - a, n), id);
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

    // Every candidate goes through the reduction; returns with the winners in `reduction`.
    void gather(thread MeshReduction& reduction, uint lane, uint width) const {
        if (planeSide < 2u) {
            const uint count = field(1u - planeSide).vertexRange.y;
            for (uint first = 0; first < count; first += meshCandidateBlock) {
                const uint end = min(count, first + meshCandidateBlock);
                for (uint i = first + lane; i < end; i += width) offer_id(reduction, i);
                reduction.flush(first, lane, width);
            }
            return;
        }
        if (meshA && meshB) {
            for (uint side = 0; side < 2u; ++side) {
                const uint count = min(field(side).edgeRange.y, 0x0fffffffu);
                for (uint first = 0; first < count; first += meshCandidateBlock) {
                    const uint end = min(count, first + meshCandidateBlock);
                    for (uint i = first + lane; i < end; i += width) offer_id(reduction, (side << 28u) | i);
                    reduction.flush((side << 28u) | first, lane, width);
                }
            }
            return;
        }
        // Midphase: walk the triangle hierarchy uniformly; queue each overlapping
        // triangle on the next lane. The queue is processed when it is full or the
        // next triangle starts a new candidate block.
        float3 lower, upper;
        convex_bounds(lower, upper);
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
            for (uint i = 0; i < count; ++i, node += 3u) {
                const float3 a = data.samples[node].xyz, b = data.samples[node + 1u].xyz, c = data.samples[node + 2u].xyz;
                if (any(min(min(a, b), c) > upper) || any(max(max(a, b), c) < lower)) continue;
                const uint id = (node - tree.x) << 3u;
                const uint idBlock = id / meshCandidateBlock;
                if (queued == width || (queued > 0u && idBlock != block)) {
                    if (mine != UINT_MAX)
                        for (uint k = 0; k < meshTriangleContacts; ++k) offer_id(reduction, mine | k);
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
            if (mine != UINT_MAX)
                for (uint k = 0; k < meshTriangleContacts; ++k) offer_id(reduction, mine | k);
            reduction.flush(block * meshCandidateBlock, lane, width);
        }
    }
};

// The contacts of a pair with at least one mesh, written to `out.rows` (lane zero
// owns the count after the final barrier). A torus has no exact support map and
// no mesh contacts.
inline void meshPairContacts(thread const MeshSDFPair& pair, float reach, float precision,
                             thread const MeshQueryData& data, uint lane, uint width,
                             thread MeshContactOutput& out, threadgroup atomic_uint* bins) {
    out.count = 0u;
    out.normalBA = float3(0);
    MeshPairQuery query;
    query.pair = pair;
    query.data = data;
    query.reach = reach;
    query.precision = precision;
    query.meshA = pair.a.kind == SHAPE_MESH_SDF;
    query.meshB = pair.b.kind == SHAPE_MESH_SDF;
    query.planeSide = pair.a.kind == SHAPE_PLANE ? 0u : pair.b.kind == SHAPE_PLANE ? 1u : 2u;
    if (!query.meshA && !query.meshB) return;
    if (pair.a.kind == SHAPE_TORUS || pair.b.kind == SHAPE_TORUS) return;
    MeshReduction reduction(bins, query.mesh(), lane, width);
    query.gather(reduction, lane, width);
    for (uint tile = 0; tile < meshReductionTiles; ++tile) {
        const uint id = reduction.uniqueKey(tile, lane, width);
        float3 a = 0.f, b = 0.f, n = 0.f;
        const bool valid = id != UINT_MAX && query.contact(id, a, b, n);
        const uint slot = out.count + simd_prefix_exclusive_sum(uint(valid));
        if (valid && slot < MESH_MANIFOLD_CAPACITY)
            out.rows[slot] = {packed_float3(a), packed_float3(b), packed_float3(n), id};
        out.count = min(uint(MESH_MANIFOLD_CAPACITY), out.count + simd_sum(uint(valid)));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}
