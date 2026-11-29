// Mesh distance-field queries. Pair-local transforms keep the SDF lookup
// independent of the world origin and preserve the same features in replicas.
struct MeshSDFCollider {
    float4 originVoxel;
    uint4 dimensionsOffset;
    uint4 sampleRange;
    uint4 sampleBlocks;
    uint2 edgeRange;
    uint exteriorFaceMask;
    uint reserved0;
    uint2 triangleTree;
    uint2 reserved1;
};

// Optional per-detection scratch supplied by a parallel contact producer.
struct MeshSDFCachedWitness {
    packed_float3 midpoint;
    float gap;
    packed_float3 normal;
    uint feature;
};

struct MeshSweepTile;
struct MeshSweepFaceTile;
struct MeshProjectedEnd;

struct MeshSDFPair {
    NPCShape a, b;
    uint2 hullA, hullB;
    device const MeshSDFCachedWitness* surface[2];
    device const uint2* fittedBins;
    device const MeshSDFCachedWitness* fittedEdges;
    device const float2* translation;
    device atomic_uint* translationVeto;
    uint workTiles, fittedTiles;
    device const MeshSweepTile* incidentSweep;
    device const MeshSweepFaceTile* incidentFaces;
    device const MeshProjectedEnd* projectedEnd;
    device const MeshProjectedEnd* projectedSweep;
    device const uint2* endBins;
    device const MeshSDFCachedWitness* genericEndSurface;
};

// Per-step rigid motion at a collider's centre, in world axes. Keeping this
// input outside the field query also permits instantaneous collision queries.
struct MeshSDFMotion {
    float3 shift[2], spin[2];
    float3 relative(uint side, float3 point, NPCShape source, NPCShape target) const {
        return shift[side] - shift[1u - side] + cross(spin[side], point - source.center)
               - cross(spin[1u - side], point - target.center);
    }
};

constant uint meshNormalBinCount = 12;
constant uint meshDirectionSlots = MESH_DIRECTION_SLOTS;
constant uint meshSpatialSlots = MESH_SPATIAL_SLOTS;
constant uint meshPatchSlots = meshNormalBinCount * meshDirectionSlots + meshSpatialSlots;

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

// The exact signed distance is 1-Lipschitz. Each corner supplies an independent
// bound on the surface distance. Use the closest distance to zero allowed
// by their intersection when preparing a stabilization velocity.
inline float meshGapCorrection(thread const NPContact& contact,
                               float gap,
                               thread const MeshSDFPair& pair,
                               device const MeshSDFCollider* fields,
                               device const float* values) {
    if (gap == 0.f)
        return 0.f;
    const bool sourceA = !(contact.feature & (1u << 29));
    const NPCShape target = sourceA ? pair.b : pair.a;
    const MeshSDFCollider field = fields[target.collider];
    const float3 point = q_rotate(q_conj(target.rotation), (sourceA ? contact.xA : contact.xB) - target.center);
    const float spacing = field.originVoxel.w;
    const float3 cell = (point - field.originVoxel.xyz) / spacing;
    const uint3 dims = field.dimensionsOffset.xyz;
    if (any(cell < 0.f) || any(cell > float3(dims - 1u)))
        return 0.f;
    const uint3 bottom = min(uint3(cell), dims - 2u);
    const float3 frac = cell - float3(bottom);
    const uint3 stride = uint3(1u, dims.x, dims.x * dims.y);
    const uint base = field.dimensionsOffset.w + bottom.x + stride.y * bottom.y + stride.z * bottom.z;
    float upper = FLT_MAX, lower = -FLT_MAX;
    float value = 0.f;
    for (uint k = 0; k < 8u; ++k) {
        const uint3 c = uint3(k & 1u, (k >> 1u) & 1u, k >> 2u);
        const float3 w = select(1.f - frac, frac, c != 0u);
        const float v = values[base + c.x + c.y * stride.y + c.z * stride.z];
        const float distance = spacing * length(frac - float3(c));
        upper = min(upper, v + distance);
        lower = max(lower, v - distance);
        value += v * w.x * w.y * w.z;
    }
    // A swept contact can reference a different tangent at the start pose.
    // Corner bounds apply only to the material sample that generated this gap.
    if (abs(value - gap) > max(2.e-6f, spacing * 1.e-3f))
        return 0.f;
    return gap < 0.f ? clamp(upper - gap, 0.f, -gap) : -clamp(gap - lower, 0.f, gap);
}

inline bool sampleSDFPrimitive(float3 p, uint type, float3 size, thread float& distance, thread float3& gradient) {
    if (type == SHAPE_BOX) {
        float3 q = abs(p) - 0.5f * size;
        float3 exterior = max(q, 0.0f);
        float3 signs = select(float3(1), float3(-1), p < 0.0f);
        float radius = length(exterior);
        if (radius > 0.0f) {
            distance = radius;
            gradient = signs * exterior / radius;
        } else {
            uint axis = q.x >= q.y && q.x >= q.z ? 0 : q.y >= q.z ? 1 : 2;
            distance = q[axis];
            gradient = float3(0);
            gradient[axis] = signs[axis];
        }
        return true;
    }
    if (type == SHAPE_SPHERE || type == SHAPE_CAPSULE) {
        float halfHeight = type == SHAPE_CAPSULE ? 0.5f * size.x : 0.0f;
        float radius = type == SHAPE_CAPSULE ? size.y : 0.5f * size.x;
        float3 radial = p - float3(0, 0, clamp(p.z, -halfHeight, halfHeight));
        float separation = length(radial);
        distance = separation - radius;
        gradient = separation > 0.0f ? radial / separation : float3(1, 0, 0);
        return true;
    }
    if (type == SHAPE_TORUS) {
        float radial = length(p.xy);
        float2 axis = radial > 0.0f ? p.xy / radial : float2(1, 0);
        float3 delta = p - float3(size.x * axis, 0);
        float separation = length(delta);
        distance = separation - size.y;
        gradient = separation > 0.0f ? delta / separation : float3(axis, 0);
        return true;
    }
    return false;
}

struct MeshPlaneSupport {
    float gap;
    uint vertexIndex;
};

inline float3 closestOnMaterialTriangle(float3 point, float3 a, float3 b, float3 c);

inline uint closestMeshTriangle(float3 point, MeshSDFCollider field, device const float4* samples,
                                thread float& bestSquared, thread float3& closest) {
    uint triangle = UINT_MAX;
    for (uint node = field.triangleTree.x; node < field.triangleTree.y;) {
        const float4 lo = samples[node], hi = samples[node + 1u];
        const float3 outside = max(max(lo.xyz - point, point - hi.xyz), 0.f);
        if (length_squared(outside) > bestSquared) {
            node = as_type<uint>(lo.w);
            continue;
        }
        node += 2u;
        for (uint i = 0; i < as_type<uint>(hi.w); ++i) {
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

// An affine signed distance takes its minimum at a mesh vertex.
inline MeshPlaneSupport meshPlaneSupport(float3 localNormal, float offset, uint2 range,
                                         device const float4* vertices, uint lane, uint width) {
    uint index = UINT_MAX;
    float separation = FLT_MAX;
    for (uint i = lane; i < range.y; i += width) {
        const float gap = offset + dot(vertices[range.x + i].xyz, localNormal);
        if (gap < separation) {
            separation = gap;
            index = i;
        }
    }
    const float minimum = simd_min(separation);
    return {minimum, simd_min(separation == minimum ? index : UINT_MAX)};
}

// With a plane the exact support comes from mesh vertices. Pick the deepest
// vertex and extremal points of its support patch so a long peg rests on both
// ends, including when many face samples have virtually identical depths.
inline void meshPlanarSupportContacts(NPCShape mesh, float3 origin, float3 n, bool planeA,
                                     float reach, MeshSDFCollider field, device const float4* vertices,
                                     uint lane, uint width, thread MeshSurfacePatch& out, thread float3* normals) {
    const float3 localN = q_rotate(q_conj(mesh.rotation), n);
    const float offset = dot(mesh.center - origin, n);
    if (offset - dot(abs(localN), 0.5f * mesh.dimensions.xyz) > reach + 2e-6f) return;

    const uint2 range = field.sampleRange.zw;
    const auto support = meshPlaneSupport(localN, offset, range, vertices, lane, width);
    const float minimum = support.gap;
    if (minimum > reach) return;
    const uint deepest = support.vertexIndex;
    const float band = min(reach, minimum + max(2.0e-5f, 0.15f * field.originVoxel.w));
    const float3 u = normalize(cross(abs(localN.x) > 0.7f ? float3(0, 1, 0) : float3(1, 0, 0), localN));
    const float3 v = cross(localN, u);
    const float3 axes[4] = {u + v, u - v, v - u, -u - v};
    uint selected[5] = {deepest, deepest, deepest, deepest, deepest};
    float extrema[4];
    for (uint k = 0; k < 4; ++k) extrema[k] = dot(vertices[range.x + deepest].xyz, axes[k]);
    for (uint i = lane; i < range.y; i += width) {
        const float3 x = vertices[range.x + i].xyz;
        if (offset + dot(x, localN) > band) continue;
        for (uint k = 0; k < 4; ++k) {
            const float value = dot(x, axes[k]);
            if (value > extrema[k] || (value == extrema[k] && i < selected[k + 1])) {
                extrema[k] = value;
                selected[k + 1] = i;
            }
        }
    }
    for (uint k = 0; k < 4; ++k) {
        const float best = simd_max(extrema[k]);
        selected[k + 1] = simd_min(extrema[k] == best ? selected[k + 1] : UINT_MAX);
    }
    // The centre of a flat support face can carry a pure normal load. Verify
    // that it lies on the mesh: a socket or disconnected feet can surround air.
    // A sampled point near the centre would introduce an artificial moment arm.
    if (lane == 0) {
        float3 center = 0.f;
        bool quadrilateral = true;
        for (uint j = 1; j <= 4; ++j) {
            center += .25f * vertices[range.x + selected[j]].xyz;
            for (uint k = 1; k < j; ++k) quadrilateral &= selected[j] != selected[k];
        }
        if (quadrilateral) {
            const float tolerance = 8.f * FLT_EPSILON * mesh.dimensions.w;
            float squared = tolerance * tolerance;
            float3 onMesh;
            const uint triangle = closestMeshTriangle(center, field, vertices, squared, onMesh);
            bool distinct = triangle != UINT_MAX;
            if (distinct) {
                for (uint k = 0; k < 5; ++k)
                    distinct &= distance_squared(onMesh, vertices[range.x + selected[k]].xyz) > tolerance * tolerance;
            }
            if (distinct) {
                const float3 point = mesh.center + q_rotate(mesh.rotation, onMesh);
                const float3 onPlane = point - n * (offset + dot(onMesh, localN));
                normals[out.count] = planeA ? n : -n;
                out.contacts[out.count++] = NPContact{planeA ? onPlane : point, planeA ? point : onPlane,
                                                      triangle | (3u << 29)};
            }
        }
    }
    // A second contact can tip this body during the solve. Sample support
    // directions on the lower hemisphere and retain any part of the lower
    // convex hull that the touching footprint does not cover. Each vertex
    // retains its own separation, including positive gaps.
    constexpr uint directions = 8u;
    uint lower[directions];
    float scores[directions];
    float3 direction[directions];
    for (uint j = 0; j < directions; ++j) {
        const float angle = float(j) * M_PI_F / 4.f;
        direction[j] = cos(angle) * u + sin(angle) * v - localN;
        lower[j] = UINT_MAX;
        scores[j] = -FLT_MAX;
    }
    for (uint i = lane; i < range.y; i += width) {
        const float3 x = vertices[range.x + i].xyz;
        if (offset + dot(localN, x) > reach) continue;
        for (uint j = 0; j < directions; ++j) {
            const float score = dot(direction[j], x);
            if (score > scores[j] || (score == scores[j] && i < lower[j])) {
                scores[j] = score;
                lower[j] = i;
            }
        }
    }
    for (uint j = 0; j < directions; ++j) {
        const float best = simd_max(scores[j]);
        lower[j] = simd_min(scores[j] == best ? lower[j] : UINT_MAX);
        scores[j] = best;
    }
    if (lane != 0u) return;
    for (uint k = 0; k < 5; ++k) {
        const uint i = selected[k];
        bool duplicate = false;
        for (uint l = 0; l < k; ++l) duplicate |= i == selected[l];
        if (duplicate) continue;
        const float3 local = vertices[range.x + i].xyz;
        const float3 point = mesh.center + q_rotate(mesh.rotation, local);
        const float3 onPlane = point - n * (offset + dot(local, localN));
        normals[out.count] = planeA ? n : -n;
        out.contacts[out.count++] = NPContact{planeA ? onPlane : point, planeA ? point : onPlane, i | (1u << 30)};
    }
    float covered[directions];
    for (uint j = 0; j < directions; ++j) {
        covered[j] = -FLT_MAX;
        for (uint k = 0; k < 5u; ++k)
            covered[j] = max(covered[j], dot(direction[j], vertices[range.x + selected[k]].xyz));
    }
    while (out.count < MAX_CONTACTS) {
        uint pick = UINT_MAX;
        float largest = 4.f * FLT_EPSILON * mesh.dimensions.w;
        for (uint j = 0; j < directions; ++j) {
            if (lower[j] == UINT_MAX) continue;
            const float deficit = scores[j] - covered[j];
            if (deficit > largest) { largest = deficit; pick = j; }
        }
        if (pick == UINT_MAX) break;
        const uint i = lower[pick];
        const float3 local = vertices[range.x + i].xyz;
        for (uint j = 0; j < directions; ++j) {
            covered[j] = max(covered[j], dot(direction[j], local));
            if (lower[j] == i) lower[j] = UINT_MAX;
        }
        const float3 point = mesh.center + q_rotate(mesh.rotation, local);
        const float3 onPlane = point - n * (offset + dot(localN, local));
        normals[out.count] = planeA ? n : -n;
        out.contacts[out.count++] = NPContact{planeA ? onPlane : point, planeA ? point : onPlane, i | (1u << 30)};
    }
}

inline void meshPlaneContacts(thread const MeshSDFPair& p, float reach, MeshSDFCollider field,
                              device const float4* vertices, uint lane, uint width,
                              thread MeshSurfacePatch& out, thread float3* normals) {
    const bool planeA = p.a.kind == SHAPE_PLANE;
    const NPCShape plane = planeA ? p.a : p.b, mesh = planeA ? p.b : p.a;
    const float3 n = q_rotate(plane.rotation, float3(0, 0, 1));
    meshPlanarSupportContacts(mesh, plane.center, n, planeA, reach, field, vertices, lane, width, out, normals);
}

inline float3 meshPairHalfExtent(uint type, float4 shape) {
    if (type == SHAPE_MESH_SDF || type == SHAPE_BOX) return 0.5f * shape.xyz;
    if (type == SHAPE_CAPSULE) return float3(shape.y, shape.y, 0.5f * shape.x + shape.y);
    return float3(shape.w);
}

// The grid broad phase uses bounding spheres for single colliders. A cheap
// test of the two local boxes avoids scanning a whole mesh when only those
// spheres overlap. The boxes are conservative for all supported primitives.
inline bool meshPairBoundsSeparated(thread const MeshSDFPair& p, float reach) {
    if (p.a.kind == SHAPE_PLANE || p.b.kind == SHAPE_PLANE || p.a.kind == SHAPE_HULL || p.b.kind == SHAPE_HULL)
        return false;
    const float3 halfA = meshPairHalfExtent(p.a.kind, p.a.dimensions), halfB = meshPairHalfExtent(p.b.kind, p.b.dimensions);
    const float4 invA = q_conj(p.a.rotation), invB = q_conj(p.b.rotation);
    const float3 delta = p.b.center - p.a.center;
    const float allowance = reach + 2.0e-6f * (1.0f + length(delta) + p.a.dimensions.w + p.b.dimensions.w);
    for (uint i = 0; i < 3; i++) {
        float3 basis = float3(0);
        basis[i] = 1.0f;
        const float3 axisA = q_rotate(p.a.rotation, basis);
        const float3 axisB = q_rotate(p.b.rotation, basis);
        if (abs(dot(delta, axisA)) > halfA[i] + dot(abs(q_rotate(invB, axisA)), halfB) + allowance ||
            abs(dot(delta, axisB)) > halfB[i] + dot(abs(q_rotate(invA, axisB)), halfA) + allowance)
            return true;
    }
    return false;
}

struct MeshSDFWitness {
    float3 midpoint;
    float3 normal;
    float gap;
    uint feature;
};

inline bool sameMeshContact(MeshSDFWitness a, MeshSDFWitness b, float clusterSize2) {
    const float3 delta = a.midpoint - b.midpoint;
    return dot(a.normal, b.normal) > 0.975f && dot(delta, delta) <= clusterSize2;
}

// Keep a bounded set of spatial and normal clusters per lane. Dense patches
// therefore cost the same number of SIMD reductions as sparse ones.
constant uint meshLaneWitnesses = 4u;
constant uint meshNormalDirections = 8u;

inline void keepMeshWitness(thread MeshSDFWitness* witnesses, MeshSDFWitness witness, float clusterSize2) {
    uint slot = 0u;
    for (uint k = 0; k < meshLaneWitnesses; ++k) {
        if (witnesses[k].gap == FLT_MAX || sameMeshContact(witnesses[k], witness, clusterSize2)) {
            slot = k;
            break;
        }
        if (witnesses[k].gap > witnesses[slot].gap) slot = k;
    }
    if (witness.gap < witnesses[slot].gap) witnesses[slot] = witness;
}

template <int N> inline void emitMeshWitness(MeshSDFWitness witness, NPCShape reference,
                            thread NPContactPatch<N>& out, thread float3* normals) {
    const float3 point = reference.center + q_rotate(reference.rotation, witness.midpoint);
    const float3 normal = q_rotate(reference.rotation, witness.normal);
    const float3 halfDelta = 0.5f * witness.gap * normal;
    normals[out.count] = normal;
    out.contacts[out.count++] = NPContact{point - halfDelta, point + halfDelta, witness.feature};
}

// Reduce across lanes in the same order for equal scores, including when a mesh
// has duplicated vertices. Only lane zero owns the output buffer.
inline MeshSDFWitness selectMeshWitness(MeshSDFWitness best, float score, float winningScore,
                                        uint lane, uint width) {
    const uint feature = simd_min(score == winningScore ? best.feature : UINT_MAX);
    const ushort winner = ushort(simd_min(score == winningScore && best.feature == feature ? lane : width));
    return {simd_shuffle(best.midpoint, winner), simd_shuffle(best.normal, winner),
            simd_shuffle(best.gap, winner), feature};
}

inline void mergeMeshWitnesses(thread MeshSDFWitness* witnesses, float clusterSize2, NPCShape reference,
                               uint lane, uint width, thread MeshSurfacePatch& out, thread float3* normals, uint first = 0u) {
    for (uint i = first; i < MAX_CONTACTS; ++i) {
        MeshSDFWitness best = witnesses[0];
        for (uint k = 1; k < meshLaneWitnesses; ++k) {
            const MeshSDFWitness candidate = witnesses[k];
            if (candidate.gap < best.gap || (candidate.gap == best.gap && candidate.feature < best.feature))
                best = candidate;
        }
        const float gap = simd_min(best.gap);
        if (gap == FLT_MAX) break;
        const MeshSDFWitness chosen = selectMeshWitness(best, best.gap, gap, lane, width);
        if (lane == 0) emitMeshWitness(chosen, reference, out, normals);
        for (uint k = 0; k < meshLaneWitnesses; ++k) {
            if (sameMeshContact(witnesses[k], chosen, clusterSize2)) witnesses[k].gap = FLT_MAX;
        }
    }
}

// The octants are rotated by 60 degrees about (1,1,1). A hard face parallel
// to a mesh axis consequently stays in one bin under pose roundoff.
inline uint meshNormalBin(float3 n) {
    const float3 rotated = float3(dot(n, float3(2,-1,2)), dot(n, float3(2,2,-1)), dot(n, float3(-1,2,2)));
    return uint(rotated.x < 0) | (uint(rotated.y < 0) << 1) | (uint(rotated.z < 0) << 2);
}

// Keep additional lane-local alternatives to the seven cooperative
// direction winners. The final reduction needs a range of wrench supports.
inline void keepMeshDirection(thread MeshSDFWitness& old, MeshSDFWitness candidate, float3 origin,
                              float radius, float band, uint lane) {
    const uint direction = lane % 7u;
    float allowance = 0;
    if (direction != 0u && old.gap != FLT_MAX) {
        const uint axis = (direction - 1u) / 2u;
        const float3 moment = cross(candidate.midpoint - origin, candidate.normal)
                            - cross(old.midpoint - origin, old.normal);
        allowance = (direction & 1u ? band : -band) * moment[axis] / radius;
    }
    if (old.gap == FLT_MAX || candidate.gap - old.gap < allowance) old = candidate;
}

// Opposite face normals cancel in a mean. The principal direction of the
// second moment identifies their common axis while leaving each emitted SDF
// normal unchanged. The symmetric matrix uses six scalars per SIMD lane.
inline float3 meshPatchAxis(float3 diagonal, float3 offDiagonal) {
    diagonal = simd_sum(diagonal);
    offDiagonal = simd_sum(offDiagonal);
    float3 axis = float3(0);
    axis[diagonal.x > diagonal.y && diagonal.x > diagonal.z ? 0 : diagonal.y > diagonal.z ? 1 : 2] = 1;
    for (uint i = 0; i < 4; ++i) {
        const float3 product = diagonal * axis + offDiagonal * axis.yzx + offDiagonal.zxy * axis.zxy;
        const float magnitude = length(product);
        if (magnitude < 1e-6f) break;
        axis = product / magnitude;
    }
    return axis;
}

// Coordinates in a six-dimensional contact-wrench simplex. The seventh
// barycentric component enforces unit total normal load.
struct MeshBarycentric {
    float4 low;
    float3 high;
    float get(uint i) const thread { return i < 4 ? low[i] : high[i - 4]; }
    void set(uint i, float x) thread {
        if (i < 4) low[i] = x;
        else high[i - 4] = x;
    }
};

inline MeshBarycentric meshCoordinates(float3 force, float3 moment, float weight) {
    const float shift = (2.0f * weight - dot(force + moment, float3(1))) / 7.0f;
    return {0.5f * (float4(force, moment.x) + shift), 0.5f * (float3(moment.yz, 0) + shift)};
}

// Replace basis column j by a witness whose current coordinates are u.
inline MeshBarycentric meshPivot(MeshBarycentric x, MeshBarycentric u, uint j) {
    const float t = x.get(j) / u.get(j);
    MeshBarycentric y = {x.low - t * u.low, x.high - t * u.high};
    y.set(j, t);
    return y;
}

inline float meshCapacity(MeshBarycentric weights, MeshBarycentric load) {
    // Keep interior weight on rows orthogonal to the test load as well.
    const float4 a = weights.low / (abs(load.low) + 0.07f);
    const float3 b = weights.high / (abs(load.high) + 0.07f);
    return min(min(min(a.x, a.y), min(a.z, a.w)), min(b.x, min(b.y, b.z)));
}

// Fit the least constrained relative twist to the measured contact normals.
// Eliminating translation leaves a symmetric 3x3 angular system. Reweight
// high-residual rows so a small ridge patch does not set the fit axis.
inline bool meshFitLoad(thread const MeshSDFWitness* candidates, float gapLimit, float3 center,
                        float radius, thread float3& axis, thread float3& torque) {
    float3 velocity = float3(0);
    for (uint pass = 0; pass < 3; ++pass) {
        float3x3 nn = float3x3(0), nm = float3x3(0), mm = float3x3(0);
        for (uint k = 0; k < meshNormalDirections; ++k) {
            const MeshSDFWitness c = candidates[k];
            if (c.gap > gapLimit) continue;
            const float3 n = c.normal, m = cross(c.midpoint - center, n) / radius;
            const float residual = max(0.007f, abs(dot(n, velocity) + dot(m, axis)));
            const float weight = pass == 0 ? 1.0f : 0.007f / residual * rsqrt(residual);
            for (uint i = 0; i < 3; ++i) {
                nn[i] += (weight * n[i]) * n;
                nm[i] += (weight * m[i]) * n;
                mm[i] += (weight * m[i]) * m;
            }
        }
        for (uint i = 0; i < 3; ++i) {
            nn[i] = simd_sum(nn[i]); nm[i] = simd_sum(nm[i]); mm[i] = simd_sum(mm[i]);
        }
        const float3x3 cof = float3x3(cross(nn[1], nn[2]), cross(nn[2], nn[0]), cross(nn[0], nn[1]));
        const float det = dot(cof[0], nn[0]);
        const float scale = nn[0].x + nn[1].y + nn[2].z;
        if (det <= 1e-6f * scale * scale * scale) return false;
        const float3x3 translation = (cof * (1.0f / det)) * nm;
        const float3x3 s = mm - transpose(nm) * translation;
        // The adjugate has the same eigenvectors in inverse eigenvalue order.
        const float3x3 adj = float3x3(cross(s[1], s[2]), cross(s[2], s[0]), cross(s[0], s[1]));
        uint column = adj[0].x > adj[1].y ? 0u : 1u;
        if (adj[2].z > adj[column][column]) column = 2;
        float3 dir = adj[column];
        if (!(length_squared(dir) > 1e-14f)) return false;
        dir = normalize(dir);
        for (uint i = 0; i < 2; ++i) {
            const float3 next = adj * dir;
            const float magnitude2 = length_squared(next);
            if (!(magnitude2 > 1e-14f)) return false;
            dir = next * rsqrt(magnitude2);
        }
        if (pass == 2u) {
            // Both other rotation directions must have appreciable resistance.
            // A plane, sphere or irregular intersection need not have a unique
            // least-constrained axis and can use the normal patch reduction.
            const float3 t = normalize(cross(dir, abs(dir.x) > 0.8f ? float3(0, 1, 0) : float3(1, 0, 0)));
            const float3 v = cross(dir, t);
            const float tt = dot(t, s * t), tv = dot(t, s * v), vv = dot(v, s * v);
            const float transverse = 0.5f * (tt + vv - length(float2(tt - vv, 2.0f * tv)));
            if (!(transverse > 1e-5f * scale && dot(dir, s * dir) < 0.045f * transverse)) return false;
        }
        axis = dir;
        velocity = -(translation * axis);
    }
    torque = velocity - 2.0f * dot(velocity, axis) * axis;
    return true;
}

// Select a simplex of real unilateral contact wrenches enclosing zero. It
// can carry load in either direction with nonnegative normal impulses. An
// artificial initial simplex makes failure explicit on one-sided or
// rank-deficient patches, which use the ordinary patch manifold.
inline bool meshBalancedContacts(thread const MeshSDFWitness* candidates, float band, float3 axis,
                                 NPCShape reference, uint lane, uint width,
                                 thread MeshSurfacePatch& out, thread float3* normals) {
    const float gapLimit = min(0.0001f, 0.5f * band);
    float3 sum = float3(0), lo = float3(FLT_MAX), hi = float3(-FLT_MAX);
    float2 poles = float2(-1);
    uint count = 0;
    for (uint k = 0; k < meshNormalDirections; ++k) {
        const MeshSDFWitness c = candidates[k];
        if (c.gap > gapLimit) continue;
        sum += c.midpoint;
        lo = min(lo, c.midpoint);
        hi = max(hi, c.midpoint);
        float z = dot(c.normal, axis);
        poles = max(poles, float2(z, -z));
        ++count;
    }
    count = simd_sum(count);
    poles = simd_max(poles);
    if (count < 7 || min(poles.x, poles.y) < 0.5f) return false;
    const float3 center = simd_sum(sum) / float(count);
    const float3 extent = simd_max(hi) - simd_min(lo);
    const float radius = max(max(extent.x, extent.y), extent.z) * 0.5f;
    if (radius < 1e-7f) return false;

    MeshBarycentric coordinates[meshNormalDirections];
    for (uint k = 0; k < meshNormalDirections; ++k) {
        const MeshSDFWitness c = candidates[k];
        const float3 m = cross(c.midpoint - center, c.normal) / radius;
        coordinates[k] = meshCoordinates(c.normal, m, 1);
    }
    float3 torque;
    if (!meshFitLoad(candidates, gapLimit, center, radius, axis, torque)) return false;
    MeshBarycentric load = meshCoordinates(axis, torque, 0);
    MeshBarycentric weights = {float4(1.0f / 7.0f), float3(1.0f / 7.0f)};
    MeshBarycentric artificial = {float4(1), float3(1)};
    uint basis[7] = {UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX};
    // Phase one replaces the artificial columns while keeping the origin
    // feasible. Subsequent exchanges increase the load interval about zero.
    uint artificialCount = 7, occupied = 0;
    #pragma clang loop unroll(disable)
    for (uint iter = 0; iter < 24; ++iter) {
        float best = -FLT_MAX;
        uint bestK = 0, bestJ = 0;
        for (uint k = 0; k < meshNormalDirections; ++k) {
            if (candidates[k].gap > gapLimit || (occupied & (1u << k))) continue;
            const MeshBarycentric u = coordinates[k];
            uint j = 0;
            float ratio = -FLT_MAX;
            // The ratio test keeps all seven contact weights nonnegative.
            for (uint b = 0; b < 7; ++b) {
                const float r = u.get(b) / max(weights.get(b), 1e-8f);
                if (r > ratio) { ratio = r; j = b; }
            }
            if (u.get(j) < 1e-5f) continue;
            const float removed = dot(u.low, artificial.low) + dot(u.high, artificial.high);
            const float score = artificialCount ? removed * weights.get(j) / u.get(j)
                : meshCapacity(meshPivot(weights, u, j), meshPivot(load, u, j));
            if (score > best) { best = score; bestK = k; bestJ = j; }
        }
        const float score = simd_max(best);
        if (artificialCount ? score < 1e-7f : score <= meshCapacity(weights, load) + 1e-5f) break;
        const ushort winner = ushort(simd_min(best == score ? lane : width));
        const uint entering = simd_shuffle(bestK, winner) * width + winner;
        const uint j = simd_shuffle(bestJ, winner);
        const MeshBarycentric local = coordinates[bestK];
        const MeshBarycentric pivot = {simd_shuffle(local.low, winner), simd_shuffle(local.high, winner)};
        weights = meshPivot(weights, pivot, j);
        load = meshPivot(load, pivot, j);
        if (basis[j] == UINT_MAX) {
            --artificialCount;
            artificial.set(j, 0);
        } else if (basis[j] % width == lane) occupied &= ~(1u << (basis[j] / width));
        basis[j] = entering;
        if (winner == lane) occupied |= 1u << bestK;
        for (uint k = 0; k < meshNormalDirections; ++k)
            coordinates[k] = meshPivot(coordinates[k], pivot, j);
    }
    const float totalWeight = dot(weights.low, float4(1)) + dot(weights.high, float3(1));
    if (artificialCount || abs(totalWeight - 1.0f) > 1e-3f || meshCapacity(weights, load) < 1e-3f) return false;
    MeshSDFWitness selected[7];
    float3 netForce = float3(0), netMoment = float3(0);
    for (uint j = 0; j < 7; ++j) {
        const MeshSDFWitness c = candidates[basis[j] / width];
        const ushort owner = ushort(basis[j] % width);
        selected[j] = {simd_shuffle(c.midpoint, owner), simd_shuffle(c.normal, owner),
                       simd_shuffle(c.gap, owner), simd_shuffle(c.feature, owner)};
        netForce += weights.get(j) * selected[j].normal;
        netMoment += weights.get(j) * cross(selected[j].midpoint - center, selected[j].normal) / radius;
    }
    if (!(max(length_squared(netForce), length_squared(netMoment)) <= 1e-6f)) return false;
    MeshSDFWitness extra = {float3(0), float3(0), FLT_MAX, UINT_MAX};
    for (uint k = 0; k < meshNormalDirections; ++k) {
        if (!(occupied & (1u << k)) && candidates[k].gap < extra.gap) extra = candidates[k];
    }
    const float gap = simd_min(extra.gap);
    if (gap != FLT_MAX) extra = selectMeshWitness(extra, extra.gap, gap, lane, width);
    if (lane == 0) {
        for (uint j = 0; j < 7; ++j) emitMeshWitness(selected[j], reference, out, normals);
        if (gap != FLT_MAX && out.count < MAX_CONTACTS) emitMeshWitness(extra, reference, out, normals);
    }
    return true;
}

inline void reduceFittedMeshContacts(thread MeshSDFWitness* candidates, float3 origin, float radius,
                                     float band, float3 axis, NPCShape reference, uint lane, uint width,
                                     thread MeshSurfacePatch& out, thread float3* normals) {
    if (MAX_CONTACTS >= 7 && meshBalancedContacts(candidates, band, axis, reference, lane, width, out, normals)) return;
    float separation[meshNormalDirections];
    float2 alignment = float2(-1);
    const float nearGap = 1.5f * band;
    for (uint k = 0; k < meshNormalDirections; ++k) {
        separation[k] = FLT_MAX;
        if (candidates[k].gap < nearGap) {
            const float z = dot(candidates[k].normal, axis);
            alignment = max(alignment, float2(z, -z));
        }
    }
    alignment = simd_max(alignment);
    const bool opposing = min(alignment.x, alignment.y) > 0.75f;
    const float3 u = normalize(cross(axis, abs(axis.x) > 0.8f ? float3(0,1,0) : float3(1,0,0)));
    const float3 v = cross(axis, u);
    const float3 tangents[3] = {u, -0.5f * u + 0.8660254f * v, -0.5f * u - 0.8660254f * v};
    float deepestGap = 0;

    // Start with the deepest point. For opposing patches, cover the boundary
    // of each support polygon in three tangent directions. Remaining rows
    // maximize distance in normal and moment space, weighted by depth.
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < MAX_CONTACTS; ++i) {
        const bool coverPatch = opposing && i >= 1u && i <= 6u;
        const bool positive = i < 4u;
        const float3 pole = positive ? axis : -axis;
        const float minAlignment = 0.95f * (positive ? alignment.x : alignment.y);
        const float3 tangent = tangents[(i + 2u) % 3u];
        float bestScore = -FLT_MAX;
        bool bestOnPatch = false;
        uint index = 0;
        #pragma clang loop unroll(disable)
        for (uint k = 0; k < meshNormalDirections; ++k) {
            const MeshSDFWitness candidate = candidates[k];
            if (candidate.gap == FLT_MAX || separation[k] <= 1e-8f) continue;
            const bool onPatch = coverPatch && candidate.gap < nearGap && dot(candidate.normal, pole) >= minAlignment;
            const float relativeDepth = max(0.0f, candidate.gap - deepestGap) / band;
            const float score = onPatch ? dot(candidate.midpoint - origin, tangent) / radius - 0.15f * relativeDepth
                : i == 0 ? -candidate.gap : separation[k] / (1.0f + relativeDepth);
            if ((onPatch && !bestOnPatch) || (onPatch == bestOnPatch &&
                (score > bestScore || (score == bestScore && candidate.feature < candidates[index].feature)))) {
                bestScore = score;
                bestOnPatch = onPatch;
                index = k;
            }
        }
        const bool hasPatch = simd_any(bestOnPatch);
        if (hasPatch && !bestOnPatch) bestScore = -FLT_MAX;
        const float score = simd_max(bestScore);
        if (score == -FLT_MAX || (!hasPatch && i > 0 && score < 1e-3f)) break;
        const MeshSDFWitness chosen = selectMeshWitness(candidates[index], bestScore, score, lane, width);
        if (i == 0) deepestGap = chosen.gap;
        if (lane == 0) emitMeshWitness(chosen, reference, out, normals);
        const float3 moment = cross(chosen.midpoint - origin, chosen.normal) / radius;
        #pragma clang loop unroll(disable)
        for (uint k = 0; k < meshNormalDirections; ++k) {
            const MeshSDFWitness candidate = candidates[k];
            if (candidate.gap == FLT_MAX) continue;
            const float3 dn = candidate.normal - chosen.normal;
            const float3 dm = cross(candidate.midpoint - origin, candidate.normal) / radius - moment;
            separation[k] = min(separation[k], dot(dn, dn) + dot(dm, dm));
            if (candidate.feature == chosen.feature) candidates[k].gap = FLT_MAX;
        }
    }
}

constant float3 meshNormalFaces[12] = {
    float3(0.324919690f, 0.939035350f, 0.112426880f),   float3(-0.668740310f, 0.668740300f, 0.324919700f),
    float3(0.112426880f, 0.324919690f, 0.939035350f),   float3(-0.324919700f, 0.668740310f, -0.668740300f),
    float3(0.939035350f, 0.112426880f, 0.324919690f),   float3(0.668740300f, 0.324919700f, -0.668740310f),
    float3(-0.668740300f, -0.324919700f, 0.668740310f), float3(-0.939035350f, -0.112426880f, -0.324919690f),
    float3(0.324919700f, -0.668740310f, 0.668740300f),  float3(-0.112426880f, -0.324919690f, -0.939035350f),
    float3(0.668740310f, -0.668740300f, -0.324919700f), float3(-0.324919690f, -0.939035350f, -0.112426880f)};
// Detect an elongated solid entering a through-hole in a second field.
// Evaluate the void, the core and the enclosing walls in their own local
// coordinates so this classification follows either ordering of the colliders.
inline bool meshEnclosesShaft(
    thread const MeshSDFPair& p, MeshSDFCollider a, MeshSDFCollider b, device const float* distances,
    float voxel, thread uint& spanningSide) {
    float3 halfA = .5f * p.a.dimensions.xyz, halfB = .5f * p.b.dimensions.xyz;
    uint longAxisA = halfA.x > max(halfA.y, halfA.z) ? 0u : halfA.y > halfA.z ? 1u : 2u;
    uint longAxisB = halfB.x > max(halfB.y, halfB.z) ? 0u : halfB.y > halfB.z ? 1u : 2u;
    float elongationA = halfA[longAxisA] / max(halfA[(longAxisA + 1u) % 3u], halfA[(longAxisA + 2u) % 3u]);
    float elongationB = halfB[longAxisB] / max(halfB[(longAxisB + 1u) % 3u], halfB[(longAxisB + 2u) % 3u]);
    bool shaftA = elongationA > elongationB;
    NPCShape socket = shaftA ? p.b : p.a, pin = shaftA ? p.a : p.b;
    MeshSDFCollider socketField = shaftA ? b : a, pinField = shaftA ? a : b;
    float3 halfSocket = .5f * socket.dimensions.xyz;
    uint shortAxis = halfSocket.x < min(halfSocket.y, halfSocket.z) ? 0u : halfSocket.y < halfSocket.z ? 1u : 2u;
    float3 shaftAxis = 0;
    shaftAxis[shaftA ? longAxisA : longAxisB] = 1.f;
    float3 pinAxisInSocket = q_rotate(q_mul(q_conj(socket.rotation), pin.rotation), shaftAxis);
    float3 offsetInPin = q_rotate(q_conj(pin.rotation), socket.center - pin.center);
    float3 radialOffset = offsetInPin - dot(offsetInPin, shaftAxis) * shaftAxis;
    uint u = (shortAxis + 1u) % 3u, v = (shortAxis + 2u) % 3u;
    if (max(elongationA, elongationB) > 1.25f && abs(pinAxisInSocket[shortAxis]) > .80f
        && length(radialOffset) < .45f * min(halfSocket[u], halfSocket[v])) {
        float voidDistance, solidDistance;
        float3 gradient;
        bool sampled = sampleMeshSDF(float3(0), socketField, distances, voidDistance, gradient)
                       && sampleMeshSDF(float3(0), pinField, distances, solidDistance, gradient);
        if (sampled && voidDistance > 2.f * voxel && solidDistance < -voxel) {
            uint wallHits = 0;
            float3 test = 0;
            test[u] = .8f * halfSocket[u];
            if (sampleMeshSDF(test, socketField, distances, solidDistance, gradient) && solidDistance < 0)
                ++wallHits;
            test[u] *= -1;
            if (sampleMeshSDF(test, socketField, distances, solidDistance, gradient) && solidDistance < 0)
                ++wallHits;
            test = 0;
            test[v] = .8f * halfSocket[v];
            if (sampleMeshSDF(test, socketField, distances, solidDistance, gradient) && solidDistance < 0)
                ++wallHits;
            test[v] *= -1;
            if (sampleMeshSDF(test, socketField, distances, solidDistance, gradient) && solidDistance < 0)
                ++wallHits;
            if (wallHits != 4) return false;
            // If neither cap of a constant-section extrusion can meet the
            // socket, its free axial translation cannot generate a normal
            // force. Evaluate the socket witnesses against the shaft SDF:
            // sampling the socket lip in reverse introduces axial grid gradients.
            uint axis = shaftA ? longAxisA : longAxisB;
            if (pinField.sampleBlocks.w == axis + 1u &&
                abs(offsetInPin[axis]) + dot(abs(pinAxisInSocket), halfSocket) + 2.f * pinField.originVoxel.w
                    < .5f * pin.dimensions[axis])
                spanningSide = shaftA ? 0u : 1u;
            return true;
        }
    }
    return false;
}

struct MeshPatchBin {
    float score;
    uint sample;
    void offer(float value, uint id) {
        if (value > score || (value == score && id < sample)) {
            score = value;
            sample = id;
        }
    }
};

inline uint3 meshSpatialGrid(float3 size) {
    const float cell = pow(size.x * size.y * size.z / float(meshSpatialSlots), 1.f / 3.f);
    uint3 grid = uint3(clamp(rint(size / cell), 1.f, float(meshSpatialSlots)));
    while (grid.x * grid.y * grid.z > meshSpatialSlots) {
        const uint longest = grid.x >= max(grid.y, grid.z) ? 0u : grid.y >= grid.z ? 1u : 2u;
        --grid[longest];
    }
    return grid;
}

// Keep the deepest witness in each spatial cell and normal bin. In each
// normal bin also keep the six extremes of the near-contact tangent footprint.
// Lever arms on opposite sides of a bore can carry different moments even
// when the normals lie on the same flank.
inline void
binMeshPatch(thread MeshPatchBin* bins, MeshSDFWitness witness, uint id, float3 size, uint3 grid, thread uint& nearFaces) {
    // Normals, positions and moment arms share the first collider's frame.
    const float3 normal = witness.normal;
    uint face = 0;
    float nearest = -FLT_MAX;
    for (uint j = 0; j < meshNormalBinCount; ++j) {
        const float cosine = dot(normal, meshNormalFaces[j]);
        if (cosine > nearest) {
            nearest = cosine;
            face = j;
        }
    }
    const uint3 cell = uint3(clamp((witness.midpoint / size + .5f) * float3(grid), float3(0), float3(grid - 1u)));
    bins[meshNormalBinCount * meshDirectionSlots + cell.x + grid.x * (cell.y + grid.y * cell.z)].offer(-witness.gap,
                                                                                                       id);
    const uint base = face * meshDirectionSlots;
    bins[base + 6u].offer(-witness.gap, id);
    if (witness.gap >= .0001f)
        return;
    nearFaces |= 1u << face;
    const float3 pole = meshNormalFaces[face], ref = abs(pole.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 u = normalize(ref - pole * dot(ref, pole)), v = cross(pole, u);
    const float3 position = witness.midpoint;
    const float2 coordinate = float2(dot(u, position), dot(v, position));
    for (uint j = 0; j < 6; ++j) {
        const float angle = float(j) * 1.0471975512f;
        bins[base + j].offer(dot(coordinate, float2(cos(angle), sin(angle))), id);
    }
}

// The nearest face of a thin target can switch sides after a sample crosses
// its medial surface. Its projected normal can then point into the source.
// Compare both directions in the source field to identify the exposed side.
// The symmetric test includes
// grazing contacts at edges where either one-sided sample can lie outside.
inline bool meshMaterialFacesContact(NPCShape source, MeshSDFCollider field, float3 point,
                                     float3 toward, device const float* distances) {
    if (source.kind != SHAPE_MESH_SDF) return true;
    const float3 step = field.originVoxel.w * toward;
    float front, back;
    float3 gradient;
    if (!sampleMeshSDF(point + step, field, distances, front, gradient)
        || !sampleMeshSDF(point - step, field, distances, back, gradient)) return true;
    return front - back >= -8.f * FLT_EPSILON * field.originVoxel.w;
}

// A SIMD group cooperates on one pair. Only lane zero owns the output.
// Enumerate pairs of surface samples and distance queries in the same feature order
// in both manifold passes. Block traversal is uniform across the SIMD group. A
// lane may reject its own sample without changing the next block visited by its peers.
struct MeshPairSampleQuery {
    NPCShape source, target;
    MeshSDFCollider sourceField, targetField;
    uint2 range;
    device const float4* points;
    device const MeshSDFCachedWitness* cache;
    float3 offset, targetHalf, axisX, axisY, axisZ;
    float4 rotation;
    float swept, reach;
    uint side, liveBlocks = 0u, page = 0u, nextPage = 0u, first = 0u;
    bool sourceA;

    MeshPairSampleQuery(thread const MeshSDFPair& pair, MeshSDFCollider a, MeshSDFCollider b, uint which, float margin,
                        device const float4* samples, device const float4* hullVertices) {
        side = which;
        reach = margin;
        sourceA = side == 0u;
        cache = pair.surface[side];
        source = sourceA ? pair.a : pair.b;
        target = sourceA ? pair.b : pair.a;
        sourceField = sourceA ? a : b;
        targetField = sourceA ? b : a;
        range = source.kind == SHAPE_HULL ? (sourceA ? pair.hullA : pair.hullB) : sourceField.sampleRange.xy;
        points = source.kind == SHAPE_HULL ? hullVertices : samples;
        if (target.kind == SHAPE_HULL || target.kind == SHAPE_CYLINDER ||
            target.kind == SHAPE_CONE || target.kind == SHAPE_ELLIPSOID) range.y = 0u;
        const float4 invTarget = q_conj(target.rotation);
        offset = q_rotate(invTarget, source.center - target.center);
        rotation = q_mul(invTarget, source.rotation);
        swept = source.kind == SHAPE_SPHERE ? 0.5f * source.dimensions.x
            : source.kind == SHAPE_CAPSULE ? source.dimensions.y : 0.0f;
        targetHalf = target.kind == SHAPE_MESH_SDF ? -targetField.originVoxel.xyz
            : meshPairHalfExtent(target.kind, target.dimensions) + max(0.0f, reach + swept);
        axisX = abs(q_rotate(rotation, float3(1, 0, 0)));
        axisY = abs(q_rotate(rotation, float3(0, 1, 0)));
        axisZ = abs(q_rotate(rotation, float3(0, 0, 1)));
    }

    void restrictToTile(uint tile, uint tiles) {
        const uint count = sourceField.sampleBlocks.y;
        const uint size = sourceField.sampleBlocks.z;
        const uint begin = count * tile / tiles;
        const uint end = count * (tile + 1u) / tiles;
        nextPage = begin;
        first = size * begin;
        range.y = min(range.y, size * end);
        sourceField.sampleBlocks.y = end;
    }

    bool next(uint lane, uint width, device const float4* samples, thread uint& index) {
        if (first >= range.y) return false;
        const uint pageWidth = min(width, 32u);
        if (source.kind == SHAPE_MESH_SDF && first % sourceField.sampleBlocks.z == 0) {
            while (!liveBlocks && nextPage < sourceField.sampleBlocks.y) {
                page = nextPage;
                nextPage += pageWidth;
                const uint blockID = page + lane;
                bool overlap = false;
                if (lane < pageWidth && blockID < sourceField.sampleBlocks.y) {
                    const uint block = sourceField.sampleBlocks.x + 2u * blockID;
                    const float3 lo = samples[block].xyz, hi = samples[block + 1u].xyz;
                    const float3 center = offset + q_rotate(rotation, 0.5f * (lo + hi));
                    const float3 halfSize = 0.5f * (hi - lo);
                    const float3 extent = halfSize.x * axisX + halfSize.y * axisY + halfSize.z * axisZ;
                    overlap = all(abs(center) <= targetHalf + extent + 2e-6f);
                }
                liveBlocks = simd_sum(overlap ? (1u << (lane & 31u)) : 0u);
            }
            if (!liveBlocks) return false;
            first = (page + ctz(liveBlocks)) * sourceField.sampleBlocks.z;
            liveBlocks &= liveBlocks - 1u;
        }
        index = first + lane;
        first += width;
        return true;
    }

    bool sample(uint feature, device const float* distances, thread MeshSDFWitness& witness) const {
        if (feature >= range.y) return false;
        if (cache) {
            const auto record = cache[feature];
            if (record.feature == UINT_MAX || record.gap > reach) return false;
            witness = {float3(record.midpoint), float3(record.normal), record.gap, record.feature};
            return true;
        }
        const float4 sampleData = points[range.x + feature];
        const float3 sample = sampleData.xyz;
        const uint sourceFeature = source.kind == SHAPE_MESH_SDF ? as_type<uint>(sampleData.w) : feature;
        const float3 local = offset + q_rotate(rotation, sample);
        float distance;
        float3 gradient;
        const bool hit = target.kind == SHAPE_MESH_SDF
            ? sampleMeshSDF(local, targetField, distances, distance, gradient)
            : sampleSDFPrimitive(local, target.kind, target.dimensions.xyz, distance, gradient);
        if (!hit || distance - swept > reach || dot(gradient, gradient) <= 1.0e-8f) return false;

        // Both directions accumulate in A's frame. Only selected witnesses
        // are transformed to world space.
        const float3 unitGradient = normalize(gradient);
        if (distance < 0.f && !meshMaterialFacesContact(source, sourceField, sample,
                                                        -q_rotate(q_conj(rotation), unitGradient), distances))
            return false;
        const float3 outward = sourceA ? q_rotate(q_conj(rotation), unitGradient) : unitGradient;
        const float3 center = sourceA ? sample : local;
        const float3 midpoint = center - (0.5f * (swept + distance)) * outward;
        witness = MeshSDFWitness{midpoint, sourceA ? -outward : outward, distance - swept,
                                     sourceFeature | (side << 29)};
        return true;
    }
};

inline void emitMeshWrenchHull(thread MeshSDFWitness* candidates,
                               thread const MeshSDFPair& pair,
                               MeshSDFCollider a,
                               MeshSDFCollider b,
                               device const float4* samples,
                               device const float* distances,
                               float voxel,
                               float cellBand,
                               uint lane,
                               uint width,
                               thread MeshSurfacePatch& out,
                               thread float3* normals) {
    constexpr uint capacity = (meshPatchSlots + 31u) / 32u;
    // Translate the moment origin to the nearby contact footprint. Scale
    // forces and moments to comparable units before reducing their hull.
    float minimum = FLT_MAX;
    for (uint k = 0; k < capacity; ++k)
        minimum = min(minimum, candidates[k].gap);
    minimum = simd_min(minimum);
    if (minimum == FLT_MAX)
        return;
    float3 center = 0;
    uint near = 0;
    for (uint k = 0; k < capacity; ++k)
        if (candidates[k].gap < minimum + 2.f * voxel) {
            center += candidates[k].midpoint;
            ++near;
        }
    center = simd_sum(center) / float(max(1u, simd_sum(near)));
    float radius = 0;
    for (uint k = 0; k < capacity; ++k)
        if (candidates[k].gap < minimum + 2.f * voxel)
            radius = max(radius, length(candidates[k].midpoint - center));
    radius = max(voxel, simd_max(radius));
    // The signed distance at a point in a trilinear cell is uncertain by
    // at most half its diagonal for a 1-Lipschitz field. At a one-sided
    // contact, weighting sub-cell depth differences can discard the only
    // constraint that can support a load in that direction.
    float3 patchNormal = 0.f, patchPoint = 0.f;
    float patchGap = 0.f, patchArea = 0.f;
    const float band = cellBand > 0.f ? cellBand : .8660254f * voxel;
    // A normal bin can contain a sharp corner and a plane. Its deepest
    // sample need not represent the plane, so assess each candidate normal.
    for (uint slot = 0; cellBand > 0.f && slot < meshPatchSlots; ++slot) {
        const ushort owner = ushort(slot % width);
        const MeshSDFWitness representative = candidates[slot / width];
        if (simd_shuffle(representative.gap, owner) > band)
            continue;
        const float3 n = simd_shuffle(representative.normal, owner);
        const float3 p = simd_shuffle(representative.midpoint, owner);
        float opposition = 1.f;
        const float3 u = normalize(cross(n, abs(n.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0)));
        const float3 v = cross(n, u);
        float2 lo(FLT_MAX), hi(-FLT_MAX);
        for (uint k = 0; k < capacity; ++k) {
            const MeshSDFWitness w = candidates[k];
            if (w.gap > band)
                continue;
            const float alignment = dot(n, w.normal);
            opposition = min(opposition, alignment);
            const float3 x = w.midpoint - p;
            if (alignment < .975f || abs(dot(x, n)) > band)
                continue;
            const float2 uv(dot(x, u), dot(x, v));
            lo = min(lo, uv);
            hi = max(hi, uv);
        }
        if (simd_min(opposition) < -.68f)
            continue;
        const float2 extent = max(float2(0), simd_max(hi) - simd_min(lo));
        const float area = extent.x * extent.y;
        if (area > patchArea && min(extent.x, extent.y) > voxel) {
            patchArea = area;
            patchPoint = p;
            patchNormal = n;
            patchGap = band;
        }
    }
    const bool oneSided = patchArea > 0.f;
    // A one-sided plane carries a force over its support polygon. Its moment
    // arms must survive even if opposed side-wall impulses could imitate the
    // same moment with arbitrarily large preload.
    MeshSDFWitness reserved[4];
    uint reservedCount = 0u;
    if (oneSided) {
        const float3 u = normalize(cross(patchNormal, abs(patchNormal.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0)));
        const float3 v = cross(patchNormal, u);
        // Requery the original surface. Side-wall corners can win the coarse
        // normal bins and hide several corners of a genuine end face.
        float scores[8];
        MeshSDFWitness hull[8];
        for (uint j = 0; j < 8; ++j) {
            scores[j] = -FLT_MAX;
            hull[j] = {float3(0), float3(0), FLT_MAX, UINT_MAX};
        }
        for (uint side = 0; side < 2; ++side) {
            MeshPairSampleQuery query(pair, a, b, side, patchGap, samples, samples);
            uint index;
            while (query.next(lane, width, samples, index)) {
                MeshSDFWitness w;
                if (!query.sample(index, distances, w) || dot(patchNormal, w.normal) < .975f)
                    continue;
                const float3 x = w.midpoint - patchPoint;
                if (abs(dot(x, patchNormal)) > patchGap)
                    continue;
                const float2 uv(dot(x, u), dot(x, v));
                for (uint j = 0; j < 8; ++j) {
                    const float angle = float(j) * .7853981634f;
                    const float score = dot(uv, float2(cos(angle), sin(angle)));
                    if (score > scores[j] || (score == scores[j] && w.feature < hull[j].feature)) {
                        scores[j] = score;
                        hull[j] = w;
                    }
                }
            }
        }
        for (uint j = 0; j < 8; ++j) {
            float best = simd_max(scores[j]);
            if (best != -FLT_MAX)
                hull[j] = selectMeshWitness(hull[j], scores[j], best, lane, width);
        }
        // Select a maximum-area quadrangle from the eight cyclic extrema.
        float area = 0.f;
        for (uint i = 0; i < 5; ++i)
            for (uint j = i + 1; j < 6; ++j)
                for (uint k = j + 1; k < 7; ++k)
                    for (uint l = k + 1; l < 8; ++l) {
                        if (hull[i].feature == UINT_MAX || hull[j].feature == UINT_MAX || hull[k].feature == UINT_MAX
                            || hull[l].feature == UINT_MAX)
                            continue;
                        const float twiceArea = abs(dot(patchNormal, cross(hull[k].midpoint - hull[i].midpoint,
                                                                           hull[l].midpoint - hull[j].midpoint)));
                        if (twiceArea <= area)
                            continue;
                        area = twiceArea;
                        reservedCount = 0;
                        uint indices[4] = {i, j, k, l};
                        for (uint h = 0; h < 4; ++h) {
                            bool duplicate = false;
                            for (uint t = 0; t < reservedCount; ++t)
                                duplicate |= reserved[t].feature == hull[indices[h]].feature;
                            if (!duplicate)
                                reserved[reservedCount++] = hull[indices[h]];
                        }
                    }
    }
    // All penetrating edge contacts are active constraints. Depth is used
    // to separate predictive rows after the surface is reached.
    const float depthOrigin = cellBand == 0.f ? max(0.f, minimum) : minimum + (oneSided ? cellBand : 0.f);
    constexpr uint capacityPerPair = MESH_PATCH_CAPACITY;
    const uint limit = cellBand == 0.f ? capacityPerPair : uint(MAX_CONTACTS);
    float3 force[capacity], moment[capacity], closestForce[capacity], closestMoment[capacity], selectedForce[capacityPerPair],
        selectedMoment[capacityPerPair];
    for (uint k = 0; k < capacity; ++k) {
        const auto w = candidates[k];
        float weight = voxel / (voxel + max(w.gap - depthOrigin, 0.f));
        force[k] = weight * w.normal;
        moment[k] = cross(w.midpoint - center, force[k]) / radius;
        closestForce[k] = closestMoment[k] = float3(0);
    }
    float selectedGap[capacityPerPair];
    // A unilateral constraint with gap g gives a polar point proportional
    // to (n, r cross n) scaled by its distance from the near-contact band. For each new slot, pick the
    // point least approximated by the convex hull of the retained rows
    // and zero. Frank-Wolfe steps update the closest hull point. The
    // emitted constraints keep their original surfaces, gaps and normals.
    for (uint i = 0; i < limit; ++i) {
        float priority = -FLT_MAX;
        uint pick = 0;
        for (uint k = 0; k < capacity; ++k) {
            if (candidates[k].gap == FLT_MAX || i < reservedCount)
                continue;
            for (uint it = 0; it < (oneSided ? 32u : 4u) && i > 0u; ++it) {
                float3 df = force[k] - closestForce[k], dm = moment[k] - closestMoment[k], goalF = 0, goalM = 0;
                float best = 0;
                for (uint j = 0; j < i; ++j) {
                    // A support across open clearance cannot replace a loaded
                    // flank. As the surfaces approach, allow only rows that
                    // could carry load by the query's own depth level.
                    const float gap = candidates[k].gap;
                    const float latest = gap <= 0.f ? min(0.f, gap + band) : gap + band;
                    if (cellBand == 0.f && selectedGap[j] > latest) continue;
                    float v = dot(df, selectedForce[j]) + dot(dm, selectedMoment[j]);
                    if (v > best) {
                        best = v;
                        goalF = selectedForce[j];
                        goalM = selectedMoment[j];
                    }
                }
                float3 a = goalF - closestForce[k], b = goalM - closestMoment[k];
                const float improvement = dot(df, a) + dot(dm, b);
                if (oneSided && improvement <= 1.e-5f * (dot(df, df) + dot(dm, dm)))
                    break;
                float alpha = clamp(improvement / max(1.e-14f, dot(a, a) + dot(b, b)), 0.f, 1.f);
                closestForce[k] += alpha * a;
                closestMoment[k] += alpha * b;
            }
            float score = i ? length_squared(force[k] - closestForce[k]) + length_squared(moment[k] - closestMoment[k])
                            : -candidates[k].gap;
            if (score > priority || (score == priority && candidates[k].gap < candidates[pick].gap)) {
                priority = score;
                pick = k;
            }
        }
        const float best = simd_max(priority);
        if (i >= reservedCount && best == -FLT_MAX)
            break;
        MeshSDFWitness chosen;
        if (i < reservedCount)
            chosen = reserved[i];
        else
            chosen = selectMeshWitness(candidates[pick], priority, best, lane, width);
        float weight = voxel / (voxel + max(chosen.gap - depthOrigin, 0.f));
        selectedGap[i] = chosen.gap;
        selectedForce[i] = weight * chosen.normal;
        selectedMoment[i] = cross(chosen.midpoint - center, selectedForce[i]) / radius;
        if (lane == 0)
            emitMeshWitness(chosen, pair.a, out, normals);
        for (uint k = 0; k < capacity; ++k)
            if (candidates[k].feature == chosen.feature)
                candidates[k].gap = FLT_MAX;
    }
}

inline void reduceMeshPatchHull(thread const MeshPatchBin* bins,
                                thread const MeshSDFPair& p,
                                MeshSDFCollider a,
                                MeshSDFCollider b,
                                device const float4* samples,
                                device const float* distances,
                                float voxel,
                                uint lane,
                                uint width,
                                thread MeshSurfacePatch& out,
                                thread float3* normals) {
    constexpr uint capacity = (meshPatchSlots + 31u) / 32u;
    MeshSDFWitness candidates[capacity];
    uint selectedSamples[capacity];
    for (uint k = 0; k < capacity; ++k) {
        candidates[k] = {float3(0), float3(0), FLT_MAX, UINT_MAX};
        selectedSamples[k] = UINT_MAX;
    }
    // First select the same feature for each bin. Then query all lanes'
    // selected features together instead of sampling one lane at a time.
    for (uint j = 0; j < meshPatchSlots; ++j) {
        const float top = simd_max(bins[j].score);
        const uint id = simd_min(bins[j].score == top ? bins[j].sample : UINT_MAX);
        if (j % width == lane && top != -FLT_MAX) selectedSamples[j / width] = id;
    }
    for (uint k = 0; k < capacity; ++k) {
        const uint id = selectedSamples[k];
        if (id == UINT_MAX) continue;
        bool sourceA = (id >> 31) == 0;
        NPCShape from = sourceA ? p.a : p.b, to = sourceA ? p.b : p.a;
        const float4 sample = samples[id & 0x7fffffffu];
        const float3 local = q_rotate(q_mul(q_conj(to.rotation), from.rotation), sample.xyz)
                             + q_rotate(q_conj(to.rotation), from.center - to.center);
        float gap;
        float3 gradient;
        if (!sampleMeshSDF(local, sourceA ? b : a, distances, gap, gradient) || length_squared(gradient) < 1e-8f)
            continue;
        float3 outward =
            sourceA ? q_rotate(q_mul(q_conj(p.a.rotation), p.b.rotation), normalize(gradient)) : normalize(gradient);
        float3 center = sourceA ? sample.xyz : local;
        candidates[k] = {center - .5f * gap * outward, sourceA ? -outward : outward, gap,
                         as_type<uint>(sample.w) | ((id >> 31) << 29)};
    }
    emitMeshWrenchHull(candidates, p, a, b, samples, distances, voxel, 0.8660254f * max(a.originVoxel.w, b.originVoxel.w),
                       lane, width, out, normals);
}

// Intersect a mesh edge with the four lateral planes of a finite box face.
// Endpoint codes identify either an original vertex or a specific clipping plane.
inline bool clipMeshEdgeToBoxFace(float3 start, float3 delta, float3 halfSize, uint u, uint v,
                                  thread float2& interval, thread uint2& endpoint) {
    interval = float2(0, 1);
    endpoint = uint2(0, 1);
    for (uint j = 0; j < 2u; ++j) {
        const uint axis = j == 0u ? u : v;
        if (delta[axis] == 0.f) {
            if (abs(start[axis]) > halfSize[axis]) return false;
            continue;
        }
        const float low = (-halfSize[axis] - start[axis]) / delta[axis];
        const float high = (halfSize[axis] - start[axis]) / delta[axis];
        const uint lowPlane = 2u + 2u * j;
        if (min(low, high) > interval.x) {
            interval.x = min(low, high);
            endpoint.x = lowPlane + uint(high < low);
        }
        if (max(low, high) < interval.y) {
            interval.y = max(low, high);
            endpoint.y = lowPlane + uint(low < high);
        }
    }
    return interval.x <= interval.y;
}

// A finite face can end between two surface samples. Recover the corners of its
// intersection with a planar mesh patch from clipped edges and projected box
// corners. Keep the original witness manifold when the support is nonplanar.
inline bool meshClippedBoxFace(thread const MeshSDFPair& pair, NPCShape box, NPCShape mesh,
                               MeshSDFCollider field, device const float4* samples, device const float* distances,
                               MeshSDFWitness deepest, float3 face, uint axis, float4 intoBox, float3 meshOffset,
                               float4 boxToA, float3 boxOffset, float reach, float voxel, uint lane, uint width,
                               thread MeshSDFWitness* polygon) {
    const bool boxA = pair.a.kind == SHAPE_BOX;
    const float3 halfSize = .5f * box.dimensions.xyz;
    const uint u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
    const float3 normal = q_rotate(boxToA, boxA ? face : -face);
    const float3 outward = -q_rotate(q_conj(intoBox), face);
    const float meshSide = boxA ? .5f : -.5f;
    const uint faceID = 2u * axis + uint(face[axis] > 0);
    // Bits 31 and 30 distinguish clipped edges and projected corners.
    // Bit 29 identifies the source body, as on other mesh contacts.
    if (field.edgeRange.y > (1u << 29) / 48u) return false;
    float scores[4];
    MeshSDFWitness extremes[4];
    for (uint k = 0; k < 4u; ++k) {
        scores[k] = -FLT_MAX;
        extremes[k] = deepest;
    }
    for (uint i = lane; i < field.edgeRange.y + 4u; i += width) {
        float3 point[2];
        uint key[2], count;
        if (i < field.edgeRange.y) {
            const uint address = field.edgeRange.x + 2u * i;
            const float3 start = meshOffset + q_rotate(intoBox, samples[address].xyz);
            const float3 end = meshOffset + q_rotate(intoBox, samples[address + 1u].xyz);
            if (min(dot(face, start), dot(face, end)) > halfSize[axis] + reach) continue;
            float2 interval;
            uint2 endpoint;
            if (!clipMeshEdgeToBoxFace(start, end - start, halfSize, u, v, interval, endpoint)) continue;
            for (uint j = 0; j < 2u; ++j) {
                point[j] = mix(start, end, interval[j]);
                key[j] = (1u << 31) | (uint(boxA) << 29) | (48u * i + 8u * faceID + endpoint[j]);
            }
            count = 2u;
        } else {
            const uint corner = i - field.edgeRange.y;
            float3 x = face * halfSize[axis];
            x[u] = (corner & 1u ? 1.f : -1.f) * halfSize[u];
            x[v] = (corner & 2u ? 1.f : -1.f) * halfSize[v];
            const float3 inMesh = q_rotate(q_conj(intoBox), x - meshOffset);
            float distance;
            float3 gradient;
            if (!sampleMeshSDF(inMesh, field, distances, distance, gradient)) continue;
            const float cosine = dot(gradient, outward);
            if (cosine < .93f) continue;
            point[0] = x + face * (distance / cosine);
            key[0] = (3u << 30) | (uint(!boxA) << 29) | (4u * faceID + corner);
            count = 1u;
        }
        for (uint j = 0; j < count; ++j) {
            const float3 x = point[j];
            const float h = dot(face, x) - halfSize[axis];
            if (h > reach || h < deepest.gap - .5f * voxel) continue;
            const float3 inMesh = q_rotate(q_conj(intoBox), x - meshOffset);
            if (!meshMaterialFacesContact(mesh, field, inMesh, outward, distances)) continue;
            const float3 material = boxOffset + q_rotate(boxToA, x);
            const MeshSDFWitness witness{material - meshSide * h * normal, normal, h, key[j]};
            for (uint k = 0; k < 4u; ++k) {
                const float score = ((k & 1u) ? x[u] : -x[u]) + ((k & 2u) ? x[v] : -x[v]);
                if (score > scores[k] || (score == scores[k] && (h < extremes[k].gap ||
                    (h == extremes[k].gap && key[j] < extremes[k].feature)))) {
                    extremes[k] = witness;
                    scores[k] = score;
                }
            }
        }
    }
    float3 material[4];
    for (uint k = 0; k < 4u; ++k) {
        const float extreme = simd_max(scores[k]);
        if (extreme == -FLT_MAX) return false;
        const float gap = simd_min(scores[k] == extreme ? extremes[k].gap : FLT_MAX);
        const bool wins = scores[k] == extreme && extremes[k].gap == gap;
        polygon[k] = selectMeshWitness(extremes[k], float(wins), 1.f, lane, width);
        material[k] = polygon[k].midpoint + meshSide * polygon[k].gap * normal;
        for (uint j = 0; j < k; ++j)
            if (distance(material[k], material[j]) <= .01f * voxel) return false;
    }
    const float3 areaNormal = cross(material[1] - material[0], material[2] - material[0]);
    const float area = length(areaNormal);
    const float3 first = deepest.midpoint + meshSide * deepest.gap * deepest.normal;
    if (area <= voxel * voxel || abs(dot(areaNormal, normal)) < .98f * area ||
        abs(dot(areaNormal, material[3] - material[0])) > .2f * voxel * area ||
        abs(dot(areaNormal, first - material[0])) > .5f * voxel * area) return false;
    return true;
}

// A common box face is a valid separating plane only when the entire mesh
// lies outside it, up to the compression measured by the deepest witness.
inline bool meshBoxExteriorContacts(thread const MeshSDFPair& p, MeshSDFCollider a, MeshSDFCollider b,
                                    device const float4* hulls, device const float* distances, device const float4* samples,
                                    thread const MeshSDFWitness* candidates, float reach, float voxel, uint lane, uint width,
                                    thread MeshSurfacePatch& out, thread float3* normals) {
    MeshSDFWitness best = candidates[0];
    for (uint i = 1; i < meshLaneWitnesses; ++i)
        if (candidates[i].gap < best.gap) best = candidates[i];
    const float gap = simd_min(best.gap);
    if (gap == FLT_MAX) return false;
    const auto deepest = selectMeshWitness(best, best.gap, gap, lane, width);
    const bool boxA = p.a.kind == SHAPE_BOX;
    const NPCShape box = boxA ? p.a : p.b, mesh = boxA ? p.b : p.a;
    const float4 boxToA = q_mul(q_conj(p.a.rotation), box.rotation);
    const float3 direction = q_rotate(q_conj(boxToA), boxA ? deepest.normal : -deepest.normal);
    const float3 magnitude = abs(direction);
    uint axis = magnitude.x > magnitude.y ? 0u : 1u;
    if (magnitude.z > magnitude[axis]) axis = 2u;
    if (magnitude[axis] < .93f) return false;
    float3 face = 0.f;
    face[axis] = copysign(1.f, direction[axis]);
    const float3 normal = q_rotate(boxToA, boxA ? face : -face);
    const float3 boxOffset = q_rotate(q_conj(p.a.rotation), box.center - p.a.center);
    const float3 halfSize = .5f * box.dimensions.xyz;
    const float3 meshDirection = q_rotate(q_conj(mesh.rotation), q_rotate(box.rotation, face));
    const float offset = dot(q_rotate(box.rotation, face), mesh.center - box.center) - halfSize[axis];
    const uint2 support = (boxA ? b : a).sampleRange.zw;
    if (!support.y) return false;
    float minimum = FLT_MAX;
    for (uint i = lane; i < support.y; i += width)
        minimum = min(minimum, dot(meshDirection, samples[support.x + i].xyz));
    const float faceGap = offset + simd_min(minimum);
    if (abs(faceGap - gap) > .5f * voxel) return false;

    // When the entire mesh projects inside a single face, the bounded box and
    // an infinite plane have the same support polygon. Use the same exact
    // mesh vertices and near-coplanar support band in either representation.
    const float4 intoBox = q_mul(q_conj(box.rotation), mesh.rotation);
    const float3 meshOffset = q_rotate(q_conj(box.rotation), mesh.center - box.center);
    const float3 meshHalf = 0.5f * mesh.dimensions.xyz;
    const float3 extent = abs(q_rotate(intoBox, float3(meshHalf.x, 0, 0)))
                        + abs(q_rotate(intoBox, float3(0, meshHalf.y, 0)))
                        + abs(q_rotate(intoBox, float3(0, 0, meshHalf.z)));
    const uint tang1 = (axis + 1u) % 3u, tang2 = (axis + 2u) % 3u;
    const float supportBand = max(2e-5f, 0.15f * voxel);
    if (faceGap >= -supportBand && abs(meshOffset[tang1]) + extent[tang1] <= halfSize[tang1]
        && abs(meshOffset[tang2]) + extent[tang2] <= halfSize[tang2]
        && dot(meshOffset, face) >= halfSize[axis]) {
        MeshSDFPair flat = p;
        NPCShape plane = box;
        plane.kind = SHAPE_PLANE;
        plane.center += q_rotate(box.rotation, face * halfSize[axis]);
        float4 align = float4(cross(float3(0,0,1), face), 1.f + face.z);
        align = face.z == -1.f ? float4(1,0,0,0) : normalize(align);
        plane.rotation = q_mul(box.rotation, align);
        if (boxA) flat.a = plane; else flat.b = plane;
        meshPlaneContacts(flat, reach, boxA ? b : a, samples, lane, width, out, normals);
        return true;
    }

    MeshSDFWitness clipped[4];
    const bool hasClippedFace = meshClippedBoxFace(p, box, mesh, boxA ? b : a, samples, distances, deepest,
                                                   face, axis, intoBox, meshOffset, boxToA, boxOffset,
                                                   reach, voxel, lane, width, clipped);
    if (hasClippedFace) {
        float minimumGap = FLT_MAX, maximumGap = -FLT_MAX;
        for (uint k = 0; k < 4u; ++k) {
            minimumGap = min(minimumGap, clipped[k].gap);
            maximumGap = max(maximumGap, clipped[k].gap);
            if (lane == 0u) emitMeshWitness(clipped[k], p.a, out, normals);
        }
        // When a tilted patch straddles the face, the extreme points alone
        // may have only one loaded edge. Include the interior support of the
        // compressed portion below, retaining the exact finite-face boundary.
        if (minimumGap >= 0.f || maximumGap <= 0.f) return true;
    }

    // Once the surfaces touch, positive-gap samples cannot replace the
    // load-bearing footprint. Before impact use the closest layer of samples.
    const float limit = gap <= 0.f ? 0.f : min(reach, gap + voxel);
    const float tolerance = max(1e-7f, .01f * voxel);
    const float3 firstMesh = deepest.midpoint + (boxA ? .5f : -.5f) * gap * deepest.normal;
    const float3 rel = q_rotate(q_conj(boxToA), firstMesh - boxOffset);
    const uint u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
    if (abs(rel[u]) > halfSize[u] + tolerance || abs(rel[v]) > halfSize[v] + tolerance) return hasClippedFace;
    const float firstGap = dot(rel, face) - halfSize[axis];
    if (firstGap > limit + tolerance) return hasClippedFace;
    const MeshSDFWitness first{firstMesh - (boxA ? .5f : -.5f) * firstGap * normal,
                               normal, firstGap, deepest.feature};
    MeshSDFWitness patch[MAX_CONTACTS];
    MeshSDFWitness corners[4];
    float extrema[4];
    for (uint k = 0; k < 4; ++k) { corners[k] = first; extrema[k] = -FLT_MAX; }
    patch[0] = first;
    uint count = 1u;
    float3 tangent = 0.f;
    // Farthest from the deepest point, then the extreme on each side of
    // that line. A small noncollinear patch can carry a tilting moment.
    for (uint pass = 0; pass < 2; ++pass) {
        MeshSDFWitness choices[2] = {first, first};
        float scores[2] = {-FLT_MAX, -FLT_MAX};
        for (uint side = 0; side < 2; ++side) {
            MeshPairSampleQuery query(p, a, b, side, reach, samples, hulls);
            uint feature;
            while (query.next(lane, width, samples, feature)) {
                MeshSDFWitness w;
                if (!query.sample(feature, distances, w) || dot(w.normal, normal) < .93f) continue;
                const float3 surface = w.midpoint + (boxA ? .5f : -.5f) * w.gap * w.normal;
                const float3 x = q_rotate(q_conj(boxToA), surface - boxOffset);
                if (abs(x[u]) > halfSize[u] + tolerance || abs(x[v]) > halfSize[v] + tolerance) continue;
                const float separation = dot(face, x) - halfSize[axis];
                if (separation > limit) continue;
                const float3 midpoint = surface - (boxA ? .5f : -.5f) * separation * normal;
                const MeshSDFWitness candidate{midpoint, normal, separation, w.feature};
                if (!pass) {
                    for (uint k = 0; k < 4; ++k) {
                        const float score = ((k & 1u) ? x[u] : -x[u]) + ((k & 2u) ? x[v] : -x[v]);
                        if (score > extrema[k] || (score == extrema[k] && w.feature < corners[k].feature)) {
                            extrema[k] = score;
                            corners[k] = candidate;
                        }
                    }
                }
                const float3 r = midpoint - first.midpoint;
                const float3 projected = r - dot(r, normal) * normal;
                const float value = pass ? dot(tangent, projected) : length(projected);
                for (uint k = 0; k <= pass; ++k) {
                    const float score = k ? -value : value;
                    if (score > scores[k] || (score == scores[k] && candidate.feature < choices[k].feature)) {
                        scores[k] = score;
                        choices[k] = candidate;
                    }
                }
            }
        }
        for (uint k = 0; k <= pass; ++k) {
            const float score = simd_max(scores[k]);
            if (score <= tolerance) continue;
            const auto w = selectMeshWitness(choices[k], scores[k], score, lane, width);
            patch[count++] = w;
            if (!pass) tangent = normalize(cross(normal, w.midpoint - first.midpoint));
        }
        if (count == 1u) break;
    }
    for (uint k = 0; k < 4; ++k) {
        const float score = simd_max(extrema[k]);
        if (score == -FLT_MAX) continue;
        const auto w = selectMeshWitness(corners[k], extrema[k], score, lane, width);
        bool duplicate = false;
        for (uint i = 0; i < count; ++i) duplicate |= distance(w.midpoint, patch[i].midpoint) <= tolerance;
        if (!duplicate && count < MAX_CONTACTS) patch[count++] = w;
    }
    if (lane == 0u) {
        for (uint i = 0; i < count && out.count < MAX_CONTACTS; ++i) {
            bool duplicate = false;
            if (hasClippedFace) {
                for (uint j = 0; j < 4u; ++j)
                    duplicate |= distance(patch[i].midpoint, clipped[j].midpoint) <= tolerance;
            }
            if (!duplicate) emitMeshWitness(patch[i], p.a, out, normals);
        }
    }
    return true;
}

// Preserve the load-bearing footprint when a box meets a planar mesh face.
// Multiple samples on the same face can have identical depth. Taking the first
// such features can place the whole manifold on one side of the applied load.
inline bool meshBoxFaceSupport(thread const MeshSDFPair& pair, MeshSDFCollider a, MeshSDFCollider b,
                               device const float4* hullVertices, device const float* distances, device const float4* samples,
                               thread MeshSDFWitness* candidates, float reach, float voxel, float clusterSize2,
                               uint lane, uint width, thread MeshSurfacePatch& out, thread float3* normals) {
    MeshSDFWitness best = candidates[0];
    for (uint i = 1; i < meshLaneWitnesses; ++i)
        if (candidates[i].gap < best.gap) best = candidates[i];
    const float gap = simd_min(best.gap);
    if (gap == FLT_MAX) return false;
    const auto deepest = selectMeshWitness(best, best.gap, gap, lane, width);
    const float4 boxRotation = pair.a.kind == SHAPE_BOX ? float4(0, 0, 0, 1)
        : q_mul(q_conj(pair.a.rotation), pair.b.rotation);
    const float3 boxNormal = abs(q_rotate(q_conj(boxRotation), deepest.normal));
    uint faceAxis = boxNormal.x > boxNormal.y ? 0u : 1u;
    if (boxNormal.z > boxNormal[faceAxis]) faceAxis = 2u;
    float3 basis = 0;
    basis[(faceAxis + 1u) % 3u] = 1.f;
    const float3 ref = q_rotate(boxRotation, basis);
    const float3 u = normalize(ref - deepest.normal * dot(ref, deepest.normal));
    const float3 v = cross(deepest.normal, u);
    const float band = min(reach, gap + 2.f * voxel);
    MeshSDFWitness corners[4];
    float scores[4];
    for (uint i = 0; i < 4; ++i) { corners[i] = deepest; scores[i] = -FLT_MAX; }
    uint near = 0, aligned = 0;
    for (uint side = 0; side < 2; ++side) {
        MeshPairSampleQuery query(pair, a, b, side, band, samples, hullVertices);
        uint feature;
        while (query.next(lane, width, samples, feature)) {
            MeshSDFWitness w;
            if (!query.sample(feature, distances, w)) continue;
            const float agreement = dot(w.normal, deepest.normal);
            // Only a query into the mesh can confirm that the mesh itself carries
            // this face. A query into the box always returns a flat-face normal.
            if (query.target.kind == SHAPE_MESH_SDF) {
                ++near;
                aligned += agreement >= .93f;
            }
            if (agreement < .8f) continue;
            const float2 position(dot(w.midpoint, u), dot(w.midpoint, v));
            for (uint k = 0; k < 4; ++k) {
                const float2 diagonal((k & 1u) ? 1.f : -1.f, (k & 2u) ? 1.f : -1.f);
                const float score = dot(position, diagonal) - 2.f * (w.gap - gap);
                if (score > scores[k] || (score == scores[k] && w.feature < corners[k].feature)) {
                    scores[k] = score;
                    corners[k] = w;
                }
            }
        }
    }
    const uint parallel = simd_sum(aligned);
    if (parallel < 2u || 3u * parallel < 2u * simd_sum(near)) return false;
    MeshSDFWitness chosen[4];
    uint count = 0;
    for (uint j = 0; j < 4; ++j) {
        const float score = simd_max(scores[j]);
        if (score == -FLT_MAX) continue;
        const auto w = selectMeshWitness(corners[j], scores[j], score, lane, width);
        bool duplicate = false;
        for (uint k = 0; k < count; ++k) duplicate |= sameMeshContact(w, chosen[k], 4.f * voxel * voxel);
        if (!duplicate) {
            chosen[count++] = w;
            if (!lane) emitMeshWitness(w, pair.a, out, normals);
        }
    }
    bool haveDeepest = false;
    for (uint k = 0; k < count; ++k) haveDeepest |= sameMeshContact(chosen[k], deepest, clusterSize2);
    if (!haveDeepest) {
        ++count;
        if (!lane) emitMeshWitness(deepest, pair.a, out, normals);
    }
    // Independent normals at a rim or corner still constrain other directions.
    for (uint i = 0; i < meshLaneWitnesses; ++i)
        if (dot(candidates[i].normal, deepest.normal) >= .8f) candidates[i].gap = FLT_MAX;
    mergeMeshWitnesses(candidates, clusterSize2, pair.a, lane, width, out, normals, count);
    return true;
}

inline MeshSDFWitness sampleContactEdge(thread const MeshSDFPair& p,
                                        MeshSDFCollider a,
                                        MeshSDFCollider b,
                                        device const float4* samples,
                                        device const float* distances,
                                        uint id,
                                        float reach, thread bool* endpoint = nullptr) {
    const bool reverse = (id & (1u << 29)) != 0;
    const uint address = (reverse ? b : a).edgeRange.x + 2u * (id & ((1u << 27) - 1u));
    const NPCShape source = reverse ? p.b : p.a, target = reverse ? p.a : p.b;
    const MeshSDFCollider field = reverse ? a : b;
    const float4 rotation = q_mul(q_conj(target.rotation), source.rotation);
    const float3 offset = q_rotate(q_conj(target.rotation), source.center - target.center);
    const float3 first = samples[address].xyz, edge = samples[address + 1].xyz - first;
    const float3 start = offset + q_rotate(rotation, first), v = q_rotate(rotation, edge);
    const float3 low = field.originVoxel.xyz;
    const float3 high = low + field.originVoxel.w * float3(field.dimensionsOffset.xyz - 1u);
    float from = 0.f, to = 1.f;
    MeshSDFWitness none = {float3(0), float3(0), FLT_MAX, UINT_MAX};
    for (uint j = 0; j < 3; ++j) {
        if (abs(v[j]) < 1.e-10f) {
            if (start[j] < low[j] || start[j] > high[j])
                return none;
        } else {
            const float x = (low[j] - start[j]) / v[j], y = (high[j] - start[j]) / v[j];
            from = max(from, min(x, y));
            to = min(to, max(x, y));
        }
    }
    if (from > to)
        return none;
    float h = 0.f;
    float3 g = 0.f;
    const float mid = .5f * (from + to), lengthInField = length(v) * (to - from);
    if (!sampleMeshSDF(start + mid * v, field, distances, h, g) || h > reach + .8661f * lengthInField)
        return none;
    float t = mid, best = h;
    const uint location = (id >> 27) & 3u;
    if (location >= 2u) {
        // Move one gradient stencil inside the endpoint to keep the tangent
        // extent of a face whose edge ends in a different normal cone.
        const float inset = min(0.25f * (to - from), 1.5f * field.originVoxel.w / max(length(v), 1.e-12f));
        t = location == 2u ? from + inset : to - inset;
        if (!sampleMeshSDF(start + t * v, field, distances, best, g))
            return none;
    } else if (location == 0u) {
        // Compare interior candidates first to retain a face witness on flat edges.
        float left = from, right = to, w = mid, z = mid;
        float fw = h, fz = h, step = 0.f, previous = 0.f;
        // The collision margin expands the candidate search; it is not an error
        // tolerance for the zero surface. Terminate in edge parameter space.
        const float golden = .38196601125f;
        {
            const float l = mix(mid, from, golden), r = mix(mid, to, golden);
            float hl = FLT_MAX, hr = FLT_MAX;
            sampleMeshSDF(start + l * v, field, distances, hl, g);
            sampleMeshSDF(start + r * v, field, distances, hr, g);
            if (hl < best && hl <= hr) {
                right = mid;
                t = l;
                best = hl;
                z = r;
                fz = hr;
            } else if (hr < best) {
                left = mid;
                t = r;
                best = hr;
                z = l;
                fz = hl;
            } else {
                left = l;
                right = r;
                w = l;
                z = r;
                fw = hl;
                fz = hr;
            }
        }
        for (uint iter = 0; iter < 3; ++iter) {
            const float m = .5f * (left + right), tol = .01f * abs(t) + 1.e-8f;
            if (abs(t - m) <= 2.f * tol - .5f * (right - left))
                break;
            bool parabolic = false;
            float proposal = 0.f;
            if (abs(previous) > tol) {
                float rr = (t - w) * (best - fz), q = (t - z) * (best - fw), n = (t - z) * q - (t - w) * rr;
                q = 2.f * (q - rr);
                if (q > 0.f)
                    n = -n;
                else
                    q = -q;
                if (abs(n) < .5f * abs(q * previous)) {
                    proposal = n / q;
                    parabolic = t + proposal - left >= 2.f * tol && right - t - proposal >= 2.f * tol;
                }
            }
            if (parabolic) {
                previous = step;
                step = proposal;
            } else {
                previous = t >= m ? left - t : right - t;
                step = golden * previous;
            }
            const float u = t + (abs(step) >= tol ? step : (step > 0.f ? tol : -tol));
            float hu = FLT_MAX;
            sampleMeshSDF(start + u * v, field, distances, hu, g);
            if (hu <= best) {
                if (u < t)
                    right = t;
                else
                    left = t;
                z = w;
                fz = fw;
                w = t;
                fw = best;
                t = u;
                best = hu;
            } else {
                if (u < t)
                    left = u;
                else
                    right = u;
                if (hu <= fw || w == t) {
                    z = w;
                    fz = fw;
                    w = u;
                    fw = hu;
                } else if (hu <= fz || z == t || z == w) {
                    z = u;
                    fz = hu;
                }
            }
        }
        for (uint j = 0; j < 2; ++j) {
            // A local minimum in the interior cannot exclude a deeper endpoint.
            const float u = j ? to : from;
            float hu = FLT_MAX;
            sampleMeshSDF(start + u * v, field, distances, hu, g);
            if (hu < best) {
                best = hu;
                t = u;
            }
        }
    }
    const float3 local = start + t * v;
    if (best > reach || !sampleMeshSDF(local, field, distances, h, g) || dot(g, g) < 1e-8f)
        return none;
    // Use the derivative of the same trilinear cell as the edge minimum.
    // A difference across adjacent cells can combine opposing flank normals.
    if (h < 0.f && !meshMaterialFacesContact(source, reverse ? b : a, first + t * edge,
                                             -q_rotate(q_conj(rotation), normalize(g)), distances)) return none;
    const float3 outward = reverse ? normalize(g) : q_rotate(q_conj(rotation), normalize(g));
    const float3 center = reverse ? local : first + t * edge;
    if (endpoint) *endpoint = t == 0.f || t == 1.f;
    return MeshSDFWitness{center - .5f * h * outward, reverse ? outward : -outward, h, (1u << 30) | id};
}

inline float3 closestOnMaterialEdge(float3 point, float3 start, float3 edge) {
    const float fraction = clamp(dot(point - start, edge) / max(1.e-30f, dot(edge, edge)), 0.f, 1.f);
    return start + fraction * edge;
}

inline float3 closestOnMaterialTriangle(float3 point, float3 a, float3 b, float3 c) {
    const float3 ab = b - a, bc = c - b, ca = a - c, normal = cross(ab, -ca);
    if (dot(cross(ab, point - a), normal) >= 0.f && dot(cross(bc, point - b), normal) >= 0.f
        && dot(cross(ca, point - c), normal) >= 0.f) {
        return point - dot(point - a, normal) * normal / max(1.e-30f, dot(normal, normal));
    }
    float3 closest = closestOnMaterialEdge(point, a, ab);
    const float3 onBC = closestOnMaterialEdge(point, b, bc);
    const float3 onCA = closestOnMaterialEdge(point, c, ca);
    if (length_squared(onBC - point) < length_squared(closest - point)) closest = onBC;
    return length_squared(onCA - point) < length_squared(closest - point) ? onCA : closest;
}

// Before a separated sample competes for a manifold slot, test whether an
// incident material face continues toward the target. The probe stays on the
// finite triangle. A strictly closer sample there invalidates this local
// separating plane. Touching and penetrating rows retain their original gap.
inline bool meshFaceSupportsSeparation(MeshSDFWitness witness, thread const MeshSDFPair& pair,
                                       MeshSDFCollider a, MeshSDFCollider b, uint side,
                                       device const float4* samples, device const float* distances) {
    if (witness.gap <= 0.f) return true;
    const NPCShape source = side ? pair.b : pair.a, target = side ? pair.a : pair.b;
    const MeshSDFCollider sourceField = side ? b : a, targetField = side ? a : b;
    const float4 intoTarget = q_mul(q_conj(target.rotation), source.rotation);
    const float4 intoA = q_mul(q_conj(pair.a.rotation), source.rotation);
    const float3 targetOffset = q_rotate(q_conj(target.rotation), source.center - target.center);
    const float3 sourceOrigin = q_rotate(q_conj(pair.a.rotation), source.center - pair.a.center);
    const float3 outward = q_rotate(q_conj(intoA), (side ? 1.f : -1.f) * witness.normal);
    const float3 point = q_rotate(q_conj(intoA), witness.midpoint - sourceOrigin) + .5f * witness.gap * outward;
    const float tolerance = 64.f * FLT_EPSILON * source.dimensions.w;
    const float3 probe = point - targetField.originVoxel.w * outward;
    for (uint node = sourceField.triangleTree.x; node < sourceField.triangleTree.y;) {
        const float4 lower = samples[node], upper = samples[node + 1u];
        if (any(point < lower.xyz - tolerance) || any(point > upper.xyz + tolerance)) {
            node = as_type<uint>(lower.w);
            continue;
        }
        node += 2u;
        for (uint face = 0; face < as_type<uint>(upper.w); ++face) {
            const float3 v0 = samples[node++].xyz, v1 = samples[node++].xyz, v2 = samples[node++].xyz;
            if (length_squared(closestOnMaterialTriangle(point, v0, v1, v2) - point) > tolerance * tolerance)
                continue;
            const float3 onFace = closestOnMaterialTriangle(probe, v0, v1, v2);
            float gap;
            float3 gradient;
            if (sampleMeshSDF(targetOffset + q_rotate(intoTarget, onFace), targetField, distances, gap, gradient)
                && gap < witness.gap - tolerance)
                return false;
        }
    }
    return true;
}

inline void binFittedSurfaceWitness(thread MeshPatchBin* bins,
                           MeshSDFWitness w,
                           uint id,
                           thread const MeshSDFPair& p,
                           MeshSDFCollider a,
                           MeshSDFCollider b,
                           uint side, device const float4* samples, device const float* distances) {
    if (!meshFaceSupportsSeparation(w, p, a, b, side, samples, distances)) return;
    const NPCShape src = side ? p.b : p.a;
    const float inner = .8660254f * (side ? a : b).originVoxel.w;
    const bool near = w.gap < inner;
    const float3 referenceDelta = q_rotate(q_conj(p.a.rotation), p.b.center - p.a.center);
    const float3 n = w.normal, pos = w.midpoint + .5f * w.gap * (side ? 1.f : -1.f) * n;
    uint face = 0;
    float best = -FLT_MAX;
    for (uint i = 0; i < meshNormalBinCount; ++i) {
        float v = dot(n, meshNormalFaces[i]);
        if (v > best) {
            best = v;
            face = i;
        }
    }
    const uint base = face * meshDirectionSlots;
    if (near) {
        const float3 local = side ? q_rotate(q_mul(q_conj(p.b.rotation), p.a.rotation), pos - referenceDelta) : pos;
        const float3 size = max(src.dimensions.xyz, float3(1.e-8f));
        const uint3 grid = meshSpatialGrid(size);
        const uint3 cell = uint3(clamp((local / size + .5f) * float3(grid), float3(0), float3(grid - 1u)));
        bins[meshNormalBinCount * meshDirectionSlots + cell.x + grid.x * (cell.y + grid.y * cell.z)].offer(-w.gap, id);
        bins[base + 6u].offer(-w.gap, id);
    }
    const float3 pole = meshNormalFaces[face], ref = abs(pole.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 u = normalize(ref - pole * dot(ref, pole)), v = cross(pole, u);
    const float3 c = pos - .5f * referenceDelta;
    const float2 uv = float2(dot(c, u), dot(c, v));
    const float extent = length(p.a.dimensions.xyz) + length(p.b.dimensions.xyz) + length(referenceDelta);
    for (uint j = 0; j < 6u; ++j) {
        const float angle = float(j) * 1.0471975512f;
        bins[base + j].offer(dot(uv, float2(cos(angle), sin(angle))) + (near ? 2.f * extent : 0.f), id);
    }
}

// Material edges contribute independent forces and moments over each flank.
// Partition normals using the face centers of an icosahedron.
constant uint meshEdgeNormalBins = MESH_EDGE_NORMAL_BINS;
constant float3 meshEdgeNormalFaces[meshEdgeNormalBins] = {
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

constant uint meshMaterialSlots = meshEdgeNormalBins * meshDirectionSlots + meshSpatialSlots;
constant uint meshEdgeSlots = meshMaterialSlots + 2u * meshSpatialSlots;
constant uint meshEdgeTiles = (meshEdgeSlots + 31u) / 32u;

// Keep shell priority independent of projection precision. Adding a mesh-sized
// offset to a short lever arm can collapse distinct tangent extrema to a tie.
// The 22-bit score leaves ten bits for a local edge index. Reduce one
// contiguous block of 1024 edges from one material at a time. Then each
// lane merges its own slots using the full material ID for equal scores.
constant uint meshEdgeBlockSize = 1024u;

inline uint meshEdgeScore(float value) {
    const uint bits = as_type<uint>(value);
    return bits ^ ((bits >> 31u) ? UINT_MAX : 0x80000000u);
}

inline uint meshEdgeOrder(uint id) {
    return ((id & 0x07ffffffu) << 1u) | ((id >> 29u) & 1u);
}

inline void clearMeshEdgeBins(threadgroup atomic_uint* bins, uint lane, uint width) {
    for (uint i = lane; i < meshEdgeSlots; i += width)
        atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline void offerMeshEdge(threadgroup atomic_uint& bin, uint score, uint id) {
    // Finite projections and depths have nonzero ordered scores.
    atomic_fetch_max_explicit(&bin, (score << 10u) | (id & (meshEdgeBlockSize - 1u)), memory_order_relaxed);
}

struct MeshEdgeSupports {
    uint keys[meshEdgeTiles], ranks[meshEdgeTiles];
    void clear() {
        for (uint i = 0; i < meshEdgeTiles; ++i) {
            keys[i] = UINT_MAX;
            ranks[i] = 0u;
        }
    }
    bool anyWinner() const {
        bool occupied = false;
        for (uint i = 0; i < meshEdgeTiles; ++i) occupied |= keys[i] != UINT_MAX;
        return simd_any(occupied);
    }
    void mergeBlock(threadgroup atomic_uint* bins, uint firstID, uint lane, uint width) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < meshEdgeSlots; k += width) {
            const uint packed = atomic_load_explicit(bins + k, memory_order_relaxed);
            if (!packed) continue;
            const uint rank = packed >> 10u, id = firstID | (packed & (meshEdgeBlockSize - 1u));
            const uint i = k / width;
            if (rank > ranks[i] || (rank == ranks[i] && meshEdgeOrder(id) > meshEdgeOrder(keys[i]))) {
                ranks[i] = rank;
                keys[i] = id;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint uniqueKey(uint tile, uint lane, uint width) const {
        const uint id = keys[tile];
        if (!simd_any(id != UINT_MAX)) return UINT_MAX;
        bool duplicate = false;
        for (uint prev = 0; prev <= tile; ++prev)
            for (ushort k = 0; k < width; ++k) {
                const uint other = simd_shuffle(keys[prev], k);
                duplicate |= (prev != tile || k < lane) && id == other;
            }
        return duplicate ? UINT_MAX : id;
    }
};

// Spatial depths are indexed in the sampled material and in the overlap
// region. The latter uses separate slots for each sampling direction.
struct MeshEdgeGrid {
    float3 lower, size;
    uint3 dimensions, material[2];

    MeshEdgeGrid(thread const MeshSDFPair& pair, float voxel) {
        const float4 rotation = q_mul(q_conj(pair.a.rotation), pair.b.rotation);
        const float3 delta = q_rotate(q_conj(pair.a.rotation), pair.b.center - pair.a.center);
        const float3 halfA = .5f * pair.a.dimensions.xyz, halfB = .5f * pair.b.dimensions.xyz;
        const float3 extent = abs(q_rotate(rotation, float3(halfB.x, 0, 0)))
                            + abs(q_rotate(rotation, float3(0, halfB.y, 0)))
                            + abs(q_rotate(rotation, float3(0, 0, halfB.z)));
        const float3 lo = max(-halfA, delta - extent), hi = min(halfA, delta + extent);
        size = max(hi - lo, float3(voxel));
        lower = .5f * (lo + hi - size);
        dimensions = meshSpatialGrid(size);
        material[0] = meshSpatialGrid(max(pair.a.dimensions.xyz, float3(1.e-8f)));
        material[1] = meshSpatialGrid(max(pair.b.dimensions.xyz, float3(1.e-8f)));
    }

    uint index(float3 point) const {
        const uint3 cell = uint3(clamp((point - lower) / size * float3(dimensions), float3(0), float3(dimensions - 1u)));
        return cell.x + dimensions.x * (cell.y + dimensions.y * cell.z);
    }
};

// A trilinear sample can overestimate the separation at a sharp feature.
// If the distance to the nearest finite face determines a unique material
// side within the grid's interpolation error, use that geometric witness.
inline bool refineMeshEdgeGap(float3 point, MeshSDFCollider field, device const float4* samples,
                              thread float& gap, thread float3& normal) {
    const float uncertainty = .866025404f * field.originVoxel.w;
    const float radius = abs(gap) + uncertainty;
    float bestSquared = radius * radius;
    float3 closest;
    const uint triangle = closestMeshTriangle(point, field, samples, bestSquared, closest);
    if (triangle == UINT_MAX) return false;
    const float distance = sqrt(bestSquared);
    // Both signs can be consistent with the sampled cell near an unresolved
    // thin wall. Keep its signed field until the opposite sign is excluded.
    if (distance <= 0.f || abs(gap) + distance <= uncertainty
        || abs(abs(gap) - distance) > uncertainty) return false;
    gap = copysign(distance, gap);
    normal = (point - closest) / gap;
    return true;
}

inline MeshSDFWitness refineMaterialEdge(MeshSDFWitness w, thread const MeshSDFPair& pair, uint side,
                                         MeshSDFCollider a, MeshSDFCollider b, device const float4* samples,
                                         float innerReach) {
    const MeshSDFCollider field = side ? a : b;
    const float uncertainty = .866025404f * field.originVoxel.w;
    if (w.feature == UINT_MAX || w.gap > innerReach + uncertainty || w.gap < -uncertainty) return w;
    const float sign = side ? 1.f : -1.f;
    const float3 source = w.midpoint + .5f * sign * w.gap * w.normal;
    const float4 intoA = q_mul(q_conj(pair.a.rotation), pair.b.rotation);
    const float3 offset = q_rotate(q_conj(pair.a.rotation), pair.b.center - pair.a.center);
    const float3 point = side ? source : q_rotate(q_conj(intoA), source - offset);
    float gap = w.gap;
    float3 gradient;
    if (!refineMeshEdgeGap(point, field, samples, gap, gradient)) return w;
    const float3 normal = side ? gradient : -q_rotate(intoA, gradient);
    return {source - .5f * sign * gap * normal, normal, gap, w.feature};
}


inline float meshEdgeInnerReach(MeshSDFCollider target, float margin, float regularReach) {
    return min(regularReach, margin + .866025404f * target.originVoxel.w);
}

// An interior edge minimum must retain the derivative of the scalar field
// minimized along that edge. At a material endpoint the minimizer is fixed.
inline MeshSDFWitness sampleFittedMaterialEdge(thread const MeshSDFPair& pair, MeshSDFCollider a, MeshSDFCollider b,
                                               device const float4* samples, device const float* distances, uint id,
                                               float reach, float innerReach) {
    bool endpoint = false;
    const MeshSDFWitness w = sampleContactEdge(pair, a, b, samples, distances, id, reach, &endpoint);
    if (!endpoint) return w;
    return refineMaterialEdge(w, pair, (id >> 29u) & 1u, a, b, samples, innerReach);
}

inline void binMeshEdge(threadgroup atomic_uint* bins, MeshSDFWitness w, uint id,
                        thread const MeshSDFPair& p, uint side, thread const MeshEdgeGrid& grid,
                        float innerReach, float sweptReach = 0.f) {
    const bool near = w.gap < innerReach;
    const float3 sourcePoint = w.midpoint + ((side ? .5f : -.5f) * w.gap) * w.normal;
    const float3 delta = q_rotate(q_conj(p.a.rotation), p.b.center - p.a.center);
    const float3 n = q_rotate(p.a.rotation, w.normal);
    uint face = 0;
    float nearest = dot(n, meshEdgeNormalFaces[0]);
    for (uint i = 1; i < meshEdgeNormalBins; ++i) {
        const float cosine = dot(n, meshEdgeNormalFaces[i]);
        if (cosine > nearest) {
            nearest = cosine;
            face = i;
        }
    }
    const uint base = face * meshDirectionSlots;
    if (near) {
        // The reference material grid uses the source mesh's local bounds.
        // The overlap grids below keep independent surfaces from evicting
        // one another even when their cells share the same position.
        const float3 local = side ? q_rotate(q_mul(q_conj(p.b.rotation), p.a.rotation), sourcePoint - delta) : sourcePoint;
        const float3 size = max((side ? p.b : p.a).dimensions.xyz, float3(1.e-8f));
        const uint3 dim = grid.material[side];
        const uint3 cell = uint3(clamp((local / size + .5f) * float3(dim), float3(0), float3(dim - 1u)));
        const uint slot = cell.x + dim.x * (cell.y + dim.y * cell.z);
        const uint depth = meshEdgeScore(-w.gap) >> 10u;
        offerMeshEdge(bins[meshEdgeNormalBins * meshDirectionSlots + slot], depth, id);
        offerMeshEdge(bins[base + 6u], depth, id);
    }
    // An impulse can redirect motion toward a different material surface.
    // Use the pair's one-step travel here, including angular motion, so an
    // initially opening flank can still supply the next limiting plane.
    if (w.gap < max(innerReach, sweptReach))
        offerMeshEdge(bins[meshMaterialSlots + side * meshSpatialSlots + grid.index(sourcePoint)], meshEdgeScore(-w.gap) >> 10u, id);
    // Within a cone, distant material points can carry a moment that the
    // nearest point alone cannot. Prefer the inner shell in each direction.
    const float3 pole = meshEdgeNormalFaces[face], ref = abs(pole.y) < .9f ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 u = normalize(ref - pole * dot(ref, pole)), v = cross(pole, u);
    const float3 pos = q_rotate(p.a.rotation, sourcePoint - .5f * delta);
    const float2 xy = float2(dot(pos, u), dot(pos, v));
    for (uint i = 0; i < 6; ++i) {
        const float angle = float(i) * 1.0471975512f;
        const float projection = dot(xy, float2(cos(angle), sin(angle)));
        offerMeshEdge(bins[base + i], (uint(near) << 21u) | (meshEdgeScore(projection) >> 11u), id);
    }
}

// Each tile contributes winners in the same bins as the direct path. The
// final pass merges these winners before constructing the pair's manifold.
constant uint meshFittedBinCount = meshPatchSlots + meshEdgeSlots;

inline MeshSDFWitness selectedFittedEdge(thread const MeshSDFPair& pair, MeshSDFCollider a, MeshSDFCollider b,
                                         device const float4* samples, device const float* distances,
                                         uint id, float reach, float margin, float regularReach) {
    const uint side = (id >> 29u) & 1u;
    if (pair.fittedEdges) {
        const uint index = (id & ((1u << 27u) - 1u)) + (side ? a.edgeRange.y : 0u);
        const auto w = pair.fittedEdges[index];
        return {float3(w.midpoint), float3(w.normal), w.gap, w.feature};
    }
    const float inner = meshEdgeInnerReach(side ? a : b, margin, regularReach);
    return sampleFittedMaterialEdge(pair, a, b, samples, distances, id, reach, inner);
}

inline void gatherMeshFittedBins(thread const MeshSDFPair& p, float reach, MeshSDFCollider a, MeshSDFCollider b,
                                 device const float4* samples, device const float* distances, uint lane, uint width,
                                 bool sampleMovingFaces, thread MeshEdgeSupports* edgeSupports,
                                 threadgroup atomic_uint* edgeBins, float margin, float regularReach,
                                 float sweptReach, uint tile, uint tiles, thread MeshPatchBin* bins,
                                 device MeshSDFCachedWitness* edgeOutput = nullptr) {
    for (uint j = 0; j < meshPatchSlots; ++j)
        bins[j] = {-FLT_MAX, UINT_MAX};

    const MeshEdgeGrid grid(p, min(a.originVoxel.w, b.originVoxel.w));
    for (uint side = 0; side < 2u; ++side) {
        // A minimum on a feature edge describes only its nearest flank. A
        // loaded fit can close a different flank between edges in the same
        // step. Reduce both sets of material witnesses in one wrench hull.
        if (sampleMovingFaces) {
            MeshPairSampleQuery query(p, a, b, side, reach, samples, samples);
            query.restrictToTile(tile, tiles);
            uint sample;
            while (query.next(lane, width, samples, sample)) {
                MeshSDFWitness witness;
                if (query.sample(sample, distances, witness)) {
                    const uint key = (1u << 31u) | (side << 29u) | sample;
                    binFittedSurfaceWitness(bins, witness, key, p, a, b, side, samples, distances);
                }
            }
        }
        const float contactBand = meshEdgeInnerReach(side ? a : b, margin, regularReach);
        const uint2 range = (side ? b : a).edgeRange;

        // Subdivide the original aligned slabs so small sets can fill the GPU.
        const uint blockSize = tiles == 1u ? meshEdgeBlockSize : meshEdgeBlockSize / 8u;
        for (uint start = tile * blockSize; start < range.y; start += tiles * blockSize) {
            const uint end = min(start + blockSize, range.y);
            if (edgeSupports) clearMeshEdgeBins(edgeBins, lane, width);
            for (uint j = start + lane; j < end; j += width) {
                const uint id = j | (side << 29);
                const MeshSDFWitness w = edgeSupports ? sampleFittedMaterialEdge(p, a, b, samples, distances, id, reach, contactBand)
                                                       : sampleContactEdge(p, a, b, samples, distances, id, reach);
                if (edgeOutput)
                    edgeOutput[j + (side ? a.edgeRange.y : 0u)] =
                        {packed_float3(w.midpoint), w.gap, packed_float3(w.normal), w.feature};
                if (w.feature == UINT_MAX)
                    continue;
                // An edge minimum is a material witness in its own right. An
                // adjacent face descending toward another flank does not remove it.
                if (edgeSupports && w.gap < regularReach)
                    binMeshEdge(edgeBins, w, id, p, side, grid, contactBand, sweptReach);
                binFittedSurfaceWitness(bins, w, id, p, a, b, side, samples, distances);
                // An endpoint at a corner can be deeper than an entire contacting
                // edge. Keep its interior when the wall has a different normal.
                const uint middleID = id | (1u << 27);
                const MeshSDFWitness middle = sampleContactEdge(p, a, b, samples, distances, middleID, reach);
                if (middle.feature != UINT_MAX && dot(middle.normal, w.normal) < 0.975f) {
                    binFittedSurfaceWitness(bins, middle, middleID, p, a, b, side, samples, distances);
                    for (uint end = 2u; end <= 3u; ++end) {
                        const uint key = id | (end << 27);
                        const MeshSDFWitness inside = sampleContactEdge(p, a, b, samples, distances, key, reach);
                        if (inside.feature != UINT_MAX)
                            binFittedSurfaceWitness(bins, inside, key, p, a, b, side, samples, distances);
                    }
                }
            }
            if (edgeSupports) edgeSupports->mergeBlock(edgeBins, start | (side << 29u), lane, width);
        }
    }
}

inline void publishMeshFittedBins(thread MeshPatchBin* bins, thread const MeshEdgeSupports& edges,
                                 device uint2* output, uint lane, uint width) {
    for (uint j = 0; j < meshPatchSlots; ++j) {
        const float best = simd_max(bins[j].score);
        const uint key = simd_min(bins[j].score == best ? bins[j].sample : UINT_MAX);
        if (lane == j % width) output[j] = uint2(as_type<uint>(best), key);
    }
    for (uint j = lane; j < meshEdgeSlots; j += width)
        output[meshPatchSlots + j] = uint2(edges.ranks[j / width], edges.keys[j / width]);
}

inline void meshFittedSurfaceContacts(thread const MeshSDFPair& p, float reach, MeshSDFCollider a, MeshSDFCollider b,
                                      device const float4* samples, device const float* distances, uint lane, uint width,
                                      thread MeshSurfacePatch& out, thread float3* normals, bool sampleMovingFaces,
                                      thread MeshEdgeSupports* edgeSupports, threadgroup atomic_uint* edgeBins,
                                      float margin, float regularReach, float sweptReach) {
    uint kept[(meshPatchSlots + 31u) / 32u];
    for (uint k = 0; k < (meshPatchSlots + 31u) / 32u; ++k)
        kept[k] = UINT_MAX;
    if (p.fittedBins) {
        for (uint j = lane; j < meshPatchSlots; j += width) {
            MeshPatchBin winner{-FLT_MAX, UINT_MAX};
            for (uint tile = 0u; tile < p.fittedTiles; ++tile) {
                const uint2 offer = p.fittedBins[tile * meshFittedBinCount + j];
                winner.offer(as_type<float>(offer.x), offer.y);
            }
            kept[j / width] = winner.sample;
        }
        if (edgeSupports) {
            for (uint j = lane; j < meshEdgeSlots; j += width) {
                uint rank = 0u, key = UINT_MAX;
                for (uint tile = 0u; tile < p.fittedTiles; ++tile) {
                    const uint2 offer = p.fittedBins[tile * meshFittedBinCount + meshPatchSlots + j];
                    if (offer.x > rank || (offer.x == rank && meshEdgeOrder(offer.y) > meshEdgeOrder(key))) {
                        rank = offer.x;
                        key = offer.y;
                    }
                }
                edgeSupports->ranks[j / width] = rank;
                edgeSupports->keys[j / width] = key;
            }
        }
    } else {
        MeshPatchBin bins[meshPatchSlots];
        gatherMeshFittedBins(p, reach, a, b, samples, distances, lane, width, sampleMovingFaces,
                             edgeSupports, edgeBins, margin, regularReach, sweptReach, 0u, 1u, bins);
        for (uint j = 0; j < meshPatchSlots; ++j) {
            const float best = simd_max(bins[j].score);
            const uint id = simd_min(bins[j].score == best ? bins[j].sample : UINT_MAX);
            if (j % width == lane && best != -FLT_MAX) kept[j / width] = id;
        }
    }
    constexpr uint capacity = (meshPatchSlots + 31u) / 32u;
    MeshSDFWitness candidates[capacity];
    for (uint k = 0; k < capacity; ++k) {
        const uint id = kept[k];
        candidates[k] = MeshSDFWitness{float3(0), float3(0), FLT_MAX, UINT_MAX};
        if (id == UINT_MAX) continue;
        if (id & (1u << 31u)) {
            MeshPairSampleQuery query(p, a, b, (id >> 29u) & 1u, reach, samples, samples);
            query.sample(id & ((1u << 29u) - 1u), distances, candidates[k]);
        } else {
            if (edgeSupports && ((id >> 27u) & 3u) == 0u) {
                candidates[k] = selectedFittedEdge(p, a, b, samples, distances, id, reach, margin, regularReach);
            } else {
                candidates[k] = sampleContactEdge(p, a, b, samples, distances, id, reach);
            }
        }
    }
    const float voxel = min(a.originVoxel.w, b.originVoxel.w);
    emitMeshWrenchHull(candidates, p, a, b, samples, distances, voxel, 0.f, lane, width, out, normals);
}

inline bool meshKeepsDirections(thread const MeshSDFPair& p) {
    const float3 delta = q_rotate(q_conj(p.a.rotation), p.b.center - p.a.center);
    bool keepDirections = false;
    if (p.a.kind == SHAPE_MESH_SDF && p.b.kind == SHAPE_MESH_SDF) {
        const float3 localB = q_rotate(q_conj(p.b.rotation), p.b.center - p.a.center);
        const float3 halfA = 0.5f * p.a.dimensions.xyz, halfB = 0.5f * p.b.dimensions.xyz;
        // A part entering a bore can touch opposing flanks before either
        // bounding-box centre is inside the other box.
        const bool3 centralA = abs(delta) <= 0.6f * halfA, centralB = abs(localB) <= 0.6f * halfB;
        const bool aligned = (int(centralA.x) + int(centralA.y) + int(centralA.z) >= 2)
                          && (int(centralB.x) + int(centralB.y) + int(centralB.z) >= 2);
        keepDirections = aligned || all(abs(delta) <= halfA) || all(abs(localB) <= halfB);
    }
    return keepDirections;
}

inline bool npMeshSDFContacts(thread const MeshSDFPair& p,
                              float reach,
                              device const float4* hullVertices,
                              device const MeshSDFCollider* fields,
                              device const float* distances,
                              device const float4* samples,
                              uint lane,
                              uint width,
                              thread MeshSurfacePatch& out,
                              thread float3* normals, bool sampleMovingFaces = false,
                              thread MeshEdgeSupports* edgeSupports = nullptr, threadgroup atomic_uint* edgeBins = nullptr,
                              float margin = 0.f,
                              float regularReach = FLT_MAX, float sweptReach = 0.f) {
    out.count = 0;
    out.normalBA = float3(0);
    if (meshPairBoundsSeparated(p, reach)) return false;

    const MeshSDFCollider a = fields[p.a.collider], b = fields[p.b.collider];
    if (p.a.kind == SHAPE_PLANE || p.b.kind == SHAPE_PLANE) {
        meshPlaneContacts(p, reach, p.a.kind == SHAPE_PLANE ? b : a, samples, lane, width, out, normals);
        return false;
    }
    const float voxel = min(p.a.kind == SHAPE_MESH_SDF ? a.originVoxel.w : FLT_MAX,
                            p.b.kind == SHAPE_MESH_SDF ? b.originVoxel.w : FLT_MAX);
    const float clusterSize = max(4.0f * voxel, 0.24f * min(p.a.dimensions.w, p.b.dimensions.w));
    const float clusterSize2 = clusterSize * clusterSize;
    MeshSDFWitness witnesses[meshLaneWitnesses];
    for (uint k = 0; k < meshLaneWitnesses; ++k) {
        witnesses[k] = MeshSDFWitness{float3(0), float3(0), FLT_MAX, UINT_MAX};
    }
    const float3 delta = q_rotate(q_conj(p.a.rotation), p.b.center - p.a.center);
    const float radius = max(voxel, min(p.a.dimensions.w, p.b.dimensions.w));
    float3 diagonal = float3(0), offDiagonal = float3(0);
    const bool keepDirections = meshKeepsDirections(p);
    MeshSDFWitness directions[meshNormalDirections];
    constexpr uint directionsPerOctant = 7u;
    MeshPatchBin directionRanks[meshNormalDirections * directionsPerOctant];
    if (keepDirections)
        for (uint k = 0; k < meshNormalDirections * directionsPerOctant; ++k)
            directionRanks[k] = {-FLT_MAX, UINT_MAX};
    for (uint k = 0; k < meshNormalDirections; ++k) {
        directions[k] = MeshSDFWitness{float3(0), float3(0), FLT_MAX, UINT_MAX};
    }

    uint spanningSide = UINT_MAX;
    const bool enclosed = keepDirections && meshEnclosesShaft(p, a, b, distances, voxel, spanningSide);
    // A variable-section fit needs both interior surface witnesses and edge
    // minima. A constant-section shaft has a direct side-wall query below.
    if (enclosed && width == 32u && !a.sampleBlocks.w && !b.sampleBlocks.w) {
        meshFittedSurfaceContacts(p, reach, a, b, samples, distances, lane, width, out, normals, sampleMovingFaces,
                                  edgeSupports, edgeBins, margin, regularReach, sweptReach);
        if (simd_broadcast_first(out.count) > 0 || (edgeSupports && edgeSupports->anyWinner())) return true;
    }
    MeshPatchBin bins[meshPatchSlots];
    const float3 gridSize = max(float3(voxel), p.a.dimensions.xyz);
    uint nearFaces = 0;
    uint3 grid = 1u;
    const bool collectPatches = keepDirections && width == 32u;
    if (collectPatches) {
        grid = meshSpatialGrid(gridSize);
        for (uint i = 0; i < meshPatchSlots; ++i)
            bins[i] = {-FLT_MAX, UINT_MAX};
    }
    // Query both ways so concave pairs retain opposing wall normals.
    for (uint side = 0; side < 2; ++side) {
        MeshPairSampleQuery query(p, a, b, side, reach, samples, hullVertices);
        uint feature;
        while (query.next(lane, width, samples, feature)) {
            MeshSDFWitness witness;
            if (!query.sample(feature, distances, witness)) continue;
            if (collectPatches && (!enclosed || side != spanningSide)) {
                binMeshPatch(bins, witness, (query.range.x + feature) | (side << 31), gridSize, grid, nearFaces);
            }
            if (keepDirections) {
                const float3 n = witness.normal;
                if (witness.gap <= 3.0f * voxel) {
                    diagonal += n * n;
                    offDiagonal += n * n.yzx;
                }
                const uint normalBin = meshNormalBin(n);
                keepMeshDirection(directions[normalBin], witness, 0.5f * delta, radius, 2.0f * voxel, lane);
                const float3 moment = cross(witness.midpoint - 0.5f * delta, n) * (2.f * voxel / radius);
                const uint key = feature | (side << 31u);
                for (uint direction = 0; direction < directionsPerOctant; ++direction) {
                    const float support = direction == 0u ? 0.f
                        : (direction & 1u ? 1.f : -1.f) * moment[(direction - 1u) / 2u];
                    const float score = support - witness.gap;
                    thread auto& rank = directionRanks[normalBin * directionsPerOctant + direction];
                    rank.offer(score, key);
                }
            } else {
                keepMeshWitness(witnesses, witness, clusterSize2);
            }
        }
    }
    if ((p.a.kind == SHAPE_BOX || p.b.kind == SHAPE_BOX) &&
        meshBoxExteriorContacts(p, a, b, hullVertices, distances, samples, witnesses, reach, voxel,
                                lane, width, out, normals)) return false;
    if ((p.a.kind == SHAPE_BOX || p.b.kind == SHAPE_BOX) &&
        meshBoxFaceSupport(p, a, b, hullVertices, distances, samples, witnesses, reach, voxel, clusterSize2,
                           lane, width, out, normals)) return false;
    bool opposed = false;
    if (collectPatches) {
        const uint faces = simd_or(nearFaces);
        for (uint i = 0; i < meshNormalBinCount && !opposed; ++i)
            for (uint j = i + 1; j < meshNormalBinCount; ++j)
                if ((faces & (1u << i)) && (faces & (1u << j)) && dot(meshNormalFaces[i], meshNormalFaces[j]) < -.68f)
                    opposed = true;
        if (enclosed && opposed) {
            reduceMeshPatchHull(bins, p, a, b, samples, distances, voxel, lane, width, out, normals);
            return true;
        }
    }
    if (keepDirections) {
        // Every direction considers the entire sample stream. Keep the global
        // winners in the first seven lanes and retain alternatives in the rest.
        for (uint bin = 0; bin < meshNormalDirections; ++bin) {
            uint key = UINT_MAX;
            for (uint direction = 0; direction < directionsPerOctant; ++direction) {
                const auto rank = directionRanks[bin * directionsPerOctant + direction];
                const float score = simd_max(rank.score);
                const uint winner = simd_min(rank.score == score ? rank.sample : UINT_MAX);
                if (lane == direction) key = winner;
            }
            if (lane < directionsPerOctant && key != UINT_MAX) {
                const MeshPairSampleQuery query(p, a, b, key >> 31u, reach, samples, hullVertices);
                MeshSDFWitness witness;
                if (query.sample(key & 0x7fffffffu, distances, witness)) directions[bin] = witness;
            }
        }
        const float3 axis = meshPatchAxis(diagonal, offDiagonal);
        reduceFittedMeshContacts(directions, 0.5f * delta, radius, 2.0f * voxel, axis, p.a, lane, width, out, normals);
        // Two shells can meet on opposed walls and on an end face without a
        // solid shaft inside either one. Retain the balanced wall reactions
        // and the independent moment arms of the surface contact patches.
        if (opposed && !enclosed && MESH_PATCH_CAPACITY > MAX_CONTACTS) {
            MeshSurfacePatch patches;
            patches.count = 0;
            float3 patchNormals[MESH_PATCH_CAPACITY];
            reduceMeshPatchHull(bins, p, a, b, samples, distances, voxel, lane, width, patches, patchNormals);
            if (lane == 0u) {
                for (int j = 0; j < patches.count && out.count < MESH_PATCH_CAPACITY; ++j) {
                    const NPContact w = patches.contacts[j];
                    bool duplicate = false;
                    for (int k = 0; k < out.count && !duplicate; ++k) {
                        const NPContact previous = out.contacts[k];
                        const float3 difference = .5f * ((previous.xA - w.xA) + (previous.xB - w.xB));
                        duplicate = previous.feature == w.feature ||
                            (dot(patchNormals[j], normals[k]) > .99f && length_squared(difference) < voxel * voxel);
                    }
                    if (!duplicate) {
                        normals[out.count] = patchNormals[j];
                        out.contacts[out.count++] = w;
                    }
                }
            }
        }
    } else {
        mergeMeshWitnesses(witnesses, clusterSize2, p.a, lane, width, out, normals);
    }
    return false;
}
