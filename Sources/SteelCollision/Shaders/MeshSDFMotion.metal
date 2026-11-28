// A planar exterior region is an exact finite support when it contains the
// swept projection of the entire opposing mesh. The boundary parity accounts
// for holes and disconnected regions on the same supporting plane.
inline bool meshExteriorFaceContacts(thread const MeshSDFPair& pair, thread const MeshSDFMotion& motion,
                                     float reach, device const MeshSDFCollider* fields,
                                     device const float4* samples, uint lane, uint width,
                                     thread MeshSurfacePatch& contacts, thread float3* normals) {
    for (uint side = 0; side < 2u; ++side) {
        const NPCShape mesh = side ? pair.b : pair.a, support = side ? pair.a : pair.b;
        const MeshSDFCollider field = fields[support.collider];
        if (!field.exteriorFaceMask) continue;
        const float4 inverse = q_conj(support.rotation);
        const float3 center = q_rotate(inverse, mesh.center - support.center);
        const float3 extent = .5f * support.dimensions.xyz;
        const float3 outside = abs(center) - extent;
        const uint axis = outside.x > max(outside.y, outside.z) ? 0u : (outside.y > outside.z ? 1u : 2u);
        const uint mask = 1u << (2u * axis + uint(center[axis] >= 0.f));
        if (!(field.exteriorFaceMask & mask) || outside[axis] < 0.f || outside[axis] > mesh.dimensions.w + reach) continue;
        const uint u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
        const float3 shift = q_rotate(inverse, motion.shift[side] - motion.shift[1u - side]);
        const float span = length(center) + length(shift) + mesh.dimensions.w;
        const float spin = length(motion.spin[1u - side]);
        const float tolerance = max(1.e-7f, 16.f * FLT_EPSILON * span);
        // Larger curved paths still require continuous field queries. The
        // linear contact Jacobian bounds both endpoint positions to tolerance.
        const float angle = length(motion.spin[side]) + spin;
        if (.5f * span * angle * angle + spin * length(shift) > tolerance) continue;
        const float2 halfShift = .5f * float2(shift[u], shift[v]);
        const float2 middle = float2(center[u], center[v]) + halfShift;
        const float radius = mesh.dimensions.w + length(halfShift) + spin * span + tolerance;
        if (any(abs(middle) + radius >= float2(extent[u], extent[v]))) continue;
        uint crossings = 0;
        bool touchesEdge = false;
        for (uint j = lane; j < field.edgeRange.y; j += width) {
            const uint address = field.edgeRange.x + 2u * j;
            const float4 p = samples[address];
            if (!(as_type<uint>(p.w) & mask)) continue;
            const float3 q = samples[address + 1u].xyz;
            const float2 a(p[u], p[v]), b(q[u], q[v]), d = b - a, r = middle - a;
            const float t = clamp(dot(r, d) / max(length_squared(d), 1.e-30f), 0.f, 1.f);
            touchesEdge |= length_squared(r - t * d) <= radius * radius;
            if ((a.y > middle.y) != (b.y > middle.y))
                crossings += uint(a.x + r.y * d.x / d.y > middle.x);
        }
        if (simd_any(touchesEdge) || !(simd_sum(crossings) & 1u)) continue;
        float3 face = 0.f;
        face[axis] = copysign(1.f, center[axis]);
        const float3 normal = q_rotate(support.rotation, face);
        const float3 origin = support.center + extent[axis] * normal;
        const MeshSDFCollider meshField = fields[mesh.collider];
        const float3 localNormal = q_rotate(q_conj(mesh.rotation), normal);
        const float offset = dot(normal, mesh.center - origin);
        const float boundsGap = offset - dot(abs(localNormal), .5f * mesh.dimensions.xyz);
        if (boundsGap < -tolerance &&
            meshPlaneSupport(localNormal, offset, meshField.sampleRange.zw, samples, lane, width).gap < -tolerance)
            continue;
        contacts.count = 0;
        contacts.normalBA = float3(0);
        meshPlanarSupportContacts(mesh, origin, normal, side != 0u, reach, meshField, samples, lane, width, contacts, normals);
        if (simd_broadcast_first(contacts.count) == 0) continue;
        if (lane == 0u) {
            for (int i = 0; i < contacts.count; ++i) {
                const uint feature = contacts.contacts[i].feature;
                const uint id = (feature & 0x1fffffffu) ^ (mask * 0x9e3779b1u);
                contacts.contacts[i].feature = (feature & (1u << 29u) ? (1u << 31u) : 0u)
                                               | (1u << 30u) | (side << 29u) | (id & 0x1fffffffu);
            }
        }
        return true;
    }
    return false;
}

inline float meshCurveValue(float4 control, float t) {
    const float3 a = mix(control.xyz, control.yzw, t);
    const float2 b = mix(a.xy, a.yz, t);
    return mix(b.x, b.y, t);
}

// Clip to the sampled grid, then traverse the intersected cells. The field
// along a line is a cubic inside each trilinear cell. Its Bernstein bounds
// reject clear cells. Critical points partition the rest into monotone
// intervals, including a crossing whose two endpoints are both outside.
inline float meshSweepFirstHit(
    float3 start, float3 displacement, MeshSDFCollider field, device const float* distances, float threshold) {
    const float3 initial = (start - field.originVoxel.xyz) / field.originVoxel.w;
    const float3 velocity = displacement / field.originVoxel.w;
    const int3 hi = int3(field.dimensionsOffset.xyz) - 1;
    float entry = 0.f, exit = 1.f;
    for (uint j = 0; j < 3; ++j) {
        if (abs(velocity[j]) < 1.e-12f) {
            if (initial[j] < 0.f || initial[j] > float(hi[j]))
                return FLT_MAX;
        } else {
            const float u = -initial[j] / velocity[j], w = (float(hi[j]) - initial[j]) / velocity[j];
            entry = max(entry, min(u, w));
            exit = min(exit, max(u, w));
        }
    }
    if (entry > exit)
        return FLT_MAX;
    const float3 a = clamp(initial + entry * velocity, 0.f, float3(hi));
    const float3 v = clamp(initial + exit * velocity, 0.f, float3(hi)) - a;
    int3 cell = min(int3(floor(a)), hi - 1);
    const int3 direction = select(int3(-1), int3(1), v >= 0.f);
    const float3 inv = 1.f / select(float3(1), v, abs(v) > 1e-12f);
    const float3 stride = select(float3(FLT_MAX), abs(inv), abs(v) > 1e-12f);
    float3 crossing = select(float3(FLT_MAX), (float3(cell + max(direction, int3(0))) - a) * inv, abs(v) > 1e-12f);
    float t = 0.f;
    for (uint k = 0; k < uint(hi.x + hi.y + hi.z + 3); ++k) {
        if (any(cell < 0) || any(cell >= hi))
            break;
        const float end = min(1.f, min(crossing.x, min(crossing.y, crossing.z)));
        const float3 f0 = clamp(a + t * v - float3(cell), 0.f, 1.f);
        const float3 f1 = clamp(a + end * v - float3(cell), 0.f, 1.f);
        const uint y = field.dimensionsOffset.x, z = y * field.dimensionsOffset.y;
        const uint index = field.dimensionsOffset.w + cell.x + cell.y * y + cell.z * z;
        const float4 lo(distances[index], distances[index + 1], distances[index + y], distances[index + y + 1]);
        const float4 up(distances[index + z], distances[index + z + 1], distances[index + z + y],
                        distances[index + z + y + 1]);
        float ctl[4];
        for (uint j = 0; j < 2; ++j) {
            const float3 f = j ? f1 : f0;
            const float4 h = mix(lo, up, f.z);
            const float2 ys = mix(h.xz, h.yw, f.x);
            const float value = mix(ys.x, ys.y, f.y);
            const float4 dz = up - lo;
            const float2 zy = mix(dz.xz, dz.yw, f.x);
            const float3 gradient(mix(h.y - h.x, h.w - h.z, f.y), ys.y - ys.x, mix(zy.x, zy.y, f.y));
            ctl[3 * j] = value;
            ctl[1 + j] = value + (j ? -1.f : 1.f) * dot(gradient, f1 - f0) / 3.f;
        }
        if (min(min(ctl[0], ctl[1]), min(ctl[2], ctl[3])) <= threshold) {
            if (ctl[0] <= threshold)
                return mix(entry, exit, t);
            const float4 control(ctl[0], ctl[1], ctl[2], ctl[3]);
            const float3 derivative = control.yzw - control.xyz;
            const float A = derivative.x - 2.f * derivative.y + derivative.z;
            const float B = 2.f * (derivative.y - derivative.x);
            const float C = derivative.x;
            float2 critical(1.f);
            if (abs(A) > 1.e-12f) {
                const float disc = B * B - 4.f * A * C;
                if (disc >= 0.f) {
                    const float root = -.5f * (B + copysign(sqrt(disc), B));
                    if (root != 0.f)
                        critical = float2(root / A, C / root);
                }
            } else if (abs(B) > 1.e-12f) {
                critical.x = -C / B;
            }
            critical = clamp(critical, 0.f, 1.f);
            const float3 stops(min(critical.x, critical.y), max(critical.x, critical.y), 1.f);
            float left = 0.f;
            for (uint n = 0; n < 3; ++n) {
                float right = stops[n];
                if (meshCurveValue(control, right) <= threshold) {
                    for (uint j = 0; j < 12; ++j) {
                        const float middle = .5f * (left + right);
                        if (meshCurveValue(control, middle) > threshold)
                            left = middle;
                        else
                            right = middle;
                    }
                    return mix(entry, exit, mix(t, end, right));
                }
                left = right;
            }
        }
        if (end >= 1.f)
            break;
        const bool3 next = crossing <= end;
        cell += select(int3(0), direction, next);
        crossing = select(crossing, crossing + stride, next);
        t = end;
    }
    return FLT_MAX;
}

// At a rim the nearest point can change from an edge to a wall during one
// step. The initial tangent plane alone can stop a body that clears both.
// For a separated pair, find the first crossing in either field. Generate
// the manifold there and bring both material witnesses back to the current
// pose. If the whole sweep clears, use the tangent at the end of free motion.
// A tilted face can strike on one edge and reach the opposite edge in
// the same substep. Store first crossings of material samples with distinct
// moment arms so that the impulse can balance both force and torque.
struct SweptMeshPatch {
    enum : uint { slots = 8u };
    MeshSDFWitness witnesses[slots];
    float times[slots], scores[slots];
    float3 incident, tangent, bitangent;

    SweptMeshPatch(thread const MeshSDFPair& pair, thread const MeshSDFMotion& motion) {
        const float3 relative = q_rotate(q_conj(pair.a.rotation), motion.shift[1] - motion.shift[0]);
        incident = length_squared(relative) > 1.e-15f ? normalize(relative) : float3(0, 0, 1);
        const float3 ref = abs(incident.x) < .8f ? float3(1, 0, 0) : float3(0, 1, 0);
        tangent = normalize(cross(incident, ref));
        bitangent = cross(incident, tangent);
        for (uint k = 0; k < slots; ++k) {
            witnesses[k] = {float3(0), float3(0), FLT_MAX, UINT_MAX};
            times[k] = FLT_MAX;
            scores[k] = -FLT_MAX;
        }
    }

    void offer(MeshSDFWitness witness, float time) {
        const float3 moment = cross(witness.midpoint, witness.normal);
        const float2 coordinate(dot(moment, tangent), dot(moment, bitangent));
        for (uint k = 0; k < slots; ++k) {
            const float angle = float(k) * 1.0471975512f;
            const float score = k < 6u ? dot(coordinate, float2(cos(angle), sin(angle)))
                              : k == 6u ? -time : abs(dot(witness.normal, incident));
            if (score > scores[k]) {
                scores[k] = score;
                times[k] = time;
                witnesses[k] = witness;
            }
        }
    }

    void append(NPCShape reference, float latest, uint lane, uint width,
                thread MeshSurfacePatch& found, thread float3* normals) const {
        for (uint k = 0; k < slots; ++k) {
            const float score = times[k] <= latest ? scores[k] : -FLT_MAX;
            const float best = simd_max(score);
            if (best == -FLT_MAX) continue;
            const MeshSDFWitness chosen = selectMeshWitness(witnesses[k], score, best, lane, width);
            if (lane == 0u && found.count < MESH_PATCH_CAPACITY) {
                bool duplicate = false;
                const float3 normal = q_rotate(reference.rotation, chosen.normal);
                for (int j = 0; j < found.count; ++j)
                    duplicate |= found.contacts[j].feature == chosen.feature && dot(normals[j], normal) > .99f;
                if (!duplicate) emitMeshWitness(chosen, reference, found, normals);
            }
        }
    }
};

// One free trajectory may intersect multiple walls. Each reachable wall
// carries its own patch and its own initial material gaps.
struct SweptMeshFaces {
    enum : uint { slots = 24u };
    MeshSDFWitness point[slots];
    float scores[slots];
    SweptMeshFaces() {
        for (uint i = 0; i < 24u; ++i)
            scores[i] = -FLT_MAX;
    }
    void offer(MeshSDFWitness w) {
        const float3 n = w.normal, an = abs(n);
        uint axis = an.x >= max(an.y, an.z) ? 0u : (an.y >= an.z ? 1u : 2u);
        const uint base = 4u * (2u * axis + uint(n[axis] < 0.f));
        const uint u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
        for (uint j = 0; j < 4u; ++j) {
            const float score = (j & 1u ? -1.f : 1.f) * w.midpoint[u] + (j & 2u ? -1.f : 1.f) * w.midpoint[v];
            if (score > scores[base + j]) {
                scores[base + j] = score;
                point[base + j] = w;
            }
        }
    }
    void merge(NPCShape origin,
               float margin,
               uint lane,
               uint width,
               thread MeshSurfacePatch& found,
               thread float3* normals) const {
        MeshSurfacePatch previous;
        float3 previousNormals[MESH_PATCH_CAPACITY];
        if (!lane) {
            previous = found;
            found.count = 0;
            for (int i = 0; i < previous.count; ++i) {
                previousNormals[i] = normals[i];
                NPContact p = previous.contacts[i];
                if (dot(normals[i], p.xB - p.xA) <= margin) {
                    normals[found.count] = previousNormals[i];
                    found.contacts[found.count++] = p;
                }
            }
        }
        for (uint j = 0; j < 4u; ++j) {
            for (uint b = 0; b < 6u; ++b) {
                const uint i = 4u * b + j;
                const float best = simd_max(scores[i]);
                if (best == -FLT_MAX)
                    continue;
                const auto w = selectMeshWitness(point[i], scores[i], best, lane, width);
                if (!lane && found.count < MESH_PATCH_CAPACITY) {
                    bool exists = false;
                    for (int k = 0; k < found.count; ++k)
                        exists |= found.contacts[k].feature == w.feature
                                  && dot(normals[k], q_rotate(origin.rotation, w.normal)) > .99f;
                    if (!exists)
                        emitMeshWitness(w, origin, found, normals);
                }
            }
        }
        if (!lane) {
            for (int i = 0; i < previous.count && found.count < MESH_PATCH_CAPACITY; ++i) {
                bool exists = false;
                for (int k = 0; k < found.count; ++k)
                    exists |= found.contacts[k].feature == previous.contacts[i].feature
                              && dot(normals[k], previousNormals[i]) > .99f;
                if (!exists) {
                    normals[found.count] = previousNormals[i];
                    found.contacts[found.count++] = previous.contacts[i];
                }
            }
        }
    }
};

inline NPCShape meshSweepPose(NPCShape shape, float3 shift, float3 spin, float fraction) {
    shape.center += fraction * shift;
    const float angle = length(spin);
    if (angle > 1.e-8f) {
        const float halfAngle = .5f * fraction * angle;
        shape.rotation = q_mul(float4(spin * (sin(halfAngle) / angle), cos(halfAngle)), shape.rotation);
    }
    return shape;
}

inline void restoreMeshAnchors(thread NPContact& point,
                               thread float3& normal,
                               thread const MeshSDFPair& start,
                               thread const MeshSDFPair& future) {
    const float4 backA = q_mul(start.a.rotation, q_conj(future.a.rotation));
    const float4 backB = q_mul(start.b.rotation, q_conj(future.b.rotation));
    normal = q_rotate((point.feature & (1u << 29u)) ? backA : backB, normal);
    point.xA = start.a.center + q_rotate(backA, point.xA - future.a.center);
    point.xB = start.b.center + q_rotate(backB, point.xB - future.b.center);
}

inline void
appendNewMeshContact(NPContact point, float3 normal, thread MeshSurfacePatch& contacts, thread float3* normals) {
    if (contacts.count == MESH_PATCH_CAPACITY)
        return;
    for (int j = 0; j < contacts.count; ++j) {
        if (contacts.contacts[j].feature == point.feature && dot(normals[j], normal) > .99f)
            return;
    }
    normals[contacts.count] = normal;
    contacts.contacts[contacts.count++] = point;
}

// Recover the primary tangent encountered by this material witness. Its nearest
// surface at the end pose can lie past a corner or across a thin wall.
inline bool restoreMeshCrossing(thread NPContact& w,
                                thread float3& normal,
                                thread const MeshSDFPair& start,
                                thread const MeshSDFPair& end,
                                float threshold,
                                device const MeshSDFCollider* fields,
                                device const float* distances) {
    const bool fromB = (w.feature & (1u << 29u)) != 0u;
    const NPCShape src = fromB ? start.b : start.a, dst = fromB ? start.a : start.b;
    const NPCShape srcEnd = fromB ? end.b : end.a, dstEnd = fromB ? end.a : end.b;
    const float3 endPoint = fromB ? w.xB : w.xA;
    const float3 source = q_rotate(q_conj(srcEnd.rotation), endPoint - srcEnd.center);
    const float3 startPoint = src.center + q_rotate(src.rotation, source);
    const float3 x = q_rotate(q_conj(dst.rotation), startPoint - dst.center);
    const float3 dx = q_rotate(q_conj(dstEnd.rotation), endPoint - dstEnd.center) - x;
    const MeshSDFCollider field = fields[dst.collider];
    const float t = meshSweepFirstHit(x, dx, field, distances, threshold);
    if (t <= 0.f || t > 1.f)
        return false;
    const float3 hit = x + t * dx;
    float h;
    float3 g;
    if (!sampleMeshSDF(hit, field, distances, h, g) || dot(dx, g) >= 0.f || length_squared(g) < 1.e-10f)
        return false;
    g = normalize(g);
    normal = (fromB ? 1.f : -1.f) * q_rotate(dst.rotation, g);
    const float3 anchor = dst.center + q_rotate(dst.rotation, hit - h * g);
    w.xA = fromB ? anchor : startPoint;
    w.xB = fromB ? startPoint : anchor;
    return true;
}

// A pair already touching one surface can reach a second surface in the same step.
// Keep its touching points, then add the end-pose constraints and any surface
// crossed completely during the step. Remaining slots carry separated contacts.
struct MeshProjectedEnd {
    MeshSDFMotion motion;
    uint ready;
    uint initialReady;
    MeshSurfacePatch initialPatch;
    float3 initialNormals[MESH_PATCH_CAPACITY];
};

inline bool sameMeshMotion(thread const MeshSDFMotion& a, thread const MeshSDFMotion& b) {
    return all(a.shift[0] == b.shift[0]) && all(a.shift[1] == b.shift[1])
        && all(a.spin[0] == b.spin[0]) && all(a.spin[1] == b.spin[1]);
}

inline void mergeSlidingMeshContacts(thread const MeshSDFPair& pair,
                                     MeshSDFMotion motion,
                                     uint projectedSupport,
                                     bool afterImpact,
                                     float margin,
                                     float uncertainty,
                                     float latestCrossing,
                                     device const MeshSDFCollider* fields,
                                     device const float* distances,
                                     device const float4* samples,
                                     uint lane,
                                     uint width,
                                     thread const SweptMeshPatch& crossings,
                                     thread MeshSurfacePatch& found,
                                     thread float3* normals) {
    MeshSurfacePatch previous;
    float3 previousNormals[MESH_PATCH_CAPACITY];
    if (lane == 0u) {
        previous = found;
        found.count = 0;
        for (int i = 0; i < previous.count; ++i) {
            const NPContact point = previous.contacts[i];
            previousNormals[i] = normals[i];
            if ((projectedSupport & (1u << uint(i))) || dot(previousNormals[i], point.xB - point.xA) <= margin) {
                normals[found.count] = previousNormals[i];
                found.contacts[found.count++] = point;
            }
        }
    }
    MeshSDFPair end{pair.a, pair.b, pair.hullA, pair.hullB};
    end.a = meshSweepPose(pair.a, motion.shift[0], motion.spin[0], 1.f);
    end.b = meshSweepPose(pair.b, motion.shift[1], motion.spin[1], 1.f);
    if (pair.projectedEnd && pair.projectedEnd->ready) {
        const MeshSDFMotion prepared = pair.projectedEnd->motion;
        if (sameMeshMotion(motion, prepared)) {
            end.fittedBins = pair.endBins;
            end.fittedTiles = pair.fittedTiles;
        }
    }
    if (pair.genericEndSurface && pair.projectedSweep && pair.projectedSweep->ready) {
        const MeshSDFMotion prepared = pair.projectedSweep->motion;
        if (sameMeshMotion(motion, prepared)) {
            end.surface[0] = pair.genericEndSurface;
            end.surface[1] = pair.genericEndSurface + fields[pair.a.collider].sampleRange.y;
        }
    }
    MeshSurfacePatch atEnd;
    float3 endNormals[MESH_PATCH_CAPACITY];
    npMeshSDFContacts(end, margin + uncertainty, samples, fields, distances, samples, lane, width, atEnd, endNormals, true);
    if (lane == 0u) {
        for (int i = 0; i < atEnd.count && found.count < MESH_PATCH_CAPACITY; ++i) {
            NPContact point = atEnd.contacts[i];
            float3 normal = endNormals[i];
            const float gap = dot(point.xB - point.xA, normal);
            if (gap > margin)
                continue;
            if (afterImpact) {
                if (gap + meshGapCorrection(point, gap, end, fields, distances) >= margin - uncertainty
                    || !restoreMeshCrossing(point, normal, pair, end, margin, fields, distances))
                    continue;
            } else {
                restoreMeshAnchors(point, normal, pair, end);
            }
            if (dot(point.xB - point.xA, normal) > margin)
                appendNewMeshContact(point, normal, found, normals);
        }
    }
    crossings.append(pair.a, latestCrossing, lane, width, found, normals);
    if (lane == 0u) {
        bool hasNewImpact = false;
        for (int k = 0; k < found.count; ++k) {
            bool present = false;
            for (int j = 0; j < previous.count; ++j)
                present |= found.contacts[k].feature == previous.contacts[j].feature;
            hasNewImpact |= !present;
        }
        if (!hasNewImpact) {
            found = previous;
            for (int i = 0; i < previous.count; ++i)
                normals[i] = previousNormals[i];
            return;
        }
        for (int i = 0; i < previous.count && found.count < MESH_PATCH_CAPACITY; ++i) {
            const NPContact point = previous.contacts[i];
            if (dot(previousNormals[i], point.xB - point.xA) > margin)
                appendNewMeshContact(point, previousNormals[i], found, normals);
        }
    }
}

// A secondary sweep for an already touching pair uses the motion left free
// by its current contacts. Project the relative displacement onto their
// nonclosing half-spaces. This only predicts the secondary sweep. The
// dynamics solver receives the original velocities and material anchors.
inline MeshSDFMotion slidingMeshMotion(thread const MeshSDFPair& pair,
                                       MeshSDFMotion motion,
                                       float margin,
                                       float spacing,
                                       uint lane,
                                       thread const MeshSurfacePatch& found,
                                       thread const float3* normals,
                                       thread uint& projectedSupport) {
    float3 shiftA = 0.f, spinA = 0.f, shiftB = 0.f, spinB = 0.f;
    if (lane == 0u && found.count > 0) {
        float3 origin = 0.f;
        for (int k = 0; k < found.count; ++k)
            origin += .5f * (found.contacts[k].xA + found.contacts[k].xB);
        origin /= float(found.count);
        float radius = spacing;
        float3 moment[MESH_PATCH_CAPACITY];
        float allowance[MESH_PATCH_CAPACITY], multipliers[MESH_PATCH_CAPACITY] = {};
        for (int k = 0; k < found.count; ++k) {
            const NPContact w = found.contacts[k];
            moment[k] = .5f * (w.xA + w.xB) - origin;
            radius = max(radius, length(moment[k]));
            allowance[k] = max(0.f, dot(normals[k], w.xB - w.xA) - margin);
        }
        const float3 relativeSpin = motion.spin[1] - motion.spin[0];
        const float3 initialTranslation = motion.shift[1] + cross(motion.spin[1], origin - pair.b.center)
                                          - motion.shift[0] - cross(motion.spin[0], origin - pair.a.center);
        float3 translation = initialTranslation, angular = radius * relativeSpin;
        for (int k = 0; k < found.count; ++k)
            moment[k] = cross(moment[k], normals[k]) / radius;
        // Each dual update projects one six-dimensional displacement constraint.
        for (uint pass = 0; pass < 8u; ++pass) {
            float change = 0.f;
            for (int k = 0; k < found.count; ++k) {
                const float violation = dot(normals[k], translation) + dot(moment[k], angular) + allowance[k];
                const float next = max(0.f, multipliers[k] - violation / (1.f + length_squared(moment[k])));
                const float delta = next - multipliers[k];
                multipliers[k] = next;
                translation += delta * normals[k];
                angular += delta * moment[k];
                change = max(change, abs(delta));
            }
            if (change < 16.f * FLT_EPSILON * radius)
                break;
        }
        // The forecast assumes these unilateral constraints. The final
        // manifold must include them, even when their initial gap is positive.
        for (int i = 0; i < found.count; ++i)
            if (multipliers[i] > 0.f)
                projectedSupport |= 1u << uint(i);
        const float travelA = length(motion.shift[0]) + length(motion.spin[0]) * pair.a.dimensions.w;
        const float travelB = length(motion.shift[1]) + length(motion.spin[1]) * pair.b.dimensions.w;
        const float weightB = travelB / max(1.e-15f, travelA + travelB);
        const float3 spin = angular / radius - relativeSpin;
        spinA = -(1.f - weightB) * spin;
        spinB = weightB * spin;
        shiftA = -(1.f - weightB) * (translation - initialTranslation) + cross(spinA, pair.a.center - origin);
        shiftB = weightB * (translation - initialTranslation) + cross(spinB, pair.b.center - origin);
    }
    motion.shift[0] += simd_broadcast_first(shiftA);
    motion.shift[1] += simd_broadcast_first(shiftB);
    motion.spin[0] += simd_broadcast_first(spinA);
    motion.spin[1] += simd_broadcast_first(spinB);
    return motion;
}

// A wall impact changes the motion of a free body. A second corner can
// become load-bearing even if its original free path never closes its gap.
// For each local plane represented by the sweep, retain the lower convex
// boundary of the opposing material over the finite area of that plane.
inline void completeSweptFlatPatches(thread const MeshSDFPair& pair,
                                     thread const MeshSDFMotion& motion,
                                     bool redirected,
                                     float margin,
                                     float reach,
                                     device const MeshSDFCollider* fields,
                                     device const float* distances,
                                     device const float4* samples,
                                     uint lane,
                                     uint width,
                                     thread MeshSurfacePatch& found,
                                     thread float3* normals) {
    const float spacing = min(fields[pair.a.collider].originVoxel.w, fields[pair.b.collider].originVoxel.w);
    uint activeSupport = 0u;
    const MeshSDFMotion admissible =
        redirected ? slidingMeshMotion(pair, motion, margin, spacing, lane, found, normals, activeSupport) : motion;
    MeshSurfacePatch previous, planes;
    planes.count = 0;
    float3 saved[MESH_PATCH_CAPACITY], newNormals[MESH_PATCH_CAPACITY], used[6];
    uint usedCount = 0u;
    if (!lane) {
        previous = found;
        for (int j = 0; j < found.count; ++j)
            saved[j] = normals[j];
    }
    const int count = simd_broadcast_first(found.count);
    for (int i = 0; i < count && usedCount < 6u; ++i) {
        const float3 normal = simd_broadcast_first(normals[i]);
        // Either shape can provide the plane, including the shape which supplied
        // the source sample in the original two-sided field query.
        for (uint side = 0u; side < 2u && usedCount < 6u; ++side) {
            const NPCShape src = side ? pair.b : pair.a, dst = side ? pair.a : pair.b;
            const float3 out = side ? normal : -normal;
            const float3 anchor = simd_broadcast_first(side ? found.contacts[i].xA : found.contacts[i].xB);
            const MeshSDFCollider field = fields[dst.collider];
            const float voxel = field.originVoxel.w;
            const float3 n = q_rotate(q_conj(dst.rotation), out);
            const float3 t = normalize(cross(n, abs(n.x) < .8f ? float3(1, 0, 0) : float3(0, 1, 0))), b = cross(n, t);
            const float3 origin = q_rotate(q_conj(dst.rotation), anchor - dst.center);
            bool seen = false;
            for (uint j = 0; j < usedCount; ++j)
                seen |= dot(used[j], normal) > .9999f;
            if (seen)
                continue;
            bool flat = true;
            for (uint j = 0; j < 5u; ++j) {
                float g;
                float3 nn;
                const float3 delta = j == 0u ? float3(0) : (j == 1u ? t : (j == 2u ? -t : (j == 3u ? b : -b)));
                if (!sampleMeshSDF(origin + delta * voxel, field, distances, g, nn) || abs(g) > .03f * voxel
                    || dot(nn, n) < .99f)
                    flat = false;
            }
            if (!flat)
                continue;
            const MeshSDFCollider sf = fields[src.collider];
            // Four tangent directions span the patch. Including the height in each
            // score selects the lower surface at a shared projected corner.
            MeshSDFWitness extrema[4];
            float scores[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
            bool needsSupport = !redirected;
            for (uint j = lane; j < sf.sampleRange.y; j += width) {
                const float4 data = samples[sf.sampleRange.x + j];
                const float3 p = src.center + q_rotate(src.rotation, data.xyz);
                const float gap = dot(out, p - anchor);
                if (gap > reach || gap < -voxel)
                    continue;
                const float3 shift = motion.relative(side, p, src, dst);
                const float closing = -dot(out, shift);

                const float3 foot = q_rotate(q_conj(dst.rotation), p - gap * out - dst.center);
                float g;
                float3 grad;
                if (!sampleMeshSDF(foot, field, distances, g, grad) || abs(g) > .04f * voxel || dot(grad, n) < .98f)
                    continue;
                const float3 end =
                    foot
                    + q_rotate(q_conj(dst.rotation), (closing > 0.f ? clamp((gap - margin) / closing, 0.f, 1.f) : 1.f)
                                                         * (shift + closing * out));
                if (!sampleMeshSDF(end, field, distances, g, grad) || g > .04f * voxel)
                    continue;
                if (!meshMaterialFacesContact(src, sf, data.xyz, -q_rotate(q_conj(src.rotation), out), distances))
                    continue;
                // Add another plane footprint only when its opposing material
                // would cross it along the motion permitted by the retained rows.
                const float projectedGap = gap + dot(out, admissible.relative(side, p, src, dst));
                needsSupport |= gap > margin && projectedGap < margin - 32.f * FLT_EPSILON * src.dimensions.w;
                const MeshSDFWitness w = {q_rotate(q_conj(pair.a.rotation), p - .5f * gap * out - pair.a.center),
                                          q_rotate(q_conj(pair.a.rotation), normal), gap,
                                          as_type<uint>(data.w) | (side << 29u)};
                for (uint k = 0; k < 4u; ++k) {
                    const float score = dot(foot - origin, t * (k & 1u ? -1.f : 1.f) + b * (k & 2u ? -1.f : 1.f)) - gap;
                    if (score > scores[k]) {
                        scores[k] = score;
                        extrema[k] = w;
                    }
                }
            }
            if (!simd_any(needsSupport))
                continue;
            bool got = false;
            for (uint k = 0; k < 4u; ++k) {
                const float best = simd_max(scores[k]);
                if (best == -FLT_MAX)
                    continue;
                got = true;
                auto w = selectMeshWitness(extrema[k], scores[k], best, lane, width);
                if (!lane && planes.count < MESH_PATCH_CAPACITY) {
                    bool duplicate = false;
                    for (int x = 0; x < planes.count; ++x)
                        duplicate |= planes.contacts[x].feature == w.feature && dot(newNormals[x], normal) > .99f;
                    if (!duplicate)
                        emitMeshWitness(w, pair.a, planes, newNormals);
                }
            }
            if (got)
                used[usedCount++] = normal;
        }
    }
    if (!lane && planes.count) {
        found.count = 0;
        // When the union does not fit, protect current material contacts
        // before admitting speculative planes.
        if (planes.count + previous.count > MESH_PATCH_CAPACITY) {
            for (int j = 0; j < previous.count; ++j) {
                const auto p = previous.contacts[j];
                if (dot(saved[j], p.xB - p.xA) <= margin)
                    appendNewMeshContact(p, saved[j], found, normals);
            }
        }
        for (int j = 0; j < planes.count; ++j)
            appendNewMeshContact(planes.contacts[j], newNormals[j], found, normals);
        for (int j = 0; j < previous.count; ++j)
            appendNewMeshContact(previous.contacts[j], saved[j], found, normals);
    }
}

// Distance uncertainty from expressing a curved material path as a line in
// the other body's frame. A trilinear signed distance has gradient norm <= sqrt(3).
inline float meshSweepFieldUncertainty(float radius, float span, float travel, float sourceAngle, float targetAngle) {
    const float curvature = .5f * (radius * sourceAngle * sourceAngle + (span + radius) * targetAngle * targetAngle)
                            + (travel + radius * sourceAngle) * targetAngle;
    return 2.e-6f + 1.733f * curvature;
}

// Each tile owns contiguous sample blocks. Publishing the lane's winners
// lets the consumer retain the direct scan's tie order within that lane.
struct MeshSweepEntry {
    MeshSDFCachedWitness witness;
    float time, score;
};
struct MeshSweepTile {
    float hit, uncertainty;
    uint valid;
    MeshSweepEntry entries[SweptMeshPatch::slots * 32u];
};
struct MeshSweepFaceTile {
    MeshSweepEntry entries[SweptMeshFaces::slots * 32u];
};

inline bool scanSweptMeshSide(thread const MeshSDFPair& pair, thread const MeshSDFMotion& motion,
                             bool fitted, bool alreadyTouching, float margin, float reach,
                             MeshSDFCollider a, MeshSDFCollider b, device const float* distances,
                             device const float4* samples, uint side, uint lane, uint width,
                             uint tile, uint tiles, thread SweptMeshPatch& patch, thread SweptMeshFaces& faces,
                             thread float& hit, thread float& uncertainty) {
    const float span = length(pair.b.center - pair.a.center);
    const float relativeTravel = length(motion.shift[1] - motion.shift[0]);
    const float angleFrom = length(motion.spin[side]), angleTo = length(motion.spin[1u - side]);
    const NPCShape source = side ? pair.b : pair.a;
    const float radius = source.dimensions.w;
    const float speedBound = relativeTravel + radius * angleFrom + (span + radius) * angleTo;
    const float bound = margin + meshSweepFieldUncertainty(radius, span, relativeTravel, angleFrom, angleTo);
    const NPCShape target = side ? pair.a : pair.b;
    const MeshSDFCollider targetField = side ? a : b;
    const float3 padding = -targetField.originVoxel.xyz - 0.5f * target.dimensions.xyz;
    if (bound >= min(padding.x, min(padding.y, padding.z)))
        return false;
    uncertainty = max(uncertainty, bound - margin);
    MeshPairSampleQuery scan(pair, a, b, side, max(reach, bound + 1.733f * speedBound), samples, samples);
    scan.targetHalf += speedBound;
    if (tiles > 1u) scan.restrictToTile(tile, tiles);
    uint index;
    while (scan.next(lane, width, samples, index)) {
        if (index >= scan.range.y)
            continue;
        const float3 sample = scan.points[scan.range.x + index].xyz;
        const float3 point = scan.source.center + q_rotate(scan.source.rotation, sample);
        const float3 step = motion.relative(side, point, scan.source, scan.target);
        const float3 local = scan.offset + q_rotate(scan.rotation, sample);
        float gap;
        float3 gradient;
        const bool inGrid = sampleMeshSDF(local, targetField, distances, gap, gradient);
        if (inGrid && gap > bound + 1.733f * length(step))
            continue;
        const float3 path = q_rotate(q_conj(scan.target.rotation), step);
        // A witness initially within the trajectory-error band may still
        // have positive physical clearance. Its zero-time conservative
        // bound must not hide a later crossing by another material point.
        const float threshold = !alreadyTouching && inGrid && gap > margin && gap <= bound ? margin : bound;
        const float time = meshSweepFirstHit(local, path, targetField, distances, threshold);
        if (time <= 0.f || time > 1.f) continue;
        const float3 at = local + time * path;
        if (!sampleMeshSDF(at, targetField, distances, gap, gradient) || length_squared(gradient) < 1.e-10f)
            continue;
        const float3 unit = normalize(gradient), outward = q_rotate(scan.target.rotation, unit);
        if (dot(step, outward) >= 0.f) continue;
        // Transform both material anchors back to the beginning of the
        // interval. The speculative row keeps their actual initial gap.
        const float3 anchor = scan.target.center + q_rotate(scan.target.rotation, at - gap * unit);
        const float initialGap = dot(outward, point - anchor);
        if (initialGap <= margin) continue;
        if (!alreadyTouching) hit = min(hit, time);
        const float3 mid = .5f * ((point - pair.a.center) + (anchor - pair.a.center));
        const float3 normal = side ? outward : -outward;
        const uint feature = as_type<uint>(scan.points[scan.range.x + index].w) | (side << 29u);
        if (!alreadyTouching && !fitted) {
            float endGap;
            float3 endGradient;
            // A target first reached at an edge can deflect the trajectory.
            // Include its later face only if the original path enters material.
            if (sampleMeshSDF(local + path, targetField, distances, endGap, endGradient)
                && endGap < margin - uncertainty
                && meshMaterialFacesContact(source, scan.sourceField, sample,
                                            -q_rotate(q_conj(source.rotation), outward), distances)) {
                faces.offer({q_rotate(q_conj(pair.a.rotation), mid), q_rotate(q_conj(pair.a.rotation), normal),
                             initialGap, feature});
            }
        }
        if (alreadyTouching) {
            // The end-pose manifold represents persistent penetration. A
            // curved entrance tangent can otherwise jam a sliding wall.
            // A point travelling along its own face does not expose new
            // material. Casting it through a resting counterface would
            // produce a false impact at every sample along that face.
            const MeshSDFCollider sourceField = side ? b : a;
            const float3 localStep = q_rotate(q_conj(source.rotation), step);
            if (length_squared(localStep) < 1.e-15f) continue;
            float sourceGap, aheadGap;
            float3 unused;
            const float3 ahead = sample + sourceField.originVoxel.w * normalize(localStep);
            if (sampleMeshSDF(sample, sourceField, distances, sourceGap, unused)
                && sampleMeshSDF(ahead, sourceField, distances, aheadGap, unused)
                && aheadGap - sourceGap <= 32.f * FLT_EPSILON * source.dimensions.w) continue;
            float endGap;
            float3 endGradient;
            if (sampleMeshSDF(local + path, targetField, distances, endGap, endGradient)
                && endGap <= margin + uncertainty) continue;
            hit = min(hit, time);
        }
        patch.offer({q_rotate(q_conj(pair.a.rotation), mid), q_rotate(q_conj(pair.a.rotation), normal),
                     initialGap, feature}, time);
    }
    return true;
}

inline void gatherIncidentSweep(thread const MeshSDFPair& pair, thread const MeshSDFMotion& motion,
                                float margin, float reach, MeshSDFCollider a, MeshSDFCollider b,
                                device const float* distances, device const float4* samples,
                                uint lane, uint width, uint tile, uint tiles, device MeshSweepTile* output,
                                device MeshSweepFaceTile* faceOutput, bool projected = false) {
    for (uint side = 0u; side < 2u; ++side) {
        SweptMeshPatch patch(pair, motion);
        SweptMeshFaces faces;
        float hit = FLT_MAX, uncertainty = 0.f;
        // Preserve the direct scan's running uncertainty for the second side.
        if ((faceOutput || projected) && side == 1u) {
            uncertainty = meshSweepFieldUncertainty(pair.a.dimensions.w, length(pair.b.center - pair.a.center),
                length(motion.shift[1] - motion.shift[0]), length(motion.spin[0]), length(motion.spin[1]));
            uncertainty = max(0.f, (margin + uncertainty) - margin);
        }
        const bool valid = scanSweptMeshSide(pair, motion, !faceOutput && !projected, projected, margin, reach, a, b, distances, samples,
                                            side, lane, width, tile, tiles, patch, faces, hit, uncertainty);
        device MeshSweepTile& result = output[side * tiles + tile];
        const float tileHit = simd_min(hit);
        if (lane == 0u) {
            result.valid = valid;
            result.hit = tileHit;
            result.uncertainty = uncertainty;
        }
        for (uint k = 0u; k < SweptMeshPatch::slots; ++k) {
            const auto w = patch.witnesses[k];
            result.entries[k * width + lane] =
                {{packed_float3(w.midpoint), w.gap, packed_float3(w.normal), w.feature}, patch.times[k], patch.scores[k]};
        }
        if (faceOutput) {
            device auto* entries = faceOutput[side * tiles + tile].entries;
            for (uint k = 0u; k < SweptMeshFaces::slots; ++k) {
                const float score = faces.scores[k];
                const MeshSDFWitness w = score == -FLT_MAX ? MeshSDFWitness{} : faces.point[k];
                entries[k * width + lane] = {{packed_float3(w.midpoint), w.gap, packed_float3(w.normal), w.feature},
                                              0.f, score};
            }
        }
    }
}

inline bool mergeIncidentSweep(device const MeshSweepTile* tiles, device const MeshSweepFaceTile* faceTiles,
                               uint count, uint lane, uint width, thread SweptMeshPatch& patch,
                               thread SweptMeshFaces& faces, thread float& hit, thread float& uncertainty) {
    for (uint tile = 0u; tile < 2u * count; ++tile) {
        device const MeshSweepTile& work = tiles[tile];
        if (work.valid == 0u) return false;
        hit = min(hit, work.hit);
        uncertainty = max(uncertainty, work.uncertainty);
        for (uint k = 0u; k < SweptMeshPatch::slots; ++k) {
            const auto candidate = work.entries[k * width + lane];
            if (candidate.score <= patch.scores[k]) continue;
            const auto w = candidate.witness;
            patch.witnesses[k] = {float3(w.midpoint), float3(w.normal), w.gap, w.feature};
            patch.times[k] = candidate.time;
            patch.scores[k] = candidate.score;
        }
        if (faceTiles) {
            for (uint k = 0u; k < SweptMeshFaces::slots; ++k) {
                const auto candidate = faceTiles[tile].entries[k * width + lane];
                if (candidate.score <= faces.scores[k]) continue;
                const auto w = candidate.witness;
                faces.point[k] = {float3(w.midpoint), float3(w.normal), w.gap, w.feature};
                faces.scores[k] = candidate.score;
            }
        }
    }
    return true;
}

inline MeshSDFMotion projectMeshSlide(thread const MeshSDFPair& pair, MeshSDFMotion motion, bool fitted,
                                      float margin, float spacing, device const MeshSDFCollider* fields,
                                      device const float* distances, uint lane, thread MeshSurfacePatch& found,
                                      thread float3* normals, thread uint& projectedSupport) {
    // A tangent at the end of a finite wall can cross empty space. Verify
    // its material path before using that plane to redirect the pair.
    if (!lane && !fitted) {
        const float span = length(pair.b.center - pair.a.center);
        const float travel = length(motion.shift[1] - motion.shift[0]);
        int kept = 0;
        for (int i = 0; i < found.count; ++i) {
            const NPContact w = found.contacts[i];
            const float3 n = normals[i];
            const float gap = dot(n, w.xB - w.xA);
            const uint side = (w.feature >> 29u) & 1u;
            const NPCShape src = side ? pair.b : pair.a, dst = side ? pair.a : pair.b;
            const float3 point = side ? w.xB : w.xA, outward = side ? n : -n;
            const float3 step = motion.relative(side, point, src, dst);
            if (gap > margin && gap + dot(step, outward) < margin) {
                const MeshSDFCollider field = fields[dst.collider];
                const float bound = margin + meshSweepFieldUncertainty(src.dimensions.w, span, travel,
                    length(motion.spin[side]), length(motion.spin[1u - side]));
                const float3 padding = -field.originVoxel.xyz - .5f * dst.dimensions.xyz;
                const float4 inverse = q_conj(dst.rotation);
                if (all(padding > bound) && meshSweepFirstHit(q_rotate(inverse, point - dst.center),
                    q_rotate(inverse, step), field, distances, bound) > 1.f) continue;
            }
            found.contacts[kept] = w;
            normals[kept++] = n;
        }
        found.count = kept;
    }
    return slidingMeshMotion(pair, motion, margin, spacing, lane, found, normals, projectedSupport);
}

inline bool projectMeshEnd(thread const MeshSDFPair& pair, thread MeshSDFMotion& motion, bool fitted,
                                 float margin, float spacing, device const MeshSDFCollider* fields, device const float* distances,
                          uint lane, thread MeshSurfacePatch& patch, thread float3* normals) {
    const float travel = length(motion.shift[1] - motion.shift[0])
        + length(motion.spin[0]) * pair.a.dimensions.w + length(motion.spin[1]) * pair.b.dimensions.w;
    if (travel <= spacing) return false;
    bool touching = false;
    if (lane == 0u) {
        for (int i = 0; i < patch.count; ++i)
            touching |= dot(normals[i], patch.contacts[i].xB - patch.contacts[i].xA) <= margin;
    }
    if (!simd_any(touching)) return false;
    uint projectedSupport = 0u;
    motion = projectMeshSlide(pair, motion, fitted, margin, spacing, fields, distances, lane, patch, normals, projectedSupport);
    const float slide = length(motion.shift[1] - motion.shift[0])
        + length(motion.spin[0]) * pair.a.dimensions.w + length(motion.spin[1]) * pair.b.dimensions.w;
    return slide > spacing;
}

inline float projectedMeshEndReach(thread const MeshSDFPair& pair, thread const MeshSDFMotion& motion, float margin) {
    const float span = length(pair.b.center - pair.a.center);
    const float travel = length(motion.shift[1] - motion.shift[0]);
    const float spinA = length(motion.spin[0]), spinB = length(motion.spin[1]);
    const float boundA = margin + meshSweepFieldUncertainty(pair.a.dimensions.w, span, travel, spinA, spinB);
    const float boundB = margin + meshSweepFieldUncertainty(pair.b.dimensions.w, span, travel, spinB, spinA);
    return margin + max(0.f, max(boundA - margin, boundB - margin));
}

inline void gatherSweptMeshContacts(thread const MeshSDFPair& pair, bool fitted,
                                    MeshSDFMotion motion,
                                    float margin,
                                    float reach,
                                    device const MeshSDFCollider* fields,
                                    device const float* distances,
                                    device const float4* samples,
                                    uint lane,
                                    uint width,
                                    thread MeshSurfacePatch& found,
                                    thread float3* normals) {
    uint projectedSupport = 0u;
    const float spacing = min(fields[pair.a.collider].originVoxel.w, fields[pair.b.collider].originVoxel.w);
    bool touching = false, crossing = false, redirected = false;
    if (lane == 0u) {
        float3 entering = float3(0.f);
        for (int i = 0; i < found.count; ++i) {
            const NPContact w = found.contacts[i];
            const float3 n = normals[i];
            const float gap = dot(n, w.xB - w.xA);
            const float3 step = motion.shift[1] - motion.shift[0] + cross(motion.spin[1], w.xB - pair.b.center)
                                - cross(motion.spin[0], w.xA - pair.a.center);
            const float closure = -dot(step, n);
            touching |= gap <= margin;
            crossing |= gap - closure <= margin;
            if (closure > spacing && closure > gap - margin) {
                redirected |=
                    gap <= margin || (length_squared(entering) > 0.f && length_squared(cross(n, entering)) > .25f);
                entering = n;
            }
        }
    }
    const bool alreadyTouching = simd_any(touching);
    const MeshSDFMotion incident = motion;
    const float freeTravel = length(motion.shift[1] - motion.shift[0]) + length(motion.spin[0]) * pair.a.dimensions.w
                             + length(motion.spin[1]) * pair.b.dimensions.w;
    if ((alreadyTouching || !simd_any(crossing)) && freeTravel <= spacing)
        return;
    // Predict a sliding pair along the displacement its current contacts allow.
    // A second surface can still acquire load if a wall redirects that displacement.
    const bool extendFootprint = alreadyTouching && !fitted && simd_any(redirected);
    if (alreadyTouching) {
        motion = projectMeshSlide(pair, motion, fitted, margin, spacing, fields, distances, lane, found,
                                  normals, projectedSupport);
        const float slide = length(motion.shift[1] - motion.shift[0]) + length(motion.spin[0]) * pair.a.dimensions.w
                            + length(motion.spin[1]) * pair.b.dimensions.w;
        if (slide <= spacing) {
            if (extendFootprint)
                completeSweptFlatPatches(pair, incident, true, margin, reach, fields, distances, samples, lane, width,
                                         found, normals);
            return;
        }
    }
    const float relativeTravel = length(motion.shift[1] - motion.shift[0]);
    SweptMeshPatch patch(pair, motion);
    SweptMeshFaces faces;
    float hit = FLT_MAX;
    float uncertainty = 0.f;
    const MeshSDFCollider a = fields[pair.a.collider], b = fields[pair.b.collider];
    const bool projected = pair.projectedSweep && pair.projectedSweep->ready;
    bool matchingProjection = false;
    if (projected && alreadyTouching && !fitted) {
        const MeshSDFMotion prepared = pair.projectedSweep->motion;
        matchingProjection = sameMeshMotion(motion, prepared);
    }
    if (pair.incidentSweep && (matchingProjection || (!projected && !alreadyTouching && fitted == (pair.incidentFaces == nullptr)))) {
        if (!mergeIncidentSweep(pair.incidentSweep, alreadyTouching ? nullptr : pair.incidentFaces, pair.workTiles,
                               lane, width, patch, faces, hit, uncertainty)) return;
    } else {
        for (uint side = 0u; side < 2u; ++side)
            if (!scanSweptMeshSide(pair, motion, fitted, alreadyTouching, margin, reach, a, b, distances, samples,
                                   side, lane, width, 0u, 1u, patch, faces, hit, uncertainty)) return;
    }
    hit = simd_min(hit);
    const float travel = relativeTravel + length(motion.spin[0]) * pair.a.dimensions.w
                       + length(motion.spin[1]) * pair.b.dimensions.w;
    const float cellDiagonal = 1.7320508f * max(a.originVoxel.w, b.originVoxel.w);
    const float latestCrossing = hit + cellDiagonal / max(travel, 1.e-9f);
    if (alreadyTouching) {
        mergeSlidingMeshContacts(pair, motion, projectedSupport, false, margin, uncertainty, latestCrossing, fields, distances,
                                 samples, lane, width, patch, found, normals);
        if (extendFootprint)
            completeSweptFlatPatches(pair, incident, true, margin, reach, fields, distances, samples, lane, width,
                                     found, normals);
        return;
    }
    if (hit <= 1.f) {
        MeshSDFPair impact{pair.a, pair.b, pair.hullA, pair.hullB};
        impact.a = meshSweepPose(pair.a, motion.shift[0], motion.spin[0], hit);
        impact.b = meshSweepPose(pair.b, motion.shift[1], motion.spin[1], hit);
        MeshSurfacePatch future;
        float3 nextNormals[MESH_PATCH_CAPACITY];
        npMeshSDFContacts(impact, margin + 2.f * uncertainty + 2.e-6f, samples, fields, distances, samples, lane, width,
                          future, nextNormals);
        if (!lane && future.count > 0) {
            found = future;
            for (int j = 0; j < found.count; ++j) {
                NPContact w = future.contacts[j];
                normals[j] = nextNormals[j];
                restoreMeshAnchors(w, normals[j], pair, impact);
                found.contacts[j] = w;
            }
        }
        // Restrict the footprint to first crossings within one grid-cell
        // diagonal of the initial impact along the relative trajectory.
        patch.append(pair.a, latestCrossing, lane, width, found, normals);
        // This manifold already balances the reactions of a fitted pair.
        // Keep its moment arms when restoring the first-impact witnesses.
        if (fitted)
            return;
        faces.merge(pair.a, margin, lane, width, found, normals);
        const MeshSDFMotion slide =
            slidingMeshMotion(pair, motion, margin, spacing, lane, found, normals, projectedSupport);
        if (simd_broadcast_first(projectedSupport) != 0u) {
            mergeSlidingMeshContacts(pair, slide, projectedSupport, true, margin, uncertainty, latestCrossing, fields,
                                     distances, samples, lane, width, patch, found, normals);
        }
        completeSweptFlatPatches(pair, motion, false, margin, reach, fields, distances, samples, lane, width, found,
                                 normals);
        return;
    }
    if (lane != 0u)
        return;
    for (int i = 0; i < found.count; ++i) {
        NPContact w = found.contacts[i];
        const uint side = (w.feature >> 29u) & 1u;
        const NPCShape source = side ? pair.b : pair.a, target = side ? pair.a : pair.b;
        const float3 point = side ? w.xB : w.xA, outward = side ? normals[i] : -normals[i];
        const float3 step = motion.relative(side, point, source, target);
        const float gap = dot(normals[i], w.xB - w.xA);
        if (dot(step, outward) >= 0.f || length(step) < gap - margin)
            continue;
        const MeshSDFCollider field = fields[target.collider];
        const float3 local = q_rotate(q_conj(target.rotation), point - target.center);
        const float3 path = q_rotate(q_conj(target.rotation), step);
        float endGap;
        float3 gradient, n = 0.f;
        const bool inside = sampleMeshSDF(local + path, field, distances, endGap, gradient);
        if (inside && length_squared(gradient) >= 1.e-8f)
            n = q_rotate(target.rotation, normalize(gradient));
        if (length_squared(n) == 0.f || endGap - dot(step, n) <= margin) {
            // The start tangent may cut a clear trajectory past a finite rim.
            // If the end tangent cannot represent this approach either, verify
            // the actual anchor path before removing its speculative plane.
            if (gap > margin && gap + dot(step, outward) < margin &&
                meshSweepFirstHit(local, path, field, distances, margin + uncertainty) > 1.f) {
                for (int j = i + 1; j < found.count; ++j) {
                    found.contacts[j - 1] = found.contacts[j];
                    normals[j - 1] = normals[j];
                }
                --found.count;
                --i;
            }
            continue;
        }
        // Keep both material witnesses at their current pose. The endpoint
        // tangent allows the measured clearance at the end of free motion.
        const float3 other = point + step - endGap * n;
        if (side)
            w.xA = other;
        else
            w.xB = other;
        found.contacts[i] = w;
        normals[i] = side ? n : -n;
    }
}

// A material vertex can constrain two independently oriented faces at a
// corner. Each constraint needs its own history entry. Assign the extra
// face information after selection, in the target's local frame.
inline void refineSeparatedMeshSweep(thread const MeshSDFPair& pair, bool fitted,
                                     MeshSDFMotion motion,
                                     float margin,
                                     float reach,
                                     device const MeshSDFCollider* fields,
                                     device const float* distances,
                                     device const float4* samples,
                                     uint lane,
                                     uint width,
                                     thread MeshSurfacePatch& contacts,
                                     thread float3* normals) {
    if (pair.a.kind != SHAPE_MESH_SDF || pair.b.kind != SHAPE_MESH_SDF)
        return;
    gatherSweptMeshContacts(pair, fitted, motion, margin, reach, fields, distances, samples, lane, width, contacts, normals);
    if (lane != 0u)
        return;
    uint original[MESH_PATCH_CAPACITY];
    for (int i = 0; i < contacts.count; ++i)
        original[i] = contacts.contacts[i].feature;
    for (int i = 0; i < contacts.count; ++i) {
        const uint feature = original[i];
        bool shared = false;
        for (int j = 0; j < contacts.count; ++j)
            shared |= i != j && original[j] == feature;
        if (!shared)
            continue;
        const bool fromB = (feature & (1u << 29u)) != 0u;
        const NPCShape target = fromB ? pair.a : pair.b;
        const float3 local = q_rotate(q_conj(target.rotation), fromB ? normals[i] : -normals[i]);
        const uint3 u = uint3(int3(rint(local * 127.f)) + 127);
        const uint direction = u.x | (u.y << 8u) | (u.z << 16u);
        uint id = feature ^ (direction * 0x9e3779b1u);
        id = (id ^ (id >> 16u)) * 0x85ebca6bu;
        const uint flags = 0x80000000u | (feature & 0x60000000u);
        uint face = (id ^ (id >> 13u)) & 0x1fffffffu;
        // Coincident normals can occur on distinct pieces of an edge. Keep all
        // emitted rows addressable even if the direction or its hash coincides.
        for (int attempt = 0; attempt < i; ++attempt) {
            bool taken = false;
            for (int j = 0; j < i; ++j)
                taken |= contacts.contacts[j].feature == (flags | face);
            if (!taken)
                break;
            face = (face + 1u) & 0x1fffffffu;
        }
        contacts.contacts[i].feature = flags | face;
    }
}

// One bounded contact list belongs to the entire SIMD group. Keep both
// material witnesses at float precision for the two contact exporters.
struct MeshContactRow {
    packed_float3 pointA, pointB, normal;
    uint feature;
};

struct MeshContactOutput {
    threadgroup MeshContactRow* rows;
    uint count;
    float3 normalBA;

    void appendBatch(MeshSDFWitness w, NPCShape reference) {
        const uint valid = uint(w.feature != UINT_MAX);
        const uint slot = count + simd_prefix_exclusive_sum(valid);
        if (valid && slot < MESH_MANIFOLD_CAPACITY) {
            const float3 point = reference.center + q_rotate(reference.rotation, w.midpoint);
            const float3 normal = q_rotate(reference.rotation, w.normal);
            const float3 halfDelta = .5f * w.gap * normal;
            rows[slot] = {packed_float3(point - halfDelta), packed_float3(point + halfDelta),
                          packed_float3(normal), w.feature};
        }
        count = min(uint(MESH_MANIFOLD_CAPACITY), count + simd_sum(valid));
    }
};

// Resolve duplicates while the tail of the output buffer is still scratch.
// Once each lane has its mask, the same space can hold the emitted rows.
inline uint meshUniqueEdgeTiles(thread const MeshEdgeSupports& edges, uint lane, uint width,
                                threadgroup MeshContactRow* rows) {
    constexpr uint capacity = 1024u;
    static_assert(meshEdgeSlots < capacity, "edge deduplication needs an empty slot");
    uint mask = 0u;
    if ((MESH_MANIFOLD_CAPACITY - MESH_PATCH_CAPACITY) * sizeof(MeshContactRow)
                  >= 2u * capacity * sizeof(uint)) {
        threadgroup atomic_uint* ids = reinterpret_cast<threadgroup atomic_uint*>(rows + MESH_PATCH_CAPACITY);
        threadgroup atomic_uint* first = ids + capacity;
        for (uint i = lane; i < capacity; i += width) {
            atomic_store_explicit(ids + i, UINT_MAX, memory_order_relaxed);
            atomic_store_explicit(first + i, UINT_MAX, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint slots[meshEdgeTiles];
        for (uint tile = 0; tile < meshEdgeTiles; ++tile) {
            slots[tile] = UINT_MAX;
            const uint id = edges.keys[tile];
            if (id == UINT_MAX) continue;
            uint slot = ((id ^ (id >> 16u)) * 0x9e3779b1u) >> 22u;
            while (true) {
                uint key = atomic_load_explicit(ids + slot, memory_order_relaxed);
                if (key == UINT_MAX && atomic_compare_exchange_weak_explicit(ids + slot, &key, id,
                                                                            memory_order_relaxed, memory_order_relaxed))
                    key = id;
                if (key == id) break;
                if (key != UINT_MAX) slot = (slot + 1u) & (capacity - 1u);
            }
            slots[tile] = slot;
            atomic_fetch_min_explicit(first + slot, tile * width + lane, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tile = 0; tile < meshEdgeTiles; ++tile) {
            const uint slot = slots[tile];
            if (slot != UINT_MAX && atomic_load_explicit(first + slot, memory_order_relaxed) == tile * width + lane)
                mask |= 1u << tile;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint tile = 0; tile < meshEdgeTiles; ++tile)
            mask |= uint(edges.uniqueKey(tile, lane, width) != UINT_MAX) << tile;
    }
    return mask;
}

// The directional and material-cell winners come first. Each physical
// feature is emitted once, even when it wins several independent slots.
inline void appendMeshEdgeSupports(thread const MeshSDFPair& pair, thread const MeshEdgeSupports& edges,
                                   float reach, float margin, float regularReach,
                                   device const MeshSDFCollider* fields, device const float* distances,
                                   device const float4* samples, uint lane, uint width,
                                   thread MeshContactOutput& contacts) {
    const uint base = contacts.count;
    const MeshSDFCollider a = fields[pair.a.collider], b = fields[pair.b.collider];
    const uint unique = meshUniqueEdgeTiles(edges, lane, width, contacts.rows);
    for (uint tile = 0; tile < meshEdgeTiles; ++tile) {
        if (contacts.count >= MESH_MANIFOLD_CAPACITY) break;
        uint id = (unique & (1u << tile)) ? edges.keys[tile] : UINT_MAX;
        if (!simd_any(id != UINT_MAX)) continue;
        for (uint i = 0; i < base; ++i) {
            const uint feature = contacts.rows[i].feature;
            if ((id | (1u << 30u)) == feature) id = UINT_MAX;
        }
        MeshSDFWitness w = {float3(0), float3(0), FLT_MAX, UINT_MAX};
        if (id != UINT_MAX) {
            w = selectedFittedEdge(pair, a, b, samples, distances, id, reach, margin, regularReach);
        }
        contacts.appendBatch(w, pair.a);
    }
}

// Under a second contact the post-solve support direction can differ from
// the incoming velocity. Keep the reachable material hull vertices with their
// own gaps. A convex combination obeys a plane inequality whenever all of
// its vertices do, including under a subsequent rigid rotation.
inline void appendMeshPlaneHull(const thread MeshSDFPair& pair, float reach,
                                device const MeshSDFCollider* fields, device const float4* samples,
                                uint lane, uint width, thread MeshContactOutput& contacts) {
    const bool planeA = pair.a.kind == SHAPE_PLANE;
    if (!contacts.count || (!planeA && pair.b.kind != SHAPE_PLANE)) return;
    const NPCShape plane = planeA ? pair.a : pair.b, mesh = planeA ? pair.b : pair.a;
    const float3 normal = q_rotate(plane.rotation, float3(0, 0, 1));
    const float3 localNormal = q_rotate(q_conj(mesh.rotation), normal);
    const float offset = dot(mesh.center - plane.center, normal);
    const uint2 range = fields[mesh.collider].sampleRange.zw;
    const uint original = contacts.count;
    const float tolerance = 8.f * FLT_EPSILON * mesh.dimensions.w;
    for (uint first = 0; first < range.y && contacts.count < MESH_MANIFOLD_CAPACITY; first += width) {
        const uint i = first + lane;
        const float4 sample = i < range.y ? samples[range.x + i] : float4(0);
        const float gap = offset + dot(sample.xyz, localNormal);
        const float3 point = mesh.center + q_rotate(mesh.rotation, sample.xyz);
        bool keep = sample.w != 0 && gap <= reach;
        for (uint j = 0; keep && j < original; ++j) {
            const MeshContactRow row = contacts.rows[j];
            const float3 other = planeA ? float3(row.pointB) : float3(row.pointA);
            keep = distance_squared(point, other) > tolerance * tolerance;
        }
        const uint slot = contacts.count + simd_prefix_exclusive_sum(uint(keep));
        if (keep && slot < MESH_MANIFOLD_CAPACITY) {
            const float3 projection = point - gap * normal;
            contacts.rows[slot] = {packed_float3(planeA ? projection : point), packed_float3(planeA ? point : projection),
                                   packed_float3(planeA ? normal : -normal), i | (1u << 30)};
        }
        contacts.count = min(uint(MESH_MANIFOLD_CAPACITY), contacts.count + simd_sum(uint(keep)));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Current and swept contacts share the same finite-surface proof.
inline void meshPairContactsForStep(thread const MeshSDFPair& pair, thread const MeshSDFMotion& motion,
                                    float margin, float baseGap, float reach, device const float4* hulls,
                                    device const MeshSDFCollider* fields, device const float* distances,
                                    device const float4* samples, uint lane, uint width,
                                    thread MeshContactOutput& contacts, threadgroup atomic_uint* edgeBins) {
    MeshSurfacePatch patch;
    float3 patchNormals[MESH_PATCH_CAPACITY];
    MeshEdgeSupports edges;
    edges.clear();
    float travel = 0.f;
    bool sampleMovingFaces = false;
    bool exterior = false;
    if (pair.a.kind == SHAPE_MESH_SDF && pair.b.kind == SHAPE_MESH_SDF) {
        exterior = meshExteriorFaceContacts(pair, motion, reach, fields, samples, lane, width, patch, patchNormals)
            || meshTranslationPlaneContacts(pair, motion, margin, fields, samples, lane, width, patch, patchNormals);
        // An interior point can cross to the next flank while its edge minimum
        // stays on the first flank. Compare the travel bound to the half-cell stencil.
        travel = length(motion.shift[1] - motion.shift[0]) + length(motion.spin[0]) * pair.a.dimensions.w
                 + length(motion.spin[1]) * pair.b.dimensions.w;
        const float cell = min(fields[pair.a.collider].originVoxel.w, fields[pair.b.collider].originVoxel.w);
        sampleMovingFaces = travel > 0.5f * cell;
    }
    bool fitted = false;
    if (!exterior) {
        if (pair.projectedSweep && pair.projectedSweep->initialReady) {
            patch.count = 0;
            patch.normalBA = float3(0);
            if (lane == 0u) {
                const device auto& prepared = *pair.projectedSweep;
                patch.count = prepared.initialPatch.count;
                patch.normalBA = prepared.initialPatch.normalBA;
                for (int i = 0; i < patch.count; ++i) {
                    patch.contacts[i] = prepared.initialPatch.contacts[i];
                    patchNormals[i] = prepared.initialNormals[i];
                }
            }
        } else {
            fitted = npMeshSDFContacts(pair, reach, hulls, fields, distances, samples, lane, width, patch, patchNormals,
                                       sampleMovingFaces, &edges, edgeBins, margin, min(reach, margin + baseGap), margin + travel);
        }
        refineSeparatedMeshSweep(pair, fitted, motion, margin, reach, fields, distances, samples, lane, width, patch, patchNormals);
    }
    contacts.count = uint(simd_broadcast_first(patch.count));
    contacts.normalBA = simd_broadcast_first(patch.normalBA);
    if (lane == 0) {
        for (int i = 0; i < patch.count; ++i) {
            const NPContact witness = patch.contacts[i];
            contacts.rows[i] = {packed_float3(witness.xA), packed_float3(witness.xB),
                                packed_float3(patchNormals[i]), witness.feature};
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (fitted && edges.anyWinner())
        appendMeshEdgeSupports(pair, edges, reach, margin, min(reach, margin + baseGap),
                               fields, distances, samples, lane, width, contacts);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    appendMeshPlaneHull(pair, reach, fields, samples, lane, width, contacts);
}
