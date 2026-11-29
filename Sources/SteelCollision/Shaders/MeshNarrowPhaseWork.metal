// Optional tiled caches for the same mesh query used by direct collision.
template<typename Input, uint Capacity, uint Tiles>
struct MeshNarrowPhaseWork {
    thread const Input& source;
    // Edge minimization has longer tiles than field sampling at the same width.
    enum : uint { fittedTiles = 2u * Tiles };

    static uint fittedBinRecords() { return (fittedTiles * meshFittedBinCount + 3u) / 4u; }

    static uint fittedEdgeRecords(MeshSDFCollider a, MeshSDFCollider b) {
        return fittedBinRecords() + a.edgeRange.y + b.edgeRange.y;
    }

    static uint projectedEndRecords() {
        return (sizeof(MeshProjectedEnd) + sizeof(MeshSDFCachedWitness) - 1u) / sizeof(MeshSDFCachedWitness);
    }

    static uint translationRecords() { return (3u + Tiles + 3u) / 4u; }

    template<typename T> static uint sweepRecords() {
        return (2u * Tiles * sizeof(T) + sizeof(MeshSDFCachedWitness) - 1u) / sizeof(MeshSDFCachedWitness);
    }

    // The job list contains broad-phase pair indices. Each pair has one tile
    // group per disjoint input range, with separate output for every tile.
    bool mesh_gather_surface(thread const MeshSDFPair& query, MeshSDFCollider a, MeshSDFCollider b, uint side,
                             uint tile, uint lane, uint width, device MeshSDFCachedWitness* output,
                             device const float* distances, device const float4* samples, float margin = -FLT_MAX) const {
        bool touches = false;
        const MeshPairSampleQuery sampleQuery(query, a, b, side, FLT_MAX, samples, samples);
        for (uint i = tile * width + lane; i < sampleQuery.range.y; i += width * Tiles) {
            MeshSDFWitness w{};
            if (!sampleQuery.sample(i, distances, w)) w.feature = UINT_MAX;
            touches |= w.feature != UINT_MAX && w.gap <= margin;
            output[i] = {packed_float3(w.midpoint), w.gap, packed_float3(w.normal), w.feature};
        }
        return touches;
    }

    void mesh_work(uint pair, uint tile, uint pass, uint lane, uint width, device const uint4* offsets,
                   device MeshSDFCachedWitness* scratch,
                   threadgroup atomic_uint* edgeBins, device const MeshSDFCollider* fields,
                   device const float* distances, device const float4* samples) const {
        const uint2 shapes = source.pair_shapes(pair);
        const MeshSDFPair query{source.shape_at(shapes.x), source.shape_at(shapes.y), uint2(0), uint2(0)};
        const MeshSDFCollider a = fields[shapes.x], b = fields[shapes.y];
        const uint4 slots = offsets[pair];
        const float reach = source.candidate_threshold(shapes.x, shapes.y);
        const float margin = source.surface_margin(shapes.x, shapes.y);
        const float baseGap = source.pair_gap(shapes.x, shapes.y);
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
        const auto motion = source.sdf_motion(query, shapes.x, shapes.y);
        if (pass == 0u) {
            device float2* translation = reinterpret_cast<device float2*>(scratch + slots.w);
            device atomic_uint* veto = reinterpret_cast<device atomic_uint*>(translation);
            const float2 times = meshTranslationCandidateTimes(query, motion, margin, fields, veto, samples,
                                                               tile, Tiles, lane, width);
            if (lane == 0u) translation[3u + tile] = times;
            return;
        }
        if (pass == 2u) {
            device auto* store = scratch + slots.w;
            const uint address = reinterpret_cast<device const uint*>(store)[1];
            if (address == UINT_MAX) return;
            device auto* sweep = scratch + (address & 0x7fffffffu);
            device auto* faces = address >> 31u ? reinterpret_cast<device MeshSweepFaceTile*>(sweep + sweepRecords<MeshSweepTile>()) : nullptr;
            gatherIncidentSweep(query, motion, margin, reach, a, b, distances, samples, lane, width, tile, Tiles,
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
                             margin, min(reach, margin + baseGap), margin + travel, tile, fittedTiles, bins,
                             scratch + slots.z + fittedBinRecords());
        device uint2* results = reinterpret_cast<device uint2*>(scratch + slots.z);
        publishMeshFittedBins(bins, edges, results + tile * meshFittedBinCount, lane, width);
    }

    void mesh_project_end(uint pair, uint lane, uint width, device const uint4* offsets,
                          device MeshSDFCachedWitness* scratch, threadgroup atomic_uint* edgeBins,
                          device const MeshSDFCollider* fields, device const float* distances,
                          device const float4* samples) const {
        const uint4 slots = offsets[pair];
        const bool hasFit = slots.z != UINT_MAX;
        if (!hasFit && slots.w == UINT_MAX) return;
        const uint2 shape = source.pair_shapes(pair);
        MeshSDFPair query{source.shape_at(shape.x), source.shape_at(shape.y), uint2(0), uint2(0)};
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
        auto motion = source.sdf_motion(query, shape.x, shape.y);
        const float travel = length(motion.shift[1] - motion.shift[0])
            + length(motion.spin[0]) * query.a.dimensions.w + length(motion.spin[1]) * query.b.dimensions.w;
        if (travel <= spacing) return;
        for (uint side = 0u; side < 2u; ++side)
            if (slots[side] != UINT_MAX) query.surface[side] = scratch + slots[side];
        if (hasFit) {
            query.fittedBins = reinterpret_cast<device const uint2*>(scratch + slots.z);
            query.fittedEdges = scratch + slots.z + fittedBinRecords();
            query.workTiles = Tiles;
            query.fittedTiles = fittedTiles;
        }
        const float reach = source.candidate_threshold(shape.x, shape.y);
        const float margin = source.surface_margin(shape.x, shape.y);
        const float baseGap = source.pair_gap(shape.x, shape.y);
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
        const uint2 shape = source.pair_shapes(pair);
        const MeshSDFCollider a = fields[shape.x], b = fields[shape.y];
        const uint start = hasFit ? slots.z + fittedEdgeRecords(a, b) : reinterpret_cast<device uint*>(scratch + slots.w)[2];
        if (start == UINT_MAX) return;
        device const auto* input = reinterpret_cast<device const MeshProjectedEnd*>(scratch + start);
        if (!input->ready) return;
        const MeshSDFMotion motion = input->motion;
        const MeshSDFPair initial{source.shape_at(shape.x), source.shape_at(shape.y), uint2(0), uint2(0)};
        const float margin = source.surface_margin(shape.x, shape.y);
        if (!hasFit) {
            device const uint* header = reinterpret_cast<device const uint*>(scratch + slots.w);
            // The projected sweep and end-pose surface query write disjoint records.
            if (tile < Tiles) {
                const uint address = header[1] & 0x7fffffffu;
                gatherIncidentSweep(initial, motion, margin, source.candidate_threshold(shape.x, shape.y), a, b, distances,
                                    samples, lane, width, tile, Tiles,
                                    reinterpret_cast<device MeshSweepTile*>(scratch + address), nullptr, true);
            } else if (header[3] != UINT_MAX) {
                const uint surface = header[3], surfaceTile = tile - Tiles;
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
                             0.f, FLT_MAX, 0.f, tile, fittedTiles, bins);
        device uint2* winners = reinterpret_cast<device uint2*>(scratch + start + projectedEndRecords());
        publishMeshFittedBins(bins, unused, winners + tile * meshFittedBinCount, lane, width);
    }

    void mesh_jobs(uint count, device uint4* offsets, device uint* jobs, device MeshSDFCachedWitness* scratch,
                   device const MeshSDFCollider* fields, device const float* distances) const {
        uint used = 0, length = 0;
        for (uint pair = 0; pair < count; ++pair) {
            offsets[pair] = uint4(UINT_MAX);
            const uint2 shape = source.pair_shapes(pair);
            if (!source.is_mesh(shape.x) || !source.is_mesh(shape.y)) continue;
            const MeshSDFPair query{source.shape_at(shape.x), source.shape_at(shape.y), uint2(0), uint2(0)};
            if (meshPairBoundsSeparated(query, source.candidate_threshold(shape.x, shape.y))) continue;
            // Reserve the small translation veto for every job before
            // allocating larger, optional caches for individual pairs.
            const uint translation = translationRecords();
            if (translation > Capacity - used) continue;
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
            const uint2 shape = source.pair_shapes(pair);
            const MeshSDFPair query{source.shape_at(shape.x), source.shape_at(shape.y), uint2(0), uint2(0)};
            const MeshSDFCollider a = fields[shape.x], b = fields[shape.y];
            uint spanning = UINT_MAX;
            const bool fitted = !a.sampleBlocks.w && !b.sampleBlocks.w && meshKeepsDirections(query)
                && meshEnclosesShaft(query, a, b, distances, min(a.originVoxel.w, b.originVoxel.w), spanning);
            if (!fitted) continue;
            const uint records = fittedEdgeRecords(a, b) + projectedEndRecords() + fittedBinRecords();
            if (records > Capacity - used) continue;
            offsets[pair].z = used;
            used += records;
        }
        for (uint index = 1u; index <= length; ++index) {
            const uint pair = jobs[index];
            const bool fitted = offsets[pair].z != UINT_MAX;
            const uint records = sweepRecords<MeshSweepTile>() + (fitted ? 0u : sweepRecords<MeshSweepFaceTile>());
            if (records > Capacity - used) continue;
            device uint* header = reinterpret_cast<device uint*>(scratch + offsets[pair].w);
            header[1] = used | (fitted ? 0u : 0x80000000u);
            used += records;
            if (!fitted && projectedEndRecords() <= Capacity - used) {
                header[2] = used;
                used += projectedEndRecords();
            }
        }
        for (uint index = 1u; index <= length; ++index) {
            const uint pair = jobs[index];
            const uint2 shape = source.pair_shapes(pair);
            for (uint side = 0; side < 2u; ++side) {
                const uint samples = fields[shape[side]].sampleRange.y;
                if (samples == 0u || samples > Capacity - used) continue;
                offsets[pair][side] = used;
                used += samples;
            }
        }
        for (uint index = 1u; index <= length; ++index) {
            const uint pair = jobs[index];
            device uint* header = reinterpret_cast<device uint*>(scratch + offsets[pair].w);
            if (header[2] == UINT_MAX) continue;
            const uint2 shape = source.pair_shapes(pair);
            const uint total = fields[shape.x].sampleRange.y + fields[shape.y].sampleRange.y;
            if (total == 0u || total > Capacity - used) continue;
            header[3] = used;
            used += total;
        }
        jobs[0] = length;
    }

    bool query_pair(uint pair, uint lane, uint width, device const MeshSDFCollider* fields,
                     device const float* distances, device const float4* samples, threadgroup atomic_uint* edgeBins,
                     device const uint4* offsets, device MeshSDFCachedWitness* scratch,
                     thread uint2& ordered, thread MeshContactOutput& found) const {
        const uint2 shapes = source.pair_shapes(pair);
        const uint kindX = source.order_key(shapes.x), kindY = source.order_key(shapes.y);
        if (!source.is_mesh(shapes.x) && !source.is_mesh(shapes.y)) return false;
        const bool swap = kindX > kindY;
        const uint sa = swap ? shapes.y : shapes.x, sb = swap ? shapes.x : shapes.y;
        const NPCShape a = source.shape_at(sa), b = source.shape_at(sb);
        MeshSDFPair query{a, b, source.sdf_hull_range(sa, a.kind), source.sdf_hull_range(sb, b.kind)};
        const uint4 slots = Capacity > 0u ? offsets[pair] : uint4(UINT_MAX);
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
        query.workTiles = Tiles;
        query.fittedTiles = fittedTiles;
        const auto motion = source.sdf_motion(query, sa, sb);
        meshPairContactsForStep(query, motion, source.surface_margin(sa, sb),
            source.pair_gap(sa, sb), source.candidate_threshold(sa, sb),
            source.sdf_hull_vertices(), fields, distances, samples, lane, width, found, edgeBins);
        ordered = uint2(sa, sb);
        return true;
    }

    template<uint Pass>
    void run(uint pair_count, uint group, uint groups, uint lane, uint width,
             device uint4* meshOffsets, device uint* meshJobs, device MeshSDFCachedWitness* meshScratch,
             threadgroup atomic_uint* edgeBins, device const MeshSDFCollider* fields,
             device const float* distances, device const float4* samples) const {
        if (Pass == 1u) {
            if (lane == 0u) mesh_jobs(pair_count, meshOffsets, meshJobs, meshScratch, fields, distances);
        } else if (Pass == 2u) {
            // Dispatch the expensive searches independently so a long edge tile
            // does not serialize the sweep on the same pair.
            const uint jobCount = meshJobs[0];
            const uint pairTiles = jobCount * Tiles;
            const uint interleaved = 3u * pairTiles;
            const uint total = interleaved + jobCount * (fittedTiles - Tiles);
            for (uint work = group; work < total; work += groups) {
                const bool additionalFit = work >= interleaved;
                const uint index = additionalFit ? pairTiles + work - interleaved : work / 3u;
                const uint job = index % jobCount, tile = index / jobCount;
                mesh_work(meshJobs[1u + job], tile, additionalFit ? 1u : work % 3u, lane, width,
                          meshOffsets, meshScratch, edgeBins, fields, distances, samples);
            }
        } else if (Pass == 3u) {
            for (uint job = group; job < meshJobs[0]; job += groups)
                mesh_project_end(meshJobs[1u + job], lane, width, meshOffsets, meshScratch,
                                 edgeBins, fields, distances, samples);
        } else if (Pass == 4u) {
            const uint jobCount = meshJobs[0];
            for (uint work = group; work < jobCount * fittedTiles; work += groups) {
                const uint tile = work / jobCount;
                const uint pair = meshJobs[1u + work % jobCount];
                mesh_gather_end(pair, tile, lane, width, meshOffsets, meshScratch, edgeBins, fields, distances, samples);
            }
        }
    }
};
