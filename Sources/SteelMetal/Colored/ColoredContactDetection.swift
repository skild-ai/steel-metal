import Metal

typealias ColoredStagePlan = (ColoredStage, [(Int, ColoredBuffer)], MTLSize?, MTLSize)

/// The colored geometry pipeline ends with raw points. Sorting, reduction,
/// contact history and coloring belong to the consumer.
struct ColoredContactDetection {
    let manifolds: SteelMetalManifolds<MTLBuffer>
    let stages: [ColoredStagePlan]

    init(rawPoints: MTLBuffer, counters: MTLBuffer, pointCapacity: Int, shapes: Int, gridLevels: Int, usesCellMasks: Bool) {
        // Counter word 1 is the raw point demand, including overflow.
        manifolds = SteelMetalManifolds(
            records: rawPoints, capacity: pointCapacity,
            count: .device(counters, byteOffset: MemoryLayout<UInt32>.stride))
        func size(_ width: Int, _ height: Int = 1) -> MTLSize {
            MTLSize(width: width, height: height, depth: 1)
        }
        let narrowInputs: [(Int, ColoredBuffer)] = [
            (0, .sceneFloats), (1, .sceneWords), (2, .poses), (5, .pairs), (19, .contacts),
        ]
        let shapeGroups = (shapes + 63) / 64
        stages = [
            (.shapePoses, [(0, .sceneFloats), (2, .poses)], size(shapeGroups), size(64)),
            (.gridCount, [(0, .sceneFloats), (2, .poses), (4, .counters)], size(shapeGroups), size(64)),
            (.gridOffsets, [(4, .counters)], size(1), size(ColoredStepCode.gridOffsetThreads)),
            (.gridFill, [(4, .counters)], size(shapeGroups), size(64)),
            // Each row covers a shape's peers in the bit table, or a grid level on the bucket path.
            (
                .broadPhase, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (4, .counters), (5, .pairs)],
                size((shapes + 31) / 32, usesCellMasks ? shapes : gridLevels + 1), size(32, 1)
            ),
            (
                .narrowPhase, narrowInputs, nil, size(32)
            ),
            (.meshSDFJobs, narrowInputs + [(10, .articulations)], size(1), size(32)),
            (.meshSDFGather, narrowInputs + [(10, .articulations)], size(512), size(32)),
            (.meshSDFProjectEnd, narrowInputs + [(10, .articulations)], size(64), size(32)),
            (.meshSDFGatherEnd, narrowInputs + [(10, .articulations)], size(512), size(32)),
            (.meshSDFContacts, narrowInputs + [(10, .articulations)], nil, size(32)),
            (.buildManifolds, narrowInputs, nil, size(64)),
            (.buildManifoldsWide, narrowInputs, nil, size(32)),
        ]
    }

    func bindings(
        for stage: ColoredStage, motion: MTLBuffer, grid: MTLBuffer
    ) -> [(index: Int, buffer: MTLBuffer)] {
        switch stage {
        case .shapePoses: return [(3, motion)]
        case .gridCount: return [(3, motion), (5, grid)]
        case .gridOffsets, .gridFill: return [(5, grid)]
        case .broadPhase: return [(3, motion), (6, grid)]
        case .narrowPhase, .meshSDFJobs, .meshSDFGather, .meshSDFProjectEnd, .meshSDFGatherEnd, .meshSDFContacts, .buildManifolds, .buildManifoldsWide: return [(3, motion)] + manifoldBindings(pointsIndex: 6)
        case .contactSortBlocks, .contactSortMerge: return manifoldBindings(pointsIndex: 14)
        default: return []
        }
    }

    private func manifoldBindings(pointsIndex: Int) -> [(index: Int, buffer: MTLBuffer)] {
        // These kernels take the whole counter table. The live point count
        // resides at its native offset, and each dispatch supplies its replica stride.
        guard case .device(let counters, _) = manifolds.count else {
            preconditionFailure("colored contact counts must remain on the device")
        }
        return [(4, counters), (pointsIndex, manifolds.records)]
    }
}
