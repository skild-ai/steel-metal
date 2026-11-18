import Metal

typealias ColoredStagePlan = (ColoredStage, [(Int, ColoredBuffer)], MTLSize?, MTLSize)

/// The colored geometry pipeline ends with raw points. Sorting, reduction,
/// contact history and coloring belong to the consumer.
struct ColoredContactDetection {
    let manifolds: SteelMetalManifolds<MTLBuffer>
    let stages: [ColoredStagePlan]

    init(rawPoints: MTLBuffer, counters: MTLBuffer, pointCapacity: Int, shapes: Int, gridLevels: Int) {
        // Counter word 1 is the raw point demand, including overflow.
        manifolds = SteelMetalManifolds(
            records: rawPoints, capacity: pointCapacity,
            count: .device(counters, byteOffset: MemoryLayout<UInt32>.stride))
        func size(_ width: Int, _ height: Int = 1) -> MTLSize {
            MTLSize(width: width, height: height, depth: 1)
        }
        let shapeGroups = (shapes + 63) / 64
        stages = [
            (.shapePoses, [(0, .sceneFloats), (2, .poses)], size(shapeGroups), size(64)),
            (.gridCount, [(0, .sceneFloats), (2, .poses), (4, .counters)], size(shapeGroups), size(64)),
            (.gridOffsets, [(4, .counters)], size(1), size(ColoredStepCode.gridOffsetThreads)),
            (.gridFill, [(4, .counters)], size(shapeGroups), size(64)),
            // A thread per shape and grid level, plus one row for the large shapes.
            (
                .broadPhase, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (4, .counters), (5, .pairs)],
                size((shapes + 31) / 32, gridLevels + 1), size(32, 1)
            ),
            (
                .narrowPhase, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (5, .pairs)],
                nil, size(32)
            ),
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
        case .narrowPhase: return [(3, motion)] + manifoldBindings(pointsIndex: 6)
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
