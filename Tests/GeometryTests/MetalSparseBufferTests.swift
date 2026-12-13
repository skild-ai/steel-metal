import Metal
import Utils
import XCTest

final class MetalSparseBufferTests: XCTestCase {
    private static let testShaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void sparse_write_range(
        device float* buf [[buffer(0)]],
        constant uint2& range [[buffer(1)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid < range.y) {
            uint idx = range.x + tid;
            buf[idx] = float(idx) + 1.0f;
        }
    }

    kernel void sparse_read_sample(
        const device float* buf [[buffer(0)]],
        device float* out [[buffer(1)]],
        constant uint& index [[buffer(2)]],
        uint tid [[thread_position_in_grid]]
    ) {
        if (tid == 0) {
            out[0] = buf[index];
        }
    }
    """

    func testVirtualReservationAndBufferLedgerTracking() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        let context = try MetalSparseContext(device: device, pageSize: .size64, pagesPerHeap: 64)
        let beforeAllocated = device.currentAllocatedSize
        let label = "test sparse 1gb \(UUID().uuidString)"
        let sparse = try context.makeBuffer(capacity: 1024 * 1024 * 1024, label: label)

        XCTAssertEqual(sparse.virtualLength, 1024 * 1024 * 1024)
        XCTAssertEqual(sparse.mappedPageCount, 0)
        XCTAssertEqual(sparse.residentBytes, 0)
        XCTAssertEqual(context.heaps.activeHeapCount, 0)
        // Virtual reservation must not commit 1 GB of physical RAM.
        XCTAssertLessThan(device.currentAllocatedSize - beforeAllocated, 64 * 1024 * 1024)

        let entry = BufferLedger.detailedEntries.first { $0.name == label }
        XCTAssertEqual(entry?.virtualBytes, 1024 * 1024 * 1024)
        XCTAssertEqual(entry?.residentBytes, 0)

        try sparse.map(until: 128 * 1024)
        XCTAssertEqual(sparse.mappedPageCount, 2)
        XCTAssertEqual(sparse.residentBytes, 128 * 1024)
        XCTAssertEqual(context.heaps.activeHeapCount, 1)

        let mappedEntry = BufferLedger.detailedEntries.first { $0.name == label }
        XCTAssertEqual(mappedEntry?.residentBytes, 128 * 1024)
    }

    func testPrefixMapGrowAndComputeInteropWithMetal3Queue() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        let context = try MetalSparseContext(device: device, pageSize: .size64, pagesPerHeap: 32)
        guard let queue = device.makeCommandQueue() else {
            XCTFail("could not create command queue")
            return
        }
        context.attach(to: queue)

        let library = try device.makeLibrary(source: Self.testShaderSource, options: nil)
        let writePSO = try device.makeComputePipelineState(function: library.makeFunction(name: "sparse_write_range")!)
        let readPSO = try device.makeComputePipelineState(function: library.makeFunction(name: "sparse_read_sample")!)

        let sparse = try context.makeBuffer(capacity: 16 * 1024 * 1024, label: "test sparse compute")
        let initialFloats = 32 * 1024  // 128 KB = 2 pages
        try sparse.map(until: initialFloats * 4)

        let sampleOut = device.makeBuffer(length: 4, options: .storageModeShared)!
        let readback = device.makeBuffer(length: 128 * 1024 * 4, options: .storageModeShared)!

        // 1) Write first 32K floats and sample an unmapped page (should return 0).
        do {
            let cmd = queue.makeCommandBuffer()!
            context.syncBeforeSubmit(to: cmd)
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(writePSO)
            enc.setBuffer(sparse.mtlBuffer, offset: 0, index: 0)
            var range = SIMD2<UInt32>(0, UInt32(initialFloats))
            enc.setBytes(&range, length: MemoryLayout<SIMD2<UInt32>>.size, index: 1)
            enc.dispatchThreads(MTLSize(width: initialFloats, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(readPSO)
            enc.setBuffer(sparse.mtlBuffer, offset: 0, index: 0)
            enc.setBuffer(sampleOut, offset: 0, index: 1)
            var unmappedIndex: UInt32 = 1_000_000  // well past 128 KB
            enc.setBytes(&unmappedIndex, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            enc.endEncoding()

            let blit = cmd.makeBlitCommandEncoder()!
            blit.copy(from: sparse.mtlBuffer, sourceOffset: 0, to: readback, destinationOffset: 0, size: initialFloats * 4)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }

        XCTAssertEqual(sampleOut.contents().load(as: Float.self), 0.0)
        let firstPtr = readback.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(firstPtr[0], 1.0)
        XCTAssertEqual(firstPtr[initialFloats - 1], Float(initialFloats))

        // 2) Grow to 512 KB (128K floats) in place: same MTLBuffer, earlier pages preserved.
        let grownFloats = 128 * 1024
        try sparse.map(until: grownFloats * 4)
        XCTAssertEqual(sparse.mappedPageCount, 8)

        do {
            let cmd = queue.makeCommandBuffer()!
            context.syncBeforeSubmit(to: cmd)
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(writePSO)
            enc.setBuffer(sparse.mtlBuffer, offset: 0, index: 0)
            var range = SIMD2<UInt32>(UInt32(initialFloats), UInt32(grownFloats - initialFloats))
            enc.setBytes(&range, length: MemoryLayout<SIMD2<UInt32>>.size, index: 1)
            enc.dispatchThreads(MTLSize(width: grownFloats - initialFloats, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()

            let blit = cmd.makeBlitCommandEncoder()!
            blit.copy(from: sparse.mtlBuffer, sourceOffset: 0, to: readback, destinationOffset: 0, size: grownFloats * 4)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }

        let grownPtr = readback.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(grownPtr[0], 1.0)
        XCTAssertEqual(grownPtr[initialFloats - 1], Float(initialFloats))
        XCTAssertEqual(grownPtr[initialFloats], Float(initialFloats + 1))
        XCTAssertEqual(grownPtr[grownFloats - 1], Float(grownFloats))
    }

    func testExternalQueueUseResourcesWithoutResidencySet() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        let context = try MetalSparseContext(device: device, pageSize: .size64, pagesPerHeap: 16)
        // Deliberately do NOT attach `context.residencySet` to `externalQueue` (simulates an MLX queue).
        guard let externalQueue = device.makeCommandQueue() else {
            XCTFail("could not create external command queue")
            return
        }

        let library = try device.makeLibrary(source: Self.testShaderSource, options: nil)
        let writePSO = try device.makeComputePipelineState(function: library.makeFunction(name: "sparse_write_range")!)
        let sparse = try context.makeBuffer(capacity: 4 * 1024 * 1024, label: "test sparse external")
        let count = 16 * 1024  // 64 KB = 1 page
        try sparse.map(until: count * 4)

        let readback = device.makeBuffer(length: count * 4, options: .storageModeShared)!
        let cmd = externalQueue.makeCommandBuffer()!
        context.syncBeforeSubmit(to: cmd)
        let enc = cmd.makeComputeCommandEncoder()!
        sparse.useResources(on: enc, usage: [.read, .write])
        enc.setComputePipelineState(writePSO)
        enc.setBuffer(sparse.mtlBuffer, offset: 0, index: 0)
        var range = SIMD2<UInt32>(0, UInt32(count))
        enc.setBytes(&range, length: MemoryLayout<SIMD2<UInt32>>.size, index: 1)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()

        let blit = cmd.makeBlitCommandEncoder()!
        blit.copy(from: sparse.mtlBuffer, sourceOffset: 0, to: readback, destinationOffset: 0, size: count * 4)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertNil(cmd.error)

        let ptr = readback.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(ptr[0], 1.0)
        XCTAssertEqual(ptr[count - 1], Float(count))
    }

    func testUnmapTailAndHeapReclamation() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        let context = try MetalSparseContext(device: device, pageSize: .size64, pagesPerHeap: 4)
        let queue = device.makeCommandQueue()!
        context.attach(to: queue)

        do {
            let buf = try context.makeBuffer(capacity: 2 * 1024 * 1024, label: "test sparse shrink")
            try buf.map(until: 64 * 1024)       // 1 page (batch 0)
            try buf.map(until: 5 * 64 * 1024)   // +4 pages -> spans 2 heaps (batch 1 + batch 2)
            XCTAssertEqual(buf.mappedPageCount, 5)
            XCTAssertEqual(context.heaps.activeHeapCount, 2)

            buf.unmapTail(downTo: 64 * 1024)
            XCTAssertEqual(buf.mappedPageCount, 1)
        }

        // Flush sparse queue and give MTLSharedEvent notification time to release batches.
        let cmd = queue.makeCommandBuffer()!
        context.syncBeforeSubmit(to: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        let deadline = Date().addingTimeInterval(2.0)
        while context.heaps.livePageCount > 0 && Date() < deadline {
            RunLoop.current.run(until: Date().addingTimeInterval(0.01))
        }
        XCTAssertEqual(context.heaps.livePageCount, 0)
        XCTAssertEqual(context.heaps.activeHeapCount, 0)
    }
}
