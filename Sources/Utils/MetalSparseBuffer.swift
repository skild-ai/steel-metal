import Foundation
import Metal

/// Errors raised while managing Metal 4 placement sparse heaps and buffers.
public enum MetalSparseError: Error, CustomStringConvertible {
    case unsupportedDevice
    case queueCreationFailed
    case residencySetCreationFailed(String)
    case eventCreationFailed
    case heapAllocationFailed(bytes: Int)
    case bufferCreationFailed(name: String, bytes: Int)
    case capacityExceeded(requested: Int, capacity: Int)

    public var description: String {
        switch self {
        case .unsupportedDevice:
            return "Metal device does not support placement sparse resources"
        case .queueCreationFailed:
            return "failed to create Metal 4 command queue for sparse mappings"
        case .residencySetCreationFailed(let message):
            return "failed to create Metal residency set: \(message)"
        case .eventCreationFailed:
            return "failed to create Metal event for sparse mapping synchronization"
        case .heapAllocationFailed(let bytes):
            return "failed to allocate placement sparse heap (\(bytes) bytes)"
        case .bufferCreationFailed(let name, let bytes):
            return "failed to reserve placement sparse buffer '\(name)' (\(bytes) bytes)"
        case .capacityExceeded(let requested, let capacity):
            return "sparse map request (\(requested) bytes) exceeds virtual capacity (\(capacity) bytes)"
        }
    }
}

/// Byte size for a `MTLSparsePageSize` tile.
@available(macOS 13.0, iOS 16.0, *)
public extension MTLSparsePageSize {
    var byteCount: Int {
        switch self {
        case .size16: return 16 * 1024
        case .size64: return 64 * 1024
        case .size256: return 256 * 1024
        @unknown default: return 64 * 1024
        }
    }
}

/// A contiguous run of physical pages owned within a single placement `MTLHeap`.
/// Releasing the last reference returns the page range back to its `MetalSparseHeapPool`.
@available(macOS 26.0, iOS 26.0, *)
public final class MetalSparsePageBatch {
    private weak var pool: MetalSparseHeapPool?
    public let heap: MTLHeap
    public let pageRange: Range<Int>

    fileprivate init(pool: MetalSparseHeapPool, heap: MTLHeap, pageRange: Range<Int>) {
        self.pool = pool
        self.heap = heap
        self.pageRange = pageRange
    }

    deinit {
        pool?.free(heap: heap, pageRange: pageRange)
    }
}

/// Pool of Metal 4 `.placement` private heaps that allocates and recycles sparse pages on demand.
///
/// Follows `trymirai/uzu`'s `MetalHeaps` design:
/// - Allocates from the fullest non-full heap first so pages stay packed.
/// - Coalesces freed page ranges per heap and releases an `MTLHeap` completely once all its pages
///   are free, returning physical RAM to the OS.
@available(macOS 26.0, iOS 26.0, *)
public final class MetalSparseHeapPool {
    private struct NonFullHeap {
        let heap: MTLHeap
        var freeRanges: [Range<Int>]
        var freePageCount: Int
    }

    public let device: MTLDevice
    public let pageSize: MTLSparsePageSize
    public let pageSizeBytes: Int
    public let pagesPerHeap: Int

    private let lock = NSLock()
    private var nonFullHeaps: [ObjectIdentifier: NonFullHeap] = [:]
    private var livePageTotal: Int = 0
    private var peakDeviceAllocated: Int = 0
    /// Weak/unowned tracking of all heaps with at least one allocated page (for residency / useHeap).
    private var activeHeapRefCounts: [ObjectIdentifier: (heap: MTLHeap, pages: Int)] = [:]

    /// Optional residency set and lock that heaps are automatically registered with while active.
    fileprivate weak var residencySet: MTLResidencySet?
    fileprivate var residencyLock: NSLock?

    public init(
        device: MTLDevice,
        pageSize: MTLSparsePageSize = .size64,
        pagesPerHeap: Int = 256
    ) {
        self.device = device
        self.pageSize = pageSize
        self.pageSizeBytes = pageSize.byteCount
        self.pagesPerHeap = max(pagesPerHeap, 1)
    }

    /// Number of currently mapped physical pages across all sparse buffers using this pool.
    public var livePageCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return livePageTotal
    }

    /// Physical bytes currently mapped across all sparse buffers using this pool.
    public var liveResidentBytes: Int { livePageCount * pageSizeBytes }

    /// Number of backing `MTLHeap`s currently alive in this pool.
    public var activeHeapCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return activeHeapRefCounts.count
    }

    /// Snapshot of active backing heaps (useful for `encoder.useHeap` on external queues).
    public var activeHeaps: [MTLHeap] {
        lock.lock()
        defer { lock.unlock() }
        return activeHeapRefCounts.values.map(\.heap)
    }

    /// Peak `device.currentAllocatedSize` observed when growing heaps.
    public var peakDeviceAllocatedBytes: Int {
        lock.lock()
        defer { lock.unlock() }
        return peakDeviceAllocated
    }

    public func allocate(pages count: Int) throws -> [MetalSparsePageBatch] {
        guard count > 0 else { return [] }
        var remaining = count
        var batches: [MetalSparsePageBatch] = []
        var newHeapsForResidency: [MTLHeap] = []

        lock.lock()
        // Fill from the fullest non-full heap first (fewest free pages) so heaps compact cleanly.
        while remaining > 0, !nonFullHeaps.isEmpty {
            let bestKey = nonFullHeaps.min { a, b in
                if a.value.freePageCount != b.value.freePageCount {
                    return a.value.freePageCount < b.value.freePageCount
                }
                return a.key < b.key
            }!.key
            var entry = nonFullHeaps[bestKey]!
            while remaining > 0, !entry.freeRanges.isEmpty {
                let first = entry.freeRanges[0]
                let take = min(remaining, first.count)
                let used = first.lowerBound..<(first.lowerBound + take)
                batches.append(MetalSparsePageBatch(pool: self, heap: entry.heap, pageRange: used))
                if take == first.count {
                    entry.freeRanges.removeFirst()
                } else {
                    entry.freeRanges[0] = (first.lowerBound + take)..<first.upperBound
                }
                entry.freePageCount -= take
                remaining -= take
                livePageTotal += take
                activeHeapRefCounts[bestKey] = (
                    entry.heap,
                    (activeHeapRefCounts[bestKey]?.pages ?? 0) + take
                )
            }
            if entry.freeRanges.isEmpty {
                nonFullHeaps.removeValue(forKey: bestKey)
            } else {
                nonFullHeaps[bestKey] = entry
            }
        }

        // Allocate fresh placement heaps for any remaining pages.
        while remaining > 0 {
            let descriptor = MTLHeapDescriptor()
            descriptor.type = .placement
            descriptor.storageMode = .private
            descriptor.size = pagesPerHeap * pageSizeBytes
            descriptor.sparsePageSize = pageSize
            descriptor.maxCompatiblePlacementSparsePageSize = pageSize
            guard let heap = device.makeHeap(descriptor: descriptor) else {
                lock.unlock()
                throw MetalSparseError.heapAllocationFailed(bytes: descriptor.size)
            }
            heap.label = "steel sparse heap"
            peakDeviceAllocated = max(peakDeviceAllocated, device.currentAllocatedSize)
            newHeapsForResidency.append(heap)

            let take = min(remaining, pagesPerHeap)
            let key = ObjectIdentifier(heap)
            batches.append(MetalSparsePageBatch(pool: self, heap: heap, pageRange: 0..<take))
            livePageTotal += take
            activeHeapRefCounts[key] = (heap, take)
            if take < pagesPerHeap {
                nonFullHeaps[key] = NonFullHeap(
                    heap: heap,
                    freeRanges: [take..<pagesPerHeap],
                    freePageCount: pagesPerHeap - take
                )
            }
            remaining -= take
        }
        lock.unlock()

        if !newHeapsForResidency.isEmpty, let set = residencySet {
            residencyLock?.lock()
            for heap in newHeapsForResidency {
                set.addAllocation(heap)
            }
            set.commit()
            set.requestResidency()
            residencyLock?.unlock()
        }
        return batches
    }

    fileprivate func free(heap: MTLHeap, pageRange: Range<Int>) {
        guard !pageRange.isEmpty else { return }
        let key = ObjectIdentifier(heap)
        var retiredHeap: MTLHeap?

        lock.lock()
        livePageTotal = max(0, livePageTotal - pageRange.count)
        if var active = activeHeapRefCounts[key] {
            active.pages -= pageRange.count
            if active.pages <= 0 {
                activeHeapRefCounts.removeValue(forKey: key)
                nonFullHeaps.removeValue(forKey: key)
                retiredHeap = heap
            } else {
                activeHeapRefCounts[key] = active
                var entry = nonFullHeaps[key] ?? NonFullHeap(heap: heap, freeRanges: [], freePageCount: 0)
                Self.insertCoalesced(pageRange, into: &entry.freeRanges)
                entry.freePageCount += pageRange.count
                if entry.freePageCount >= pagesPerHeap {
                    nonFullHeaps.removeValue(forKey: key)
                    activeHeapRefCounts.removeValue(forKey: key)
                    retiredHeap = heap
                } else {
                    nonFullHeaps[key] = entry
                }
            }
        }
        lock.unlock()

        if let retired = retiredHeap, let set = residencySet {
            residencyLock?.lock()
            set.removeAllocation(retired)
            set.commit()
            residencyLock?.unlock()
        }
    }

    private static func insertCoalesced(_ range: Range<Int>, into ranges: inout [Range<Int>]) {
        var idx = ranges.firstIndex(where: { $0.lowerBound >= range.lowerBound }) ?? ranges.endIndex
        var merged = range
        if idx > 0 && ranges[idx - 1].upperBound == merged.lowerBound {
            merged = ranges[idx - 1].lowerBound..<merged.upperBound
            ranges.remove(at: idx - 1)
            idx -= 1
        }
        if idx < ranges.count && merged.upperBound == ranges[idx].lowerBound {
            merged = merged.lowerBound..<ranges[idx].upperBound
            ranges.remove(at: idx)
        }
        ranges.insert(merged, at: idx)
    }
}

/// Shared Metal 4 sparse-mapping context: owns the dedicated `MTL4CommandQueue` for asynchronous
/// page mapping/unmapping, the `MTLResidencySet`, the `MetalSparseHeapPool`, and `MTLEvent` sync.
@available(macOS 26.0, iOS 26.0, *)
public final class MetalSparseContext {
    public let device: MTLDevice
    public let heaps: MetalSparseHeapPool
    public let residencySet: MTLResidencySet
    public let sparseQueue: MTL4CommandQueue
    public let sparseEvent: MTLEvent
    private static let sharedEventListener = MTLSharedEventListener()

    private let stateLock = NSLock()
    private let residencyLock = NSLock()
    private var didOps: Bool = false
    private var eventValue: UInt64 = 0
    private var attachedQueues: Set<ObjectIdentifier> = []

    fileprivate func addResidencyAllocation(_ allocation: MTLAllocation) {
        residencyLock.lock()
        residencySet.addAllocation(allocation)
        residencySet.commit()
        residencySet.requestResidency()
        residencyLock.unlock()
    }

    fileprivate func removeResidencyAllocation(_ allocation: MTLAllocation) {
        residencyLock.lock()
        residencySet.removeAllocation(allocation)
        residencySet.commit()
        residencyLock.unlock()
    }

    /// Number of currently mapped physical pages across all sparse buffers using this context.
    public var livePageCount: Int { heaps.livePageCount }
    /// Physical bytes currently mapped across all sparse buffers using this context.
    public var liveResidentBytes: Int { heaps.liveResidentBytes }
    /// Number of backing `MTLHeap`s currently alive in this context's pool.
    public var activeHeapCount: Int { heaps.activeHeapCount }

    /// Returns `true` when the device supports Metal 4 placement sparse buffers.
    public static func isSupported(on device: MTLDevice) -> Bool {
        device.supportsFamily(.apple8) || device.supportsFamily(.metal4)
    }

    public init(
        device: MTLDevice,
        pageSize: MTLSparsePageSize = .size64,
        pagesPerHeap: Int = 256,
        residencyCapacity: Int = 256
    ) throws {
        self.device = device
        let setDesc = MTLResidencySetDescriptor()
        setDesc.initialCapacity = residencyCapacity
        setDesc.label = "steel sparse residency set"
        let set: MTLResidencySet
        do {
            set = try device.makeResidencySet(descriptor: setDesc)
        } catch {
            throw MetalSparseError.residencySetCreationFailed(String(describing: error))
        }

        let queueDesc = MTL4CommandQueueDescriptor()
        queueDesc.label = "steel sparse mapping queue"
        let queue: MTL4CommandQueue
        do {
            queue = try device.makeMTL4CommandQueue(descriptor: queueDesc)
        } catch {
            throw MetalSparseError.queueCreationFailed
        }

        guard let event = device.makeEvent() else {
            throw MetalSparseError.eventCreationFailed
        }
        event.label = "steel sparse mapping event"

        self.residencySet = set
        self.sparseQueue = queue
        self.sparseEvent = event
        self.heaps = MetalSparseHeapPool(device: device, pageSize: pageSize, pagesPerHeap: pagesPerHeap)
        self.heaps.residencySet = set
        self.heaps.residencyLock = residencyLock
    }

    /// Attach the sparse residency set to a Metal 3 compute queue (idempotent).
    public func attach(to queue: MTLCommandQueue) {
        let key = ObjectIdentifier(queue as AnyObject)
        stateLock.lock()
        let inserted = attachedQueues.insert(key).inserted
        stateLock.unlock()
        if inserted {
            queue.addResidencySet(residencySet)
        }
    }

    /// Attach the sparse residency set to a Metal 4 command queue (idempotent).
    public func attach(to queue: MTL4CommandQueue) {
        let key = ObjectIdentifier(queue as AnyObject)
        stateLock.lock()
        let inserted = attachedQueues.insert(key).inserted
        stateLock.unlock()
        if inserted {
            queue.addResidencySet(residencySet)
        }
    }

    /// Register all active backing placement heaps once on `encoder`.
    /// Prefer this over per-buffer `useHeap` loops when encoding many sparse buffers in one pass.
    public func useActiveHeaps(on encoder: MTLComputeCommandEncoder) {
        for heap in heaps.activeHeaps {
            encoder.useHeap(heap)
        }
    }

    /// Register a collection of sparse buffers and all active backing heaps once on `encoder`.
    public func useResources(
        _ buffers: [MetalSparseBuffer],
        on encoder: MTLComputeCommandEncoder,
        usage: MTLResourceUsage = [.read, .write]
    ) {
        for buffer in buffers {
            encoder.useResource(buffer.mtlBuffer, usage: usage)
        }
        useActiveHeaps(on: encoder)
    }

    /// Reserve a new placement sparse `MTLBuffer` with zero initial physical pages mapped.
    public func makeBuffer(capacity: Int, label: String) throws -> MetalSparseBuffer {
        try MetalSparseBuffer(context: self, capacity: capacity, label: label)
    }

    /// Record that one or more sparse mapping operations were enqueued on `sparseQueue`.
    fileprivate func markDidOps() {
        stateLock.lock()
        didOps = true
        stateLock.unlock()
    }

    /// Flush any pending sparse mapping ops once on `sparseQueue`, returning the signaled
    /// `sparseEvent` value so multiple parallel `MTLCommandBuffer`s across distinct queues can
    /// all wait on the exact same signal via `encodeWaitForEvent(sparseEvent, value:)`.
    public func flushPendingMappings() -> UInt64? {
        stateLock.lock()
        guard didOps else {
            stateLock.unlock()
            return nil
        }
        didOps = false
        eventValue += 1
        let value = eventValue
        sparseQueue.signalEvent(sparseEvent, value: value)
        stateLock.unlock()
        return value
    }

    /// If any sparse mapping ops occurred since the last sync, signal `sparseEvent` on
    /// `sparseQueue` and encode a wait on `commandBuffer` before compute dispatches execute.
    public func syncBeforeSubmit(to commandBuffer: MTLCommandBuffer) {
        if let value = flushPendingMappings() {
            commandBuffer.encodeWaitForEvent(sparseEvent, value: value)
        }
    }

    /// If any sparse mapping ops occurred since the last sync, synchronize `sparseQueue` with
    /// a Metal 4 compute queue via `sparseEvent`.
    public func syncBeforeSubmit(to queue: MTL4CommandQueue) {
        stateLock.lock()
        guard didOps else {
            stateLock.unlock()
            return
        }
        didOps = false
        eventValue += 1
        let value = eventValue
        sparseQueue.signalEvent(sparseEvent, value: value)
        stateLock.unlock()
        queue.waitForEvent(sparseEvent, value: value)
    }

    /// Execute an unmap operation on `sparseQueue` and retain `keepAlive` until the GPU completes
    /// the unmap via a `MTLSharedEvent` notification.
    fileprivate func unmapPages(
        buffer: MTLBuffer,
        pageRange: Range<Int>,
        keepAlive: AnyObject
    ) {
        guard !pageRange.isEmpty else { return }
        let op = MTL4UpdateSparseBufferMappingOperation(
            mode: .unmap,
            bufferRange: NSRange(location: pageRange.lowerBound, length: pageRange.count),
            heapOffset: 0
        )
        stateLock.lock()
        sparseQueue.updateMappings(buffer: buffer, heap: nil, operations: [op])
        didOps = true
        if let event = device.makeSharedEvent() {
            event.label = "steel sparse unmap event"
            let hold = keepAlive
            event.notify(Self.sharedEventListener, atValue: 1) { _, _ in
                withExtendedLifetime(hold) {}
            }
            sparseQueue.signalEvent(event, value: 1)
        }
        stateLock.unlock()
    }
}

/// A Metal 4 placement sparse buffer backed by dynamically mapped pages from `MetalSparseHeapPool`.
///
/// - Virtual address space (`virtualLength`) is reserved upfront at `.storageModePrivate` with
///   zero physical memory.
/// - Call `map(until:)` before GPU work writes to `[0, byteCount)`.
/// - Call `unmapTail(downTo:)` (e.g. on `reset()`) to return unused tail pages to the pool.
/// - Never allocates or copies a new `MTLBuffer`, keeping shader bindings stable.
@available(macOS 26.0, iOS 26.0, *)
public final class MetalSparseBuffer {
    private final class DeferredRelease {
        let context: MetalSparseContext?
        let buffer: MTLBuffer
        let batches: [MetalSparsePageBatch]
        let removeFromResidency: Bool
        init(
            context: MetalSparseContext? = nil,
            buffer: MTLBuffer,
            batches: [MetalSparsePageBatch],
            removeFromResidency: Bool = false
        ) {
            self.context = context
            self.buffer = buffer
            self.batches = batches
            self.removeFromResidency = removeFromResidency
        }
        deinit {
            if removeFromResidency {
                context?.removeResidencyAllocation(buffer)
            }
        }
    }

    public let mtlBuffer: MTLBuffer
    public let label: String
    /// Caller-requested logical capacity in bytes.
    public let virtualCapacity: Int
    /// Page-aligned virtual buffer length in bytes.
    public let virtualLength: Int

    private let context: MetalSparseContext
    private var batches: [MetalSparsePageBatch] = []
    private var tailBatches: [MetalSparsePageBatch] = []
    private var tailMappedStartPage: Int? = nil
    private var mappedBytesRequested: Int = 0
    private var mappedPages: Int = 0

    public var mappedLength: Int { mappedBytesRequested }
    public var mappedPageCount: Int {
        mappedPages + tailBatches.reduce(0) { $0 + $1.pageRange.count }
    }
    public var residentBytes: Int { mappedPageCount * context.heaps.pageSizeBytes }

    fileprivate init(context: MetalSparseContext, capacity: Int, label: String) throws {
        let pageBytes = context.heaps.pageSizeBytes
        let aligned = max(pageBytes, ((max(capacity, 1) + pageBytes - 1) / pageBytes) * pageBytes)
        guard let buffer = context.device.makeBuffer(
            length: aligned,
            options: .storageModePrivate,
            placementSparsePageSize: context.heaps.pageSize
        ) else {
            throw MetalSparseError.bufferCreationFailed(name: label, bytes: aligned)
        }
        buffer.label = label
        context.addResidencyAllocation(buffer)

        self.mtlBuffer = buffer
        self.label = label
        self.virtualCapacity = capacity
        self.virtualLength = aligned
        self.context = context
        BufferLedger.record(label, virtualBytes: aligned, residentBytes: 0)
    }

    /// Ensure physical heap pages are mapped for `[0, byteCount)`.
    /// Growing maps only the newly needed tail pages; shrinking is a no-op (use `unmapTail`).
    public func map(until byteCount: Int) throws {
        guard byteCount <= virtualLength else {
            throw MetalSparseError.capacityExceeded(requested: byteCount, capacity: virtualLength)
        }
        if byteCount <= mappedBytesRequested { return }

        let pageBytes = context.heaps.pageSizeBytes
        let totalPages = virtualLength / pageBytes
        let oldPages = mappedPages
        let requestedPages = (byteCount + pageBytes - 1) / pageBytes
        let newPages = min(requestedPages, tailMappedStartPage ?? totalPages)
        if newPages > oldPages {
            let newBatches = try context.heaps.allocate(pages: newPages - oldPages)
            var currentPage = oldPages
            for batch in newBatches {
                let count = batch.pageRange.count
                let op = MTL4UpdateSparseBufferMappingOperation(
                    mode: .map,
                    bufferRange: NSRange(location: currentPage, length: count),
                    heapOffset: batch.pageRange.lowerBound
                )
                context.sparseQueue.updateMappings(
                    buffer: mtlBuffer,
                    heap: batch.heap,
                    operations: [op]
                )
                currentPage += count
            }
            context.markDidOps()
            batches.append(contentsOf: newBatches)
            mappedPages = newPages
            BufferLedger.adjustResident(label, delta: (newPages - oldPages) * pageBytes)
        }
        mappedBytesRequested = byteCount
    }

    /// Map a fixed tail region `[byteOffset, virtualLength)` independently of the growing prefix.
    /// Used when a buffer has a sparse inline prefix followed by a fixed-offset overflow arena.
    public func mapTail(from byteOffset: Int) throws {
        guard byteOffset >= 0, byteOffset <= virtualLength else {
            throw MetalSparseError.capacityExceeded(requested: byteOffset, capacity: virtualLength)
        }
        let pageBytes = context.heaps.pageSizeBytes
        let totalPages = virtualLength / pageBytes
        let startPage = max(mappedPages, byteOffset / pageBytes)
        let currentEnd = tailMappedStartPage ?? totalPages
        guard startPage < currentEnd else { return }
        let count = currentEnd - startPage
        let newBatches = try context.heaps.allocate(pages: count)
        var currentPage = startPage
        for batch in newBatches {
            let len = batch.pageRange.count
            let op = MTL4UpdateSparseBufferMappingOperation(
                mode: .map,
                bufferRange: NSRange(location: currentPage, length: len),
                heapOffset: batch.pageRange.lowerBound
            )
            context.sparseQueue.updateMappings(
                buffer: mtlBuffer,
                heap: batch.heap,
                operations: [op]
            )
            currentPage += len
        }
        context.markDidOps()
        tailBatches.append(contentsOf: newBatches)
        tailMappedStartPage = startPage
        BufferLedger.adjustResident(label, delta: count * pageBytes)
    }

    /// Unmap tail pages above `byteCount` and return them to the heap pool once the GPU completes
    /// the unmap. Caller must ensure no in-flight GPU work reads or writes `[byteCount, mappedLength)`.
    public func unmapTail(downTo byteCount: Int) {
        let clamped = max(0, min(byteCount, mappedBytesRequested))
        let pageBytes = context.heaps.pageSizeBytes
        let targetPages = clamped == 0 ? 0 : (clamped + pageBytes - 1) / pageBytes
        guard targetPages < mappedPages else {
            mappedBytesRequested = clamped
            return
        }

        // Split `batches` at `targetPages`.
        var kept: [MetalSparsePageBatch] = []
        var released: [MetalSparsePageBatch] = []
        var cursor = 0
        for batch in batches {
            let next = cursor + batch.pageRange.count
            if next <= targetPages {
                kept.append(batch)
            } else if cursor >= targetPages {
                released.append(batch)
            } else {
                // This batch straddles `targetPages`: keep the whole batch mapped so we never
                // partially split a `MetalSparsePageBatch` ownership range.
                kept.append(batch)
            }
            cursor = next
        }

        let actualKeptPages = kept.reduce(0) { $0 + $1.pageRange.count }
        guard actualKeptPages < mappedPages else {
            mappedBytesRequested = clamped
            return
        }
        let unmapRange = actualKeptPages..<mappedPages
        batches = kept
        mappedPages = actualKeptPages
        mappedBytesRequested = min(clamped, actualKeptPages * pageBytes)
        BufferLedger.adjustResident(label, delta: -unmapRange.count * pageBytes)
        context.unmapPages(
            buffer: mtlBuffer,
            pageRange: unmapRange,
            keepAlive: DeferredRelease(buffer: mtlBuffer, batches: released)
        )
    }

    /// Explicitly mark this sparse buffer and its backing heaps as used on an encoder.
    /// Needed when encoding into an external `MTLCommandBuffer` (for example, an MLX stream queue)
    /// that does not have `context.residencySet` attached.
    public func useResources(
        on encoder: MTLComputeCommandEncoder,
        usage: MTLResourceUsage = [.read, .write]
    ) {
        encoder.useResource(mtlBuffer, usage: usage)
        var seen = Set<ObjectIdentifier>()
        for batch in batches {
            let id = ObjectIdentifier(batch.heap)
            if seen.insert(id).inserted {
                encoder.useHeap(batch.heap)
            }
        }
        for batch in tailBatches {
            let id = ObjectIdentifier(batch.heap)
            if seen.insert(id).inserted {
                encoder.useHeap(batch.heap)
            }
        }
    }

    deinit {
        var deferredRemoval = false
        if mappedPages > 0 {
            let pagesToUnmap = 0..<mappedPages
            let released = batches
            batches = []
            BufferLedger.adjustResident(label, delta: -mappedPages * context.heaps.pageSizeBytes)
            let removeHere = tailMappedStartPage == nil || tailBatches.isEmpty
            deferredRemoval = removeHere
            context.unmapPages(
                buffer: mtlBuffer,
                pageRange: pagesToUnmap,
                keepAlive: DeferredRelease(
                    context: removeHere ? context : nil,
                    buffer: mtlBuffer,
                    batches: released,
                    removeFromResidency: removeHere
                )
            )
        }
        if let start = tailMappedStartPage, !tailBatches.isEmpty {
            let totalPages = virtualLength / context.heaps.pageSizeBytes
            let released = tailBatches
            tailBatches = []
            BufferLedger.adjustResident(label, delta: -(totalPages - start) * context.heaps.pageSizeBytes)
            deferredRemoval = true
            context.unmapPages(
                buffer: mtlBuffer,
                pageRange: start..<totalPages,
                keepAlive: DeferredRelease(
                    context: context,
                    buffer: mtlBuffer,
                    batches: released,
                    removeFromResidency: true
                )
            )
        }
        if !deferredRemoval {
            context.removeResidencyAllocation(mtlBuffer)
        }
    }
}
