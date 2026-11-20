import Foundation
import Metal

struct SteelConstraintWarnings {
    var enabled = true
    private var emitted: UInt32 = 0

    mutating func report(_ flags: [UInt32]) {
        for (i, name) in ["articulation", "matrix-free", "propagation"].enumerated() {
            let bit = UInt32(1) << i
            if emitted & bit == 0, let w = flags.firstIndex(where: { $0 & bit != 0 }) {
                let message = "Warning: Steel \(name) constraint-row overflow in world \(w): contact or constraint rows exceeded capacity.\n"
                FileHandle.standardOutput.write(Data(message.utf8))
                emitted |= bit
            }
        }
    }

    var pending: Bool { enabled && emitted != 7 }
}

extension SteelResidentSolver {
    func clearConstraintFlags(_ worlds: [Int], global: Bool) {
        capturedCapacity?.1.waitUntilCompleted()
        let flags = solver.constraintAccounting?.contents().assumingMemoryBound(to: UInt32.self)
        for w in worlds {
            (solver.bRunDiagnostics.contents() + w * 16).initializeMemory(as: UInt32.self, repeating: 0, count: 4)
            if solver.articulatedTorsionK != nil {
                solver.bRunDiagnostics.contents().assumingMemoryBound(to: UInt32.self)[4 * model.worldCount + w] = 0
            }
            if let diagnostics = contactGuard?.diagnostics {
                (diagnostics.contents() + w * 8).initializeMemory(as: UInt32.self, repeating: 0, count: 2)
            }
            flags?[w] = 0
            if !stickyLegacyCapacity.isEmpty { stickyLegacyCapacity[w] = 0 }
        }
        // completeRuns() latched a whole-stream loss into each live slot before reset.
        if let errors = preparation?.errors.contents().assumingMemoryBound(to: UInt32.self) { errors.pointee &= ~UInt32(16) }
        if global {
            flags?[model.worldCount] = 0
            if !stickyLegacyCapacity.isEmpty { stickyLegacyCapacity[model.worldCount] = 0 }
        }
        if checkedCapacitySnapshot { capacityAfterReset = liveConstraintFlags() }
    }

    /// Copy live flags, run diagnostics and producer diagnostics in queue order.
    public func snapshotConstraintStatus() throws {
        let w = model.worldCount, size = (8 * w + 3) * 4
        guard let copy = solver.device.makeBuffer(length: size, options: .storageModeShared),
              let command = solver.queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        memset(copy.contents(), 0, size)
        if !stickyLegacyCapacity.isEmpty {
            stickyLegacyCapacity.withUnsafeBytes { copy.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        if let flags = solver.constraintAccounting {
            blit.copy(from: flags, sourceOffset: 0, to: copy, destinationOffset: (w + 1) * 4, size: (w + 1) * 4)
        }
        blit.copy(from: solver.bRunDiagnostics, sourceOffset: 0, to: copy, destinationOffset: (2 * w + 2) * 4, size: w * 16)
        if let guardBuffer = contactGuard?.diagnostics {
            blit.copy(from: guardBuffer, sourceOffset: 0, to: copy, destinationOffset: (6 * w + 2) * 4, size: w * 8)
        }
        if let globalErrors = preparation?.errors {
            blit.copy(from: globalErrors, sourceOffset: 0, to: copy, destinationOffset: size - 4, size: 4)
        }
        blit.endEncoding()
        command.commit()
        capturedCapacity = (copy, command)
        checkedCapacitySnapshot = false
        capacityAfterReset = nil
    }

    /// World entries followed by the global entry. Bits 0–2 name the row families;
    /// bit 3 names a dropped producer contact or a physical row-storage overflow.
    public func constraintOverflow(snapshot: Bool = false) throws -> [UInt32] {
        let w = model.worldCount
        if snapshot {
            guard let (copy, command) = capturedCapacity else {
                throw SteelConfigurationError.unsupported("call snapshot_constraint_status before checking its snapshot")
            }
            checkedCapacitySnapshot = true
            if let capacityAfterReset { return capacityAfterReset }
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            let words = copy.contents().assumingMemoryBound(to: UInt32.self)
            let globalLoss = words[8 * w + 2] & 16 != 0 ? UInt32(8) : 0
            var result = (0...w).map { words[$0] | words[w + 1 + $0] | globalLoss }
            for i in 0..<w {
                let r = 2 * w + 2 + 4 * i, c = 6 * w + 2 + 2 * i
                if words[r] > words[r + 1] || words[c] != 0 { result[i] |= 8 }
            }
            return result
        }
        try synchronize()
        return liveConstraintFlags()
    }

    func liveConstraintFlags() -> [UInt32] {
        let w = model.worldCount
        let flags = solver.constraintAccounting?.contents().assumingMemoryBound(to: UInt32.self)
        return (0...w).map { (flags?[$0] ?? 0) | (stickyLegacyCapacity.isEmpty ? 0 : stickyLegacyCapacity[$0]) }
    }

    public func checkConstraintCapacity(snapshot: Bool = false) throws {
        if try constraintOverflow(snapshot: snapshot).contains(where: { $0 != 0 }) {
            throw SteelConfigurationError.unsupported("constraint capacity exceeded: dropped contacts or constraint rows")
        }
    }

    public func constraintRowWatermarks() throws -> [UInt32] {
        guard let accounting = solver.constraintAccounting, solver.capacity.constraintFamilies?.rowWatermark == true
        else { return .init(repeating: 0, count: 16) }
        try synchronize()
        let start = accounting.contents().assumingMemoryBound(to: UInt32.self) + 2 * model.worldCount + 1
        return Array(UnsafeBufferPointer(start: start, count: 16))
    }
}
