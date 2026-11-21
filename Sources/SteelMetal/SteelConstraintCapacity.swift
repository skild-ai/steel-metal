import Foundation
import Metal

extension SteelResidentSolver {
    func clearConstraintFlags(_ worlds: [Int], global: Bool) {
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
    }

    /// World entries followed by the global entry. Bits 0–2 name the row families;
    /// bit 3 names a dropped producer contact or a physical row-storage overflow.
    public func constraintOverflow() throws -> [UInt32] {
        try synchronize()
        return liveConstraintFlags()
    }

    func liveConstraintFlags() -> [UInt32] {
        let w = model.worldCount
        let flags = solver.constraintAccounting?.contents().assumingMemoryBound(to: UInt32.self)
        return (0...w).map { (flags?[$0] ?? 0) | (stickyLegacyCapacity.isEmpty ? 0 : stickyLegacyCapacity[$0]) }
    }

    public func checkConstraintCapacity() throws {
        if try constraintOverflow().contains(where: { $0 != 0 }) {
            throw SteelConfigurationError.unsupported("constraint capacity exceeded: dropped contacts or constraint rows")
        }
    }
}
