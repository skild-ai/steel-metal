// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal

extension MTLDevice {
    /// A compute pipeline labelled with its function name (and `variant`), so per-dispatch
    /// profiles (`SteelDispatchProfiler`) can name the kernel. Same compiled code as
    /// `makeComputePipelineState(function:)`.
    package func makeLabeledPipeline(
        _ function: MTLFunction, variant: String? = nil,
        maxTotalThreadsPerThreadgroup: Int = 0
    ) throws -> MTLComputePipelineState {
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.label = variant.map { "\(function.name)[\($0)]" } ?? function.name
        if maxTotalThreadsPerThreadgroup > 0 {
            descriptor.maxTotalThreadsPerThreadgroup = maxTotalThreadsPerThreadgroup
        }
        return try makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
    }
}

/// Runs `body` for every index in 0..<count on all cores and returns the results in order. Metal
/// compiles each pipeline in its own compiler process, so building pipelines this way overlaps
/// them instead of waiting for one after another. The first error is rethrown.
package func concurrentMap<T>(_ count: Int, _ body: (Int) throws -> T) throws -> [T] {
    var results = [Result<T, Error>?](repeating: nil, count: count)
    let lock = NSLock()
    DispatchQueue.concurrentPerform(iterations: count) { index in
        let result = Result { try body(index) }
        lock.lock()
        results[index] = result
        lock.unlock()
    }
    return try results.map { try $0!.get() }
}
