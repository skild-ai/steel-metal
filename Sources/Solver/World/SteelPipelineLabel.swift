// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

extension MTLDevice {
    /// A compute pipeline labelled with its function name (and `variant`), so per-dispatch
    /// profiles (`SteelDispatchProfiler`) can name the kernel. Same compiled code as
    /// `makeComputePipelineState(function:)`.
    func makeLabeledPipeline(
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
