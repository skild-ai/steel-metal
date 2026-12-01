// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import XCTest
@testable import SteelMetal

final class SteelContactHistoryTests: XCTestCase {
    /// Different pairs deliberately use the same feature, including the
    /// value formerly reserved to mean that a row stores no impulse.
    func testHashCollisionsAndGenerationsKeepExactIdentities() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let source = try SteelShaderResources.source("Shared/ContactHistory") + """

        kernel void check_history(device atomic_uint* words [[buffer(0)]], device uint* result [[buffer(1)]]) {
            ContactHistoryTable table{words, words + 8, 4, 3};
            const ContactIdentity a{int2(2, 5), 0xffffffffu}, b{int2(3, 8), 0xffffffffu}, c{int2(2, 5), 0u};
            table.identify(0, 0, a);
            table.identify(0, 1, b);
            table.identify(0, 2, c);
            result[0] = table.claim(0, 0);
            result[1] = table.claim(0, 1);
            result[2] = table.claim(0, 2);
            result[3] = table.find(0, a);
            result[4] = table.find(0, b);
            result[5] = table.find(0, c);
            result[6] = table.find(1, a);
            table.identify(1, 0, b);
            result[7] = table.claim(1, 0);
            result[8] = table.find(1, a);
            result[9] = table.find(1, b);
        }
        """
        let slots = try probe(device, source: source, name: "check_history", words: 26, outputs: 10)
        XCTAssertEqual(slots, [3, 0, 1, 3, 0, 1, 4, 3, 4, 3])
    }

    func testPairedAndFlatManifoldsRetainIdenticalSupportWitnesses() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let source = try SteelShaderResources.serialSource() + """

        kernel void check_manifolds(device uint* scratch [[buffer(0)]], device uint* result [[buffer(1)]]) {
            device StagedPair* staged = reinterpret_cast<device StagedPair*>(scratch);
            device float4* flat = reinterpret_cast<device float4*>(scratch + 512);
            device int* bodyA = reinterpret_cast<device int*>(scratch + 800);
            device int* bodyB = bodyA + 2;
            device int* source = bodyB + 2;
            device atomic_uint* order = reinterpret_cast<device atomic_uint*>(scratch + 820);
            device atomic_uint* kept = order + 16;
            for (int q = 0; q < 2; ++q) {
                bodyA[q] = 0; bodyB[q] = 1; source[q] = q;
            }
            const float2 corners[] = {float2(-1,-1), float2(1,1), float2(1,-1), float2(-1,1)};
            for (int i = 0; i < 12; ++i) {
                const float3 p = float3(i < 4 ? corners[i] : float2(0.0625f * (i - 8), 0), 0);
                const float3 n(0,0,1);
                const float gap = i == 0 ? -0.125f : 0;
                device StagedContact& c = staged[i / 8].contacts[i % 8];
                c.pointA = float4(p - n * (0.5f * gap), 0);
                c.pointB = float4(p + n * (0.5f * gap), 0);
                c.normal = float4(n, 1);
                flat[5*i] = float4(p, gap);
                flat[5*i+1] = float4(n, 0);
                atomic_store_explicit(order + i, uint(i), memory_order_relaxed);
                atomic_store_explicit(kept + i, 1u, memory_order_relaxed);
            }
            reduce_support_polygon(SerialSupportPoints{bodyA, bodyB, source, staged, 0, 1}, 0, 2);
            reduce_support_polygon(FlatSupportPoints{flat, order, kept}, 0, 12);
            uint serial = 0, colored = 0;
            for (int i = 0; i < 12; ++i) {
                serial |= uint(staged[i / 8].contacts[i % 8].normal.w != 0) << i;
                colored |= atomic_load_explicit(kept + i, memory_order_relaxed) << i;
            }
            result[0] = serial;
            result[1] = colored;
        }
        """
        XCTAssertEqual(try probe(device, source: source, name: "check_manifolds", words: 900, outputs: 2), [15, 15])
    }

    private func probe(_ device: MTLDevice, source: String, name: String, words count: Int, outputs: Int) throws -> [UInt32] {
        let library = try device.makeLibrary(source: source, options: nil)
        let function = try XCTUnwrap(library.makeFunction(name: name))
        let pipeline = try device.makeComputePipelineState(function: function)
        let words = try XCTUnwrap(device.makeBuffer(length: count * 4, options: .storageModeShared))
        memset(words.contents(), 0, words.length)
        let result = try XCTUnwrap(device.makeBuffer(length: outputs * 4, options: .storageModeShared))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(words, offset: 0, index: 0)
        encoder.setBuffer(result, offset: 0, index: 1)
        let one = MTLSize(width: 1, height: 1, depth: 1)
        encoder.dispatchThreads(one, threadsPerThreadgroup: one)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        return Array(UnsafeBufferPointer(start: result.contents().assumingMemoryBound(to: UInt32.self), count: outputs))
    }
}
