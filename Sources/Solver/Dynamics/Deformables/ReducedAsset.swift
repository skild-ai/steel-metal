// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene

enum ReducedLimits {
    static let maximumCoordinates = 384
    static let onChipCoordinates = 82
    static let panelColumns = 16
}

public enum SteelReducedError: Error, CustomStringConvertible {
    case invalidAsset(String)
    case invalidInput(String)
    case unavailable(String)
    case failedSubstep

    public var description: String {
        switch self {
        case .invalidAsset(let reason): return "invalid reduced asset: \(reason)"
        case .invalidInput(let reason): return "invalid reduced solver input: \(reason)"
        case .unavailable(let reason): return "reduced solver unavailable: \(reason)"
        case .failedSubstep: return "reduced solver stopped at the last committed substep"
        }
    }
}

/// A prepared material map and its volume quadrature, in SI units.
/// The asset may contain fixed material probes for loads and Jacobian queries.
public struct SteelReducedAsset: Sendable {
    struct Header: Decodable, Sendable {
        let format: String
        let cubature, listed, nodes, modes, modeOffset, framed, dofs, order, frameWords, pairs: Int
        let internalDOFs: Int

        enum CodingKeys: String, CodingKey {
            case format, cubature, listed, nodes, modes, framed, dofs, order, pairs
            case internalDOFs = "internal", modeOffset = "mode_offset", frameWords = "frame_words"
        }
    }

    let header: Header
    let model: [Int32]
    let material: [Float]
    let weights, densities: [Float]
    let maxPairs: Int
    let cubatureTiles: [UInt64]

    public var coordinateCount: Int { header.dofs }
    public var pointCount: Int { header.listed }
    public var cubatureCount: Int { header.cubature }

    public init(contentsOf directory: URL) throws {
        let h = try JSONDecoder().decode(Header.self, from: Data(contentsOf: directory.appendingPathComponent("header.json")))
        // The evaluator fits a 48-node mask; the panel factorization supports up to 384 coordinates.
        guard h.format == "steel_reduced_v1",
              (1...ReducedLimits.maximumCoordinates).contains(h.dofs), (0...h.dofs).contains(h.internalDOFs),
              (0...h.internalDOFs).contains(h.modeOffset), (0...h.internalDOFs).contains(h.modes),
              h.modeOffset + h.modes == h.internalDOFs,
              (0...1).contains(h.framed), h.internalDOFs + 6 * h.framed == h.dofs,
              (1...48).contains(h.nodes), (0...6).contains(h.order), h.frameWords == 52 + 48 * h.order,
              (1...1_000_000).contains(h.cubature), (0...1_000_000).contains(h.listed),
              (1...16_000_000).contains(h.pairs) else {
            throw SteelReducedError.invalidAsset("unsupported dimensions or version")
        }
        let points = h.cubature + h.listed
        // The word indices mirror the evaluator's model header.
        var ints = [Int32](repeating: 0, count: 48)
        var floats = [Float]()
        func data(_ name: String, _ count: Int) throws -> Data {
            let url = directory.appendingPathComponent(name + ".bin")
            let bytes = try Data(contentsOf: url, options: .mappedIfSafe)
            guard bytes.count == count * 4, bytes.count <= Int(Int32.max) else {
                throw SteelReducedError.invalidAsset("incorrect byte count in \(name)")
            }
            return bytes
        }
        func integers(_ name: String, _ count: Int) throws -> [Int32] {
            let bytes = try data(name, count)
            return bytes.withUnsafeBytes { raw in
                (0..<count).map { Int32(littleEndian: raw.loadUnaligned(fromByteOffset: 4 * $0, as: Int32.self)) }
            }
        }
        func scalars(_ name: String, _ count: Int) throws -> [Float] {
            let bytes = try data(name, count)
            var values = [Float](repeating: 0, count: count)
            _ = values.withUnsafeMutableBytes { bytes.copyBytes(to: $0) }
            guard values.allSatisfy(\.isFinite) else {
                throw SteelReducedError.invalidAsset("nonfinite values in \(name)")
            }
            return values
        }
        func addInts(_ a: [Int32], _ word: Int) {
            while !ints.count.isMultiple(of: 4) { ints.append(0) }
            ints[word] = Int32(ints.count)
            ints.append(contentsOf: a)
        }
        func addFloats(_ a: [Float], _ word: Int) throws {
            while !floats.count.isMultiple(of: 4) { floats.append(0) }
            guard floats.count + a.count <= Int(Int32.max) / 4 else {
                throw SteelReducedError.invalidAsset("material map exceeds the GPU table size")
            }
            ints[word] = Int32(floats.count)
            floats.append(contentsOf: a)
        }
        let offsets = try integers("pair_offsets", points + 1).map(Int.init)
        guard offsets.first == 0, offsets.last == h.pairs,
              offsets.allSatisfy({ (0...h.pairs).contains($0) }) else {
            throw SteelReducedError.invalidAsset("invalid point pair offsets")
        }
        let counts = zip(offsets, offsets.dropFirst()).map { $1 - $0 }
        guard counts.allSatisfy({ (1...16).contains($0) }) else {
            throw SteelReducedError.invalidAsset("each sample requires one to sixteen map contributions")
        }
        let nodes = try integers("pair_nodes", h.pairs)
        let parents = try integers("node_parents", h.nodes)
        let coordinates = try integers("node_coordinates", 12 * h.nodes)
        let clamped = try integers("node_clamped", h.nodes)
        guard nodes.allSatisfy({ 0 <= $0 && $0 < h.nodes }),
              parents.enumerated().allSatisfy({ $0.element >= -1 && $0.element < $0.offset }),
              coordinates.allSatisfy({ $0 >= -1 && $0 < h.modeOffset }),
              clamped.allSatisfy({ $0 == 0 || $0 == 1 }) else {
            throw SteelReducedError.invalidAsset("invalid skeleton or coordinate index")
        }
        let volume = try scalars("weights", h.cubature)
        let density = try scalars("density_at_points", h.cubature)
        let mat = try scalars("material", 2 * h.cubature)
        guard zip(volume, density).allSatisfy({ $0 > 0 && $1 > 0 && ($0 * $1).isNormal }),
              (0..<h.cubature).allSatisfy({
                  let mu = mat[2 * $0], lambda = mat[2 * $0 + 1]
                  return mu > 0 && lambda > -(2 * mu / 3) && (lambda + mu).isFinite
              }) else {
            throw SteelReducedError.invalidAsset("quadrature masses and material coefficients must be physical")
        }
        let frames = try scalars("pair_frames", h.pairs * h.frameWords)
        let pairWeights = try scalars("pair_weights", 4 * h.pairs)
        ints.replaceSubrange(0..<10, with: [h.cubature, h.listed, h.nodes, h.internalDOFs, h.modes,
                                            h.modeOffset, h.framed, h.dofs, h.order, h.frameWords].map(Int32.init))
        try addFloats(scalars("positions", 3 * points), 10)
        try addFloats(volume, 11)
        try addFloats(mat, 12)
        try addFloats(density, 13)
        addInts(offsets.map(Int32.init), 14)
        addInts(nodes, 15)
        try addFloats(pairWeights, 16)
        try addFloats(frames, 17)
        try addFloats(scalars("pair_modes", 12 * h.modes * h.pairs), 18)
        addInts(parents, 19)
        addInts(clamped, 20)
        addInts(coordinates, 21)
        try addFloats(scalars("node_attachments", 3 * h.nodes), 22)
        try addFloats(scalars("node_attachment_frames", h.nodes * h.frameWords), 23)
        try addFloats(scalars("node_attachment_columns", 9 * h.nodes), 24)
        try addFloats(scalars("node_attachment_modes", 3 * h.nodes * h.modes), 25)
        addInts([Int32](repeating: -1, count: max(1, h.listed)), 26)

        var columnNode = [Int32](repeating: -1, count: h.internalDOFs)
        for (slot, coord) in coordinates.enumerated() where coord >= 0 {
            guard columnNode[Int(coord)] == -1 else {
                throw SteelReducedError.invalidAsset("a skeletal coordinate belongs to more than one node")
            }
            columnNode[Int(coord)] = Int32(slot / 12)
        }
        var pointMasks = [Int32]()
        var tiles = [UInt64](repeating: 0, count: h.cubature)
        for p in 0..<points {
            var mask: UInt64 = 0
            for e in offsets[p]..<offsets[p + 1] {
                var node = Int(nodes[e])
                while node >= 0 {
                    mask |= 1 << node
                    node = Int(parents[node])
                }
            }
            pointMasks.append(Int32(truncatingIfNeeded: mask))
            pointMasks.append(Int32(truncatingIfNeeded: mask >> 32))
            if p < h.cubature {
                for j in 0..<h.dofs {
                    let node = j < h.internalDOFs ? columnNode[j] : -1
                    if node < 0 || mask & (1 << node) != 0 { tiles[p] |= 1 << (j / 64) }
                }
            }
        }
        let ordering = tiles.indices.sorted { (tiles[$0], $0) < (tiles[$1], $1) }
        var ranks = [Int32](repeating: 0, count: h.cubature)
        for (rank, p) in ordering.enumerated() { ranks[p] = Int32(rank) }
        addInts(pointMasks, 28)
        addInts(columnNode, 29)
        addInts(ranks, 30)
        let maxPairCount = counts.max()!
        ints[31] = Int32(maxPairCount)
        try addFloats(stride(from: 0, to: frames.count, by: 4).map { frames[$0] }, 32)

        header = h
        model = ints
        material = floats
        maxPairs = maxPairCount
        weights = volume
        densities = density
        cubatureTiles = ordering.map { tiles[$0] }
    }
}
