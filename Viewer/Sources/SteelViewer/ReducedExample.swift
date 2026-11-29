#if compiler(>=6.2)
import Foundation
import simd
import SteelMetal

enum ReducedExample: String, CaseIterable {
    case beam, sheet, solid

    var name: String {
        switch self {
        case .beam: return "Bending beam"
        case .sheet: return "Twisting sheet"
        case .solid: return "Compressing solid"
        }
    }

    var size: SIMD3<Float> {
        switch self {
        case .beam: return SIMD3(0.38, 0.053, 0.053)
        case .sheet: return SIMD3(0.33, 0.19, 0.014)
        case .solid: return SIMD3(0.23, 0.15, 0.15)
        }
    }

    // Packed sRGB for the skinned surface vertex format.
    var color: UInt32 {
        switch self {
        case .beam: return 0x40A7A0
        case .sheet: return 0xE8A24A
        case .solid: return 0xB381B0
        }
    }

    var initialCoordinate: Float {
        switch self {
        case .beam: return 0.21
        case .sheet: return 0.79
        case .solid: return 0.21
        }
    }

    private var shearModulus: Float {
        switch self {
        case .beam: return 420
        case .sheet: return 240
        case .solid: return 125
        }
    }

    private func sectionScale(_ parameter: Float) -> Float {
        self == .solid ? 0.78 + 0.22 * sin(.pi * parameter) : 1
    }

    func surface() -> (vertices: [SIMD3<Float>], triangles: [SIMD3<UInt32>]) {
        let axialSegments = 24
        let ringSize = 32
        let halfWidth = size.y / 2
        let halfHeight = size.z / 2
        var vertices: [SIMD3<Float>] = []
        var triangles: [SIMD3<UInt32>] = []

        func sectionCoordinate(_ value: Float) -> Float {
            guard self == .sheet else { return value }
            let rounded = pow(abs(value), 0.35)
            return value < 0 ? -rounded : rounded
        }

        for ring in 0...axialSegments {
            let parameter = Float(ring) / Float(axialSegments)
            for corner in 0..<ringSize {
                let angle = 2 * Float.pi * Float(corner) / Float(ringSize)
                let radius = sectionScale(parameter)
                vertices.append(SIMD3(size.x * parameter, radius * halfWidth * sectionCoordinate(cos(angle)),
                                      radius * halfHeight * sectionCoordinate(sin(angle))))
            }
        }
        for ring in 0..<axialSegments {
            for corner in 0..<ringSize {
                let lower = UInt32(ring * ringSize + corner)
                let lowerNext = UInt32(ring * ringSize + (corner + 1) % ringSize)
                let upper = lower + UInt32(ringSize)
                let upperNext = lowerNext + UInt32(ringSize)
                triangles.append(SIMD3(lower, lowerNext, upper))
                triangles.append(SIMD3(lowerNext, upperNext, upper))
            }
        }
        // Give the flat end caps their own vertex normals.
        for ring in [0, axialSegments] {
            let start = UInt32(vertices.count)
            let first = ring * ringSize
            let cap = Array(vertices[first..<(first + ringSize)])
            vertices.append(contentsOf: cap)
            let center = UInt32(vertices.count)
            vertices.append(SIMD3(cap[0].x, 0, 0))
            for corner in 0..<ringSize {
                let current = start + UInt32(corner)
                let next = start + UInt32((corner + 1) % ringSize)
                triangles.append(ring == 0 ? SIMD3(center, next, current) : SIMD3(center, current, next))
            }
        }
        return (vertices, triangles)
    }

    // One displacement mode, followed by its three spatial derivatives per
    // component. The fields vanish at the fixed end, x = 0.
    private func mode(at point: SIMD3<Float>) -> [Float] {
        let length = size.x
        let arc = point.x / length
        let y = point.y
        let z = point.z
        switch self {
        case .beam:
            return [-2 * arc * z, 0, length * arc * arc,
                    -2 * z / length, 0, -2 * arc,
                    0, 0, 0,
                    2 * arc, 0, 0]
        case .sheet:
            return [0, -arc * z, arc * y,
                    0, 0, 0,
                    -z / length, 0, -arc,
                    y / length, arc, 0]
        case .solid:
            return [-length * arc * (0.6 + 0.4 * arc), 0.6 * arc * y, 0.6 * arc * z,
                    -(0.6 + 0.8 * arc), 0, 0,
                    0.6 * y / length, 0.6 * arc, 0,
                    0.6 * z / length, 0, 0.6 * arc]
        }
    }

    /// Build the same standalone asset tables that the solver loads for any body.
    func asset(vertices: [SIMD3<Float>]) throws -> SteelReducedAsset {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }

        func write<T>(_ name: String, _ values: [T]) throws {
            try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent(name + ".bin")) }
        }

        var cubature: [SIMD3<Float>] = []
        var weights: [Float] = []
        let sectionArea: Float = self == .sheet ? size.y * size.z : .pi * size.y * size.z / 4
        let axialSamples = 12
        for slice in 0..<axialSamples {
            let arc = (Float(slice) + 0.5) / Float(axialSamples)
            let scale = sectionScale(arc)
            for row in -1...1 {
                for column in -1...1 {
                    cubature.append(SIMD3(size.x * arc, size.y * scale * Float(row) / 3,
                                          size.z * scale * Float(column) / 3))
                    weights.append(sectionArea * scale * scale * size.x / Float(9 * axialSamples))
                }
            }
        }
        let points = cubature + vertices
        let header: [String: Any] = [
            "format": "steel_reduced_v1", "cubature": cubature.count, "listed": vertices.count,
            "nodes": 1, "internal": 1, "modes": 1, "mode_offset": 0, "framed": 0,
            "dofs": 1, "order": 0, "frame_words": 52, "pairs": points.count,
        ]
        try JSONSerialization.data(withJSONObject: header).write(to: directory.appendingPathComponent("header.json"))
        try write("positions", points.flatMap { [$0.x, $0.y, $0.z] })
        try write("weights", weights)
        try write("material", cubature.flatMap { _ in [shearModulus, 2 * shearModulus] })
        try write("density_at_points", [Float](repeating: 1050, count: cubature.count))
        try write("pair_offsets", (0...points.count).map(Int32.init))
        try write("pair_nodes", [Int32](repeating: 0, count: points.count))
        let weight: [Float] = [1, 0, 0, 0]
        try write("pair_weights", points.flatMap { _ in weight })
        var frame = [Float](repeating: 0, count: 52)
        frame[16] = 1
        frame[32] = 1
        frame[48] = 1
        try write("pair_frames", points.flatMap { _ in frame })
        try write("pair_modes", points.flatMap(mode(at:)))
        try write("node_parents", [Int32(-1)])
        try write("node_clamped", [Int32(0)])
        try write("node_coordinates", [Int32](repeating: -1, count: 12))
        try write("node_attachments", [Float](repeating: 0, count: 3))
        try write("node_attachment_frames", [Float](repeating: 0, count: 52))
        try write("node_attachment_columns", [Float](repeating: 0, count: 9))
        try write("node_attachment_modes", [Float](repeating: 0, count: 3))
        return try SteelReducedAsset(contentsOf: directory)
    }
}
#endif
