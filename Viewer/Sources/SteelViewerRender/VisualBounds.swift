// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

extension VisualGeometry {
    /// Radius of a sphere around the shape frame's origin that contains the shape.
    var boundingRadius: Float {
        switch self {
        case .box(let size): return simd_length(size) / 2
        case .sphere(let radius): return radius
        case .capsule(let length, let radius): return length / 2 + radius
        case .torus(let major, let minor): return major + minor
        case .mesh(let vertices, _, _): return vertices.map(simd_length).max() ?? 0
        }
    }
}

extension VisualScene {
    /// Axis-aligned bounds of world 0's shapes with the given body poses (world 0 first, solver
    /// order), or nil when there are no shapes. Conservative: each shape counts as its bounding sphere.
    public func bounds(poses: [Transform]) -> (lower: SIMD3<Float>, upper: SIMD3<Float>)? {
        var lower = SIMD3<Float>(repeating: .infinity), upper = -lower
        for shape in shapes {
            let frame: Transform
            switch shape.attachment {
            case .world: frame = shape.transform
            case .body(let body):
                guard poses.indices.contains(body) else { continue }
                frame = poses[body] * shape.transform
            }
            let radius = shape.geometry.boundingRadius
            guard frame.position.x.isFinite, frame.position.y.isFinite, frame.position.z.isFinite, radius.isFinite
            else { continue }
            lower = simd_min(lower, frame.position - radius)
            upper = simd_max(upper, frame.position + radius)
        }
        return lower.x <= upper.x ? (lower, upper) : nil
    }
}

/// Presentation layout of batched worlds: a square grid in the xy plane, centred on world 0's
/// place. Offsets are display only; the worlds simulate at the same place.
public enum WorldGrid {
    /// Offset of every world, `spacing` apart, row-major from the grid's corner.
    public static func offsets(worlds: Int, spacing: Float) -> [SIMD3<Float>] {
        let columns = Int(Double(worlds).squareRoot().rounded(.up))
        let rows = (worlds + columns - 1) / max(columns, 1)
        let center = SIMD2<Float>(Float(columns - 1), Float(rows - 1)) * spacing / 2
        return (0..<worlds).map { world in
            SIMD3(Float(world % columns) * spacing - center.x, Float(world / columns) * spacing - center.y, 0)
        }
    }

    /// Grid spacing that keeps worlds with the given horizontal extent apart.
    public static func spacing(extent: SIMD2<Float>) -> Float {
        max(extent.x, extent.y, 0.5) * 1.25
    }
}
