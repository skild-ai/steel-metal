/// The witness set consumed by constraint assembly. Compact support polygons
/// apply to compound body pairs. Spatial extremes preserve distinct material,
/// direction, separation and position groups within a body pair.
public enum SteelContactReductionPolicy: Int, Sendable {
    case allWitnesses
    case supportPolygon
    case spatialExtremes
}

/// Assign stable groups in collider order. Each static collider owns a distinct
/// group. Dynamic colliders share a group when their body and material agree.
public enum SteelContactReduction {
    public static func groups<Shape>(
        for shapes: [Shape], body: (Shape) -> Int, material: (Shape) -> [Double?]
    ) -> [UInt32] {
        var known: [[Double?]: UInt32] = [:]
        var next: UInt32 = 0
        return shapes.map { shape in
            if body(shape) >= 0 {
                let key = [Double(body(shape))] + material(shape)
                if let group = known[key] { return group }
                known[key] = next
            }
            defer { next += 1 }
            return next
        }
    }
}
