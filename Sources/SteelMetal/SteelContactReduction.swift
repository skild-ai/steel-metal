import simd
import SteelCore

/// Authored terrain coordinates used to select one deepest contact per occupied voxel.
public struct SteelTerrainContactGrid: Sendable {
    public let lower, upper: SIMD3<Float>
    public let dimensions: SIMD3<Int32>
    public var frame: Transform

    public init(lower: SIMD3<Float>, upper: SIMD3<Float>, frame: Transform = .identity) {
        self.lower = lower
        self.upper = upper
        self.frame = frame
        let size = simd_max(SIMD3<Double>(upper) - SIMD3<Double>(lower), SIMD3(repeating: 1e-6))
        let span = max(pow(size.x * size.y * size.z / 100, 1.0 / 3), 1e-6)
        var n = SIMD3<Int32>(clamping: SIMD3<Int>([size.x, size.y, size.z].map { Int(min(100, max(1, ($0 / span).rounded(.toNearestOrEven)))) }))
        while n.x * n.y * n.z > 100 {
            if n.x >= n.y && n.x >= n.z { n.x -= 1 }
            else if n.y >= n.z { n.y -= 1 }
            else { n.z -= 1 }
        }
        dimensions = n
    }

    func packed(source: Int) -> [SIMD4<Float>] {
        let size = upper - lower
        let scales = SIMD3<Float>((0..<3).map { size[$0] > 1e-6 ? Float(dimensions[$0]) / size[$0] : 0 })
        let code = dimensions.x | (dimensions.y << 7) | (dimensions.z << 14)
        return [SIMD4(frame.position, Float(source + 1)), frame.rotation.vector, SIMD4(lower, Float(code)),
                SIMD4(scales, simd_length(size) * 0.0001)]
    }
}

/// The witness set consumed by constraint assembly. Compact support polygons
/// apply to compound body pairs. Spatial extremes preserve distinct material,
/// direction, separation and position groups within a body pair.
public enum SteelContactReductionPolicy: Int, Sendable {
    case allWitnesses
    case supportPolygon
    case spatialExtremes

    public static let defaultCellSize = 0.06

    func cellSizeError(_ size: Float) -> String? {
        guard size.isFinite, size > 0 else { return "body_pair_cell_size must be finite and positive" }
        if self != .spatialExtremes && size != Float(Self.defaultCellSize) {
            return "body_pair_cell_size requires spatial body-pair reduction"
        }
        return nil
    }
}

/// Raw shape coefficients retained when a contact dimension suppresses angular rows.
public struct SteelShapeAngularMaterial: Sendable {
    public var coefficients: SIMD2<Float>
    public var dimension: Int?
    public init(_ coefficients: SIMD2<Float>, dimension: Int? = nil) {
        self.coefficients = coefficients
        self.dimension = dimension
    }
    public var resolvedDimension: Int { dimension ?? (coefficients.y > 0 ? 6 : (coefficients.x > 0 ? 4 : 3)) }
    public var effective: SIMD2<Float> {
        SIMD2(resolvedDimension >= 4 ? coefficients.x : 0, resolvedDimension >= 6 ? coefficients.y : 0)
    }
    func validateRows(available: Bool, fixedNormal: Bool) throws {
        if resolvedDimension >= 4 && !available {
            throw SteelConfigurationError.unsupported("angular friction rows require a shape with condim >= 4 or an override at construction")
        }
        if effective != .zero && !fixedNormal {
            throw SteelConfigurationError.unsupported("torsional and rolling friction require the fixed-normal friction law")
        }
    }

    func applying(_ update: SteelShapeMaterialUpdate) -> Self {
        Self(SIMD2(update.torsionalFriction ?? coefficients.x, update.rollingFriction ?? coefficients.y),
             dimension: update.contactDimension ?? resolvedDimension)
    }
}

/// Material identity used when editing the Coulomb coefficients and restitution of a collider.
/// Other coefficients remain part of its group key after either field changes.
public struct SteelContactReductionMaterial: Sendable {
    var friction, dynamicFriction, restitution: Float
    var angular: SteelShapeAngularMaterial
    var adhesion, torsionRadius: Float
    var generationGap: Double?
    let other: [Double?]

    public init(friction: Float = 0, dynamicFriction: Float? = nil, restitution: Float = 0,
                angular: SteelShapeAngularMaterial = .init(.zero), adhesion: Float = 0, torsionRadius: Float = 0, generationGap: Double? = nil, other: [Double?] = []) {
        self.friction = friction
        self.dynamicFriction = dynamicFriction ?? friction
        self.restitution = restitution
        self.angular = angular
        self.adhesion = adhesion
        self.torsionRadius = torsionRadius
        self.generationGap = generationGap
        self.other = other
    }

    var key: [Double?] { [Double(friction), Double(dynamicFriction), Double(restitution), Double(angular.coefficients.x),
                          Double(angular.coefficients.y), Double(angular.resolvedDimension), Double(adhesion), Double(torsionRadius), generationGap] + other }
}

extension SteelModel {
    /// Call after binding collider ownership. Explicit groups assigned directly stay fixed.
    public mutating func setContactReductionMaterials(_ materials: [SteelContactReductionMaterial]) {
        precondition(materials.count == contactBodyOfShape.count)
        contactReductionGroups = reductionGroups(for: materials)
        var bodies: Set<Int32> = []
        if contactBodyOfShape.contains(where: { $0 >= 0 && !bodies.insert($0).inserted }) {
            contactReductionMaterials = materials
        }
    }

    func reductionGroups(for materials: [SteelContactReductionMaterial]) -> [UInt32] {
        SteelContactReduction.groups(for: Array(materials.indices), body: { Int(contactBodyOfShape[$0]) },
                                     material: { materials[$0].key })
    }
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
