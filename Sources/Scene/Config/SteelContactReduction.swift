// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

/// The witness set consumed by constraint assembly. Compact support polygons
/// apply to compound body pairs. Spatial extremes preserve distinct material,
/// direction, separation and position groups within a body pair.
public enum SteelContactReductionPolicy: Int, Sendable, Codable {
    case allWitnesses
    case supportPolygon
    case spatialExtremes

    public static let defaultCellSize = 0.06

    package func cellSizeError(_ size: Float) -> String? {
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
    package func validateRows(available: Bool, fixedNormal: Bool) throws {
        if resolvedDimension >= 4 && !available {
            throw SteelConfigurationError.unsupported("angular friction rows require a shape with condim >= 4 or an override at construction")
        }
        if effective != .zero && !fixedNormal {
            throw SteelConfigurationError.unsupported("torsional and rolling friction require the fixed-normal friction law")
        }
    }
}

/// Material identity used when editing the Coulomb coefficients and restitution of a collider.
/// Other coefficients remain part of its group key after either field changes.
public struct SteelContactReductionMaterial: Sendable {
    package var friction, dynamicFriction, restitution: Float
    package var angular: SteelShapeAngularMaterial
    package var adhesion, torsionRadius: Float
    package var generationGap: Double?
    package let other: [Double?]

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

    package var key: [Double?] { [Double(friction), Double(dynamicFriction), Double(restitution), Double(angular.coefficients.x),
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

    package func reductionGroups(for materials: [SteelContactReductionMaterial]) -> [UInt32] {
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
