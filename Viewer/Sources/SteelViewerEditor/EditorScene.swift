// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Scene
import simd

/// Editable instances share a floor at z = 0. Positions are world-space placement origins.
struct EditorScene {
    static let halfWidth = 0.38, halfDepth = 0.26, tableHeight = 0.30
    static let cubeHalf = 0.015
    private(set) var entities: [SceneEntity] = []
    private var nameCounts: [String: Int] = [:]

    init(entities: [SceneEntity] = []) { self.entities = entities }

    private mutating func nextName(_ base: String) -> String {
        var count = nameCounts[base, default: 0] + 1
        var candidate = count == 1 ? base : "\(base) \(count)"
        while entities.contains(where: { $0.name == candidate }) {
            count += 1
            candidate = "\(base) \(count)"
        }
        nameCounts[base] = count
        return candidate
    }

    var isEmpty: Bool { entities.isEmpty }
    var hasTable: Bool { entities.contains { $0.kind == .table } }

    func entity(_ id: UUID) -> SceneEntity? { entities.first { $0.id == id } }

    func entity(forBody index: Int) -> SceneEntity? {
        guard index >= 0 else { return nil }
        var local = index
        for entity in entities {
            if local < entity.model.bodies.count { return entity }
            local -= entity.model.bodies.count
        }
        return nil
    }

    @discardableResult
    mutating func addTable() -> UUID {
        var point = SIMD3<Double>.zero
        while entities.contains(where: {
            if $0.kind == .table {
                return overlapsTable($0, at: point, margin: SIMD2(Self.halfWidth, Self.halfDepth))
            }
            let size = $0.halfFootprint
            let floorRobot = $0.kind == .robot && $0.fixedBase == false && $0.support == nil
            return (floorRobot || $0.position.z > 0 || size.x > Self.halfWidth || size.y > Self.halfDepth)
                && abs($0.position.x - point.x) <= size.x + Self.halfWidth
                && abs($0.position.y - point.y) <= size.y + Self.halfDepth
        }) {
            point.x += Self.halfWidth * 2 + 0.12
        }
        let item = SceneEntity(
            kind: .table, name: nextName("Table"), halfFootprint: SIMD2(Self.halfWidth, Self.halfDepth),
            model: .worktable,
            position: point)
        for index in entities.indices where entities[index].support == nil {
            let margin = entities[index].halfFootprint
            guard entities[index].kind != .table, overlapsTable(item, at: entities[index].position, margin: margin)
            else { continue }
            let limit = SIMD3(Self.halfWidth - margin.x, Self.halfDepth - margin.y, 0)
            entities[index].position = point + simd_clamp(entities[index].position - point, -limit, limit)
            entities[index].position.z += Self.tableHeight
            entities[index].support = item.id
        }
        entities.append(item)
        return item.id
    }

    @discardableResult
    mutating func addCube() -> UUID {
        let half = SIMD3<Double>(repeating: Self.cubeHalf)
        let id = add(
            .object, name: "Cube", model: .editorBox(half: half), start: SIMD3(0.15, -0.10, 0), spacing: 0.06,
            halfFootprint: SIMD2(repeating: Self.cubeHalf))
        entities[entities.count - 1].boxSize = 2 * half
        entities[entities.count - 1].fixedBase = false
        return id
    }

    @discardableResult
    mutating func addRobot(
        _ scene: SceneDescription, name: String? = nil, catalogSource: URL? = nil, report: AssetImportReport? = nil
    ) -> UUID {
        let floating = scene.joints.contains { $0.parent == nil && !$0.isLoopClosure && $0.kind == .free }
        let id = add(.robot, name: name ?? scene.name, model: scene, start: .zero, spacing: 0.26, floorOnly: floating)
        entities[entities.count - 1].catalogSource = catalogSource
        entities[entities.count - 1].importReport = report
        if let root = scene.joints.first(where: { $0.parent == nil && !$0.isLoopClosure }),
            root.kind == .fixed || root.kind == .free
        {
            entities[entities.count - 1].fixedBase = root.kind == .fixed
        }
        return id
    }

    /// Add another asset using its local origin as the placement point and its XY support footprint.
    @discardableResult
    mutating func add(
        _ kind: SceneEntity.Kind = .object, name: String, model: SceneDescription, start: SIMD3<Double> = .zero,
        spacing: Double = 0.10,
        halfFootprint: SIMD2<Double> = .zero, floorOnly: Bool = false
    ) -> UUID {
        let table = entities.first { $0.kind == .table }
        var point = (table?.position ?? .zero) + start
        var support: UUID?
        while true {
            let margin = halfFootprint
            let nearby = entities.filter { $0.kind == .table && overlapsTable($0, at: point, margin: margin) }
            let fits = nearby.first { topHeight($0, at: point, margin: margin) != nil }
            if (!floorOnly && fits != nil) || nearby.isEmpty {
                support = fits?.id
                point.z = fits.flatMap { topHeight($0, at: point, margin: margin) } ?? 0
                if !entities.contains(where: { $0.kind != .table && simd_distance($0.position, point) < spacing * 0.8 })
                {
                    break
                }
            }
            point.x += spacing
        }
        let item = SceneEntity(
            kind: kind, name: nextName(name), halfFootprint: halfFootprint, model: model.withOwnedWorldGeometry(),
            position: point, support: support)
        entities.append(item)
        return item.id
    }

    mutating func remove(_ id: UUID) {
        entities.removeAll { $0.id == id }
        for index in entities.indices where entities[index].support == id {
            entities[index].support = nil
            entities[index].position.z = 0
        }
    }

    /// A table carries its contents when moved. Its removal returns those objects to the floor.
    @discardableResult
    mutating func move(_ id: UUID, to surface: SIMD3<Double>, on support: UUID?) -> Bool {
        guard let index = entities.firstIndex(where: { $0.id == id }),
            surface.x.isFinite, surface.y.isFinite, surface.z.isFinite
        else { return false }
        let item = entities[index]
        let margin = item.halfFootprint
        var point = surface
        if let support {
            guard let table = entity(support), table.kind == .table, item.kind != .table,
                let height = topHeight(table, at: surface, margin: margin), abs(surface.z - height) < 1e-5
            else { return false }
            point.z = height
        } else {
            guard abs(surface.z) < 1e-5 else { return false }
            guard
                !entities.contains(where: {
                    $0.kind == .table && $0.id != id && obstructs($0, item: item, at: surface)
                })
            else { return false }
            if item.kind == .table {
                var destination = item
                destination.position = surface
                guard
                    !entities.contains(where: {
                        $0.kind != .table && $0.support == nil
                            && obstructs(destination, item: $0, at: $0.position)
                    })
                else { return false }
            }
            point.z = 0
        }
        let shift = point - item.position
        entities[index].position = point
        entities[index].support = support
        for child in entities.indices where entities[child].support == id { entities[child].position += shift }
        return true
    }

    private func obstructs(_ table: SceneEntity, item: SceneEntity, at point: SIMD3<Double>) -> Bool {
        guard overlapsTable(table, at: point, margin: item.halfFootprint) else { return false }
        guard let half = item.boxHalfBounds else { return true }
        // Express the item's world bounds in the table frame for top and leg clearance.
        let inverse = table.rotation.inverse
        let local = inverse.act(point + SIMD3(0, 0, half.z) - table.position)
        let extent =
            abs(inverse.act(SIMD3(half.x, 0, 0))) + abs(inverse.act(SIMD3(0, half.y, 0)))
            + abs(inverse.act(SIMD3(0, 0, half.z)))
        guard abs(local.x) < Self.halfWidth + extent.x, abs(local.y) < Self.halfDepth + extent.y,
            local.z - extent.z < Self.tableHeight - 1e-9, local.z + extent.z > 0
        else { return false }
        if local.z + extent.z > Self.tableHeight - SceneDescription.topThickness { return true }
        return SceneDescription.legCenters.contains {
            abs(local.x - $0.x) < extent.x + SceneDescription.legHalfWidth
                && abs(local.y - $0.y) < extent.y + SceneDescription.legHalfWidth
        }
    }

    mutating func configure(
        _ id: UUID, position: SIMD3<Double>, rotation: SIMD3<Double>, fixed: Bool?,
        size: SIMD3<Double>?
    ) -> Bool {
        guard let index = entities.firstIndex(where: { $0.id == id }), entities[index].kind != .table,
            [position, rotation].allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
            position.z >= 0
        else { return false }
        var item = entities[index]
        if let size {
            guard item.boxSize != nil, size.x.isFinite, size.y.isFinite, size.z.isFinite,
                size.x > 0, size.y > 0, size.z > 0
            else { return false }
            if size != item.boxSize { item.model = .editorBox(half: size / 2) }
            item.boxSize = size
        }
        item.position = position
        item.rotationDegrees = rotation
        if item.fixedBase != nil { item.fixedBase = fixed }
        if let bounds = item.boxHalfBounds {
            item.halfFootprint = SIMD2(bounds.x, bounds.y)
            guard !entities.contains(where: { $0.kind == .table && obstructs($0, item: item, at: position) })
            else { return false }
        }
        item.support =
            entities.first {
                guard $0.kind == .table, let height = topHeight($0, at: position, margin: item.halfFootprint)
                else { return false }
                return abs(position.z - height) < 1e-8
            }?.id
        entities[index] = item
        return true
    }

    /// Rotate just the selected instance. Other objects keep their world poses.
    mutating func rotate(_ id: UUID, to angles: SIMD3<Double>) -> Bool {
        guard let index = entities.firstIndex(where: { $0.id == id }),
            angles.x.isFinite, angles.y.isFinite, angles.z.isFinite
        else { return false }
        let item = entities[index]
        if item.kind != .table {
            return configure(id, position: item.position, rotation: angles, fixed: item.fixedBase, size: item.boxSize)
        }
        entities[index].rotationDegrees = angles
        let table = entities[index]
        for child in entities.indices where entities[child].support == id {
            let object = entities[child]
            if let z = topHeight(table, at: object.position, margin: object.halfFootprint),
                abs(z - object.position.z) < 1e-8
            {
                continue
            }
            entities[child].support = nil
        }
        return true
    }

    /// Height of the upward-facing tabletop at a world XY point, if the footprint fits.
    private func topHeight(_ table: SceneEntity, at point: SIMD3<Double>, margin: SIMD2<Double>) -> Double? {
        let normal = table.rotation.act(SIMD3(0, 0, 1))
        guard normal.z > 1e-6 else { return nil }
        let offset = point - table.position
        let dz = (Self.tableHeight - normal.x * offset.x - normal.y * offset.y) / normal.z
        let inverse = table.rotation.inverse
        let local = inverse.act(SIMD3(offset.x, offset.y, dz))
        let footprint =
            abs(inverse.act(SIMD3(margin.x, 0, -normal.x * margin.x / normal.z)))
            + abs(inverse.act(SIMD3(0, margin.y, -normal.y * margin.y / normal.z)))
        guard abs(local.x) + footprint.x <= Self.halfWidth, abs(local.y) + footprint.y <= Self.halfDepth,
            table.position.z + dz >= 0
        else { return nil }
        return table.position.z + dz
    }

    private func overlapsTable(_ table: SceneEntity, at point: SIMD3<Double>, margin: SIMD2<Double>) -> Bool {
        let r = table.rotation
        let halfZ = Self.tableHeight / 2
        let center = table.position + r.act(SIMD3(0, 0, halfZ))
        let extent =
            abs(r.act(SIMD3(Self.halfWidth, 0, 0))) + abs(r.act(SIMD3(0, Self.halfDepth, 0)))
            + abs(r.act(SIMD3(0, 0, halfZ)))
        return abs(point.x - center.x) <= extent.x + margin.x && abs(point.y - center.y) <= extent.y + margin.y
    }

    var description: SceneDescription {
        var scene = SceneDescription(name: "Untitled Scene")
        if let first = entities.first(where: { $0.kind == .robot })?.model {
            scene.gravity = first.gravity
            scene.worldGravities = first.worldGravities
            scene.timing = first.timing
            scene.solver = first.solver
        }
        let floor = entities.lazy.flatMap { $0.model.shapes }.first(where: { $0.isEditorFloor })
        scene.shapes = [floor ?? .ground()]
        for entity in entities {
            scene.appendInstance(entity.model, placement: entity.placement, fixedBase: entity.fixedBase)
        }
        return scene
    }
}
