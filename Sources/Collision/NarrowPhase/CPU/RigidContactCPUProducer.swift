// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import SteelRefBase
import SteelRefCollision
import simd

/// CPU producer of the backend-neutral rigid contact stream, and the oracle
/// for `RigidContactGPUProducer`.
///
/// Thin Swift adapter over the C++20 `SteelRefCollision` layer
/// (`steel_ref_col_scene_*` and `steel_ref_col_producer_*`), keeping exact Swift error
/// types, contact-stream layout, and optional specialization/verifier hooks.
public final class RigidContactCPUProducer {
    public enum ProducerError: Error, CustomStringConvertible {
        case invalidCapacity(Int)
        case invalidMargin(Float)
        case invalidTimeStep(Float)
        case invalidBodyPose(index: Int)
        case duplicateBodyPose(index: Int)
        case missingBodyPose(index: Int)
        case invalidContactNormal(shapeA: Int, shapeB: Int)
        case convexQuery(colliderA: Int, colliderB: Int, failure: ConvexNarrowPhase.Failure)

        public var description: String {
            switch self {
            case .invalidCapacity(let capacity):
                return "contact capacity must be nonnegative, got \(capacity)"
            case .invalidTimeStep(let dt):
                return "contact refresh step must be finite and positive, got \(dt)"
            case .invalidMargin(let margin):
                return "contact margin must be finite and nonnegative, got \(margin)"
            case .invalidBodyPose(let index):
                return "body-pose stream contains an invalid pose for body \(index)"
            case .duplicateBodyPose(let index):
                return "body-pose stream contains body \(index) more than once"
            case .missingBodyPose(let index):
                return "body-pose stream is missing dynamic scene body \(index)"
            case let .invalidContactNormal(shapeA, shapeB):
                return "contact manifold for colliders \(shapeA)/\(shapeB) has a non-finite or zero normal"
            case let .convexQuery(colliderA, colliderB, failure):
                return "convex query failed for colliders \(colliderA) and \(colliderB): \(failure)"
            }
        }
    }

    private let scene: PhysicsScene
    private let producer: OpaquePointer
    private let dynamicBodies: [Int]
    private var staticBodiesNeedingInitialVelocity: [Int]
    private var poseSeenGeneration: [UInt32]
    private var poseGeneration: UInt32 = 0

    private var scratchPoses: [steel_ref_body_pose] = []
    private var scratchRecords: [steel_ref_contact_record] = []
    private var scratchMaterials: [steel_ref_contact_material] = []
    private var scratchDemand: [Int32] = []

    /// Contacts each world demanded in the last `detect`, before any capacity
    /// clipping (index = world of the export layout).
    public private(set) var lastWorldContactDemand: [Int] = []

    public init(scene: PhysicsScene, filter: RigidCollisionFilter = RigidCollisionFilter()) throws {
        try scene.validateCollisionGeometry()
        if let cap = scene.settings.speculativeContactGapMax, !cap.isFinite || cap < 0 {
            throw ProducerError.invalidMargin(cap)
        }
        let policy = try CollisionPairPolicy(scene: scene, filter: filter)

        guard let cScene = steel_ref_col_scene_create() else {
            throw CollisionConfigurationError.invalidLayout("failed to allocate SteelRef collision scene")
        }
        defer { steel_ref_col_scene_destroy(cScene) }

        var settings = steel_ref_col_settings()
        steel_ref_col_settings_init(&settings)
        settings.collision_margin =
            (scene.settings.collisionMargin.isFinite && scene.settings.collisionMargin >= 0)
            ? scene.settings.collisionMargin : 0
        settings.dt = scene.settings.dt
        settings.speculative_contact_gap_max = scene.settings.speculativeContactGapMax ?? -1
        settings.friction_combine = scene.settings.frictionCombineMode.rawValue
        settings.restitution_combine = scene.settings.restitutionCombineMode.rawValue
        _ = steel_ref_col_scene_set_settings(cScene, &settings)

        for body in scene.bodies {
            _ = steel_ref_col_scene_add_body(
                cScene,
                body.isDynamic,
                toColVec3(body.position),
                toColQuat(body.rotation))
        }

        for asset in scene.convexAssets {
            let packed = asset.vertices.map(toColVec3)
            _ = packed.withUnsafeBufferPointer { buf in
                steel_ref_col_scene_add_convex_asset(cScene, buf.baseAddress, buf.count)
            }
        }

        for pair in policy.excludedBodyPairs {
            _ = steel_ref_col_scene_add_excluded_body_pair(cScene, Int32(pair.x), Int32(pair.y))
        }

        // Marshal each unique MeshSDF once and share the C++ std::shared_ptr<MeshSDFData>.
        var meshHandles: [ObjectIdentifier: OpaquePointer] = [:]
        defer {
            for handle in meshHandles.values {
                steel_ref_col_mesh_sdf_destroy(handle)
            }
        }

        for collider in scene.colliders {
            var desc = steel_ref_col_collider_desc()
            steel_ref_col_collider_desc_init(&desc)
            desc.body = Int32(collider.body)
            desc.size = toColVec3(collider.size)
            desc.local_position = toColVec3(collider.localPosition)
            desc.local_rotation = toColQuat(collider.localRotation)
            desc.friction = collider.friction
            desc.dynamic_friction = collider.dynamicFriction
            desc.restitution = collider.restitution
            desc.collision_group = collider.collisionGroup
            desc.collides_with_shared_geometry = collider.collidesWithSharedGeometry
            desc.collision_enabled = collider.collisionEnabled
            desc.is_infinite_plane = collider.isInfinitePlane
            desc.uses_world_space_round_anchor = collider.usesWorldSpaceRoundAnchor
            desc.surface_margin = collider.surfaceMargin
            desc.contact_gap = collider.contactGap ?? Float.nan
            desc.convex_asset_id = Int32(collider.convexAssetID ?? -1)

            if let meshSDF = collider.meshSDF {
                desc.shape = Int32(STEEL_REF_COL_SHAPE_MESH_SDF.rawValue)
                let key = ObjectIdentifier(meshSDF)
                if let existing = meshHandles[key] {
                    desc.mesh_sdf = existing
                } else if let created = Self.makeMeshSDFHandle(meshSDF) {
                    meshHandles[key] = created
                    desc.mesh_sdf = created
                } else {
                    throw CollisionConfigurationError.invalidLayout("failed to marshal MeshSDF collider")
                }
            } else if collider.isInfinitePlane {
                desc.shape = Int32(STEEL_REF_COL_SHAPE_INFINITE_PLANE.rawValue)
            } else if collider.convexAssetID != nil || !collider.convexHullVertices.isEmpty {
                desc.shape = Int32(STEEL_REF_COL_SHAPE_CONVEX_HULL.rawValue)
            } else {
                desc.shape = Self.mapShapeKind(collider.shape)
            }

            if !collider.convexHullVertices.isEmpty {
                let packed = collider.convexHullVertices.map(toColVec3)
                packed.withUnsafeBufferPointer { buf in
                    desc.convex_hull_vertices = buf.baseAddress
                    desc.convex_hull_vertex_count = buf.count
                    _ = steel_ref_col_scene_add_collider(cScene, &desc)
                }
            } else {
                _ = steel_ref_col_scene_add_collider(cScene, &desc)
            }
        }

        let groupRule: Int32
        let newtonGroups: [Int32]
        switch filter.groupRule {
        case .scene:
            groupRule = Int32(STEEL_REF_COL_GROUP_RULE_SCENE.rawValue)
            newtonGroups = []
        case .newton(let groups):
            groupRule = Int32(STEEL_REF_COL_GROUP_RULE_NEWTON.rawValue)
            newtonGroups = groups
        }
        let excludedShapes = filter.excludedShapePairs.map { steel_ref_col_pair_index(a: $0.x, b: $0.y) }

        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        let handle: OpaquePointer? = newtonGroups.withUnsafeBufferPointer { ngBuf in
            excludedShapes.withUnsafeBufferPointer { exBuf in
                steel_ref_col_producer_create(
                    cScene,
                    groupRule,
                    ngBuf.baseAddress,
                    ngBuf.count,
                    exBuf.baseAddress,
                    exBuf.count,
                    nil,
                    &err)
            }
        }
        guard let handle else {
            let msg = steelRefColErrorMessage(err)
            throw CollisionConfigurationError.invalidLayout(msg.isEmpty ? "failed to create SteelRef collision producer" : msg)
        }

        self.scene = scene
        self.producer = handle
        self.dynamicBodies = scene.bodies.indices.filter { scene.bodies[$0].isDynamic }
        self.staticBodiesNeedingInitialVelocity = scene.bodies.indices.filter { idx in
            let b = scene.bodies[idx]
            return !b.isDynamic && (b.velocity != .zero || b.angularVelocity != .zero)
        }
        self.poseSeenGeneration = Array(repeating: 0, count: scene.bodies.count)
        self.scratchPoses.reserveCapacity(scene.bodies.count)
        self.scratchDemand = [0]
    }

    deinit {
        steel_ref_col_producer_destroy(producer)
    }

    /// Attach or detach a shared `SteelRef` specialization & differential verification registry
    /// (`steel_ref_registry*`, non-owning).
    package func setSpecializationRegistry(_ registry: OpaquePointer?) {
        steel_ref_col_producer_set_registry(producer, registry)
    }

    /// A clipped face starts with four corner witnesses. The final count depends on motion.
    package static let faceManifoldPoints = 4

    /// Estimate the initial contact density once during scene compilation. Reuse the
    /// producer's authored transforms, margins and filters without running the narrow phase.
    package func initialManifoldPointEstimate() -> Int {
        Int(steel_ref_col_producer_initial_manifold_point_estimate(producer))
    }

    /// Map producer colliders to the solver's replica-local shapes and worlds,
    /// as `RigidContactGPUProducer.configureRigidContactExport` does. Worlds
    /// also filter pairs: colliders of two different worlds never meet.
    public func configureRigidContactExport(
        shapes: [RigidContactShapeIdentity],
        worldOrigins: [F3]
    ) throws {
        // Validate via ContactExportLayout so error types match RigidContactGPUProducer verbatim.
        _ = try ContactExportLayout(identities: shapes, worldOrigins: worldOrigins, scene: scene)

        let cShapes = shapes.map { steel_ref_col_shape_identity(shape: $0.shape, world: $0.world) }
        let cOrigins = worldOrigins.map(toColVec3)
        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        let st = cShapes.withUnsafeBufferPointer { sBuf in
            cOrigins.withUnsafeBufferPointer { oBuf in
                steel_ref_col_producer_configure_export(
                    producer,
                    sBuf.baseAddress,
                    sBuf.count,
                    oBuf.baseAddress,
                    oBuf.count,
                    &err)
            }
        }
        guard st == Int32(STEEL_REF_OK.rawValue) else {
            throw CollisionConfigurationError.invalidLayout(steelRefColErrorMessage(err))
        }
        scratchDemand = Array(repeating: 0, count: worldOrigins.count)
    }

    /// Produce current contacts and bound the next refresh using pair
    /// clearance and relative surface motion.
    public func detect(
        poses: BodyPoseStream, capacity: Int, maximumTimeStep: Float,
        margin: Float? = nil
    ) throws -> (contacts: RigidContactStream, timeStep: Float) {
        guard maximumTimeStep.isFinite, maximumTimeStep > 0 else {
            throw ProducerError.invalidTimeStep(maximumTimeStep)
        }
        try validateAndPackPoses(
            poses, capacity: capacity, margin: margin,
            predictionHorizon: maximumTimeStep, checkVelocitiesFinite: true)
        ensureScratchCapacity(capacity)

        var outCount: Int32 = 0
        var outCandidates: Int32 = 0
        var outStep: Float = maximumTimeStep
        var err = steel_ref_error()
        steel_ref_error_clear(&err)

        let st: Int32 = scratchPoses.withUnsafeBufferPointer { pBuf in
            if capacity > 0 {
                return scratchRecords.withUnsafeMutableBufferPointer { rBuf in
                    scratchMaterials.withUnsafeMutableBufferPointer { mBuf in
                        steel_ref_col_producer_detect_adaptive(
                            producer,
                            pBuf.baseAddress,
                            Int32(pBuf.count),
                            Int32(capacity),
                            maximumTimeStep,
                            margin ?? Float.nan,
                            rBuf.baseAddress,
                            mBuf.baseAddress,
                            &outCount,
                            &outCandidates,
                            &outStep,
                            &err)
                    }
                }
            } else {
                return steel_ref_col_producer_detect_adaptive(
                    producer,
                    pBuf.baseAddress,
                    Int32(pBuf.count),
                    0,
                    maximumTimeStep,
                    margin ?? Float.nan,
                    nil,
                    nil,
                    &outCount,
                    &outCandidates,
                    &outStep,
                    &err)
            }
        }

        if st != Int32(STEEL_REF_OK.rawValue) {
            throw mapDetectError(status: st, message: steelRefColErrorMessage(err), timeStep: outStep)
        }
        refreshWorldDemand()
        return (buildCompactStream(count: Int(outCount), candidateCount: Int(outCandidates)), outStep)
    }

    /// Rebuild contacts at the supplied poses via `SteelRefCollision`.
    public func detect(
        poses: BodyPoseStream, capacity: Int,
        margin: Float? = nil, predictionHorizon: Float? = nil
    ) throws -> RigidContactStream {
        try validateAndPackPoses(
            poses, capacity: capacity, margin: margin,
            predictionHorizon: predictionHorizon, checkVelocitiesFinite: false)
        ensureScratchCapacity(capacity)

        var outCount: Int32 = 0
        var outCandidates: Int32 = 0
        var err = steel_ref_error()
        steel_ref_error_clear(&err)

        let st: Int32 = scratchPoses.withUnsafeBufferPointer { pBuf in
            if capacity > 0 {
                return scratchRecords.withUnsafeMutableBufferPointer { rBuf in
                    scratchMaterials.withUnsafeMutableBufferPointer { mBuf in
                        steel_ref_col_producer_detect(
                            producer,
                            pBuf.baseAddress,
                            Int32(pBuf.count),
                            Int32(capacity),
                            margin ?? Float.nan,
                            predictionHorizon ?? Float.nan,
                            rBuf.baseAddress,
                            mBuf.baseAddress,
                            &outCount,
                            &outCandidates,
                            &err)
                    }
                }
            } else {
                return steel_ref_col_producer_detect(
                    producer,
                    pBuf.baseAddress,
                    Int32(pBuf.count),
                    0,
                    margin ?? Float.nan,
                    predictionHorizon ?? Float.nan,
                    nil,
                    nil,
                    &outCount,
                    &outCandidates,
                    &err)
            }
        }

        if st != Int32(STEEL_REF_OK.rawValue) {
            throw mapDetectError(
                status: st, message: steelRefColErrorMessage(err),
                timeStep: predictionHorizon ?? scene.settings.dt)
        }
        refreshWorldDemand()
        return buildCompactStream(count: Int(outCount), candidateCount: Int(outCandidates))
    }

    // MARK: - Helpers

    private func validateAndPackPoses(
        _ poses: BodyPoseStream,
        capacity: Int,
        margin: Float?,
        predictionHorizon: Float?,
        checkVelocitiesFinite: Bool
    ) throws {
        guard capacity >= 0 else { throw ProducerError.invalidCapacity(capacity) }
        let contactMargin = margin ?? scene.settings.collisionMargin
        guard contactMargin.isFinite, contactMargin >= 0 else {
            throw ProducerError.invalidMargin(contactMargin)
        }
        let horizon = predictionHorizon ?? scene.settings.dt
        if scene.settings.speculativeContactGapMax != nil && (!horizon.isFinite || horizon < 0) {
            throw ProducerError.invalidTimeStep(horizon)
        }

        poseGeneration &+= 1
        if poseGeneration == 0 {
            poseSeenGeneration = Array(repeating: 0, count: scene.bodies.count)
            poseGeneration = 1
        }

        scratchPoses.removeAll(keepingCapacity: true)
        scratchPoses.reserveCapacity(poses.records.count + staticBodiesNeedingInitialVelocity.count)

        for record in poses.records {
            guard scene.bodies.indices.contains(record.body) else {
                throw ProducerError.invalidBodyPose(index: record.body)
            }
            guard poseSeenGeneration[record.body] != poseGeneration else {
                throw ProducerError.duplicateBodyPose(index: record.body)
            }
            let q = record.rotation
            let normSquared = q.real * q.real + simd_length_squared(q.imag)
            guard record.position.x.isFinite, record.position.y.isFinite,
                record.position.z.isFinite, normSquared.isFinite,
                normSquared > 1e-12
            else {
                throw ProducerError.invalidBodyPose(index: record.body)
            }
            if checkVelocitiesFinite {
                let speed = length(record.linearVelocity) + length(record.angularVelocity)
                guard speed.isFinite else {
                    throw ProducerError.invalidBodyPose(index: record.body)
                }
            }
            poseSeenGeneration[record.body] = poseGeneration
            scratchPoses.append(steel_ref_body_pose(
                body: Int32(record.body),
                position: toColVec3(record.position),
                rotation: toColQuat(q),
                linear_velocity: toColVec3(record.linearVelocity),
                angular_velocity: toColVec3(record.angularVelocity)))
        }

        for body in dynamicBodies where poseSeenGeneration[body] != poseGeneration {
            throw ProducerError.missingBodyPose(index: body)
        }

        if !staticBodiesNeedingInitialVelocity.isEmpty {
            for idx in staticBodiesNeedingInitialVelocity where poseSeenGeneration[idx] != poseGeneration {
                let b = scene.bodies[idx]
                scratchPoses.append(steel_ref_body_pose(
                    body: Int32(idx),
                    position: toColVec3(b.position),
                    rotation: toColQuat(b.rotation),
                    linear_velocity: toColVec3(b.velocity),
                    angular_velocity: toColVec3(b.angularVelocity)))
            }
            staticBodiesNeedingInitialVelocity.removeAll()
        }
    }

    private func ensureScratchCapacity(_ capacity: Int) {
        guard capacity > scratchRecords.count else { return }
        scratchRecords = Array(repeating: steel_ref_contact_record(), count: capacity)
        scratchMaterials = Array(repeating: steel_ref_contact_material(), count: capacity)
    }

    private func refreshWorldDemand() {
        let worldCount = Int(steel_ref_col_producer_last_world_demand(producer, nil, 0))
        if scratchDemand.count < worldCount {
            scratchDemand = Array(repeating: 0, count: worldCount)
        }
        if worldCount > 0 {
            scratchDemand.withUnsafeMutableBufferPointer { buf in
                _ = steel_ref_col_producer_last_world_demand(producer, buf.baseAddress, Int32(worldCount))
            }
            lastWorldContactDemand = (0..<worldCount).map { Int(scratchDemand[$0]) }
        } else {
            lastWorldContactDemand = []
        }
    }

    private func buildCompactStream(count: Int, candidateCount: Int) -> RigidContactStream {
        precondition(MemoryLayout<RigidContactRecord>.stride == MemoryLayout<steel_ref_contact_record>.stride)
        precondition(MemoryLayout<RigidContactMaterial>.stride == MemoryLayout<steel_ref_contact_material>.stride)
        var stream = RigidContactStream(capacity: count)
        if count > 0 {
            stream.records.withUnsafeMutableBytes { dst in
                scratchRecords.withUnsafeBytes { src in
                    dst.baseAddress!.copyMemory(
                        from: src.baseAddress!,
                        byteCount: count * MemoryLayout<RigidContactRecord>.stride)
                }
            }
            stream.materials.withUnsafeMutableBytes { dst in
                scratchMaterials.withUnsafeBytes { src in
                    dst.baseAddress!.copyMemory(
                        from: src.baseAddress!,
                        byteCount: count * MemoryLayout<RigidContactMaterial>.stride)
                }
            }
        }
        stream.count = count
        stream.candidateCount = candidateCount
        return stream
    }

    private func mapDetectError(status: Int32, message: String, timeStep: Float) -> Error {
        switch UInt32(status) {
        case STEEL_REF_CROSS_WORLD_PAIR.rawValue:
            return CollisionConfigurationError.crossWorldPair(0)
        case STEEL_REF_INVALID_LAYOUT.rawValue:
            return CollisionConfigurationError.invalidLayout(message)
        case STEEL_REF_INVALID_TIME_STEP.rawValue:
            return ProducerError.invalidTimeStep(timeStep)
        case STEEL_REF_INVALID_CONTACT_NORMAL.rawValue:
            return ProducerError.invalidContactNormal(shapeA: -1, shapeB: -1)
        case STEEL_REF_CONVEX_QUERY_FAILED.rawValue:
            return ProducerError.convexQuery(
                colliderA: -1, colliderB: -1,
                failure: .nonFiniteComputation(stage: .manifold))
        default:
            return CollisionConfigurationError.invalidLayout(message)
        }
    }

    private static func mapShapeKind(_ shape: BodyShape) -> Int32 {
        switch shape {
        case .box: return Int32(STEEL_REF_COL_SHAPE_BOX.rawValue)
        case .sphere: return Int32(STEEL_REF_COL_SHAPE_SPHERE.rawValue)
        case .capsule: return Int32(STEEL_REF_COL_SHAPE_CAPSULE.rawValue)
        case .cylinder: return Int32(STEEL_REF_COL_SHAPE_CYLINDER.rawValue)
        case .cone: return Int32(STEEL_REF_COL_SHAPE_CONE.rawValue)
        case .ellipsoid: return Int32(STEEL_REF_COL_SHAPE_ELLIPSOID.rawValue)
        }
    }

    private static func makeMeshSDFHandle(_ sdf: MeshSDF) -> OpaquePointer? {
        let dims: [Int32] = [Int32(sdf.dimensions.x), Int32(sdf.dimensions.y), Int32(sdf.dimensions.z)]
        let brickDims: [Int32] = [
            Int32(sdf.sparseGrid.brickDimensions.x),
            Int32(sdf.sparseGrid.brickDimensions.y),
            Int32(sdf.sparseGrid.brickDimensions.z),
        ]
        let coarseDims: [Int32] = [
            Int32(sdf.sparseGrid.coarseDimensions.x),
            Int32(sdf.sparseGrid.coarseDimensions.y),
            Int32(sdf.sparseGrid.coarseDimensions.z),
        ]
        let packedVertices = sdf.vertices.map(toColVec3)
        var flatTriangles: [UInt32] = []
        flatTriangles.reserveCapacity(sdf.triangles.count * 3)
        for tri in sdf.triangles {
            flatTriangles.append(tri.x)
            flatTriangles.append(tri.y)
            flatTriangles.append(tri.z)
        }
        let supportIndices = sdf.supportVertexIndices.map { Int32($0) }
        let packedEdges = sdf.contactEdges.map {
            steel_ref_col_mesh_feature_edge(v0: toColVec3($0.v0), v1: toColVec3($0.v1), owned: $0.owned)
        }

        return dims.withUnsafeBufferPointer { dBuf in
            brickDims.withUnsafeBufferPointer { bdBuf in
                coarseDims.withUnsafeBufferPointer { cdBuf in
                    sdf.sparseGrid.coarseDistances.withUnsafeBufferPointer { coarseBuf in
                        sdf.sparseGrid.brickTable.withUnsafeBufferPointer { tableBuf in
                            sdf.sparseGrid.brickDistances.withUnsafeBufferPointer { brickBuf in
                                packedVertices.withUnsafeBufferPointer { vBuf in
                                    flatTriangles.withUnsafeBufferPointer { tBuf in
                                        supportIndices.withUnsafeBufferPointer { svBuf in
                                            packedEdges.withUnsafeBufferPointer { eBuf in
                                                steel_ref_col_mesh_sdf_create(
                                                    toColVec3(sdf.center),
                                                    toColVec3(sdf.size),
                                                    toColVec3(sdf.origin),
                                                    sdf.voxelSize,
                                                    toColVec3(sdf.cellSize),
                                                    dBuf.baseAddress,
                                                    bdBuf.baseAddress,
                                                    cdBuf.baseAddress,
                                                    coarseBuf.baseAddress,
                                                    coarseBuf.count,
                                                    tableBuf.baseAddress,
                                                    tableBuf.count,
                                                    brickBuf.baseAddress,
                                                    brickBuf.count,
                                                    vBuf.baseAddress,
                                                    vBuf.count,
                                                    tBuf.baseAddress,
                                                    tBuf.count,
                                                    svBuf.baseAddress,
                                                    svBuf.count,
                                                    eBuf.baseAddress,
                                                    eBuf.count)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
