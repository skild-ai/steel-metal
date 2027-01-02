// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Collision
import Scene
import simd

/// Packs a scene folder into the buffers and constants of the colored step.
///
/// The layout is the one the kernels read: static scene tables (`sceneFloats`, `sceneWords`),
/// poses, articulation state, and the working buffers, sized from the scene (`Capacities`).
public enum ColoredScenePacker {
    /// Limits that do not depend on the scene.
    public enum Capacity {
        /// Words of the per-body color mask; the palette is 32 colors per word.
        public static let colorWords = 2
        /// Batches after the exact colors, for the rows of bodies that carry more than the palette.
        public static let batches = 8
        public static let substeps = 32
        /// Metal's limit on a kernel's threadgroup memory.
        public static let threadgroupBytes = 32768
        /// Every tree has at least one body in the same packed-index domain.
        public static let articulations = bodies
        /// Contact and limit rows inside articulations, unless the scene sets `max_articulation_rows`.
        public static let articulationRows = 512
        /// Bodies from which the host sequences prepare and the solve over many threadgroups. The
        /// two forms take the same time at about 1400 awake dominoes, 2600 with three quarters of
        /// them asleep, and 2400 to 2800 bodies of a pile.
        public static let wideSolveBodies = 2400
        /// Body indices travel in 16 bits of a pair key, with one value for the world.
        public static let bodies = 65534
    }

    /// Capacities of a scene's working buffers. A frame that needs more than one holds stops the
    /// process (`ColoredSolver.requireCapacity`), so they are sized from the scene with room to
    /// spare, and each can be set in the scene's `solver` block under the key in `sceneKeys`:
    ///
    /// - `max_pairs`, broad-phase pairs: every pair of shapes, so the bound is exact, up to
    ///   4 million; past that 512 per shape.
    /// - `max_contacts`, detected contacts: 32 per shape. The scenes measured peak at 7.
    /// - `max_body_pairs`, body pairs in contact: 16 per body. The scenes measured peak at 4.
    /// - `max_articulation_rows`, contact and limit rows inside articulations: 512.
    public struct Capacities: Equatable, Sendable {
        public var pairs, contacts, units, articulationRows: Int
        public var warmStartHash: Int { 2 * contacts }
        public var anchorHash: Int { 2 * units }

        public static let sceneKeys = (
            pairs: "max_pairs", contacts: "max_contacts", units: "max_body_pairs",
            articulationRows: "max_articulation_rows"
        )

        /// The capacities for a scene of this size, with whatever its `solver` block sets.
        init(bodies: Int, shapes: Int, staticShapes: Int = 0, options: ColoredSceneInput.Options) throws {
            func powerOfTwo(atLeast count: Int, from floor: Int) -> Int {
                var size = floor
                while size < count { size *= 2 }
                return size
            }
            func setting(_ value: Int?, _ key: String, or automatic: Int) throws -> Int {
                guard let value else { return automatic }
                guard value >= 1, value <= 1 << 26 else {
                    throw ColoredSceneError.unsupported(
                        "\(key) = \(value): a capacity is a whole number from 1 to \(1 << 26)")
                }
                return value
            }
            let moving = shapes - staticShapes
            let everyPair = max(moving * staticShapes + moving * (moving - 1) / 2, 1)
            pairs = try setting(
                options.maxPairs, Self.sceneKeys.pairs,
                or: everyPair <= 4 << 20 ? everyPair : powerOfTwo(atLeast: 512 * shapes, from: 16384))
            // The contact sort works in blocks of 1024, and the hash tables are twice a capacity.
            contacts = powerOfTwo(
                atLeast: try setting(options.maxContacts, Self.sceneKeys.contacts, or: min(32 * shapes, 8 * everyPair)), from: 8192)
            units = powerOfTwo(
                atLeast: try setting(options.maxBodyPairs, Self.sceneKeys.units, or: 16 * bodies), from: 2048)
            articulationRows = try setting(
                options.maxArticulationRows, Self.sceneKeys.articulationRows, or: Capacity.articulationRows)
        }

        /// The fixed capacities of the reference packer, which the packing is checked against.
        static let reference = Capacities(pairs: 16384, contacts: 8192, units: 2048, articulationRows: 512)

        private init(pairs: Int, contacts: Int, units: Int, articulationRows: Int) {
            (self.pairs, self.contacts, self.units, self.articulationRows) = (pairs, contacts, units, articulationRows)
        }
    }

    /// The broad phase's hash grid (BroadPhase.metal).
    ///
    /// The grid has twelve levels, each with cells twice the size of the one below and 512 cells
    /// an axis centred on the bodies. A shape is listed at the lowest level whose cell is as large
    /// as its box, so a cell is less than twice the box of a shape in it. The lowest cell is the
    /// size nine shapes in ten are larger than; the top one is 2048 times that.
    struct BroadPhaseGrid {
        static let levels = 12
        /// The lowest level's cell size, and the centre of every level.
        var cell: Double
        var origin: [Double]
        var buckets: Int

        init(shapeDiagonals: [Double], bodyPoses: [Float], bodyCount: Int, shapeCount: Int) {
            let sorted = shapeDiagonals.sorted()
            let size = sorted.isEmpty ? 1 : max(sorted[sorted.count / 10], 1e-4)
            var centre = [0.0, 0.0, 0.0]
            for b in 0..<bodyCount { for k in 0..<3 { centre[k] += Double(bodyPoses[b * 8 + k]) / Double(bodyCount) } }
            cell = size
            origin = centre
            // Hash buckets: as many as the cells the shapes can touch, eight each.
            buckets = 1024
            while buckets < 8 * shapeCount { buckets *= 2 }
        }
    }

    private enum JointType {
        static let prismatic = 0.0, revolute = 1.0, ball = 2.0, fixed = 3.0, free = 4.0, distance = 5.0, d6 = 6.0, cable = 7.0
    }

    /// Floats of one link's block in the articulation buffer.
    private static let linkBlock = 268
    /// Records (float4) of a closure's row in the solver's own buffer (Prepare.metal, build_closure).
    static let closureRecords = 42
    /// Floats of a dense row's header.
    private static let denseHeader = 27

    private struct Dof {
        var armature, stiffness, damping, effort, lower, upper: Double
        var limitKind: Int
        var driveAsRow: Bool?
        var clampsExplicitDriveEffort: Bool
        var link: Int
        var passiveDamping, friction: Double
        var axis: [Double]
        var scalar: Bool
        var springStiffness, springReference, loadCoefficient, velocityLimit: Double
    }

    private struct Link {
        var type: Double
        var parent, dof, dofCount: Int
        var linearDofs: Double
        var coordinate, body, joint: Int
        /// Whether any dof lies on the link's path to the root.
        var movable: Bool
    }

    private struct Articulation { var linkStart, linkCount, dofStart, dofCount: Int }

    private struct Mimic {
        var articulation, follower, leader: Int
        var authoredRow: Int
        var offset, ratio: Double
        var followerCoordinate, leaderCoordinate: Int
        var enabled: Bool
    }

    /// A float table addressed by float4 record.
    private struct FloatTable {
        var values: [Float]
        init(records: Int) { values = [Float](repeating: 0, count: records * 4) }
        mutating func set(_ numbers: [Double], at index: Int) {
            for (k, number) in numbers.enumerated() { values[index + k] = Float(number) }
        }
        mutating func set(_ floats: [Float], at index: Int) {
            values.replaceSubrange(index..<index + floats.count, with: floats)
        }
    }

    /// What this packer does differently from the reference packing it is checked against.
    static let additions = (
        // Constants the reference has no counterpart for: the batches, the forms of the step, the
        // links' response records, the broad phase's grid.
        constants: [
            "NBATCH", "BIG", "WIDE", "RSP", "SPARSE_FILTERS", "NATIVE_FILTER_GROUPS", "LOCAL_WORLDS", "GRID_BUCKETS", "GRID_LEVELS", "F_GRID_CELL", "F_GRID_X", "F_GRID_Y",
            "F_GRID_Z", "PAIR_CELL_MASKS", "PACK_MANIFOLDS", "REDUCE_RUNS", "ADHESION", "ADHO", "DADH",
            "MASS_INTERVAL", "PREP_INTERVAL", "A_MASS_DT", "A_MASS_STEP", "A_MASS_AXES", "A_MASS_ARM", "A_MASS_DIAG", "A_VMEAN", "A_DQ_FROZEN",
            "REFRESH_SPHERE_PLANE", "HAS_PREDICT_CONTACTS", "F_PREDICT_CAP", "HAS_LOCAL_GRAVITY", "SF_LOCAL_GRAVITY", "HAS_FREE_ARMATURE", "SF_FREE_ARMATURE", "HAS_CURVED", "CURVED_QUERY_STATUS", "GLOBAL_CONTACT_WORLDS", "SU_CONTACT_WORLD", "FAMILY_STATUS", "FAMILY_WORLDS", "FAMILY_FLAGS", "SU_FAMILY_OWNER", "FAMILY_RESPONDS_GLOBAL", "FAMILY_PROP", "FAMILY_A", "FAMILY_F", "FAMILY_P", "OBSERVE", "OBS_CONTACT", "DOBS", 
            "DENSE_CONE", "DCONE", "CLIP_AUGMENTED_DRIVE", "DRIVE_SCALED", "STABLE_ABA", "PINCH_BLOCKS", "TRACK_CONVERGENCE",
            // Closures between bodies; a scene without any adds nothing to the tables.
            "NPIN", "NPINCOL", "PINR", "F_PIN_GAMMA", "SF_PIN", "SU_PINCOL", "PIN_HINGES", "SF_PIN_AXIS",
        ],
        // Tables laid out for this solve: the row record without the bodies' responses
        // (Common.metal, ResponseBase), and the schedule, whose sections are the ones these
        // kernels use. Their sizes and offsets are not compared.
        ownLayout: (
            constants: ["ROWS", "PO", "FMO", "TO", "EO", "CO", "MO"], constantPrefix: "S_",
            buffers: [ColoredBuffer.rows, .schedule]
        ),
        // Switches the reference turns on when a scene lists the values at all and this packer
        // only when a body uses one: the bodies' speed caps.
        narrowedSwitches: ["VLIM_FREE"],
        // Constants of the reference that no kernel here reads.
        omittedConstants: ["NAP", "UH", "SG", "SG32", "LONGEST_FIRST"],
        // The reference dispatches its narrow phase indirectly; nothing here does.
        omittedBuffers: ["indirect"]
    )

    /// Packs a scene for the colored step.
    public static func pack(_ input: ColoredSceneInput) throws -> ColoredPackedScene {
        try pack(input, capacities: nil, sequenced: nil)
    }

    /// - Parameters:
    ///   - capacities: the working buffers' capacities; from the scene when nil.
    ///   - sequenced: whether the host sequences prepare and the solve over many threadgroups;
    ///     from the scene's options or its size when nil.
    static func pack(_ input: ColoredSceneInput, capacities: Capacities?, sequenced: Bool?) throws -> ColoredPackedScene
    {
        let options = input.options
        guard (1...Int(Int32.max)).contains(options.massMatrixInterval) else {
            throw ColoredSceneError.unsupported("update_mass_matrix_interval requires a positive 32-bit integer")
        }
        var joints = input.joints
        guard joints.allSatisfy({ $0.articulation < 0 || $0.loopEnabled }) else {
            throw ColoredSceneError.unsupported("disabling an articulation tree joint")
        }
        if let reason = options.contactPreparationError { throw ColoredSceneError.unsupported(reason) }
        guard !options.observables.contains(.bodyParentForce) else {
            throw ColoredSceneError.unsupported("body_parent_f; use the serial solver")
        }
        let bodyCount = input.bodies.count, jointCount = joints.count
        let substeps = input.substeps, iterations = input.iterations
        guard substeps <= Capacity.substeps else {
            throw ColoredSceneError.unsupported("\(substeps) substeps (at most \(Capacity.substeps))")
        }

        // Where each joint's coordinates and dofs start in the scene's own numbering.
        var coordinateStart = [0], dofStart = [0]
        for joint in joints {
            coordinateStart.append(coordinateStart[coordinateStart.count - 1] + joint.coordinates.count)
            dofStart.append(dofStart[dofStart.count - 1] + joint.dofs.count)
        }
        let isKinematic = { (body: Int) in input.bodies[body].kinematic }
        let quaternion = { (frame: [Double]) in Array(frame[3..<7]) }
        func array(_ v: SIMD3<Double>) -> [Double] { [v.x, v.y, v.z] }
        func array(_ pose: ColoredSceneInput.Pose) -> [Double] {
            array(pose.position) + [pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w]
        }

        // The importer separates world-rooted trees. Mimic-linked roots can share
        // one packed articulation, just as a Newton articulation can have several roots.
        if !input.mimics.isEmpty {
            var parent: [Int: Int] = [:]
            func root(_ art: Int) -> Int {
                var r = art
                while let next = parent[r] { r = next }
                return r
            }
            for mimic in input.mimics {
                guard joints.indices.contains(mimic.follower), joints.indices.contains(mimic.leader) else {
                    throw ColoredSceneError.unsupported("invalid mimic joint indices")
                }
                let a = root(joints[mimic.follower].articulation), b = root(joints[mimic.leader].articulation)
                if a >= 0, b >= 0, a != b { parent[max(a, b)] = min(a, b) }
            }
            for j in joints.indices where joints[j].articulation >= 0 {
                joints[j].articulation = root(joints[j].articulation)
            }
        }

        // Joints by articulation, in order of first appearance.
        var articulationOrder: [Int] = [], jointsOf: [Int: [Int]] = [:]
        for j in 0..<jointCount {
            if jointsOf[joints[j].articulation] == nil { articulationOrder.append(joints[j].articulation) }
            jointsOf[joints[j].articulation, default: []].append(j)
        }

        var bodyKind = [Int](repeating: BodyKind.free, count: bodyCount)
        var bodyArticulation = [Int](repeating: -1, count: bodyCount), bodyLink = [Int](repeating: -1, count: bodyCount)
        var articulations: [Articulation] = [], links: [Link] = [], dofs: [Dof] = []
        var initialCoordinates: [Double] = [], targetPositions: [Double] = [], targetVelocities: [Double] = []
        // Scene coordinate and dof indices to the packed ones.
        var packedCoordinate: [Int: Int] = [:], packedDof: [Int: Int] = [:]
        var loopJoints: [Int] = []
        var freeRoots: [ColoredPackedScene.FreeRoot] = []
        var independentFreeJoints: [Int] = []
        let limitsEnabled = options.jointLimits
        let velocityLimitsEnabled = options.jointVelocityLimits

        for articulation in articulationOrder {
            let members = jointsOf[articulation]!
            // Joints outside any articulation close loops.
            if articulation < 0 {
                loopJoints.append(contentsOf: members)
                continue
            }
            // An unconnected free joint can use the independent rigid-body solver.
            if members.count == 1, joints[members[0]].kind == .free {
                let joint = joints[members[0]]
                independentFreeJoints.append(members[0])
                freeRoots.append(
                    .init(
                        coordinate: coordinateStart[members[0]], dof: dofStart[members[0]], body: joint.child,
                        floating: false, parentFrame: joint.parentFrame, childFrame: joint.childFrame))
                continue
            }
            let index = articulations.count, firstLink = links.count, firstDof = dofs.count
            var linkOfBody: [Int: Int] = [:]
            for j in members {
                let joint = joints[j]
                guard joint.kind != .distance else { throw ColoredSceneError.unsupported("distance joints") }
                let type = Double(joint.kind.rawValue)
                let body = joint.child, link = links.count
                linkOfBody[body] = link
                let parentLink = joint.parent >= 0 ? (linkOfBody[joint.parent] ?? -1) : -1
                let dofCount = joint.dofs.count
                let dof = dofs.count, coordinate = initialCoordinates.count
                let scalar = type == JointType.revolute || type == JointType.prismatic || type == JointType.d6
                for source in joint.dofs {
                    dofs.append(
                        Dof(
                            armature: isKinematic(body) ? Double(SteelModel.prescribedArmature) : source.armature,
                            stiffness: source.stiffness, damping: source.damping,
                            effort: source.clampsExplicitDriveEffort && !(source.effort > 0 && source.effort.isFinite)
                                ? Double(Float.greatestFiniteMagnitude) : source.effort,
                            lower: source.lower, upper: source.upper,
                            limitKind: limitsEnabled && scalar && (source.lower > -1e10 || source.upper < 1e10) ? 1 : 0,
                            driveAsRow: source.driveAsRow,
                            clampsExplicitDriveEffort: source.clampsExplicitDriveEffort && scalar
                                && !(source.driveAsRow ?? options.driveRows),
                            link: link,
                            passiveDamping: source.passiveDamping,
                            friction: !isKinematic(body) ? source.friction : 0,
                            axis: array(source.axis), scalar: scalar,
                            springStiffness: (scalar || type == JointType.cable) ? source.springStiffness : 0,
                            springReference: source.springReference,
                            loadCoefficient: !isKinematic(body) && (scalar || type == JointType.ball) ? source.frictionLoadCoefficient : 0,
                            velocityLimit: scalar && velocityLimitsEnabled && source.velocityLimit > 0 && source.velocityLimit < 1e6
                                ? source.velocityLimit : -1))
                    targetVelocities.append(source.targetVelocity)
                }
                if type == JointType.d6 && dofCount - joint.linearDofs == 2 {
                    let k = joint.linearDofs, first = dof + k
                    let basis = SteelD6AngularPair(SIMD3<Float>(joint.dofs[k].axis), SIMD3<Float>(joint.dofs[k + 1].axis)).basis
                    dofs[first].axis = array(SIMD3<Double>(basis.first))
                    dofs[first + 1].axis = array(SIMD3<Double>(basis.second))
                }
                for (k, value) in joint.coordinates.enumerated() {
                    packedCoordinate[coordinateStart[j] + k] = initialCoordinates.count
                    initialCoordinates.append(value)
                }
                for k in 0..<dofCount { packedDof[dofStart[j] + k] = dof + k }
                // Position targets are per coordinate; a scalar joint has one coordinate per dof.
                for k in 0..<dofCount {
                    targetPositions.append(
                        scalar ? (k < joint.targetCoordinates.count ? joint.targetCoordinates[k] : .nan) : 0)
                }
                let parentMovable = parentLink >= 0 && links[parentLink].movable
                links.append(
                    Link(
                        type: type, parent: parentLink, dof: dof, dofCount: dofCount,
                        linearDofs: Double(joint.linearDofs),
                        coordinate: coordinate, body: body, joint: j, movable: dofCount > 0 || parentMovable))
                bodyKind[body] = BodyKind.link
                bodyArticulation[body] = index
                bodyLink[body] = link
            }
            articulations.append(
                Articulation(
                    linkStart: firstLink, linkCount: links.count - firstLink, dofStart: firstDof,
                    dofCount: dofs.count - firstDof))
        }
        var mimics: [Mimic] = []
        for mimic in input.mimics {
            let follower = mimic.follower, leader = mimic.leader
            guard joints.indices.contains(follower), joints.indices.contains(leader), follower != leader,
                mimic.offset.isFinite, mimic.ratio.isFinite
            else { throw ColoredSceneError.unsupported("invalid mimic joints or coefficients") }
            let pairs = mimic.coordinatePair.map { [($0.x, $0.y)] }
                ?? (0..<joints[follower].dofs.count).map { (Int32($0), Int32($0)) }
            for (fk, lk) in pairs {
                let f = Int(fk), l = Int(lk)
                let articulation = bodyArticulation[joints[follower].child]
                guard joints[follower].dofs.indices.contains(f), joints[leader].dofs.indices.contains(l),
                    joints[follower].coordinates.count == joints[follower].dofs.count,
                    joints[leader].coordinates.count == joints[leader].dofs.count,
                    let fd = packedDof[dofStart[follower] + f], let ld = packedDof[dofStart[leader] + l],
                    let fq = packedCoordinate[coordinateStart[follower] + f],
                    let lq = packedCoordinate[coordinateStart[leader] + l],
                    articulation >= 0, articulation == bodyArticulation[joints[leader].child]
                else {
                    throw ColoredSceneError.unsupported(
                        "a mimic requires scalar coordinates within one articulation")
                }
                let first = articulations[articulation].dofStart
                mimics.append(
                    Mimic(
                        articulation: articulation, follower: fd - first, leader: ld - first,
                        authoredRow: mimics.count, offset: mimic.offset,
                        ratio: mimic.ratio, followerCoordinate: fq, leaderCoordinate: lq, enabled: mimic.enabled))
            }
        }

        // Hinge joints with independently solved endpoints use the inter-body
        // closure block. Hinge loops inside an articulation keep their dense J.
        var bodyClosures = input.closures
        var bodyClosureSources = bodyClosures.indices.map { ColoredSceneInput.AuthoredLoop.bodies($0) }
        let authoredLoopOrder = input.authoredLoopOrder
            ?? (loopJoints.map { ColoredSceneInput.AuthoredLoop.joint($0) } + bodyClosureSources)
        loopJoints = loopJoints.filter { j in
            let joint = joints[j]
            guard joint.kind == .revolute else { return true }
            let a = joint.parent, b = joint.child
            if bodyLink[b] >= 0 && (a < 0 || bodyArticulation[a] == bodyArticulation[b]) { return true }
            let axis = joint.loopAxis ?? joint.dofs.first?.axis ?? SIMD3(0, 0, 1)
            var closure = ColoredSceneInput.Closure(
                bodyA: a, bodyB: b, anchorA: joint.parentFrame.position, anchorB: joint.childFrame.position)
            closure.enabled = joint.loopEnabled
            closure.hingeAxes = (
                simd_act(simd_quatd(vector: joint.parentFrame.rotation), axis),
                simd_act(simd_quatd(vector: joint.childFrame.rotation), axis))
            bodyClosures.append(closure)
            bodyClosureSources.append(.joint(j))
            return false
        }
        for closure in bodyClosures {
            guard closure.bodyA >= -1, closure.bodyA < bodyCount, (0..<bodyCount).contains(closure.bodyB),
                closure.bodyA != closure.bodyB
            else { throw ColoredSceneError.unsupported("an inter-body closure with invalid endpoints") }
            if let axes = closure.hingeAxes {
                guard !closure.weld, closure.relativeDamping == 0, closure.relativeInertia == 0,
                    simd_length_squared(axes.parent) > 0, simd_length_squared(axes.child) > 0,
                    closure.bodyA < 0 || bodyArticulation[closure.bodyA] < 0
                    || bodyArticulation[closure.bodyA] != bodyArticulation[closure.bodyB]
                else { throw ColoredSceneError.unsupported("an inter-body hinge needs independent endpoints and valid axes") }
            }
        }
        let linkCount = links.count, dofCount = dofs.count, articulationCount = articulations.count

        // Collision shapes and their hulls; shapes sharing vertex data share a hull.
        let shapes = input.shapes, hulls = input.hulls
        guard shapes.allSatisfy({ ($0.geometry == .meshSDF) == ($0.meshSDF != nil) }) else {
            throw ColoredSceneError.unsupported("a mesh SDF shape requires a cooked field")
        }
        let meshOwners = Set(shapes.lazy.filter { $0.meshSDF != nil }.map(\.body))
        let hasMeshSDF = !meshOwners.isEmpty
        var meshSDF = MeshSDFUpload()
        guard shapes.allSatisfy({ Float($0.surfaceMargin).isFinite && Float($0.gap).isFinite }) else {
            throw ColoredSceneError.unsupported("shape surface margins and gaps must be finite")
        }
        let shapeCount = shapes.count, hullCount = hulls.count
        guard input.replicas >= 1, shapeCount % input.replicas == 0, input.bodies.count % input.replicas == 0 else {
            throw ColoredSceneError.unsupported("\(input.replicas) copies that are not alike")
        }
        let hullVertexCounts = hulls.map(\.vertexCount), hullFaceCounts = hulls.map(\.faceCount)
        let vertexTotal = hullVertexCounts.reduce(0, +), faceTotal = hullFaceCounts.reduce(0, +)
        let faceVertexTotal = hulls.reduce(0) { $0 + $1.faceVertices.count }
        // Unique hull edges (v0 < v1) with their two faces, for the Gauss-map edge test.
        var hullEdges: [[[UInt32]]] = []
        for (h, hull) in hulls.enumerated() {
            let faceStart = hull.faceStart, faceVertices = hull.faceVertices
            var facesOfEdge: [UInt32: [UInt32]] = [:], edges: [(UInt32, UInt32, UInt32)] = []
            for f in 0..<hullFaceCounts[h] {
                let n = Int(faceStart[f + 1] - faceStart[f])
                for i in 0..<n {
                    let a = faceVertices[Int(faceStart[f]) + i], b = faceVertices[Int(faceStart[f]) + (i + 1) % n]
                    let key = min(a, b) * 65536 + max(a, b)
                    facesOfEdge[key, default: []].append(UInt32(f))
                    if a < b { edges.append((a, b, key)) }
                }
            }
            hullEdges.append(edges.map { [$0.0, $0.1, facesOfEdge[$0.2]!.first!, facesOfEdge[$0.2]!.last!] })
        }
        let edgeTotal = hullEdges.reduce(0) { $0 + $1.count }
        let targetFrames = Double(input.bakedTargets?.frames ?? 0), drivenDofs = Double(input.bakedTargets?.driven ?? 0)

        // Static float tables, in float4 records.
        var floatOffsets: [(String, Int)] = [], cursor = 0
        func reserve(_ name: String, _ records: Int, in table: inout [(String, Int)]) -> Int {
            table.append((name, cursor))
            cursor += records
            return table[table.count - 1].1
        }
        let coupled = !options.frictionMode.isFixedNormal
        let compliance = options.compliance
        let angularArticulated = shapes.contains {
            $0.contactDimension >= 4 && $0.body >= 0 && bodyArticulation[$0.body] >= 0
                && ($0.torsionalFriction > 0 || $0.rollingFriction > 0)
        }
        let anchorBeta: Double = options.frictionMode.usesPersistentPatches && !angularArticulated
            ? Double(SteelFrictionModel.patchAnchorBeta) : 0
        let patchRadii = reserve("SF_PATCH_RADIUS", anchorBeta > 0 ? (shapeCount + bodyCount + 3) / 4 : 0, in: &floatOffsets)
        let fields = input.localWorldGravities
        guard fields.isEmpty || fields.count == input.localWorldCount && fields.allSatisfy({
            $0.x.isFinite && $0.y.isFinite && $0.z.isFinite
        }) else { throw ColoredSceneError.unsupported("one finite gravity vector per local world is required") }
        let hasLocalGravity = fields.contains { $0 != input.gravity } || input.bodies.contains { $0.sourceGravity != nil }
        let localGravityTable = reserve("SF_LOCAL_GRAVITY", hasLocalGravity ? bodyCount : 0, in: &floatOffsets)
        let bodyTable = reserve("SF_BODY", bodyCount * 8, in: &floatOffsets)
        let hasFreeArmature = independentFreeJoints.contains { j in
            joints[j].dofs.contains { $0.armature > 0 }
        }
        let freeArmatureTable = reserve("SF_FREE_ARMATURE", hasFreeArmature ? 3 * bodyCount : 0, in: &floatOffsets)
        let linearDampingTable = reserve("SF_LINEAR_DAMPING", (bodyCount + 3) / 4, in: &floatOffsets)
        if let cap = options.speculativeContactGapMax, !cap.isFinite || cap < 0 {
            throw ColoredSolverError.scene("speculative_contact_gap_max must be finite and nonnegative")
        }
        let shapeTable = reserve("SF_SHAPE", shapeCount * ColoredPackedScene.shapeStride, in: &floatOffsets)
        let hullBoundsTable = reserve("SF_HAABB", hullCount * 2, in: &floatOffsets)
        var hullDiagonals = [Double](repeating: 0, count: hullCount)
        let vertexTable = reserve("SF_VERTS", vertexTotal, in: &floatOffsets)
        let planeTable = reserve("SF_FPLANE", faceTotal, in: &floatOffsets)
        let linkTable = reserve("SF_LINK", max(linkCount, 1) * 6, in: &floatOffsets)
        let hasCables = links.contains { $0.type == JointType.cable }
        let hasDahlCables = hasCables && links.contains {
            $0.type == JointType.cable && joints[$0.joint].dahlEpsMax > 0 && joints[$0.joint].dahlTau > 0
        }
        let cableTable = reserve("SF_CABLE", hasCables ? max(linkCount, 1) * 2 : 0, in: &floatOffsets)
        let dofTable = reserve("SF_DOF", max(dofCount, 1) * 5, in: &floatOffsets)
        let pathTable = reserve("SF_PATH", Int((targetFrames * drivenDofs / 4).rounded(.up)), in: &floatOffsets)
        let loopTable = reserve("SF_LOOP", max(loopJoints.count, 1) * 5, in: &floatOffsets)
        let mimicTable = reserve("SF_MIMIC", max(mimics.count, 1) * 2, in: &floatOffsets)
        let controlTable = reserve("SF_CTRL", 1, in: &floatOffsets)
        // Closures between bodies, in colors: the closures of a color share no body and no
        // articulation, so a color is solved at once.
        var closureColor: [Int] = [], colorsOfNode: [Int: Set<Int>] = [:]
        for closure in bodyClosures {
            let nodes = [closure.bodyA, closure.bodyB].filter { $0 >= 0 }.map {
                bodyArticulation[$0] >= 0 ? bodyCount + bodyArticulation[$0] : $0
            }
            var color = 0
            while nodes.contains(where: { colorsOfNode[$0]?.contains(color) == true }) { color += 1 }
            for node in nodes { colorsOfNode[node, default: []].insert(color) }
            closureColor.append(color)
        }
        let closureOrder = bodyClosures.indices.sorted { (closureColor[$0], $0) < (closureColor[$1], $1) }
        let closureColors = (closureColor.max() ?? -1) + 1
        let closureTable = reserve("SF_PIN", bodyClosures.count * 4, in: &floatOffsets)
        let hasHinges = bodyClosures.contains { $0.hingeAxes != nil }
        let closureAxisTable = reserve("SF_PIN_AXIS", hasHinges ? bodyClosures.count * 2 : 0, in: &floatOffsets)
        var sceneFloats = FloatTable(records: cursor)
        if hasFreeArmature {
            for j in independentFreeJoints {
                let joint = joints[j], o = 4 * (freeArmatureTable + 3 * joint.child)
                let rotor = joint.dofs.map(\.armature)
                guard rotor.count == 6, rotor.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
                    throw ColoredSceneError.unsupported("free joint \(j) requires six finite nonnegative armatures")
                }
                let active: Double = !isKinematic(joint.child) && rotor.contains { $0 > 0 } ? 1 : 0
                let record: [Double] = Array(rotor[0..<3]) + [active] + Array(rotor[3..<6]) + [0]
                sceneFloats.set(record + quaternion(array(joint.parentFrame)), at: o)
            }
        }

        // Static word tables.
        var wordOffsets: [(String, Int)] = []
        cursor = 0
        let hullWords = reserve("SU_HULL", hullCount * 4, in: &wordOffsets)
        let faceWords = reserve("SU_FACE", faceTotal * 2, in: &wordOffsets)
        let faceVertexWords = reserve("SU_FV", faceVertexTotal, in: &wordOffsets)
        let hullEdgeWords = reserve("SU_HEDGE", hullCount * 2, in: &wordOffsets)
        let edgeWords = reserve("SU_EDGE", edgeTotal * 4, in: &wordOffsets)
        let articulationWords = reserve("SU_ART", max(articulationCount, 1) * 4, in: &wordOffsets)
        let constrainedWords = reserve("SU_ACON", max(articulationCount, 1), in: &wordOffsets)
        // A bit per ordered shape pair that must not collide.
        // The collision filter is one copy's: shapes of different copies never meet.
        let copyShapes = shapeCount / input.replicas
        // Use sparse O(N) shape-world filters for large scenes or multi-world heterogeneous buckets
        // so overlapping worlds hash into isolated broadphase buckets instead of colliding at (0,0,0).
        let sparseFilters = copyShapes > 1024 || (input.localWorldCount > 1 && copyShapes >= 64)
        var offsets = [Int](), partners = [Int]()
        if sparseFilters {
            var excluded = [Set<Int>](repeating: [], count: copyShapes)
            for (a, b) in input.excludedShapePairs {
                guard excluded.indices.contains(a), excluded.indices.contains(b) else {
                    throw ColoredSceneError.unsupported("shape filter outside the replica")
                }
                excluded[min(a, b)].insert(max(a, b))
            }
            for row in excluded { offsets.append(partners.count); partners.append(contentsOf: row.sorted()) }
            offsets.append(partners.count)
        }
        let groupPlanes = input.usesNativeCollisionGroups ? 3 : 2
        let filterSize = sparseFilters ? (groupPlanes + 1) * copyShapes + 1 + partners.count : (copyShapes * copyShapes + 31) / 32
        let filterWords = reserve("SU_FILTER", filterSize, in: &wordOffsets)
        guard input.localWorldCount > 0 && input.bodies.allSatisfy({ (-1..<input.localWorldCount).contains($0.world) }) else {
            throw ColoredSceneError.unsupported("body world outside the local world count")
        }
        // Newton solves responsive globals together with world zero. Only a scene with a global
        // that retains DOFs needs the cross-world check. A stand-alone prescribed free support
        // has no response DOFs and can contact every local world.
        func hasResponseDOFs(_ body: Int) -> Bool {
            let articulation = bodyArticulation[body]
            return articulation < 0 ? !isKinematic(body) : articulations[articulation].dofCount > 0
        }
        let checksGlobal = input.localWorldCount > 1 && input.bodies.indices.contains {
            input.bodies[$0].world < 0 && hasResponseDOFs($0)
        }
        func groupsMeet(_ a: Int, _ sharesA: Bool, _ b: Int, _ sharesB: Bool) -> Bool {
            if input.usesNativeCollisionGroups {
                return a == b || (a == 0 && sharesB) || (b == 0 && sharesA)
            }
            return a != 0 && b != 0 && (a > 0 ? (a == b || b < 0) : a != b)
        }
        var unsolvableGlobalArticulations = Set<Int>()
        if checksGlobal {
            // Newton checks collision groups at construction even when shapes are far apart.
            var localGroups: [Int: Bool] = [:]
            for shape in shapes where shape.body >= 0 && input.bodies[shape.body].world > 0 && hasResponseDOFs(shape.body) {
                localGroups[shape.group] = (localGroups[shape.group] ?? false) || shape.collidesWithSharedGeometry
            }
            var sourceArticulation = [Int](repeating: -1, count: bodyCount)
            for joint in joints where joint.articulation >= 0 { sourceArticulation[joint.child] = joint.articulation }
            for shape in shapes where shape.body >= 0 && input.bodies[shape.body].world < 0 && hasResponseDOFs(shape.body) {
                let art = sourceArticulation[shape.body]
                if art >= 0 && localGroups.contains(where: { groupsMeet(shape.group, shape.collidesWithSharedGeometry, $0.key, $0.value) }) {
                    unsolvableGlobalArticulations.insert(art)
                }
            }
        }
        let globalWorlds = checksGlobal ? input.localWorldCount : 0
        let logical = input.localWorldCount
        let familyOwners = options.constraintFamilies != nil && logical > 1
        let ownerWords = reserve("SU_FAMILY_OWNER", familyOwners ? bodyCount : 0, in: &wordOffsets)
        let worldWords = reserve("SU_CONTACT_WORLD", checksGlobal ? shapeCount : 0, in: &wordOffsets)
        let closureColorWords = reserve("SU_PINCOL", bodyClosures.isEmpty ? 0 : closureColors + 1, in: &wordOffsets)
        var sceneWords = [UInt32](repeating: 0, count: cursor)
        func exclude(_ a: Int, _ b: Int) {
            for k in [a * copyShapes + b, b * copyShapes + a] {
                sceneWords[filterWords + (k >> 5)] |= 1 << UInt32(k & 31)
            }
        }
        if sparseFilters {
            for i in 0..<copyShapes {
                let shape = shapes[i]
                let group = input.usesNativeCollisionGroups ? UInt32(exactly: shape.group)
                    : Int32(exactly: shape.group).map { UInt32(bitPattern: $0) }
                guard let world = Int32(exactly: shape.world), let group else {
                    throw ColoredSceneError.unsupported("shape world or group outside its 32-bit range")
                }
                sceneWords[filterWords + i] = UInt32(bitPattern: world)
                sceneWords[filterWords + copyShapes + i] = group
                if input.usesNativeCollisionGroups {
                    sceneWords[filterWords + 2 * copyShapes + i] = shape.collidesWithSharedGeometry ? 1 : 0
                }
            }
            let start = filterWords + groupPlanes * copyShapes
            for i in offsets.indices { sceneWords[start + i] = UInt32(offsets[i]) }
            for i in partners.indices { sceneWords[start + offsets.count + i] = UInt32(partners[i]) }
        } else {
            for (a, b) in input.excludedShapePairs {
                guard (0..<copyShapes).contains(a), (0..<copyShapes).contains(b) else {
                    throw ColoredSceneError.unsupported("excluded shape pair (\(a), \(b)) outside a replica of \(copyShapes) shapes")
                }
                exclude(a, b)
            }
            // World and collision-group rules: shapes meet within a world (or with the shared world),
            // and a positive group meets itself and negative groups.
            let worlds = shapes.map(\.world), groups = shapes.map(\.group)
            for a in 0..<copyShapes {
                for b in (a + 1)..<max(copyShapes, a + 1) {
                    let sameWorld = worlds[a] < 0 || worlds[b] < 0 || worlds[a] == worlds[b]
                    let ga = groups[a], gb = groups[b]
                    if !(sameWorld && groupsMeet(ga, shapes[a].collidesWithSharedGeometry, gb, shapes[b].collidesWithSharedGeometry)) {
                        exclude(a, b)
                    }
                }
            }
        }

        // Bodies: (inverse mass, kind, articulation, link), (centre of mass, mass), inertia rows with
        // (radius, angular damping, linear speed cap) in w, inverse inertia rows with (angular speed
        // cap, depenetration speed cap, flags) in w.
        var bodyPoses = [Float](repeating: 0, count: bodyCount * 8)
        for b in 0..<bodyCount {
            let o = (bodyTable + b * 8) * 4
            let body = input.bodies[b]
            let mass = body.mass, link = bodyLink[b]
            if bodyKind[b] == BodyKind.link && !links[link].movable { bodyKind[b] = BodyKind.immovable }
            let kinematic = isKinematic(b)
            sceneFloats.set(
                [
                    mass > 0 && !kinematic ? 1 / mass : 0, Double(bodyKind[b]), Double(bodyArticulation[b]),
                    Double(link),
                ], at: o)
            let centre = array(body.centreOfMass)
            sceneFloats.set(centre + [max(mass, 0)], at: o + 4)
            let inertia = body.inertia, inverse = inverted(inertia)
            for r in 0..<3 {
                sceneFloats.set(Array(inertia[r * 3..<r * 3 + 3]) + [0], at: o + 8 + r * 4)
                sceneFloats.set(kinematic ? [0, 0, 0, 0] : Array(inverse[r * 3..<r * 3 + 3]) + [0], at: o + 20 + r * 4)
            }
            let frame = array(body.pose)
            let offset = rotated(quaternion(frame), centre)
            for (k, value)
                in ([frame[0] + offset[0], frame[1] + offset[1], frame[2] + offset[2], 0] + quaternion(frame))
                .enumerated()
            { bodyPoses[b * 8 + k] = Float(value) }
        }
        // Bounding radius about the centre of mass, the scale friction anchors are matched at.
        let hullRadii = hulls.map { hull in
            let v = hull.vertices
            return (0..<hull.vertexCount).reduce(0.0) { (reach: Double, i: Int) -> Double in
                max(reach, length(Double(v[3 * i]), Double(v[3 * i + 1]), Double(v[3 * i + 2])))
            }
        }
        var radius = [Float](repeating: 0, count: bodyCount)
        for shape in shapes {
            let body = shape.body
            if body < 0 || shape.geometry == .plane { continue }
            let centre = array(input.bodies[body].centreOfMass), frame = array(shape.collisionPose)
            let reach = shape.round.map { $0.isCapsule ? $0.radius + $0.halfHeight : $0.radius }
                ?? shape.hull.map { hullRadii[$0] } ?? 0
            let distance = length(frame[0] - centre[0], frame[1] - centre[1], frame[2] - centre[2])
            radius[body] = Float(max(Double(radius[body]), distance + reach))
        }
        for b in 0..<bodyCount {
            let o = (bodyTable + b * 8) * 4
            if hasLocalGravity {
                let world = input.bodies[b].world
                let g = input.bodies[b].sourceGravity ?? (fields.indices.contains(world) ? fields[world] : input.gravity)
                sceneFloats.set([g.x, g.y, g.z, 0], at: (localGravityTable + b) * 4)
            }
            sceneFloats.values[o + 11] = radius[b]
            // Flags: 1 kinematic (prescribed twist, infinite mass), 2 gravity disabled.
            let body = input.bodies[b]
            sceneFloats.values[o + 31] = Float((body.kinematic ? 1 : 0) | (body.gravityDisabled ? 2 : 0) | (body.advancesKinematicPose ? 4 : 0))
            sceneFloats.values[o + 15] = Float(body.angularDamping)
            sceneFloats.values[4 * linearDampingTable + b] = Float(body.linearDamping)
            sceneFloats.values[o + 19] = body.maxLinearSpeed > 0 ? Float(body.maxLinearSpeed) : -1
            sceneFloats.values[o + 23] = body.maxAngularSpeed > 0 ? Float(body.maxAngularSpeed) : -1
            sceneFloats.values[o + 27] = Float(body.maxDepenetrationSpeed)
        }

        // Reduction groups: each static shape its own, dynamic shapes by body and exact material.
        let adhesive = shapes.contains { $0.adhesion > 0 }
        let torsion = shapes.contains { $0.torsionRadius != 0 }
        if torsion {
            for (i, shape) in shapes.enumerated() where shape.torsionRadius != 0 {
                guard SteelContactTorsion.validRadius(shape.torsionRadius) else {
                    throw ColoredSceneError.unsupported("shape \(i): \(SteelContactTorsion.invalidRadius)")
                }
            }
            guard !articulations.isEmpty else { throw ColoredSceneError.unsupported(SteelContactTorsion.needsArticulation) }
            if let reason = SteelContactTorsion.unsupportedReason(
                fixedNormal: options.frictionMode.isFixedNormal, adhesive: adhesive,
                compliant: options.compliance, propagation: true,
                iterations: iterations, velocityIterations: options.velocityIterations) { throw ColoredSceneError.unsupported(reason) }
        }
        let maxAdhesion = Double(Float.greatestFiniteMagnitude) / 2
        guard shapes.allSatisfy({ $0.adhesion >= 0 && $0.adhesion <= maxAdhesion }) else {
            throw ColoredSceneError.unsupported("shape adhesion must be finite and non-negative [N]")
        }
        let hasContactHertz = (options.contactHertz ?? 0) > 0
        if options.contactSurfaceNormalVelocity {
            throw ColoredSceneError.unsupported("contact_surface_normal_velocity is not supported: steel-metal has no surface-velocity input buffer")
        }
        if options.scaleSaturatedDrives && options.massMatrixInterval > 1 {
            throw ColoredSceneError.unsupported("scaleSaturatedDrives (drive_mode=\"scaled\") requires massMatrixInterval == 1")
        }
        if adhesive && (options.sleeping || options.compliance || hasContactHertz
                        || torsion) {
            throw ColoredSceneError.unsupported("adhesion requires sleeping, contact compliance, contact_hertz and torsion patches to be disabled")
        }
        let materialKeys = shapes.map { shape in
            var key = shape.authoredMaterial ?? ColoredMaterialKey(
                friction: shape.friction, restitution: shape.restitution, torsionalFriction: shape.torsionalFriction,
                rollingFriction: shape.rollingFriction, contactDimension: Double(shape.contactDimension),
                adhesion: shape.adhesion, torsionRadius: shape.torsionRadius, other: [shape.stiffness, shape.damping] + shape.reductionKey)
            if adhesive { key.generationGap = shape.gap }
            return key
        }
        let reductionGroup = SteelContactReduction.groups(for: Array(shapes.indices), body: { shapes[$0].body },
                                                          material: { materialKeys[$0].components })
        func geometryScale(_ shape: ColoredSceneInput.Shape) -> [Double] {
            if let field = shape.meshSDF { return [Double(field.size.x), Double(field.size.y), Double(field.size.z)] }
            if let s = shape.curvedScale { return [s.x, s.y, s.z] }
            if shape.geometry == .sphere || shape.geometry == .capsule {
                return [shape.round?.radius ?? .nan, shape.round?.halfHeight ?? .nan, 0]
            }
            guard shape.geometry == .box || shape.geometry == .cylinder, let hull = shape.hull else {
                return [1, 1, 1]
            }
            // Box and cylinder sizes come from their hulls, which are centred on the shape frame.
            var extent = [0.0, 0.0, 0.0]
            for (i, v) in hulls[hull].vertices.enumerated() { extent[i % 3] = max(extent[i % 3], abs(Double(v))) }
            return shape.geometry == .box ? extent : [extent[0], extent[2], 0]
        }
        // Shapes: (body, hull, friction, gap), position, orientation, (primitive kind, radius, half
        // height, torsion radius), (restitution, torsional, rolling, condim), (stiffness, damping,
        // reduction group, adhesion in N), (geometry type, scale).
        if familyOwners {
            for i in input.bodies.indices { sceneWords[ownerWords + i] = UInt32(max(input.bodies[i].world, 0)) }
        }
        var boundedShapes: [(hull: Int, gap: Double)] = []
        for (i, shape) in shapes.enumerated() {
            let o = (shapeTable + i * ColoredPackedScene.shapeStride) * 4
            if checksGlobal && shape.body >= 0 && hasResponseDOFs(shape.body) {
                let b = shape.body, a = bodyArticulation[b]
                let responds = !isKinematic(b) && (a < 0 || links[bodyLink[b]].movable)
                // Zero is neutral. Owner 1 is global; owners 2 and above are local worlds 0 and up.
                sceneWords[worldWords + i] = UInt32((input.bodies[b].world + 2) * 2 + (responds ? 1 : 0))
            }
            let frame = array(shape.collisionPose), plane = shape.geometry == .plane
            let hull = shape.hull ?? 0
            sceneFloats.set([Double(shape.body), Double(hull), shape.friction, shape.gap], at: o)
            if !plane { boundedShapes.append((hull, max(0, shape.gap + shape.surfaceMargin))) }
            sceneFloats.set([frame[0], frame[1], frame[2], shape.surfaceMargin, frame[3], frame[4], frame[5], frame[6]], at: o + 4)
            // The primitive kind: 1 a sphere, 2 a capsule, 4 a plane, 0 a hull only.
            let kind: Double = plane ? 4 : (shape.round.map { $0.isCapsule ? 2 : 1 } ?? 0)
            sceneFloats.set(
                [kind, shape.round?.radius ?? 0, shape.round?.halfHeight ?? 0, shape.torsionRadius], at: o + 12)
            sceneFloats.set(
                [shape.restitution, shape.torsionalFriction, shape.rollingFriction, Double(shape.contactDimension)],
                at: o + 16)
            sceneFloats.set([shape.stiffness, shape.damping, Double(reductionGroup[i]), shape.adhesion], at: o + 20)
            let scale = geometryScale(shape)
            sceneFloats.set([Double(shape.geometry.rawValue)] + scale, at: o + 24)
            if hasMeshSDF { try meshSDF.append(field: shape.meshSDF) }
        }
        // Hull geometry.
        var vertexCursor = 0, faceCursor = 0, faceVertexCursor = 0, edgeCursor = 0
        for (h, hull) in hulls.enumerated() {
            sceneWords[hullEdgeWords + h * 2] = UInt32(edgeCursor)
            sceneWords[hullEdgeWords + h * 2 + 1] = UInt32(hullEdges[h].count)
            for (k, edge) in hullEdges[h].enumerated() {
                sceneWords.replaceSubrange(
                    edgeWords + (edgeCursor + k) * 4..<edgeWords + (edgeCursor + k) * 4 + 4, with: edge)
            }
            edgeCursor += hullEdges[h].count
            let vertices = hull.vertices, planes = hull.facePlanes
            let faceStart = hull.faceStart, faceVertices = hull.faceVertices
            var low = [1e30, 1e30, 1e30], high = [-1e30, -1e30, -1e30]
            defer {
                let extent: [Double] = [high[0] - low[0], high[1] - low[1], high[2] - low[2]]
                hullDiagonals[h] = sqrt(extent[0] * extent[0] + extent[1] * extent[1] + extent[2] * extent[2])
            }
            for i in 0..<hullVertexCounts[h] {
                for k in 0..<3 {
                    low[k] = min(low[k], Double(vertices[i * 3 + k]))
                    high[k] = max(high[k], Double(vertices[i * 3 + k]))
                }
                sceneFloats.set(
                    [vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2], 0],
                    at: (vertexTable + vertexCursor + i) * 4)
            }
            sceneFloats.set(
                [
                    (low[0] + high[0]) / 2, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2, 0,
                    (high[0] - low[0]) / 2, (high[1] - low[1]) / 2, (high[2] - low[2]) / 2, 0,
                ], at: (hullBoundsTable + h * 2) * 4)
            sceneWords.replaceSubrange(
                hullWords + h * 4..<hullWords + h * 4 + 4,
                with: [
                    UInt32(vertexCursor), UInt32(hullVertexCounts[h]), UInt32(faceCursor), UInt32(hullFaceCounts[h]),
                ])
            for f in 0..<hullFaceCounts[h] {
                sceneFloats.set(Array(planes[f * 4..<f * 4 + 4]), at: (planeTable + faceCursor + f) * 4)
                sceneWords[faceWords + (faceCursor + f) * 2] = UInt32(faceVertexCursor) + faceStart[f]
                sceneWords[faceWords + (faceCursor + f) * 2 + 1] = faceStart[f + 1] - faceStart[f]
            }
            sceneWords.replaceSubrange(
                faceVertexWords + faceVertexCursor..<faceVertexWords + faceVertexCursor + faceVertices.count,
                with: faceVertices)
            vertexCursor += hullVertexCounts[h]
            faceCursor += hullFaceCounts[h]
            faceVertexCursor += faceVertices.count
        }

        // Newton's patch scale is the enclosure about the authored body origin. The
        // swept collision radius about the COM is independent and remains in SF_BODY.
        if anchorBeta > 0 {
            var radii = [Double](repeating: 0, count: shapeCount + bodyCount)
            for (i, shape) in shapes.enumerated() {
                let s = geometryScale(shape).map(abs)
                let reach: Double
                switch shape.geometry {
                case .sphere: reach = s[0]
                case .capsule, .cylinder, .cone: reach = s[0] + s[1]
                case .ellipsoid: reach = max(s[0], max(s[1], s[2]))
                case .box: reach = length(s[0], s[1], s[2])
                case .plane: reach = 1.0e6
                case .mesh, .convexHull, .meshSDF: reach = 0.5 * hullDiagonals[shape.hull ?? 0]
                }
                radii[i] = reach
                if shape.body >= 0 {
                    let p = shape.collisionPose.position, body = shapeCount + shape.body
                    radii[body] = max(radii[body], length(p.x, p.y, p.z) + reach)
                }
            }
            sceneFloats.set(radii, at: 4 * patchRadii)
        }

        // Links: (type, parent, first dof, body), parent frame with the dof count, child frame with
        // the first coordinate, (axis, linear dofs of a D6).
        for (i, link) in links.enumerated() {
            let o = (linkTable + i * 6) * 4
            let parentFrame = array(joints[link.joint].parentFrame), childFrame = array(joints[link.joint].childFrame)
            let axis = link.dofCount == 1 ? array(joints[link.joint].dofs[0].axis) : [0, 0, 1]
            sceneFloats.set([link.type, Double(link.parent), Double(link.dof), Double(link.body)], at: o)
            sceneFloats.set(
                [parentFrame[0], parentFrame[1], parentFrame[2], Double(link.dofCount)] + quaternion(parentFrame),
                at: o + 4)
            sceneFloats.set(
                [childFrame[0], childFrame[1], childFrame[2], Double(link.coordinate)] + quaternion(childFrame),
                at: o + 12)
            sceneFloats.set(axis + [link.type == JointType.d6 || link.type == JointType.cable ? link.linearDofs : 0], at: o + 20)
        }
        if hasCables {
            for (i, link) in links.enumerated() {
                let co = (cableTable + i * 2) * 4
                let j = joints[link.joint]
                let rq = j.cableRestRotation
                sceneFloats.set([rq.x, rq.y, rq.z, rq.w, j.dahlEpsMax, j.dahlTau, 0, 0], at: co)
            }
        }
        for (i, dof) in dofs.enumerated() {
            sceneFloats.set(
                [
                    dof.armature, dof.stiffness, dof.damping, dof.effort, dof.lower, dof.upper, Double(dof.limitKind),
                    Double(dof.link),
                    dof.passiveDamping, dof.friction, dof.velocityLimit, dof.scalar ? 1 : 0,
                ] + dof.axis
                    + [dof.loadCoefficient, dof.springStiffness, dof.springReference,
                       dof.driveAsRow.map { $0 ? 1 : -1 } ?? 0, dof.clampsExplicitDriveEffort ? 1 : 0],
                at: (dofTable + i * 5) * 4)
        }
        for (i, articulation) in articulations.enumerated() {
            sceneWords.replaceSubrange(
                articulationWords + i * 4..<articulationWords + i * 4 + 4,
                with: [articulation.linkStart, articulation.linkCount, articulation.dofStart, articulation.dofCount].map
                { UInt32($0) })
        }
        // Articulations that own a loop closure or a mimic never sleep.
        for mimic in mimics { sceneWords[constrainedWords + mimic.articulation] = 1 }
        // Baked joint targets.
        if let targets = input.bakedTargets, !targets.values.isEmpty {
            sceneFloats.set(targets.values, at: pathTable * 4)
        }
        // Loop closures (ball or revolute), inside one articulation or to the world.
        for (i, j) in loopJoints.enumerated() {
            let joint = joints[j]
            guard joint.kind == .ball || joint.kind == .revolute else {
                throw ColoredSceneError.unsupported("a loop joint of kind \(joint.kind)")
            }
            let toWorld = joint.parent < 0
            let parentLink = toWorld ? -1 : bodyLink[joint.parent], childLink = bodyLink[joint.child]
            guard childLink >= 0,
                toWorld || (parentLink >= 0 && bodyArticulation[joint.parent] == bodyArticulation[joint.child])
            else {
                throw ColoredSceneError.unsupported(
                    "a loop joint that does not close inside one articulation or to the world")
            }
            sceneWords[constrainedWords + bodyArticulation[joint.child]] = 1
            let parentFrame = array(joint.parentFrame), childFrame = array(joint.childFrame)
            let axis = array(joint.loopAxis ?? joint.dofs.first?.axis ?? SIMD3(0, 0, 1))
            let header: [Double] = [
                Double(parentLink), Double(childLink), Double(bodyArticulation[joint.child]),
                joint.kind == .revolute ? 1 : 0,
                parentFrame[0], parentFrame[1], parentFrame[2], joint.loopEnabled ? 0 : 1,
                childFrame[0], childFrame[1], childFrame[2], 0,
            ]
            let loopValues: [Double] = header + rotated(quaternion(parentFrame), axis) + [0]
                + rotated(quaternion(childFrame), axis) + [0]
            sceneFloats.set(loopValues, at: (loopTable + i * 5) * 4)
        }
        // Closures, by color: (body a, body b, flags, breaking load), each anchor from its body's
        // centre of mass (or in the world), and a weld's rest rotation.
        for (slot, index) in closureOrder.enumerated() {
            let closure = bodyClosures[index], o = (closureTable + slot * 4) * 4
            func anchor(_ body: Int, _ point: SIMD3<Double>) -> [Double] {
                array(body >= 0 ? point - input.bodies[body].centreOfMass : point) + [0]
            }
            let resists = !closure.weld && (closure.relativeInertia > 0 || closure.relativeDamping > 0)
            let flags = (closure.weld ? 1.0 : 0) + (closure.fractureCountsForce ? 2 : 0)
                + (resists ? 4 : 0) + (closure.hingeAxes != nil ? 8 : 0) + (closure.enabled ? 0 : 16)
            if let axes = closure.hingeAxes {
                let axis = (closureAxisTable + slot * 2) * 4
                sceneFloats.set(array(simd_normalize(axes.parent)) + [0], at: axis)
                sceneFloats.set(array(simd_normalize(axes.child)) + [0], at: axis + 4)
            }
            sceneFloats.set([Double(closure.bodyA), Double(closure.bodyB), flags, closure.fracture ?? -1], at: o)
            sceneFloats.set(anchor(closure.bodyA, closure.anchorA), at: o + 4)
            sceneFloats.set(anchor(closure.bodyB, closure.anchorB), at: o + 8)
            let rest = closure.restRotation
            sceneFloats.set(
                closure.weld
                    ? [rest.x, rest.y, rest.z, rest.w] : [closure.relativeInertia, closure.relativeDamping, 0, 0],
                at: o + 12)
        }
        if !bodyClosures.isEmpty {
            for color in 0...closureColors {
                sceneWords[closureColorWords + color] = UInt32(closureOrder.filter { closureColor[$0] < color }.count)
            }
        }
        var mimicLayout = [Int](repeating: 0, count: mimics.count)
        for (i, mimic) in mimics.enumerated() {
            let record = mimicTable + i * 2
            mimicLayout[mimic.authoredRow] = record
            sceneFloats.set(
                [
                    Double(mimic.articulation), Double(mimic.follower), Double(mimic.leader), mimic.ratio,
                    Double(mimic.followerCoordinate), Double(mimic.leaderCoordinate), mimic.offset, mimic.enabled ? 0 : 1,
                ], at: record * 4)
        }
        // The one built-in scripted controller.
        var controlKind = 0.0, controlCoordinate = 0.0, controlDof = 0.0
        if let control = input.control {
            guard let packedCoord = packedCoordinate[control.faderCoordinate],
                  let packedWheel = packedDof[control.wheelDof]
            else {
                throw ColoredSceneError.invalid(
                    "fader controller indices (fader_q=\(control.faderCoordinate), wheel_v=\(control.wheelDof)) are out of range")
            }
            // Check the Float values the kernel uses for q / travel and the wheel velocity.
            let travel = Float(control.travel)
            guard travel.isNormal, travel > 0, Float(control.maxSpeed).isFinite else {
                throw ColoredSceneError.invalid(
                    "fader controller requires positive normal Float travel and finite Float max_speed")
            }
            controlKind = 1
            controlCoordinate = Double(packedCoord)
            controlDof = Double(packedWheel)
            sceneFloats.set([control.travel, control.maxSpeed, 0, 0], at: controlTable * 4)
        }

        let frictionMode = options.frictionMode.coupledCode
        let denseCone = options.frictionMode == .bisection || options.frictionMode == .bisectionDeSaxce
        let angularShape = shapes.contains { $0.contactDimension >= 4 && ($0.torsionalFriction > 0 || $0.rollingFriction > 0) }
        let angular = angularArticulated || angularShape
        if compliance && (iterations <= 0 || options.velocityIterations != 0 || hasContactHertz) {
            throw ColoredSceneError.unsupported("contact_compliance requires positive iterations, zero velocity iterations and no contact_hertz")
        }
        if coupled {
            if compliance || hasContactHertz {
                throw ColoredSceneError.unsupported("coupled friction requires rigid contacts with no contact_hertz")
            }
            if angular || torsion {
                throw ColoredSceneError.unsupported("torsional and rolling friction require fixed-normal friction")
            }
        }
        let momentum = options.momentum
        // The row record, in float4: the base row, then the optional parts in this order.
        // The fixed part of a row record is seven records, ten with angular friction
        // (Prepare.metal, build_row); the option blocks follow.
        let patchOffset = angular ? 10 : 7
        let anchorWords = anchorBeta > 0 ? 26 : 14
        let frictionModeOffset = patchOffset + (anchorBeta > 0 ? 4 : 0)
        let torsionOffset = frictionModeOffset + (frictionMode > 0 ? 2 : 0)
        let ellipticOffset = torsionOffset + (torsion ? 6 : 0)
        // The elliptic block: its 5 x 5 response (4 records), then that response's spectrum (9).
        let complianceOffset = ellipticOffset + (angularArticulated ? 13 : 0)
        let momentumOffset = complianceOffset + (compliance ? 1 : 0)
        let adhesionOffset = momentumOffset + (momentum ? 2 : 0)
        let rowSize = adhesionOffset + (adhesive ? 1 : 0)

        let poseOffsets = [
            ("P_BODY", 0), ("P_SHAPE", bodyCount * 2), ("P_AABB", bodyCount * 2 + shapeCount * 2),
            ("P_PREV", bodyCount * 2 + shapeCount * 4), ("P_WORLD_GRAVITY", bodyCount * 4 + shapeCount * 4),
        ]
        let grid = BroadPhaseGrid(
            shapeDiagonals: boundedShapes.map { hullDiagonals[$0.hull] + 2 * $0.gap }, bodyPoses: bodyPoses,
            bodyCount: bodyCount, shapeCount: shapeCount)
        let capacity = try capacities ?? Capacities(bodies: bodyCount, shapes: shapeCount,
            staticShapes: sparseFilters ? shapes.filter { $0.body < 0 }.count : 0, options: options)
        let maxContacts = capacity.contacts, maxUnits = capacity.units, palette = Capacity.colorWords * 32
        let reductionHash = options.contactReductionPolicy.rawValue == 2
            ? max(256, 1 << (Int.bitWidth - max(maxContacts * 2 - 1, 1).leadingZeroBitCount))
            : 0
        let anchorRecords = anchorBeta > 0 ? maxContacts : capacity.anchorHash
        var scheduleOffsets: [(String, Int)] = []
        cursor = 0
        for (name, words) in [
            ("S_CSLOT", maxContacts), ("S_CLOCAL", maxContacts),
            ("S_UKEY", maxUnits), ("S_USIZE", maxUnits), ("S_USTART", maxUnits + 1), ("S_CSTART", palette + 2),
            ("S_META", 9),
            ("S_CORDER", maxContacts), ("S_RK0", maxContacts), ("S_RK1", maxContacts), ("S_RK2", maxContacts),
            ("S_KEPT", maxContacts), ("S_OSTART", maxUnits),
            ("S_LEAD", maxContacts), ("S_SLOT", maxContacts * 26), ("S_ROWOF", maxContacts), ("S_RUNIT", maxContacts),
            ("S_PCOL", maxContacts), ("S_PORD", maxContacts),
            ("S_UTC", maxUnits), ("S_UTP", maxUnits), ("S_UF", bodyCount + articulationCount),
            ("S_UFF", bodyCount + articulationCount),
            ("S_RCON", maxContacts), ("S_RREST", maxContacts), ("S_RSPRING", maxContacts), ("S_WWIN", capacity.warmStartHash),
            ("S_WSLOT", maxContacts + capacity.articulationRows),
            // Batches (see Prepare.metal, "Colors"): the bodies shared in
            // some batch, the rows each body has per batch, and the
            // shared bodies' accumulators.
            ("S_SHLIST", bodyCount + 1), ("S_SHCNT", max(bodyCount, 1) * Capacity.batches),
            ("S_SHACC", max(bodyCount, 1) * 12),
            // The constraint families' cached contact requests (Prepare.metal,
            // reserve_contact_families), live only within the reservation.
            ("S_FREQ", options.constraintFamilies != nil ? maxContacts : 0),
            // O(n) open-addressing hash table for body-pair contact reduction of large units (> 32 contacts).
            ("S_RHT_FLAG", 1), ("S_RHT", reductionHash),
            // Active-extent tracking for warm-start and friction-anchor hash tables, plus compact
            // active body-pair unit lists for friction-patch build (Newton PR #6127).
            ("S_WH_COUNT", 2), ("S_WH_SLOTS", (maxContacts + capacity.articulationRows) * 2),
            ("S_AH_COUNT", 2), ("S_AH_SLOTS", maxUnits * 2),
            ("S_PATCH_COUNT", 2), ("S_PATCH_ACTIVE", maxUnits), ("S_PATCH_LARGE", maxUnits),
        ] {
            _ = reserve(name, words, in: &scheduleOffsets)
        }
        let scheduleWords = cursor
        let widestArticulation = max(1, articulations.map(\.dofCount).max() ?? 0)
        let denseAdhesionOffset = denseHeader
        let observe = !options.observables.isEmpty
        let denseObservationOffset = denseHeader + (adhesive ? 1 : 0)
        let denseConeOffset = denseObservationOffset + (observe ? 12 : 0)
        let denseHeaderWords = denseConeOffset + (denseCone ? 6 : 0)
        let denseRowSize = denseHeaderWords + 6 * widestArticulation
        var articulationOffsets: [(String, Int)] = []
        cursor = 0
        for (name, floats) in [
            ("A_Q", initialCoordinates.count), ("A_QD", dofCount), ("A_QDH", dofCount), ("A_INT", dofCount),
            ("A_TGT", dofCount), ("A_TGTV", dofCount),
            ("A_LIM", 2 * dofCount), ("A_DRV", dofCount), ("A_JFL", dofCount), ("A_JF", dofCount),
            ("A_BF", bodyCount * 8), ("A_SLP", (bodyCount + articulationCount) * 4),
            ("A_FRIC", dofCount), ("A_HINV", dofCount), ("A_LINK", max(linkCount, 1) * linkBlock),
            ("A_SNAP", bodyCount * 8 + dofCount), ("A_VMEAN", bodyCount * 8 + dofCount), ("A_DQ_FROZEN", dofCount), ("A_VLG", dofCount + bodyCount * 6),
            ("A_AVL", articulationCount), ("A_LG", dofCount), ("A_RL", dofCount), ("A_RLN", articulationCount),
            ("A_ULOAD", anchorBeta > 0 ? maxUnits : 0),
            ("A_DENSE", capacity.articulationRows * denseRowSize),
            ("A_CABLE_DAHL", hasDahlCables ? max(linkCount, 1) * 8 : 0),
        ] {
            _ = reserve(name, max(floats, 1), in: &articulationOffsets)
        }
        if options.massMatrixInterval > 1 {
            _ = reserve("A_MASS_DT", articulationCount, in: &articulationOffsets)
            _ = reserve("A_MASS_STEP", articulationCount, in: &articulationOffsets)
            _ = reserve("A_MASS_AXES", dofCount * 6, in: &articulationOffsets)
            _ = reserve("A_MASS_ARM", linkCount * 3, in: &articulationOffsets)
            _ = reserve("A_MASS_DIAG", dofCount, in: &articulationOffsets)
        }
        let sleepMotionEnabled = options.sleeping && options.sleepMotionThreshold > 0
        if sleepMotionEnabled {
            _ = reserve("A_SLP_POSE", max(bodyCount, 1) * 8, in: &articulationOffsets)
        }
        let articulationFloats = cursor
        func offset(_ name: String, in table: [(String, Int)]) -> Int { table.first { $0.0 == name }!.1 }

        var depth: [Int] = []
        for link in links { depth.append(link.parent >= 0 ? depth[link.parent] + 1 : 1) }
        if options.pinchBlocks {
            if adhesive {
                throw ColoredSceneError.unsupported("pinchBlocks is incompatible with contact adhesion")
            }
            if frictionMode != 0 {
                throw ColoredSceneError.unsupported("pinchBlocks requires a decoupled friction model")
            }
            if angular || torsion {
                throw ColoredSceneError.unsupported(
                    "pinchBlocks is incompatible with angular or torsional contact friction")
            }
        }
        var constants: [String: Double] = [
            "TGT_HELD": input.bakedTargets?.held == true ? 1 : 0, "NEST": momentum ? 1 : 0,
            "PINCH_BLOCKS": (options.pinchBlocks && articulationCount > 0) ? 1 : 0,
            "MO": Double(momentumOffset),
            "NB": Double(bodyCount), "NBP": Double(max(bodyCount, 1)), "NBP2": Double(max(bodyCount, 1) * 2),
            "NCOLW": Double(Capacity.colorWords), "NCOL": Double(palette), "NBATCH": Double(Capacity.batches),
            "GLOBAL_CONTACT_WORLDS": Double(globalWorlds),
            "NATIVE_FILTER_GROUPS": input.usesNativeCollisionGroups && sparseFilters ? 1 : 0,
            "SPARSE_FILTERS": sparseFilters ? 1 : 0, "LOCAL_WORLDS": Double(logical), "NS": Double(shapeCount), "NSC": Double(max(copyShapes, 1)),
            // Copies of the scene, and the coordinates and dofs of one copy's articulations.
            "NCOPY": Double(input.replicas), "NQC": Double(initialCoordinates.count / input.replicas),
            "NDC": Double(dofCount / input.replicas),
            "NA": Double(articulationCount), "NL": Double(linkCount), "ND": Double(dofCount),
            "NDP": Double(max(dofCount, 1)),
            "NPIN": Double(bodyClosures.count), "NPINCOL": Double(closureColors),
            "PINR": Double(Self.closureRecords), "F_PIN_GAMMA": options.closureCompliance, "PIN_HINGES": hasHinges ? 1 : 0,
            "NLOOP": Double(loopJoints.count), "NMIMIC": Double(mimics.count), "CTRL_KIND": controlKind,
            "CTRL_A": controlCoordinate, "CTRL_B": controlDof,
            "NLP": Double(max(linkCount, 1)), "NDA": Double(widestArticulation), "JDIM": Double(3 * widestArticulation),
            "STABLE_ABA": widestArticulation > 64 || links.contains { $0.type == JointType.ball || $0.type == JointType.cable } ? 1 : 0,
            "HAS_CABLE": hasCables ? 1 : 0,
            "HAS_CABLE_DAHL": hasDahlCables ? 1 : 0,
            "MAXDENSE": Double(capacity.articulationRows), "DHDR": Double(denseHeaderWords), "DPS": Double(denseRowSize),
            "ADHESION": adhesive ? 1 : 0, "ADHO": Double(adhesionOffset), "DADH": Double(denseAdhesionOffset),
            "OBSERVE": observe ? 1 : 0, "OBS_CONTACT": options.observables.contains(.contactForce) ? 1 : 0,
            "DOBS": Double(denseObservationOffset),
            "PRESCRIBED_JOINTS": links.isEmpty ? 0 : 1,
            "DENSE_CONE": denseCone ? 1 : 0, "DCONE": Double(denseConeOffset),
            "MAXP": Double(capacity.pairs), "MAXC": Double(maxContacts), "MAXU": Double(maxUnits),
            "RH": Double(reductionHash),
            "WH": Double(capacity.warmStartHash),
            "ROWS": Double(rowSize), "RSP": angular ? 24 : 12, "PO": Double(patchOffset),
            "FMO": Double(frictionModeOffset), "FMODE": Double(frictionMode),
            "PATCH": anchorBeta > 0 ? 1 : 0, "F_ANCHOR_BETA": anchorBeta,
            "EXTRA": anchorBeta > 0 ? 1 : 0,
            "F_CFM": options.cfm,
            "REST": options.restitution && !compliance ? 1 : 0,
            // Threads of the prepare threadgroup, and keys per contact-sort block.
            "PWG": 1024, "CSB": 1024,
            "CTI": options.contactsThenJoints ? 1 : 0,
            "SLEEP": options.sleeping ? 1 : 0, "REQUIRE_SLEEP_SUPPORT": options.sleepRequiresPhysicalSupport ? 1 : 0, "F_SLEEP_LIN": options.sleepLinearThreshold,
            "F_SLEEP_ANG": options.sleepAngularThreshold, "F_SLEEP_TIME": options.sleepQuietTime,
            "SLEEP_MOTION": sleepMotionEnabled ? 1 : 0,
            "F_SLEEP_MOTION_SQ": sleepMotionEnabled ? options.sleepMotionThreshold * options.sleepMotionThreshold : 0,
            "DRIVE_ROWS": options.driveRows ? 1 : 0,
            "FUSE_VLIM": options.fusedVelocityLimits ? 1 : 0,
            "VLIM_ON": velocityLimitsEnabled ? 1 : 0,
            "TRACK_CONVERGENCE": options.convergenceEpsilon > 0 ? 1 : 0,
            "VELITERS": options.velocityIterations, "AH": Double(capacity.anchorHash), "AVN": Double(anchorWords), "AVCOUNT": Double(anchorRecords),
            "ANG": angular ? 1 : 0, "ANG_ART": angularArticulated ? 1 : 0,
            "JFL": dofs.contains { $0.loadCoefficient > 0 } ? 1 : 0, "TORS": torsion ? 1 : 0,
            "TO": Double(torsionOffset), "EO": Double(ellipticOffset),
            "CO": Double(complianceOffset),
            "COMPL": compliance ? 1 : 0,
            "CONTACT_REDUCTION": Double(options.contactReductionPolicy.rawValue),
            "HAS_PREDICT_CONTACTS": options.speculativeContactGapMax == nil ? 0 : 1,
            "F_PREDICT_CAP": Double(options.speculativeContactGapMax ?? 0),
            "REFRESH_SPHERE_PLANE": shapes.contains { $0.geometry == .sphere } && shapes.contains { $0.geometry == .plane } ? 1 : 0,

            "F_BP_CELL": options.bodyPairCellSize,
            "GRID_BUCKETS": Double(grid.buckets), "GRID_LEVELS": Double(BroadPhaseGrid.levels),
            "F_GRID_CELL": grid.cell,
            "F_GRID_X": grid.origin[0], "F_GRID_Y": grid.origin[1], "F_GRID_Z": grid.origin[2],
            "F_VLIM_FRAC": options.velocityLimitActivationFraction,
            "F_JL_GAP": min(options.jointLimitActivationGap ?? (options.driveRows ? 1e30 : 0.05), 1e30),
            "F_JL_SPEED": options.jointLimitActivationSpeedScale ?? (options.jointLimitActivationGap == nil && !options.driveRows ? 2 : 0),
            "VLIM_FREE": input.bodies.contains { $0.maxLinearSpeed > 0 || $0.maxAngularSpeed > 0 } ? 1 : 0,
            "JT_REVOLUTE": JointType.revolute, "JT_PRISMATIC": JointType.prismatic, "JT_BALL": JointType.ball,
            "JT_FIXED": JointType.fixed, "JT_FREE": JointType.free, "JT_D6": JointType.d6, "JT_DISTANCE": JointType.distance,
            "JT_CABLE": JointType.cable,

            "PER_DOF_DRIVE_MODE": dofs.contains { $0.driveAsRow != nil } ? 1 : 0,
            "CLIP_AUGMENTED_DRIVE": dofs.contains { $0.clampsExplicitDriveEffort } ? 1 : 0,
            "DRIVE_SCALED": options.scaleSaturatedDrives ? 1 : 0,
            "FRICTION_COMBINE": Double(options.frictionCombine.rawValue),
            "RESTITUTION_COMBINE": Double(options.restitutionCombine.rawValue),
            // The widest joint, the deepest root path and the largest articulation size the
            // per-thread scratch of the articulation routines.
            "JM": links.contains { $0.dofCount > 3 } ? 6 : 3, "MAXPATH": Double(max(1, depth.max() ?? 0)),
            "MAXLP": Double(max(1, articulations.map(\.linkCount).max() ?? 0)),
        ]
        for (name, value) in floatOffsets + wordOffsets + poseOffsets + scheduleOffsets + articulationOffsets {
            constants[name] = Double(value)
        }

        // Initial articulation state: coordinates, targets, and the rates of floating bases.
        var articulationState = [Float](repeating: 0, count: articulationFloats)
        var hasInitialBodyWrenches = false
        let bodyForces = offset("A_BF", in: articulationOffsets)
        for (body, record) in input.bodies.enumerated() where record.appliedWrench != SteelSpatialForce() {
            hasInitialBodyWrenches = true
            for k in 0..<3 {
                let force = record.appliedWrench.force[k], torque = record.appliedWrench.torque[k]
                guard force.isFinite && torque.isFinite else {
                    throw ColoredSceneError.unsupported("body \(body) has a non-finite applied wrench")
                }
                articulationState[bodyForces + body * 8 + k] = force
                articulationState[bodyForces + body * 8 + 4 + k] = torque
            }
        }
        for (k, value) in initialCoordinates.enumerated() {
            articulationState[offset("A_Q", in: articulationOffsets) + k] = Float(value)
        }
        for (k, value) in targetPositions.enumerated() {
            articulationState[offset("A_TGT", in: articulationOffsets) + k] = Float(value)
        }
        for (k, value) in targetVelocities.enumerated() {
            articulationState[offset("A_TGTV", in: articulationOffsets) + k] = Float(value)
        }
        var twists = [Float](repeating: 0, count: bodyCount * 8)
        do {
            for b in 0..<bodyCount where bodyKind[b] == BodyKind.free {
                guard let given = input.bodies[b].twist else { continue }
                let twist = array(given.linear) + array(given.angular)
                for (k, value) in [twist[0], twist[1], twist[2], 0, twist[3], twist[4], twist[5], 0].enumerated() {
                    twists[b * 8 + k] = Float(value)
                }
            }
            // The other joints' initial rates.
            for link in links where !(link.type == JointType.free && link.parent < 0) {
                for (k, rate) in joints[link.joint].rates.prefix(link.dofCount).enumerated() {
                    articulationState[offset("A_QD", in: articulationOffsets) + link.dof + k] = Float(rate)
                }
            }
            // A floating base takes its twist as the free joint's rate: the velocity of the joint
            // origin, then the angular velocity.
            for link in links where link.type == JointType.free && link.parent < 0 {
                guard let given = input.bodies[link.body].twist else { continue }
                let body = input.bodies[link.body], joint = joints[link.joint]
                let toParent = simd_quatd(vector: joint.parentFrame.rotation).inverse
                let arm = simd_quatd(vector: body.pose.rotation).act(joint.childFrame.position - body.centreOfMass)
                let v = toParent.act(given.linear + simd_cross(given.angular, arm))
                let w = toParent.act(given.angular)
                for (k, value) in (array(v) + array(w)).enumerated() {
                    articulationState[offset("A_QD", in: articulationOffsets) + link.dof + k] = Float(value)
                }
            }
        }

        // Per-body scratch (twists and link impulses in the solve, the masks and counters of the
        // coloring, the links a contact reaches) lives in threadgroup memory while it fits Metal's
        // limit there, and in device memory otherwise; BIG tells the kernels which.
        let linkImpulseBytes = articulationCount > 0 ? max(bodyCount, 1) * 2 * 16 : 16
        let solveBytes = max(bodyCount, 1) * 2 * 16 + linkImpulseBytes + max(dofCount, 1) * 4 + (palette + 2) * 4 + 256 * 4 + 64
        let prepareBytes = 1024 * 4 + (palette + 2) * 4 + 32 * 4 + max(bodyCount, 1) * 4 + max(linkCount, 1) * 4 + 64
        let refreshBytes = max(bodyCount, 1) * (Capacity.colorWords + 1) * 4 + (palette + 1) * 4 + 32 * 4 + 64
        let scratchOnDevice = max(solveBytes, prepareBytes, refreshBytes) > Capacity.threadgroupBytes
        // Past a few thousand bodies one threadgroup is too few threads for the solve, and the host
        // sequences it over many (Solve.metal, WIDE). The one-threadgroup solve also holds the
        // joint rates in threadgroup memory, so a scene with more dofs than fit there is sequenced
        // too. `wide_solve` in the scene's solver block chooses for the scene.
        let jointRatesFit = max(dofCount, 1) * 4 + (palette + 2) * 4 + 256 * 4 + 64 <= Capacity.threadgroupBytes
        let wide = sequenced ?? options.sequenced ?? (bodyCount >= Capacity.wideSolveBodies || !jointRatesFit)
        let hasCurved = shapes.contains { $0.curvedScale != nil }
        let curvedQueryStatus = 16 + (checksGlobal ? globalWorlds + 1 : 0)
        constants["MASS_INTERVAL"] = Double(options.massMatrixInterval)
        constants["PREP_INTERVAL"] = Double(options.prepareInterval)
        constants["HAS_LOCAL_GRAVITY"] = hasLocalGravity ? 1 : 0
        constants["HAS_FREE_ARMATURE"] = hasFreeArmature ? 1 : 0
        constants["HAS_CURVED"] = hasCurved ? 1 : 0
        if hasMeshSDF { constants["HAS_MESH_SDF"] = 1 }
        let family = options.constraintFamilies
        let familyStart = curvedQueryStatus + (hasCurved ? 1 : 0)
        let flagsOffset = familyStart + maxContacts + dofCount + loopJoints.count + mimics.count + bodyClosures.count
        constants["FAMILY_STATUS"] = family != nil ? Double(familyStart) : 0
        constants["FAMILY_WORLDS"] = Double(logical)
        constants["FAMILY_FLAGS"] = family != nil ? Double(flagsOffset) : 0
        constants["FAMILY_RESPONDS_GLOBAL"] = input.bodies.indices.contains { input.bodies[$0].world < 0 && hasResponseDOFs($0) } ? 1 : 0
        constants["FAMILY_PROP"] = options.constraintFamilyResponse == .propagation ? 1 : 0
        constants["FAMILY_A"] = Double(family?.articulation ?? 0)
        constants["FAMILY_F"] = Double(family?.freeBody ?? 0)
        constants["FAMILY_P"] = Double(family?.effectivePropagation ?? 0)
        constants["CURVED_QUERY_STATUS"] = Double(curvedQueryStatus)
        constants["BIG"] = scratchOnDevice || wide ? 1 : 0
        constants["WIDE"] = wide ? 1 : 0
        // A batch of patches can occupy a SIMD group only if enough pairs can exist.
        let parallelPairs = min(capacity.pairs, shapes.count * (shapes.count - 1) / 2) >= 32
        // One bit per shape and peer, held in the hash grid's unused bucket and entry storage.
        // Larger scenes and multi-world heterogeneous scenes keep the hierarchical grid and its
        // linear world-hashed memory bound instead of O(W^2) pair-mask scans.
        let maskWords = shapes.count * ((shapes.count + 31) / 32)
        let useCellMasks = maskWords <= 2 * grid.buckets + 1 + 16 * shapes.count
            && !(logical > 1 && sparseFilters && shapes.count >= 64)
        constants["PAIR_CELL_MASKS"] = useCellMasks ? 1 : 0
        constants["PACK_MANIFOLDS"] = parallelPairs ? 1 : 0
        constants["REDUCE_RUNS"] = parallelPairs && !wide && constants["CONTACT_REDUCTION"] == 2 ? 1 : 0
        guard wide || jointRatesFit else {
            throw ColoredSceneError.unsupported(
                "\(dofCount) joint dofs with the step not sequenced: the one-threadgroup solve holds the joint rates in threadgroup memory, which fits about \((Capacity.threadgroupBytes - 1400) / 4)"
            )
        }
        guard bodyCount <= Capacity.bodies else {
            throw ColoredSceneError.unsupported("\(bodyCount) bodies (at most \(Capacity.bodies))")
        }

        func contents<Element>(_ size: Int, _ initial: [Element]? = nil) -> ColoredPackedScene.Contents {
            let rounded = max(16, (size + 15) / 16 * 16)
            guard let initial, !initial.isEmpty else { return .init(size: rounded) }
            var data = initial.withUnsafeBytes { Data($0) }
            data.append(Data(count: rounded - data.count))
            return .init(size: rounded, initial: data)
        }
        let buffers: [ColoredBuffer: ColoredPackedScene.Contents] = [
            .sceneFloats: contents(sceneFloats.values.count * 4, sceneFloats.values),
            .sceneWords: contents(sceneWords.count * 4, sceneWords),
            .poses: contents((bodyCount * 4 + shapeCount * 4 + 1) * 16, bodyPoses),
            .twists: contents(bodyCount * 2 * 16, twists),
            .counters: contents(4 * (family != nil ? flagsOffset + logical + 1 : familyStart), [UInt32]?.none),
            .pairs: contents(capacity.pairs * 8, [UInt32]?.none),
            // Contact records, then the shapes' friction pair per contact.
            .contacts: contents(maxContacts * 6 * 16, [UInt32]?.none),
            .rawContacts: contents(maxContacts * 6 * 16, [UInt32]?.none),
            .schedule: contents(scheduleWords * 4, [UInt32]?.none),
            // Row records, then the slot table (three records per scheduled row).
            .rows: contents(maxContacts * (rowSize + 3) * 16, [UInt32]?.none),
            // Contact impulses, then friction anchors.
            .warmStart: contents((capacity.warmStartHash * 10 + 2 * (capacity.anchorHash + anchorRecords * anchorWords) + 6 * (maxContacts + capacity.articulationRows)) * 4, [UInt32]?.none),
            .articulations: contents(articulationFloats * 4, articulationState),
            .statistics: contents(64, [UInt32]?.none),
            .sortScratch: contents(maxContacts * 16, [UInt32]?.none),
        ]

        let warmStart = options.warmStart ? 1.0 : 0.0
        let settings = ColoredStepSettings(
            baumgarte: Float(options.baumgarte), maxDepenetration: 2,
            warmStartScale: Float(warmStart * options.warmStartDecay),
            targetFrames: UInt32(targetFrames), drivenDofs: UInt32(drivenDofs),
            integralCount: UInt32(input.bakedTargets?.integralCount ?? 0))
        var packed = ColoredPackedScene(
            name: input.name, constants: constants, buffers: buffers, framesPerSecond: input.framesPerSecond,
            gravity: SIMD3<Float>(input.gravity), substeps: substeps, iterations: iterations, settings: settings,
            capacity: capacity)
        if hasMeshSDF {
            packed.meshSDFBuffers = [
                .bytes(contents(meshSDF.colliders.count * MemoryLayout<MeshSDFColliderGPU>.stride, meshSDF.colliders)),
                .grids(meshSDF.distances),
                .bytes(contents(meshSDF.samples.count * MemoryLayout<SIMD4<Float>>.stride, meshSDF.samples)),
            ]
        }
        packed.unsolvableGlobalArticulations = unsolvableGlobalArticulations.sorted()
        packed.mimicLayout = mimicLayout
        var loopLocations: [ColoredSceneInput.AuthoredLoop: ColoredPackedScene.LoopLocation] = [:]
        for (index, joint) in loopJoints.enumerated() { loopLocations[.joint(joint)] = .dense(index) }
        for (slot, index) in closureOrder.enumerated() { loopLocations[bodyClosureSources[index]] = .bodies(slot) }
        packed.loopLayout = try authoredLoopOrder.map { entry in
            guard let location = loopLocations[entry] else {
                throw ColoredSceneError.unsupported("an authored loop was not assigned a packed constraint")
            }
            return location
        }
        for (i, shape) in shapes.enumerated() where shape.group != 0 {
            let owner = ContactObject(body: shape.body, object: shape.object, shapeIndex: shape.sourceIndex ?? i)!
            packed.frictionEntries[owner, default: []].append(.init(index: i, original: Float(shape.friction)))
        }
        packed.jointLayout.coordinate = (0..<coordinateStart[jointCount]).map { packedCoordinate[$0] ?? -1 }
        packed.jointLayout.dof = (0..<dofStart[jointCount]).map { packedDof[$0] ?? -1 }
        for link in links where link.type == JointType.free && link.parent < 0 {
            let joint = joints[link.joint]
            freeRoots.append(
                .init(
                    coordinate: coordinateStart[link.joint], dof: dofStart[link.joint], body: link.body, floating: true,
                    parentFrame: joint.parentFrame, childFrame: joint.childFrame))
        }
        packed.jointLayout.freeRoots = freeRoots
        var authoredArticulationBodies: [Int: [Int]] = [:]
        var ownedBodies = Set<Int>()
        for articulation in articulationOrder where articulation >= 0 {
            let bodies = jointsOf[articulation]!.map { joints[$0].child }
            authoredArticulationBodies[articulation] = bodies
            ownedBodies.formUnion(bodies)
        }
        var modelArticulations: [[Int]] = []
        if let maxArt = authoredArticulationBodies.keys.max() {
            modelArticulations = (0...maxArt).map { authoredArticulationBodies[$0] ?? [] }
        }
        for body in 0..<bodyCount where !ownedBodies.contains(body) {
            modelArticulations.append([body])
        }
        packed.articulationBodies = modelArticulations
        var extensibleCables: [ColoredPackedScene.ExtensibleCable] = []
        for link in links where link.type == JointType.cable {
            let joint = joints[link.joint]
            guard joint.dofs.count == 6 else { continue }
            extensibleCables.append(
                .init(
                    coordinate: coordinateStart[link.joint], dof: dofStart[link.joint], body: link.body,
                    childFrame: joint.childFrame))
        }
        packed.jointLayout.extensibleCables = extensibleCables
        for j in loopJoints {
            for (k, value) in joints[j].coordinates.enumerated() {
                packed.jointLayout.closureCoordinates[coordinateStart[j] + k] = Float(value)
            }
            for (k, value) in joints[j].rates.enumerated() {
                packed.jointLayout.closureRates[dofStart[j] + k] = Float(value)
            }
        }
        packed.positionLimitsEnabled = limitsEnabled
        packed.bodyWorlds = input.bodies.map(\.world)
        packed.shapeWorlds = shapes.map(\.world)
        packed.shapeBodies = shapes.map(\.body)
        packed.articulationState = articulations.map { a in
            let first = links[a.linkStart], end = a.linkStart + a.linkCount
            let endCoordinate = end < links.count ? links[end].coordinate : initialCoordinates.count
            return .init(world: input.bodies[first.body].world, coordinates: first.coordinate..<endCoordinate,
                         rates: a.dofStart..<(a.dofStart + a.dofCount))
        }
        packed.sharedBodyCount = input.sharedBodies ?? bodyCount
        packed.hasInitialBodyWrenches = hasInitialBodyWrenches
        if shapes.contains(where: { $0.sourceShape != nil }) {
            packed.contactShapeSources = shapes.enumerated().map { $0.element.sourceShape ?? $0.offset }
        }
        for (b, body) in input.bodies.enumerated() {
            if let twist = body.passthroughTwist { packed.passthroughTwists[b] = twist }
        }
        packed.runtimeOptions.constraintFamilies = options.constraintFamilies
        packed.runtimeOptions.velocityIterations = Int(options.velocityIterations)
        packed.runtimeOptions.beta = Float(options.baumgarte)
        packed.runtimeOptions.contactHertz = options.contactHertz.map(Float.init)
        packed.runtimeOptions.contactDampingRatio = Float(options.contactDampingRatio)
        packed.runtimeOptions.scaleSaturatedDrives = options.scaleSaturatedDrives
        packed.runtimeOptions.contactSurfaceNormalVelocity = options.contactSurfaceNormalVelocity
        packed.runtimeOptions.omega = Float(options.relaxation)
        packed.runtimeOptions.contactWarmStart = options.warmStart
        packed.runtimeOptions.contactWarmStartDecay = Float(options.warmStartDecay)
        packed.runtimeOptions.restitutionVelocityThreshold = Float(options.restitutionSpeedThreshold)
        packed.runtimeOptions.contactSpeculativeScale = Float(options.speculativeScale)
        packed.runtimeOptions.contactGapGate = Float(options.gapGate)
        packed.runtimeOptions.convergenceEpsilon = Float(options.convergenceEpsilon)
        packed.constants["VEL_DRIVE_ACTIVE"] = options.activeVelocityDrives ? 1 : 0
        return packed
    }

    private enum BodyKind { static let free = 1, link = 2, immovable = 3 }

    private static func rotated(_ q: [Double], _ v: [Double]) -> [Double] {
        let (x, y, z, w) = (q[0], q[1], q[2], q[3])
        let ux = 2 * (x * v[0] + y * v[1] + z * v[2])
        let s2 = w * w - (x * x + y * y + z * z)
        let cx = y * v[2] - z * v[1], cy = z * v[0] - x * v[2], cz = x * v[1] - y * v[0]
        return [ux * x + s2 * v[0] + 2 * w * cx, ux * y + s2 * v[1] + 2 * w * cy, ux * z + s2 * v[2] + 2 * w * cz]
    }

    /// Euclidean length, scaled by the largest component with a compensated sum, so that it agrees
    /// to the last bit with the scenes' reference packing.
    private static func length(_ x: Double, _ y: Double, _ z: Double) -> Double {
        let largest = max(abs(x), abs(y), abs(z))
        if largest == 0 { return 0 }
        var sum = 0.0, compensation = 0.0
        for component in [x, y, z] {
            let scaled = component / largest
            let summand = scaled * scaled - compensation
            let next = sum + summand
            compensation = (next - sum) - summand
            sum = next
        }
        return sum.squareRoot() * largest
    }

    /// The inverse of a row-major 3x3 matrix, or zero when it is singular.
    private static func inverted(_ m: [Double]) -> [Double] {
        let (a, b, c, d, e, f, g, h, i) = (m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8])
        let A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g
        let determinant = a * A + b * B + c * C
        if abs(determinant) < 1e-30 { return [Double](repeating: 0, count: 9) }
        let k = 1 / determinant
        return [
            A * k, -(b * i - c * h) * k, (b * f - c * e) * k, B * k, (a * i - c * g) * k, -(a * f - c * d) * k, C * k,
            -(a * h - b * g) * k, (a * e - b * d) * k,
        ]
    }
}
