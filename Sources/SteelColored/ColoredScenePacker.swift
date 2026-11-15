import Foundation

/// Packs a scene folder into the buffers and constants of the colored step.
///
/// The layout is the one the kernels read: static scene tables (`sceneFloats`, `sceneWords`),
/// poses, articulation state, and the working buffers sized by the fixed capacities below.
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
        public static let articulations = 256
        /// Bodies from which the host sequences prepare and the solve over many threadgroups. The
        /// two forms take the same time at about 1400 awake dominoes, 2600 with three quarters of
        /// them asleep, and 2400 to 2800 bodies of a pile (Documentation/Colored.md, Large scenes).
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
        public var unitHash: Int { 2 * units }
        public var warmStartHash: Int { 2 * contacts }
        public var anchorHash: Int { 2 * units }

        public static let sceneKeys = (pairs: "max_pairs", contacts: "max_contacts", units: "max_body_pairs", articulationRows: "max_articulation_rows")

        /// The capacities for a scene of this size, with whatever its `solver` block sets.
        init(bodies: Int, shapes: Int, solver options: SceneValue) throws {
            func powerOfTwo(atLeast count: Int, from floor: Int) -> Int {
                var size = floor
                while size < count { size *= 2 }
                return size
            }
            func setting(_ key: String, or automatic: Int) throws -> Int {
                guard let value = options[key].number else { return automatic }
                guard value >= 1, value <= Double(1 << 26), value == value.rounded() else {
                    throw ColoredSceneError.unsupported("solver.\(key) = \(value): a capacity is a whole number from 1 to \(1 << 26)")
                }
                return Int(value)
            }
            let everyPair = max(shapes * (shapes - 1) / 2, 1)
            pairs = try setting(Self.sceneKeys.pairs, or: everyPair <= 4 << 20 ? everyPair : powerOfTwo(atLeast: 512 * shapes, from: 16384))
            // The contact sort works in blocks of 1024, and the hash tables are twice a capacity.
            contacts = powerOfTwo(atLeast: try setting(Self.sceneKeys.contacts, or: 32 * shapes), from: 8192)
            units = powerOfTwo(atLeast: try setting(Self.sceneKeys.units, or: 16 * bodies), from: 2048)
            articulationRows = try setting(Self.sceneKeys.articulationRows, or: 512)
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
        static let prismatic = 0.0, revolute = 1.0, ball = 2.0, fixed = 3.0, free = 4.0, distance = 5.0, d6 = 6.0
    }

    /// Floats of one link's block in the articulation buffer.
    private static let linkBlock = 268
    /// Floats of a dense row's header.
    private static let denseHeader = 25
    private static let combineRules = ["average", "min", "multiply", "max"]
    private static let frictionModes = ["fixed_normal", "bisection", "bisection_desaxce", "coulomb_newton"]

    private struct Dof {
        var armature, stiffness, damping, effort, lower, upper: Double
        var limited: Bool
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
        var offset, ratio: Double
        var followerCoordinate, leaderCoordinate: Int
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

    /// What this packer lays out differently from the reference packing it is checked against: the
    /// tables of the shared-body scheme, appended to the schedule, a third slot-table record, and
    /// a row record without the bodies' responses (Common.metal, ResponseBase).
    static let additions = (constants: ["S_BROWS", "S_SHLIST", "S_SHCNT", "S_SHACC", "NBATCH", "BIG", "WIDE", "RSP", "GRID_BUCKETS", "GRID_LEVELS", "F_GRID_CELL", "F_GRID_X", "F_GRID_Y", "F_GRID_Z"], grownBuffers: [ColoredBuffer.schedule],
                            // The row record: its size, the offsets of its option blocks, and the buffer of them.
                            rowLayout: (constants: ["ROWS", "PO", "FMO", "TO", "EO", "CO", "MO"], buffer: ColoredBuffer.rows),
                            // The reference dispatches its narrow phase indirectly; nothing here does.
                            omittedBuffers: ["indirect"])

    public static func pack(sceneFolder: URL) throws -> ColoredPackedScene {
        try pack(ColoredSceneFile(folder: sceneFolder))
    }

    /// - Parameters:
    ///   - capacities: the working buffers' capacities; from the scene when nil.
    ///   - sequenced: whether the host sequences prepare and the solve over many threadgroups;
    ///     from the scene's size or its `wide_solve` setting when nil.
    static func pack(_ file: ColoredSceneFile, capacities: Capacities? = nil, sequenced: Bool? = nil) throws -> ColoredPackedScene {
        let scene = file.root
        let bodies = scene["bodies"], joints = scene["joints"], options = scene["solver"]
        let bodyCount = Int(bodies["count"].number(or: 0)), jointCount = Int(joints["count"].number(or: 0))
        let substeps = Int(scene["substeps"].number(or: 1)), iterations = Int(scene["iterations"].number(or: 1))
        guard substeps <= Capacity.substeps else { throw ColoredSceneError.unsupported("\(substeps) substeps (at most \(Capacity.substeps))") }

        let jointType = joints["type"].numbers, jointParent = joints["parent"].numbers.map { Int($0) }, jointChild = joints["child"].numbers.map { Int($0) }
        let jointArticulation = joints["articulation"].numbers.map { Int($0) }
        let coordinateStart = joints["q_start"].numbers.map { Int($0) }, dofStart = joints["qd_start"].numbers.map { Int($0) }
        let coordinates = joints["q"].numbers
        let isKinematic = { (body: Int) in bodies["kinematic"][body].isOn }
        let quaternion = { (frame: [Double]) in Array(frame[3..<7]) }

        // Joints by articulation, in order of first appearance.
        var articulationOrder: [Int] = [], jointsOf: [Int: [Int]] = [:]
        for j in 0..<jointCount {
            if jointsOf[jointArticulation[j]] == nil { articulationOrder.append(jointArticulation[j]) }
            jointsOf[jointArticulation[j], default: []].append(j)
        }

        var bodyKind = [Int](repeating: BodyKind.free, count: bodyCount)
        var bodyArticulation = [Int](repeating: -1, count: bodyCount), bodyLink = [Int](repeating: -1, count: bodyCount)
        var articulations: [Articulation] = [], links: [Link] = [], dofs: [Dof] = []
        var initialCoordinates: [Double] = [], targetPositions: [Double] = [], targetVelocities: [Double] = []
        // Scene coordinate and dof indices to the packed ones.
        var packedCoordinate: [Int: Int] = [:], packedDof: [Int: Int] = [:]
        var loopJoints: [Int] = []
        let limitsEnabled = options["enable_joint_limits"].isOn, jointFrictionEnabled = options["enable_joint_friction"].isOn
        let velocityLimitsEnabled = options["enable_joint_velocity_limits"].isOn

        for articulation in articulationOrder {
            let members = jointsOf[articulation]!
            // Joints outside any articulation close loops.
            if articulation < 0 { loopJoints.append(contentsOf: members); continue }
            // A lone free or distance joint is a free body.
            if members.count == 1, jointType[members[0]] == JointType.free || jointType[members[0]] == JointType.distance { continue }
            let index = articulations.count, firstLink = links.count, firstDof = dofs.count
            var linkOfBody: [Int: Int] = [:]
            for j in members {
                // Distance joints step as free ones; their distance limits are not enforced.
                let type = jointType[j] == JointType.distance ? JointType.free : jointType[j]
                guard [JointType.fixed, JointType.revolute, JointType.prismatic, JointType.ball, JointType.free, JointType.d6].contains(type) else {
                    throw ColoredSceneError.unsupported("joint type \(Int(type))")
                }
                let body = jointChild[j], link = links.count
                linkOfBody[body] = link
                let parentLink = jointParent[j] >= 0 ? (linkOfBody[jointParent[j]] ?? -1) : -1
                let dofCount = dofStart[j + 1] - dofStart[j], coordinateCount = coordinateStart[j + 1] - coordinateStart[j]
                let dof = dofs.count, coordinate = initialCoordinates.count
                let scalar = type == JointType.revolute || type == JointType.prismatic || type == JointType.d6
                for k in 0..<dofCount {
                    let d = dofStart[j] + k
                    let lower = joints["lower"][d].number(or: .nan), upper = joints["upper"][d].number(or: .nan)
                    let velocityLimit = joints["vel_limit"][d].number(or: .nan)
                    dofs.append(Dof(
                        armature: isKinematic(body) ? 1e9 : joints["armature"][d].number(or: .nan),
                        stiffness: joints["ke"][d].number(or: .nan), damping: joints["kd"][d].number(or: .nan), effort: joints["effort"][d].number(or: .nan),
                        lower: lower, upper: upper,
                        // Bounds beyond 1e5 mean unlimited.
                        limited: limitsEnabled && scalar && lower > -1e5 && upper < 1e5,
                        link: link,
                        passiveDamping: joints["passive_damping"][d].number(or: 0),
                        friction: jointFrictionEnabled ? joints["friction"][d].number(or: .nan) : 0,
                        axis: joints["axis"][d].numbers, scalar: scalar,
                        springStiffness: scalar ? joints["spring_stiffness"][d].number(or: 0) : 0,
                        springReference: joints["spring_ref"][d].number(or: 0),
                        loadCoefficient: jointFrictionEnabled && scalar ? joints["friction_load_coefficient"][d].number(or: 0) : 0,
                        velocityLimit: scalar && velocityLimitsEnabled && velocityLimit < 1e5 ? velocityLimit : -1))
                    targetVelocities.append(joints["target_qd"].isOn ? joints["target_qd"][d].number(or: .nan) : 0)
                }
                for k in 0..<coordinateCount {
                    packedCoordinate[coordinateStart[j] + k] = initialCoordinates.count
                    initialCoordinates.append(coordinates[coordinateStart[j] + k])
                }
                for k in 0..<dofCount { packedDof[dofStart[j] + k] = dof + k }
                // Position targets are per coordinate; a scalar joint has one coordinate per dof.
                let targets = joints["target_q"].isAbsent ? joints["q"] : joints["target_q"]
                for k in 0..<dofCount { targetPositions.append(scalar ? targets[coordinateStart[j] + k].number(or: .nan) : 0) }
                let parentMovable = parentLink >= 0 && links[parentLink].movable
                links.append(Link(type: type, parent: parentLink, dof: dof, dofCount: dofCount, linearDofs: joints["dof_dim"][j][0].number(or: 0),
                                  coordinate: coordinate, body: body, joint: j, movable: dofCount > 0 || parentMovable))
                bodyKind[body] = BodyKind.link; bodyArticulation[body] = index; bodyLink[body] = link
            }
            articulations.append(Articulation(linkStart: firstLink, linkCount: links.count - firstLink, dofStart: firstDof, dofCount: dofs.count - firstDof))
        }
        guard articulations.count <= Capacity.articulations else {
            throw ColoredSceneError.unsupported("\(articulations.count) articulations (the solve handles at most \(Capacity.articulations))")
        }

        var mimics: [Mimic] = []
        func addMimic(follower: Int, leader: Int, offset: Double, ratio: Double) throws {
            for k in 0..<(dofStart[follower + 1] - dofStart[follower]) {
                let articulation = bodyArticulation[jointChild[follower]]
                guard let fd = packedDof[dofStart[follower] + k], let ld = packedDof[dofStart[leader] + k], articulation == bodyArticulation[jointChild[leader]] else {
                    throw ColoredSceneError.unsupported("a mimic joint whose follower and leader are not in one articulation")
                }
                let first = articulations[articulation].dofStart
                mimics.append(Mimic(articulation: articulation, follower: fd - first, leader: ld - first, offset: offset, ratio: ratio,
                                    followerCoordinate: packedCoordinate[coordinateStart[follower] + k] ?? 0, leaderCoordinate: packedCoordinate[coordinateStart[leader] + k] ?? 0))
            }
        }
        for (follower, leader) in joints["mimic_joint"].numbers.enumerated() where leader >= 0 {
            try addMimic(follower: follower, leader: Int(leader), offset: joints["mimic_coeffs"][follower][0].number(or: .nan), ratio: joints["mimic_coeffs"][follower][1].number(or: .nan))
        }
        for mimic in scene["mimics"].elements where mimic["enabled"].isOn {
            try addMimic(follower: Int(mimic["follower"].number(or: 0)), leader: Int(mimic["leader"].number(or: 0)), offset: mimic["c0"].number(or: .nan), ratio: mimic["c1"].number(or: .nan))
        }
        let linkCount = links.count, dofCount = dofs.count, articulationCount = articulations.count
        let isDriven = articulations.map { articulation in dofs[articulation.dofStart..<articulation.dofStart + articulation.dofCount].contains { $0.stiffness > 0 || $0.damping > 0 } }
        let dragging = scene["mouse_drag"]
        let draggingOff = (dragging.raw as? NSNumber)?.doubleValue == 0, pullsDriven = dragging.string == "all"
        let draggableBodies = (0..<bodyCount).map { body -> Bool in
            if draggingOff || isKinematic(body) { return false }
            if bodyKind[body] == BodyKind.free { return true }
            return links[bodyLink[body]].movable && (pullsDriven || !isDriven[bodyArticulation[body]])
        }

        // Collision shapes and their hulls; shapes sharing vertex data share a hull.
        let shapes = scene["shapes"].elements.filter { $0["hull"].isOn || $0["plane"].isOn }
        var hullIndex: [Int: Int] = [:], hulls: [SceneValue] = []
        for shape in shapes where shape["hull"].isOn {
            let key = Int(shape["hull"]["verts"]["off"].number(or: -1))
            if hullIndex[key] == nil { hullIndex[key] = hulls.count; hulls.append(shape["hull"]) }
        }
        let shapeCount = shapes.count, hullCount = hulls.count
        let hullVertexCounts = hulls.map { Int($0["nv"].number(or: 0)) }, hullFaceCounts = hulls.map { Int($0["nf"].number(or: 0)) }
        let vertexTotal = hullVertexCounts.reduce(0, +), faceTotal = hullFaceCounts.reduce(0, +)
        let faceVertexTotal = hulls.reduce(0) { $0 + Int($1["face_verts"]["n"].number(or: 0)) }
        // Unique hull edges (v0 < v1) with their two faces, for the Gauss-map edge test.
        var hullEdges: [[[UInt32]]] = []
        for (h, hull) in hulls.enumerated() {
            let faceStart = try file.words(hull["face_start"]), faceVertices = try file.words(hull["face_verts"])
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
        let targetFrames = scene["target_frames"].number(or: 0), drivenDofs = scene["driven"].number(or: 0)

        // Static float tables, in float4 records.
        var floatOffsets: [(String, Int)] = [], cursor = 0
        func reserve(_ name: String, _ records: Int, in table: inout [(String, Int)]) -> Int {
            table.append((name, cursor)); cursor += records
            return table[table.count - 1].1
        }
        let bodyTable = reserve("SF_BODY", bodyCount * 8, in: &floatOffsets)
        let shapeTable = reserve("SF_SHAPE", shapeCount * 7, in: &floatOffsets)
        let hullBoundsTable = reserve("SF_HAABB", hullCount * 2, in: &floatOffsets)
        var hullDiagonals = [Double](repeating: 0, count: hullCount)
        let vertexTable = reserve("SF_VERTS", vertexTotal, in: &floatOffsets)
        let planeTable = reserve("SF_FPLANE", faceTotal, in: &floatOffsets)
        let linkTable = reserve("SF_LINK", max(linkCount, 1) * 6, in: &floatOffsets)
        let dofTable = reserve("SF_DOF", max(dofCount, 1) * 5, in: &floatOffsets)
        let pathTable = reserve("SF_PATH", Int((targetFrames * drivenDofs / 4).rounded(.up)), in: &floatOffsets)
        let loopTable = reserve("SF_LOOP", max(loopJoints.count, 1) * 5, in: &floatOffsets)
        let mimicTable = reserve("SF_MIMIC", max(mimics.count, 1) * 2, in: &floatOffsets)
        let controlTable = reserve("SF_CTRL", 1, in: &floatOffsets)
        var sceneFloats = FloatTable(records: cursor)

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
        let filterWords = reserve("SU_FILTER", (shapeCount * shapeCount + 31) / 32, in: &wordOffsets)
        var sceneWords = [UInt32](repeating: 0, count: cursor)
        func exclude(_ a: Int, _ b: Int) {
            for k in [a * shapeCount + b, b * shapeCount + a] { sceneWords[filterWords + (k >> 5)] |= 1 << UInt32(k & 31) }
        }
        var collisionIndex: [Int: Int] = [:]
        for (i, shape) in scene["shapes"].elements.enumerated() where shape["hull"].isOn || shape["plane"].isOn { collisionIndex[i] = collisionIndex.count }
        for pair in scene["filters"].elements {
            guard let a = collisionIndex[Int(pair[0].number(or: -1))], let b = collisionIndex[Int(pair[1].number(or: -1))] else { continue }
            exclude(a, b)
        }
        // World and collision-group rules: shapes meet within a world (or with the shared world),
        // and a positive group meets itself and negative groups.
        let worlds = shapes.map { $0["world"].number(or: -1) }, groups = shapes.map { $0["group"].number(or: -1) }
        for a in 0..<shapeCount {
            for b in (a + 1)..<max(shapeCount, a + 1) {
                let sameWorld = worlds[a] < 0 || worlds[b] < 0 || worlds[a] == worlds[b]
                let ga = groups[a], gb = groups[b]
                let groupsMeet = ga != 0 && gb != 0 && (ga > 0 ? (ga == gb || gb < 0) : ga != gb)
                if !(sameWorld && groupsMeet) { exclude(a, b) }
            }
        }

        // Bodies: (inverse mass, kind, articulation, link), (centre of mass, mass), inertia rows with
        // (radius, angular damping, linear speed cap) in w, inverse inertia rows with (angular speed
        // cap, depenetration speed cap, flags) in w.
        var bodyPoses = [Float](repeating: 0, count: bodyCount * 8)
        for b in 0..<bodyCount {
            let o = (bodyTable + b * 8) * 4
            let mass = bodies["mass"][b].number(or: .nan), link = bodyLink[b]
            if bodyKind[b] == BodyKind.link && !links[link].movable { bodyKind[b] = BodyKind.immovable }
            let kinematic = isKinematic(b)
            sceneFloats.set([mass > 0 && !kinematic ? 1 / mass : 0, Double(bodyKind[b]), Double(bodyArticulation[b]), Double(link)], at: o)
            let centre = bodies["com"][b].numbers
            sceneFloats.set(centre + [max(mass, 0)], at: o + 4)
            let inertia = bodies["inertia"][b].numbers, inverse = inverted(inertia)
            for r in 0..<3 {
                sceneFloats.set(Array(inertia[r * 3..<r * 3 + 3]) + [0], at: o + 8 + r * 4)
                sceneFloats.set(kinematic ? [0, 0, 0, 0] : Array(inverse[r * 3..<r * 3 + 3]) + [0], at: o + 20 + r * 4)
            }
            let frame = bodies["q"][b].numbers
            let offset = rotated(quaternion(frame), centre)
            for (k, value) in ([frame[0] + offset[0], frame[1] + offset[1], frame[2] + offset[2], 0] + quaternion(frame)).enumerated() { bodyPoses[b * 8 + k] = Float(value) }
        }
        // Bounding radius about the centre of mass, the scale friction anchors are matched at.
        var radius = [Float](repeating: 0, count: bodyCount)
        for shape in shapes {
            let body = Int(shape["body"].number(or: -1))
            if body < 0 || shape["plane"].isOn { continue }
            let centre = bodies["com"][body].numbers, frame = shape["xf"].numbers, primitive = shape["prim"]
            let kind = primitive["kind"].number
            var reach = kind == 1 ? primitive["r"].number(or: .nan) : (kind == 2 ? primitive["r"].number(or: .nan) + primitive["h"].number(or: .nan) : 0)
            if shape["hull"].isOn && !primitive["kind"].isOn {
                let vertices = try file.floats(shape["hull"]["verts"])
                for i in 0..<Int(shape["hull"]["nv"].number(or: 0)) {
                    reach = max(reach, length(Double(vertices[i * 3]), Double(vertices[i * 3 + 1]), Double(vertices[i * 3 + 2])))
                }
            }
            let distance = length(frame[0] - centre[0], frame[1] - centre[1], frame[2] - centre[2])
            radius[body] = Float(max(Double(radius[body]), distance + reach))
        }
        for b in 0..<bodyCount {
            let o = (bodyTable + b * 8) * 4
            sceneFloats.values[o + 11] = radius[b]
            // Flags: 1 kinematic (prescribed twist, infinite mass), 2 gravity disabled.
            sceneFloats.values[o + 31] = Float((isKinematic(b) ? 1 : 0) | (bodies["no_gravity"][b].isOn ? 2 : 0))
            sceneFloats.values[o + 15] = Float(bodies["angular_damping"][b].number(or: 0.05))
            sceneFloats.values[o + 19] = Float(bodies["max_linear_velocity"][b].number(or: -1))
            sceneFloats.values[o + 23] = Float(bodies["max_angular_velocity"][b].number(or: -1))
            sceneFloats.values[o + 27] = Float(bodies["max_depenetration_velocity"][b].number(or: -1))
        }

        // Reduction groups: each static shape its own, dynamic shapes by body and exact material.
        var dynamicGroups: [[Double?]: Int] = [:], groupCount = 0
        let reductionGroup: [Int] = shapes.map { shape in
            let key = ["body", "mu", "restitution", "mu_torsional", "mu_rolling", "ke", "kd", "condim", "torsion_radius"].map { shape[$0].number }
            if shape["body"].number(or: -1) >= 0, let group = dynamicGroups[key] { return group }
            if shape["body"].number(or: -1) >= 0 { dynamicGroups[key] = groupCount }
            groupCount += 1
            return groupCount - 1
        }
        let geometry = scene["geo_type_names"]
        func geometryScale(_ shape: SceneValue) throws -> [Double] {
            let type = shape["type"].number
            if type == geometry["SPHERE"].number || type == geometry["CAPSULE"].number { return [shape["prim"]["r"].number(or: .nan), shape["prim"]["h"].number(or: .nan), 0] }
            if type != geometry["BOX"].number && type != geometry["CYLINDER"].number { return [1, 1, 1] }
            // Box and cylinder sizes come from their hulls, which are centred on the shape frame.
            var extent = [0.0, 0.0, 0.0]
            for (i, v) in try file.floats(shape["hull"]["verts"]).enumerated() { extent[i % 3] = max(extent[i % 3], abs(Double(v))) }
            return type == geometry["BOX"].number ? extent : [extent[0], extent[2], 0]
        }
        // Shapes: (body, hull, friction, gap), position, orientation, (primitive kind, radius, half
        // height, torsion radius), (restitution, torsional, rolling, condim), (stiffness, damping,
        // reduction group), (geometry type, scale).
        var boundedShapes: [(hull: Int, gap: Double)] = []
        for (i, shape) in shapes.enumerated() {
            let o = (shapeTable + i * 7) * 4
            let frame = shape["xf"].numbers, primitive = shape["prim"], plane = shape["plane"].isOn
            let hull = shape["hull"].isOn ? hullIndex[Int(shape["hull"]["verts"]["off"].number(or: -1))]! : 0
            sceneFloats.set([shape["body"].number(or: .nan), Double(hull), shape["mu"].number(or: .nan), shape["gap"].number(or: 0.001)], at: o)
            if !plane { boundedShapes.append((hull, shape["gap"].number(or: 0.001))) }
            sceneFloats.set([frame[0], frame[1], frame[2], 0, frame[3], frame[4], frame[5], frame[6]], at: o + 4)
            sceneFloats.set([plane ? 4 : primitive["kind"].number(or: 0), primitive["r"].number(or: 0), primitive["h"].number(or: 0), shape["torsion_radius"].number(or: 0)], at: o + 12)
            sceneFloats.set([shape["restitution"].number(or: 0), shape["mu_torsional"].number(or: 0), shape["mu_rolling"].number(or: 0), shape["condim"].number(or: 3)], at: o + 16)
            sceneFloats.set([shape["ke"].number(or: 0), shape["kd"].number(or: 0), Double(reductionGroup[i]), 0], at: o + 20)
            sceneFloats.set([plane ? geometry["PLANE"].number(or: .nan) : shape["type"].number(or: .nan)] + (try geometryScale(shape)), at: o + 24)
        }
        // Hull geometry.
        var vertexCursor = 0, faceCursor = 0, faceVertexCursor = 0, edgeCursor = 0
        for (h, hull) in hulls.enumerated() {
            sceneWords[hullEdgeWords + h * 2] = UInt32(edgeCursor); sceneWords[hullEdgeWords + h * 2 + 1] = UInt32(hullEdges[h].count)
            for (k, edge) in hullEdges[h].enumerated() { sceneWords.replaceSubrange(edgeWords + (edgeCursor + k) * 4..<edgeWords + (edgeCursor + k) * 4 + 4, with: edge) }
            edgeCursor += hullEdges[h].count
            let vertices = try file.floats(hull["verts"]), planes = try file.floats(hull["face_planes"])
            let faceStart = try file.words(hull["face_start"]), faceVertices = try file.words(hull["face_verts"])
            var low = [1e30, 1e30, 1e30], high = [-1e30, -1e30, -1e30]
            defer { hullDiagonals[h] = sqrt((0..<3).reduce(0) { $0 + (high[$1] - low[$1]) * (high[$1] - low[$1]) }) }
            for i in 0..<hullVertexCounts[h] {
                for k in 0..<3 { low[k] = min(low[k], Double(vertices[i * 3 + k])); high[k] = max(high[k], Double(vertices[i * 3 + k])) }
                sceneFloats.set([vertices[i * 3], vertices[i * 3 + 1], vertices[i * 3 + 2], 0], at: (vertexTable + vertexCursor + i) * 4)
            }
            sceneFloats.set([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2, 0,
                             (high[0] - low[0]) / 2, (high[1] - low[1]) / 2, (high[2] - low[2]) / 2, 0], at: (hullBoundsTable + h * 2) * 4)
            sceneWords.replaceSubrange(hullWords + h * 4..<hullWords + h * 4 + 4, with: [UInt32(vertexCursor), UInt32(hullVertexCounts[h]), UInt32(faceCursor), UInt32(hullFaceCounts[h])])
            for f in 0..<hullFaceCounts[h] {
                sceneFloats.set(Array(planes[f * 4..<f * 4 + 4]), at: (planeTable + faceCursor + f) * 4)
                sceneWords[faceWords + (faceCursor + f) * 2] = UInt32(faceVertexCursor) + faceStart[f]
                sceneWords[faceWords + (faceCursor + f) * 2 + 1] = faceStart[f + 1] - faceStart[f]
            }
            sceneWords.replaceSubrange(faceVertexWords + faceVertexCursor..<faceVertexWords + faceVertexCursor + faceVertices.count, with: faceVertices)
            vertexCursor += hullVertexCounts[h]; faceCursor += hullFaceCounts[h]; faceVertexCursor += faceVertices.count
        }

        // Links: (type, parent, first dof, body), parent frame with the dof count, child frame with
        // the first coordinate, (axis, linear dofs of a D6).
        for (i, link) in links.enumerated() {
            let o = (linkTable + i * 6) * 4
            let parentFrame = joints["X_p"][link.joint].numbers, childFrame = joints["X_c"][link.joint].numbers
            let axis = link.dofCount == 1 ? joints["axis"][dofStart[link.joint]].numbers : [0, 0, 1]
            sceneFloats.set([link.type, Double(link.parent), Double(link.dof), Double(link.body)], at: o)
            sceneFloats.set([parentFrame[0], parentFrame[1], parentFrame[2], Double(link.dofCount)] + quaternion(parentFrame), at: o + 4)
            sceneFloats.set([childFrame[0], childFrame[1], childFrame[2], Double(link.coordinate)] + quaternion(childFrame), at: o + 12)
            sceneFloats.set(axis + [link.type == JointType.d6 ? link.linearDofs : 0], at: o + 20)
        }
        for (i, dof) in dofs.enumerated() {
            sceneFloats.set([dof.armature, dof.stiffness, dof.damping, dof.effort, dof.lower, dof.upper, dof.limited ? 1 : 0, Double(dof.link),
                             dof.passiveDamping, dof.friction, dof.velocityLimit, dof.scalar ? 1 : 0] + dof.axis
                            + [dof.loadCoefficient, dof.springStiffness, dof.springReference, 0, 0], at: (dofTable + i * 5) * 4)
        }
        for (i, articulation) in articulations.enumerated() {
            sceneWords.replaceSubrange(articulationWords + i * 4..<articulationWords + i * 4 + 4,
                                       with: [articulation.linkStart, articulation.linkCount, articulation.dofStart, articulation.dofCount].map { UInt32($0) })
        }
        // Articulations that own a loop closure or a mimic never sleep.
        for mimic in mimics { sceneWords[constrainedWords + mimic.articulation] = 1 }
        // Baked joint targets.
        if !scene["targets"].isAbsent { sceneFloats.set(try file.floats(scene["targets"]), at: pathTable * 4) }
        // Loop closures (ball or revolute), inside one articulation or to the world.
        for (i, j) in loopJoints.enumerated() {
            guard jointType[j] == JointType.ball || jointType[j] == JointType.revolute else { throw ColoredSceneError.unsupported("a loop joint of type \(Int(jointType[j]))") }
            let toWorld = jointParent[j] < 0
            let parentLink = toWorld ? -1 : bodyLink[jointParent[j]], childLink = bodyLink[jointChild[j]]
            guard childLink >= 0, toWorld || (parentLink >= 0 && bodyArticulation[jointParent[j]] == bodyArticulation[jointChild[j]]) else {
                throw ColoredSceneError.unsupported("a loop joint that does not close inside one articulation or to the world")
            }
            sceneWords[constrainedWords + bodyArticulation[jointChild[j]]] = 1
            let parentFrame = joints["X_p"][j].numbers, childFrame = joints["X_c"][j].numbers
            let axis = joints["axis"][dofStart[j]].isAbsent ? [0, 0, 1] : joints["axis"][dofStart[j]].numbers
            sceneFloats.set([Double(parentLink), Double(childLink), Double(bodyArticulation[jointChild[j]]), jointType[j] == JointType.revolute ? 1 : 0,
                             parentFrame[0], parentFrame[1], parentFrame[2], 0, childFrame[0], childFrame[1], childFrame[2], 0]
                            + rotated(quaternion(parentFrame), axis) + [0] + rotated(quaternion(childFrame), axis) + [0], at: (loopTable + i * 5) * 4)
        }
        for (i, mimic) in mimics.enumerated() {
            sceneFloats.set([Double(mimic.articulation), Double(mimic.follower), Double(mimic.leader), mimic.ratio,
                             Double(mimic.followerCoordinate), Double(mimic.leaderCoordinate), mimic.offset, 0], at: (mimicTable + i * 2) * 4)
        }
        // The one built-in scripted controller.
        var controlKind = 0.0, controlCoordinate = 0.0, controlDof = 0.0
        if scene["control"]["type"].string == "fader" {
            controlKind = 1
            controlCoordinate = Double(packedCoordinate[Int(scene["control"]["fader_q"].number(or: -1))] ?? 0)
            controlDof = Double(packedDof[Int(scene["control"]["wheel_v"].number(or: -1))] ?? 0)
            sceneFloats.set([scene["control"]["travel"].number(or: .nan), scene["control"]["max_speed"].number(or: .nan), 0, 0], at: controlTable * 4)
        }

        // Solver options over their defaults.
        func option(_ key: String, _ fallback: Double) throws -> Double {
            if (options.raw as? [String: Any])?[key] == nil { return fallback }
            guard let number = options[key].number else { throw ColoredSceneError.malformed("solver.\(key) is not a number") }
            return number
        }
        func named(_ key: String, _ fallback: String, among choices: [String]) throws -> Int {
            let value = options[key].isAbsent ? fallback : (options[key].string ?? "")
            guard let index = choices.firstIndex(of: value) else { throw ColoredSceneError.unsupported("solver.\(key) = \(value)") }
            return index
        }
        let frictionMode = try named("friction_mode", "fixed_normal", among: frictionModes)
        // Contacts are colored in contact order, once per detection; the other order Steel offers
        // (longest first, by row count) needs the rows, which change every substep.
        let longestFirst = try named("propagation_color_order", "contact", among: ["contact"]) == 1
        for (key, standard) in [("enable_bilateral_preelimination", 0.0), ("propagation_same_articulation_rows", 0.0), ("update_mass_matrix_interval", 1.0)] {
            if !options[key].isAbsent && options[key].number != standard { throw ColoredSceneError.unsupported("solver.\(key) = \(options[key].raw ?? "nil")") }
        }
        let angularArticulated = options["enable_torsional_rolling_friction"].isOn, compliance = options["contact_compliance"].isOn
        if angularArticulated && options["friction_anchor_beta"].number(or: 0) > 0 {
            throw ColoredSceneError.unsupported("enable_torsional_rolling_friction with a nonzero friction_anchor_beta")
        }
        // Friction anchors are off for the coupled friction modes, articulated angular rows and
        // compliant contacts.
        let anchorBeta = frictionMode > 0 || angularArticulated || compliance ? 0 : options["friction_anchor_beta"].number(or: 0.2)
        let sharedFrictionAnchor = options["contact_friction_shared_anchor"].isOn
        let freeTorsional = options["free_rigid_torsional_friction"].number(or: -1), freeRolling = options["free_rigid_rolling_friction"].number(or: -1)
        let angular = angularArticulated || freeTorsional > 0 || freeRolling > 0 || scene["shapes"].elements.contains { $0["condim"].number(or: 3) >= 4 }
        let torsion = scene["shapes"].elements.contains { $0["torsion_radius"].number(or: 0) > 0 }
        let momentum = options["nesterov_momentum"].isOn
        // The row record, in float4: the base row, then the optional parts in this order.
        // The fixed part of a row record is seven records, ten with angular friction
        // (Prepare.metal, build_row); the option blocks follow.
        let patchOffset = angular ? 10 : 7
        let frictionModeOffset = patchOffset + (anchorBeta > 0 || sharedFrictionAnchor ? 4 : 0)
        let torsionOffset = frictionModeOffset + (frictionMode > 0 ? 2 : 0)
        let ellipticOffset = torsionOffset + (torsion ? 5 : 0)
        // The elliptic block: its 5 x 5 response (4 records), then that response's spectrum (9).
        let complianceOffset = ellipticOffset + (angularArticulated ? 13 : 0)
        let momentumOffset = complianceOffset + (compliance ? 1 : 0)
        let rowSize = momentumOffset + (momentum ? 2 : 0)

        let poseOffsets = [("P_BODY", 0), ("P_SHAPE", bodyCount * 2), ("P_AABB", bodyCount * 2 + shapeCount * 2), ("P_PREV", bodyCount * 2 + shapeCount * 4)]
        let grid = BroadPhaseGrid(shapeDiagonals: boundedShapes.map { hullDiagonals[$0.hull] + 2 * $0.gap }, bodyPoses: bodyPoses, bodyCount: bodyCount, shapeCount: shapeCount)
        let capacity = try capacities ?? Capacities(bodies: bodyCount, shapes: shapeCount, solver: options)
        let maxContacts = capacity.contacts, maxUnits = capacity.units, palette = Capacity.colorWords * 32
        var scheduleOffsets: [(String, Int)] = []
        cursor = 0
        for (name, words) in [("S_HKEY", capacity.unitHash), ("S_HCNT", capacity.unitHash), ("S_SLOT2U", capacity.unitHash), ("S_CSLOT", maxContacts), ("S_CLOCAL", maxContacts),
                              ("S_USIZE_TMP", maxUnits), ("S_UKEY", maxUnits), ("S_USIZE", maxUnits), ("S_USTART", maxUnits + 1), ("S_CSTART", palette + 2), ("S_META", 8),
                              ("S_CORDER", maxContacts), ("S_RK0", maxContacts), ("S_RK1", maxContacts), ("S_RK2", maxContacts), ("S_KEPT", maxContacts), ("S_OSTART", maxUnits),
                              ("S_LEAD", maxContacts), ("S_SLOT", maxContacts * 26), ("S_ROWOF", maxContacts), ("S_RUNIT", maxContacts), ("S_PCOL", maxContacts), ("S_PORD", maxContacts),
                              ("S_UTC", maxUnits), ("S_UTP", maxUnits), ("S_UF", bodyCount + articulationCount), ("S_UFF", bodyCount + articulationCount),
                              ("S_RCON", maxContacts), ("S_WWIN", capacity.warmStartHash), ("S_UWOFF", capacity.unitHash), ("S_WALK", maxContacts), ("S_WSLOT", maxContacts + capacity.articulationRows),
                              // Batches (see Prepare.metal, "Colors and batches"): the rows each body carries,
                              // the bodies shared in some batch, the rows each body has per batch, and the
                              // shared bodies' accumulators.
                              ("S_BROWS", bodyCount + 1), ("S_SHLIST", bodyCount + 1), ("S_SHCNT", max(bodyCount, 1) * Capacity.batches), ("S_SHACC", max(bodyCount, 1) * 12)] {
            _ = reserve(name, words, in: &scheduleOffsets)
        }
        let scheduleWords = cursor
        let widestArticulation = max(1, articulations.map(\.dofCount).max() ?? 0)
        let denseRowSize = denseHeader + 6 * widestArticulation
        var articulationOffsets: [(String, Int)] = []
        cursor = 0
        for (name, floats) in [("A_Q", initialCoordinates.count), ("A_QD", dofCount), ("A_QDH", dofCount), ("A_INT", dofCount), ("A_TGT", dofCount), ("A_TGTV", dofCount),
                               ("A_LIM", 2 * dofCount), ("A_DRV", dofCount), ("A_JFL", dofCount), ("A_JF", dofCount), ("A_BF", bodyCount * 8), ("A_SLP", (bodyCount + articulationCount) * 4),
                               ("A_FRIC", dofCount), ("A_HINV", dofCount), ("A_LINK", max(linkCount, 1) * linkBlock), ("A_SNAP", bodyCount * 8 + dofCount), ("A_VLG", dofCount + bodyCount * 6),
                               ("A_AVL", articulationCount), ("A_LG", dofCount), ("A_RL", dofCount), ("A_RLN", articulationCount), ("A_ULOAD", anchorBeta > 0 ? maxUnits : 0),
                               ("A_DENSE", capacity.articulationRows * denseRowSize)] {
            _ = reserve(name, max(floats, 1), in: &articulationOffsets)
        }
        let articulationFloats = cursor
        func offset(_ name: String, in table: [(String, Int)]) -> Int { table.first { $0.0 == name }!.1 }

        let frictionIterations = try option("contact_friction_position_iterations", -1)
        let activationGap = options["joint_limit_activation_gap"]
        var depth: [Int] = []
        for link in links { depth.append(link.parent >= 0 ? depth[link.parent] + 1 : 1) }
        var constants: [String: Double] = [
            "TGT_HELD": scene["targets_held"].isOn ? 1 : 0, "NEST": momentum ? 1 : 0, "MO": Double(momentumOffset),
            "NB": Double(bodyCount), "NBP": Double(max(bodyCount, 1)), "NBP2": Double(max(bodyCount, 1) * 2),
            "NCOLW": Double(Capacity.colorWords), "NCOL": Double(palette), "NBATCH": Double(Capacity.batches), "NS": Double(shapeCount),
            "NA": Double(articulationCount), "NAP": Double(max(articulationCount, 1)), "NL": Double(linkCount), "ND": Double(dofCount), "NDP": Double(max(dofCount, 1)),
            "NLOOP": Double(loopJoints.count), "NMIMIC": Double(mimics.count), "CTRL_KIND": controlKind, "CTRL_A": controlCoordinate, "CTRL_B": controlDof,
            "NLP": Double(max(linkCount, 1)), "NDA": Double(widestArticulation), "JDIM": Double(3 * widestArticulation),
            "MAXDENSE": Double(capacity.articulationRows), "DHDR": Double(denseHeader), "DPS": Double(denseRowSize),
            "MAXP": Double(capacity.pairs), "MAXC": Double(maxContacts), "MAXU": Double(maxUnits), "UH": Double(capacity.unitHash), "WH": Double(capacity.warmStartHash),
            "ROWS": Double(rowSize), "RSP": angular ? 24 : 12, "PO": Double(patchOffset), "FMO": Double(frictionModeOffset), "FMODE": Double(frictionMode),
            "PATCH": anchorBeta > 0 ? 1 : 0, "F_ANCHOR_BETA": anchorBeta, "EXTRA": anchorBeta > 0 || sharedFrictionAnchor ? 1 : 0,
            "SHARED": options["contact_shared_anchor"].isOn ? 1 : 0, "FSHARED": sharedFrictionAnchor ? 1 : 0,
            "F_CFM": try option("cfm", 1e-6), "F_OMEGA": try option("relaxation", 1), "F_SPEC": try option("contact_speculative_scale", 1),
            "F_GAP_GATE": options["contact_gap_gate"].number(or: 1e30), "F_FGAP": options["contact_friction_gap_max"].number(or: 1e30),
            "F_FSCALE": try option("contact_friction_scale", 1), "F_REST_SPEED": try option("restitution_velocity_threshold", 0.5),
            "REST": (options["enable_restitution"].isAbsent || options["enable_restitution"].isOn) && !compliance ? 1 : 0,
            // Threads of the prepare threadgroup, and keys per contact-sort block.
            "PWG": 1024, "CSB": 1024,
            "CTI": options["row_schedule"].string == "contact_then_internal" ? 1 : 0,
            "SLEEP": options["enable_sleeping"].isOn ? 1 : 0, "F_SLEEP_LIN": options["sleep_linear_threshold"].number(or: 0.05),
            "F_SLEEP_ANG": options["sleep_angular_threshold"].number(or: 0.15), "F_SLEEP_TIME": options["sleep_quiet_time"].number(or: 0.5),
            "DRIVE_ROWS": options["drive_mode"].string == "rows" ? 1 : 0, "VEL_DRIVE_ACTIVE": options["velocity_drive_mode"].string == "active" ? 1 : 0,
            "FUSE_VLIM": !options["fuse_joint_velocity_limits"].isAbsent && !options["fuse_joint_velocity_limits"].isOn ? 0 : 1,
            "VLIM_ON": velocityLimitsEnabled ? 1 : 0,
            "FSTART": frictionIterations < 0 ? 0 : Double(iterations) - min(frictionIterations, Double(iterations)),
            "VELITERS": try option("velocity_iterations", 0), "AH": Double(capacity.anchorHash),
            "ANG": angular ? 1 : 0, "ANG_ART": angularArticulated ? 1 : 0, "F_FR_MUT": freeTorsional, "F_FR_MUR": freeRolling,
            "JFL": dofs.contains { $0.loadCoefficient > 0 } ? 1 : 0, "TORS": torsion ? 1 : 0, "TO": Double(torsionOffset), "EO": Double(ellipticOffset),
            "PYRAMID": options["torsional_rolling_friction_cone"].string == "pyramidal" ? 1 : 0, "CO": Double(complianceOffset), "COMPL": compliance ? 1 : 0,
            "F_CREEP": options["torsional_rolling_friction_creep_speed"].number(or: 0), "F_BP_CELL": try option("body_pair_cell_size", 0.06),
            "LONGEST_FIRST": longestFirst ? 1 : 0,
            "GRID_BUCKETS": Double(grid.buckets), "GRID_LEVELS": Double(BroadPhaseGrid.levels), "F_GRID_CELL": grid.cell,
            "F_GRID_X": grid.origin[0], "F_GRID_Y": grid.origin[1], "F_GRID_Z": grid.origin[2],
            // SIMD groups of 32 threads, which every Apple GPU has.
            "SG": 1, "SG32": 1,
            "F_VLIM_FRAC": try option("velocity_limit_activation_fraction", 0),
            "F_JL_GAP": min(activationGap.number(or: 0.05), 1e30), "F_JL_SPEED": activationGap.isAbsent ? 2 : 0,
            "VLIM_FREE": bodies["max_linear_velocity"].isOn || bodies["max_angular_velocity"].isOn ? 1 : 0,
            "JT_REVOLUTE": JointType.revolute, "JT_PRISMATIC": JointType.prismatic, "JT_BALL": JointType.ball, "JT_FREE": JointType.free, "JT_D6": JointType.d6,
            "FRICTION_COMBINE": Double(try named("friction_combine", "average", among: combineRules)),
            "RESTITUTION_COMBINE": Double(try named("restitution_combine", "average", among: combineRules)),
            // The widest joint, the deepest root path and the largest articulation size the
            // per-thread scratch of the articulation routines.
            "JM": links.contains { $0.dofCount > 3 } ? 6 : 3, "MAXPATH": Double(max(1, depth.max() ?? 0)), "MAXLP": Double(max(1, articulations.map(\.linkCount).max() ?? 0)),
        ]
        for (name, value) in floatOffsets + wordOffsets + poseOffsets + scheduleOffsets + articulationOffsets { constants[name] = Double(value) }

        // Initial articulation state: coordinates, targets, and the rates of floating bases.
        var articulationState = [Float](repeating: 0, count: articulationFloats)
        for (k, value) in initialCoordinates.enumerated() { articulationState[offset("A_Q", in: articulationOffsets) + k] = Float(value) }
        for (k, value) in targetPositions.enumerated() { articulationState[offset("A_TGT", in: articulationOffsets) + k] = Float(value) }
        for (k, value) in targetVelocities.enumerated() { articulationState[offset("A_TGTV", in: articulationOffsets) + k] = Float(value) }
        var twists = [Float](repeating: 0, count: bodyCount * 8)
        if !bodies["twist"].isAbsent {
            for b in 0..<bodyCount where bodyKind[b] == BodyKind.free && !bodies["twist"][b].isAbsent {
                let twist = bodies["twist"][b].numbers
                for (k, value) in [twist[0], twist[1], twist[2], 0, twist[3], twist[4], twist[5], 0].enumerated() { twists[b * 8 + k] = Float(value) }
            }
            // A floating base takes its twist as the free joint's rate: the velocity of the joint
            // origin, then the angular velocity.
            for link in links where link.type == JointType.free && link.parent < 0 && !bodies["twist"][link.body].isAbsent {
                let twist = bodies["twist"][link.body].numbers, frame = bodies["q"][link.body].numbers
                let arm = rotated(quaternion(frame), bodies["com"][link.body].numbers)
                let w = Array(twist[3..<6])
                let v = [twist[0] - (w[1] * arm[2] - w[2] * arm[1]), twist[1] - (w[2] * arm[0] - w[0] * arm[2]), twist[2] - (w[0] * arm[1] - w[1] * arm[0])]
                for (k, value) in (v + w).enumerated() { articulationState[offset("A_QD", in: articulationOffsets) + link.dof + k] = Float(value) }
            }
        }

        // Per-body scratch (twists and link impulses in the solve, the masks and counters of the
        // coloring, the links a contact reaches) lives in threadgroup memory while it fits Metal's
        // limit there, and in device memory otherwise; BIG tells the kernels which.
        let solveBytes = max(bodyCount, 1) * 2 * 16 * 2 + max(dofCount, 1) * 4 + (palette + 2) * 4 + 256 * 4 + 64
        let prepareBytes = 1024 * 4 + (palette + 2) * 4 + 32 * 4 + max(bodyCount, 1) * 4 + max(linkCount, 1) * 4 + 64
        let refreshBytes = max(bodyCount, 1) * (Capacity.colorWords + 1) * 4 + (palette + 1) * 4 + 32 * 4 + 64
        let scratchOnDevice = max(solveBytes, prepareBytes, refreshBytes) > Capacity.threadgroupBytes
        // Past a few thousand bodies one threadgroup is too few threads for the solve, and the host
        // sequences it over many (Solve.metal, WIDE). The one-threadgroup solve also holds the
        // joint rates in threadgroup memory, so a scene with more dofs than fit there is sequenced
        // too. `wide_solve` in the scene's solver block chooses for the scene.
        let jointRatesFit = max(dofCount, 1) * 4 + (palette + 2) * 4 + 256 * 4 + 64 <= Capacity.threadgroupBytes
        let wide = sequenced ?? (options["wide_solve"].isAbsent ? bodyCount >= Capacity.wideSolveBodies || !jointRatesFit : options["wide_solve"].isOn)
        constants["BIG"] = scratchOnDevice || wide ? 1 : 0
        constants["WIDE"] = wide ? 1 : 0
        guard wide || jointRatesFit else {
            throw ColoredSceneError.unsupported("\(dofCount) joint dofs with wide_solve off: the one-threadgroup solve holds the joint rates in threadgroup memory, which fits about \((Capacity.threadgroupBytes - 1400) / 4)")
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
            .poses: contents((bodyCount * 4 + shapeCount * 4) * 16, bodyPoses),
            .twists: contents(bodyCount * 2 * 16, twists),
            .counters: contents(64, [UInt32]?.none),
            .pairs: contents(capacity.pairs * 8, [UInt32]?.none),
            // Contact records, then the shapes' friction pair per contact.
            .contacts: contents(maxContacts * 6 * 16, [UInt32]?.none),
            .rawContacts: contents(maxContacts * 6 * 16, [UInt32]?.none),
            .schedule: contents(scheduleWords * 4, [UInt32]?.none),
            // Row records, then the slot table (three records per scheduled row).
            .rows: contents(maxContacts * (rowSize + 3) * 16, [UInt32]?.none),
            // Contact impulses, then friction anchors.
            .warmStart: contents((capacity.warmStartHash * 10 + capacity.anchorHash * 30) * 4, [UInt32]?.none),
            .articulations: contents(articulationFloats * 4, articulationState),
            .statistics: contents(64, [UInt32]?.none),
            .sortScratch: contents(maxContacts * 16, [UInt32]?.none),
        ]

        let warmStart = options["contact_warmstart"].isOn ? 1.0 : 0.0
        let gravity = scene["gravity"].numbers
        let settings = ColoredStepSettings(
            baumgarte: Float(try option("baumgarte", 0.2)), maxDepenetration: 2,
            warmStartScale: Float(warmStart * (try option("contact_warmstart_decay", 1))),
            targetFrames: UInt32(targetFrames), drivenDofs: UInt32(drivenDofs), integralCount: UInt32(scene["integral_count"].number(or: 0)),
            regularization: compliance ? 0 : Float(options["contact_regularization"].number(or: 0)))
        return ColoredPackedScene(name: file.name, constants: constants, buffers: buffers, framesPerSecond: scene["fps"].number(or: 60),
                                  gravity: SIMD3(Float(gravity[0]), Float(gravity[1]), Float(gravity[2])), substeps: substeps, iterations: iterations, settings: settings, draggableBodies: draggableBodies, capacity: capacity)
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
        return [A * k, -(b * i - c * h) * k, (b * f - c * e) * k, B * k, (a * i - c * g) * k, -(a * f - c * d) * k, C * k, -(a * h - b * g) * k, (a * e - b * d) * k]
    }
}
