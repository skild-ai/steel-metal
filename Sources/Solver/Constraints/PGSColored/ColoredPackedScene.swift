// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Collision
import Scene

/// A buffer of the colored step. The raw value is the buffer's name in the scene layout.
enum ColoredBuffer: String, CaseIterable, Sendable {
    /// Static scene data read as floats: bodies, shapes, hull tables, joints.
    case sceneFloats = "statF"
    /// Static scene data read as unsigned integers: hull topology, collision filters, tables.
    case sceneWords = "statU"
    /// Body, shape and bounding-box poses.
    case poses
    /// Body twists, two float4 per body.
    case twists = "vel"
    case counters
    /// Broad-phase pairs.
    case pairs
    /// Contacts in sorted order.
    case contacts
    /// The solve schedule: units, colors, warm-start slots.
    case schedule = "sched"
    case rows
    /// Warm-start and friction-anchor tables.
    case warmStart = "warm"
    /// Articulation state and scratch.
    case articulations = "art"
    case statistics = "stats"
    case sortScratch = "scratch"
    /// Contacts as the narrow phase emits them, before sorting.
    case rawContacts = "craw"
}

/// The step parameters a scene fixes, apart from the clock.
struct ColoredStepSettings: Equatable, Sendable {
    public var baumgarte: Float
    public var maxDepenetration: Float
    public var warmStartScale: Float
    public var targetFrames: UInt32
    public var drivenDofs: UInt32
    public var integralCount: UInt32

    public init(
        baumgarte: Float, maxDepenetration: Float, warmStartScale: Float, targetFrames: UInt32,
        drivenDofs: UInt32, integralCount: UInt32
    ) {
        self.baumgarte = baumgarte
        self.maxDepenetration = maxDepenetration
        self.warmStartScale = warmStartScale
        self.targetFrames = targetFrames
        self.drivenDofs = drivenDofs
        self.integralCount = integralCount
    }
}

/// A scene packed for the colored step: the constants its kernels are compiled with, and the size
/// and initial contents of every buffer.
public struct ColoredPackedScene: Sendable {
    struct Contents: Equatable, Sendable {
        /// Size in bytes.
        public var size: Int
        /// Initial bytes, or nil for a buffer that starts zeroed.
        public var initial: Data?

        public init(size: Int, initial: Data? = nil) {
            self.size = size
            self.initial = initial
        }
    }

    enum MeshSDFBuffer: Equatable, Sendable {
        case bytes(Contents)
        case grids(MeshSDFDistanceGrids)

        var size: Int {
            switch self {
            case .bytes(let contents): return contents.size
            case .grids(let grids): return max(16, (grids.byteCount + 15) / 16 * 16)
            }
        }

        func copy(to target: UnsafeMutableRawBufferPointer) {
            switch self {
            case .bytes(let contents):
                contents.initial?.withUnsafeBytes { target.copyMemory(from: $0) }
            case .grids(let grids):
                grids.copy(to: target)
            }
        }
    }

    static let shapeStride = 7
    struct FrictionEntry: Sendable {
        let index: Int
        let original: Float
    }
    var frictionEntries: [ContactObject: [FrictionEntry]] = [:]

    /// Authored friction range for each selectable object, including compounds with mixed materials.
    public var objectFriction: [ContactObject: ClosedRange<Float>] {
        frictionEntries.mapValues { values in
            let first = values[0].original
            return values.reduce(first...first) { min($0.lowerBound, $1.original)...max($0.upperBound, $1.original) }
        }
    }

    public var name: String
    /// Scene constants by name. Names starting with `F_` are floats; the rest are unsigned integers.
    var constants: [String: Double]
    var buffers: [ColoredBuffer: Contents]
    var meshSDFBuffers: [MeshSDFBuffer] = []
    /// Optional per-world float model planes for L1-parametric pure batches (`batchWorlds > 1`).
    package var perWorldSceneFloats: [Data]? = nil
    /// Optional per-world initial state buffers (e.g. `.poses`, `.twists`, `.articulations`) for
    /// L1-parametric pure batches where worlds share topology & `sceneWords` but differ in state.
    var perWorldInitialBuffers: [ColoredBuffer: [Data]]? = nil
    public var framesPerSecond: Double
    public var gravity: SIMD3<Float>
    public var substeps: Int
    public var iterations: Int
    var settings: ColoredStepSettings
    /// Capacities of the working buffers. A frame that needs more than one stops the process
    /// (`ColoredSolver.requireCapacity`).
    public var capacity: ColoredScenePacker.Capacities
    /// Where the input's joint coordinates and dofs are in the step's own numbering.
    var jointLayout = JointLayout()
    /// Bodies belonging to each model/authored articulation index (including standalone free-body
    /// articulations), matching `SteelModel`'s articulation numbering.
    public internal(set) var articulationBodies: [[Int]] = []
    /// Global articulation indices with shapes that can meet responsive bodies outside world zero.
    public internal(set) var unsolvableGlobalArticulations: [Int] = []
    var contactShapeSources: [Int] = []
    var runtimeOptions = SteelOptions()
    var passthroughTwists: [Int: SteelBodyTwist] = [:]

    enum LoopLocation: Sendable {
        case dense(Int)
        case bodies(Int)
    }

    var loopLayout: [LoopLocation] = []
    /// The first float record of each authored scalar mimic, in input order.
    var mimicLayout: [Int] = []

    /// The step numbers the coordinates and dofs of articulated joints by articulation, and holds
    /// a lone free joint's body as a free body, with no joint coordinates at all.
    struct JointLayout: Sendable {
        /// Per coordinate and per dof of the input, in its joints' order: the step's index, or -1
        /// for a free body's joint.
        public var coordinate: [Int] = []
        public var dof: [Int] = []
        /// The free joints rooted in the world: those the step holds as free bodies, and the
        /// floating bases of articulations.
        public var freeRoots: [FreeRoot] = []
        /// Extensible 6-DOF cable joints whose linear rates convert between joint-origin (colored)
        /// and child-COM (serial) conventions.
        public var extensibleCables: [ExtensibleCable] = []
        var closureCoordinates: [Int: Float] = [:], closureRates: [Int: Float] = [:]
        public init() {}
    }

    /// An extensible 6-DOF cable joint. Colored kernels integrate the linear velocity of the child
    /// joint origin, while the serial convention reports the child COM's linear velocity, both in
    /// the parent joint frame.
    struct ExtensibleCable: Sendable {
        public var coordinate: Int, dof: Int
        public var body: Int
        public var childFrame: ColoredSceneInput.Pose
    }

    /// A free joint rooted in the world. Its coordinates are the joint's transform and its rates
    /// the linear velocity of the body's centre of mass and the angular velocity, both in the
    /// parent frame's axes: the serial model's convention.
    struct FreeRoot: Sendable {
        /// Where the joint's coordinates and dofs start in the input's numbering.
        public var coordinate: Int, dof: Int
        public var body: Int
        /// Whether the body is the base of an articulation, which the step numbers like any link.
        public var floating: Bool
        public var parentFrame: ColoredSceneInput.Pose, childFrame: ColoredSceneInput.Pose
    }
    var positionLimitsEnabled = true
    struct ArticulationState: Sendable {
        var world: Int
        var coordinates, rates: Range<Int>
    }
    var bodyWorlds: [Int] = []
    var shapeWorlds: [Int] = []
    var shapeBodies: [Int] = []
    var articulationState: [ArticulationState] = []

    /// The leading bodies that belong to the shared layout. Other slots can represent prescribed rotations.
    var sharedBodyCount = 0
    var hasInitialBodyWrenches = false

    init(
        name: String, constants: [String: Double], buffers: [ColoredBuffer: Contents], framesPerSecond: Double,
        gravity: SIMD3<Float>, substeps: Int, iterations: Int, settings: ColoredStepSettings,
        capacity: ColoredScenePacker.Capacities
    ) {
        self.name = name
        self.constants = constants
        self.buffers = buffers
        self.framesPerSecond = framesPerSecond
        self.gravity = gravity
        self.substeps = substeps
        self.iterations = iterations
        self.settings = settings
        self.capacity = capacity
    }

    public var bodyCount: Int { Int(constants["NB"] ?? 0) }
    /// Collision shapes, the ground among them.
    public var shapeCount: Int { Int(constants["NS"] ?? 0) }
    /// Whether Nesterov momentum acceleration is enabled on contact rows (`NEST == 1`).
    public var nesterovMomentum: Bool { (constants["NEST"] ?? 0) != 0 }
}
