import Foundation

/// A buffer of the colored step. The raw value is the buffer's name in the scene layout.
public enum ColoredBuffer: String, CaseIterable, Sendable {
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
public struct ColoredStepSettings: Equatable, Sendable {
    public var baumgarte: Float
    public var maxDepenetration: Float
    public var warmStartScale: Float
    public var targetFrames: UInt32
    public var drivenDofs: UInt32
    public var integralCount: UInt32
    public var regularization: Float

    public init(
        baumgarte: Float, maxDepenetration: Float, warmStartScale: Float, targetFrames: UInt32,
        drivenDofs: UInt32, integralCount: UInt32, regularization: Float
    ) {
        self.baumgarte = baumgarte
        self.maxDepenetration = maxDepenetration
        self.warmStartScale = warmStartScale
        self.targetFrames = targetFrames
        self.drivenDofs = drivenDofs
        self.integralCount = integralCount
        self.regularization = regularization
    }
}

/// A scene packed for the colored step: the constants its kernels are compiled with, and the size
/// and initial contents of every buffer.
public struct ColoredPackedScene: Sendable {
    public struct Contents: Equatable, Sendable {
        /// Size in bytes.
        public var size: Int
        /// Initial bytes, or nil for a buffer that starts zeroed.
        public var initial: Data?

        public init(size: Int, initial: Data? = nil) {
            self.size = size
            self.initial = initial
        }
    }

    public var name: String
    /// Scene constants by name. Names starting with `F_` are floats; the rest are unsigned integers.
    public var constants: [String: Double]
    public var buffers: [ColoredBuffer: Contents]
    public var framesPerSecond: Double
    public var gravity: SIMD3<Float>
    public var substeps: Int
    public var iterations: Int
    public var settings: ColoredStepSettings
    /// Per body, whether the mouse spring may pull it: free bodies and the movable links of
    /// articulations without drives (or of every articulation when the scene says so); never
    /// kinematic bodies, and none when the scene turns dragging off.
    public var draggableBodies: [Bool]
    /// Capacities of the working buffers. A frame that needs more than one stops the process
    /// (`ColoredSolver.requireCapacity`).
    public var capacity: ColoredScenePacker.Capacities
    /// Where the input's joint coordinates and dofs are in the step's own numbering.
    public var jointLayout = JointLayout()

    /// The step numbers the coordinates and dofs of articulated joints by articulation, and holds
    /// a lone free joint's body as a free body, with no joint coordinates at all.
    public struct JointLayout: Sendable {
        /// Per coordinate and per dof of the input, in its joints' order: the step's index, or -1
        /// for a free body's joint.
        public var coordinate: [Int] = []
        public var dof: [Int] = []
        /// The free bodies: the input coordinate and dof their joint starts at, and the body.
        public var freeBodies: [(coordinate: Int, dof: Int, body: Int)] = []
        public init() {}
    }

    public init(
        name: String, constants: [String: Double], buffers: [ColoredBuffer: Contents], framesPerSecond: Double,
        gravity: SIMD3<Float>, substeps: Int, iterations: Int, settings: ColoredStepSettings, draggableBodies: [Bool],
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
        self.draggableBodies = draggableBodies
        self.capacity = capacity
    }

    public var bodyCount: Int { Int(constants["NB"] ?? 0) }
}
