import simd
import SteelCore

/// How faithfully Steel's built-in narrow phase covers a demo's contacts.
///
/// The Steel solvers carry a small built-in narrow phase for analytic boxes,
/// spheres and capsules (one shape per body, at the body origin) plus static
/// shapes and the ground plane. SteelCollision's producers cover the rest
/// (convex hulls, tori, compound and offset colliders, moving surfaces);
/// `DemoContactSource.automatic` switches to them for every scene that is not
/// `.builtIn`.
public enum DemoContactSupport: Equatable, Sendable {
    /// Every collision shape is an analytic primitive the built-in narrow phase
    /// handles exactly.
    case builtIn
    /// Some collision geometry is outside the built-in narrow phase (tori,
    /// convex hulls, compound or offset shapes): with built-in contacts it is
    /// reduced to each body's first primitive or ignored.
    case approximated(String)
    /// The scene cannot step on built-in contacts, only with an external
    /// contact stream (for example prescribed rotating surfaces).
    case requiresExternalContacts(String)

    public var label: String {
        switch self {
        case .builtIn: return "built-in"
        case .approximated: return "approximated"
        case .requiresExternalContacts: return "external-only"
        }
    }

    public var detail: String? {
        switch self {
        case .builtIn: return nil
        case .approximated(let why), .requiresExternalContacts(let why): return why
        }
    }

    /// Classify a scene against the built-in narrow phase. This mirrors what
    /// `SteelSceneCompiler` hands to the solver: the first enabled collider of
    /// each dynamic body as a box, sphere or capsule at the body origin, every
    /// static collider at its own pose, and tori as no shape at all.
    public static func classify(_ scene: PhysicsScene) -> DemoContactSupport {
        if !scene.spinners.isEmpty {
            return .requiresExternalContacts(
                "\(scene.spinners.count) prescribed rotating surface(s) need fresh external contacts every step")
        }
        if scene.colliders.contains(where: { $0.collisionEnabled && $0.meshSDF != nil }) {
            return .requiresExternalContacts("mesh SDF colliders need the contact producer")
        }
        var reasons: [String] = []
        var colliderCount: [Int: Int] = [:]
        var tori = 0, hulls = 0, offsets = 0
        for collider in scene.colliders where collider.collisionEnabled {
            guard scene.bodies.indices.contains(collider.body) else { continue }
            let dynamic = scene.bodies[collider.body].isDynamic
            if collider.shape == .torus { tori += 1 }
            if !collider.convexHullVertices.isEmpty || collider.convexAssetID != nil { hulls += 1 }
            guard dynamic else { continue }
            colliderCount[collider.body, default: 0] += 1
            let rotated = abs(abs(collider.localRotation.real) - 1) > 1e-6
            if simd_length(collider.localPosition) > 1e-6 || rotated { offsets += 1 }
        }
        let compound = colliderCount.values.filter { $0 > 1 }.count
        if tori > 0 { reasons.append("\(tori) torus collider(s) have no built-in contacts") }
        if hulls > 0 { reasons.append("\(hulls) convex-hull collider(s) collide as their primitive") }
        if compound > 0 { reasons.append("\(compound) compound bod(ies) collide through their first shape only") }
        if offsets > 0 { reasons.append("\(offsets) offset collider(s) are treated as centred") }
        return reasons.isEmpty ? .builtIn : .approximated(reasons.joined(separator: "; "))
    }
}

/// One entry of the headless demo catalogue.
public struct DemoCatalogEntry: Sendable {
    public let name: String
    public let summary: String
    public let tags: [String]

    public init(name: String, summary: String, tags: [String]) {
        self.name = name
        self.summary = summary
        self.tags = tags
    }

    /// Build the authored scene. `scale` follows avbd-metal's size picker:
    /// 1 = small (the original size), 2 = medium, 4 = large, 8 = giant.
    public func makeScene(scale: Int = 1, params: [String: Float] = [:]) -> PhysicsScene {
        guard let scene = Demos.make(name, scale: scale, params: params) else {
            preconditionFailure("catalogued demo \(name) has no builder")
        }
        return scene
    }

    public var tunables: [DemoParam] { Demos.tunables(name) }
}

/// The demos this repository can step with its own solver. Every name is also
/// accepted by `Demos.make`. `Demos.all` additionally lists ported scenes that
/// cannot run here (see `DemoCatalog.unavailable`).
public enum DemoCatalog {
    public static let entries: [DemoCatalogEntry] = [
        DemoCatalogEntry(
            name: "gaudifunicular",
            summary:
                "Gaudí-style hanging funicular model: capsule-link cords carrying stone loads converge to catenary form.",
            tags: ["rigid", "articulation", "joints", "closures", "large"]),
        DemoCatalogEntry(
            name: "boxofboxes",
            summary: "A dense lattice of identical cubes that reads as one larger box.",
            tags: ["rigid", "stack", "contacts"]),
        DemoCatalogEntry(
            name: "stack",
            summary: "A single column of ten unit cubes on the ground.",
            tags: ["rigid", "stack", "contacts"]),
        DemoCatalogEntry(
            name: "ratiostack",
            summary: "Mass-ratio stack: each box larger and heavier than the one beneath.",
            tags: ["rigid", "stack", "contacts", "mass-ratio"]),
        DemoCatalogEntry(
            name: "wall",
            summary: "A running-bond brick wall of 8 x 6 bricks.",
            tags: ["rigid", "stack", "contacts"]),
        DemoCatalogEntry(
            name: "pyramid",
            summary: "A two-dimensional pyramid of cubes, 8 at the base.",
            tags: ["rigid", "stack", "contacts"]),
        DemoCatalogEntry(
            name: "pendulum",
            summary: "A 20-link hinged chain with a heavy bob (100:1 mass ratio) in one exact articulation.",
            tags: ["articulation", "joints", "mass-ratio"]),
        DemoCatalogEntry(
            name: "boxpile",
            summary: "200 random cubes dropped into a pile.",
            tags: ["rigid", "contacts"]),
        DemoCatalogEntry(
            name: "cardhouse",
            summary: "A house of leaning cards held up by friction alone.",
            tags: ["rigid", "stack", "friction"]),
        DemoCatalogEntry(
            name: "fracture",
            summary: "A brick wall glued by breakable welds, struck by a heavy ball.",
            tags: ["rigid", "joints", "closures", "fracture"]),
        DemoCatalogEntry(
            name: "bridge",
            summary:
                "Suspension bridge: towers, capsule-link catenary cables, hangers and a segmented deck, with drops.",
            tags: ["rigid", "articulation", "joints", "closures"]),
        DemoCatalogEntry(
            name: "tensegrity",
            summary: "A floating C-frame hanging entirely on chains.",
            tags: ["articulation", "joints", "closures"]),
        DemoCatalogEntry(
            name: "chainmail",
            summary: "Interlocking torus rings hung on flexible posts.",
            tags: ["rigid", "joints", "tori"]),
        DemoCatalogEntry(
            name: "treadmill",
            summary: "A hinged-plank conveyor driven by prescribed rotating paddle wheels, with cargo.",
            tags: ["articulation", "joints", "closures", "kinematic"]),
        DemoCatalogEntry(
            name: "jenga",
            summary: "An 18-level Jenga tower of alternating three-block layers.",
            tags: ["rigid", "stack", "friction"]),
        DemoCatalogEntry(
            name: "dominoes",
            summary: "A spiral domino run kicked off by a rolling ball.",
            tags: ["rigid", "contacts", "authored-velocity"]),
        DemoCatalogEntry(
            name: "car",
            summary: "A car with hinged torus wheels rolling down a banked track.",
            tags: ["articulation", "joints", "tori"]),
        DemoCatalogEntry(
            name: "marblerun",
            summary: "Marble roller coaster on capsule rails with a hinged windmill and seesaw.",
            tags: ["rigid", "joints", "contacts"]),
        DemoCatalogEntry(
            name: "wreckingball",
            summary: "A crane's wrecking ball swings into a furnished open-frame building.",
            tags: ["rigid", "articulation", "joints", "closures", "large"]),
        DemoCatalogEntry(
            name: "trebuchet",
            summary: "Counterweight trebuchet with a chain sling against a fracture-jointed castle.",
            tags: ["articulation", "joints", "closures", "fracture", "large"]),
        DemoCatalogEntry(
            name: "rubegoldberg",
            summary: "Causal cascade: marble rail, chute, dominoes, seesaw, basin, ramp, tower.",
            tags: ["rigid", "contacts"]),
        DemoCatalogEntry(
            name: "cargo",
            summary: "Open plastic storage totes that nest under gravity.",
            tags: ["rigid", "compound"]),
        DemoCatalogEntry(
            name: "robotdrop",
            summary: "A free-base humanoid dummy drops onto clutter while a moving crate strikes it.",
            tags: ["robot", "articulation", "joints", "contacts", "authored-velocity"]),
        DemoCatalogEntry(
            name: "spinflight",
            summary: "Equal ballistic sphere launches with different spin rates.",
            tags: ["rigid", "qualification", "authored-velocity"]),
        DemoCatalogEntry(
            name: "gyroflight",
            summary: "Torque-free anisotropic bars tumbling at three spin rates.",
            tags: ["rigid", "qualification", "authored-velocity"]),
        DemoCatalogEntry(
            name: "precisionfall",
            summary: "Free fall at an altitude where one gravity step is below a Float ULP.",
            tags: ["rigid", "qualification"]),
        DemoCatalogEntry(
            name: "dragpayload",
            summary: "Floating light links carrying heavy payloads; angular drag must not move the COM.",
            tags: ["articulation", "qualification", "damping"]),
        DemoCatalogEntry(
            name: "actuatorload",
            summary: "Loaded servos with 5, 40 and 100 N m effort limits.",
            tags: ["robot", "articulation", "drives", "qualification"]),
        DemoCatalogEntry(
            name: "fourbar",
            summary: "Hanging parallelogram linkages with a loop closure.",
            tags: ["articulation", "joints", "closures", "qualification"]),
        DemoCatalogEntry(
            name: "restitution",
            summary: "Elastic drops with slightly different impact phases.",
            tags: ["rigid", "restitution", "qualification"]),
        DemoCatalogEntry(
            name: "slopefriction",
            summary: "Boxes on a 30-degree ramp with friction straddling the stick threshold.",
            tags: ["rigid", "friction", "qualification"]),
        DemoCatalogEntry(
            name: "patchfriction",
            summary: "Three pads: translation, spin, and both sharing one friction budget.",
            tags: ["rigid", "friction", "qualification", "authored-velocity"]),
        DemoCatalogEntry(
            name: "stickslip",
            summary: "Incline between the static and kinetic friction angles: resting and sliding pads.",
            tags: ["rigid", "friction", "qualification", "authored-velocity"]),
        DemoCatalogEntry(
            name: "seamslide",
            summary: "Equivalent solid and tiled supports must brake identical sliders equally.",
            tags: ["rigid", "friction", "qualification", "authored-velocity"]),
        DemoCatalogEntry(
            name: "loadedslide",
            summary: "A heavy payload on sliding supports; the assembly must stop without shearing.",
            tags: ["rigid", "friction", "qualification", "authored-velocity"]),
        DemoCatalogEntry(
            name: "android",
            summary: "A destructible brick android statue held by weak breakable mortar.",
            tags: ["rigid", "joints", "closures", "fracture"]),
        DemoCatalogEntry(
            name: "armsweep",
            summary: "A three-joint servo arm sweeps keyframed targets through a row of block towers.",
            tags: ["robot", "articulation", "drives", "controller"]),
    ]

    /// Ported scenes that this repository cannot step, with the reason.
    public static let unavailable: [(name: String, reason: String)] = []

    public static var names: [String] { entries.map(\.name) }

    public static func entry(named name: String) -> DemoCatalogEntry? {
        entries.first { $0.name == name }
    }
}
