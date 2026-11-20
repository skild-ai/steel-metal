import simd
import SteelCore
import SteelDemos
import SteelMetal
import SteelScene
import XCTest

/// The compiler on hand-built descriptions: contact source selection, the producer path, names,
/// replication and validation.
final class SceneDescriptionCompileTests: XCTestCase {
    /// A box of 0.2 m above the ground, on a free joint, with the given collision shapes.
    func droppedBox(_ shapes: [SceneDescription.Shape], height: Double = 0.5) -> SceneDescription {
        var d = SceneDescription(name: "box")
        d.bodies = [.box(name: "box", mass: 1, halfExtents: SIMD3(repeating: 0.1))]
        d.joints = [.free("root", child: 0, pose: .translation(0, 0, height))]
        d.shapes = [.ground()] + shapes
        return d
    }

    func testCentredBoxUsesTheBuiltInNarrowPhase() throws {
        let d = droppedBox([.init(body: 0, geometry: .box(halfExtents: SIMD3(repeating: 0.1)))])
        let c = try SceneCompiler.compile(d)
        XCTAssertEqual(c.contactSource, .builtIn)
        XCTAssertTrue(c.model.groundEnabled)
        XCTAssertEqual(c.model.bodyShape[0], .box(F3(repeating: 0.1)))
    }

    /// Two offset spheres on one body need the producer; the body lands with both spheres on the
    /// ground (lowest point at z = 0 within the contact margin) on the CPU and on Metal.
    func testOffsetShapesUseTheProducerAndLand() throws {
        var a = SceneDescription.Shape(body: 0, pose: .translation(0.15, 0, 0), geometry: .sphere(radius: 0.05))
        var b = SceneDescription.Shape(body: 0, pose: .translation(-0.15, 0, 0), geometry: .sphere(radius: 0.05))
        a.name = "left"
        b.name = "right"
        let d = droppedBox([a, b], height: 0.3)
        XCTAssertThrowsError(try SceneCompiler.compile(d, options: SceneCompileOptions(contacts: .builtIn))) {
            XCTAssertEqual(($0 as? SceneCompileError)?.feature, .shapeOffset)
        }
        let c = try SceneCompiler.compile(d)
        XCTAssertEqual(c.contactSource, .producer)
        XCTAssertFalse(c.model.groundEnabled)
        XCTAssertEqual(c.model.contactBodyOfShape, [-1, 0, 0])  // ground (static), then the two spheres
        for backend in [DemoBackend.cpu, .metal] {
            let out = try CompiledSceneRunner(compiled: c, backend: backend).run(frames: 90)
            XCTAssertTrue(out.finite)
            let z = out.state.q[2]  // free joint position z of the body origin
            XCTAssertEqual(z, 0.05, accuracy: 0.01, "\(backend)")
            XCTAssertLessThan(out.peakSpeed, 0.05, "\(backend) at rest")
        }
    }

    func testCylinderCollidesAsAPrism() throws {
        let d = droppedBox([.init(body: 0, geometry: .cylinder(radius: 0.1, halfLength: 0.1))], height: 0.3)
        let c = try SceneCompiler.compile(d)
        let hull = try XCTUnwrap(c.contacts?.scene.colliders.last?.convexHullVertices)
        XCTAssertEqual(hull.count, 2 * SceneCompiler.cylinderSides)
        let out = try CompiledSceneRunner(compiled: c, backend: .cpu).run(frames: 90)
        XCTAssertEqual(out.state.q[2], 0.1, accuracy: 0.01)
    }

    func testGroupsAndExclusionsReachTheProducer() throws {
        var s = SceneDescription.Shape(body: 0, geometry: .sphere(radius: 0.1))
        s.collisionGroup = 3
        var d = droppedBox([s, .init(body: 0, pose: .translation(0.3, 0, 0), geometry: .sphere(radius: 0.05))])
        d.excludedShapePairs = [.init(0, 2)]
        let c = try SceneCompiler.compile(d, options: SceneCompileOptions(contacts: .producer))
        let filter = try XCTUnwrap(c.contacts?.filter)
        XCTAssertEqual(filter.groupRule, .newton(groups: [1, 3, 1]))
        XCTAssertEqual(filter.excludedShapePairs, [SIMD2(0, 2)])
    }

    func testNamesResolveToDofsAndBodies() throws {
        var d = SceneDescription(name: "arm")
        d.bodies = [
            .box(name: "upper", mass: 1, halfExtents: SIMD3(0.05, 0.05, 0.2)),
            .box(name: "lower", mass: 1, halfExtents: SIMD3(0.05, 0.05, 0.2)),
        ]
        // Listed child first: the compiler orders trees itself.
        d.joints = [
            .revolute("elbow", parent: 0, child: 1, parentFrame: .translation(0, 0, 0.4), axis: SIMD3(0, 1, 0)),
            .revolute("shoulder", parent: nil, child: 0, parentFrame: .translation(0, 0, 1), axis: SIMD3(0, 1, 0)),
        ]
        let c = try SceneCompiler.compile(d)
        XCTAssertEqual(c.dof(ofJoint: "shoulder"), 0)
        XCTAssertEqual(c.dof(ofJoint: "elbow"), 1)
        XCTAssertNil(c.dof(ofJoint: "wrist"))
        XCTAssertEqual(c.body(named: "upper"), 0)
        XCTAssertEqual(c.body(named: "lower"), 1)
    }

    func testReplicationMakesIndependentWorlds() throws {
        let d = droppedBox([.init(body: 0, pose: .translation(0.1, 0, 0), geometry: .sphere(radius: 0.1))])
        let r = try d.replicated(worlds: 3)
        XCTAssertEqual(r.bodies.count, 3)
        XCTAssertEqual(r.shapes.count, 4)  // one shared ground, three spheres
        XCTAssertEqual(r.bodies.map(\.world), [0, 1, 2])
        let c = try SceneCompiler.compile(r)
        XCTAssertEqual(c.worldCount, 3)
        XCTAssertEqual(c.contacts?.worldCount, 3)
        let out = try CompiledSceneRunner(compiled: c, backend: .metal).run(frames: 60)
        let dofs = c.model.dofCount / 3
        // Identical worlds stay identical.
        for w in 1..<3 { XCTAssertEqual(Array(out.state.qd[w * dofs..<(w + 1) * dofs]), Array(out.state.qd[0..<dofs])) }
        XCTAssertThrowsError(try r.replicated(worlds: 2))
    }

    func testValidationNamesTheElement() {
        var d = droppedBox([])
        d.joints[0].dofs.removeLast()
        XCTAssertThrowsError(try SceneCompiler.compile(d)) { error in
            guard case .unsupported(let issue) = error as? SceneCompileError else { return XCTFail("\(error)") }
            XCTAssertEqual(issue.feature, .malformed)
            XCTAssertEqual(issue.location, "joints[0] (root).dofs")
        }
    }

    func testPrescribedLoopParentKeepsItsOwnArticulation() throws {
        var d = SceneDescription(name: "prescribed loop parent")
        d.solver.options = .newtonSteel
        d.solver.options.enableBilateralPreelimination = true
        d.bodies = ["driver", "slider"].map { .box(name: $0, mass: 1, halfExtents: SIMD3(repeating: 0.1)) }
        d.bodies[0].kinematic = true
        d.joints = [
            .free("driver", child: 0, pose: .identity),
            .init(name: "slide", kind: .prismatic, parent: nil, child: 1),
            .init(name: "closure", kind: .ball, parent: 0, child: 1),
        ]
        d.joints[0].sourceArticulation = 0
        d.joints[1].sourceArticulation = 0
        d.joints[2].isLoopClosure = true
        let compiled = try SceneCompiler.compile(d)
        XCTAssertEqual(compiled.model.articulationCount, 2)
        XCTAssertEqual(compiled.model.closureBodyA, [0])
        XCTAssertEqual(compiled.model.closureBodyB, [1])
        XCTAssertFalse(compiled.options.enableBilateralPreelimination)
        XCTAssertEqual(compiled.issues.map(\.location), ["solver.enable_bilateral_preelimination"])
    }

    func testUnsupportedFeaturesAreNamed() throws {
        var d = droppedBox([])
        d.bodies[0].kinematic = true
        XCTAssertTrue(try SceneCompiler.compile(d).issues.isEmpty)
        d.joints = [.init(name: "hinge", kind: .revolute, parent: nil, child: 0)]
        XCTAssertThrowsError(try SceneCompiler.compile(d)) {
            XCTAssertEqual(($0 as? SceneCompileError)?.feature, .kinematicBody)
        }
        let lenient = try SceneCompiler.compile(d, options: SceneCompileOptions(lenient: true))
        XCTAssertEqual(lenient.issues.map(\.feature), [.kinematicBody])
    }
}
