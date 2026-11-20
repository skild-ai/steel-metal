import simd
import Metal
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

    func testIndependentHeterogeneousWorldsAndSharedMovingSupport() throws {
        var d = SceneDescription(name: "two different local models")
        d.worldCount = 2
        d.gravity = .zero
        d.solver.options = .newtonSteel
        d.solver.options.observables = [.contactForce]
        func body(_ name: String, world: Int) -> SceneDescription.Body {
            var body = SceneDescription.Body.box(name: name, mass: 1, halfExtents: SIMD3(repeating: 0.05))
            body.world = world
            return body
        }
        d.bodies = [body("free", world: 0), body("slider", world: 1), body("tip", world: 1), body("platform", world: -1)]
        d.bodies[3].kinematic = true
        d.joints = [
            .free("floating", child: 0, pose: .translation(0, 0, 0.1)),
            .init(name: "slide", kind: .prismatic, parent: nil, child: 1, parentFrame: .translation(0, 0, 0.1)),
            .init(name: "weld", kind: .fixed, parent: 1, child: 2),
            .free("platform", child: 3, pose: .identity),
        ]
        d.joints[3].velocity = [0, 0, 1, 0, 0, 0]
        d.shapes = [.init(body: 0, geometry: .sphere(radius: 0.06)), .init(body: 2, geometry: .sphere(radius: 0.06)),
                    .init(body: 3, geometry: .box(halfExtents: .init(0.3, 0.3, 0.05))), .ground()]
        let locals = try SceneCompiler.compileIndependentWorlds(d)
        XCTAssertEqual(locals.map { $0.model.bodyCount }, [2, 3])
        XCTAssertEqual(locals.map { $0.model.dofCount }, [12, 7])
        let dt: Float = 0.005
        for local in locals {
            var state = local.initialState
            let solver = SteelCPUSolver(model: local.model, options: local.options)
            try solver.stepChecked(&state, dt: dt)
            XCTAssertGreaterThan(state.qd[local.model.dofCount == 12 ? 2 : 0], 0.1)
        }
        let input = try SceneCompiler.coloredInput(d)
        XCTAssertEqual(input.shapes.map(\.world), [0, 1, -1, -1])
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        let pairs = Set(solver.contactForces().map { [min($0.bodyA, $0.bodyB), max($0.bodyA, $0.bodyB)] })
        XCTAssertTrue(pairs.contains([0, 3]))
        XCTAssertTrue(pairs.contains([2, 3]))
        XCTAssertFalse(pairs.contains([0, 2]))
        // Newton publishes the prescribed pose while its velocity drives both contacts.
        XCTAssertEqual(solver.bodyFrame(3).position.z, 0, accuracy: 1e-6)
        var moving = input.initialState
        solver.download(into: &moving)
        var still = input
        still.bodies[3].twist = nil
        let stationary = try ColoredSolver(scene: ColoredScenePacker.pack(still), device: device, keepsGPUWarm: false)
        try stationary.advance(frames: 1, substeps: 1, dt: dt)
        var rest = still.initialState
        stationary.download(into: &rest)
        var dof = 0
        for joint in input.joints {
            if joint.child == 0 { XCTAssertGreaterThan(moving.qd[dof + 2] - rest.qd[dof + 2], 0.5) }
            if joint.child == 1 { XCTAssertGreaterThan(moving.qd[dof] - rest.qd[dof], 0.5) }
            dof += joint.dofs.count
        }
        d.bodies[3].kinematic = false
        XCTAssertEqual(try d.localWorld(0).bodies.count, 2)
        XCTAssertThrowsError(try d.localWorld(1))
        func checkDropped(_ description: SceneDescription) throws {
            var input = try SceneCompiler.coloredInput(description)
            input.framesPerSecond = 1 / Double(dt)
            input.substeps = 1
            let packed = try ColoredScenePacker.pack(input)
            XCTAssertFalse(packed.unsolvableGlobalArticulations.isEmpty)
            var isolated = input
            isolated.usesNativeCollisionGroups = false
            for i in isolated.shapes.indices { isolated.shapes[i].group = -1 }
            XCTAssertTrue(try ColoredScenePacker.pack(isolated).unsolvableGlobalArticulations.isEmpty)
            let combined = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            try combined.step().waitUntilCompleted()
            let contacts = combined.contactForces()
            XCTAssertTrue(contacts.contains { Set([$0.bodyA, $0.bodyB]) == [0, 3] },
                          "global prescribed: \(description.bodies[3].kinematic), reported: \(contacts.map { [$0.bodyA, $0.bodyB] })")
            XCTAssertFalse(contacts.contains { Set([$0.bodyA, $0.bodyB]) == [2, 3] })
            XCTAssertEqual(combined.crossWorldContactOverflow(), [false, true, true])
            XCTAssertThrowsError(try combined.checkCapacity())
            combined.reset()
            XCTAssertEqual(combined.crossWorldContactOverflow(), [false, false, false])
        }
        try checkDropped(d)
        // A jointed global articulation retains response DOFs even on its prescribed body.
        d.bodies[3].kinematic = true
        d.bodies.append(body("jointed global child", world: -1))
        d.joints.append(.init(name: "hinge", kind: .revolute, parent: 3, child: 4))
        try checkDropped(d)
    }

    func testAuthoredGravityInCombinedAndSelectedWorlds() throws {
        var d = SceneDescription(name: "opposing gravity")
        d.bodies = [.box(name: "body", mass: 1, halfExtents: SIMD3(repeating: 0.1))]
        d.joints = [.free("root", child: 0, pose: .identity)]
        d = try d.replicated(worlds: 2)
        d.timing.frameDuration = 1 / 128
        d.timing.substeps = 1
        d.worldGravities = [SIMD3(2, 0, 0), SIMD3(0, -3, 0)]
        d.solver.options = .newtonSteel
        let compiled = try SceneCompiler.compile(d)
        let cpu = SteelCPUSolver(model: compiled.model, options: compiled.options, capacity: compiled.capacity)
        var state = compiled.initialState
        try cpu.stepChecked(&state, dt: Float(d.timing.frameDuration))
        XCTAssertEqual(state.qd[0], 2 / 128, accuracy: 1e-6)
        XCTAssertEqual(state.qd[7], -3 / 128, accuracy: 1e-6)
        XCTAssertEqual(try d.localWorld(1).gravity, d.worldGravities[1])
        let gpu = try ColoredSolver(scene: ColoredScenePacker.pack(SceneCompiler.coloredInput(d)),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try gpu.step().waitUntilCompleted()
        let twists = try gpu.bodyTwists(world: 0)
        XCTAssertLessThan(simd_length(twists[0].linear - F3(2 / 128, 0, 0)), 1e-6)
        XCTAssertLessThan(simd_length(twists[1].linear - F3(0, -3 / 128, 0)), 1e-6)
        // A global responsive tree belongs to world zero for contacts, but uses the global field.
        var shared = d.bodies[0]
        shared.name = "global"
        shared.world = -1
        d.bodies.append(shared)
        d.joints.append(.free("global root", child: 2, pose: .identity))
        d.gravity = SIMD3(0, 0, 4)
        let selected = try SceneCompiler.compile(d.localWorld(0))
        let localCPU = SteelCPUSolver(model: selected.model, options: selected.options, capacity: selected.capacity)
        var local = selected.initialState
        try localCPU.stepChecked(&local, dt: Float(d.timing.frameDuration))
        XCTAssertEqual(local.qd[0], 2 / 128, accuracy: 1e-6)
        XCTAssertEqual(local.qd[8], 4 / 128, accuracy: 1e-6)
        let combined = try ColoredSolver(scene: ColoredScenePacker.pack(SceneCompiler.coloredInput(d)),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try combined.step().waitUntilCompleted()
        XCTAssertLessThan(simd_length(try combined.bodyTwists(world: 0)[2].linear - F3(0, 0, 4 / 128)), 1e-6)
        // Uniform runtime gravity replaces the authored field without changing either body's rates.
        try gpu.setWorldGravity([.zero])
        try gpu.step().waitUntilCompleted()
        for (before, after) in zip(twists, try gpu.bodyTwists(world: 0)) {
            XCTAssertLessThan(simd_length(before.linear - after.linear), 1e-6)
        }
    }

    func testUnarticulatedPlatformCopiesTwistWithoutDrivingContact() throws {
        var d = SceneDescription(name: "stationary collision with copied body state")
        d.timing.frameDuration = 1.0 / 240
        d.timing.substeps = 1
        d.solver.options = .newtonSteel
        d.solver.options.observables = [.contactForce]
        d.bodies = [.box(name: "sphere", mass: 1, halfExtents: SIMD3(repeating: 0.1)),
                    .box(name: "platform", mass: 5, halfExtents: SIMD3(1, 1, 0.1))]
        let twist = SteelBodyTwist(linear: F3(5, -2, 3), angular: F3(0, 4, 0))
        d.bodies[1].passthrough = (.translation(0, 0, 1), twist)
        d.joints = [.free("ball", child: 0, pose: .translation(0, 0, 1.199))]
        d.shapes = [.init(body: 0, geometry: .sphere(radius: 0.1)),
                    .init(body: 1, geometry: .box(halfExtents: SIMD3(1, 1, 0.1)))]
        let c = try SceneCompiler.compile(d)
        let cpu = SteelCPUSolver(model: c.model, options: c.options, capacity: c.capacity)
        var state = c.initialState
        for _ in 0..<12 { try cpu.stepChecked(&state, dt: Float(c.dt)) }
        XCTAssertEqual(state.qd.count, 6)
        let states = c.bodyStates(cpu.worldBodyStates(state))
        XCTAssertEqual(states[1].position, F3(0, 0, 1))
        XCTAssertEqual(states[1].linearVelocity, twist.linear)
        XCTAssertEqual(states[1].angularVelocity, twist.angular)
        XCTAssertLessThan(abs(states[0].linearVelocity.x), 0.001)
        XCTAssertEqual(states[0].position.z, 1.2, accuracy: 0.003)

        let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(d))
        let solver = try ColoredSolver(scene: packed, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        for _ in 0..<12 { try solver.step().waitUntilCompleted() }
        XCTAssertEqual(try solver.bodyTwists(world: 0)[1], twist)
        XCTAssertLessThan(abs(try solver.bodyTwists(world: 0)[0].linear.x), 0.001)
        XCTAssertEqual(solver.bodyPoses(world: 0)[2], 1.2, accuracy: 0.003)
    }

    func testHeightfieldPreservesTheGridAndFiltersEveryLeaf() throws {
        XCTAssertThrowsError(try SceneHeightfield(rows: 3, columns: 2, halfExtents: SIMD2(1, 1), heights: [0, 1]))
        let grid = try SceneHeightfield(rows: 2, columns: 3, halfExtents: SIMD2(2, 1), heights: [0, 1, 0, -1, 0, 1])
        XCTAssertEqual(grid.surface.triangles, [SIMD3(0, 1, 4), SIMD3(0, 4, 3), SIMD3(1, 2, 5), SIMD3(1, 5, 4)])
        var d = droppedBox([.init(body: 0, geometry: .sphere(radius: 0.1))])
        d.shapes[0] = .init(body: nil, pose: .translation(4, -2, 1), geometry: .heightfield(grid))
        d.excludedShapePairs = [.init(0, 1)]
        let compiled = try SceneCompiler.compile(d)
        XCTAssertEqual(compiled.contactSource, .producer)
        XCTAssertEqual(compiled.model.contactBodyOfShape, [-1, 0, -1, -1, -1])
        XCTAssertEqual(compiled.model.contactShapeSources, [0, 1, 0, 0, 0])
        XCTAssertEqual(compiled.model.contactPatchLeaves.count, 5)
        let input = try SceneCompiler.coloredInput(d)
        XCTAssertEqual(input.hulls.count, 5)
        XCTAssertEqual(input.excludedShapePairs.count, 4)
        XCTAssertTrue(input.excludedShapePairs.allSatisfy { $0.0 == 1 || $0.1 == 1 })
        for (i, shape) in input.shapes.enumerated() where i != 1 {
            let hull = input.hulls[try XCTUnwrap(shape.hull)]
            XCTAssertEqual(hull.vertexCount, 6)
        }
    }

    func testRunnerHonorsAuthoredContactResponseAndReportsInvalidOptions() throws {
        var scene = droppedBox([.init(body: 0, geometry: .box(halfExtents: SIMD3(repeating: 0.1)))])
        scene.solver.articulatedContactResponse = .propagation
        scene.solver.options.propagationSameArticulationRows = true
        var compiled = try SceneCompiler.compile(scene)
        XCTAssertTrue(try CompiledSceneRunner(compiled: compiled, backend: .cpu).run(frames: 1).finite)

        compiled.options.nesterovMomentum = true
        XCTAssertThrowsError(try CompiledSceneRunner(compiled: compiled, backend: .cpu).run(frames: 1)) { error in
            XCTAssertTrue(error is SteelConfigurationError, String(describing: error))
        }
    }

    func testCentredBoxUsesTheBuiltInNarrowPhase() throws {
        let d = droppedBox([.init(body: 0, geometry: .box(halfExtents: SIMD3(repeating: 0.1)))])
        let c = try SceneCompiler.compile(d)
        XCTAssertEqual(c.contactSource, .builtIn)
        XCTAssertTrue(c.model.groundEnabled)
        XCTAssertEqual(c.model.bodyShape[0], .box(F3(repeating: 0.1)))
    }

    /// The raw support map retains the poles and both wide faces of this 278-vertex prism.
    /// The floor contact exercises the scene-specific Metal clipping workspace.
    func testLargeRawHullSupportsTheSameLoadOnCPUAndMetal() throws {
        let sides = 139
        let rim = (0..<sides).map { i -> SIMD3<Float> in
            let a = Float(i) * 2 * .pi / Float(sides)
            return SIMD3<Float>(0.15 * cos(a), 0.15 * sin(a), 0)
        }
        let vertices = [-0.05, 0.05].flatMap { z in rim.map { $0 + SIMD3(0, 0, Float(z)) } }
        let hull = try ConvexHull(points: vertices)
        var source = droppedBox([.init(body: 0, geometry: .convexHull(hull))], height: 0.10)
        source.shapes[0] = .init(body: nil, pose: .translation(0, 0, -0.05),
            geometry: .box(halfExtents: SIMD3(0.4, 0.4, 0.05)))
        let exact = try SceneCompiler.compile(source)
        let collider = try XCTUnwrap(exact.contacts?.scene.colliders.last)
        XCTAssertEqual(collider.convexHullVertices.count, 2 * sides)
        XCTAssertEqual(hull.faceStart.indices.dropLast().map { hull.face($0).count }.max(), sides)
        for backend in [DemoBackend.cpu, .metal] {
            let result = try CompiledSceneRunner(compiled: exact, backend: backend).run(frames: 36)
            XCTAssertTrue(result.finite)
            XCTAssertEqual(result.state.q[2], 0.05, accuracy: 0.008, "\(backend)")
        }
        XCTAssertThrowsError(try SceneCompiler.compile(source, options: .init(maxHullVertices: 64))) {
            XCTAssertEqual(($0 as? SceneCompileError)?.feature, .hullSize)
        }
        let reduced = try SceneCompiler.compile(source, options: .init(lenient: true, maxHullVertices: 64))
        XCTAssertEqual(reduced.issues.map(\.feature), [.hullSize])
        XCTAssertLessThanOrEqual(try XCTUnwrap(reduced.contacts?.scene.colliders.last).convexHullVertices.count, 64)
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

    func testPatchLeafSupportUsesAuthoredShapesAfterFiltering() throws {
        var ignored = SceneDescription.Shape(body: 0, geometry: .sphere(radius: 4))
        ignored.collisionGroup = 0
        var capsule = SceneDescription.Shape(body: 0, pose: .translation(0.3, 0, 0), geometry: .capsule(radius: 0.1, halfLength: 0.2))
        capsule.material.friction = 0.27
        let c = try SceneCompiler.compile(droppedBox([ignored, capsule]), options: .init(contacts: .producer))
        XCTAssertEqual(c.model.contactShapeSources, [0, 2])
        let support = c.model.contactPatchLeaves
        XCTAssertEqual(support.count, 2)
        XCTAssertEqual(support[0].radius, 1e6)
        XCTAssertEqual(support[1].center, F3(0.3, 0, 0))
        XCTAssertEqual(support[1].radius, 0.3, accuracy: 1e-6)
        XCTAssertEqual(support[1].dynamicFriction, 0.27, accuracy: 1e-6)
    }

    func testCylinderUsesAnAnalyticCollider() throws {
        let d = droppedBox([.init(body: 0, geometry: .cylinder(radius: 0.1, halfLength: 0.1))], height: 0.3)
        let c = try SceneCompiler.compile(d)
        let collider = try XCTUnwrap(c.contacts?.scene.colliders.last)
        XCTAssertTrue(collider.convexHullVertices.isEmpty)
        XCTAssertEqual(collider.shape, .cylinder)
        XCTAssertEqual(collider.size, F3(0.1, 0.1, 0))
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

    func testPrescribedFreeAndRevoluteJointsCompile() throws {
        var d = droppedBox([])
        d.bodies[0].kinematic = true
        XCTAssertTrue(try SceneCompiler.compile(d).issues.isEmpty)
        d.joints = [.init(name: "hinge", kind: .revolute, parent: nil, child: 0)]
        let hinge = try SceneCompiler.compile(d)
        XCTAssertEqual(hinge.model.bodyMotionParameters[0].w, 1)
        XCTAssertTrue(hinge.issues.isEmpty)
    }
}
