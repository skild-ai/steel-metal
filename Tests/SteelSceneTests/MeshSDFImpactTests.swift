import Metal
import simd
import SteelCore
import SteelScene
@testable import SteelMetal
import XCTest

final class MeshSDFImpactTests: XCTestCase {
    private func surface(_ rings: [(Float, Float)], resolution: Int = 160, padding: Float = 0.006) throws -> MeshSDF {
        let vertices = rings.flatMap { r, z in
            [F3(-r, -r, z), F3(r, -r, z), F3(r, r, z), F3(-r, r, z)]
        }
        let cap = 4 * (rings.count - 1)
        var faces = [(0, 2, 1), (0, 3, 2), (cap, cap + 1, cap + 2), (cap, cap + 2, cap + 3)]
        for ring in 0..<(rings.count - 1) {
            for i in 0..<4 {
                let a = 4 * ring + i, b = 4 * ring + (i + 1) % 4
                faces += [(a, b, b + 4), (a, b + 4, a + 4)]
            }
        }
        return try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: faces),
                           resolution: resolution, padding: padding)
    }

    private func steppedPads(moving: Bool, rightClearance: Float = 0) throws -> MeshSDF {
        let faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                     (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
        var vertices: [F3] = [], triangles: [(Int, Int, Int)] = []
        for sign: Float in [-1, 1] {
            let x = sign * 0.0035, y = sign * 0.0003
            let base: Float = sign > 0 ? 0.001 + (moving ? rightClearance : 0) : 0
            let heights = moving ? [base, base + 0.002] : [base - 0.002, base]
            let width: Float = moving ? 0.0012 : 0.0018
            let depth: Float = moving ? 0.0025 : 0.0035
            let first = vertices.count
            for z in heights {
                vertices += [F3(x - width, y - depth, z), F3(x + width, y - depth, z),
                             F3(x + width, y + depth, z), F3(x - width, y + depth, z)]
            }
            triangles += faces.map { ($0.0 + first, $0.1 + first, $0.2 + first) }
        }
        return try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: triangles),
                           resolution: 80, padding: 0.002)
    }

    private func checkDirectMeshQuery(_ packed: ColoredPackedScene, against cached: ColoredSolver,
                                      device: MTLDevice, dt: Float, axialLoad: Float = 0) throws {
        XCTAssertEqual(packed.constants["HAS_MESH_PAIR"], 1)
        var direct = packed
        direct.constants["HAS_MESH_PAIR"] = 0
        let reference = try ColoredSolver(scene: direct, device: device, keepsGPUWarm: false)
        if axialLoad != 0 {
            reference.setJointForces(ArraySlice(repeating: 0, count: 6),
                                     bodyWrenches: [0, 0, axialLoad, 0, 0, 0], world: 0)
        }
        try reference.advance(frames: 1, substeps: 1, dt: dt)
        let actual = cached.bodyFrame(0), expected = reference.bodyFrame(0)
        XCTAssertLessThan(simd_distance(actual.position, expected.position), 1e-6)
        XCTAssertLessThan(simd_distance(actual.orientation, expected.orientation), 1e-5)
        let cachedRows = cached.contactForces().sorted { $0.feature < $1.feature }
        let directRows = reference.contactForces().sorted { $0.feature < $1.feature }
        XCTAssertFalse(cachedRows.isEmpty)
        XCTAssertEqual(cachedRows.map(\.feature), directRows.map(\.feature))
        for (a, b) in zip(cachedRows, directRows) {
            XCTAssertLessThan(simd_distance(a.point, b.point), 1e-6)
            XCTAssertGreaterThan(simd_dot(a.normal, b.normal), 0.99999)
        }
        func reaction(_ rows: [SteelContactForce]) -> (force: F3, torque: F3) {
            rows.reduce(into: (.zero, .zero)) { sum, row in
                sum.0 += row.wrench.force
                sum.1 += simd_cross(row.point - expected.position, row.wrench.force)
            }
        }
        let a = reaction(cachedRows), b = reaction(directRows)
        XCTAssertLessThan(simd_distance(a.force, b.force), 0.005)
        XCTAssertLessThan(simd_distance(a.torque, b.torque), 0.0001)
    }

    private func steppedPadScene(top: MeshSDF, bottom: MeshSDF, iterations: Int, height: Double,
                                 nesterov: Bool = false) -> SceneDescription {
        let material = SceneDescription.Material(friction: 0.75)
        var scene = SceneDescription(name: "Stepped bearing surfaces")
        scene.gravity = .init(0, 0, -9.81)
        scene.bodies = [.init(name: "insert", mass: 0.04, principalInertia: .init(repeating: 0.000012),
                              centerOfMass: .init(0, 0, 0.024))]
        scene.joints = [.free("insert", child: 0, pose: .translation(0.00015, -0.00013, height))]
        if height > 0 { scene.joints[0].velocity = [0, 0, -0.4, 0, 0, 0] }
        scene.shapes = [.init(body: nil, geometry: .meshSDF(bottom), material: material),
                        .init(body: 0, geometry: .meshSDF(top), material: material)]
        for index in scene.shapes.indices { scene.shapes[index].gap = 0.002 }
        scene.solver.options = .newtonSteel
        scene.solver.options.iterations = iterations
        scene.solver.options.nesterovMomentum = nesterov
        scene.solver.options.observables = [.contactForce]
        return scene
    }

    func testMeshWorkCachePreservesRestingPadWrenches() throws {
        let scene = steppedPadScene(top: try steppedPads(moving: true), bottom: try steppedPads(moving: false),
                                    iterations: 8, height: 0)
        let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        solver.setJointForces(ArraySlice(repeating: 0, count: 6), bodyWrenches: [0, 0, -1, 0, 0, 0], world: 0)
        try solver.advance(frames: 1, substeps: 1, dt: 0.01)
        try checkDirectMeshQuery(packed, against: solver, device: device, dt: 0.01, axialLoad: -1)
    }

    /// The same stepped pads authored as analytic boxes, one box per pad.
    private func steppedBoxScene(iterations: Int, height: Double) throws -> SceneDescription {
        var scene = steppedPadScene(top: try steppedPads(moving: true), bottom: try steppedPads(moving: false),
                                    iterations: iterations, height: height, nesterov: true)
        let material = SceneDescription.Material(friction: 0.75)
        scene.shapes = []
        for sign in [-1.0, 1.0] {
            let x = sign * 0.0035, y = sign * 0.0003, base = sign > 0 ? 0.001 : 0
            scene.shapes.append(.init(body: nil, pose: .translation(x, y, base - 0.001),
                                      geometry: .box(halfExtents: .init(0.0018, 0.0035, 0.001)), material: material))
            scene.shapes.append(.init(body: 0, pose: .translation(x, y, base + 0.001),
                                      geometry: .box(halfExtents: .init(0.0012, 0.0025, 0.001)), material: material))
        }
        for index in scene.shapes.indices { scene.shapes[index].gap = 0.002 }
        return scene
    }

    private struct PadStep {
        var angle: Float, displacement: Float, reaction: Float
        var bearing: [SteelContactForce]
    }

    private func stepPads(_ scene: SceneDescription, dt: Float, device: MTLDevice) throws -> PadStep {
        let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        solver.setJointForces(ArraySlice(repeating: 0, count: 6), bodyWrenches: [0, 0, -1, 0, 0, 0], world: 0)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        let pose = solver.bodyFrame(0)
        let forces = solver.contactForces()
        return PadStep(
            angle: 2 * asin(min(1, simd_length(simd_quatf(vector: pose.orientation).imag))),
            displacement: simd_distance(pose.position, F3(0.00015, -0.00013, 0)),
            reaction: forces.reduce(Float.zero) { $0 + abs($1.wrench.force.z) },
            bearing: forces.filter { abs($0.wrench.force.z) > 0.01 })
    }

    /// The mass centre projects between two bearing pads at different heights.
    /// A purely axial load has a static equilibrium and a straight first impact.
    /// A converged solve holds it still. With eight iterations even analytic
    /// boxes rotate, so the mesh pair must match the same pads authored as boxes.
    func testSteppedPadsBalanceAnAxialLoadAtRestAndOnLanding() throws {
        let top = try steppedPads(moving: true), bottom = try steppedPads(moving: false)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let load: Float = 1 + 0.04 * 9.81
        for height in [0.0, 0.001] {
            let mesh = try stepPads(steppedPadScene(top: top, bottom: bottom, iterations: 32, height: height, nesterov: true),
                                    dt: 0.005, device: device)
            XCTAssertLessThan(mesh.angle, 0.0001)
            XCTAssertLessThan(mesh.displacement, 0.000005)
            XCTAssertTrue(mesh.bearing.contains { $0.point.x < 0 })
            XCTAssertTrue(mesh.bearing.contains { $0.point.x > 0 })
            if height == 0 { XCTAssertEqual(mesh.reaction, load, accuracy: 0.005) }

            let coarse = try stepPads(steppedPadScene(top: top, bottom: bottom, iterations: 8, height: height, nesterov: true),
                                      dt: 0.01, device: device)
            let boxes = try stepPads(steppedBoxScene(iterations: 8, height: height), dt: 0.01, device: device)
            XCTAssertTrue(coarse.bearing.contains { $0.point.x < 0 })
            XCTAssertTrue(coarse.bearing.contains { $0.point.x > 0 })
            XCTAssertLessThan(coarse.angle, 3 * boxes.angle + 0.0001)
            XCTAssertLessThan(coarse.displacement, 3 * boxes.displacement + 0.000005)
            if height == 0 { XCTAssertEqual(coarse.reaction, boxes.reaction, accuracy: 0.005) }
        }
    }

    /// The slider lands on one pad and rocks through a measured clearance onto
    /// the other within the same step. A converged solve closes both pads.
    /// With eight iterations the closure depends on the row order even for
    /// analytic boxes, so the mesh pads must close as well as those boxes do.
    func testOffCenterLandingLoadsASecondPadAtItsOwnHeight() throws {
        let clearance: Float = 0.000036
        let fixed = try steppedPads(moving: false), moving = try steppedPads(moving: true, rightClearance: clearance)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        func land(boxes: Bool, iterations: Int, nesterov: Bool) throws -> (closest: [Float], bearing: [SteelContactForce]) {
            var scene = SceneDescription(name: "Two bearing pads with unequal clearances")
            scene.gravity = .zero
            scene.bodies = [.init(name: "slider", mass: 0.04, principalInertia: .init(repeating: 0.000012),
                                  centerOfMass: .init(0, 0, 0.024))]
            scene.joints = [.free("slider", child: 0, pose: .translation(0, 0, 0.001))]
            scene.joints[0].velocity = [0, 0, -0.5, 0, 0, 0]
            let material = SceneDescription.Material(friction: 0)
            if boxes {
                for sign in [-1.0, 1.0] {
                    let x = sign * 0.0035, y = sign * 0.0003, base = sign > 0 ? 0.001 : 0
                    let lift = sign > 0 ? Double(clearance) : 0
                    scene.shapes.append(.init(body: nil, pose: .translation(x, y, base - 0.001),
                                              geometry: .box(halfExtents: .init(0.0018, 0.0035, 0.001)), material: material))
                    scene.shapes.append(.init(body: 0, pose: .translation(x, y, base + 0.001 + lift),
                                              geometry: .box(halfExtents: .init(0.0012, 0.0025, 0.001)), material: material))
                }
            } else {
                scene.shapes = [.init(body: nil, geometry: .meshSDF(fixed), material: material),
                                .init(body: 0, geometry: .meshSDF(moving), material: material)]
            }
            for i in scene.shapes.indices { scene.shapes[i].gap = 0.002 }
            scene.solver.options = .newtonSteel
            scene.solver.options.iterations = iterations
            scene.solver.options.nesterovMomentum = nesterov
            scene.solver.options.observables = [.contactForce]
            let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: 0.01)
            let frame = solver.bodyFrame(0), rotation = simd_quatf(vector: frame.orientation)
            var closest: [Float] = []
            for sign: Float in [-1, 1] {
                let top: Float = sign > 0 ? 0.001 : 0
                var lowest = Float.greatestFiniteMagnitude
                for dx: Float in [-0.0012, 0.0012] {
                    for dy: Float in [-0.0025, 0.0025] {
                        let p = F3(sign * 0.0035 + dx, sign * 0.0003 + dy, top + (sign > 0 ? clearance : 0))
                        lowest = min(lowest, (frame.position + rotation.act(p)).z - top)
                    }
                }
                closest.append(lowest)
            }
            return (closest, solver.contactForces().filter { abs($0.wrench.force.z) > 0.01 })
        }
        let mesh = try land(boxes: false, iterations: 8, nesterov: false)
        XCTAssertTrue(mesh.bearing.contains { $0.point.x < 0 })
        XCTAssertTrue(mesh.bearing.contains { $0.point.x > 0 })
        let boxes = try land(boxes: true, iterations: 8, nesterov: false)
        let worst = { (values: [Float]) in values.map(abs).max() ?? 0 }
        XCTAssertLessThan(worst(mesh.closest), 3 * worst(boxes.closest) + 0.000005)

        let converged = try land(boxes: false, iterations: 256, nesterov: true)
        for value in converged.closest { XCTAssertEqual(value, 0, accuracy: 0.000005) }
    }

    /// A square pin clears the lip and must hit the floor in the same substep.
    /// The lip, walls and floor share a collider and the pin has six free DOFs.
    func testPinCrossesLipAndStopsAtPocketFloor() throws {
        let rings: [(radius: Float, height: Float)] = [
            (0.04, -0.005), (0.04, 0.005), (0.015, 0.005), (0.015, 0.002),
        ]
        let pocket = try surface(rings)
        let half = SIMD3<Double>(0.0148, 0.0148, 0.015)
        let pin = try surface([(Float(half.x), -Float(half.z)), (Float(half.x), Float(half.z))])
        var scene = SceneDescription(name: "Clear entrance above end stop")
        scene.gravity = .zero
        scene.bodies = [.box(name: "pin", mass: 0.05, halfExtents: half)]
        scene.joints = [.free("pin", child: 0, pose: .translation(0, 0, half.z + 0.006))]
        scene.joints[0].velocity = [0, 0, -0.5, 0, 0, 0]
        let material = SceneDescription.Material(friction: 0)
        scene.shapes = [.init(body: nil, geometry: .meshSDF(pocket), material: material),
                        .init(body: 0, geometry: .meshSDF(pin), material: material)]
        for shape in scene.shapes.indices { scene.shapes[shape].gap = 0.005 }
        scene.solver.options = .newtonSteel
        scene.solver.options.iterations = 8
        scene.solver.options.observables = [.contactForce]
        let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        try solver.advance(frames: 1, substeps: 1, dt: 0.01)
        try checkDirectMeshQuery(packed, against: solver, device: device, dt: 0.01)
        let frame = solver.bodyFrame(0)
        XCTAssertEqual(frame.position.z, Float(half.z + 0.002), accuracy: 0.0001)
        XCTAssertLessThan(hypot(frame.position.x, frame.position.y), 0.00005)
        XCTAssertGreaterThan(solver.contactForces().map { abs($0.wrench.force.z) }.max() ?? 0, 0.01)
    }

    func testSlidingPinHitsAnEndStopBeyondTheCurrentWallContacts() throws {
        let socket = try surface([(0.025, -0.015), (0.025, 0.015), (0.015, 0.015), (0.015, -0.010)])
        let pin = try surface([(0.0149, -0.015), (0.0149, 0.015)])
        var scene = SceneDescription(name: "Slider inside blind bore")
        scene.gravity = .zero
        scene.bodies = [.box(name: "pin", mass: 0.05, halfExtents: .init(0.0149, 0.0149, 0.015))]
        // The walls have 0.1 mm clearance. The end stop is 6.3 mm ahead
        // and free flight would take the pin 3 mm through it.
        scene.joints = [.free("pin", child: 0, pose: .translation(0, 0, 0.0113))]
        scene.joints[0].velocity = [0, 0, -0.93, 0, 0, 0]
        let material = SceneDescription.Material(friction: 0)
        scene.shapes = [.init(body: nil, geometry: .meshSDF(socket), material: material),
                        .init(body: 0, geometry: .meshSDF(pin), material: material)]
        for i in scene.shapes.indices { scene.shapes[i].gap = 0.005 }
        scene.solver.options = .newtonSteel
        scene.solver.options.iterations = 8
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // Offset the final trial into the side wall before the axial impact.
        for (angle, wallOffset) in [(0.0, 0.0), (0.0035, 0.0), (0.0, 0.00024)] {
            let rotation = simd_quatd(angle: angle, axis: .init(1, 0, 0))
            scene.joints[0].position = [wallOffset, 0, 0.0113, rotation.imag.x, rotation.imag.y, rotation.imag.z, rotation.real]
            let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: 0.01)
            let frame = solver.bodyFrame(0)
            let orientation = simd_quatf(vector: frame.orientation)
            let lowest = try XCTUnwrap(pin.vertices.map { (frame.position + orientation.act($0)).z }.min())
            XCTAssertEqual(lowest, -0.010, accuracy: 0.0002, "Angle \(angle), wall offset \(wallOffset)")
            XCTAssertLessThan(hypot(frame.position.x, frame.position.y), Float(wallOffset) + 0.0001)
        }
    }

    func testPinSlidingAgainstAWallCannotCrossAThinInternalLedge() throws {
        let guide = try surface([(0.025, -0.028), (0.025, 0.025), (0.015, 0.025),
                                 (0.015, 0), (0.004, 0), (0.004, -0.001), (0.015, -0.001), (0.015, -0.026)])
        let pin = try surface([(0.0149, -0.0015), (0.0149, 0.0015)])
        var scene = SceneDescription(name: "Thin shoulder inside a guide")
        scene.gravity = .zero
        scene.bodies = [.box(name: "pin", mass: 0.05, halfExtents: .init(0.0149, 0.0149, 0.0015))]
        scene.joints = [.free("pin", child: 0, pose: .translation(0.00024, 0, 0.0045))]
        scene.joints[0].velocity = [0, 0, -1.35, 0, 0, 0]
        let material = SceneDescription.Material(friction: 0)
        scene.shapes = [.init(body: nil, geometry: .meshSDF(guide), material: material),
                        .init(body: 0, geometry: .meshSDF(pin), material: material)]
        for i in scene.shapes.indices { scene.shapes[i].gap = 0.005 }
        scene.solver.options = .newtonSteel
        scene.solver.options.iterations = 8
        let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
        let solver = try ColoredSolver(scene: packed, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try solver.advance(frames: 1, substeps: 1, dt: 0.01)
        let frame = solver.bodyFrame(0)
        let orientation = simd_quatf(vector: frame.orientation)
        let lowest = try XCTUnwrap(pin.vertices.map { (frame.position + orientation.act($0)).z }.min())
        XCTAssertGreaterThanOrEqual(lowest, -0.0003)
    }

    /// The leading corner can reach a side wall and tip the opposite edge into
    /// the floor within one step. Check the actual pin vertices after each step.
    /// Two converged half steps keep the pin within 0.25 mm. A single
    /// eight-iteration step resolves the wall to the pocket's voxel size.
    func testObliquePinStaysInsidePocketAtBothStepSizes() throws {
        let pocket = try surface([(0.025, -0.008), (0.025, 0.025), (0.016, 0.025), (0.016, 0)])
        let pin = try surface([(0.012, -0.003), (0.012, 0.003)])
        var scene = SceneDescription(name: "Oblique impact inside a blind pocket")
        scene.gravity = .zero
        scene.bodies = [.box(name: "pin", mass: 0.05, halfExtents: .init(0.012, 0.012, 0.003))]
        scene.joints = [.free("pin", child: 0, pose: .identity)]
        scene.joints[0].velocity = [0.75, 0.12, -0.64, 0, -3, 0]
        let material = SceneDescription.Material(friction: 0)
        scene.shapes = [.init(body: nil, geometry: .meshSDF(pocket), material: material),
                        .init(body: 0, geometry: .meshSDF(pin), material: material)]
        for i in scene.shapes.indices { scene.shapes[i].gap = 0.005 }
        scene.solver.options = .newtonSteel
        scene.solver.options.nesterovMomentum = true
        scene.solver.options.observables = [.contactForce]
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for (iterations, steps) in [(32, 2), (8, 1)] {
            scene.solver.options.iterations = iterations
            let tolerance = iterations == 8 ? pocket.voxelSize : 0.00025
            for offset in [0.001, 0.0025, 0.0034] {
                for angle in [0.0, 0.045, 0.09] {
                    let q = simd_quatd(angle: angle, axis: .init(0, 1, 0))
                    scene.joints[0].position = [offset, 0, 0.006, q.imag.x, q.imag.y, q.imag.z, q.real]
                    let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
                    let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
                    for step in 0..<steps {
                        try solver.advance(frames: 1, substeps: 1, dt: 0.01 / Float(steps))
                        let frame = solver.bodyFrame(0)
                        let rotation = simd_quatf(vector: frame.orientation)
                        let vertices = pin.vertices.map { frame.position + rotation.act($0) }
                        let floor = try XCTUnwrap(vertices.map(\.z).min())
                        let wall = try XCTUnwrap(vertices.map { max(abs($0.x), abs($0.y)) }.max())
                        let trial = "offset \(offset), angle \(angle), \(iterations) iterations, step \(step + 1)"
                        let features = solver.contactForces().map(\.feature)
                        XCTAssertEqual(Set(features).count, features.count, "Contact identity, \(trial)")
                        XCTAssertGreaterThanOrEqual(floor, -tolerance, "Floor, \(trial)")
                        XCTAssertLessThanOrEqual(wall, 0.016 + tolerance, "Wall, \(trial)")
                    }
                }
            }
        }
    }

    /// A pin can pass completely by the edge of a thin plate within one step.
    /// Neither endpoint tangent is a separating plane for the entire trajectory.
    func testPinClearsThinEdgeAndStopsWhenMovedIntoItsPath() throws {
        let plate = try surface([(0.010, -0.0006), (0.010, 0.0006)])
        let pin = try surface([(0.002, -0.0009), (0.002, 0.0009)], resolution: 64, padding: 0.002)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for clearance in [0.0002, -0.0002] {
            var scene = SceneDescription(name: "Passing a thin plate edge")
            scene.gravity = .zero
            scene.bodies = [.init(name: "pin", mass: 0.01, principalInertia: .init(repeating: 1e-7))]
            var joint = SceneDescription.Joint.free("pin", child: 0, pose: .translation(0.012 + clearance, 0, 0.003))
            joint.velocity = [0, 0, -0.6, 0, 0, 0]
            scene.joints = [joint]
            scene.shapes = [.init(body: nil, geometry: .meshSDF(plate)), .init(body: 0, geometry: .meshSDF(pin))]
            for i in scene.shapes.indices { scene.shapes[i].gap = 0.005 }
            scene.solver.options = .newtonSteel
            scene.solver.options.iterations = 8
            scene.solver.options.frictionAnchorBeta = 0
            scene.solver.options.observables = [.contactForce]
            let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: 0.01)
            let force = solver.contactForces().map { simd_length($0.wrench.force) }.max() ?? 0
            if clearance > 0 {
                XCTAssertEqual(solver.bodyFrame(0).position.z, -0.003, accuracy: 0.000005)
                XCTAssertLessThan(force, 0.001)
            } else {
                XCTAssertGreaterThan(force, 0.01)
            }
        }
    }

    /// Opposed jaws hold the same rectangular block against a transverse load.
    /// Measure material corners so rotation and translation both count as slip.
    func testOpposedJawsHoldAFlatMeshUnderTransverseLoad() throws {
        let half = SIMD3<Double>(0.015, 0.011, 0.018)
        let corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)].map { F3(Float($0.0) * Float(half.x), Float($0.1) * Float(half.y), 0) }
        let vertices = [-Float(half.z), Float(half.z)].flatMap { z in corners.map { F3($0.x, $0.y, z) } }
        var faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        for i in 0..<4 {
            let next = (i + 1) % 4
            faces += [(i, next, next + 4), (i, next + 4, i + 4)]
        }
        let field = try MeshSDF(mesh: .init(vertices: vertices, normals: [], triangles: faces), resolution: 96)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for part in [SceneDescription.Geometry.box(halfExtents: half), .meshSDF(field)] {
            var scene = SceneDescription(name: "Opposed sliding jaws")
            scene.bodies = [.init(name: "base", mass: 2, principalInertia: .init(repeating: 0.1))]
            scene.joints = [.init(name: "base", kind: .fixed, parent: nil, child: 0, parentFrame: .translation(0, 0, 0.2))]
            for sign in [-1.0, 1.0] {
                let i = scene.bodies.count
                scene.bodies.append(.init(name: "jaw\(i)", mass: 0.1, principalInertia: .init(repeating: 0.0001)))
                var dof = SceneDescription.Dof(axis: .init(1, 0, 0))
                dof.lower = -0.01
                dof.upper = 0.01
                dof.armature = 0.1
                dof.drive = .init(stiffness: 1000, damping: 10, targetPosition: -sign * 0.006, maxForce: 10)
                scene.joints.append(.init(name: "slide\(i)", kind: .prismatic, parent: 0, child: i,
                                          parentFrame: .translation(sign * 0.02, 0, 0), dofs: [dof]))
                scene.shapes.append(.init(body: i, geometry: .box(halfExtents: .init(0.004, 0.012, 0.010))))
            }
            scene.bodies.append(.init(name: "block", mass: 0.03, principalInertia: .init(4.1e-6, 4.1e-6, 3.4e-6)))
            scene.joints.append(.free("block", child: 3, pose: .translation(0, 0, 0.2)))
            scene.shapes.append(.init(body: 3, geometry: part))
            for i in scene.shapes.indices { scene.shapes[i].gap = 0.005 }
            scene.solver.options = .newtonSteel
            scene.solver.options.iterations = 8
            scene.solver.options.frictionAnchorBeta = 0
            scene.solver.options.contactWarmStart = true
            let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            var baseline: [F3] = [], maxSlip: Float = 0
            for frame in 0..<120 {
                if frame == 40 {
                    var force = [Float](repeating: 0, count: 24)
                    force[20] = -0.03 * 9.81
                    solver.setJointForces(ArraySlice(repeating: 0, count: 8), bodyWrenches: force, world: 0)
                }
                try solver.advance(frames: 1, substeps: 1, dt: 0.01)
                if frame >= 80 {
                    let pose = solver.bodyFrame(3)
                    let rot = simd_quatf(vector: pose.orientation)
                    let points = vertices.map { pose.position + rot.act($0) }
                    if baseline.isEmpty { baseline = points }
                    for (a, b) in zip(points, baseline) { maxSlip = max(maxSlip, simd_distance(a, b)) }
                }
            }
            XCTAssertLessThan(maxSlip, 0.0001, "\(part.name) corner excursion under a constant load")
        }
    }

    /// A centered frictionless impact has zero torque at every tangential speed.
    /// The velocity averaged over a step that includes free flight still carries
    /// the tip to the plane. A converged solve lands it flat. Eight sequential
    /// iterations do not share the speculative impulse evenly between the tip
    /// corners, so a box with the same corners rotates too; there the mesh tip
    /// must land as that box does.
    func testFrictionlessMeshLandingBalancesAngularImpulse() throws {
        let tip = try surface([(0.00025, -0.006), (0.003, 0.006)], resolution: 96)
        let material = SceneDescription.Material(friction: 0)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for speed in [0.0, 0.8] {
            func land(_ geometry: SceneDescription.Geometry, iterations: Int = 8,
                      nesterov: Bool = false) throws -> (position: F3, tilt: Float) {
                var scene = SceneDescription(name: "Centered impact on a frictionless plane")
                scene.gravity = .zero
                scene.bodies = [.init(name: "tip", mass: 0.02, principalInertia: .init(repeating: 3e-7))]
                scene.joints = [.free("tip", child: 0, pose: .translation(0, 0, 0.009))]
                scene.joints[0].velocity = [speed, 0, -0.5, 0, 0, 0]
                scene.shapes = [.init(body: nil, geometry: .plane, material: material),
                                .init(body: 0, geometry: geometry, material: material)]
                for index in scene.shapes.indices { scene.shapes[index].gap = 0.005 }
                scene.solver.options = .newtonSteel
                scene.solver.options.iterations = iterations
                scene.solver.options.nesterovMomentum = nesterov
                let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
                let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
                try solver.advance(frames: 1, substeps: 1, dt: 0.01)
                let frame = solver.bodyFrame(0)
                return (frame.position, simd_length(simd_quatf(vector: frame.orientation).imag))
            }
            // A converged solve shares the impulse evenly and lands the tip flat.
            let converged = try land(.meshSDF(tip), iterations: 256, nesterov: true)
            XCTAssertEqual(converged.position.z, 0.006, accuracy: 0.00001)
            XCTAssertEqual(converged.position.x, Float(0.01 * speed), accuracy: 0.000005)
            XCTAssertLessThan(converged.tilt, 0.0001)
            let mesh = try land(.meshSDF(tip))
            let box = try land(.box(halfExtents: .init(0.00025, 0.00025, 0.006)))
            XCTAssertEqual(mesh.position.z, 0.006, accuracy: 0.00002)
            XCTAssertEqual(mesh.position.z, box.position.z, accuracy: 0.000002)
            XCTAssertEqual(mesh.position.x, Float(0.01 * speed), accuracy: 0.000005)
            XCTAssertLessThan(mesh.tilt, 1.1 * box.tilt + 0.0001)
        }
    }

    func testFiniteMeshFacePreservesTangentialTravelAndOpenings() throws {
        let tip = try surface([(0.00025, -0.006), (0.003, 0.006)], resolution: 96)
        let slab = try surface([(0.04, -0.005), (0.04, 0)], resolution: 96)
        let recess = try surface([(0.04, -0.005), (0.04, 0), (0.02, 0), (0.02, -0.004)], resolution: 96)
        let material = SceneDescription.Material(friction: 0)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for (support, height) in [(slab, Float(0.006)), (recess, Float(0.004))] {
            for reverse in [false, true] {
                var scene = SceneDescription(name: "Tapered tip crossing a finite face")
                scene.gravity = .zero
                scene.bodies = [.init(name: "tip", mass: 0.02, principalInertia: .init(repeating: 3e-7))]
                scene.joints = [.free("tip", child: 0, pose: .translation(0, 0, 0.009))]
                scene.joints[0].velocity = [0.8, 0, -0.5, 0, 0, 0]
                scene.shapes = [.init(body: nil, geometry: .meshSDF(support), material: material),
                                .init(body: 0, geometry: .meshSDF(tip), material: material)]
                for index in scene.shapes.indices { scene.shapes[index].gap = 0.005 }
                if reverse { scene.shapes.reverse() }
                scene.solver.options = .newtonSteel
                scene.solver.options.iterations = 8
                let packed = try ColoredScenePacker.pack(SceneCompiler.coloredInput(scene))
                let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
                try solver.advance(frames: 1, substeps: 1, dt: 0.01)
                let frame = solver.bodyFrame(0)
                XCTAssertEqual(frame.position.x, 0.008, accuracy: 0.000005)
                XCTAssertEqual(frame.position.z, height, accuracy: 0.00001)
                XCTAssertLessThan(simd_length(simd_quatf(vector: frame.orientation).imag), 0.001)
            }
        }
    }
}
