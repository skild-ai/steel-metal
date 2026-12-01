// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import SteelAssets
import SteelCore
import SteelMetal
import SteelScene
import XCTest

final class MJCFImporterTests: XCTestCase {
    func testImportedEqualitiesKeepInactiveRowsFramesAndScaledMimic() throws {
        let xml = """
        <mujoco><worldbody><site name="mount" pos="2 3 4"/><body name="arm"><site name="onArm" pos=".1 .2 .3"/><joint name="hinge" type="hinge"/><geom type="sphere" size=".1"/>
        <body name="tip" pos="1 0 0"><joint name="slider" type="slide"/><geom type="sphere" size=".1"/></body>
        </body></worldbody><equality>
        <joint joint1="slider" joint2="hinge" polycoef=".1 -.5" active="false"/>
        <weld body1="arm" body2="tip" anchor=".1 .2 .3" relpose=".4 .5 .6 0 0 0 1" active="false"/>
        <weld name="mountJoint" site1="mount" site2="onArm" torquescale="0"/>
        </equality></mujoco>
        """
        let scene = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures).scene
        let row = try XCTUnwrap(scene.mimicConstraints.first)
        XCTAssertFalse(row.enabled)
        XCTAssertEqual(scene.joints[row.follower].name, "slider")
        XCTAssertEqual(scene.joints[row.relationship.leader].name, "hinge")
        let weld = try XCTUnwrap(scene.joints.first(where: \.isLoopClosure))
        XCTAssertFalse(weld.loopEnabled)
        XCTAssertEqual(weld.parentFrame.position.x, 0.3, accuracy: 1e-12)
        XCTAssertEqual(weld.parentFrame.position.y, 0.3, accuracy: 1e-12)
        XCTAssertEqual(weld.parentFrame.position.z, 0.9, accuracy: 1e-12)
        XCTAssertEqual(weld.parentFrame.rotation.vector, SIMD4(0, 0, 1, 0))
        XCTAssertEqual(weld.childFrame.position, SIMD3(0.1, 0.2, 0.3))
        let mount = try XCTUnwrap(scene.joints.first { $0.name == "mountJoint" })
        XCTAssertEqual(mount.kind, .ball)
        XCTAssertNil(mount.parent)
        XCTAssertEqual(mount.parentFrame.position, SIMD3(2, 3, 4))
        XCTAssertEqual(mount.childFrame.position, SIMD3(0.1, 0.2, 0.3))
        let scaled = scene.scaled(by: 2)
        XCTAssertEqual(scaled.mimicConstraints[0].relationship.offset, 0.2)
        XCTAssertEqual(scaled.mimicConstraints[0].relationship.scale, -1)
        let compiled = try SceneCompiler.compile(scene)
        XCTAssertFalse(try XCTUnwrap(compiled.model.mimicConstraints.first).enabled)
        XCTAssertFalse(try XCTUnwrap(compiled.model.closureEnabled.first))
    }

    func testUnconvertedActiveEqualityIsLeftDisabledLenientlyAndRejectedStrictly() throws {
        let xml = """
        <mujoco><worldbody><body name="arm"><joint name="hinge" type="hinge"/><geom type="sphere" size=".1"/>
        <body name="tip" pos="1 0 0"><joint name="slider" type="slide"/><geom type="sphere" size=".1"/></body>
        </body></worldbody><equality>
        <tendon tendon1="cable"/>
        <joint joint1="slider" joint2="hinge"/>
        </equality></mujoco>
        """
        let imported = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures)
        XCTAssertTrue(imported.report.ignored.contains { $0.element.contains("tendon") })
        let lenient = try SceneCompiler.compile(imported.scene, options: SceneCompileOptions(lenient: true))
        XCTAssertEqual(lenient.issues.map(\.location), ["equalities[0]"])
        XCTAssertTrue(try XCTUnwrap(lenient.model.mimicConstraints.first).enabled)
        XCTAssertThrowsError(try SceneCompiler.compile(imported.scene)) { error in
            guard case SceneCompileError.unsupported(let issue) = error else { return XCTFail("\(error)") }
            XCTAssertEqual(issue.location, "equalities[0]")
            XCTAssertEqual(issue.feature, .loopJoint)
        }
    }

    func testGeomGapAndMarginMapIndependently() throws {
        let xml = """
            <mujoco><worldbody>
                <geom name="both" type="box" size=".1 .1 .01" gap=".003" margin=".02"/>
                <geom name="margin" type="box" size=".1 .1 .01" margin="-.004"/>
                <geom name="gap" type="box" size=".1 .1 .01" gap=".005"/>
            </worldbody></mujoco>
            """
        let scene = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures).scene
        let geoms = ["both", "margin", "gap"].map { name in scene.shapes.first { $0.name == name }! }
        XCTAssertEqual(geoms.map(\.gap), [0.003, 0.001, 0.005])
        XCTAssertEqual(geoms.map(\.surfaceMargin), [0.02, -0.004, 0])
    }

    func testImportsAdhesiveGeomDefaults() throws {
        let xml = """
            <mujoco>
                <default><default class="magnet"><geom adhesion="1.5" gap=".003"/></default></default>
                <worldbody>
                    <geom name="frame" class="magnet" type="box" size=".1 .1 .01"/>
                    <geom name="plain" type="box" size=".1 .1 .01"/>
                    <geom name="strip" class="magnet" type="box" size=".1 .1 .01" adhesion="2"/>
                </worldbody>
            </mujoco>
            """
        let scene = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures).scene
        let geoms = scene.shapes.filter { ["frame", "plain", "strip"].contains($0.name) }
        XCTAssertEqual(geoms.map(\.adhesion), [1.5, 0, 2])
        XCTAssertEqual(geoms.map(\.gap), [0.003, 0.001, 0.003])
    }

    /// A pendulum swinging from 10 degrees keeps the small-angle period 2 pi sqrt(L / g) within 1 %,
    /// and the imported model equals the hand-built one.
    func testPendulumPeriodAndHandBuiltEquivalent() throws {
        let asset = try MJCFImporter().load(fixtures.appendingPathComponent("pendulum.xml"))
        let d = asset.scene
        XCTAssertEqual(d.bodies.map(\.name), ["pole"])
        XCTAssertEqual(d.joints.map(\.name), ["hinge"])
        let hinge = d.joints[0].dofs[0]
        XCTAssertEqual(hinge.lower, -170 * .pi / 180, accuracy: 1e-12)  // degrees by default
        XCTAssertEqual(d.timing.substeps, 8)  // 1/60 s in 0.002 s steps
        XCTAssertTrue(asset.report.ignored.contains { $0.element == "mujoco/sensor" })
        XCTAssertEqual(d.visuals.count, 1)  // contype = conaffinity = 0

        var hand = SceneDescription(name: "pendulum")
        hand.bodies = [
            .init(name: "pole", mass: 1, principalInertia: SIMD3(repeating: 1e-4), centerOfMass: SIMD3(0, 0, -1))
        ]
        var j = SceneDescription.Joint.revolute(
            "hinge", parent: nil, child: 0, parentFrame: .translation(0, 0, 2),
            axis: SIMD3(0, 1, 0))
        j.dofs[0].lower = hinge.lower
        j.dofs[0].upper = hinge.upper
        hand.joints = [j]
        let a = try SceneCompiler.compile(d), b = try SceneCompiler.compile(hand)
        XCTAssertEqual(a.model.jointXp, b.model.jointXp)
        XCTAssertEqual(a.model.bodyCom, b.model.bodyCom)
        XCTAssertEqual(a.model.bodyInertia, b.model.bodyInertia)

        var model = a.model
        model.initialQ[0] = Float(10 * Double.pi / 180)
        let solver = SteelCPUSolver(model: model, options: a.options, capacity: a.capacity)
        var state = SteelState(model: model)
        var crossings: [Double] = []
        var previous = state.q[0]
        for step in 1...3000 {
            try solver.stepChecked(&state, dt: Float(a.dt))
            if previous > 0 && state.q[0] <= 0 { crossings.append(Double(step) * a.dt) }
            previous = state.q[0]
        }
        XCTAssertGreaterThanOrEqual(crossings.count, 2)
        let period = crossings[1] - crossings[0]
        let expected = 2 * Double.pi * (1 / 9.81).squareRoot() * (1 + pow(10 * .pi / 180, 2) / 16)
        XCTAssertEqual(period, expected, accuracy: 0.01 * expected)
    }

    func testBipedWithMeshFeet() throws {
        let asset = try MJCFImporter().load(fixtures.appendingPathComponent("hopper.xml"))
        let d = asset.scene
        // Two hinge joints in one body become a chain through a massless frame.
        XCTAssertEqual(
            d.joints.filter { $0.kind == .revolute }.map(\.name),
            ["left_hip", "left_hip_roll", "left_knee", "right_hip", "right_knee"])
        XCTAssertTrue(d.bodies.contains { $0.name == "left_thigh_frame0" && $0.mass == 0 })
        XCTAssertTrue(asset.report.conversions.contains { $0.reason.contains("chain through 1 massless") })
        // Class defaults: damping from main, range from "leg", autolimits.
        let knee = try XCTUnwrap(d.joint(named: "left_knee"))
        XCTAssertEqual(d.joints[knee].dofs[0].passiveDamping, 0.5)
        XCTAssertEqual(d.joints[knee].dofs[0].lower, -2)
        // Position actuators from the default class gains; the motor is a force input.
        XCTAssertEqual(d.joints[knee].dofs[0].drive?.stiffness, 80)
        XCTAssertEqual(d.actuators.map(\.kind), [.position, .position, .position, .position, .force])
        XCTAssertEqual(d.actuators.last?.gear, 10)
        // Both feet collide as hulls of their meshes and are drawn as meshes.
        let feet = d.shapes.filter {
            if case .convexHull = $0.geometry { return true }
            return false
        }
        XCTAssertEqual(feet.count, 2)
        XCTAssertEqual(d.visuals.count, 2)
        // fromto capsules: half length 0.125 along the segment.
        XCTAssertTrue(d.shapes.contains { $0.geometry == .capsule(radius: 0.03, halfLength: 0.125) })
        // Torso mass from its box geom at density 1000.
        XCTAssertEqual(d.bodies[0].mass, 1000 * 0.2 * 0.16 * 0.1, accuracy: 1e-9)
        XCTAssertTrue(asset.report.ignored.contains { $0.element.contains("site") })
        XCTAssertTrue(asset.report.ignored.contains { $0.element.contains("light") })

        let c = try SceneCompiler.compile(d, options: SceneCompileOptions(lenient: true))
        XCTAssertEqual(c.contactSource, .producer)
        let out = try c.run(frames: 60, on: .cpu)
        XCTAssertTrue(out.finite)
        let metal = try c.run(frames: 60, on: .metal)
        XCTAssertTrue(metal.finite)
    }

    func testFixedBaseOptionWeldsTheFirstBody() throws {
        var options = MJCFImporter.Options()
        options.base = .fixed
        let d = try MJCFImporter(options: options).load(fixtures.appendingPathComponent("hopper.xml")).scene
        XCTAssertEqual(d.joints[0].kind, .fixed)
        XCTAssertNil(d.joints[0].parent)
    }

    func testEulerSequencesAndQuaternionOrder() throws {
        let xml = Data(
            """
            <mujoco><compiler angle="radian" eulerseq="zyx"/><worldbody>
              <body name="a" quat="0 1 0 0"><geom size="0.1"/></body>
              <body name="b" euler="1.5707963267948966 0 0"><geom size="0.1"/></body>
            </worldbody></mujoco>
            """.utf8)
        let d = try MJCFImporter().load(xml: xml, base: fixtures).scene
        // quat is w first: (0, 1, 0, 0) is a half turn about X.
        let qa = d.joints[0].parentFrame.rotation
        XCTAssertEqual(abs(qa.imag.x), 1, accuracy: 1e-12)
        // eulerseq zyx: the first angle turns about Z.
        let qb = d.joints[1].parentFrame.rotation
        XCTAssertEqual(qb.act(SIMD3(1, 0, 0)).y, 1, accuracy: 1e-12)
    }

    // MARK: errors

    func testErrorsNameFileAndElement() {
        let unknown = Data(
            "<mujoco><worldbody><body name=\"a\"><joint name=\"j\" type=\"screw\"/></body></worldbody></mujoco>".utf8)
        XCTAssertThrowsError(try MJCFImporter().load(xml: unknown, file: "m.xml", base: fixtures)) {
            XCTAssertEqual(
                $0 as? AssetImportError,
                .unknownJointType(file: "m.xml", element: "worldbody/body[@name='a']/joint[@name='j']", type: "screw"))
        }
        let missing = Data(
            "<mujoco><asset><mesh name=\"m\" file=\"absent.stl\"/></asset><worldbody><body><geom type=\"mesh\" mesh=\"m\"/></body></worldbody></mujoco>"
                .utf8)
        XCTAssertThrowsError(try MJCFImporter().load(xml: missing, file: "m.xml", base: fixtures)) { error in
            guard case let .missingMesh(file, _, path) = error as? AssetImportError else { return XCTFail("\(error)") }
            XCTAssertEqual(file, "m.xml")
            XCTAssertTrue(path.hasSuffix("absent.stl"))
        }
        let malformed = Data("<mujoco><worldbody></mujoco>".utf8)
        XCTAssertThrowsError(try MJCFImporter().load(xml: malformed, file: "m.xml", base: fixtures)) {
            guard case .malformed(file: "m.xml", _, _, _) = $0 as? AssetImportError else { return XCTFail("\($0)") }
        }
        let badNumber = Data("<mujoco><worldbody><body pos=\"0 zero 0\"/></worldbody></mujoco>".utf8)
        XCTAssertThrowsError(try MJCFImporter().load(xml: badNumber, file: "m.xml", base: fixtures)) {
            guard
                case .invalidValue(file: "m.xml", element: _, attribute: "pos", value: "0 zero 0", reason: _) = $0
                    as? AssetImportError
            else { return XCTFail("\($0)") }
        }
    }
}

final class MeshFileTests: XCTestCase {
    func testOBJAndSTLGiveTheSameSolid() throws {
        let obj = try MeshFiles.load(fixtures.appendingPathComponent("foot.obj"))
        let stl = try MeshFiles.load(fixtures.appendingPathComponent("foot.stl"))
        XCTAssertEqual(obj.positions.count, 6)
        XCTAssertEqual(obj.triangles.count, 8)
        XCTAssertEqual(stl.positions.count, 6)  // welded
        XCTAssertEqual(stl.triangles.count, 8)
        let a = try ConvexHull(points: obj.positions).massProperties.volume
        let b = try ConvexHull(points: stl.positions).massProperties.volume
        XCTAssertEqual(a, b, accuracy: 1e-9)
        XCTAssertEqual(a, 0.14 * 0.08 * 0.04 / 2 + 0, accuracy: 1e-6)
    }

    func testASCIISTLAndBadInput() throws {
        let ascii = Data(
            """
            solid t
            facet normal 0 0 1
              outer loop
                vertex 0 0 0
                vertex 1 0 0
                vertex 0 1 0
              endloop
            endfacet
            endsolid t
            """.utf8)
        let mesh = try MeshFiles.stl(ascii)
        XCTAssertEqual(mesh.triangles.count, 1)
        XCTAssertThrowsError(try MeshFiles.obj(Data("v 0 0 0\nf 1 2 3\n".utf8))) {
            XCTAssertEqual($0 as? MeshFiles.Failure, .malformed("line 2: vertex index 2 is out of range"))
        }
        XCTAssertThrowsError(try MeshFiles.stl(Data("not a mesh".utf8)))
    }
}
