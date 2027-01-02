// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Assets
import Scene
import Solver
import XCTest

final class MJCFImporterTests: XCTestCase {
    func testDisabledGeometryInertiaRespectsWeldedBodies() throws {
        let inertia = #"<inertial pos="0 0 0" mass="5" diaginertia=".02 .03 .04"/>"#
        func load(_ parent: String, _ child: String, joint: String = "") throws -> SceneDescription {
            let xml = """
                <mujoco><compiler inertiafromgeom="false"/><worldbody>
                  <body name="root"><freejoint/>\(parent)<geom type="sphere" size=".1" mass="3"/>
                    <body name="mount">
                      <body name="fixture">\(joint)\(child)<geom type="sphere" size=".1" mass="2"/></body>
                    </body>
                  </body>
                </worldbody></mujoco>
                """
            return try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures).scene
        }
        for (p, c, masses) in [(inertia, "", [5.0, 0.0, 0.0]), ("", inertia, [0.0, 0.0, 5.0])] {
            let scene = try load(p, c)
            XCTAssertEqual(scene.bodies.map(\.mass), masses)
            for body in scene.bodies where body.mass == 0 {
                XCTAssertEqual(body.inertia, Array(repeating: 0, count: 9))
            }
            XCTAssertEqual(scene.shapes.filter { $0.body != nil }.count, 2)
            let compiled = try SceneCompiler.compile(scene)
            XCTAssertEqual(compiled.model.bodyMass.reduce(0, +), 5)
        }
        XCTAssertThrowsError(try load("", ""))
        XCTAssertThrowsError(try load("", inertia.replacingOccurrences(of: ".02 .03 .04", with: "0 .02 .02")))
        XCTAssertThrowsError(try load("", inertia, joint: "<joint/>"))
    }

    func testDisabledGeometryInertiaAppliesCompilerBounds() throws {
        // 1) Missing <inertial> with inertiafromgeom="false" succeeds when boundmass & boundinertia are set.
        let xmlNoInertial = """
            <mujoco>
              <compiler inertiafromgeom="false" boundmass="0.5" boundinertia="0.01"/>
              <worldbody>
                <body name="root"><freejoint/><geom type="sphere" size=".1" mass="2"/>
                  <body name="mount"/>
                </body>
              </worldbody>
            </mujoco>
            """
        let scene1 = try MJCFImporter().load(xml: Data(xmlNoInertial.utf8), base: fixtures).scene
        XCTAssertEqual(scene1.bodies.map(\.mass), [0.5, 0.5])
        for b in scene1.bodies {
            XCTAssertEqual(b.inertia, [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01])
        }

        // 2) Zero mass or zero principal moment in <inertial> is clamped before the support check.
        let xmlZeroTerms = """
            <mujoco>
              <compiler inertiafromgeom="false" boundmass="0.5" boundinertia="0.01"/>
              <worldbody>
                <body name="a"><freejoint/><inertial pos="0 0 0" mass="0" diaginertia="1 1 1"/></body>
                <body name="b"><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="0 1 1"/></body>
              </worldbody>
            </mujoco>
            """
        let scene2 = try MJCFImporter().load(xml: Data(xmlZeroTerms.utf8), base: fixtures).scene
        XCTAssertEqual(scene2.bodies[0].mass, 0.5)
        XCTAssertEqual(scene2.bodies[0].inertia[0], 1.0, accuracy: 1e-12)
        XCTAssertEqual(scene2.bodies[1].mass, 2.0)
        XCTAssertEqual(scene2.bodies[1].inertia[0], 0.01, accuracy: 1e-12)
        XCTAssertEqual(scene2.bodies[1].inertia[4], 1.0, accuracy: 1e-12)
    }

    func testFreeBodyOriginAndCOMVelocities() throws {
        let xml = """
            <mujoco><worldbody><body name="base">
              <freejoint/>
              <inertial pos="0 0 -.1" mass="1" diaginertia=".02 .02 .02"/>
            </body></worldbody></mujoco>
            """
        let asset = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures)
        let scene = try SceneCompiler.compile(asset.scene)
        let solver = SteelCPUSolver(model: scene.model, options: scene.options, capacity: scene.capacity)
        var state = scene.initialState
        state.qd = [0.8, 0, 0, 0, 2, 0]
        let origins = solver.worldBodyStates(state)
        let bodies = scene.bodyStates(origins)
        XCTAssertEqual(origins[0].linearVelocity.x, 1, accuracy: 1e-6)
        XCTAssertEqual(bodies[0].linearVelocity.x, 0.8, accuracy: 1e-6)
        XCTAssertEqual(bodies[0].position, origins[0].pose.position)
    }

    /// `gravcomp` pushes a body up at its centre of mass with that fraction of its weight, so the
    /// body moves under gravity scaled by `1 - gravcomp`. The heights and speeds are MuJoCo
    /// 4.2.0's for the same bodies after 100 steps of 2 ms.
    func testBodyGravcompScalesGravityOnTheBody() throws {
        let ball = #"<freejoint/><geom type="sphere" size=".1"/>"#
        let xml = """
            <mujoco><worldbody>
              <body name="held" pos="0 0 1" gravcomp="1">\(ball)</body>
              <body name="half" pos="1 0 1" gravcomp="0.5">\(ball)</body>
              <body name="plain" pos="2 0 1">\(ball)</body>
              <body name="arm" pos="3 0 1" gravcomp="1">
                <joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
              </body>
              <body name="buoyant" pos="4 0 1" gravcomp="2">\(ball)</body>
            </worldbody></mujoco>
            """
        let asset = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures)
        XCTAssertEqual(asset.scene.bodies.map(\.gravityScale), [0, 0.5, nil, 0, nil])
        // A net upward force has no counterpart: it is reported, and only it.
        let ignored = asset.report.ignored.filter { $0.attribute == "gravcomp" }
        XCTAssertEqual(ignored.count, 1)
        XCTAssertTrue(ignored.first?.element.contains("buoyant") ?? false)

        let scene = try SceneCompiler.compile(asset.scene)
        let solver = SteelCPUSolver(model: scene.model, options: scene.options, capacity: scene.capacity)
        var state = scene.initialState
        for _ in 0..<100 { try solver.stepChecked(&state, dt: 0.002) }
        let bodies = scene.bodyStates(solver.worldBodyStates(state))
        for (body, height, speed) in [(0, 1, 0), (1, 0.90092, -0.981), (2, 0.80184, -1.962)] as [(Int, Float, Float)] {
            XCTAssertEqual(bodies[body].position.z, height, accuracy: 1e-4, asset.scene.bodies[body].name)
            XCTAssertEqual(bodies[body].linearVelocity.z, speed, accuracy: 1e-4, asset.scene.bodies[body].name)
        }
        // The compensated arm stays level instead of swinging down (0.916 rad without gravcomp).
        XCTAssertEqual(abs(bodies[3].rotation.real), 1, accuracy: 1e-6)
    }

    func testPositionActuatorControlRangeShiftsByGearTimesRef() throws {
        let xml = """
            <mujoco>
              <compiler angle="degree"/>
              <worldbody>
                <body name="slider" pos="1 0 0">
                  <joint name="s" type="slide" axis="1 0 0" ref="0.25" range="0.2 0.3" limited="true"/>
                  <geom type="sphere" size="0.1" mass="1"/>
                  <body name="arm" pos="0 0 0.2">
                    <joint name="h" type="hinge" axis="0 1 0" ref="60" range="30 90" limited="true"/>
                    <geom type="sphere" size="0.1" mass="1"/>
                  </body>
                </body>
              </worldbody>
              <actuator>
                <position name="pos_s" joint="s" gear="2" ctrlrange="0.4 0.6" ctrllimited="true"/>
                <position name="pos_h" joint="h" gear="3" ctrlrange="1.5707963267948966 4.71238898038469" ctrllimited="true"/>
                <velocity name="vel_s" joint="s" gear="2" ctrlrange="-1 1" ctrllimited="true"/>
              </actuator>
            </mujoco>
            """
        let scene = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures).scene
        // Slide limits: [0.2 - 0.25, 0.3 - 0.25] = [-0.05, 0.05]
        let slideLimits = scene.joints[0].dofs[0]
        XCTAssertEqual(slideLimits.lower, -0.05, accuracy: 1e-9)
        XCTAssertEqual(slideLimits.upper, 0.05, accuracy: 1e-9)
        // Position actuator on slide (gear = 2, ref = 0.25): ctrlrange [0.4, 0.6] - 0.5 = [-0.1, 0.1] -> /2 = [-0.05, 0.05]
        let posS = try XCTUnwrap(scene.actuators.first { $0.name == "pos_s" }?.controlRange)
        XCTAssertEqual(posS.lowerBound, -0.1, accuracy: 1e-9)
        XCTAssertEqual(posS.upperBound, 0.1, accuracy: 1e-9)
        // Position actuator on hinge (gear = 3, ref = pi/3): ctrlrange [pi/2, 3*pi/2] - pi = [-pi/2, pi/2]
        let posH = try XCTUnwrap(scene.actuators.first { $0.name == "pos_h" }?.controlRange)
        XCTAssertEqual(posH.lowerBound, -.pi / 2, accuracy: 1e-9)
        XCTAssertEqual(posH.upperBound, .pi / 2, accuracy: 1e-9)
        // Velocity actuator controlRange is NOT shifted.
        let velS = try XCTUnwrap(scene.actuators.first { $0.name == "vel_s" }?.controlRange)
        XCTAssertEqual(velS.lowerBound, -1, accuracy: 1e-9)
        XCTAssertEqual(velS.upperBound, 1, accuracy: 1e-9)
    }

    func testDeepBodyHierarchyCanIncludeItsFingertip() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tip = #"<mujoco><body name="fingertip"><geom type="sphere" size=".01"/></body></mujoco>"#
        try Data(tip.utf8).write(to: directory.appendingPathComponent("tip.xml"))

        var chain = #"<include file="tip.xml"/>"#
        for i in (0..<20).reversed() {
            chain = #"<body name="link\#(i)"><joint/><geom type="sphere" size=".01"/>\#(chain)</body>"#
        }
        let xml = "<mujoco><worldbody>\(chain)</worldbody></mujoco>"
        let scene = try MJCFImporter().load(xml: Data(xml.utf8), base: directory).scene
        XCTAssertEqual(scene.bodies.map(\.name), (0..<20).map { "link\($0)" } + ["fingertip"])
    }

    func testRecursiveIncludeStillThrows() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).xml")
        let xml = #"<mujoco><include file="\#(file.lastPathComponent)"/></mujoco>"#
        try Data(xml.utf8).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }

        XCTAssertThrowsError(try MJCFImporter().load(file)) { error in
            guard case .structure(_, "include", _) = error as? AssetImportError else { return XCTFail("\(error)") }
        }
    }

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

    /// `fromto` on a box and an ellipsoid: the first size is the half width across the axis, the
    /// half length comes from the two points, and the frame is the one MuJoCo 4.2.0 compiles
    /// (`geom_quat` below, +Z from the second point towards the first).
    func testFromtoBoxAndEllipsoidTakeMuJoCosFrameAndSizes() throws {
        let halfLength = 0.5 * (0.3 * 0.3 + 0.1 * 0.1 + 0.2 * 0.2).squareRoot()
        let mujocoQuat = simd_quatd(ix: 0.27699481, iy: -0.83098443, iz: 0, r: 0.48243006)
        let geoms = [
            #"type="box" size="0.05""#, #"type="ellipsoid" size="0.05""#, #"type="ellipsoid" size="0.05 0.02 0.01""#,
        ]
        for geom in geoms {
            let xml = """
                <mujoco><worldbody><body name="b"><freejoint/>
                  <geom name="g" fromto="0 0 0 0.3 0.1 0.2" \(geom)/>
                </body></worldbody></mujoco>
                """
            let scene: SceneDescription
            do { scene = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures).scene } catch {
                XCTFail("\(geom): \(error)")
                continue
            }
            let shape = try XCTUnwrap(scene.shapes.first { $0.name == "g" })
            XCTAssertLessThan(simd_length(shape.pose.position - SIMD3(0.15, 0.05, 0.1)), 1e-12, geom)
            XCTAssertEqual(abs(simd_dot(shape.pose.rotation.vector, mujocoQuat.vector)), 1, accuracy: 1e-7, geom)
            let size: SIMD3<Double>
            switch shape.geometry {
            case .box(let halfExtents): size = halfExtents
            case .ellipsoid(let radii): size = radii
            default: return XCTFail("\(geom): \(shape.geometry.name)")
            }
            XCTAssertLessThan(simd_length(size - SIMD3(0.05, 0.05, halfLength)), 1e-12, "\(geom): \(size)")
        }
    }

    /// A box a millionth off vertical still turns its square section the way MuJoCo 4.2.0 does
    /// (`geom_quat`, w x y z), with +Z close to straight down or up. Exactly straight down turns
    /// about X.
    func testNearlyVerticalBoxKeepsMuJoCosAzimuth() throws {
        let down = simd_quatd(ix: 3.71390676e-01, iy: -9.28476691e-01, iz: 0, r: 5.38516481e-07)
        let cases: [(frame: String, quat: simd_quatd)] = [
            (#"size="0.05" fromto="0 0 0 1e-6 4e-7 1""#, down),
            (#"size="0.05 0.05 0.5" zaxis="-1e-6 -4e-7 -1""#, down),
            (#"size="0.05" fromto="0 0 0 1e-6 4e-7 -1""#, simd_quatd(ix: 2e-07, iy: -5e-07, iz: 0, r: 1)),
            (#"size="0.05" fromto="0 0 0 0 0 1""#, simd_quatd(ix: 1, iy: 0, iz: 0, r: 0)),
            (#"size="0.05" fromto="0 0 0 0 0 -1""#, simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)),
        ]
        for (frame, quat) in cases {
            let xml = """
                <mujoco><worldbody><body name="b"><freejoint/>
                  <geom name="g" type="box" \(frame)/>
                </body></worldbody></mujoco>
                """
            let scene = try MJCFImporter().load(xml: Data(xml.utf8), base: fixtures).scene
            let rotation = try XCTUnwrap(scene.shapes.first { $0.name == "g" }).pose.rotation
            let corner = SIMD3(0.05, 0.05, 0.5)
            XCTAssertLessThan(simd_length(rotation.act(corner) - quat.normalized.act(corner)), 1e-8, frame)
        }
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
