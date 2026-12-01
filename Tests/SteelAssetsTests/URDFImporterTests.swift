// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import SteelAssets
import SteelCore
import SteelMetal
import SteelScene
import XCTest

let fixtures = Bundle.module.resourceURL!.appendingPathComponent("Fixtures")

final class URDFImporterTests: XCTestCase {
    func importArm(_ configure: (inout URDFImporter.Options) -> Void = { _ in }) throws -> ImportedAsset {
        var options = URDFImporter.Options()
        configure(&options)
        return try URDFImporter(options: options).load(fixtures.appendingPathComponent("two_link_arm.urdf"))
    }

    func testNamesLayoutAndReport() throws {
        let asset = try importArm()
        let d = asset.scene
        XCTAssertEqual(d.name, "two_link_arm")
        XCTAssertEqual(d.bodies.map(\.name), ["base", "upper_arm", "forearm"])
        XCTAssertEqual(d.joints.map(\.name), ["world_to_base", "shoulder", "elbow"])
        XCTAssertEqual(d.joints.map(\.kind), [.fixed, .revolute, .revolute])
        let shoulder = try XCTUnwrap(d.joint(named: "shoulder"))
        XCTAssertEqual(d.joints[shoulder].dofs[0].lower, -2)
        XCTAssertEqual(d.joints[shoulder].dofs[0].velocityLimit, 5)
        XCTAssertEqual(d.joints[shoulder].dofs[0].passiveDamping, 0.1)
        XCTAssertEqual(d.joints[shoulder].dofs[0].drive?.maxForce, 50)
        XCTAssertEqual(d.actuators.map(\.name), ["shoulder", "elbow"])
        XCTAssertEqual(d.actuators[0].controlRange, -50...50)
        // Inertia given in a rotated inertial frame is rotated into the link frame.
        let forearm = d.bodies[2]
        XCTAssertNotEqual(forearm.inertia[2], 0)
        XCTAssertEqual(forearm.inertia[2], forearm.inertia[6], accuracy: 1e-15)
        // Joint friction is carried; nothing dropped silently: the transmission is reported.
        XCTAssertEqual(d.joints[shoulder].dofs[0].friction, 0.2)
        XCTAssertTrue(asset.report.ignored.contains { $0.element.contains("transmission") })
        XCTAssertEqual(d.visuals.map(\.color.x), [0.2, 0.9])

        let c = try SceneCompiler.compile(d)
        XCTAssertEqual(c.contactSource, .producer)  // a cylinder and an offset capsule
        XCTAssertEqual(c.dof(ofJoint: "shoulder"), 0)
        XCTAssertEqual(c.dof(ofJoint: "elbow"), 1)
    }

    /// The imported arm against the same arm written by hand: equal compiled models and equal
    /// trajectories on the CPU oracle.
    func testImportMatchesAHandBuiltModel() throws {
        let imported = try importArm {
            $0.drive = nil
            $0.ground = false
        }.scene
        var d = SceneDescription(name: "hand-built")
        let tilt = simd_quatd(angle: 0.3, axis: SIMD3(0, 1, 0))
        d.bodies = [
            .init(name: "base", mass: 2, principalInertia: SIMD3(repeating: 0.01), centerOfMass: SIMD3(0, 0, 0.05)),
            .init(
                name: "upper_arm", mass: 1, principalInertia: SIMD3(0.0135, 0.0135, 0.0005),
                centerOfMass: SIMD3(0, 0, 0.2)),
            .init(
                name: "forearm", mass: 0.5, inertia: Self.rotated([0.004, 0.004, 0.0002], tilt),
                centerOfMass: SIMD3(0, 0, 0.15)),
        ]
        var shoulder = SceneDescription.Joint.revolute(
            "shoulder", parent: 0, child: 1, parentFrame: .translation(0, 0, 0.1), axis: SIMD3(0, 1, 0))
        shoulder.dofs[0].lower = -2
        shoulder.dofs[0].upper = 2
        shoulder.dofs[0].velocityLimit = 5
        shoulder.dofs[0].passiveDamping = 0.1
        shoulder.dofs[0].friction = 0.2
        var elbow = SceneDescription.Joint.revolute(
            "elbow", parent: 1, child: 2, parentFrame: .translation(0, 0, 0.4), axis: SIMD3(0, 1, 0))
        elbow.dofs[0].lower = -2.5
        elbow.dofs[0].upper = 2.5
        elbow.dofs[0].velocityLimit = 5
        d.joints = [.fixed("world_to_base", parent: nil, child: 0, parentFrame: .identity), shoulder, elbow]
        // Built-in contacts (no shapes on the hand-built arm); the imported arm's shapes do not change
        // its dynamics without a ground.
        let a = try SceneCompiler.compile(imported, options: SceneCompileOptions(lenient: true, contacts: .builtIn))
        let b = try SceneCompiler.compile(d, options: SceneCompileOptions(contacts: .builtIn))
        XCTAssertEqual(a.model.bodyMass, b.model.bodyMass)
        XCTAssertEqual(a.model.bodyInertia, b.model.bodyInertia)
        XCTAssertEqual(a.model.bodyCom, b.model.bodyCom)
        XCTAssertEqual(a.model.jointXp, b.model.jointXp)
        XCTAssertEqual(a.model.jointAxis, b.model.jointAxis)
        // Swing from 0.5 rad for one second.
        func trajectory(_ compiled: CompiledScene) throws -> [Float] {
            var model = compiled.model
            model.initialQ[0] = 0.5
            let solver = SteelCPUSolver(model: model, options: compiled.options, capacity: compiled.capacity)
            var state = SteelState(model: model)
            for _ in 0..<240 { try solver.stepChecked(&state, dt: Float(compiled.dt)) }
            return state.q + state.qd
        }
        let ta = try trajectory(a), tb = try trajectory(b)
        XCTAssertGreaterThan(abs(ta[0] - 0.5), 0.1)  // it moved
        for (x, y) in zip(ta, tb) { XCTAssertEqual(x, y, accuracy: 1e-6) }
    }

    static func rotated(_ d: SIMD3<Double>, _ q: simd_quatd) -> [Double] {
        let r = simd_double3x3(q)
        let m = r * simd_double3x3(diagonal: d) * r.transpose
        return (0..<3).flatMap { row in (0..<3).map { m[$0][row] } }
    }

    func testFloatingBaseAndSteppingWithContacts() throws {
        let asset = try importArm {
            $0.base = .floating
            $0.basePose = .translation(0, 0, 0.3)
        }
        XCTAssertEqual(asset.scene.joints[0].kind, .free)
        let c = try SceneCompiler.compile(asset.scene, options: SceneCompileOptions(lenient: true))
        let out = try c.run(frames: 120, on: .cpu)
        XCTAssertTrue(out.finite)
        XCTAssertEqual(out.state.q[2], 0, accuracy: 0.02)  // the base box rests on the ground
    }

    // MARK: errors

    func testMalformedXMLNamesFileAndLine() {
        let xml = Data("<robot name=\"x\">\n<link name=\"a\">\n</robot>".utf8)
        XCTAssertThrowsError(try URDFImporter().load(xml: xml, file: "bad.urdf", base: fixtures)) { error in
            guard case let .malformed(file, line, _, _) = error as? AssetImportError else { return XCTFail("\(error)") }
            XCTAssertEqual(file, "bad.urdf")
            XCTAssertEqual(line, 3)
        }
    }

    func testUnknownJointTypeNamesTheJoint() {
        var opts = URDFImporter.Options()
        opts.missingInertia = .computeOrPlaceholder()
        let xml = Data(
            """
            <robot name="x"><link name="a"/><link name="b"/>
            <joint name="spin" type="screw"><parent link="a"/><child link="b"/></joint></robot>
            """.utf8)
        XCTAssertThrowsError(try URDFImporter(options: opts).load(xml: xml, file: "x.urdf", base: fixtures)) {
            XCTAssertEqual(
                $0 as? AssetImportError,
                .unknownJointType(file: "x.urdf", element: "robot/joint[@name='spin']", type: "screw"))
        }
    }

    func testMissingMeshNamesTheElementAndPath() {
        let xml = Data(
            """
            <robot name="x"><link name="a"><collision><geometry><mesh filename="package://nowhere/meshes/missing.stl"/></geometry></collision></link></robot>
            """.utf8)
        XCTAssertThrowsError(try URDFImporter().load(xml: xml, file: "x.urdf", base: fixtures)) { error in
            guard case let .missingMesh(file, element, path) = error as? AssetImportError else {
                return XCTFail("\(error)")
            }
            XCTAssertEqual(file, "x.urdf")
            XCTAssertEqual(element, "robot/link[@name='a']/collision[0]/geometry/mesh")
            XCTAssertTrue(path.hasSuffix("meshes/missing.stl"))
        }
    }

    func testTwoRootsAreAStructureError() {
        var opts = URDFImporter.Options()
        opts.missingInertia = .computeOrPlaceholder()
        let xml = Data("<robot name=\"x\"><link name=\"a\"/><link name=\"b\"/></robot>".utf8)
        XCTAssertThrowsError(try URDFImporter(options: opts).load(xml: xml, file: "x.urdf", base: fixtures)) {
            guard case .structure = $0 as? AssetImportError else { return XCTFail("\($0)") }
        }
    }

    func testMissingInertiaPolicyComputesOrRejectsExplicitly() throws {
        let withBox = Data(
            """
            <robot name="x"><link name="a">
              <collision><origin xyz="0.1 0 0"/><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
            </link></robot>
            """.utf8)
        let computed = try URDFImporter().load(xml: withBox, file: "x.urdf", base: fixtures)
        XCTAssertEqual(computed.scene.bodies[0].mass, 8.0, accuracy: 1e-6)
        XCTAssertEqual(computed.scene.bodies[0].centerOfMass.x, 0.1, accuracy: 1e-6)
        XCTAssertEqual(computed.scene.bodies[0].inertia[0], 8.0 * (0.04 + 0.04) / 12.0, accuracy: 1e-6)
        XCTAssertTrue(computed.report.conversions.contains { $0.reason.contains("auto-computed") })

        var strict = URDFImporter.Options()
        strict.missingInertia = .error
        XCTAssertThrowsError(try URDFImporter(options: strict).load(xml: withBox, file: "x.urdf", base: fixtures)) {
            guard case .structure = $0 as? AssetImportError else { return XCTFail("\($0)") }
        }

        let emptyLink = Data("<robot name=\"x\"><link name=\"a\"/></robot>".utf8)
        XCTAssertThrowsError(try URDFImporter().load(xml: emptyLink, file: "x.urdf", base: fixtures)) {
            guard case .structure = $0 as? AssetImportError else { return XCTFail("\($0)") }
        }

        var withPlaceholder = URDFImporter.Options()
        withPlaceholder.missingInertia = .computeOrPlaceholder(placeholderMass: 0.05)
        let fallback = try URDFImporter(options: withPlaceholder).load(xml: emptyLink, file: "x.urdf", base: fixtures)
        XCTAssertEqual(fallback.scene.bodies[0].mass, 0.05, accuracy: 1e-9)
        XCTAssertTrue(fallback.report.conversions.contains { $0.reason.contains("placeholder:") })
    }
}
