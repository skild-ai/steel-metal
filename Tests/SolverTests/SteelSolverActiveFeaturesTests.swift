// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
@testable import Solver
import XCTest
import simd

final class SteelSolverActiveFeaturesTests: XCTestCase {
    private func heavyGripper(zStart: Float, jawHalf: F3 = F3(0.015, 0.04, 0.035)) -> SteelArticulation {
        let carriage = SteelBody(
            mass: 5.0,
            inertia: F3(0.05, 0.05, 0.05),
            shape: .none)
        let jawL = SteelBody(
            mass: 2.0,
            inertia: F3(0.01, 0.01, 0.01),
            shape: .box(jawHalf),
            friction: 1.0)
        let jawR = SteelBody(
            mass: 2.0,
            inertia: F3(0.01, 0.01, 0.01),
            shape: .box(jawHalf),
            friction: 1.0)

        let liftJoint = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0, 0, zStart), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1)),
            axis: F3(0, 0, 1),
            targetKe: 12000, targetKd: 350)
        let leftJoint = SteelJoint(
            type: .prismatic, parent: 0, child: 1,
            parentAnchor: Transform(position: F3(0, 0, 0), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1)),
            axis: F3(1, 0, 0),
            targetKe: 4000, targetKd: 120)
        let rightJoint = SteelJoint(
            type: .prismatic, parent: 0, child: 2,
            parentAnchor: Transform(position: F3(0, 0, 0), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1)),
            axis: F3(-1, 0, 0),
            targetKe: 4000, targetKd: 120)

        return SteelArticulation(bodies: [carriage, jawL, jawR], joints: [liftJoint, leftJoint, rightJoint])
    }

    func testPinchBlocksRejectsArticulatedTorsion() throws {
        // Articulated torsion shares the contact's Coulomb budget with the two linear tangents.
        // Pinch blocks solve only the 3-DOF normal+tangent disk, so opting into pinchBlocks with
        // articulated torsion throws loudly (matching Newton's gate) instead of exceeding the cone.
        let boxHalf = F3(0.02, 0.03, 0.025)
        let freeObj = SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
        let gripper = heavyGripper(zStart: boxHalf.z + 0.002)
        var model = SteelModel(articulations: [gripper, freeObj], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.8
        let torsionRadius: Float = 0.005
        model.bodyTorsionRadius = [Float](repeating: torsionRadius, count: model.bodyCount)

        var opts = SteelOptions()
        opts.frictionModel = .newtonFixedNormal
        opts.iterations = 8
        opts.velocityIterations = 0
        opts.pinchBlocks = true
        XCTAssertThrowsError(
            try SteelMetalSolver(model: model, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 256))
        ) { error in
            XCTAssertTrue(error is SteelConfigurationError, "Expected SteelConfigurationError, got \(error)")
        }

        // Colored solver also rejects articulated angular friction + pinchBlocks.
        var coloredInput = try ColoredSceneInput(
            name: "colored_pinch_art_angular",
            model: model, state: SteelState(model: model), options: opts,
            frameDuration: 1.0 / 240.0, substeps: 1)
        coloredInput.options.articulatedAngularFriction = true
        XCTAssertThrowsError(try ColoredScenePacker.pack(coloredInput))
    }

    func testColoredPinchBlocksRejectsFreeAngularFriction() throws {
        let boxHalf = F3(0.02, 0.03, 0.025)
        let freeObj = SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
        let gripper = heavyGripper(zStart: boxHalf.z + 0.002)
        var model = SteelModel(articulations: [gripper, freeObj], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.8

        var opts = SteelOptions()
        opts.frictionModel = .newtonFixedNormal
        opts.freeRigidTorsionalFriction = 0.005
        opts.iterations = 8
        opts.velocityIterations = 2
        opts.pinchBlocks = true

        let state = SteelState(model: model)
        let input = try ColoredSceneInput(
            name: "colored_pinch_angular",
            model: model, state: state, options: opts,
            frameDuration: 1.0 / 240.0, substeps: 1)
        XCTAssertThrowsError(try ColoredScenePacker.pack(input)) { error in
            XCTAssertTrue(error is ColoredSceneError, "Expected ColoredSceneError, got \(error)")
        }
    }

    func testPinchBlocksThrowsOnIncompatibleContactModels() throws {
        let boxHalf = F3(0.02, 0.03, 0.025)
        let freeObj = SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
        let gripper = heavyGripper(zStart: boxHalf.z + 0.002)
        var baseModel = SteelModel(articulations: [gripper, freeObj], worlds: 1, gravity: F3(0, 0, -9.81))
        baseModel.groundEnabled = true

        // 1. contactCompliance + pinchBlocks -> throws on Serial Metal
        do {
            var opts = SteelOptions()
            opts.pinchBlocks = true
            opts.contactCompliance = true
            XCTAssertThrowsError(
                try SteelMetalSolver(model: baseModel, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 128))
            ) { error in
                XCTAssertTrue(error is SteelConfigurationError, "Expected SteelConfigurationError, got \(error)")
            }
        }

        // 2. Coupled friction model + pinchBlocks -> throws on Serial Metal & Colored
        do {
            var opts = SteelOptions()
            opts.pinchBlocks = true
            opts.frictionModel = .newtonBisection
            XCTAssertThrowsError(
                try SteelMetalSolver(model: baseModel, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 128))
            ) { error in
                XCTAssertTrue(error is SteelConfigurationError, "Expected SteelConfigurationError, got \(error)")
            }
            let input = try ColoredSceneInput(
                name: "colored_pinch_coupled",
                model: baseModel, state: SteelState(model: baseModel), options: opts,
                frameDuration: 1.0 / 240.0, substeps: 1)
            XCTAssertThrowsError(try ColoredScenePacker.pack(input)) { error in
                XCTAssertTrue(error is ColoredSceneError, "Expected ColoredSceneError, got \(error)")
            }
        }

        // 3. Contact adhesion + pinchBlocks -> throws on Serial Metal & Colored
        do {
            var adhesiveModel = baseModel
            adhesiveModel.groundAdhesion = 1.0
            var opts = SteelOptions()
            opts.pinchBlocks = true
            opts.frictionModel = .newtonFixedNormal
            XCTAssertThrowsError(
                try SteelMetalSolver(model: adhesiveModel, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 128))
            ) { error in
                XCTAssertTrue(error is SteelConfigurationError, "Expected SteelConfigurationError, got \(error)")
            }
            let input = try ColoredSceneInput(
                name: "colored_pinch_adhesion",
                model: adhesiveModel, state: SteelState(model: adhesiveModel), options: opts,
                frameDuration: 1.0 / 240.0, substeps: 1)
            XCTAssertThrowsError(try ColoredScenePacker.pack(input)) { error in
                XCTAssertTrue(error is ColoredSceneError, "Expected ColoredSceneError, got \(error)")
            }
        }
    }

    func testPinchBlocksTopologyInactivityReportedInActiveFeatures() throws {
        // Free-body-only world with pinchBlocks=true does not throw, and reports the reason explicitly.
        let boxA = SteelSystemTests.freeBox(half: F3(0.03, 0.03, 0.03), mass: 0.1, at: F3(-0.2, 0, 0.032))
        let boxB = SteelSystemTests.freeBox(half: F3(0.03, 0.03, 0.03), mass: 0.1, at: F3(0.2, 0, 0.032))
        var freeOnly = SteelModel(articulations: [boxA, boxB], worlds: 1, gravity: F3(0, 0, -9.81))
        freeOnly.groundEnabled = true
        var opts = SteelOptions()
        opts.pinchBlocks = true
        let freeSolver = try SteelMetalSolver(model: freeOnly, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 128))
        XCTAssertNil(freeSolver.pinchBlocks)
        XCTAssertFalse(freeSolver.activeFeatures.pinchBlocks.active)
        XCTAssertTrue(freeSolver.activeFeatures.pinchBlocks.disabledReason?.contains("non-free articulation") == true)
        XCTAssertTrue(freeSolver.activeFeatures.downgrades.contains { $0.contains("pinchBlocks") })

        // Single-articulation world with pinchBlocks=true reports < 2 articulations.
        let singleModel = SteelModel(articulations: [heavyGripper(zStart: 0.1)], worlds: 1)
        let singleSolver = try SteelMetalSolver(model: singleModel, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 128))
        XCTAssertNil(singleSolver.pinchBlocks)
        XCTAssertFalse(singleSolver.activeFeatures.pinchBlocks.active)
        XCTAssertTrue(singleSolver.activeFeatures.pinchBlocks.disabledReason?.contains("at least 2 articulations") == true)
        XCTAssertTrue(singleSolver.activeFeatures.downgrades.contains { $0.contains("pinchBlocks") })
    }

    func testContactRegularizationDowngradesReportedOnMetalAndCPU() throws {
        let parts = [
            SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1)),
            SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.3)),
        ]
        let model = SteelModel(articulations: parts, worlds: 1)

        var zeroReg = SteelOptions()
        zeroReg.frictionModel = .steelMetal
        zeroReg.patchWrenchContacts = true
        zeroReg.frictionEnabled = true
        zeroReg.iterations = 8
        zeroReg.contactRegularization = 0

        let metalZero = try SteelMetalSolver(model: model, options: zeroReg)
        let cpuZero = SteelCPUSolver(model: model, options: zeroReg)
        for features in [metalZero.activeFeatures, cpuZero.activeFeatures] {
            XCTAssertTrue(features.contactTrees.active)
            XCTAssertTrue(features.patchWrench.active)
            XCTAssertTrue(features.affinePatchWrench.active)
            XCTAssertTrue(features.downgrades.isEmpty, "Expected no downgrades at contactRegularization=0, got \(features.downgrades)")
        }

        var nonzeroReg = zeroReg
        nonzeroReg.contactRegularization = 0.05
        let metalReg = try SteelMetalSolver(model: model, options: nonzeroReg)
        let cpuReg = SteelCPUSolver(model: model, options: nonzeroReg)
        for features in [metalReg.activeFeatures, cpuReg.activeFeatures] {
            // Uniform-gap patch wrench remains active; contactTrees and tilted affinePatchWrench are downgraded.
            XCTAssertTrue(features.patchWrench.active)
            XCTAssertFalse(features.contactTrees.active)
            XCTAssertTrue(features.contactTrees.disabledReason?.contains("contactRegularization") == true)
            XCTAssertFalse(features.affinePatchWrench.active)
            XCTAssertTrue(features.affinePatchWrench.disabledReason?.contains("contactRegularization") == true)
            XCTAssertTrue(features.downgrades.contains { $0.contains("contactTrees") })
            XCTAssertTrue(features.downgrades.contains { $0.contains("affinePatchWrench") })
        }
    }
}
