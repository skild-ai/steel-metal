// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import XCTest
@testable import Assets
@testable import Scene
@testable import Solver

/// Builds and round-trip verifies Newton PR #58 cable showcase scenes via `SceneFolderWriter`.
/// Set `STEEL_EXPORT_CABLE_GALLERY=/path/to/dir` to export a full `steel-viewer gallery` directory.
final class CableSceneGalleryTests: XCTestCase {

    struct GalleryCard: Encodable {
        let name: String
        let title: String
        let about: String
        let category: String
        let mode: String
        let short: String
    }

    // MARK: - Helpers

    private static func addVisuals(
        to desc: inout SceneDescription,
        cable: SceneDescription.AddedCable,
        radius: Double,
        points: [SIMD3<Double>],
        closed: Bool = false,
        color: SIMD3<Double>
    ) {
        let segCount = cable.bodyIndices.count
        for i in 0..<segCount {
            let p0 = points[i]
            let p1 = points[(i + 1) % points.count]
            let h = 0.5 * simd_length(p1 - p0)
            let b = cable.bodyIndices[i]
            desc.visuals.append(
                SceneDescription.Visual(
                    name: "vis_\(b)",
                    body: b,
                    geometry: .shape(.capsule(radius: radius, halfLength: h)),
                    color: color
                )
            )
        }
    }

    private static func applyTwistRest(
        to desc: inout SceneDescription,
        cable: SceneDescription.AddedCable,
        totalTwistRad: Double,
        inextensible: Bool = false
    ) {
        let joints = cable.jointIndices.dropFirst() + (cable.closureJointIndex.map { [$0] } ?? [])
        let perJoint = totalTwistRad / Double(max(joints.count, 1))
        let qTwist = simd_quatd(angle: perJoint, axis: SIMD3(0, 0, 1))
        for jIdx in joints {
            var qRest = desc.joints[jIdx].restPosition ?? desc.joints[jIdx].kind.neutralCoordinates
            let off = inextensible ? 0 : 3
            let prev = simd_quatd(ix: qRest[off], iy: qRest[off + 1], iz: qRest[off + 2], r: qRest[off + 3])
            let combined = (prev * qTwist).normalized
            qRest[off] = combined.imag.x
            qRest[off + 1] = combined.imag.y
            qRest[off + 2] = combined.imag.z
            qRest[off + 3] = combined.real
            desc.joints[jIdx].restPosition = qRest
        }
    }

    private static func baseScene(
        name: String,
        substeps: Int = 2,
        iterations: Int = 8,
        propagation: Bool = true,
        ground: Bool = true,
        groundFriction: Double = 0.8,
        eye: SIMD3<Double>,
        target: SIMD3<Double>
    ) -> SceneDescription {
        var d = SceneDescription(name: name)
        d.gravity = SIMD3(0, 0, -9.81)
        d.timing.frameDuration = 1.0 / 60.0
        d.timing.substeps = substeps
        d.solver.options.iterations = iterations
        d.solver.articulatedContactResponse = propagation ? .propagation : .immediate
        d.camera = SceneDescription.Camera(eye: eye, target: target)
        if ground {
            d.shapes.append(.ground(friction: groundFriction))
        }
        return d
    }

    // MARK: - 1. Cable Pile (example_cable_pile.py)

    private static func makeCablePile() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_pile", substeps: 3, iterations: 10,
            eye: SIMD3(1.8, -1.8, 1.1), target: SIMD3(0, 0, 0.15)
        )
        let nSeg = 32
        let segLen = 0.055
        let cableLen = Double(nSeg) * segLen
        let radius = 0.014
        let layers = 4
        let lanes = 3
        let laneSpacing = 0.16
        let layerGap = radius * 3.0
        let mat = SceneDescription.CableMaterial(
            stretchRigidity: 5e5, bendRigidity: 100.0, twistRigidity: 80.0,
            stretchDamping: 5.0, bendDamping: 0.5, twistDamping: 0.5
        )
        let palette: [SIMD3<Double>] = [
            SIMD3(0.92, 0.36, 0.18), SIMD3(0.18, 0.58, 0.90),
            SIMD3(0.22, 0.74, 0.45), SIMD3(0.92, 0.72, 0.16),
        ]
        for layer in 0..<layers {
            let xDir = (layer % 2 == 0)
            let dir = xDir ? SIMD3<Double>(1, 0, 0) : SIMD3<Double>(0, 1, 0)
            let ortho = xDir ? SIMD3<Double>(0, 1, 0) : SIMD3<Double>(1, 0, 0)
            let z0 = 0.18 + Double(layer) * layerGap
            for lane in 0..<lanes {
                let offset = (Double(lane) - 0.5 * Double(lanes - 1)) * laneSpacing
                let center = xDir ? SIMD3<Double>(0, offset, z0) : SIMD3<Double>(offset, 0, z0)
                let start0 = center - 0.5 * cableLen * dir
                let pts = (0...nSeg).map { i -> SIMD3<Double> in
                    let t = Double(i) / Double(nSeg)
                    let amp = 0.5 * cableLen * 0.05
                    return start0 + (t * cableLen) * dir + (amp * sin(4.0 * .pi * t)) * ortho
                }
                let cable = desc.addCable(
                    name: "pile_l\(layer)_\(lane)", points: pts, inextensible: false, pinStart: false,
                    radius: radius, density: 1000, material: mat, friction: 0.9
                )
                addVisuals(to: &desc, cable: cable, radius: radius, points: pts, color: palette[layer % palette.count])
            }
        }
        return (
            GalleryCard(
                name: "cable_pile", title: "Cable Pile",
                about: "12 wavy cables in 4 alternating X/Y layers dropping onto the ground and settling under cable-cable friction.",
                category: "Newton Cable Scenes", mode: "serial", short: "Layered pile of 12 wavy cables"
            ),
            desc
        )
    }

    // MARK: - 2. Initial vs Rest Pose (example_cable_initial_rest_pose.py)

    private static func makeInitialRestPose() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_initial_rest_pose", substeps: 2, iterations: 8, groundFriction: 0.1,
            eye: SIMD3(0.0, -3.2, 1.3), target: SIMD3(0.0, 0.0, 0.22)
        )
        let nSeg = 40
        let radius = 0.022
        let helixR = 0.18
        let axisLen = 2.0
        let turns = 2.0
        let height = radius + helixR + 0.02
        let mat = SceneDescription.CableMaterial(
            stretchRigidity: 2e4, bendRigidity: 4.0, twistRigidity: 3.0,
            stretchDamping: 1.0, bendDamping: 0.15, twistDamping: 0.15
        )
        func helix(center: SIMD3<Double>) -> [SIMD3<Double>] {
            (0...nSeg).map { i in
                let t = Double(i) / Double(nSeg)
                let a = 2.0 * .pi * turns * t
                return SIMD3(center.x + axisLen * (t - 0.5), center.y + helixR * cos(a), center.z + helixR * sin(a))
            }
        }
        // Orange: helical initial pose, straight rest pose -> relaxes straight
        let leftPts = helix(center: SIMD3(0, -0.55, height))
        let leftCable = desc.addCable(
            name: "orange_helix_to_straight", points: leftPts, restStraight: true,
            inextensible: false, pinStart: false, radius: radius, density: 800, material: mat, friction: 0.5
        )
        addVisuals(to: &desc, cable: leftCable, radius: radius, points: leftPts, color: SIMD3(0.95, 0.35, 0.12))

        // Blue: straight initial pose, helical rest pose -> coils into helix
        let rightRest = helix(center: SIMD3(0, 0.55, height))
        let segL = simd_length(rightRest[1] - rightRest[0])
        let totalL = Double(nSeg) * segL
        let rightPts = (0...nSeg).map { i in
            SIMD3<Double>(-0.5 * totalL + Double(i) * segL, 0.55, height)
        }
        let rightCable = desc.addCable(
            name: "blue_straight_to_helix", points: rightPts, restPoints: rightRest, restStraight: false,
            inextensible: false, pinStart: false, radius: radius, density: 800, material: mat, friction: 0.5
        )
        addVisuals(to: &desc, cable: rightCable, radius: radius, points: rightPts, color: SIMD3(0.15, 0.65, 1.0))

        return (
            GalleryCard(
                name: "cable_initial_rest_pose", title: "Initial vs. Rest Pose",
                about: "Orange helix with straight rest pose uncoils while blue straight cable with helical rest pose coils up.",
                category: "Newton Cable Scenes", mode: "serial", short: "Uncoiling helix & coiling straight cable"
            ),
            desc
        )
    }

    // MARK: - 3. Cable Bundle Hysteresis (example_cable_bundle_hysteresis.py)

    private static func makeBundleHysteresis() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_bundle_hysteresis", substeps: 2, iterations: 8,
            eye: SIMD3(1.1, -1.6, 0.9), target: SIMD3(0.9, 0.0, 0.12)
        )
        let nSeg = 28
        let segLen = 0.064
        let radius = 0.014
        let mat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 3e6, poissonsRatio: 0.3,
            stretchDamping: 0.5, bendDamping: 0.01,
            dahlEpsMax: 0.06, dahlTau: 1.2
        )
        // Hexagonal bundle of 7 cables draped across staggered S-bend obstacle bars
        let offsets: [SIMD2<Double>] = [
            SIMD2(0, 0),
            SIMD2(1, 0), SIMD2(-1, 0),
            SIMD2(0.5, 0.866), SIMD2(-0.5, 0.866),
            SIMD2(0.5, -0.866), SIMD2(-0.5, -0.866),
        ]
        let spacing = radius * 2.4
        let colors: [SIMD3<Double>] = [
            SIMD3(0.95, 0.32, 0.20), SIMD3(0.20, 0.62, 0.95), SIMD3(0.24, 0.78, 0.48),
            SIMD3(0.95, 0.75, 0.18), SIMD3(0.68, 0.35, 0.92), SIMD3(0.18, 0.80, 0.82), SIMD3(0.94, 0.45, 0.72),
        ]
        for (c, off) in offsets.enumerated() {
            let pts = (0...nSeg).map { i in
                SIMD3<Double>(Double(i) * segLen, off.x * spacing, 0.38 + off.y * spacing)
            }
            let cable = desc.addCable(
                name: "bundle_\(c)", points: pts, inextensible: false, pinStart: true,
                radius: radius, density: 1000, material: mat, friction: 0.5
            )
            addVisuals(to: &desc, cable: cable, radius: radius, points: pts, color: colors[c])
        }
        // Static horizontal obstacle cylinders below the bundle to bend it into an S-wave
        let bars: [(Double, Double)] = [(0.55, 0.22), (1.15, 0.14)]
        for (idx, bar) in bars.enumerated() {
            let pose = ScenePose(
                position: SIMD3(bar.0, 0, bar.1),
                rotation: simd_quatd(angle: .pi * 0.5, axis: SIMD3(1, 0, 0))
            )
            var s = SceneDescription.Shape(name: "bar_\(idx)", body: nil, pose: pose, geometry: .capsule(radius: 0.04, halfLength: 0.35))
            s.material.friction = 0.4
            desc.shapes.append(s)
            desc.visuals.append(SceneDescription.Visual(name: "bar_vis_\(idx)", body: nil, pose: pose, geometry: .shape(.capsule(radius: 0.04, halfLength: 0.35)), color: SIMD3(0.55, 0.58, 0.64)))
        }
        return (
            GalleryCard(
                name: "cable_bundle_hysteresis", title: "Cable Bundle Hysteresis",
                about: "7-cable hexagonal bundle with Dahl plastic bending hysteresis draping over obstacle cylinders.",
                category: "Newton Cable Scenes", mode: "serial", short: "7-cable bundle with Dahl hysteresis"
            ),
            desc
        )
    }

    // MARK: - 4. Cable Y-Junction (example_cable_y_junction.py)

    private static func makeYJunction() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_y_junction", substeps: 2, iterations: 12,
            eye: SIMD3(1.1, -1.3, 1.3), target: SIMD3(0.0, 0.0, 0.75)
        )
        let nPerBranch = 18
        let segLen = 0.035
        let radius = 0.012
        let z0 = 1.20
        let mat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 8e6, poissonsRatio: 0.3,
            stretchDamping: 2.0, bendDamping: 0.02
        )
        // Branch 0 (pinned at tip, leading into junction at origin)
        let branch0Pts = (0...nPerBranch).map { i in
            SIMD3<Double>(-Double(nPerBranch - i) * segLen, 0, z0)
        }
        let trunk = desc.addCable(
            name: "y_trunk", points: branch0Pts, inextensible: false, pinStart: true,
            radius: radius, density: 1000, material: mat, friction: 0.6
        )
        addVisuals(to: &desc, cable: trunk, radius: radius, points: branch0Pts, color: SIMD3(0.92, 0.42, 0.16))

        let junctionBody = trunk.bodyIndices.last!
        let junctionShape = desc.shapes.count - 1

        // Two child branches at +60 deg and -60 deg attached directly to junctionBody
        let branchAngles: [(Double, SIMD3<Double>)] = [
            (.pi / 3.0, SIMD3(0.18, 0.62, 0.94)),
            (-.pi / 3.0, SIMD3(0.22, 0.78, 0.48)),
        ]
        for (bIdx, (ang, col)) in branchAngles.enumerated() {
            let dir = SIMD3<Double>(cos(ang), sin(ang), 0)
            let pts = (0...nPerBranch).map { i in
                SIMD3<Double>(0, 0, z0) + (Double(i) * segLen) * dir
            }
            let firstShapeBefore = desc.shapes.count
            let sub = desc.addCable(
                name: "y_branch_\(bIdx)", points: pts, inextensible: false, pinStart: false,
                radius: radius, density: 1000, material: mat, friction: 0.6
            )
            // Replace the branch's free root joint with a cable joint parented to junctionBody
            let rootJIdx = sub.jointIndices[0]
            let frames = SceneDescription.parallelTransportFrames(points: pts, closed: false)
            let trunkFrames = SceneDescription.parallelTransportFrames(points: branch0Pts, closed: false)
            let qRel = (trunkFrames.last!.inverse * frames[0]).normalized
            var j = SceneDescription.Joint(
                name: "y_split_\(bIdx)",
                kind: .cable(linear: 3, angular: 3),
                parent: junctionBody,
                child: sub.bodyIndices[0],
                parentFrame: ScenePose(position: SIMD3(0, 0, 0.5 * segLen)),
                childFrame: ScenePose(position: SIMD3(0, 0, -0.5 * segLen))
            )
            j.position = [0, 0, 0, qRel.imag.x, qRel.imag.y, qRel.imag.z, qRel.real]
            j.restPosition = j.position
            let invL = 1.0 / segLen
            let keLin = [mat.shearRigidity * invL, mat.shearRigidity * invL, mat.stretchRigidity * invL]
            let kdLin = [mat.shearDamping * invL, mat.shearDamping * invL, mat.stretchDamping * invL]
            let keAng = [mat.bendRigidity * invL, mat.bendRigidity * invL, mat.twistRigidity * invL]
            let kdAng = [mat.bendDamping * invL, mat.bendDamping * invL, mat.twistDamping * invL]
            for k in 0..<3 {
                j.dofs[k].passiveStiffness = keLin[k]; j.dofs[k].passiveDamping = kdLin[k]
                j.dofs[3 + k].passiveStiffness = keAng[k]; j.dofs[3 + k].passiveDamping = kdAng[k]
            }
            desc.joints[rootJIdx] = j
            desc.excludedShapePairs.append(SceneDescription.ShapePair(junctionShape, firstShapeBefore))
            addVisuals(to: &desc, cable: sub, radius: radius, points: pts, color: col)
        }

        return (
            GalleryCard(
                name: "cable_y_junction", title: "Cable Y-Junction",
                about: "Branched 3-way Y-junction cable pinned at one tip, demonstrating tree branching in O(N) ABA.",
                category: "Newton Cable Scenes", mode: "serial", short: "Branched 3-way Y-junction cable"
            ),
            desc
        )
    }

    // MARK: - 5. Cable Twist (example_cable_twist.py)

    private static func makeCableTwist() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_twist", substeps: 2, iterations: 8,
            eye: SIMD3(1.0, -2.0, 0.9), target: SIMD3(1.0, 0.0, 0.25)
        )
        let nSeg = 36
        let segLen = 0.05
        let radius = 0.015
        let mat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 3e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.02, twistDamping: 0.05
        )
        let twists: [(Double, Double, SIMD3<Double>)] = [
            (-0.35, 1.0 * .pi, SIMD3(0.20, 0.65, 0.95)),
            (0.0, 2.0 * .pi, SIMD3(0.95, 0.55, 0.15)),
            (0.35, 3.0 * .pi, SIMD3(0.88, 0.22, 0.35)),
        ]
        for (idx, cfg) in twists.enumerated() {
            let pts = (0...nSeg).map { i in SIMD3<Double>(Double(i) * segLen, cfg.0, 0.45) }
            let cable = desc.addCable(
                name: "twist_\(idx)", points: pts, inextensible: false, pinStart: true,
                radius: radius, density: 1000, material: mat, friction: 0.5
            )
            applyTwistRest(to: &desc, cable: cable, totalTwistRad: cfg.1)
            addVisuals(to: &desc, cable: cable, radius: radius, points: pts, color: cfg.2)
        }
        return (
            GalleryCard(
                name: "cable_twist", title: "Cable Twist",
                about: "Three parallel cables with 1, 2.5, and 4 full turns of stored axial twist unwinding and writhing.",
                category: "Newton Cable Scenes", mode: "serial", short: "Three cables with increasing axial twist"
            ),
            desc
        )
    }

    // MARK: - 6. Cable Plectoneme (example_cable_plectoneme.py)

    private static func makePlectoneme() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_plectoneme", substeps: 2, iterations: 8, propagation: false,
            eye: SIMD3(0.0, -1.6, 0.8), target: SIMD3(0.0, 0.0, 0.35)
        )
        let nSeg = 16
        let radius = 0.014
        let span = 1.0
        let mat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 4e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.015, twistDamping: 0.04
        )
        // Gentle slack arch between two pinned ends with stored twist -> buckles into a plectoneme!
        let pts = (0...nSeg).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(nSeg)
            let x = (t - 0.5) * span
            let z = 0.45 + 0.14 * sin(.pi * t)
            let y = 0.02 * sin(2.0 * .pi * t)
            return SIMD3(x, y, z)
        }
        let cable = desc.addCable(
            name: "plectoneme", points: pts, restStraight: true,
            inextensible: false, pinStart: true, radius: radius, density: 1000, material: mat, friction: 0.4
        )
        applyTwistRest(to: &desc, cable: cable, totalTwistRad: 4.0 * .pi)
        // Pin the far tip to the world via a loop-closing fixed joint
        let tipBody = cable.bodyIndices.last!
        let frames = SceneDescription.parallelTransportFrames(points: pts, closed: false)
        let tipPose = ScenePose(position: 0.5 * (pts[nSeg - 1] + pts[nSeg]), rotation: frames.last!)
        var tipPin = SceneDescription.Joint.fixed("plectoneme_tip_pin", parent: nil, child: tipBody, parentFrame: tipPose)
        tipPin.isLoopClosure = true
        desc.joints.append(tipPin)
        addVisuals(to: &desc, cable: cable, radius: radius, points: pts, color: SIMD3(0.85, 0.28, 0.65))

        return (
            GalleryCard(
                name: "cable_plectoneme", title: "Cable Plectoneme",
                about: "Slack cable pinned at both ends with 6 turns of stored twist buckling into a self-contacting plectoneme.",
                category: "Newton Cable Scenes", mode: "serial", short: "Twisted cable buckling into a plectoneme"
            ),
            desc
        )
    }

    // MARK: - 7. Cross-Slide Closed Loop (example_cable_cross_slide_table.py)

    private static func makeCrossSlideLoop() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_cross_slide_table", substeps: 2, iterations: 8, propagation: false,
            eye: SIMD3(0.0, -1.6, 1.2), target: SIMD3(0.0, 0.0, 0.15)
        )
        let nSeg = 16
        let radius = 0.014
        let loopR = 0.42
        let z0 = 0.20
        let mat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 4e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.006, twistDamping: 0.006
        )
        let pts = (0..<nSeg).map { i -> SIMD3<Double> in
            let a = 2.0 * .pi * Double(i) / Double(nSeg)
            return SIMD3(loopR * cos(a), loopR * sin(a), z0)
        }
        let cable = desc.addCable(
            name: "loop", points: pts, restStraight: false, closed: true,
            inextensible: false, pinStart: false, radius: radius, density: 1000, material: mat, friction: 0.5
        )
        addVisuals(to: &desc, cable: cable, radius: radius, points: pts, closed: true, color: SIMD3(0.95, 0.62, 0.15))

        // 4 corner pulley posts inside the loop
        let postR = 0.06
        let postOff = 0.24
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                let pose = ScenePose(position: SIMD3(sx * postOff, sy * postOff, 0.18))
                var s = SceneDescription.Shape(name: "post_\(sx)_\(sy)", body: nil, pose: pose, geometry: .capsule(radius: postR, halfLength: 0.16))
                s.material.friction = 0.3
                desc.shapes.append(s)
                desc.visuals.append(SceneDescription.Visual(name: "post_vis_\(sx)_\(sy)", body: nil, pose: pose, geometry: .shape(.capsule(radius: postR, halfLength: 0.16)), color: SIMD3(0.22, 0.48, 0.85)))
            }
        }
        return (
            GalleryCard(
                name: "cable_cross_slide_table", title: "Closed Loop & Pulley Guides",
                about: "Closed 6-DOF cable loop wrapped around 4 pulley guide posts on a table.",
                category: "Newton Cable Scenes", mode: "serial", short: "Closed elastic cable loop around 4 posts"
            ),
            desc
        )
    }

    // MARK: - 8. Bend Stiffness Sweep (example_cable_bend_stiffness.py)

    private static func makeBendStiffness() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_bend_stiffness", substeps: 2, iterations: 8,
            eye: SIMD3(0.6, -1.7, 1.1), target: SIMD3(0.5, 0.0, 0.7)
        )
        let nSeg = 20
        let segLen = 0.05
        let radius = 0.014
        let moduli: [(Double, SIMD3<Double>)] = [
            (2e5, SIMD3(0.95, 0.25, 0.22)),
            (1e6, SIMD3(0.95, 0.58, 0.15)),
            (5e6, SIMD3(0.90, 0.82, 0.18)),
            (2.5e7, SIMD3(0.24, 0.78, 0.48)),
            (1.2e8, SIMD3(0.18, 0.58, 0.95)),
        ]
        for (idx, item) in moduli.enumerated() {
            let y = (Double(idx) - 2.0) * 0.16
            let pts = (0...nSeg).map { i in SIMD3<Double>(Double(i) * segLen, y, 1.1) }
            let mat = SceneDescription.CableMaterial.elastic(
                radius: radius, youngsModulus: item.0, poissonsRatio: 0.3,
                stretchDamping: 0.5, bendDamping: 0.005
            )
            let cable = desc.addCable(
                name: "beam_\(idx)", points: pts, inextensible: false, pinStart: true,
                radius: radius, density: 1000, material: mat
            )
            addVisuals(to: &desc, cable: cable, radius: radius, points: pts, color: item.1)
        }
        return (
            GalleryCard(
                name: "cable_bend_stiffness", title: "Bend Stiffness Sweep",
                about: "Five cantilevers spanning Young's modulus from 2e5 Pa (red) to 1.2e8 Pa (blue) drooping under gravity.",
                category: "Rod Physics & Validation", mode: "serial", short: "5 cantilevers across 600x stiffness range"
            ),
            desc
        )
    }

    // MARK: - 9. Dahl Hysteresis Comparison (example_cable_dahl_hysteresis.py)

    private static func makeDahlHysteresis() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_dahl_hysteresis", substeps: 2, iterations: 8,
            eye: SIMD3(0.6, -1.5, 1.0), target: SIMD3(0.5, 0.0, 0.65)
        )
        let nSeg = 20
        let segLen = 0.05
        let radius = 0.015
        let elasticMat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 1.5e6, poissonsRatio: 0.3,
            stretchDamping: 0.5, bendDamping: 0.002
        )
        let dahlMat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 1.5e6, poissonsRatio: 0.3,
            stretchDamping: 0.5, bendDamping: 0.002,
            dahlEpsMax: 0.05, dahlTau: 1.5
        )
        let ptsBlue = (0...nSeg).map { i in SIMD3<Double>(Double(i) * segLen, -0.15, 1.05) }
        let blue = desc.addCable(
            name: "elastic_ref", points: ptsBlue, inextensible: false, pinStart: true,
            radius: radius, density: 1000, material: elasticMat
        )
        addVisuals(to: &desc, cable: blue, radius: radius, points: ptsBlue, color: SIMD3(0.18, 0.60, 0.95))

        let ptsOrange = (0...nSeg).map { i in SIMD3<Double>(Double(i) * segLen, 0.15, 1.05) }
        let orange = desc.addCable(
            name: "dahl_plastic", points: ptsOrange, inextensible: false, pinStart: true,
            radius: radius, density: 1000, material: dahlMat
        )
        addVisuals(to: &desc, cable: orange, radius: radius, points: ptsOrange, color: SIMD3(0.95, 0.40, 0.14))

        return (
            GalleryCard(
                name: "cable_dahl_hysteresis", title: "Dahl Hysteresis Comparison",
                about: "Purely elastic cantilever (blue) oscillating freely vs. Dahl hysteretic cantilever (orange) dissipating energy with plastic memory.",
                category: "Rod Physics & Validation", mode: "serial", short: "Elastic vs. Dahl plastic hysteresis"
            ),
            desc
        )
    }

    // MARK: - 10. Michell Ring Buckling (example_cable_michell_threshold.py)

    private static func makeMichellThreshold() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_michell_threshold", substeps: 2, iterations: 8, propagation: false,
            eye: SIMD3(0.0, -2.0, 1.3), target: SIMD3(0.0, 0.0, 0.35)
        )
        desc.gravity = SIMD3(0, 0, -0.5) // light gravity so rings float & writhe visibly
        let nSeg = 16
        let radius = 0.014
        let ringR = 0.30
        // Left ring: subcritical twist (stays planar). Right ring: supercritical twist (buckles out of plane into figure-8!).
        let configs: [(Double, Double, Double, SIMD3<Double>)] = [
            (-0.55, 0.5, 1.5 * .pi, SIMD3(0.20, 0.65, 0.95)),  // subcritical GJ/EI
            (0.55, 2.2, 3.0 * .pi, SIMD3(0.95, 0.35, 0.18)),   // supercritical GJ/EI -> Michell writhe!
        ]
        for (idx, cfg) in configs.enumerated() {
            let pts = (0..<nSeg).map { i -> SIMD3<Double> in
                let a = 2.0 * .pi * Double(i) / Double(nSeg)
                let zPerturb = idx == 1 ? 0.008 * sin(2.0 * a) : 0.0
                return SIMD3(cfg.0 + ringR * cos(a), ringR * sin(a), 0.55 + zPerturb)
            }
            let ei = 0.04
            let mat = SceneDescription.CableMaterial(
                stretchRigidity: 2e4, bendRigidity: ei, twistRigidity: ei * cfg.1,
                stretchDamping: 0.5, bendDamping: 0.001, twistDamping: 0.001
            )
            let cable = desc.addCable(
                name: "ring_\(idx)", points: pts, restStraight: false, closed: true,
                inextensible: false, pinStart: false, radius: radius, density: 1000, material: mat
            )
            applyTwistRest(to: &desc, cable: cable, totalTwistRad: cfg.2)
            addVisuals(to: &desc, cable: cable, radius: radius, points: pts, closed: true, color: cfg.3)
        }
        return (
            GalleryCard(
                name: "cable_michell_threshold", title: "Michell Ring Buckling",
                about: "Closed elastic cable rings (6-DOF loop closures): subcritical blue ring stays planar while supercritical orange ring writhes out of plane.",
                category: "Rod Physics & Validation", mode: "serial", short: "Planar vs. supercritical Michell writhe"
            ),
            desc
        )
    }

    // MARK: - 11. Routed Twist Transfer (example_cable_twist_transfer.py)

    private static func makeTwistTransfer() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_twist_transfer", substeps: 2, iterations: 8,
            eye: SIMD3(0.7, -2.0, 1.1), target: SIMD3(0.6, 0.0, 0.55)
        )
        let nSeg = 28
        let radius = 0.014
        let mat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 3e6, poissonsRatio: 0.3,
            stretchDamping: 1.0, bendDamping: 0.02, twistDamping: 0.05
        )
        // 1. Straight cable
        let straightPts = (0...nSeg).map { i in SIMD3<Double>(Double(i) * 0.045, -0.45, 0.70) }
        let c0 = desc.addCable(name: "straight", points: straightPts, inextensible: false, pinStart: true, radius: radius, density: 1000, material: mat)
        applyTwistRest(to: &desc, cable: c0, totalTwistRad: 2.0 * .pi)
        addVisuals(to: &desc, cable: c0, radius: radius, points: straightPts, color: SIMD3(0.20, 0.65, 0.95))

        // 2. V-kink cable
        let vPts = (0...nSeg).map { i -> SIMD3<Double> in
            let t = Double(i) / Double(nSeg)
            let x = t * 1.2
            let z = 0.70 + (t < 0.5 ? t * 0.45 : (1.0 - t) * 0.45)
            return SIMD3(x, 0.0, z)
        }
        let c1 = desc.addCable(name: "v_kink", points: vPts, inextensible: false, pinStart: true, radius: radius, density: 1000, material: mat)
        applyTwistRest(to: &desc, cable: c1, totalTwistRad: 2.0 * .pi)
        addVisuals(to: &desc, cable: c1, radius: radius, points: vPts, color: SIMD3(0.95, 0.55, 0.15))

        // 3. Semicircular arc cable
        let arcPts = (0...nSeg).map { i -> SIMD3<Double> in
            let a = .pi * Double(i) / Double(nSeg)
            return SIMD3(0.6 - 0.55 * cos(a), 0.45, 0.55 + 0.40 * sin(a))
        }
        let c2 = desc.addCable(name: "semicircle", points: arcPts, inextensible: false, pinStart: true, radius: radius, density: 1000, material: mat)
        applyTwistRest(to: &desc, cable: c2, totalTwistRad: 2.0 * .pi)
        addVisuals(to: &desc, cable: c2, radius: radius, points: arcPts, color: SIMD3(0.22, 0.78, 0.48))

        return (
            GalleryCard(
                name: "cable_twist_transfer", title: "Routed Twist Transfer",
                about: "Straight (blue), V-kink (orange), and semicircular arc (green) cables comparing twist propagation across routed paths.",
                category: "Rod Physics & Validation", mode: "serial", short: "Straight, V-kink, and arc twist routing"
            ),
            desc
        )
    }

    // MARK: - 12. Inextensible Cable Whip (3-DOF carried momenta)

    private static func makeInextensibleWhip() -> (GalleryCard, SceneDescription) {
        var desc = baseScene(
            name: "cable_inextensible_whip", substeps: 2, iterations: 8,
            eye: SIMD3(0.8, -1.8, 1.3), target: SIMD3(0.5, 0.0, 0.9)
        )
        let nSeg = 28
        let segLen = 0.05
        let radius = 0.012
        let mat = SceneDescription.CableMaterial.elastic(
            radius: radius, youngsModulus: 4e6, poissonsRatio: 0.3,
            bendDamping: 0.002, twistDamping: 0.002
        )
        let pts = (0...nSeg).map { i in SIMD3<Double>(Double(i) * segLen, 0, 1.65) }
        let cable = desc.addCable(
            name: "inext_whip", points: pts, inextensible: true, pinStart: true,
            radius: radius, density: 1000, material: mat
        )
        addVisuals(to: &desc, cable: cable, radius: radius, points: pts, color: SIMD3(0.18, 0.80, 0.82))

        return (
            GalleryCard(
                name: "cable_inextensible_whip", title: "Inextensible Cable Whip",
                about: "28-segment 3-DOF inextensible rod chain swinging as a whip with exact carried body momenta and O(N) Joseph-form ABA.",
                category: "Rod Physics & Validation", mode: "serial", short: "28-segment 3-DOF inextensible rod whip"
            ),
            desc
        )
    }

    // MARK: - Round-trip & Optional Gallery Export

    func testCableGalleryExportAndRoundTrip() throws {
        let baseScenes: [(GalleryCard, SceneDescription, JSONValue?)] = [
            Self.makeCablePile(),
            Self.makeInitialRestPose(),
            Self.makeBundleHysteresis(),
            Self.makeYJunction(),
            Self.makeCableTwist(),
            Self.makePlectoneme(),
            Self.makeCrossSlideLoop(),
            Self.makeBendStiffness(),
            Self.makeDahlHysteresis(),
            Self.makeMichellThreshold(),
            Self.makeTwistTransfer(),
            Self.makeInextensibleWhip(),
        ].map { ($0.0, $0.1, nil) }
        let multiphysics = CableMultiphysicsGallery.allScenes.map { ($0.card, $0.desc, $0.control) }
        let scenes = multiphysics + baseScenes

        let exportPath = ProcessInfo.processInfo.environment["STEEL_EXPORT_CABLE_GALLERY"]
        let rootURL: URL
        if let exportPath, !exportPath.isEmpty {
            rootURL = URL(fileURLWithPath: exportPath, isDirectory: true)
            try? FileManager.default.removeItem(at: rootURL)
            try FileManager.default.createDirectory(at: rootURL, withIntermediateDirectories: true)
        } else {
            rootURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("steel-cable-gallery-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: rootURL, withIntermediateDirectories: true)
        }
        defer {
            if exportPath == nil || exportPath!.isEmpty {
                try? FileManager.default.removeItem(at: rootURL)
            }
        }

        var cards: [GalleryCard] = []
        for (card, desc, control) in scenes {
            let folder = rootURL.appendingPathComponent(card.name, isDirectory: true)
            try SceneFolderWriter.write(desc, to: folder, control: control)
            let loaded = try SteelScene.load(from: folder)
            let compiled = try SceneCompiler.compile(loaded)
            XCTAssertGreaterThan(compiled.model.bodyCount, 0, "\(card.name) compiled with no bodies")
            cards.append(card)
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let indexData = try encoder.encode(cards)
        try indexData.write(to: rootURL.appendingPathComponent("index.json"))
    }
}
