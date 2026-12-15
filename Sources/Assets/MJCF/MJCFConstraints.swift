// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Scene

extension MJCFBuilder {
    // MARK: actuators

    mutating func readActuators() throws {
        guard let section = MJCFIncludes.merged(root, "actuator") else { return }
        var drivenBy: [Int: String] = [:]
        for e in section.children {
            let path = "actuator/\(e.label)"
            let a = try attributes(e, childclass: nil, path: path)
            guard ["motor", "position", "velocity"].contains(e.name) else {
                report.ignore(
                    path, nil, "<\(e.name)> actuators are not read (general, muscle, cylinder, adhesion, ...)")
                continue
            }
            guard let jointName = a.string("joint") else {
                report.ignore(
                    path, nil, "only joint transmissions are read (tendon, site and body transmissions are not)")
                continue
            }
            guard let j = jointOfName[jointName] else {
                throw AssetImportError.structure(file: file, element: path, reason: "joint \(jointName) does not exist")
            }
            let kind = scene.joints[j].kind
            guard kind == .revolute || kind == .prismatic else {
                report.ignore(path, nil, "actuator on a \(kind.name) joint; drives act on hinge and slide joints only")
                continue
            }
            let known: Set<String> = [
                "name", "class", "joint", "kp", "kv", "gear", "ctrlrange", "ctrllimited", "forcerange", "forcelimited",
            ]
            for key in a.unknown(known) { report.ignore(path, key, "actuator attribute not read") }
            let ctrl = try a.numbers("ctrlrange", count: 2)
            let ctrlLimited = try a.bool("ctrllimited") ?? (compiler.autoLimits ? ctrl != nil : false)
            let range = ctrlLimited ? ctrl.map { $0[0]...$0[1] } : nil
            let force = try a.numbers("forcerange", count: 2)
            let forceLimited = try a.bool("forcelimited") ?? (compiler.autoLimits ? force != nil : false)
            let bound = forceLimited ? force.map { max(abs($0[0]), abs($0[1])) } : nil
            let gear = try a.leading("gear", count: 1)?[0] ?? 1
            let name = a.string("name") ?? "\(e.name)_\(jointName)"
            if let previous = drivenBy[j] {
                report.convert(
                    path, nil, "joint \(jointName) is also driven by \(previous); this actuator's gains replace those")
            }
            // Targets are in joint units. Gear scales both the sensed motion and
            // the returned force, but an actuator force limit passes through it once.
            let gainScale = gear * gear
            let jointBound = gear == 0 ? nil : bound.map { abs(gear) * $0 }
            let target = scene.joints[j].position?.first ?? 0
            switch e.name {
            case "position":
                scene.joints[j].dofs[0].drive = .init(
                    stiffness: (try a.number("kp") ?? 1) * gainScale, damping: (try a.number("kv") ?? 0) * gainScale,
                    targetPosition: target, maxForce: jointBound)
                // Position ctrlrange is in actuator units (gear * absolute qpos); shift by gear * ref
                // so controlRange / gear aligns with Steel's reference-relative joint limits and targets.
                let ref = jointReference[j] ?? 0
                let shiftedRange = range.map { ($0.lowerBound - gear * ref)...($0.upperBound - gear * ref) }
                scene.actuators.append(.init(name: name, joint: j, kind: .position, gear: gear, controlRange: shiftedRange))
            case "velocity":
                scene.joints[j].dofs[0].drive = .init(
                    stiffness: 0, damping: (try a.number("kv") ?? 1) * gainScale, maxForce: jointBound)
                scene.actuators.append(.init(name: name, joint: j, kind: .velocity, gear: gear, controlRange: range))
            default:
                if bound != nil {
                    report.ignore(path, "forcerange", "motor force range: clamp the command in the controller")
                }
                scene.actuators.append(.init(name: name, joint: j, kind: .force, gear: gear, controlRange: range))
            }
            drivenBy[j] = name
        }
    }

    // MARK: equality constraints

    mutating func readEqualities() throws {
        guard let section = MJCFIncludes.merged(root, "equality") else { return }
        for e in section.children {
            let path = "equality/\(e.label)"
            let a = try attributes(e, childclass: nil, path: path)
            let enabled = try a.bool("active") ?? true
            let row = scene.importedEqualities.count
            scene.importedEqualities.append(.init(hasProjection: false, enabled: enabled))
            if e.name == "joint" {
                guard let first = a.string("joint1"), let second = a.string("joint2") else {
                    report.ignore(path, nil, "a Newton mimic requires two scalar joint endpoints")
                    continue
                }
                guard let follower = jointOfName[first], let leader = jointOfName[second], follower != leader else {
                    throw AssetImportError.structure(file: file, element: path, reason: "joint equality requires two distinct existing joints")
                }
                guard [follower, leader].allSatisfy({ scene.joints[$0].kind.dofCount == 1 }) else {
                    report.ignore(path, nil, "Newton cannot convert this multi-DOF joint equality to a scalar mimic")
                    continue
                }
                var coef = [0.0, 1.0, 0.0, 0.0, 0.0]
                for (k, value) in (try a.numbers("polycoef") ?? []).prefix(5).enumerated() { coef[k] = value }
                if coef.dropFirst(2).contains(where: { $0 != 0 }) {
                    report.convert(path, "polycoef", "Newton's mimic retains the constant and linear terms")
                }
                scene.importedEqualities[row] = .init(hasProjection: true, enabled: enabled)
                scene.mimicConstraints.append(.init(follower: follower, leader: leader, offset: coef[0], scale: coef[1], enabled: enabled))
                for key in a.unknown(["name", "class", "joint1", "joint2", "polycoef", "active", "solref", "solimp"]) {
                    report.ignore(path, key, "equality attribute not read")
                }
                continue
            }
            guard e.name == "connect" || e.name == "weld" else {
                report.ignore(path, nil, "<\(e.name)> equality rows cannot be converted by Newton Steel")
                continue
            }
            let b1: Int?, b2: Int?, anchorPoint: SIMD3<Double>
            var siteFrames: (first: ScenePose, second: ScenePose)?
            if let name = a.string("body1") {
                func endpoint(_ name: String?) throws -> Int? {
                    guard let name, name != "world" && name != "worldbody" else { return nil }
                    guard let index = bodyOfName[name] else {
                        throw AssetImportError.structure(file: file, element: path, reason: "body \(name) does not exist")
                    }
                    return index
                }
                b1 = try endpoint(name)
                b2 = try endpoint(a.string("body2"))
                anchorPoint = try a.vector("anchor") ?? .zero
            } else if let s1 = a.string("site1"), let s2 = a.string("site2") {
                guard let first = equalitySites[s1], let second = equalitySites[s2] else {
                    throw AssetImportError.structure(file: file, element: path, reason: "equality refers to an unknown site")
                }
                (b1, b2) = (first.body, second.body)
                anchorPoint = .zero
                siteFrames = (first.pose, second.pose)
            } else {
                report.ignore(path, nil, "a closure needs a body or two named sites")
                continue
            }
            for key in a.unknown([
                "name", "class", "body1", "body2", "site1", "site2", "anchor", "relpose", "active", "solref", "solimp", "torquescale",
            ]) {
                report.ignore(path, key, "equality attribute not read")
            }
            // MuJoCo places CONNECT anchors in body1 and WELD anchors in body2 (or the world).
            let anchor = ScenePose(position: anchorPoint)
            let w1 = b1.flatMap { worldPose[$0] } ?? .identity, w2 = b2.flatMap { worldPose[$0] } ?? .identity
            let parent = b2 == nil ? nil : b1
            guard let child = b2 ?? b1, parent != child else {
                throw AssetImportError.structure(file: file, element: path, reason: "a closure requires distinct endpoints, including at least one body")
            }
            let parentFrame: ScenePose, childFrame: ScenePose
            if let sites = siteFrames {
                let f1 = e.name == "connect" ? ScenePose(position: sites.first.position) : sites.first
                let f2 = e.name == "connect" ? ScenePose(position: sites.second.position) : sites.second
                (parentFrame, childFrame) = b2 == nil ? (f2, f1) : (f1, f2)
            } else if e.name == "weld", let r = try a.numbers("relpose", count: 7), r[3...].contains(where: { $0 != 0 }) {
                let relative = ScenePose(position: SIMD3(r[0], r[1], r[2]),
                    rotation: simd_quatd(ix: r[4], iy: r[5], iz: r[6], r: r[3]).normalized)
                // relpose is the target pose of body2 in body1's frame (X_1 * relative == X_2),
                // and anchor is in body2's frame (or world when body2 is omitted).
                let frame1 = relative * anchor
                (parentFrame, childFrame) = b2 == nil ? (anchor, frame1) : (frame1, anchor)
            } else {
                let worldFrame = (e.name == "weld" ? w2 : w1) * anchor
                let parentLocal = parent.map { (worldPose[$0] ?? .identity).inverse * worldFrame } ?? worldFrame
                let childLocal = (worldPose[child] ?? .identity).inverse * worldFrame
                parentFrame = e.name == "connect" ? ScenePose(position: parentLocal.position) : parentLocal
                childFrame = e.name == "connect" ? ScenePose(position: childLocal.position) : childLocal
            }
            let pointWeld = try a.number("torquescale") == 0
            var joint = SceneDescription.Joint(
                name: a.string("name") ?? "\(e.name)_\(scene.bodies[child].name)",
                kind: e.name == "connect" || pointWeld ? .ball : .fixed,
                parent: parent, child: child, parentFrame: parentFrame, childFrame: childFrame)
            joint.isLoopClosure = true
            joint.loopEnabled = enabled
            scene.importedEqualities[row] = .init(hasProjection: true, enabled: enabled)
            scene.joints.append(joint)
        }
    }

    // MARK: contact

    mutating func readContact() throws {
        guard let section = MJCFIncludes.merged(root, "contact") else { return }
        for e in section.children {
            let path = "contact/\(e.label)"
            guard e.name == "exclude" else {
                report.ignore(path, nil, "<\(e.name)> explicit contact pairs are not read")
                continue
            }
            guard let n1 = e.attributes["body1"], let n2 = e.attributes["body2"] else {
                throw AssetImportError.missingAttribute(file: file, element: path, attribute: "body1")
            }
            guard let b1 = bodyOfName[n1], let b2 = bodyOfName[n2] else {
                throw AssetImportError.structure(
                    file: file, element: path, reason: "body \(bodyOfName[n1] == nil ? n1 : n2) does not exist")
            }
            for x in shapesOfBody[b1] ?? [] {
                for y in shapesOfBody[b2] ?? [] where x != y {
                    scene.excludedShapePairs.append(.init(x, y))
                }
            }
        }
    }
}
