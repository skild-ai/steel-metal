import Foundation
import simd
import SteelScene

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
            let target = scene.joints[j].position?.first ?? 0
            switch e.name {
            case "position":
                scene.joints[j].dofs[0].drive = .init(
                    stiffness: try a.number("kp") ?? 1, damping: try a.number("kv") ?? 0,
                    targetPosition: target, maxForce: bound)
                scene.actuators.append(.init(name: name, joint: j, kind: .position, gear: gear, controlRange: range))
            case "velocity":
                scene.joints[j].dofs[0].drive = .init(stiffness: 0, damping: try a.number("kv") ?? 1, maxForce: bound)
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
            guard e.name == "connect" || e.name == "weld" else {
                report.ignore(path, nil, "<\(e.name)> equality constraints have no counterpart (joint, tendon, flex)")
                continue
            }
            if try a.bool("active") == false {
                report.ignore(path, "active", "inactive equality constraint skipped")
                continue
            }
            guard let name1 = a.string("body1") else {
                report.ignore(path, nil, "only body1/body2 equality constraints are read (site-based ones are not)")
                continue
            }
            guard let b1 = bodyOfName[name1] else {
                throw AssetImportError.structure(file: file, element: path, reason: "body \(name1) does not exist")
            }
            var b2: Int?
            if let name2 = a.string("body2"), name2 != "world" {
                guard let index = bodyOfName[name2] else {
                    throw AssetImportError.structure(file: file, element: path, reason: "body \(name2) does not exist")
                }
                b2 = index
            }
            for key in a.unknown([
                "name", "class", "body1", "body2", "anchor", "relpose", "active", "solref", "solimp", "torquescale",
            ]) {
                report.ignore(path, key, "equality attribute not read")
            }
            if a.values["relpose"] != nil {
                report.convert(path, "relpose", "welded at the reference configuration, relpose not applied")
            }
            // The closure's child must be a body; with the world as body2 the roles swap.
            let anchor = try a.vector("anchor") ?? .zero
            let w1 = worldPose[b1] ?? .identity
            let anchorWorld = w1 * ScenePose(position: anchor)
            let (parent, child): (Int?, Int) = b2.map { (b1, $0) } ?? (nil, b1)
            let parentFrame = parent.map { (worldPose[$0] ?? .identity).inverse * anchorWorld } ?? anchorWorld
            let childFrame = (worldPose[child] ?? .identity).inverse * anchorWorld
            var joint = SceneDescription.Joint(
                name: a.string("name") ?? "\(e.name)_\(name1)",
                kind: e.name == "connect" ? .ball : .fixed,
                parent: parent, child: child, parentFrame: parentFrame, childFrame: childFrame)
            joint.isLoopClosure = true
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
