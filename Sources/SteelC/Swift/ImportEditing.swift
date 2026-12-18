// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Links and shapes added through the C API to a model loaded from a file (for example a free box
// next to an imported arm) become part of its SceneDescription, so the one compile path stays.
import CSteel
import Foundation
import simd
import Scene
import Solver

extension SteelImportedModel {
    /// A new tree of links: the C link descriptor as a description body and joint. Returns the
    /// link's index within its articulation.
    func addLink(_ link: steel_link_desc, startsArticulation: Bool) throws -> Int32 {
        if startsArticulation { addedArticulation = [] }
        let index = Int32(addedArticulation.count)
        guard link.parent >= -1, link.parent < index, index == 0 || link.joint_type != STEEL_JOINT_FREE else {
            throw SteelCError.invalid(
                "link \(index): parents must precede their children, and a free joint must start its articulation "
                    + "(links added to a loaded model start their own trees)")
        }
        guard link.gravity_scale == 0 || link.gravity_scale == 1 else {
            throw SteelCError.invalid(
                "link \(index): a loaded model takes gravity_scale 0 or 1 (got \(link.gravity_scale))")
        }
        try link.validateAxes()
        let kind: SceneDescription.Joint.Kind
        switch link.joint_type {
        case steel_joint_type(STEEL_JOINT_PRISMATIC): kind = .prismatic
        case steel_joint_type(STEEL_JOINT_REVOLUTE): kind = .revolute
        case steel_joint_type(STEEL_JOINT_FIXED): kind = .fixed
        case steel_joint_type(STEEL_JOINT_FREE): kind = .free
        case steel_joint_type(STEEL_JOINT_BALL): kind = .ball
        case steel_joint_type(STEEL_JOINT_D6): kind = .d6(linear: Int(link.d6_linear), angular: Int(link.d6_angular))
        case steel_joint_type(STEEL_JOINT_CABLE): kind = .cable(linear: Int(link.d6_linear), angular: Int(link.d6_angular))
        default: throw SteelCError.invalid("link \(index): unknown joint type \(link.joint_type)")
        }
        let name = link.name.map { String(cString: $0) } ?? ""
        let jointName = link.joint_name.map { String(cString: $0) } ?? ""
        let body = description.bodies.count
        try edit { d in
            if !name.isEmpty, d.body(named: name) != nil {
                throw SteelCError.invalid("link name \"\(name)\" is used twice")
            }
            if !jointName.isEmpty, d.joint(named: jointName) != nil {
                throw SteelCError.invalid("joint name \"\(jointName)\" is used twice")
            }
            var b = SceneDescription.Body(
                name: name.isEmpty ? "link\(body)" : name, mass: Double(link.mass),
                principalInertia: SIMD3(Double(link.inertia.0), Double(link.inertia.1), Double(link.inertia.2)),
                centerOfMass: SIMD3(Double(link.com.0), Double(link.com.1), Double(link.com.2)))
            b.kinematic = link.kinematic != 0
            b.angularDamping = link.angular_damping < 0 ? nil : Double(link.angular_damping)
            b.linearDamping = Double(link.linear_damping)
            b.maxLinearSpeed = link.max_linear_speed > 0 ? Double(link.max_linear_speed) : nil
            b.maxAngularSpeed = link.max_angular_speed > 0 ? Double(link.max_angular_speed) : nil
            b.maxDepenetrationSpeed = link.max_depenetration_speed > 0 ? Double(link.max_depenetration_speed) : nil
            b.affectedByGravity = link.gravity_scale != 0
            d.bodies.append(b)
            let parent = link.parent < 0 ? nil : addedArticulation[Int(link.parent)]
            var joint = SceneDescription.Joint(
                name: jointName.isEmpty ? "joint\(d.joints.count)" : jointName, kind: kind,
                parent: parent, child: body, parentFrame: Self.pose(link.parent_anchor),
                childFrame: Self.pose(link.child_anchor))
            if kind == .free {
                for k in joint.dofs.indices { joint.dofs[k].armature = Double(link.armature) }
                // The C API places a free root at its parent anchor.
                let p = Self.pose(link.parent_anchor)
                joint.parentFrame = .identity
                joint.position = [
                    p.position.x, p.position.y, p.position.z,
                    p.rotation.imag.x, p.rotation.imag.y, p.rotation.imag.z, p.rotation.real,
                ]
            }
            if kind == .revolute || kind == .prismatic {
                var dof = SceneDescription.Dof(
                    axis: SIMD3(Double(link.axis.0), Double(link.axis.1), Double(link.axis.2)))
                dof.springReference = Double(link.spring_reference)
                dof.friction = Double(link.joint_friction)
                dof.frictionLoadCoefficient = Double(link.joint_friction_load_coefficient)
                dof.armature = Double(link.armature)
                dof.lower = Double(link.limit_lower)
                dof.upper = Double(link.limit_upper)
                dof.velocityLimit = link.velocity_limit.isFinite ? Double(link.velocity_limit) : nil
                dof.passiveStiffness = Double(link.passive_stiffness)
                dof.passiveDamping = Double(link.passive_damping)
                if link.target_ke > 0 || link.target_kd > 0 {
                    dof.drive = .init(
                        stiffness: Double(link.target_ke), damping: Double(link.target_kd),
                        maxForce: link.effort_limit.isFinite ? Double(link.effort_limit) : nil)
                }
                dof.drive?.clampsExplicitEffort = link.clamp_explicit_drive_effort != 0
                joint.dofs = [dof]
            }
            if link.joint_type == STEEL_JOINT_D6 { joint.dofs = link.axes.map(\.sceneDof) }
            if let root = addedArticulation.first,
               let group = d.joints.first(where: { $0.child == root })?.sourceArticulation {
                joint.sourceArticulation = group
            } else {
                joint.sourceArticulation = (d.joints.compactMap(\.sourceArticulation).max() ?? -1) + 1
            }
            d.joints.append(joint)
            if link.shape_type != steel_shape_type(STEEL_SHAPE_NONE) {
                let geometry = try Self.geometry(
                    link.shape_type, size: link.shape_size, vertices: [], what: "link \(index)")
                let mat = try SteelShapeMaterialFields.validate(
                    gap: link.gap, surfaceMargin: link.surface_margin, adhesion: link.adhesion,
                    torsionRadius: link.torsion_radius, torsionalFriction: link.torsional_friction,
                    rollingFriction: link.rolling_friction, contactDimension: link.contact_dimension)
                Self.appendShape(
                    to: &d, body: body, parent: parent, geometry: geometry, pose: .identity,
                    friction: link.friction, restitution: link.restitution, material: mat)
            }
        }
        addedArticulation.append(body)
        return index
    }

    /// A shape on model-wide link `link`, its pose in the link's description (file) frame.
    func addShape(link: Int, _ desc: steel_shape_desc, vertices: [SIMD3<Float>]) throws -> Int32 {
        guard layout.sceneBodyOfSteelBody.indices.contains(link) else {
            throw SteelCError.invalid(
                "shape link \(link) is not one of the model's \(layout.sceneBodyOfSteelBody.count) links")
        }
        guard desc.collision_group == 0 else {
            throw SteelCError.invalid(
                "link \(link): collision groups are not supported on a loaded model (its shapes use their file's groups)"
            )
        }
        let mat = try SteelShapeMaterialFields.validate(
            gap: desc.gap, surfaceMargin: desc.surface_margin, adhesion: desc.adhesion,
            torsionRadius: desc.torsion_radius, torsionalFriction: desc.torsional_friction,
            rollingFriction: desc.rolling_friction, contactDimension: desc.contact_dimension)
        let body = layout.sceneBodyOfSteelBody[link]
        let parent = description.joints.first { !$0.isLoopClosure && $0.child == body }?.parent
        try edit { d in
            let geometry = try Self.geometry(desc.type, size: desc.size, vertices: vertices, what: "link \(link)")
            Self.appendShape(
                to: &d, body: body, parent: parent, geometry: geometry, pose: Self.pose(desc.pose),
                friction: desc.friction, restitution: desc.restitution, material: mat)
        }
        return Int32(shapeLinks.count - 1)
    }

    /// Appends a shape; a link never collides with its parent link (the C API's rule).
    static func appendShape(
        to d: inout SceneDescription, body: Int, parent: Int?, geometry: SceneDescription.Geometry,
        pose: ScenePose, friction: Float, restitution: Float, material: SteelShapeMaterialFields
    ) {
        let index = d.shapes.count
        var shape = SceneDescription.Shape(
            name: "\(d.bodies[body].name)/shape\(index)", body: body, pose: pose, geometry: geometry,
            material: .init(friction: Double(friction), restitution: Double(restitution)))
        material.apply(to: &shape)
        d.shapes.append(shape)
        if let parent {
            for (other, shape) in d.shapes.enumerated() where shape.body == parent {
                d.excludedShapePairs.append(.init(index, other))
            }
        }
    }

    static func geometry(
        _ type: steel_shape_type, size s: (Float, Float, Float), vertices: [SIMD3<Float>],
        what: String
    ) throws -> SceneDescription.Geometry {
        let size = SIMD3<Double>(Double(s.0), Double(s.1), Double(s.2))
        switch type {
        case steel_shape_type(STEEL_SHAPE_PLANE):
            return size.x == 0 && size.y == 0 ? .plane : .rectangularPlane(halfExtents: SIMD2(size.x, size.y))
        case steel_shape_type(STEEL_SHAPE_SPHERE): return .sphere(radius: size.x)
        case steel_shape_type(STEEL_SHAPE_BOX): return .box(halfExtents: size)
        case steel_shape_type(STEEL_SHAPE_CAPSULE): return .capsule(radius: size.x, halfLength: size.y)
        case steel_shape_type(STEEL_SHAPE_CYLINDER): return .cylinder(radius: size.x, halfLength: size.y, barrelRadius: size.z)
        case steel_shape_type(STEEL_SHAPE_CONE): return .cone(radius: size.x, halfLength: size.y)
        case steel_shape_type(STEEL_SHAPE_ELLIPSOID): return .ellipsoid(radii: size)
        case steel_shape_type(STEEL_SHAPE_CONVEX_HULL):
            do { return .convexHull(try ConvexHull(points: vertices)) } catch {
                throw SteelCError.invalid("\(what): \(error)")
            }
        default:
            throw SteelCError.invalid(
                "\(what): shape type \(type) cannot be added to a loaded model (sphere, box, capsule, convex hull)")
        }
    }

    static func pose(_ t: steel_transform) -> ScenePose {
        let r = t.rotation
        let q = simd_quatd(ix: Double(r.0), iy: Double(r.1), iz: Double(r.2), r: Double(r.3))
        return ScenePose(
            position: SIMD3(Double(t.position.0), Double(t.position.1), Double(t.position.2)),
            rotation: simd_length(q.vector) > 0 ? q.normalized : simd_quatd(ix: 0, iy: 0, iz: 0, r: 1))
    }
}
