// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

extension SceneDescription {
    /// Constitutive specification for an elastic rod / cable built with `addCable`.
    public struct CableMaterial: Sendable, Equatable {
        /// Stretch rigidity EA [N], shear rigidity kGA [N], bend rigidity EI [N m^2], twist rigidity GJ [N m^2].
        public var stretchRigidity: Double
        public var shearRigidity: Double
        public var bendRigidity: Double
        public var twistRigidity: Double
        /// Section viscous rigidities divided by dual segment length `lDual = 0.5 * (L_a + L_b)`:
        /// `stretchDamping` / `shearDamping` in `[N·s]` (`joint_kd = damping / lDual` in `[N·s/m]`),
        /// `bendDamping` / `twistDamping` in `[N·m²·s]` (`joint_kd = damping / lDual` in `[N·m·s/rad]`).
        /// Newton's `add_rod` takes per-joint damping without dividing by `lDual`; when porting a
        /// Newton scene, pass `damping = newton_per_joint_damping * lDual`.
        public var stretchDamping: Double
        public var shearDamping: Double
        public var bendDamping: Double
        public var twistDamping: Double
        /// Optional Dahl hysteresis parameters (0 disables hysteresis).
        public var dahlEpsMax: Double
        public var dahlTau: Double

        public init(
            stretchRigidity: Double,
            shearRigidity: Double? = nil,
            bendRigidity: Double,
            twistRigidity: Double? = nil,
            stretchDamping: Double = 0,
            shearDamping: Double? = nil,
            bendDamping: Double = 0,
            twistDamping: Double? = nil,
            dahlEpsMax: Double = 0,
            dahlTau: Double = 0
        ) {
            self.stretchRigidity = stretchRigidity
            self.shearRigidity = shearRigidity ?? stretchRigidity
            self.bendRigidity = bendRigidity
            self.twistRigidity = twistRigidity ?? bendRigidity
            self.stretchDamping = stretchDamping
            self.shearDamping = shearDamping ?? (shearRigidity == nil ? stretchDamping : 0)
            self.bendDamping = bendDamping
            self.twistDamping = twistDamping ?? (twistRigidity == nil ? bendDamping : 0)
            self.dahlEpsMax = dahlEpsMax
            self.dahlTau = dahlTau
        }

        /// Isotropic solid circular cross section (Newton `newton.Rod` elastic material formula,
        /// transverse shear correction factor k = 0.9).
        public static func elastic(
            radius: Double,
            youngsModulus E: Double,
            poissonsRatio nu: Double = 0.3,
            stretchDamping: Double = 0,
            shearDamping: Double? = nil,
            bendDamping: Double = 0,
            twistDamping: Double? = nil,
            dahlEpsMax: Double = 0,
            dahlTau: Double = 0
        ) -> CableMaterial {
            precondition(radius > 0 && E >= 0 && nu > -1 && nu < 0.5)
            let G = E / (2.0 * (1.0 + nu))
            let area = Double.pi * radius * radius
            let I = 0.25 * Double.pi * pow(radius, 4)
            let J = 2.0 * I
            let kShear = 0.9
            return CableMaterial(
                stretchRigidity: E * area,
                shearRigidity: kShear * G * area,
                bendRigidity: E * I,
                twistRigidity: G * J,
                stretchDamping: stretchDamping,
                shearDamping: shearDamping,
                bendDamping: bendDamping,
                twistDamping: twistDamping,
                dahlEpsMax: dahlEpsMax,
                dahlTau: dahlTau
            )
        }
    }

    /// Result of adding a discretized elastic cable to a `SceneDescription`.
    public struct AddedCable: Sendable {
        public var bodyIndices: [Int]
        public var jointIndices: [Int]
        public var closureJointIndex: Int?
    }

    /// Compute parallel-transport (Bishop) material frames for a polyline so each segment's
    /// local `+Z` axis aligns with its tangent (matches Newton `_compute_parallel_transport_quaternions`).
    public static func parallelTransportFrames(points: [SIMD3<Double>], closed: Bool = false) -> [simd_quatd] {
        let segCount = closed ? points.count : points.count - 1
        precondition(segCount >= 1, "cable requires at least 2 points (or 3 when closed)")
        var tangents: [SIMD3<Double>] = []
        tangents.reserveCapacity(segCount)
        for i in 0..<segCount {
            let p0 = points[i]
            let p1 = points[(i + 1) % points.count]
            let d = p1 - p0
            let len = simd_length(d)
            precondition(len > 1e-12, "degenerate zero-length cable segment \(i)")
            tangents.append(d / len)
        }

        // Initial orthonormal frame with +Z = tangents[0]
        let t0 = tangents[0]
        let ref: SIMD3<Double> = abs(t0.x) < 0.9 ? SIMD3(1, 0, 0) : SIMD3(0, 1, 0)
        var u = simd_normalize(simd_cross(ref, t0))
        var v = simd_cross(t0, u)
        var quats: [simd_quatd] = [quatFromBasis(u, v, t0)]

        for i in 1..<segCount {
            let tPrev = tangents[i - 1]
            let tCur = tangents[i]
            let axis = simd_cross(tPrev, tCur)
            let sinA = simd_length(axis)
            let cosA = max(-1.0, min(1.0, simd_dot(tPrev, tCur)))
            if sinA > 1e-12 {
                let rot = simd_quatd(angle: atan2(sinA, cosA), axis: axis / sinA)
                u = rot.act(u)
            } else if cosA < 0 {
                u = -u
            }
            // Re-orthogonalize against tCur
            u = simd_normalize(u - simd_dot(u, tCur) * tCur)
            v = simd_cross(tCur, u)
            quats.append(quatFromBasis(u, v, tCur))
        }
        return quats
    }

    /// Add a discretized elastic rod / cable (Newton `ModelBuilder.add_rod` math).
    ///
    /// Creates one capsule rigid body per segment with cylinder mass/inertia, connects consecutive
    /// segments with `.cable(linear: 3, angular: 3)` (extensible) or `.cable(linear: 0, angular: 3)`
    /// (inextensible) joints, optionally pins the start segment, optionally closes the ring with a
    /// loop-closing cable joint, and excludes adjacent segments from self-collision.
    @discardableResult
    public mutating func addCable(
        name: String = "cable",
        points: [SIMD3<Double>],
        restPoints: [SIMD3<Double>]? = nil,
        restStraight: Bool = false,
        closed: Bool = false,
        inextensible: Bool = false,
        pinStart: Bool = false,
        radius: Double,
        density: Double = 1000.0,
        innerRadius: Double = 0.0,
        material: CableMaterial,
        friction: Double = 0.5,
        restitution: Double = 0.0
    ) -> AddedCable {
        precondition(points.count >= (closed ? 3 : 2), "cable needs at least 2 points (3 when closed)")
        precondition(radius > 0 && density > 0 && innerRadius >= 0 && innerRadius < radius)
        precondition(!(closed && inextensible), "loop-closing inextensible cable joints are not supported")

        let segCount = closed ? points.count : points.count - 1
        let frames = Self.parallelTransportFrames(points: points, closed: closed)
        let restPts = restPoints ?? points
        precondition(restPts.count == points.count, "restPoints count must match points count")
        let restFrames = restStraight ? nil : Self.parallelTransportFrames(points: restPts, closed: closed)

        var lengths: [Double] = []
        var restLengths: [Double] = []
        lengths.reserveCapacity(segCount)
        restLengths.reserveCapacity(segCount)
        for i in 0..<segCount {
            let p0 = points[i], p1 = points[(i + 1) % points.count]
            lengths.append(simd_length(p1 - p0))
            let r0 = restPts[i], r1 = restPts[(i + 1) % restPts.count]
            restLengths.append(simd_length(r1 - r0))
        }

        let area = Double.pi * (radius * radius - innerRadius * innerRadius)
        var bodyIndices: [Int] = []
        var shapeIndices: [Int] = []
        bodyIndices.reserveCapacity(segCount)
        shapeIndices.reserveCapacity(segCount)

        for i in 0..<segCount {
            let L = lengths[i]
            let Lrest = restLengths[i]
            let h = 0.5 * L
            let hRest = 0.5 * Lrest
            let m = density * area * Lrest
            // Solid cylinder or hollow open-tube inertia about COM (Newton _set_rod_segment_mass).
            let r2 = radius * radius + innerRadius * innerRadius
            let iTrans = m * (r2 * 0.25 + (hRest * hRest) / 3.0)
            let iAxial = m * (r2 * 0.5)
            let inertia: [Double] = [
                iTrans, 0, 0,
                0, iTrans, 0,
                0, 0, iAxial,
            ]

            let body = Body(
                name: "\(name)_seg\(i)",
                mass: m,
                inertia: inertia,
                centerOfMass: .zero
            )
            let bIdx = bodies.count
            bodies.append(body)
            bodyIndices.append(bIdx)

            var shape = Shape(
                name: "\(name)_cap\(i)",
                body: bIdx,
                geometry: .capsule(radius: radius, halfLength: h)
            )
            shape.material.friction = friction
            shape.material.restitution = restitution
            shapeIndices.append(shapes.count)
            shapes.append(shape)
        }

        var jointIndices: [Int] = []
        jointIndices.reserveCapacity(segCount)

        // Root joint for segment 0
        let rootPose = ScenePose(position: 0.5 * (points[0] + points[1]), rotation: frames[0])
        let rootJoint: Joint
        if pinStart {
            rootJoint = Joint.fixed("\(name)_root", parent: nil, child: bodyIndices[0], parentFrame: rootPose)
        } else {
            rootJoint = Joint.free("\(name)_root", child: bodyIndices[0], pose: rootPose)
        }
        jointIndices.append(joints.count)
        joints.append(rootJoint)

        // Helper to build one cable joint between segment `a` and segment `b`
        let kind: Joint.Kind = inextensible ? .cable(linear: 0, angular: 3) : .cable(linear: 3, angular: 3)
        func makeCableJoint(a: Int, b: Int, suffix: String, isClosure: Bool) -> Joint {
            let lDual = 0.5 * (restLengths[a] + restLengths[b])
            let invL = 1.0 / max(lDual, 1e-12)
            let pAnchor = ScenePose(position: SIMD3(0, 0, 0.5 * lengths[a]), rotation: simd_quatd(ix: 0, iy: 0, iz: 0, r: 1))
            let cAnchor = ScenePose(position: SIMD3(0, 0, -0.5 * lengths[b]), rotation: simd_quatd(ix: 0, iy: 0, iz: 0, r: 1))
            var j = Joint(
                name: "\(name)_\(suffix)",
                kind: kind,
                parent: bodyIndices[a],
                child: bodyIndices[b],
                parentFrame: pAnchor,
                childFrame: cAnchor
            )
            j.isLoopClosure = isClosure
            let qRel = (frames[a].inverse * frames[b]).normalized
            let qRest: simd_quatd = restFrames.map { ($0[a].inverse * $0[b]).normalized }
                ?? simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
            if inextensible {
                j.position = [qRel.imag.x, qRel.imag.y, qRel.imag.z, qRel.real]
                j.restPosition = [qRest.imag.x, qRest.imag.y, qRest.imag.z, qRest.real]
            } else {
                // Anchor offset in parent anchor frame (zero when consecutive endpoints coincide).
                let pEndA = 0.5 * (points[a] + points[(a + 1) % points.count]) + frames[a].act(SIMD3(0, 0, 0.5 * lengths[a]))
                let pStartB = 0.5 * (points[b] + points[(b + 1) % points.count]) + frames[b].act(SIMD3(0, 0, -0.5 * lengths[b]))
                let dp = frames[a].inverse.act(pStartB - pEndA)
                j.position = [dp.x, dp.y, dp.z, qRel.imag.x, qRel.imag.y, qRel.imag.z, qRel.real]
                j.restPosition = [0, 0, 0, qRest.imag.x, qRest.imag.y, qRest.imag.z, qRest.real]
            }
            j.dahlEpsMax = material.dahlEpsMax
            j.dahlTau = material.dahlTau

            let keLin = [material.shearRigidity * invL, material.shearRigidity * invL, material.stretchRigidity * invL]
            let kdLin = [material.shearDamping * invL, material.shearDamping * invL, material.stretchDamping * invL]
            let keAng = [material.bendRigidity * invL, material.bendRigidity * invL, material.twistRigidity * invL]
            let kdAng = [material.bendDamping * invL, material.bendDamping * invL, material.twistDamping * invL]
            if inextensible {
                for k in 0..<3 {
                    j.dofs[k].passiveStiffness = keAng[k]
                    j.dofs[k].passiveDamping = kdAng[k]
                }
            } else {
                for k in 0..<3 {
                    j.dofs[k].passiveStiffness = keLin[k]
                    j.dofs[k].passiveDamping = kdLin[k]
                    j.dofs[3 + k].passiveStiffness = keAng[k]
                    j.dofs[3 + k].passiveDamping = kdAng[k]
                }
            }
            return j
        }

        for i in 1..<segCount {
            jointIndices.append(joints.count)
            joints.append(makeCableJoint(a: i - 1, b: i, suffix: "j\(i - 1)_\(i)", isClosure: false))
            excludedShapePairs.append(ShapePair(shapeIndices[i - 1], shapeIndices[i]))
        }

        var closureIdx: Int?
        if closed {
            closureIdx = joints.count
            joints.append(makeCableJoint(a: segCount - 1, b: 0, suffix: "close", isClosure: true))
            excludedShapePairs.append(ShapePair(shapeIndices[segCount - 1], shapeIndices[0]))
        }

        return AddedCable(bodyIndices: bodyIndices, jointIndices: jointIndices, closureJointIndex: closureIdx)
    }

    private static func quatFromBasis(_ x: SIMD3<Double>, _ y: SIMD3<Double>, _ z: SIMD3<Double>) -> simd_quatd {
        let m = simd_double3x3(columns: (x, y, z))
        return simd_quatd(m).normalized
    }
}
