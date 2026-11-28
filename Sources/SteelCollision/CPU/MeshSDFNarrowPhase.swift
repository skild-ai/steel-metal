import simd
import SteelCore

extension CPUNarrowPhase {
    private struct SDFCandidate {
        let pointA: F3
        let pointB: F3
        let normal: F3
        let distance: Float
        let feature: Int32
        var midpoint: F3 { 0.5 * (pointA + pointB) }
    }

    static func collideMeshSDF(
        _ a: CPUCollider, _ bodyA: CollisionProxy, _ b: CPUCollider, _ bodyB: CollisionProxy,
        margin: Float, assets: [ConvexHullAsset], contacts: inout [CPUContactPoint]
    ) {
        let poseA = a.worldPose(bodyA), poseB = b.worldPose(bodyB)
        if a.isInfinitePlane || b.isInfinitePlane {
            let planeA = a.isInfinitePlane
            guard let mesh = (planeA ? b : a).meshSDF else { return }
            let plane = planeA ? poseA : poseB
            let shape = planeA ? poseB : poseA
            let n = plane.orientation.act(F3(0, 0, 1))
            let localN = shape.orientation.inverse.act(n)
            let offset = dot(shape.position - plane.position, n)
            let points = mesh.supportVertexIndices.map { mesh.vertices[$0] }
            guard let deepest = points.indices.min(by: { dot(points[$0], localN) < dot(points[$1], localN) }) else { return }
            let separation = offset + dot(points[deepest], localN)
            guard separation <= margin else { return }
            let band = min(margin, separation + max(2e-5, 0.15 * mesh.voxelSize))
            let u = normalize(cross(abs(localN.x) > 0.7 ? F3(0, 1, 0) : F3(1, 0, 0), localN))
            let v = cross(localN, u)
            let axes = [u + v, u - v, v - u, -u - v]
            var extrema = [Int](repeating: deepest, count: axes.count)
            for i in points.indices where offset + dot(points[i], localN) <= band {
                for k in axes.indices where dot(points[i], axes[k]) > dot(points[extrema[k]], axes[k]) {
                    extrema[k] = i
                }
            }
            for i in Set(extrema + [deepest]).sorted() {
                let point = shape.position + shape.orientation.act(points[i])
                let onPlane = point - n * (offset + dot(points[i], localN))
                contacts.append(CPUContactPoint(featureKey: Int32(i) | (1 << 30),
                    rA: ownerAnchor(worldPoint: planeA ? onPlane : point, body: bodyA, collider: a),
                    rB: ownerAnchor(worldPoint: planeA ? point : onPlane, body: bodyB, collider: b),
                    normalAB: planeA ? n : -n))
            }
            return
        }
        let diameter = min(a.boundingRadius, b.boundingRadius) * 2
        let voxel = min(a.meshSDF?.voxelSize ?? .infinity, b.meshSDF?.voxelSize ?? .infinity)
        let radius = max(4 * voxel, 0.12 * diameter)
        var selected: [SDFCandidate] = []
        selected.reserveCapacity(8)

        func keep(_ candidate: SDFCandidate) {
            if let similar = selected.firstIndex(where: {
                dot($0.normal, candidate.normal) > 0.975
                    && length_squared($0.midpoint - candidate.midpoint) <= radius * radius
            }) {
                if candidate.distance < selected[similar].distance { selected[similar] = candidate }
                return
            }
            if selected.count < 8 {
                selected.append(candidate)
            } else if let worst = selected.indices.max(by: {
                selected[$0].distance < selected[$1].distance
            }), candidate.distance < selected[worst].distance {
                selected[worst] = candidate
            }
        }

        func query(sourceA: Bool) {
            let source = sourceA ? a : b, target = sourceA ? b : a
            let from = sourceA ? poseA : poseB, to = sourceA ? poseB : poseA
            let inv = to.orientation.inverse
            let offset = inv.act(from.position - to.position), rotation = inv * from.orientation
            let samples: [F3]
            if let mesh = source.meshSDF {
                samples = mesh.surface
            } else if let hull = colliderHullVertices(assets: assets, collider: source) {
                samples = hull
            } else {
                samples = source.sdfSamples
            }
            let pointDistance = target.meshSDF == nil
                && (target.hasConvexHull || [.cylinder, .cone, .ellipsoid].contains(target.shape))
                ? ConvexNarrowPhase.pointDistance(to: convexShape(target, hullVertices: colliderHullVertices(
                    assets: assets, collider: target)))
                : nil
            let swept = source.contactCoreRadius
            for (index, p) in samples.enumerated() {
                let local = offset + rotation.act(p)
                let hit: (distance: Float, gradient: F3)?
                if let field = target.meshSDF {
                    hit = field.sample(local)
                } else if let pointDistance {
                    hit = pointDistance(local)
                } else if target.hasConvexHull {
                    hit = nil
                } else {
                    hit = primitiveDistance(local, target)
                }
                guard let hit, hit.distance - swept <= margin else { continue }
                let norm2 = length_squared(hit.gradient)
                guard norm2 > 1e-8 else { continue }
                let outward = to.orientation.act(hit.gradient / sqrt(norm2))
                let center = from.position + from.orientation.act(p)
                let sourcePoint = center - swept * outward
                let targetPoint = center - hit.distance * outward
                keep(SDFCandidate(
                    pointA: sourceA ? sourcePoint : targetPoint,
                    pointB: sourceA ? targetPoint : sourcePoint,
                    normal: sourceA ? -outward : outward, distance: hit.distance - swept,
                    feature: Int32(index) | (sourceA ? 0 : 1 << 29)))
            }
        }

        query(sourceA: true)
        query(sourceA: false)
        contacts.append(contentsOf: selected.map {
            CPUContactPoint(featureKey: $0.feature,
                rA: ownerAnchor(worldPoint: $0.pointA, body: bodyA, collider: a),
                rB: ownerAnchor(worldPoint: $0.pointB, body: bodyB, collider: b),
                normalAB: $0.normal)
        })
    }

    private static func primitiveDistance(_ p: F3, _ collider: CPUCollider) -> (Float, F3)? {
        let size = collider.size
        switch collider.shape {
        case .box:
            let d = simd_abs(p) - 0.5 * size
            let outside = simd_max(d, .zero)
            let sign = F3(p.x < 0 ? -1 : 1, p.y < 0 ? -1 : 1, p.z < 0 ? -1 : 1)
            let radius = length(outside)
            if radius > 0 { return (radius, sign * outside / radius) }
            let axis = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2
            var normal = F3.zero
            normal[axis] = sign[axis]
            return (d[axis], normal)
        case .sphere, .capsule:
            let half = collider.shape == .capsule ? 0.5 * size.x : 0
            let radial = p - F3(0, 0, max(-half, min(half, p.z)))
            let distance = length(radial)
            return (distance - collider.contactCoreRadius, distance > 0 ? radial / distance : F3(1, 0, 0))
        case .torus:
            let radial = F3(p.x, p.y, 0)
            let distance = length(radial)
            let axis = distance > 0 ? radial / distance : F3(1, 0, 0)
            let difference = p - size.x * axis
            let separation = length(difference)
            return (separation - size.y, separation > 0 ? difference / separation : axis)
        case .cylinder, .cone, .ellipsoid:
            return nil
        }
    }
}
