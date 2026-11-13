import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

/// Long contact/dynamics qualification for a passive, anchored, heavy-payload
/// tree. A universal joint-speed cap is not physical: light links can rotate
/// quickly while the total mechanical energy remains bounded.
final class FPGSPassivePendulumTests: XCTestCase {
    private typealias D3 = SIMD3<Double>
    private struct Box {
        let center: D3
        let axes: [D3]
        let half: D3
        var extent: D3 { abs(axes[0]) * half.x + abs(axes[1]) * half.y + abs(axes[2]) * half.z }
    }

    /// Independent 15-axis OBB SAT, using completed poses and original shape
    /// dimensions. It does not reuse the collision producer's contact normal.
    private func overlap(_ a: Box, _ b: Box) -> Double {
        let delta = b.center - a.center
        let aa = a.extent + b.extent
        if abs(delta.x) >= aa.x || abs(delta.y) >= aa.y || abs(delta.z) >= aa.z { return 0 }
        var depth = Double.infinity
        var directions = a.axes + b.axes
        for x in a.axes { for y in b.axes { directions.append(cross(x, y)) } }
        for direction in directions {
            let squared = dot(direction, direction)
            if squared < 1e-16 { continue }
            let n = direction / sqrt(squared)
            let radiusA = (0..<3).reduce(0.0) { $0 + a.half[$1] * abs(dot(a.axes[$1], n)) }
            let radiusB = (0..<3).reduce(0.0) { $0 + b.half[$1] * abs(dot(b.axes[$1], n)) }
            let gap = radiusA + radiusB - abs(dot(delta, n))
            if gap <= 0 { return 0 }
            depth = min(depth, gap)
        }
        return depth
    }

    func testCompletedBoxOverlapOracle() {
        let axes = [D3(1, 0, 0), D3(0, 1, 0), D3(0, 0, 1)]
        let a = Box(center: .zero, axes: axes, half: D3(repeating: 0.5))
        XCTAssertEqual(overlap(a, Box(center: D3(0.95, 0, 0), axes: axes, half: a.half)), 0.05, accuracy: 1e-12)
        XCTAssertEqual(overlap(a, Box(center: D3(1.1, 0, 0), axes: axes, half: a.half)), 0)
        let c = sqrt(0.5)
        let rotated = Box(center: D3(1, 0, 0), axes: [D3(c, c, 0), D3(-c, c, 0), axes[2]], half: a.half)
        XCTAssertEqual(overlap(a, rotated), sqrt(0.5) - 0.5, accuracy: 1e-12)
    }

    private func penetrationSampler(scene: PhysicsScene, compiled: FPGSCompiledScene)
        -> ([Transform]) -> Double {
        let model = compiled.model
        let shapes = scene.colliders.compactMap { c -> (body: Int, local: Transform, half: D3)? in
            guard let body = compiled.bodyMap.fpgsBodyOfSceneBody[c.body] else { return nil }
            return (body, Transform(position: c.localPosition, rotation: c.localRotation),
                    D3(Double(c.size.x), Double(c.size.y), Double(c.size.z)) * 0.5)
        }
        return { poses in
            let boxes = shapes.map { shape -> Box in
                let pose = poses[shape.body] * shape.local
                func d(_ v: F3) -> D3 { D3(Double(v.x), Double(v.y), Double(v.z)) }
                return Box(center: d(pose.position), axes: [d(pose.rotation.act(F3(1, 0, 0))),
                    d(pose.rotation.act(F3(0, 1, 0))), d(pose.rotation.act(F3(0, 0, 1)))], half: shape.half)
            }
            var peak = 0.0
            for a in boxes.indices { for b in (a + 1)..<boxes.count {
                let lo = min(shapes[a].body, shapes[b].body), hi = max(shapes[a].body, shapes[b].body)
                let key = UInt64(UInt32(lo)) << 32 | UInt64(UInt32(hi))
                if lo != hi && !model.collisionExcluded.contains(key) { peak = max(peak, self.overlap(boxes[a], boxes[b])) }
            } }
            return peak
        }

    }

}
