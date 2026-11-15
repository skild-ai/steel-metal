import XCTest
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal

/// Stack stress gates from the patch-wrench handoff
/// at the fixed qualification budget
/// (8 iterations, no velocity pass, 60 Hz). Pre-wrench baselines for the
/// record: aligned h5 rested at 658 mm/s of jitter, h10 toppled outright,
/// jittered towers held 4/5, 1/5, 0/5, and a 10x load sank fully through
/// its support. h10 additionally needs SOR omega = 1.5 (pure GS chain
/// convergence — the handoff's finding, same dose-response here).
final class SteelStackStress: XCTestCase {

    static let cube: Float = 0.4
    static let golden = (iters: 8, vel: 0, dt: Float(1.0 / 60.0))

    func tower(h: Int, jitter: Float, seed: UInt64) -> PhysicsScene {
        var s = PhysicsScene(name: "tower")
        Demos.addGround(&s, friction: 0.7)
        var rng = SplitMix64(seed: seed)
        for k in 0..<h {
            let dx = jitter > 0 ? (rng.nextFloat() - 0.5) * 2 * jitter : 0
            let dy = jitter > 0 ? (rng.nextFloat() - 0.5) * 2 * jitter : 0
            _ = s.addBody(
                size: F3(repeating: Self.cube), density: 1,
                friction: 0.7,
                position: F3(
                    dx, dy,
                    Self.cube / 2 + Float(k) * Self.cube))
        }
        return s
    }

    struct Verdict {
        var restSpeedMMS: Float  // max body speed at end [mm/s]
        var maxPenMM: Float  // deepest ground/box penetration [mm]
        var toppled: Bool  // any cube far from its column
    }

    func run(
        _ scene: PhysicsScene, steps: Int,
        iters: Int, vel: Int, dt: Float,
        omega: Float = 1.0
    ) throws -> Verdict {
        let model = try SteelSceneCompiler.model(
            from: scene, worlds: 1, gravity: F3(0, 0, -9.81), budget: .cpu)
        var o = SteelOptions()
        let capacity = SteelCapacity(
            maxRowsPerWorld: max(64, model.bodyCount * 60))
        o.iterations = iters
        o.velocityIterations = vel
        o.omega = omega
        let cpu = SteelCPUSolver(
            model: model, options: o,
            capacity: capacity)
        var st = SteelState(model: model)
        for _ in 0..<steps { cpu.step(&st, dt: dt) }
        let poses = cpu.worldPoses(st)
        var speed: Float = 0
        for b in 0..<model.bodyCount {
            let v = cpu.bodyV[b]
            speed = max(speed, simd_length(v.lin) + simd_length(v.ang) * Self.cube)
        }
        var toppled = false
        for p in poses {
            if simd_length(F3(p.position.x, p.position.y, 0)) > Self.cube * 1.5 {
                toppled = true
            }
        }
        // Penetration measured against the layer below: gap between
        // consecutive boxes' surfaces (stack order = authoring order).
        var pen: Float = 0
        for i in 1..<poses.count {
            let overlap =
                (poses[i - 1].position.z + Self.cube / 2)
                - (poses[i].position.z - Self.cube / 2)
            pen = max(pen, overlap)
        }
        pen = max(pen, Self.cube / 2 - (poses.first?.position.z ?? 1))
        return Verdict(
            restSpeedMMS: speed * 1000, maxPenMM: pen * 1000,
            toppled: toppled)
    }

    func testTowerBaselines() throws {
        try skipUnlessHeavy()
        let g = Self.golden
        print("== golden budget: \(g.iters) iters, vel \(g.vel), 60 Hz ==")
        for h in [5, 7, 10] {
            let v = try run(
                tower(h: h, jitter: 0, seed: 1),
                steps: 600, iters: g.iters, vel: g.vel, dt: g.dt)
            print(
                String(
                    format: "aligned h%-2d  rest=%8.2f mm/s  pen=%6.2f mm  toppled=%@",
                    h, v.restSpeedMMS, v.maxPenMM, v.toppled ? "YES" : "no"))
            if h < 10 {
                XCTAssertFalse(v.toppled, "aligned h\(h) toppled")
                XCTAssertLessThan(v.restSpeedMMS, 5, "aligned h\(h) jitters")
                // Hard clamped-Baumgarte recovery + contact compliance
                // regularization: mm-scale penetration at raw 1/60
                // (measured 5-8 mm here; sub-mm at 1/240 in
                // testStiffnessVsRate).
                XCTAssertLessThan(v.maxPenMM, 20, "aligned h\(h) penetrates")
            }
        }
        for h in [5, 7, 10] {
            var held = 0
            var worstRest: Float = 0
            for seed in 1...5 {
                let v = try run(
                    tower(h: h, jitter: 0.04, seed: UInt64(seed * 77)),
                    steps: 600, iters: g.iters, vel: g.vel, dt: g.dt)
                if !v.toppled { held += 1 }
                worstRest = max(worstRest, v.restSpeedMMS)
            }
            print(
                String(
                    format: "jitter  h%-2d  held %d/5  worst rest=%8.2f mm/s",
                    h, held, worstRest))
            if h < 10 { XCTAssertEqual(held, 5, "jittered h\(h) towers fell") }
        }
        print("== golden budget + SOR omega 1.5 ==")
        for h in [5, 7, 10] {
            let v = try run(
                tower(h: h, jitter: 0, seed: 1),
                steps: 600, iters: g.iters, vel: g.vel, dt: g.dt,
                omega: 1.5)
            print(
                String(
                    format: "aligned h%-2d  rest=%8.2f mm/s  pen=%6.2f mm  toppled=%@",
                    h, v.restSpeedMMS, v.maxPenMM, v.toppled ? "YES" : "no"))
            XCTAssertFalse(v.toppled, "aligned h\(h) toppled at omega 1.5")
            XCTAssertLessThan(v.restSpeedMMS, 5, "aligned h\(h) jitters at omega 1.5")
        }
        for h in [7, 10] {
            var held = 0
            for seed in 1...5 {
                let v = try run(
                    tower(h: h, jitter: 0.04, seed: UInt64(seed * 77)),
                    steps: 600, iters: g.iters, vel: g.vel, dt: g.dt,
                    omega: 1.5)
                if !v.toppled { held += 1 }
            }
            print(String(format: "jitter  h%-2d  held %d/5 (omega 1.5)", h, held))
            XCTAssertEqual(held, 5, "jittered h\(h) towers fell at omega 1.5")
        }
        // Our defaults for contrast.
        for h in [7, 10] {
            let v = try run(
                tower(h: h, jitter: 0, seed: 1),
                steps: 2400, iters: 16, vel: 4, dt: 1.0 / 240)
            print(
                String(
                    format: "aligned h%-2d (16/4 @240) rest=%8.2f mm/s  pen=%6.2f mm  toppled=%@",
                    h, v.restSpeedMMS, v.maxPenMM, v.toppled ? "YES" : "no"))
        }
    }

    func testStiffnessVsRate() throws {
        try skipUnlessHeavy()
        // Diagnostic: penetration vs effective step rate. The clamped
        // beta*phi/dt recovery converges with the step, so the integration
        // rate IS the rigidity lever (the Small Steps result; Box2D v3
        // defaults to 4 substeps for exactly this reason).
        for (label, dt, steps) in [
            ("1/60 ", Float(1.0 / 60), 600),
            ("1/240", Float(1.0 / 240), 2400),
        ] {
            let t = try run(
                tower(h: 7, jitter: 0, seed: 1), steps: steps,
                iters: 8, vel: 0, dt: dt)
            var sagLine = ""
            for factor in [Float(1), 10, 50] {
                var s2 = PhysicsScene(name: "sag")
                Demos.addGround(&s2, friction: 0.7)
                _ = s2.addBody(
                    size: F3(repeating: Self.cube), density: 1,
                    friction: 0.7, position: F3(0, 0, Self.cube / 2))
                _ = s2.addBody(
                    size: F3(repeating: Self.cube), density: factor,
                    friction: 0.7, position: F3(0, 0, Self.cube * 1.5))
                let v = try run(s2, steps: steps, iters: 8, vel: 0, dt: dt)
                sagLine += String(format: " x%.0f=%.1fmm", factor, v.maxPenMM)
            }
            print(
                String(
                    format: "rate @%@  h7 pen=%6.2f mm  rest=%6.2f mm/s  sag:%@",
                    label, t.maxPenMM, t.restSpeedMMS, sagLine))
            if dt < 1.0 / 100 {
                // The validated rate: must be BOTH still and stiff.
                XCTAssertLessThan(t.maxPenMM, 5, "h7 penetrates at 1/240")
                XCTAssertLessThan(t.restSpeedMMS, 5, "h7 jitters at 1/240")
            }
        }
    }

    func testAppRateScenes() throws {
        // Release canaries at the intended app rates. WreckingBall's root
        // now names its static jib parent, preserving the joint kinematics
        // and excluding the connected pair. The original x4/x8 gates remain
        // unchanged. Legacy world-only authoring is retained in the snapshot
        // diagnostic; high-speed integration still needs broader qualification.
        // Bridge's rotor-bearing loop is explicitly unsupported until that
        // inertia can be represented. The compiler catalog checks rejection;
        // running the old armature-dropping model was not a valid canary.
        for (name, substeps) in [
            ("wreckingball", 4),
            ("wreckingball", 8), ("jenga", 1),
        ] {
            guard let scene = Demos.make(name, scale: 1, params: [:]) else { continue }
            let model = try SteelSceneCompiler.model(
                from: scene, worlds: 1,
                gravity: F3(0, 0, scene.settings.gravity), budget: .cpu)
            var o = SteelOptions()
            let capacity = SteelCapacity(
                maxRowsPerWorld: max(64, model.bodyCount * 60))
            o.iterations = 16
            o.velocityIterations = 4
            let cpu = SteelCPUSolver(
                model: model, options: o,
                capacity: capacity)
            var st = SteelState(model: model)
            let dt = 1.0 / 60 / Float(substeps)
            for _ in 0..<(600 * substeps) { cpu.step(&st, dt: dt) }
            // NaN-safe max: Swift's max() silently skips NaN operands.
            let finite =
                st.q.allSatisfy { $0.isFinite }
                && st.qd.allSatisfy { $0.isFinite }
            let maxV = st.qd.reduce(Float(0)) {
                $1.isFinite ? max($0, abs($1)) : .infinity
            }
            XCTAssertTrue(finite, "\(name) non-finite at app rate")
            XCTAssertLessThan(
                maxV, 100,
                "\(name) explodes at app rate: max|qd|=\(maxV)")
            print(
                String(
                    format: "app-rate %-13s x%d sub  max|qd|=%7.2f  finite=%@",
                    (name as NSString).utf8String!, substeps, maxV,
                    finite ? "YES" : "NO"))
        }
    }

    func testLoadSag() throws {
        try skipUnlessHeavy()
        // One cube on the ground, then a heavy slab of increasing mass on
        // top: penetration should NOT grow with load (it does — the
        // Baumgarte/CFM force path is load-proportional; handoff's "load
        // sag" wart).
        let g = Self.golden
        for factor in [Float(1), 10, 50] {
            var s = PhysicsScene(name: "sag")
            Demos.addGround(&s, friction: 0.7)
            _ = s.addBody(
                size: F3(repeating: Self.cube), density: 1,
                friction: 0.7,
                position: F3(0, 0, Self.cube / 2))
            _ = s.addBody(
                size: F3(repeating: Self.cube), density: factor,
                friction: 0.7,
                position: F3(0, 0, Self.cube * 1.5))
            let v = try run(s, steps: 600, iters: g.iters, vel: g.vel, dt: g.dt)
            print(
                String(
                    format: "load x%-3.0f  pen=%6.2f mm  rest=%8.2f mm/s",
                    factor, v.maxPenMM, v.restSpeedMMS))
            // Pre-wrench a 10x load sank fully through (400 mm). The smallest
            // Jenga-stable zero-centered regularizer measures 17.4 mm at x50.
            let limit: Float = factor >= 50 ? 25 : (factor >= 10 ? 10 : 5)
            XCTAssertLessThan(
                v.maxPenMM, limit,
                "load x\(factor) sag")
        }
    }
}
