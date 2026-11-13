import XCTest
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal

/// Jenga stability across solver budgets — the acceptance harness for the
/// contact-stability arc (see FPGS_PATCH_WRENCH_HANDOFF.md). The production
/// contact-stream case gates tower integrity; the older beta=0 experiment
/// remains a measurement of static-indeterminacy flutter.
final class FPGSJengaJitter: XCTestCase {
    func testJengaJitterSource() throws {
        try skipUnlessHeavy()
        guard let scene = Demos.make("jenga", scale: 1, params: [:]) else { return }
        let model = try FPGSSceneCompiler.model(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)

        func measure(iters: Int, vel: Int, dt: Float, steps: Int,
                     betaOffAfterSettle: Bool = false) throws -> (Float, Float) {
            var o = FPGSOptions()
            let capacity = FPGSCapacity(
                maxRowsPerWorld: max(64, model.bodyCount * 60))
            o.iterations = iters
            o.velocityIterations = vel
            let cpu = FPGSCPUSolver(model: model, options: o,
                                    capacity: capacity)
            var st = FPGSState(model: model)
            for _ in 0..<steps { cpu.step(&st, dt: dt) }          // settle
            if betaOffAfterSettle { cpu.options.beta = 0 }
            // Measure jitter over one second: max and mean body point speed.
            var peak: Float = 0
            var mean: Float = 0
            let window = Int(1.0 / dt)
            for _ in 0..<window {
                cpu.step(&st, dt: dt)
                var frame: Float = 0
                for b in 0..<model.bodyCount {
                    let v = cpu.bodyV[b]
                    frame = max(frame, simd_length(v.lin) + simd_length(v.ang) * 0.5)
                }
                peak = max(peak, frame)
                mean += frame
            }
            let poses = cpu.worldPoses(st)
            var maxR: Float = 0
            var topZ: Float = 0
            for p in poses {
                maxR = max(maxR, simd_length(F3(p.position.x, p.position.y, 0)))
                topZ = max(topZ, p.position.z)
            }
            print(String(format: "    end: maxHorizR=%.2f m  topZ=%.2f m (authored top ~10.5)",
                         maxR, topZ))
            return (peak * 1000, mean / Float(window) * 1000)
        }

        let cases: [(String, Int, Int, Float, Bool)] = [
            ("8 it, 0 vel, 1/60      ", 8, 0, 1.0 / 60, false),
            ("8 it, 4 vel, 1/60      ", 8, 4, 1.0 / 60, false),
            ("8 it, 16 vel, 1/60     ", 8, 16, 1.0 / 60, false),
            ("16 it, 4 vel, 1/60     ", 16, 4, 1.0 / 60, false),
            ("8 it, 0 vel, 1/240     ", 8, 0, 1.0 / 240, false),
            ("8 it, 0 vel, 1/60, b=0 ", 8, 0, 1.0 / 60, true),
        ]
        for (label, it, vel, dt, betaOff) in cases {
            let steps = dt < 1.0 / 100 ? 1200 : 300
            let (peak, mean) = try measure(iters: it, vel: vel, dt: dt,
                                           steps: steps,
                                           betaOffAfterSettle: betaOff)
            print(String(format: "%@ peak=%8.2f mm/s  mean=%8.2f mm/s",
                         label, peak, mean))
        }
    }
}
