import XCTest
import simd
import Metal
import SteelCore
@testable import SteelMetal

/// Deep-chain explicit-integration regressions. For these fixtures, increasing
/// depth and spin shrinks the useful timestep. n·ω·dt is an empirical warning
/// indicator, not a universal stability bound for arbitrary masses/topologies.
///
/// Earlier experiments rejected midpoint bias re-evaluation, velocity-only
/// backward Euler, one-Newton finite-difference pose/velocity integration and
/// frozen-Jacobian refinement; see history for their implementation/results.
/// No velocity cap is applied. These speed gates supplement, rather than
/// replace, the independent energy/timestep audit in FPGSIntegrationAuditTests.
/// A contact-driven WreckingBall failure is not reproduced merely by its
/// authored contact-free startup, which stays finite in that 10-second audit.
final class FPGSSpinEdgeTests: XCTestCase {

    /// Hanging rope of ball joints; capsule-like inertia (a near-singular
    /// axial component would explode on ANY coupling and measure that,
    /// not the Coriolis edge).
    static func ballChain(links: Int, linkLength l: Float = 0.25,
                          mass m: Float = 0.3) -> FPGSArticulation {
        var bodies: [FPGSBody] = []
        var joints: [FPGSJoint] = []
        let i0 = m * l * l / 12
        for k in 0..<links {
            bodies.append(FPGSBody(
                mass: m, inertia: F3(i0, i0, i0 * 0.4),
                com: F3(0, 0, -l / 2)))
            joints.append(FPGSJoint(
                type: .ball, parent: Int32(k - 1), child: Int32(k),
                parentAnchor: Transform(
                    position: k == 0 ? F3(0, 0, 3) : F3(0, 0, -l),
                    rotation: Quat(real: 1, imag: .zero))))
        }
        return FPGSArticulation(bodies: bodies, joints: joints)
    }

    /// Velocity growth of a rope whose ROOT spins at `omega`, integrated
    /// for one simulated second with the spin cap parked out of reach.
    func spinGrowth(links: Int, omega: Float, dt: Float,
                    gravity: F3 = .zero) -> Float {
        let model = FPGSModel(articulations: [Self.ballChain(links: links)],
                              worlds: 1, gravity: gravity)
        var o = FPGSOptions()
        o.iterations = 4
        o.velocityIterations = 0
        let cpu = FPGSCPUSolver(model: model, options: o)
        var st = FPGSState(model: model)
        st.qd[0] = omega
        for j in 1..<links { st.qd[3 * j + (j % 2)] = omega * 0.02 }
        let v0 = st.qd.reduce(Float(0)) { max($0, abs($1)) }
        for _ in 0..<Int((1.0 / dt).rounded()) { cpu.step(&st, dt: dt) }
        guard st.qd.allSatisfy({ $0.isFinite }) else { return .infinity }
        return st.qd.reduce(Float(0)) { max($0, abs($1)) } / max(v0, 1e-9)
    }

    func testDepthScaledEdgeAndSubstepFix() {
        // Shallow chains are stable at the app rate...
        for links in [2, 4] {
            let g = spinGrowth(links: links, omega: 12, dt: 1.0 / 60)
            print(String(format: "links=%-2d 12rad/s @1/60  %.2fx", links, g))
            XCTAssertLessThan(g, 3, "shallow chain unstable at app rate")
        }
        // ...a 12-link rope is NOT (n·ω·dt = 2.4, past the bound)...
        let deep60 = spinGrowth(links: 12, omega: 12, dt: 1.0 / 60)
        print(String(format: "links=12 12rad/s @1/60  %@",
                     deep60.isFinite ? String(format: "%.0fx", deep60) : "inf"))
        XCTAssertGreaterThan(deep60, 100,
            "12-link @1/60 became stable — the depth law changed, re-measure")
        // ...and four substeps bring it back inside (n·ω·dt = 0.6).
        let deep240 = spinGrowth(links: 12, omega: 12, dt: 1.0 / 240)
        print(String(format: "links=12 12rad/s @1/240 %.2fx", deep240))
        XCTAssertLessThan(deep240, 3, "substepped deep chain unstable")
    }

    func testRopeUnderGravityAtSubstepRate() {
        // The user-visible scenario at the substepped rate: a 30-link rope
        // kicked sideways swings and whips without pumping (n·ω·dt ≈ 0.5).
        let g = spinGrowth(links: 30, omega: 4, dt: 1.0 / 240,
                           gravity: F3(0, 0, -9.81))
        print(String(format: "rope30 4rad/s gravity @1/240  %.2fx", g))
        XCTAssertTrue(g.isFinite, "rope went non-finite at substep rate")
        // Gravity converts height to speed, so allow healthy swing growth;
        // the explosion mode is orders of magnitude, not single digits.
        XCTAssertLessThan(g, 10, "rope pumps energy at substep rate")
    }

}
