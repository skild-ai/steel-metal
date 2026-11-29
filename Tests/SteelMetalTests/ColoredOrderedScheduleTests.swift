import Metal
import SteelCore
import XCTest
import simd
@testable import SteelMetal

/// The parts of a substep's prepare that depend on a contact's place in an order: the constraint
/// family budgets (which contacts and joint rows are admitted) and the ordered coloring.
final class ColoredOrderedScheduleTests: XCTestCase {
    private let dt = 1.0 / 120

    /// Thirty boxes dropped in a loose pile beside a three-link arm with joint limits that lies on
    /// the ground. Touching contacts take three rows and speculative ones one
    /// (`contactFrictionGapMax` 0), so the budgets see blocks of both widths.
    private func pile(_ configure: (inout SteelOptions) -> Void) throws -> ColoredSceneInput {
        func at(_ x: Float, _ y: Float, _ z: Float) -> Transform {
            Transform(position: F3(x, y, z), rotation: Quat(angle: 0.3 * x + 0.2 * y, axis: simd_normalize(F3(1, 1, 0))))
        }
        let box = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .box(F3(repeating: 0.1)), friction: 0.6)
        var articulations: [SteelArticulation] = []
        for k in 0..<30 {
            let (i, j, layer) = (k % 4, (k / 4) % 4, k / 16)
            articulations.append(SteelArticulation(bodies: [box], joints: [
                SteelJoint(type: .free, parent: -1, child: 0,
                           parentAnchor: at(Float(i) * 0.19 - 0.3, Float(j) * 0.19 - 0.3, 0.11 + Float(layer) * 0.24),
                           armature: 0)]))
        }
        let link = SteelBody(mass: 2, inertia: F3(repeating: 0.02), shape: .box(F3(0.2, 0.05, 0.05)), friction: 0.6)
        let hinge = F3(0, 0, 1)
        articulations.append(SteelArticulation(bodies: [link, link, link], joints: [
            SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: at(1.2, 0, 0.06), armature: 0),
            SteelJoint(type: .revolute, parent: 0, child: 1, parentAnchor: Transform(position: F3(0.42, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                       axis: hinge, limitLower: -0.001, limitUpper: 0.001),
            SteelJoint(type: .revolute, parent: 1, child: 2, parentAnchor: Transform(position: F3(0.42, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                       axis: hinge, limitLower: -0.001, limitUpper: 0.001),
        ]))
        var model = SteelModel(articulations: articulations, worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = true
        var options = SteelOptions.newtonSteel
        options.frictionAnchorBeta = 0
        options.contactFrictionGapMax = 0
        configure(&options)
        return try ColoredSceneInput(name: "budgeted pile", model: model, state: SteelState(model: model),
                                     options: options, frameDuration: dt, substeps: 2)
    }

    private func advance(_ solver: ColoredSolver, _ frames: Int) throws {
        for _ in 0..<frames {
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
        }
    }

    /// The budgets admit a world's joint rows first, then its contacts in contact order, greedily
    /// (a later block that fits is admitted after an earlier one that did not) or, run to run, by
    /// the prefix of what was requested. The expected drops and overflow flags are the ones the
    /// single-thread reservation produced (035f800) before the threadgroup shared it; the pile
    /// diverges from them within a frame if any admission differs.
    func testFamilyBudgetsAdmitTheSameRowsAsTheSerialReservation() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // Dropped contacts as ranges ("21,23-291"), then the overflow flags of each world.
        func ranges(_ drops: [Bool]) -> String {
            var parts: [String] = [], i = 0
            while i < drops.count {
                guard drops[i] else { i += 1; continue }
                var j = i
                while j + 1 < drops.count && drops[j + 1] { j += 1 }
                parts.append(i == j ? "\(i)" : "\(i)-\(j)")
                i = j + 1
            }
            return parts.joined(separator: ",")
        }
        var observed: [String] = []
        for runToRun in [false, true] {
            let input = try pile {
                $0.constraintFamilies = .init(articulation: 1, freeBody: 60)
                $0.deterministic = runToRun ? .runToRun : .notGuaranteed
            }
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            for frames in [1, 9, 30] {
                try advance(solver, frames)
                observed.append(ranges(solver.contactFamilyDrops()) + " / " + solver.constraintOverflow().map(String.init).joined(separator: ","))
            }
        }
        // Colored and serial modes share the narrow phase, so an approaching box pair keeps up to
        // eight clipped face witnesses as the serial producer does. That changes the contact order
        // these indices refer to; the budget kernels themselves are unchanged.
        let expected: [String] = [
            "20-32,34-460 / 5,0",
            "35-38,40-213,215-235,237-293,296-312,314-424,426-436 / 5,0",
            "21-101,103-187,189-196,199-212,216-274,276-308,311-520 / 5,0",
            "20-460 / 5,0",
            "32-70,72-220,223-300,303-430,432-442 / 5,0",
            "20-539 / 5,0",
        ]
        XCTAssertEqual(observed, expected)
        // Contacts were dropped, and both the joint rows (1) and the contacts (4) overflowed.
        XCTAssertTrue(expected.allSatisfy { $0.hasSuffix(" / 5,0") && !$0.hasPrefix(" ") }, "\(expected)")
    }

    /// The ordered coloring (longest blocks first, and the run-to-run order) colors in parallel
    /// rounds: no exact color may hold two contacts on one moving body, and the poses repeat bit for
    /// bit from run to run.
    func testOrderedColorsShareNoBodyAndRepeatRunToRun() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for order in [SteelPropagationColorOrder.contact] {
            let input = try pile {
                $0.deterministic = .runToRun
                $0.propagationColorOrder = order
            }
            var runs: [[UInt32]] = []
            for run in 0..<3 {
                let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device,
                                               keepsGPUWarm: run > 0)
                for frame in 0..<40 {
                    try advance(solver, 1)
                    guard frame % 13 == 0 else { continue }
                    let (pairs, exact) = solver.contactBodies()
                    let colors = solver.propagationContactColors()
                    XCTAssertGreaterThan(colors.count, 1)
                    var colored = 0
                    for (color, contacts) in colors.enumerated() {
                        colored += contacts.count
                        guard color < exact else { continue }
                        let bodies = contacts.flatMap { [pairs[$0].x, pairs[$0].y] }.filter { $0 >= 0 }
                        XCTAssertEqual(Set(bodies).count, bodies.count, "\(order), frame \(frame), color \(color)")
                    }
                    XCTAssertGreaterThan(colored, 30, "\(order), frame \(frame)")
                }
                runs.append(solver.bodyPoses(world: 0).map(\.bitPattern))
            }
            XCTAssertEqual(runs[0], runs[1], "\(order)")
            XCTAssertEqual(runs[0], runs[2], "\(order)")
        }
    }
}
