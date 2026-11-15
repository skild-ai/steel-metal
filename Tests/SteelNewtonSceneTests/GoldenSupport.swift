import Foundation
import SteelNewtonScene
import simd
import SteelNewtonScene
import SteelCore
import SteelMetal
import SteelScene
import SteelSceneIO
import XCTest

// Reading Newton's goldens in place (Conformance/golden, see Conformance/README.md) and replaying
// them through a compiled scene.

/// The package root, from this file's path: Tests/SteelSceneTests/<file>.swift.
let packageRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()
/// `STEEL_GOLDEN_ROOT` points the replays at another export (`export_golden.py --out DIR`), for
/// experiments against Newton runs with changed options; the tolerances stay those of the goldens.
let goldenRoot =
    ProcessInfo.processInfo.environment["STEEL_GOLDEN_ROOT"].map { URL(fileURLWithPath: $0) }
    ?? packageRoot.appendingPathComponent("Conformance/golden")

struct GoldenMeta: Decodable {
    struct Event: Decodable {
        var after_step: Int
        var type: String
        var worlds: [Int]
    }
    struct ArrayInfo: Decodable {
        var name: String
        var dtype: String
        var shape: [Int]
        var offset: Int
        var nbytes: Int
    }
    struct TrajectoryInfo: Decodable {
        var file: String
        var arrays: [ArrayInfo]
    }
    var dt: Double
    var steps: Int
    var events: [Event]
    var trajectory: TrajectoryInfo
}

/// One golden folder.
struct Golden {
    let name: String
    let folder: URL
    let meta: GoldenMeta
    let data: Data

    init(_ name: String) throws {
        self.name = name
        folder = goldenRoot.appendingPathComponent(name)
        meta = try JSONDecoder().decode(
            GoldenMeta.self,
            from: Data(contentsOf: folder.appendingPathComponent("golden.json")))
        data = try Data(contentsOf: folder.appendingPathComponent(meta.trajectory.file))
    }

    func scene() throws -> SteelScene { try SteelScene.load(from: folder) }

    func floats(_ name: String) -> (values: [Float], shape: [Int]) {
        let info = meta.trajectory.arrays.first { $0.name == name }!
        precondition(info.dtype == "float32")
        let count = info.nbytes / 4
        let values = data.withUnsafeBytes { raw -> [Float] in
            (0..<count).map { i in
                Float(bitPattern: raw.loadUnaligned(fromByteOffset: info.offset + 4 * i, as: UInt32.self).littleEndian)
            }
        }
        return (values, info.shape)
    }

    /// Rows 0...steps of the golden in the same layout a replay produces.
    func trajectory() -> Trajectory {
        let q = floats("joint_q"), qd = floats("joint_qd"), bq = floats("body_q"), bqd = floats("body_qd")
        let rows = q.shape[0]
        let nq = q.shape.count > 1 ? q.shape[1] : 0
        let nd = qd.shape.count > 1 ? qd.shape[1] : 0
        let nb = bq.shape[1]
        var t = Trajectory()
        for r in 0..<rows {
            t.jointQ.append(Array(q.values[(r * nq)..<((r + 1) * nq)]))
            t.jointQd.append(Array(qd.values[(r * nd)..<((r + 1) * nd)]))
            t.bodies.append(
                (0..<nb).map { b in
                    let p = (r * nb + b) * 7, v = (r * nb + b) * 6
                    return NewtonBodyState(
                        position: F3(bq.values[p], bq.values[p + 1], bq.values[p + 2]),
                        rotation: Quat(
                            ix: bq.values[p + 3], iy: bq.values[p + 4], iz: bq.values[p + 5], r: bq.values[p + 6]),
                        linearVelocity: F3(bqd.values[v], bqd.values[v + 1], bqd.values[v + 2]),
                        angularVelocity: F3(bqd.values[v + 3], bqd.values[v + 4], bqd.values[v + 5]))
                })
        }
        return t
    }
}

struct Trajectory {
    var jointQ: [[Float]] = []
    var jointQd: [[Float]] = []
    var bodies: [[NewtonBodyState]] = []
    var rows: Int { jointQ.count }

    /// With `STEEL_GOLDEN_DUMP=DIR`, writes `DIR/<name>.<backend>.bin`: per row the bodies'
    /// px py pz qx qy qz qw vx vy vz wx wy wz as little-endian float32 (for diagnosis next to
    /// `trajectory.bin`).
    func dumpIfRequested(_ name: String, _ backend: Backend) {
        guard let dir = ProcessInfo.processInfo.environment["STEEL_GOLDEN_DUMP"] else { return }
        var values: [Float] = []
        for row in bodies {
            for b in row {
                values += [
                    b.position.x, b.position.y, b.position.z, b.rotation.imag.x, b.rotation.imag.y,
                    b.rotation.imag.z, b.rotation.real, b.linearVelocity.x, b.linearVelocity.y,
                    b.linearVelocity.z, b.angularVelocity.x, b.angularVelocity.y, b.angularVelocity.z,
                ]
            }
        }
        let url = URL(fileURLWithPath: dir).appendingPathComponent("\(name).\(backend == .cpu ? "cpu" : "metal").bin")
        try? values.withUnsafeBytes { Data($0) }.write(to: url)
    }
}

/// The metrics of `check_golden.diff_series`.
enum Metric: String, CaseIterable {
    case bodyPos = "body_pos", bodyRot = "body_rot", bodyLinVel = "body_lin_vel"
    case bodyAngVel = "body_ang_vel", jointQ = "joint_q", jointQd = "joint_qd"
}

struct Tolerance {
    let horizon: Int
    let accumulated: [Metric: Double]
    let oneStep: [Metric: Double]

    static func load(_ scene: String) throws -> Tolerance {
        let url = packageRoot.appendingPathComponent("Conformance/tolerances.json")
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        let s = (json["scenes"] as! [String: Any])[scene] as! [String: Any]
        func table(_ key: String) -> [Metric: Double] {
            let t = s[key] as! [String: Double]
            return Dictionary(uniqueKeysWithValues: Metric.allCases.map { ($0, t[$0.rawValue]!) })
        }
        return Tolerance(horizon: s["horizon"] as! Int, accumulated: table("accumulated"), oneStep: table("one_step"))
    }
}

/// Rotation angle between two quaternions (robust near zero), as check_golden._rotation_angle.
func rotationAngle(_ a: Quat, _ b: Quat) -> Double {
    let qa = simd_quatd(ix: Double(a.imag.x), iy: Double(a.imag.y), iz: Double(a.imag.z), r: Double(a.real)).normalized
    let qb = simd_quatd(ix: Double(b.imag.x), iy: Double(b.imag.y), iz: Double(b.imag.z), r: Double(b.real)).normalized
    let rel = qa.conjugate * qb
    return 2 * atan2(simd_length(rel.imag), abs(rel.real))
}

/// Per-row deviation between two trajectories. Quaternion coordinates in joint_q are compared up to
/// sign (q and -q are the same rotation; the sign is not part of the state's meaning).
func deviation(_ a: Trajectory, _ b: Trajectory, row r: Int, quaternionStarts: [Int]) -> [Metric: Double] {
    var m: [Metric: Double] = [:]
    let ba = a.bodies[r], bb = b.bodies[r]
    m[.bodyPos] = zip(ba, bb).map { Double(simd_length($0.position - $1.position)) }.max() ?? 0
    m[.bodyRot] = zip(ba, bb).map { rotationAngle($0.rotation, $1.rotation) }.max() ?? 0
    m[.bodyLinVel] = zip(ba, bb).map { Double(simd_length($0.linearVelocity - $1.linearVelocity)) }.max() ?? 0
    m[.bodyAngVel] = zip(ba, bb).map { Double(simd_length($0.angularVelocity - $1.angularVelocity)) }.max() ?? 0
    var qa = a.jointQ[r]
    let qb = b.jointQ[r]
    for s in quaternionStarts {
        let dot = (0..<4).reduce(Float(0)) { $0 + qa[s + $1] * qb[s + $1] }
        if dot < 0 { for k in 0..<4 { qa[s + k] = -qa[s + k] } }
    }
    m[.jointQ] = zip(qa, qb).map { Double(abs($0 - $1)) }.max() ?? 0
    m[.jointQd] = zip(a.jointQd[r], b.jointQd[r]).map { Double(abs($0 - $1)) }.max() ?? 0
    return m
}

/// The outcome of comparing a replay with a golden over rows 0...horizon.
struct Comparison: CustomStringConvertible {
    let golden: String
    let backend: String
    let horizon: Int
    /// Max of each metric over rows 0...horizon, and the row where it occurs.
    var maxima: [Metric: (value: Double, row: Int)] = [:]
    /// First row (and value) where each metric leaves its tolerance.
    var firstExceed: [Metric: (row: Int, value: Double, tolerance: Double)] = [:]
    /// Metric that leaves tolerance first (earliest row; ties in Metric order).
    var first: (metric: Metric, row: Int, value: Double, tolerance: Double)? {
        Metric.allCases.compactMap { m in firstExceed[m].map { (m, $0.row, $0.value, $0.tolerance) } }
            .min { $0.1 < $1.1 }
    }
    var passed: Bool { firstExceed.isEmpty }

    var description: String {
        var s = "\(golden) [\(backend)] rows 0...\(horizon): " + (passed ? "PASS" : "FAIL")
        if let f = first {
            s += String(
                format: "; first out of tolerance: %@ at step %d (%.3g > %.3g)", f.metric.rawValue, f.row, f.value,
                f.tolerance)
        }
        s +=
            "; max "
            + Metric.allCases.map { m in
                String(format: "%@ %.3g@%d", m.rawValue, maxima[m]?.value ?? 0, maxima[m]?.row ?? 0)
            }.joined(separator: ", ")
        return s
    }
}

func compare(
    _ replay: Trajectory, _ golden: Trajectory, tolerance: [Metric: Double], horizon: Int,
    quaternionStarts: [Int], name: String, backend: String
) -> Comparison {
    var c = Comparison(golden: name, backend: backend, horizon: horizon)
    for r in 0...min(horizon, replay.rows - 1, golden.rows - 1) {
        let d = deviation(replay, golden, row: r, quaternionStarts: quaternionStarts)
        for m in Metric.allCases {
            let v = d[m]!
            if v > (c.maxima[m]?.value ?? -1) { c.maxima[m] = (v, r) }
            if v > tolerance[m]! && c.firstExceed[m] == nil { c.firstExceed[m] = (r, v, tolerance[m]!) }
        }
    }
    return c
}

// MARK: Replays

enum Backend: String { case cpu = "CPU", metal = "Metal serial" }

/// What a replay does at a golden's reset event.
enum ResetHandling {
    /// Write the initial joint state of the reset worlds back, keep all solver history. Steel has no
    /// masked history reset; Newton's skipped-reset leak is 1e-6 m (RESET.md), below tolerance.
    case writeStateOnly
}

/// Steps a compiled scene for `steps` steps on one backend and records every row in Newton layout,
/// applying the golden's reset events.
func replay(_ compiled: CompiledScene, steps: Int, events: [GoldenMeta.Event], backend: Backend) throws -> Trajectory {
    let model = compiled.model
    let kinematics = SteelCPUSolver(model: model, options: compiled.options, capacity: compiled.capacity)
    var state = compiled.initialState
    var out = Trajectory()
    func record() {
        out.jointQ.append(compiled.newtonJointQ(state))
        out.jointQd.append(compiled.newtonJointQd(state))
        out.bodies.append(compiled.newtonBodyStates(kinematics.worldBodyStates(state)))
    }
    let initialQ = compiled.newtonJointQ(compiled.initialState)
    let initialQd = compiled.newtonJointQd(compiled.initialState)
    let dt = Float(compiled.dt)
    record()
    switch backend {
    case .cpu:
        let solver = SteelCPUSolver(
            model: model, options: compiled.options, capacity: compiled.capacity,
            articulatedContactResponse: compiled.articulatedContactResponse)
        for k in 1...steps {
            try solver.stepChecked(&state, dt: dt)
            for e in events where e.after_step == k && e.type == "reset" {
                compiled.write(newtonJointQ: initialQ, jointQd: initialQd, into: &state, worlds: Set(e.worlds))
            }
            record()
        }
    case .metal:
        let solver = try SteelMetalSolver(
            model: model, options: compiled.options, capacity: compiled.capacity,

            articulatedContactResponse: compiled.articulatedContactResponse)
        solver.upload(state, resetSolverHistory: true)
        for k in 1...steps {
            try solver.run(steps: 1, dt: dt)
            solver.download(into: &state)
            for e in events where e.after_step == k && e.type == "reset" {
                compiled.write(newtonJointQ: initialQ, jointQd: initialQd, into: &state, worlds: Set(e.worlds))
                solver.upload(state)
            }
            record()
        }
    }
    return out
}

/// Teacher-forced replay: from golden row k, one step, compared with row k + 1. Exact only for
/// scenes without solver history between steps (no contacts).
func oneStepReplay(_ compiled: CompiledScene, golden: Trajectory, steps: Int, backend: Backend) throws -> Trajectory {
    let model = compiled.model
    let kinematics = SteelCPUSolver(model: model, options: compiled.options, capacity: compiled.capacity)
    var out = Trajectory()
    var state = compiled.initialState
    let dt = Float(compiled.dt)
    let cpu = SteelCPUSolver(model: model, options: compiled.options, capacity: compiled.capacity)
    let metal =
        backend == .metal
        ? try SteelMetalSolver(model: model, options: compiled.options, capacity: compiled.capacity)
        : nil
    func record() {
        out.jointQ.append(compiled.newtonJointQ(state))
        out.jointQd.append(compiled.newtonJointQd(state))
        out.bodies.append(compiled.newtonBodyStates(kinematics.worldBodyStates(state)))
    }
    record()
    for k in 0..<steps {
        compiled.write(newtonJointQ: golden.jointQ[k], jointQd: golden.jointQd[k], into: &state)
        if let metal {
            metal.upload(state, resetSolverHistory: true)
            try metal.run(steps: 1, dt: dt)
            metal.download(into: &state)
        } else {
            cpu.resetHistory()
            try cpu.stepChecked(&state, dt: dt)
        }
        record()
    }
    return out
}
