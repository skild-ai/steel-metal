import Foundation
@testable import SteelMetal
import SteelNewtonScene
import SteelSceneIO
import XCTest

/// Capture the independent JavaScript packer with Tools/reference/capture_colored_packing.mjs.
final class ColoredScenePackerTests: XCTestCase {
    struct Reference: Decodable {
        struct Buffer: Decodable {
            var size: Int
            var file: String?
        }
        struct Parameters: Decodable {
            var baumgarte, maxDepenetration, warmScale, regularization: Float
            var targetFrames, driven, integralCount: UInt32
        }
        var revision: String?
        var uniformFile: String?
        var constants: [String: Double]
        var buffers: [String: Buffer]
        var params: Parameters
        var substeps, iterations: Int
    }

    func testPackingMatchesTheReferenceForEveryScene() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let scenes = environment["STEEL_COLORED_SCENES"], let reference = environment["STEEL_COLORED_REFERENCE"]
        else {
            throw XCTSkip("set STEEL_COLORED_SCENES and STEEL_COLORED_REFERENCE to compare independent packed inputs")
        }
        let root = URL(fileURLWithPath: reference)
        let names = try FileManager.default.contentsOfDirectory(atPath: reference).sorted().filter {
            FileManager.default.fileExists(atPath: root.appendingPathComponent($0 + "/manifest.json").path)
        }
        XCTAssertFalse(names.isEmpty, "no reference manifests")
        var matched = 0, variants = 0
        for name in names {
            var folder = root.appendingPathComponent(name)
            var input = try ColoredSceneInput(
                newtonScene: SteelScene.load(from: URL(fileURLWithPath: scenes).appendingPathComponent(name)))
            if input.options.warmStart && input.shapes.contains(where: { $0.torsionRadius > 0 }) {
                XCTAssertThrowsError(try ColoredScenePacker.pack(input, capacities: .reference, sequenced: nil), name) {
                    guard case ColoredSceneError.unsupported(let reason) = $0 else { return XCTFail("\(name): \($0)") }
                    XCTAssertEqual(reason, "articulated contact torsion requires contact_warmstart=false", name)
                }
                input.options.warmStart = false
                folder = folder.appendingPathComponent("cold-contacts")
                variants += 1
            }
            let ref = try JSONDecoder().decode(
                Reference.self, from: Data(contentsOf: folder.appendingPathComponent("manifest.json")))
            let packed = try ColoredScenePacker.pack(input, capacities: .reference, sequenced: nil)
            let differences = try Self.differences(packed, ref, folder: folder)
            if differences.isEmpty { matched += 1 } else { XCTFail("\(name): " + differences.joined(separator: "; ")) }
        }
        print("packer: \(matched) of \(names.count) references matched, including \(variants) cold-contact variants of rejected authored scenes")
    }

    // The WebGPU offsets define the reference table lengths. SF and pose offsets count float4s,
    // SU offsets count uint32s and articulation offsets count floats. SF_PATH may be empty and
    // share its offset with SF_LOOP, so preserve their declared order.
    static let floatTables = [
        "SF_BODY", "SF_SHAPE", "SF_HAABB", "SF_VERTS", "SF_FPLANE", "SF_LINK", "SF_DOF", "SF_PATH", "SF_LOOP",
        "SF_MIMIC", "SF_CTRL",
    ]
    static let wordTables = ["SU_HULL", "SU_FACE", "SU_FV", "SU_HEDGE", "SU_EDGE", "SU_ART", "SU_ACON", "SU_FILTER"]

    static func differences(_ packed: ColoredPackedScene, _ ref: Reference, folder: URL) throws -> [String] {
        let rc = ref.constants, nc = packed.constants
        let additions = ColoredScenePacker.additions
        var differences: [String] = []
        if let revision = ref.revision, revision != "066488d6752472e4efab89bbd7416d9d69a192f5" {
            differences.append("unexpected WebGPU revision")
        }
        let buffers = Set(ref.buffers.keys).subtracting(additions.omittedBuffers)
        if Set(packed.buffers.keys.map(\.rawValue)) != buffers { differences.append("buffer inventory") }

        // Compare every shared physical specialization. The two backends have separate row,
        // scheduling and storage layouts. Each table below is read at its own declared address.
        for (key, reference) in rc.sorted(by: { $0.key < $1.key }) {
            if ["SF_", "SU_", "A_", "S_"].contains(where: { key.hasPrefix($0) })
                || additions.omittedConstants.contains(key) || additions.ownLayout.constants.contains(key)
            {
                continue
            }
            var expected = reference
            switch key {
            case "DHDR", "DPS":
                // Native dense rows additionally hold adhesion, observation and cone data.
                expected += (nc["ADHESION"] ?? 0) + 12 * (nc["OBSERVE"] ?? 0) + 6 * (nc["DENSE_CONE"] ?? 0)
            case "VLIM_FREE":
                // WebGPU checks whether a velocity-limit array exists. Native only enables
                // this switch for an actual cap; the per-body limits are also checked below.
                // Derive the expected native switch directly from the WebGPU body records below.
                continue
            case "F_JL_GAP", "F_JL_SPEED":
                // Newton 8e248b6 uses an unbounded automatic gate in row drive mode;
                // the older WebGPU solver always uses its speed-aware automatic gate.
                if rc["DRIVE_ROWS"] == 1 && rc["F_JL_SPEED"] == 2 {
                    expected = key == "F_JL_GAP" ? 1e30 : 0
                }
            default: break
            }
            if nc[key].map(Float.init) != Float(expected) { differences.append("constant \(key)") }
        }
        // Scratch layout differs by backend. Check its native contracts in addition to the
        // zero initial state below, including the gravity slot after the poses and AABBs.
        func size(_ buffer: ColoredBuffer) -> Double { Double(packed.buffers[buffer]?.size ?? -1) }
        if let rows = nc["ROWS"], let contacts = rc["MAXC"], size(.rows) != contacts * (rows + 3) * 16 {
            differences.append("rows capacity")
        }
        if let issue = warmLayoutDifference(
            reference: rc, referenceBytes: ref.buffers[ColoredBuffer.warmStart.rawValue]?.size,
            native: nc, nativeBytes: packed.buffers[.warmStart]?.size)
        {
            differences.append(issue)
        }
        if let bytes = ref.buffers["poses"]?.size {
            if nc["P_WORLD_GRAVITY"] != Double(bytes) / 16 || size(.poses) != Double(bytes + 16) {
                differences.append("poses gravity slot")
            }
        }
        if !nc.filter({ $0.key.hasPrefix("S_") }).values.allSatisfy({ $0 >= 0 && $0 * 4 <= size(.schedule) }) {
            differences.append("schedule extent")
        }
        if let uniformFile = ref.uniformFile {
            let uniform = try Data(contentsOf: folder.appendingPathComponent(uniformFile))
            if uniform.count == 112 {
                let raw = words(uniform, bytes: uniform.count)
                let frame = 1 / packed.framesPerSecond
                if raw[0] != Float(frame / Double(packed.substeps)).bitPattern || raw[5] != Float(frame).bitPattern
                    || raw[3] != UInt32(packed.iterations)
                    || [raw[8], raw[9], raw[10]]
                        != [Float(packed.gravity.x), Float(packed.gravity.y), Float(packed.gravity.z)].map(\.bitPattern)
                {
                    differences.append("uniform timestep, iterations or gravity")
                }
            } else {
                differences.append("WebGPU uniform size")
            }
        }
        let p = ref.params
        if packed.settings
            != ColoredStepSettings(
                baumgarte: p.baumgarte, maxDepenetration: p.maxDepenetration,
                warmStartScale: p.warmScale, targetFrames: p.targetFrames, drivenDofs: p.driven,
                integralCount: p.integralCount,
                regularization: p.regularization) || packed.substeps != ref.substeps
            || packed.iterations != ref.iterations
        {
            differences.append("initial step parameters")
        }
        for buffer in ColoredBuffer.allCases {
            guard let entry = ref.buffers[buffer.rawValue], let contents = packed.buffers[buffer] else { continue }
            let expected = try entry.file.map { try Data(contentsOf: folder.appendingPathComponent($0)) }
            guard entry.size > 0, entry.size.isMultiple(of: 16), expected.map({ $0.count == entry.size }) ?? true,
                contents.size > 0, contents.size.isMultiple(of: 16),
                contents.initial.map({ $0.count == contents.size }) ?? true
            else {
                differences.append("\(buffer.rawValue) size or alignment")
                continue
            }
            let keys: [String]
            var unit = 1
            switch buffer {
            case .sceneFloats:
                keys = floatTables
                unit = 4
            case .sceneWords: keys = wordTables
            case .articulations: keys = rc.keys.filter { $0.hasPrefix("A_") }.sorted { rc[$0]! < rc[$1]! }
            case .poses:
                keys = ["P_BODY", "P_SHAPE", "P_AABB", "P_PREV"]
                unit = 4
            case .rows, .schedule, .warmStart, .counters:
                // These arenas start empty and have different hardware/scheduling layouts.
                if expected?.contains(where: { $0 != 0 }) == true
                    || contents.initial?.contains(where: { $0 != 0 }) == true
                {
                    differences.append("\(buffer.rawValue) scratch starts nonzero")
                }
                continue
            default:
                if entry.size != contents.size
                    || (expected ?? Data(count: entry.size)) != (contents.initial ?? Data(count: contents.size))
                {
                    differences.append("\(buffer.rawValue) initial contents or size")
                }
                continue
            }
            let old = words(expected, bytes: entry.size)
            let new = words(contents.initial, bytes: contents.size)
            if buffer == .sceneFloats, let nb = rc["NB"].flatMap(Int.init(exactly:)),
                let body = rc["SF_BODY"].flatMap(Int.init(exactly:)), body >= 0, nb >= 0,
                body * 4 + nb * 32 <= old.count
            {
                let limited = (0..<nb).contains {
                    let offset = body * 4 + $0 * 32
                    return Float(bitPattern: old[offset + 19]) > 0 || Float(bitPattern: old[offset + 23]) > 0
                }
                if nc["VLIM_FREE"] != (limited ? 1 : 0) { differences.append("constant VLIM_FREE") }
            }
            for (i, key) in keys.enumerated() {
                guard let r = rc[key].flatMap(Int.init(exactly:)), let n = nc[key].flatMap(Int.init(exactly:)),
                    let next = i + 1 == keys.count ? old.count / unit : rc[keys[i + 1]].flatMap(Int.init(exactly:)),
                    r >= 0, r <= next, next <= old.count / unit, n >= 0, n <= new.count / unit
                else {
                    differences.append("\(key) offset")
                    continue
                }
                var count = (next - r) * unit
                if key == "SU_FILTER", let shapes = rc["NS"].flatMap(Int.init(exactly:)) {
                    count = (shapes * shapes + 31) / 32  // trailing alignment is private
                }
                if let issue = tableDifference(
                    key, old: old, at: r * unit, new: new, at: n * unit, count: count,
                    rowDrives: rc["DRIVE_ROWS"] == 1)
                {
                    differences.append(issue)
                }
            }
        }
        return differences
    }

    static func warmLayoutDifference(
        reference: [String: Double], referenceBytes: Int?, native: [String: Double], nativeBytes: Int?
    ) -> String? {
        guard let points = reference["WH"], let anchors = reference["AH"],
            let contacts = reference["MAXC"], let dense = reference["MAXDENSE"],
            let patches = reference["PATCH"], patches == 0 || patches == 1,
            let referenceBytes, let nativeBytes else { return "warm layout inputs" }
        // WebGPU's wgsl.js puts two generations of keys after the point histories, then
        // a 14-word value for each key. sim.js allocates exactly that many bytes.
        let slots = 2 * anchors
        let valuesStart = 10 * points + slots
        let referenceWords = valuesStart + slots * 14
        if Double(referenceBytes) != 4 * referenceWords { return "WebGPU warm capacity" }

        // Native patch records append two float3 support witnesses, two leaf IDs and
        // two material coefficients. Its contact identity table follows both generations.
        guard let stride = native["AVN"], stride == 14 + patches * (6 + 2 + 2 + 2) else {
            return "native warm anchor stride"
        }
        guard let records = native["AVCOUNT"], records == (patches == 1 ? contacts : anchors) else {
            return "native warm contact capacity"
        }
        let identityStart = valuesStart + 2 * records * stride
        return Double(nativeBytes) == 4 * (identityStart + 6 * (contacts + dense)) ? nil : "native warm capacity"
    }

    func testWarmLayoutDetectsCorruptReferenceAndNativeAllocations() {
        // 20 point-history words, four keys and four WebGPU anchor records; native also
        // reserves 18 words for the identities of two ordinary rows and one dense row.
        var reference: [String: Double] = ["WH": 2, "AH": 2, "MAXC": 2, "MAXDENSE": 1, "PATCH": 0]
        func issue(_ stride: Double, _ nativeBytes: Int, referenceBytes: Int = 320) -> String? {
            Self.warmLayoutDifference(reference: reference, referenceBytes: referenceBytes,
                                      native: ["AVN": stride, "AVCOUNT": 2], nativeBytes: nativeBytes)
        }
        XCTAssertNil(issue(14, 392))
        reference["PATCH"] = 1
        XCTAssertNil(issue(26, 584))
        XCTAssertEqual(issue(26, 584, referenceBytes: 336), "WebGPU warm capacity")
        XCTAssertEqual(issue(26, 584 - 72), "native warm capacity")  // missing identity suffix
        XCTAssertEqual(issue(26, 584 - 40), "native warm capacity")  // one unextended slot
        XCTAssertEqual(issue(14, 392), "native warm anchor stride")  // size and stride corrupted together
    }

    static func words(_ data: Data?, bytes: Int) -> [UInt32] {
        var result = Array(repeating: UInt32(0), count: bytes / 4)
        if let data { _ = result.withUnsafeMutableBytes { data.copyBytes(to: $0) } }
        return result
    }

    static func tableDifference(
        _ key: String, old: [UInt32], at r: Int, new: [UInt32], at n: Int, count: Int,
        rowDrives: Bool
    ) -> String? {
        guard r >= 0, n >= 0, count >= 0, r <= old.count - count, n <= new.count - count else { return "\(key) extent" }
        for i in 0..<count {
            var expected = old[r + i]
            let actual = new[n + i]
            if key == "SF_DOF" && i % 20 == 19 {
                // WebGPU leaves this lane zero. Native clamps augmented effort on scalar DOFs.
                if expected != 0 { return "\(key)[\(i)] reference reserved lane" }
                expected = !rowDrives && Float(bitPattern: old[r + i - 8]) == 1 ? Float(1).bitPattern : 0
            }
            if expected == actual { continue }
            if key == "SF_SHAPE" && i % 28 == 25
                && Float(bitPattern: old[r + i - 1]) == Float(ColoredSceneInput.Geometry.cylinder.rawValue)
            {
                // The native radial hull extent includes y. WebGPU takes the largest x.
                // For these exported circular hulls they agree to one binary32 ULP.
                if Float(bitPattern: expected).nextUp.bitPattern == actual { continue }
            }
            return "\(key)[\(i)] native 0x\(String(actual, radix: 16)), WebGPU-derived 0x\(String(expected, radix: 16))"
        }
        return nil
    }

    func testSharedTablesDetectCorruptPhysicsAndOffsets() {
        let values = [Float(1).bitPattern, Float(2).bitPattern]
        for table in ["SF_BODY", "SF_SHAPE", "SF_DOF", "SU_FACE", "SU_FILTER", "P_BODY", "A_QD"] {
            var relocated = [UInt32(0)] + values
            XCTAssertNil(
                Self.tableDifference(table, old: values, at: 0, new: relocated, at: 1, count: 2, rowDrives: false))
            relocated[2] ^= 1
            XCTAssertNotNil(
                Self.tableDifference(table, old: values, at: 0, new: relocated, at: 1, count: 2, rowDrives: false))
            XCTAssertNotNil(
                Self.tableDifference(table, old: values, at: 0, new: relocated, at: 0, count: 2, rowDrives: false))
            XCTAssertNotNil(
                Self.tableDifference(table, old: values, at: 0, new: relocated, at: 2, count: 2, rowDrives: false))
        }
        var scalar = Array(repeating: UInt32(0), count: 20)
        scalar[11] = Float(1).bitPattern
        XCTAssertNotNil(
            Self.tableDifference("SF_DOF", old: scalar, at: 0, new: scalar, at: 0, count: 20, rowDrives: false))
    }
}
