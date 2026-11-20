import Metal
import simd
import SteelCore

public enum SteelContactMatching: Int32, Sendable {
    case disabled, latest, sticky

    public static let defaultPositionThreshold: Float = 0.0005
    public static let defaultNormalDotThreshold: Float = 0.995

    func configurationError(position: Float, normalDot: Float, bodyFrame: Bool,
                            reduction: SteelContactReductionPolicy) -> String? {
        // Both the CPU and Metal compare squared distances in Float.
        guard position >= 0, position == 0 || (position * position).isNormal else {
            return "contact_matching_pos_threshold must be nonnegative with a representable squared distance"
        }
        guard (-1...1).contains(normalDot) else { return "contact_matching_normal_dot_threshold must lie in [-1, 1]" }
        if self == .disabled {
            if bodyFrame { return "contact_matching_body_frame requires latest or sticky contact_matching" }
            if position != Self.defaultPositionThreshold { return "contact_matching_pos_threshold requires latest or sticky contact_matching" }
            if normalDot != Self.defaultNormalDotThreshold { return "contact_matching_normal_dot_threshold requires latest or sticky contact_matching" }
        }
        if self == .sticky && reduction == .spatialExtremes {
            return "sticky contact matching is incompatible with body-pair reduction"
        }
        return nil
    }

    public init?(newton value: String) {
        switch value {
        case "disabled": self = .disabled
        case "latest": self = .latest
        case "sticky": self = .sticky
        default: return nil
        }
    }
}

/// A detected contact and its index in the preceding generation. Negative values
/// distinguish an absent shape pair (-1) from a broken geometric match (-2).
public struct SteelContactMatch: Sendable {
    public let world, shapeA, shapeB, index, previousIndex: Int
    public let feature: UInt32
}

public struct SteelContactMatchReport: Sendable {
    public var current: [SteelContactMatch] = []
    public var broken: [SteelContactMatch] = []
    public var newIndices: [Int] { current.filter { $0.previousIndex < 0 }.map(\.index) }
}

extension SteelMetalSolver {
    public func contactMatchReport() throws -> SteelContactMatchReport {
        guard let contactMatcher else { throw SteelConfigurationError.unsupported("contact matching is disabled") }
        return contactMatcher.report()
    }
}

extension SteelCPUSolver {
    struct MatchWitness {
        let pair: SIMD3<Int32>
        let feature: UInt32
        var a, b, n, localA, localB, normalA, normalB: F3
        let poseA, poseB: Transform
        let flip: Bool
        let slot: Int
        var impulse: F3 = .zero
        var center: F3 { (a+b)*0.5 }
    }

    public func contactMatchReport() throws -> SteelContactMatchReport {
        guard options.contactMatching != .disabled else { throw SteelConfigurationError.unsupported("contact matching is disabled") }
        return matchReport
    }

    func matchPoints(_ points: [ContactPoint]) -> [ContactPoint] {
        guard options.contactMatching != .disabled else { return points }
        let old = previousMatchWitnesses
        let oldPairs = Dictionary(grouping: old.indices, by: { old[$0].pair })
        var current = points.map { c -> MatchWitness in
            let bodyA = c.bodyA >= 0 ? bodyQ[c.bodyA] : .identity, bodyB = c.bodyB >= 0 ? bodyQ[c.bodyB] : .identity
            let pairId = c.identity / SteelWarmLayout.contactsPerPair
            var a: Int, b: Int
            var feature = c.producerFeature ?? UInt32(c.identity % SteelWarmLayout.contactsPerPair)
            if let shapes = c.externalShapes {
                (a,b,feature) = contactIdentity(Int(shapes.x), Int(shapes.y), feature: feature, sources: model.contactShapeSources)
            } else {
                a = model.builtInShapeID(body: Int(pairBodyA[pairId]))
                b = model.builtInShapeID(body: Int(pairBodyB[pairId]))
            }
            let flip = b < a, qa = flip ? bodyB : bodyA, qb = flip ? bodyA : bodyB
            let pa = flip ? c.pointB : c.pointA, pb = flip ? c.pointA : c.pointB, n = flip ? -c.normal : c.normal
            return MatchWitness(pair: SIMD3(Int32(c.world),Int32(min(a,b)),Int32(max(a,b))), feature: feature, a: pa,b: pb,n: n,
                localA: qa.inverse.point(pa), localB: qb.inverse.point(pb), normalA: qa.inverse.vector(n), normalB: qb.inverse.vector(n),
                poseA: qa, poseB: qb, flip: flip, slot: c.identity)
        }
        func order(_ list: [MatchWitness]) -> [Int] {
            list.indices.sorted { i,j in
                for k in 0..<3 where list[i].pair[k] != list[j].pair[k] { return list[i].pair[k] < list[j].pair[k] }
                return list[i].feature != list[j].feature ? list[i].feature < list[j].feature : i < j
            }
        }
        let oldRanks = Dictionary(uniqueKeysWithValues: order(old).enumerated().map { ($0.element,$0.offset) })
        let currentOrder = order(current)
        let limit = options.matchPositionThreshold * options.matchPositionThreshold, dot = options.matchNormalDotThreshold
        var matches = [Int](repeating: -1,count: current.count)
        var claims: [Int: (index: Int, distance: Float)] = [:]
        for i in currentOrder {
            let x = current[i]
            guard let candidates = oldPairs[x.pair] else { continue }
            var best = -2, distance = limit
            for j in candidates {
                let y = old[j]
                var d: Float = simd_dot(x.n,y.n) >= dot ? simd_distance_squared(x.center,y.center) : .infinity
                if options.matchBodyFrame && simd_dot(x.normalA,y.normalA) >= dot && simd_dot(x.normalB,y.normalB) >= dot {
                    d = min(d,max(simd_distance_squared(x.localA,y.localA),simd_distance_squared(x.localB,y.localB)))
                }
                if d < distance || (d == distance && (best < 0 || oldRanks[j]! > oldRanks[best]!)) { distance=d; best=j }
            }
            if best >= 0 {
                if let previous = claims[best] {
                    if distance >= previous.distance { matches[i] = -2; continue }
                    matches[previous.index] = -2
                }
                claims[best]=(i,distance)
            }
            matches[i]=best
        }
        var output = points
        matchReport = SteelContactMatchReport()
        func row(_ x: MatchWitness, _ i: Int, _ previous: Int) -> SteelContactMatch {
            SteelContactMatch(world: Int(x.pair.x),shapeA: Int(x.pair.y),shapeB: Int(x.pair.z),index: i,previousIndex: previous,feature: x.feature)
        }
        for (rank,i) in currentOrder.enumerated() {
            let j=matches[i], x=current[i]
            matchReport.current.append(row(x,rank,oldRanks[j] ?? j))
            let target = j >= 0 ? old[j] : nil
            if options.contactWarmStart {
                let base = SteelWarmLayout.point(pair: x.slot/8,slot: x.slot%8,row: 0)
                let impulse=target?.impulse ?? .zero
                for k in 0..<3 { warmLambda[base+k]=impulse[k] }
                // Steel friction keeps no per-contact normals (the Metal matcher skips them too).
                if !warmContactNormals.isEmpty { warmContactNormals[x.slot] = (target?.n ?? .zero) * (x.flip ? 1 : -1) }
            }
            if let y=target, options.contactMatching == .sticky, simd_dot(x.b-x.a,x.n) <= 0, simd_dot(x.n,y.n) >= dot {
                let pa=x.poseA.point(y.localA), pb=x.poseB.point(y.localB)
                if simd_distance_squared(pa,x.a) <= limit && simd_distance_squared(pb,x.b) <= limit {
                    output[i].pointA=x.flip ? pb:pa; output[i].pointB=x.flip ? pa:pb
                    output[i].normal=x.flip ? -y.n:y.n; output[i].groupingGap=nil
                    current[i].a=pa; current[i].b=pb; current[i].n=y.n
                    current[i].localA=y.localA; current[i].localB=y.localB
                    current[i].normalA=x.poseA.inverse.vector(y.n); current[i].normalB=x.poseB.inverse.vector(y.n)
                }
            }
        }
        for j in order(old) where claims[j] == nil { matchReport.broken.append(row(old[j],oldRanks[j]!, -2)) }
        previousMatchWitnesses=current
        return output
    }

    func saveMatchImpulses() {
        guard options.contactMatching != .disabled && options.contactWarmStart else { return }
        for i in previousMatchWitnesses.indices {
            let slot=previousMatchWitnesses[i].slot, base=SteelWarmLayout.point(pair: slot/8,slot: slot%8,row: 0)
            previousMatchWitnesses[i].impulse=F3(warmLambda[base],warmLambda[base+1],warmLambda[base+2])
        }
    }
}

struct SteelMatchParameters {
    var capacity: UInt32
    var squaredDistance, normalDot: Float
    var bodyFrame: UInt32
}

class SteelMatchHistory {
    // GPU ABI in ContactMatching.metal: nine 16-byte records per contact.
    static let words = 36
    let frames, heads: [MTLBuffer]
    var current = 0
    var parameters: SteelMatchParameters
    let capacity: Int
    private let storesWarmImpulses: Bool

    init(device: MTLDevice, capacity: Int, options: SteelOptions, storesWarmImpulses: Bool = true) throws {
        self.capacity = capacity
        self.storesWarmImpulses = storesWarmImpulses
        guard capacity > 0, capacity <= min(Int(Int32.max) / 2, device.maxBufferLength / (Self.words * 4)) else {
            throw SteelConfigurationError.unsupported("invalid geometric contact matching capacity")
        }
        parameters = SteelMatchParameters(capacity: UInt32(capacity), squaredDistance: options.matchPositionThreshold * options.matchPositionThreshold,
                                         normalDot: options.matchNormalDotThreshold, bodyFrame: options.matchBodyFrame ? 1 : 0)
        func make(_ bytes: Int) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "geometric contact matching", bytes: bytes)
            }
            memset(b.contents(), 0, bytes)
            return b
        }
        frames = try (0..<2).map { _ in try make(capacity * Self.words * 4) }
        heads = try (0..<2).map { _ in try make(capacity * 4) }
    }

    func reset(worlds: Set<Int>? = nil, shapes: Set<Int>? = nil) {
        for frame in frames {
            let p = frame.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<capacity where p[i * Self.words] != 0 &&
                (worlds == nil || worlds!.contains(Int(p[i * Self.words]) - 1)) &&
                (shapes == nil || shapes!.contains(Int(p[i * Self.words + 1])) || shapes!.contains(Int(p[i * Self.words + 2]))) {
                p[i * Self.words] = 0
            }
        }
    }

    func invalidate(_ edit: SteelEditedContactHistory, worlds: Set<Int>, slots: Range<Int>? = nil) {
        guard edit.retireWitnesses || storesWarmImpulses else { return }
        for frame in frames {
            let p = frame.contents().assumingMemoryBound(to: UInt32.self)
            for i in slots ?? 0..<capacity {
                let row = p + i * Self.words
                guard row[0] != 0, worlds.contains(Int(row[0]) - 1),
                      edit.affects(Int(row[1]), Int(row[2])) else { continue }
                if edit.retireWitnesses { row[0] = 0 }
                else { memset(row + 28, 0, 3 * MemoryLayout<Float>.stride) } // MatchSample.impulse.xyz
            }
        }
    }

    /// A colored detector can keep either generation independently for each batch plane.
    func report(contactsPerBatch: Int, currentFrames: [Int]) -> SteelContactMatchReport {
        let planes = frames.map { $0.contents().assumingMemoryBound(to: UInt32.self) }
        func sample(_ slot: Int, previous: Bool) -> UnsafeMutablePointer<UInt32> {
            let frame = currentFrames[slot / contactsPerBatch]
            return planes[previous ? 1 - frame : frame] + slot * Self.words
        }
        func slots(previous: Bool) -> [Int] {
            (0..<capacity).filter { sample($0, previous: previous)[0] != 0 }.sorted { a, b in
                let left = sample(a, previous: previous), right = sample(b, previous: previous)
                for lane in 0..<4 where left[lane] != right[lane] { return left[lane] < right[lane] }
                return a < b
            }
        }
        let previous = slots(previous: true), current = slots(previous: false)
        let oldRanks = Dictionary(uniqueKeysWithValues: previous.enumerated().map { ($0.element, $0.offset) })
        var retained = Set<Int>()
        func row(_ p: UnsafeMutablePointer<UInt32>, _ index: Int, _ match: Int) -> SteelContactMatch {
            SteelContactMatch(world: Int(p[0])-1, shapeA: Int(Int32(bitPattern: p[1])), shapeB: Int(Int32(bitPattern: p[2])),
                index: index, previousIndex: match, feature: p[3])
        }
        var report = SteelContactMatchReport()
        for (i, slot) in current.enumerated() {
            let entry = sample(slot, previous: false)
            let local = Int(Int32(bitPattern: entry[34]))
            let target = local < 0 ? local : slot / contactsPerBatch * contactsPerBatch + local
            if target >= 0 { retained.insert(target) }
            report.current.append(row(entry, i, oldRanks[target] ?? min(-1, target)))
        }
        for (i, slot) in previous.enumerated() where !retained.contains(slot) {
            report.broken.append(row(sample(slot, previous: true), i, -2))
        }
        return report
    }
}

final class SteelContactMatcher: SteelMatchHistory {
    private let clear, index, probe, resolve, rebase: MTLComputePipelineState

    override init(device: MTLDevice, capacity: Int, options: SteelOptions, storesWarmImpulses: Bool = true) throws {
        let sources = try ["ContactMatchingTypes", "ContactMatchSearch", "ContactMatching"].map(SteelShaderResources.source)
        let lib = try device.makeLibrary(source: sources.joined(separator: "\n"), options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        clear = try pipeline("match_clear"); index = try pipeline("match_index")
        rebase = try pipeline("match_rebase")
        probe = try pipeline("match_probe"); resolve = try pipeline("match_resolve")
        try super.init(device: device, capacity: capacity, options: options, storesWarmImpulses: storesWarmImpulses)
    }

    func report() -> SteelContactMatchReport {
        report(contactsPerBatch: capacity, currentFrames: [current])
    }

    func begin(_ encoder: MTLComputeCommandEncoder) {
        current = 1 - current
        run(clear, encoder)
    }

    func finish(_ encoder: MTLComputeCommandEncoder) {
        run(index, encoder); run(probe, encoder); run(resolve, encoder)
    }

    func reindex(worldStride: Int, into encoder: MTLComputeCommandEncoder) {
        guard worldStride > 0 else { return }
        var stride = UInt32(worldStride)
        encoder.setBytes(&stride, length: 4, index: 5)
        for frame in frames.indices {
            run(rebase, encoder, frame: frame)
            run(index, encoder, frame: frame)
        }
    }

    private func run(_ pipeline: MTLComputePipelineState, _ e: MTLComputeCommandEncoder, frame: Int? = nil) {
        let current = frame ?? self.current
        e.setComputePipelineState(pipeline)
        e.setBytes(&parameters, length: MemoryLayout<SteelMatchParameters>.stride, index: 0)
        for (i, buffer) in [frames[current], frames[1-current], heads[current], heads[1-current]].enumerated() {
            e.setBuffer(buffer, offset: 0, index: i + 1)
        }
        e.dispatchThreads(MTLSize(width: capacity, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: min(128, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }
}
