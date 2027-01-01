// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

// Per-world addressing of the resident solver's memory, and the GPU kernels
// (Shaders/steel_resident.metal) that reset, copy and write worlds.

/// An invalid request to the resident solver. Nothing was changed.
public enum SteelResidentError: Error, CustomStringConvertible, Equatable {
    /// A call was made from inside a run callback, or during a run.
    case reentrant(String)
    /// A world selection is out of range, duplicated, or of the wrong length.
    case invalidWorlds(String)
    /// A state write was rejected: wrong size, non-finite value or non-unit quaternion.
    case invalidState(String)
    /// `strict` policy: these worlds failed and must be restored (reset,
    /// state write, branch or restore) before the next run.
    case failedWorlds([Int])
    /// Valid, but not available in this configuration.
    case unsupported(String)
    /// The snapshot belongs to another solver.
    case foreignSnapshot
    /// `strict` policy: these worlds' contacts were incomplete in a substep
    /// (more pairs than `SteelCapacity.maxContactPairsPerWorld`, or flagged
    /// by the producer). Their pairs were dropped for that substep; they
    /// must be restored before the next run. Other worlds were unaffected.
    case contactsIncomplete([SteelResidentWorldFailure])

    public var description: String {
        switch self {
        case .reentrant(let what): return "resident solver is busy: \(what)"
        case .invalidWorlds(let what): return "invalid world selection: \(what)"
        case .invalidState(let what): return "invalid state: \(what)"
        case .failedWorlds(let worlds):
            return "worlds \(worlds) failed in an earlier run; reset, write, branch or restore them before stepping"
        case .unsupported(let what): return what
        case .foreignSnapshot: return "the snapshot was taken from another resident solver"
        case .contactsIncomplete(let failures):
            return "contacts incomplete: " + failures.map(\.description).joined(separator: "; ")
                + "; raise the contact pair capacity, then restore these worlds"
        }
    }
}

extension SteelResidentError: SteelPairCapacityError {
    public var pairCapacityDemand: Int? {
        guard case .contactsIncomplete(let failures) = self else { return nil }
        let pairOverflows = failures.filter(\.contactPairCapacityExceeded)
        guard !pairOverflows.isEmpty else { return nil }
        return pairOverflows.map(\.contactPairsDemanded).max() ?? 0
    }
}

/// What a run does when a world fails: its constraint rows exceed the
/// per-world capacity, or its state becomes non-finite. Worlds never share
/// state, so a failed world cannot disturb the others under any policy.
public enum SteelResidentFailurePolicy: String, Sendable, CaseIterable {
    /// The run throws (`SteelMetalRunError.rowCapacityExceeded` or
    /// `.nonFiniteState`); the output shows the failed state. Later runs throw
    /// `SteelResidentError.failedWorlds` until every failed world is restored.
    case strict
    /// The run returns normally. Failed worlds are listed in `failedWorlds`
    /// and keep stepping (only their own state is affected) until restored.
    case isolate
    /// The run returns normally after resetting the failed worlds to their
    /// reset state (`reset(worlds:)`); `lastRunFailures` lists them.
    case autoReset
}

/// One world's failure in the last run.
public struct SteelResidentWorldFailure: Hashable, Sendable, CustomStringConvertible {
    public let world: Int
    /// Rows the world needed and rows it got (`demanded > emitted` when it overflowed).
    public let rowsDemanded, rowsEmitted: Int
    public let nonFinite: Bool
    /// External producer: the peak contact pairs the world needed in one substep.
    public let contactPairsDemanded: Int
    /// More contact pairs than `SteelCapacity.maxContactPairsPerWorld`.
    public let contactPairCapacityExceeded: Bool
    /// The producer flagged the world's contacts as incomplete (for example
    /// over `RigidContactGPUProducer.worldPairCapacity`).
    public let producerFailure: Bool
    public var rowCapacityExceeded: Bool { rowsDemanded > rowsEmitted }
    /// The world's pairs were dropped in at least one substep.
    public var contactsIncomplete: Bool { contactPairCapacityExceeded || producerFailure }

    public init(
        world: Int, rowsDemanded: Int, rowsEmitted: Int, nonFinite: Bool, contactPairsDemanded: Int = 0,
        contactPairCapacityExceeded: Bool = false, producerFailure: Bool = false
    ) {
        self.world = world
        self.rowsDemanded = rowsDemanded
        self.rowsEmitted = rowsEmitted
        self.nonFinite = nonFinite
        self.contactPairsDemanded = contactPairsDemanded
        self.contactPairCapacityExceeded = contactPairCapacityExceeded
        self.producerFailure = producerFailure
    }

    public var description: String {
        var parts: [String] = []
        if rowCapacityExceeded { parts.append("row capacity \(rowsEmitted)/\(rowsDemanded)") }
        if nonFinite { parts.append("non-finite state") }
        if contactPairCapacityExceeded {
            parts.append("contact pair capacity exceeded (\(contactPairsDemanded) pairs)")
        }
        if producerFailure { parts.append("contacts flagged incomplete by the producer") }
        return "world \(world): " + parts.joined(separator: ", ")
    }
}

/// Where a state write reads its rows: host floats, or a Metal buffer on the
/// solver's device (`offset` in bytes, a multiple of 4). Rows are compact:
/// row i belongs to the i-th selected world.
public enum SteelResidentSource {
    case host([Float])
    case device(MTLBuffer, offset: Int)
}

/// Which per-world state a write replaces.
public enum SteelResidentStateSlot: Sendable {
    /// The live state (q, qd). Clears the written worlds' solver history.
    case current
    /// The per-world reset template that `reset(worlds:)` restores.
    case reset
}

/// The complete per-world state of some worlds at one step: q, qd and every
/// piece of solver history (warm starts, friction anchors, staged contacts,
/// row impulses, closure fracture, mass
/// factor). Held in GPU memory; restore it with `SteelResidentSolver.restore`.
public final class SteelResidentSnapshot {
    /// The worlds it was taken from, in row order.
    public let worlds: [Int]
    /// The solver step counter at capture (stamps in history are relative to it).
    public let step: Int
    let time: Double
    let owner: ObjectIdentifier
    let buffers: [MTLBuffer]
    let failed: [Bool]
    let massFactorTimeStep: Float?
    let pendingMassRows: Set<Int>
    /// The model each row's history was built from.
    let modelKeys: [SteelWorldModelKey]

    init(
        worlds: [Int], step: Int, time: Double, owner: ObjectIdentifier, buffers: [MTLBuffer], failed: [Bool],
        massFactorTimeStep: Float?, pendingMassRows: Set<Int>, modelKeys: [SteelWorldModelKey]
    ) {
        self.worlds = worlds
        self.step = step
        self.time = time
        self.owner = owner
        self.buffers = buffers
        self.massFactorTimeStep = massFactorTimeStep
        self.pendingMassRows = pendingMassRows
        self.failed = failed
        self.modelKeys = modelKeys
    }

    /// Bytes of GPU memory held.
    public var byteCount: Int { buffers.reduce(0) { $0 + $1.length } }
}

/// One per-world region of a solver buffer, in 32-bit words: world w owns
/// words [base + w * stride, base + w * stride + width), or when `offsets != nil`,
/// words [base + offsets[w] * offsetScale, base + offsets[w + 1] * offsetScale).
struct SteelResidentSegment {
    enum Kind: UInt32 { case raw = 0, anchor, field, rearm, template }
    let name: String
    let buffer: MTLBuffer
    let base, stride, width: Int
    var kind: Kind = .raw
    var record = 0, field = 0, aux = 0
    /// Template kind only: the source buffer, same layout as `buffer`.
    var source: MTLBuffer?
    /// Nonzero when records are laid out slot-major (`slot * slotStride + word`).
    var slotStride: Int = 0
    /// Optional per-world CSR offset table (`UInt32[worlds + 1]`) for heterogeneous worlds.
    var offsets: MTLBuffer? = nil
    /// Multiplier converting CSR entries into 32-bit words.
    var offsetScale: Int = 1
    /// Contact history kept in body frames, or warm starts built on it: a world whose compiled
    /// link frames differ from those the history was built in must not reuse it.
    var linkFrameHistory = false
}

/// Matches `ResidentSegment` in steel_resident.metal.
struct SteelResidentSegmentGPU {
    var target: UInt64, source: UInt64, offsets: UInt64
    var targetBase, targetStride, sourceBase, sourceStride: UInt32
    var width, kind, record, field, aux, pad: UInt32
    var offsetScale, reserved: UInt32
}

/// The resident kernels plus the segment tables of one solver.
final class SteelResidentWorldOps {
    let clear, consume, copy, validate: MTLComputePipelineState
    /// Q and qd: what branching and snapshots copy first.
    let state: [SteelResidentSegment]
    /// Restore q/qd from the reset templates (template kind).
    let templates: [SteelResidentSegment]
    /// The history a reset clears.
    let history: [SteelResidentSegment]
    /// Everything a world carries from step to step besides q/qd: history
    /// plus derived buffers a step reads before it rewrites them. With an
    /// external producer this includes the device contact preparation's
    /// identity history (keys, features, occupancy, reservations and the
    /// high-water mark); the producer itself is stateless across queries.
    let carried: [SteelResidentSegment]

    /// Local start of every quaternion in a world's coordinates.
    let quaternionStarts: [UInt32]

    init(
        solver: SteelMetalSolver, preparation: SteelDeviceContactPreparation?,
        resetQ: MTLBuffer, resetQd: MTLBuffer
    ) throws {
        let device = solver.device
        let library = try SteelShaderResources.library(
            device: device, source: SteelShaderResources.source("Serial/Resident"), options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw SteelMetalRunError.invalidContactBuffers("missing resident kernel \(name)")
            }
            return try device.makeLabeledPipeline(function)
        }
        clear = try pipeline("resident_clear_worlds")
        consume = try pipeline("resident_consume_mask")
        copy = try pipeline("resident_copy_worlds")
        validate = try pipeline("resident_validate_rows")

        let model = solver.model, worlds = model.worldCount
        let uniform = model.isUniformWorldLayout
        let nq = uniform ? model.coordCount / worlds : model.maxWorldCoords
        let nd = uniform ? model.dofCount / worlds : model.maxWorldDofs
        let rows = solver.capacity.maxRowsPerWorld
        let arts = uniform ? model.articulationCount / worlds : model.maxWorldArticulations
        let closures = uniform
            ? model.closureBodyA.count / worlds
            : (0..<worlds).map { Int(model.closureWorldStart[$0 + 1] - model.closureWorldStart[$0]) }.max() ?? 0
        let warmRows = SteelWarmLayout.rowsPerPair
        let closureWords = solver.closureRecordWords * 4

        func makeUInt32Buffer(_ values: [UInt32], label: String) throws -> MTLBuffer {
            let bytes = max(values.count * 4, 16)
            guard let buf = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: label, bytes: bytes)
            }
            memset(buf.contents(), 0, buf.length)
            values.withUnsafeBytes { raw in
                if let base = raw.baseAddress { buf.contents().copyMemory(from: base, byteCount: raw.count) }
            }
            buf.label = label
            return buf
        }
        let coordOffsets: MTLBuffer? = uniform ? nil : solver.bModel["worldCoordStart"]
        let dofOffsets: MTLBuffer? = uniform ? nil : solver.bModel["worldDofStart"]
        let artOffsets: MTLBuffer? = uniform ? nil : solver.bModel["worldArtStart"]
        let bodyOffsets: MTLBuffer? = uniform ? nil : solver.bModel["worldBodyStart"]
        let jointOffsets: MTLBuffer? = uniform ? nil : solver.bModel["worldJointStart"]
        let closureOffsets: MTLBuffer? = uniform ? nil : solver.bModel["closureWorldStart"]
        var worldLStart = [UInt32](repeating: 0, count: worlds + 1)
        var maxLPerWorld = 0
        if uniform {
            var lPerWorld = 0
            for a in 0..<arts { lPerWorld += Int(model.articulationDofCount[a] * model.articulationDofCount[a]) }
            maxLPerWorld = lPerWorld
        } else {
            var running: UInt32 = 0
            for w in 0..<worlds {
                worldLStart[w] = running
                let a0 = Int(model.worldArticulationStart[w])
                let a1 = Int(model.worldArticulationStart[w + 1])
                var count = 0
                for a in a0..<a1 { count += Int(model.articulationDofCount[a] * model.articulationDofCount[a]) }
                maxLPerWorld = max(maxLPerWorld, count)
                running += UInt32(count)
            }
            worldLStart[worlds] = running
        }
        let lOffsets: MTLBuffer? = uniform ? nil : try makeUInt32Buffer(worldLStart, label: "resident worldLStart")
        let lPerWorld = maxLPerWorld

        // Pair slots of one world: the built-in pairs are replicated per world
        // in world order (or CSR via worldPairStart for heterogeneous worlds);
        // an external producer gets bounded world-local slots.
        let pairs: Int
        let pairOffsets: MTLBuffer?
        if let preparation {
            _ = preparation
            pairs = solver.capacity.maxContactPairsPerWorld
            pairOffsets = nil
        } else if uniform {
            pairs = solver.pairCount / worlds
            let starts = solver.bModel["worldPairStart"]!.contents().assumingMemoryBound(to: Int32.self)
            guard solver.pairCount % worlds == 0,
                (0...worlds).allSatisfy({ Int(starts[$0]) == $0 * pairs })
            else {
                throw SteelResidentError.unsupported("contact pairs are not replicated uniformly across worlds")
            }
            pairOffsets = nil
        } else {
            let starts = solver.bModel["worldPairStart"]!.contents().assumingMemoryBound(to: Int32.self)
            var maxPairs = 0
            for w in 0..<worlds {
                maxPairs = max(maxPairs, Int(starts[w + 1] - starts[w]))
            }
            pairs = maxPairs
            pairOffsets = solver.bModel["worldPairStart"]
        }

        typealias S = SteelResidentSegment
        state = [
            S(name: "q", buffer: solver.bQ, base: 0, stride: nq, width: nq, offsets: coordOffsets, offsetScale: 1),
            S(name: "qd", buffer: solver.bQd, base: 0, stride: nd, width: nd, offsets: dofOffsets, offsetScale: 1),
        ].filter { $0.width > 0 }
        templates = [
            S(name: "q", buffer: solver.bQ, base: 0, stride: nq, width: nq, kind: .template, source: resetQ, offsets: coordOffsets, offsetScale: 1),
            S(name: "qd", buffer: solver.bQd, base: 0, stride: nd, width: nd, kind: .template, source: resetQd, offsets: dofOffsets, offsetScale: 1),
        ]
        .filter { $0.width > 0 }

        let sparseWarm = solver.usesSparseWarmStore
        let warmPairs = S(
            name: "warm pairs", buffer: solver.bWarmStore, base: 0,
            stride: sparseWarm ? warmRows : pairs * warmRows, width: pairs * warmRows,
            record: sparseWarm ? warmRows : 0,
            slotStride: sparseWarm ? worlds * warmRows : 0,
            offsets: sparseWarm ? nil : pairOffsets, offsetScale: warmRows, linkFrameHistory: true)
        let warmClosures = S(
            name: "warm closures", buffer: solver.bWarmStore,
            base: solver.warmPairCapacity * warmRows, stride: closures * 6, width: closures * 6,
            offsets: closureOffsets, offsetScale: 6)
        let rowLambda = S(
            name: "row impulses", buffer: solver.bRowLambda, base: 0, stride: rows, width: rows,
            linkFrameHistory: true)
        let positionLambda = S(
            name: "position impulses", buffer: solver.bPositionLambda, base: 0,
            stride: rows, width: rows, linkFrameHistory: true)
        let stagedWords = solver.bStaged.length / max(solver.warmPairCapacity, 1) / 4
        let staged = S(
            name: "staged contacts", buffer: solver.bStaged, base: 0,
            stride: pairs * stagedWords, width: pairs * stagedWords,
            offsets: pairOffsets, offsetScale: stagedWords, linkFrameHistory: true)
        let closureRecords = solver.bModel["closures"]!
        // Word 4 of a closure: threshold, include-linear, broken, armature;
        // word 5's w is the compiled "starts released" flag.
        let rearm = S(
            name: "closure fracture", buffer: closureRecords, base: 0,
            stride: closures * closureWords, width: closures * closureWords,
            kind: .rearm, record: closureWords, field: 18, aux: 23,
            offsets: closureOffsets, offsetScale: closureWords)
        let bodiesPerWorld = uniform ? solver.model.bodyCount / max(worlds, 1) : solver.model.maxWorldBodies
        let sleeping = [
            S(name: "sleep state", buffer: solver.bSleepState, base: 0, stride: arts * 4, width: arts * 4,
              offsets: artOffsets, offsetScale: 4),
            S(name: "asleep", buffer: solver.bArtAsleep, base: 0, stride: arts, width: arts,
              offsets: artOffsets, offsetScale: 1),
            S(name: "sleep quiet poses", buffer: solver.bSleepQuietPose, base: 0,
              stride: bodiesPerWorld * 8, width: bodiesPerWorld * 8,
              offsets: bodyOffsets, offsetScale: 8),
        ]
        var newtonHistory: [S] = []
        let sparseSlots = solver.usesSparsePairSlots
        if solver.options.frictionModel.usesPersistentPatches {
            let record = SteelMetalSolver.frictionPatchPairStride / 4
            newtonHistory.append(S(name: "Newton friction patches", buffer: solver.bFrictionPatches, base: 0,
                                   stride: sparseSlots ? record : pairs * record, width: pairs * record,
                                   kind: .anchor, record: record, field: 16,
                                   slotStride: sparseSlots ? worlds * record : 0,
                                   offsets: sparseSlots ? nil : pairOffsets, offsetScale: record,
                                   linkFrameHistory: true))
        }
        if let saved = solver.compoundPatches?.history {
            let record = SteelMetalSolver.CompoundPatches.savedStride / 4
            let width = solver.capacity.maxContactPairsPerWorld * record
            newtonHistory.append(S(name: "compound friction patches", buffer: saved, base: 0,
                                   stride: sparseSlots ? record : width, width: width,
                                   kind: .anchor, record: record, field: 28,
                                   slotStride: sparseSlots ? worlds * record : 0,
                                   linkFrameHistory: true))
        }
        if let normals = solver.bNewtonWarmNormals {
            let record = SteelMetalSolver.slotsPerPair * 4
            let width = pairs * record
            newtonHistory.append(S(name: "Newton warm contact normals", buffer: normals, base: 0,
                                   stride: sparseSlots ? record : width, width: width,
                                   record: sparseSlots ? record : 0,
                                   slotStride: sparseSlots ? worlds * record : 0,
                                   offsets: sparseSlots ? nil : pairOffsets, offsetScale: record,
                                   linkFrameHistory: true))
        }
        var cableClear: [S] = []
        var cableCarried: [S] = []
        if let cableState = solver.bCableState {
            let joints = uniform
                ? model.jointCount / worlds
                : (0..<worlds).map { Int(model.worldJointStart[$0 + 1] - model.worldJointStart[$0]) }.max() ?? 0
            let bodies = bodiesPerWorld
            let dahl = S(name: "cable dahl", buffer: cableState, base: 0, stride: joints * 8, width: joints * 8,
                         offsets: jointOffsets, offsetScale: 8)
            let carriedMomentum = S(
                name: "cable carried momentum", buffer: cableState,
                base: model.jointCount * 8, stride: bodies * 8, width: bodies * 8,
                offsets: bodyOffsets, offsetScale: 8)
            let validBase = (2 * model.jointCount + 4 * model.bodyCount) * 4
            let carriedValid = S(
                name: "cable carried valid", buffer: cableState,
                base: validBase, stride: arts * 4, width: arts * 4,
                offsets: artOffsets, offsetScale: 4)
            let expectedBase = validBase + model.articulationCount * 4
            let expectedQ = S(
                name: "cable expected q", buffer: cableState,
                base: expectedBase, stride: nq, width: nq,
                offsets: coordOffsets, offsetScale: 1)
            let expectedQd = S(
                name: "cable expected qd", buffer: cableState,
                base: expectedBase + model.coordCount, stride: nd, width: nd,
                offsets: dofOffsets, offsetScale: 1)
            cableClear += [dahl, carriedValid]
            cableCarried += [dahl, carriedMomentum, carriedValid, expectedQ, expectedQd]
        }
        if solver.hasCableClosures && closures > 0 {
            // Cable closure Dahl history: word 51 (initialized flag in cableKeAng.w),
            // words 56..59 (cableDahlStrain), words 60..63 (cableDahlStress).
            let dahlFields = [51, 56, 57, 58, 59, 60, 61, 62, 63].map { field in
                S(
                    name: "cable closure dahl \(field)", buffer: closureRecords, base: 0,
                    stride: closures * closureWords, width: closures * closureWords,
                    kind: .field, record: closureWords, field: field,
                    offsets: closureOffsets, offsetScale: closureWords)
            }
            cableClear += dahlFields
            cableCarried += dahlFields
        }
        if let rodTree = solver.rodTree {
            let rodBodiesPerWorld = bodiesPerWorld
            let rodWorldCounts = S(
                name: "rod world counts", buffer: rodTree.bWorldCounts, base: 0,
                stride: 4, width: 4, linkFrameHistory: true)
            let rodBodySplit = S(
                name: "rod body split", buffer: rodTree.bBodySplit, base: 0,
                stride: rodBodiesPerWorld * 2, width: rodBodiesPerWorld * 2,
                offsets: bodyOffsets, offsetScale: 2, linkFrameHistory: true)
            let rodWarmRecord = 12 // RodWarmEntry: 48 bytes = 12 uint32 words
            let rodWarmUnits = Int(rodTree.maxUnitsPerWorld)
            let rodWarmBank = S(
                name: "rod warm bank", buffer: rodTree.bWarmBank, base: 0,
                stride: rodWarmRecord, width: rodWarmUnits * rodWarmRecord,
                record: rodWarmRecord, slotStride: worlds * rodWarmRecord, linkFrameHistory: true)
            cableClear += [rodWorldCounts, rodBodySplit]
            cableCarried += [rodWorldCounts, rodBodySplit, rodWarmBank]
        }

        var clearList = newtonHistory + [warmPairs, warmClosures, rowLambda, positionLambda, rearm] + sleeping + cableClear
        if let preparation {
            clearList.append(
                S(
                    name: "occupied pair slots", buffer: preparation.occupied, base: 0,
                    stride: pairs, width: pairs, linkFrameHistory: true))
        } else {
            clearList.append(staged)
        }
        if let clock = solver.bObservationTime {
            clearList.append(S(name: "force observations", buffer: clock, base: 0, stride: 1, width: 1))
        }
        // body_parent_f describes a world's last substep: a reset or state write zeroes it, and
        // branching, snapshots and restores carry it with the state it belongs to.
        var outputs: [S] = []
        if let wrenches = solver.bBodyParentForce {
            let width = bodiesPerWorld * 6
            outputs.append(S(name: "parent wrenches", buffer: wrenches, base: 0, stride: width, width: width,
                             offsets: bodyOffsets, offsetScale: 6))
        }
        clearList += outputs
        history = clearList.filter { $0.width > 0 }

        var broken = rearm
        broken.kind = .field
        var extra: [S] = [broken]
        if solver.rodTree == nil {
            extra.append(S(name: "mass factor", buffer: solver.bL, base: 0, stride: lPerWorld, width: lPerWorld,
                           offsets: lOffsets, offsetScale: 1))
        }
        if let preparation {
            // Pair slots are world-local (identity = world * pairs + slot):
            // staged contacts and patch support are indexed by the compacted
            // pair of the current step and rewritten before they are read.
            extra += [
                S(name: "occupied pair slots", buffer: preparation.occupied, base: 0, stride: pairs, width: pairs),
                S(name: "pair keys", buffer: preparation.keys, base: 0, stride: pairs * 2, width: pairs * 2),
                S(name: "pair features", buffer: preparation.features, base: 0,
                  stride: sparseSlots ? 8 : pairs * 8, width: pairs * 8,
                  record: sparseSlots ? 8 : 0, slotStride: sparseSlots ? worlds * 8 : 0),
                S(name: "reserved pair slots", buffer: preparation.reserved, base: 0, stride: pairs, width: pairs),
                // Word 1 of each world's (lookup epoch, high-water mark): the
                // epoch tags that world's own scratch table and stays.
                S(name: "pair high-water mark", buffer: preparation.historyState, base: 1, stride: 2, width: 1),
            ]
        } else {
            extra += [staged]
        }
        var allCarried: [S] = []
        allCarried.append(contentsOf: newtonHistory)
        allCarried.append(warmPairs)
        allCarried.append(warmClosures)
        allCarried.append(rowLambda)
        allCarried.append(positionLambda)
        allCarried.append(contentsOf: sleeping)
        allCarried.append(contentsOf: cableCarried)
        allCarried.append(contentsOf: extra)
        allCarried.append(contentsOf: outputs)
        carried = allCarried.filter { $0.width > 0 }

        var starts: [UInt32] = []
        let firstWorldJoints = uniform ? model.jointCount / worlds : Int(model.worldJointStart[1])
        for joint in 0..<firstWorldJoints {
            let type = model.jointType[joint]
            if type == SteelJointType.free.rawValue {
                starts.append(UInt32(model.jointQStart[joint] + 3))
            } else if type == SteelJointType.ball.rawValue {
                starts.append(UInt32(model.jointQStart[joint]))
            } else if type == SteelJointType.cable.rawValue {
                starts.append(UInt32(model.jointQStart[joint] + (model.jointIsInextensibleCable(joint) ? 0 : 3)))
            }
        }
        quaternionStarts = starts
    }

    private static func gpu(
        _ s: SteelResidentSegment, target: MTLBuffer? = nil, targetBase: Int? = nil,
        targetStride: Int? = nil, source: MTLBuffer? = nil, sourceBase: Int? = nil,
        sourceStride: Int? = nil, targetSlotMajor: Bool = true, sourceSlotMajor: Bool = true,
        targetUsesOffsets: Bool = true, sourceUsesOffsets: Bool = true
    ) -> SteelResidentSegmentGPU {
        let t = target ?? s.buffer, src = source ?? s.source ?? s.buffer
        var pad: UInt32 = 0
        if s.slotStride > 0 {
            pad = UInt32(s.slotStride)
            if targetSlotMajor { pad |= 0x80000000 }
            if sourceSlotMajor { pad |= 0x40000000 }
        }
        if s.offsets != nil {
            if targetUsesOffsets { pad |= 0x20000000 }
            if sourceUsesOffsets { pad |= 0x10000000 }
        }
        return SteelResidentSegmentGPU(
            target: t.gpuAddress, source: src.gpuAddress, offsets: s.offsets?.gpuAddress ?? 0,
            targetBase: UInt32(targetBase ?? s.base), targetStride: UInt32(targetStride ?? s.stride),
            sourceBase: UInt32(sourceBase ?? s.base), sourceStride: UInt32(sourceStride ?? s.stride),
            width: UInt32(s.width), kind: s.kind.rawValue, record: UInt32(s.record),
            field: UInt32(s.field), aux: UInt32(s.aux), pad: pad,
            offsetScale: UInt32(max(s.offsetScale, 1)), reserved: 0)
    }

    // Metal's inline buffer limit is 4 KiB. Reduced body slots add segments
    // to the same reset and snapshot tables used by the rigid solver.
    private static let segmentsPerDispatch = 4096 / MemoryLayout<SteelResidentSegmentGPU>.stride

    /// Clear `segments` of every world whose `mask` entry (UInt32) is nonzero,
    /// then optionally zero the mask. Anchors are stamped with `stamp`, the
    /// step counter before the next step.
    func encodeClear(
        _ segments: [SteelResidentSegment], mask: MTLBuffer, worlds: Int, stamp: Int,
        consumeMask: Bool, into encoder: MTLComputeCommandEncoder
    ) {
        let table = segments.map { Self.gpu($0) }
        var header = SIMD4<UInt32>(UInt32(worlds), 0, UInt32(truncatingIfNeeded: stamp), 0)
        for segment in segments {
            encoder.useResource(segment.buffer, usage: [.read, .write])
            if let source = segment.source { encoder.useResource(source, usage: .read) }
            if let offsets = segment.offsets { encoder.useResource(offsets, usage: .read) }
        }
        for start in stride(from: 0, to: table.count, by: Self.segmentsPerDispatch) {
            var chunk = Array(table[start..<min(start + Self.segmentsPerDispatch, table.count)])
            header.y = UInt32(chunk.count)
            encoder.setComputePipelineState(clear)
            encoder.setBytes(&header, length: 16, index: 0)
            encoder.setBytes(&chunk, length: chunk.count * MemoryLayout<SteelResidentSegmentGPU>.stride, index: 1)
            encoder.setBuffer(mask, offset: 0, index: 2)
            encoder.dispatchThreads(
                MTLSize(width: worlds, height: chunk.count, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(64, clear.maxTotalThreadsPerThreadgroup), height: 1, depth: 1)
            )
        }
        if consumeMask {
            encoder.setComputePipelineState(consume)
            encoder.setBytes(&header, length: 16, index: 0)
            encoder.setBuffer(mask, offset: 0, index: 2)
            encoder.dispatchThreads(
                MTLSize(width: worlds, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: min(64, consume.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        }
    }

    /// Row r: world `sourceWorlds[r]` of each source -> world `targetWorlds[r]`
    /// of each target. `segments` pairs a target layout with a source layout.
    func encodeCopy(
        _ table: [SteelResidentSegmentGPU], buffers: [MTLBuffer], rows: Int,
        sourceWorlds: MTLBuffer, targetWorlds: MTLBuffer, delta: Int,
        abort: MTLBuffer? = nil, into encoder: MTLComputeCommandEncoder
    ) {
        guard !table.isEmpty, rows > 0 else { return }
        struct Header {
            var rows, segments: UInt32
            var delta: Int32
            var guarded: UInt32
        }
        for buffer in buffers { encoder.useResource(buffer, usage: [.read, .write]) }
        for start in stride(from: 0, to: table.count, by: Self.segmentsPerDispatch) {
            var chunk = Array(table[start..<min(start + Self.segmentsPerDispatch, table.count)])
            var header = Header(
                rows: UInt32(rows), segments: UInt32(chunk.count),
                delta: Int32(truncatingIfNeeded: delta), guarded: abort == nil ? 0 : 1)
            encoder.setComputePipelineState(copy)
            encoder.setBytes(&header, length: MemoryLayout<Header>.stride, index: 0)
            encoder.setBytes(&chunk, length: chunk.count * MemoryLayout<SteelResidentSegmentGPU>.stride, index: 1)
            encoder.setBuffer(sourceWorlds, offset: 0, index: 2)
            encoder.setBuffer(targetWorlds, offset: 0, index: 3)
            encoder.setBuffer(abort ?? sourceWorlds, offset: 0, index: 4)
            encoder.dispatchThreads(
                MTLSize(width: rows, height: chunk.count, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(64, copy.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        }
    }

    /// Same-layout copy between worlds of the solver's own buffers.
    func worldToWorld(_ segments: [SteelResidentSegment]) -> [SteelResidentSegmentGPU] {
        segments.map { Self.gpu($0) }
    }

    /// Solver worlds -> compact rows of `buffers[i]` (one per segment).
    func toCompact(_ segments: [SteelResidentSegment], _ buffers: [MTLBuffer]) -> [SteelResidentSegmentGPU] {
        zip(segments, buffers).map {
            Self.gpu($0, target: $1, targetBase: 0, targetStride: $0.width,
                     targetSlotMajor: false, sourceSlotMajor: true,
                     targetUsesOffsets: false, sourceUsesOffsets: true)
        }
    }

    /// Compact rows of `buffers[i]` -> solver worlds.
    func fromCompact(
        _ segments: [SteelResidentSegment], _ buffers: [MTLBuffer],
        sourceStride: Int? = nil, sourceBase: [Int]? = nil
    ) -> [SteelResidentSegmentGPU] {
        zip(segments, buffers).enumerated().map { index, pair in
            Self.gpu(
                pair.0, source: pair.1, sourceBase: sourceBase?[index] ?? 0,
                sourceStride: sourceStride ?? pair.0.width,
                targetSlotMajor: true, sourceSlotMajor: false,
                targetUsesOffsets: true, sourceUsesOffsets: false)
        }
    }

    /// Validate compact q/qd rows on the GPU; error = [bits, first bad row].
    func encodeValidate(
        rows: Int, coords: Int, dofs: Int, q: (MTLBuffer, Int), qd: (MTLBuffer, Int)?,
        quaternions: MTLBuffer, error: MTLBuffer, into encoder: MTLComputeCommandEncoder
    ) {
        var header = SIMD8<UInt32>(
            UInt32(rows), UInt32(coords), UInt32(dofs), UInt32(quaternionStarts.count),
            qd == nil ? 0 : 1, 0, 0, 0)
        encoder.setComputePipelineState(validate)
        encoder.setBytes(&header, length: 32, index: 0)
        encoder.setBuffer(q.0, offset: q.1, index: 1)
        encoder.setBuffer(qd?.0 ?? q.0, offset: qd?.1 ?? q.1, index: 2)
        encoder.setBuffer(quaternions, offset: 0, index: 3)
        encoder.setBuffer(error, offset: 0, index: 4)
        encoder.dispatchThreads(
            MTLSize(width: max(rows, 1), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(64, validate.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }
}
