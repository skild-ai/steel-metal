// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Dispatch
import Foundation
import Scene
import SteelRefBase
import SteelRefSolver
import simd

/// Mutable per-step simulation state in generalized coordinates.
public struct SteelState {
    /// Actual accumulated time; retained across backend switches and reset with state.
    public var time: Double = 0
    public var q: [Float]
    public var qd: [Float]
    /// Per-DOF drive targets (position/velocity), joint-space applied torque.
    public var targetPos: [Float]
    public var targetVel: [Float]
    public var appliedTau: [Float]
    /// Six floats per body in model order: world force xyz [N], then world torque xyz [N m]
    /// about the body's centre of mass. An empty array clears every wrench.
    public var bodyWrenches: [Float] = []

    /// A state in any joint layout, at rest with no applied forces.
    public init(q: [Float], qd: [Float], targetPos: [Float], targetVel: [Float]) {
        self.q = q
        self.qd = qd
        self.targetPos = targetPos
        self.targetVel = targetVel
        appliedTau = Array(repeating: 0, count: qd.count)
    }

    public init(model: SteelModel) {
        q = model.initialQ
        qd = model.initialQd
        targetPos = model.initialTargetPos
        targetVel = model.initialTargetVel
        appliedTau = Array(repeating: 0, count: model.dofCount)
    }

    @inline(__always)
    func hasExpectedLayout(for model: SteelModel) -> Bool {
        q.count == model.coordCount
            && qd.count == model.dofCount
            && targetPos.count == model.dofCount
            && targetVel.count == model.dofCount
            && appliedTau.count == model.dofCount
            && (bodyWrenches.isEmpty || bodyWrenches.count == model.bodyCount * 6)
    }

    @inline(__always)
    func preconditionLayout(for model: SteelModel) {
        precondition(
            hasExpectedLayout(for: model),
            "Steel state layout does not match its model")
    }
}

@inline(__always)
func steelPreconditionTimeStep(_ dt: Float) {
    precondition(
        dt.isFinite && dt > 0,
        "Steel timestep must be finite and positive")
}

/// CPU reference solver backed by the C++20 `SteelRef` engine (`Sources/SteelRef`).
/// Exposes zero-copy workspace/row inspection and full-feature physics (coupled friction,
/// contact adhesion, articulated patch torsion, pinch blocks, island sleeping, observables,
/// grasp slots, multi-world snapshots, and symbolic articulation tracing/baking).
public final class SteelCPUSolver {
    static let contactHardTarget: UInt8 = 1 << 0
    static let contactInvalidHistory: UInt8 = 1 << 1
    static let contactImpact: UInt8 = 1 << 2

    package let refSolver: OpaquePointer
    package var refRegistry: OpaquePointer?

    public internal(set) var model: SteelModel
    private let supportsNesterovMomentum: Bool
    public let capacity: SteelCapacity
    public let contactStorage: SteelContactStorage
    public let articulatedContactResponse: SteelArticulatedContactResponse
    private let pinchTopologyReason: String?

    var pinchBlocksInactiveReason: String? {
        options.pinchBlocks ? pinchTopologyReason : "disabled by SteelOptions.pinchBlocks = false"
    }

    public var options: SteelOptions {
        didSet {
            var opt = makeSteelRefOptions(from: options)
            _ = steel_ref_solver_set_options(refSolver, &opt)
        }
    }

    /// Runtime gravity is backend state, not immutable compiled topology.
    public var gravity: F3 {
        get { gravityState.uniform }
        set { setRuntimeUniformGravity(newValue) }
    }
    var gravityState: SteelGravityState

    public func setWorldGravity(_ vectors: [F3]) throws {
        try setRuntimeWorldGravity(vectors)
    }

    // ── Row Storage Views (zero-copy pointers into C++ WorldRows) ───────────

    struct Int32PairView {
        let ptr: UnsafeMutablePointer<Int32>
        subscript(index: Int) -> SIMD2<Int32> {
            get { SIMD2(ptr[index * 2], ptr[index * 2 + 1]) }
            nonmutating set {
                ptr[index * 2] = newValue.x
                ptr[index * 2 + 1] = newValue.y
            }
        }
    }

    struct RowTypeView {
        let ptr: UnsafeMutablePointer<Int32>
        subscript(index: Int) -> RowType {
            get { RowType(rawValue: ptr[index]) ?? .contact }
            nonmutating set { ptr[index] = newValue.rawValue }
        }
    }

    struct Int32AsIntView {
        let ptr: UnsafeMutablePointer<Int32>
        subscript(index: Int) -> Int {
            get { Int(ptr[index]) }
            nonmutating set { ptr[index] = Int32(newValue) }
        }
    }

    struct UInt8AsBoolView {
        let ptr: UnsafeMutablePointer<UInt8>
        subscript(index: Int) -> Bool {
            get { ptr[index] != 0 }
            nonmutating set { ptr[index] = newValue ? 1 : 0 }
        }
    }

    final class Rows {
        private let countPtr: UnsafeMutablePointer<Int32>
        private let limitEndPtr: UnsafeMutablePointer<Int32>
        private let closureEndPtr: UnsafeMutablePointer<Int32>
        private let contactEndPtr: UnsafeMutablePointer<Int32>

        var count: Int {
            get { Int(countPtr.pointee) }
            set { countPtr.pointee = Int32(newValue) }
        }
        var limitEnd: Int {
            get { Int(limitEndPtr.pointee) }
            set { limitEndPtr.pointee = Int32(newValue) }
        }
        var closureEnd: Int {
            get { Int(closureEndPtr.pointee) }
            set { closureEndPtr.pointee = Int32(newValue) }
        }
        var contactEnd: Int {
            get { Int(contactEndPtr.pointee) }
            set { contactEndPtr.pointee = Int32(newValue) }
        }

        let blockStart: Int32PairView
        let blockWidth: Int32PairView
        let slotBody: Int32PairView
        let J: UnsafeMutablePointer<Float>
        let Y: UnsafeMutablePointer<Float>
        let Ysplit: UnsafeMutablePointer<Float>
        let diag: UnsafeMutablePointer<Float>
        let diagSplit: UnsafeMutablePointer<Float>
        let rhs: UnsafeMutablePointer<Float>
        let rhsUnbiased: UnsafeMutablePointer<Float>
        let lambda: UnsafeMutablePointer<Float>
        let type: RowTypeView
        let parent: Int32AsIntView
        let mu: UnsafeMutablePointer<Float>
        let phi: UnsafeMutablePointer<Float>
        let restitution: UnsafeMutablePointer<Float>
        let depenetration: UnsafeMutablePointer<Float>
        let targetVelocity: UnsafeMutablePointer<Float>
        let contactFlags: UnsafeMutablePointer<UInt8>
        let isPropagation: UInt8AsBoolView
        let frictionLoad: Int32PairView
        let stride: Int

        init(view: steel_ref_row_view_mut) {
            countPtr = view.count_ptr!
            limitEndPtr = view.limit_end_ptr!
            closureEndPtr = view.closure_end_ptr!
            contactEndPtr = view.contact_end_ptr!
            blockStart = Int32PairView(ptr: view.block_start!)
            blockWidth = Int32PairView(ptr: view.block_width!)
            slotBody = Int32PairView(ptr: view.slot_body!)
            J = view.J!
            Y = view.Y!
            Ysplit = view.Y_split!
            diag = view.diag!
            diagSplit = view.diag_split!
            rhs = view.rhs!
            rhsUnbiased = view.rhs_unbiased!
            lambda = view.lambda!
            type = RowTypeView(ptr: view.type!)
            parent = Int32AsIntView(ptr: view.parent!)
            mu = view.mu!
            phi = view.phi!
            restitution = view.restitution!
            depenetration = view.depenetration!
            targetVelocity = view.target_velocity!
            contactFlags = view.contact_flags!
            isPropagation = UInt8AsBoolView(ptr: view.is_propagation!)
            frictionLoad = Int32PairView(ptr: view.friction_load!)
            stride = Int(view.stride)
        }

        func clear() {
            count = 0
            contactEnd = 0
            limitEnd = 0
            closureEnd = 0
        }
    }

    let blockDofs: Int
    let rowStride: Int
    let rows: [Rows]

    enum RowType: Int32 {
        case contact = 0
        case friction = 2
        case jointLimit = 3
        case velocityLimit = 4
        case bilateral = 5
        case drive = 8
        case rotor = 9
        case jointFriction = 10
        case rolling = 11
        case spin = 12
        case mimic = 13
        case torsion = 14
    }

    struct ExternalPairKey: Hashable {
        let world: Int32
        let shapeA: Int32
        let shapeB: Int32
        var page = 0
    }

    let pairBodyA: [Int32]
    let pairBodyB: [Int32]
    let contactPairWarmCapacity: Int
    let externalPairIdentityLimit: Int

    private let hasContactAdhesion: Bool
    private let hasContactTorsion: Bool

    // ── Live Inspection Properties Backed by SteelRef Workspace ─────────────

    public var lastStageTimings: SteelStageTimings {
        var t = steel_ref_stage_timings()
        steel_ref_get_timings(refSolver, &t)
        var out = SteelStageTimings()
        out.forwardInverseDynamics = t.forward_inverse_dynamics
        out.massMatrix = t.mass_matrix
        out.factorization = t.factorization
        out.contactProduction = t.contact_production
        out.contactRowAssembly = t.contact_row_assembly
        out.responseSolve = t.response_solve
        out.warmStart = t.warm_start
        out.positionPGS = t.position_pgs
        out.warmPersistence = t.warm_persistence
        out.velocityPGS = t.velocity_pgs
        out.integration = t.integration
        out.total = t.total
        return out
    }

    var stepCounter: Int {
        Int(steel_ref_get_step_counter(refSolver))
    }

    public var brokenClosureCount: Int {
        Int(steel_ref_broken_closure_count(refSolver))
    }

    public var rowCapacityUsage: [SteelRowCapacityUsage] {
        guard model.worldCount > 0 else { return [] }
        var buf = [steel_ref_row_capacity_usage](
            repeating: steel_ref_row_capacity_usage(), count: model.worldCount)
        let n = Int(buf.withUnsafeMutableBufferPointer { p in
            steel_ref_get_row_capacity_usage(refSolver, p.baseAddress, Int32(model.worldCount))
        })
        return (0..<min(n, model.worldCount)).map { i in
            SteelRowCapacityUsage(
                capacity: Int(buf[i].capacity),
                demanded: Int(buf[i].demanded),
                emitted: Int(buf[i].emitted))
        }
    }

    public var constraintOverflow: [Bool] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_constraint_overflow(refSolver, &count), count > 0 else { return [] }
        return UnsafeBufferPointer(start: ptr, count: Int(count)).map { $0 != 0 }
    }

    public var articulationActive: [Bool] {
        guard model.articulationCount > 0 else { return [] }
        var raw = [UInt8](repeating: 1, count: model.articulationCount)
        raw.withUnsafeMutableBufferPointer { p in
            steel_ref_get_active_masks(refSolver, p.baseAddress, Int32(model.articulationCount), nil, 0)
        }
        return raw.map { $0 != 0 }
    }

    public var bodyActive: [Bool] {
        guard model.bodyCount > 0 else { return [] }
        var raw = [UInt8](repeating: 1, count: model.bodyCount)
        raw.withUnsafeMutableBufferPointer { p in
            steel_ref_get_active_masks(refSolver, nil, 0, p.baseAddress, Int32(model.bodyCount))
        }
        return raw.map { $0 != 0 }
    }

    var bodyQ: [Transform] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_body_q(refSolver, &count), count > 0 else { return [] }
        return UnsafeBufferPointer(start: ptr, count: Int(count)).map(fromCRef)
    }

    var bodyComWorld: [F3] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_body_com_world(refSolver, &count), count > 0 else { return [] }
        return UnsafeBufferPointer(start: ptr, count: Int(count)).map(fromCRef)
    }

    var articulationOrigin: [F3] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_art_origin(refSolver, &count), count > 0 else { return [] }
        return UnsafeBufferPointer(start: ptr, count: Int(count)).map(fromCRef)
    }

    var bodyV: [SpatialVector] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_body_v(refSolver, &count), count > 0 else { return [] }
        return (0..<Int(count)).map { i in
            let o = i * 6
            return SpatialVector(
                lin: F3(ptr[o], ptr[o + 1], ptr[o + 2]),
                ang: F3(ptr[o + 3], ptr[o + 4], ptr[o + 5]))
        }
    }

    var bodyA: [SpatialVector] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_body_a(refSolver, &count), count > 0 else { return [] }
        return (0..<Int(count)).map { i in
            let o = i * 6
            return SpatialVector(
                lin: F3(ptr[o], ptr[o + 1], ptr[o + 2]),
                ang: F3(ptr[o + 3], ptr[o + 4], ptr[o + 5]))
        }
    }

    var qdWork: [Float] {
        get {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_qd_work(refSolver, &count), count > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: ptr, count: Int(count)))
        }
        set {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_qd_work_mut(refSolver, &count), count > 0 else { return }
            let n = min(Int(count), newValue.count)
            for i in 0..<n { ptr[i] = newValue[i] }
        }
    }

    var tau: [Float] {
        get {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_tau(refSolver, &count), count > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: ptr, count: Int(count)))
        }
        set {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_tau_mut(refSolver, &count), count > 0 else { return }
            let n = min(Int(count), newValue.count)
            for i in 0..<n { ptr[i] = newValue[i] }
        }
    }

    var vHat: [Float] {
        get {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_v_hat(refSolver, &count), count > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: ptr, count: Int(count)))
        }
        set {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_v_hat_mut(refSolver, &count), count > 0 else { return }
            let n = min(Int(count), newValue.count)
            for i in 0..<n { ptr[i] = newValue[i] }
        }
    }

    var vOut: [Float] {
        get {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_v_out(refSolver, &count), count > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: ptr, count: Int(count)))
        }
        set {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_v_out_mut(refSolver, &count), count > 0 else { return }
            let n = min(Int(count), newValue.count)
            for i in 0..<n { ptr[i] = newValue[i] }
        }
    }

    var warmLambda: [Float] {
        get {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_warm_lambda(refSolver, &count), count > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: ptr, count: Int(count)))
        }
        set {
            var count: Int32 = 0
            guard let ptr = steel_ref_get_warm_lambda_mut(refSolver, &count), count > 0 else { return }
            let n = min(Int(count), newValue.count)
            for i in 0..<n { ptr[i] = newValue[i] }
        }
    }

    var H: [[Float]] {
        (0..<model.articulationCount).map { art in
            var dim: Int32 = 0
            guard let ptr = steel_ref_get_H_ptr(refSolver, Int32(art), &dim), dim > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: ptr, count: Int(dim * dim)))
        }
    }

    var L: [[Float]] {
        (0..<model.articulationCount).map { art in
            var dim: Int32 = 0
            guard let ptr = steel_ref_get_L_ptr(refSolver, Int32(art), &dim), dim > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: ptr, count: Int(dim * dim)))
        }
    }

    var closureBroken: [Bool] {
        var count: Int32 = 0
        guard let ptr = steel_ref_get_closure_broken(refSolver, &count), count > 0 else { return [] }
        return UnsafeBufferPointer(start: ptr, count: Int(count)).map { $0 != 0 }
    }

    var externalPairIdentity: [ExternalPairKey: Int] {
        let total = Int(steel_ref_get_external_pair_entries(refSolver, nil, nil, 0))
        guard total > 0 else { return [:] }
        var keys = [Int32](repeating: 0, count: total * 4)
        var ids = [Int32](repeating: 0, count: total)
        let written = Int(keys.withUnsafeMutableBufferPointer { pK in
            ids.withUnsafeMutableBufferPointer { pId in
                steel_ref_get_external_pair_entries(refSolver, pK.baseAddress, pId.baseAddress, Int32(total))
            }
        })
        var dict: [ExternalPairKey: Int] = [:]
        dict.reserveCapacity(written)
        for i in 0..<min(written, total) {
            let k = ExternalPairKey(
                world: keys[i * 4], shapeA: keys[i * 4 + 1],
                shapeB: keys[i * 4 + 2], page: Int(keys[i * 4 + 3]))
            dict[k] = Int(ids[i])
        }
        return dict
    }

    var frictionPatchHistory: [SteelFrictionPair: SteelFrictionPatchHistory] {
        let total = Int(steel_ref_get_friction_patch_rows(refSolver, nil, 0))
        guard total > 0 else { return [:] }
        var entries = [steel_ref_friction_patch_row](
            repeating: steel_ref_friction_patch_row(), count: total)
        let written = Int(entries.withUnsafeMutableBufferPointer { p in
            steel_ref_get_friction_patch_rows(refSolver, p.baseAddress, Int32(total))
        })
        var result: [SteelFrictionPair: SteelFrictionPatchHistory] = [:]
        for i in 0..<min(written, total) {
            let e = entries[i]
            let pair = SteelFrictionPair(
                world: Int(e.world), bodyA: Int(e.body_a), bodyB: Int(e.body_b),
                staticShape: e.body_b < 0 && e.static_shape >= 0 ? e.static_shape : nil)
            var rec = SteelFrictionAnchorRecord()
            rec.matched = e.matched
            rec.valid = e.valid
            rec.row = Int(e.row)
            var hist = result[pair] ?? SteelFrictionPatchHistory()
            hist.step = Int(e.step)
            hist.records.append(rec)
            result[pair] = hist
        }
        return result
    }

    // ── Configuration Validation ────────────────────────────────────────────

    private static func pinchUnsupportedReason(
        _ options: SteelOptions,
        adhesive: Bool,
        torsion: Bool
    ) -> String? {
        guard options.pinchBlocks else { return nil }
        if options.contactCompliance {
            return "pinchBlocks is incompatible with contactCompliance"
        }
        if options.frictionModel.coupledMode != 0 {
            return "pinchBlocks requires a decoupled friction model (incompatible with \(options.frictionModel))"
        }
        if adhesive {
            return "pinchBlocks is incompatible with contact adhesion"
        }
        if torsion {
            return "pinchBlocks is incompatible with articulated contact torsion (shared Coulomb budget)"
        }
        return nil
    }

    private static func pinchTopologyInactiveReason(model: SteelModel) -> String? {
        if model.maxWorldDofs <= 0 {
            return "model has no degrees of freedom"
        }
        var artsPerWorld = [Int](repeating: 0, count: max(model.worldCount, 1))
        var hasNonFreeArt = false
        for a in 0..<model.articulationCount {
            let w = Int(model.articulationWorld[a])
            if w >= 0 && w < artsPerWorld.count { artsPerWorld[w] += 1 }
            let jStart = Int(model.articulationJointStart[a])
            let jCount = Int(model.articulationJointStart[a + 1]) - jStart
            if jCount > 1 || (jCount == 1 && model.jointType[jStart] != SteelJointType.free.rawValue) {
                hasNonFreeArt = true
            }
        }
        let maxArtsInWorld = artsPerWorld.max() ?? 0
        if maxArtsInWorld < 2 {
            return "requires at least 2 articulations per world (found \(maxArtsInWorld))"
        }
        if !hasNonFreeArt {
            return "requires at least one non-free articulation"
        }
        return nil
    }

    func constraintScheduleUnsupportedReason() -> String? {
        if let reason = options.metalContactUnsupportedReason(
            model: model, adhesive: hasContactAdhesion, torsion: hasContactTorsion,
            response: articulatedContactResponse)
        {
            return reason
        }
        if let reason = Self.pinchUnsupportedReason(
            options, adhesive: hasContactAdhesion, torsion: hasContactTorsion)
        {
            return reason
        }
        if let reason = model.serialOptionsUnsupportedReason(options, response: articulatedContactResponse) {
            return reason
        }
        if options.nesterovMomentum && !supportsNesterovMomentum {
            return "nesterov_momentum must be enabled at solver construction"
        }
        return nil
    }

    // ── Initialization & Cleanup ────────────────────────────────────────────

    /// Throws `SteelConfigurationError.unsupported` for a model the configuration cannot run.
    public convenience init(
        model: SteelModel, options: SteelOptions = SteelOptions(),
        configuration: SteelSolverConfiguration,
        capacity: SteelCapacity = SteelCapacity(),
        contactStorage: SteelContactStorage = .compatible,
        authoredBodyRotations: [Quat] = []
    ) throws {
        guard configuration.solveMode == .serial else {
            throw SteelConfigurationError.unsupported("colored scheduling requires a Metal solver")
        }
        if let reason = options.metalContactUnsupportedReason(
            model: model, adhesive: model.hasContactAdhesion, torsion: model.hasContactTorsion,
            response: configuration.articulatedContactResponse)
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        if let reason = Self.pinchUnsupportedReason(
            options, adhesive: model.hasContactAdhesion, torsion: model.hasContactTorsion)
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        if configuration.articulatedContactResponse == .propagation,
            let reason = model.propagationUnsupportedReason()
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        if let reason = model.mimicUnsupportedReason() ?? model.passiveMaterialUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        if let reason = model.serialOptionsUnsupportedReason(options, response: configuration.articulatedContactResponse) {
            throw SteelConfigurationError.unsupported(reason)
        }
        try self.init(
            model: model, options: options, capacity: capacity,
            contactStorage: contactStorage,
            articulatedContactResponse: configuration.articulatedContactResponse,
            authoredBodyRotations: authoredBodyRotations,
            strictValidation: true)
    }

    public convenience init(
        model: SteelModel, options: SteelOptions = SteelOptions(),
        capacity: SteelCapacity = SteelCapacity(),
        contactStorage: SteelContactStorage = .compatible,
        articulatedContactResponse: SteelArticulatedContactResponse = .immediate,
        authoredBodyRotations: [Quat] = []
    ) {
        do {
            try self.init(
                model: model, options: options, capacity: capacity,
                contactStorage: contactStorage,
                articulatedContactResponse: articulatedContactResponse,
                authoredBodyRotations: authoredBodyRotations,
                strictValidation: false)
        } catch {
            preconditionFailure("SteelRef solver initialization failed: \(error)")
        }
    }

    private init(
        model: SteelModel, options: SteelOptions,
        capacity: SteelCapacity,
        contactStorage: SteelContactStorage,
        articulatedContactResponse: SteelArticulatedContactResponse,
        authoredBodyRotations: [Quat],
        strictValidation: Bool
    ) throws {
        let capacity = capacity.constraintFamilies == nil && options.constraintFamilies != nil
            ? SteelCapacity(
                maxRowsPerWorld: capacity.maxRowsPerWorld,
                maxContactPairsPerWorld: capacity.maxContactPairsPerWorld,
                constraintFamilies: options.constraintFamilies)
            : capacity
        var model = model.integrated()
        precondition((try? model.validateContactPatchLeaves()) != nil, "invalid contact patch geometry")
        model.preparePatchLeafDefaults()
        precondition(
            articulatedContactResponse == .immediate || model.propagationUnsupportedReason() == nil,
            model.propagationUnsupportedReason() ?? "")
        if let reason = model.mimicUnsupportedReason() ?? model.passiveMaterialUnsupportedReason() {
            preconditionFailure(reason)
        }

        self.model = model
        self.options = options
        self.capacity = capacity
        self.contactStorage = contactStorage
        self.articulatedContactResponse = articulatedContactResponse
        self.supportsNesterovMomentum = options.nesterovMomentum
        self.hasContactAdhesion = model.hasContactAdhesion
        self.hasContactTorsion = model.hasContactTorsion
        self.pinchTopologyReason = Self.pinchTopologyInactiveReason(model: model)
        self.gravityState = SteelGravityState(
            uniform: model.gravity,
            usesAuthored: !model.initialArticulationGravities.isEmpty)

        let builtModel = try makeSteelRefModel(from: model, authoredBodyRotations: authoredBodyRotations)
        defer { steel_ref_model_destroy(builtModel) }
        var cfg = steel_ref_solver_config()
        steel_ref_solver_config_init(&cfg)
        cfg.options = makeSteelRefOptions(from: options)
        cfg.capacity = makeSteelRefCapacity(from: capacity)
        cfg.contact_storage = contactStorageToCRef(contactStorage)
        cfg.contact_response = contactResponseToCRef(articulatedContactResponse)
        cfg.registry = nil
        cfg.strict_validation = strictValidation

        var err = steel_ref_error()
        steel_ref_error_clear(&err)
        guard let builtSolver = steel_ref_solver_create(builtModel, &cfg, &err) else {
            let msg = steelRefErrorMessage(err)
            if strictValidation {
                throw SteelConfigurationError.unsupported(
                    msg.isEmpty ? "SteelRef solver initialization failed" : msg)
            }
            preconditionFailure("SteelRef solver initialization failed: \(msg)")
        }

        self.refSolver = builtSolver

        var builtRows: [Rows] = []
        builtRows.reserveCapacity(model.worldCount)
        var firstBlockDofs = max(6, Int(model.articulationDofCount.max() ?? 6))
        var firstStride = 2 * firstBlockDofs
        for w in 0..<model.worldCount {
            var rv = steel_ref_row_view_mut()
            let rc = steel_ref_get_row_view_mut(builtSolver, Int32(w), &rv)
            precondition(rc == Int32(STEEL_REF_OK.rawValue), "failed to acquire row view for world \(w)")
            if w == 0 {
                firstBlockDofs = Int(rv.block_dofs)
                firstStride = Int(rv.stride)
            }
            builtRows.append(Rows(view: rv))
        }
        self.blockDofs = firstBlockDofs
        self.rowStride = firstStride
        self.rows = builtRows

        var pA: UnsafePointer<Int32>? = nil
        var pB: UnsafePointer<Int32>? = nil
        var pairCount: Int32 = 0
        steel_ref_get_pair_bodies(builtSolver, &pA, &pB, &pairCount)
        if pairCount > 0, let pA, let pB {
            self.pairBodyA = Array(UnsafeBufferPointer(start: pA, count: Int(pairCount)))
            self.pairBodyB = Array(UnsafeBufferPointer(start: pB, count: Int(pairCount)))
        } else {
            self.pairBodyA = []
            self.pairBodyB = []
        }

        var warmCap: Int32 = 0
        var extLimit: Int32 = 0
        steel_ref_get_warm_capacities(builtSolver, &warmCap, &extLimit)
        self.contactPairWarmCapacity = Int(warmCap)
        self.externalPairIdentityLimit = Int(extLimit)
    }

    deinit {
        steel_ref_solver_destroy(refSolver)
        if let reg = refRegistry {
            steel_ref_registry_destroy(reg)
        }
    }

    // ── History, Mass Matrix Cache & Capacity ───────────────────────────────

    func invalidateMassMatrix(worlds: Set<Int>) {
        guard !worlds.isEmpty else { return }
        let w32 = worlds.map(Int32.init)
        w32.withUnsafeBufferPointer { p in
            steel_ref_invalidate_mass_matrix_worlds(refSolver, p.baseAddress, Int32(w32.count))
        }
    }

    public func invalidateMassMatrix() {
        steel_ref_invalidate_mass_matrix(refSolver)
    }

    public func checkConstraintCapacity() throws {
        if steel_ref_check_constraint_capacity(refSolver) != Int32(STEEL_REF_OK.rawValue) {
            throw SteelConfigurationError.unsupported("constraint capacity exceeded: dropped contacts or constraint rows")
        }
    }

    public func resetHistory() {
        steel_ref_reset_history(refSolver)
    }

    // ── Poses, Motion & Interaction ─────────────────────────────────────────

    public func worldPoses(_ state: SteelState) -> [Transform] {
        state.preconditionLayout(for: model)
        forwardKinematics(state)
        return bodyQ
    }

    private func rawWorldBodyStates(_ state: SteelState) -> [SteelBodyState] {
        state.preconditionLayout(for: model)
        guard model.bodyCount > 0 else { return [] }
        var raw = [steel_ref_body_state](repeating: steel_ref_body_state(), count: model.bodyCount)
        let n: Int32 = withStateView(state, bodyCount: model.bodyCount) { pState in
            raw.withUnsafeMutableBufferPointer { pOut in
                steel_ref_get_world_body_states(refSolver, pState, pOut.baseAddress, Int32(model.bodyCount))
            }
        }
        return (0..<min(Int(n), model.bodyCount)).map { i in
            SteelBodyState(
                pose: fromCRef(raw[i].pose),
                linearVelocity: fromCRef(raw[i].linear_velocity),
                angularVelocity: fromCRef(raw[i].angular_velocity))
        }
    }

    public func worldBodyStates(_ state: SteelState) -> [SteelBodyState] {
        let base = rawWorldBodyStates(state)
        guard !model.passthroughTwists.isEmpty else { return base }
        let compiledPoses = bodyQ
        return base.indices.map { i in
            if let twist = model.passthroughTwists[i] {
                let pose = base[i].pose
                let com = compiledPoses[i].rotation.act(model.bodyCom[i])
                return SteelBodyState(
                    pose: pose,
                    linearVelocity: twist.linear - simd_cross(twist.angular, com),
                    angularVelocity: twist.angular)
            }
            return base[i]
        }
    }

    public func bodyPoseStream(
        _ state: SteelState,
        sceneBodyOfSteelBody: [Int]
    ) -> BodyPoseStream {
        precondition(
            sceneBodyOfSteelBody.count == model.bodyCount,
            "Steel body map does not match model")
        let states = rawWorldBodyStates(state)
        // External collision colliders are compiled in each body's principal frame (`bodyQ`),
        // matching Metal's `bodyRotations` rather than authored `linkRotations`.
        let compiledPoses = bodyQ
        let dynamic = (0..<model.bodyCount).map { body -> BodyPoseRecord in
            let s = states[body]
            return BodyPoseRecord(
                body: sceneBodyOfSteelBody[body],
                position: s.pose.position,
                rotation: compiledPoses[body].rotation,
                linearVelocity: s.linearVelocity,
                angularVelocity: s.angularVelocity)
        }
        guard !model.kinematicRotations.isEmpty else { return BodyPoseStream(records: dynamic) }
        return BodyPoseStream(records: dynamic + model.kinematicRotations.map { $0.pose(at: state.time) })
    }

    public func applyPointSpring(
        body: Int, localAnchor: F3, worldTarget: F3,
        stiffness: Float, damping: Float,
        state: inout SteelState
    ) {
        state.preconditionLayout(for: model)
        var applied = state.appliedTau
        withStateView(state, bodyCount: model.bodyCount) { pState in
            applied.withUnsafeMutableBufferPointer { pTau in
                steel_ref_apply_point_spring(
                    refSolver,
                    Int32(body),
                    toCRef(localAnchor),
                    toCRef(worldTarget),
                    stiffness,
                    damping,
                    pState,
                    pTau.baseAddress)
            }
        }
        state.appliedTau = applied
    }

    // ── Stage-by-Stage Entry Points (Delegated to SteelRef) ─────────────────

    func forwardKinematics(_ state: SteelState) {
        state.q.withUnsafeBufferPointer { pQ in
            steel_ref_forward_kinematics(refSolver, pQ.baseAddress)
        }
    }

    func updateBodyMotion(_ state: SteelState) {
        state.preconditionLayout(for: model)
        withStateView(state, bodyCount: model.bodyCount) { pState in
            steel_ref_update_body_motion(refSolver, pState)
        }
    }

    func inverseDynamics(_ state: SteelState, dt: Float = 0) {
        withStateView(state, bodyCount: model.bodyCount) { pState in
            steel_ref_inverse_dynamics(refSolver, pState, dt)
        }
    }

    func computeTau(_ state: SteelState, dt: Float) {
        withStateView(state, bodyCount: model.bodyCount) { pState in
            steel_ref_compute_tau(refSolver, pState, dt)
        }
    }

    func massMatrix(worlds: Set<Int>? = nil) {
        if let worlds {
            var mask = [UInt8](repeating: 0, count: model.worldCount)
            for w in worlds where (0..<model.worldCount).contains(w) { mask[w] = 1 }
            mask.withUnsafeBufferPointer { p in
                steel_ref_mass_matrix(refSolver, p.baseAddress, Int32(model.worldCount))
            }
        } else {
            steel_ref_mass_matrix(refSolver, nil, 0)
        }
    }

    func factorize(worlds: Set<Int>? = nil) {
        if let worlds {
            var mask = [UInt8](repeating: 0, count: model.worldCount)
            for w in worlds where (0..<model.worldCount).contains(w) { mask[w] = 1 }
            mask.withUnsafeBufferPointer { p in
                steel_ref_factorize(refSolver, p.baseAddress, Int32(model.worldCount))
            }
        } else {
            steel_ref_factorize(refSolver, nil, 0)
        }
    }

    func choleskyInPlace(from A: [Float], into Lout: inout [Float], n: Int) {
        A.withUnsafeBufferPointer { pA in
            Lout.withUnsafeMutableBufferPointer { pL in
                steel_ref_cholesky_in_place(pA.baseAddress, pL.baseAddress, Int32(n), options.massMatrixRelativeLoad)
            }
        }
    }

    func solveInPlace(art: Int, _ x: inout [Float], base: Int) {
        x.withUnsafeMutableBufferPointer { pX in
            guard let ptr = pX.baseAddress else { return }
            steel_ref_solve_in_place(refSolver, Int32(art), ptr.advanced(by: base))
        }
    }

    func predictor(_ state: SteelState, dt: Float) {
        withStateView(state, bodyCount: model.bodyCount) { pState in
            steel_ref_predictor(refSolver, pState, dt)
        }
    }
}
