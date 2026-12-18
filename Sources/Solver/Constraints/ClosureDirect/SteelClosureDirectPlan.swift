// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene

/// Host-side symbolic analysis for the sparse direct loop-closure solve
/// (`K = H + J_c^T W J_c`), ported from Newton's `closure_direct_symbolic.py`
/// (commit `a43b52fb`).
///
/// Computed once per unique looped articulation topology:
/// - Ancestor layout of `H` (`ancestors[d, s]`, `na[d]`, `NA`).
/// - Deterministic minimum-degree fill-reducing ordering (`perm`, `iperm`).
/// - Fundamental supernodes and height levels in the supernodal elimination tree.
/// - Packed column storage of `L` (`P K P^T = L L^T`), left-looking update pairs,
///   row-wise forward-solve structure, and gather tables for `H` and closure `J_c`.
public struct SteelClosureDirectPlan: Sendable {
    /// Number of DOFs in this articulation.
    public let n: Int
    /// Maximum ancestor chain length (`NA`).
    public let naMax: Int
    /// Flattened `n * naMax` ancestor table: `ancestors[d * naMax + s]` is the `s`-th DOF on `d`'s root path (`s == 0`: `d`).
    public let ancestors: [Int32]
    /// Number of ancestors for each DOF `d`.
    public let na: [Int32]
    /// Per closure, the sorted local DOFs in its static support.
    public let supports: [[Int32]]
    /// Maximum support size across closures in this articulation.
    public let maxSupport: Int

    /// Elimination order: `perm[newIdx] = oldDof`, `iperm[oldDof] = newIdx`.
    public let perm: [Int32]
    public let iperm: [Int32]

    /// Supernode structure (`S` supernodes across `nlev` height levels).
    public let supernodeCount: Int
    public let levelCount: Int
    public let snC0: [Int32]       // length S + 1
    public let snW: [Int32]        // length S
    public let snQ: [Int32]        // length S
    public let lvlSn: [Int32]      // length S
    public let lvlStart: [Int32]   // length nlev + 1

    /// Packed column storage of `L` (`nnz` entries).
    public let nnz: Int
    public let colOff: [Int32]     // length n + 1
    public let rowIdx: [Int32]     // length nnz

    /// Left-looking update pairs `(d, p0, p1, relBase)` grouped by target supernode `s`.
    public let updStart: [Int32]   // length S + 1
    public let pairs: [SIMD4<Int32>]
    public let rel: [Int32]

    /// Row-wise off-diagonal structure of `L` for forward solve `L y = b`.
    public let rowPtr: [Int32]     // length n + 1
    public let rowCol: [Int32]
    public let rowEnt: [Int32]

    /// Assembly tables: `hIdx[e]` maps packed entry `e` to `d * naMax + s` (or `-1`).
    public let hIdx: [Int32]       // length nnz
    /// Closure contributions to packed entry `e`: `(k << 12) | (a << 6) | b`.
    /// Note: supports up to 64 DOFs per closure support and 1024 closures per articulation.
    /// For wider supports (> 64), `asmClosure`, `asmA`, `asmB` are used directly.
    public let asmPtr: [Int32]     // length nnz + 1
    public let asmRec: [SIMD3<Int32>]  // (closureIdx, supportPosA, supportPosB)

    /// `g0 = -J^T W r0` gather per permuted DOF `i`: `(closureIdx, supportPosA)`.
    public let gPtr: [Int32]       // length n + 1
    public let gList: [SIMD2<Int32>]

    /// Rows of `H` in permuted order (for refinement products `H * x`): `(haIdx, permCol)`.
    public let hPtr: [Int32]       // length n + 1
    public let hList: [SIMD2<Int32>]

    public init(parent: [Int], supports: [[Int]], order: [Int]? = nil) {
        let n = parent.count
        self.n = n
        var chains: [[Int]] = []
        chains.reserveCapacity(n)
        var maxLen = 1
        for d in 0..<n {
            var c: [Int] = []
            var k = d
            while k >= 0 {
                c.append(k)
                k = parent[k]
            }
            if c.count > maxLen { maxLen = c.count }
            chains.append(c)
        }
        self.naMax = maxLen
        var anc = [Int32](repeating: -1, count: max(n * maxLen, 1))
        var naArr = [Int32](repeating: 0, count: n)
        for d in 0..<n {
            naArr[d] = Int32(chains[d].count)
            for (s, a) in chains[d].enumerated() {
                anc[d * maxLen + s] = Int32(a)
            }
        }
        self.ancestors = anc
        self.na = naArr
        self.supports = supports.map { $0.map(Int32.init) }
        self.maxSupport = max(supports.map(\.count).max() ?? 1, 1)

        // Pattern of K in original DOF order.
        var adj = [Set<Int>](repeating: [], count: n)
        for d in 0..<n {
            let count = Int(naArr[d])
            for s in 1..<count {
                let a = Int(anc[d * maxLen + s])
                adj[d].insert(a)
                adj[a].insert(d)
            }
        }
        for sup in supports {
            for a in sup {
                for b in sup where b != a {
                    adj[a].insert(b)
                }
            }
        }

        let permInt: [Int]
        if let order {
            permInt = order
        } else {
            // Deterministic minimum-degree ordering (ties broken by lowest index).
            var g = adj
            var alive = Set(0..<n)
            var ord: [Int] = []
            ord.reserveCapacity(n)
            while !alive.isEmpty {
                var best = -1
                var bestDeg = Int.max
                for i in alive {
                    let deg = g[i].count
                    if deg < bestDeg || (deg == bestDeg && i < best) {
                        bestDeg = deg
                        best = i
                    }
                }
                ord.append(best)
                let nb = g[best]
                for a in nb {
                    g[a].formUnion(nb)
                    g[a].remove(a)
                    g[a].remove(best)
                }
                alive.remove(best)
            }
            permInt = ord
        }

        var ipermInt = [Int](repeating: 0, count: n)
        for (newIdx, oldDof) in permInt.enumerated() {
            ipermInt[oldDof] = newIdx
        }
        self.perm = permInt.map(Int32.init)
        self.iperm = ipermInt.map(Int32.init)

        // Symbolic elimination in permuted order.
        var g = [Set<Int>](repeating: [], count: n)
        for d in 0..<n {
            let nd = ipermInt[d]
            var s = Set<Int>()
            for a in adj[d] { s.insert(ipermInt[a]) }
            g[nd] = s
        }
        var cols = [[Int]](repeating: [], count: n)
        for k in 0..<n {
            let nb = g[k].filter { $0 > k }.sorted()
            cols[k] = nb
            for a in nb {
                g[a].formUnion(nb)
                g[a].remove(a)
            }
        }
        var etree = [Int](repeating: -1, count: n)
        var nchild = [Int](repeating: 0, count: n)
        for k in 0..<n {
            if let first = cols[k].first {
                etree[k] = first
                nchild[first] += 1
            }
        }

        // Fundamental supernodes.
        var snC0Int: [Int] = n > 0 ? [0] : []
        if n > 1 {
            for j in 1..<n {
                let p = j - 1
                if !(etree[p] == j && cols[p].count == cols[j].count + 1 && nchild[j] == 1) {
                    snC0Int.append(j)
                }
            }
        }
        if n > 0 { snC0Int.append(n) }
        let S = max(0, snC0Int.count - 1)
        var snOf = [Int](repeating: 0, count: n)
        var R = [[Int]](repeating: [], count: S)
        var snWInt = [Int](repeating: 0, count: S)
        var snQInt = [Int](repeating: 0, count: S)
        var sparent = [Int](repeating: -1, count: S)
        for s in 0..<S {
            let c0 = snC0Int[s], c1 = snC0Int[s + 1]
            for j in c0..<c1 { snOf[j] = s }
            R[s] = Array(c0..<c1) + cols[c1 - 1]
            snWInt[s] = c1 - c0
            snQInt[s] = R[s].count
        }
        for s in 0..<S {
            let c1 = snC0Int[s + 1]
            let ep = etree[c1 - 1]
            sparent[s] = ep >= 0 ? snOf[ep] : -1
        }

        // Height levels in supernodal elimination tree.
        var height = [Int](repeating: 0, count: S)
        for s in 0..<S where sparent[s] >= 0 {
            height[sparent[s]] = max(height[sparent[s]], height[s] + 1)
        }
        let nlev = S > 0 ? (height.max()! + 1) : 0
        let lvlSnInt = (0..<S).sorted { a, b in
            height[a] != height[b] ? height[a] < height[b] : a < b
        }
        var lvlStartInt = [Int](repeating: 0, count: nlev + 1)
        var cursor = 0
        for lev in 0..<nlev {
            lvlStartInt[lev] = cursor
            while cursor < S && height[lvlSnInt[cursor]] == lev { cursor += 1 }
        }
        lvlStartInt[nlev] = S

        // Packed column storage.
        var colOffInt = [Int](repeating: 0, count: n + 1)
        var rowIdxInt: [Int] = []
        for s in 0..<S {
            let c0 = snC0Int[s], c1 = snC0Int[s + 1]
            for j in c0..<c1 {
                let slice = R[s][(j - c0)...]
                colOffInt[j + 1] = colOffInt[j] + slice.count
                rowIdxInt.append(contentsOf: slice)
            }
        }
        let nnz = colOffInt[n]
        var posIn = [[Int: Int]](repeating: [:], count: S)
        for s in 0..<S {
            var map: [Int: Int] = [:]
            map.reserveCapacity(R[s].count)
            for (p, r) in R[s].enumerated() { map[r] = p }
            posIn[s] = map
        }
        func entry(_ i: Int, _ j: Int) -> Int {
            let s = snOf[j]
            return colOffInt[j] + posIn[s][i]! - (j - snC0Int[s])
        }

        // Left-looking update pairs (target s <- descendant d).
        var pairsByTarget = [[SIMD4<Int32>]](repeating: [], count: S)
        var relInt: [Int32] = []
        for d in 0..<S {
            let w = snWInt[d], q = snQInt[d]
            var p = w
            while p < q {
                let s = snOf[R[d][p]]
                var p1 = p
                while p1 < q && snOf[R[d][p1]] == s { p1 += 1 }
                let base = relInt.count
                for t in p..<q { relInt.append(Int32(posIn[s][R[d][t]]!)) }
                pairsByTarget[s].append(SIMD4(Int32(d), Int32(p), Int32(p1), Int32(base)))
                p = p1
            }
        }
        var updStartInt = [Int32](repeating: 0, count: S + 1)
        var flatPairs: [SIMD4<Int32>] = []
        for s in 0..<S {
            flatPairs.append(contentsOf: pairsByTarget[s])
            updStartInt[s + 1] = Int32(flatPairs.count)
        }

        // Row-wise off-diagonal structure of L for forward solve.
        var rowsOf = [[(Int, Int)]](repeating: [], count: n)
        for j in 0..<n {
            for t in (colOffInt[j] + 1)..<colOffInt[j + 1] {
                rowsOf[rowIdxInt[t]].append((j, t))
            }
        }
        var rowPtrInt = [Int32](repeating: 0, count: n + 1)
        var rowColInt: [Int32] = []
        var rowEntInt: [Int32] = []
        for i in 0..<n {
            for (j, t) in rowsOf[i] {
                rowColInt.append(Int32(j))
                rowEntInt.append(Int32(t))
            }
            rowPtrInt[i + 1] = Int32(rowColInt.count)
        }

        // Assembly gather tables.
        var hIdxInt = [Int32](repeating: -1, count: nnz)
        for d in 0..<n {
            for s in 0..<Int(naArr[d]) {
                let a = Int(anc[d * maxLen + s])
                let i = ipermInt[d], j = ipermInt[a]
                hIdxInt[entry(max(i, j), min(i, j))] = Int32(d * maxLen + s)
            }
        }
        var contrib = [[SIMD3<Int32>]](repeating: [], count: nnz)
        for (k, sup) in supports.enumerated() {
            for a in 0..<sup.count {
                for b in a..<sup.count {
                    let i = ipermInt[sup[a]], j = ipermInt[sup[b]]
                    contrib[entry(max(i, j), min(i, j))].append(SIMD3(Int32(k), Int32(a), Int32(b)))
                }
            }
        }
        var asmPtrInt = [Int32](repeating: 0, count: nnz + 1)
        var asmRecFlat: [SIMD3<Int32>] = []
        for e in 0..<nnz {
            asmRecFlat.append(contentsOf: contrib[e])
            asmPtrInt[e + 1] = Int32(asmRecFlat.count)
        }

        // g0 = -J^T W r0 gather per permuted DOF.
        var gLists = [[SIMD2<Int32>]](repeating: [], count: n)
        for (k, sup) in supports.enumerated() {
            for (a, dd) in sup.enumerated() {
                gLists[ipermInt[dd]].append(SIMD2(Int32(k), Int32(a)))
            }
        }
        var gPtrInt = [Int32](repeating: 0, count: n + 1)
        var gListFlat: [SIMD2<Int32>] = []
        for i in 0..<n {
            gListFlat.append(contentsOf: gLists[i])
            gPtrInt[i + 1] = Int32(gListFlat.count)
        }

        // Rows of H in permuted order for refinement products H * x.
        var hRows = [[SIMD2<Int32>]](repeating: [], count: n)
        for d in 0..<n {
            for s in 0..<Int(naArr[d]) {
                let a = Int(anc[d * maxLen + s])
                let haIdx = Int32(d * maxLen + s)
                hRows[ipermInt[d]].append(SIMD2(haIdx, Int32(ipermInt[a])))
                if s > 0 {
                    hRows[ipermInt[a]].append(SIMD2(haIdx, Int32(ipermInt[d])))
                }
            }
        }
        var hPtrInt = [Int32](repeating: 0, count: n + 1)
        var hListFlat: [SIMD2<Int32>] = []
        for i in 0..<n {
            hListFlat.append(contentsOf: hRows[i])
            hPtrInt[i + 1] = Int32(hListFlat.count)
        }

        self.supernodeCount = S
        self.levelCount = nlev
        self.snC0 = snC0Int.map(Int32.init)
        self.snW = snWInt.map(Int32.init)
        self.snQ = snQInt.map(Int32.init)
        self.lvlSn = lvlSnInt.map(Int32.init)
        self.lvlStart = lvlStartInt.map(Int32.init)
        self.nnz = nnz
        self.colOff = colOffInt.map(Int32.init)
        self.rowIdx = rowIdxInt.map(Int32.init)
        self.updStart = updStartInt
        self.pairs = flatPairs
        self.rel = relInt
        self.rowPtr = rowPtrInt
        self.rowCol = rowColInt
        self.rowEnt = rowEntInt
        self.hIdx = hIdxInt
        self.asmPtr = asmPtrInt
        self.asmRec = asmRecFlat
        self.gPtr = gPtrInt
        self.gList = gListFlat
        self.hPtr = hPtrInt
        self.hList = hListFlat
    }

    // MARK: - CPU Reference Operations

    /// Extract ancestor-layout `Ha[d * naMax + s]` from a dense `n x n` matrix `H`.
    public func extractAncestorH(from denseH: [Float]) -> [Float] {
        var ha = [Float](repeating: 0, count: n * naMax)
        for d in 0..<n {
            for s in 0..<Int(na[d]) {
                let a = Int(ancestors[d * naMax + s])
                ha[d * naMax + s] = denseH[d * n + a]
            }
        }
        return ha
    }

    /// Assemble packed `P K P^T` (lower triangle) from ancestor-layout `Ha` and scaled closure rows
    /// `scaledJ[k][r * supportCount + a]`.
    public func assemble(ha: [Float], scaledJ: [[Float]], rowCounts: [Int]) -> [Float] {
        var Lv = [Float](repeating: 0, count: nnz)
        for e in 0..<nnz {
            var v: Float = hIdx[e] >= 0 ? ha[Int(hIdx[e])] : 0
            for c in Int(asmPtr[e])..<Int(asmPtr[e + 1]) {
                let rec = asmRec[c]
                let k = Int(rec.x), a = Int(rec.y), b = Int(rec.z)
                let rc = rowCounts[k]
                let ns = supports[k].count
                let Jk = scaledJ[k]
                for r in 0..<rc {
                    v += Jk[r * ns + a] * Jk[r * ns + b]
                }
            }
            Lv[e] = v
        }
        return Lv
    }

    /// Left-looking supernodal Cholesky with automatic diagonal-shift refactor on near-singular poses
    /// (Newton PRs #46, #139). Returns `(L, diagK, shifted)`.
    public func factor(
        assembledK: [Float], pivotFloor: Float, pivotShift: Float
    ) -> (L: [Float], diagK: [Float], shifted: Bool) {
        var diagK = [Float](repeating: 0, count: n)
        for i in 0..<n { diagK[i] = assembledK[Int(colOff[i])] }

        func tryFactor(_ initial: [Float], enforceFloor: Bool) -> ([Float], Bool) {
            var Lv = initial
            var failed = false
            for lev in 0..<levelCount {
                for li in Int(lvlStart[lev])..<Int(lvlStart[lev + 1]) {
                    let s = Int(lvlSn[li])
                    let c0 = Int(snC0[s]), w = Int(snW[s]), q = Int(snQ[s])
                    for ui in Int(updStart[s])..<Int(updStart[s + 1]) {
                        let pr = pairs[ui]
                        let d = Int(pr.x), p0 = Int(pr.y), p1 = Int(pr.z), base = Int(pr.w)
                        let c0d = Int(snC0[d]), wd = Int(snW[d]), qd = Int(snQ[d])
                        for pj in p0..<p1 {
                            let t = Int(rowIdx[Int(colOff[c0d]) + pj]) - c0
                            let colT = Int(colOff[c0 + t]) - t
                            for pi in pj..<qd {
                                var acc: Float = 0
                                for c in 0..<wd {
                                    let oc = Int(colOff[c0d + c]) - c
                                    acc += Lv[oc + pi] * Lv[oc + pj]
                                }
                                Lv[colT + Int(rel[base + pi - p0])] -= acc
                            }
                        }
                    }
                    for t in 0..<w {
                        let o = Int(colOff[c0 + t])
                        let raw = Lv[o]
                        let floorVal = max(pivotFloor * diagK[c0 + t], 1.0e-30)
                        if enforceFloor && (!raw.isFinite || raw <= floorVal) {
                            failed = true
                        }
                        let piv = max(raw, floorVal).squareRoot()
                        Lv[o] = piv
                        let invPiv = 1 / piv
                        for u in 1..<(q - t) {
                            Lv[o + u] *= invPiv
                        }
                        for t2 in (t + 1)..<w {
                            let o2 = Int(colOff[c0 + t2])
                            let scale = Lv[o + t2 - t]
                            for u in 0..<(q - t2) {
                                Lv[o2 + u] -= Lv[o + t2 - t + u] * scale
                            }
                        }
                    }
                }
            }
            return (Lv, failed)
        }

        let (L0, failed) = tryFactor(assembledK, enforceFloor: true)
        if !failed { return (L0, diagK, false) }
        var shiftedK = assembledK
        for i in 0..<n { shiftedK[Int(colOff[i])] += pivotShift * diagK[i] }
        let (L1, _) = tryFactor(shiftedK, enforceFloor: false)
        return (L1, diagK, true)
    }

    /// Solve `(P K P^T) x = b` in place on `x` (permuted order) via forward `L y = b` and backward `L^T x = y`.
    public func trisolve(L: [Float], x: inout [Float]) {
        for i in 0..<n {
            var acc: Float = 0
            for e in Int(rowPtr[i])..<Int(rowPtr[i + 1]) {
                acc += L[Int(rowEnt[e])] * x[Int(rowCol[e])]
            }
            x[i] = (x[i] - acc) / L[Int(colOff[i])]
        }
        for j in stride(from: n - 1, through: 0, by: -1) {
            let o = Int(colOff[j]), o1 = Int(colOff[j + 1])
            var acc: Float = 0
            for e in (o + 1)..<o1 {
                acc += L[e] * x[Int(rowIdx[e])]
            }
            x[j] = (x[j] - acc) / L[o]
        }
    }

    /// Multiply `y = H * x` in permuted order, optionally adding `pivotShift * diagK * x`.
    public func mulH(ha: [Float], x: [Float], diagK: [Float], shifted: Bool, pivotShift: Float) -> [Float] {
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            var s: Float = shifted ? pivotShift * diagK[i] * x[i] : 0
            for c in Int(hPtr[i])..<Int(hPtr[i + 1]) {
                let rec = hList[c]
                s += ha[Int(rec.x)] * x[Int(rec.y)]
            }
            out[i] = s
        }
        return out
    }
}

/// Model-wide collection of direct closure plans for all looped articulations across worlds.
public struct SteelClosureDirectModelPlan: Sendable {
    public struct LoopedArticulation: Sendable {
        /// Global articulation index in `SteelModel`.
        public let articulation: Int
        /// World index containing this articulation.
        public let world: Int
        /// Global DOF start and count of this articulation.
        public let dofStart: Int
        public let dofCount: Int
        /// Index into `plans` (shared across replicated worlds with identical topology).
        public let planIndex: Int
        /// Global closure indices (in `model.closureBodyA`) factored into this articulation's `K`.
        public let closureIndices: [Int]
    }

    public let plans: [SteelClosureDirectPlan]
    public let instances: [LoopedArticulation]
    /// Fast lookup: `instanceOfArticulation[art]` -> index into `instances` (or `-1`).
    public let instanceOfArticulation: [Int]
    /// Fast lookup: `isFactoredClosure[c]` -> true when closure `c` is handled by a direct plan.
    public let isFactoredClosure: [Bool]

    /// Build direct closure plans for every articulation that has at least one same-articulation
    /// or world-anchored rigid closure without rotor impedance. Returns `nil` if no such articulation exists.
    public static func build(for model: SteelModel) -> SteelClosureDirectModelPlan? {
        guard !model.closureBodyA.isEmpty else { return nil }

        // Group eligible closures by articulation.
        let prescribedArt: [Bool] = (0..<model.articulationCount).map { art in
            let jStart = Int(model.articulationJointStart[art])
            let jEnd = Int(model.articulationJointStart[art + 1])
            return (jStart..<jEnd).contains { model.jointIsPrescribed($0) }
        }
        var closuresByArt = [[Int]](repeating: [], count: model.articulationCount)
        var isFactored = [Bool](repeating: false, count: model.closureBodyA.count)
        for c in 0..<model.closureBodyA.count {
            let bodyA = Int(model.closureBodyA[c])
            let bodyB = Int(model.closureBodyB[c])
            guard bodyB >= 0 else { continue }
            // Keep retargetable grasp slots (compiled released on a placeholder body and retargeted
            // at runtime via setCoupling) on the iterative closure path.
            if c < model.closureStartsReleased.count && model.closureStartsReleased[c] != 0 { continue }
            let artB = Int(model.jointArticulation[bodyB])
            // Exclude prescribed/kinematic articulations (whose Metal mass factor is an identity placeholder).
            if prescribedArt[artB] { continue }
            if bodyA >= 0 && prescribedArt[Int(model.jointArticulation[bodyA])] { continue }
            let sameOrWorld = bodyA < 0 || Int(model.jointArticulation[bodyA]) == artB
            let hasRotor = model.closureArmature[c] > 0 || model.closureDamping[c] > 0
            // Direct factors use a rigid penalty. Preserve the physical row impedance of
            // rotors and cables (including per-axis compliance) in the iterative block.
            let isCable = c < model.closureIsCable.count && model.closureIsCable[c] != 0
            guard sameOrWorld && !hasRotor && !isCable else { continue }
            closuresByArt[artB].append(c)
            isFactored[c] = true
        }

        var plans: [SteelClosureDirectPlan] = []
        var instances: [LoopedArticulation] = []
        var instanceOfArt = [Int](repeating: -1, count: model.articulationCount)

        // Cache plans by (parentDof, supports) signature so replicated worlds share one symbolic plan.
        struct PlanKey: Hashable {
            let parent: [Int]
            let supports: [[Int]]
        }
        var planCache: [PlanKey: Int] = [:]

        for art in 0..<model.articulationCount {
            let cls = closuresByArt[art]
            guard !cls.isEmpty else { continue }
            let dofStart = Int(model.articulationDofStart[art])
            let dofCount = Int(model.articulationDofCount[art])
            guard dofCount > 0 else { continue }
            let jStart = Int(model.articulationJointStart[art])
            let jEnd = Int(model.articulationJointStart[art + 1])

            // Build local DOF parent tree (parents before children).
            var parentDof = [Int](repeating: -1, count: dofCount)
            for j in jStart..<jEnd {
                let ds = Int(model.jointQdStart[j]) - dofStart
                let de = Int(model.jointQdStart[j + 1]) - dofStart
                let ancJ = Int(model.jointAncestor[j])
                var pDof = -1
                var curr = ancJ
                while curr >= jStart {
                    let pEnd = Int(model.jointQdStart[curr + 1]) - dofStart
                    let pStart = Int(model.jointQdStart[curr]) - dofStart
                    if pEnd > pStart {
                        pDof = pEnd - 1
                        break
                    }
                    curr = Int(model.jointAncestor[curr])
                }
                for d in ds..<de {
                    parentDof[d] = d == ds ? pDof : (d - 1)
                }
            }

            // Static DOF support for each closure in this articulation (union of ancestor paths of bodyA and bodyB).
            var supports: [[Int]] = []
            supports.reserveCapacity(cls.count)
            for c in cls {
                var sup = Set<Int>()
                for body in [Int(model.closureBodyA[c]), Int(model.closureBodyB[c])] where body >= 0 {
                    var jj = body
                    while jj >= jStart {
                        let ds = Int(model.jointQdStart[jj]) - dofStart
                        let de = Int(model.jointQdStart[jj + 1]) - dofStart
                        for d in ds..<de { sup.insert(d) }
                        jj = Int(model.jointAncestor[jj])
                    }
                }
                supports.append(sup.sorted())
            }

            let key = PlanKey(parent: parentDof, supports: supports)
            let planIdx: Int
            if let existing = planCache[key] {
                planIdx = existing
            } else {
                planIdx = plans.count
                plans.append(SteelClosureDirectPlan(parent: parentDof, supports: supports))
                planCache[key] = planIdx
            }

            instanceOfArt[art] = instances.count
            instances.append(LoopedArticulation(
                articulation: art,
                world: Int(model.articulationWorld[art]),
                dofStart: dofStart,
                dofCount: dofCount,
                planIndex: planIdx,
                closureIndices: cls))
        }

        guard !instances.isEmpty else { return nil }
        return SteelClosureDirectModelPlan(
            plans: plans,
            instances: instances,
            instanceOfArticulation: instanceOfArt,
            isFactoredClosure: isFactored)
    }
}
