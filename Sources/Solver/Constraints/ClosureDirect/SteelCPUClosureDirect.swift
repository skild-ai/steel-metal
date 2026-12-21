// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene

extension SteelCPUSolver {
    /// Per-instance state captured by the direct closure solve and consumed by the post-sweep
    /// closure reaction pass (`closure_direct_contacts="sweep"`, Newton PRs #46, #135, #136, #138, #139).
    struct DirectClosureStepState {
        let instance: SteelClosureDirectModelPlan.LoopedArticulation
        /// For each closure `kl` in `instance.closureIndices`: starting row index in `rows[w]` (or `-1` if inactive)
        /// and number of active closure rows.
        let closureRowStart: [Int]
        let closureRowCount: [Int]
        /// Scaled closure Jacobians `sqrt(W) * J` per closure `kl`: `[r * ns + a]`.
        let scaledJ: [[Float]]
        /// `sqrt(W)` per closure `kl` and row `r`: `[kl][r]`.
        let sqrtW: [[Float]]
        /// Initial closure impulses computed by the direct solve (written into `r.lambda`
        /// in `applyDirectClosureReactionCPU` so warm-start realization does not double-apply them).
        let initLambda: [[Float]]
        /// Velocity of this articulation's DOFs right after the direct closure solve (`v_closure`).
        let vClosure: [Float]
        /// Optional refined response iterate sums `Z_r` (original DOF order) keyed by swept row index.
        let refinedZ: [Int: [Float]]
        /// Whether response refinement was active (`closureDirectResponseRefinements > 0`).
        let hasRefinedZ: Bool
    }

    /// Run the coupled direct loop-closure solve `K = H + J_c^T W J_c` for all looped articulations,
    /// update `vOut`, write initial closure impulses, zero factored closure diagonals so PGS skips them,
    /// and replace the mechanism's block of `Y` (and `diag`) for every non-closure row with `K^-1 J^T`.
    func solveDirectClosuresCPU(
        unbiased: Bool,
        previousStates: [DirectClosureStepState]? = nil,
        activeWorlds: [Bool]? = nil
    ) -> [DirectClosureStepState] {
        guard let modelPlan = closureDirectPlan else { return [] }
        let eps = options.closureDirectEps
        let nsolve = max(1, 1 + options.closureDirectRefinements)
        let responseRefinements = options.closureDirectResponseRefinements
        let pivotShift = options.closureDirectPivotShift
        let pivotFloor = options.effectiveClosureDirectPivotFloor
        let massLoad = max(options.massMatrixRelativeLoad, 0)
        let closurePairBase = contactPairWarmCapacity * SteelWarmLayout.rowsPerPair
        let skipSweep = previousStates != nil

        var states: [DirectClosureStepState] = []
        states.reserveCapacity(modelPlan.instances.count)

        for (instIdx, inst) in modelPlan.instances.enumerated() {
            let plan = modelPlan.plans[inst.planIndex]
            let w = inst.world
            if let activeWorlds, !activeWorlds[w] { continue }
            let r = rows[w]
            let n = inst.dofCount
            let dofStart = inst.dofStart
            let rhsArr = unbiased ? r.rhsUnbiased : r.rhs

            // Locate each factored closure's contiguous rows in `rows[w]` via `rowIdentity`.
            let klCount = inst.closureIndices.count
            var rowStarts = [Int](repeating: -1, count: klCount)
            var rowCounts = [Int](repeating: 0, count: klCount)
            var closureRowSet = Set<Int>()
            for (kl, c) in inst.closureIndices.enumerated() {
                let idMin = closurePairBase + c * 6
                let idMax = idMin + 6
                var first = -1
                var count = 0
                for row in 0..<r.closureEnd {
                    let id = rowIdentity[w][row]
                    if id >= idMin && id < idMax {
                        if first < 0 { first = row }
                        count += 1
                        closureRowSet.insert(row)
                    }
                }
                rowStarts[kl] = first
                rowCounts[kl] = count
            }

            // Build ancestor-layout Ha from H[art] (with massLoad folded on diagonal, matching bL).
            var denseH = H[inst.articulation]
            if massLoad > 0 {
                for d in 0..<n { denseH[d * n + d] *= (1 + massLoad) }
            }
            let ha = plan.extractAncestorH(from: denseH)

            // 1. Closure row weights W, sqrt(W), q = sqrt(W) * (J v_hat + b), and scaled J.
            var scaledJ = [[Float]](repeating: [], count: klCount)
            var sqrtW = [[Float]](repeating: [], count: klCount)
            var qVals = [[Float]](repeating: [], count: klCount)
            for kl in 0..<klCount {
                let ns = plan.supports[kl].count
                let rc = rowCounts[kl]
                let rStart = rowStarts[kl]
                var Jk = [Float](repeating: 0, count: max(rc * ns, 1))
                var swk = [Float](repeating: 0, count: rc)
                var qk = [Float](repeating: 0, count: rc)
                if rStart >= 0 && rc > 0 {
                    for rowLocal in 0..<rc {
                        let rowIdx = rStart + rowLocal
                        // Clear any warm-started lambda on factored closure rows.
                        r.lambda[rowIdx] = 0
                        let slot = Int(r.blockStart[rowIdx][0]) == dofStart ? 0 : 1
                        let jBase = rowIdx * rowStride + slot * blockDofs
                        var jv: Float = 0
                        var js: Float = 0
                        for a in 0..<ns {
                            let d = Int(plan.supports[kl][a])
                            let jVal = r.J[jBase + d]
                            jv += jVal * vOut[dofStart + d]
                            let hd = ha[d * plan.naMax]
                            if hd > 0 { js += jVal * jVal / hd }
                        }
                        let wVal: Float = js > 0 ? 1.0 / (eps * js) : 0.0
                        let sw = wVal.squareRoot()
                        let b = rhsArr[rowIdx]
                        swk[rowLocal] = sw
                        qk[rowLocal] = sw * (jv + b)
                        for a in 0..<ns {
                            let d = Int(plan.supports[kl][a])
                            Jk[rowLocal * ns + a] = r.J[jBase + d] * sw
                        }
                    }
                }
                scaledJ[kl] = Jk
                sqrtW[kl] = swk
                qVals[kl] = qk
            }

            // 2. Assemble g0 = -J^T W r0 and P K P^T, then factor with automatic pivot-shift refactor.
            var g0 = [Float](repeating: 0, count: n)
            for i in 0..<n {
                var s: Float = 0
                for c in Int(plan.gPtr[i])..<Int(plan.gPtr[i + 1]) {
                    let rec = plan.gList[c]
                    let k = Int(rec.x), a = Int(rec.y)
                    let rc = rowCounts[k]
                    let ns = plan.supports[k].count
                    for rowLocal in 0..<rc {
                        s += scaledJ[k][rowLocal * ns + a] * qVals[k][rowLocal]
                    }
                }
                g0[i] = -s
            }
            let assembledK = plan.assemble(ha: ha, scaledJ: scaledJ, rowCounts: rowCounts)
            let (L, diagK, shifted) = plan.factor(
                assembledK: assembledK, pivotFloor: pivotFloor, pivotShift: pivotShift)

            // 3. Primal solve + refinements.
            var x = g0
            var sm = [Float](repeating: 0, count: n)
            for it in 0..<nsolve {
                if it > 0 {
                    let hx = plan.mulH(ha: ha, x: x, diagK: diagK, shifted: shifted, pivotShift: pivotShift)
                    for i in 0..<n { x[i] = g0[i] + hx[i] }
                }
                plan.trisolve(L: L, x: &x)
                for i in 0..<n { sm[i] += x[i] }
            }

            // 4. Update articulation velocity, record v_closure, compute initial closure impulses,
            //    and zero factored closure diagonals & lambdas so warm-realize and PGS skip them.
            var vClosure = [Float](repeating: 0, count: n)
            for i in 0..<n {
                let d = Int(plan.perm[i])
                vOut[dofStart + d] += x[i]
                vClosure[d] = vOut[dofStart + d]
            }
            var initLambda = [[Float]](repeating: [], count: klCount)
            for kl in 0..<klCount {
                let rStart = rowStarts[kl]
                let rc = rowCounts[kl]
                var il = [Float](repeating: 0, count: rc)
                if rStart >= 0 && rc > 0 {
                    let ns = plan.supports[kl].count
                    let Jk = scaledJ[kl]
                    for rowLocal in 0..<rc {
                        let rowIdx = rStart + rowLocal
                        var dot: Float = 0
                        for a in 0..<ns {
                            let d = Int(plan.supports[kl][a])
                            dot += Jk[rowLocal * ns + a] * sm[Int(plan.iperm[d])]
                        }
                        il[rowLocal] = -sqrtW[kl][rowLocal] * (Float(nsolve) * qVals[kl][rowLocal] + dot)
                        r.lambda[rowIdx] = 0
                        r.diag[rowIdx] = 0
                    }
                }
                initLambda[kl] = il
            }

            // 5. Sweep contact coupling (Newton PRs #135, #136, #138):
            //    Replace this articulation's block of Y with K^-1 J^T (plus optional refinement)
            //    and adjust diag accordingly for every non-closure row touching this articulation.
            //    On the unbiased velocity pass, Y/diag/refinedZ are already coupled from the position pass.
            var refinedZ: [Int: [Float]] = [:]
            if skipSweep {
                if let prev = previousStates, instIdx < prev.count {
                    refinedZ = prev[instIdx].refinedZ
                }
            } else {
                for rowIdx in 0..<r.count where !closureRowSet.contains(rowIdx) {
                    for slot in 0..<2 {
                        guard Int(r.blockStart[rowIdx][slot]) == dofStart,
                              Int(r.blockWidth[rowIdx][slot]) == n
                        else { continue }
                        let base = rowIdx * rowStride + slot * blockDofs
                        var rhsPerm = [Float](repeating: 0, count: n)
                        var oldDot: Float = 0
                        var anyNonzero = false
                        for d in 0..<n {
                            let jv = r.J[base + d]
                            if jv != 0 {
                                anyNonzero = true
                                rhsPerm[Int(plan.iperm[d])] = jv
                                oldDot += jv * r.Y[base + d]
                            }
                        }
                        guard anyNonzero else { continue }
                        plan.trisolve(L: L, x: &rhsPerm)
                        var zSumPerm = rhsPerm
                        if responseRefinements > 0 {
                            for _ in 0..<responseRefinements {
                                rhsPerm = plan.mulH(
                                    ha: ha, x: rhsPerm, diagK: diagK, shifted: shifted, pivotShift: pivotShift)
                                plan.trisolve(L: L, x: &rhsPerm)
                                for i in 0..<n { zSumPerm[i] += rhsPerm[i] }
                            }
                        }
                        var newDot: Float = 0
                        for d in 0..<n {
                            let yNew = rhsPerm[Int(plan.iperm[d])]
                            r.Y[base + d] = yNew
                            newDot += r.J[base + d] * yNew
                        }
                        r.diag[rowIdx] = max(0, r.diag[rowIdx] + (newDot - oldDot))
                        if responseRefinements > 0 {
                            var zOrig = [Float](repeating: 0, count: n)
                            for i in 0..<n { zOrig[Int(plan.perm[i])] = zSumPerm[i] }
                            refinedZ[rowIdx] = zOrig
                        }
                    }
                }
            }

            states.append(DirectClosureStepState(
                instance: inst,
                closureRowStart: rowStarts,
                closureRowCount: rowCounts,
                scaledJ: scaledJ,
                sqrtW: sqrtW,
                initLambda: initLambda,
                vClosure: vClosure,
                refinedZ: refinedZ,
                hasRefinedZ: responseRefinements > 0))
        }

        return states
    }

    /// Post-sweep closure reaction (Newton PR #136):
    /// `lambda_c -= W J_c (v - v_closure)` (or `-W J_c sum_r Z_r lambda_r` with refined responses)
    /// so `H (v - v_hat) = J^T lambda` holds globally across both factored closures and swept rows.
    func applyDirectClosureReactionCPU(_ states: [DirectClosureStepState]) {
        guard !states.isEmpty else { return }
        guard let modelPlan = closureDirectPlan else { return }

        for st in states {
            let inst = st.instance
            let plan = modelPlan.plans[inst.planIndex]
            let w = inst.world
            let r = rows[w]
            let n = inst.dofCount
            let dofStart = inst.dofStart

            var dv = [Float](repeating: 0, count: n)
            if st.hasRefinedZ {
                for (rowIdx, zRow) in st.refinedZ {
                    let lam = r.lambda[rowIdx]
                    if lam != 0 {
                        for d in 0..<n { dv[d] += zRow[d] * lam }
                    }
                }
            } else {
                for d in 0..<n {
                    dv[d] = vOut[dofStart + d] - st.vClosure[d]
                }
            }

            for kl in 0..<inst.closureIndices.count {
                let rStart = st.closureRowStart[kl]
                let rc = st.closureRowCount[kl]
                guard rStart >= 0 && rc > 0 else { continue }
                let ns = plan.supports[kl].count
                let Jk = st.scaledJ[kl]
                for rowLocal in 0..<rc {
                    let rowIdx = rStart + rowLocal
                    var dot: Float = 0
                    for a in 0..<ns {
                        let d = Int(plan.supports[kl][a])
                        dot += Jk[rowLocal * ns + a] * dv[d]
                    }
                    r.lambda[rowIdx] = st.initLambda[kl][rowLocal] - st.sqrtW[kl][rowLocal] * dot
                }
            }
        }
    }
}
