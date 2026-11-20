import Foundation

// Newton's `articulated_contact_response="propagation"` on the CPU oracle.
//
// Newton solves a propagation contact row against the body twist of each
// touched link, with that link's 6x6 response from the articulated-body
// factorization of its tree, and propagates the accumulated link impulses
// through the tree after every sweep. Expressed in generalized coordinates
// this is: each contact-bearing body keeps a private copy of its
// articulation's velocity during the sweep; a row reads its bodies' copies
// and updates them through the split response `Ysplit`; after the sweep the
// sweep's impulse change of every propagation row is applied to the shared
// velocity with the exact response `Y = H^-1 J^T` (the tree propagation).
//
// Mass splitting (Newton `propagation_body_response_split`): with the
// leaf-first tree factorization `H = L^T D L` (the factorization the
// articulated-body algorithm performs), the exact response of a body is
// `sum_j u_j^T D_j^-1 u_j` over the joints `j` on its root path with
// `u = L^-T J^T`; the split response weights joint `j`'s term by `n_j`, the
// number of distinct contact-bearing bodies whose root path contains `j`.
// So `Ysplit = Y + L^-1 diag((n_j - 1) / D_j) L^-T J^T`, which equals `Y`
// whenever no joint is shared. `H` is the matrix the immediate response uses
// (reconstructed from its factor, including numerical diagonal loading), so
// a world with one contact-bearing body per articulation solves exactly the
// immediate response up to rounding.

extension SteelCPUSolver {
    func preparePropagationResponses() {
        guard articulatedContactResponse == .propagation else { return }
        var bodySeen = [Bool](repeating: false, count: model.bodyCount)
        var sharing = [Int](repeating: 0, count: model.jointCount)
        var factors: [Int: [Double]] = [:]

        for w in 0..<model.worldCount {
            let r = rows[w]
            var bodies: [Int] = []
            for i in 0..<r.count {
                r.isPropagation[i] = false
                guard [.contact, .friction, .rolling, .spin].contains(r.type[i]) else { continue }
                var hasResponse = false, valid = true
                for slot in 0..<2 where r.blockWidth[i][slot] > 0 {
                    let body = r.slotBody[i][slot]
                    if body < 0 { valid = false } else { hasResponse = true }
                }
                // Two links of one articulation share one block: Newton keeps
                // such contacts dense (propagation_same_articulation_rows=False).
                guard valid, hasResponse else { continue }
                r.isPropagation[i] = true
                for slot in 0..<2 where r.blockWidth[i][slot] > 0 {
                    let body = Int(r.slotBody[i][slot])
                    guard !bodySeen[body] else { continue }
                    bodySeen[body] = true
                    bodies.append(body)
                    var joint = jointOfBody(body)
                    while joint >= 0 {
                        sharing[joint] += 1
                        joint = Int(model.jointAncestor[joint])
                    }
                }
            }
            propagationBodies[w] = bodies

            for i in 0..<r.count where r.isPropagation[i] {
                if r.blockWidth[i][1] > 0, r.blockStart[i][0] == r.blockStart[i][1] {
                    // Newton's cross response replaces mass splitting for this row. Both link
                    // views receive the same combined generalized response in their own copy.
                    let base = i * rowStride
                    for k in 0..<Int(r.blockWidth[i][0]) {
                        let response = r.Y[base + k] + r.Y[base + blockDofs + k]
                        r.Ysplit[base + k] = response
                        r.Ysplit[base + blockDofs + k] = response
                    }
                    r.diagSplit[i] = r.diag[i]
                    continue
                }
                var diag = r.diag[i]
                for slot in 0..<2 {
                    let width = Int(r.blockWidth[i][slot])
                    let rb = i * rowStride + slot * blockDofs
                    for k in 0..<width { r.Ysplit[rb + k] = r.Y[rb + k] }
                    guard width > 0 else { continue }
                    let body = Int(r.slotBody[i][slot])
                    let base = Int(r.blockStart[i][slot])
                    var shared = false
                    var joint = jointOfBody(body)
                    while joint >= 0 {
                        if sharing[joint] > 1 {
                            shared = true
                            break
                        }
                        joint = Int(model.jointAncestor[joint])
                    }
                    guard shared else { continue }
                    let art = articulationOfDof[base]
                    if factors[art] == nil { factors[art] = treeFactor(art: art) }
                    let factor = factors[art]!
                    var y = (0..<width).map { Double(r.J[rb + $0]) }
                    // u = L^-T J^T, leaves to root.
                    for k in stride(from: width - 1, through: 0, by: -1) {
                        var a = Int(propagationDofParent[base + k])
                        while a >= 0 {
                            y[a] -= factor[k * width + a] * y[k]
                            a = Int(propagationDofParent[base + a])
                        }
                    }
                    for k in 0..<width {
                        let extra = Double(sharing[Int(propagationDofJoint[base + k])] - 1)
                        y[k] = extra > 0 ? extra * y[k] / factor[k * width + k] : 0
                    }
                    // x = L^-1 z, root to leaves.
                    for k in 0..<width {
                        var a = Int(propagationDofParent[base + k])
                        while a >= 0 {
                            y[k] -= factor[k * width + a] * y[a]
                            a = Int(propagationDofParent[base + a])
                        }
                    }
                    for k in 0..<width {
                        let value = Float(y[k])
                        r.Ysplit[rb + k] += value
                        diag += r.J[rb + k] * value
                    }
                }
                r.diagSplit[i] = diag
            }
            for body in bodies {
                bodySeen[body] = false
                var joint = jointOfBody(body)
                while joint >= 0 {
                    sharing[joint] = 0
                    joint = Int(model.jointAncestor[joint])
                }
            }
        }
    }

    /// Leaf-first tree factorization `H = L^T D L` (Featherstone, RBDA
    /// table 6.3) of the articulation's effective mass matrix `H = L L^T`
    /// as factored for the immediate response. Row-major; the strictly
    /// lower part holds `L`, the diagonal holds `D`.
    func treeFactor(art: Int) -> [Double] {
        let n = Int(model.articulationDofCount[art])
        let base = Int(model.articulationDofStart[art])
        let chol = L[art]
        var h = [Double](repeating: 0, count: n * n)
        for i in 0..<n {
            for j in 0...i {
                var sum = 0.0
                for k in 0...j { sum += Double(chol[i * n + k]) * Double(chol[j * n + k]) }
                h[i * n + j] = sum
                h[j * n + i] = sum
            }
        }
        for k in stride(from: n - 1, through: 0, by: -1) {
            var i = Int(propagationDofParent[base + k])
            while i >= 0 {
                let a = h[k * n + i] / h[k * n + k]
                var j = i
                while j >= 0 {
                    h[i * n + j] -= a * h[k * n + j]
                    j = Int(propagationDofParent[base + j])
                }
                h[k * n + i] = a
                i = Int(propagationDofParent[base + i])
            }
        }
        return h
    }
}
