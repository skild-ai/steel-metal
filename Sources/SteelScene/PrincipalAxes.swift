import simd
import SteelCore

/// Principal axes of a symmetric 3x3 inertia tensor: `I = R diag(moments) R^T`, with `R` a proper
/// rotation (det +1) whose columns are the principal axes in the original frame.
struct PrincipalAxes {
    var moments: SIMD3<Double>
    var rotation: simd_double3x3

    /// A tensor without off-diagonal terms keeps the identity frame exactly, so diagonal scenes are
    /// compiled without any frame change.
    init(rowMajor m: [Double]) {
        precondition(m.count == 9)
        if m[1] == 0 && m[2] == 0 && m[3] == 0 && m[5] == 0 && m[6] == 0 && m[7] == 0 {
            moments = SIMD3(m[0], m[4], m[8])
            rotation = matrix_identity_double3x3
            return
        }
        // Symmetrize (the exporter writes float32-rounded tensors).
        var a = [
            [m[0], 0.5 * (m[1] + m[3]), 0.5 * (m[2] + m[6])],
            [0.5 * (m[1] + m[3]), m[4], 0.5 * (m[5] + m[7])],
            [0.5 * (m[2] + m[6]), 0.5 * (m[5] + m[7]), m[8]],
        ]
        var v = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
        // Cyclic Jacobi rotations; converges quadratically, 3x3 needs a handful of sweeps.
        for _ in 0..<64 {
            let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2]
            let scale = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2]
            if off <= 1e-30 * max(scale, 1e-300) { break }
            for (p, q) in [(0, 1), (0, 2), (1, 2)] where a[p][q] != 0 {
                let theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
                let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot())
                let c = 1 / (t * t + 1).squareRoot()
                let s = t * c
                for k in 0..<3 {
                    let akp = a[k][p], akq = a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                }
                for k in 0..<3 {
                    let apk = a[p][k], aqk = a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                }
                for k in 0..<3 {
                    let vkp = v[k][p], vkq = v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
                }
            }
        }
        var columns = (0..<3).map { SIMD3(v[0][$0], v[1][$0], v[2][$0]) }
        var values = [a[0][0], a[1][1], a[2][2]]
        // Keep each axis as close as possible to the original basis vector of the same index, so a
        // nearly diagonal tensor (rounding noise) yields a rotation close to the identity.
        var order = [0, 1, 2]
        var bestScore = -Double.infinity
        for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let score = (0..<3).reduce(0.0) { $0 + abs(columns[perm[$1]][$1]) }
            if score > bestScore {
                bestScore = score
                order = perm
            }
        }
        columns = order.map { columns[$0] }
        values = order.map { values[$0] }
        for i in 0..<3 where columns[i][i] < 0 { columns[i] = -columns[i] }
        var r = simd_double3x3(columns: (columns[0], columns[1], columns[2]))
        if simd_determinant(r) < 0 { r.columns.2 = -r.columns.2 }
        moments = SIMD3(values[0], values[1], values[2])
        rotation = r
    }

    var isIdentity: Bool { rotation == matrix_identity_double3x3 }

    /// The rotation as a unit quaternion (Double).
    var quaternion: simd_quatd { simd_quatd(rotation).normalized }
}

/// A body's principal frame P relative to its description frame B (same origin, rotated).
struct BodyFrame {
    var axes: PrincipalAxes
    var qBP: simd_quatd { axes.quaternion }

    /// `T_BP^-1 * x`: a pose given in B, expressed in P. Exact passthrough for the identity.
    func toPrincipal(_ x: ScenePose) -> Transform {
        if axes.isIdentity { return x.transform }
        let qInv = qBP.inverse
        return ScenePose(position: qInv.act(x.position), rotation: (qInv * x.rotation).normalized).transform
    }

    func toPrincipal(point p: SIMD3<Double>) -> F3 {
        SIMD3<Float>(axes.isIdentity ? p : qBP.inverse.act(p))
    }

    var rotationFloat: Quat {
        if axes.isIdentity { return Quat(real: 1, imag: .zero) }
        return ScenePose(rotation: qBP).transform.rotation
    }
}
