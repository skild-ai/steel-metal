// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import XCTest
@testable import Geometry
import Utils

final class SurfaceMeshNormalTests: XCTestCase {
    func testCreaseNormalsAverageUnitFacesRatherThanTriangleArea() {
        let cosine30 = sqrt(Float(3)) * 0.5
        let sine30: Float = 0.5
        let a = F3(0, 0, 0)
        let b = F3(1, 0, 0)
        let large = F3(0, 100, 0)
        let tiny = F3(0, -0.01 * cosine30, -0.01 * sine30)
        let mesh = SurfaceMesh(
            vertices: [a, b, large, b, a, tiny],
            normals: [F3](repeating: .zero, count: 6),
            triangles: [(0, 1, 2), (3, 4, 5)])

        let rebuilt = mesh.withCreaseNormals(
            maxSmoothAngleRadians: .pi / 5)
        let atSharedCorner = normals(in: rebuilt, at: a)
        let expected = normalize(F3(0, -sine30, 1 + cosine30))

        XCTAssertEqual(atSharedCorner.count, 2)
        XCTAssertTrue(
            atSharedCorner.allSatisfy {
                dot($0, expected) > 0.9999
            }, "normal smoothing must not depend on adjacent triangle area")
    }

    private func normals(in mesh: SurfaceMesh, at point: F3) -> [F3] {
        zip(mesh.vertices, mesh.normals).compactMap { vertex, normal in
            length_squared(vertex - point) < 1e-12 ? normal : nil
        }
    }
}
