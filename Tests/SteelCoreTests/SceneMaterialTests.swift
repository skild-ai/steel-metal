// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import SteelCore

final class SceneMaterialTests: XCTestCase {
    func testColliderFrictionOverrideMatchesSingleCoefficientMaterial() {
        // Omitted materials inherit both body coefficients. Supplying one
        // coefficient has the same meaning as SceneBody/SceneCollider init;
        // callers can still author distinct coefficients explicitly.
        let cases: [(Float?, Float?, Float, Float)] = [
            (nil, nil, 0.8, 0.2), (0.5, nil, 0.5, 0.5),
            (nil, 0.1, 0.8, 0.1), (0.5, 0.1, 0.5, 0.1),
            (0, nil, 0, 0), (0.5, 0, 0.5, 0),
        ]
        for explicitAsset in [false, true] {
            for (friction, dynamic, expectedStatic, expectedDynamic) in cases {
                var scene = PhysicsScene(name: "material-defaults")
                let body = scene.addBody(
                    size: F3(repeating: 1), density: 1,
                    friction: 0.8, dynamicFriction: 0.2, position: .zero,
                    collisionEnabled: false)
                let collider =
                    explicitAsset
                    ? scene.addCollider(
                        body: body, size: F3(repeating: 1),
                        friction: friction, dynamicFriction: dynamic, convexAssetID: nil)
                    : scene.addCollider(
                        body: body, size: F3(repeating: 1),
                        friction: friction, dynamicFriction: dynamic)
                XCTAssertEqual(scene.colliders[collider].friction, expectedStatic)
                XCTAssertEqual(scene.colliders[collider].dynamicFriction, expectedDynamic)
                XCTAssertEqual(scene.bodies[body].friction, 0.8)
                XCTAssertEqual(scene.bodies[body].dynamicFriction, 0.2)
            }
        }
    }
}
