// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import SteelCore

/// What to draw, independent of the renderer: shapes attached to the simulator's bodies or fixed in
/// the world, a default camera, and whether the renderer's ground plane stands in for the floor,
/// and at which height.
///
/// Bodies are numbered per world in solver (Steel) order, so body `b` of world `w` is pose
/// `w * bodiesPerWorld + b` of the solver's body poses, and shape transforms are in the solver's
/// body frames.
public struct VisualScene {
    /// Simulated bodies per world.
    public var bodiesPerWorld: Int
    public var shapes: [VisualShape]
    public var camera: VisualCamera?
    /// The floor is the renderer's checkered ground plane (the scene's own floor is not drawn).
    public var showsGround: Bool
    /// The floor's height in the simulation frame. The renderer's ground lies at z = 0, so a
    /// `RenderScene` draws everything, camera included, `groundHeight` lower.
    public var groundHeight: Float

    public init(
        bodiesPerWorld: Int, shapes: [VisualShape], camera: VisualCamera?, showsGround: Bool, groundHeight: Float = 0
    ) {
        self.bodiesPerWorld = bodiesPerWorld
        self.shapes = shapes
        self.camera = camera
        self.showsGround = showsGround
        self.groundHeight = groundHeight
    }

    /// Every texture image the shapes use, each once, in order of first use.
    public var textureImages: [URL] {
        var seen = Set<URL>()
        return shapes.compactMap(\.texture?.image).filter { seen.insert($0).inserted }
    }

    /// Shapes attached to each body, for counts and tests.
    public func shapeCount(attachedTo body: Int) -> Int {
        shapes.filter { $0.attachment == .body(body) }.count
    }
}

/// One drawable shape.
public struct VisualShape {
    public enum Attachment: Equatable {
        /// A simulated body (per-world index); the transform is in its body frame.
        case body(Int)
        /// Fixed in the world frame (static geometry); repeated in every world.
        case world
    }

    public var attachment: Attachment
    public var geometry: VisualGeometry
    /// Shape frame relative to the attachment frame.
    public var transform: Transform
    /// sRGB albedo in 0...1 (multiplying the texture, when there is one).
    public var color: SIMD3<Float>
    /// An image over a mesh shape.
    public var texture: VisualTexture?

    public init(
        attachment: Attachment, geometry: VisualGeometry, transform: Transform = .identity,
        color: SIMD3<Float>, texture: VisualTexture? = nil
    ) {
        self.attachment = attachment
        self.geometry = geometry
        self.transform = transform
        self.color = color
        self.texture = texture
    }
}

/// An image wrapped over a mesh: `coordinates` holds one (u, v) per mesh vertex, with v down from
/// the image's top edge (the renderer's convention, and how scene folders store them), repeating
/// outside 0...1.
public struct VisualTexture: Equatable {
    public var image: URL
    public var coordinates: [SIMD2<Float>]

    public init(image: URL, coordinates: [SIMD2<Float>]) {
        self.image = image
        self.coordinates = coordinates
    }
}

/// Shape geometry. Sizes follow the renderer: box full extents; capsule `length` between the
/// hemisphere centres along local z; torus in the local xy plane.
public enum VisualGeometry {
    case box(size: SIMD3<Float>)
    case sphere(radius: Float)
    case capsule(length: Float, radius: Float)
    case torus(majorRadius: Float, minorRadius: Float)
    /// A triangle mesh in the shape frame; `flat` splits normals at every edge (hulls, creased meshes).
    case mesh(vertices: [SIMD3<Float>], triangles: [SIMD3<UInt32>], flat: Bool)

    /// The box with a body's mass and principal inertia (about the centre of mass): the
    /// stand-in drawn for a body that has no geometry of its own.
    public static func inertiaBox(mass: Float, inertia: SIMD3<Float>) -> VisualGeometry {
        guard mass > 0, inertia.x.isFinite, inertia.y.isFinite, inertia.z.isFinite else {
            return .sphere(radius: 0.05)
        }
        // A box of extents (a, b, c) has I_x = m (b^2 + c^2) / 12, and cyclically.
        let total = (inertia.x + inertia.y + inertia.z) * 6 / mass
        let squares = SIMD3(total - 12 * inertia.x / mass, total - 12 * inertia.y / mass, total - 12 * inertia.z / mass)
        let extents = simd_max(squares, SIMD3(repeating: 0)).squareRoot()
        return .box(size: simd_max(extents, SIMD3(repeating: 0.02)))
    }
}

/// An orbit camera: looks at `target` from `distance`, at `azimuth` around +z (from +x) and
/// `elevation` above the xy plane, both in radians, through a lens of `fieldOfView` degrees
/// (vertical).
public struct VisualCamera: Equatable {
    public var target: SIMD3<Float>
    public var distance: Float
    public var azimuth: Float
    public var elevation: Float
    public var fieldOfView: Float

    public static let defaultAzimuth: Float = 0.9
    public static let defaultElevation: Float = 0.35
    /// The renderer's own lens.
    public static let defaultFieldOfView: Float = 50

    public init(
        target: SIMD3<Float>, distance: Float, azimuth: Float = VisualCamera.defaultAzimuth,
        elevation: Float = VisualCamera.defaultElevation, fieldOfView: Float = VisualCamera.defaultFieldOfView
    ) {
        self.target = target
        self.distance = distance
        self.azimuth = azimuth
        self.elevation = elevation
        self.fieldOfView = fieldOfView
    }

    /// The orbit camera that sees `target` from `eye`.
    public init(eye: SIMD3<Float>, target: SIMD3<Float>, fieldOfView: Float = VisualCamera.defaultFieldOfView) {
        let offset = eye - target
        let distance = max(simd_length(offset), 1e-3)
        self.init(
            target: target, distance: distance, azimuth: atan2(offset.y, offset.x),
            elevation: asin(max(-1, min(1, offset.z / distance))), fieldOfView: fieldOfView)
    }

    /// The eye position of this orbit.
    public var eye: SIMD3<Float> {
        target + distance * SIMD3(cos(elevation) * cos(azimuth), cos(elevation) * sin(azimuth), sin(elevation))
    }
}
