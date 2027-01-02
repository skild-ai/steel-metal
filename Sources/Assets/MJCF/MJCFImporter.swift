// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Scene
import Solver

/// Imports a MuJoCo MJCF model into a `SceneDescription`.
///
/// Conventions (MuJoCo XML reference): Z up, metres; `compiler/@angle` is degrees unless set to
/// radian (euler, axisangle, hinge ranges, refs); quaternions are written w first (`quat="w x y
/// z"`); `euler` follows `compiler/@eulerseq` (lower case: moving axes, upper case: fixed); body
/// `pos`/orientation are relative to the parent body; joints sit at `pos` with `axis` in the body
/// frame; `fromto` places capsules, cylinders and boxes between two points.
///
/// Mapped (the common subset): `<include>`, `<compiler>` angle/eulerseq/meshdir/assetdir/
/// autolimits/inertiafromgeom, `<option>` timestep and gravity, `<default>` classes and
/// `childclass`, the `<worldbody>` tree, body `gravcomp` up to 1 (gravity on the body scaled by
/// `1 - gravcomp`), `<inertial>` (diaginertia, fullinertia), inertia from
/// geoms when absent (density or mass, meshes by their convex hull), joints `hinge`, `slide`,
/// `ball`, `free` / `<freejoint>` (range, limited, damping, armature, stiffness, springref, ref),
/// several joints in one body as a chain through massless frames, geoms `plane`, `sphere`,
/// `capsule`, `cylinder`, `box`, `ellipsoid` (as a hull), `mesh` (OBJ, STL; collision as the convex
/// hull, drawn as the mesh), friction, rgba and materials, contype/conaffinity 0/0 (visual only),
/// actuators `motor`, `position`, `velocity` on joints, `<equality>` `connect` and `weld` between
/// bodies (loop closures), `<contact><exclude>`. Parent and child bodies never collide (MuJoCo's
/// default filter). Everything else is listed in the report.
///
/// The colored solver with the propagation response only turns a body's gravity on or off, so it
/// refuses a `gravcomp` between 0 and 1.
public struct MJCFImporter {
    public struct Options: Sendable {
        public enum Base: Sendable, Equatable {
            /// As the file says: top-level bodies with a free joint float, others are welded.
            case asAuthored
            /// The first top-level body welded to the world (its free joint removed).
            case fixed
            /// The first top-level body on a free joint (added when it has none).
            case floating
        }
        public var base: Base = .asAuthored
        /// Largest collision hull kept for a mesh (reduced from inside beyond it).
        public var maxHullVertices = SceneCompiler.defaultMaxHullVertices
        /// Add a ground plane at z = 0 when the model has no plane.
        public var groundIfMissing = true
        /// Policy for bodies that omit `<inertial>`.
        public var missingInertia: MissingInertiaPolicy = .computeFromGeometry()
        public init() {}
    }

    public let options: Options

    public init(options: Options = Options()) { self.options = options }

    /// Imports the MJCF file at `url`.
    public func load(_ url: URL) throws -> ImportedAsset {
        let root = try XMLTree.parse(contentsOf: url)
        return try load(root, file: url.lastPathComponent, base: url.deletingLastPathComponent())
    }

    /// Imports MJCF text; includes and mesh paths resolve against `base`.
    public func load(xml: Data, file: String = "model.xml", base: URL) throws -> ImportedAsset {
        try load(try XMLTree.parse(xml, file: file), file: file, base: base)
    }

    func load(_ root: XMLElement, file: String, base: URL) throws -> ImportedAsset {
        guard root.name == "mujoco" else {
            throw AssetImportError.structure(
                file: file, element: root.name, reason: "the root element of an MJCF file is <mujoco>")
        }
        try MJCFIncludes.expand(root, base: base, file: file)
        var builder = MJCFBuilder(options: options, file: file, base: base, root: root)
        return try builder.build()
    }
}
