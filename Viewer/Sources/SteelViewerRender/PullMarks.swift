// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
import MetalSimRenderer
import simd

/// The WebGPU viewer's drag marks, in view coordinates: a one-pixel line from the grab point on the
/// body to the target and a dot of 6 mm radius (its size in perspective) at the target, both amber
/// (#ffd54f), unlit and drawn over the scene (the WebGPU viewer draws them without a depth test).
public struct PullMarks: Equatable {
    /// Top-left origin, in the view's units.
    public var grab: CGPoint
    public var target: CGPoint
    public var dotRadius: CGFloat

    /// The radius of the WebGPU viewer's target sphere.
    public static let dotRadiusMetres: Float = 0.006
    public static var color: CGColor { CGColor(srgbRed: 1, green: 0xd5 / 255, blue: 0x4f / 255, alpha: 1) }

    /// The marks of `line` as `renderer`'s camera sees it in a view of `size`; nil when either end
    /// is behind the camera.
    @MainActor
    public init?(_ line: PullLine, renderer: GPUSimRenderer, size: CGSize) {
        guard size.width > 0, size.height > 0 else { return nil }
        let view = renderer.viewMatrix
        let projection = renderer.projectionMatrix(aspect: Float(size.width / size.height))
        func place(_ point: SIMD3<Float>) -> (point: CGPoint, depth: Float)? {
            let eye = view * SIMD4(point, 1)
            guard -eye.z > 1e-6 else { return nil }
            let clip = projection * eye
            return (
                CGPoint(
                    x: CGFloat(clip.x / clip.w + 1) / 2 * size.width,
                    y: CGFloat(1 - clip.y / clip.w) / 2 * size.height), -eye.z
            )
        }
        guard let grab = place(line.grab), let target = place(line.target) else { return nil }
        self.grab = grab.point
        self.target = target.point
        // projection[1][1] is 1 / tan(fov / 2): view heights per unit of depth.
        dotRadius = CGFloat(Self.dotRadiusMetres * projection.columns.1.y / target.depth) * size.height / 2
    }

    /// Draws the marks into `context`, whose user space is the view's with a top-left origin;
    /// `lineWidth` is one device pixel in those units.
    public func draw(in context: CGContext, lineWidth: CGFloat) {
        context.saveGState()
        defer { context.restoreGState() }
        context.setStrokeColor(Self.color)
        context.setFillColor(Self.color)
        context.setLineWidth(lineWidth)
        context.move(to: grab)
        context.addLine(to: target)
        context.strokePath()
        context.fillEllipse(
            in: CGRect(
                x: target.x - dotRadius, y: target.y - dotRadius,
                width: 2 * dotRadius, height: 2 * dotRadius))
    }
}

/// Draws the drag marks over the Metal view; it never takes mouse events.
final class PullMarksView: NSView {
    var marks: PullMarks? {
        didSet { if marks != oldValue { needsDisplay = true } }
    }

    override var isFlipped: Bool { true }
    override var isOpaque: Bool { false }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override func draw(_ dirtyRect: NSRect) {
        guard let marks, let context = NSGraphicsContext.current?.cgContext else { return }
        marks.draw(in: context, lineWidth: 1 / (window?.backingScaleFactor ?? 1))
    }
}

extension ViewerStage {
    /// The drag marks for a view of `size`, while the player holds a body.
    public func pullMarks(in size: CGSize) -> PullMarks? {
        player.pullLine.flatMap { PullMarks($0, renderer: renderer, size: size) }
    }
}
