// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
import MetalKit

/// The Metal view of the window: the renderer draws into it, and pointer input moves the camera or
/// pulls bodies, as in the WebGPU viewer. A left press on a body the mouse spring may pull grabs it
/// (whatever the modifiers) and dragging pulls it; scrolling or pinching while pulling moves the
/// drag plane nearer or farther, and the camera stays put until the button is released. Otherwise
/// the camera follows `CameraGesture` (left rotates, right pans, middle dollies; shift, control or
/// command swaps rotate and pan) and scrolling or pinching dollies. The pointer is an open hand
/// over a pullable body and a closed hand while pulling. The drag marks are drawn over the scene.
@MainActor
final class OrbitMTKView: MTKView {
    private let stage: ViewerStage
    private let marksView = PullMarksView()

    private enum Interaction {
        case pulling
        /// A camera gesture by `button`, with the pointer's last position (top-left origin).
        case camera(CameraGesture, button: Int, last: CGPoint)
    }
    var onDelete: (() -> Void)?
    var onClick: ((PointerRay) -> Void)?
    private var clickStart: CGPoint?
    private var interaction: Interaction?

    private var cursor = NSCursor.arrow {
        didSet { if cursor != oldValue { cursor.set() } }
    }

    init(stage: ViewerStage) {
        self.stage = stage
        super.init(frame: .zero, device: stage.renderer.device)
        stage.renderer.configure(self)
        autoResizeDrawable = false
        timing = FrameTimingDelegate(stage: stage)
        delegate = timing
        stage.resolutionDidChange = { [weak self] in self?.updateDrawableSize() }
        marksView.frame = bounds
        marksView.autoresizingMask = [.width, .height]
        addSubview(marksView)
        addTrackingArea(
            NSTrackingArea(
                rect: .zero, options: [.mouseMoved, .cursorUpdate, .activeInKeyWindow, .inVisibleRect],
                owner: self))
    }

    /// The draw-timing delegate (the view holds its delegate weakly).
    private var timing: FrameTimingDelegate?

    @available(*, unavailable)
    required init(coder: NSCoder) { fatalError("OrbitMTKView is created in code") }

    override var acceptsFirstResponder: Bool { true }
    /// The first click into an inactive window already grabs or turns, as in a browser.
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    /// Sizes the drawable to the view times the backing scale times the quality's resolution scale.
    func updateDrawableSize() {
        let scale = (window?.backingScaleFactor ?? 2) * stage.quality.resolutionScale
        let size = CGSize(
            width: max(1, (bounds.width * scale).rounded()), height: max(1, (bounds.height * scale).rounded()))
        if drawableSize != size { drawableSize = size }
    }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        updateDrawableSize()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateDrawableSize()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateDrawableSize()
    }

    /// Places the drag marks for the frame just drawn (the delegate calls this after each draw).
    func showPullMarks() {
        marksView.marks = stage.pullMarks(in: bounds.size)
    }

    // MARK: Pointer

    /// The pointer's position, top-left origin, in points.
    private func location(_ event: NSEvent) -> CGPoint {
        let point = convert(event.locationInWindow, from: nil)
        return CGPoint(x: point.x, y: bounds.height - point.y)
    }

    private func ray(_ event: NSEvent) -> PointerRay {
        stage.renderer.pointerRay(at: location(event), in: bounds.size)
    }

    override func cursorUpdate(with event: NSEvent) { cursor.set() }

    override func keyDown(with event: NSEvent) {
        if let onDelete, event.modifierFlags.intersection([.command, .control, .option, .shift]).isEmpty,
            event.keyCode == 51 || event.keyCode == 117
        {
            onDelete()
            return
        }
        super.keyDown(with: event)
    }

    override func mouseMoved(with event: NSEvent) {
        guard interaction == nil else { return }
        cursor = onClick != nil ? .crosshair : (stage.player.canPull(at: ray(event)) ? .openHand : .arrow)
    }

    override func mouseDown(with event: NSEvent) {
        guard interaction == nil else { return }
        if onClick != nil {
            window?.makeFirstResponder(self)
            clickStart = location(event)
            begin(.left, event)
            return
        }
        if stage.player.grab(ray(event)) {
            interaction = .pulling
            cursor = .closedHand
            return
        }
        begin(.left, event)
    }

    override func rightMouseDown(with event: NSEvent) {
        guard interaction == nil else { return }
        begin(.right, event)
    }

    override func otherMouseDown(with event: NSEvent) {
        guard interaction == nil else { return }
        begin(event.buttonNumber == 2 ? .middle : .other, event)
    }

    private func begin(_ button: CameraGesture.Button, _ event: NSEvent) {
        let swaps = !event.modifierFlags.intersection([.shift, .control, .command]).isEmpty
        guard let gesture = CameraGesture(button: button, swapsRotateAndPan: swaps) else { return }
        interaction = .camera(gesture, button: event.buttonNumber, last: location(event))
    }

    override func mouseDragged(with event: NSEvent) { move(event) }
    override func rightMouseDragged(with event: NSEvent) { move(event) }
    override func otherMouseDragged(with event: NSEvent) { move(event) }

    private func move(_ event: NSEvent) {
        switch interaction {
        case .pulling:
            stage.player.drag(ray(event))
        case .camera(let gesture, let button, let last):
            let now = location(event)
            if let start = clickStart {
                guard hypot(now.x - start.x, now.y - start.y) > 4 else { return }
                clickStart = nil
            }
            interaction = .camera(gesture, button: button, last: now)
            let dx = Float(now.x - last.x), dy = Float(now.y - last.y), height = Float(bounds.height)
            moveCamera { camera in
                switch gesture {
                case .rotate: camera.rotate(dx: dx, dy: dy, viewHeight: height)
                case .pan: camera.pan(dx: dx, dy: dy, viewHeight: height)
                case .dolly: camera.dolly(wheelPixels: dy)
                }
            }
        case nil:
            break
        }
    }

    override func mouseUp(with event: NSEvent) { end(event) }
    override func rightMouseUp(with event: NSEvent) { end(event) }
    override func otherMouseUp(with event: NSEvent) { end(event) }

    /// Ends the interaction its button started: a pull lets go, a camera gesture stops.
    private func end(_ event: NSEvent) {
        switch interaction {
        case .pulling where event.buttonNumber == 0:
            stage.player.release()
        case .camera(_, let button, _) where button == event.buttonNumber:
            break
        default:
            return
        }
        if let start = clickStart, event.buttonNumber == 0 {
            let end = location(event)
            if hypot(end.x - start.x, end.y - start.y) <= 4 { onClick?(ray(event)) }
        }
        clickStart = nil
        interaction = nil
        cursor = onClick != nil ? .crosshair : (stage.player.canPull(at: ray(event)) ? .openHand : .arrow)
    }

    override func scrollWheel(with event: NSEvent) {
        wheel(
            WheelDelta(scrollingDeltaY: Float(event.scrollingDeltaY), isPrecise: event.hasPreciseScrollingDeltas), event
        )
    }

    override func magnify(with event: NSEvent) {
        wheel(WheelDelta(magnification: Float(event.magnification)), event)
    }

    /// While pulling, the wheel moves the drag plane by its raw delta, as the WebGPU viewer's
    /// DragPull takes it; otherwise it dollies the camera.
    private func wheel(_ delta: WheelDelta, _ event: NSEvent) {
        if case .pulling = interaction {
            stage.player.changePullDepth(wheelPixels: delta.pixels, eye: ray(event).eye)
        } else {
            moveCamera { $0.dolly(wheelPixels: delta.dollyPixels) }
        }
    }

    private func moveCamera(_ change: (inout OrbitCamera) -> Void) {
        var camera = OrbitCamera(renderer: stage.renderer)
        change(&camera)
        camera.apply(to: stage.renderer)
        if isPaused { needsDisplay = true }
    }
}
