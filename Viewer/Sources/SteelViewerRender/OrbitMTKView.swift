// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
import MetalKit

/// The Metal view of the window: the renderer draws into it, and pointer input moves the camera or
/// pulls bodies. A double-click inspects a part when the stage provides an inspector. A left
/// drag on a pullable body engages the mouse spring. Scrolling or pinching while pulling moves the
/// drag plane nearer or farther, and the camera stays put until the button is released. Otherwise
/// the camera follows `CameraGesture` (left rotates, right pans, middle dollies; shift, control or
/// command swaps rotate and pan) and scrolling or pinching dollies. The pointer is an open hand
/// over a pullable body and a closed hand while pulling. The drag marks are drawn over the scene.
@MainActor
final class OrbitMTKView: MTKView {
    private let stage: ViewerStage
    private let marksView = PullMarksView()

    private enum Interaction {
        case primaryPress(NSEvent)
        case pulling
        /// A camera gesture by `button`, with the pointer's last position (top-left origin).
        case camera(CameraGesture, button: Int, last: CGPoint)
    }
    var onDelete: (() -> Void)?
    var onClick: ((PointerRay) -> Void)?
    private var interaction: Interaction?
    private static let dragThreshold: CGFloat = 4
    private var heldArmKeys: Set<String> = []
    private var armPrecisionHeld = false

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
    /// Pointer gestures also work on the first click into an inactive window.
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
        if let window, stage.player.hasArmControl, !(window.firstResponder is NSText) {
            window.makeFirstResponder(self)
        }
        if window == nil { clearArmKeys() }
    }

    override func resignFirstResponder() -> Bool {
        clearArmKeys()
        return super.resignFirstResponder()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateDrawableSize()
    }

    /// Places the drag marks for the frame just drawn (the delegate calls this after each draw).
    func showPullMarks() {
        marksView.marks = stage.pullMarks(in: bounds.size)
        if !heldArmKeys.isEmpty {
            if stage.player.hasArmControl {
                pushArmControlInput()
            } else {
                clearArmKeys()
            }
        }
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
        if stage.player.hasArmControl,
            event.modifierFlags.intersection([.command, .control, .option]).isEmpty
        {
            let key = event.charactersIgnoringModifiers?.lowercased() ?? ""
            if let action = ArmKeyMapping.action(for: key, keyCode: event.keyCode) {
                if !event.isARepeat {
                    stage.player.performArmControlAction(action)
                }
                return
            }
            if ArmKeyMapping.isMovementKey(key) {
                heldArmKeys.insert(key)
                armPrecisionHeld = event.modifierFlags.contains(.shift)
                pushArmControlInput()
                return
            }
        }
        super.keyDown(with: event)
    }

    override func keyUp(with event: NSEvent) {
        let key = event.charactersIgnoringModifiers?.lowercased() ?? ""
        if heldArmKeys.remove(key) != nil {
            armPrecisionHeld = event.modifierFlags.contains(.shift)
            pushArmControlInput()
            return
        }
        super.keyUp(with: event)
    }

    override func flagsChanged(with event: NSEvent) {
        let shift = event.modifierFlags.contains(.shift)
        if shift != armPrecisionHeld, !heldArmKeys.isEmpty {
            armPrecisionHeld = shift
            pushArmControlInput()
        }
        super.flagsChanged(with: event)
    }

    private func pushArmControlInput() {
        guard stage.player.hasArmControl else {
            heldArmKeys.removeAll()
            return
        }
        if heldArmKeys.isEmpty {
            stage.player.setArmControlInput(.zero)
            return
        }
        let camera = OrbitCamera(renderer: stage.renderer).orbit
        let input = ArmKeyMapping.input(heldKeys: heldArmKeys, camera: camera, precision: armPrecisionHeld)
        stage.player.setArmControlInput(input)
    }

    private func clearArmKeys() {
        guard !heldArmKeys.isEmpty else { return }
        heldArmKeys.removeAll()
        armPrecisionHeld = false
        stage.player.setArmControlInput(.zero)
    }

    override func mouseMoved(with event: NSEvent) {
        guard interaction == nil else { return }
        cursor = onClick != nil ? .crosshair : (stage.player.canPull(at: ray(event)) ? .openHand : .arrow)
    }

    override func mouseDown(with event: NSEvent) {
        guard interaction == nil else { return }
        if onClick != nil || stage.player.hasArmControl { window?.makeFirstResponder(self) }
        if onClick != nil || stage.objectClicked != nil {
            interaction = .primaryPress(event)
        } else {
            beginPrimaryDrag(event)
        }
    }

    private func beginPrimaryDrag(_ event: NSEvent) {
        // Editing moves the camera even when the gesture starts over a movable body.
        if onClick == nil, stage.player.grab(ray(event)) {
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

    private func isDrag(from press: NSEvent, to event: NSEvent) -> Bool {
        let start = press.locationInWindow, now = event.locationInWindow
        return hypot(now.x - start.x, now.y - start.y) >= Self.dragThreshold
    }

    override func mouseDragged(with event: NSEvent) {
        if case .primaryPress(let press) = interaction {
            guard isDrag(from: press, to: event) else { return }
            beginPrimaryDrag(press)
        }
        move(event)
    }
    override func rightMouseDragged(with event: NSEvent) { move(event) }
    override func otherMouseDragged(with event: NSEvent) { move(event) }

    private func move(_ event: NSEvent) {
        switch interaction {
        case .pulling:
            stage.player.drag(ray(event))
        case .camera(let gesture, let button, let last):
            let now = location(event)
            interaction = .camera(gesture, button: button, last: now)
            let dx = Float(now.x - last.x), dy = Float(now.y - last.y), height = Float(bounds.height)
            moveCamera { camera in
                switch gesture {
                case .rotate: camera.rotate(dx: dx, dy: dy, viewHeight: height)
                case .pan: camera.pan(dx: dx, dy: dy, viewHeight: height)
                case .dolly: camera.dolly(wheelPixels: dy)
                }
            }
        case .primaryPress, nil:
            break
        }
    }

    override func mouseUp(with event: NSEvent) {
        if case .primaryPress(let press) = interaction {
            interaction = nil
            if !isDrag(from: press, to: event) {
                if let onClick {
                    onClick(ray(press))
                } else {
                    stage.objectClicked?(ray(press), press.clickCount == 2)
                }
            }
        } else {
            end(event)
        }
    }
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
        if case .primaryPress(let press) = interaction { beginPrimaryDrag(press) }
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
