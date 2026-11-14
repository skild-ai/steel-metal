import AppKit
import MetalKit

/// The Metal view of the window: the renderer draws into it, and pointer input moves the camera or
/// drags bodies. Left drag on a body pulls it with the mouse spring (when the player has one), left
/// drag elsewhere orbits, right drag (or shift/option + left drag) pans, scrolling and pinching zoom.
@MainActor
final class OrbitMTKView: MTKView {
    private let stage: ViewerStage
    private var dragging = false

    init(stage: ViewerStage) {
        self.stage = stage
        super.init(frame: .zero, device: stage.renderer.device)
        stage.renderer.configure(self)
        autoResizeDrawable = false
        updateFrameRate()
        timing = FrameTimingDelegate(stage: stage)
        delegate = timing
        stage.resolutionDidChange = { [weak self] in self?.updateDrawableSize() }
    }

    /// The draw-timing delegate (the view holds its delegate weakly).
    private var timing: FrameTimingDelegate?

    @available(*, unavailable)
    required init(coder: NSCoder) { fatalError("OrbitMTKView is created in code") }

    override var acceptsFirstResponder: Bool { true }

    /// Sizes the drawable to the view times the backing scale times the quality's resolution scale.
    func updateDrawableSize() {
        let scale = (window?.backingScaleFactor ?? 2) * stage.quality.resolutionScale
        let size = CGSize(width: max(1, (bounds.width * scale).rounded()), height: max(1, (bounds.height * scale).rounded()))
        if drawableSize != size { drawableSize = size }
    }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        updateDrawableSize()
    }

    /// Asks for at least 120 frames per second, or the screen's highest refresh rate if that is more
    /// (`STEEL_VIEWER_FPS` overrides it); the display's vsync still sets the pace. Asking for exactly
    /// the panel's 60 made each draw wait about half a frame (8 ms) for its drawable on the main
    /// thread; asking for 120 on the same 60 Hz display still drew 60 frames per second, without
    /// the wait.
    func updateFrameRate() {
        let screen = window?.screen ?? NSScreen.main
        preferredFramesPerSecond = ProcessInfo.processInfo.environment["STEEL_VIEWER_FPS"].flatMap(Int.init)
            ?? max(screen?.maximumFramesPerSecond ?? 60, 120)
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateFrameRate()
        updateDrawableSize()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateDrawableSize()
    }

    override func mouseDown(with event: NSEvent) {
        let panning = event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.option)
        guard !panning else { return }
        let ray = self.ray(event)
        dragging = stage.player.grab(rayOrigin: ray.origin, rayDirection: ray.dir)
    }

    override func mouseUp(with event: NSEvent) {
        if dragging { stage.player.release() }
        dragging = false
    }

    /// The world ray under the pointer.
    private func ray(_ event: NSEvent) -> (origin: SIMD3<Float>, dir: SIMD3<Float>) {
        let point = convert(event.locationInWindow, from: nil)
        let topLeft = CGPoint(x: point.x, y: bounds.height - point.y)
        return stage.renderer.ray(at: topLeft, in: bounds.size)
    }

    override func mouseDragged(with event: NSEvent) {
        if dragging {
            let ray = self.ray(event)
            stage.player.drag(rayOrigin: ray.origin, rayDirection: ray.dir)
            return
        }
        let dx = Float(event.deltaX), dy = Float(event.deltaY)
        if event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.option) {
            moveCamera { $0.pan(dx: dx, dy: dy) }
        } else {
            moveCamera { $0.rotate(dx: dx, dy: dy) }
        }
    }

    override func rightMouseDragged(with event: NSEvent) {
        moveCamera { $0.pan(dx: Float(event.deltaX), dy: Float(event.deltaY)) }
    }

    override func otherMouseDragged(with event: NSEvent) {
        moveCamera { $0.pan(dx: Float(event.deltaX), dy: Float(event.deltaY)) }
    }

    override func scrollWheel(with event: NSEvent) {
        let scale: Float = event.hasPreciseScrollingDeltas ? 0.01 : 0.1
        moveCamera { $0.zoom(by: exp(-Float(event.scrollingDeltaY) * scale)) }
    }

    override func magnify(with event: NSEvent) {
        moveCamera { $0.zoom(by: 1 / max(1 + Float(event.magnification), 0.1)) }
    }

    private func moveCamera(_ change: (inout OrbitCamera) -> Void) {
        var camera = OrbitCamera(renderer: stage.renderer)
        change(&camera)
        camera.apply(to: stage.renderer)
    }
}
