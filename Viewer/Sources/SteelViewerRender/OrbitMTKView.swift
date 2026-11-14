import AppKit
import MetalKit

/// The Metal view of the window: the renderer draws into it, and pointer input moves the camera.
/// Left drag orbits, right drag (or shift/option + left drag) pans, scrolling and pinching zoom.
@MainActor
final class OrbitMTKView: MTKView {
    private let stage: ViewerStage

    init(stage: ViewerStage) {
        self.stage = stage
        super.init(frame: .zero, device: stage.renderer.device)
        stage.renderer.configure(self)
    }

    @available(*, unavailable)
    required init(coder: NSCoder) { fatalError("OrbitMTKView is created in code") }

    override var acceptsFirstResponder: Bool { true }

    override func mouseDragged(with event: NSEvent) {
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
