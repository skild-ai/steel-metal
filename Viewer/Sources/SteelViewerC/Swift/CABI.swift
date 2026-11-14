// @_cdecl entry points declared in CSteelViewer/include/steel_viewer.h. The handle is a retained
// Swift object passed as an opaque pointer.
import CSteelViewer
import Foundation
import SteelViewerRender

private func handle(_ pointer: OpaquePointer?) throws -> ViewerHandle {
    guard let pointer else { throw ViewerCError.invalid("null viewer handle") }
    return Unmanaged<ViewerHandle>.fromOpaque(UnsafeRawPointer(pointer)).takeUnretainedValue()
}

@_cdecl("steel_viewer_create")
public func steelViewerCreate(_ desc: UnsafePointer<steel_viewer_desc>?, _ out: UnsafeMutablePointer<OpaquePointer?>?) -> steel_viewer_status {
    viewerCall {
        guard let desc, let out else { throw ViewerCError.invalid("desc and out must not be null") }
        out.pointee = OpaquePointer(Unmanaged.passRetained(try ViewerHandle(desc.pointee)).toOpaque())
    }
}

@_cdecl("steel_viewer_destroy")
public func steelViewerDestroy(_ viewer: OpaquePointer?) {
    guard let viewer else { return }
    Unmanaged<ViewerHandle>.fromOpaque(UnsafeRawPointer(viewer)).release()
}

@_cdecl("steel_viewer_run")
public func steelViewerRun(_ viewer: OpaquePointer?, _ title: UnsafePointer<CChar>?, _ step: steel_viewer_step_fn?,
                           _ user: UnsafeMutableRawPointer?, _ startPaused: Int32) -> steel_viewer_status {
    viewerCall {
        let viewer = try handle(viewer)
        guard let step else { throw ViewerCError.invalid("step must not be null") }
        let name = title.map { String(cString: $0) } ?? "steel-metal"
        let player = viewer.player(title: name, playing: startPaused == 0, step: step, user: user)
        let stage = try ViewerStage(player: player, device: viewer.device)
        ViewerWindow.run(stage: stage, title: name)
        if let error = player.error {
            throw ViewerCError(status: steel_viewer_status(STEEL_VIEWER_ERROR_CALLBACK), description: error)
        }
        if let error = stage.rendererError { throw ViewerCError(status: steel_viewer_status(STEEL_VIEWER_ERROR_RENDERING), description: error) }
    }
}

@_cdecl("steel_viewer_render_png")
public func steelViewerRenderPNG(_ viewer: OpaquePointer?, _ path: UnsafePointer<CChar>?, _ width: UInt32, _ height: UInt32,
                                 _ frames: UInt32, _ step: steel_viewer_step_fn?, _ user: UnsafeMutableRawPointer?) -> steel_viewer_status {
    viewerCall {
        let viewer = try handle(viewer)
        guard let path, let step else { throw ViewerCError.invalid("path and step must not be null") }
        guard (16...8192).contains(width), (16...8192).contains(height) else { throw ViewerCError.invalid("image size must be 16...8192") }
        let player = viewer.player(title: "steel-metal", playing: false, step: step, user: user)
        let capture = HeadlessCapture(stage: try ViewerStage(player: player, device: viewer.device),
                                      width: Int(width), height: Int(height))
        for _ in 0..<frames where !player.isFinished {
            player.stepOnce()
            player.advance(wallSeconds: 0)
        }
        if let error = player.error {
            throw ViewerCError(status: steel_viewer_status(STEEL_VIEWER_ERROR_CALLBACK), description: error)
        }
        try capture.render().writePNG(to: URL(fileURLWithPath: String(cString: path)))
    }
}
