import AppKit
import SwiftUI

/// Opens the viewer window and runs the application event loop on the main thread, as macOS
/// requires, until the window closes. Used by `steel-viewer` and by the Python hook.
@MainActor
public enum ViewerWindow {
    /// Shows `stage` in a window titled `title` and returns when the window is closed (or the
    /// application is asked to quit). Call it on the main thread. `options` can close the window
    /// after a fixed time and capture a GPU trace; a capture failure is returned.
    @discardableResult
    public static func run(stage: ViewerStage, title: String, options: WindowOptions = WindowOptions()) -> String? {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        if app.mainMenu == nil { app.mainMenu = makeMenu() }
        let model = PlayerModel(stage: stage)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 800),
                              styleMask: [.titled, .closable, .resizable, .miniaturizable],
                              backing: .buffered, defer: false)
        window.title = title
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: ViewerView(model: model))
        let closer = WindowCloser()
        window.delegate = closer
        model.onFinished = { [weak window] in window?.close() }
        stage.onProfileComplete = { [weak window] in window?.close() }
        if let seconds = options.quitAfter {
            Timer.scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak window] _ in
                MainActor.assumeIsolated { window?.close() }
            }
        }
        var capture: GPUTraceCapture?
        if let url = options.gpuTrace {
            let made = GPUTraceCapture(device: stage.renderer.device, url: url, frames: options.captureFrames,
                                       delay: options.captureDelay)
            capture = made
            stage.beforeFrame = { [weak window] in
                // A capture alone closes the window when done; with --quit-after the timer does.
                if made.frameWillDraw(), options.quitAfter == nil { window?.close() }
            }
        }
        window.center()
        window.makeKeyAndOrderFront(nil)
        app.activate(ignoringOtherApps: true)
        app.run()
        stage.player.stop()
        if let profile = FrameProfile.shared {
            print(profile.report())
            if let error = stage.player.status.error { print("profile: the simulation stopped: \(error)") }
        }
        withExtendedLifetime((closer, model)) {}
        stage.beforeFrame = nil
        guard let capture else { return nil }
        if let failure = capture.failure { return failure }
        if case .finished = capture.state { return nil }
        return "the window closed before the GPU capture finished"
    }

    private static func makeMenu() -> NSMenu {
        let menu = NSMenu()
        let appItem = NSMenuItem()
        menu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        // Quitting closes the window, which ends `run` (it must not terminate a host such as Python).
        appMenu.addItem(withTitle: "Quit Viewer", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        return menu
    }
}

/// Ends the event loop when the viewer window closes, so `ViewerWindow.run` returns.
private final class WindowCloser: NSObject, NSWindowDelegate {
    func windowWillClose(_ notification: Notification) {
        let app = NSApplication.shared
        app.stop(nil)
        // stop takes effect after the next event; post one so run() returns now.
        let event = NSEvent.otherEvent(with: .applicationDefined, location: .zero, modifierFlags: [], timestamp: 0,
                                       windowNumber: 0, context: nil, subtype: 0, data1: 0, data2: 0)
        if let event { app.postEvent(event, atStart: true) }
    }
}
