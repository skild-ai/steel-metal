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
        let model = PlayerModel(stage: stage)
        let (window, closer) = makeWindow(title: title)
        window.contentView = NSHostingView(rootView: ViewerView(model: model))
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
        show(window)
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

    /// Shows the view `content` makes for the window (it may retitle the window) and returns when
    /// the window is closed. Call it on the main thread.
    public static func run(title: String, content: (NSWindow) -> some View) {
        let (window, closer) = makeWindow(title: title)
        window.contentView = NSHostingView(rootView: content(window))
        show(window)
        withExtendedLifetime(closer) {}
    }

    /// A 1280 x 800 window whose closing ends the event loop (keep the closer while it runs).
    private static func makeWindow(title: String) -> (NSWindow, WindowCloser) {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        if app.mainMenu == nil { app.mainMenu = makeMenu() }
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 800),
                              styleMask: [.titled, .closable, .resizable, .miniaturizable],
                              backing: .buffered, defer: false)
        window.title = title
        window.isReleasedWhenClosed = false
        let closer = WindowCloser()
        window.delegate = closer
        return (window, closer)
    }

    /// Brings the window to the front and runs the event loop until it closes.
    private static func show(_ window: NSWindow) {
        window.center()
        window.makeKeyAndOrderFront(nil)
        let app = NSApplication.shared
        app.activate(ignoringOtherApps: true)
        app.run()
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
