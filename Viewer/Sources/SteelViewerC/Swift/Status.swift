import CSteelViewer
import Foundation

/// An error with its C status.
struct ViewerCError: Error, CustomStringConvertible {
    let status: steel_viewer_status
    let description: String

    static func invalid(_ message: String) -> ViewerCError {
        ViewerCError(status: steel_viewer_status(STEEL_VIEWER_ERROR_INVALID_ARGUMENT), description: message)
    }
}

/// The last failure's message. Every entry point runs on the main thread, so one slot suffices.
nonisolated(unsafe) private var lastMessage: UnsafeMutablePointer<CChar> = strdup("")

/// Runs an entry point on the main thread (refusing others), mapping thrown errors to statuses.
func viewerCall(_ body: @MainActor () throws -> Void) -> steel_viewer_status {
    do {
        guard Thread.isMainThread else {
            throw ViewerCError.invalid("steel_viewer functions must be called on the main thread")
        }
        try MainActor.assumeIsolated { try body() }
        return steel_viewer_status(STEEL_VIEWER_OK)
    } catch {
        let status = (error as? ViewerCError)?.status ?? steel_viewer_status(STEEL_VIEWER_ERROR_RENDERING)
        free(lastMessage)
        lastMessage = strdup(String(describing: error))
        return status
    }
}

@_cdecl("steel_viewer_last_error_message")
public func steelViewerLastErrorMessage() -> UnsafePointer<CChar> { UnsafePointer(lastMessage) }

@_cdecl("steel_viewer_abi_version")
public func steelViewerABIVersion() -> UInt32 { UInt32(STEEL_VIEWER_ABI_VERSION) }
