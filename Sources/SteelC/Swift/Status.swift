// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Foundation

/// The library version reported by steel_version_string.
let steelVersion = "0.2.0"

/// An error raised by the C layer itself, already classified.
struct SteelCError: Error, CustomStringConvertible {
    let status: steel_status
    let description: String
    /// The model element the error names (steel_last_error_element), if any.
    var element: String?

    init(_ status: Int32, _ message: String, element: String? = nil) {
        self.status = steel_status(status)
        description = message
        self.element = element
    }

    static func invalid(_ message: String) -> SteelCError {
        SteelCError(Int32(STEEL_ERROR_INVALID_ARGUMENT), message)
    }
}

/// Owns one strdup'd message; freed when the thread's next error replaces it.
private final class MessageBox {
    let pointer: UnsafeMutablePointer<CChar>
    init(_ message: String) { pointer = strdup(message) }
    deinit { free(pointer) }
}

private let messageKey = "steel.last_error"
private let elementKey = "steel.last_error_element"
nonisolated(unsafe) private let emptyMessage: UnsafeMutablePointer<CChar> = strdup("")
nonisolated(unsafe) private let versionString: UnsafeMutablePointer<CChar> = strdup(steelVersion)

private func setLastError(_ message: String, element: String?) {
    Thread.current.threadDictionary[messageKey] = MessageBox(message)
    Thread.current.threadDictionary[elementKey] = MessageBox(element ?? "")
}

/// Map any Swift error onto a status code and record its message for this thread.
func steelStatus(for error: Error) -> steel_status {
    let status = (error as? SteelCError)?.status ?? steelClassify(error)
    setLastError(String(describing: error), element: (error as? SteelCError)?.element)
    return status
}

/// Run a C entry point body, turning thrown errors into status codes.
@inline(__always)
func steelCall(_ body: () throws -> Void) -> steel_status {
    // C and Python callers run no autorelease pool, and Metal returns command buffers and encoders
    // autoreleased; each retains the buffers it used. Without a pool per call they were never released.
    autoreleasepool {
        do {
            try body()
            return steel_status(STEEL_OK)
        } catch {
            return steelStatus(for: error)
        }
    }
}

@_cdecl("steel_version_string")
public func steelVersionString() -> UnsafePointer<CChar> {
    UnsafePointer(versionString)
}

@_cdecl("steel_abi_version")
public func steelABIVersion() -> UInt32 {
    UInt32(STEEL_ABI_VERSION)
}

@_cdecl("steel_last_error_message")
public func steelLastErrorMessage() -> UnsafePointer<CChar> {
    if let box = Thread.current.threadDictionary[messageKey] as? MessageBox {
        return UnsafePointer(box.pointer)
    }
    return UnsafePointer(emptyMessage)
}

@_cdecl("steel_last_error_element")
public func steelLastErrorElement() -> UnsafePointer<CChar> {
    if let box = Thread.current.threadDictionary[elementKey] as? MessageBox {
        return UnsafePointer(box.pointer)
    }
    return UnsafePointer(emptyMessage)
}

/// The library's static empty string.
func steelLastErrorElementEmpty() -> UnsafePointer<CChar> { UnsafePointer(emptyMessage) }
