// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal

extension MTLCompileOptions {
    /// Pins the shader language to Metal 3.1, the language of the package's oldest platforms
    /// (macOS 14, iOS 17), so the shaders compile the same way in every host.
    ///
    /// The default language version follows the SDK the process's executable was linked against,
    /// not this library's: a host linked against an older SDK (python.org's Python links against
    /// the macOS 12.1 SDK) defaults to Metal 2.4, which lacks functions the shaders call, such as
    /// `nextafter`, and a host linked against a newer SDK defaults to a newer language, which would
    /// let a call that the oldest platforms lack pass unnoticed.
    package func useMetal31() {
        languageVersion = .version3_1
    }
}
