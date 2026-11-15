import Foundation

/// A scene the colored step cannot run.
public enum ColoredSceneError: Error, CustomStringConvertible {
    case unsupported(String)

    public var description: String {
        switch self {
        case .unsupported(let what): return "the colored step does not support \(what)"
        }
    }
}
