import Foundation
import OPPhoneCore

/// Stub mode: the app runs without a server and every screen can be shown in every state by launch
/// arguments (chapter 16 section 13, rule 6).
///
///     -stub full|empty|refusing|offline   what the stubbed server does (the core's scenarios)
///     -stub-stage status|libraries|register   the step of the connect flow that refuses or is offline
///     -stub-start connect|library|tabs        where the app starts (the state is seeded)
///     -stub-delay <seconds>                   hold each step, so its loading state can be seen
///     -stub-camera denied                     the code scanner meets a refused camera
///     -stub-key revoked                       the Backup tab meets a server that refused this iPhone's key
///     -stub-still                             activity spinners stand still, so two pictures of a loading state are the same
///     -reset                                  forget the device, the settings and the stored address first
struct StubLaunch: Equatable {
  enum Stage: String {
    case status, libraries, register
  }

  enum Start: String {
    case connect, library, tabs
  }

  var scenario: Scenario
  var stage: Stage
  var start: Start
  var delay: TimeInterval
  var reset: Bool
  var keyRevoked: Bool
  var stillSpinners: Bool

  enum Scenario: String {
    case full, empty, refusing, offline

    var core: StubScenario {
      switch self {
      case .full: return .full
      case .empty: return .empty
      case .refusing: return .refusing
      case .offline: return .offline
      }
    }
  }

  init?(arguments: [String]) {
    guard let scenarioWord = Self.value(of: "-stub", in: arguments) else { return nil }
    scenario = Scenario(rawValue: scenarioWord) ?? .full
    stage = Self.value(of: "-stub-stage", in: arguments).flatMap(Stage.init) ?? .status
    start = Self.value(of: "-stub-start", in: arguments).flatMap(Start.init) ?? .connect
    delay = Self.value(of: "-stub-delay", in: arguments).flatMap(TimeInterval.init) ?? 0
    reset = arguments.contains("-reset")
    keyRevoked = Self.value(of: "-stub-key", in: arguments) == "revoked"
    stillSpinners = arguments.contains("-stub-still")
  }

  /// The word after `flag`, if there is one that is not itself a flag.
  static func value(of flag: String, in arguments: [String]) -> String? {
    guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1),
      !arguments[index + 1].hasPrefix("-")
    else { return arguments.contains(flag) ? "full" : nil }
    return arguments[index + 1]
  }

  /// The secret the stub's code exchange returns (the core's stub transport serves it).
  static let seededSecret = "op_stub_0000_stub"
  /// Settings shows the first half: the same in every run, so its picture is too.
  static let deviceID = "5e1f0000-0000-4000-8000-000000000001"
  static let seededServer = "https://stub.example.org"
  static let seededLibrary = "family"
}
