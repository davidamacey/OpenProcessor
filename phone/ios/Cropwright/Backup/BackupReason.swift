import Foundation

/// Why a backup that has work left is not sending, in the words the status card shows. The network path
/// and the person's switches come from the phone itself, so this reads the same with no server in reach.
enum BackupReason: Equatable {
  case paused
  case noNetwork
  case lowDataMode
  case waitingForWiFi
  case cellularOff
  case waitingForSystem

  /// `nil` while `busy` (a pass runs or an upload is in flight: the status card says what is being sent then), or
  /// when nothing waits. "Waiting for iOS" is for work the system has deferred and nothing is sending.
  static func of(paused: Bool, busy: Bool, waiting: UInt64, path: PathSnapshot, policy: NetworkPolicy)
    -> BackupReason?
  {
    if paused { return .paused }
    guard !busy, waiting > 0 else { return nil }
    if !path.satisfied { return .noNetwork }
    if path.constrained { return .lowDataMode }
    if path.expensive && !policy.cellularAllowed { return policy.wifiOnly ? .waitingForWiFi : .cellularOff }
    return .waitingForSystem
  }

  var words: String {
    switch self {
    case .paused: return String(localized: "Paused")
    case .noNetwork: return String(localized: "No network")
    case .lowDataMode: return String(localized: "Waiting: Low Data Mode is on")
    case .waitingForWiFi: return String(localized: "Waiting for Wi-Fi")
    case .cellularOff: return String(localized: "Cellular data is off")
    case .waitingForSystem: return String(localized: "Waiting for iOS to run backup")
    }
  }

  var symbol: String {
    switch self {
    case .paused: return "pause.circle"
    case .noNetwork: return "wifi.slash"
    case .lowDataMode, .waitingForWiFi, .cellularOff: return "wifi.exclamationmark"
    case .waitingForSystem: return "clock"
    }
  }
}
