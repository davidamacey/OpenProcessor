import Foundation
import Network

/// What the network path is now.
/// https://developer.apple.com/documentation/network/nwpath
struct PathSnapshot: Equatable, Sendable {
  var satisfied: Bool
  /// Low Data Mode.
  var constrained: Bool
  /// Cellular or a personal hotspot.
  var expensive: Bool
}

/// The current path: `NWPathMonitor` in the app, a fixed one in the tests and stub mode.
protocol NetworkWatch: Sendable {
  var current: PathSnapshot { get }
}

/// What the person's switches allow on a path. Wi-Fi only (the default) keeps everything off
/// cellular and hotspots; nothing is sent in Low Data Mode; an original in iCloud is downloaded only
/// when the switch allows it and the path is not constrained.
struct NetworkPolicy: Equatable, Sendable {
  let wifiOnly: Bool
  let cellular: Bool
  let icloudOriginals: Bool

  init(settings: DeviceSettings) {
    wifiOnly = settings.wifiOnly
    cellular = settings.cellular
    icloudOriginals = settings.icloudOriginals
  }

  var cellularAllowed: Bool { !wifiOnly && cellular }

  func mayUpload(on path: PathSnapshot) -> Bool {
    path.satisfied && !path.constrained && (!path.expensive || cellularAllowed)
  }

  func mayFetchFromICloud(on path: PathSnapshot) -> Bool {
    icloudOriginals && path.satisfied && !path.constrained
  }
}

/// `NWPathMonitor` started once for the app's life.
/// https://developer.apple.com/documentation/network/nwpathmonitor
final class PathWatch: NetworkWatch {
  private let monitor = NWPathMonitor()

  init() {
    monitor.start(queue: DispatchQueue(label: "cropwright.backup.path"))
  }

  deinit {
    monitor.cancel()
  }

  var current: PathSnapshot {
    let path = monitor.currentPath
    return PathSnapshot(
      satisfied: path.status == .satisfied, constrained: path.isConstrained, expensive: path.isExpensive)
  }
}
