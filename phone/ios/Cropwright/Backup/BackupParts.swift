import Foundation
@preconcurrency import OPPhoneCore

/// What starts a backup pass.
enum BackupTrigger: Equatable, Sendable {
  /// The app came to the foreground.
  case appOpen
  /// The person pressed Back up now.
  case now
  /// The system's app-refresh task: read the change history and hand over the uploads.
  case refresh
  /// The system's processing task (on power, with a network): a full scan of the scope.
  case fullScan

  /// Started by the system rather than by the person: in Low Power Mode it uploads nothing.
  var isAutomatic: Bool { self == .refresh || self == .fullScan }
}

/// What the device report says about this iPhone besides the core's counts.
struct DeviceFacts: Sendable {
  let name: String
  let osVersion: String
  let appVersion: String
}

/// The parts a pass uses, so a test or stub mode swaps one of them.
struct BackupParts {
  let backup: Backup
  let scanner: LibraryScanner
  let history: ChangeHistory
  let exporter: ResourceExporter
  let network: any NetworkWatch
  let settings: DeviceSettings
  let uploader: any Uploader
  let describeQueue: DescribeQueue
  let scopeStore: ScopeStore
  let device: DeviceFacts
  var clock: @Sendable () -> Date = { Date() }
  var lowPower: @Sendable () -> Bool = { ProcessInfo.processInfo.isLowPowerModeEnabled }
  /// Starts a pass for what the person chose (the app: Back up now, with the system's progress); a test records it.
  var start: @MainActor @Sendable (BackupController) -> Void = { _ in }
  /// How often the server hears of a pass under way.
  var pulseInterval: Duration = .seconds(10)
  /// Waits before the next look at files the server is still processing; a test replaces it.
  var recheckSleep: @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }
  /// Asks the system for an app-refresh run after this many seconds, so the files the server is still processing
  /// are looked at again while the app is in the background.
  var scheduleRefresh: @MainActor @Sendable (TimeInterval) -> Void = { _ in }
}
