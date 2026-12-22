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

  /// What a pass that follows one of this kind is: it reads the change history, not the whole library again.
  var continuation: BackupTrigger { isAutomatic ? .refresh : .appOpen }
}

/// Counts the calls under way, so that shutting a backup down can wait for them to end.
@MainActor
final class Underway {
  private var count = 0
  private var waiters: [UUID: CheckedContinuation<Void, Never>] = [:]

  func begin() {
    count += 1
  }

  func end() {
    count -= 1
    guard count == 0 else { return }
    for waiter in Array(waiters.keys) { resume(waiter) }
  }

  /// Returns once nothing is under way, or after `limit`.
  func wait(atMost limit: Duration) async {
    guard count > 0 else { return }
    let waiter = UUID()
    let bound = Task {
      try? await Task.sleep(for: limit)
      resume(waiter)
    }
    await withCheckedContinuation { waiters[waiter] = $0 }
    bound.cancel()
  }

  private func resume(_ waiter: UUID) {
    waiters.removeValue(forKey: waiter)?.resume()
  }
}

/// Calls `handler` each time a setting is written in this process (the switches are written by `@AppStorage`), for as
/// long as it is held.
/// https://developer.apple.com/documentation/foundation/userdefaults/didchangenotification
final class SettingsWatch {
  private let token: any NSObjectProtocol

  init(_ handler: @escaping @Sendable () -> Void) {
    token = NotificationCenter.default.addObserver(
      forName: UserDefaults.didChangeNotification, object: nil, queue: nil
    ) { _ in handler() }
  }

  deinit {
    NotificationCenter.default.removeObserver(token)
  }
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
  /// The longest that leaving a library waits, each, for the report on its way and for what else runs. Cancelling ends
  /// the reads and the core's calls at once; this covers what takes no cancel (a library listing, a report to a server
  /// that does not answer).
  var leaveBound: Duration = .seconds(5)
}
