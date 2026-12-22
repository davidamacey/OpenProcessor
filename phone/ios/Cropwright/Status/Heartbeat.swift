import Foundation
@preconcurrency import OPPhoneCore
import Observation

/// What the status card shows beyond the core's counts, kept across launches in the app's defaults: when the last
/// pass finished, when the server last heard from this iPhone, the words the server gave for this iPhone's state
/// and the last error of a pass.
@MainActor
@Observable
final class StatusTracker {
  private enum Key {
    static let backup = "status_last_backup"
    static let report = "status_last_report"
    static let label = "status_state_label"
    static let error = "status_last_error"
  }

  private(set) var lastBackup: Date?
  private(set) var lastReported: Date?
  private(set) var stateLabel: String?
  private(set) var lastError: String?
  private let defaults: UserDefaults

  init(defaults: UserDefaults) {
    self.defaults = defaults
    lastBackup = defaults.object(forKey: Key.backup) as? Date
    lastReported = defaults.object(forKey: Key.report) as? Date
    stateLabel = defaults.string(forKey: Key.label)
    lastError = defaults.string(forKey: Key.error)
  }

  /// The error of an earlier pass goes with one that went well.
  func passed() {
    lastError = nil
    defaults.removeObject(forKey: Key.error)
  }

  func finished(at date: Date) {
    lastBackup = date
    defaults.set(date, forKey: Key.backup)
  }

  /// Everything said of a library that is left, so that none of it shows for, or is reported to, the next one.
  static func forget(in defaults: UserDefaults) {
    for key in [Key.backup, Key.report, Key.label, Key.error] { defaults.removeObject(forKey: key) }
  }

  func failed(_ sentence: String) {
    lastError = sentence
    defaults.set(sentence, forKey: Key.error)
  }

  func reported(_ status: DeviceStatus, at date: Date) {
    lastReported = date
    stateLabel = status.stateLabel
    defaults.set(date, forKey: Key.report)
    defaults.set(status.stateLabel, forKey: Key.label)
  }
}

/// Keeps the server's Phones page current. A report goes out after every backup pass (`BackupController`
/// sends it); while the app is open this adds one whenever an hour has passed without one, whether or not
/// a pass ran, so a quiet iPhone is not shown as "not seen".
@MainActor
final class Heartbeat {
  /// The most often a report goes out when no pass ran.
  static let interval: TimeInterval = 3600
  /// How often an open app looks at the clock.
  static let look: Duration = .seconds(300)

  private let controller: BackupController
  private let clock: @Sendable () -> Date
  private var task: Task<Void, Never>?
  private var lastTry: Date?

  init(controller: BackupController, clock: @escaping @Sendable () -> Date = { Date() }) {
    self.controller = controller
    self.clock = clock
  }

  /// Sends a report when an hour has passed since the last report or the last try (a failed try waits the
  /// same hour), and no pass is running (a pass reports when it ends). Answers whether it sent one.
  @discardableResult
  func beatIfDue() async -> Bool {
    guard controller.phase != .running else { return false }
    let now = clock()
    let last = [controller.tracker.lastReported, lastTry].compactMap { $0 }.max()
    if let last, now.timeIntervalSince(last) < Self.interval { return false }
    lastTry = now
    await controller.report(controller.ending)
    return true
  }

  /// Looks every few minutes while the app is open.
  func start() {
    guard task == nil else { return }
    task = Task { [weak self] in
      while !Task.isCancelled {
        await self?.beatIfDue()
        try? await Task.sleep(for: Self.look)
      }
    }
  }

  func stop() {
    task?.cancel()
    task = nil
  }
}
