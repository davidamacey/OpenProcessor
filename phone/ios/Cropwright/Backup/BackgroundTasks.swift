import BackgroundTasks
import Foundation
@preconcurrency import OPPhoneCore
import UIKit

/// The system's background time for the backup. iOS decides when these run: an app-refresh task reads
/// the change history and hands the uploads to the background session; a processing task (on power,
/// with a network) makes a full scan. Neither is promised a time. The background session carries the
/// uploads themselves.
/// https://developer.apple.com/documentation/backgroundtasks/bgtaskscheduler
@MainActor
enum BackgroundScheduler {
  static let bundle = Bundle.main.bundleIdentifier ?? "cropwright"
  static let refresh = bundle + ".backup.refresh"
  static let fullScan = bundle + ".backup.scan"
  /// The on-device readings (title drafts): a processing task on external power.
  static let reading = bundle + ".phone.read"
  /// Back up now runs under a fresh identifier each time (registering one twice ends the app); Info.plist
  /// permits them all with the wildcard `<prefix>*`.
  static let nowPrefix = bundle + ".backup.now."
  /// The earliest the next refresh may run.
  static let refreshAfter: TimeInterval = 15 * 60

  /// Registers the launch handlers; called before the app finishes launching.
  static func register() {
    _ = BGTaskScheduler.shared.register(forTaskWithIdentifier: refresh, using: .main) { task in
      let system = SystemTask(task)
      MainActor.assumeIsolated { run(system, .refresh) }
    }
    _ = BGTaskScheduler.shared.register(forTaskWithIdentifier: fullScan, using: .main) { task in
      let system = SystemTask(task)
      MainActor.assumeIsolated { run(system, .fullScan) }
    }
    _ = BGTaskScheduler.shared.register(forTaskWithIdentifier: reading, using: .main) { task in
      let system = SystemTask(task)
      MainActor.assumeIsolated { runReading(system) }
    }
  }

  /// Asks for the next refresh and the next full scan (a request for a task already waiting replaces it).
  /// `refreshIn` is the wait the server named for files it is still processing, else the usual quarter hour.
  /// https://developer.apple.com/documentation/backgroundtasks/bgtaskrequest/earliestbegindate
  static func schedule(refreshIn delay: TimeInterval = refreshAfter) {
    let next = BGAppRefreshTaskRequest(identifier: refresh)
    next.earliestBeginDate = Date(timeIntervalSinceNow: delay)
    try? BGTaskScheduler.shared.submit(next)
    let scan = BGProcessingTaskRequest(identifier: fullScan)
    scan.requiresNetworkConnectivity = true
    scan.requiresExternalPower = true
    try? BGTaskScheduler.shared.submit(scan)
    let read = BGProcessingTaskRequest(identifier: reading)
    read.requiresNetworkConnectivity = true
    read.requiresExternalPower = true
    try? BGTaskScheduler.shared.submit(read)
  }

  private static func runReading(_ task: SystemTask) {
    schedule()
    guard let core = BackupCenter.shared.core, let defaults = BackupCenter.shared.defaults else {
      return task.complete(success: true)
    }
    let cancel = CancelToken()
    task.onExpiration { cancel.cancel() }
    Task {
      task.complete(success: await ReadingTask.run(core: core, defaults: defaults, cancel: cancel))
    }
  }

  private static func run(_ task: SystemTask, _ trigger: BackupTrigger) {
    schedule()
    guard let controller = BackupCenter.shared.controller, !controller.isPaused else {
      return task.complete(success: true)
    }
    let cancel = CancelToken()
    task.onExpiration { cancel.cancel() }
    Task {
      await controller.run(trigger, cancel: cancel)
      task.complete(success: controller.phase == .finished)
    }
  }
}

/// A system task handed to the main actor (the launch handlers run on the main queue).
final class SystemTask: @unchecked Sendable {
  let task: BGTask

  init(_ task: BGTask) {
    self.task = task
  }

  func onExpiration(_ handler: @escaping @Sendable () -> Void) {
    task.expirationHandler = handler
  }

  func setProgress(_ share: Int64) {
    if #available(iOS 26, *), let task = task as? BGContinuedProcessingTask {
      task.progress.totalUnitCount = 100
      task.progress.completedUnitCount = share
    }
  }

  func complete(success: Bool) {
    task.setTaskCompleted(success: success)
  }
}

/// Back up now. The pass starts at once in the foreground; on iOS 26 and later a continued processing
/// task, submitted from the button, lets it go on with the system's progress when the person leaves the
/// app. Apple's session on this task says it is not for automatic syncing, so it serves this button
/// only. When the system ends the task (resources, or the person cancels it) the pass is cancelled and
/// the task completed at once; closing the app from the app switcher cancels it with no call at all.
/// What the core recorded stays either way.
/// https://developer.apple.com/documentation/backgroundtasks/performing-long-running-tasks-on-ios-and-ipados
@MainActor
final class BackUpNow {
  private let cancel = CancelToken()
  private var task: SystemTask?
  private var share: Int64 = 0
  private var finished: Bool?

  static func start(_ controller: BackupController) {
    let run = BackUpNow()
    if #available(iOS 26, *) { run.submit() }
    Task {
      await controller.run(.now, cancel: run.cancel) { run.advance($0) }
      run.finish(success: controller.phase == .finished)
    }
  }

  @available(iOS 26, *)
  private func submit() {
    let identifier = BackgroundScheduler.nowPrefix + UUID().uuidString.lowercased()
    let registered = BGTaskScheduler.shared.register(forTaskWithIdentifier: identifier, using: .main) { task in
      let system = SystemTask(task)
      MainActor.assumeIsolated { self.attach(system) }
    }
    guard registered else { return }
    let request = BGContinuedProcessingTaskRequest(
      identifier: identifier, title: String(localized: "Backing up photos"),
      subtitle: String(localized: "Sending this iPhone's new photos to your server"))
    request.strategy = .fail
    try? BGTaskScheduler.shared.submit(request)
  }

  private func attach(_ system: SystemTask) {
    if let finished { return system.complete(success: finished) }
    task = system
    system.onExpiration { [cancel] in
      cancel.cancel()
      Task { @MainActor in self.finish(success: false) }
    }
    system.setProgress(share)
  }

  private func advance(_ share: Int64) {
    self.share = share
    task?.setProgress(share)
  }

  private func finish(success: Bool) {
    guard finished == nil else { return }
    finished = success
    task?.complete(success: success)
    task = nil
  }
}
