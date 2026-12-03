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
  }

  /// Asks for the next refresh and the next full scan (a request for a task already waiting replaces it).
  static func schedule() {
    let next = BGAppRefreshTaskRequest(identifier: refresh)
    next.earliestBeginDate = Date(timeIntervalSinceNow: refreshAfter)
    try? BGTaskScheduler.shared.submit(next)
    let scan = BGProcessingTaskRequest(identifier: fullScan)
    scan.requiresNetworkConnectivity = true
    scan.requiresExternalPower = true
    try? BGTaskScheduler.shared.submit(scan)
  }

  private static func run(_ task: SystemTask, _ trigger: BackupTrigger) {
    schedule()
    guard let controller = BackupCenter.shared.controller else { return task.complete(success: true) }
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

/// Holds the backup of the library the app is connected to, for the screens and for the system's calls
/// that arrive with no screen open (the background session's events, the background tasks).
@MainActor
final class BackupCenter {
  static let shared = BackupCenter()

  private(set) var controller: BackupController?
  private var session: UploadSession?
  private var attached: ObjectIdentifier?
  private var eventsFinished: (() -> Void)?
  private lazy var path = PathWatch()
  private var foreground: (any NSObjectProtocol)?

  /// Called whenever the app's core changes: opened at launch (also when the system relaunched the app
  /// for its uploads), opened after registering, closed at sign-out.
  func attach(core: Core?, library: String?, environment: AppEnvironment, settings: DeviceSettings) {
    guard let core, let library, environment.stub == nil else {
      session?.cancelAll()
      session = nil
      controller = nil
      attached = nil
      return
    }
    guard attached != ObjectIdentifier(core) else { return }
    session?.cancelAll()
    let backup = core.backup()
    let reader = PhotoKitLibrary()
    let data = environment.paths.data(for: library)
    let exporter = ResourceExporter(
      writer: reader,
      folder: environment.paths.caches.appendingPathComponent("export", isDirectory: true)
        .appendingPathComponent(library, isDirectory: true))
    let describeQueue = DescribeQueue(folder: data)
    let session = UploadSession(
      ledger: CoreLedger(backup: backup), exporter: exporter,
      onEventsFinished: { Task { @MainActor in BackupCenter.shared.finishEvents() } },
      onAccepted: { describeQueue.add($0.localRef) })
    session.connect()
    controller = BackupController(
      parts: BackupParts(
        backup: backup, scanner: LibraryScanner(reader: reader),
        history: ChangeHistory(history: reader, folder: data), exporter: exporter, network: path,
        settings: settings, uploader: session, describeQueue: describeQueue,
        device: DeviceFacts(
          name: environment.deviceName, osVersion: environment.osVersion, appVersion: environment.appVersion)))
    self.session = session
    attached = ObjectIdentifier(core)
    watchForeground()
    BackgroundScheduler.schedule()
  }

  /// The system relaunched or woke the app for the upload session's events; `completion` is called on
  /// the main queue once the session delivered them.
  func backgroundEvents(identifier: String, completion: @escaping () -> Void) {
    guard identifier == UploadSession.identifier, let session else { return completion() }
    eventsFinished = completion
    session.connect()
  }

  private func finishEvents() {
    eventsFinished?()
    eventsFinished = nil
  }

  /// A pass each time the app comes to the foreground.
  private func watchForeground() {
    guard foreground == nil else { return }
    foreground = NotificationCenter.default.addObserver(
      forName: UIApplication.didBecomeActiveNotification, object: nil, queue: .main
    ) { _ in
      MainActor.assumeIsolated {
        guard let controller = BackupCenter.shared.controller else { return }
        Task { await controller.run(.appOpen) }
      }
    }
  }
}
