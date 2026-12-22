import Foundation
@preconcurrency import OPPhoneCore
import Observation
import UIKit

/// The backup an upload session was made for. The session may outlive it, so it is held weakly.
@MainActor
private final class SessionOwner {
  weak var controller: BackupController?
}

/// What carries one core's uploads. It is made once per core: a backup built again for it (its library could not be
/// left) goes on with the same background session, because a second session under one identifier must not be made
/// while the first is ending.
@MainActor
private struct UploadLink {
  let core: Core
  let owner: SessionOwner
  let describeQueue: DescribeQueue
  let uploader: any Uploader
  let network: any NetworkWatch
}

/// Holds the backup of the library the app is connected to, for the screens and for the system's calls
/// that arrive with no screen open (the background session's events, the background tasks). In stub
/// mode the library, the uploads and the path are stand-ins and nothing is scheduled with the system.
@MainActor
@Observable
final class BackupCenter {
  static let shared = BackupCenter()

  /// How an upload of one library's session ended, told to the backup it was made for.
  typealias UploadEnded = @Sendable (ResourceKey, UploadEnd) -> Void
  /// What sends one library's files and what watches the path; a test hands in its own.
  typealias Transport = @MainActor (Backup, ResourceExporter, @escaping UploadEnded) -> (any Uploader, any NetworkWatch)

  private(set) var controller: BackupController?
  private(set) var core: Core?
  private(set) var defaults: UserDefaults?
  /// Free up space and the delete-sync review, over the same core and library as the backup.
  private(set) var space: SpaceController?
  private(set) var sync: DeleteSyncController?
  @ObservationIgnored private var heartbeat: Heartbeat?
  @ObservationIgnored private var session: UploadSession?
  @ObservationIgnored private var link: UploadLink?
  @ObservationIgnored private var attached: ObjectIdentifier?
  @ObservationIgnored private var eventsFinished: (() -> Void)?
  @ObservationIgnored private let path = PathWatch()
  @ObservationIgnored private var foreground: (any NSObjectProtocol)?
  @ObservationIgnored private let transport: Transport?

  init(transport: Transport? = nil) {
    self.transport = transport
  }

  /// Called whenever the app's core changes: opened at launch (also when the system relaunched the app
  /// for its uploads), opened after registering, closed at sign-out.
  func attach(core: Core?, library: String?, environment: AppEnvironment, settings: DeviceSettings) {
    guard let core, let library else { return detach() }
    guard attached != ObjectIdentifier(core) else { return }
    controller?.end()
    let backup = core.backup()
    let data = environment.paths.data(for: library)
    let reader = Self.library(environment)
    let exporter = ResourceExporter(writer: reader, folder: environment.paths.export(for: library))
    let link =
      self.link.flatMap { $0.core === core ? $0 : nil }
      ?? makeLink(core: core, data: data, exporter: exporter, environment: environment)
    self.link = link
    let scopeStore = ScopeStore(folder: data)
    // Stub mode: `-stub-scope <album id>` starts with that album chosen.
    if environment.stub != nil, let album = StubLaunch.value(of: "-stub-scope", in: ProcessInfo.processInfo.arguments) {
      scopeStore.save(.albums([album]))
    }
    let backupController = BackupController(
      parts: BackupParts(
        backup: backup, scanner: LibraryScanner(reader: reader), history: ChangeHistory(history: reader, folder: data),
        exporter: exporter, network: link.network, settings: settings, uploader: link.uploader,
        describeQueue: link.describeQueue,
        scopeStore: scopeStore,
        device: DeviceFacts(
          name: environment.deviceName, osVersion: environment.osVersion, appVersion: environment.appVersion),
        start: { BackUpNow.start($0) },
        scheduleRefresh: { [scheduled = environment.stub == nil] delay in
          if scheduled { BackgroundScheduler.schedule(refreshIn: delay) }
        }))
    controller = backupController
    link.owner.controller = backupController
    attachSpace(core: core, library: library, environment: environment, settings: settings, reader: reader)
    startHeartbeat(backupController)
    attached = ObjectIdentifier(core)
    self.core = core
    defaults = environment.defaults
    watchForeground()
    if environment.stub == nil { BackgroundScheduler.schedule() }
  }

  private func makeLink(core: Core, data: URL, exporter: ResourceExporter, environment: AppEnvironment) -> UploadLink {
    session?.cancelAll()
    session = nil
    let describeQueue = DescribeQueue(folder: data)
    // The session's late answers go to the backup they were handed over by, never to one of a later core.
    let owner = SessionOwner()
    let ended: UploadEnded = { key, end in
      if end == .accepted { describeQueue.add(key.localRef) }
      Task { @MainActor in owner.controller?.uploadEnded(key, end) }
    }
    let (uploader, network) = uploading(
      backup: core.backup(), exporter: exporter, environment: environment, ended: ended)
    return UploadLink(core: core, owner: owner, describeQueue: describeQueue, uploader: uploader, network: network)
  }

  /// Before a library is left: its backup is shut down (`BackupController.shutDown`). The next `attach` builds a new
  /// one, for the same core too, so a library that could not be left backs up again.
  func shutDown() async {
    attached = nil
    await controller?.shutDown()
  }

  /// What sends the files and what watches the path: the background session and the path monitor in the app; in stub
  /// mode a stand-in server that answers at once, after `-stub-upload-hold` seconds, or (`-stub-upload refusing`)
  /// with a refusal, and a path that never changes.
  private func uploading(
    backup: Backup, exporter: ResourceExporter, environment: AppEnvironment,
    ended: @escaping @Sendable (ResourceKey, UploadEnd) -> Void
  ) -> (any Uploader, any NetworkWatch) {
    if let transport { return transport(backup, exporter, ended) }
    if environment.stub != nil {
      let arguments = ProcessInfo.processInfo.arguments
      let stand = StubUploader(
        ledger: CoreLedger(backup: backup), exporter: exporter, onEnded: ended,
        hold: StubLaunch.value(of: "-stub-upload-hold", in: arguments).flatMap(TimeInterval.init) ?? 0,
        refusing: StubLaunch.value(of: "-stub-upload", in: arguments) == "refusing")
      return (stand, FixedPath(current: PathSnapshot(satisfied: true, constrained: false, expensive: false)))
    }
    let session = UploadSession(
      ledger: CoreLedger(backup: backup), exporter: exporter, trust: environment.trust,
      onEventsFinished: { [weak self] in Task { @MainActor in self?.finishEvents() } }, onEnded: ended)
    session.connect()
    self.session = session
    return (session, path)
  }

  private static func library(
    _ environment: AppEnvironment
  ) -> any LibraryReader & LibraryHistory & ResourceWriter & LibraryDeleter {
    guard let stub = environment.stub else { return PhotoKitLibrary() }
    return StubLibrary(stub: stub, arguments: ProcessInfo.processInfo.arguments)
  }

  /// The core is gone (sign-out): everything built over it goes with it.
  private func detach() {
    controller?.end()
    session?.cancelAll()
    session = nil
    link = nil
    heartbeat?.stop()
    heartbeat = nil
    controller = nil
    space = nil
    sync = nil
    core = nil
    defaults = nil
    attached = nil
  }

  /// The device report goes out at least hourly while the app is open (`Heartbeat`).
  private func startHeartbeat(_ controller: BackupController) {
    heartbeat?.stop()
    heartbeat = Heartbeat(controller: controller)
    if UIApplication.shared.applicationState == .active { heartbeat?.start() }
  }

  /// Free up space and the delete-sync review over the core of the backup. In stub mode `-stub-space
  /// loading|refusing|declined` holds the check, makes the server refuse, or has the person say no to the
  /// system's question, so each state of those screens can be looked at.
  private func attachSpace(
    core: Core, library: String, environment: AppEnvironment, settings: DeviceSettings,
    reader: any LibraryReader & LibraryDeleter
  ) {
    let arguments = ProcessInfo.processInfo.arguments
    let mode = environment.stub == nil ? nil : StubLaunch.value(of: "-stub-space", in: arguments)
    var backup = core.backup()
    if mode == "refusing",
      let refusing = try? Core.openStub(
        dataDir: environment.paths.data(for: library).path, cacheDir: environment.paths.cache(for: library).path,
        deviceId: "stub-space", scenario: .refusing)
    {
      backup = refusing.backup()
    }
    let deleter: any LibraryDeleter = mode == "declined" ? DecliningDeleter() : reader
    let hold: Double = mode == "loading" ? 60 : (environment.stub?.delay ?? 0)
    let pause: @Sendable () async -> Void = {
      if hold > 0 { try? await Task.sleep(nanoseconds: UInt64(hold * 1_000_000_000)) }
    }
    let parts = SpaceParts(
      backup: backup, scanner: LibraryScanner(reader: reader), deleter: deleter, settings: settings, pause: pause)
    space = SpaceController(parts: parts)
    sync = DeleteSyncController(parts: parts)
  }

  /// The system relaunched or woke the app for the upload session's events; `completion` is called on
  /// the main queue once the session delivered them.
  func backgroundEvents(identifier: String, completion: @escaping () -> Void) {
    guard identifier == UploadSession.identifier, let session else { return completion() }
    eventsFinished = completion
    session.connect()
  }

  /// The session delivered every event: the round they ended is settled (proved, described, reported) first, then the
  /// system hears that the events are handled.
  /// https://developer.apple.com/documentation/foundation/urlsessiondelegate/urlsessiondidfinishevents(forbackgroundurlsession:)
  private func finishEvents() {
    let completion = eventsFinished
    eventsFinished = nil
    Task {
      await controller?.eventsDelivered()
      completion?()
    }
  }

  /// A pass each time the app comes to the foreground.
  private func watchForeground() {
    guard foreground == nil else { return }
    foreground = NotificationCenter.default.addObserver(
      forName: UIApplication.didBecomeActiveNotification, object: nil, queue: .main
    ) { [weak self] _ in
      MainActor.assumeIsolated {
        guard let self, let controller = self.controller else { return }
        self.heartbeat?.start()
        Task { await controller.run(.appOpen) }
      }
    }
    let resign = UIApplication.willResignActiveNotification
    NotificationCenter.default.addObserver(forName: resign, object: nil, queue: .main) { [weak self] _ in
      MainActor.assumeIsolated {
        self?.heartbeat?.stop()
        self?.controller?.stopRecheck()
      }
    }
  }
}
