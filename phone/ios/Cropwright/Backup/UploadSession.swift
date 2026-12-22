import Foundation
import Network
@preconcurrency import OPPhoneCore
import OSLog
import Synchronization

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
  /// Calls `handler` (on any queue) each time the path changes; a fixed path never does.
  func onChange(_ handler: @escaping @Sendable () -> Void)
}

extension NetworkWatch {
  func onChange(_ handler: @escaping @Sendable () -> Void) {}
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

/// `NWPathMonitor` started once for the app's life; its path decides what the status card says about
/// the network.
/// https://developer.apple.com/documentation/network/nwpathmonitor
/// https://developer.apple.com/documentation/network/nwpathmonitor/pathupdatehandler
final class PathWatch: NetworkWatch {
  private let monitor = NWPathMonitor()
  private let changed = Changed()

  /// The handler of `onChange`, shared with the monitor's callback (a `Mutex` cannot be captured).
  private final class Changed: Sendable {
    let handler = Mutex<(@Sendable () -> Void)?>(nil)
  }

  init() {
    monitor.pathUpdateHandler = { [changed] _ in changed.handler.withLock { $0 }?() }
    monitor.start(queue: DispatchQueue(label: "cropwright.backup.path"))
  }

  func onChange(_ handler: @escaping @Sendable () -> Void) {
    changed.handler.withLock { $0 = handler }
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

/// Where an upload's outcome is recorded: the core in the app, which decides what each answer means.
protocol UploadLedger: Sendable {
  func started(_ key: ResourceKey) throws
  func answered(_ sent: SentFile, reply: ServerReply, now: Int64) throws -> UploadAnswer
  /// The connection broke before an answer; returns when it may be tried again.
  func failed(_ key: ResourceKey, now: Int64, error: String) throws -> Int64
}

/// The core's backup as the ledger.
struct CoreLedger: UploadLedger {
  let backup: Backup

  func started(_ key: ResourceKey) throws {
    try backup.uploadStarted(localRef: key.localRef, kind: key.kind)
  }

  func answered(_ sent: SentFile, reply: ServerReply, now: Int64) throws -> UploadAnswer {
    try backup.uploadAnswered(
      localRef: sent.key.localRef, kind: sent.key.kind, sha256: sent.sha256, reply: reply, now: now)
  }

  func failed(_ key: ResourceKey, now: Int64, error: String) throws -> Int64 {
    try backup.uploadFailed(localRef: key.localRef, kind: key.kind, now: now, error: error)
  }
}

/// What sends the files the core planned: the background session in the app, a stand-in in stub mode
/// and the tests.
protocol Uploader: Sendable {
  /// The resources whose upload is under way.
  func inFlight() async -> Set<ResourceKey>
  /// Starts the upload of a file the exporter holds, with the request the core built.
  func enqueue(_ key: ResourceKey, request: UploadRequest, policy: NetworkPolicy) throws
  /// Cancels the uploads under way (Pause backup). Their files stay for the resume.
  func cancelInFlight() async
}

/// The one background `URLSession` of the app. Each upload is a file (a background session uploads
/// only from files, and continues while the app is suspended or after the system ended it); the
/// request is the core's, the system adds the resumable-upload headers, and an upload cut off with
/// resume data is resumed from it. Each answer goes to the core as it came; the file is removed once
/// the core recorded an answer. After a relaunch the session is made again with the same identifier
/// and receives the events of the uploads that finished meanwhile.
/// https://developer.apple.com/documentation/foundation/downloading-files-in-the-background
/// https://developer.apple.com/documentation/foundation/urlsession/uploadtask(withresumedata:)
final class UploadSession: NSObject, Uploader, URLSessionDataDelegate {
  static let identifier = (Bundle.main.bundleIdentifier ?? "cropwright") + ".backup.uploads"
  /// The most of an answer's body kept for the core (it reads at most 64 KiB).
  static let bodyLimit = 65_536

  private let ledger: any UploadLedger
  private let trust: ServerTrust
  private let exporter: ResourceExporter
  private let clock: @Sendable () -> Date
  private let onEventsFinished: @Sendable () -> Void
  private let onEnded: @Sendable (ResourceKey, UploadEnd) -> Void
  private let session = Mutex<URLSession?>(nil)
  private let bodies = Mutex<[Int: Data]>([:])

  init(
    ledger: any UploadLedger, exporter: ResourceExporter, trust: ServerTrust = ServerTrust(),
    clock: @escaping @Sendable () -> Date = { Date() },
    onEventsFinished: @escaping @Sendable () -> Void = {},
    onEnded: @escaping @Sendable (ResourceKey, UploadEnd) -> Void = { _, _ in }
  ) {
    self.ledger = ledger
    self.trust = trust
    self.exporter = exporter
    self.clock = clock
    self.onEventsFinished = onEventsFinished
    self.onEnded = onEnded
  }

  /// The session's configuration, the same at every launch (Apple: configure a recreated session as
  /// the first). The network switches are on each request; the session allows the widest of them.
  static func configuration(identifier: String = identifier) -> URLSessionConfiguration {
    let configuration = URLSessionConfiguration.background(withIdentifier: identifier)
    configuration.sessionSendsLaunchEvents = true
    configuration.isDiscretionary = false
    configuration.allowsCellularAccess = true
    configuration.allowsExpensiveNetworkAccess = true
    configuration.allowsConstrainedNetworkAccess = false
    return configuration
  }

  /// Makes the session (at launch, and after the system relaunched the app for its events).
  func connect() {
    session.withLock { current in
      guard current == nil else { return }
      current = URLSession(configuration: Self.configuration(), delegate: self, delegateQueue: nil)
    }
  }

  /// Signing out: the uploads under the old key stop, and a new session may use the identifier again.
  func cancelAll() {
    session.withLock { current in
      current?.invalidateAndCancel()
      current = nil
    }
  }

  /// The uploads the system's session still holds. The core resets every other upload it calls in flight, so
  /// the session is made first: a session not yet connected must not read as "holds nothing".
  func inFlight() async -> Set<ResourceKey> {
    connect()
    guard let session = session.withLock({ $0 }) else { return [] }
    let tasks = await session.allTasks
    return Set(tasks.compactMap { Self.sent(by: $0.taskDescription)?.key })
  }

  /// Pause backup: every task of the session is cancelled. `URLSessionTask.cancel()` ends a task with
  /// `URLError.cancelled`, which `finished` does not count as a failure. The core puts what it holds as in
  /// flight back in the queue (`Backup.resetStaleUploads`).
  /// https://developer.apple.com/documentation/foundation/urlsessiontask/cancel()
  /// https://developer.apple.com/documentation/foundation/urlsession/alltasks
  func cancelInFlight() async {
    connect()
    guard let session = session.withLock({ $0 }) else { return }
    for task in await session.allTasks { task.cancel() }
  }

  func enqueue(_ key: ResourceKey, request: UploadRequest, policy: NetworkPolicy) throws {
    guard let session = session.withLock({ $0 }), let url = URL(string: request.url) else {
      throw ExportFailure.failed
    }
    let sent = SentFile(key: key, sha256: request.sha256)
    let task =
      exporter.takeResume(of: sent).map { session.uploadTask(withResumeData: $0) }
      ?? session.uploadTask(with: Self.urlRequest(url, request, policy), fromFile: exporter.file(for: key))
    task.taskDescription = Self.description(of: sent)
    try ledger.started(key)
    task.resume()
  }

  /// The headers are the core's. A file name that is not ASCII is left off: how a header carries other characters is
  /// not defined, the server refuses a name that is not valid UTF-8, and the library names the photo from its capture
  /// date when it has no name.
  static func urlRequest(_ url: URL, _ request: UploadRequest, _ policy: NetworkPolicy) -> URLRequest {
    var urlRequest = URLRequest(url: url)
    urlRequest.httpMethod = request.method
    for header in request.headers where header.name != "OP-Name" || header.value.allSatisfy(\.isASCII) {
      urlRequest.setValue(header.value, forHTTPHeaderField: header.name)
    }
    urlRequest.allowsCellularAccess = policy.cellularAllowed
    urlRequest.allowsExpensiveNetworkAccess = policy.cellularAllowed
    urlRequest.allowsConstrainedNetworkAccess = false
    return urlRequest
  }

  // MARK: Task descriptions

  static func description(of sent: SentFile) -> String {
    [sent.key.kind.word, sent.key.localRef, sent.sha256].joined(separator: " ")
  }

  /// The file a task sends. A task that 0.7.0 handed over names no SHA-256 and reads as none: its answer is ignored and
  /// the core sends the file again, which the server knows by then.
  static func sent(by description: String?) -> SentFile? {
    guard let parts = description?.split(separator: " "), parts.count == 3,
      let kind = ResourceKind(word: String(parts[0]))
    else { return nil }
    return SentFile(key: ResourceKey(localRef: String(parts[1]), kind: kind), sha256: String(parts[2]))
  }

  // MARK: Delegate

  /// The server's certificate: the pinned key decides when the connect code carried one. For a background
  /// session the system relaunches the app to answer this challenge when it is not running.
  /// https://developer.apple.com/documentation/foundation/urlsessiondelegate/urlsession(_:didreceive:completionhandler:)
  func urlSession(
    _ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
    completionHandler: @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
  ) {
    let answer = trust.answer(challenge)
    completionHandler(answer.disposition, answer.credential)
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
    received(data, task: dataTask.taskIdentifier)
  }

  func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
    finished(
      task: task.taskIdentifier, description: task.taskDescription, response: task.response as? HTTPURLResponse,
      error: error)
  }

  /// How long the server took to answer after the last byte of the file left the phone. The server now answers once it
  /// has kept the file; this number is the phone-perceived wait, logged without any file name.
  /// https://developer.apple.com/documentation/foundation/urlsessiontaskdelegate/urlsession(_:task:didfinishcollecting:)
  func urlSession(_ session: URLSession, task: URLSessionTask, didFinishCollecting metrics: URLSessionTaskMetrics) {
    guard let last = metrics.transactionMetrics.last,
      let wait = ServerWait.milliseconds(requestEnd: last.requestEndDate, responseStart: last.responseStartDate)
    else { return }
    Self.log.info("upload serverWaitMs=\(wait, privacy: .public)")
  }

  static let log = Logger(subsystem: Bundle.main.bundleIdentifier ?? "cropwright", category: "upload")

  func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
    onEventsFinished()
  }

  func received(_ data: Data, task: Int) {
    bodies.withLock { bodies in
      let held = bodies[task, default: Data()]
      bodies[task] = held + data.prefix(max(0, Self.bodyLimit - held.count))
    }
  }

  /// One upload ended: an answer is handed to the core as it came, then its file is removed; a broken
  /// connection is recorded as a failure and keeps the file (and its resume data) for the retry. A task
  /// the app cancelled (pause, sign-out) is no failure: its file stays and the core returns it to the queue.
  /// `onEnded` hears how each one ended, so the status card counts them while the app is awake.
  func finished(task: Int, description: String?, response: HTTPURLResponse?, error: (any Error)?) {
    let body = bodies.withLock { $0.removeValue(forKey: task) } ?? Data()
    guard let sent = Self.sent(by: description) else { return }
    let key = sent.key
    if (error as? URLError)?.code == .cancelled {
      onEnded(key, .cancelled)
      return
    }
    let now = Int64(clock().timeIntervalSince1970)
    if error == nil, let response {
      let headers = response.allHeaderFields.map { HttpHeader(name: "\($0.key)", value: "\($0.value)") }
      let reply = ServerReply(status: UInt16(clamping: response.statusCode), headers: headers, body: body)
      onEnded(key, UploadEnd(try? ledger.answered(sent, reply: reply, now: now)))
      exporter.remove(key)
      return
    }
    if let resume = (error as? URLError)?.uploadTaskResumeData {
      exporter.keepResume(resume, of: sent)
    }
    _ = try? ledger.failed(key, now: now, error: error?.localizedDescription ?? "no answer")
    onEnded(key, .failed)
  }
}

extension UploadEnd {
  /// What the core made of the answer; `nil` when it could not record it.
  init(_ answer: UploadAnswer?) {
    switch answer {
    case .accepted: self = .accepted
    case .outdated: self = .cancelled
    case .refused, .retry, nil: self = .failed
    }
  }
}

/// The wait between the last byte sent and the first byte of the answer, from a transaction's two dates.
enum ServerWait {
  static func milliseconds(requestEnd: Date?, responseStart: Date?) -> Int? {
    guard let requestEnd, let responseStart, responseStart >= requestEnd else { return nil }
    return Int((responseStart.timeIntervalSince(requestEnd) * 1000).rounded())
  }
}

/// Stub mode's uploads: the stubbed server answers each file through the same ledger, at once or after `hold`
/// seconds (so a screen can be looked at while files are in flight), with a 201 or, in the refusing mode, the
/// refusal the server serves for a photo withheld from phones.
struct StubUploader: Uploader {
  let ledger: any UploadLedger
  let exporter: ResourceExporter
  let onEnded: @Sendable (ResourceKey, UploadEnd) -> Void
  var hold: TimeInterval = 0
  var refusing = false

  static let refusal = Data(
    #"{"detail":{"error":"photo_withheld","message":"This photo is not available to phones."}}"#.utf8)

  func inFlight() async -> Set<ResourceKey> { [] }

  func cancelInFlight() async {}

  func enqueue(_ key: ResourceKey, request: UploadRequest, policy: NetworkPolicy) throws {
    try ledger.started(key)
    let ledger = ledger
    let exporter = exporter
    let onEnded = onEnded
    let (hold, refusing) = (hold, refusing)
    Task {
      if hold > 0 { try? await Task.sleep(nanoseconds: UInt64(hold * 1_000_000_000)) }
      let now = Int64(Date().timeIntervalSince1970)
      let reply =
        refusing
        ? ServerReply(status: 409, headers: [], body: Self.refusal)
        : ServerReply(status: 201, headers: [HttpHeader(name: "OP-Result", value: "accepted")], body: Data())
      let answer = try? ledger.answered(SentFile(key: key, sha256: request.sha256), reply: reply, now: now)
      exporter.remove(key)
      onEnded(key, UploadEnd(answer))
    }
  }
}

/// A path that never changes (stub mode).
struct FixedPath: NetworkWatch {
  let current: PathSnapshot
}
