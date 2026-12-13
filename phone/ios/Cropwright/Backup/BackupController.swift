import Foundation
@preconcurrency import OPPhoneCore
import Observation

/// One backup pass: list the library into the core, export and hash what the core asks for, let the
/// core check and plan, upload, describe and report. The core decides at every step; this class moves
/// files and calls PhotoKit and the system.
@MainActor
@Observable
final class BackupController {
  enum Phase: Equatable {
    case idle
    case running
    case finished
    /// Cancelled (the system ended its task, or the person cancelled it); what the core recorded stays.
    case stopped
    case failed(String)
  }

  private(set) var access: LibraryAccess
  private(set) var phase: Phase = .idle
  /// Pause backup: no pass starts, from any trigger, until Resume. Kept in the device settings, so it
  /// outlives the app.
  private(set) var isPaused: Bool
  /// The network path now; the status card says why nothing is sent from it.
  private(set) var path: PathSnapshot
  private(set) var status: BackupStatus?
  /// What is left to back up and its size, from the local queue (the same offline).
  private(set) var left: WaitingTotals?
  var lastFinished: Date?
  /// What the status card shows, kept across launches.
  let tracker: StatusTracker
  private(set) var scope: BackupScope
  /// The first page of resources that keep failing, and the cursor of the next.
  private(set) var failures: [BackupFailure] = []
  private(set) var moreFailures: String?
  /// (Written here and in `BackupController+Round.swift`.) Where the pass is, and the uploads the system's session carries for it: the status card's "Backing up N
  /// of M" reads them, and they outlive the pass that handed the files over.
  var stage: BackupActivity.Stage = .idle
  var transfers = Transfers()
  /// Counts up when the server may hold new photos (a pass ended, an upload was accepted): the Photos tab reads
  /// its feed again each time.
  var libraryTick = 0

  let parts: BackupParts
  /// Which asset each reference stands for, from this pass's listings (the core keeps only references).
  private var identifiers: [String: String] = [:]
  private var wholeLibraryRead = false
  /// The assets the change history listed in this pass (their description may have changed).
  var changedThisPass: Set<String> = []
  private var progress: ((Int64) -> Void)?
  var reported: Int64 = 0
  /// The running pass's token, so a pause stops it between steps.
  private var running: CancelToken?
  /// The person chose other albums while a pass ran: another pass lists the new scope when it ends.
  private var rescopedDuringPass = false
  private var uploading = false
  private var uploadAgain = false
  var settling = false
  var automaticPass = false
  var pulse: Task<Void, Never>?
  var reporting = false
  var reportAgain = false
  /// The files the server holds and has not finished with, from the last verify.
  var serverProcessing = ServerProcessing()
  /// The one task that looks again while files process, and the token that ends the call it has in flight.
  var recheck: Task<Void, Never>?
  var recheckToken: CancelToken?
  /// The settling of the round that ended last: the background session's events are completed after it.
  var settlement: Task<Void, Never>?
  /// When the round under way started: the report says so.
  var roundStarted: Date?

  init(parts: BackupParts) {
    self.parts = parts
    isPaused = parts.settings.backupPaused
    path = parts.network.current
    access = parts.scanner.reader.access()
    scope = parts.scopeStore.load()
    tracker = StatusTracker(defaults: parts.settings.defaults)
    lastFinished = tracker.lastBackup
    parts.network.onChange { [weak self] in
      Task { @MainActor in self?.path = parts.network.current }
    }
  }

  /// The person confirmed what to back up (the picker asks first, with the count and size): the next pass lists the
  /// whole new scope, and one starts. Nothing starts before this call, so choosing is never sending.
  func choose(_ scope: BackupScope) {
    guard scope != self.scope else { return }
    self.scope = scope
    parts.scopeStore.save(scope)
    parts.history.forget()
    if phase == .running {
      rescopedDuringPass = true
    } else {
      parts.start(self)
    }
  }

  /// What the status card says the backup is doing, when it is doing something.
  var activity: BackupActivity? { .of(stage: stage, transfers: transfers) }

  /// What a backup of this scope would send: how many and how big, for the question asked before it starts.
  func estimate(in scope: BackupScope) async -> ScopeEstimate {
    await parts.scanner.estimate(in: scope)
  }

  /// The person's albums, for the picker.
  func albums() async -> [LibraryAlbum] {
    await parts.scanner.albums()
  }

  /// Asks for full access; limited access backs up only the photos the person chose.
  func requestAccess() async {
    access = await parts.scanner.reader.requestAccess()
  }

  /// Pause backup: no pass starts until `resume`; the pass under way stops between steps, the session's
  /// upload tasks are cancelled, and what the core held as in flight goes back to its queue (due at once,
  /// no failure) so Resume continues from where it was.
  func pause() async {
    parts.settings.setBackupPaused(true)
    isPaused = true
    running?.cancel()
    stopRecheck()
    await parts.uploader.cancelInFlight()
    _ = try? parts.backup.resetStaleUploads(live: [])
    refreshStatus()
  }

  /// Lets passes start again; the caller starts one.
  func resume() {
    parts.settings.setBackupPaused(false)
    isPaused = false
  }

  /// One pass. A pass that is already running is not started twice; `cancel` stops it between steps
  /// and ends the core's calls, and whatever the core recorded stays for the next pass. `progress` hears
  /// the pass's share done, 0 to 100, never going back.
  func run(_ trigger: BackupTrigger, cancel: CancelToken = CancelToken(), progress: ((Int64) -> Void)? = nil) async {
    guard phase != .running, !isPaused else { return }
    access = parts.scanner.reader.access()
    guard access.canRead else {
      phase = .idle
      return
    }
    await begin(trigger, cancel: cancel, progress: progress)
    defer { running = nil }
    do {
      try await list(trigger == .fullScan ? parts.history.readAll() : parts.history.read())
      advance(to: 10)
      try await exportAndCheck(cancel)
      try stopIfCancelled(cancel)
      advance(to: 60)
      stage = .sending
      if !(trigger.isAutomatic && parts.lowPower()) { try await upload(cancel) }
      try stopIfCancelled(cancel)
      advance(to: 75)
      stage = .processing
      try await settle(cancel)
      try stopIfCancelled(cancel)
      advance(to: 90)
      phase = .finished
      markFinished()
    } catch {
      phase = cancel.isCancelled() ? .stopped : .failed(AppModel.sentence(for: error))
      if case .failed(let sentence) = phase { tracker.failed(sentence) }
    }
    stage = .idle
    if transfers.pending == 0 { pulse?.cancel() }
    refreshStatus()
    libraryTick += 1
    if !cancel.isCancelled() { await report(cancel) }
    advance(to: 100)
    self.progress = nil
    if rescopedDuringPass {
      rescopedDuringPass = false
      parts.start(self)
    }
  }

  /// A pass starts: its state, and a new round when none is under way (the files the session still carries from
  /// an earlier launch belong to the round).
  private func begin(_ trigger: BackupTrigger, cancel: CancelToken, progress: ((Int64) -> Void)?) async {
    phase = .running
    stopRecheck()
    stage = .preparing
    running = cancel
    automaticPass = trigger.isAutomatic
    if transfers.pending == 0 {
      transfers = Transfers()
      roundStarted = parts.clock()
    }
    startPulse()
    transfers.adopt(held: await parts.uploader.inFlight().count)
    identifiers = [:]
    wholeLibraryRead = false
    changedThisPass = []
    self.progress = progress
    reported = 0
  }

  /// The steps stop between calls too, not only inside the core's.
  private func stopIfCancelled(_ cancel: CancelToken) throws {
    if cancel.isCancelled() { throw PhoneError.Cancelled }
  }

  func advance(to share: Int64) {
    guard share > reported else { return }
    reported = share
    progress?(share)
  }

  /// Reads the core's counts and the first page of failures.
  func refreshStatus() {
    path = parts.network.current
    status = try? parts.backup.status()
    left = try? parts.backup.waitingTotals()
    let page = try? parts.backup.failures(after: nil, limit: Self.failurePage)
    failures = page?.items ?? []
    moreFailures = page?.next
  }

  func loadMoreFailures() {
    guard let next = moreFailures, let page = try? parts.backup.failures(after: next, limit: Self.failurePage) else {
      return
    }
    failures += page.items
    moreFailures = page.next
  }

  static let failurePage: UInt32 = 50

  // MARK: Listing

  /// Lists what changed since the saved token, or the whole scope, into the core, records what the
  /// phone deleted, and saves the token only once the core holds all of it.
  private func list(_ read: ChangeHistory.Read) async throws {
    let backup = parts.backup
    let nowMs = LibraryScanner.milliseconds(parts.clock())
    switch read {
    case .fullScan(let token):
      try await giveWholeScope()
      // Under limited access an asset the app cannot see is not a deleted one.
      if access == .full {
        let present = Array(await parts.scanner.allReferences().keys)
        try await Self.offMain { _ = try backup.reconcilePresent(allLocalRefs: present, nowMs: nowMs) }
      }
      parts.history.save(token)
    case .changes(let changes):
      if changes.albumsChanged && scope != .everything {
        try await giveWholeScope()
      } else {
        let listing = await parts.scanner.scan(changes.changed, in: scope)
        changedThisPass = Set(listing.identifiers.keys)
        try await give(listing)
      }
      if access == .full && !changes.deleted.isEmpty {
        let deleted = changes.deleted.map(LibraryScanner.localRef(of:))
        try await Self.offMain { _ = try backup.phoneDeleted(localRefs: deleted, nowMs: nowMs) }
      }
      parts.history.save(changes.token)
    }
  }

  /// The whole scope into the core. A narrowed scope also drops what waits for upload outside it: a queued
  /// upload of an asset the person no longer backs up would otherwise be sent after all. Under limited
  /// access an asset the app cannot see is not an asset outside the scope, so nothing is dropped.
  private func giveWholeScope() async throws {
    let listing = await parts.scanner.scan(scope)
    try await give(listing)
    guard scope != .everything, access == .full else { return }
    let backup = parts.backup
    let inScope = Array(listing.identifiers.keys)
    try await Self.offMain { _ = try backup.dropOutsideScope(inScopeRefs: inScope) }
  }

  private func give(_ listing: Listing) async throws {
    identifiers.merge(listing.identifiers) { _, new in new }
    let backup = parts.backup
    let resources = listing.resources
    try await Self.offMain { _ = try backup.list(resources: resources) }
  }

  /// The asset of a reference: from this pass's listings, else from one read of the whole library.
  func identifier(of localRef: String) async -> String? {
    if let known = identifiers[localRef] { return known }
    guard !wholeLibraryRead else { return nil }
    wholeLibraryRead = true
    identifiers.merge(await parts.scanner.allReferences()) { known, _ in known }
    return identifiers[localRef]
  }

  // MARK: Upload

  /// Hands the core's due uploads to the uploader while the path and the switches allow it. A file the
  /// system removed from Caches is exported again; the core already knows its hashes, and a file that
  /// changed is refused by the server and goes back to be hashed again.
  func upload(_ cancel: CancelToken) async throws {
    // One round at a time: a call that comes while another runs makes it look again before it ends.
    guard !uploading else {
      uploadAgain = true
      return
    }
    uploading = true
    defer { uploading = false }
    repeat {
      uploadAgain = false
      try await uploadDue(cancel)
    } while uploadAgain && !cancel.isCancelled()
  }

  private func uploadDue(_ cancel: CancelToken) async throws {
    let policy = NetworkPolicy(settings: parts.settings)
    let path = parts.network.current
    guard policy.mayUpload(on: path) else { return }
    let backup = parts.backup
    let inFlight = await parts.uploader.inFlight()
    // A force-quit makes the system cancel the session's tasks without telling the core: what the core
    // holds as in flight and the session no longer has goes back to the queue (and is planned below).
    _ = try backup.resetStaleUploads(live: inFlight.map { UploadKey(localRef: $0.localRef, kind: $0.kind) })
    for plan in try backup.dueUploads(now: nowSeconds, limit: Self.uploadWindow) where !cancel.isCancelled() {
      let key = ResourceKey(localRef: plan.localRef, kind: plan.kind)
      guard !inFlight.contains(key) else { continue }
      if !parts.exporter.holds(key) {
        guard let identifier = await identifier(of: key.localRef) else { continue }
        do {
          _ = try await parts.exporter.export(key, identifier: identifier, network: policy.mayFetchFromICloud(on: path))
        } catch {
          let failure = error as? ExportFailure ?? .failed
          _ = try backup.uploadFailed(localRef: key.localRef, kind: key.kind, now: nowSeconds, error: failure.sentence)
          continue
        }
      }
      let request = try await backup.uploadRequest(localRef: key.localRef, kind: key.kind, cancel: cancel)
      try parts.uploader.enqueue(key, request: request, policy: policy)
      transfers.hand()
    }
  }

  /// The most uploads one pass hands to the system's session.
  static let uploadWindow: UInt32 = 200

  var nowSeconds: Int64 { Int64(parts.clock().timeIntervalSince1970) }

  /// Runs a synchronous core call (a store transaction over many rows) away from the main actor.
  @concurrent nonisolated static func offMain(_ work: @escaping @Sendable () throws -> Void) async throws {
    try work()
  }
}
