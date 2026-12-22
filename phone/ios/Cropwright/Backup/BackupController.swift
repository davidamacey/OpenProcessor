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
  var path: PathSnapshot
  /// The server refused this iPhone's key (401): the person has to connect again. (Written here and in the
  /// controller's other files.)
  var needsReconnect = false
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
  private var libraryRead: Task<[String: String], Never>?
  /// The reads of the photo library under way, which leaving cancels.
  var reads = Set<Task<URL, any Error>>()
  private var progress: ((Int64) -> Void)?
  var reported: Int64 = 0
  /// The running pass's token, so a pause stops it between steps.
  var running: CancelToken?
  /// The person chose other albums while a pass ran: another pass lists the new scope when it ends.
  private var rescopedDuringPass = false
  var uploading = false
  var uploadAgain = false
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
  /// The backup was shut down: its library is left, and it writes and sends nothing more.
  var isShutDown = false
  /// Ends the calls made outside a pass (settling the round, sending what became due) when the backup is shut down.
  let ending = CancelToken()
  /// What may still write to the store or call the server, and the report on its way, for `shutDown` to wait for.
  let work = Underway()
  let reports = Underway()
  /// The last pass exported or sent a file, so another one may get further.
  var movedSinceBegin = false
  /// Sending became possible while a pass ran: one more follows it.
  var resumeWanted = false
  /// Whether the path and the switches allowed sending when last looked at.
  var maySend: Bool
  /// Held so that the observer lives as long as the controller.
  private var settingsWatch: SettingsWatch?

  init(parts: BackupParts) {
    self.parts = parts
    isPaused = parts.settings.backupPaused
    path = parts.network.current
    access = parts.scanner.reader.access()
    scope = parts.scopeStore.load()
    tracker = StatusTracker(defaults: parts.settings.defaults)
    lastFinished = tracker.lastBackup
    maySend = NetworkPolicy(settings: parts.settings).mayUpload(on: parts.network.current)
    parts.network.onChange { [weak self] in
      Task { @MainActor in self?.sendingMayHaveChanged() }
    }
    settingsWatch = SettingsWatch { [weak self] in
      Task { @MainActor in self?.sendingMayHaveChanged() }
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
    work.begin()
    defer { work.end() }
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

  /// A run: a pass, and further passes while the export budget left files behind and the last one got somewhere, or
  /// when sending became possible while one ran. A run
  /// that is already under way is not started twice; `cancel` stops it between steps and ends the core's calls, and
  /// whatever the core recorded stays for the next run. `progress` hears the run's share done, 0 to 100, never going
  /// back.
  func run(_ trigger: BackupTrigger, cancel: CancelToken = CancelToken(), progress: ((Int64) -> Void)? = nil) async {
    guard phase != .running, !isPaused, !isShutDown else { return }
    access = parts.scanner.reader.access()
    guard access.canRead else {
      phase = .idle
      return
    }
    work.begin()
    defer { work.end() }
    self.progress = progress
    reported = 0
    var next: BackupTrigger? = trigger
    while let current = next {
      await pass(current, cancel: cancel)
      next = mayBeFollowed && anotherPassHelps(cancel) ? current.continuation : nil
    }
    // Another run may have started while this one sent its last report: what follows is then that run's to do.
    guard running == nil else { return }
    advance(to: 100)
    self.progress = nil
    if rescopedDuringPass, !isShutDown {
      rescopedDuringPass = false
      parts.start(self)
    }
  }

  private func pass(_ trigger: BackupTrigger, cancel: CancelToken) async {
    await begin(trigger, cancel: cancel)
    defer { if running === cancel { running = nil } }
    do {
      try await list(trigger == .fullScan ? parts.history.readAll() : parts.history.read(), cancel)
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
      concluded()
    } catch {
      noteRefusedKey(error)
      phase = cancel.isCancelled() || isShutDown ? .stopped : .failed(AppModel.sentence(for: error))
      if case .failed(let sentence) = phase { tracker.failed(sentence) }
    }
    stage = .idle
    if transfers.pending == 0 { pulse?.cancel() }
    refreshStatus()
    libraryTick += 1
    if !cancel.isCancelled() { await report(cancel) }
  }

  /// A pass starts: its state, and a new round when none is under way (the files the session still carries from
  /// an earlier launch belong to the round).
  private func begin(_ trigger: BackupTrigger, cancel: CancelToken) async {
    // A following pass shows that the run goes on, without going back.
    if reported > 0 { advance(to: min(99, reported + 1)) }
    phase = .running
    stopRecheck()
    stage = .preparing
    running = cancel
    automaticPass = trigger.isAutomatic
    movedSinceBegin = false
    resumeWanted = false
    if transfers.pending == 0 {
      transfers = Transfers()
      roundStarted = parts.clock()
    }
    startPulse()
    transfers.adopt(held: await parts.uploader.inFlight())
    identifiers = [:]
    libraryRead = nil
  }

  /// The steps stop between calls too, not only inside the core's, and whichever token it holds a pass stops once
  /// its library is left.
  private func stopIfCancelled(_ cancel: CancelToken) throws {
    if cancel.isCancelled() || isShutDown { throw PhoneError.Cancelled }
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
  /// phone deleted, and saves the token only once the core holds all of it. A listing takes no cancel and may end
  /// after its library was left, when the folder can already be the next backup's: after each wait, a cancelled pass
  /// (leaving cancels it) gives and saves nothing more.
  private func list(_ read: ChangeHistory.Read, _ cancel: CancelToken) async throws {
    let backup = parts.backup
    let nowMs = LibraryScanner.milliseconds(parts.clock())
    switch read {
    case .fullScan(let token):
      try await giveWholeScope(cancel)
      // Under limited access an asset the app cannot see is not a deleted one.
      if access == .full {
        let present = Array(await parts.scanner.allReferences().keys)
        try stopIfCancelled(cancel)
        try await Self.offMain { _ = try backup.reconcilePresent(allLocalRefs: present, nowMs: nowMs) }
      }
      try stopIfCancelled(cancel)
      saveListed(token)
    case .changes(let changes):
      if changes.albumsChanged && scope != .everything {
        try await giveWholeScope(cancel)
      } else {
        let listing = await parts.scanner.scan(changes.changed, in: scope)
        try stopIfCancelled(cancel)
        // On disk before the token says they were read: a pass that ends early leaves them for the next one.
        parts.describeQueue.add(contentsOf: Array(listing.identifiers.keys))
        try await give(listing, cancel)
      }
      if access == .full && !changes.deleted.isEmpty {
        let deleted = changes.deleted.map(LibraryScanner.localRef(of:))
        try stopIfCancelled(cancel)
        try await Self.offMain { _ = try backup.phoneDeleted(localRefs: deleted, nowMs: nowMs) }
      }
      try stopIfCancelled(cancel)
      saveListed(changes.token)
    }
  }

  /// Other albums chosen while this listing ran are not in it: no token is saved, so the next pass lists them.
  private func saveListed(_ token: Data?) {
    if !rescopedDuringPass { parts.history.save(token) }
  }

  /// The whole scope into the core. A narrowed scope also drops what waits for upload outside it: a queued
  /// upload of an asset the person no longer backs up would otherwise be sent after all. Under limited
  /// access an asset the app cannot see is not an asset outside the scope, so nothing is dropped.
  private func giveWholeScope(_ cancel: CancelToken) async throws {
    let listing = await parts.scanner.scan(scope)
    try await give(listing, cancel)
    guard scope != .everything, access == .full else { return }
    let backup = parts.backup
    let inScope = Array(listing.identifiers.keys)
    try await Self.offMain { _ = try backup.dropOutsideScope(inScopeRefs: inScope) }
  }

  private func give(_ listing: Listing, _ cancel: CancelToken) async throws {
    try stopIfCancelled(cancel)
    identifiers.merge(listing.identifiers) { _, new in new }
    let backup = parts.backup
    let resources = listing.resources
    try await Self.offMain { _ = try backup.list(resources: resources) }
    try stopIfCancelled(cancel)
  }

  /// The asset of a reference: from this pass's listings, else from one read of the whole library, which the callers
  /// that ask while it runs share.
  func identifier(of localRef: String) async -> String? {
    if let known = identifiers[localRef] { return known }
    let scanner = parts.scanner
    let read = libraryRead ?? Task { await scanner.allReferences() }
    libraryRead = read
    identifiers.merge(await read.value) { known, _ in known }
    return identifiers[localRef]
  }

  /// Runs a synchronous core call (a store transaction over many rows) away from the main actor.
  @concurrent nonisolated static func offMain(_ work: @escaping @Sendable () throws -> Void) async throws {
    try work()
  }
}
