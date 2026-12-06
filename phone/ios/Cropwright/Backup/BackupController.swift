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
  private(set) var lastFinished: Date?
  /// What the status card shows, kept across launches.
  let tracker: StatusTracker
  private(set) var scope: BackupScope
  /// The first page of resources that keep failing, and the cursor of the next.
  private(set) var failures: [BackupFailure] = []
  private(set) var moreFailures: String?

  let parts: BackupParts
  /// Which asset each reference stands for, from this pass's listings (the core keeps only references).
  private var identifiers: [String: String] = [:]
  private var wholeLibraryRead = false
  /// The assets the change history listed in this pass (their description may have changed).
  private var changedThisPass: Set<String> = []
  private var progress: ((Int64) -> Void)?
  private var reported: Int64 = 0
  /// The running pass's token, so a pause stops it between steps.
  private var running: CancelToken?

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

  /// The person chose what to back up; the next pass lists the whole new scope.
  func choose(_ scope: BackupScope) {
    guard scope != self.scope else { return }
    self.scope = scope
    parts.scopeStore.save(scope)
    parts.history.forget()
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
    phase = .running
    running = cancel
    defer { running = nil }
    identifiers = [:]
    wholeLibraryRead = false
    changedThisPass = []
    self.progress = progress
    reported = 0
    do {
      try await list(trigger == .fullScan ? parts.history.readAll() : parts.history.read())
      advance(to: 10)
      try await exportAndCheck(cancel)
      try stopIfCancelled(cancel)
      advance(to: 60)
      if !(trigger.isAutomatic && parts.lowPower()) { try await upload(cancel) }
      try stopIfCancelled(cancel)
      advance(to: 75)
      try await describe(cancel)
      _ = try await parts.backup.verify(cancel: cancel)
      try stopIfCancelled(cancel)
      advance(to: 90)
      lastFinished = parts.clock()
      phase = .finished
      tracker.finished(at: parts.clock())
    } catch {
      phase = cancel.isCancelled() ? .stopped : .failed(AppModel.sentence(for: error))
      if case .failed(let sentence) = phase { tracker.failed(sentence) }
    }
    refreshStatus()
    if !cancel.isCancelled() { await report(cancel) }
    advance(to: 100)
    self.progress = nil
  }

  /// The steps stop between calls too, not only inside the core's.
  private func stopIfCancelled(_ cancel: CancelToken) throws {
    if cancel.isCancelled() { throw PhoneError.Cancelled }
  }

  private func advance(to share: Int64) {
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

  // MARK: Export and check

  /// Exports what the core asks for in batches, has the core hash each file and ask the library which
  /// it holds; files of resources the library holds are removed at once. Stops when nothing is left to
  /// export, when the files waiting for upload reach the budget, or when cancelled.
  private func exportAndCheck(_ cancel: CancelToken) async throws {
    let backup = parts.backup
    let network = NetworkPolicy(settings: parts.settings).mayFetchFromICloud(on: parts.network.current)
    var seen = Set<ResourceKey>()
    while !cancel.isCancelled() && !parts.exporter.overBudget {
      let batch = try backup.toExport(now: nowSeconds, limit: ResourceExporter.batch).map {
        ResourceKey(localRef: $0.localRef, kind: $0.kind)
      }
      // A resource handed out twice in one pass made no progress: the next pass tries again.
      guard !batch.isEmpty, !seen.isSuperset(of: batch) else { break }
      seen.formUnion(batch)
      var exported: [ResourceKey] = []
      for key in batch where !cancel.isCancelled() {
        if try await export(key, network: network) { exported.append(key) }
      }
      _ = try await backup.check(cancel: cancel)
      let queued = Set(
        try backup.dueUploads(now: Int64.max, limit: ResourceExporter.queueWindow).map {
          ResourceKey(localRef: $0.localRef, kind: $0.kind)
        })
      for key in exported where !queued.contains(key) { parts.exporter.remove(key) }
      advance(to: min(55, reported + 5))
    }
  }

  /// Exports one resource and has the core hash it; a failure is recorded in the core (which waits
  /// before handing the resource out again) and the pass goes on.
  private func export(_ key: ResourceKey, network: Bool) async throws -> Bool {
    let backup = parts.backup
    guard let identifier = await identifier(of: key.localRef) else {
      if access == .full {
        _ = try backup.phoneDeleted(localRefs: [key.localRef], nowMs: LibraryScanner.milliseconds(parts.clock()))
      } else {
        try record(.assetGone, for: key)
      }
      return false
    }
    do {
      let file = try await parts.exporter.export(key, identifier: identifier, network: network)
      _ = try await backup.hash(localRef: key.localRef, kind: key.kind, filePath: file.path)
      return true
    } catch let failure as ExportFailure {
      try record(failure, for: key)
    } catch {
      parts.exporter.remove(key)
      try record(.failed, for: key)
    }
    return false
  }

  private func record(_ failure: ExportFailure, for key: ResourceKey) throws {
    _ = try parts.backup.exportFailed(
      localRef: key.localRef, kind: key.kind, now: nowSeconds, code: failure.code, sentence: failure.sentence)
  }

  /// The asset of a reference: from this pass's listings, else from one read of the whole library.
  private func identifier(of localRef: String) async -> String? {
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
  private func upload(_ cancel: CancelToken) async throws {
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
    }
  }

  /// The most uploads one pass hands to the system's session.
  static let uploadWindow: UInt32 = 200

  private var nowSeconds: Int64 { Int64(parts.clock().timeIntervalSince1970) }

  /// Runs a synchronous core call (a store transaction over many rows) away from the main actor.
  @concurrent nonisolated static func offMain(_ work: @escaping @Sendable () throws -> Void) async throws {
    try work()
  }
}

// MARK: Describe and report

extension BackupController {
  /// The most assets PhotoKit is asked about at once for their descriptions.
  static let describeBatch = 200

  /// Sends what PhotoKit knows of the assets whose files the server accepted since the last pass and of
  /// the assets that changed in this one (the core skips those whose original is not on the server yet,
  /// and the server keeps every field the person changed there).
  fileprivate func describe(_ cancel: CancelToken) async throws {
    let refs = Array(parts.describeQueue.pending().union(changedThisPass))
    for start in stride(from: 0, to: refs.count, by: Self.describeBatch) where !cancel.isCancelled() {
      let batch = Array(refs[start..<min(start + Self.describeBatch, refs.count)])
      var assets: [String: String] = [:]
      for ref in batch {
        if let identifier = await identifier(of: ref) { assets[identifier] = ref }
      }
      let descriptions = await parts.scanner.describe(assets)
      if !descriptions.isEmpty { _ = try await parts.backup.describe(descriptions: descriptions, cancel: cancel) }
      parts.describeQueue.remove(batch)
    }
  }

  /// The device report after every pass and from the heartbeat: the switches, the last finished backup and the
  /// last error (the core adds its counts). A report that does not arrive is sent again after the next pass or
  /// by the heartbeat; one that does is kept for the status card.
  func report(_ cancel: CancelToken) async {
    let info = DeviceInfo(
      name: parts.device.name, platform: .ios, osVersion: parts.device.osVersion, appVersion: parts.device.appVersion,
      lastBackupAt: lastFinished?.formatted(.iso8601), lastError: tracker.lastError.map { String($0.prefix(500)) },
      settings: parts.settings.reported())
    guard let device = try? await parts.backup.reportDevice(info: info, cancel: cancel) else { return }
    tracker.reported(device, at: parts.clock())
  }
}
