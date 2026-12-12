import Foundation
@preconcurrency import OPPhoneCore

/// What the backup does around a pass: starting one when the person chooses what to back up, settling the round
/// once the last file the session carries has ended, and describing and reporting what the server accepted.
extension BackupController {
  /// A pass ended, or the files it handed to the session all ended: "Last backup" is now. The error of an earlier
  /// pass goes with it; the refusals of this one are in the failure list.
  func markFinished() {
    lastFinished = parts.clock()
    tracker.finished(at: parts.clock())
  }

  /// One upload of the session ended (the session's delegate, or stub mode's stand-in, tells the main actor).
  /// The counts and the failure list are read again at once, so a refusal shows with the server's sentence; when
  /// an original was accepted the files that wait for it (a Live Photo's clip) are sent now; and when the last
  /// transfer of the round ended after its pass, the round is settled here.
  func uploadEnded(_ end: UploadEnd) {
    transfers.end(end)
    if end == .accepted { libraryTick += 1 }
    refreshStatus()
    if end == .accepted, sendMore() { return }
    if transfers.pending == 0 { Task { await finishRound() } }
  }

  /// Hands over what became due while the round ran: a member is due once the server accepted its original.
  /// Answers whether anything was handed over or is being.
  private func sendMore() -> Bool {
    guard !isPaused, !(automaticPass && parts.lowPower()) else { return false }
    guard NetworkPolicy(settings: parts.settings).mayUpload(on: parts.network.current),
      let due = try? parts.backup.dueUploads(now: nowSeconds, limit: 1), !due.isEmpty
    else { return false }
    Task { try? await upload(CancelToken()) }
    return true
  }

  /// The last transfer of a round ended after the pass that started it: what the server accepted is described and
  /// verified, "Last backup" moves to now, and the server hears of it.
  private func finishRound() async {
    guard phase != .running, !isPaused, !settling, transfers.pending == 0 else { return }
    settling = true
    stage = .processing
    defer {
      settling = false
      stage = .idle
      pulse?.cancel()
    }
    let cancel = CancelToken()
    do {
      try await describe(cancel)
      _ = try await parts.backup.verify(cancel: cancel)
      markFinished()
    } catch {
      tracker.failed(AppModel.sentence(for: error))
    }
    refreshStatus()
    // A file the server refused is the last error, in the server's own words, until a pass ends without one.
    if transfers.failed > 0, let refused = failures.first { tracker.failed(FailureWords.sentence(of: refused)) }
    libraryTick += 1
    await report(cancel)
  }
}

// MARK: Describe and report

extension BackupController {
  /// The most assets PhotoKit is asked about at once for their descriptions.
  static let describeBatch = 200

  /// Sends what PhotoKit knows of the assets whose files the server accepted since the last pass and of
  /// the assets that changed in this one (the core skips those whose original is not on the server yet,
  /// and the server keeps every field the person changed there).
  func describe(_ cancel: CancelToken) async throws {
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

  /// The device report after every pass and from the heartbeat: the switches, the last finished backup, the last
  /// error and where the pass stands (the core adds its counts). A report that does not arrive is sent again after
  /// the next pass or by the heartbeat; one that does is kept for the status card.
  /// One report goes at a time: a call that comes while one is on its way returns at once and makes it send the
  /// newest state once more when it is done, so an old state never arrives after a newer one.
  func report(_ cancel: CancelToken) async {
    guard !reporting else {
      reportAgain = true
      return
    }
    reporting = true
    defer { reporting = false }
    repeat {
      reportAgain = false
      guard let device = try? await parts.backup.reportDevice(info: deviceInfo(), cancel: cancel) else { return }
      tracker.reported(device, at: parts.clock())
    } while reportAgain
  }

  /// What the server is told of this iPhone besides the counts. The pass state is what the status card says:
  /// `running` while a pass runs or files are in flight, `deferred` when work waits and iOS holds it back. Only a
  /// running pass has a total, a number in flight and a start; the server refuses an idle pass that carries them.
  func deviceInfo() -> DeviceInfo {
    let running = phase == .running || transfers.pending > 0
    let state: PassState = running ? .running : (reason == .waitingForSystem ? .deferred : .idle)
    let started = running ? roundStarted : nil
    return DeviceInfo(
      name: parts.device.name, platform: .ios, osVersion: parts.device.osVersion, appVersion: parts.device.appVersion,
      lastBackupAt: lastFinished?.formatted(.iso8601), lastError: tracker.lastError.map { String($0.prefix(500)) },
      settings: parts.settings.reported(), inFlight: running ? Self.bounded(transfers.pending) : 0,
      passTotal: running ? Self.bounded(transfers.handed) : 0, passState: state,
      passStartedAt: started?.formatted(.iso8601))
  }

  /// The server takes at most this many resources in one pass's total.
  private static let passLimit = 1_000_000

  private static func bounded(_ count: Int) -> UInt32 { UInt32(min(max(count, 0), passLimit)) }

  /// While a pass runs or files are in flight the server hears of it at once and then every `pulseInterval`, one
  /// report at a time, so its Phones page says "Backing up N of M" too; the report that ends the round is sent by
  /// the pass or by the settling of the round.
  func startPulse() {
    guard pulse == nil else { return }
    pulse = Task { [weak self] in
      while let self, !Task.isCancelled {
        await report(CancelToken())
        try? await Task.sleep(for: parts.pulseInterval)
        guard phase == .running || transfers.pending > 0 else { break }
      }
      self?.pulse = nil
    }
  }
}
