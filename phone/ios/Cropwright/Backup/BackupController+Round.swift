import Foundation
@preconcurrency import OPPhoneCore

/// What the backup does around a pass: starting one when the person chooses what to back up, settling the round
/// once the last file the session carries has ended, and describing and reporting what the server accepted.
extension BackupController {
  /// A pass, or the round it started, ended without an error: the error of an earlier one goes (the refusals of this
  /// one are in the failure list), and "Last backup" is now when nothing is left to send. A store that cannot be read
  /// does not say that nothing is left.
  func concluded() {
    guard !isShutDown else { return }
    tracker.passed()
    guard (try? parts.backup.status().waiting) == 0 else { return }
    lastFinished = parts.clock()
    tracker.finished(at: parts.clock())
  }

  /// One upload of the session ended (the session's delegate, or stub mode's stand-in, tells the main actor).
  /// The counts and the failure list are read again at once, so a refusal shows with the server's sentence; when
  /// an original was accepted the files that wait for it (a Live Photo's clip) are sent now; and when the last
  /// transfer of the round ended after its pass, the round is settled here.
  func uploadEnded(_ key: ResourceKey, _ end: UploadEnd) {
    guard !isShutDown else { return }
    transfers.end(key, end)
    if end == .accepted { libraryTick += 1 }
    refreshStatus()
    if end == .accepted, hasDueUploads {
      let before = settlement
      settlement = Task {
        await before?.value
        await sendMore()
      }
      return
    }
    if transfers.pending == 0 { settlement = Task { await finishRound() } }
  }

  /// The background session delivered every event it held: the round they ended is settled before the system is told,
  /// because the app may be suspended as soon as it is.
  func eventsDelivered() async {
    await settlement?.value
  }

  /// A member is due once the server accepted its original, so something may have become due while the round ran.
  private var hasDueUploads: Bool {
    guard !isPaused, !(automaticPass && parts.lowPower()),
      NetworkPolicy(settings: parts.settings).mayUpload(on: parts.network.current)
    else { return false }
    return !((try? parts.backup.dueUploads(now: nowSeconds, limit: 1)) ?? []).isEmpty
  }

  /// Hands over what became due. Whether or not that went through, the round is settled here once the session holds
  /// nothing of it, because no upload is left whose end would do it.
  private func sendMore() async {
    var failure: String?
    do {
      try await upload(ending)
    } catch {
      noteRefusedKey(error)
      failure = AppModel.sentence(for: error)
    }
    if !uploading, transfers.pending == 0, phase != .running {
      await finishRound(failure: failure)
    } else if let failure, !isShutDown {
      tracker.failed(failure)
    }
  }

  /// The last transfer of a round ended after the pass that started it: what the server accepted is verified and
  /// described, "Last backup" moves to now when nothing is left to send and `failure` (why what became due was not
  /// handed over) is nil, and the server hears of it. What the export budget left behind is read by another pass.
  private func finishRound(failure: String? = nil) async {
    guard phase != .running, !isPaused, !isShutDown, !settling, transfers.pending == 0 else { return }
    work.begin()
    defer { work.end() }
    settling = true
    stage = .processing
    defer {
      settling = false
      stage = .idle
      pulse?.cancel()
    }
    var settled = false
    do {
      try await settle(ending)
      settled = true
      if failure == nil { concluded() }
    } catch {
      noteRefusedKey(error)
      if !isShutDown { tracker.failed(AppModel.sentence(for: error)) }
    }
    refreshStatus()
    if let failure, !isShutDown { tracker.failed(failure) }
    // A file the server refused is the last error, in the server's own words, until a pass ends without one.
    if !isShutDown, transfers.failed > 0, let refused = failures.first {
      tracker.failed(FailureWords.sentence(of: refused))
    }
    libraryTick += 1
    await report(ending)
    if settled, transfers.pending == 0, anotherPassHelps(ending) {
      let next: BackupTrigger = automaticPass ? .refresh : .appOpen
      Task { await run(next) }
    }
  }
}

// MARK: Describe and report

extension BackupController {
  /// The most assets PhotoKit is asked about at once for their descriptions.
  static let describeBatch = 200

  /// Proves what the server holds (a file it kept and has not finished with is processing: not sent again, not offered
  /// for deletion), then sends the descriptions of the files that are proved.
  func settle(_ cancel: CancelToken) async throws {
    try await verify(cancel)
    try await describe(cancel)
  }

  /// Sends what PhotoKit knows of the assets whose files the server accepted and of the assets that changed, both
  /// queued since they were last described. The core describes only an asset whose original it proved; the
  /// others (the server has not finished with them) stay queued for the next pass, and the server keeps
  /// every field the person changed there.
  func describe(_ cancel: CancelToken) async throws {
    let refs = Array(parts.describeQueue.pending())
    for start in stride(from: 0, to: refs.count, by: Self.describeBatch) where !cancel.isCancelled() {
      let batch = Array(refs[start..<min(start + Self.describeBatch, refs.count)])
      var assets: [String: String] = [:]
      for ref in batch {
        if let identifier = await identifier(of: ref) { assets[identifier] = ref }
      }
      let descriptions = await parts.scanner.describe(assets)
      var waiting: [String] = []
      // The queue is a file of the library's folder, which after leaving may be the next backup's.
      guard !isShutDown else { return }
      if !descriptions.isEmpty {
        waiting = try await parts.backup.describe(descriptions: descriptions, cancel: cancel).skipped
        guard !isShutDown else { return }
      }
      parts.describeQueue.remove(batch.filter { !waiting.contains($0) })
      parts.describeQueue.add(contentsOf: waiting)
    }
  }

  /// The device report after every pass and from the heartbeat: the switches, the last finished backup, the last
  /// error and where the pass stands (the core adds its counts). A report that does not arrive is sent again after
  /// the next pass or by the heartbeat; one that does is kept for the status card.
  /// One report goes at a time: a call that comes while one is on its way returns at once and makes it send the
  /// newest state once more when it is done, so an old state never arrives after a newer one.
  func report(_ cancel: CancelToken) async {
    guard !isShutDown else { return }
    guard !reporting else {
      reportAgain = true
      return
    }
    reporting = true
    reports.begin()
    defer {
      reporting = false
      reports.end()
    }
    repeat {
      reportAgain = false
      do {
        let device = try await parts.backup.reportDevice(info: deviceInfo(), cancel: cancel)
        if !isShutDown { tracker.reported(device, at: parts.clock()) }
        needsReconnect = false
      } catch {
        noteRefusedKey(error)
        return
      }
    } while reportAgain && !isShutDown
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
        await report(ending)
        try? await Task.sleep(for: parts.pulseInterval)
        guard phase == .running || transfers.pending > 0 else { break }
      }
      self?.pulse = nil
    }
  }
}

// MARK: Files the server is still processing

extension BackupController {
  /// Asks the server to prove the files it holds, and keeps what it says of the ones it has not finished with.
  func verify(_ cancel: CancelToken) async throws {
    let summary = try await parts.backup.verify(cancel: cancel)
    watch(summary)
  }

  /// What a verify found. While files process and the app is open the phone looks again after the time the server
  /// named, and the system is asked to wake the app for the same look when it is in the background.
  /// https://developer.apple.com/documentation/backgroundtasks/bgtaskrequest/earliestbegindate
  func watch(_ summary: VerifySummary) {
    guard !isShutDown else { return }
    serverProcessing = ServerProcessing(summary)
    guard let wait = serverProcessing.recheckAfter else { return endRecheck() }
    parts.scheduleRefresh(TimeInterval(wait.components.seconds))
    startRecheck()
  }

  /// One task looks again while files process, for at most `ServerProcessing.recheckLimit`: it waits, proves, describes
  /// what was proved and reports. A pass, Pause and the app going to the background end it.
  private func startRecheck() {
    guard recheck == nil else { return }
    let began = parts.clock()
    let token = CancelToken()
    recheckToken = token
    recheck = Task { [weak self] in
      while let self, !Task.isCancelled, let wait = serverProcessing.recheckAfter,
        Duration.seconds(parts.clock().timeIntervalSince(began)) < ServerProcessing.recheckLimit
      {
        try? await parts.recheckSleep(wait)
        guard !Task.isCancelled else { break }
        // A pass or a settling under way verifies by itself and starts the next look.
        guard phase != .running, !settling, !isPaused else { continue }
        await recheckOnce(token)
      }
      self?.recheckEnded(token)
    }
  }

  private func recheckOnce(_ cancel: CancelToken) async {
    work.begin()
    defer { work.end() }
    do {
      try await settle(cancel)
    } catch {
      noteRefusedKey(error)
      return
    }
    refreshStatus()
    libraryTick += 1
    await report(cancel)
  }

  private func recheckEnded(_ token: CancelToken) {
    guard recheckToken === token else { return }
    recheck = nil
    recheckToken = nil
  }

  /// Nothing processes any more: the look-again task ends after the step it is in.
  private func endRecheck() {
    recheck?.cancel()
    recheck = nil
    recheckToken = nil
  }

  /// Ends the look-again task and the call it may have in flight (a pass, Pause, the app going to the background).
  func stopRecheck() {
    recheckToken?.cancel()
    endRecheck()
  }
}
