import Foundation
import OPPhoneCore

/// Joining by approval on the signed-in computer (RFC 8628 shape): preview what the scanned code joins, claim it
/// under this iPhone's name, then poll for the device key. The model's state and its tail (`adopt`) are shared with
/// the browser sign-in.
extension AppModel {
  /// A scanned code that carries a pairing asks to join; one that does not goes to the browser sign-in.
  func openScanned(pairing: String?, server url: URL) async {
    if let pairing {
      await previewPairing(pairing, server: url)
    } else {
      await checkServer()
    }
  }

  private func previewPairing(_ code: String, server url: URL) async {
    connect = .checking
    do {
      let preview = try await environment.directory.pairingPreview(server: url, code: code)
      server = url
      pairingCode = code
      libraryHint = preview.project
      connect = .confirm(preview)
    } catch {
      pairingCode = nil
      connect = .failed(Self.sentence(for: error))
    }
  }

  /// "Join": claim the code under this iPhone's name and wait for the computer's answer.
  func joinPairing() async {
    guard case .confirm(let preview) = connect, let code = pairingCode, let server else { return }
    connect = .awaitingApproval(preview)
    let task = Task { await runPairing(code: code, server: server) }
    pairingTask = task
    await task.value
  }

  /// The person chose not to join (or to stop waiting): back to the empty start.
  func cancelPairing() {
    pairingTask?.cancel()
    pairingTask = nil
    pairingCode = nil
    address = ""
    scannedServer = nil
    libraryHint = nil
    server = nil
    environment.trust.use(nil)
    connect = .empty
  }

  /// "Sign in instead": the browser path, for a person who has no computer to approve on.
  func signInInstead() async {
    pairingCode = nil
    await signIn()
  }

  private enum PollStep {
    case approved(String)
    case pending
    case slower
    case unreachable(Error)
  }

  private func pollOnce(code: String, server: URL, verifier: String) async throws -> PollStep {
    do {
      return .approved(try await environment.directory.pairingToken(server: server, code: code, verifier: verifier))
    } catch PhoneError.Refused(_, let refusal, _) where refusal == "authorization_pending" {
      return .pending
    } catch PhoneError.Refused(_, let refusal, _) where refusal == "slow_down" {
      return .slower
    } catch let error as PhoneError {
      switch error {
      case .Offline, .Server: return .unreachable(error)
      default: throw error
      }
    }
  }

  /// RFC 8628 section 3.5: ask every `interval` seconds, wait longer after `slow_down`, and stop on any other
  /// refusal (denied, expired, or a code that is not valid). A server that cannot be reached a few times running
  /// ends the wait with its own sentence, and so does the code's own lifetime.
  private func runPairing(code: String, server: URL) async {
    let proof = PKCE.make()
    let timing = environment.pairingPoll
    let deadline = Date().addingTimeInterval(timing.window)
    let patience = 5
    var interval = timing.interval
    var unreachable = 0
    do {
      try await environment.directory.pairingClaim(
        server: server, code: code, deviceName: environment.deviceName, challenge: proof.challenge)
      while true {
        try await Task.sleep(nanoseconds: UInt64(interval * 1_000_000_000))
        switch try await pollOnce(code: code, server: server, verifier: proof.verifier) {
        case .approved(let secret):
          try Task.checkCancellation()
          pairingCode = nil
          try await adopt(secret: secret, server: server)
          return
        case .pending:
          unreachable = 0
        case .slower:
          unreachable = 0
          interval += timing.interval
        case .unreachable(let error):
          unreachable += 1
          if unreachable >= patience { throw error }
        }
        if Date() >= deadline {
          throw PhoneError.Failed(
            message: String(
              localized:
                "The code ran out before this iPhone was approved. Show a new code on your computer and scan it."))
        }
      }
    } catch is CancellationError {
      return
    } catch {
      guard !Task.isCancelled else { return }
      pairingCode = nil
      connect = .failed(Self.sentence(for: error))
    }
  }
}
