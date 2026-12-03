import Foundation
import OPPhoneCore
import Testing

@testable import Cropwright

/// The Swift side of the core's interface, against the core's stub transport.
@Suite struct StubCoreTests {
  private func openStub(_ scenario: StubScenario) throws -> (core: Core, folder: URL) {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let core = try Core.openStub(
      dataDir: folder.appendingPathComponent("data").path, cacheDir: folder.appendingPathComponent("cache").path,
      deviceId: "test-device", scenario: scenario)
    return (core, folder)
  }

  @Test func stubServesTheConfigWithItsRefusalSentences() async throws {
    let (core, folder) = try openStub(.full)
    defer { try? FileManager.default.removeItem(at: folder) }
    let config = try await core.serverConfig(cancel: CancelToken())
    #expect(config.refusals["photo_withheld"] != nil)
    #expect(config.pageSize > 0)
  }

  @Test func stubExchangesTheConnectCodeForAKey() async throws {
    let (core, folder) = try openStub(.full)
    defer { try? FileManager.default.removeItem(at: folder) }
    let secret = try await core.exchangeCode(code: "c", codeVerifier: "v", cancel: CancelToken())
    #expect(secret == StubLaunch.seededSecret)
  }

  @Test func offlineStubFailsAsOffline() async throws {
    let (core, folder) = try openStub(.offline)
    defer { try? FileManager.default.removeItem(at: folder) }
    do {
      _ = try await core.serverConfig(cancel: CancelToken())
      Issue.record("the offline stub answered")
    } catch PhoneError.offline {
      // The core's own offline failure, which the screens show.
    }
  }

  @Test func refusingStubSaysItInTheServedWords() async throws {
    let (core, folder) = try openStub(.refusing)
    defer { try? FileManager.default.removeItem(at: folder) }
    do {
      _ = try await core.serverConfig(cancel: CancelToken())
      Issue.record("the refusing stub answered")
    } catch PhoneError.refused(_, _, let message) {
      #expect(!message.isEmpty)
    }
  }
}
